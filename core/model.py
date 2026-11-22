"""
Modul pemodelan dan evaluasi klasifikasi biner Sepatu Rapi vs Berantakan.

Mengikuti model terbaik dari notebook Bagian 11–12:
- Pipeline: `StandardScaler()` -> `SVC(C=5.0, kernel='rbf', gamma='scale', probability=True, random_state=42)`
- Evaluasi anti-overfitting: `LeaveOneOut()` untuk dataset <= 300 gambar, selain itu `StratifiedKFold(10)`.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from core.features import extract_feature_vector, get_feature_names

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

LABELS = ("rapi", "berantakan")


@dataclass
class PredictionResult:
    label: str
    prob_rapi: float
    prob_berantakan: float
    confidence: float
    schema_name: str


@dataclass
class EvaluationReport:
    method: str
    cv_accuracy: float
    train_accuracy: float
    overfit_gap: float
    confusion_matrix: List[List[int]]
    report_dict: Dict[str, Any]
    n_samples: int
    n_features: int


def build_svm_pipeline(c_value: float = 5.0, probability: bool = True) -> Pipeline:
    """Membuat pipeline StandardScaler + SVM RBF sesuai notebook."""
    return make_pipeline(
        StandardScaler(),
        SVC(
            C=float(c_value),
            kernel="rbf",
            gamma="scale",
            probability=probability,
            random_state=42,
        ),
    )


class ShoeClassifier:
    """Pembungkus model terlatih yang terikat pada skema fitur aktif (`cv69` atau `legacy14`)."""

    def __init__(self, schema_name: str, c_value: float = 5.0):
        self.schema_name = schema_name
        self.c_value = float(c_value)
        self.feature_names = get_feature_names(schema_name)
        self.pipeline: Optional[Pipeline] = None
        self.n_samples = 0
        self.n_rapi = 0
        self.n_berantakan = 0

    @property
    def is_ready(self) -> bool:
        return self.pipeline is not None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ShoeClassifier":
        self.n_samples = int(len(y))
        if self.n_samples == 0:
            self.pipeline = None
            return self
        counts = np.bincount(y.astype(int), minlength=2)
        self.n_rapi = int(counts[0])
        self.n_berantakan = int(counts[1])
        # Platt scaling (probability=True) membutuhkan >= 5 sampel per kelas
        if counts.min() < 5:
            self.pipeline = None
            return self
        self.pipeline = build_svm_pipeline(self.c_value, probability=True).fit(X, y)
        return self

    def predict_vector(self, vector: List[float]) -> PredictionResult:
        if not self.is_ready or self.pipeline is None:
            raise RuntimeError(
                "Model belum siap. Pastikan dataset memiliki minimal 5 gambar untuk tiap kelas (rapi & berantakan)."
            )
        probs = self.pipeline.predict_proba([vector])[0]
        # classes_ selalu [0, 1] -> 0 = rapi, 1 = berantakan
        prob_rapi = float(probs[0])
        prob_berantakan = float(probs[1])
        is_berantakan = prob_berantakan >= 0.5
        label = LABELS[1] if is_berantakan else LABELS[0]
        confidence = prob_berantakan if is_berantakan else prob_rapi
        return PredictionResult(
            label=label,
            prob_rapi=prob_rapi,
            prob_berantakan=prob_berantakan,
            confidence=confidence,
            schema_name=self.schema_name,
        )

    def predict_image(self, img_bgr: np.ndarray) -> PredictionResult:
        vec = extract_feature_vector(img_bgr, self.schema_name)
        return self.predict_vector(vec)


def evaluate_model_cv(X: np.ndarray, y: np.ndarray, c_value: float = 5.0) -> Optional[EvaluationReport]:
    """
    Mengevaluasi model dengan LOO-CV (dataset <= 300) atau 10-fold Stratified CV,
    menghitung akurasi latih untuk deteksi overfitting, serta confusion matrix.
    """
    if len(y) < 10 or np.bincount(y.astype(int), minlength=2).min() < 5:
        return None

    use_loo = len(y) <= 300
    cv = LeaveOneOut() if use_loo else StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    y_pred = cross_val_predict(build_svm_pipeline(c_value, probability=False), X, y, cv=cv)
    y_train_pred = build_svm_pipeline(c_value, probability=False).fit(X, y).predict(X)

    cv_acc = float((y_pred == y).mean())
    tr_acc = float((y_train_pred == y).mean())
    cm = confusion_matrix(y, y_pred, labels=[0, 1]).tolist()
    rep = classification_report(
        y, y_pred, labels=[0, 1], target_names=list(LABELS), output_dict=True, zero_division=0
    )

    return EvaluationReport(
        method="LOO-CV" if use_loo else "10-Fold Stratified CV",
        cv_accuracy=cv_acc,
        train_accuracy=tr_acc,
        overfit_gap=tr_acc - cv_acc,
        confusion_matrix=cm,
        report_dict=rep,
        n_samples=int(len(y)),
        n_features=int(X.shape[1]),
    )
