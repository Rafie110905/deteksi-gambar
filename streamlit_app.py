"""
Aplikasi Streamlit — Deteksi Kerapian Sepatu (RAPI / BERANTAKAN).

Arsitektur modular:
- `core/features.py` : Ekstraksi 69 fitur CV (Notebook 10.2) + fallback 14 fitur (`dataset_base.json`).
- `core/model.py`    : Pipeline StandardScaler + SVM RBF (`C=5.0`) & evaluasi LOO-CV.
- `core/storage.py`  : SQLite history, penyimpanan foto ter-sanitasi, & manajemen dataset.
- `core/auth.py`     : Autentikasi Admin, hash password, rate limit brute-force, & token sesi.
- `ui/scanner.py`    : Halaman scan (Jepret Kamera Depan, Live Scan Real-Time, Upload Gambar).
- `ui/admin.py`      : Panel Admin (Ringkasan/Evaluasi, History & Foto, Dataset, Pengaturan).

Jalankan:
    streamlit run streamlit_app.py
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import streamlit as st

from core.model import ShoeClassifier
from core.storage import StorageManager
from ui.admin import render_admin_page
from ui.scanner import render_scanner_page
from ui.styles import inject_custom_css

st.set_page_config(
    page_title="Deteksi Sepatu Rapi / Berantakan",
    page_icon="👟",
    layout="wide",
    initial_sidebar_state="auto",
)

APP_DIR = Path(__file__).resolve().parent


def _resolve_initial_admin_password() -> Optional[str]:
    env_pw = os.environ.get("ADMIN_PASSWORD", "").strip()
    if env_pw:
        return env_pw
    try:
        secret_pw = str(st.secrets.get("ADMIN_PASSWORD", "")).strip()
        if secret_pw:
            return secret_pw
    except Exception:
        pass
    return None


@st.cache_resource
def get_storage() -> StorageManager:
    return StorageManager(
        base_dir=APP_DIR,
        default_admin_password=_resolve_initial_admin_password(),
    )


@st.cache_resource(show_spinner="Melatih model SVM...")
def get_classifier(active_schema: str, dataset_version: str, svm_c: float) -> ShoeClassifier:
    storage = get_storage()
    schema, X, y = storage.get_training_arrays(active_schema)
    return ShoeClassifier(schema_name=schema, c_value=svm_c).fit(X, y)


def main() -> None:
    inject_custom_css()
    storage = get_storage()
    summary = storage.get_public_summary()
    classifier = get_classifier(
        summary["active_schema"],
        summary["dataset_version"],
        summary["svm_c"],
    )

    with st.sidebar:
        st.markdown("### 👟 Deteksi Sepatu")
        page = st.radio(
            "Navigasi",
            options=["scanner", "admin"],
            format_func=lambda x: "📷 Scan Sepatu" if x == "scanner" else "🔐 Menu Admin",
            label_visibility="collapsed",
        )
        st.divider()
        st.caption(
            f"**Skema:** `{summary['active_schema']}` ({summary['n_features']} fitur)\n\n"
            f"**Dataset:** {summary['total_dataset']} gambar "
            f"(Rapi {summary['rapi']} · Berantakan {summary['berantakan']})\n\n"
            f"**Model:** SVM RBF (`C={summary['svm_c']}`)"
        )

    if page == "scanner":
        render_scanner_page(storage, classifier)
    else:
        render_admin_page(storage, classifier)


if __name__ == "__main__":
    main()
