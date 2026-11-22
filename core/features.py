"""
Ekstraksi fitur citra sepatu dan validasi/dekode gambar.

Mendukung dua skema fitur yang konsisten dengan notebook & riwayat proyek:
1. `cv69` (Utama — Notebook Bagian 10.2–12):
   69 fitur Computer Vision (RGB/HSV/Lab + rasio pencahayaan, GLCM multi-sudut & anisotropi,
   arah tepi Sobel + entropi + Laplacian, LBP uniform, simetri kiri-kanan, grid spasial 3x3).
2. `legacy14` (Fallback — kompatibel dengan dataset_base.json 184 data):
   14 fitur (RGB mean/std/skew + 5 GLCM rata-rata 4 sudut pada resize box 256x256).
"""
from __future__ import annotations

import hashlib
import io
from functools import lru_cache
from typing import Dict, List

import cv2
import numpy as np
import scipy.sparse as sp
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

SCHEMA_69 = "cv69"
SCHEMA_NB14 = "nb14"
SCHEMA_14 = "legacy14"

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB per gambar
MAX_IMAGE_DIM = 8000
MAX_IMAGE_PIXELS = 64_000_000
ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

NB_14_NAMES: List[str] = [
    "mean_r", "mean_g", "mean_b",
    "std_r", "std_g", "std_b",
    "skew_r", "skew_g", "skew_b",
    "energy", "entropy", "contrast", "correlation", "homogeneity",
]

LEGACY_14_NAMES: List[str] = [
    "mean_R", "mean_G", "mean_B",
    "std_R", "std_G", "std_B",
    "skew_R", "skew_G", "skew_B",
    "energi", "entropy", "kontras", "korelasi", "homogenitas",
]


def compute_sha256(data: bytes) -> str:
    """Menghitung hash SHA-256 untuk deduplikasi gambar."""
    return hashlib.sha256(data).hexdigest()


def decode_image_bytes(data: bytes, max_bytes: int = MAX_UPLOAD_BYTES) -> np.ndarray:
    """
    Memvalidasi dan mendekode bytes gambar menjadi array OpenCV BGR (uint8).
    Menangani orientasi EXIF (penting untuk kamera HP) dan mencegah decompression bomb.
    """
    if not data:
        raise ValueError("Data gambar kosong.")
    if len(data) > max_bytes:
        raise ValueError(f"Ukuran gambar melebihi batas maksimal ({max_bytes // (1024 * 1024)} MB).")

    try:
        with Image.open(io.BytesIO(data)) as pil_img:
            pil_img.verify()
        with Image.open(io.BytesIO(data)) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img)
            w, h = pil_img.size
            if w <= 0 or h <= 0 or w > MAX_IMAGE_DIM or h > MAX_IMAGE_DIM:
                raise ValueError(f"Dimensi gambar tidak valid ({w}x{h}).")
            rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("File bukan gambar yang valid atau rusak.") from exc

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def encode_thumbnail_jpeg(img_bgr: np.ndarray, max_side: int = 640, quality: int = 82) -> bytes:
    """
    Mengonversi gambar BGR menjadi JPEG bersih (tanpa EXIF/payload tambahan)
    dan mengecilkan ukuran agar ringan saat ditampilkan di panel Admin.
    """
    h, w = img_bgr.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w, 1)))
    if scale < 1.0:
        resized = cv2.resize(
            img_bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = img_bgr

    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("Gagal mengonversi thumbnail ke JPEG.")
    return buf.tobytes()


# ------------------------------------------------------------------ Skema 69 Fitur (Notebook 10.2)
def extract_features_69(img_bgr: np.ndarray) -> Dict[str, float]:
    """Ekstraksi 69 fitur Computer Vision identik dengan notebook bagian 10.2."""
    img = cv2.resize(img_bgr, (256, 256), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float64)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float64)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float64)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    eps = 1e-6
    feats: Dict[str, float] = {}

    # 1. Statistik RGB, HSV, Lab + rasio/selisih tahan pencahayaan
    for i, ch in enumerate(["r", "g", "b"]):
        p = rgb[:, :, i].ravel()
        feats[f"mean_{ch}"] = float(p.mean())
        feats[f"std_{ch}"] = float(p.std())
        feats[f"skew_{ch}"] = float(np.nan_to_num(skew(p)))
    feats["std_gb"] = feats["std_g"] - feats["std_b"]
    feats["std_b_over_g"] = feats["std_b"] / (feats["std_g"] + eps)
    feats["std_b_over_r"] = feats["std_b"] / (feats["std_r"] + eps)

    for i, ch in enumerate(["h", "s", "v"]):
        p = hsv[:, :, i].ravel()
        feats[f"hsv_mean_{ch}"] = float(p.mean())
        feats[f"hsv_std_{ch}"] = float(p.std())

    for i, ch in enumerate(["l", "a", "b_lab"]):
        p = lab[:, :, i].ravel()
        feats[f"lab_mean_{ch}"] = float(p.mean())
        feats[f"lab_std_{ch}"] = float(p.std())

    # 2. GLCM Multi-Sudut (0, 45, 90, 135 derajat) & Anisotropi
    gray_q = (gray // 4).astype(np.uint8)
    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    glcm = graycomatrix(
        gray_q, distances=[1, 3], angles=angles, levels=64, symmetric=True, normed=True
    )
    for prop in ["contrast", "homogeneity", "energy", "correlation"]:
        vals = graycoprops(glcm, prop)
        feats[f"glcm_{prop}_mean"] = float(vals.mean())
        feats[f"glcm_{prop}_std"] = float(vals.std())
        feats[f"glcm_{prop}_aniso"] = float(
            (vals[:, 0].mean() + vals[:, 2].mean()) - (vals[:, 1].mean() + vals[:, 3].mean())
        )

    # 3. Arah Tepi / Edge Orientation Entropy (Sobel) & Laplacian
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) + np.pi) % np.pi
    hist, _ = np.histogram(ang, bins=18, range=(0, np.pi), weights=mag)
    hp = hist / (hist.sum() + eps)
    feats["edge_orient_entropy"] = float(-np.sum(hp[hp > 0] * np.log2(hp[hp > 0])))
    feats["edge_hv_ratio"] = float((hist[0] + hist[9] + hist[-1]) / (hist.sum() + eps))
    feats["edge_density"] = float((mag > np.percentile(mag, 85)).mean())
    feats["laplacian_var"] = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # 4. Local Binary Patterns (LBP uniform)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)
    for k in range(10):
        feats[f"lbp_{k}"] = float(np.nan_to_num(lbp_hist[k]))

    # 5. Grid Spasial 3x3 & Simetri Kiri-Kanan
    g_float = gray.astype(np.float64)
    feats["lr_symmetry_diff"] = float(np.mean(np.abs(g_float[:, :128] - np.fliplr(g_float[:, 128:]))))
    for r in range(3):
        for c in range(3):
            patch = g_float[r * 85 : (r + 1) * 85, c * 85 : (c + 1) * 85]
            feats[f"grid_std_{r}_{c}"] = float(patch.std())
            feats[f"grid_edge_{r}_{c}"] = float(mag[r * 85 : (r + 1) * 85, c * 85 : (c + 1) * 85].mean())

    return feats


CV_69_NAMES: List[str] = list(
    extract_features_69(np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)).keys()
)


# ------------------------------------------------------------------ Skema 14 Fitur (Kompatibel dataset_base.json)
@lru_cache(maxsize=64)
def _box_weights(src_len: int, dst_len: int = 256) -> sp.csr_matrix:
    rows, cols, vals = [], [], []
    for i in range(dst_len):
        s, e = i * src_len / dst_len, (i + 1) * src_len / dst_len
        for j in range(int(s), min(int(np.ceil(e)), src_len)):
            rows.append(i)
            cols.append(j)
            vals.append((min(e, j + 1) - max(s, j)) / (e - s))
    return sp.csr_matrix((vals, (rows, cols)), shape=(dst_len, src_len))


def extract_features_14(img_bgr: np.ndarray) -> Dict[str, float]:
    """
    Ekstraksi 14 fitur identik dengan pembuat dataset_base.json (box-resize 256x256 + GLCM 4 sudut).
    Digunakan sebagai fallback otomatis saat dataset 69 fitur belum di-upload.
    """
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float64)
    h, w, _ = rgb.shape
    s = 256
    t = (_box_weights(w, s) @ rgb.transpose(1, 0, 2).reshape(w, -1)).reshape(s, h, 3).transpose(1, 0, 2)
    t = (_box_weights(h, s) @ t.reshape(h, -1)).reshape(s, s, 3)

    ch = t.reshape(-1, 3)
    means = ch.mean(axis=0)
    stds = ch.std(axis=0)
    skews = np.nan_to_num(skew(ch, axis=0))

    gray = np.floor(0.299 * t[..., 0] + 0.587 * t[..., 1] + 0.114 * t[..., 2] + 0.5).astype(np.uint8)
    glcm = graycomatrix(
        gray, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], 256, symmetric=True, normed=True
    )
    entropies = []
    for k in range(4):
        p = glcm[:, :, 0, k]
        p = p[p > 0]
        entropies.append(float(-(p * np.log2(p)).sum()))

    def _gp(prop: str) -> float:
        return float(np.nan_to_num(graycoprops(glcm, prop).mean()))

    values = [
        float(means[0]), float(means[1]), float(means[2]),
        float(stds[0]), float(stds[1]), float(stds[2]),
        float(skews[0]), float(skews[1]), float(skews[2]),
        _gp("energy"), float(np.mean(entropies)), _gp("contrast"), _gp("correlation"), _gp("homogeneity"),
    ]
    return dict(zip(LEGACY_14_NAMES, values))


# ------------------------------------------------------------------ Skema 14 Fitur Notebook (Bagian 4–5: dataset_sepatu_dengan_id.csv)
def extract_features_nb14(img_bgr: np.ndarray) -> Dict[str, float]:
    """
    Ekstraksi 14 fitur identik dengan Notebook Bagian 4 (dataset_sepatu_dengan_id.csv):
    Mean/Std/Skew per channel RGB + GLCM grayscale (distance=1, angle=0, 256 level).
    """
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float64)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    feats: Dict[str, float] = {}

    for i, ch in enumerate(["r", "g", "b"]):
        pix = rgb[:, :, i].ravel()
        feats[f"mean_{ch}"] = float(pix.mean())
    for i, ch in enumerate(["r", "g", "b"]):
        feats[f"std_{ch}"] = float(rgb[:, :, i].std())
    for i, ch in enumerate(["r", "g", "b"]):
        feats[f"skew_{ch}"] = float(np.nan_to_num(skew(rgb[:, :, i].ravel())))

    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    p = glcm[:, :, 0, 0]
    p_pos = p[p > 0]
    feats["energy"] = float(np.nan_to_num(graycoprops(glcm, "energy")[0, 0]))
    feats["entropy"] = float(-np.sum(p_pos * np.log2(p_pos))) if p_pos.size else 0.0
    feats["contrast"] = float(np.nan_to_num(graycoprops(glcm, "contrast")[0, 0]))
    feats["correlation"] = float(np.nan_to_num(graycoprops(glcm, "correlation")[0, 0]))
    feats["homogeneity"] = float(np.nan_to_num(graycoprops(glcm, "homogeneity")[0, 0]))
    return feats


def get_feature_names(schema: str) -> List[str]:
    """Mengembalikan urutan kolom fitur untuk skema aktif."""
    if schema == SCHEMA_69:
        return list(CV_69_NAMES)
    if schema == SCHEMA_NB14:
        return list(NB_14_NAMES)
    if schema == SCHEMA_14:
        return list(LEGACY_14_NAMES)
    raise ValueError(f"Skema fitur tidak dikenal: {schema}")


def extract_feature_vector(img_bgr: np.ndarray, schema: str) -> List[float]:
    """Mengekstrak vektor fitur terurut sesuai skema aktif."""
    if schema == SCHEMA_69:
        d = extract_features_69(img_bgr)
        return [float(np.nan_to_num(d[name])) for name in CV_69_NAMES]
    if schema == SCHEMA_NB14:
        d = extract_features_nb14(img_bgr)
        return [float(np.nan_to_num(d[name])) for name in NB_14_NAMES]
    if schema == SCHEMA_14:
        d = extract_features_14(img_bgr)
        return [float(np.nan_to_num(d[name])) for name in LEGACY_14_NAMES]
    raise ValueError(f"Skema fitur tidak dikenal: {schema}")
