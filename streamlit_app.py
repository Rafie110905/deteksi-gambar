"""
Streamlit - Deteksi RAPI / BERANTAKAN (SVM RBF C=5, 69 fitur, sesuai notebook)
Jalankan:  pip install streamlit -r requirements.txt  &&  streamlit run streamlit_app.py
Butuh dataset_sepatu_fitur_lengkap.csv (hasil notebook 10.3) di folder yang sama.
"""
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

st.set_page_config(page_title="Deteksi Rapi / Berantakan", page_icon="🧹")
CSV = "dataset_sepatu_fitur_lengkap.csv"
C = 5.0


# ---------------------------------------------------------------- fitur (identik dengan notebook 10.2)
def extract(img_bgr):
    img = cv2.resize(img_bgr, (256, 256), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float64)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float64)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float64)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    eps = 1e-6
    f = {}

    for i, ch in enumerate(["r", "g", "b"]):
        p = rgb[:, :, i].ravel()
        f[f"mean_{ch}"], f[f"std_{ch}"], f[f"skew_{ch}"] = p.mean(), p.std(), skew(p)
    f["std_gb"] = f["std_g"] - f["std_b"]
    f["std_b_over_g"] = f["std_b"] / (f["std_g"] + eps)
    f["std_b_over_r"] = f["std_b"] / (f["std_r"] + eps)
    for i, ch in enumerate(["h", "s", "v"]):
        p = hsv[:, :, i].ravel(); f[f"hsv_mean_{ch}"], f[f"hsv_std_{ch}"] = p.mean(), p.std()
    for i, ch in enumerate(["l", "a", "b_lab"]):
        p = lab[:, :, i].ravel(); f[f"lab_mean_{ch}"], f[f"lab_std_{ch}"] = p.mean(), p.std()

    gq = (gray // 4).astype(np.uint8)
    G = graycomatrix(gq, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                     levels=64, symmetric=True, normed=True)
    for prop in ["contrast", "homogeneity", "energy", "correlation"]:
        v = graycoprops(G, prop)
        f[f"glcm_{prop}_mean"], f[f"glcm_{prop}_std"] = v.mean(), v.std()
        f[f"glcm_{prop}_aniso"] = (v[:, 0].mean() + v[:, 2].mean()) - (v[:, 1].mean() + v[:, 3].mean())

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) + np.pi) % np.pi
    hist, _ = np.histogram(ang, bins=18, range=(0, np.pi), weights=mag)
    hp = hist / (hist.sum() + eps)
    f["edge_orient_entropy"] = -np.sum(hp[hp > 0] * np.log2(hp[hp > 0]))
    f["edge_hv_ratio"] = (hist[0] + hist[9] + hist[-1]) / (hist.sum() + eps)
    f["edge_density"] = (mag > np.percentile(mag, 85)).mean()
    f["laplacian_var"] = cv2.Laplacian(gray, cv2.CV_64F).var()

    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lh, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)
    for k in range(10): f[f"lbp_{k}"] = lh[k]

    g = gray.astype(np.float64)
    f["lr_symmetry_diff"] = np.mean(np.abs(g[:, :128] - np.fliplr(g[:, 128:])))
    for r in range(3):
        for c in range(3):
            f[f"grid_std_{r}_{c}"] = g[r * 85:(r + 1) * 85, c * 85:(c + 1) * 85].std()
            f[f"grid_edge_{r}_{c}"] = mag[r * 85:(r + 1) * 85, c * 85:(c + 1) * 85].mean()
    return f


NAMES = list(extract(np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)))


def feat(img_bgr):
    d = extract(img_bgr)
    return [float(np.nan_to_num(d[n])) for n in NAMES]


# ---------------------------------------------------------------- data & model (di-cache)
@st.cache_data
def load_data():
    df = pd.read_csv(CSV)
    return df[NAMES].fillna(0).values, (df["label"].str.lower() == "berantakan").astype(int).values


@st.cache_resource                      # dilatih sekali saja, bukan tiap klik
def get_model():
    X, y = load_data()
    return make_pipeline(StandardScaler(), SVC(C=C, kernel="rbf", gamma="scale", probability=True, random_state=42)).fit(X, y)


@st.cache_data(show_spinner="Menghitung LOO-CV...")
def cv_report():
    X, y = load_data()
    pr = cross_val_predict(make_pipeline(StandardScaler(), SVC(C=C, kernel="rbf", gamma="scale", random_state=42)),
                           X, y, cv=LeaveOneOut())
    return float((pr == y).mean()), confusion_matrix(y, pr)


def predict(img_bgr):
    return float(get_model().predict_proba([feat(img_bgr)])[0][1])        # peluang berantakan


def decode(data: bytes):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None: raise ValueError("gambar tidak valid")
    return img


# ---------------------------------------------------------------- UI
st.title("🧹 Deteksi Rapi / Berantakan")
try:
    load_data()
except FileNotFoundError:
    st.error(f"File {CSV} tidak ditemukan. Taruh hasil notebook 10.3 di folder yang sama dengan streamlit_app.py.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["📷 Kamera", "🖼️ Upload", "📊 Evaluasi"])


def show(img_bgr):
    p = predict(img_bgr)
    berantakan = p >= 0.5
    conf = p if berantakan else 1 - p
    (st.error if berantakan else st.success)(f"**{'BERANTAKAN' if berantakan else 'RAPI'}** - keyakinan {conf:.0%}")
    st.progress(float(conf))
    st.caption(f"rapi {1 - p:.0%} | berantakan {p:.0%}")


with tab1:
    shot = st.camera_input("Ambil foto sepatu")
    if shot: show(decode(shot.getvalue()))

with tab2:
    up = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if up:
        img = decode(up.getvalue())
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)
        show(img)

with tab3:
    X, y = load_data()
    st.write(f"Data: **{len(y)}** gambar | rapi {(y == 0).sum()} | berantakan {(y == 1).sum()} | fitur {X.shape[1]}")
    st.caption("Model: StandardScaler + SVM RBF (C=5). LOO-CV butuh beberapa detik, dihitung hanya saat tombol ditekan.")
    if st.button("Hitung akurasi LOO-CV"):
        acc, cm = cv_report()
        st.metric("Akurasi LOO-CV", f"{acc:.1%}")
        st.dataframe(pd.DataFrame(cm, index=["Aktual rapi", "Aktual berantakan"], columns=["Pred rapi", "Pred berantakan"]))
