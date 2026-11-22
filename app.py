"""
Deteksi RAPI / BERANTAKAN - Flask (kamera realtime, upload, panel admin)
Disesuaikan dengan notebook: 69 fitur CV (RGB/HSV/Lab, GLCM multi-sudut, arah tepi, LBP, grid 3x3)
+ StandardScaler + SVM RBF (C=5), dievaluasi dengan LOO-CV (anti-overfitting).

Jalankan:  pip install -r requirements.txt  &&  python app.py   ->  http://localhost:5000
Admin   :  /admin   (password awal: admin123, atau set env ADMIN_PASSWORD)

Dataset awal (pilih salah satu, taruh di folder yang sama):
  - dataset_sepatu_fitur_lengkap.csv   <- hasil notebook bagian 10.3 (langsung dipakai)
  - dataset_base.json                  <- format internal (14 fitur versi lama TIDAK kompatibel)
Kamera hanya jalan di HTTPS atau localhost.
"""
import csv, io, json, os, secrets, time, warnings
from functools import wraps

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, redirect, render_template_string, request, session
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from werkzeug.security import check_password_hash, generate_password_hash

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")   # SVC(probability=True) deprecated di sklearn >=1.9

D = os.path.dirname(os.path.abspath(__file__))
P = lambda f: os.path.join(D, f)
LAB = ["rapi", "berantakan"]                 # indeks 0 = rapi, 1 = berantakan (peluang = berantakan)


# ------------------------------------------------------------------ fitur (identik dengan notebook 10.2)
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


# urutan nama fitur diambil langsung dari extract() supaya selalu sama dengan CSV notebook (69 fitur)
NAMES = list(extract(np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)))
NF = len(NAMES)
CI, EI = 2 + NAMES.index("glcm_contrast_mean"), 2 + NAMES.index("edge_orient_entropy")


def decode(data):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)   # sama seperti cv2.imread di notebook
    if img is None: raise ValueError("gambar tidak valid")
    return img


def feat(img):
    d = extract(img)
    return [float(np.nan_to_num(d[n])) for n in NAMES]        # NaN -> 0 (seperti fillna(0) di notebook)


# ------------------------------------------------------------------ penyimpanan
def load(f, default):
    try:
        with open(P(f)) as fh: return json.load(fh)
    except Exception: return default


def save(f, obj):
    with open(P(f), "w") as fh: json.dump(obj, fh)


def valid(rows): return bool(rows) and all(len(r) == 2 + NF for r in rows)


def from_csv(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        if not set(NAMES) <= set(rd.fieldnames or []): return []
        for d in rd:
            lab = {"rapi": 0, "berantakan": 1}.get(str(d.get("label", "")).strip().lower())
            if lab is None: continue
            rows.append([lab, d.get("id_gambar") or "-", *[float(np.nan_to_num(float(d[n] or 0))) for n in NAMES]])
    return rows


def base_rows():
    rows = load("dataset_base.json", [])
    if valid(rows): return rows
    if os.path.exists(P("dataset_sepatu_fitur_lengkap.csv")):
        return from_csv(P("dataset_sepatu_fitur_lengkap.csv"))
    return []


DS = load("dataset.json", [])                 # [label, nama, 69 fitur]
if not valid(DS):                             # dataset lama (14 fitur) / kosong -> ganti dataset dasar
    DS = base_rows(); save("dataset.json", DS)
if not DS:
    print("PERINGATAN: dataset kosong. Taruh dataset_sepatu_fitur_lengkap.csv (hasil notebook) di folder app.")
LOG = load("log.json", [])
CFG = load("config.json", {})
CFG.setdefault("C", 5.0)                      # C terbaik dari notebook (LOO-CV 86%)
CFG.setdefault("secret", secrets.token_hex(16))
CFG.setdefault("pw", generate_password_hash(os.environ.get("ADMIN_PASSWORD", "admin123")))
save("config.json", CFG)
MODEL, CVRES = None, None


def make(proba=False):
    kw = {"probability": True} if proba else {}     # CV cukup predict() (sama dengan notebook); proba hanya untuk model final
    return make_pipeline(StandardScaler(), SVC(C=CFG["C"], kernel="rbf", gamma="scale", random_state=42, **kw))


def train():
    global MODEL, CVRES
    save("dataset.json", DS)
    CVRES = None
    y = np.array([r[0] for r in DS])
    if len(y) == 0 or np.bincount(y, minlength=2).min() < 5: MODEL = None; return   # Platt scaling butuh >=5/kelas
    MODEL = make(True).fit(np.array([r[2:] for r in DS]), y)


def prob(f): return float(MODEL.predict_proba([f])[0][1])     # peluang berantakan


def cv_report():
    """Validasi silang (LOO bila data <=300, selain itu 10-fold) + akurasi latih untuk mengukur overfitting."""
    global CVRES
    if CVRES is None:
        X, y = np.array([r[2:] for r in DS]), np.array([r[0] for r in DS])
        if len(y) >= 10 and np.bincount(y, minlength=2).min() >= 5:
            loo = len(y) <= 300
            pr = cross_val_predict(make(), X, y, cv=LeaveOneOut() if loo else StratifiedKFold(10, shuffle=True, random_state=42))
            tr = make().fit(X, y).predict(X)
            CVRES = {"acc": float((pr == y).mean() * 100), "train": float((tr == y).mean() * 100),
                     "cm": confusion_matrix(y, pr).tolist(), "how": "LOO-CV" if loo else "10-fold CV"}
        else:
            CVRES = {}
    return CVRES


train()
app = Flask(__name__)
app.secret_key = CFG["secret"]
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024

# ------------------------------------------------------------------ halaman publik
PUB = """<!doctype html><html lang=id><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Deteksi Rapi / Berantakan</title><style>
body{font:15px system-ui;margin:0;background:#f6f7f9;color:#1b1f24}header{padding:12px 16px;background:#fff;border-bottom:1px solid #dde1e7;display:flex}header b{flex:1}
main{max-width:760px;margin:16px auto;padding:0 16px}.c{background:#fff;border:1px solid #dde1e7;border-radius:12px;padding:16px}
button{font:inherit;padding:8px 12px;border-radius:8px;border:1px solid #ccd;background:#fff;cursor:pointer}.p{background:#3b6ef5;color:#fff;border-color:#3b6ef5}
video,img{width:100%;max-height:60vh;background:#000;border-radius:10px;object-fit:contain;margin-top:12px}.h{display:none}
#r{font-size:28px;font-weight:700;margin:12px 0 4px}#b{height:12px;border-radius:6px;background:#dde1e7;overflow:hidden}#b i{display:block;height:100%;width:0;transition:width .2s}.m{color:#6b7380;font-size:13px}
</style><header><b>🧹 Deteksi Rapi / Berantakan</b><a href=/admin>Admin</a></header><main><div class=c>
<button class=p id=bc>📷 Nyalakan kamera</button> <button id=bu>🖼️ Upload gambar</button> <button id=bl class=h>Catat hasil</button>
<input type=file id=fu accept="image/*" class=h><video id=v playsinline muted class=h></video><img id=pv class=h>
<div id=r>Belum ada gambar</div><div id=b><i id=bi></i></div><div class=m id=t>Kamera butuh HTTPS atau localhost.</div></div></main>
<script>
const $=i=>document.getElementById(i);let st=null,buf=[],lastBlob=null,run=false;
function show(p){const b=p>=.5,c=b?p:1-p,col=b?"#d9480f":"#1a9d57";$("r").textContent=b?"BERANTAKAN":"RAPI";$("r").style.color=col;
 $("bi").style.width=c*100+"%";$("bi").style.background=col;$("t").textContent=`Keyakinan ${(c*100).toFixed(0)}% | rapi ${((1-p)*100).toFixed(0)}% - berantakan ${(p*100).toFixed(0)}%`}
async function send(blob,log,name){const f=new FormData();f.append("img",blob,name||"frame.jpg");if(log)f.append("log","1");
 const r=await fetch("/api/predict",{method:"POST",body:f});if(!r.ok)throw 0;return (await r.json()).p}
async function loop(){if(!st)return;const v=$("v");
 if(v.videoWidth){const s=Math.min(1,480/v.videoWidth),c=document.createElement("canvas");c.width=v.videoWidth*s;c.height=v.videoHeight*s;c.getContext("2d").drawImage(v,0,0,c.width,c.height);
  lastBlob=await new Promise(r=>c.toBlob(r,"image/jpeg",.9));try{buf.push(await send(lastBlob,false));if(buf.length>5)buf.shift();show(buf.reduce((a,b)=>a+b)/buf.length);$("bl").classList.remove("h")}catch{$("t").textContent="Server tidak merespons"}}
 setTimeout(loop,300)}
$("bc").onclick=async()=>{if(st){st.getTracks().forEach(t=>t.stop());st=null;$("v").classList.add("h");$("bc").textContent="📷 Nyalakan kamera";return}
 try{st=await navigator.mediaDevices.getUserMedia({video:{facingMode:"environment"},audio:false})}catch(e){$("t").textContent="Kamera gagal: "+e.message;return}
 $("v").srcObject=st;await $("v").play();$("v").classList.remove("h");$("pv").classList.add("h");$("bc").textContent="⏹ Matikan kamera";buf=[];loop()};
$("bu").onclick=()=>$("fu").click();
$("fu").onchange=async e=>{const f=e.target.files[0];if(!f)return;if(st)$("bc").click();$("pv").src=URL.createObjectURL(f);$("pv").classList.remove("h");
 try{show(await send(f,true,f.name))}catch{$("t").textContent="Gagal memproses gambar"}e.target.value=""};
$("bl").onclick=async()=>{if(lastBlob){await send(lastBlob,true,"kamera.jpg");$("bl").textContent="Tercatat ✓";setTimeout(()=>$("bl").textContent="Catat hasil",1200)}};
</script></html>"""


@app.get("/")
def index(): return render_template_string(PUB)


@app.post("/api/predict")
def api_predict():
    f = request.files.get("img")
    if f is None or MODEL is None: abort(400)
    try:
        fe = feat(decode(f.read()))
    except Exception:
        abort(400)
    p = prob(fe)
    if request.form.get("log"):
        LOG.insert(0, {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "n": f.filename or "-", "l": LAB[int(p >= .5)],
                       "c": round(max(p, 1 - p) * 100)})
        del LOG[1000:]; save("log.json", LOG)
    return jsonify(p=p, label=LAB[int(p >= .5)])


# ------------------------------------------------------------------ admin
ADM = """<!doctype html><html lang=id><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Admin</title><style>
body{font:14px system-ui;margin:0;background:#f6f7f9;color:#1b1f24}main{max-width:900px;margin:16px auto;padding:0 16px}.c{background:#fff;border:1px solid #dde1e7;border-radius:12px;padding:16px;margin-bottom:14px}
nav a{display:inline-block;padding:7px 12px;border:1px solid #ccd;border-radius:8px;background:#fff;color:inherit;text-decoration:none;margin:0 4px 8px 0}nav a.on{background:#3b6ef5;color:#fff}
input,select,button{font:inherit;padding:7px 10px;border-radius:8px;border:1px solid #ccd}button{cursor:pointer;background:#fff}.p{background:#3b6ef5;color:#fff}.d{color:#c92a2a}
table{width:100%;border-collapse:collapse}td,th{padding:6px;border-bottom:1px solid #e3e6eb;text-align:left}.w{max-height:420px;overflow:auto}.g{display:flex;gap:10px;flex-wrap:wrap}.g div{border:1px solid #dde1e7;border-radius:10px;padding:10px;min-width:130px}.g b{display:block;font-size:22px}.m{color:#6b7380}
</style><main><h2>Panel Admin</h2>
{% if not ok %}<div class=c><form method=post action=/admin/login><input type=password name=pw placeholder="Password" autofocus> <button class=p>Masuk</button></form><p class=m>{{ msg }}</p></div>
{% else %}<nav>{% for k,v in tabs %}<a href="/admin?t={{k}}" class="{{'on' if k==t}}">{{v}}</a>{% endfor %}<a href=/admin/logout>Keluar</a></nav>
{% if msg %}<div class=c>{{ msg }}</div>{% endif %}<div class=c>
{% if t=='s' %}<div class=g><div><span class=m>Total data</span><b>{{n}}</b></div><div><span class=m>Rapi</span><b>{{n0}}</b></div><div><span class=m>Berantakan</span><b>{{n1}}</b></div><div><span class=m>Riwayat</span><b>{{nl}}</b></div></div>
<p class=m>Model: SVM RBF (C={{C}}) &middot; {{nf}} fitur &middot; StandardScaler</p>
{% if cv %}<h3>Akurasi {{cv.how}}: {{ '%.1f'|format(cv.acc) }}%</h3>
<p class=m>Akurasi data latih {{ '%.1f'|format(cv.train) }}% &rarr; selisih {{ '%.1f'|format(cv.train-cv.acc) }} poin (makin kecil, makin sedikit overfitting).</p>
<table><tr><th></th><th>Pred rapi</th><th>Pred berantakan</th></tr><tr><td>Aktual rapi</td><td>{{cv.cm[0][0]}}</td><td>{{cv.cm[0][1]}}</td></tr><tr><td>Aktual berantakan</td><td>{{cv.cm[1][0]}}</td><td>{{cv.cm[1][1]}}</td></tr></table>
{% else %}<p class=m>Validasi butuh minimal 10 data dan &ge;5 gambar per kelas.</p>{% endif %}
{% elif t=='d' %}<form method=post action=/admin/add enctype=multipart/form-data><input type=hidden name=csrf value="{{csrf}}"><select name=label><option value=0>Rapi</option><option value=1>Berantakan</option></select> <input type=file name=imgs accept="image/*" multiple required> <button class=p>Tambah</button></form>
<p><a href=/admin/export.csv>Ekspor CSV</a> | <form method=post action=/admin/reset style="display:inline" onsubmit="return confirm('Reset ke dataset awal?')"><input type=hidden name=csrf value="{{csrf}}"><button class=d>Reset dataset</button></form></p>
<div class=w><table><tr><th>#</th><th>Nama</th><th>Label</th><th>kontras GLCM</th><th>entropi tepi</th><th></th></tr>{% for r in ds %}<tr><td>{{loop.index}}</td><td>{{r[1]}}</td><td>{{lab[r[0]]}}</td><td>{{'%.2f'|format(r[ci])}}</td><td>{{'%.2f'|format(r[ei])}}</td><td><form method=post action="/admin/del/{{loop.index0}}"><input type=hidden name=csrf value="{{csrf}}"><button class=d>Hapus</button></form></td></tr>{% endfor %}</table></div>
{% elif t=='c' %}<form method=post action=/admin/c><input type=hidden name=csrf value="{{csrf}}">Parameter C (SVM) <input type=number name=c min=0.1 max=100 step=0.1 value="{{C}}" style="width:90px"> <button class=p>Simpan</button> <span class=m>C kecil = lebih sederhana (kurang overfit), C besar = lebih menempel ke data latih. Cek efeknya di tab Ringkasan.</span></form><hr>
<form method=post action=/admin/pw><input type=hidden name=csrf value="{{csrf}}"><input type=password name=pw placeholder="Password baru (min 6)"> <button>Ganti password</button></form>
{% else %}<p><a href=/admin/log.csv>Ekspor CSV</a> | <form method=post action=/admin/clearlog style="display:inline"><input type=hidden name=csrf value="{{csrf}}"><button class=d>Hapus semua</button></form></p>
<div class=w><table><tr><th>Waktu</th><th>Sumber</th><th>Hasil</th><th>Keyakinan</th></tr>{% for r in log %}<tr><td>{{r.t}}</td><td>{{r.n}}</td><td>{{r.l}}</td><td>{{r.c}}%</td></tr>{% else %}<tr><td colspan=4 class=m>Kosong</td></tr>{% endfor %}</table></div>{% endif %}
</div>{% endif %}</main></html>"""
TABS = [("s", "Ringkasan"), ("d", "Dataset"), ("c", "Pengaturan"), ("h", "Riwayat")]


def need_admin(fn):
    @wraps(fn)
    def w(*a, **k):
        if not session.get("adm"): return redirect("/admin")
        if request.method == "POST" and request.form.get("csrf") != session.get("csrf"): abort(403)
        return fn(*a, **k)
    return w


def page(t="s", msg=""):
    ok = bool(session.get("adm"))
    cv = cv_report() if ok and t == "s" and MODEL is not None else None
    n1 = sum(r[0] for r in DS)
    return render_template_string(ADM, ok=ok, msg=msg, t=t, tabs=TABS, ds=DS, lab=LAB, log=LOG, C=CFG["C"], nf=NF,
                                  n=len(DS), n1=n1, n0=len(DS) - n1, nl=len(LOG), cv=cv, ci=CI, ei=EI,
                                  csrf=session.get("csrf", ""))


@app.get("/admin")
def admin(): return page(request.args.get("t", "s"))


@app.post("/admin/login")
def login():
    time.sleep(0.7)                                           # perlambat tebak password
    if check_password_hash(CFG["pw"], request.form.get("pw", "")):
        session["adm"], session["csrf"] = True, secrets.token_hex(16)
        return redirect("/admin")
    return page(msg="Password salah.")


@app.get("/admin/logout")
def logout(): session.clear(); return redirect("/admin")


@app.post("/admin/add")
@need_admin
def add():
    lab, n = int(request.form["label"] == "1"), 0
    for f in request.files.getlist("imgs"):
        try:
            DS.append([lab, f.filename, *feat(decode(f.read()))]); n += 1
        except Exception: pass
    train(); return page("d", f"{n} gambar ditambahkan, model dilatih ulang.")


@app.post("/admin/del/<int:i>")
@need_admin
def delete(i):
    if 0 <= i < len(DS): DS.pop(i); train()
    return page("d", "Data dihapus.")


@app.post("/admin/reset")
@need_admin
def reset():
    rows = base_rows()
    if rows: DS[:] = rows
    train(); return page("d", "Dataset dikembalikan." if rows else "Dataset dasar tidak ditemukan.")


@app.post("/admin/c")
@need_admin
def setc():
    try: CFG["C"] = round(max(0.1, min(100.0, float(request.form.get("c", 5)))), 2)
    except ValueError: return page("c", "Nilai C tidak valid.")
    save("config.json", CFG); train()
    return page("c", "Nilai C disimpan, model dilatih ulang.")


@app.post("/admin/pw")
@need_admin
def setpw():
    p = request.form.get("pw", "")
    if len(p) < 6: return page("c", "Password minimal 6 karakter.")
    CFG["pw"] = generate_password_hash(p); save("config.json", CFG); return page("c", "Password diganti.")


@app.post("/admin/clearlog")
@need_admin
def clearlog(): LOG.clear(); save("log.json", LOG); return page("h", "Riwayat dihapus.")


def _csv(rows, head):
    o = io.StringIO(); w = csv.writer(o); w.writerow(head); w.writerows(rows); return o.getvalue()


@app.get("/admin/export.csv")
@need_admin
def export():                                   # format sama dengan dataset_sepatu_fitur_lengkap.csv (bisa dimuat ulang)
    return Response(_csv([[r[1], *r[2:], LAB[r[0]]] for r in DS], ["id_gambar"] + NAMES + ["label"]), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=dataset_sepatu_fitur_lengkap.csv"})


@app.get("/admin/log.csv")
@need_admin
def logcsv():
    return Response(_csv([[r["t"], r["n"], r["l"], r["c"]] for r in LOG], ["waktu", "sumber", "hasil", "keyakinan"]),
                    mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=riwayat.csv"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
