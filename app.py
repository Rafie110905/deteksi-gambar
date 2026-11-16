"""
Deteksi RAPI / BERANTAKAN - Flask (kamera realtime, upload, panel admin)
Jalankan:  pip install -r requirements.txt  &&  python app.py   ->  http://localhost:5000
Admin   :  /admin   (password awal: admin123, atau set env ADMIN_PASSWORD)
Butuh file dataset_base.json di folder yang sama (fitur dari zip rapi/berantakan).
Kamera hanya jalan di HTTPS atau localhost.
"""
import csv, io, json, os, secrets, shutil, time
from functools import lru_cache, wraps

import numpy as np
import scipy.sparse as sp
from flask import Flask, Response, abort, jsonify, redirect, render_template_string, request, session
from PIL import Image, ImageOps
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from werkzeug.security import check_password_hash, generate_password_hash

D = os.path.dirname(os.path.abspath(__file__))
P = lambda f: os.path.join(D, f)
S = 256
LAB = ["rapi", "berantakan"]
NAMES = ["mean_R", "mean_G", "mean_B", "std_R", "std_G", "std_B", "skew_R", "skew_G", "skew_B",
         "energi", "entropy", "kontras", "korelasi", "homogenitas"]


# ------------------------------------------------------------------ fitur (box-resize 256x256 + GLCM)
@lru_cache(maxsize=32)
def _W(n):
    r, c, v = [], [], []
    for i in range(S):
        s, e = i * n / S, (i + 1) * n / S
        for j in range(int(s), min(int(np.ceil(e)), n)):
            r.append(i); c.append(j); v.append((min(e, j + 1) - max(s, j)) / (e - s))
    return sp.csr_matrix((v, (r, c)), shape=(S, n))


def feat(im):
    a = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.float64)
    h, w, _ = a.shape
    t = (_W(w) @ a.transpose(1, 0, 2).reshape(w, -1)).reshape(S, h, 3).transpose(1, 0, 2)
    t = (_W(h) @ t.reshape(h, -1)).reshape(S, S, 3)
    ch = t.reshape(-1, 3)
    g = np.floor(0.299 * t[..., 0] + 0.587 * t[..., 1] + 0.114 * t[..., 2] + 0.5).astype(np.uint8)
    G = graycomatrix(g, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], 256, symmetric=True, normed=True)
    ent = []
    for k in range(4):
        p = G[:, :, 0, k]; p = p[p > 0]; ent.append(-(p * np.log2(p)).sum())
    gp = lambda x: float(graycoprops(G, x).mean())
    return [*map(float, ch.mean(0)), *map(float, ch.std(0)), *map(float, skew(ch, axis=0)),
            gp("energy"), float(np.mean(ent)), gp("contrast"), gp("correlation"), gp("homogeneity")]


# ------------------------------------------------------------------ penyimpanan
def load(f, default):
    try:
        with open(P(f)) as fh: return json.load(fh)
    except Exception: return default


def save(f, obj):
    with open(P(f), "w") as fh: json.dump(obj, fh)


if not os.path.exists(P("dataset.json")) and os.path.exists(P("dataset_base.json")):
    shutil.copy(P("dataset_base.json"), P("dataset.json"))
DS = load("dataset.json", [])            # [label, nama, 14 fitur]
LOG = load("log.json", [])
CFG = load("config.json", {})
CFG.setdefault("k", 5)
CFG.setdefault("secret", secrets.token_hex(16))
CFG.setdefault("pw", generate_password_hash(os.environ.get("ADMIN_PASSWORD", "admin123")))
save("config.json", CFG)
MODEL = None


def train():
    global MODEL
    save("dataset.json", DS)
    y = [r[0] for r in DS]
    if len(set(y)) < 2: MODEL = None; return
    MODEL = make_pipeline(StandardScaler(), KNeighborsClassifier(min(CFG["k"], len(DS)), weights="distance"))
    MODEL.fit([r[2:] for r in DS], y)


def prob(f): return float(MODEL.predict_proba([f])[0][1])     # peluang berantakan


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
 setTimeout(loop,150)}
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
        im = Image.open(f.stream); im.load(); im.draft("RGB", (2048, 2048))
        fe = feat(im)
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
{% if cv %}<h3>Akurasi 5-fold CV (k={{k}}): {{ '%.1f'|format(cv[0]) }}%</h3><table><tr><th></th><th>Pred rapi</th><th>Pred berantakan</th></tr><tr><td>Aktual rapi</td><td>{{cv[1][0][0]}}</td><td>{{cv[1][0][1]}}</td></tr><tr><td>Aktual berantakan</td><td>{{cv[1][1][0]}}</td><td>{{cv[1][1][1]}}</td></tr></table>{% endif %}
{% elif t=='d' %}<form method=post action=/admin/add enctype=multipart/form-data><input type=hidden name=csrf value="{{csrf}}"><select name=label><option value=0>Rapi</option><option value=1>Berantakan</option></select> <input type=file name=imgs accept="image/*" multiple required> <button class=p>Tambah</button></form>
<p><a href=/admin/export.csv>Ekspor CSV</a> | <form method=post action=/admin/reset style="display:inline" onsubmit="return confirm('Reset ke dataset awal?')"><input type=hidden name=csrf value="{{csrf}}"><button class=d>Reset dataset</button></form></p>
<div class=w><table><tr><th>#</th><th>Nama</th><th>Label</th><th>kontras</th><th>entropy</th><th></th></tr>{% for r in ds %}<tr><td>{{loop.index}}</td><td>{{r[1]}}</td><td>{{lab[r[0]]}}</td><td>{{'%.1f'|format(r[13])}}</td><td>{{'%.2f'|format(r[12])}}</td><td><form method=post action="/admin/del/{{loop.index0}}"><input type=hidden name=csrf value="{{csrf}}"><button class=d>Hapus</button></form></td></tr>{% endfor %}</table></div>
{% elif t=='c' %}<form method=post action=/admin/k><input type=hidden name=csrf value="{{csrf}}">Nilai k (KNN) <input type=number name=k min=1 max=25 value="{{k}}" style="width:80px"> <button class=p>Simpan</button></form><hr>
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
    cv = None
    if ok and t == "s" and MODEL is not None and len(DS) >= 10:
        X, y = np.array([r[2:] for r in DS]), np.array([r[0] for r in DS])
        m = make_pipeline(StandardScaler(), KNeighborsClassifier(CFG["k"], weights="distance"))
        pr = cross_val_predict(m, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=1))
        cv = (float((pr == y).mean() * 100), confusion_matrix(y, pr).tolist())
    n1 = sum(r[0] for r in DS)
    return render_template_string(ADM, ok=ok, msg=msg, t=t, tabs=TABS, ds=DS, lab=LAB, log=LOG, k=CFG["k"],
                                  n=len(DS), n1=n1, n0=len(DS) - n1, nl=len(LOG), cv=cv, csrf=session.get("csrf", ""))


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
            im = Image.open(f.stream); im.load(); DS.append([lab, f.filename, *feat(im)]); n += 1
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
    DS[:] = load("dataset_base.json", DS); train(); return page("d", "Dataset dikembalikan.")


@app.post("/admin/k")
@need_admin
def setk():
    CFG["k"] = max(1, min(25, int(request.form.get("k", 5)))); save("config.json", CFG); train()
    return page("c", "Nilai k disimpan.")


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
def export():
    return Response(_csv([[*r[2:], LAB[r[0]]] for r in DS], NAMES + ["label"]), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=fitur_lengkap.csv"})


@app.get("/admin/log.csv")
@need_admin
def logcsv():
    return Response(_csv([[r["t"], r["n"], r["l"], r["c"]] for r in LOG], ["waktu", "sumber", "hasil", "keyakinan"]),
                    mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=riwayat.csv"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)