# 👟 Deteksi Kerapian Sepatu (RAPI vs BERANTAKAN)

## 🌐 Website Jupyter Book

Website statis proyek dapat dibuka melalui:

**https://rafie110905.github.io/deteksi-gambar/**

Aplikasi web **Computer Vision & Machine Learning** berbasis **Streamlit** untuk mendeteksi apakah susunan sepatu **RAPI** atau **BERANTAKAN** langsung melalui **kamera belakang HP** (mode jepret maupun *live scan* real-time) atau unggah foto, lengkap dengan **Panel Admin terproteksi** untuk memantau riwayat klasifikasi, melihat foto yang dideteksi, mengevaluasi akurasi model, dan mengelola dataset latih.

> Dokumen ini ditulis agar siapa pun yang baru pertama kali membuka proyek ini dapat langsung memahami **apa proyek ini**, **bagaimana alurnya bekerja**, **bagaimana model ML-nya bekerja**, hingga **fungsi detail setiap file dan fungsi di dalam kode**.

---

## Daftar Isi

1. [Gambaran Umum Proyek](#1-gambaran-umum-proyek)
2. [Struktur Folder & Peta File](#2-struktur-folder--peta-file)
3. [Diagram Alur Kerja Sistem (End-to-End)](#3-diagram-alur-kerja-sistem-end-to-end)
4. [Cara Kerja Model Machine Learning & Skema Fitur](#4-cara-kerja-model-machine-learning--skema-fitur)
5. [Bedah Kode Lengkap Per File & Per Fungsi](#5-bedah-kode-lengkap-per-file--per-fungsi)
6. [Struktur Database SQLite & Penyimpanan Foto](#6-struktur-database-sqlite--penyimpanan-foto)
7. [Mekanisme Keamanan Aplikasi](#7-mekanisme-keamanan-aplikasi)
8. [Panduan Menjalankan, Akses Kamera HP, & Deploy](#8-panduan-menjalankan-akses-kamera-hp--deploy)
9. [Cara Upgrade ke Model Terbaik 69 Fitur (~86%)](#9-cara-upgrade-ke-model-terbaik-69-fitur-86)
10. [Pengujian Otomatis & Troubleshooting](#10-pengujian-otomatis--troubleshooting)

---

## 1. Gambaran Umum Proyek

### Tujuan Utama

Memungkinkan pengguna (misalnya lewat HP di depan rak sepatu) memindai kondisi sepatu secara cepat dan melihat hasil klasifikasi biner (**RAPI** / **BERANTAKAN**) beserta tingkat keyakinannya, sementara pihak Admin dapat memantau seluruh riwayat deteksi beserta bukti foto dan memperbarui dataset latih.

### Fitur Utama (Versi Streamlit — Utama)

- **📷 Mode Jepret Kamera Belakang HP**: Langsung membuka kamera belakang (`facingMode: "environment"`), ada tombol ganti kamera (Belakang ↔ Depan) dan tombol cadangan **Kamera Belakang Bawaan HP** (`capture="environment"`). Hasil langsung tampil dan otomatis tersimpan ke riwayat Admin.
- **🎥 Mode Live Scan Real-Time**: Streaming kamera via WebRTC (`streamlit-webrtc`) dengan default kamera belakang, menampilkan status `RAPI` / `BERANTAKAN` secara langsung (*live overlay*) di atas video, dilengkapi *moving average* 5 frame agar stabil, tombol **Simpan / Catat Hasil Sekarang**, serta opsi **Auto-simpan berkala**.
- **🖼️ Mode Upload Gambar**: Unggah foto sepatu (`JPG`, `JPEG`, `PNG`, `BMP`, `WEBP`) dari galeri HP/komputer untuk klasifikasi instan.
- **🛡️ Panel Admin Terproteksi Login**:
  - **Ringkasan & Evaluasi Model**: Status skema aktif, KPI dataset & scan, evaluasi validasi silang (**LOO-CV** / 10-Fold CV), *overfitting gap*, *confusion matrix*, dan *classification report*.
  - **History & Foto Deteksi**: Melihat seluruh riwayat klasifikasi beserta thumbnail foto yang dideteksi, filter berdasarkan hasil/sumber, pencarian, hapus per item/semua, dan **Export CSV**.
  - **Kelola Dataset**: Tambah gambar latih baru (otomatis retrain), hapus baris, reset dataset, export CSV, serta **Upgrade 1-klik ke 69 Fitur** melalui upload `dataset_sepatu_fitur_lengkap.csv` atau arsip `.zip` berisi folder `rapi/` & `berantakan/`.
  - **Pengaturan & Keamanan**: Ubah hyperparameter `C` pada SVM RBF dan ganti password Admin.

### Ringkasan Versi dalam Repository

| Komponen | File | Peran |
| --- | --- | --- |
| **Aplikasi Utama (Streamlit)** | `streamlit_app.py` + `core/` + `ui/` | Aplikasi modular utama untuk HP & desktop (Scanner + Live Scan + Admin + SQLite + penyimpanan foto). |
| **Notebook Riset & Eksperimen** | `Klasifikasi_Biner_Citra_Sepatu_Rapih_&_Berantakan.ipynb` | Sumber riset ekstraksi fitur (14 fitur & 69 fitur), pembandingan 7 model ML, dan evaluasi LOO-CV. |
| **Aplikasi Legacy (Flask)** | `app.py` | Versi prototipe web Flask sebelumnya (tetap dipertahankan tanpa perubahan). |

---

## 2. Struktur Folder & Peta File

```text
deteksi-gambar/
├── streamlit_app.py                 # Entrypoint utama aplikasi Streamlit (navigasi & cache)
├── requirements.txt                 # Daftar pustaka Python yang diperlukan
├── .gitignore                       # Mengecualikan .venv/, data/, __pycache__, secrets
├── .streamlit/
│   └── config.toml                  # Konfigurasi tema UI, maxUploadSize=200 MB, headless
│
├── core/                            # Lapisan inti bisnis, ML, penyimpanan, & keamanan
│   ├── __init__.py
│   ├── features.py                  # Validasi gambar + ekstraksi fitur (cv69, nb14, legacy14)
│   ├── model.py                     # Pipeline StandardScaler + SVM RBF & evaluasi LOO-CV
│   ├── storage.py                   # Database SQLite, penyimpanan thumbnail, & manajemen dataset
│   └── auth.py                      # Login Admin, hash password, token sesi, & rate-limit
│
├── ui/                              # Lapisan antarmuka pengguna (Streamlit UI)
│   ├── __init__.py
│   ├── styles.py                    # CSS responsif mobile-first & kartu hasil klasifikasi
│   ├── sound.py                     # Notifikasi suara (Opsi 2 Lonceng Bandara + MP3 ElevenLabs)
│   ├── camera_capture.py            # Komponen kamera jepret khusus (default kamera belakang HP)
│   ├── scanner.py                   # Halaman Scanner (Jepret, Live Scan WebRTC, Upload + Notif Suara)
│   └── admin.py                     # Halaman Panel Admin (Login + Live Monitor Suara + 4 tab manajemen)
│
├── assets/
│   └── audio/
│       ├── rapi.mp3                 # Audio ucapan ElevenLabs untuk kondisi RAPI
│       └── berantakan.mp3           # Audio ucapan ElevenLabs untuk kondisi BERANTAKAN
│
├── tests/
│   └── test_security_and_logic.py   # Suite pengujian otomatis (ML + logika + pen-test keamanan)
│
├── docs/
│   └── implementations/
│       └── streamlit-deteksi-sepatu.md  # Catatan teknis riwayat implementasi
│
├── data/                            # Dibuat otomatis saat runtime (diabaikan oleh git)
│   ├── app.db                       # Database SQLite (settings, scan_history, dataset_rows)
│   └── captures/                    # Thumbnail JPEG bersih hasil scan pengguna (nama UUID)
│
├── dataset_sepatu_dengan_id.csv     # Dataset 14 fitur resmi Notebook Bagian 5 (194 gambar)
├── dataset_base.json                # Dataset fallback 14 fitur versi awal (184 gambar)
├── dataset.json                     # File dataset milik versi Flask (app.py)
├── config.json                      # Konfigurasi awal (berisi hash password bawaan)
├── log.json                         # Riwayat lama dari versi Flask (dimigrasi otomatis sekali)
├── app.py                           # Versi web Flask legacy
├── Klasifikasi_Biner_Citra_Sepatu_Rapih_&_Berantakan.ipynb  # Notebook eksperimen Colab
├── alur_deteksi_rapi.md             # Catatan alur lama khusus versi Flask
└── dokumentasi.md                   # Salinan kode berkomentar versi Flask
```

---

## 3. Diagram Alur Kerja Sistem (End-to-End)

### 3.1 Alur Startup & Pemilihan Skema Dataset Otomatis

Saat aplikasi pertama kali dijalankan (`streamlit run streamlit_app.py`), sistem otomatis memilih dataset terbaik yang tersedia di folder:

```mermaid
flowchart TD
    A["streamlit_app.py dijalankan"] --> B["get_storage() → inisialisasi StorageManager"]
    B --> C["Buat data/app.db & data/captures/"]
    C --> D{"Cek dataset di SQLite / folder proyek"}
    D -- "Prioritas 1: ada dataset_sepatu_fitur_lengkap.csv" --> E["Aktifkan skema cv69 (69 fitur — Notebook 10.3)"]
    D -- "Prioritas 2: ada dataset_sepatu_dengan_id.csv" --> F["Aktifkan skema nb14 (14 fitur — Notebook 5, 194 data)"]
    D -- "Prioritas 3: hanya ada dataset_base.json" --> G["Aktifkan skema legacy14 (14 fitur fallback, 184 data)"]
    E --> H["get_classifier() latih StandardScaler + SVM RBF (di-cache)"]
    F --> H
    G --> H
    H --> I["Siap melayani halaman Scanner & Panel Admin"]
```

### 3.2 Alur Scan Pengguna (Jepret / Live Scan / Upload)

```mermaid
flowchart LR
    U["Pengguna (HP / Laptop)"] --> M1["Tab 1: Jepret Kamera\n(ui/camera_capture.py)"]
    U --> M2["Tab 2: Live Scan WebRTC\n(LiveShoeProcessor)"]
    U --> M3["Tab 3: Upload Gambar\n(st.file_uploader)"]

    M1 --> DEC["decode_image_bytes()\nValidasi ukuran & EXIF"]
    M3 --> DEC
    M2 --> INF2["Inferensi throttled (~2 FPS)\n+ Moving Average 5 frame\n+ Overlay HUD di video"]

    DEC --> EXT["extract_feature_vector(img, active_schema)"]
    INF2 --> EXT
    EXT --> SVM["ShoeClassifier.predict_vector()\nStandardScaler → SVM RBF"]
    SVM --> RES["PredictionResult\n(label, prob_rapi, prob_berantakan, confidence)"]

    RES --> UI["render_verdict_card()\nTampilkan RAPI / BERANTAKAN"]
    RES --> SAVE["storage.record_scan()\nSimpan metadata ke SQLite\n+ thumbnail JPEG bersih ke data/captures/"]
```

### 3.3 Alur Panel Admin (Otorisasi & Pengelolaan)

```mermaid
flowchart TD
    A["Buka Menu Admin"] --> B{"verify_admin_token()\nSesi valid?"}
    B -- "Tidak" --> C["Tampilkan Form Login\n(_render_login_gate)"]
    C --> D["login_admin()\nCek rate-limit + hash password"]
    D -- "Gagal" --> C
    D -- "Berhasil" --> E["Simpan token sesi server-side\n(TTL 8 jam)"]
    E --> F["Panel Admin (4 Tab)"]
    B -- "Ya" --> F

    F --> T1["Tab 1: Ringkasan & Evaluasi\nevaluate_model_cv() → LOO-CV & Confusion Matrix"]
    F --> T2["Tab 2: History & Foto\nlist_history(), read_capture_bytes(), export/hapus"]
    F --> T3["Tab 3: Kelola Dataset\nUpload CSV 69 / ZIP 69 / Gambar Baru → bump dataset_version → Retrain otomatis"]
    F --> T4["Tab 4: Pengaturan\nset_svm_c() / change_password()"]
```

### 3.4 Ringkasan Peta Pemanggilan Fungsi Utama

| Alur | Urutan Pemanggilan Fungsi |
| --- | --- |
| **Start Aplikasi** | `streamlit_app.main()` → `get_storage()` → `StorageManager.__init__()` → `_bootstrap_initial_data()` → `get_classifier()` → `ShoeClassifier.fit()` |
| **Jepret Kamera** | `render_scanner_page()` → `render_rear_camera_capture()` → `_decode_data_url()` → `_process_and_save_once()` → `decode_image_bytes()` → `ShoeClassifier.predict_image()` → `extract_feature_vector()` → `StorageManager.record_scan()` → `render_verdict_card()` |
| **Live Scan** | `webrtc_streamer(LiveShoeProcessor)` → `LiveShoeProcessor.recv()` → `ShoeClassifier.predict_image()` → smoothing 5 frame → `_draw_overlay()` → (tombol simpan / auto-simpan) `StorageManager.record_scan()` |
| **Upload Gambar** | `st.file_uploader()` → `_process_and_save_once()` → `decode_image_bytes()` → `ShoeClassifier.predict_image()` → `StorageManager.record_scan()` → `render_verdict_card()` |
| **Login Admin** | `_render_login_gate()` → `login_admin()` → `verify_password()` → simpan token di `_ACTIVE_SESSIONS` & `st.session_state["admin_token"]` |
| **Lihat History & Foto** | `_render_history_tab()` → `storage.list_history(token)` → `storage.read_capture_bytes(token, image_file)` |
| **Evaluasi Akurasi** | `_render_overview_tab()` → `storage.get_training_arrays()` → `evaluate_model_cv(X, y, svm_c)` |
| **Upgrade Dataset 69 Fitur** | `_render_dataset_tab()` → `storage.import_dataset_csv_69(token, ...)` atau `storage.import_dataset_zip_69(token, ...)` → `_bump_dataset_version()` → `get_classifier()` otomatis melatih ulang |

---

## 4. Cara Kerja Model Machine Learning & Skema Fitur

Aplikasi ini mengikuti arsitektur eksperimen di [Klasifikasi_Biner_Citra_Sepatu_Rapih_&_Berantakan.ipynb](Klasifikasi_Biner_Citra_Sepatu_Rapih_&_Berantakan.ipynb).

### 4.1 Tiga Skema Fitur yang Didukung Otomatis

Karena dalam proyek terdapat hasil ekstraksi fitur dari beberapa tahap notebook, sistem mendukung **3 skema terpisah** agar ekstraksi saat prediksi selalu **100% identik** dengan cara dataset latih dibuat (tidak pernah terjadi ketidakcocokan skala/distribusi fitur):

| Skema | Nama Kode | Sumber Dataset | Jumlah Fitur | Akurasi LOO-CV (SVM RBF) | Keterangan |
| --- | --- | --- | --- | --- | --- |
| **Terbaik (Prioritas 1)** | `cv69` | `dataset_sepatu_fitur_lengkap.csv` atau ZIP gambar (`rapi/` & `berantakan/`) | **69 fitur** | **~86,1%** (Notebook 12.1) | Ekstraksi lengkap Notebook Bagian 10.2 (resize 256×256 + warna + GLCM multi-sudut + tepi + LBP + grid 3×3). |
| **Aktif Saat Ini (Prioritas 2)** | `nb14` | `dataset_sepatu_dengan_id.csv` (194 gambar: 97 rapi, 97 berantakan) | **14 fitur** | **~71,1%** | Ekstraksi resmi Notebook Bagian 4–5 (RGB mean/std/skew + GLCM grayscale distance=1, angle=0°, 256 level). |
| **Fallback (Prioritas 3)** | `legacy14` | `dataset_base.json` (184 gambar) | **14 fitur** | **~77,2%** | Kompatibel dengan ekstraktor box-resize 256×256 + GLCM 4 sudut dari versi awal aplikasi. |

### 4.2 Rincian 69 Fitur (`cv69` — Notebook Bagian 10.2)

Setiap gambar diubah ukurannya ke `256 × 256` (`cv2.INTER_AREA`), lalu diekstrak:

1. **Warna RGB + Rasio Tahan Pencahayaan (12 fitur)**: `mean`, `std`, `skew` untuk R, G, B (9) + `std_gb`, `std_b_over_g`, `std_b_over_r` (3).
2. **Warna HSV (6 fitur)**: `hsv_mean_h/s/v`, `hsv_std_h/s/v`.
3. **Warna CIE Lab (6 fitur)**: `lab_mean_l/a/b_lab`, `lab_std_l/a/b_lab`.
4. **Tekstur GLCM Multi-Sudut & Anisotropi (12 fitur)**: Grayscale dikuantisasi 64 level (`gray // 4`), jarak `[1, 3]`, 4 sudut (`0°, 45°, 90°, 135°`). Untuk `contrast`, `homogeneity`, `energy`, `correlation` diambil `mean`, `std`, dan `aniso` (selisih sudut tegak lurus `0°/90°` vs diagonal `45°/135°`).
5. **Arah Tepi & Ketajaman (4 fitur)**: Gradien Sobel (`gx`, `gy`) → `edge_orient_entropy` (semakin berantakan/acak arah tepi, entropi makin tinggi), `edge_hv_ratio` (proporsi tepi horizontal/vertikal), `edge_density`, dan `laplacian_var`.
6. **Local Binary Pattern / LBP (10 fitur)**: `local_binary_pattern(gray, P=8, R=1, method="uniform")` dihitung histogram 10 bin (`lbp_0` .. `lbp_9`).
7. **Simetri & Grid Spasial 3×3 (19 fitur)**: `lr_symmetry_diff` (perbedaan sisi kiri vs cerminan sisi kanan) + `grid_std_{r}_{c}` dan `grid_edge_{r}_{c}` untuk 9 kotak grid 3×3.

### 4.3 Rincian 14 Fitur (`nb14` — Notebook Bagian 4–5, Aktif Saat Ini)

1. **Statistik Warna RGB (9 fitur)**: `mean_r, mean_g, mean_b`, `std_r, std_g, std_b`, `skew_r, skew_g, skew_b`.
2. **Tekstur GLCM Grayscale (5 fitur)**: `graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)` → `energy`, `entropy`, `contrast`, `correlation`, `homogeneity`.

### 4.4 Model Klasifikasi & Evaluasi Anti-Overfitting

- **Pipeline**:

  ```python
  make_pipeline(
      StandardScaler(),
      SVC(C=5.0, kernel="rbf", gamma="scale", probability=True, random_state=42)
  )
  ```

  - `StandardScaler()` menormalisasi skala setiap fitur (mean = 0, std = 1) agar fitur bernilai besar (seperti `contrast` atau `laplacian_var`) tidak mendominasi fitur bernilai kecil (seperti `energy` atau `lbp`).
  - `SVC(kernel="rbf", probability=True)` memisahkan pola non-linear antar-fitur dan menghasilkan probabilitas kelas melalui *Platt scaling* (syarat: minimal 5 gambar per kelas).
- **Konvensi Label & Vonis**:
  - `0` = **`rapi`**, `1` = **`berantakan`**.
  - Jika `prob_berantakan >= 0.5` → vonis **`BERANTAKAN`**; jika `< 0.5` → vonis **`RAPI`**.
- **Evaluasi Validasi Silang**:
  - Jika jumlah data ≤ 300: menggunakan **Leave-One-Out Cross-Validation (LOO-CV)** — setiap gambar bergantian dijadikan data uji sementara agar estimasi akurasi jujur tanpa kebocoran data.
  - Jika jumlah data > 300: otomatis beralih ke **10-Fold Stratified CV** agar waktu hitung tetap cepat.
  - Aplikasi juga menampilkan **Overfitting Gap** (`Akurasi Latih − Akurasi CV`); semakin kecil selisihnya, semakin baik kemampuan model pada foto baru.

---

## 5. Bedah Kode Lengkap Per File & Per Fungsi

### 5.1 `streamlit_app.py` — Titik Masuk & Orkestrator

Bertanggung jawab mengatur konfigurasi halaman, menyuntikkan CSS, men-cache resource, dan mengarahkan navigasi sidebar.

- `_resolve_initial_admin_password()` — Membaca password admin awal dari environment variable `ADMIN_PASSWORD` atau `st.secrets["ADMIN_PASSWORD"]` (bila di-deploy ke Streamlit Cloud).
- `get_storage()` (`@st.cache_resource`) — Membuat satu instance tunggal `StorageManager` selama server berjalan.
- `get_classifier(active_schema, dataset_version, svm_c)` (`@st.cache_resource`) — Melatih `ShoeClassifier` sekali saja dan menyimpannya di memori. Begitu dataset berubah (`dataset_version` bertambah) atau `svm_c` diubah Admin, cache otomatis membentuk model baru tanpa perlu restart server.
- `main()` — Menampilkan navigasi sidebar (**📷 Scan Sepatu** dan **🔐 Menu Admin**) beserta ringkasan skema aktif, jumlah data latih, dan nilai `C`.

---

### 5.2 `core/features.py` — Dekode Gambar & Ekstraksi Fitur

Bertanggung jawab memvalidasi gambar mentah dan mengubah gambar menjadi vektor angka fitur.

- `compute_sha256(data)` — Menghasilkan hash SHA-256 bytes gambar untuk mencegah penyimpanan ganda saat Streamlit melakukan rerun.
- `decode_image_bytes(data, max_bytes=10MB)` — Memvalidasi ukuran file, mencegah *decompression bomb* (`MAX_IMAGE_PIXELS = 64 juta`, dimensi maks `8000×8000`), menerapkan rotasi EXIF (`ImageOps.exif_transpose`) agar foto kamera HP tidak miring, lalu mengubahnya menjadi array OpenCV BGR (`uint8`).
- `encode_thumbnail_jpeg(img_bgr, max_side=640, quality=82)` — Mengecilkan gambar maksimal 640px dan mengodekan ulang ke JPEG bersih (menghapus metadata EXIF/payload tersembunyi) untuk disimpan di `data/captures/`.
- `extract_features_69(img_bgr)` — Menghitung 69 fitur CV identik Notebook Bagian 10.2.
- `extract_features_nb14(img_bgr)` — Menghitung 14 fitur identik Notebook Bagian 4–5 (`dataset_sepatu_dengan_id.csv`).
- `extract_features_14(img_bgr)` — Menghitung 14 fitur kompatibel `dataset_base.json` menggunakan `_box_weights()` (box-resize 256×256 + GLCM 4 sudut).
- `get_feature_names(schema)` — Mengembalikan daftar nama kolom fitur sesuai urutan baku untuk `cv69`, `nb14`, atau `legacy14`.
- `extract_feature_vector(img_bgr, schema)` — Mengembalikan `List[float]` bersih (semua `NaN` diubah menjadi `0.0`) sesuai skema aktif.

---

### 5.3 `core/model.py` — Pemodelan SVM & Evaluasi

Bertanggung jawab melatih model, memprediksi gambar baru, dan menjalankan validasi silang.

- `PredictionResult` (dataclass) — Menyimpan `label`, `prob_rapi`, `prob_berantakan`, `confidence`, dan `schema_name`.
- `EvaluationReport` (dataclass) — Menyimpan `method`, `cv_accuracy`, `train_accuracy`, `overfit_gap`, `confusion_matrix`, `report_dict`, `n_samples`, dan `n_features`.
- `build_svm_pipeline(c_value=5.0, probability=True)` — Membuat pipeline `StandardScaler + SVC(kernel="rbf", gamma="scale", random_state=42)`.
- `ShoeClassifier`:
  - `fit(X, y)` — Melatih pipeline jika tiap kelas memiliki minimal 5 sampel; properti `is_ready` menandakan kesiapan model.
  - `predict_vector(vector)` — Menjalankan `predict_proba` dan mengembalikan `PredictionResult`.
  - `predict_image(img_bgr)` — Memanggil `extract_feature_vector(img_bgr, self.schema_name)` lalu `predict_vector()`.
- `evaluate_model_cv(X, y, c_value=5.0)` — Menjalankan `cross_val_predict` (LOO-CV atau 10-Fold Stratified CV), menghitung akurasi latih, *overfitting gap*, *confusion matrix* 2×2, dan metrik precision/recall/F1 per kelas.

---

### 5.4 `core/auth.py` — Autentikasi & Otorisasi Admin

Bertanggung jawab menjaga seluruh operasi sensitif agar mustahil diakses tanpa login sah.

- `hash_password(raw_password)` & `verify_password(password_hash, raw_password)` — Hashing password aman menggunakan `werkzeug.security` (`scrypt`).
- `login_admin(password, stored_hash, client_key)` — Memverifikasi password dengan jeda 0,4 detik saat salah dan mengunci percobaan selama **60 detik** setelah **5 kegagalan beruntun** (*brute-force protection*). Jika cocok, menerbitkan token acak 256-bit (`secrets.token_urlsafe(32)`) ke `_ACTIVE_SESSIONS` dengan TTL 8 jam.
- `verify_admin_token(token)` — Mengecek validitas token menggunakan perbandingan waktu-konstan (`hmac.compare_digest`) dan memperpanjang sliding TTL.
- `require_admin_token(token)` — Gerbang otorisasi keras; langsung melempar `PermissionError` jika token kosong, palsu, kedaluwarsa, atau sudah logout.
- `logout_admin(token)` & `revoke_other_sessions(keep_token)` — Mencabut token aktif (termasuk mencabut sesi lain saat password diganti).
- `change_password(token, old_password, new_password, current_hash, save_hash_cb)` — Memvalidasi token, password lama, panjang minimal 8 karakter, menyimpan hash baru, lalu mencabut sesi lain.

---

### 5.5 `core/storage.py` — Penyimpanan SQLite, Foto, & Dataset

Bertanggung jawab mengelola seluruh baca/tulis data secara thread-safe (`threading.Lock`) dan aman.

- `sanitize_csv_cell(value)` — Menambahkan tanda petik tunggal `'` di depan sel teks yang diawali `=`, `+`, `-`, `@`, tab, atau CR (termasuk setelah spasi) untuk mencegah *CSV Formula Injection*.
- `StorageManager`:
  - **Inisialisasi & Bootstrap**: `_init_db()`, `_bootstrap_initial_data()`, `_import_default_files_locked()`, `_parse_csv_by_schema()` — Membuat tabel SQLite, memuat password awal, memuat dataset sesuai prioritas (`cv69` → `nb14` → `legacy14`), menyinkronkan CSV baru jika ditambahkan ke folder, serta memigrasi `log.json` lama sekali saja.
  - **Info Publik (Read-Only)**: `get_active_schema()`, `get_training_arrays()`, `get_public_summary()`, `get_svm_c()`, `get_dataset_version()`.
  - **Pencatatan Scan Publik (Append-Only)**: `record_scan(...)` — Menyimpan thumbnail JPEG bersih ber-UUID ke `data/captures/` dan memasukkan baris baru ke `scan_history` (dengan FIFO pruning maksimal 2.000 baris agar disk tidak penuh).
  - **Operasi Khusus Admin (Wajib `require_admin_token`)**:
    - Riwayat: `list_history()`, `get_history_stats()`, `read_capture_bytes()`, `delete_history_item()`, `clear_history()`, `export_history_csv()`.
    - Dataset: `get_available_schemas()`, `set_active_schema()` (pindah bolak-balik `cv69` ↔ `nb14` ↔ `legacy14`), `list_dataset_rows()`, `add_dataset_images()`, `delete_dataset_row()`, `import_dataset_csv_auto()` (deteksi otomatis CSV 69 fitur atau 14 fitur `dataset_sepatu_dengan_id.csv`), `import_dataset_csv_69()`, `import_dataset_zip_69()` (dengan proteksi Zip Slip & Zip Bomb maks 200 MB / 2.000 file), `reset_dataset(target_schema=...)`, `export_dataset_csv()`.
    - Pengaturan: `set_svm_c()`, `save_admin_password_hash_internal()`.
  - **Proteksi Path**: `_safe_capture_path(filename)` memastikan file yang dibaca/dihapus hanya `.jpg` yang benar-benar berada di dalam `data/captures/`.

---

### 5.6 `ui/camera_capture.py` — Komponen Kamera Belakang HP

Solusi khusus karena `st.camera_input` bawaan Streamlit memaksa kamera depan di HP.

- Mendaftarkan komponen dua arah `st.components.v2.component("shoe_rear_camera_capture", html, css, js)` yang berjalan langsung di browser:
  - Membuka `getUserMedia({ video: { facingMode: { ideal: "environment" } } })` (kamera belakang HP; fallback otomatis ke webcam di laptop).
  - Menyediakan tombol **📷 Jepret Foto**, **🔄 Ganti Kamera** (`environment` ↔ `user`), **⏹ Matikan / Nyalakan**, dan tombol cadangan **📱 Kamera Belakang Bawaan HP** (`<input type="file" accept="image/*" capture="environment">`).
  - Mematikan seluruh track kamera secara otomatis saat pengguna berpindah tab/halaman (`cleanup function`).
- `_decode_data_url(data_url)` — Memvalidasi prefix `data:image/...;base64,`, memeriksa batas ukuran sebelum dekode, lalu mengubah base64 menjadi bytes JPEG.
- `render_rear_camera_capture(key)` — Memasang komponen dan mengembalikan `bytes` gambar saat foto dijepret (dengan fallback aman ke `st.camera_input` pada environment headless).

---

### 5.7 `ui/scanner.py` — Halaman Scanner Pengguna

- `LiveShoeProcessor(VideoProcessorBase)` — Memproses frame video WebRTC di thread terpisah secara aman (`threading.Lock`):
  - `configure(...)` — Mengatur model aktif, storage, dan konfigurasi auto-simpan.
  - `recv(frame)` — Menjalankan prediksi setiap ~0,55 detik, menghaluskan probabilitas dengan *moving average* 5 frame terakhir, menggambar banner status `RAPI` (hijau) / `BERANTAKAN` (merah) langsung di atas frame video (`_draw_overlay`), dan opsional menyimpan otomatis tiap interval detik.
  - `get_latest_snapshot()` — Mengambil prediksi + frame terakhir saat tombol **"💾 Simpan / Catat Hasil Sekarang"** diklik.
- `_process_and_save_once(...)` — Mendekode gambar, memprediksi, lalu menyimpan ke `scan_history` sekali saja per hash SHA-256 (mencegah duplikasi saat rerun).
- `render_scanner_page(storage, classifier)` — Merender badge skema model aktif dan 3 tab: **📷 Jepret Kamera**, **🎥 Live Scan (Real-Time)** (default kamera belakang), dan **🖼️ Upload Gambar**.

---

### 5.8 `ui/admin.py` & `ui/styles.py` — Panel Admin & Tampilan

- **`ui/admin.py`**:
  - `_render_login_gate()` — Form login yang muncul sebelum sesi diverifikasi; nol data admin dimuat sebelum login berhasil.
  - `_render_overview_tab()` — Menampilkan status skema aktif, 4 kartu KPI, tombol jalankan evaluasi LOO-CV, *confusion matrix*, dan *classification report*.
  - `_render_history_tab()` — Filter hasil & sumber, pencarian, pilihan tampilan **Kartu + Foto Deteksi** atau **Tabel Ringkas**, hapus per item, hapus semua (dengan checkbox konfirmasi), dan tombol **Export History (CSV)**.
  - `_render_dataset_tab()` — Panel upload **CSV 69 Fitur** atau **ZIP Gambar (`rapi/` & `berantakan/`)**, form tambah gambar baru berlabel, ekspor CSV dataset, reset dataset, serta tabel dataset + hapus berdasarkan ID.
  - `_render_settings_tab()` — Pengaturan parameter `C` SVM (0,1 – 100,0) dan form ganti password Admin.
  - `render_admin_page()` — Mengorkestrasi gerbang login, tombol logout, peringatan password default, dan keempat tab di atas.
- **`ui/styles.py`**:
  - `inject_custom_css()` — Menambahkan styling responsif untuk HP & desktop.
  - `render_schema_badge()` — Badge status skema fitur aktif (`cv69`, `nb14`, `legacy14`).
  - `render_verdict_card()` — Kartu hasil klasifikasi besar berwarna hijau (`SEPATU RAPI`) atau merah (`SEPATU BERANTAKAN`) lengkap dengan progress bar keyakinan dan pil probabilitas (semua teks di-escape dengan `html.escape`).

---

### 5.9 `tests/test_security_and_logic.py` — Pengujian Otomatis

Berisi 4 rangkaian uji menyeluruh:

1. `test_feature_extraction()` — Memverifikasi dimensi & konsistensi 69 fitur (`cv69`), 14 fitur notebook (`nb14`), dan 14 fitur legacy (`legacy14`).
2. `test_malformed_and_oversized_images()` — Memastikan file korup/bukan gambar dan file >10 MB ditolak.
3. `test_storage_bootstrap_model_and_upgrade()` — Menguji bootstrap `dataset_sepatu_dengan_id.csv` (194 data), LOO-CV, pencatatan scan + thumbnail, sanitasi CSV Injection, anti-SQLi, serta upgrade ke 69 fitur lewat ZIP (termasuk menolak entri berbahaya Zip Slip) & CSV.
4. `test_security_pentest_auth_and_traversal()` — Menguji 14/14 endpoint admin menolak token kosong/palsu, lockout brute-force 5× gagal, penolakan Path Traversal (`../app.db`, `../../secret.txt`), penggantian password + pencabutan sesi lain, dan invalidasi token saat logout.

---

## 6. Struktur Database SQLite & Penyimpanan Foto

Database tersimpan di `deteksi-gambar/data/app.db` (mode **WAL** agar aman untuk pembacaan/penulisan konkuren):

1. **Tabel `settings`**: `key (PK)`, `value`
   - Menyimpan `svm_c` (default `5.0`), `admin_pw_hash`, `is_default_pw`, `dataset_version`, dan `legacy_log_migrated`.
2. **Tabel `scan_history`**:
   - `id`, `created_at`, `source` (`kamera_jepret` / `live_scan` / `upload` / `legacy_import`), `filename`, `predicted_label` (`rapi` / `berantakan`), `prob_rapi`, `prob_berantakan`, `confidence`, `model_schema`, `image_file` (nama UUID `.jpg` di `data/captures/`), `image_sha256`.
3. **Tabel `dataset_rows`**:
   - `id`, `schema_name` (`cv69` / `nb14` / `legacy14`), `label` (`0` = rapi, `1` = berantakan), `image_name`, `features_json` (vektor fitur dalam JSON), `created_at`.

---

## 7. Mekanisme Keamanan Aplikasi

| Potensi Ancaman | Proteksi yang Terpasang |
| --- | --- |
| **Akses / Mutasi Admin Tanpa Login** | Seluruh 14 fungsi baca/ubah sensitif di `core/storage.py` dan `change_password` wajib lolos `require_admin_token()` (`PermissionError` jika tanpa token valid). |
| **Brute-Force Password Admin** | Jeda 0,4 detik per gagal + lockout 60 detik setelah 5 kali salah berturut-turut (`core/auth.py`). |
| **Path Traversal (Baca/Hapus File Sistem)** | Nama foto menggunakan UUIDv4 + `.jpg` dan diverifikasi melalui `Path.resolve().relative_to(CAPTURES_DIR)` (`_safe_capture_path`). |
| **Zip Slip & Zip Bomb (Upload ZIP Dataset)** | Ekstraksi sepenuhnya di memori (*in-memory*), menolak `..`, path absolut, dan drive letter; batas maks 2.000 file & 200 MB total ter-ekstrak. |
| **SQL Injection** | 100% query SQLite menggunakan parameter binding (`?`). |
| **CSV Formula Injection** | `sanitize_csv_cell()` menetralkan awalan `=`, `+`, `-`, `@`, `\t`, `\r` sebelum ekspor CSV. |
| **XSS / HTML Injection** | Semua teks dinamis di `ui/styles.py` di-escape dengan `html.escape()`. |
| **Upload Gambar Berbahaya / Decompression Bomb** | Batas 10 MB per gambar, maks 64 juta piksel (`8000×8000`), verifikasi header PIL, dan re-encode JPEG bersih tanpa EXIF. |

---

## 8. Panduan Menjalankan, Akses Kamera HP, & Deploy

### 8.1 Menjalankan di Laptop (Lokal)

Disarankan menggunakan **Python 3.11 atau 3.12**.

```powershuser

# (Opsional jika belum membuat virtual environment)
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Jalankan aplikasi Streamlit
.\.venv\Scripts\streamlit.exe run streamlit_app.py
```

Buka di browser laptop: `http://localhost:8501`

- **Password Admin bawaan**: `admin123` (segera ganti lewat **Menu Admin → Pengaturan**).

### 8.2 Membuka dari HP (Agar Kamera Belakang Aktif)

Browser HP (Chrome Android / Safari iOS) **mewajibkan HTTPS** untuk mengakses kamera (`getUserMedia`). Jika hanya dibuka lewat IP lokal `http://192.168.x.x:8501`, kamera akan diblokir browser.

**Cara 1 — Deploy ke Streamlit Community Cloud (Paling Praktis, Otomatis HTTPS):**

1. Push folder `deteksi-gambar` ke repository GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io), pilih repository tersebut, dan set **Main file path** ke `streamlit_app.py`.
3. Di menu **Settings → Secrets**, tambahkan:

   ```toml
   ADMIN_PASSWORD = "PasswordKuatAnda123!"
   ```

4. Buka link `https://...streamlit.app` langsung dari browser HP!
   > **Catatan Streamlit Cloud:** Penyimpanan lokal (`data/app.db` & `data/captures/`) bersifat sementara (*ephemeral*) dan bisa ter-reset bila server Cloud melakukan reboot. Gunakan tombol **Export CSV** di Panel Admin secara berkala untuk menyimpan laporan.

**Cara 2 — Akses Laptop Lokal dari HP via HTTPS Tunnel:**
Jalankan Streamlit di port `8501`, lalu di terminal lain jalankan salah satu:

```powershell
cloudflared tunnel --url http://localhost:8501
# atau
ngrok http 8501
```

Buka URL `https://...` yang dihasilkan di browser HP.

### 8.3 Menjalankan di Server via Docker (Port `8091`)

Panduan lengkap deployment server tersedia di **[`SETUP_DOCKER.md`](SETUP_DOCKER.md)**. Ringkasannya:

```bash
cd deteksi-gambar

# 1. (Disarankan) Set password Admin awal yang kuat
cp .env.example .env
# Edit .env lalu ubah ADMIN_PASSWORD=...

# 2. Build & jalankan container di background (port 8091)
docker compose up -d --build

# 3. Cek status container & healthcheck
docker compose ps
docker compose logs -f
```

- Aplikasi akan aktif di `http://<IP-SERVER>:8091` (healthcheck: `/_stcore/health`).
- Data SQLite (`app.db`) dan foto tangkapan (`captures/`) disimpan persisten di Docker named volume `shoe_data` (`/app/data`), sehingga tetap aman saat container di-restart atau di-rebuild.
- Container berjalan sebagai user non-root (`appuser`, UID `1000`).
- **Jika diakses dari kamera HP via domain server**, pasang reverse proxy HTTPS (Nginx / Caddy / Traefik / Cloudflare Tunnel) menuju `http://127.0.0.1:8091` dengan meneruskan header WebSocket (`Upgrade` dan `Connection`). Contoh singkat untuk Caddy:
  ```caddy
  sepatu.domainanda.com {
      reverse_proxy 127.0.0.1:8091
  }
  ```

---

## 9. Cara Upgrade ke Model Terbaik 69 Fitur (~86%)

Saat ini aplikasi langsung berjalan dengan `dataset_sepatu_dengan_id.csv` (**14 fitur**, 194 gambar, LOO-CV ~71,1%). Untuk meningkatkan akurasi ke **~86,1%** sesuai hasil terbaik di notebook bagian 10–12:

1. **Opsi A (Via File CSV 69 Fitur)**:
   - Jalankan Notebook Bagian 10.3 di Google Colab untuk menghasilkan `dataset_sepatu_fitur_lengkap.csv`.
   - Upload file tersebut lewat **Menu Admin → 🧠 Kelola Dataset → Upload CSV 69 Fitur** (atau taruh langsung di folder `deteksi-gambar/`).
2. **Opsi B (Via Arsip ZIP Gambar Asli)**:
   - Siapkan file `.zip` berisi folder `rapi/` dan `berantakan/` (misalnya `dataset_sepatu_asli.zip` dari Google Drive).
   - Upload di **Menu Admin → 🧠 Kelola Dataset → Upload ZIP Gambar** — aplikasi akan otomatis mengekstrak 69 fitur dari seluruh gambar dan melatih ulang model SVM RBF (`C=5.0`).

---

## 10. Pengujian Otomatis & Troubleshooting

### Menjalankan Suite Pengujian (Logika + Pen-Test Keamanan)

```powershell
cd "c:\Users\user\Downloads\psd\psd tugas\tugas gambar spatu\deteksi-gambar"
.\.venv\Scripts\python.exe tests\test_security_and_logic.py
```

### Masalah Umum & Solusinya

- **Kamera langsung tidak muncul di HP**: Pastikan URL diawali `https://` dan izin kamera di browser sudah disetujui. Jika browser HP tetap membatasi `getUserMedia`, gunakan tombol **"📱 Atau buka Kamera Belakang Bawaan HP"** di tab **Jepret Kamera**.
- **Tombol Live Scan tidak menyala di jaringan ketat**: Live Scan memakai WebRTC STUN Google (`stun.l.google.com:19302`). Jika jaringan WiFi kampus/kantor memblokir UDP WebRTC, gunakan jaringan seluler (4G/5G) atau gunakan tab **📷 Jepret Kamera**.
- **Salah password 5× hingga terkunci**: Tunggu 60 detik hingga lockout otomatis terbuka kembali.
- **Ingin reset database lokal ke kondisi awal**: Hentikan server Streamlit, hapus folder `deteksi-gambar/data/`, lalu jalankan ulang `streamlit run streamlit_app.py` (sistem akan otomatis membangun ulang `app.db` dari dataset bawaan).

## link tambahan

- **url streamlite:** <https://psd-deteksi-gambar.streamlit.app/>

- **url colab :**<http://colab.research.google.com/drive/1_VKei4Pfz1ikoFLnwPhIT_vNePRe8Bu0#scrollTo=>
