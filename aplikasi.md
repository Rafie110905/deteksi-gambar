# Aplikasi

Aplikasi utama tersedia sebagai antarmuka Streamlit. Selain klasifikasi, aplikasi dilengkapi panel administrasi untuk melihat riwayat, mengevaluasi model, mengelola dataset, dan mengubah pengaturan.

## Menjalankan aplikasi

Di terminal:

```powershell
cd "D:\deteksi gambar"
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

## Fitur

- Klasifikasi melalui unggahan gambar.
- Mode jepret kamera.
- Live scan melalui WebRTC.
- Riwayat prediksi dan thumbnail hasil scan.
- Evaluasi model dengan validasi silang.
- Pengelolaan dataset dan retraining.
- Login serta pengaturan khusus administrator.

```{seealso}
Dokumentasi teknis lengkap dan penjelasan struktur kode tersedia di `README1.md` dalam repository.
```

