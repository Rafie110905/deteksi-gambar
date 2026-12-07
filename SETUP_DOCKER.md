# 🐳 Panduan Setup & Deployment Docker (Port `8091`)

Panduan lengkap untuk menjalankan aplikasi Streamlit **Deteksi Kerapian Sepatu (RAPI / BERANTAKAN)** di server menggunakan **Docker** dan **Docker Compose** pada port **`8091`**.

---

## 1. Prasyarat di Server

Pastikan server (Ubuntu/Debian/Linux atau Windows/macOS) sudah terpasang:
- **Docker Engine** (`docker --version`)
- **Docker Compose v2** (`docker compose version`)
- Port **`8091`** belum dipakai layanan lain (atau buka di firewall server jika diakses langsung).

---

## 2. File Konfigurasi Docker yang Digunakan

| File | Fungsi |
|---|---|
| `Dockerfile` | Membangun image berbasis `python:3.12-slim`, memasang dependensi sistem (`libglib2.0-0`, `libgomp1`) & `requirements.txt`, membuat user non-root `appuser` (UID `1000`), mengekspos port `8091`, dan menjalankan Streamlit dengan healthcheck `/_stcore/health`. |
| `docker-compose.yml` | Orkestrasi service `streamlit-app` (container `deteksi-sepatu-streamlit`), mapping port `8091:8091`, `restart: unless-stopped`, timezone `Asia/Jakarta`, serta named volume `shoe_data:/app/data`. |
| `.dockerignore` | Mengecualikan `.venv/`, `.git/`, `data/`, `.env`, `docs/`, `tests/`, dan file notebook agar image tetap ringan dan bersih. |
| `.env.example` | Contoh file konfigurasi variabel lingkungan (`ADMIN_PASSWORD`). |

---

## 3. Langkah Setup & Menjalankan di Server

### Langkah 1 — Masuk ke Folder Proyek
```bash
cd deteksi-gambar
```

### Langkah 2 — Atur Password Admin Awal (`.env`)
Salin `.env.example` menjadi `.env`, lalu isi password Admin yang kuat (minimal 8 karakter):
```bash
cp .env.example .env
nano .env
```
Isi file `.env`:
```env
ADMIN_PASSWORD=PasswordAdminKuatAnda123!
```
> **Catatan:**
> - Variabel `ADMIN_PASSWORD` di `.env` digunakan saat **inisialisasi pertama** database `/app/data/app.db`.
> - Jika `.env` tidak dibuat/dikosongkan, password awal mengikuti `config.json` (`admin123`).
> - File `.env` sudah masuk `.gitignore` dan `.dockerignore` sehingga tidak ikut ter-commit atau masuk ke image.

### Langkah 3 — Build & Jalankan Container
```bash
docker compose up -d --build
```
Proses build pertama membutuhkan beberapa menit untuk mengunduh image `python:3.12-slim` dan memasang pustaka Python (`scikit-learn`, `scikit-image`, `opencv-python-headless`, `streamlit`, `streamlit-webrtc`, `av`, dll.).

### Langkah 4 — Verifikasi Status & Healthcheck
```bash
docker compose ps
```
Pastikan status container `deteksi-sepatu-streamlit` menunjukkan **`Up ... (healthy)`** dengan mapping port `0.0.0.0:8091->8091/tcp`.

Uji endpoint kesehatan dari server:
```bash
curl http://127.0.0.1:8091/_stcore/health
# Output yang diharapkan: ok
```

Akses aplikasi dari browser:
- Lokal di mesin server: `http://localhost:8091`
- Dari jaringan/IP server: `http://<IP-SERVER>:8091`

---

## 4. Perintah Operasional Sehari-hari

| Kebutuhan | Perintah |
|---|---|
| **Lihat log real-time** | `docker compose logs -f` |
| **Cek status container** | `docker compose ps` |
| **Restart aplikasi** | `docker compose restart` |
| **Hentikan aplikasi (data tetap aman)** | `docker compose down` |
| **Update kode & rebuild ulang** | `git pull && docker compose up -d --build` |
| **Reset total termasuk database & foto** | `docker compose down -v` *(Hati-hati: menghapus volume `shoe_data`!)* |

---

## 5. Penyimpanan Data Persisten (`shoe_data`)

Seluruh data dinamis disimpan di dalam container pada folder `/app/data`:
- `/app/data/app.db` — Database SQLite berisi riwayat klasifikasi, dataset tambahan/aktif, nilai `C`, dan hash password admin.
- `/app/data/captures/` — Thumbnail foto hasil scan pengguna.

Di `docker-compose.yml`, folder `/app/data` dipasang ke **Docker named volume** `shoe_data` sehingga data **tidak hilang** saat container di-restart atau di-rebuild.

### Backup Database & Foto dari Volume
```bash
docker run --rm \
  -v deteksi-gambar_shoe_data:/source:ro \
  -v "$(pwd)":/backup \
  alpine tar czf /backup/backup-shoe-data.tar.gz -C /source .
```
*(Sesuaikan nama volume jika nama folder proyek berbeda; cek nama persisnya dengan `docker volume ls`.)*

---

## 6. Setup HTTPS Reverse Proxy (Wajib Jika Pakai Kamera HP)

Browser HP (Chrome Android / Safari iOS) **memblokir akses kamera** (`getUserMedia`) jika halaman dibuka melalui HTTP biasa pada IP server (`http://IP-SERVER:8091`). Agar kamera belakang HP (mode **Jepret Kamera** & **Live Scan**) berfungsi normal di server, pasang reverse proxy **HTTPS** yang meneruskan trafik + **WebSocket** ke `127.0.0.1:8091`.

### Opsi A — Caddy (Paling Praktis, SSL Let's Encrypt Otomatis)
Tambahkan ke `/etc/caddy/Caddyfile`:
```caddy
sepatu.domainanda.com {
    reverse_proxy 127.0.0.1:8091
}
```
Lalu muat ulang Caddy (`sudo systemctl reload caddy`). WebSocket sudah didukung otomatis oleh Caddy.

### Opsi B — Nginx + Certbot
```nginx
server {
    listen 80;
    server_name sepatu.domainanda.com;

    client_max_body_size 200M;

    location / {
        proxy_pass http://127.0.0.1:8091;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 86400;
    }
}
```
Lalu aktifkan HTTPS dengan `sudo certbot --nginx -d sepatu.domainanda.com`.

### Opsi C — Cloudflare Tunnel (Tanpa Buka Port / Tanpa IP Publik)
```bash
cloudflared tunnel --url http://127.0.0.1:8091
```

---

## 7. Pengaturan Firewall Server (Jika Akses Langsung Port `8091`)

Jika ingin mengakses `http://<IP-SERVER>:8091` langsung tanpa reverse proxy (misalnya untuk uji coba upload gambar / admin dari laptop):
```bash
# Ubuntu UFW
sudo ufw allow 8091/tcp
```
> Jika sudah menggunakan Reverse Proxy HTTPS (port `80`/`443`), port `8091` cukup di-bind ke `127.0.0.1:8091:8091` di `docker-compose.yml` agar tidak terekspos langsung ke publik.

---

## 8. Troubleshooting

- **Port `8091` sudah dipakai aplikasi lain**: Ubah sisi kiri mapping port di `docker-compose.yml`, misalnya `"8092:8091"`, lalu jalankan `docker compose up -d`.
- **Perubahan `ADMIN_PASSWORD` di `.env` tidak mengubah password yang sudah login**: Password hanya dibaca dari `.env` saat database `app.db` pertama kali dibuat. Jika `app.db` sudah ada, ganti password langsung melalui **Menu Admin → ⚙️ Pengaturan → Ganti Password Admin**.
- **Container status `unhealthy`**: Cek error aplikasi melalui `docker compose logs --tail 50`.
- **Upload ZIP dataset gagal karena terlalu besar**: Pastikan limit `client_max_body_size` di Nginx minimal `200M` (sesuai `maxUploadSize = 200` di `.streamlit/config.toml`).
