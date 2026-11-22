"""
Komponen kamera jepret khusus HP dengan default **Kamera Belakang** (`facingMode: "environment"`).

Menggunakan `st.components.v2.component` agar bisa:
- Langsung membuka kamera belakang di HP (`{ ideal: "environment" }`) dan fallback otomatis
  ke webcam laptop bila hanya ada satu kamera.
- Menyediakan tombol ganti kamera (Belakang <-> Depan).
- Menyediakan tombol cadangan "Kamera Bawaan HP" (`capture="environment"`) yang membuka
  aplikasi kamera belakang native Android/iOS secara langsung.
- Membersihkan stream kamera saat komponen ditutup/pindah tab.
"""
from __future__ import annotations

import base64
from typing import Optional

import streamlit as st

from core.features import MAX_UPLOAD_BYTES

_CAMERA_HTML = """
<div class="cam-wrap">
  <div class="cam-stage">
    <video id="cam-video" playsinline autoplay muted></video>
    <div id="cam-placeholder" class="cam-placeholder">
      <span>📷 Menyiapkan kamera belakang...</span>
    </div>
    <span id="cam-badge" class="cam-badge">📸 Kamera Belakang</span>
  </div>

  <div id="cam-status" class="cam-status"></div>

  <div class="cam-controls">
    <button id="btn-snap" type="button" class="btn primary" disabled>📷 Jepret Foto</button>
    <button id="btn-flip" type="button" class="btn">🔄 Ganti Kamera</button>
    <button id="btn-toggle" type="button" class="btn">⏹ Matikan</button>
  </div>

  <div class="cam-native-row">
    <label class="native-label">
      📱 Atau buka Kamera Belakang Bawaan HP
      <input id="native-cam" type="file" accept="image/*" capture="environment" hidden />
    </label>
  </div>
</div>
"""

_CAMERA_CSS = """
.cam-wrap {
  font-family: system-ui, -apple-system, sans-serif;
  max-width: 680px;
  margin: 0 auto;
}
.cam-stage {
  position: relative;
  width: 100%;
  background: #0f172a;
  border-radius: 14px;
  overflow: hidden;
  min-height: 260px;
  display: flex;
  align-items: center;
  justify-content: center;
}
#cam-video {
  width: 100%;
  max-height: 62vh;
  object-fit: cover;
  display: block;
}
.cam-placeholder {
  position: absolute;
  inset: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  color: #cbd5e1;
  font-size: 0.95rem;
  padding: 1rem;
  text-align: center;
}
.cam-placeholder.hidden {
  display: none;
}
.cam-badge {
  position: absolute;
  top: 10px;
  left: 10px;
  background: rgba(15, 23, 42, 0.72);
  color: #f8fafc;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 0.8rem;
  font-weight: 600;
}
.cam-status {
  margin-top: 8px;
  font-size: 0.85rem;
  color: #475569;
  min-height: 1.2em;
}
.cam-status.error {
  color: #dc2626;
  font-weight: 500;
}
.cam-controls {
  display: flex;
  gap: 8px;
  margin-top: 10px;
  flex-wrap: wrap;
}
.btn {
  flex: 1 1 110px;
  padding: 11px 14px;
  border-radius: 10px;
  border: 1px solid #cbd5e1;
  background: #ffffff;
  color: #0f172a;
  font-size: 0.94rem;
  font-weight: 600;
  cursor: pointer;
}
.btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}
.btn.primary {
  flex: 1.6 1 160px;
  background: #2563eb;
  border-color: #2563eb;
  color: #ffffff;
}
.btn.primary:hover:not(:disabled) {
  background: #1d4ed8;
}
.cam-native-row {
  margin-top: 10px;
  text-align: center;
}
.native-label {
  display: inline-block;
  width: 100%;
  box-sizing: border-box;
  padding: 10px 14px;
  border-radius: 10px;
  border: 1px dashed #94a3b8;
  background: #f8fafc;
  color: #1e293b;
  font-size: 0.88rem;
  font-weight: 600;
  cursor: pointer;
}
"""

_CAMERA_JS = """
export default function(component) {
  const { setTriggerValue, parentElement } = component;
  const video = parentElement.querySelector('#cam-video');
  const placeholder = parentElement.querySelector('#cam-placeholder');
  const badge = parentElement.querySelector('#cam-badge');
  const statusEl = parentElement.querySelector('#cam-status');
  const btnSnap = parentElement.querySelector('#btn-snap');
  const btnFlip = parentElement.querySelector('#btn-flip');
  const btnToggle = parentElement.querySelector('#btn-toggle');
  const nativeInput = parentElement.querySelector('#native-cam');

  let stream = null;
  let facingMode = 'environment'; // Default: Kamera Belakang HP

  function setStatus(msg, isError = false) {
    statusEl.textContent = msg;
    statusEl.className = isError ? 'cam-status error' : 'cam-status';
  }

  function updateBadge() {
    badge.textContent = facingMode === 'environment' ? '📸 Kamera Belakang' : '📱 Kamera Depan';
  }

  function stopStream() {
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    video.srcObject = null;
    btnSnap.disabled = true;
    placeholder.classList.remove('hidden');
    placeholder.querySelector('span').textContent = 'Kamera dimatikan.';
    btnToggle.textContent = '▶️ Nyalakan';
  }

  async function startStream() {
    stopStream();
    updateBadge();
    placeholder.classList.remove('hidden');
    placeholder.querySelector('span').textContent =
      facingMode === 'environment' ? '📷 Membuka kamera belakang...' : '📷 Membuka kamera depan...';

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatus('Browser tidak mendukung akses kamera langsung (pastikan dibuka via HTTPS). Gunakan tombol Kamera Bawaan HP di bawah.', true);
      placeholder.querySelector('span').textContent = 'Kamera langsung butuh HTTPS.';
      return;
    }

    const primaryConstraints = {
      video: {
        facingMode: { ideal: facingMode },
        width: { ideal: 1280 },
        height: { ideal: 960 }
      },
      audio: false
    };

    try {
      stream = await navigator.mediaDevices.getUserMedia(primaryConstraints);
    } catch (err1) {
      // Fallback jika device tidak punya kamera belakang/depan sesuai pilihan
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      } catch (err2) {
        setStatus('Gagal membuka kamera: ' + (err2 && err2.message ? err2.message : 'Izin ditolak') + '. Coba tombol Kamera Bawaan HP di bawah.', true);
        placeholder.querySelector('span').textContent = 'Izin kamera belum diberikan.';
        return;
      }
    }

    video.srcObject = stream;
    try {
      await video.play();
    } catch (_) {}

    placeholder.classList.add('hidden');
    btnSnap.disabled = false;
    btnToggle.textContent = '⏹ Matikan';
    setStatus('Arahkan kamera ke sepatu lalu tekan "Jepret Foto".');
  }

  function sendCanvas(source, srcW, srcH, label) {
    const maxSide = 1024;
    const scale = Math.min(1, maxSide / Math.max(srcW, srcH, 1));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(srcW * scale));
    canvas.height = Math.max(1, Math.round(srcH * scale));
    const ctx = canvas.getContext('2d');
    ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
    const dataUrl = canvas.toDataURL('image/jpeg', 0.9);
    setStatus('Foto diambil (' + label + '), mengirim untuk klasifikasi...');
    setTriggerValue('photo', { data_url: dataUrl, facing: facingMode, ts: Date.now() });
  }

  btnSnap.onclick = () => {
    if (!video.videoWidth || !video.videoHeight) return;
    sendCanvas(video, video.videoWidth, video.videoHeight, facingMode === 'environment' ? 'kamera belakang' : 'kamera depan');
  };

  btnFlip.onclick = () => {
    facingMode = facingMode === 'environment' ? 'user' : 'environment';
    startStream();
  };

  btnToggle.onclick = () => {
    if (stream) {
      stopStream();
      setStatus('Kamera dimatikan.');
    } else {
      startStream();
    }
  };

  nativeInput.onchange = (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        sendCanvas(img, img.naturalWidth, img.naturalHeight, 'kamera bawaan HP');
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
    e.target.value = '';
  };

  startStream();

  return () => {
    stopStream();
  };
}
"""

_V2_AVAILABLE = hasattr(st.components, "v2") and hasattr(st.components.v2, "component")
_CAMERA_COMPONENT = (
    st.components.v2.component(
        "shoe_rear_camera_capture",
        html=_CAMERA_HTML,
        css=_CAMERA_CSS,
        js=_CAMERA_JS,
    )
    if _V2_AVAILABLE
    else None
)


def _decode_data_url(data_url: str) -> bytes:
    if not isinstance(data_url, str) or not data_url.startswith("data:image/"):
        raise ValueError("Format data gambar kamera tidak valid.")
    header, _, b64_part = data_url.partition(",")
    if ";base64" not in header or not b64_part:
        raise ValueError("Encoding gambar kamera tidak valid.")
    # Cek batas ukuran sebelum decode penuh (base64 ~4/3 ukuran byte asli)
    if len(b64_part) > int(MAX_UPLOAD_BYTES * 1.4):
        raise ValueError("Ukuran gambar kamera melebihi batas maksimal.")
    return base64.b64decode(b64_part, validate=True)


def render_rear_camera_capture(key: str = "rear_camera_capture") -> Optional[bytes]:
    """
    Merender kamera jepret dengan default kamera belakang (`environment`).
    Mengembalikan bytes JPEG saat pengguna menjepret foto, atau `None`.
    """
    if _CAMERA_COMPONENT is not None:
        try:
            result = _CAMERA_COMPONENT(key=key, on_photo_change=lambda: None)
            photo_payload = getattr(result, "photo", None)
            if isinstance(photo_payload, dict) and photo_payload.get("data_url"):
                return _decode_data_url(str(photo_payload["data_url"]))
            return None
        except Exception:
            # Fallback aman ke st.camera_input (misal pada environment headless test)
            pass

    shot = st.camera_input("Ambil foto sepatu", key=f"{key}_fallback")
    return shot.getvalue() if shot is not None else None
