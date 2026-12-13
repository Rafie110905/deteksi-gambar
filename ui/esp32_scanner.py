"""
Komponen UI tab ESP32-CAM (ShoeSense-CAM) untuk halaman Scanner Streamlit.

Terhubung ke endpoint HTTP ESP32-CAM dari backend Python (bebas CORS):
- GET /status
- GET /capture
- GET /led?state=on|off
- UDP Broadcast port 4210 (SHOESENSE_DISCOVER)
"""
from __future__ import annotations

import time
from typing import Optional

import cv2
import streamlit as st

from core.esp32 import (
    DEFAULT_ESP32_URL,
    capture_esp32_image,
    discover_esp32,
    get_esp32_status,
    set_esp32_led,
    validate_esp32_url,
)
from core.features import compute_sha256, decode_image_bytes
from core.model import PredictionResult, ShoeClassifier
from core.storage import StorageManager
from ui.sound import SoundEvent
from ui.styles import render_verdict_card


def render_esp32_tab(storage: StorageManager, classifier: ShoeClassifier) -> Optional[SoundEvent]:
    """Merender tab kontrol & prediksi ESP32-CAM. Mengembalikan `SoundEvent` jika ada prediksi baru."""
    st.caption(
        "Hubungkan laptop ke Wi-Fi **ShoeSense-CAM** (password: `shoesense`) atau Wi-Fi kelas yang sama, "
        "lalu ambil foto langsung dari kamera ESP32-CAM tanpa perlu mengubah kode ESP32."
    )

    if "esp32_url_input" not in st.session_state:
        st.session_state["esp32_url_input"] = DEFAULT_ESP32_URL

    col_url, col_disc, col_stat = st.columns([2.2, 1.0, 0.9])
    with col_url:
        esp32_url = st.text_input(
            "Alamat URL ESP32-CAM",
            key="esp32_url_input",
            placeholder="http://192.168.4.1",
            help="Default hotspot ESP32: http://192.168.4.1 | Wi-Fi kelas: http://shoesense-cam.local",
        )
    with col_disc:
        st.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        btn_discover = st.button("🔍 Cari Otomatis", width="stretch", key="btn_esp32_discover")
    with col_stat:
        st.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        btn_status = st.button("📶 Cek Status", width="stretch", key="btn_esp32_status")

    if btn_discover:
        with st.spinner("Mencari ESP32-CAM (UDP 4210 & alamat default)..."):
            found = discover_esp32(timeout=2.0)
        if found is None:
            st.warning(
                "ESP32-CAM tidak ditemukan otomatis. Pastikan laptop terhubung ke Wi-Fi **ShoeSense-CAM** "
                "atau masukkan IP Wi-Fi kelas secara manual."
            )
        else:
            found_url, info = found
            st.session_state["esp32_url_input"] = found_url
            st.session_state["esp32_status_info"] = info
            st.success(f"ESP32-CAM ditemukan di `{found_url}`!")
            esp32_url = found_url

    if btn_status:
        try:
            info = get_esp32_status(esp32_url, timeout=2.5)
            st.session_state["esp32_status_info"] = info
            ready_txt = "Siap" if info.get("camera_ready", True) else "Belum Siap"
            st.success(
                f"Terhubung ke `{validate_esp32_url(esp32_url)}` · Kamera: **{ready_txt}** · "
                f"Device: `{info.get('device_id', '-')}` · RSSI: `{info.get('rssi', '-')}`"
            )
        except Exception as exc:
            st.error(f"Gagal cek status ESP32: {exc}")

    opt_col1, opt_col2 = st.columns([1.4, 1.6])
    with opt_col1:
        led_auto = st.toggle(
            "💡 Kontrol LED Indikator ESP32 Otomatis",
            value=True,
            key="esp32_led_auto",
            help="Menyalakan LED merah ESP32 (state=on) jika hasil BERANTAKAN, dan mematikan (state=off) jika RAPI.",
        )
    with opt_col2:
        btn_capture = st.button(
            "📡 Ambil Foto & Prediksi dari ESP32",
            type="primary",
            width="stretch",
            key="btn_esp32_capture",
        )

    pending_sound: Optional[SoundEvent] = None

    if btn_capture:
        try:
            safe_url = validate_esp32_url(esp32_url)
            with st.spinner(f"Mengambil foto dari {safe_url}/capture..."):
                raw_bytes = capture_esp32_image(safe_url, timeout=6.0)
                img_bgr = decode_image_bytes(raw_bytes)
                result: PredictionResult = classifier.predict_image(img_bgr)
                img_hash = compute_sha256(raw_bytes)
                fname = f"esp32_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                storage.record_scan(
                    source="esp32_cam",
                    filename=fname,
                    predicted_label=result.label,
                    prob_rapi=result.prob_rapi,
                    prob_berantakan=result.prob_berantakan,
                    confidence=result.confidence,
                    model_schema=result.schema_name,
                    img_bgr=img_bgr,
                    image_sha256=img_hash,
                )

            led_note = ""
            if led_auto:
                target_led = "on" if result.label == "berantakan" else "off"
                try:
                    set_esp32_led(safe_url, target_led, timeout=2.0)
                    led_note = f" · LED ESP32: `{target_led.upper()}`"
                except Exception as led_exc:
                    led_note = f" · Gagal atur LED ({led_exc})"

            st.session_state["esp32_last_img_rgb"] = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            st.session_state["esp32_last_result"] = result
            st.session_state["esp32_last_note"] = (
                f"Foto dari ESP32 ({safe_url}) berhasil disimpan ke riwayat Admin{led_note}."
            )
            pending_sound = SoundEvent(
                event_id=f"esp32_{int(time.time() * 1000)}_{img_hash[:10]}",
                label=result.label,
            )
        except Exception as exc:
            st.error(f"Gagal mengambil/memprediksi foto dari ESP32-CAM: {exc}")

    last_img_rgb = st.session_state.get("esp32_last_img_rgb")
    last_result: Optional[PredictionResult] = st.session_state.get("esp32_last_result")
    last_note: str = st.session_state.get("esp32_last_note", "")
    if last_img_rgb is not None and last_result is not None:
        col_img, col_res = st.columns([1, 1.1])
        with col_img:
            st.image(last_img_rgb, caption="Tangkapan ESP32-CAM (640×480)", width="stretch")
        with col_res:
            render_verdict_card(last_result, extra_note=last_note)

    return pending_sound
