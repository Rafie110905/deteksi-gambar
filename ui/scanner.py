"""
Halaman Scanner publik untuk pengguna HP / desktop.

Menyediakan 3 mode lengkap:
1. Jepret Kamera Depan (`st.camera_input`) — langsung klasifikasi & simpan otomatis ke history.
2. Live Scan Real-Time (`streamlit-webrtc`) — kamera depan (`facingMode: "user"`) dengan overlay
   hasil langsung di video, tombol simpan manual, serta opsi auto-simpan berkala.
3. Upload Gambar — pilih foto dari galeri HP atau komputer.
"""
from __future__ import annotations

import collections
import threading
import time
from typing import Deque, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from core.features import compute_sha256, decode_image_bytes
from core.model import PredictionResult, ShoeClassifier
from core.storage import StorageManager
from ui.camera_capture import render_rear_camera_capture
from ui.esp32_scanner import render_esp32_tab
from ui.sound import SoundEvent, render_sound_player
from ui.styles import render_schema_badge, render_verdict_card

try:
    import av
    from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, WebRtcMode, webrtc_streamer

    WEBRTC_AVAILABLE = True
except Exception:
    WEBRTC_AVAILABLE = False
    VideoProcessorBase = object  # type: ignore[assignment,misc]

RTC_CONFIG = (
    RTCConfiguration(
        {
            "iceServers": [
                {"urls": ["stun:stun.l.google.com:19302"]},
                {"urls": ["stun:stun1.l.google.com:19302"]},
            ]
        }
    )
    if WEBRTC_AVAILABLE
    else None
)


class LiveShoeProcessor(VideoProcessorBase):
    """Processor frame WebRTC: menjalankan ekstraksi fitur & SVM secara throttled + smoothing."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.classifier: Optional[ShoeClassifier] = None
        self.storage: Optional[StorageManager] = None
        self.auto_save: bool = False
        self.auto_save_interval: float = 8.0
        self.infer_interval: float = 0.55

        self._last_infer_ts: float = 0.0
        self._last_auto_save_ts: float = 0.0
        self._prob_window: Deque[float] = collections.deque(maxlen=5)
        self._latest_result: Optional[PredictionResult] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._auto_saved_count: int = 0

    def configure(
        self,
        classifier: ShoeClassifier,
        storage: StorageManager,
        auto_save: bool,
        auto_save_interval: float,
    ) -> None:
        with self._lock:
            self.classifier = classifier
            self.storage = storage
            self.auto_save = auto_save
            self.auto_save_interval = max(3.0, float(auto_save_interval))

    def get_latest_snapshot(self) -> Tuple[Optional[PredictionResult], Optional[np.ndarray], int]:
        with self._lock:
            frame_copy = self._latest_frame.copy() if self._latest_frame is not None else None
            return self._latest_result, frame_copy, self._auto_saved_count

    def _draw_overlay(self, img_bgr: np.ndarray, res: Optional[PredictionResult]) -> np.ndarray:
        out = img_bgr.copy()
        h, w = out.shape[:2]
        bar_h = max(54, int(h * 0.14))
        overlay = out.copy()

        if res is None:
            cv2.rectangle(overlay, (0, 0), (w, bar_h), (30, 41, 59), -1)
            cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)
            cv2.putText(
                out,
                "Memindai sepatu...",
                (14, int(bar_h * 0.62)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            return out

        is_rapi = res.label == "rapi"
        bg_color = (60, 145, 35) if is_rapi else (38, 52, 210)  # BGR: hijau / merah
        text = f"{'RAPI' if is_rapi else 'BERANTAKAN'}  {res.confidence * 100:.0f}%"
        sub = f"Rapi {res.prob_rapi * 100:.0f}% | Berantakan {res.prob_berantakan * 100:.0f}%"

        cv2.rectangle(overlay, (0, 0), (w, bar_h), bg_color, -1)
        cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)

        font_scale = max(0.65, min(1.05, w / 560.0))
        cv2.putText(
            out,
            text,
            (14, int(bar_h * 0.52)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            sub,
            (14, int(bar_h * 0.86)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.45, font_scale * 0.58),
            (240, 248, 255),
            1,
            cv2.LINE_AA,
        )
        return out

    def recv(self, frame):  # type: ignore[override]
        img_bgr = frame.to_ndarray(format="bgr24")
        now = time.monotonic()

        with self._lock:
            clf = self.classifier
            storage = self.storage
            auto_save = self.auto_save
            auto_interval = self.auto_save_interval
            should_infer = clf is not None and clf.is_ready and (now - self._last_infer_ts >= self.infer_interval)
            current_res = self._latest_result

        if should_infer and clf is not None:
            try:
                raw_res = clf.predict_image(img_bgr)
                with self._lock:
                    self._last_infer_ts = now
                    self._prob_window.append(raw_res.prob_berantakan)
                    avg_ber = float(sum(self._prob_window) / len(self._prob_window))
                    avg_rapi = 1.0 - avg_ber
                    is_ber = avg_ber >= 0.5
                    smoothed = PredictionResult(
                        label="berantakan" if is_ber else "rapi",
                        prob_rapi=avg_rapi,
                        prob_berantakan=avg_ber,
                        confidence=avg_ber if is_ber else avg_rapi,
                        schema_name=raw_res.schema_name,
                    )
                    self._latest_result = smoothed
                    self._latest_frame = img_bgr.copy()
                    current_res = smoothed

                    do_auto_save = (
                        auto_save
                        and storage is not None
                        and (now - self._last_auto_save_ts >= auto_interval)
                    )
                    if do_auto_save:
                        self._last_auto_save_ts = now

                if do_auto_save and storage is not None and current_res is not None:
                    try:
                        storage.record_scan(
                            source="live_scan",
                            filename="live_kamera.jpg",
                            predicted_label=current_res.label,
                            prob_rapi=current_res.prob_rapi,
                            prob_berantakan=current_res.prob_berantakan,
                            confidence=current_res.confidence,
                            model_schema=current_res.schema_name,
                            img_bgr=img_bgr,
                        )
                        with self._lock:
                            self._auto_saved_count += 1
                    except Exception:
                        pass
            except Exception:
                pass

        annotated = self._draw_overlay(img_bgr, current_res)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


def _process_and_save_once(
    raw_bytes: bytes,
    filename: str,
    source: str,
    session_sha_key: str,
    classifier: ShoeClassifier,
    storage: StorageManager,
) -> Tuple[np.ndarray, PredictionResult, bool, str]:
    """Mendekode gambar, memprediksi, dan menyimpan ke history sekali per gambar unik."""
    img_bgr = decode_image_bytes(raw_bytes)
    img_hash = compute_sha256(raw_bytes)
    result = classifier.predict_image(img_bgr)

    already_saved = st.session_state.get(session_sha_key) == img_hash
    if not already_saved:
        storage.record_scan(
            source=source,
            filename=filename,
            predicted_label=result.label,
            prob_rapi=result.prob_rapi,
            prob_berantakan=result.prob_berantakan,
            confidence=result.confidence,
            model_schema=result.schema_name,
            img_bgr=img_bgr,
            image_sha256=img_hash,
        )
        st.session_state[session_sha_key] = img_hash
    return img_bgr, result, not already_saved, img_hash


@st.fragment(run_every=2.0)
def _render_live_status_monitor(processor: LiveShoeProcessor, sound_enabled: bool) -> None:
    """Memantau hasil live scan berkala dan memutar notif suara saat status berubah."""
    latest_res, _, auto_cnt = processor.get_latest_snapshot()
    if auto_cnt > 0:
        st.caption(f"Auto-simpan telah mencatat **{auto_cnt}** hasil pada sesi ini.")

    if latest_res is None:
        return

    is_rapi = latest_res.label == "rapi"
    badge = "✅ **SEPATU RAPI**" if is_rapi else "⚠️ **SEPATU BERANTAKAN**"
    (st.success if is_rapi else st.error)(
        f"{badge} — Keyakinan **{latest_res.confidence * 100:.1f}%** "
        f"(Rapi {latest_res.prob_rapi * 100:.0f}% | Berantakan {latest_res.prob_berantakan * 100:.0f}%)"
    )

    now = time.monotonic()
    last_label = st.session_state.get("live_last_sound_label")
    last_ts = float(st.session_state.get("live_last_sound_ts", 0.0))
    cooldown_ok = (now - last_ts) >= 9.5
    live_event: Optional[SoundEvent] = None

    if sound_enabled and latest_res.label != last_label and cooldown_ok:
        st.session_state["live_last_sound_label"] = latest_res.label
        st.session_state["live_last_sound_ts"] = now
        live_event = SoundEvent(
            event_id=f"live_{int(time.time() * 1000)}_{latest_res.label}",
            label=latest_res.label,
        )

    if live_event is not None:
        render_sound_player(key="public_live_sound_player", event=live_event, enabled=sound_enabled)


def render_scanner_page(storage: StorageManager, classifier: ShoeClassifier) -> None:
    st.title("👟 Deteksi Kerapian Sepatu")
    top_col1, top_col2 = st.columns([2.5, 1.2])
    with top_col1:
        summary = storage.get_public_summary()
        render_schema_badge(summary["active_schema"], summary["n_features"], summary["total_dataset"])
    with top_col2:
        sound_enabled = st.toggle("🔊 Notif Suara Otomatis", value=True, key="public_sound_enabled")

    sound_slot = st.container()
    pending_public_sound: Optional[SoundEvent] = None

    if not classifier.is_ready:
        st.error(
            "Model klasifikasi belum siap karena jumlah dataset kurang dari 5 gambar per kelas "
            "(`rapi` & `berantakan`). Silakan lengkapi dataset melalui **Menu Admin**."
        )
        with sound_slot:
            render_sound_player(key="public_sound_player", event=None, enabled=sound_enabled)
        return

    tab_capture, tab_live, tab_upload, tab_esp32 = st.tabs(
        ["📷 Jepret Kamera", "🎥 Live Scan (Real-Time)", "🖼️ Upload Gambar", "📡 ESP32-CAM"]
    )

    # -------------------------------------------------------------- TAB 1: JEPRET KAMERA (DEFAULT BELAKANG)
    with tab_capture:
        st.caption(
            "Default langsung menggunakan **kamera belakang HP** (bisa klik **Ganti Kamera** jika ingin kamera depan, "
            "atau pakai tombol **Kamera Belakang Bawaan HP**). Hasil klasifikasi langsung muncul dan tercatat ke riwayat Admin."
        )
        captured_bytes = render_rear_camera_capture(key="shoe_camera_capture")
        if captured_bytes is not None:
            try:
                img_bgr, result, newly_saved, img_hash = _process_and_save_once(
                    raw_bytes=captured_bytes,
                    filename="kamera_jepret.jpg",
                    source="kamera_jepret",
                    session_sha_key="last_capture_sha",
                    classifier=classifier,
                    storage=storage,
                )
                st.session_state["last_capture_preview"] = (
                    cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                    result,
                    newly_saved,
                )
                if st.session_state.get("last_capture_sound_sha") != img_hash:
                    st.session_state["last_capture_sound_sha"] = img_hash
                    pending_public_sound = SoundEvent(
                        event_id=f"cap_{img_hash[:16]}",
                        label=result.label,
                    )
            except ValueError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Gagal memproses foto kamera: {exc}")

        last_preview = st.session_state.get("last_capture_preview")
        if last_preview is not None:
            prev_rgb, prev_res, prev_saved = last_preview
            col_img, col_res = st.columns([1, 1.15])
            with col_img:
                st.image(prev_rgb, caption="Foto terakhir yang dijepret", width="stretch")
            with col_res:
                note = (
                    "Tersimpan otomatis ke riwayat Admin."
                    if prev_saved
                    else "Hasil foto ini sudah tercatat di riwayat."
                )
                render_verdict_card(prev_res, extra_note=note)

    # -------------------------------------------------------------- TAB 2: LIVE SCAN REAL-TIME
    with tab_live:
        st.caption(
            "Mode **Live Scan** memindai **kamera belakang HP** secara real-time dan menampilkan status "
            "`RAPI` / `BERANTAKAN` langsung di layar video. Suara otomatis berbunyi saat status berubah (jeda ~10 dtk)."
        )
        if not WEBRTC_AVAILABLE:
            st.warning(
                "Paket `streamlit-webrtc` / `av` belum terpasang di lingkungan ini. "
                "Gunakan tab **Jepret Kamera** atau pasang dependensi dari `requirements.txt`."
            )
        else:
            col_cam, col_auto = st.columns([1.1, 1.2])
            with col_cam:
                cam_choice = st.radio(
                    "Pilih Kamera HP",
                    options=["belakang", "depan"],
                    format_func=lambda x: "📸 Kamera Belakang (Default)" if x == "belakang" else "📱 Kamera Depan",
                    horizontal=True,
                    key="live_cam_facing",
                )
            with col_auto:
                auto_save = st.toggle(
                    "Auto-simpan berkala ke History",
                    value=False,
                    key="live_auto_save",
                    help="Jika aktif, hasil scan otomatis dicatat ke history Admin sesuai interval.",
                )
                auto_interval = (
                    st.slider("Interval auto-simpan (detik)", 5, 30, 10, key="live_auto_interval")
                    if auto_save
                    else 10
                )

            facing_mode = "user" if cam_choice == "depan" else "environment"
            webrtc_ctx = None
            try:
                webrtc_ctx = webrtc_streamer(
                    key=f"shoe-live-scan-{facing_mode}",
                    mode=WebRtcMode.SENDRECV,
                    rtc_configuration=RTC_CONFIG,
                    video_processor_factory=LiveShoeProcessor,
                    media_stream_constraints={
                        "video": {
                            "facingMode": {"ideal": facing_mode},
                            "width": {"ideal": 640},
                            "height": {"ideal": 480},
                        },
                        "audio": False,
                    },
                    async_processing=True,
                )
            except Exception as exc:
                st.warning(
                    f"Live Scan WebRTC tidak tersedia di sesi ini ({exc}). "
                    "Gunakan tab **Jepret Kamera** untuk memotret langsung."
                )

            if webrtc_ctx is not None and webrtc_ctx.video_processor is not None:
                webrtc_ctx.video_processor.configure(
                    classifier=classifier,
                    storage=storage,
                    auto_save=auto_save,
                    auto_save_interval=float(auto_interval),
                )

                act_col1, act_col2 = st.columns(2)
                with act_col1:
                    save_now = st.button(
                        "💾 Simpan / Catat Hasil Sekarang",
                        type="primary",
                        width="stretch",
                        key="btn_save_live_now",
                    )
                with act_col2:
                    refresh_live = st.button(
                        "🔄 Tampilkan Detail Hasil Terakhir",
                        width="stretch",
                        key="btn_refresh_live",
                    )

                latest_res, latest_frame, _ = webrtc_ctx.video_processor.get_latest_snapshot()

                if save_now:
                    if latest_res is None or latest_frame is None:
                        st.warning("Belum ada frame yang terdeteksi. Tunggu 1–2 detik setelah kamera menyala.")
                    else:
                        storage.record_scan(
                            source="live_scan",
                            filename="live_scan_manual.jpg",
                            predicted_label=latest_res.label,
                            prob_rapi=latest_res.prob_rapi,
                            prob_berantakan=latest_res.prob_berantakan,
                            confidence=latest_res.confidence,
                            model_schema=latest_res.schema_name,
                            img_bgr=latest_frame,
                        )
                        st.success("Hasil live scan & fotonya berhasil dicatat ke riwayat Admin!")
                        render_verdict_card(latest_res, extra_note="Baru saja disimpan ke riwayat Admin.")
                        st.session_state["live_last_sound_label"] = latest_res.label
                        st.session_state["live_last_sound_ts"] = time.monotonic()
                        pending_public_sound = SoundEvent(
                            event_id=f"livesave_{int(time.time() * 1000)}_{latest_res.label}",
                            label=latest_res.label,
                        )
                elif refresh_live:
                    if latest_res is None:
                        st.info("Kamera sedang memproses frame pertama...")
                    else:
                        render_verdict_card(
                            latest_res,
                            extra_note="Cuplikan live terbaru (tekan Simpan jika ingin mencatat ke history).",
                        )
                        pending_public_sound = SoundEvent(
                            event_id=f"livemanual_{int(time.time() * 1000)}_{latest_res.label}",
                            label=latest_res.label,
                        )

                _render_live_status_monitor(webrtc_ctx.video_processor, sound_enabled)

    # -------------------------------------------------------------- TAB 3: UPLOAD GAMBAR
    with tab_upload:
        st.caption("Pilih foto sepatu dari galeri HP atau komputer (maksimal 10 MB).")
        uploaded = st.file_uploader(
            "Upload foto sepatu",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            key="shoe_file_uploader",
        )
        if uploaded is not None:
            try:
                raw_bytes = uploaded.getvalue()
                img_bgr, result, newly_saved, img_hash = _process_and_save_once(
                    raw_bytes=raw_bytes,
                    filename=uploaded.name,
                    source="upload",
                    session_sha_key="last_upload_sha",
                    classifier=classifier,
                    storage=storage,
                )
                if st.session_state.get("last_upload_sound_sha") != img_hash:
                    st.session_state["last_upload_sound_sha"] = img_hash
                    pending_public_sound = SoundEvent(
                        event_id=f"up_{img_hash[:16]}",
                        label=result.label,
                    )
                col_img, col_res = st.columns([1, 1.1])
                with col_img:
                    st.image(
                        cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                        caption=uploaded.name,
                        width="stretch",
                    )
                with col_res:
                    note = (
                        "Tersimpan otomatis ke riwayat Admin."
                        if newly_saved
                        else "Hasil upload ini sudah tercatat di riwayat."
                    )
                    render_verdict_card(result, extra_note=note)
            except ValueError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Gagal memproses file gambar: {exc}")

    # -------------------------------------------------------------- TAB 4: ESP32-CAM
    with tab_esp32:
        esp32_sound = render_esp32_tab(storage, classifier)
        if esp32_sound is not None:
            pending_public_sound = esp32_sound

    with sound_slot:
        render_sound_player(key="public_sound_player", event=pending_public_sound, enabled=sound_enabled)
