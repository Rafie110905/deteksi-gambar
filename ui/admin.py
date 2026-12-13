"""
Panel Admin terproteksi autentikasi untuk:
1. Ringkasan sistem & evaluasi model (LOO-CV, overfitting gap, confusion matrix).
2. History klasifikasi & preview foto data yang dideteksi (filter, hapus, export CSV).
3. Kelola dataset latih & upgrade 1-klik ke model terbaik 69 fitur (Upload CSV / ZIP gambar).
4. Pengaturan parameter SVM `C` dan ganti password Admin.
"""
from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from core.auth import (
    MIN_PASSWORD_LENGTH,
    change_password,
    login_admin,
    logout_admin,
    verify_admin_token,
)
from core.features import SCHEMA_69, SCHEMA_NB14
from core.model import ShoeClassifier, evaluate_model_cv
from core.storage import StorageManager
from ui.sound import SoundEvent, render_sound_player


def _render_login_gate(storage: StorageManager) -> None:
    st.title("🔐 Login Panel Admin")
    st.caption("Masuk sebagai Admin untuk melihat riwayat klasifikasi, foto hasil scan, dan mengelola dataset.")

    with st.form("admin_login_form", clear_on_submit=True):
        pw = st.text_input("Password Admin", type="password", placeholder="Masukkan password admin")
        submitted = st.form_submit_button("Masuk", type="primary", width="stretch")

    if submitted:
        ok, msg, token = login_admin(pw, storage.get_admin_password_hash(), client_key="streamlit_admin")
        if ok and token:
            st.session_state["admin_token"] = token
            st.rerun()
        else:
            st.error(msg)


def _render_overview_tab(
    storage: StorageManager,
    classifier: ShoeClassifier,
    admin_token: str,
) -> None:
    summary = storage.get_public_summary()
    hist_stats = storage.get_history_stats(admin_token)

    if summary["active_schema"] == SCHEMA_69:
        st.success(
            "Model berjalan pada **Skema Terbaik 69 Fitur CV (Notebook Bagian 10–12)** "
            f"dengan SVM RBF (`C={summary['svm_c']}`)."
        )
    elif summary["active_schema"] == SCHEMA_NB14:
        st.info(
            "Model aktif menggunakan **`dataset_sepatu_dengan_id.csv` (14 fitur resmi Notebook Bagian 4–8, "
            f"{summary['total_dataset']} gambar)** dengan SVM RBF (`C={summary['svm_c']}`). "
            "Jika nanti tersedia `dataset_sepatu_fitur_lengkap.csv` (69 fitur) atau ZIP gambar asli, "
            "Anda dapat meng-upgrade model ke akurasi ~86% lewat tab **Kelola Dataset**."
        )
    else:
        st.warning(
            "Saat ini model masih berjalan pada **Skema Fallback 14 Fitur** (`dataset_base.json`). "
            "Untuk akurasi ~86% sesuai notebook, buka tab **Kelola Dataset** lalu upload "
            "`dataset_sepatu_fitur_lengkap.csv` atau file `.zip` berisi folder `rapi/` & `berantakan/`."
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Dataset Latih", summary["total_dataset"], f"{summary['n_features']} fitur")
    c2.metric("Dataset Rapi / Berantakan", f"{summary['rapi']} / {summary['berantakan']}")
    c3.metric("Total Riwayat Scan", hist_stats["total"], f"{hist_stats['with_image']} dgn foto")
    c4.metric("Hasil Scan (Rapi / Berantakan)", f"{hist_stats['rapi']} / {hist_stats['berantakan']}")

    st.divider()
    st.subheader("🧪 Evaluasi Validasi Silang (Anti-Overfitting)")
    st.caption(
        "Menggunakan Leave-One-Out CV (LOO-CV) jika data ≤ 300 gambar, atau 10-Fold Stratified CV jika > 300."
    )

    if st.button("Hitung Evaluasi Model Sekarang", type="primary", key="btn_eval_cv"):
        with st.spinner("Menjalankan validasi silang model SVM RBF..."):
            _, X, y = storage.get_training_arrays()
            report = evaluate_model_cv(X, y, c_value=summary["svm_c"])
        if report is None:
            st.warning("Validasi membutuhkan minimal 10 data latih dan minimal 5 gambar per kelas.")
        else:
            st.session_state["last_eval_report"] = report

    report = st.session_state.get("last_eval_report")
    if report is not None:
        m1, m2, m3 = st.columns(3)
        m1.metric(f"Akurasi {report.method}", f"{report.cv_accuracy * 100:.2f}%")
        m2.metric("Akurasi Data Latih", f"{report.train_accuracy * 100:.2f}%")
        m3.metric(
            "Selisih (Overfitting Gap)",
            f"{report.overfit_gap * 100:.2f} poin",
            help="Semakin kecil selisihnya, semakin baik kemampuan generalisasi model.",
        )

        col_cm, col_rep = st.columns(2)
        with col_cm:
            st.markdown("**Confusion Matrix**")
            cm_df = pd.DataFrame(
                report.confusion_matrix,
                index=["Aktual: Rapi", "Aktual: Berantakan"],
                columns=["Pred: Rapi", "Pred: Berantakan"],
            )
            st.dataframe(cm_df, width="stretch")
        with col_rep:
            st.markdown("**Classification Report**")
            rows = []
            for cls_name in ("rapi", "berantakan"):
                d = report.report_dict.get(cls_name, {})
                rows.append(
                    {
                        "Kelas": cls_name.capitalize(),
                        "Precision": f"{d.get('precision', 0) * 100:.1f}%",
                        "Recall": f"{d.get('recall', 0) * 100:.1f}%",
                        "F1-Score": f"{d.get('f1-score', 0) * 100:.1f}%",
                        "Support": int(d.get("support", 0)),
                    }
                )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_history_tab(storage: StorageManager, admin_token: str) -> None:
    st.subheader("🗂️ History Klasifikasi & Data Terdeteksi")

    f1, f2, f3 = st.columns([1, 1, 1.5])
    with f1:
        label_filter = st.selectbox(
            "Filter Hasil",
            options=["semua", "rapi", "berantakan"],
            format_func=lambda x: {"semua": "Semua Hasil", "rapi": "Rapi", "berantakan": "Berantakan"}[x],
            key="hist_filter_label",
        )
    with f2:
        source_filter = st.selectbox(
            "Filter Sumber",
            options=["semua", "kamera_jepret", "live_scan", "upload", "esp32_cam", "legacy_import"],
            format_func=lambda x: {
                "semua": "Semua Sumber",
                "kamera_jepret": "📷 Kamera Jepret",
                "live_scan": "🎥 Live Scan",
                "upload": "🖼️ Upload",
                "esp32_cam": "📡 ESP32-CAM",
                "legacy_import": "📦 Riwayat Lama",
            }[x],
            key="hist_filter_source",
        )
    with f3:
        search_q = st.text_input("Cari nama file / tanggal", placeholder="mis. 2026-11 atau kamera", key="hist_search")

    records = storage.list_history(
        admin_token,
        label_filter=None if label_filter == "semua" else label_filter,
        source_filter=source_filter,
        search_query=search_q,
        limit=200,
    )

    act1, act2, act3 = st.columns([1.2, 1.3, 1.2])
    with act1:
        csv_bytes = storage.export_history_csv(admin_token)
        st.download_button(
            "📥 Export History (CSV)",
            data=csv_bytes,
            file_name="riwayat_klasifikasi_sepatu.csv",
            mime="text/csv",
            width="stretch",
        )
    with act2:
        confirm_clear = st.checkbox("Konfirmasi hapus semua riwayat", key="confirm_clear_hist")
    with act3:
        if st.button(
            "🗑️ Hapus Semua Riwayat",
            disabled=not confirm_clear,
            width="stretch",
            key="btn_clear_all_hist",
        ):
            deleted = storage.clear_history(admin_token)
            st.success(f"{deleted} riwayat berhasil dihapus.")
            st.rerun()

    st.caption(f"Menampilkan **{len(records)}** data riwayat terbaru.")

    if not records:
        st.info("Belum ada riwayat klasifikasi yang sesuai filter.")
        return

    view_mode = st.radio(
        "Tampilan",
        options=["kartu", "tabel"],
        format_func=lambda x: "🖼️ Kartu + Foto Deteksi" if x == "kartu" else "📋 Tabel Ringkas",
        horizontal=True,
        key="hist_view_mode",
    )

    if view_mode == "tabel":
        df = pd.DataFrame(
            [
                {
                    "ID": r.id,
                    "Waktu": r.created_at,
                    "Sumber": r.source,
                    "File": r.filename,
                    "Hasil": r.predicted_label.upper(),
                    "Keyakinan": f"{r.confidence * 100:.1f}%",
                    "Rapi": f"{r.prob_rapi * 100:.1f}%",
                    "Berantakan": f"{r.prob_berantakan * 100:.1f}%",
                    "Skema": r.model_schema,
                    "Ada Foto": "Ya" if r.image_file else "Tidak",
                }
                for r in records
            ]
        )
        st.dataframe(df, width="stretch", hide_index=True)
    else:
        for rec in records[:60]:
            with st.container(border=True):
                col_thumb, col_info, col_del = st.columns([1.1, 2.5, 0.7])
                with col_thumb:
                    img_bytes = storage.read_capture_bytes(admin_token, rec.image_file)
                    if img_bytes:
                        st.image(img_bytes, width="stretch")
                    else:
                        st.caption("*(Tanpa foto tersimpan)*")
                with col_info:
                    badge = "✅ **RAPI**" if rec.predicted_label == "rapi" else "⚠️ **BERANTAKAN**"
                    st.markdown(f"{badge} — Keyakinan **{rec.confidence * 100:.1f}%**")
                    st.caption(
                        f"🕒 {rec.created_at} · Sumber: `{rec.source}` · File: `{rec.filename}` · Skema: `{rec.model_schema}`"
                    )
                    st.write(
                        f"Probabilitas → Rapi: **{rec.prob_rapi * 100:.1f}%** | "
                        f"Berantakan: **{rec.prob_berantakan * 100:.1f}%**"
                    )
                with col_del:
                    if st.button("🔊 Putar", key=f"play_hist_{rec.id}", width="stretch"):
                        st.session_state["admin_pending_sound_event"] = SoundEvent(
                            event_id=f"adm_manual_{rec.id}_{int(time.time() * 1000)}",
                            label=rec.predicted_label,
                        )
                        st.rerun()
                    if st.button("Hapus", key=f"del_hist_{rec.id}", width="stretch"):
                        storage.delete_history_item(admin_token, rec.id)
                        st.rerun()
        if len(records) > 60:
            st.caption("Menampilkan 60 kartu terbaru. Gunakan filter/pencarian atau Export CSV untuk melihat semua data.")


def _render_dataset_tab(storage: StorageManager, admin_token: str) -> None:
    st.subheader("🧠 Kelola Dataset & Pilih Skema Aktif")

    # 1. Pemilih Skema Dataset Aktif (bisa pindah bolak-balik cv69 <-> nb14 <-> legacy14)
    avail_schemas = storage.get_available_schemas(admin_token)
    active_schema = storage.get_active_schema()
    schema_labels = {
        SCHEMA_69: "69 Fitur Lengkap (dataset_sepatu_fitur_lengkap.csv — Notebook 10.3)",
        SCHEMA_NB14: "14 Fitur Notebook (dataset_sepatu_dengan_id.csv — Notebook 5)",
        "legacy14": "14 Fitur Fallback (dataset_base.json)",
    }

    if avail_schemas:
        with st.container(border=True):
            st.markdown("**🔀 Pilih Skema Dataset Aktif**")
            options = list(avail_schemas.keys())
            default_idx = options.index(active_schema) if active_schema in options else 0
            sel_col, btn_col = st.columns([2.5, 1])
            with sel_col:
                chosen_schema = st.selectbox(
                    "Skema model yang digunakan untuk klasifikasi",
                    options=options,
                    index=default_idx,
                    format_func=lambda s: f"{schema_labels.get(s, s)} · {avail_schemas[s]} data",
                    key="admin_select_schema",
                )
            with btn_col:
                st.write("")
                st.write("")
                if st.button(
                    "Aktifkan Skema",
                    type="primary",
                    disabled=(chosen_schema == active_schema),
                    width="stretch",
                    key="btn_switch_schema",
                ):
                    try:
                        storage.set_active_schema(admin_token, chosen_schema)
                        st.session_state.pop("last_eval_report", None)
                        st.success(f"Model berhasil berpindah ke skema `{chosen_schema}` dan dilatih ulang!")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Gagal mengganti skema: {exc}")

    with st.expander("📤 Impor CSV Dataset (69 Fitur / 14 Fitur) atau ZIP Gambar", expanded=False):
        st.caption(
            "Upload CSV akan **otomatis mendeteksi** apakah filenya berformat **69 fitur** "
            "(`dataset_sepatu_fitur_lengkap.csv`) atau **14 fitur** (`dataset_sepatu_dengan_id.csv`), "
            "lalu langsung mengaktifkannya."
        )
        up_col1, up_col2 = st.columns(2)

        with up_col1:
            st.markdown("**1. Upload CSV Dataset (Auto 69 / 14 Fitur)**")
            csv_file = st.file_uploader(
                "Pilih file CSV (`dataset_sepatu_fitur_lengkap.csv` atau `dataset_sepatu_dengan_id.csv`)",
                type=["csv"],
                key="admin_upload_csv_auto",
            )
            if csv_file is not None and st.button("Impor & Aktifkan CSV", type="primary", key="btn_import_csv_auto"):
                try:
                    imported_schema, n = storage.import_dataset_csv_auto(
                        admin_token, csv_file.getvalue(), replace_existing=True
                    )
                    st.session_state.pop("last_eval_report", None)
                    st.success(
                        f"Berhasil mengimpor {n} baris ke skema `{imported_schema}`. Model otomatis aktif & dilatih ulang!"
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Gagal impor CSV: {exc}")

        with up_col2:
            st.markdown("**2. Upload ZIP Gambar (`rapi/` & `berantakan/` → 69 Fitur)**")
            zip_file = st.file_uploader(
                "Pilih file ZIP dataset gambar",
                type=["zip"],
                key="admin_upload_zip69",
            )
            if zip_file is not None and st.button("Ekstrak 69 Fitur dari ZIP", type="primary", key="btn_import_zip69"):
                try:
                    with st.spinner("Mengekstrak 69 fitur CV dari seluruh gambar dalam ZIP..."):
                        ok_n, skip_n = storage.import_dataset_zip_69(
                            admin_token, zip_file.getvalue(), replace_existing=True
                        )
                    st.session_state.pop("last_eval_report", None)
                    st.success(
                        f"Selesai! {ok_n} gambar berhasil diekstrak ke 69 fitur ({skip_n} file dilewati). Model dilatih ulang!"
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Gagal ekstrak ZIP: {exc}")

    st.divider()
    st.markdown("**➕ Tambah Gambar Latih Baru ke Skema Aktif**")
    with st.form("admin_add_images_form", clear_on_submit=True):
        c_lab, c_files = st.columns([1, 2])
        with c_lab:
            new_label = st.selectbox("Label Gambar", options=["rapi", "berantakan"])
        with c_files:
            new_imgs = st.file_uploader(
                "Pilih satu atau beberapa gambar",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
                accept_multiple_files=True,
            )
        add_btn = st.form_submit_button("Tambah & Latih Ulang Model", type="primary")

    if add_btn:
        if not new_imgs:
            st.warning("Pilih minimal 1 gambar terlebih dahulu.")
        else:
            payload = [(f.name, f.getvalue()) for f in new_imgs]
            with st.spinner("Mengekstrak fitur & melatih ulang model..."):
                added, errs = storage.add_dataset_images(admin_token, new_label, payload)
            st.session_state.pop("last_eval_report", None)
            if added:
                st.success(f"{added} gambar ditambahkan ke kelas `{new_label}` dan model dilatih ulang.")
            if errs:
                st.warning("Sebagian file gagal diproses:\n- " + "\n- ".join(errs[:5]))
            if added:
                st.rerun()

    st.divider()
    rows = storage.list_dataset_rows(admin_token)
    exp_name, exp_bytes = storage.export_dataset_csv(admin_token)

    d1, d2, d3 = st.columns([1.2, 1.3, 1.2])
    with d1:
        st.download_button(
            f"📥 Export Dataset ({exp_name})",
            data=exp_bytes,
            file_name=exp_name,
            mime="text/csv",
            width="stretch",
        )
    with d2:
        confirm_reset = st.checkbox(
            f"Konfirmasi reset skema aktif (`{active_schema}`) ke bawaan", key="confirm_reset_ds"
        )
    with d3:
        if st.button("♻️ Reset Skema Aktif", disabled=not confirm_reset, width="stretch"):
            try:
                schema, cnt = storage.reset_dataset(admin_token, target_schema=active_schema)
                st.session_state.pop("last_eval_report", None)
                st.success(f"Skema `{schema}` berhasil direset ke file bawaan ({cnt} data).")
                st.rerun()
            except Exception as exc:
                st.error(f"Gagal reset dataset: {exc}")

    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        del_col1, del_col2 = st.columns([2, 1])
        with del_col1:
            row_id_to_del = st.number_input(
                "Hapus baris dataset berdasarkan ID",
                min_value=1,
                step=1,
                value=int(rows[0]["id"]),
                key="del_ds_id",
            )
        with del_col2:
            st.write("")
            st.write("")
            if st.button("Hapus ID Dataset", key="btn_del_ds_row", width="stretch"):
                if storage.delete_dataset_row(admin_token, int(row_id_to_del)):
                    st.session_state.pop("last_eval_report", None)
                    st.success(f"Baris dataset ID {int(row_id_to_del)} dihapus & model dilatih ulang.")
                    st.rerun()
                else:
                    st.warning("ID dataset tidak ditemukan.")
    else:
        st.info("Dataset kosong.")


def _render_settings_tab(storage: StorageManager, admin_token: str) -> None:
    st.subheader("⚙️ Pengaturan Model & Keamanan")

    st.markdown("**Hyperparameter SVM RBF (`C`)**")
    with st.form("svm_c_form"):
        c_val = st.number_input(
            "Parameter C (Notebook terbaik = 5.0)",
            min_value=0.1,
            max_value=100.0,
            value=float(storage.get_svm_c()),
            step=0.5,
            help="C kecil = batas lebih halus (mengurangi overfitting); C besar = lebih ketat mengikuti data latih.",
        )
        save_c = st.form_submit_button("Simpan & Latih Ulang", type="primary")
    if save_c:
        updated = storage.set_svm_c(admin_token, float(c_val))
        st.session_state.pop("last_eval_report", None)
        st.success(f"Parameter C diperbarui menjadi `{updated}` dan model dilatih ulang.")
        st.rerun()

    st.divider()
    st.markdown("**Ganti Password Admin**")
    with st.form("change_pw_form", clear_on_submit=True):
        old_pw = st.text_input("Password Lama", type="password")
        new_pw = st.text_input(f"Password Baru (minimal {MIN_PASSWORD_LENGTH} karakter)", type="password")
        confirm_pw = st.text_input("Konfirmasi Password Baru", type="password")
        pw_btn = st.form_submit_button("Perbarui Password", type="primary")

    if pw_btn:
        if new_pw != confirm_pw:
            st.error("Konfirmasi password baru tidak cocok.")
        else:
            ok, msg = change_password(
                token=admin_token,
                old_password=old_pw,
                new_password=new_pw,
                current_hash=storage.get_admin_password_hash(),
                save_hash_cb=storage.save_admin_password_hash_internal,
            )
            if ok:
                st.success(msg)
            else:
                st.error(msg)

    st.divider()
    st.info(
        "**Catatan Deployment HP & Penyimpanan:**\n"
        "- Akses kamera depan HP membutuhkan **HTTPS** (otomatis aktif saat di-deploy ke Streamlit Community Cloud).\n"
        "- Di Streamlit Community Cloud, penyimpanan SQLite & folder foto bersifat sementara (*ephemeral*) jika server reboot. "
        "Gunakan tombol **Export CSV** secara berkala untuk cadangan laporan."
    )


@st.fragment(run_every=4.0)
def _admin_live_monitor_tick(storage: StorageManager, admin_token: str) -> None:
    """Memeriksa apakah ada hasil klasifikasi baru dari halaman Public."""
    if not verify_admin_token(admin_token):
        return
    latest = storage.get_latest_history_item(admin_token)
    if latest is None:
        return
    last_seen = int(st.session_state.get("admin_last_seen_scan_id", 0))
    if latest.id > last_seen:
        st.session_state["admin_last_seen_scan_id"] = latest.id
        st.session_state["admin_pending_sound_event"] = SoundEvent(
            event_id=f"adm_live_{latest.id}",
            label=latest.predicted_label,
        )
        st.session_state["admin_live_alert_banner"] = (
            latest.predicted_label,
            latest.confidence,
            latest.source,
            latest.created_at,
        )
        st.rerun()


def render_admin_page(storage: StorageManager, classifier: ShoeClassifier) -> None:
    admin_token = st.session_state.get("admin_token")
    if not verify_admin_token(admin_token):
        st.session_state.pop("admin_token", None)
        _render_login_gate(storage)
        return

    head_col, out_col = st.columns([4, 1])
    with head_col:
        st.title("🛡️ Panel Admin")
    with out_col:
        st.write("")
        if st.button("Keluar", width="stretch", key="btn_admin_logout"):
            logout_admin(admin_token)
            st.session_state.pop("admin_token", None)
            st.session_state.pop("last_eval_report", None)
            st.session_state.pop("admin_last_seen_scan_id", None)
            st.session_state.pop("admin_pending_sound_event", None)
            st.session_state.pop("admin_live_alert_banner", None)
            st.rerun()

    if storage.is_default_password():
        st.warning(
            "Keamanan: Password Admin masih menggunakan password default. "
            "Silakan ganti di tab **Pengaturan** atau atur `ADMIN_PASSWORD` di Streamlit Secrets."
        )

    # Inisialisasi baseline ID terbaru agar riwayat lama tidak berbunyi saat baru login
    latest_item = storage.get_latest_history_item(admin_token)
    if "admin_last_seen_scan_id" not in st.session_state:
        st.session_state["admin_last_seen_scan_id"] = latest_item.id if latest_item else 0

    mon_c1, mon_c2, mon_c3 = st.columns([1.1, 1.2, 1.5])
    with mon_c1:
        admin_sound_enabled = st.toggle("🔊 Notif Suara Admin", value=True, key="admin_sound_enabled")
    with mon_c2:
        admin_live_monitor = st.toggle(
            "📡 Live Monitor (Auto 4 dtk)",
            value=True,
            key="admin_live_monitor",
            help="Otomatis mendeteksi hasil scan baru dari halaman Public dan membunyikan notif suara.",
        )
    with mon_c3:
        if latest_item is not None and st.button(
            f"🔊 Putar Hasil Terbaru ({latest_item.predicted_label.upper()})",
            width="stretch",
            key="btn_admin_replay_latest",
        ):
            st.session_state["admin_pending_sound_event"] = SoundEvent(
                event_id=f"adm_latest_{latest_item.id}_{int(time.time() * 1000)}",
                label=latest_item.predicted_label,
            )

    pending_admin_sound = st.session_state.pop("admin_pending_sound_event", None)
    render_sound_player(key="admin_sound_player", event=pending_admin_sound, enabled=admin_sound_enabled)

    live_banner = st.session_state.pop("admin_live_alert_banner", None)
    if live_banner is not None:
        b_label, b_conf, b_src, b_time = live_banner
        if b_label == "rapi":
            st.success(f"🔔 Hasil Scan Baru Masuk: **SEPATU RAPI** ({b_conf * 100:.1f}%) · {b_src} · {b_time}")
        else:
            st.error(f"🔔 Hasil Scan Baru Masuk: **SEPATU BERANTAKAN** ({b_conf * 100:.1f}%) · {b_src} · {b_time}")

    if admin_live_monitor:
        _admin_live_monitor_tick(storage, admin_token)

    tab_sum, tab_hist, tab_ds, tab_cfg = st.tabs(
        ["📊 Ringkasan & Evaluasi", "🗂️ History & Foto", "🧠 Kelola Dataset", "⚙️ Pengaturan"]
    )
    with tab_sum:
        _render_overview_tab(storage, classifier, admin_token)
    with tab_hist:
        _render_history_tab(storage, admin_token)
    with tab_ds:
        _render_dataset_tab(storage, admin_token)
    with tab_cfg:
        _render_settings_tab(storage, admin_token)
