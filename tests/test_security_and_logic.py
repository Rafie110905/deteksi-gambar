"""
Automated Logic, ML Pipeline, and Security Penetration Test Suite.
Jalankan: python tests/test_security_and_logic.py
"""
from __future__ import annotations

import io
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.auth import (
    change_password,
    login_admin,
    logout_admin,
    reset_rate_limit_state,
    verify_admin_token,
)
from core.features import (
    CV_69_NAMES,
    LEGACY_14_NAMES,
    MAX_UPLOAD_BYTES,
    NB_14_NAMES,
    SCHEMA_14,
    SCHEMA_69,
    SCHEMA_NB14,
    decode_image_bytes,
    extract_feature_vector,
    extract_features_14,
    extract_features_69,
    extract_features_nb14,
)
from core.esp32 import set_esp32_led, validate_esp32_url
from core.model import ShoeClassifier, evaluate_model_cv
from core.storage import StorageManager, sanitize_csv_cell
from ui.sound import SoundEvent, _load_audio_data_uri


def _make_jpeg_bytes(seed: int, size: tuple[int, int] = (128, 128), patterned: bool = False) -> bytes:
    rng = np.random.default_rng(seed)
    if patterned:
        # Pola terstruktur (garis vertikal/horizontal)
        img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        img[:, ::8] = (220, 210, 200)
        img[::8, :] = (180, 170, 160)
        noise = rng.integers(0, 15, size=(size[1], size[0], 3), dtype=np.uint8)
        img = cv2.add(img, noise)
    else:
        img = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_feature_extraction() -> None:
    raw = _make_jpeg_bytes(1, (300, 200))
    img = decode_image_bytes(raw)
    assert img.shape == (200, 300, 3)

    f69 = extract_features_69(img)
    assert len(f69) == 69, f"Expected 69 features, got {len(f69)}"
    assert list(f69.keys()) == CV_69_NAMES
    vec69 = extract_feature_vector(img, SCHEMA_69)
    assert len(vec69) == 69 and all(np.isfinite(v) for v in vec69)

    f14 = extract_features_14(img)
    assert len(f14) == 14, f"Expected 14 features, got {len(f14)}"
    assert list(f14.keys()) == LEGACY_14_NAMES
    vec14 = extract_feature_vector(img, SCHEMA_14)
    assert len(vec14) == 14 and all(np.isfinite(v) for v in vec14)

    fnb14 = extract_features_nb14(img)
    assert len(fnb14) == 14, f"Expected 14 notebook features, got {len(fnb14)}"
    assert list(fnb14.keys()) == NB_14_NAMES
    vec_nb14 = extract_feature_vector(img, SCHEMA_NB14)
    assert len(vec_nb14) == 14 and all(np.isfinite(v) for v in vec_nb14)
    print("[PASS] Feature extraction (69 CV, 14 Notebook & 14 legacy)")


def test_malformed_and_oversized_images() -> None:
    for bad in (b"", b"not an image at all", b"\x89PNG\r\n\x1a\nbroken"):
        try:
            decode_image_bytes(bad)
            raise AssertionError("Should have rejected malformed image")
        except ValueError:
            pass

    try:
        decode_image_bytes(b"0" * (MAX_UPLOAD_BYTES + 1))
        raise AssertionError("Should have rejected oversized upload")
    except ValueError:
        pass
    print("[PASS] Malformed & oversized image validation")


def test_storage_bootstrap_model_and_upgrade() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="shoe_test_"))
    try:
        # Copy dataset_sepatu_dengan_id.csv & log.json from project (prioritas nb14)
        shutil.copy(PROJECT_ROOT / "dataset_sepatu_dengan_id.csv", tmp / "dataset_sepatu_dengan_id.csv")
        shutil.copy(PROJECT_ROOT / "dataset_base.json", tmp / "dataset_base.json")
        shutil.copy(PROJECT_ROOT / "log.json", tmp / "log.json")

        storage = StorageManager(base_dir=tmp, default_admin_password="TestPassword123!")
        summary = storage.get_public_summary()
        assert summary["active_schema"] == SCHEMA_NB14
        assert summary["total_dataset"] == 194
        assert summary["rapi"] == 97 and summary["berantakan"] == 97
        assert summary["n_features"] == 14

        # Train & evaluate on nb14
        schema, X, y = storage.get_training_arrays()
        clf = ShoeClassifier(schema_name=schema, c_value=5.0).fit(X, y)
        assert clf.is_ready
        img = decode_image_bytes(_make_jpeg_bytes(42))
        pred = clf.predict_image(img)
        assert pred.label in ("rapi", "berantakan")
        assert abs((pred.prob_rapi + pred.prob_berantakan) - 1.0) < 1e-6

        ev = evaluate_model_cv(X, y, c_value=5.0)
        assert ev is not None and 0.6 < ev.cv_accuracy <= 1.0
        print(f"[PASS] Notebook 14-fitur (dataset_sepatu_dengan_id.csv, 194 data) & LOO-CV ({ev.cv_accuracy * 100:.1f}%)")

        # Public scan recording (filename berisi payload CSV formula injection)
        rec_id = storage.record_scan(
            source="kamera_jepret",
            filename="=SUM(A1:B9)_evil.jpg",
            predicted_label=pred.label,
            prob_rapi=pred.prob_rapi,
            prob_berantakan=pred.prob_berantakan,
            confidence=pred.confidence,
            model_schema=pred.schema_name,
            img_bgr=img,
        )
        assert rec_id > 0

        # Login admin
        ok, _, token = login_admin("TestPassword123!", storage.get_admin_password_hash(), client_key="t1")
        assert ok and token

        # Verify CSV injection sanitization
        csv_hist = storage.export_history_csv(token).decode("utf-8-sig")
        assert "'=SUM(A1:B9)_evil.jpg" in csv_hist, "CSV formula injection was not sanitized!"
        assert sanitize_csv_cell("+1+1") == "'+1+1"
        assert sanitize_csv_cell("  =SUM(A1:A2)") == "'  =SUM(A1:A2)"

        # Verify SQL injection in search query does not break DB
        sqli_res = storage.list_history(token, search_query="' OR 1=1; DROP TABLE scan_history; --")
        assert isinstance(sqli_res, list)
        all_hist = storage.list_history(token)
        assert len(all_hist) >= 1

        # Verify thumbnail readable & deletable + latest history helper
        latest = all_hist[0]
        latest_fast = storage.get_latest_history_item(token)
        assert latest_fast is not None and latest_fast.id == latest.id
        thumb = storage.read_capture_bytes(token, latest.image_file)
        assert thumb is not None and len(thumb) > 100
        assert storage.delete_history_item(token, latest.id)
        assert storage.read_capture_bytes(token, latest.image_file) is None

        # Verify sound assets & validation
        rapi_uri = _load_audio_data_uri("rapi")
        ber_uri = _load_audio_data_uri("berantakan")
        assert rapi_uri.startswith("data:audio/mpeg;base64,") and len(rapi_uri) > 1000
        assert ber_uri.startswith("data:audio/mpeg;base64,") and len(ber_uri) > 1000
        try:
            _load_audio_data_uri("../secret")
            raise AssertionError("Should reject invalid audio label")
        except ValueError:
            pass
        assert SoundEvent(event_id="e1", label="rapi").label == "rapi"

        # Test ZIP upgrade to 69 features (including malicious Zip Slip entries!)
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            for i in range(6):
                zf.writestr(f"dataset/rapi/rapi_{i}.jpg", _make_jpeg_bytes(100 + i, patterned=True))
                zf.writestr(f"dataset/berantakan/ber_{i}.jpg", _make_jpeg_bytes(200 + i, patterned=False))
            # Malicious entries
            zf.writestr("../../evil/rapi/pwn.jpg", _make_jpeg_bytes(999))
            zf.writestr("/abs/rapi/pwn2.jpg", _make_jpeg_bytes(998))
            zf.writestr("__MACOSX/rapi/._junk.jpg", b"junk")

        ok_n, skip_n = storage.import_dataset_zip_69(token, zbuf.getvalue(), replace_existing=True)
        assert ok_n == 12, f"Expected 12 valid images, got {ok_n}"
        assert skip_n >= 2, "Malicious Zip Slip entries should be skipped"

        summary69 = storage.get_public_summary()
        assert summary69["active_schema"] == SCHEMA_69
        assert summary69["n_features"] == 69
        assert summary69["total_dataset"] == 12

        # Export CSV 69 & re-import CSV 69
        exp_name, exp_csv = storage.export_dataset_csv(token)
        assert exp_name == "dataset_sepatu_fitur_lengkap.csv"
        reimported = storage.import_dataset_csv_69(token, exp_csv, replace_existing=True)
        assert reimported == 12

        # Switch back to nb14 (dataset_sepatu_dengan_id.csv) & auto-import nb14 CSV!
        avail = storage.get_available_schemas(token)
        assert SCHEMA_69 in avail and SCHEMA_NB14 in avail
        storage.set_active_schema(token, SCHEMA_NB14)
        assert storage.get_active_schema() == SCHEMA_NB14
        nb14_csv = (PROJECT_ROOT / "dataset_sepatu_dengan_id.csv").read_bytes()
        det_schema, det_n = storage.import_dataset_csv_auto(token, nb14_csv, replace_existing=True)
        assert det_schema == SCHEMA_NB14 and det_n == 194
        assert storage.get_active_schema() == SCHEMA_NB14

        # Switch back to cv69 and train/predict
        storage.set_active_schema(token, SCHEMA_69)
        s69, X69, y69 = storage.get_training_arrays()
        clf69 = ShoeClassifier(s69, c_value=5.0).fit(X69, y69)
        assert clf69.is_ready
        pred69 = clf69.predict_image(img)
        assert pred69.schema_name == SCHEMA_69
        print("[PASS] ZIP/CSV auto-detect (69 & 14), schema switch, Zip Slip, CSV injection & SQLi guard")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_security_pentest_auth_and_traversal() -> None:
    reset_rate_limit_state()
    tmp = Path(tempfile.mkdtemp(prefix="shoe_pentest_"))
    try:
        shutil.copy(PROJECT_ROOT / "dataset_base.json", tmp / "dataset_base.json")
        (tmp / "secret.txt").write_text("TOP_SECRET", encoding="utf-8")
        storage = StorageManager(base_dir=tmp, default_admin_password="AdminStrongPassword!")

        # 1. Bypass test: ALL admin functions MUST reject None / forged token
        bad_tokens = [None, "", "forged_token_12345", "admin123"]
        for bad in bad_tokens:
            calls = [
                lambda: storage.list_history(bad),
                lambda: storage.get_latest_history_item(bad),
                lambda: storage.get_history_stats(bad),
                lambda: storage.read_capture_bytes(bad, "any.jpg"),
                lambda: storage.delete_history_item(bad, 1),
                lambda: storage.clear_history(bad),
                lambda: storage.export_history_csv(bad),
                lambda: storage.list_dataset_rows(bad),
                lambda: storage.add_dataset_images(bad, "rapi", []),
                lambda: storage.delete_dataset_row(bad, 1),
                lambda: storage.import_dataset_csv_69(bad, b""),
                lambda: storage.import_dataset_csv_auto(bad, b""),
                lambda: storage.import_dataset_zip_69(bad, b""),
                lambda: storage.get_available_schemas(bad),
                lambda: storage.set_active_schema(bad, SCHEMA_NB14),
                lambda: storage.reset_dataset(bad),
                lambda: storage.export_dataset_csv(bad),
                lambda: storage.set_svm_c(bad, 10.0),
            ]
            for fn in calls:
                try:
                    fn()
                    raise AssertionError(f"Bypass succeeded with token={bad!r}!")
                except PermissionError:
                    pass
        print("[PASS] Auth bypass test (14/14 admin operations rejected unauthorized calls)")

        # 2. Brute-force lockout test
        for i in range(4):
            ok, msg, tok = login_admin("wrong", storage.get_admin_password_hash(), client_key="attacker")
            assert not ok and tok is None
        ok5, msg5, _ = login_admin("wrong", storage.get_admin_password_hash(), client_key="attacker")
        assert not ok5 and "dikunci" in msg5.lower()
        # Even correct password blocked during lockout!
        ok6, msg6, _ = login_admin(
            "AdminStrongPassword!", storage.get_admin_password_hash(), client_key="attacker"
        )
        assert not ok6 and "terlalu banyak" in msg6.lower()
        print("[PASS] Brute-force rate limit & lockout test")

        # 3. Valid login + Path traversal test
        ok, _, token_a = login_admin(
            "AdminStrongPassword!", storage.get_admin_password_hash(), client_key="legit_a"
        )
        ok_b, _, token_b = login_admin(
            "AdminStrongPassword!", storage.get_admin_password_hash(), client_key="legit_b"
        )
        assert ok and ok_b and token_a and token_b

        for evil_path in ("../app.db", "../../secret.txt", "captures/../../secret.txt", "..\\..\\secret.txt"):
            assert storage.read_capture_bytes(token_a, evil_path) is None
        print("[PASS] Path traversal read guard")

        # 4. Password change & session revocation test
        ok_pw, _ = change_password(
            token_a, "wrong_old", "NewStrongPass99!", storage.get_admin_password_hash(),
            storage.save_admin_password_hash_internal
        )
        assert not ok_pw
        ok_short, _ = change_password(
            token_a, "AdminStrongPassword!", "short", storage.get_admin_password_hash(),
            storage.save_admin_password_hash_internal
        )
        assert not ok_short
        ok_good, _ = change_password(
            token_a, "AdminStrongPassword!", "NewStrongPass99!", storage.get_admin_password_hash(),
            storage.save_admin_password_hash_internal
        )
        assert ok_good
        assert verify_admin_token(token_a)
        assert not verify_admin_token(token_b), "Other active sessions must be revoked on password change!"

        # 5. Logout invalidates token immediately
        logout_admin(token_a)
        assert not verify_admin_token(token_a)
        try:
            storage.clear_history(token_a)
            raise AssertionError("Logged-out token must be rejected")
        except PermissionError:
            pass
        print("[PASS] Password change, session revocation & logout invalidation")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_esp32_client_and_ssrf_guard():
    # Valid local/LAN targets
    assert validate_esp32_url("192.168.4.1") == "http://192.168.4.1"
    assert validate_esp32_url("http://192.168.4.1/") == "http://192.168.4.1"
    assert validate_esp32_url("http://shoesense-cam.local") == "http://shoesense-cam.local"
    assert validate_esp32_url("http://10.0.0.15:8080") == "http://10.0.0.15:8080"

    # SSRF / unsafe URLs must be rejected
    bad_urls = [
        "",
        "https://192.168.4.1",
        "file:///etc/passwd",
        "http://127.0.0.1:8091",
        "http://localhost:8501",
        "http://169.254.169.254",
        "http://8.8.8.8",
        "http://google.com",
        "http://user:pass@192.168.4.1",
        "http://192.168.4.1/capture?x=1",
    ]
    for bad in bad_urls:
        try:
            validate_esp32_url(bad)
            raise AssertionError(f"Unsafe ESP32 URL should be rejected: {bad}")
        except ValueError:
            pass

    # LED state validation
    try:
        set_esp32_led("http://192.168.4.1", "blink")
        raise AssertionError("Invalid LED state must be rejected")
    except ValueError:
        pass

    # Storage source "esp32_cam" must be preserved
    tmp = Path(tempfile.mkdtemp(prefix="shoe_esp32_"))
    try:
        storage = StorageManager(base_dir=tmp, default_admin_password="AdminStrongPassword!")
        img = np.full((64, 64, 3), 120, dtype=np.uint8)
        storage.record_scan(
            source="esp32_cam",
            filename="esp32_test.jpg",
            predicted_label="rapi",
            prob_rapi=0.9,
            prob_berantakan=0.1,
            confidence=0.9,
            model_schema="nb14",
            img_bgr=img,
        )
        ok, _, token = login_admin("AdminStrongPassword!", storage.get_admin_password_hash(), client_key="esp_test")
        assert ok and token
        rows = storage.list_history(token, source_filter="esp32_cam")
        assert len(rows) == 1 and rows[0].source == "esp32_cam"
        logout_admin(token)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("[PASS] ESP32 URL/SSRF guard, LED validation & esp32_cam history source")


if __name__ == "__main__":
    test_feature_extraction()
    test_malformed_and_oversized_images()
    test_storage_bootstrap_model_and_upgrade()
    test_security_pentest_auth_and_traversal()
    test_esp32_client_and_ssrf_guard()
    print("\nALL LOGIC & SECURITY PEN-TESTS PASSED 100%!")
