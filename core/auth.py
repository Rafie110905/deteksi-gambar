"""
Modul autentikasi dan otorisasi Admin.

Fitur keamanan:
- Hash password menggunakan Werkzeug (`scrypt` / PBKDF2) yang kompatibel dengan config.json.
- Verifikasi token sesi server-side dengan TTL (sliding window 8 jam) & thread-safe.
- Rate limiting brute-force login (lockout sementara setelah 5 kegagalan beruntun).
- Gate otorisasi eksplisit `require_admin_token()` yang wajib dipanggil sebelum mutasi data sensitif.
"""
from __future__ import annotations

import hmac
import secrets
import threading
import time
from typing import Callable, Dict, Optional, Tuple

from werkzeug.security import check_password_hash, generate_password_hash

SESSION_TTL_SECONDS = 8 * 3600
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_SECONDS = 60
MIN_PASSWORD_LENGTH = 8

_LOCK = threading.Lock()
_ACTIVE_SESSIONS: Dict[str, float] = {}
_FAILED_ATTEMPTS: Dict[str, Tuple[int, float]] = {}  # client_key -> (count, lock_until_ts)


def hash_password(raw_password: str) -> str:
    """Menghasilkan hash password yang aman."""
    return generate_password_hash(raw_password)


def verify_password(password_hash: str, raw_password: str) -> bool:
    """Memverifikasi password terhadap hash secara aman."""
    if not password_hash or not raw_password:
        return False
    return check_password_hash(password_hash, raw_password)


def _prune_expired_sessions(now: float) -> None:
    expired = [tok for tok, exp in _ACTIVE_SESSIONS.items() if exp <= now]
    for tok in expired:
        _ACTIVE_SESSIONS.pop(tok, None)


def login_admin(
    password: str,
    stored_hash: str,
    client_key: str = "global",
) -> Tuple[bool, str, Optional[str]]:
    """
    Memvalidasi login admin dengan proteksi brute-force.
    Mengembalikan `(sukses, pesan, session_token)`.
    """
    now = time.time()
    with _LOCK:
        fail_count, lock_until = _FAILED_ATTEMPTS.get(client_key, (0, 0.0))
        if now < lock_until:
            remaining = int(lock_until - now) + 1
            return False, f"Terlalu banyak percobaan gagal. Coba lagi dalam {remaining} detik.", None

    if not password or not verify_password(stored_hash, password):
        time.sleep(0.4)  # Perlambat brute-force
        with _LOCK:
            fail_count, _ = _FAILED_ATTEMPTS.get(client_key, (0, 0.0))
            fail_count += 1
            if fail_count >= MAX_FAILED_ATTEMPTS:
                _FAILED_ATTEMPTS[client_key] = (0, time.time() + LOCKOUT_SECONDS)
                return (
                    False,
                    f"Password salah {MAX_FAILED_ATTEMPTS}x. Login dikunci selama {LOCKOUT_SECONDS} detik.",
                    None,
                )
            _FAILED_ATTEMPTS[client_key] = (fail_count, 0.0)
            sisa = MAX_FAILED_ATTEMPTS - fail_count
            return False, f"Password salah. Sisa percobaan: {sisa}.", None

    token = secrets.token_urlsafe(32)
    with _LOCK:
        _FAILED_ATTEMPTS.pop(client_key, None)
        _prune_expired_sessions(now)
        _ACTIVE_SESSIONS[token] = now + SESSION_TTL_SECONDS
    return True, "Berhasil masuk sebagai Admin.", token


def verify_admin_token(token: Optional[str]) -> bool:
    """Memeriksa apakah token sesi admin aktif dan belum kedaluwarsa."""
    if not token or not isinstance(token, str):
        return False
    now = time.time()
    with _LOCK:
        _prune_expired_sessions(now)
        matched_key = None
        for active_tok in _ACTIVE_SESSIONS:
            if hmac.compare_digest(active_tok, token):
                matched_key = active_tok
                break
        if matched_key is None:
            return False
        _ACTIVE_SESSIONS[matched_key] = now + SESSION_TTL_SECONDS
        return True


def require_admin_token(token: Optional[str]) -> None:
    """
    Gerbang otorisasi keras: wajib dipanggil sebelum mutasi data/dataset/pengaturan.
    Melempar `PermissionError` jika token tidak valid atau kosong.
    """
    if not verify_admin_token(token):
        raise PermissionError("Akses ditolak: sesi Admin tidak valid atau sudah berakhir.")


def logout_admin(token: Optional[str]) -> None:
    """Mencabut token sesi admin aktif."""
    if not token:
        return
    with _LOCK:
        for active_tok in list(_ACTIVE_SESSIONS.keys()):
            if hmac.compare_digest(active_tok, token):
                _ACTIVE_SESSIONS.pop(active_tok, None)


def revoke_other_sessions(keep_token: Optional[str] = None) -> None:
    """Mencabut semua sesi admin lain (misal setelah ganti password)."""
    with _LOCK:
        for active_tok in list(_ACTIVE_SESSIONS.keys()):
            if keep_token and hmac.compare_digest(active_tok, keep_token):
                continue
            _ACTIVE_SESSIONS.pop(active_tok, None)


def reset_rate_limit_state() -> None:
    """Helper internal khusus pengujian unit/pen-test."""
    with _LOCK:
        _FAILED_ATTEMPTS.clear()


def change_password(
    token: Optional[str],
    old_password: str,
    new_password: str,
    current_hash: str,
    save_hash_cb: Callable[[str], None],
) -> Tuple[bool, str]:
    """Mengganti password admin setelah memverifikasi token dan password lama."""
    require_admin_token(token)
    if not verify_password(current_hash, old_password):
        return False, "Password lama tidak sesuai."
    if len(new_password) < MIN_PASSWORD_LENGTH:
        return False, f"Password baru minimal {MIN_PASSWORD_LENGTH} karakter."
    if new_password == old_password:
        return False, "Password baru tidak boleh sama dengan password lama."

    new_hash = hash_password(new_password)
    save_hash_cb(new_hash)
    revoke_other_sessions(keep_token=token)
    return True, "Password Admin berhasil diperbarui."
