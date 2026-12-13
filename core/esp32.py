"""
Klien HTTP & UDP Auto-Discovery untuk ESP32-CAM (ShoeSense-CAM).

Spesifikasi sesuai PANDUAN_KELAS_ESP32.pdf:
- Default Hotspot AP : http://192.168.4.1
- Hostname Wi-Fi kelas: http://shoesense-cam.local
- GET /capture       : Mengembalikan gambar JPEG terbaru (640x480)
- GET /status        : Mengembalikan JSON status kamera (device_id, camera_ready, ip, rssi)
- GET /led?state=on|off : Mengontrol LED indikator merah di ESP32
- UDP Broadcast 4210 : Pesan "SHOESENSE_DISCOVER" -> membalas JSON info & IP ESP32

Keamanan:
- Validasi URL ketat (SSRF guard): hanya skema `http`, hanya IP privat LAN (`192.168.x.x`,
  `10.x.x.x`, `172.16-31.x.x`) atau hostname mDNS `.local`. Menolak loopback (`127.0.0.1`),
  link-local/metadata cloud (`169.254.169.254`), dan domain publik.
- Menolak HTTP redirect (3xx) dan membatasi ukuran payload serta timeout.
"""
from __future__ import annotations

import ipaddress
import json
import socket
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional, Tuple

from core.features import MAX_UPLOAD_BYTES

DEFAULT_ESP32_URL = "http://192.168.4.1"
MDNS_ESP32_URL = "http://shoesense-cam.local"
DISCOVERY_UDP_PORT = 4210
DISCOVERY_MESSAGE = b"SHOESENSE_DISCOVER"
MAX_JSON_BYTES = 64 * 1024  # 64 KB


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Mencegah SSRF lewat HTTP 3xx redirect ke host internal/metadata."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise ValueError("Redirect HTTP dari perangkat ESP32 tidak diizinkan.")


_HTTP_OPENER = urllib.request.build_opener(_NoRedirectHandler)


def _is_allowed_esp32_host(hostname: str) -> bool:
    host = (hostname or "").strip().lower()
    if not host:
        return False
    if host.endswith(".local") and len(host) > len(".local") and ".." not in host:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False

    # Hanya izinkan IPv4 privat LAN (tolak loopback, link-local 169.254.x.x, multicast, publik)
    return (
        ip.version == 4
        and ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_unspecified
    )


def validate_esp32_url(raw_url: str) -> str:
    """
    Memvalidasi dan menormalkan URL dasar ESP32-CAM.
    Melempar `ValueError` jika URL tidak aman (SSRF) atau formatnya salah.
    """
    cleaned = (raw_url or "").strip()
    if not cleaned:
        raise ValueError("Alamat URL ESP32 tidak boleh kosong.")
    if "://" not in cleaned:
        cleaned = f"http://{cleaned}"

    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme.lower() != "http":
        raise ValueError("Hanya protokol http:// yang didukung untuk ESP32-CAM lokal.")
    if parsed.username or parsed.password:
        raise ValueError("URL ESP32 tidak boleh mengandung kredensial.")
    if parsed.query or parsed.fragment:
        raise ValueError("URL dasar ESP32 tidak boleh mengandung query atau fragment.")
    if parsed.path not in ("", "/"):
        raise ValueError("Masukkan alamat dasar ESP32 saja (contoh: http://192.168.4.1).")

    hostname = parsed.hostname or ""
    if not _is_allowed_esp32_host(hostname):
        raise ValueError(
            "Alamat ESP32 ditolak demi keamanan: gunakan IP privat LAN (mis. 192.168.4.1) "
            "atau hostname .local (mis. shoesense-cam.local)."
        )

    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Nomor port URL ESP32 tidak valid.") from exc

    if port is not None and not (1 <= port <= 65535):
        raise ValueError("Nomor port URL ESP32 harus antara 1 dan 65535.")

    host_part = f"{hostname.lower()}:{port}" if port is not None else hostname.lower()
    return f"http://{host_part}"


def _http_get_bytes(url: str, timeout: float, max_bytes: int) -> bytes:
    req = urllib.request.Request(
        url,
        method="GET",
        headers={"User-Agent": "ShoeSense-Streamlit/1.0"},
    )
    try:
        with _HTTP_OPENER.open(req, timeout=float(timeout)) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                raise ValueError(f"ESP32 mengembalikan status HTTP {status}.")
            data = resp.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise ValueError("Respons dari ESP32 melebihi batas ukuran yang diizinkan.")
            return data
    except urllib.error.HTTPError as exc:
        raise ValueError(f"ESP32 mengembalikan error HTTP {exc.code}.") from exc
    except urllib.error.URLError as exc:
        raise ConnectionError(f"Gagal terhubung ke ESP32 ({exc.reason}).") from exc
    except TimeoutError as exc:
        raise ConnectionError("Koneksi ke ESP32 timeout. Pastikan Wi-Fi terhubung ke ShoeSense-CAM.") from exc


def get_esp32_status(base_url: str, timeout: float = 2.5) -> Dict[str, Any]:
    """Mengambil status perangkat ESP32-CAM dari endpoint `/status`."""
    safe_base = validate_esp32_url(base_url)
    raw = _http_get_bytes(f"{safe_base}/status", timeout=timeout, max_bytes=MAX_JSON_BYTES)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Respons /status dari ESP32 bukan JSON yang valid.") from exc
    if not isinstance(payload, dict):
        raise ValueError("Format JSON /status ESP32 tidak sesuai.")
    return payload


def capture_esp32_image(base_url: str, timeout: float = 6.0) -> bytes:
    """Mengambil 1 foto JPEG terbaru dari endpoint `/capture` ESP32-CAM."""
    safe_base = validate_esp32_url(base_url)
    raw = _http_get_bytes(f"{safe_base}/capture", timeout=timeout, max_bytes=MAX_UPLOAD_BYTES)
    if not raw:
        raise ValueError("ESP32 mengembalikan gambar kosong.")
    return raw


def set_esp32_led(base_url: str, state: str, timeout: float = 2.0) -> bool:
    """Menyalakan (`on`) atau mematikan (`off`) LED indikator di ESP32-CAM."""
    normalized_state = (state or "").strip().lower()
    if normalized_state not in ("on", "off"):
        raise ValueError("State LED harus 'on' atau 'off'.")
    safe_base = validate_esp32_url(base_url)
    _http_get_bytes(
        f"{safe_base}/led?state={normalized_state}",
        timeout=timeout,
        max_bytes=MAX_JSON_BYTES,
    )
    return True


def discover_esp32(timeout: float = 2.0) -> Optional[Tuple[str, Dict[str, Any]]]:
    """
    Mencari ESP32-CAM secara otomatis:
    1. UDP Broadcast port 4210 dengan pesan `SHOESENSE_DISCOVER`.
    2. Fallback probe ke `http://192.168.4.1` dan `http://shoesense-cam.local`.
    Mengembalikan `(validated_base_url, status_dict)` atau `None` jika tidak ditemukan.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.settimeout(min(1.5, float(timeout)))
            sock.sendto(DISCOVERY_MESSAGE, ("255.255.255.255", DISCOVERY_UDP_PORT))
            data, addr = sock.recvfrom(4096)
            try:
                info = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                info = {}
            candidate_ip = str(info.get("ip") or addr[0]).strip() if isinstance(info, dict) else addr[0]
            validated = validate_esp32_url(f"http://{candidate_ip}")
            if isinstance(info, dict) and info:
                return validated, info
            return validated, get_esp32_status(validated, timeout=1.5)
    except Exception:
        pass

    for candidate in (DEFAULT_ESP32_URL, MDNS_ESP32_URL):
        try:
            status = get_esp32_status(candidate, timeout=1.2)
            return candidate, status
        except Exception:
            continue

    return None
