"""
Modul penyimpanan persisten (SQLite + file thumbnail terisolasi) dan manajemen dataset.

Menjamin:
- Query SQL berparameter (anti SQL Injection).
- Proteksi path traversal untuk baca/hapus foto hasil deteksi.
- Otorisasi wajib (`require_admin_token`) pada seluruh operasi baca sensitif & mutasi admin.
- Proteksi Zip Slip, Zip Bomb, dan CSV Formula Injection.
"""
from __future__ import annotations

import csv
import io
import json
import os
import sqlite3
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.auth import hash_password, require_admin_token
from core.features import (
    ALLOWED_EXTENSIONS,
    CV_69_NAMES,
    LEGACY_14_NAMES,
    NB_14_NAMES,
    SCHEMA_14,
    SCHEMA_69,
    SCHEMA_NB14,
    compute_sha256,
    decode_image_bytes,
    encode_thumbnail_jpeg,
    extract_feature_vector,
    get_feature_names,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
LABELS = ("rapi", "berantakan")
LABEL_TO_INT = {"rapi": 0, "berantakan": 1}

MAX_HISTORY_ROWS = 2000
MAX_ZIP_FILES = 2000
MAX_ZIP_UNCOMPRESSED_BYTES = 200 * 1024 * 1024  # 200 MB
DEFAULT_SVM_C = 5.0


@dataclass
class HistoryRecord:
    id: int
    created_at: str
    source: str
    filename: str
    predicted_label: str
    prob_rapi: float
    prob_berantakan: float
    confidence: float
    model_schema: str
    image_file: Optional[str]
    image_sha256: Optional[str]


def sanitize_csv_cell(value: Any) -> Any:
    """Mencegah CSV Formula Injection saat file dibuka di Excel/Google Sheets."""
    if isinstance(value, str) and value:
        stripped = value.lstrip(" \t\r\n")
        if value[0] in ("=", "+", "-", "@", "\t", "\r") or (
            stripped and stripped[0] in ("=", "+", "-", "@")
        ):
            return "'" + value
    return value


def _rows_to_csv_bytes(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    for row in rows:
        writer.writerow([sanitize_csv_cell(cell) for cell in row])
    return buf.getvalue().encode("utf-8-sig")


class StorageManager:
    """Pengelola database SQLite, file gambar tangkapan, dataset, dan pengaturan."""

    def __init__(self, base_dir: Optional[Path] = None, default_admin_password: Optional[str] = None):
        self.base_dir = Path(base_dir).resolve() if base_dir else PROJECT_DIR
        self.data_dir = self.base_dir / "data"
        self.captures_dir = self.data_dir / "captures"
        self.db_path = self.data_dir / "app.db"
        self._lock = threading.Lock()
        self._default_admin_password = default_admin_password

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._bootstrap_initial_data()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS scan_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    predicted_label TEXT NOT NULL,
                    prob_rapi REAL NOT NULL,
                    prob_berantakan REAL NOT NULL,
                    confidence REAL NOT NULL,
                    model_schema TEXT NOT NULL,
                    image_file TEXT,
                    image_sha256 TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_history_created ON scan_history(id DESC);

                CREATE TABLE IF NOT EXISTS dataset_rows (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    schema_name TEXT NOT NULL,
                    label INTEGER NOT NULL,
                    image_name TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_dataset_schema ON dataset_rows(schema_name, id);
                """
            )

    def _get_setting(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def _set_setting(self, conn: sqlite3.Connection, key: str, value: str) -> None:
        conn.execute(
            "INSERT INTO settings(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, str(value)),
        )

    def _bump_dataset_version(self, conn: sqlite3.Connection) -> None:
        row = conn.execute("SELECT value FROM settings WHERE key = 'dataset_version'").fetchone()
        ver = int(row["value"]) + 1 if row else 1
        self._set_setting(conn, "dataset_version", str(ver))

    def _bootstrap_initial_data(self) -> None:
        with self._lock, self._connect() as conn:
            # 1. Pengaturan default SVM C
            if not conn.execute("SELECT 1 FROM settings WHERE key = 'svm_c'").fetchone():
                self._set_setting(conn, "svm_c", str(DEFAULT_SVM_C))

            # 2. Password admin awal: env/secrets -> config.json -> default lokal "admin123"
            if not conn.execute("SELECT 1 FROM settings WHERE key = 'admin_pw_hash'").fetchone():
                env_pw = self._default_admin_password or os.environ.get("ADMIN_PASSWORD", "").strip()
                pw_hash = ""
                is_default = "0"
                if env_pw:
                    pw_hash = hash_password(env_pw)
                else:
                    cfg_path = self.base_dir / "config.json"
                    if cfg_path.exists():
                        try:
                            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                            if isinstance(cfg.get("pw"), str) and cfg["pw"]:
                                pw_hash = cfg["pw"]
                                is_default = "1"
                        except Exception:
                            pass
                if not pw_hash:
                    pw_hash = hash_password("admin123")
                    is_default = "1"
                self._set_setting(conn, "admin_pw_hash", pw_hash)
                self._set_setting(conn, "is_default_pw", is_default)

            # 3. Bootstrap dataset awal & sinkronisasi otomatis CSV notebook yang baru ditaruh di folder
            c69 = conn.execute(
                "SELECT COUNT(*) AS c FROM dataset_rows WHERE schema_name = ?", (SCHEMA_69,)
            ).fetchone()["c"]
            c_nb14 = conn.execute(
                "SELECT COUNT(*) AS c FROM dataset_rows WHERE schema_name = ?", (SCHEMA_NB14,)
            ).fetchone()["c"]
            ds_count = conn.execute("SELECT COUNT(*) AS c FROM dataset_rows").fetchone()["c"]

            if ds_count == 0:
                imported = self._import_default_files_locked(conn)
                if imported > 0:
                    self._bump_dataset_version(conn)
            else:
                # Jika user menaruh CSV resmi notebook di folder setelah app pernah dijalankan, impor otomatis
                csv69 = self.base_dir / "dataset_sepatu_fitur_lengkap.csv"
                csv14 = self.base_dir / "dataset_sepatu_dengan_id.csv"
                if c69 == 0 and csv69.exists():
                    rows = self._parse_csv_by_schema(csv69.read_bytes(), SCHEMA_69)
                    if rows:
                        now = time.strftime("%Y-%m-%d %H:%M:%S")
                        conn.executemany(
                            "INSERT INTO dataset_rows(schema_name, label, image_name, features_json, created_at) "
                            "VALUES (?, ?, ?, ?, ?)",
                            [(SCHEMA_69, lab, name, json.dumps(vec), now) for lab, name, vec in rows],
                        )
                        self._bump_dataset_version(conn)
                elif c69 == 0 and c_nb14 == 0 and csv14.exists():
                    rows = self._parse_csv_by_schema(csv14.read_bytes(), SCHEMA_NB14)
                    if rows:
                        now = time.strftime("%Y-%m-%d %H:%M:%S")
                        conn.executemany(
                            "INSERT INTO dataset_rows(schema_name, label, image_name, features_json, created_at) "
                            "VALUES (?, ?, ?, ?, ?)",
                            [(SCHEMA_NB14, lab, name, json.dumps(vec), now) for lab, name, vec in rows],
                        )
                        self._bump_dataset_version(conn)

            # 4. Migrasi log.json lama sekali saja jika scan_history kosong
            hist_count = conn.execute("SELECT COUNT(*) AS c FROM scan_history").fetchone()["c"]
            migrated_flag = conn.execute(
                "SELECT 1 FROM settings WHERE key = 'legacy_log_migrated'"
            ).fetchone()
            if hist_count == 0 and not migrated_flag:
                log_path = self.base_dir / "log.json"
                if log_path.exists():
                    try:
                        legacy_logs = json.loads(log_path.read_text(encoding="utf-8"))
                        if isinstance(legacy_logs, list):
                            for item in reversed(legacy_logs):
                                if not isinstance(item, dict):
                                    continue
                                label = str(item.get("l", "rapi")).lower()
                                if label not in LABEL_TO_INT:
                                    continue
                                conf = float(item.get("c", 50)) / 100.0
                                conf = max(0.0, min(1.0, conf))
                                prob_b = conf if label == "berantakan" else (1.0 - conf)
                                prob_r = 1.0 - prob_b
                                conn.execute(
                                    """
                                    INSERT INTO scan_history(
                                        created_at, source, filename, predicted_label,
                                        prob_rapi, prob_berantakan, confidence,
                                        model_schema, image_file, image_sha256
                                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                    """,
                                    (
                                        str(item.get("t", time.strftime("%Y-%m-%d %H:%M:%S"))),
                                        "legacy_import",
                                        str(item.get("n", "-"))[:160],
                                        label,
                                        prob_r,
                                        prob_b,
                                        conf,
                                        SCHEMA_14,
                                        None,
                                        None,
                                    ),
                                )
                    except Exception:
                        pass
                self._set_setting(conn, "legacy_log_migrated", "1")

            if not conn.execute("SELECT 1 FROM settings WHERE key = 'dataset_version'").fetchone():
                self._set_setting(conn, "dataset_version", "1")

    def _import_default_files_locked(self, conn: sqlite3.Connection) -> int:
        """
        Memuat dataset awal sesuai prioritas:
        1. dataset_sepatu_fitur_lengkap.csv (69 fitur — Notebook Bagian 10.3)
        2. dataset_sepatu_dengan_id.csv / dataset_sepatu.csv (14 fitur — Notebook Bagian 5)
        3. dataset.json / dataset_base.json (fallback)
        """
        now = time.strftime("%Y-%m-%d %H:%M:%S")

        # Prioritas 1: CSV 69 fitur (hasil notebook 10.3)
        csv69_path = self.base_dir / "dataset_sepatu_fitur_lengkap.csv"
        if csv69_path.exists():
            rows = self._parse_csv_by_schema(csv69_path.read_bytes(), SCHEMA_69)
            if rows:
                conn.executemany(
                    "INSERT INTO dataset_rows(schema_name, label, image_name, features_json, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    [(SCHEMA_69, lab, name, json.dumps(vec), now) for lab, name, vec in rows],
                )
                return len(rows)

        # Prioritas 2: CSV 14 fitur resmi notebook (dataset_sepatu_dengan_id.csv / dataset_sepatu.csv)
        for csv_name in ("dataset_sepatu_dengan_id.csv", "dataset_sepatu.csv"):
            csv14_path = self.base_dir / csv_name
            if csv14_path.exists():
                try:
                    rows = self._parse_csv_by_schema(csv14_path.read_bytes(), SCHEMA_NB14)
                except ValueError:
                    rows = []
                if rows:
                    conn.executemany(
                        "INSERT INTO dataset_rows(schema_name, label, image_name, features_json, created_at) "
                        "VALUES (?, ?, ?, ?, ?)",
                        [(SCHEMA_NB14, lab, name, json.dumps(vec), now) for lab, name, vec in rows],
                    )
                    return len(rows)

        # Prioritas 3: dataset.json / dataset_base.json (bisa 69 fitur atau 14 fitur legacy)
        for fname in ("dataset.json", "dataset_base.json"):
            jpath = self.base_dir / fname
            if not jpath.exists():
                continue
            try:
                raw = json.loads(jpath.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(raw, list) or not raw:
                continue
            row_len = len(raw[0]) if isinstance(raw[0], list) else 0
            if row_len == 2 + len(CV_69_NAMES):
                schema = SCHEMA_69
            elif row_len == 2 + len(LEGACY_14_NAMES):
                schema = SCHEMA_14
            else:
                continue

            valid_rows = []
            for r in raw:
                if not isinstance(r, list) or len(r) != row_len:
                    continue
                lab = int(r[0])
                if lab not in (0, 1):
                    continue
                name = str(r[1] or "-")[:160]
                vec = [float(np.nan_to_num(float(v))) for v in r[2:]]
                valid_rows.append((schema, lab, name, json.dumps(vec), now))
            if valid_rows:
                conn.executemany(
                    "INSERT INTO dataset_rows(schema_name, label, image_name, features_json, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    valid_rows,
                )
                return len(valid_rows)
        return 0

    @staticmethod
    def _parse_csv_by_schema(
        csv_bytes: bytes, schema: str
    ) -> List[Tuple[int, str, List[float]]]:
        feature_cols = get_feature_names(schema)
        text = csv_bytes.decode("utf-8-sig", errors="replace")
        reader = csv.DictReader(io.StringIO(text))
        fieldnames = set(reader.fieldnames or [])
        missing = set(feature_cols) - fieldnames
        if missing or "label" not in fieldnames:
            raise ValueError(
                f"CSV tidak sesuai format skema `{schema}` (kolom kurang: {len(missing)})."
            )

        parsed: List[Tuple[int, str, List[float]]] = []
        for idx, row in enumerate(reader, start=1):
            label_str = str(row.get("label", "")).strip().lower()
            if label_str not in LABEL_TO_INT:
                continue
            name = str(row.get("id_gambar") or f"row_{idx}").strip()[:160]
            vec = []
            for col in feature_cols:
                raw_val = row.get(col, "0")
                try:
                    val = float(raw_val) if raw_val not in (None, "") else 0.0
                except ValueError:
                    val = 0.0
                vec.append(float(np.nan_to_num(val)))
            parsed.append((LABEL_TO_INT[label_str], name, vec))
        return parsed

    @classmethod
    def _parse_csv_69_bytes(cls, csv_bytes: bytes) -> List[Tuple[int, str, List[float]]]:
        return cls._parse_csv_by_schema(csv_bytes, SCHEMA_69)

    # ------------------------------------------------------------------ Pengaturan & Info Publik
    def get_admin_password_hash(self) -> str:
        return self._get_setting("admin_pw_hash", "")

    def is_default_password(self) -> bool:
        return self._get_setting("is_default_pw", "0") == "1"

    def save_admin_password_hash_internal(self, new_hash: str) -> None:
        with self._lock, self._connect() as conn:
            self._set_setting(conn, "admin_pw_hash", new_hash)
            self._set_setting(conn, "is_default_pw", "0")

    def get_svm_c(self) -> float:
        try:
            return float(self._get_setting("svm_c", str(DEFAULT_SVM_C)))
        except ValueError:
            return DEFAULT_SVM_C

    def get_dataset_version(self) -> str:
        return self._get_setting("dataset_version", "1")

    def get_active_schema(self) -> str:
        """Memilih skema aktif: prioritas `cv69` -> `nb14` -> `legacy14`."""
        with self._connect() as conn:
            for candidate in (SCHEMA_69, SCHEMA_NB14):
                cnt = conn.execute(
                    "SELECT COUNT(*) AS c FROM dataset_rows WHERE schema_name = ?", (candidate,)
                ).fetchone()["c"]
                if cnt > 0:
                    return candidate
            return SCHEMA_14

    def get_training_arrays(self, schema: Optional[str] = None) -> Tuple[str, np.ndarray, np.ndarray]:
        """Mengembalikan `(active_schema, X, y)` untuk melatih model."""
        active = schema or self.get_active_schema()
        n_feat = len(get_feature_names(active))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT label, features_json FROM dataset_rows WHERE schema_name = ? ORDER BY id ASC",
                (active,),
            ).fetchall()
        if not rows:
            return active, np.empty((0, n_feat), dtype=np.float64), np.empty((0,), dtype=int)
        X = np.array([json.loads(r["features_json"]) for r in rows], dtype=np.float64)
        y = np.array([int(r["label"]) for r in rows], dtype=int)
        return active, X, y

    def get_public_summary(self) -> Dict[str, Any]:
        """Ringkasan non-sensitif (jumlah dataset & skema aktif) untuk badge di UI scanner."""
        active = self.get_active_schema()
        with self._connect() as conn:
            total = conn.execute(
                "SELECT COUNT(*) AS c FROM dataset_rows WHERE schema_name = ?", (active,)
            ).fetchone()["c"]
            rapi = conn.execute(
                "SELECT COUNT(*) AS c FROM dataset_rows WHERE schema_name = ? AND label = 0",
                (active,),
            ).fetchone()["c"]
            berantakan = total - rapi
        return {
            "active_schema": active,
            "n_features": len(get_feature_names(active)),
            "total_dataset": total,
            "rapi": rapi,
            "berantakan": berantakan,
            "svm_c": self.get_svm_c(),
            "dataset_version": self.get_dataset_version(),
        }

    # ------------------------------------------------------------------ Penyimpanan Hasil Scan (Publik Append-Only)
    def _safe_capture_path(self, filename: Optional[str]) -> Optional[Path]:
        if not filename:
            return None
        clean = Path(filename).name
        if clean != filename or not clean.endswith(".jpg"):
            return None
        candidate = (self.captures_dir / clean).resolve()
        try:
            candidate.relative_to(self.captures_dir.resolve())
        except ValueError:
            return None
        return candidate

    def record_scan(
        self,
        source: str,
        filename: str,
        predicted_label: str,
        prob_rapi: float,
        prob_berantakan: float,
        confidence: float,
        model_schema: str,
        img_bgr: Optional[np.ndarray] = None,
        image_sha256: Optional[str] = None,
    ) -> int:
        """
        Mencatat hasil klasifikasi baru secara append-only (digunakan halaman Scanner publik).
        Menyimpan thumbnail JPEG ter-sanitasi dengan nama UUIDv4.
        """
        allowed_sources = {"kamera_jepret", "live_scan", "upload"}
        safe_source = source if source in allowed_sources else "upload"
        safe_label = predicted_label if predicted_label in LABEL_TO_INT else "rapi"
        safe_name = Path(filename or "scan.jpg").name[:160]
        image_file: Optional[str] = None

        if img_bgr is not None:
            thumb_bytes = encode_thumbnail_jpeg(img_bgr, max_side=640, quality=82)
            if not image_sha256:
                image_sha256 = compute_sha256(thumb_bytes)
            image_file = f"{uuid.uuid4().hex}.jpg"
            dest = self._safe_capture_path(image_file)
            if dest is None:
                raise ValueError("Nama file tangkapan tidak valid.")
            dest.write_bytes(thumb_bytes)

        created_at = time.strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO scan_history(
                    created_at, source, filename, predicted_label,
                    prob_rapi, prob_berantakan, confidence,
                    model_schema, image_file, image_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    safe_source,
                    safe_name,
                    safe_label,
                    float(prob_rapi),
                    float(prob_berantakan),
                    float(confidence),
                    model_schema,
                    image_file,
                    image_sha256,
                ),
            )
            record_id = int(cur.lastrowid)

            # Batasi jumlah maksimum riwayat agar disk tidak penuh (FIFO pruning)
            overflow = conn.execute(
                "SELECT id, image_file FROM scan_history ORDER BY id DESC LIMIT -1 OFFSET ?",
                (MAX_HISTORY_ROWS,),
            ).fetchall()
            if overflow:
                ids = [(int(r["id"]),) for r in overflow]
                conn.executemany("DELETE FROM scan_history WHERE id = ?", ids)
                for r in overflow:
                    p = self._safe_capture_path(r["image_file"])
                    if p and p.exists():
                        p.unlink(missing_ok=True)
            return record_id

    # ------------------------------------------------------------------ Operasi Khusus Admin (Wajib Token Valid!)
    def list_history(
        self,
        admin_token: Optional[str],
        label_filter: Optional[str] = None,
        source_filter: Optional[str] = None,
        search_query: str = "",
        limit: int = 200,
    ) -> List[HistoryRecord]:
        require_admin_token(admin_token)
        clauses: List[str] = []
        params: List[Any] = []
        if label_filter in LABEL_TO_INT:
            clauses.append("predicted_label = ?")
            params.append(label_filter)
        if source_filter and source_filter != "semua":
            clauses.append("source = ?")
            params.append(source_filter)
        if search_query.strip():
            clauses.append("(filename LIKE ? OR created_at LIKE ?)")
            like = f"%{search_query.strip()}%"
            params.extend([like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM scan_history {where_sql} ORDER BY id DESC LIMIT ?"
        params.append(max(1, min(int(limit), MAX_HISTORY_ROWS)))

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            HistoryRecord(
                id=int(r["id"]),
                created_at=str(r["created_at"]),
                source=str(r["source"]),
                filename=str(r["filename"]),
                predicted_label=str(r["predicted_label"]),
                prob_rapi=float(r["prob_rapi"]),
                prob_berantakan=float(r["prob_berantakan"]),
                confidence=float(r["confidence"]),
                model_schema=str(r["model_schema"]),
                image_file=r["image_file"],
                image_sha256=r["image_sha256"],
            )
            for r in rows
        ]

    def get_history_stats(self, admin_token: Optional[str]) -> Dict[str, int]:
        require_admin_token(admin_token)
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) AS c FROM scan_history").fetchone()["c"]
            rapi = conn.execute(
                "SELECT COUNT(*) AS c FROM scan_history WHERE predicted_label = 'rapi'"
            ).fetchone()["c"]
            berantakan = conn.execute(
                "SELECT COUNT(*) AS c FROM scan_history WHERE predicted_label = 'berantakan'"
            ).fetchone()["c"]
            with_img = conn.execute(
                "SELECT COUNT(*) AS c FROM scan_history WHERE image_file IS NOT NULL"
            ).fetchone()["c"]
        return {
            "total": int(total),
            "rapi": int(rapi),
            "berantakan": int(berantakan),
            "with_image": int(with_img),
        }

    def read_capture_bytes(self, admin_token: Optional[str], image_file: Optional[str]) -> Optional[bytes]:
        require_admin_token(admin_token)
        p = self._safe_capture_path(image_file)
        if p and p.exists():
            return p.read_bytes()
        return None

    def delete_history_item(self, admin_token: Optional[str], record_id: int) -> bool:
        require_admin_token(admin_token)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT image_file FROM scan_history WHERE id = ?", (int(record_id),)
            ).fetchone()
            if not row:
                return False
            conn.execute("DELETE FROM scan_history WHERE id = ?", (int(record_id),))
            p = self._safe_capture_path(row["image_file"])
            if p and p.exists():
                p.unlink(missing_ok=True)
            return True

    def clear_history(self, admin_token: Optional[str]) -> int:
        require_admin_token(admin_token)
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT image_file FROM scan_history").fetchall()
            count = len(rows)
            conn.execute("DELETE FROM scan_history")
            for r in rows:
                p = self._safe_capture_path(r["image_file"])
                if p and p.exists():
                    p.unlink(missing_ok=True)
            return count

    def export_history_csv(self, admin_token: Optional[str]) -> bytes:
        require_admin_token(admin_token)
        records = self.list_history(admin_token, limit=MAX_HISTORY_ROWS)
        headers = [
            "id", "waktu", "sumber", "nama_file", "hasil",
            "prob_rapi_persen", "prob_berantakan_persen", "keyakinan_persen",
            "skema_model", "file_foto",
        ]
        rows = [
            [
                r.id,
                r.created_at,
                r.source,
                r.filename,
                r.predicted_label,
                round(r.prob_rapi * 100, 2),
                round(r.prob_berantakan * 100, 2),
                round(r.confidence * 100, 2),
                r.model_schema,
                r.image_file or "",
            ]
            for r in records
        ]
        return _rows_to_csv_bytes(headers, rows)

    def list_dataset_rows(
        self, admin_token: Optional[str], schema: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        require_admin_token(admin_token)
        active = schema or self.get_active_schema()
        names = get_feature_names(active)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, label, image_name, features_json, created_at "
                "FROM dataset_rows WHERE schema_name = ? ORDER BY id DESC",
                (active,),
            ).fetchall()
        result = []
        for r in rows:
            vec = json.loads(r["features_json"])
            feat_map = dict(zip(names, vec))
            entry: Dict[str, Any] = {
                "id": int(r["id"]),
                "image_name": str(r["image_name"]),
                "label": LABELS[int(r["label"])],
                "created_at": str(r["created_at"]),
            }
            if active == SCHEMA_69:
                entry["glcm_contrast_mean"] = round(float(feat_map.get("glcm_contrast_mean", 0.0)), 3)
                entry["edge_orient_entropy"] = round(float(feat_map.get("edge_orient_entropy", 0.0)), 3)
            elif active == SCHEMA_NB14:
                entry["contrast"] = round(float(feat_map.get("contrast", 0.0)), 3)
                entry["entropy"] = round(float(feat_map.get("entropy", 0.0)), 3)
            else:
                entry["kontras"] = round(float(feat_map.get("kontras", 0.0)), 3)
                entry["entropy"] = round(float(feat_map.get("entropy", 0.0)), 3)
            result.append(entry)
        return result

    def add_dataset_images(
        self,
        admin_token: Optional[str],
        label_str: str,
        files: Sequence[Tuple[str, bytes]],
    ) -> Tuple[int, List[str]]:
        """Menambahkan gambar berlabel ke skema dataset aktif & otomatis ekstrak fitur."""
        require_admin_token(admin_token)
        if label_str not in LABEL_TO_INT:
            raise ValueError("Label harus 'rapi' atau 'berantakan'.")
        active = self.get_active_schema()
        label_int = LABEL_TO_INT[label_str]
        now = time.strftime("%Y-%m-%d %H:%M:%S")

        to_insert = []
        errors: List[str] = []
        for fname, raw_bytes in files:
            safe_name = Path(fname or "gambar.jpg").name[:160]
            try:
                img = decode_image_bytes(raw_bytes)
                vec = extract_feature_vector(img, active)
                to_insert.append((active, label_int, safe_name, json.dumps(vec), now))
            except Exception as exc:
                errors.append(f"{safe_name}: {exc}")

        if to_insert:
            with self._lock, self._connect() as conn:
                conn.executemany(
                    "INSERT INTO dataset_rows(schema_name, label, image_name, features_json, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    to_insert,
                )
                self._bump_dataset_version(conn)
        return len(to_insert), errors

    def delete_dataset_row(self, admin_token: Optional[str], row_id: int) -> bool:
        require_admin_token(admin_token)
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM dataset_rows WHERE id = ?", (int(row_id),))
            if cur.rowcount > 0:
                self._bump_dataset_version(conn)
                return True
            return False

    def import_dataset_csv_69(
        self, admin_token: Optional[str], csv_bytes: bytes, replace_existing: bool = True
    ) -> int:
        """Mengimpor `dataset_sepatu_fitur_lengkap.csv` (69 fitur) dan mengaktifkan skema cv69."""
        require_admin_token(admin_token)
        parsed = self._parse_csv_69_bytes(csv_bytes)
        if not parsed:
            raise ValueError("CSV tidak memiliki baris valid dengan label 'rapi' atau 'berantakan'.")

        now = time.strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connect() as conn:
            if replace_existing:
                conn.execute("DELETE FROM dataset_rows WHERE schema_name = ?", (SCHEMA_69,))
            conn.executemany(
                "INSERT INTO dataset_rows(schema_name, label, image_name, features_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                [(SCHEMA_69, lab, name, json.dumps(vec), now) for lab, name, vec in parsed],
            )
            self._bump_dataset_version(conn)
        return len(parsed)

    def import_dataset_zip_69(
        self,
        admin_token: Optional[str],
        zip_bytes: bytes,
        replace_existing: bool = True,
    ) -> Tuple[int, int]:
        """
        Mengekstrak ZIP berisi folder `rapi/` dan `berantakan/` secara aman (in-memory, anti Zip Slip & Zip Bomb),
        menghitung 69 fitur CV sesuai notebook 10.2, lalu menyimpannya ke skema `cv69`.
        Mengembalikan `(jumlah_berhasil, jumlah_dilewati)`.
        """
        require_admin_token(admin_token)
        if not zip_bytes:
            raise ValueError("File ZIP kosong.")

        extracted_rows: List[Tuple[int, str, List[float]]] = []
        skipped = 0
        total_uncompressed = 0

        try:
            zf = zipfile.ZipFile(io.BytesIO(zip_bytes), "r")
        except zipfile.BadZipFile as exc:
            raise ValueError("File bukan arsip ZIP yang valid.") from exc

        with zf:
            infos = zf.infolist()
            if len(infos) > MAX_ZIP_FILES:
                raise ValueError(f"Jumlah file dalam ZIP terlalu banyak (maks {MAX_ZIP_FILES}).")

            for info in infos:
                if info.is_dir():
                    continue
                # Anti Zip Slip: tolak path traversal / absolute path
                norm = info.filename.replace("\\", "/")
                parts = [p for p in norm.split("/") if p]
                if (
                    norm.startswith("/")
                    or ".." in parts
                    or any(":" in p for p in parts)
                    or "__MACOSX" in parts
                ):
                    skipped += 1
                    continue

                fname = parts[-1]
                if not fname.lower().endswith(ALLOWED_EXTENSIONS):
                    continue

                # Deteksi folder label ('rapi' atau 'berantakan') dari struktur path
                lower_dirs = [p.lower() for p in parts[:-1]]
                label_int: Optional[int] = None
                if "rapi" in lower_dirs and "berantakan" not in lower_dirs:
                    label_int = 0
                elif "berantakan" in lower_dirs and "rapi" not in lower_dirs:
                    label_int = 1
                if label_int is None:
                    skipped += 1
                    continue

                total_uncompressed += int(info.file_size)
                if total_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
                    raise ValueError("Total ukuran file di dalam ZIP melebihi batas aman (200 MB).")

                try:
                    raw_img = zf.read(info)
                    img = decode_image_bytes(raw_img)
                    vec = extract_feature_vector(img, SCHEMA_69)
                    extracted_rows.append((label_int, fname[:160], vec))
                except Exception:
                    skipped += 1

        if not extracted_rows:
            raise ValueError(
                "Tidak ada gambar valid yang ditemukan di folder 'rapi/' dan 'berantakan/' dalam ZIP."
            )

        now = time.strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connect() as conn:
            if replace_existing:
                conn.execute("DELETE FROM dataset_rows WHERE schema_name = ?", (SCHEMA_69,))
            conn.executemany(
                "INSERT INTO dataset_rows(schema_name, label, image_name, features_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                [(SCHEMA_69, lab, name, json.dumps(vec), now) for lab, name, vec in extracted_rows],
            )
            self._bump_dataset_version(conn)

        return len(extracted_rows), skipped

    def reset_dataset(self, admin_token: Optional[str]) -> Tuple[str, int]:
        """Mereset dataset kembali ke file bawaan folder proyek."""
        require_admin_token(admin_token)
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM dataset_rows")
            count = self._import_default_files_locked(conn)
            self._bump_dataset_version(conn)
        return self.get_active_schema(), count

    def export_dataset_csv(self, admin_token: Optional[str], schema: Optional[str] = None) -> Tuple[str, bytes]:
        require_admin_token(admin_token)
        active = schema or self.get_active_schema()
        names = get_feature_names(active)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT label, image_name, features_json FROM dataset_rows "
                "WHERE schema_name = ? ORDER BY id ASC",
                (active,),
            ).fetchall()
        headers = ["id_gambar", *names, "label"]
        csv_rows = []
        for r in rows:
            vec = json.loads(r["features_json"])
            csv_rows.append([r["image_name"], *vec, LABELS[int(r["label"])]])
        if active == SCHEMA_69:
            filename = "dataset_sepatu_fitur_lengkap.csv"
        elif active == SCHEMA_NB14:
            filename = "dataset_sepatu_dengan_id.csv"
        else:
            filename = "dataset_sepatu_14_fitur.csv"
        return filename, _rows_to_csv_bytes(headers, csv_rows)

    def set_svm_c(self, admin_token: Optional[str], c_value: float) -> float:
        require_admin_token(admin_token)
        val = round(max(0.1, min(100.0, float(c_value))), 2)
        with self._lock, self._connect() as conn:
            self._set_setting(conn, "svm_c", str(val))
            self._bump_dataset_version(conn)
        return val
