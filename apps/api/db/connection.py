"""SQLite WAL connection manager with strict BEGIN IMMEDIATE write transactions (ADR-07)."""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core.vsr_cloud.kill_switch import redact_secrets

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


BUILTIN_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "id": "archival-45m-oklab-10bit",
        "name": "Archival 45M + Oklab 10-bit",
        "description": (
            "Master de archivo 10-bit end-to-end: SeedVR2 3B MXFP8 + VAE 2x2 sm_120, "
            "Oklab FP32 + FIR Bilateral R=8 + P010LE, Stage 3 Hot RTX Seal 45M Main10 "
            "BT.709 1-1-1 tv y doble entrega MKV FLAC 24-bit + MP4 AAC-LC 320k."
        ),
        "is_builtin": 1,
        "config": {
            "mode": "production",
            "vsr_scale": "2.5x",
            "temporal_policy": "29.97p",
            "enable_rife_vfi": False,
            "stage2_nvenc_qp": 7,
            "stage3_bitrate": "45M",
            "audio_profile": "A",
            "dual_delivery": ["mkv_flac24", "mp4_aac320"],
            "default_max_usd_cap": 10.0,
        },
    },
    {
        "id": "canary-129f",
        "name": "Canario 129f",
        "description": (
            "Prueba canario obligatoria (< $0.40, 129 cuadros 4n+1, timeout=360s) en "
            "RTX-PRO-6000 validando AST de vae.py, fp16_conv3d, Oklab P010LE y hevc_nvenc."
        ),
        "is_builtin": 1,
        "config": {
            "mode": "canary_129f",
            "frames": 129,
            "timeout_s": 360,
            "temporal_policy": "29.97p",
            "enable_rife_vfi": False,
            "stage2_nvenc_qp": 7,
            "stage3_bitrate": "45M",
            "audio_profile": "A",
            "default_max_usd_cap": 0.40,
        },
    },
)


class StudioDatabase:
    """Thread-safe SQLite WAL persistence manager enforcing ``BEGIN IMMEDIATE`` writes."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._apply_migrations()
        self._seed_defaults()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=5.0,
            isolation_level=None,  # explicit BEGIN IMMEDIATE control
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA wal_autocheckpoint=1000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    @contextlib.contextmanager
    def write_tx(self) -> Iterator[sqlite3.Connection]:
        """Open a SQLite connection under an explicit ``BEGIN IMMEDIATE`` write lock."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    @contextlib.contextmanager
    def read_conn(self) -> Iterator[sqlite3.Connection]:
        """Open a non-blocking WAL read connection."""
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    def _apply_migrations(self) -> None:
        sql_files = sorted(MIGRATIONS_DIR.glob("*.sql"))
        conn = self._connect()
        try:
            for sql_file in sql_files:
                script = sql_file.read_text(encoding="utf-8")
                conn.executescript(f"BEGIN IMMEDIATE;\n{script}\nCOMMIT;")
            self._ensure_media_asset_columns(conn)
            self._ensure_batch_columns(conn)
            self._ensure_song_columns(conn)
        finally:
            conn.close()

    def _ensure_batch_columns(self, conn: sqlite3.Connection) -> None:
        """Idempotently add ADR-08 Cinema Finish columns for pre-existing SQLite DBs."""
        existing = {
            str(r["name"])
            for r in conn.execute("PRAGMA table_info(batches);").fetchall()
        }
        additions = (
            ("cinema_finish_preset", "TEXT NOT NULL DEFAULT 'Archival Puro (Bypass 100%)'"),
            ("cinema_finish_overrides_json", "TEXT NOT NULL DEFAULT '{}'"),
        )
        missing = [(col, ddl) for col, ddl in additions if col not in existing]
        if not missing:
            return
        conn.execute("BEGIN IMMEDIATE;")
        try:
            for col, ddl in missing:
                conn.execute(f"ALTER TABLE batches ADD COLUMN {col} {ddl};")
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise

    def _ensure_song_columns(self, conn: sqlite3.Connection) -> None:
        """Idempotently add Phase 2 QA / canary offset columns for pre-existing SQLite DBs."""
        existing = {
            str(r["name"])
            for r in conn.execute("PRAGMA table_info(songs);").fetchall()
        }
        additions = (
            ("canary_start_sec", "REAL NOT NULL DEFAULT 0.0"),
            ("qa_report_path", "TEXT"),
            ("telemetry_json", "TEXT NOT NULL DEFAULT '{}'"),
        )
        missing = [(col, ddl) for col, ddl in additions if col not in existing]
        if not missing:
            return
        conn.execute("BEGIN IMMEDIATE;")
        try:
            for col, ddl in missing:
                conn.execute(f"ALTER TABLE songs ADD COLUMN {col} {ddl};")
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise

    def _ensure_media_asset_columns(self, conn: sqlite3.Connection) -> None:
        """Idempotently add GDRIVE_RCLONE columns for pre-existing Milestone 1.2 SQLite DBs."""
        existing = {
            str(r["name"])
            for r in conn.execute("PRAGMA table_info(media_assets);").fetchall()
        }
        additions = (
            ("source_type", "TEXT NOT NULL DEFAULT 'LOCAL'"),
            ("remote_path", "TEXT"),
            ("staged_local_path", "TEXT"),
        )
        missing = [(col, ddl) for col, ddl in additions if col not in existing]
        if not missing:
            return
        conn.execute("BEGIN IMMEDIATE;")
        try:
            for col, ddl in missing:
                conn.execute(f"ALTER TABLE media_assets ADD COLUMN {col} {ddl};")
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise

    def _seed_defaults(self) -> None:
        now = utc_now_iso()
        with self.write_tx() as conn:
            for key, val in (
                ("kill_switch_frozen", "0"),
                ("max_daily_usd", "25.0"),
                ("rclone_path", ""),
                ("rclone_remote", "gdrive"),
                ("rclone_base_folder", "REMASTERS"),
                ("mpv_path", ""),
            ):
                conn.execute(
                    """
                    INSERT OR IGNORE INTO app_settings (key, value, updated_at)
                    VALUES (?, ?, ?)
                    """,
                    (key, val, now),
                )
            for preset in BUILTIN_PRESETS:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO presets
                        (id, name, description, is_builtin, config_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        preset["id"],
                        preset["name"],
                        preset["description"],
                        preset["is_builtin"],
                        json.dumps(preset["config"], ensure_ascii=False),
                        now,
                        now,
                    ),
                )

    def get_journal_mode(self) -> str:
        with self.read_conn() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else "unknown"

    def get_setting(self, key: str, default: str = "") -> str:
        with self.read_conn() as conn:
            row = conn.execute("SELECT value FROM app_settings WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def set_setting(self, key: str, value: str) -> None:
        now = utc_now_iso()
        with self.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, value, now),
            )

    def is_kill_switch_frozen(self, conn: sqlite3.Connection | None = None) -> bool:
        if conn is None:
            with self.read_conn() as reader:
                return self.is_kill_switch_frozen(reader)
        row = conn.execute("SELECT value FROM app_settings WHERE key = 'kill_switch_frozen'").fetchone()
        return row is not None and row["value"] == "1"

    def set_kill_switch_frozen(self, frozen: bool) -> list[str]:
        """Freeze the queue and capture cancellable call IDs in the same transaction."""
        now = utc_now_iso()
        val = "1" if frozen else "0"
        active_calls: list[str] = []
        with self.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value, updated_at)
                VALUES ('kill_switch_frozen', ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (val, now),
            )
            if frozen:
                active_calls = [
                    row["modal_call_id"]
                    for row in conn.execute(
                        """
                        SELECT DISTINCT modal_call_id FROM segments
                        WHERE modal_call_id IS NOT NULL
                          AND status IN ('queued', 'running', 'cancelled', 'cancel_pending')
                        """
                    )
                ]
                conn.execute(
                    """
                    UPDATE batches
                    SET status = 'frozen', kill_switch_frozen = 1, updated_at = ?
                    WHERE status IN ('queued', 'running', 'resuming')
                    """,
                    (now,),
                )
                conn.execute(
                    """
                    UPDATE songs
                    SET status = 'frozen', updated_at = ?
                    WHERE status IN ('queued', 'running')
                    """,
                    (now,),
                )
                conn.execute(
                    """
                    UPDATE segments
                    SET status = 'cancelled'
                    WHERE status IN ('queued', 'running')
                    """
                )
        return active_calls

    def append_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        tag: str = "SYSTEM",
    ) -> dict[str, Any]:
        """Persist an event in ``app_events`` under ``BEGIN IMMEDIATE`` with secret redaction."""
        now = utc_now_iso()
        redacted_json = redact_secrets(json.dumps(payload, ensure_ascii=False))
        with self.write_tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO app_events (event_type, tag, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (event_type, tag, redacted_json, now),
            )
            seq = int(cur.lastrowid or 0)
        return {
            "seq": seq,
            "type": event_type,
            "tag": tag,
            "payload": json.loads(redacted_json),
            "created_at": now,
        }

    def fetch_events_since(self, last_seq: int, limit: int = 500) -> list[dict[str, Any]]:
        """Fetch ordered ``app_events`` with ``seq > last_seq`` for WebSocket replay."""
        with self.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT seq, event_type, tag, payload_json, created_at
                FROM app_events
                WHERE seq > ?
                ORDER BY seq ASC
                LIMIT ?
                """,
                (last_seq, limit),
            ).fetchall()
        return [
            {
                "seq": int(r["seq"]),
                "type": str(r["event_type"]),
                "tag": str(r["tag"]),
                "payload": json.loads(r["payload_json"]),
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]

    def get_spent_today_usd(self) -> float:
        """Sum recorded spend in ``cost_ledger`` for the current UTC day."""
        today_prefix = datetime.now(UTC).strftime("%Y-%m-%d")
        with self.read_conn() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(usd_amount), 0.0) AS total
                FROM cost_ledger
                WHERE recorded_at LIKE ?
                """,
                (f"{today_prefix}%",),
            ).fetchone()
            return float(row["total"]) if row else 0.0

    def record_cost_entry(
        self,
        *,
        provider: str,
        stage: str,
        usd_amount: float,
        duration_s: float = 0.0,
        batch_id: str | None = None,
        song_id: str | None = None,
        segment_id: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now_iso()
        with self.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO cost_ledger
                    (batch_id, song_id, segment_id, provider, stage, usd_amount, duration_s, meta_json, recorded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    batch_id,
                    song_id,
                    segment_id,
                    provider,
                    stage,
                    usd_amount,
                    duration_s,
                    json.dumps(meta or {}, ensure_ascii=False),
                    now,
                ),
            )
            if batch_id:
                conn.execute(
                    "UPDATE batches SET actual_usd = actual_usd + ?, updated_at = ? WHERE id = ?",
                    (usd_amount, now, batch_id),
                )
            if song_id:
                conn.execute(
                    "UPDATE songs SET actual_usd = actual_usd + ?, updated_at = ? WHERE id = ?",
                    (usd_amount, now, song_id),
                )

    def record_cost_entry_once(
        self,
        *,
        provider: str,
        stage: str,
        usd_amount: float,
        duration_s: float = 0.0,
        batch_id: str | None = None,
        song_id: str | None = None,
        segment_id: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> bool:
        """Idempotently record a ``cost_ledger`` entry once per ``segment_id`` and update totals."""
        now = utc_now_iso()
        with self.write_tx() as conn:
            if segment_id is not None:
                existing = conn.execute(
                    "SELECT 1 FROM cost_ledger WHERE segment_id = ? AND stage = ? LIMIT 1",
                    (segment_id, stage),
                ).fetchone()
                if existing is not None:
                    return False
            conn.execute(
                """
                INSERT INTO cost_ledger
                    (batch_id, song_id, segment_id, provider, stage, usd_amount, duration_s, meta_json, recorded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    batch_id,
                    song_id,
                    segment_id,
                    provider,
                    stage,
                    usd_amount,
                    duration_s,
                    json.dumps(meta or {}, ensure_ascii=False),
                    now,
                ),
            )
            if batch_id:
                conn.execute(
                    "UPDATE batches SET actual_usd = actual_usd + ?, updated_at = ? WHERE id = ?",
                    (usd_amount, now, batch_id),
                )
            if song_id:
                conn.execute(
                    "UPDATE songs SET actual_usd = actual_usd + ?, updated_at = ? WHERE id = ?",
                    (usd_amount, now, song_id),
                )
            if segment_id and duration_s > 0:
                conn.execute(
                    "UPDATE segments SET elapsed_s = ? WHERE id = ?",
                    (round(duration_s, 3), segment_id),
                )
        return True
