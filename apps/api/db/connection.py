"""SQLite WAL connection manager with strict BEGIN IMMEDIATE write transactions (ADR-07)."""

from __future__ import annotations

import contextlib
import json
import math
import sqlite3
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from datetime import time as day_time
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
        conn.create_function("casefold", 1, str.casefold, deterministic=True)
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
            columns = {r["name"] for r in conn.execute("PRAGMA table_info(segments)")}
            for col in ("provider_id", "provider_run_id"):
                if col not in columns:
                    conn.execute(f"ALTER TABLE segments ADD COLUMN {col} TEXT")
            self._ensure_custom_finish_presets_table(conn)
            self._ensure_mastering_configs_table(conn)
            conn.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS cloud_providers (
                    provider_id TEXT PRIMARY KEY,
                    enabled INTEGER NOT NULL DEFAULT 0 CHECK(enabled IN (0,1)),
                    credits_total_usd REAL NOT NULL DEFAULT 0 CHECK(credits_total_usd >= 0),
                    credits_used_usd REAL NOT NULL DEFAULT 0 CHECK(credits_used_usd >= 0),
                    hard_cap_usd REAL NOT NULL DEFAULT 0 CHECK(hard_cap_usd >= 0),
                    expires_at TEXT,
                    max_concurrency INTEGER NOT NULL DEFAULT 1 CHECK(max_concurrency > 0),
                    gpu_model TEXT NOT NULL DEFAULT '',
                    vram_gb INTEGER NOT NULL DEFAULT 0 CHECK(vram_gb >= 0),
                    priority_override INTEGER,
                    config_json TEXT NOT NULL DEFAULT '{}'
                );
                INSERT OR IGNORE INTO cloud_providers(provider_id, gpu_model, vram_gb, max_concurrency)
                VALUES ('modal','RTX-PRO-6000',96,10), ('lightning','RTX PRO 6000',96,2),
                       ('cerebrium','L40S',48,5), ('daytona','',0,1), ('deepgram','',0,1);
                CREATE TABLE IF NOT EXISTS provider_reservations (
                    id TEXT PRIMARY KEY, provider_id TEXT NOT NULL, amount REAL NOT NULL
                );
                COMMIT;
            """)
        finally:
            conn.close()

    def list_cloud_providers(self) -> list[dict[str, Any]]:
        with self.read_conn() as conn:
            rows = conn.execute("SELECT * FROM cloud_providers ORDER BY provider_id")
            return [dict(row) | {"enabled": bool(row["enabled"])} for row in rows]

    def upsert_cloud_provider(self, provider_id: str, **changes: Any) -> None:
        allowed = {
            "enabled",
            "credits_total_usd",
            "hard_cap_usd",
            "expires_at",
            "max_concurrency",
            "gpu_model",
            "vram_gb",
            "priority_override",
            "config_json",
        }
        if not changes.keys() <= allowed:
            raise ValueError("Campo de proveedor no permitido")
        for key in ("credits_total_usd", "hard_cap_usd"):
            if key in changes and not math.isfinite(changes[key]):
                raise ValueError("Importe no válido")
        if changes.get("expires_at") is not None:
            expiry = datetime.fromisoformat(changes["expires_at"])
            if expiry.tzinfo is None:
                raise ValueError("Falta zona horaria")
            changes["expires_at"] = expiry.astimezone(UTC).isoformat()
        if "config_json" in changes:
            config = json.loads(changes["config_json"])
            if (
                not isinstance(config, dict)
                or (provider_id == "cerebrium" and (
                    config.get("interruptible") is False or config.get("allow_on_demand_fallback")
                ))
                or not config.keys() <= {"interruptible", "allow_on_demand_fallback"}
                or not all(isinstance(v, bool) for v in config.values())
            ):
                raise ValueError("Configuración no permitida")
        with self.write_tx() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO cloud_providers(provider_id) VALUES (?)", (provider_id,)
            )
            if changes:
                assignments = ", ".join(f"{key}=?" for key in changes)
                conn.execute(
                    f"UPDATE cloud_providers SET {assignments} WHERE provider_id=?",
                    (*changes.values(), provider_id),
                )

    def reserve_provider(self, provider_id: str, amount: float, *, check_only: bool = False) -> str:
        if not math.isfinite(amount) or amount <= 0:
            raise ValueError("Reserva no válida")
        token = uuid.uuid4().hex
        with self.write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM cloud_providers WHERE provider_id=?", (provider_id,)
            ).fetchone()
            if not row or not row["enabled"] or self.is_kill_switch_frozen(conn):
                raise ValueError(f"{provider_id} deshabilitado o cola detenida")
            if row["expires_at"] and datetime.fromisoformat(row["expires_at"]) <= datetime.now(UTC):
                raise ValueError(f"Créditos vencidos para {provider_id}")
            held = conn.execute(
                "SELECT COALESCE(SUM(amount),0) FROM provider_reservations WHERE provider_id=?",
                (provider_id,),
            ).fetchone()[0]
            cap = row["hard_cap_usd"]
            if row["credits_total_usd"] or provider_id in {"modal", "lightning", "cerebrium"}:
                cap = min(cap, row["credits_total_usd"])
            if round(row["credits_used_usd"] + held + amount, 12) > cap:
                raise ValueError(f"Saldo insuficiente o hard_cap_usd excedido para {provider_id}")
            if not check_only:
                conn.execute(
                    "INSERT INTO provider_reservations VALUES (?,?,?)", (token, provider_id, amount)
                )
        return token

    def release_provider_reservation(self, token: str, provider_id: str, conn: sqlite3.Connection) -> None:
        deleted = conn.execute(
            "DELETE FROM provider_reservations WHERE id=? AND provider_id=?", (token, provider_id)
        )
        if not deleted.rowcount:
            raise ValueError("Reserva de proveedor inválida")

    def settle_provider(
        self,
        token: str,
        amount: float,
        *,
        stage: str = "subtitles",
        duration_s: float = 0,
        batch_id: str | None = None,
        song_id: str | None = None,
    ) -> None:
        with self.write_tx() as conn:
            row = conn.execute(
                "DELETE FROM provider_reservations WHERE id=? RETURNING provider_id", (token,)
            ).fetchone()
            if row and amount:
                self.record_provider_spend(row["provider_id"], amount, conn=conn)
                self.record_cost_entry_once(
                    conn=conn,
                    provider=row["provider_id"],
                    stage=stage,
                    usd_amount=amount,
                    duration_s=duration_s,
                    batch_id=batch_id,
                    song_id=song_id,
                )

    def record_provider_spend(
        self, provider_id: str, amount_usd: float, *, conn: sqlite3.Connection | None = None
    ) -> None:
        if not math.isfinite(amount_usd) or amount_usd < 0:
            raise ValueError("Gasto no válido")
        with (self.write_tx() if conn is None else contextlib.nullcontext(conn)) as conn:
            updated = conn.execute(
                "UPDATE cloud_providers SET credits_used_usd=ROUND(credits_used_usd+?, 12) WHERE provider_id=?",
                (amount_usd, provider_id),
            )
            if not updated.rowcount:
                raise KeyError(provider_id)

    def _ensure_mastering_configs_table(self, conn: sqlite3.Connection) -> None:
        """Idempotently ensure ``mastering_configs`` table exists on pre-existing SQLite DBs."""
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS mastering_configs (
                    config_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    config_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise

    def _ensure_custom_finish_presets_table(self, conn: sqlite3.Connection) -> None:
        """Idempotently ensure ``custom_finish_presets`` table exists on pre-existing SQLite DBs."""
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS custom_finish_presets (
                    preset_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    base_preset TEXT NOT NULL,
                    overrides_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise

    def _ensure_batch_columns(self, conn: sqlite3.Connection) -> None:
        """Idempotently add ADR-08 Cinema Finish columns for pre-existing SQLite DBs."""
        existing = {
            str(r["name"])
            for r in conn.execute("PRAGMA table_info(batches);").fetchall()
        }
        additions = (
            ("cinema_finish_preset", "TEXT NOT NULL DEFAULT 'Archival Puro (Bypass 100%)'"),
            ("cinema_finish_base_preset", "TEXT"),
            ("cinema_finish_overrides_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("audio_profile", "TEXT NOT NULL DEFAULT 'purista'"),
            ("deliverables_json", "TEXT NOT NULL DEFAULT '[\"mkv_flac\",\"mp4_aac\"]'"),
            ("cpu_offload_mode", "TEXT NOT NULL DEFAULT 'local'"),
            ("routing_mode", "TEXT NOT NULL DEFAULT 'modal_only'"),
            ("vsr_routing_mode", "TEXT NOT NULL DEFAULT 'fixed_2_5x'"),
            ("vae_accel_mode", "TEXT NOT NULL DEFAULT 'eager'"),
            ("cloud_provider", "TEXT NOT NULL DEFAULT 'modal'"),
            ("vae_decoder_backend", "TEXT NOT NULL DEFAULT 'compiled_graph'"),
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
        additions = (
            ("canary_start_sec", "REAL NOT NULL DEFAULT 0.0"),
            ("qa_report_path", "TEXT"),
            ("subtitle_srt_path", "TEXT"),
            ("subtitle_vtt_path", "TEXT"),
            ("subtitle_metadata_json", "TEXT"),
            ("telemetry_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("input_relpath", "TEXT"),
        )
        conn.execute("BEGIN IMMEDIATE;")
        try:
            existing = {str(row["name"]) for row in conn.execute("PRAGMA table_info(songs);")}
            for col, ddl in additions:
                if col not in existing:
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
            ("cadence_type", "TEXT NOT NULL DEFAULT 'unknown'"),
            ("cadence_label", "TEXT NOT NULL DEFAULT '29.97p'"),
            ("premaster_plan_path", "TEXT"),
            ("post_seedvr2_unpad_json", "TEXT NOT NULL DEFAULT '{}'"),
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

    def is_deployment_active(self, conn: sqlite3.Connection) -> bool:
        row = conn.execute("SELECT value FROM app_settings WHERE key = 'modal_deployment'").fetchone()
        if row is None:
            return False
        return float(row["value"].split(":", 1)[0]) > time.time()

    @contextlib.contextmanager
    def modal_deployment(self) -> Iterator[None]:
        """Keep Studio dispatch paused across processes while a deployment is in progress."""
        lease = f"{time.time() + 1800}:{uuid.uuid4().hex}"
        with self.write_tx() as conn:
            if self.is_deployment_active(conn):
                raise PermissionError("Ya hay un redespliegue Modal en curso.")
            conn.execute(
                "INSERT INTO app_settings (key, value, updated_at) VALUES ('modal_deployment', ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                (lease, utc_now_iso()),
            )
        try:
            yield
        finally:
            with self.write_tx() as conn:
                conn.execute("DELETE FROM app_settings WHERE key = 'modal_deployment' AND value = ?", (lease,))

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
        """Sum recorded spend inside the host's local calendar day."""
        today = datetime.now().astimezone().date()
        start = datetime.combine(today, day_time.min).astimezone(UTC)
        end = datetime.combine(today + timedelta(days=1), day_time.min).astimezone(UTC)
        with self.read_conn() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(usd_amount), 0.0) AS total
                FROM cost_ledger
                WHERE julianday(recorded_at) >= julianday(?) AND julianday(recorded_at) < julianday(?)
                """,
                (start.isoformat(), end.isoformat()),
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
        conn: sqlite3.Connection | None = None,
    ) -> bool:
        """Record a segment charge once per Modal call, with a fallback for legacy rows."""
        now = utc_now_iso()
        transaction = self.write_tx() if conn is None else contextlib.nullcontext(conn)
        with transaction as conn:
            if segment_id is not None:
                call_id = (meta or {}).get("modal_call_id")
                existing = conn.execute(
                    """
                    SELECT 1 FROM cost_ledger
                    WHERE segment_id = ? AND stage = ?
                      AND (? IS NULL OR json_extract(meta_json, '$.modal_call_id') IS NULL
                           OR json_extract(meta_json, '$.modal_call_id') = ?)
                    LIMIT 1
                    """,
                    (segment_id, stage, call_id, call_id),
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

    # ------------------------------------------------------------------
    # Custom Cinema Finish Presets (ADR-08 / Hito 2.1D)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_custom_finish_preset(row: sqlite3.Row) -> dict[str, Any]:
        overrides: dict[str, Any] = {}
        with contextlib.suppress(Exception):
            loaded = json.loads(str(row["overrides_json"] or "{}"))
            if isinstance(loaded, dict):
                overrides = loaded
        return {
            "preset_id": str(row["preset_id"]),
            "name": str(row["name"]),
            "base_preset": str(row["base_preset"]),
            "overrides": overrides,
            "is_custom": True,
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }

    def list_custom_finish_presets(self) -> list[dict[str, Any]]:
        """Return all user-saved custom Cinema Finish presets ordered by most recently updated."""
        with self.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT preset_id, name, base_preset, overrides_json, created_at, updated_at
                FROM custom_finish_presets
                ORDER BY updated_at DESC, name ASC
                """
            ).fetchall()
        return [self._row_to_custom_finish_preset(r) for r in rows]

    def get_custom_finish_preset(self, name_or_id: str) -> dict[str, Any] | None:
        """Find a custom Cinema Finish preset by ``preset_id`` or case-insensitive ``name``."""
        key = (name_or_id or "").strip()
        if not key:
            return None
        with self.read_conn() as conn:
            row = conn.execute(
                """
                SELECT preset_id, name, base_preset, overrides_json, created_at, updated_at
                FROM custom_finish_presets
                WHERE preset_id = ? OR casefold(name) = casefold(?)
                LIMIT 1
                """,
                (key, key),
            ).fetchone()
        return self._row_to_custom_finish_preset(row) if row else None

    def upsert_custom_finish_preset(
        self,
        *,
        name: str,
        base_preset: str,
        overrides: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        """Insert or update a custom Cinema Finish preset by unique ``name`` under ``BEGIN IMMEDIATE``.

        Returns ``(record, created)``.
        """
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("El nombre del perfil personalizado no puede estar vacio.")
        now = utc_now_iso()
        overrides_json = json.dumps(overrides or {}, ensure_ascii=False)
        with self.write_tx() as conn:
            existing = conn.execute(
                """
                SELECT preset_id, created_at FROM custom_finish_presets
                WHERE casefold(name) = casefold(?)
                LIMIT 1
                """,
                (clean_name,),
            ).fetchone()
            if existing is not None:
                pid = str(existing["preset_id"])
                created_at = str(existing["created_at"])
                conn.execute(
                    """
                    UPDATE custom_finish_presets
                    SET name = ?, base_preset = ?, overrides_json = ?, updated_at = ?
                    WHERE preset_id = ?
                    """,
                    (clean_name, base_preset, overrides_json, now, pid),
                )
                created = False
            else:
                pid = f"cfp_{uuid.uuid4().hex[:10]}"
                created_at = now
                conn.execute(
                    """
                    INSERT INTO custom_finish_presets
                        (preset_id, name, base_preset, overrides_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (pid, clean_name, base_preset, overrides_json, created_at, now),
                )
                created = True
        return (
            {
                "preset_id": pid,
                "name": clean_name,
                "base_preset": base_preset,
                "overrides": dict(overrides or {}),
                "is_custom": True,
                "created_at": created_at,
                "updated_at": now,
            },
            created,
        )

    def delete_custom_finish_preset(self, preset_id: str) -> bool:
        """Delete a custom Cinema Finish preset by ``preset_id``; returns True if deleted."""
        with self.write_tx() as conn:
            cur = conn.execute(
                "DELETE FROM custom_finish_presets WHERE preset_id = ?",
                (preset_id,),
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Saved Mastering Configurations (RecipePanel full state persistence)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_mastering_config(row: sqlite3.Row) -> dict[str, Any]:
        cfg: dict[str, Any] = {}
        with contextlib.suppress(Exception):
            loaded = json.loads(str(row["config_json"] or "{}"))
            if isinstance(loaded, dict):
                cfg = loaded
        return {
            "config_id": str(row["config_id"]),
            "name": str(row["name"]),
            "config": cfg,
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }

    def list_mastering_configs(self) -> list[dict[str, Any]]:
        """Return all saved Mastering configurations ordered by most recently updated."""
        with self.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT config_id, name, config_json, created_at, updated_at
                FROM mastering_configs
                ORDER BY updated_at DESC, name ASC
                """
            ).fetchall()
        return [self._row_to_mastering_config(r) for r in rows]

    def get_mastering_config(self, name_or_id: str) -> dict[str, Any] | None:
        """Find a saved Mastering configuration by ``config_id`` or case-insensitive ``name``."""
        key = (name_or_id or "").strip()
        if not key:
            return None
        with self.read_conn() as conn:
            row = conn.execute(
                """
                SELECT config_id, name, config_json, created_at, updated_at
                FROM mastering_configs
                WHERE config_id = ? OR casefold(name) = casefold(?)
                LIMIT 1
                """,
                (key, key),
            ).fetchone()
        return self._row_to_mastering_config(row) if row else None

    def upsert_mastering_config(
        self,
        *,
        name: str,
        config: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        """Insert or update a named Mastering configuration under ``BEGIN IMMEDIATE``."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("El nombre de la configuracion no puede estar vacio.")
        now = utc_now_iso()
        config_json = json.dumps(config or {}, ensure_ascii=False)
        with self.write_tx() as conn:
            existing = conn.execute(
                """
                SELECT config_id, created_at FROM mastering_configs
                WHERE casefold(name) = casefold(?)
                LIMIT 1
                """,
                (clean_name,),
            ).fetchone()
            if existing is not None:
                cid = str(existing["config_id"])
                created_at = str(existing["created_at"])
                conn.execute(
                    """
                    UPDATE mastering_configs
                    SET name = ?, config_json = ?, updated_at = ?
                    WHERE config_id = ?
                    """,
                    (clean_name, config_json, now, cid),
                )
                created = False
            else:
                cid = f"mcfg_{uuid.uuid4().hex[:10]}"
                created_at = now
                conn.execute(
                    """
                    INSERT INTO mastering_configs
                        (config_id, name, config_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (cid, clean_name, config_json, created_at, now),
                )
                created = True
        return (
            {
                "config_id": cid,
                "name": clean_name,
                "config": dict(config or {}),
                "created_at": created_at,
                "updated_at": now,
            },
            created,
        )

    def delete_mastering_config(self, config_id: str) -> bool:
        """Delete a saved Mastering configuration by ``config_id``; returns True if deleted."""
        with self.write_tx() as conn:
            cur = conn.execute(
                "DELETE FROM mastering_configs WHERE config_id = ?",
                (config_id,),
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Safe Studio Cleanup Operations (SQLite Only — Zero Disk Deletion)
    # ------------------------------------------------------------------

    ACTIVE_BATCH_STATUSES: tuple[str, ...] = ("running", "queued", "resuming")

    def delete_library_entry_safe(self, entry_id: str) -> tuple[bool, str | None]:
        """Remove a library ``media_assets`` row (or inactive ``songs`` row) without touching disk.

        Returns ``(deleted, conflict_reason)``. Blocks with conflict if referenced by an active
        ``running``/``queued``/``resuming`` batch.
        """
        placeholders = ",".join("?" for _ in self.ACTIVE_BATCH_STATUSES)
        with self.write_tx() as conn:
            asset_row = conn.execute(
                "SELECT id FROM media_assets WHERE id = ?", (entry_id,)
            ).fetchone()
            if asset_row is not None:
                active_ref = conn.execute(
                    f"""
                    SELECT b.id, b.status
                    FROM songs s
                    JOIN batches b ON b.id = s.batch_id
                    WHERE s.asset_id = ?
                      AND LOWER(b.status) IN ({placeholders})
                    LIMIT 1
                    """,
                    (entry_id, *self.ACTIVE_BATCH_STATUSES),
                ).fetchone()
                if active_ref is not None:
                    return (
                        False,
                        f"El activo pertenece al lote activo {active_ref['id']} ({active_ref['status']}).",
                    )
                affected = conn.execute(
                    "SELECT DISTINCT batch_id FROM songs WHERE asset_id = ?", (entry_id,)
                ).fetchall()
                conn.execute("DELETE FROM songs WHERE asset_id = ?", (entry_id,))
                conn.executemany(
                    "DELETE FROM batches WHERE id = ? AND NOT EXISTS "
                    "(SELECT 1 FROM songs WHERE batch_id = batches.id)",
                    [(row["batch_id"],) for row in affected],
                )
                cur = conn.execute("DELETE FROM media_assets WHERE id = ?", (entry_id,))
                return cur.rowcount > 0, None

            song_row = conn.execute(
                """
                SELECT s.id, b.id AS batch_id, b.status AS batch_status
                FROM songs s
                JOIN batches b ON b.id = s.batch_id
                WHERE s.id = ?
                """,
                (entry_id,),
            ).fetchone()
            if song_row is not None:
                if str(song_row["batch_status"]).lower() in self.ACTIVE_BATCH_STATUSES:
                    return (
                        False,
                        f"La cancion pertenece al lote activo {song_row['batch_id']} ({song_row['batch_status']}).",
                    )
                cur = conn.execute("DELETE FROM songs WHERE id = ?", (entry_id,))
                return cur.rowcount > 0, None

            return False, None

    def _assert_cleanup_idle(self, conn: sqlite3.Connection) -> None:
        placeholders = ",".join("?" for _ in self.ACTIVE_BATCH_STATUSES)
        active = conn.execute(
            f"SELECT id FROM batches WHERE LOWER(status) IN ({placeholders}) LIMIT 1",
            self.ACTIVE_BATCH_STATUSES,
        ).fetchone()
        if active is not None:
            raise PermissionError(f"No se puede limpiar mientras el lote {active['id']} sigue activo.")

    def clear_inactive_library_assets(self) -> dict[str, int]:
        """Clear SQLite library rows only when no batch is active."""
        with self.write_tx() as conn:
            self._assert_cleanup_idle(conn)
            conn.execute("DELETE FROM songs")
            cur = conn.execute("DELETE FROM media_assets")
            conn.execute("DELETE FROM batches")
            return {"deleted_assets": cur.rowcount}

    def cancel_batch_records(self, batch_id: str) -> tuple[bool, list[str]]:
        """Mark a batch, its active songs, and active segments as canceled; return live call IDs."""
        now = utc_now_iso()
        with self.write_tx() as conn:
            row = conn.execute(
                "SELECT id, status FROM batches WHERE id = ?", (batch_id,)
            ).fetchone()
            if row is None:
                return False, []
            call_rows = conn.execute(
                """
                SELECT DISTINCT modal_call_id
                FROM segments
                WHERE batch_id = ?
                  AND modal_call_id IS NOT NULL
                  AND status IN ('queued', 'running', 'cancel_pending')
                """,
                (batch_id,),
            ).fetchall()
            call_ids = [str(r["modal_call_id"]) for r in call_rows if r["modal_call_id"]]
            conn.execute(
                """
                UPDATE segments
                SET status = 'cancelled', finished_at = COALESCE(finished_at, ?),
                    error_message = COALESCE(error_message, 'Cancelado por el operador.')
                WHERE batch_id = ? AND status IN ('queued', 'running', 'cancel_pending')
                """,
                (now, batch_id),
            )
            conn.execute(
                """
                UPDATE songs
                SET status = 'canceled', updated_at = ?
                WHERE batch_id = ? AND status IN ('queued', 'running', 'resuming')
                """,
                (now, batch_id),
            )
            conn.execute(
                """
                UPDATE batches
                SET status = 'canceled', updated_at = ?
                WHERE id = ? AND status IN ('queued', 'running', 'resuming', 'frozen')
                """,
                (now, batch_id),
            )
            return True, call_ids

    def list_active_batch_ids(self) -> list[str]:
        """Return IDs of all batches currently in ``running``, ``queued``, or ``resuming`` state."""
        placeholders = ",".join("?" for _ in self.ACTIVE_BATCH_STATUSES)
        with self.read_conn() as conn:
            rows = conn.execute(
                f"SELECT id FROM batches WHERE LOWER(status) IN ({placeholders}) ORDER BY created_at DESC",
                self.ACTIVE_BATCH_STATUSES,
            ).fetchall()
        return [str(r["id"]) for r in rows]

    def drain_all_active_queues(
        self,
        *,
        reason: str = "actualizacion/redespliegue",
        exclude_batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Atomically mark active batches, songs, and segments as canceled and return active Modal calls."""
        now = utc_now_iso()
        placeholders = ",".join("?" for _ in self.ACTIVE_BATCH_STATUSES)
        note = redact_secrets(f"Cola detenida automaticamente ({reason.strip() or 'mantenimiento'}).")
        with self.write_tx() as conn:
            if exclude_batch_id:
                batch_rows = conn.execute(
                    f"""
                    SELECT id FROM batches
                    WHERE LOWER(status) IN ({placeholders}) AND id != ?
                    """,
                    (*self.ACTIVE_BATCH_STATUSES, exclude_batch_id),
                ).fetchall()
            else:
                batch_rows = conn.execute(
                    f"SELECT id FROM batches WHERE LOWER(status) IN ({placeholders})",
                    self.ACTIVE_BATCH_STATUSES,
                ).fetchall()
            canceled_batches = [str(r["id"]) for r in batch_rows]

            if exclude_batch_id:
                call_rows = conn.execute(
                    """
                    SELECT DISTINCT modal_call_id
                    FROM segments
                    WHERE modal_call_id IS NOT NULL
                      AND modal_call_id != ''
                      AND batch_id != ?
                      AND LOWER(status) IN ('queued', 'running', 'resuming', 'cancel_pending')
                    """,
                    (exclude_batch_id,),
                ).fetchall()
                conn.execute(
                    """
                    UPDATE segments
                    SET status = CASE WHEN COALESCE(modal_call_id, '') != ''
                                      THEN 'cancel_pending' ELSE 'cancelled' END,
                        finished_at = COALESCE(finished_at, ?),
                        error_message = COALESCE(error_message, ?)
                    WHERE batch_id != ?
                      AND LOWER(status) IN ('queued', 'running', 'resuming', 'cancel_pending')
                    """,
                    (now, note, exclude_batch_id),
                )
                conn.execute(
                    """
                    UPDATE songs
                    SET status = 'canceled', updated_at = ?
                    WHERE batch_id != ?
                      AND LOWER(status) IN ('queued', 'running', 'resuming')
                    """,
                    (now, exclude_batch_id),
                )
                conn.execute(
                    f"""
                    UPDATE batches
                    SET status = 'canceled', updated_at = ?
                    WHERE id != ? AND LOWER(status) IN ({placeholders})
                    """,
                    (now, exclude_batch_id, *self.ACTIVE_BATCH_STATUSES),
                )
            else:
                call_rows = conn.execute(
                    """
                    SELECT DISTINCT modal_call_id
                    FROM segments
                    WHERE modal_call_id IS NOT NULL
                      AND modal_call_id != ''
                      AND LOWER(status) IN ('queued', 'running', 'resuming', 'cancel_pending')
                    """
                ).fetchall()
                conn.execute(
                    """
                    UPDATE segments
                    SET status = CASE WHEN COALESCE(modal_call_id, '') != ''
                                      THEN 'cancel_pending' ELSE 'cancelled' END,
                        finished_at = COALESCE(finished_at, ?),
                        error_message = COALESCE(error_message, ?)
                    WHERE LOWER(status) IN ('queued', 'running', 'resuming', 'cancel_pending')
                    """,
                    (now, note),
                )
                conn.execute(
                    """
                    UPDATE songs
                    SET status = 'canceled', updated_at = ?
                    WHERE LOWER(status) IN ('queued', 'running', 'resuming')
                    """,
                    (now,),
                )
                conn.execute(
                    f"""
                    UPDATE batches
                    SET status = 'canceled', updated_at = ?
                    WHERE LOWER(status) IN ({placeholders})
                    """,
                    (now, *self.ACTIVE_BATCH_STATUSES),
                )

            call_ids = [str(r["modal_call_id"]) for r in call_rows if r["modal_call_id"]]
        return {
            "canceled_batches": canceled_batches,
            "call_ids": call_ids,
        }

    def delete_batch_safe(self, batch_id: str, *, force: bool = False) -> tuple[bool, str | None]:
        """Delete a batch (cascading songs/segments). Blocks active batches unless ``force=True``."""
        with self.write_tx() as conn:
            row = conn.execute(
                "SELECT id, status FROM batches WHERE id = ?", (batch_id,)
            ).fetchone()
            if row is None:
                return False, None
            status = str(row["status"]).lower()
            if not force and status in self.ACTIVE_BATCH_STATUSES:
                return (
                    False,
                    f"No se puede eliminar el lote activo {batch_id} (estado: {row['status']}).",
                )
            cur = conn.execute("DELETE FROM batches WHERE id = ?", (batch_id,))
            return cur.rowcount > 0, None

    def clear_inactive_batches(self) -> dict[str, int]:
        """Clear batch history only when no batch is active."""
        with self.write_tx() as conn:
            self._assert_cleanup_idle(conn)
            cur = conn.execute("DELETE FROM batches")
            return {"deleted_batches": cur.rowcount}

    def clear_app_events(self) -> int:
        """Delete historical rows in ``app_events`` under ``BEGIN IMMEDIATE``."""
        with self.write_tx() as conn:
            cur = conn.execute("DELETE FROM app_events")
            return int(cur.rowcount or 0)

    def clear_song_qa_entry(self, song_id: str) -> tuple[dict[str, Any] | None, str | None]:
        """Clear a song's QA selector linkage (output paths + qa_report_path) without touching originals.

        Returns ``(cleared_info, conflict_reason)``.
        """
        now = utc_now_iso()
        with self.write_tx() as conn:
            row = conn.execute(
                """
                SELECT s.id, s.status AS song_status, s.output_mp4_path, s.output_mkv_path,
                       s.qa_report_path, b.id AS batch_id, b.status AS batch_status
                FROM songs s
                JOIN batches b ON b.id = s.batch_id
                WHERE s.id = ?
                """,
                (song_id,),
            ).fetchone()
            if row is None:
                return None, None
            if (
                str(row["batch_status"]).lower() in self.ACTIVE_BATCH_STATUSES
                or str(row["song_status"]).lower() in self.ACTIVE_BATCH_STATUSES
            ):
                return (
                    None,
                    f"No se puede quitar de QA mientras el lote {row['batch_id']} sigue activo.",
                )
            info = {
                "song_id": str(row["id"]),
                "output_mp4_path": str(row["output_mp4_path"] or "") or None,
                "output_mkv_path": str(row["output_mkv_path"] or "") or None,
                "qa_report_path": str(row["qa_report_path"] or "") or None,
            }
            conn.execute(
                """
                UPDATE songs
                SET output_mp4_path = NULL, output_mkv_path = NULL, qa_report_path = NULL,
                    subtitle_srt_path = NULL, subtitle_vtt_path = NULL, subtitle_metadata_json = NULL,
                    updated_at = ?
                WHERE id = ?
                """,
                (now, song_id),
            )
            return info, None
