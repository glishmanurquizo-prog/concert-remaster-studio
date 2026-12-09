"""Local media library scanner using ffprobe (never cv2.VideoCapture) (ADR-04 / ADR-07)."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from apps.api.db.connection import StudioDatabase, utc_now_iso
from core.vsr_cloud.modal_app import plan_stage1_chunks

SUPPORTED_VIDEO_EXTS: frozenset[str] = frozenset(
    {".vob", ".mpg", ".mpeg", ".m2v", ".mp4", ".mkv", ".mov", ".ts", ".avi"}
)


class MediaAssetRecord(BaseModel):
    """Probed media asset metadata persisted in SQLite ``media_assets``."""

    id: str
    file_path: str
    filename: str
    duration_s: float
    width: int
    height: int
    fps_num: int
    fps_den: int
    fps_display: str
    sar: str
    dar: str
    pix_fmt: str
    codec_name: str
    audio_codec: str
    audio_channels: int
    total_frames: int
    segment_count_600f: int
    ai_traffic_light: Literal["VERDE", "AMARILLO", "ROJO"]
    ai_notes: str
    source_type: Literal["LOCAL", "GDRIVE_RCLONE"] = "LOCAL"
    remote_path: str | None = None
    staged_local_path: str | None = None
    scanned_at: str


def _parse_fraction(raw: str | None, fallback: Fraction = Fraction(30000, 1001)) -> Fraction:
    if not raw or raw in ("0/0", "N/A"):
        return fallback
    try:
        if "/" in raw:
            num_s, den_s = raw.split("/", 1)
            num, den = int(num_s), int(den_s)
            if num > 0 and den > 0:
                return Fraction(num, den)
        else:
            val = float(raw)
            if val > 0:
                return Fraction(val).limit_denominator(1001)
    except Exception:
        pass
    return fallback


def _asset_id_for_path(path: Path) -> str:
    norm = str(path.resolve()).lower().encode("utf-8")
    return "ast_" + hashlib.sha256(norm).hexdigest()[:16]


def probe_media_file(file_path: Path) -> MediaAssetRecord:
    """Probe a single local video asset via ``ffprobe`` and compute AI readiness semaphore."""
    resolved = file_path.resolve()
    now = utc_now_iso()
    asset_id = _asset_id_for_path(resolved)

    if not resolved.is_file():
        return MediaAssetRecord(
            id=asset_id,
            file_path=str(resolved),
            filename=resolved.name,
            duration_s=0.0,
            width=0,
            height=0,
            fps_num=30000,
            fps_den=1001,
            fps_display="30000/1001",
            sar="1:1",
            dar="N/A",
            pix_fmt="unknown",
            codec_name="missing",
            audio_codec="none",
            audio_channels=0,
            total_frames=0,
            segment_count_600f=0,
            ai_traffic_light="ROJO",
            ai_notes="Archivo no encontrado en disco local.",
            scanned_at=now,
        )

    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(resolved),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        return MediaAssetRecord(
            id=asset_id,
            file_path=str(resolved),
            filename=resolved.name,
            duration_s=0.0,
            width=0,
            height=0,
            fps_num=30000,
            fps_den=1001,
            fps_display="30000/1001",
            sar="1:1",
            dar="N/A",
            pix_fmt="unknown",
            codec_name="error",
            audio_codec="none",
            audio_channels=0,
            total_frames=0,
            segment_count_600f=0,
            ai_traffic_light="ROJO",
            ai_notes=f"Error ffprobe: {proc.stderr.strip()[:140]}",
            scanned_at=now,
        )

    data: dict[str, Any] = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    if v_stream is None:
        return MediaAssetRecord(
            id=asset_id,
            file_path=str(resolved),
            filename=resolved.name,
            duration_s=float(fmt.get("duration") or 0.0),
            width=0,
            height=0,
            fps_num=30000,
            fps_den=1001,
            fps_display="30000/1001",
            sar="1:1",
            dar="N/A",
            pix_fmt="none",
            codec_name="none",
            audio_codec=str(a_stream.get("codec_name", "none")) if a_stream else "none",
            audio_channels=int(a_stream.get("channels", 0)) if a_stream else 0,
            total_frames=0,
            segment_count_600f=0,
            ai_traffic_light="ROJO",
            ai_notes="Sin pista de video valida detectada.",
            scanned_at=now,
        )

    width = int(v_stream.get("width") or 0)
    height = int(v_stream.get("height") or 0)
    fps = _parse_fraction(v_stream.get("r_frame_rate") or v_stream.get("avg_frame_rate"))
    duration_s = float(v_stream.get("duration") or fmt.get("duration") or 0.0)

    nb_frames_raw = v_stream.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        total_frames = int(nb_frames_raw)
    elif duration_s > 0:
        total_frames = max(1, int(round(duration_s * float(fps))))
    else:
        total_frames = 0

    raw_sar = str(v_stream.get("sample_aspect_ratio") or "").strip()
    sar_frac = _parse_fraction(raw_sar.replace(":", "/"), fallback=Fraction(1))
    sar = f"{sar_frac.numerator}:{sar_frac.denominator}"
    raw_dar = str(v_stream.get("display_aspect_ratio") or "").strip()
    if raw_dar and raw_dar not in ("N/A", "0:1", "0/1"):
        dar = raw_dar
    elif width > 0 and height > 0:
        dar_frac = Fraction(width, height) * sar_frac
        dar = f"{dar_frac.numerator}:{dar_frac.denominator}"
    else:
        dar = "N/A"
    pix_fmt = str(v_stream.get("pix_fmt") or "unknown")
    codec_name = str(v_stream.get("codec_name") or "unknown")
    field_order = str(v_stream.get("field_order") or "progressive")
    audio_codec = str(a_stream.get("codec_name") or "none") if a_stream else "none"
    audio_channels = int(a_stream.get("channels") or 0) if a_stream else 0

    seg_count = len(plan_stage1_chunks(total_frames)) if total_frames > 0 else 0

    # Local AI readiness traffic light (VERDE / AMARILLO / ROJO)
    notes: list[str] = []
    traffic: Literal["VERDE", "AMARILLO", "ROJO"] = "VERDE"

    if width <= 0 or height <= 0 or total_frames <= 0:
        traffic = "ROJO"
        notes.append("Geometria o conteo de cuadros invalido.")
    else:
        if field_order not in ("progressive", "unknown"):
            traffic = "AMARILLO"
            notes.append(f"Entrelazado ({field_order}): requiere premaster QTempGaussMC/IVTC.")
        if audio_codec == "ac3":
            if traffic == "VERDE":
                traffic = "AMARILLO"
            notes.append("Audio AC-3 detectado: aplicar -drc_scale 0 obligatorio.")
        if math.isfinite(duration_s) and duration_s > 900:
            notes.append("Duracion > 15 min: verificar tope de lote en Pre-Calculadora.")
        if not notes:
            notes.append("Flujo progresivo listo para Stage 1 / SeedVR2 10-bit.")

    return MediaAssetRecord(
        id=asset_id,
        file_path=str(resolved),
        filename=resolved.name,
        duration_s=round(duration_s, 3),
        width=width,
        height=height,
        fps_num=fps.numerator,
        fps_den=fps.denominator,
        fps_display=f"{fps.numerator}/{fps.denominator}",
        sar=sar,
        dar=dar,
        pix_fmt=pix_fmt,
        codec_name=codec_name,
        audio_codec=audio_codec,
        audio_channels=audio_channels,
        total_frames=total_frames,
        segment_count_600f=seg_count,
        ai_traffic_light=traffic,
        ai_notes=" ".join(notes),
        scanned_at=now,
    )


def expand_scan_targets(paths: Sequence[str]) -> list[Path]:
    """Expand file/folder paths into deduplicated supported video files."""
    found: list[Path] = []
    seen: set[str] = set()
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            candidates = sorted(
                c for c in p.rglob("*") if c.is_file() and c.suffix.lower() in SUPPORTED_VIDEO_EXTS
            )
        elif p.is_file():
            candidates = [p]
        else:
            candidates = [p]
        for c in candidates:
            key = str(c.resolve()).lower() if c.exists() else str(c).lower()
            if key not in seen:
                seen.add(key)
                found.append(c)
    return found


def scan_and_persist_assets(db: StudioDatabase, paths: Sequence[str]) -> list[MediaAssetRecord]:
    """Probe target paths with ``ffprobe`` and upsert into SQLite ``media_assets``."""
    targets = expand_scan_targets(paths)
    records = [probe_media_file(p) for p in targets]
    if not records:
        return []

    with db.write_tx() as conn:
        for rec in records:
            conn.execute(
                """
                INSERT INTO media_assets (
                    id, file_path, filename, duration_s, width, height,
                    fps_num, fps_den, sar, dar, pix_fmt, codec_name,
                    audio_codec, audio_channels, total_frames, segment_count_600f,
                    ai_traffic_light, ai_notes, ffprobe_json,
                    source_type, remote_path, staged_local_path, scanned_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(file_path) DO UPDATE SET
                    duration_s = excluded.duration_s,
                    width = excluded.width,
                    height = excluded.height,
                    fps_num = excluded.fps_num,
                    fps_den = excluded.fps_den,
                    sar = excluded.sar,
                    dar = excluded.dar,
                    pix_fmt = excluded.pix_fmt,
                    codec_name = excluded.codec_name,
                    audio_codec = excluded.audio_codec,
                    audio_channels = excluded.audio_channels,
                    total_frames = excluded.total_frames,
                    segment_count_600f = excluded.segment_count_600f,
                    ai_traffic_light = excluded.ai_traffic_light,
                    ai_notes = excluded.ai_notes,
                    source_type = excluded.source_type,
                    remote_path = COALESCE(excluded.remote_path, media_assets.remote_path),
                    staged_local_path = COALESCE(excluded.staged_local_path, media_assets.staged_local_path),
                    scanned_at = excluded.scanned_at
                """,
                (
                    rec.id,
                    rec.file_path,
                    rec.filename,
                    rec.duration_s,
                    rec.width,
                    rec.height,
                    rec.fps_num,
                    rec.fps_den,
                    rec.sar,
                    rec.dar,
                    rec.pix_fmt,
                    rec.codec_name,
                    rec.audio_codec,
                    rec.audio_channels,
                    rec.total_frames,
                    rec.segment_count_600f,
                    rec.ai_traffic_light,
                    rec.ai_notes,
                    "{}",
                    rec.source_type,
                    rec.remote_path,
                    rec.staged_local_path,
                    rec.scanned_at,
                ),
            )
    return list_persisted_assets(db)


def scan_and_persist_staged_drive_asset(
    db: StudioDatabase,
    local_staged_path: Path,
    remote_path: str,
) -> MediaAssetRecord:
    """Probe a staged Google Drive video with ``ffprobe`` and persist as ``GDRIVE_RCLONE``."""
    resolved = local_staged_path.resolve()
    probed = probe_media_file(resolved)
    rec = probed.model_copy(
        update={
            "source_type": "GDRIVE_RCLONE",
            "remote_path": remote_path,
            "staged_local_path": str(resolved),
        }
    )
    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO media_assets (
                id, file_path, filename, duration_s, width, height,
                fps_num, fps_den, sar, dar, pix_fmt, codec_name,
                audio_codec, audio_channels, total_frames, segment_count_600f,
                ai_traffic_light, ai_notes, ffprobe_json,
                source_type, remote_path, staged_local_path, scanned_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(file_path) DO UPDATE SET
                duration_s = excluded.duration_s,
                width = excluded.width,
                height = excluded.height,
                fps_num = excluded.fps_num,
                fps_den = excluded.fps_den,
                sar = excluded.sar,
                dar = excluded.dar,
                pix_fmt = excluded.pix_fmt,
                codec_name = excluded.codec_name,
                audio_codec = excluded.audio_codec,
                audio_channels = excluded.audio_channels,
                total_frames = excluded.total_frames,
                segment_count_600f = excluded.segment_count_600f,
                ai_traffic_light = excluded.ai_traffic_light,
                ai_notes = excluded.ai_notes,
                source_type = 'GDRIVE_RCLONE',
                remote_path = excluded.remote_path,
                staged_local_path = excluded.staged_local_path,
                scanned_at = excluded.scanned_at
            """,
            (
                rec.id,
                rec.file_path,
                rec.filename,
                rec.duration_s,
                rec.width,
                rec.height,
                rec.fps_num,
                rec.fps_den,
                rec.sar,
                rec.dar,
                rec.pix_fmt,
                rec.codec_name,
                rec.audio_codec,
                rec.audio_channels,
                rec.total_frames,
                rec.segment_count_600f,
                rec.ai_traffic_light,
                rec.ai_notes,
                "{}",
                rec.source_type,
                rec.remote_path,
                rec.staged_local_path,
                rec.scanned_at,
            ),
        )
    return rec


def list_persisted_assets(db: StudioDatabase) -> list[MediaAssetRecord]:
    """Return all scanned media assets ordered by newest scan first."""
    with db.read_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, file_path, filename, duration_s, width, height,
                   fps_num, fps_den, sar, dar, pix_fmt, codec_name,
                   audio_codec, audio_channels, total_frames, segment_count_600f,
                   ai_traffic_light, ai_notes, source_type, remote_path,
                   staged_local_path, scanned_at
            FROM media_assets
            ORDER BY scanned_at DESC, filename ASC
            """
        ).fetchall()
    return [
        MediaAssetRecord(
            id=str(r["id"]),
            file_path=str(r["file_path"]),
            filename=str(r["filename"]),
            duration_s=float(r["duration_s"]),
            width=int(r["width"]),
            height=int(r["height"]),
            fps_num=int(r["fps_num"]),
            fps_den=int(r["fps_den"]),
            fps_display=f"{int(r['fps_num'])}/{int(r['fps_den'])}",
            sar=str(r["sar"]),
            dar=str(r["dar"]),
            pix_fmt=str(r["pix_fmt"]),
            codec_name=str(r["codec_name"]),
            audio_codec=str(r["audio_codec"]),
            audio_channels=int(r["audio_channels"]),
            total_frames=int(r["total_frames"]),
            segment_count_600f=int(r["segment_count_600f"]),
            ai_traffic_light=str(r["ai_traffic_light"]),  # type: ignore[arg-type]
            ai_notes=str(r["ai_notes"]),
            source_type=str(r["source_type"] or "LOCAL"),  # type: ignore[arg-type]
            remote_path=str(r["remote_path"]) if r["remote_path"] else None,
            staged_local_path=str(r["staged_local_path"]) if r["staged_local_path"] else None,
            scanned_at=str(r["scanned_at"]),
        )
        for r in rows
    ]
