"""Local media library scanner using ffprobe (never cv2.VideoCapture) (ADR-04 / ADR-07)."""

from __future__ import annotations

import contextlib
import hashlib
import json
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from apps.api.db.connection import StudioDatabase, utc_now_iso
from core.ingest_premaster.cadence_probe import (
    TRAFFIC_ES_TO_READINESS,
    AiReadinessLight,
    PremasterPlan,
    probe_cadence,
)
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
    ai_readiness: AiReadinessLight = "GREEN"
    ai_notes: str
    cadence_type: str = "progressive_2997"
    cadence_label: str = "29.97p"
    premaster_plan_path: str | None = None
    post_seedvr2_unpad: dict[str, int] = Field(default_factory=dict)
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


def probe_media_file(
    file_path: Path,
    *,
    run_layer2: bool = True,
    run_layer3: bool = False,
    is_staged_local: bool = False,
    premaster_plan_path: str | None = None,
    post_seedvr2_unpad: dict[str, int] | None = None,
) -> MediaAssetRecord:
    """Probe a single local video asset via ADR-04 ``cadence_probe`` (Layers 1+2+optional 3)."""
    raw_path = Path(file_path)
    resolved = raw_path.resolve() if raw_path.exists() else raw_path
    now = utc_now_iso()
    asset_id = _asset_id_for_path(resolved)

    plan: PremasterPlan = probe_cadence(
        resolved,
        run_layer2=run_layer2,
        run_layer3=run_layer3,
        is_staged_local=is_staged_local,
    )
    l1 = plan.layer1
    seg_count = len(plan_stage1_chunks(l1.total_frames)) if l1.total_frames > 0 else 0
    primary_audio = l1.audio_tracks[0] if l1.audio_tracks else {}
    unpad_dict = (
        dict(post_seedvr2_unpad)
        if post_seedvr2_unpad is not None
        else plan.geometry.post_seedvr2_unpad.model_dump()
    )

    return MediaAssetRecord(
        id=asset_id,
        file_path=str(resolved),
        filename=resolved.name,
        duration_s=round(l1.duration_s, 3),
        width=l1.width,
        height=l1.height,
        fps_num=l1.fps_num,
        fps_den=l1.fps_den,
        fps_display=l1.fps_str,
        sar=l1.sar,
        dar=l1.dar,
        pix_fmt=l1.pix_fmt,
        codec_name=l1.codec_name,
        audio_codec=str(primary_audio.get("codec_name") or "none"),
        audio_channels=int(primary_audio.get("channels") or 0),
        total_frames=l1.total_frames,
        segment_count_600f=seg_count,
        ai_traffic_light=plan.ai_traffic_light,
        ai_readiness=plan.ai_readiness,
        ai_notes=plan.ai_notes,
        cadence_type=plan.cadence_type,
        cadence_label=plan.cadence_label,
        premaster_plan_path=premaster_plan_path,
        post_seedvr2_unpad=unpad_dict,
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


def upsert_media_asset_record(db: StudioDatabase, rec: MediaAssetRecord) -> MediaAssetRecord:
    """Persist a single ``MediaAssetRecord`` (including ADR-04 cadence & unpad) into SQLite."""
    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO media_assets (
                id, file_path, filename, duration_s, width, height,
                fps_num, fps_den, sar, dar, pix_fmt, codec_name,
                audio_codec, audio_channels, total_frames, segment_count_600f,
                ai_traffic_light, ai_notes, ffprobe_json,
                source_type, remote_path, staged_local_path,
                cadence_type, cadence_label, premaster_plan_path, post_seedvr2_unpad_json,
                scanned_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                cadence_type = excluded.cadence_type,
                cadence_label = excluded.cadence_label,
                premaster_plan_path = COALESCE(excluded.premaster_plan_path, media_assets.premaster_plan_path),
                post_seedvr2_unpad_json = CASE
                    WHEN excluded.premaster_plan_path IS NULL THEN media_assets.post_seedvr2_unpad_json
                    ELSE excluded.post_seedvr2_unpad_json
                END,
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
                rec.cadence_type,
                rec.cadence_label,
                rec.premaster_plan_path,
                json.dumps(rec.post_seedvr2_unpad or {}, ensure_ascii=False),
                rec.scanned_at,
            ),
        )
    return rec


def scan_and_persist_assets(db: StudioDatabase, paths: Sequence[str]) -> list[MediaAssetRecord]:
    """Probe target paths with ADR-04 ``cadence_probe`` and upsert into SQLite ``media_assets``."""
    targets = expand_scan_targets(paths)
    records = [probe_media_file(p) for p in targets]
    for rec in records:
        upsert_media_asset_record(db, rec)
    return list_persisted_assets(db)


def scan_and_persist_staged_drive_asset(
    db: StudioDatabase,
    local_staged_path: Path,
    remote_path: str,
) -> MediaAssetRecord:
    """Probe a staged Google Drive video with ADR-04 ``cadence_probe`` and persist as ``GDRIVE_RCLONE``."""
    resolved = local_staged_path.resolve()
    probed = probe_media_file(resolved, is_staged_local=True)
    rec = probed.model_copy(
        update={
            "source_type": "GDRIVE_RCLONE",
            "remote_path": remote_path,
            "staged_local_path": str(resolved),
        }
    )
    return upsert_media_asset_record(db, rec)


def list_persisted_assets(db: StudioDatabase) -> list[MediaAssetRecord]:
    """Return all scanned media assets ordered by newest scan first."""
    with db.read_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, file_path, filename, duration_s, width, height,
                   fps_num, fps_den, sar, dar, pix_fmt, codec_name,
                   audio_codec, audio_channels, total_frames, segment_count_600f,
                   ai_traffic_light, ai_notes, source_type, remote_path,
                   staged_local_path, cadence_type, cadence_label,
                   premaster_plan_path, post_seedvr2_unpad_json, scanned_at
            FROM media_assets
            ORDER BY scanned_at DESC, filename ASC
            """
        ).fetchall()
    out: list[MediaAssetRecord] = []
    for r in rows:
        light_es: Literal["VERDE", "AMARILLO", "ROJO"] = str(r["ai_traffic_light"])  # type: ignore[assignment]
        readiness: AiReadinessLight = TRAFFIC_ES_TO_READINESS.get(light_es, "AMBER")
        unpad: dict[str, int] = {}
        with contextlib.suppress(Exception):
            loaded = json.loads(str(r["post_seedvr2_unpad_json"] or "{}"))
            if isinstance(loaded, dict):
                unpad = {str(k): int(v) for k, v in loaded.items()}
        out.append(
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
                ai_traffic_light=light_es,
                ai_readiness=readiness,
                ai_notes=str(r["ai_notes"]),
                cadence_type=str(r["cadence_type"] or "progressive_2997"),
                cadence_label=str(r["cadence_label"] or "29.97p"),
                premaster_plan_path=str(r["premaster_plan_path"]) if r["premaster_plan_path"] else None,
                post_seedvr2_unpad=unpad,
                source_type=str(r["source_type"] or "LOCAL"),  # type: ignore[arg-type]
                remote_path=str(r["remote_path"]) if r["remote_path"] else None,
                staged_local_path=str(r["staged_local_path"]) if r["staged_local_path"] else None,
                scanned_at=str(r["scanned_at"]),
            )
        )
    return out
