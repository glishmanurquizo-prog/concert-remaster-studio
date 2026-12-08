"""Durable Modal Cloud Orchestrator for Concert Remaster Studio v2.0 (ADR-03 / ADR-07).

Handles:
- Durable ``App.deploy()`` + ``Function.spawn()`` persisting ``modal_call_id`` in SQLite.
- ``9 + 1`` GPU slot live status snapshots (9 RTX-PRO-6000 Stage 2 + 1 Hot RTX Seal / Fallback).
- Live container polling via ``modal container list --json`` (verified on SDK 1.7.0 Starter).
- 4-stage Kill-Switch execution wired to SQLite queue freeze and ``core/vsr_cloud/kill_switch.py``.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import os
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import modal
from pydantic import BaseModel, Field

from apps.api.config import get_default_app_data_dir
from apps.api.db.connection import StudioDatabase, utc_now_iso
from apps.api.services.recovery import ReconciliationReport, reconcile_batch_state
from apps.api.services.vault import CredentialVault
from apps.api.services.ws_hub import StudioWebSocketHub
from core.vsr_cloud.budget_guard import (
    BudgetDecision,
    BudgetPolicy,
    SongEstimateInput,
    TemporalPolicy,
    evaluate_budget_guard,
)
from core.vsr_cloud.kill_switch import (
    CmdRunner,
    KillSwitchExecutor,
    KillSwitchReport,
    _parse_modal_containers,
)
from core.vsr_cloud.modal_app import APP_NAME, WORK_VOL_NAME, plan_stage1_chunks
from core.vsr_cloud.rate_card import RateCard, load_rate_card


class GpuSlotSnapshot(BaseModel):
    """Telemetry snapshot for one of the 10 Modal Starter slots (9 Stage 2 + 1 Hot Seal)."""

    slot_index: int
    role: str
    gpu: str
    status: str  # idle | running | sealing | frozen
    batch_id: str | None = None
    song_id: str | None = None
    segment_index: int | None = None
    modal_call_id: str | None = None


class CloudStatusSnapshot(BaseModel):
    """Live cloud & FinOps status returned by ``GET /api/cloud/status``."""

    app_name: str
    live_containers: int | None
    max_containers: int = 10
    kill_switch_frozen: bool
    spent_today_usd: float
    max_daily_usd: float
    rate_card_source: str
    modal_auth_source: str
    slots: list[GpuSlotSnapshot] = Field(default_factory=list)


class ModalOrchestrator:
    """Coordinates SQLite WAL batches, durable Modal spawning, recovery, and Kill-Switch."""

    def __init__(
        self,
        db: StudioDatabase,
        vault: CredentialVault,
        ws_hub: StudioWebSocketHub,
        *,
        app_name: str = APP_NAME,
        output_dir: Path | None = None,
        cmd_runner: CmdRunner | None = None,
        cancel_call_cb: Callable[[str], None] | None = None,
        spawn_segment_cb: Callable[[str, int, int, int], str] | None = None,
        spawn_canary_cb: Callable[..., str] | None = None,
        upload_file_cb: Callable[[Path, str], None] | None = None,
        prepare_stage1_cb: Callable[[str, str, int, int, int], dict[str, Any]] | None = None,
        download_stream_cb: Callable[[str], Iterable[bytes]] | None = None,
        call_result_cb: Callable[[str], dict[str, Any]] | None = None,
    ) -> None:
        self.db = db
        self.vault = vault
        self.ws_hub = ws_hub
        self.app_name = app_name
        self.output_dir = Path(output_dir) if output_dir else (get_default_app_data_dir() / "outputs")
        self._cmd_runner = cmd_runner
        self._cancel_call_cb = cancel_call_cb
        self._spawn_segment_cb = spawn_segment_cb
        self._spawn_canary_cb = spawn_canary_cb
        self._upload_file_cb = upload_file_cb
        self._prepare_stage1_cb = prepare_stage1_cb
        self._download_stream_cb = download_stream_cb
        self._call_result_cb = call_result_cb
        bundled_cli = Path(sys.executable).with_name("modal.exe" if os.name == "nt" else "modal")
        self._modal_cli = str(bundled_cli) if cmd_runner is None and bundled_cli.is_file() else "modal"

    def get_rate_card(self) -> RateCard:
        return load_rate_card(try_live_modal=False)

    def _build_estimate_inputs(
        self,
        asset_ids: list[str],
        *,
        temporal_policy: TemporalPolicy,
        enable_rife_vfi: bool,
        preset_mode: str = "production",
    ) -> tuple[list[SongEstimateInput], list[dict[str, Any]]]:
        if preset_mode == "canary_129f":
            canary_assets: list[dict[str, Any]] = []
            if asset_ids:
                with self.db.read_conn() as conn:
                    row = conn.execute(
                        """
                        SELECT id, file_path, filename, duration_s, width, height,
                               fps_num, fps_den, sar, dar, total_frames, segment_count_600f
                        FROM media_assets
                        WHERE id = ?
                        """,
                        (asset_ids[0],),
                    ).fetchone()
                if not row:
                    raise KeyError(f"Activo de biblioteca no encontrado: {asset_ids[0]}")
                canary_assets.append(dict(row))
            # 129 frames @ 29.97 fps ~= 4.304 seconds
            return (
                [
                    SongEstimateInput(
                        song_id=canary_assets[0]["id"] if canary_assets else "canary_129f",
                        duration_s=4.304,
                        temporal_policy=TemporalPolicy.STANDARD_2997,
                        enable_rife_vfi=False,
                        estimated_temp_gib=0.25,
                    )
                ],
                canary_assets,
            )

        if not asset_ids:
            raise ValueError("Debe seleccionar al menos un activo de biblioteca.")

        placeholders = ",".join("?" for _ in asset_ids)
        with self.db.read_conn() as conn:
            rows = conn.execute(
                f"""
                SELECT id, file_path, filename, duration_s, width, height, fps_num, fps_den,
                       sar, dar, total_frames, segment_count_600f
                FROM media_assets
                WHERE id IN ({placeholders})
                """,
                asset_ids,
            ).fetchall()

        by_id = {str(r["id"]): dict(r) for r in rows}
        ordered_assets: list[dict[str, Any]] = []
        inputs: list[SongEstimateInput] = []
        for aid in asset_ids:
            if aid not in by_id:
                raise KeyError(f"Activo de biblioteca no encontrado: {aid}")
            asset = by_id[aid]
            ordered_assets.append(asset)
            dur = max(1.0, float(asset["duration_s"] or 1.0))
            est_gib = max(0.5, (dur / 60.0) * 1.4)
            inputs.append(
                SongEstimateInput(
                    song_id=aid,
                    duration_s=dur,
                    temporal_policy=temporal_policy,
                    enable_rife_vfi=enable_rife_vfi,
                    estimated_temp_gib=round(est_gib, 3),
                )
            )
        return inputs, ordered_assets

    def estimate_batch(
        self,
        asset_ids: list[str],
        *,
        preset_id: str = "archival-45m-oklab-10bit",
        temporal_policy: TemporalPolicy = TemporalPolicy.STANDARD_2997,
        enable_rife_vfi: bool = False,
        max_usd_cap: float = 10.0,
        max_daily_usd: float | None = None,
        current_volume_gib: float = 0.0,
        budget_override_ack: bool = False,
    ) -> dict[str, Any]:
        preset = self._get_preset(preset_id)
        preset_mode = str(preset["config"].get("mode", "production"))
        inputs, _ = self._build_estimate_inputs(
            asset_ids,
            temporal_policy=temporal_policy,
            enable_rife_vfi=enable_rife_vfi,
            preset_mode=preset_mode,
        )
        spent_today = self.db.get_spent_today_usd()
        daily_cap = (
            max_daily_usd
            if max_daily_usd is not None
            else float(self.db.get_setting("max_daily_usd", "25.0"))
        )
        policy = BudgetPolicy(
            max_usd_cap=max_usd_cap,
            max_daily_usd=daily_cap,
            spent_today_usd=spent_today,
            current_volume_gib=current_volume_gib,
            budget_override_ack=budget_override_ack,
        )
        decision: BudgetDecision = evaluate_budget_guard(
            inputs, policy, rate_card=self.get_rate_card()
        )
        # Conservative ETA estimate in seconds across up to 9 RTX-PRO-6000 slots
        total_min = decision.estimate.total_video_minutes
        parallel_factor = min(9.0, max(1.0, float(len(inputs) * 2)))
        eta_s = round((total_min * 44.0) / parallel_factor + 18.0, 1)

        return {
            "allowed": decision.allowed,
            "http_status": decision.http_status,
            "reasons": decision.reasons,
            "estimate": decision.estimate.model_dump(),
            "spent_today_usd": round(spent_today, 6),
            "max_usd_cap": max_usd_cap,
            "max_daily_usd": daily_cap,
            "eta_seconds": eta_s,
            "preset_mode": preset_mode,
        }

    def _get_preset(self, preset_id: str) -> dict[str, Any]:
        with self.db.read_conn() as conn:
            row = conn.execute(
                "SELECT id, name, description, is_builtin, config_json FROM presets WHERE id = ?",
                (preset_id,),
            ).fetchone()
        if not row:
            raise KeyError(f"Preset no encontrado: {preset_id}")
        return {
            "id": str(row["id"]),
            "name": str(row["name"]),
            "description": str(row["description"]),
            "is_builtin": bool(row["is_builtin"]),
            "config": json.loads(row["config_json"]),
        }

    async def create_and_launch_batch(
        self,
        *,
        name: str,
        asset_ids: list[str],
        preset_id: str = "archival-45m-oklab-10bit",
        temporal_policy: TemporalPolicy = TemporalPolicy.STANDARD_2997,
        enable_rife_vfi: bool = False,
        max_usd_cap: float = 10.0,
        max_daily_usd: float | None = None,
        current_volume_gib: float = 0.0,
        budget_override_ack: bool = False,
        dispatch_cloud: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        """Validate Kill-Switch & FinOps budget guard (409 on block) and persist batch atomically."""
        frozen_response = {
            "detail": "Cola local congelada por Kill-Switch activo.",
            "code": "KILL_SWITCH_FROZEN",
        }
        if self.db.is_kill_switch_frozen():
            return 409, frozen_response

        est_payload = self.estimate_batch(
            asset_ids,
            preset_id=preset_id,
            temporal_policy=temporal_policy,
            enable_rife_vfi=enable_rife_vfi,
            max_usd_cap=max_usd_cap,
            max_daily_usd=max_daily_usd,
            current_volume_gib=current_volume_gib,
            budget_override_ack=budget_override_ack,
        )
        if not est_payload["allowed"]:
            return 409, {
                "detail": " ".join(est_payload["reasons"]),
                "code": "BUDGET_EXCEEDED",
                "reasons": est_payload["reasons"],
                "estimate": est_payload["estimate"],
                "requires_override_ack": not any(
                    "Volumen v2" in r for r in est_payload["reasons"]
                ),
            }

        preset_mode = est_payload["preset_mode"]
        _, assets = self._build_estimate_inputs(
            asset_ids,
            temporal_policy=temporal_policy,
            enable_rife_vfi=enable_rife_vfi,
            preset_mode=preset_mode,
        )

        batch_id = f"bat_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        est = est_payload["estimate"]
        created_segments: list[tuple[str, int, int, int]] = []

        with self.db.write_tx() as conn:
            if self.db.is_kill_switch_frozen(conn):
                return 409, frozen_response
            conn.execute(
                """
                INSERT INTO batches (
                    id, name, preset_id, status, max_usd_cap, max_daily_usd,
                    estimated_usd, buffered_usd, actual_usd, budget_override_ack,
                    kill_switch_frozen, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0.0, ?, 0, ?, ?)
                """,
                (
                    batch_id,
                    name.strip() or f"Lote {batch_id[-6:]}",
                    preset_id,
                    "queued",
                    max_usd_cap,
                    est_payload["max_daily_usd"],
                    est["estimated_usd"],
                    est["buffered_usd"],
                    1 if budget_override_ack else 0,
                    now,
                    now,
                ),
            )

            if preset_mode == "canary_129f":
                # Ensure synthetic canary asset row exists if none provided
                canary_asset_id = asset_ids[0] if asset_ids else "ast_canary_129f"
                if not asset_ids:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO media_assets (
                            id, file_path, filename, duration_s, width, height,
                            fps_num, fps_den, sar, dar, pix_fmt, codec_name,
                            audio_codec, audio_channels, total_frames, segment_count_600f,
                            ai_traffic_light, ai_notes, ffprobe_json, scanned_at
                        ) VALUES (?, ?, ?, 4.304, 1808, 1200, 30000, 1001, '1:1', '3:2',
                                  'yuv420p10le', 'synthetic', 'none', 0, 129, 1, 'VERDE',
                                  'Canario sintetico 129f (4n+1)', '{}', ?)
                        """,
                        (canary_asset_id, "synthetic://canary_129f", "canary_129f.synthetic", now),
                    )
                song_id = f"sng_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO songs (
                        id, batch_id, asset_id, status, temporal_policy, enable_rife_vfi,
                        total_segments, completed_segments, estimated_usd, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, '29.97p', 0, 1, 0, ?, ?, ?)
                    """,
                    (
                        song_id,
                        batch_id,
                        canary_asset_id,
                        "queued",
                        est["estimated_usd"],
                        now,
                        now,
                    ),
                )
                seg_id = f"seg_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO segments (
                        id, song_id, batch_id, segment_index, status, slot_index,
                        worker_gpu, useful_frames
                    ) VALUES (?, ?, ?, 0, ?, 1, 'RTX-PRO-6000', 129)
                    """,
                    (seg_id, song_id, batch_id, "queued"),
                )
                created_segments.append((seg_id, 0, 1808, 1200))
            else:
                per_song_est = est["estimated_usd"] / max(1, len(assets))
                slot_cursor = 0
                for asset in assets:
                    song_id = f"sng_{uuid.uuid4().hex[:10]}"
                    total_frames = max(1, int(asset["total_frames"] or 600))
                    chunks = plan_stage1_chunks(total_frames)
                    conn.execute(
                        """
                        INSERT INTO songs (
                            id, batch_id, asset_id, status, temporal_policy, enable_rife_vfi,
                            total_segments, completed_segments, estimated_usd, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                        """,
                        (
                            song_id,
                            batch_id,
                            asset["id"],
                            "queued",
                            temporal_policy.value,
                            1 if enable_rife_vfi else 0,
                            len(chunks),
                            round(per_song_est, 6),
                            now,
                            now,
                        ),
                    )
                    for ch in chunks:
                        seg_id = f"seg_{uuid.uuid4().hex[:10]}"
                        slot_idx = (slot_cursor % 9) + 1
                        slot_cursor += 1
                        conn.execute(
                            """
                            INSERT INTO segments (
                                id, song_id, batch_id, segment_index, status, slot_index,
                                worker_gpu, useful_frames
                            ) VALUES (?, ?, ?, ?, 'queued', ?, 'RTX-PRO-6000', ?)
                            """,
                            (seg_id, song_id, batch_id, ch.segment_index, slot_idx, ch.useful_count),
                        )
                        created_segments.append(
                            (
                                seg_id,
                                ch.segment_index,
                                int(asset["width"] or 1808),
                                int(asset["height"] or 1200),
                            )
                        )

        # Optional durable cloud dispatch via Function.spawn() persisting modal_call_id
        spawned_ids: list[str] = []
        if dispatch_cloud:
            try:
                spawned_ids = await asyncio.to_thread(
                    self._spawn_segments_durable,
                    batch_id=batch_id,
                    preset_mode=preset_mode,
                    segments=created_segments,
                    assets=assets,
                )
            except Exception:
                return 502, {
                    "detail": "El despacho Modal no pudo completarse.",
                    "batch_id": batch_id,
                }
            if len(spawned_ids) != len(created_segments):
                return 409, frozen_response

        await self.ws_hub.emit_log(
            "STAGE-1",
            (
                f"Lote '{batch_id}' creado ({len(created_segments)} segmentos, "
                f"estimado ${est['estimated_usd']:.4f} USD, llamadas Modal={len(spawned_ids)})."
            ),
        )
        batch_view = self.get_batch_detail(batch_id)
        await self.ws_hub.emit("batch.progress", batch_view, tag="GPU")
        await self.ws_hub.emit(
            "gpu.slots",
            {"slots": [s.model_dump() for s in self.get_gpu_slots()]},
            tag="GPU",
        )
        return 201, batch_view

    def _upload_local_video_to_volume(
        self,
        local_path: Path,
        remote_relpath: str,
        *,
        client: modal.Client | None = None,
    ) -> str:
        """Upload a real local video file into Modal Volume v2 (zero ``.pt`` intermediates)."""
        if not local_path.is_file():
            raise FileNotFoundError(f"Video local no encontrado para subir a Modal: {local_path}")
        if self._upload_file_cb is not None:
            self._upload_file_cb(local_path, remote_relpath)
            return remote_relpath

        vol = modal.Volume.from_name(WORK_VOL_NAME, client=client)
        with vol.batch_upload(force=True) as batch:
            batch.put_file(str(local_path), remote_relpath)
        return remote_relpath

    def download_remote_file_atomic(
        self,
        remote_relpath: str,
        local_dest: Path,
        *,
        client: modal.Client | None = None,
    ) -> Path:
        """Download a remote Volume v2 file atomically via ``.tmp`` -> verify -> ``os.replace``."""
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=local_dest.parent,
            prefix=f".{local_dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            written = 0
            try:
                if self._download_stream_cb is not None:
                    chunks = self._download_stream_cb(remote_relpath)
                else:
                    vol = modal.Volume.from_name(WORK_VOL_NAME, client=client)
                    chunks = vol.read_file(remote_relpath)

                for chunk in chunks:
                    if chunk:
                        tmp.write(chunk)
                        written += len(chunk)
                tmp.close()
                if written <= 0 or tmp_path.stat().st_size != written:
                    raise OSError(f"Descarga atomica vacia o incompleta para {remote_relpath}")
                os.replace(tmp_path, local_dest)
            finally:
                tmp.close()
                tmp_path.unlink(missing_ok=True)
        return local_dest

    def _invoke_canary_spawn(
        self,
        *,
        client: modal.Client | None,
        canary_kwargs: dict[str, Any],
    ) -> str:
        if self._spawn_canary_cb is not None:
            sig = inspect.signature(self._spawn_canary_cb)
            if len(sig.parameters) == 0:
                return self._spawn_canary_cb()
            return self._spawn_canary_cb(**canary_kwargs)
        fn = modal.Function.from_name(self.app_name, "canary_129f", client=client)
        return str(fn.spawn(**canary_kwargs).object_id)

    def _spawn_segments_durable(
        self,
        *,
        batch_id: str,
        preset_mode: str,
        segments: list[tuple[str, int, int, int]],
        assets: list[dict[str, Any]] | None = None,
    ) -> list[str]:
        """Upload source videos to Volume v2, spawn durable Modal calls, and save ``modal_call_id``."""
        spawned: list[str] = []
        now = utc_now_iso()
        canary = preset_mode == "canary_129f"
        injected = self._spawn_canary_cb if canary else self._spawn_segment_cb
        need_client = (injected is None) or (
            bool(assets) and self._upload_file_cb is None and injected is None
        )
        client_context = self.vault.modal_client() if need_client else contextlib.nullcontext()

        with client_context as client:
            canary_kwargs: dict[str, Any] = {}
            if canary and assets:
                src = assets[0]
                src_path = Path(str(src["file_path"]))
                stem = src_path.stem or "canary_129f"
                safe_stem = "".join(c if (c.isalnum() or c in "-_") else "_" for c in stem)
                remote_input = f"canary/{safe_stem}/input/{src_path.name}"
                if src_path.is_file():
                    self._upload_local_video_to_volume(src_path, remote_input, client=client)
                canary_kwargs = {
                    "input_relpath": remote_input,
                    "stem": safe_stem,
                    "target_h": 1200,
                    "target_w": 1808,
                    "fps_num": int(src.get("fps_num") or 30000),
                    "fps_den": int(src.get("fps_den") or 1001),
                    "sar": str(src.get("sar") or "1:1"),
                    "dar": str(src.get("dar") or ""),
                }
            elif (not canary) and assets:
                # Upload real video file(s) and prepare lossless Stage 1 MKV chunks (zero .pt)
                for src in assets:
                    src_path = Path(str(src["file_path"]))
                    if not src_path.is_file():
                        continue
                    remote_input = f"{batch_id}/inputs/{src_path.name}"
                    self._upload_local_video_to_volume(src_path, remote_input, client=client)
                    total_frames = max(1, int(src.get("total_frames") or 600))
                    fps_num = int(src.get("fps_num") or 30000)
                    fps_den = int(src.get("fps_den") or 1001)
                    if self._prepare_stage1_cb is not None:
                        self._prepare_stage1_cb(
                            batch_id, remote_input, total_frames, fps_num, fps_den
                        )
                    elif injected is None:
                        s1_fn = modal.Function.from_name(
                            self.app_name, "stage1_prepare_chunks", client=client
                        )
                        s1_fn.remote(
                            job_id=batch_id,
                            input_relpath=remote_input,
                            total_frames=total_frames,
                            fps_num=fps_num,
                            fps_den=fps_den,
                        )

            for seg_id, seg_idx, width, height in segments:
                # Commit each ID before a subsequent spawn can fail or the queue can freeze.
                with self.db.write_tx() as conn:
                    if self.db.is_kill_switch_frozen(conn):
                        return spawned
                    if canary:
                        call_id = self._invoke_canary_spawn(
                            client=client, canary_kwargs=canary_kwargs
                        )
                    elif self._spawn_segment_cb is not None:
                        call_id = self._spawn_segment_cb(batch_id, seg_idx, width, height)
                    else:
                        worker_cls = modal.Cls.from_name(
                            self.app_name, "SeedVR2Worker", client=client
                        )
                        fc = worker_cls().process_segment.spawn(
                            job_id=batch_id,
                            segment_index=seg_idx,
                            width=width,
                            height=height,
                        )
                        call_id = str(fc.object_id)

                    conn.execute(
                        """
                        UPDATE segments
                        SET modal_call_id = ?, status = 'running', started_at = ?
                        WHERE id = ?
                        """,
                        (call_id, now, seg_id),
                    )
                    conn.execute(
                        "UPDATE songs SET status = 'running', updated_at = ? "
                        "WHERE status = 'queued' AND id = (SELECT song_id FROM segments WHERE id = ?)",
                        (now, seg_id),
                    )
                    conn.execute(
                        "UPDATE batches SET status = 'running', updated_at = ? "
                        "WHERE id = ? AND status = 'queued'",
                        (now, batch_id),
                    )
                    spawned.append(call_id)
        return spawned

    async def collect_canary_output(
        self,
        batch_id: str,
        *,
        local_output_dir: Path | None = None,
    ) -> dict[str, Any] | None:
        """Fetch completed ``canary_129f`` result and atomically download sealed 10-bit MP4."""
        detail = self.get_batch_detail(batch_id)
        if detail.get("preset_id") != "canary-129f" or not detail.get("songs"):
            return None

        song = detail["songs"][0]
        segs = song.get("segments", [])
        if not segs or not segs[0].get("modal_call_id"):
            return None

        call_id = str(segs[0]["modal_call_id"])
        seg_id = str(segs[0]["id"])
        song_id = str(song["id"])

        need_client = self._call_result_cb is None or self._download_stream_cb is None
        client_ctx = self.vault.modal_client() if need_client else contextlib.nullcontext()

        with client_ctx as client:
            if self._call_result_cb is not None:
                result = self._call_result_cb(call_id)
            else:
                fc = modal.FunctionCall.from_id(call_id, client=client)
                try:
                    result = fc.get(timeout=0)
                except TimeoutError:
                    return None

            remote_relpath = str(result.get("remote_output_relpath") or "")
            if not remote_relpath:
                return None

            dest_root = (local_output_dir or self.output_dir) / "canary"
            local_dest = dest_root / Path(remote_relpath).name
            self.download_remote_file_atomic(remote_relpath, local_dest, client=client)

        now = utc_now_iso()
        with self.db.write_tx() as conn:
            conn.execute(
                "UPDATE segments SET status = 'done', finished_at = ? WHERE id = ?",
                (now, seg_id),
            )
            conn.execute(
                """
                UPDATE songs
                SET status = 'done', completed_segments = 1, output_mp4_path = ?, updated_at = ?
                WHERE id = ?
                """,
                (str(local_dest), now, song_id),
            )
            conn.execute(
                "UPDATE batches SET status = 'done', updated_at = ? WHERE id = ?",
                (now, batch_id),
            )

        await self.ws_hub.emit_log(
            "STAGE-3",
            (
                f"Canario 129f descargado atomicamente en {local_dest} "
                f"(verified_frames={result.get('verified_frames')}, "
                f"peak_host_ram_gib={result.get('peak_host_ram_gib')}, "
                f"peak_vram_gb={result.get('peak_vram_gb')})."
            ),
        )
        return {
            "batch_id": batch_id,
            "local_mp4_path": str(local_dest),
            "remote_output_relpath": remote_relpath,
            "telemetry": result,
        }

    async def resume_batch(self, batch_id: str) -> ReconciliationReport:
        """Reconcile persisted segments against Modal, collect finished canary MP4, and emit progress."""
        canary_download = await self.collect_canary_output(batch_id)
        report = await asyncio.to_thread(reconcile_batch_state, self.db, self.vault, batch_id)
        if canary_download is not None:
            report.notes.append(f"Canario descargado en {canary_download['local_mp4_path']}.")
        await self.ws_hub.emit_log(
            "STAGE-1",
            (
                f"Reconciliacion lote '{batch_id}': completados={report.reconciled_done}, "
                f"en_curso={report.still_running}, reencolados={report.requeued_pending}."
            ),
        )
        batch_view = self.get_batch_detail(batch_id)
        await self.ws_hub.emit("batch.progress", batch_view, tag="GPU")
        await self.ws_hub.emit(
            "gpu.slots",
            {"slots": [s.model_dump() for s in self.get_gpu_slots()]},
            tag="GPU",
        )
        return report

    async def trigger_kill_switch(self) -> KillSwitchReport:
        """Execute 4-stage Kill-Switch (freeze SQLite -> cancel calls -> app stop -> poll=0)."""
        active_calls: list[str] = []

        def cancel_call(call_id: str) -> None:
            try:
                with self.vault.modal_client() as client:
                    modal.FunctionCall.from_id(call_id, client=client).cancel(terminate_containers=True)
            except Exception:
                raise RuntimeError("No se pudo cancelar la llamada Modal.") from None

        executor = KillSwitchExecutor(
            app_name=self.app_name,
            modal_cli=self._modal_cli,
            modal_env=self.vault.get_modal_subprocess_env(),
            freeze_queue_cb=lambda: active_calls.extend(self.db.set_kill_switch_frozen(True)),
            cancel_call_cb=self._cancel_call_cb or cancel_call,
            cmd_runner=self._cmd_runner,
            max_poll_attempts=5,
            poll_interval_s=1.0,
        )
        report = executor.execute(active_call_ids=active_calls)

        await self.ws_hub.emit(
            "killswitch.status",
            report.model_dump(),
            tag="KILLSWITCH",
        )
        await self.ws_hub.emit_log(
            "KILLSWITCH",
            report.telemetry_message,
            level="INFO" if report.verified_zero else "ERROR",
        )
        await self.ws_hub.emit(
            "gpu.slots",
            {"slots": [s.model_dump() for s in self.get_gpu_slots()]},
            tag="KILLSWITCH",
        )
        return report

    def poll_live_container_count(self) -> int | None:
        """Return the verified count, or None when the CLI cannot establish it."""
        cmd = [self._modal_cli, "container", "list", "--json"]
        try:
            if self._cmd_runner is not None:
                rc, stdout, _ = self._cmd_runner(cmd, 10.0)
            else:
                env = self.vault.get_modal_subprocess_env()
                full_env = {**os.environ, **env}
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=8,
                    check=False,
                    env=full_env,
                )
                rc, stdout = proc.returncode, proc.stdout
            if rc != 0:
                return None
            return len(_parse_modal_containers(stdout, app_name=self.app_name))
        except Exception:
            return None

    def get_gpu_slots(self) -> list[GpuSlotSnapshot]:
        """Build live 9+1 GPU slot grid (Slots 1..9 Stage 2 RTX-PRO-6000 + Slot 10 Hot RTX Seal)."""
        frozen = self.db.is_kill_switch_frozen()
        with self.db.read_conn() as conn:
            active_segs = conn.execute(
                """
                SELECT slot_index, batch_id, song_id, segment_index, modal_call_id, worker_gpu, status
                FROM segments
                WHERE status = 'running'
                ORDER BY segment_index ASC
                """
            ).fetchall()

        by_slot: dict[int, dict[str, Any]] = {}
        for row in active_segs:
            idx = int(row["slot_index"] or 1)
            if idx not in by_slot:
                by_slot[idx] = dict(row)

        slots: list[GpuSlotSnapshot] = []
        for idx in range(1, 10):
            rec = by_slot.get(idx)
            slots.append(
                GpuSlotSnapshot(
                    slot_index=idx,
                    role="STAGE-2 VSR",
                    gpu=str(rec["worker_gpu"]) if rec else "RTX-PRO-6000",
                    status="frozen" if frozen else ("running" if rec else "idle"),
                    batch_id=str(rec["batch_id"]) if rec else None,
                    song_id=str(rec["song_id"]) if rec else None,
                    segment_index=int(rec["segment_index"]) if rec else None,
                    modal_call_id=str(rec["modal_call_id"]) if rec and rec["modal_call_id"] else None,
                )
            )

        # Slot 10: Hot RTX Seal / Multi-GPU Fallback
        rec10 = by_slot.get(10)
        slots.append(
            GpuSlotSnapshot(
                slot_index=10,
                role="HOT RTX SEAL",
                gpu="RTX-PRO-6000 / L4+",
                status="frozen" if frozen else ("sealing" if rec10 else "idle"),
                batch_id=str(rec10["batch_id"]) if rec10 else None,
                song_id=str(rec10["song_id"]) if rec10 else None,
                segment_index=int(rec10["segment_index"]) if rec10 else None,
                modal_call_id=str(rec10["modal_call_id"]) if rec10 and rec10["modal_call_id"] else None,
            )
        )
        return slots

    def get_cloud_status(self, *, query_live_cli: bool = False) -> CloudStatusSnapshot:
        _, _, auth_src = self.vault.get_modal_credentials()
        rc = self.get_rate_card()
        live_count = self.poll_live_container_count() if query_live_cli else None
        return CloudStatusSnapshot(
            app_name=self.app_name,
            live_containers=live_count,
            max_containers=10,
            kill_switch_frozen=self.db.is_kill_switch_frozen(),
            spent_today_usd=round(self.db.get_spent_today_usd(), 6),
            max_daily_usd=float(self.db.get_setting("max_daily_usd", "25.0")),
            rate_card_source=rc.source.value,
            modal_auth_source=auth_src,
            slots=self.get_gpu_slots(),
        )

    def list_batches(self) -> list[dict[str, Any]]:
        with self.db.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT id, name, preset_id, status, max_usd_cap, max_daily_usd,
                       estimated_usd, buffered_usd, actual_usd, budget_override_ack,
                       kill_switch_frozen, created_at, updated_at
                FROM batches
                ORDER BY created_at DESC
                LIMIT 50
                """
            ).fetchall()
        return [self.get_batch_detail(str(r["id"])) for r in rows]

    def get_batch_detail(self, batch_id: str) -> dict[str, Any]:
        with self.db.read_conn() as conn:
            batch = conn.execute(
                "SELECT * FROM batches WHERE id = ?",
                (batch_id,),
            ).fetchone()
            if not batch:
                raise KeyError(f"Lote no encontrado: {batch_id}")

            songs = conn.execute(
                """
                SELECT s.*, a.filename, a.width, a.height, a.duration_s
                FROM songs s
                LEFT JOIN media_assets a ON a.id = s.asset_id
                WHERE s.batch_id = ?
                ORDER BY s.created_at ASC
                """,
                (batch_id,),
            ).fetchall()

            segments = conn.execute(
                """
                SELECT * FROM segments
                WHERE batch_id = ?
                ORDER BY song_id ASC, segment_index ASC
                """,
                (batch_id,),
            ).fetchall()

        segs_by_song: dict[str, list[dict[str, Any]]] = {}
        for seg in segments:
            d = dict(seg)
            segs_by_song.setdefault(str(d["song_id"]), []).append(d)

        song_list: list[dict[str, Any]] = []
        for s in songs:
            sd = dict(s)
            sd["segments"] = segs_by_song.get(str(sd["id"]), [])
            song_list.append(sd)

        out = dict(batch)
        out["songs"] = song_list
        return out
