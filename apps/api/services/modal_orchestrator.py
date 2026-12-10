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
import hashlib
import inspect
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterable
from fractions import Fraction
from pathlib import Path, PurePosixPath
from typing import Any

import modal
from pydantic import BaseModel, Field

from apps.api.config import get_default_app_data_dir
from apps.api.db.connection import StudioDatabase, utc_now_iso
from apps.api.services.recovery import ReconciliationReport, reconcile_batch_state
from apps.api.services.vault import CredentialVault
from apps.api.services.ws_hub import StudioWebSocketHub
from core.audio_master import (
    AudioProfile,
    remux_dual_deliverables,
    run_audio_mastering_pipeline,
    verify_av_sync,
)
from core.audio_master.analyzer import measure_ebur128
from core.color_and_vfi.cinema_finish import (
    DEFAULT_CINEMA_FINISH_PRESET,
    STUDIO_PRESETS,
)
from core.color_and_vfi.smart_cinema import resolve_smart_cinema_config
from core.vsr_cloud.adaptive_router import (
    DEFAULT_VSR_ROUTING_MODE,
    normalize_vsr_routing_mode,
)
from core.vsr_cloud.budget_guard import (
    DEFAULT_CLOUD_PROVIDER,
    BudgetDecision,
    BudgetPolicy,
    IntelligenceLevelPolicy,
    SongEstimateInput,
    TemporalPolicy,
    VsrRoutingPolicy,
    compare_cloud_providers,
    evaluate_budget_guard,
    normalize_cloud_provider,
)
from core.vsr_cloud.kill_switch import (
    CmdRunner,
    KillSwitchReport,
    _default_cmd_runner,
    _parse_modal_containers,
    redact_modal_cli_output,
    redact_secrets,
    universal_kill_switch,
)
from core.vsr_cloud.modal_app import (
    APP_NAME,
    WORK_VOL_NAME,
    atomic_write_bytes,
    count_video_packets,
    plan_stage1_chunks,
)
from core.vsr_cloud.providers.nebius_backend import NebiusBackend
from core.vsr_cloud.rate_card import RateCard, load_rate_card
from core.vsr_cloud.trt_vae_decoder import (
    DEFAULT_VAE_DECODER_BACKEND,
    normalize_vae_decoder_backend,
)
from core.vsr_cloud.vae_accelerator import (
    DEFAULT_VAE_ACCEL_MODE,
    normalize_vae_accel_mode,
)

_SILICON_TELEMETRY_KEYS: tuple[str, ...] = (
    "vae_accel_mode",
    "vae_accel_requested",
    "vae_decoder_backend",
    "vae_decoder_backend_requested",
    "trt_version",
    "trt_psnr_db",
    "trt_fallback_reason",
    "mega_cache_hit",
    "mega_cache_key",
    "mega_cache_saved",
    "nvcodec_zero_copy_active",
    "nvcodec_encoder_backend",
    "nvcodec_fallback_reason",
    "vae_encode_s",
    "dit_s",
    "vae_decode_s",
    "nvenc_s",
    "lane1_prefetch_s",
    "lane2_gpu_s",
    "lane3_nvenc_s",
    "lane3_commit_s",
    "peak_vram_gb",
    "peak_host_ram_gib",
    "vsr_routing_mode",
    "effective_scale_mode",
    "work_resolution",
    "output_resolution",
    "upscale_2x_backend",
    "intelligence_level",
    "depth_backend",
    "enable_rife",
    "rife_backend",
    "rife_fallback_reason",
    "vfi_decisions_relpath",
    "vfi_summary",
    "cloud_provider",
)


def _extract_silicon_telemetry(result: dict[str, Any] | None) -> dict[str, Any]:
    """Extract ADR-10 silicon acceleration & 3-lane telemetry fields present in a worker result."""
    if not isinstance(result, dict):
        return {}
    return {k: result[k] for k in _SILICON_TELEMETRY_KEYS if k in result and result[k] is not None}


class GpuSlotSnapshot(BaseModel):
    """Telemetry snapshot for one of the 10 Modal Starter slots (9 Stage 2 + 1 Hot Seal)."""

    slot_index: int
    role: str
    gpu: str
    status: str  # idle | uploading | running | sealing | frozen
    batch_id: str | None = None
    song_id: str | None = None
    segment_index: int | None = None
    modal_call_id: str | None = None
    phase: str | None = None
    elapsed_sec: float = 0.0


CANARY_LOCAL_TRIM_THRESHOLD_BYTES: int = 25 * 1024 * 1024  # 25 MiB
CANARY_UPLOAD_TIMEOUT_S: float = 120.0
FULL_UPLOAD_TIMEOUT_S: float = 600.0
CANARY_ESTIMATED_GPU_SEC: float = 78.0  # Cold-start + SeedVR2 3B load + 129f VAE/DiT/NVENC (~$0.09-$0.11)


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
        call_health_cb: Callable[[str], str | None] | None = None,
        log_stream_cb: Callable[[str], AsyncIterator[str]] | None = None,
        verify_mp4_cb: Callable[[Path], int] | None = None,
        volume_listdir_cb: Callable[[str], list[tuple[str, int]]] | None = None,
        watch_poll_interval_s: float = 3.0,
        startup_fail_grace_s: float = 20.0,
        auto_watch: bool = True,
        canary_trim_threshold_bytes: int = CANARY_LOCAL_TRIM_THRESHOLD_BYTES,
        canary_upload_timeout_s: float = CANARY_UPLOAD_TIMEOUT_S,
        full_upload_timeout_s: float = FULL_UPLOAD_TIMEOUT_S,
        nebius_backend: Any | None = None,
    ) -> None:
        self.db = db
        self.vault = vault
        self.ws_hub = ws_hub
        self.app_name = app_name
        self._nebius_backend_override = nebius_backend
        self.output_dir = Path(output_dir) if output_dir else (get_default_app_data_dir() / "outputs")
        self._cmd_runner = cmd_runner
        self._cancel_call_cb = cancel_call_cb
        self._spawn_segment_cb = spawn_segment_cb
        self._spawn_canary_cb = spawn_canary_cb
        self._upload_file_cb = upload_file_cb
        self._prepare_stage1_cb = prepare_stage1_cb
        self._download_stream_cb = download_stream_cb
        self._call_result_cb = call_result_cb
        self._call_health_cb = call_health_cb
        self._log_stream_cb = log_stream_cb
        self._verify_mp4_cb = verify_mp4_cb
        self._volume_listdir_cb = volume_listdir_cb
        self._volume_upload_lock = threading.Lock()
        self._watch_poll_interval_s = max(0.01, float(watch_poll_interval_s))
        self._startup_fail_grace_s = max(0.0, float(startup_fail_grace_s))
        self._auto_watch = auto_watch
        self._canary_trim_threshold_bytes = max(1024, int(canary_trim_threshold_bytes))
        self._canary_upload_timeout_s = max(0.05, float(canary_upload_timeout_s))
        self._full_upload_timeout_s = max(0.05, float(full_upload_timeout_s))
        self._batch_watchers: dict[str, asyncio.Task[None]] = {}
        self._batch_dispatch_tasks: dict[str, asyncio.Task[Any]] = {}
        self._batch_phases: dict[str, str] = {}
        self._batch_started_mono: dict[str, float] = {}
        self._batch_errors: dict[str, str] = {}
        self._call_last_error: dict[str, str] = {}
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
        vsr_routing_mode: str = DEFAULT_VSR_ROUTING_MODE,
        intelligence_level: str = "off",
    ) -> tuple[list[SongEstimateInput], list[dict[str, Any]]]:
        routing_policy = VsrRoutingPolicy(normalize_vsr_routing_mode(vsr_routing_mode))
        intel_policy = IntelligenceLevelPolicy(intelligence_level)
        if preset_mode == "canary_129f":
            canary_assets: list[dict[str, Any]] = []
            if asset_ids:
                with self.db.read_conn() as conn:
                    row = conn.execute(
                        """
                        SELECT id, file_path, filename, duration_s, width, height,
                               fps_num, fps_den, sar, dar, total_frames, segment_count_600f,
                               source_type, staged_local_path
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
                        total_frames=129,
                        temporal_policy=TemporalPolicy.STANDARD_2997,
                        enable_rife_vfi=enable_rife_vfi,
                        estimated_temp_gib=0.25,
                        vsr_routing_mode=routing_policy,
                        intelligence_level=intel_policy,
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
                       sar, dar, total_frames, segment_count_600f, source_type, staged_local_path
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
                    total_frames=asset["total_frames"] or None,
                    temporal_policy=temporal_policy,
                    enable_rife_vfi=enable_rife_vfi,
                    estimated_temp_gib=round(est_gib, 3),
                    vsr_routing_mode=routing_policy,
                    intelligence_level=intel_policy,
                )
            )
        return inputs, ordered_assets

    def _resolve_finish_preset(
        self,
        cinema_finish_preset: str,
        cinema_finish_overrides: dict[str, Any] | None = None,
        *,
        intelligence_level: str | None = None,
    ) -> tuple[str, str, dict[str, Any], str]:
        """Resolve factory or user-saved custom Cinema Finish preset for Modal dispatch.

        Returns ``(selected_name, modal_base_preset, merged_overrides, resolved_intelligence_level)``.
        """
        extra_ov = dict(cinema_finish_overrides or {})
        if intelligence_level is not None:
            extra_ov["intelligence_level"] = intelligence_level

        custom = self.db.get_custom_finish_preset(cinema_finish_preset)
        if custom is not None:
            merged: dict[str, Any] = {
                **dict(custom.get("overrides") or {}),
                **extra_ov,
            }
            cfg = resolve_smart_cinema_config(str(custom["base_preset"]), merged or None)
            return str(custom["name"]), cfg.preset_name, merged, cfg.intelligence_level

        cfg = resolve_smart_cinema_config(cinema_finish_preset, extra_ov or None)
        return cfg.preset_name, cfg.preset_name, extra_ov, cfg.intelligence_level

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
        cinema_finish_preset: str = DEFAULT_CINEMA_FINISH_PRESET,
        cinema_finish_overrides: dict[str, Any] | None = None,
        intelligence_level: str | None = None,
        audio_profile: AudioProfile = "purista",
        deliverables: list[str] | None = None,
        vsr_routing_mode: str = DEFAULT_VSR_ROUTING_MODE,
        vae_accel_mode: str = DEFAULT_VAE_ACCEL_MODE,
        cloud_provider: str = DEFAULT_CLOUD_PROVIDER,
        vae_decoder_backend: str = DEFAULT_VAE_DECODER_BACKEND,
    ) -> dict[str, Any]:
        enable_rife_vfi = enable_rife_vfi and temporal_policy != TemporalPolicy.HERO_5994
        norm_routing = normalize_vsr_routing_mode(vsr_routing_mode)
        norm_vae_accel = normalize_vae_accel_mode(vae_accel_mode)
        norm_provider = normalize_cloud_provider(cloud_provider)
        norm_decoder_backend = normalize_vae_decoder_backend(vae_decoder_backend)
        selected_name, modal_base_preset, merged_overrides, resolved_intel = self._resolve_finish_preset(
            cinema_finish_preset,
            cinema_finish_overrides,
            intelligence_level=intelligence_level,
        )
        preset = self._get_preset(preset_id)
        preset_mode = str(preset["config"].get("mode", "production"))
        inputs, _ = self._build_estimate_inputs(
            asset_ids,
            temporal_policy=temporal_policy,
            enable_rife_vfi=enable_rife_vfi,
            preset_mode=preset_mode,
            vsr_routing_mode=norm_routing,
            intelligence_level=resolved_intel,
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
        rate_card = self.get_rate_card()
        decision: BudgetDecision = evaluate_budget_guard(
            inputs,
            policy,
            rate_card=rate_card,
            cloud_provider=norm_provider,
        )
        est_dict = decision.estimate.model_dump()
        allowed = decision.allowed
        http_status = decision.http_status
        reasons = list(decision.reasons)

        routing_factor = (
            0.73 if norm_routing == "adaptive_2x_2_5x" else (0.65 if norm_routing == "fixed_2_0x" else 1.0)
        )

        # Realistic Blackwell fixed overhead for 129f Canary (~78s RTX-PRO-6000 -> ~$0.09-$0.11,
        # fixing the naive 4.304s linear scaling that produced ~$0.0033).
        canary_modal_override_usd: float | None = None
        if preset_mode == "canary_129f":
            worker_rate = rate_card.worker_usd_per_sec()
            gpu_rate = rate_card.gpu_rate("RTX-PRO-6000")
            cpu_ram_rate = max(0.0, worker_rate - gpu_rate)
            # Fixed cold-start (~30s) + scalable inference (~48s * routing_factor)
            canary_gpu_sec = 30.0 + (CANARY_ESTIMATED_GPU_SEC - 30.0) * routing_factor
            stage1_usd = 0.0012
            stage2_gpu_usd = round(canary_gpu_sec * gpu_rate, 6)
            stage2_cpu_ram_usd = round(canary_gpu_sec * cpu_ram_rate, 6)
            canary_vfi_usd = (
                round((4.304 / 60.0) * rate_card.vfi_rife_addon_usd_per_video_min, 6)
                if enable_rife_vfi
                else 0.0
            )
            seal_usd = round(4.0 * worker_rate, 6)
            canary_est_usd = round(
                stage1_usd + stage2_gpu_usd + stage2_cpu_ram_usd + canary_vfi_usd + seal_usd, 6
            )
            canary_modal_override_usd = canary_est_usd
            if norm_provider == "modal":
                canary_buf_usd = round(canary_est_usd * policy.safety_margin, 6)
                est_dict.update(
                    {
                        "stage1_usd": stage1_usd,
                        "stage2_gpu_usd": stage2_gpu_usd,
                        "stage2_cpu_ram_usd": stage2_cpu_ram_usd,
                        "gpu_seconds_billable": canary_gpu_sec,
                        "eta_wall_s": canary_gpu_sec,
                        "vfi_usd": canary_vfi_usd,
                        "seal_usd": seal_usd,
                        "estimated_usd": canary_est_usd,
                        "buffered_usd": canary_buf_usd,
                        "intelligence_level": resolved_intel,
                        "enable_rife_vfi": bool(enable_rife_vfi),
                    }
                )
                reasons = []
                if canary_buf_usd > policy.max_usd_cap and not policy.budget_override_ack:
                    reasons.append(
                        f"Bloqueo FinOps: costo con margen 1.15x (${canary_buf_usd:.4f}) "
                        f"supera max_usd_cap (${policy.max_usd_cap:.2f})."
                    )
                if (spent_today + canary_buf_usd) > policy.max_daily_usd and not policy.budget_override_ack:
                    reasons.append(
                        f"Bloqueo diario: gasto acumulado + lote (${spent_today + canary_buf_usd:.4f}) "
                        f"supera max_daily_usd (${policy.max_daily_usd:.2f})."
                    )
                if est_dict["projected_volume_gib"] > policy.max_volume_gib:
                    reasons.append(
                        f"Bloqueo Volumen v2: uso proyectado ({est_dict['projected_volume_gib']:.1f} GiB) "
                        f"supera el techo ({policy.max_volume_gib:.0f} GiB)."
                    )
                allowed = len(reasons) == 0
                http_status = 200 if allowed else 409

        cloud_comparison = compare_cloud_providers(
            inputs,
            selected_provider=norm_provider,
            is_canary=(preset_mode == "canary_129f"),
            rate_card=rate_card,
            safety_margin=policy.safety_margin,
            modal_override_usd=canary_modal_override_usd,
        )

        # Conservative ETA estimate in seconds across up to 9 RTX-PRO-6000 slots
        if preset_mode == "canary_129f":
            eta_s = round(
                (30.0 + (CANARY_ESTIMATED_GPU_SEC - 30.0) * routing_factor)
                + (6.0 if enable_rife_vfi else 0.0)
                + 12.0,
                1,
            )
        else:
            estimate = decision.estimate
            active_gpus = min(estimate.total_segments, estimate.max_parallel_gpus)
            rife_sec = estimate.total_video_minutes * 6.0 / active_gpus if enable_rife_vfi else 0.0
            eta_s = round(estimate.eta_wall_s + rife_sec + 18.0, 1)

        return {
            "allowed": allowed,
            "http_status": http_status,
            "reasons": reasons,
            "estimate": est_dict,
            "spent_today_usd": round(spent_today, 6),
            "max_usd_cap": max_usd_cap,
            "max_daily_usd": daily_cap,
            "eta_seconds": eta_s,
            "preset_mode": preset_mode,
            "cinema_finish_preset": selected_name,
            "cinema_finish_base_preset": modal_base_preset,
            "cinema_finish_overrides": merged_overrides,
            "intelligence_level": resolved_intel,
            "enable_rife_vfi": bool(enable_rife_vfi),
            "audio_profile": audio_profile,
            "deliverables": list(deliverables or ["mkv_flac", "mp4_aac"]),
            "vsr_routing_mode": norm_routing,
            "vae_accel_mode": norm_vae_accel,
            "cloud_provider": norm_provider,
            "vae_decoder_backend": norm_decoder_backend,
            "cloud_comparison": cloud_comparison.model_dump(),
            "routing_savings_pct": round((1.0 - routing_factor) * 100.0, 1),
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
        canary_start_sec: float = 0.0,
        cinema_finish_preset: str = DEFAULT_CINEMA_FINISH_PRESET,
        cinema_finish_overrides: dict[str, Any] | None = None,
        intelligence_level: str | None = None,
        audio_profile: AudioProfile = "purista",
        deliverables: list[str] | None = None,
        vsr_routing_mode: str = DEFAULT_VSR_ROUTING_MODE,
        vae_accel_mode: str = DEFAULT_VAE_ACCEL_MODE,
        cloud_provider: str = DEFAULT_CLOUD_PROVIDER,
        vae_decoder_backend: str = DEFAULT_VAE_DECODER_BACKEND,
    ) -> tuple[int, dict[str, Any]]:
        """Validate Kill-Switch & FinOps budget guard (409 on block) and persist batch atomically."""
        if canary_start_sec < 0.0:
            raise ValueError("canary_start_sec debe ser mayor o igual a 0.0.")
        enable_rife_vfi = enable_rife_vfi and temporal_policy != TemporalPolicy.HERO_5994
        norm_routing = normalize_vsr_routing_mode(vsr_routing_mode)
        norm_vae_accel = normalize_vae_accel_mode(vae_accel_mode)
        norm_provider = normalize_cloud_provider(cloud_provider)
        norm_decoder_backend = normalize_vae_decoder_backend(vae_decoder_backend)
        selected_finish_name, modal_base_preset, clean_overrides, resolved_intel = (
            self._resolve_finish_preset(
                cinema_finish_preset,
                cinema_finish_overrides,
                intelligence_level=intelligence_level,
            )
        )
        frozen_response = {
            "detail": "Cola local congelada por Kill-Switch activo.",
            "code": "KILL_SWITCH_FROZEN",
        }
        if self.db.is_kill_switch_frozen():
            return 409, frozen_response

        if dispatch_cloud and norm_provider != "modal":
            return 409, {
                "detail": "Nebius esta disponible para estimar costos. Falta conectar el despacho Nebius/R2.",
                "code": "NEBIUS_DISPATCH_UNAVAILABLE",
            }

        est_payload = self.estimate_batch(
            asset_ids,
            preset_id=preset_id,
            temporal_policy=temporal_policy,
            enable_rife_vfi=enable_rife_vfi,
            max_usd_cap=max_usd_cap,
            max_daily_usd=max_daily_usd,
            current_volume_gib=current_volume_gib,
            budget_override_ack=budget_override_ack,
            cinema_finish_preset=modal_base_preset,
            cinema_finish_overrides=clean_overrides or None,
            intelligence_level=resolved_intel,
            vsr_routing_mode=norm_routing,
            vae_accel_mode=norm_vae_accel,
            cloud_provider=norm_provider,
            vae_decoder_backend=norm_decoder_backend,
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
        if preset_mode == "canary_129f" and assets and canary_start_sec > 0.0:
            asset_dur = float(assets[0].get("duration_s") or 0.0)
            if asset_dur > 0.0 and canary_start_sec >= asset_dur:
                raise ValueError(
                    f"El inicio del canario ({canary_start_sec:.2f}s) excede la duracion del video ({asset_dur:.2f}s)."
                )

        batch_id = f"bat_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        est = est_payload["estimate"]
        created_segments: list[tuple[str, int, int, int]] = []

        with self.db.write_tx() as conn:
            if self.db.is_deployment_active(conn):
                return 409, {"detail": "Hay un redespliegue Modal en curso.", "code": "DEPLOYMENT_ACTIVE"}
            if self.db.is_kill_switch_frozen(conn):
                return 409, frozen_response
            conn.execute(
                """
                INSERT INTO batches (
                    id, name, preset_id, status, max_usd_cap, max_daily_usd,
                    estimated_usd, buffered_usd, actual_usd, budget_override_ack,
                    kill_switch_frozen, cinema_finish_preset, cinema_finish_base_preset, cinema_finish_overrides_json,
                    audio_profile, deliverables_json, vsr_routing_mode, vae_accel_mode,
                    cloud_provider, vae_decoder_backend,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0.0, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    selected_finish_name,
                    modal_base_preset,
                    json.dumps(clean_overrides, ensure_ascii=False),
                    audio_profile,
                    json.dumps(list(deliverables or ["mkv_flac", "mp4_aac"]), ensure_ascii=False),
                    norm_routing,
                    norm_vae_accel,
                    norm_provider,
                    norm_decoder_backend,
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
                        ) VALUES (?, ?, ?, 4.304, 1800, 1200, 30000, 1001, '1:1', '3:2',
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
                        total_segments, completed_segments, estimated_usd, canary_start_sec,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, '29.97p', ?, 1, 0, ?, ?, ?, ?)
                    """,
                    (
                        song_id,
                        batch_id,
                        canary_asset_id,
                        "queued",
                        1 if enable_rife_vfi else 0,
                        est["estimated_usd"],
                        float(canary_start_sec),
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
                created_segments.append((seg_id, 0, 1800, 1200))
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
            self._batch_phases[batch_id] = "SUBIENDO_VOLUME"
            self._batch_started_mono[batch_id] = time.monotonic()
            await self.ws_hub.emit_log(
                "STAGE-1",
                f"[SUBIENDO_VOLUME] Preparando y subiendo origen del lote '{batch_id}' a Modal Volume v2.",
            )
            await self.ws_hub.emit(
                "gpu.slots",
                {
                    "slots": [s.model_dump() for s in self.get_gpu_slots()],
                    "live_containers": self.active_gpu_count(),
                },
                tag="STAGE-1",
            )
            upload_timeout_s = (
                self._canary_upload_timeout_s
                if preset_mode == "canary_129f"
                else self._full_upload_timeout_s
            )
            dispatch_task = asyncio.create_task(
                self._dispatch_segments(
                    batch_id=batch_id,
                    preset_mode=preset_mode,
                    segments=created_segments,
                    assets=assets,
                    canary_start_sec=canary_start_sec,
                    cinema_finish_preset=modal_base_preset,
                    cinema_finish_overrides=clean_overrides or None,
                    vsr_routing_mode=norm_routing,
                    vae_accel_mode=norm_vae_accel,
                    vae_decoder_backend=norm_decoder_backend,
                    enable_rife=enable_rife_vfi,
                ),
                name=f"dispatch-{batch_id}",
            )
            self._batch_dispatch_tasks[batch_id] = dispatch_task
            try:
                spawned_ids = await asyncio.wait_for(dispatch_task, timeout=upload_timeout_s)
            except TimeoutError:
                dispatch_task.cancel()
                safe_err = (
                    f"[STAGE-1] [ERROR] Timeout ({upload_timeout_s:.0f}s) subiendo o despachando "
                    f"lote '{batch_id}' a Modal Volume v2."
                )
                await self._fail_batch(batch_id, safe_err)
                await self.ws_hub.emit_log("STAGE-1", safe_err, level="ERROR")
                await self.ws_hub.emit("batch.progress", self.get_batch_detail(batch_id), tag="STAGE-1")
                await self.ws_hub.emit(
                    "gpu.slots",
                    {
                        "slots": [s.model_dump() for s in self.get_gpu_slots()],
                        "live_containers": self.active_gpu_count(),
                    },
                    tag="STAGE-1",
                )
                return 504, {
                    "detail": safe_err,
                    "batch_id": batch_id,
                }
            except asyncio.CancelledError:
                await self.ws_hub.emit_log(
                    "STAGE-1",
                    f"[CANCELED] Subida/despacho del lote '{batch_id}' cancelado por el operador.",
                )
                return 409, {
                    "detail": f"Lote '{batch_id}' cancelado durante subida.",
                    "batch_id": batch_id,
                }
            except Exception as exc:
                safe_err = redact_secrets(
                    f"[STAGE-1] [ERROR] El despacho Modal no pudo completarse: {exc}"
                )
                await self._fail_batch(batch_id, safe_err)
                await self.ws_hub.emit_log("STAGE-1", safe_err, level="ERROR")
                await self.ws_hub.emit("batch.progress", self.get_batch_detail(batch_id), tag="GPU")
                await self.ws_hub.emit(
                    "gpu.slots",
                    {
                        "slots": [s.model_dump() for s in self.get_gpu_slots()],
                        "live_containers": self.active_gpu_count(),
                    },
                    tag="GPU",
                )
                return 502, {
                    "detail": safe_err,
                    "batch_id": batch_id,
                }
            finally:
                if self._batch_dispatch_tasks.get(batch_id) is dispatch_task:
                    self._batch_dispatch_tasks.pop(batch_id, None)

            if len(spawned_ids) != len(created_segments):
                return 409, frozen_response

            self._batch_phases[batch_id] = "DESPACHADO_MODAL"
            await self.ws_hub.emit_log(
                "GPU",
                f"[DESPACHADO_MODAL] Lote '{batch_id}' enviado ({len(spawned_ids)} calls Modal).",
            )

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
            {
                "slots": [s.model_dump() for s in self.get_gpu_slots()],
                "live_containers": self.active_gpu_count(),
            },
            tag="GPU",
        )
        if dispatch_cloud and self._auto_watch:
            self.start_batch_watcher(batch_id)
        return 201, batch_view

    @staticmethod
    def _resolve_asset_local_path(asset: dict[str, Any]) -> Path:
        """Prefer ``staged_local_path`` for ``GDRIVE_RCLONE`` assets already on SSD."""
        if asset.get("source_type") == "GDRIVE_RCLONE" and asset.get("staged_local_path"):
            return Path(str(asset["staged_local_path"]))
        return Path(str(asset["file_path"]))

    @staticmethod
    def _compute_fast_file_fingerprint(local_path: Path) -> str:
        """Compute fast deterministic fingerprint (name + size + head 64KB + tail 64KB)."""
        stat = local_path.stat()
        h = hashlib.sha256()
        h.update(local_path.name.encode("utf-8", errors="ignore"))
        h.update(b":")
        h.update(str(stat.st_size).encode("ascii"))
        chunk_bytes = 65536
        with local_path.open("rb") as fh:
            h.update(fh.read(chunk_bytes))
            if stat.st_size > chunk_bytes:
                fh.seek(max(0, stat.st_size - chunk_bytes))
                h.update(fh.read(chunk_bytes))
        return h.hexdigest()[:16]

    @staticmethod
    async def _trim_local_canary_clip(
        src_path: Path,
        *,
        start_sec: float,
        duration_s: float = 8.5,
        fps: Fraction = Fraction(30000, 1001),
    ) -> Path:
        """Create a lightweight local canary clip (~8.5s / ~255f) to avoid uploading multi-GB sources."""
        tmp_dir = Path(tempfile.mkdtemp(prefix="crs_canary_trim_"))
        out_path = tmp_dir / "clip.mp4"
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
        ]
        if start_sec > 0.0:
            cmd.extend(["-ss", f"{start_sec:.6f}"])
        cmd.extend(
            [
                "-i",
                str(src_path),
                "-t",
                f"{float(duration_s):.3f}",
                "-map",
                "0:v:0",
                "-an",
                "-vf",
                f"fps={fps.numerator}/{fps.denominator}",
                "-c:v",
                "libx264",
                "-crf",
                "10",
                "-preset",
                "ultrafast",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
        )
        succeeded = False
        try:
            # Use a file for stderr so waiting after kill cannot block on a full pipe.
            with tempfile.TemporaryFile() as errors:
                launch = asyncio.create_task(asyncio.create_subprocess_exec(
                    *cmd, stdout=asyncio.subprocess.DEVNULL, stderr=errors,
                ))
                proc = None
                try:
                    proc = await asyncio.shield(launch)
                    await asyncio.wait_for(proc.wait(), timeout=45)
                except (asyncio.CancelledError, TimeoutError):
                    if proc is None:
                        proc = await launch
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    await proc.wait()
                    raise
                errors.seek(0)
                stderr = errors.read()

            if proc.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
                raise RuntimeError(
                    f"Recorte local de canario fallo para {src_path.name}: "
                    f"{stderr.decode(errors='replace').strip()}"
                )
            succeeded = True
            return out_path
        finally:
            if not succeeded:
                shutil.rmtree(tmp_dir)

    def _log_stage1_sync(self, message: str, *, level: str = "INFO") -> None:
        """Persist a Stage 1 log line directly to SQLite ``app_events`` from worker threads."""
        self.db.append_event(
            "log.line",
            {"tag": "STAGE-1", "level": level, "message": redact_secrets(message)},
            tag="STAGE-1",
        )

    def _volume_path_exists(
        self,
        remote_relpath: str,
        *,
        client: modal.Client | None = None,
    ) -> bool:
        """Check whether ``remote_relpath`` exists as a non-empty file in Modal Volume v2."""
        norm_rel = str(remote_relpath or "").strip().strip("/")
        if not norm_rel:
            return False
        parent = PurePosixPath(norm_rel).parent.as_posix()
        target_name = PurePosixPath(norm_rel).name
        if parent in (".", ""):
            parent = "/"

        try:
            if self._volume_listdir_cb is not None:
                return any(
                    size > 0 and path.strip("/") in {norm_rel, target_name}
                    for path, size in self._volume_listdir_cb(parent)
                )
            if client is not None or self._upload_file_cb is None:
                vol = modal.Volume.from_name(WORK_VOL_NAME, client=client, version=2)
                return any(
                    item.type == modal.volume.FileEntryType.FILE
                    and item.size > 0
                    and item.path.strip("/") in {norm_rel, target_name}
                    for item in vol.listdir(norm_rel)
                )
        except Exception:
            return False
        return False

    def _persist_song_input_relpath(
        self,
        batch_id: str,
        input_relpath: str,
        *,
        asset_id: str | None = None,
    ) -> None:
        """Persist uploaded Volume v2 ``input_relpath`` on ``songs`` under ``BEGIN IMMEDIATE``."""
        clean = str(input_relpath or "").strip()
        if not clean:
            return
        now = utc_now_iso()
        with self.db.write_tx() as conn:
            if asset_id:
                conn.execute(
                    "UPDATE songs SET input_relpath = ?, updated_at = ? WHERE batch_id = ? AND asset_id = ?",
                    (clean, now, batch_id, asset_id),
                )
            else:
                conn.execute(
                    "UPDATE songs SET input_relpath = ?, updated_at = ? WHERE batch_id = ?",
                    (clean, now, batch_id),
                )

    def _check_canary_input_reusable(self, saved_input_relpath: str | None) -> bool:
        """Verify whether a persisted canary ``input_relpath`` still exists on Modal Volume v2."""
        clean = str(saved_input_relpath or "").strip()
        if not clean:
            return False
        if self._volume_listdir_cb is not None:
            return self._volume_path_exists(clean)
        if self._spawn_canary_cb is None:
            try:
                with self.vault.modal_client() as client:
                    return self._volume_path_exists(clean, client=client)
            except Exception:
                return False
        return False

    def _volume_has_identical_file(
        self,
        remote_relpath: str,
        expected_size: int,
        *,
        client: modal.Client | None = None,
    ) -> bool:
        """Check via ``vol.listdir`` whether ``remote_relpath`` already exists with exact byte size."""
        norm_rel = remote_relpath.strip("/")
        parent = PurePosixPath(norm_rel).parent.as_posix()
        target_name = PurePosixPath(norm_rel).name
        if parent in (".", ""):
            parent = "/"

        try:
            if self._volume_listdir_cb is not None:
                return any(
                    size == expected_size and path.strip("/") in {norm_rel, target_name}
                    for path, size in self._volume_listdir_cb(parent)
                )
            if client is not None or self._upload_file_cb is None:
                vol = modal.Volume.from_name(WORK_VOL_NAME, client=client, version=2)
                return any(
                    item.type == modal.volume.FileEntryType.FILE
                    and item.size == expected_size
                    and item.path.strip("/") in {norm_rel, target_name}
                    for item in vol.listdir(norm_rel)
                )
        except Exception:
            return False
        return False

    def _upload_local_video_to_volume(
        self,
        local_path: Path,
        remote_relpath: str,
        *,
        client: modal.Client | None = None,
    ) -> str:
        """Upload a local video into Modal Volume v2 with dedup check and explicit size/timing logs."""
        if not local_path.is_file():
            raise FileNotFoundError(f"Video local no encontrado para subir a Modal: {local_path}")

        with self._volume_upload_lock:
            local_size = local_path.stat().st_size
            size_mb = local_size / (1024.0 * 1024.0)
            if self._volume_has_identical_file(remote_relpath, local_size, client=client):
                self._log_stage1_sync(
                    f"[STAGE-1] Origen ya cacheado en Modal Volume v2 (0 MB subidos) — "
                    f"Video ya presente en Volume v2, omitiendo subida ({remote_relpath})."
                )
                return remote_relpath

            self._log_stage1_sync(
                f"[STAGE-1] Subiendo {size_mb:.1f} MB a Modal Volume v2 ({remote_relpath})..."
            )
            t0 = time.monotonic()
            if self._upload_file_cb is not None:
                self._upload_file_cb(local_path, remote_relpath)
            else:
                vol = modal.Volume.from_name(WORK_VOL_NAME, client=client, version=2)
                with vol.batch_upload(force=True) as batch:
                    batch.put_file(str(local_path), remote_relpath)
            elapsed = time.monotonic() - t0
            self._log_stage1_sync(
                f"[STAGE-1] Subida completada en {elapsed:.1f}s ({size_mb:.1f} MB -> {remote_relpath})."
            )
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
        input_relpath = str(canary_kwargs.get("input_relpath") or "").strip()
        if not input_relpath and (
            self._spawn_canary_cb is None or "input_relpath" in canary_kwargs
        ):
            raise ValueError(
                "Bloqueo preventivo [STAGE-1]: input_relpath vacio para canary_129f; "
                "despacho rechazado localmente sin gastar GPU en Modal."
            )
        if self._spawn_canary_cb is not None:
            sig = inspect.signature(self._spawn_canary_cb)
            if len(sig.parameters) == 0:
                return self._spawn_canary_cb()
            has_var_kw = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
            if has_var_kw:
                return self._spawn_canary_cb(**canary_kwargs)
            filtered = {k: v for k, v in canary_kwargs.items() if k in sig.parameters}
            return self._spawn_canary_cb(**filtered)
        fn = modal.Function.from_name(self.app_name, "canary_129f", client=client)
        return str(fn.spawn(**canary_kwargs).object_id)

    async def _dispatch_segments(
        self,
        *,
        batch_id: str,
        preset_mode: str,
        segments: list[tuple[str, int, int, int]],
        assets: list[dict[str, Any]],
        canary_start_sec: float,
        cinema_finish_preset: str,
        cinema_finish_overrides: dict[str, Any] | None,
        vsr_routing_mode: str = DEFAULT_VSR_ROUTING_MODE,
        vae_accel_mode: str = DEFAULT_VAE_ACCEL_MODE,
        vae_decoder_backend: str = DEFAULT_VAE_DECODER_BACKEND,
        enable_rife: bool = False,
        saved_input_relpath: str | None = None,
    ) -> list[str]:
        cancelled = threading.Event()
        trimmed_clip = None
        reusable_input_relpath: str | None = None
        if preset_mode == "canary_129f" and assets:
            if saved_input_relpath and await asyncio.to_thread(
                self._check_canary_input_reusable, saved_input_relpath
            ):
                reusable_input_relpath = str(saved_input_relpath).strip()
                await self.ws_hub.emit_log(
                    "STAGE-1",
                    f"[STAGE-1] Video ya presente en Volume v2, omitiendo subida — "
                    f"reutilizando clip de canario ({reusable_input_relpath}).",
                )
            else:
                if saved_input_relpath:
                    await self.ws_hub.emit_log(
                        "STAGE-1",
                        f"[STAGE-1] Clip previo '{saved_input_relpath}' ausente en Volume v2; "
                        "re-ejecutando recorte y subida [STAGE-1].",
                    )
                source = self._resolve_asset_local_path(assets[0])
                if source.is_file() and source.stat().st_size > self._canary_trim_threshold_bytes:
                    await self.ws_hub.emit_log("STAGE-1", "[STAGE-1] Recortando clip local de canario.")
                    fps = Fraction(int(assets[0].get("fps_num") or 30000), int(assets[0].get("fps_den") or 1001))
                    trimmed_clip = await self._trim_local_canary_clip(source, start_sec=canary_start_sec, fps=fps)

        def _cleanup_trim() -> None:
            if trimmed_clip is not None:
                shutil.rmtree(trimmed_clip.parent, ignore_errors=True)

        detached = False
        try:
            attempt = 0
            while True:
                worker = asyncio.create_task(
                    asyncio.to_thread(
                        self._spawn_segments_durable,
                        batch_id=batch_id,
                        preset_mode=preset_mode,
                        segments=segments,
                        assets=assets,
                        canary_start_sec=canary_start_sec,
                        cinema_finish_preset=cinema_finish_preset,
                        cinema_finish_overrides=cinema_finish_overrides,
                        vsr_routing_mode=vsr_routing_mode,
                        vae_accel_mode=vae_accel_mode,
                        vae_decoder_backend=vae_decoder_backend,
                        enable_rife=enable_rife,
                        trimmed_clip=trimmed_clip,
                        reusable_input_relpath=reusable_input_relpath,
                        cancelled=cancelled,
                    )
                )
                try:
                    return await asyncio.shield(worker)
                except asyncio.CancelledError:
                    cancelled.set()
                    detached = True

                    def _on_detached_done(task: asyncio.Task[list[str]]) -> None:
                        if not task.cancelled():
                            with contextlib.suppress(Exception):
                                task.exception()
                        _cleanup_trim()

                    worker.add_done_callback(_on_detached_done)
                    raise
                except Exception as exc:
                    if attempt == 0 and self._is_app_not_found_error(exc):
                        attempt += 1
                        await self.ws_hub.emit_log(
                            "SYSTEM",
                            f"App Modal '{self.app_name}' no encontrada. "
                            "Ejecutando redespliegue automatico con credenciales de boveda...",
                        )
                        await self.redeploy_modal_app(
                            reason="actualizacion/redespliegue automatico tras App not found",
                            exclude_batch_id=batch_id,
                        )
                        continue
                    raise
        finally:
            if not detached:
                _cleanup_trim()

    def _spawn_segments_durable(
        self,
        *,
        batch_id: str,
        preset_mode: str,
        segments: list[tuple[str, int, int, int]],
        assets: list[dict[str, Any]] | None = None,
        canary_start_sec: float = 0.0,
        cinema_finish_preset: str = DEFAULT_CINEMA_FINISH_PRESET,
        cinema_finish_overrides: dict[str, Any] | None = None,
        vsr_routing_mode: str = DEFAULT_VSR_ROUTING_MODE,
        vae_accel_mode: str = DEFAULT_VAE_ACCEL_MODE,
        vae_decoder_backend: str = DEFAULT_VAE_DECODER_BACKEND,
        enable_rife: bool = False,
        trimmed_clip: Path | None = None,
        reusable_input_relpath: str | None = None,
        cancelled: threading.Event | None = None,
    ) -> list[str]:
        """Upload source videos to Volume v2, spawn durable Modal calls, and save ``modal_call_id``."""
        spawned: list[str] = []
        now = utc_now_iso()
        canary = preset_mode == "canary_129f"
        injected = self._spawn_canary_cb if canary else self._spawn_segment_cb
        need_client = injected is None
        client_context = self.vault.modal_client() if need_client else contextlib.nullcontext()

        def dispatch_allowed() -> bool:
            if cancelled is not None and cancelled.is_set():
                return False
            with self.db.read_conn() as conn:
                row = conn.execute("SELECT status FROM batches WHERE id = ?", (batch_id,)).fetchone()
                return (
                    row is not None and row["status"] in ("queued", "running")
                    and not self.db.is_deployment_active(conn)
                )

        if not dispatch_allowed():
            return spawned

        with client_context as client:
            canary_kwargs: dict[str, Any] = {}
            if canary and assets:
                src = assets[0]
                src_path = self._resolve_asset_local_path(src)
                stem = src_path.stem or "canary_129f"
                safe_stem = "".join(c if (c.isalnum() or c in "-_") else "_" for c in stem)
                effective_start_sec = float(canary_start_sec)
                remote_input = f"canary/{safe_stem}/input/{src['id']}/{src_path.name}"
                start_us = f"{canary_start_sec:.6f}".replace(".", "_")
                if reusable_input_relpath:
                    if reusable_input_relpath != remote_input:
                        effective_start_sec = 0.0
                    remote_input = reusable_input_relpath
                elif src_path.is_file():
                    if trimmed_clip is not None:
                        fingerprint = self._compute_fast_file_fingerprint(src_path)
                        remote_input = (
                            f"canary/{safe_stem}/input/{src['id']}/"
                            f"{safe_stem}_trim_{start_us}_{fingerprint}.mp4"
                        )
                        self._upload_local_video_to_volume(trimmed_clip, remote_input, client=client)
                        effective_start_sec = 0.0
                    else:
                        self._upload_local_video_to_volume(src_path, remote_input, client=client)
                elif injected is None:
                    raise FileNotFoundError("No se encontro el video local del canario.")
                if injected is None or self._volume_listdir_cb is not None:
                    if not self._volume_path_exists(remote_input, client=client):
                        raise FileNotFoundError(f"Clip de canario ausente o vacio en Volume v2: {remote_input}")
                if reusable_input_relpath or src_path.is_file():
                    self._persist_song_input_relpath(batch_id, remote_input, asset_id=str(src["id"]))
                if not dispatch_allowed():
                    return spawned
                raw_sar = str(src.get("sar") or "").strip()
                clean_sar = "" if raw_sar in ("", "N/A", "0:1", "0/1") else raw_sar
                raw_dar = str(src.get("dar") or "").strip()
                clean_dar = "" if raw_dar in ("", "N/A", "0:1", "0/1") else raw_dar
                canary_kwargs = {
                    "input_relpath": remote_input,
                    "stem": safe_stem,
                    "target_h": 1200,
                    "target_w": 1800,
                    "fps_num": int(src.get("fps_num") or 30000),
                    "fps_den": int(src.get("fps_den") or 1001),
                    "sar": clean_sar,
                    "dar": clean_dar,
                    "start_sec": effective_start_sec,
                    "cinema_finish_preset": cinema_finish_preset,
                    "cinema_finish_overrides": cinema_finish_overrides,
                    "vae_accel_mode": vae_accel_mode,
                    "vae_decoder_backend": vae_decoder_backend,
                    "vsr_routing_mode": vsr_routing_mode,
                    "enable_rife": bool(enable_rife),
                }
            elif canary:
                canary_kwargs = {
                    "target_h": 1200,
                    "target_w": 1800,
                    "start_sec": float(canary_start_sec),
                    "cinema_finish_preset": cinema_finish_preset,
                    "cinema_finish_overrides": cinema_finish_overrides,
                    "vae_accel_mode": vae_accel_mode,
                    "vae_decoder_backend": vae_decoder_backend,
                    "vsr_routing_mode": vsr_routing_mode,
                    "enable_rife": bool(enable_rife),
                }
            elif (not canary) and assets:
                # Deduplicate full-song uploads by stable fingerprint in Modal Volume v2.
                for src in assets:
                    src_path = self._resolve_asset_local_path(src)
                    if not src_path.is_file():
                        if injected is None:
                            raise FileNotFoundError("No se encontro el video local del lote.")
                        continue
                    fp = self._compute_fast_file_fingerprint(src_path)
                    remote_input = f"inputs/cache/{fp}/{src_path.name}"
                    self._upload_local_video_to_volume(src_path, remote_input, client=client)
                    if not dispatch_allowed():
                        return spawned
                    total_frames = max(1, int(src.get("total_frames") or 600))
                    fps_num = int(src.get("fps_num") or 30000)
                    fps_den = int(src.get("fps_den") or 1001)
                    if self._prepare_stage1_cb is not None:
                        s1_sig = inspect.signature(self._prepare_stage1_cb)
                        s1_has_var_kw = any(
                            p.kind == p.VAR_KEYWORD for p in s1_sig.parameters.values()
                        )
                        s1_extra: dict[str, Any] = {}
                        if s1_has_var_kw or "vsr_routing_mode" in s1_sig.parameters:
                            s1_extra["vsr_routing_mode"] = vsr_routing_mode
                        self._prepare_stage1_cb(
                            batch_id, remote_input, total_frames, fps_num, fps_den, **s1_extra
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
                            vsr_routing_mode=vsr_routing_mode,
                        )

            for seg_id, seg_idx, width, height in segments:
                # Commit each ID before a subsequent spawn can fail or the queue can freeze.
                with self.db.write_tx() as conn:
                    if (
                        (cancelled is not None and cancelled.is_set())
                        or self.db.is_kill_switch_frozen(conn)
                        or self.db.is_deployment_active(conn)
                    ):
                        return spawned
                    eligible = conn.execute(
                        """
                        SELECT 1 FROM segments s JOIN batches b ON b.id = s.batch_id
                        WHERE s.id = ? AND s.batch_id = ? AND s.status = 'queued'
                          AND s.modal_call_id IS NULL AND b.status IN ('queued', 'running')
                        """,
                        (seg_id, batch_id),
                    ).fetchone()
                    if eligible is None:
                        return spawned
                    if canary:
                        call_id = self._invoke_canary_spawn(
                            client=client, canary_kwargs=canary_kwargs
                        )
                    elif self._spawn_segment_cb is not None:
                        sig = inspect.signature(self._spawn_segment_cb)
                        has_var_kw = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
                        extra_kw: dict[str, Any] = {}
                        if has_var_kw or "cinema_finish_preset" in sig.parameters:
                            extra_kw["cinema_finish_preset"] = cinema_finish_preset
                        if has_var_kw or "cinema_finish_overrides" in sig.parameters:
                            extra_kw["cinema_finish_overrides"] = cinema_finish_overrides
                        if has_var_kw or "vae_accel_mode" in sig.parameters:
                            extra_kw["vae_accel_mode"] = vae_accel_mode
                        if has_var_kw or "vae_decoder_backend" in sig.parameters:
                            extra_kw["vae_decoder_backend"] = vae_decoder_backend
                        if has_var_kw or "vsr_routing_mode" in sig.parameters:
                            extra_kw["vsr_routing_mode"] = vsr_routing_mode
                        if has_var_kw or "enable_rife" in sig.parameters:
                            extra_kw["enable_rife"] = bool(enable_rife)
                        call_id = self._spawn_segment_cb(batch_id, seg_idx, width, height, **extra_kw)
                    else:
                        worker_cls = modal.Cls.from_name(
                            self.app_name, "SeedVR2Worker", client=client
                        )
                        fc = worker_cls().process_segment.spawn(
                            job_id=batch_id,
                            segment_index=seg_idx,
                            width=width,
                            height=height,
                            cinema_finish_preset=cinema_finish_preset,
                            cinema_finish_overrides=cinema_finish_overrides,
                            vae_accel_mode=vae_accel_mode,
                            vae_decoder_backend=vae_decoder_backend,
                            vsr_routing_mode=vsr_routing_mode,
                            enable_rife=bool(enable_rife),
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

    async def _fail_batch(
        self, batch_id: str, error_message: str, *, terminal_call_id: str | None = None
    ) -> None:
        safe_err = redact_secrets(error_message)
        self._batch_phases[batch_id] = "FAILED"
        self._batch_errors[batch_id] = safe_err
        now = utc_now_iso()
        with self.db.write_tx() as conn:
            if self.db.is_kill_switch_frozen(conn):
                return
            conn.execute(
                """
                UPDATE segments
                SET status = CASE
                        WHEN modal_call_id = ? THEN 'failed'
                        WHEN modal_call_id IS NOT NULL THEN 'cancel_pending'
                        ELSE 'cancelled'
                    END,
                    finished_at = ?, error_message = ?
                WHERE batch_id = ? AND status IN ('queued', 'running')
                """,
                (terminal_call_id, now, safe_err, batch_id),
            )
            conn.execute(
                """
                UPDATE songs
                SET status = 'failed', error_message = ?, updated_at = ?
                WHERE batch_id = ? AND status IN ('queued', 'running')
                """,
                (safe_err, now, batch_id),
            )
            conn.execute(
                """
                UPDATE batches
                SET status = 'failed', updated_at = ?
                WHERE id = ? AND status IN ('queued', 'running', 'resuming')
                """,
                (now, batch_id),
            )
        await self._settle_batch_cancellations(batch_id)

    def _poll_call_result_nonblocking(self, call_id: str) -> dict[str, Any]:
        """Poll a single ``modal_call_id`` with ``timeout=0``, always closing ``modal.Client``."""
        if self._call_result_cb is not None:
            return self._call_result_cb(call_id)
        with self.vault.modal_client() as client:
            fc = modal.FunctionCall.from_id(call_id, client=client)
            res = fc.get(timeout=0)
            return res if isinstance(res, dict) else {"result": res}

    def _run_modal_cli(
        self, args: list[str], timeout: float, env: dict[str, str],
    ) -> tuple[int, str, str]:
        cmd = [self._modal_cli, *args]
        if self._cmd_runner is not None:
            return self._cmd_runner(cmd, timeout)
        return _default_cmd_runner(cmd, timeout, env)

    def _startup_log_detail(self, task_id: str) -> str:
        if not task_id:
            return ""
        try:
            env = self.vault.get_modal_subprocess_env()
            rc, stdout, _ = self._run_modal_cli(
                ["container", "logs", "--all", "--tail", "20", task_id], 5.0, env,
            )
            if rc == 0:
                lines = redact_modal_cli_output(stdout, env).splitlines()
                return next((line.strip() for line in reversed(lines) if self._looks_like_container_error_line(line)), "")
        except Exception:
            pass
        return ""

    def _inspect_call_startup_error(self, call_id: str) -> str | None:
        """Inspect Modal call graph for container initialization failures (avoids retry storms)."""
        if self._call_health_cb is not None:
            return self._call_health_cb(call_id)
        if self._call_result_cb is not None:
            return None
        try:
            with self.vault.modal_client() as client:
                fc = modal.FunctionCall.from_id(call_id, client=client)
                graph = fc.get_call_graph()
        except Exception:
            return None

        bad_statuses = {
            modal.types.InputStatus.INIT_FAILURE,
            modal.types.InputStatus.FAILURE,
            modal.types.InputStatus.TERMINATED,
            modal.types.InputStatus.TIMEOUT,
        }
        nodes = list(graph or [])
        while nodes:
            node = nodes.pop()
            nodes.extend(getattr(node, "children", ()) or ())
            status = getattr(node, "status", None)
            status_name = getattr(status, "name", str(status or "")).upper()
            if status in bad_statuses or "INIT_FAILURE" in status_name:
                last_line = self._call_last_error.get(call_id) or self._startup_log_detail(getattr(node, "task_id", ""))
                detail = f": {last_line}" if last_line else ""
                return (
                    f"Fallo de inicializacion/ejecucion de contenedor en Modal "
                    f"({call_id}, estado={status_name}){detail}"
                )
        return None

    @staticmethod
    def _looks_like_container_error_line(line: str) -> bool:
        low = line.lower()
        return any(
            marker in low
            for marker in (
                "cannot mount volume",
                "init_failure",
                "container failed",
                "modulenotfounderror",
                "traceback (most recent call last)",
                "imagebuilderror",
                "fatal:",
                "error:",
            )
        )

    async def _forward_remote_logs(self, batch_id: str, call_id: str) -> None:
        """Best-effort remote log forwarder streaming container lines into WS tag ``GPU``."""
        try:
            if self._log_stream_cb is not None:
                async for line in self._log_stream_cb(call_id):
                    clean = redact_secrets(line.strip())
                    if not clean:
                        continue
                    if self._looks_like_container_error_line(clean):
                        self._call_last_error[call_id] = clean
                    for marker in ("[VAEEncode]", "[DiT]", "[VAEDecode]", "[Oklab+NVENC]"):
                        if marker in clean:
                            self._batch_phases[batch_id] = "INFERENCIA_VSR"
                            break
                    await self.ws_hub.emit_log("GPU", clean)
                return

            # Best-effort Modal SDK log streaming with silent fallback if unavailable on Starter
            def _iter_sdk_logs() -> list[str]:
                lines: list[str] = []
                with self.vault.modal_client() as client:
                    fc = modal.FunctionCall.from_id(call_id, client=client)
                    logs_obj = getattr(fc, "logs", None)
                    stream_fn = getattr(logs_obj, "stream", None) if logs_obj is not None else None
                    if not callable(stream_fn):
                        return lines
                    for entry in stream_fn():
                        text = str(entry).strip()
                        if text:
                            lines.append(text)
                return lines

            for line in await asyncio.to_thread(_iter_sdk_logs):
                clean = redact_secrets(line)
                if self._looks_like_container_error_line(clean):
                    self._call_last_error[call_id] = clean
                for marker in ("[VAEEncode]", "[DiT]", "[VAEDecode]", "[Oklab+NVENC]"):
                    if marker in clean:
                        self._batch_phases[batch_id] = "INFERENCIA_VSR"
                        break
                await self.ws_hub.emit_log("GPU", clean)
        except asyncio.CancelledError:
            raise
        except Exception:
            # Silent fallback when SDK/plan does not expose container log streaming
            return

    def start_batch_watcher(self, batch_id: str) -> asyncio.Task[None] | None:
        """Start an ``asyncio.Task`` background watcher for ``batch_id`` if not already active."""
        existing = self._batch_watchers.get(batch_id)
        if existing is not None and not existing.done():
            return existing
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None
        task = loop.create_task(self._watch_batch_loop(batch_id), name=f"watcher-{batch_id}")
        self._batch_watchers[batch_id] = task
        return task

    def start_watchers_for_running_batches(self) -> list[str]:
        """Attach background watchers on server boot for any ``running`` batches in SQLite."""
        if self.db.is_kill_switch_frozen():
            return []
        with self.db.read_conn() as conn:
            rows = conn.execute(
                "SELECT id FROM batches WHERE status = 'running' ORDER BY created_at DESC"
            ).fetchall()
        started: list[str] = []
        for row in rows:
            bid = str(row["id"])
            if self.start_batch_watcher(bid) is not None:
                started.append(bid)
        return started

    async def stop_all_watchers(self, *, exclude_batch_id: str | None = None) -> None:
        """Cancel and await every active batch watcher and dispatch task cleanly."""
        tasks: list[asyncio.Task[Any]] = []
        for registry in (self._batch_watchers, self._batch_dispatch_tasks):
            for bid in list(registry.keys()):
                if exclude_batch_id is not None and bid == exclude_batch_id:
                    continue
                task = registry.pop(bid, None)
                if task is not None:
                    tasks.append(task)
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def stop_and_drain_all_queues(
        self,
        reason: str,
        *,
        exclude_batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Cancel local tasks, mark active SQLite queues canceled, and terminate active Modal calls."""
        await self.stop_all_watchers(exclude_batch_id=exclude_batch_id)
        drained = self.db.drain_all_active_queues(
            reason=reason,
            exclude_batch_id=exclude_batch_id,
        )
        canceled_batches: list[str] = list(drained["canceled_batches"])
        call_ids: list[str] = list(drained["call_ids"])

        cancelled_calls: list[str] = []
        if call_ids:
            cancelled_calls = await asyncio.to_thread(self._cancel_call_ids_best_effort, call_ids)

        if cancelled_calls:
            with self.db.write_tx() as conn:
                conn.executemany(
                    "UPDATE segments SET status = 'cancelled' "
                    "WHERE modal_call_id = ? AND status = 'cancel_pending'",
                    [(cid,) for cid in cancelled_calls],
                )

        for bid in canceled_batches:
            self._batch_phases[bid] = "CANCELED"
            self._batch_started_mono.pop(bid, None)
        for cid in call_ids:
            self._call_last_error.pop(cid, None)

        safe_reason = redact_secrets(reason.strip() or "mantenimiento")
        summary_msg = (
            f"[SYSTEM] Cola detenida automaticamente ({safe_reason}): "
            f"{len(canceled_batches)} lotes cancelados, {len(cancelled_calls)} llamadas Modal cortadas"
        )
        await self.ws_hub.emit_log("SYSTEM", summary_msg)
        await self.ws_hub.emit(
            "gpu.slots",
            {
                "slots": [s.model_dump() for s in self.get_gpu_slots()],
                "live_containers": self.active_gpu_count(),
            },
            tag="SYSTEM",
        )
        return {
            "reason": safe_reason,
            "canceled_batches": canceled_batches,
            "canceled_batches_count": len(canceled_batches),
            "modal_calls_found": len(call_ids),
            "modal_calls_canceled": len(cancelled_calls),
            "cancelled_call_ids": cancelled_calls,
            "message": summary_msg,
        }

    def _is_app_not_found_error(self, exc: Exception) -> bool:
        """Match a missing deployment for this app, excluding missing functions and volumes."""
        name = re.escape(self.app_name.lower())
        return re.search(rf"\bapp [\"']{name}[\"'] (?:was )?not found\b", str(exc).lower()) is not None

    def _resolve_modal_app_script(self) -> Path:
        return Path(__file__).resolve().parents[3] / "core" / "vsr_cloud" / "modal_app.py"

    def _run_modal_cli_streaming(
        self,
        args: list[str],
        timeout: float,
        env: dict[str, str],
        on_line: Callable[[str], None],
    ) -> tuple[int, str, str]:
        """Run Modal CLI streaming stdout/stderr live line-by-line (UTF-8 replace + redaction)."""
        cmd = [self._modal_cli, *args]
        proc_env = os.environ.copy()
        proc_env.update(env)
        proc_env["PYTHONUTF8"] = "1"
        proc_env["PYTHONIOENCODING"] = "utf-8"
        proc_env["PYTHONUNBUFFERED"] = "1"

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=proc_env,
        )
        timed_out = threading.Event()

        def _kill_on_timeout() -> None:
            timed_out.set()
            with contextlib.suppress(OSError):
                proc.kill()

        timer = threading.Timer(max(1.0, float(timeout)), _kill_on_timeout)
        timer.daemon = True
        timer.start()
        lines: list[str] = []
        try:
            if proc.stdout is not None:
                for raw_line in proc.stdout:
                    safe_line = redact_modal_cli_output(raw_line.rstrip("\r\n"), env)
                    lines.append(safe_line)
                    on_line(safe_line)
            rc = proc.wait()
        except BaseException:
            with contextlib.suppress(OSError):
                proc.kill()
            proc.wait()
            raise
        finally:
            timer.cancel()
            if proc.stdout is not None:
                with contextlib.suppress(OSError):
                    proc.stdout.close()

        output = "\n".join(lines)
        if timed_out.is_set():
            return 124, output, f"Timeout ({timeout:.0f}s) ejecutando modal deploy."
        return rc, output, ""

    async def redeploy_modal_app(
        self,
        *,
        reason: str = "actualizacion/redespliegue",
        exclude_batch_id: str | None = None,
        max_poll_attempts: int = 5,
        poll_interval_s: float = 1.0,
        on_deploy_line: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Pause dispatch, drain queues, verify zero containers, then deploy."""
        with self.db.modal_deployment():
            drain = await self.stop_and_drain_all_queues(reason, exclude_batch_id=exclude_batch_id)
            if drain["modal_calls_found"] != drain["modal_calls_canceled"]:
                raise RuntimeError("No se pudieron cancelar todas las llamadas Modal. Despliegue abortado.")

            def run_deploy() -> str:
                env = self.vault.get_modal_subprocess_env()

                def run_cli(args: list[str], timeout: float) -> tuple[int, str, str]:
                    return self._run_modal_cli(args, timeout, env)

                def sanitized(output: str) -> str:
                    return redact_modal_cli_output(output, env)

                try:
                    attempts = max(1, max_poll_attempts)
                    for attempt in range(attempts + 1):
                        rc, stdout, _ = run_cli(["container", "list", "--json"], 15.0)
                        if rc != 0:
                            raise RuntimeError(f"No se pudo verificar contenedores Modal (rc={rc}).")
                        rows = json.loads(stdout)
                        rows = rows.get("containers") if isinstance(rows, dict) else rows
                        if isinstance(rows, list) and any(
                            isinstance(row, dict) and not any(
                                row.get(key) for key in ("App Name", "app_name", "App", "app")
                            )
                            for row in rows
                        ):
                            raise RuntimeError("Modal devolvio contenedores sin nombre de aplicacion.")
                        containers = _parse_modal_containers(stdout, app_name=self.app_name)
                        if not containers:
                            break
                        if attempt == attempts:
                            raise RuntimeError("Persisten contenedores activos. Despliegue abortado.")
                        for cid in containers:
                            run_cli(["container", "stop", "-y", cid], 15.0)
                        if poll_interval_s > 0:
                            time.sleep(poll_interval_s)

                    args = ["deploy", str(self._resolve_modal_app_script())]
                    if self.app_name != APP_NAME:
                        args.extend(["--name", self.app_name])
                    if on_deploy_line is not None and self._cmd_runner is None:
                        rc, stdout, stderr = self._run_modal_cli_streaming(
                            args, 600.0, env, on_deploy_line
                        )
                    else:
                        rc, stdout, stderr = run_cli(args, 600.0)
                        if on_deploy_line is not None:
                            for raw_line in (stdout or stderr or "").splitlines():
                                on_deploy_line(sanitized(raw_line))
                    if rc != 0:
                        detail = sanitized((stderr or stdout or "Fallo ejecutando modal deploy.").strip())
                        raise RuntimeError(f"Redespliegue Modal fallido (rc={rc}): {detail}")
                    return sanitized(stdout.strip())[-1000:]
                except Exception as exc:
                    raise RuntimeError(sanitized(str(exc))) from None

            deploy = asyncio.create_task(asyncio.to_thread(run_deploy))
            try:
                output = await asyncio.shield(deploy)
            except asyncio.CancelledError:
                # Keep the SQLite lease until the subprocess has actually exited.
                await asyncio.gather(deploy, return_exceptions=True)
                raise

        await self.ws_hub.emit_log("SYSTEM", f"Aplicacion Modal '{self.app_name}' redesplegada correctamente.")
        return {
            "deployed": True, "app_name": self.app_name, "drain": drain,
            "live_containers_before_deploy": 0, "output": output,
        }

    async def cancel_batch(self, batch_id: str) -> dict[str, Any]:
        """Immediately cancel local upload/watcher tasks, terminate live Modal calls, and mark canceled."""
        tasks_to_stop: list[asyncio.Task[Any]] = []
        for registry in (self._batch_dispatch_tasks, self._batch_watchers):
            task = registry.pop(batch_id, None)
            if task is not None and not task.done():
                task.cancel()
                tasks_to_stop.append(task)
        if tasks_to_stop:
            await asyncio.gather(*tasks_to_stop, return_exceptions=True)

        found, call_ids = self.db.cancel_batch_records(batch_id)
        if not found:
            raise KeyError(f"Lote no encontrado: {batch_id}")

        cancelled_calls: list[str] = []
        if call_ids:
            cancelled_calls = await asyncio.to_thread(self._cancel_call_ids_best_effort, call_ids)

        self._batch_phases[batch_id] = "CANCELED"
        self._batch_started_mono.pop(batch_id, None)
        await self.ws_hub.emit_log(
            "STAGE-1",
            (
                f"[CANCELED] Lote '{batch_id}' cancelado por el operador "
                f"(calls Modal terminadas: {len(cancelled_calls)}/{len(call_ids)})."
            ),
        )
        detail = self.get_batch_detail(batch_id)
        await self.ws_hub.emit("batch.progress", detail, tag="STAGE-1")
        await self.ws_hub.emit(
            "gpu.slots",
            {
                "slots": [s.model_dump() for s in self.get_gpu_slots()],
                "live_containers": self.active_gpu_count(),
            },
            tag="GPU",
        )
        return detail

    async def force_delete_batch(self, batch_id: str) -> dict[str, Any]:
        """Cancel any active tasks/calls for ``batch_id`` and permanently remove it from SQLite."""
        await self.cancel_batch(batch_id)
        deleted, _ = self.db.delete_batch_safe(batch_id, force=True)
        if not deleted:
            raise KeyError(f"Lote no encontrado: {batch_id}")
        self._batch_phases.pop(batch_id, None)
        self._batch_errors.pop(batch_id, None)
        self._batch_started_mono.pop(batch_id, None)
        await self.ws_hub.emit_log(
            "SYSTEM",
            f"Lote '{batch_id}' cancelado y eliminado de la cola SQLite (archivos en disco intactos).",
        )
        await self.ws_hub.emit(
            "gpu.slots",
            {
                "slots": [s.model_dump() for s in self.get_gpu_slots()],
                "live_containers": self.active_gpu_count(),
            },
            tag="GPU",
        )
        return {"deleted": True, "forced": True, "batch_id": batch_id}

    async def clear_stuck_batches(self) -> dict[str, Any]:
        """Cancel and clear stuck ``queued``/``running`` batches with zero live Modal containers + history."""
        live_cnt = await asyncio.to_thread(self.poll_live_container_count)
        with self.db.read_conn() as conn:
            active_rows = conn.execute(
                """
                SELECT b.id, b.status,
                       SUM(CASE WHEN s.modal_call_id IS NOT NULL AND s.status = 'running' THEN 1 ELSE 0 END) AS remote_calls
                FROM batches b
                LEFT JOIN segments s ON s.batch_id = b.id
                WHERE LOWER(b.status) IN ('queued', 'running', 'resuming')
                GROUP BY b.id
                """
            ).fetchall()

        cleared_stuck: list[str] = []
        kept_live: list[str] = []
        for row in active_rows:
            bid = str(row["id"])
            remote_calls = int(row["remote_calls"] or 0)
            # Only protect batches when Modal CLI explicitly reports >0 live containers AND batch has remote calls
            if live_cnt is not None and live_cnt > 0 and remote_calls > 0:
                kept_live.append(bid)
                continue
            await self.force_delete_batch(bid)
            cleared_stuck.append(bid)

        inactive_res = self.db.clear_inactive_batches()
        await self.ws_hub.emit_log(
            "SYSTEM",
            (
                f"Limpieza de cola completada: {len(cleared_stuck)} colgado(s) eliminados, "
                f"{inactive_res['deleted_batches']} historico(s) purgados, "
                f"{len(kept_live)} con contenedores vivos protegidos."
            ),
        )
        await self.ws_hub.emit(
            "gpu.slots",
            {
                "slots": [s.model_dump() for s in self.get_gpu_slots()],
                "live_containers": self.active_gpu_count(),
            },
            tag="GPU",
        )
        return {
            "cleared": True,
            "cleared_stuck_batches": cleared_stuck,
            "deleted_inactive_batches": inactive_res["deleted_batches"],
            "kept_live_batches": kept_live,
            "live_containers": live_cnt,
        }

    async def _watch_batch_loop(self, batch_id: str) -> None:
        """Poll active ``modal_call_id``s every 3s, stream telemetry, and finalize DONE/FAILED."""
        log_tasks: dict[str, asyncio.Task[None]] = {}
        started_mono = self._batch_started_mono.setdefault(batch_id, time.monotonic())
        self._batch_phases[batch_id] = "ARRANCANDO_GPU"
        await self.ws_hub.emit_log("GPU", f"[ARRANCANDO_GPU] Iniciando vigilancia de lote '{batch_id}'.")

        worker_rate_per_s = self.get_rate_card().worker_usd_per_sec()

        try:
            while True:
                if self.db.is_kill_switch_frozen():
                    break

                with self.db.read_conn() as conn:
                    batch_row = conn.execute(
                        "SELECT id, preset_id, status FROM batches WHERE id = ?",
                        (batch_id,),
                    ).fetchone()
                    if not batch_row or str(batch_row["status"]) not in ("running", "queued"):
                        break
                    preset_id = str(batch_row["preset_id"] or "")
                    active_segs = conn.execute(
                        """
                        SELECT id, song_id, segment_index, modal_call_id
                        FROM segments
                        WHERE batch_id = ? AND status = 'running' AND modal_call_id IS NOT NULL
                        ORDER BY segment_index ASC
                        """,
                        (batch_id,),
                    ).fetchall()

                if not active_segs:
                    break

                # Launch best-effort remote log forwarder per call_id
                for seg in active_segs:
                    cid = str(seg["modal_call_id"])
                    if cid not in log_tasks:
                        log_tasks[cid] = asyncio.create_task(
                            self._forward_remote_logs(batch_id, cid),
                            name=f"logs-{cid}",
                        )

                any_running = False
                for seg in active_segs:
                    seg_id = str(seg["id"])
                    song_id = str(seg["song_id"])
                    cid = str(seg["modal_call_id"])
                    try:
                        result = await asyncio.to_thread(self._poll_call_result_nonblocking, cid)
                    except TimeoutError:
                        startup_err = await asyncio.to_thread(self._inspect_call_startup_error, cid)
                        if startup_err is None:
                            elapsed_now = time.monotonic() - started_mono
                            captured_err = self._call_last_error.get(cid)
                            if (
                                captured_err
                                and elapsed_now >= self._startup_fail_grace_s
                                and self._batch_phases.get(batch_id) == "ARRANCANDO_GPU"
                            ):
                                startup_err = (
                                    f"Contenedor Modal sin iniciar tras {elapsed_now:.0f}s "
                                    f"({cid}): {captured_err}"
                                )
                        if startup_err is not None:
                            safe_err = redact_secrets(startup_err)
                            await self._fail_batch(batch_id, safe_err, terminal_call_id=None)
                            await self.ws_hub.emit_log("GPU", f"[FAILED] {safe_err}", level="ERROR")
                            await self.ws_hub.emit(
                                "batch.progress", self.get_batch_detail(batch_id), tag="GPU"
                            )
                            await self.ws_hub.emit(
                                "gpu.slots",
                                {
                                    "slots": [s.model_dump() for s in self.get_gpu_slots()],
                                    "live_containers": self.active_gpu_count(),
                                },
                                tag="GPU",
                            )
                            return
                        any_running = True
                        continue
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        safe_err = redact_secrets(f"Fallo remoto en Modal ({cid}): {exc}")
                        # An SDK/transport error may leave the polled call live on Modal.
                        # Modal can raise the deserialized initialization exception directly.
                        # A cancellation request is safe even when the call is already terminal.
                        await self._fail_batch(batch_id, safe_err)
                        await self.ws_hub.emit_log("GPU", f"[FAILED] {safe_err}", level="ERROR")
                        await self.ws_hub.emit(
                            "batch.progress", self.get_batch_detail(batch_id), tag="GPU"
                        )
                        await self.ws_hub.emit(
                            "gpu.slots",
                            {
                                "slots": [s.model_dump() for s in self.get_gpu_slots()],
                                "live_containers": self.active_gpu_count(),
                            },
                            tag="GPU",
                        )
                        return

                    # Call completed successfully
                    if preset_id == "canary-129f":
                        self._batch_phases[batch_id] = "DESCARGANDO_MASTER"
                        await self.ws_hub.emit_log(
                            "STAGE-3",
                            f"[DESCARGANDO_MASTER] Descargando MP4 10-bit canario del lote '{batch_id}'...",
                        )
                        await self.ws_hub.emit(
                            "batch.progress", self.get_batch_detail(batch_id), tag="STAGE-3"
                        )
                        try:
                            await self.collect_canary_output(batch_id, preloaded_result=result)
                        except Exception as exc:
                            safe_err = redact_secrets(f"Error descargando/verificando canario: {exc}")
                            await self._fail_batch(batch_id, safe_err, terminal_call_id=cid)
                            await self.ws_hub.emit_log("GPU", f"[FAILED] {safe_err}", level="ERROR")
                            await self.ws_hub.emit(
                                "batch.progress", self.get_batch_detail(batch_id), tag="GPU"
                            )
                            await self.ws_hub.emit(
                                "gpu.slots",
                                {
                                    "slots": [s.model_dump() for s in self.get_gpu_slots()],
                                    "live_containers": 0,
                                },
                                tag="GPU",
                            )
                            return

                        self._batch_phases[batch_id] = "COMPLETADO"
                        await self.ws_hub.emit(
                            "batch.progress", self.get_batch_detail(batch_id), tag="STAGE-3"
                        )
                        await self.ws_hub.emit(
                            "gpu.slots",
                            {
                                "slots": [s.model_dump() for s in self.get_gpu_slots()],
                                "live_containers": 0,
                            },
                            tag="STAGE-3",
                        )
                        return

                    # Production Stage 2 segment completion
                    now = utc_now_iso()
                    seg_elapsed = self._resolve_segment_elapsed_sec(batch_id, result)
                    silicon_update = _extract_silicon_telemetry(result)
                    with self.db.write_tx() as conn:
                        conn.execute(
                            "UPDATE segments SET status = 'done', finished_at = ?, elapsed_s = ? WHERE id = ?",
                            (now, round(seg_elapsed, 3), seg_id),
                        )
                        counts = conn.execute(
                            """
                            SELECT COUNT(*) AS total,
                                   SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) AS done_cnt
                            FROM segments WHERE song_id = ?
                            """,
                            (song_id,),
                        ).fetchone()
                        done_cnt = int(counts["done_cnt"] or 0)
                        total_cnt = int(counts["total"] or 0)
                        song_st = "done" if (total_cnt > 0 and done_cnt == total_cnt) else "running"
                        merged_tel_json: str | None = None
                        if silicon_update:
                            cur_tel_row = conn.execute(
                                "SELECT telemetry_json FROM songs WHERE id = ?",
                                (song_id,),
                            ).fetchone()
                            existing_tel: dict[str, Any] = {}
                            if cur_tel_row and cur_tel_row["telemetry_json"]:
                                with contextlib.suppress(Exception):
                                    loaded_tel = json.loads(str(cur_tel_row["telemetry_json"]))
                                    if isinstance(loaded_tel, dict):
                                        existing_tel = loaded_tel
                            existing_tel.update(silicon_update)
                            merged_tel_json = json.dumps(existing_tel, ensure_ascii=False)
                        if merged_tel_json is not None:
                            conn.execute(
                                "UPDATE songs SET completed_segments = ?, status = ?, telemetry_json = ?, updated_at = ? WHERE id = ?",
                                (done_cnt, song_st, merged_tel_json, now, song_id),
                            )
                        else:
                            conn.execute(
                                "UPDATE songs SET completed_segments = ?, status = ?, updated_at = ? WHERE id = ?",
                                (done_cnt, song_st, now, song_id),
                            )
                        rem = conn.execute(
                            "SELECT COUNT(*) AS r FROM segments WHERE batch_id = ? AND status != 'done'",
                            (batch_id,),
                        ).fetchone()
                        remaining_segs = int(rem["r"] or 0)
                        if remaining_segs == 0:
                            conn.execute(
                                "UPDATE batches SET status = 'done', updated_at = ? WHERE id = ?",
                                (now, batch_id),
                            )
                            self._batch_phases[batch_id] = "COMPLETADO"

                    await self._record_segment_ledger_and_emit(
                        batch_id=batch_id,
                        song_id=song_id,
                        segment_id=seg_id,
                        stage="stage2_vsr",
                        elapsed_sec=seg_elapsed,
                        live_containers=remaining_segs,
                        meta={"modal_call_id": cid, "gpu": "RTX-PRO-6000"},
                    )
                    await self.ws_hub.emit(
                        "batch.progress", self.get_batch_detail(batch_id), tag="GPU"
                    )

                if any_running:
                    elapsed_sec = round(time.monotonic() - started_mono, 1)
                    if elapsed_sec >= 8.0 and self._batch_phases.get(batch_id) == "ARRANCANDO_GPU":
                        self._batch_phases[batch_id] = "INFERENCIA_VSR"

                    live_cnt = len(active_segs)
                    est_live_usd = round(elapsed_sec * worker_rate_per_s * live_cnt, 6)
                    await self.ws_hub.emit(
                        "gpu.slots",
                        {
                            "slots": [s.model_dump() for s in self.get_gpu_slots()],
                            "live_containers": live_cnt,
                        },
                        tag="GPU",
                    )
                    await self.ws_hub.emit(
                        "cost.tick",
                        {
                            "batch_id": batch_id,
                            "phase": self._batch_phases.get(batch_id, "INFERENCIA_VSR"),
                            "elapsed_sec": elapsed_sec,
                            "estimated_live_usd": est_live_usd,
                            "spent_today_usd": round(self.db.get_spent_today_usd(), 6),
                            "live_containers": live_cnt,
                        },
                        tag="GPU",
                    )
                    await self.ws_hub.emit(
                        "batch.progress", self.get_batch_detail(batch_id), tag="GPU"
                    )

                await asyncio.sleep(self._watch_poll_interval_s)
        except asyncio.CancelledError:
            raise
        finally:
            for lt in log_tasks.values():
                if not lt.done():
                    lt.cancel()
            if log_tasks:
                await asyncio.gather(*log_tasks.values(), return_exceptions=True)
            if self._batch_watchers.get(batch_id) is asyncio.current_task():
                self._batch_watchers.pop(batch_id, None)

    def _resolve_segment_elapsed_sec(
        self,
        batch_id: str,
        result: dict[str, Any] | None = None,
    ) -> float:
        """Determine billable elapsed seconds from Modal telemetry or local monotonic timer."""
        if isinstance(result, dict):
            raw = result.get("elapsed_s")
            if raw is None:
                raw = result.get("elapsed_sec")
            if isinstance(raw, (int, float)) and float(raw) > 0.0:
                return round(float(raw), 3)
        started = self._batch_started_mono.get(batch_id)
        if started is not None:
            return round(max(0.1, time.monotonic() - started), 3)
        return 0.1

    def _record_segment_charge(
        self, *, batch_id: str, song_id: str, segment_id: str, stage: str,
        elapsed_sec: float, meta: dict[str, Any] | None, conn: sqlite3.Connection | None = None,
    ) -> float:
        rate_usd_sec = self.get_rate_card().worker_usd_per_sec()
        usd_amount = round(max(0.0, elapsed_sec) * rate_usd_sec, 6)
        self.db.record_cost_entry_once(
            provider="modal",
            stage=stage,
            usd_amount=usd_amount,
            duration_s=elapsed_sec,
            batch_id=batch_id,
            song_id=song_id,
            segment_id=segment_id,
            meta={**(meta or {}), "rate_usd_sec": round(rate_usd_sec, 8)},
            conn=conn,
        )
        return usd_amount

    async def _record_segment_ledger_and_emit(
        self,
        *,
        batch_id: str,
        song_id: str,
        segment_id: str,
        stage: str,
        elapsed_sec: float,
        live_containers: int = 0,
        meta: dict[str, Any] | None = None,
        tag: str = "GPU",
        recorded_usd: float | None = None,
    ) -> float:
        """Record real elapsed_sec * rate_usd_sec in ``cost_ledger`` and broadcast ``cost.tick``."""
        usd_amount = recorded_usd
        if usd_amount is None:
            usd_amount = self._record_segment_charge(
                batch_id=batch_id, song_id=song_id, segment_id=segment_id, stage=stage,
                elapsed_sec=elapsed_sec, meta=meta,
            )
        spent_today = round(self.db.get_spent_today_usd(), 6)
        await self.ws_hub.emit(
            "cost.tick",
            {
                "batch_id": batch_id,
                "song_id": song_id,
                "segment_id": segment_id,
                "stage": stage,
                "phase": self._batch_phases.get(batch_id, "COMPLETADO"),
                "elapsed_sec": round(elapsed_sec, 3),
                "actual_usd": usd_amount,
                "spent_today_usd": spent_today,
                "live_containers": live_containers,
            },
            tag=tag,
        )
        return usd_amount

    async def collect_canary_output(
        self,
        batch_id: str,
        *,
        local_output_dir: Path | None = None,
        preloaded_result: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Fetch completed ``canary_129f`` result, download MP4 atomically, and verify via ffprobe."""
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

        def _fetch_and_download() -> tuple[dict[str, Any], str, Path] | None:
            need_client = (preloaded_result is None and self._call_result_cb is None) or (
                self._download_stream_cb is None
            )
            client_ctx = self.vault.modal_client() if need_client else contextlib.nullcontext()
            with client_ctx as client:
                if preloaded_result is not None:
                    result = preloaded_result
                elif self._call_result_cb is not None:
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

                vfi_dec_rel = str(result.get("vfi_decisions_relpath") or "")
                if vfi_dec_rel:
                    with contextlib.suppress(Exception):
                        local_vfi_dest = local_dest.with_name(f"{local_dest.stem}_vfi_decisions.json")
                        self.download_remote_file_atomic(vfi_dec_rel, local_vfi_dest, client=client)

                expected_canary_packets = 258 if bool(result.get("enable_rife")) else 129
                # Verify real downloaded MP4 with ffprobe (always on real Modal downloads or explicit verifier)
                if self._verify_mp4_cb is not None:
                    local_packets = self._verify_mp4_cb(local_dest)
                    if local_packets <= 0:
                        raise RuntimeError(f"Verificacion ffprobe fallo para {local_dest}")
                elif self._download_stream_cb is None:
                    local_packets = count_video_packets(local_dest)
                    if local_packets != expected_canary_packets:
                        raise RuntimeError(
                            f"MP4 canario descargado invalido: {local_packets} != {expected_canary_packets} cuadros."
                        )
                return result, remote_relpath, local_dest

        fetched = await asyncio.to_thread(_fetch_and_download)
        if fetched is None:
            return None
        result, remote_relpath, local_dest = fetched

        now = utc_now_iso()
        elapsed_sec = self._resolve_segment_elapsed_sec(batch_id, result)
        telemetry_payload = {
            "peak_host_ram_gib": result.get("peak_host_ram_gib"),
            "peak_vram_gb": result.get("peak_vram_gb"),
            "elapsed_s": elapsed_sec,
            "sm_arch": result.get("sm_arch"),
            "verified_frames": result.get("verified_frames"),
            "start_sec": result.get("start_sec", song.get("canary_start_sec", 0.0)),
            "preset_mode": "canary_129f",
            **_extract_silicon_telemetry(result),
        }
        charge_meta = {
            "modal_call_id": call_id, "gpu": "RTX-PRO-6000",
            "verified_frames": result.get("verified_frames"),
        }
        with self.db.write_tx() as conn:
            current = conn.execute(
                "SELECT status, modal_call_id FROM segments WHERE id = ?", (seg_id,)
            ).fetchone()
            if current is None or current["status"] not in ("running", "done") or current["modal_call_id"] != call_id:
                return None
            charge = self._record_segment_charge(
                batch_id=batch_id, song_id=song_id, segment_id=seg_id, stage="canary_129f",
                elapsed_sec=elapsed_sec, meta=charge_meta, conn=conn,
            )
            conn.execute(
                "UPDATE segments SET status = 'done', finished_at = ?, elapsed_s = ? WHERE id = ?",
                (now, round(elapsed_sec, 3), seg_id),
            )
            conn.execute(
                """
                UPDATE songs
                SET status = 'done', completed_segments = 1, output_mp4_path = ?,
                    telemetry_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (str(local_dest), json.dumps(telemetry_payload, ensure_ascii=False), now, song_id),
            )
            conn.execute(
                "UPDATE batches SET status = 'done', updated_at = ? WHERE id = ?",
                (now, batch_id),
            )

        self._batch_phases[batch_id] = "COMPLETADO"
        actual_usd = await self._record_segment_ledger_and_emit(
            batch_id=batch_id,
            song_id=song_id,
            segment_id=seg_id,
            stage="canary_129f",
            elapsed_sec=elapsed_sec,
            live_containers=0,
            recorded_usd=charge,
            tag="STAGE-3",
        )
        await self.ws_hub.emit_log(
            "STAGE-3",
            (
                f"[COMPLETADO] Canario 129f descargado atomicamente en {local_dest} "
                f"(verified_frames={result.get('verified_frames')}, "
                f"peak_host_ram_gib={result.get('peak_host_ram_gib')}, "
                f"peak_vram_gb={result.get('peak_vram_gb')}, "
                f"actual_usd=${actual_usd:.4f})."
            ),
        )
        return {
            "batch_id": batch_id,
            "local_mp4_path": str(local_dest),
            "remote_output_relpath": remote_relpath,
            "actual_usd": actual_usd,
            "telemetry": result,
        }

    def _cancel_call_ids_best_effort(self, call_ids: list[str]) -> list[str]:
        """Return the call IDs whose cancellations Modal acknowledged."""
        cancelled: list[str] = []
        client_context = (
            contextlib.nullcontext() if self._cancel_call_cb is not None
            else self.vault.modal_client()
        )
        try:
            with client_context as client:
                for cid in call_ids:
                    try:
                        if self._cancel_call_cb is not None:
                            self._cancel_call_cb(cid)
                        else:
                            modal.FunctionCall.from_id(cid, client=client).cancel(
                                terminate_containers=True
                            )
                        cancelled.append(cid)
                    except modal.exception.NotFoundError:
                        # A call removed together with its app is already stopped.
                        cancelled.append(cid)
                    except Exception:
                        continue
        except Exception:
            pass
        return cancelled

    async def _settle_batch_cancellations(self, batch_id: str) -> None:
        with self.db.read_conn() as conn:
            calls = [
                row["modal_call_id"]
                for row in conn.execute(
                    "SELECT DISTINCT modal_call_id FROM segments "
                    "WHERE batch_id = ? AND status = 'cancel_pending' AND modal_call_id IS NOT NULL",
                    (batch_id,),
                )
            ]
        if not calls:
            return
        cancelled = await asyncio.to_thread(self._cancel_call_ids_best_effort, calls)
        with self.db.write_tx() as conn:
            conn.executemany(
                "UPDATE segments SET status = 'cancelled' "
                "WHERE batch_id = ? AND modal_call_id = ? AND status = 'cancel_pending'",
                [(batch_id, cid) for cid in cancelled],
            )

    async def retry_batch(self, batch_id: str) -> dict[str, Any]:
        """Relaunch a failed batch after all earlier calls are terminal or cancelled."""
        if self.db.is_kill_switch_frozen():
            raise PermissionError(
                "No se puede reintentar mientras Kill-Switch mantiene la cola congelada."
            )

        with self.db.read_conn() as conn:
            batch_row = conn.execute(
                """
                SELECT id, name, preset_id, status, cloud_provider, cinema_finish_preset,
                       cinema_finish_base_preset, cinema_finish_overrides_json,
                       vsr_routing_mode, vae_accel_mode, vae_decoder_backend
                FROM batches WHERE id = ?
                """,
                (batch_id,),
            ).fetchone()
            if not batch_row:
                raise KeyError(f"Lote no encontrado: {batch_id}")
            if normalize_cloud_provider(batch_row["cloud_provider"]) != "modal":
                raise ValueError("Despacho Nebius/R2 no disponible para reintentar este lote.")
            if batch_row["status"] != "failed":
                raise PermissionError("Solo se puede reintentar un lote fallido.")
            if batch_row["preset_id"] is None and not conn.execute(
                "SELECT 1 FROM segments WHERE batch_id = ? LIMIT 1", (batch_id,)
            ).fetchone():
                raise PermissionError("Solo Audio + Remux se ejecuta desde la biblioteca local.")
            saved_finish_preset = str(
                batch_row["cinema_finish_preset"] or DEFAULT_CINEMA_FINISH_PRESET
            )
            saved_finish_overrides: dict[str, Any] = {}
            with contextlib.suppress(Exception):
                parsed = json.loads(str(batch_row["cinema_finish_overrides_json"] or "{}"))
                if isinstance(parsed, dict):
                    saved_finish_overrides = parsed
            modal_retry_preset = str(batch_row["cinema_finish_base_preset"] or saved_finish_preset)
            if modal_retry_preset not in STUDIO_PRESETS:
                raise PermissionError("El lote antiguo no conserva el preset base necesario para reintentar.")
            modal_retry_overrides = saved_finish_overrides
            saved_vsr_routing_mode = normalize_vsr_routing_mode(batch_row["vsr_routing_mode"])
            saved_vae_accel_mode = normalize_vae_accel_mode(batch_row["vae_accel_mode"])
            saved_vae_decoder_backend = normalize_vae_decoder_backend(batch_row["vae_decoder_backend"])
            preset_id = str(batch_row["preset_id"] or "archival-45m-oklab-10bit")
            preset_mode = (
                "canary_129f"
                if preset_id == "canary-129f"
                else str(self._get_preset(preset_id)["config"].get("mode", "production"))
            )

            asset_rows = conn.execute(
                """
                SELECT DISTINCT a.id, a.file_path, a.filename, a.duration_s, a.width, a.height,
                                a.fps_num, a.fps_den, a.sar, a.dar, a.total_frames,
                                a.segment_count_600f, a.source_type, a.staged_local_path
                FROM songs s
                JOIN media_assets a ON a.id = s.asset_id
                WHERE s.batch_id = ?
                """,
                (batch_id,),
            ).fetchall()
            assets = [dict(r) for r in asset_rows]

            canary_start_row = conn.execute(
                "SELECT canary_start_sec, enable_rife_vfi, temporal_policy, input_relpath "
                "FROM songs WHERE batch_id = ? ORDER BY created_at ASC LIMIT 1",
                (batch_id,),
            ).fetchone()
            saved_canary_start_sec = float(canary_start_row["canary_start_sec"] or 0.0) if canary_start_row else 0.0
            saved_input_relpath = (
                str(canary_start_row["input_relpath"] or "").strip() or None
                if canary_start_row
                else None
            )
            saved_enable_rife = (
                canary_start_row is not None
                and int(canary_start_row["enable_rife_vfi"] or 0) == 1
                and canary_start_row["temporal_policy"] != TemporalPolicy.HERO_5994
            )

            pending_segs = conn.execute(
                """
                SELECT seg.id, seg.segment_index, COALESCE(a.width, 1800) AS width,
                       COALESCE(a.height, 1200) AS height
                FROM segments seg
                JOIN songs s ON s.id = seg.song_id
                LEFT JOIN media_assets a ON a.id = s.asset_id
                WHERE seg.batch_id = ? AND seg.status != 'done'
                ORDER BY seg.segment_index ASC
                """,
                (batch_id,),
            ).fetchall()

        if not pending_segs:
            return self.get_batch_detail(batch_id)

        watcher = self._batch_watchers.get(batch_id)
        if watcher is not None and not watcher.done():
            await asyncio.wait({watcher})
        await self._settle_batch_cancellations(batch_id)

        now = utc_now_iso()
        with self.db.write_tx() as conn:
            if self.db.is_deployment_active(conn):
                raise PermissionError("Hay un redespliegue Modal en curso.")
            if self.db.is_kill_switch_frozen(conn):
                raise PermissionError("No se puede reintentar con la cola global congelada.")
            if conn.execute(
                "SELECT 1 FROM segments WHERE batch_id = ? AND status = 'cancel_pending'",
                (batch_id,),
            ).fetchone():
                raise PermissionError("Aun quedan llamadas anteriores sin cancelacion confirmada.")
            claimed = conn.execute(
                """
                UPDATE batches SET status = 'queued', kill_switch_frozen = 0, updated_at = ?
                WHERE id = ? AND status = 'failed'
                """,
                (now, batch_id),
            )
            if claimed.rowcount != 1:
                raise PermissionError("El lote ya no esta disponible para reintentar.")
            conn.execute(
                """
                UPDATE segments
                SET status = 'queued', modal_call_id = NULL, error_message = NULL,
                    started_at = NULL, finished_at = NULL
                WHERE batch_id = ? AND status != 'done'
                """,
                (batch_id,),
            )
            conn.execute(
                """
                UPDATE songs
                SET status = 'queued', error_message = NULL, updated_at = ?
                WHERE batch_id = ? AND status != 'done'
                """,
                (now, batch_id),
            )

        self._batch_errors.pop(batch_id, None)
        self._batch_phases[batch_id] = "SUBIENDO_VOLUME"
        self._batch_started_mono[batch_id] = time.monotonic()

        seg_tuples = [
            (str(r["id"]), int(r["segment_index"]), int(r["width"]), int(r["height"]))
            for r in pending_segs
        ]
        upload_timeout_s = (
            self._canary_upload_timeout_s
            if preset_mode == "canary_129f"
            else self._full_upload_timeout_s
        )
        dispatch_task = asyncio.create_task(
            self._dispatch_segments(
                batch_id=batch_id,
                preset_mode=preset_mode,
                segments=seg_tuples,
                assets=assets,
                canary_start_sec=saved_canary_start_sec,
                cinema_finish_preset=modal_retry_preset,
                cinema_finish_overrides=modal_retry_overrides or None,
                vsr_routing_mode=saved_vsr_routing_mode,
                vae_accel_mode=saved_vae_accel_mode,
                vae_decoder_backend=saved_vae_decoder_backend,
                enable_rife=saved_enable_rife,
                saved_input_relpath=saved_input_relpath,
            ),
            name=f"retry-dispatch-{batch_id}",
        )
        self._batch_dispatch_tasks[batch_id] = dispatch_task
        try:
            spawned_ids = await asyncio.wait_for(dispatch_task, timeout=upload_timeout_s)
        except TimeoutError:
            dispatch_task.cancel()
            err_msg = f"[STAGE-1] [ERROR] Timeout ({upload_timeout_s:.0f}s) reintentando lote '{batch_id}'."
            await self._fail_batch(batch_id, err_msg)
            await self.ws_hub.emit_log("STAGE-1", err_msg, level="ERROR")
            raise RuntimeError("El reintento Modal excedio el tiempo limite de subida.") from None
        except Exception as exc:
            err_msg = redact_secrets(f"[STAGE-1] [ERROR] Fallo de reintento Modal: {exc}")
            await self._fail_batch(batch_id, err_msg)
            await self.ws_hub.emit_log("STAGE-1", err_msg, level="ERROR")
            raise RuntimeError(err_msg) from None
        finally:
            if self._batch_dispatch_tasks.get(batch_id) is dispatch_task:
                self._batch_dispatch_tasks.pop(batch_id, None)
        if len(spawned_ids) != len(seg_tuples):
            raise PermissionError("La cola se detuvo antes de completar el reintento.")

        self._batch_phases[batch_id] = "DESPACHADO_MODAL"
        await self.ws_hub.emit_log(
            "GPU",
            f"[DESPACHADO_MODAL] Reintento de lote '{batch_id}' lanzado ({len(spawned_ids)} calls).",
        )
        detail = self.get_batch_detail(batch_id)
        await self.ws_hub.emit("batch.progress", detail, tag="GPU")
        await self.ws_hub.emit(
            "gpu.slots",
            {
                "slots": [s.model_dump() for s in self.get_gpu_slots()],
                "live_containers": len(spawned_ids),
            },
            tag="GPU",
        )
        if self._auto_watch and spawned_ids:
            self.start_batch_watcher(batch_id)
        return detail

    async def resume_batch(self, batch_id: str) -> ReconciliationReport:
        """Reconcile persisted segments against Modal, or retry cleanly if batch is ``failed``."""
        detail_before = self.get_batch_detail(batch_id)
        if detail_before.get("status") == "failed":
            await self.retry_batch(batch_id)
            return ReconciliationReport(
                batch_id=batch_id,
                still_running=len(
                    [
                        seg
                        for song in self.get_batch_detail(batch_id).get("songs", [])
                        for seg in song.get("segments", [])
                        if seg.get("status") == "running"
                    ]
                ),
                notes=["Lote fallido relanzado reutilizando SSD local y Volume v2."],
            )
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
        """Execute 4-stage Kill-Switch (stop watchers -> freeze SQLite -> cancel -> app stop -> poll=0)."""
        await self.stop_all_watchers()
        active_calls: list[str] = []

        def cancel_call(call_id: str) -> None:
            try:
                with self.vault.modal_client() as client:
                    modal.FunctionCall.from_id(call_id, client=client).cancel(terminate_containers=True)
            except Exception:
                raise RuntimeError("No se pudo cancelar la llamada Modal.") from None

        nebius_backend = self._nebius_backend_override
        nebius_project_id: str | None = None
        if nebius_backend is None:
            neb_key, neb_proj, neb_src = self.vault.get_nebius_credentials()
            if neb_src != "unconfigured" and neb_key and neb_proj:
                nebius_backend = NebiusBackend(project_id=neb_proj, api_key=neb_key)
                nebius_project_id = neb_proj

        report = await asyncio.to_thread(
            universal_kill_switch,
            app_name=self.app_name,
            active_call_ids=active_calls,
            modal_cli=self._modal_cli,
            modal_env=self.vault.get_modal_subprocess_env(),
            freeze_queue_cb=lambda: active_calls.extend(self.db.set_kill_switch_frozen(True)),
            cancel_call_cb=self._cancel_call_cb or cancel_call,
            cmd_runner=self._cmd_runner,
            nebius_backend=nebius_backend,
            nebius_project_id=nebius_project_id,
            max_poll_attempts=5,
            poll_interval_s=1.0,
        )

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
        try:
            env = self.vault.get_modal_subprocess_env()
            rc, stdout, _ = self._run_modal_cli(["container", "list", "--json"], 8.0, env)
            if rc != 0:
                return None
            return len(_parse_modal_containers(stdout, app_name=self.app_name))
        except Exception:
            return None

    def active_gpu_count(self) -> int:
        """Count only segments genuinely dispatched to Modal with a real ``modal_call_id``."""
        if self.db.is_kill_switch_frozen():
            return 0
        with self.db.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT batch_id FROM segments
                WHERE status = 'running' AND modal_call_id IS NOT NULL AND modal_call_id != ''
                """
            ).fetchall()
        return sum(
            1 for r in rows if self._batch_phases.get(str(r["batch_id"])) != "SUBIENDO_VOLUME"
        )

    def get_gpu_slots(self) -> list[GpuSlotSnapshot]:
        """Build live 9+1 GPU slot grid (only real ``modal_call_id`` counts as active GPU)."""
        frozen = self.db.is_kill_switch_frozen()
        with self.db.read_conn() as conn:
            active_segs = conn.execute(
                """
                SELECT slot_index, batch_id, song_id, segment_index, modal_call_id, worker_gpu, status
                FROM segments
                WHERE status = 'running' AND modal_call_id IS NOT NULL AND modal_call_id != ''
                ORDER BY segment_index ASC
                """
            ).fetchall()

        by_slot: dict[int, dict[str, Any]] = {}
        for row in active_segs:
            idx = int(row["slot_index"] or 1)
            if idx not in by_slot:
                by_slot[idx] = dict(row)

        # Detect any batch actively uploading locally in STAGE-1 (0 remote GPUs)
        uploading_batch_id: str | None = next(
            (bid for bid, ph in self._batch_phases.items() if ph == "SUBIENDO_VOLUME"),
            None,
        )

        slots: list[GpuSlotSnapshot] = []
        now_mono = time.monotonic()
        for idx in range(1, 10):
            rec = by_slot.get(idx)
            bid = str(rec["batch_id"]) if rec else None
            phase = self._batch_phases.get(bid, "INFERENCIA_VSR") if bid else None
            is_local_upload = (
                rec is None and idx == 1 and uploading_batch_id is not None and not frozen
            )
            if is_local_upload:
                bid = uploading_batch_id
                phase = "SUBIENDO_VOLUME (LOCAL)"
            elif rec is not None and phase == "SUBIENDO_VOLUME":
                phase = "SUBIENDO_VOLUME (LOCAL)"

            elapsed = (
                round(now_mono - self._batch_started_mono[bid], 1)
                if bid and bid in self._batch_started_mono
                else 0.0
            )
            if frozen:
                slot_status = "frozen"
            elif is_local_upload or (rec is not None and phase == "SUBIENDO_VOLUME (LOCAL)"):
                slot_status = "uploading"
            elif rec is not None:
                slot_status = "running"
            else:
                slot_status = "idle"

            slots.append(
                GpuSlotSnapshot(
                    slot_index=idx,
                    role="STAGE-2 VSR",
                    gpu=str(rec["worker_gpu"]) if rec else "RTX-PRO-6000",
                    status=slot_status,
                    batch_id=bid,
                    song_id=str(rec["song_id"]) if rec else None,
                    segment_index=int(rec["segment_index"]) if rec else None,
                    modal_call_id=str(rec["modal_call_id"]) if rec and rec["modal_call_id"] else None,
                    phase=phase,
                    elapsed_sec=elapsed,
                )
            )

        # Slot 10: Hot RTX Seal / Multi-GPU Fallback
        rec10 = by_slot.get(10)
        bid10 = str(rec10["batch_id"]) if rec10 else None
        elapsed10 = (
            round(now_mono - self._batch_started_mono[bid10], 1)
            if bid10 and bid10 in self._batch_started_mono
            else 0.0
        )
        slots.append(
            GpuSlotSnapshot(
                slot_index=10,
                role="HOT RTX SEAL",
                gpu="RTX-PRO-6000 / L4+",
                status="frozen" if frozen else ("sealing" if rec10 else "idle"),
                batch_id=bid10,
                song_id=str(rec10["song_id"]) if rec10 else None,
                segment_index=int(rec10["segment_index"]) if rec10 else None,
                modal_call_id=str(rec10["modal_call_id"]) if rec10 and rec10["modal_call_id"] else None,
                phase=self._batch_phases.get(bid10, "SELLANDO_MASTER") if bid10 else None,
                elapsed_sec=elapsed10,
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
            parsed_song_tel: dict[str, Any] = {}
            with contextlib.suppress(Exception):
                loaded_tel = json.loads(str(sd.get("telemetry_json") or "{}"))
                if isinstance(loaded_tel, dict):
                    parsed_song_tel = loaded_tel
            sd["telemetry"] = parsed_song_tel
            sd["segments"] = segs_by_song.get(str(sd["id"]), [])
            song_list.append(sd)

        out = dict(batch)
        out["cinema_finish_preset"] = str(
            out.get("cinema_finish_preset") or DEFAULT_CINEMA_FINISH_PRESET
        )
        out["vsr_routing_mode"] = normalize_vsr_routing_mode(out.get("vsr_routing_mode"))
        out["vae_accel_mode"] = normalize_vae_accel_mode(out.get("vae_accel_mode"))
        out["cloud_provider"] = normalize_cloud_provider(out.get("cloud_provider"))
        out["vae_decoder_backend"] = normalize_vae_decoder_backend(out.get("vae_decoder_backend"))
        parsed_overrides: dict[str, Any] = {}
        with contextlib.suppress(Exception):
            loaded = json.loads(str(out.get("cinema_finish_overrides_json") or "{}"))
            if isinstance(loaded, dict):
                parsed_overrides = loaded
        out["cinema_finish_overrides"] = parsed_overrides
        try:
            resolved_cfg = resolve_smart_cinema_config(
                str(out.get("cinema_finish_base_preset") or out["cinema_finish_preset"]),
                parsed_overrides or None,
            )
            out["intelligence_level"] = resolved_cfg.intelligence_level
        except Exception:
            out["intelligence_level"] = str(parsed_overrides.get("intelligence_level") or "off")
        out["enable_rife_vfi"] = any(int(s.get("enable_rife_vfi") or 0) == 1 for s in song_list)
        out["audio_profile"] = str(out.get("audio_profile") or "purista")
        parsed_deliverables: list[str] = ["mkv_flac", "mp4_aac"]
        with contextlib.suppress(Exception):
            loaded_del = json.loads(str(out.get("deliverables_json") or '["mkv_flac","mp4_aac"]'))
            if isinstance(loaded_del, list) and loaded_del:
                parsed_deliverables = [str(x) for x in loaded_del]
        out["deliverables"] = parsed_deliverables
        out["songs"] = song_list
        out["live_phase"] = self._batch_phases.get(batch_id) or (
            "COMPLETADO"
            if out["status"] == "done"
            else ("FAILED" if out["status"] == "failed" else None)
        )
        out["elapsed_sec"] = (
            round(time.monotonic() - self._batch_started_mono[batch_id], 1)
            if batch_id in self._batch_started_mono and out["status"] == "running"
            else 0.0
        )
        first_err = self._batch_errors.get(batch_id) or next(
            (s.get("error_message") for s in song_list if s.get("error_message")),
            None,
        )
        out["error_message"] = first_err
        return out

    async def finalize_local_audio_and_remux(
        self,
        *,
        batch_id: str,
        song_id: str,
        source_media_path: Path,
        video_master_path: Path,
        audio_profile: AudioProfile = "purista",
        deliverables: list[str] | None = None,
        output_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Run ADR-05 local audio mastering, dual remux (.mkv FLAC + .mp4 AAC), and GCC-PHAT sync."""
        deliv = list(deliverables or ["mkv_flac", "mp4_aac"])
        emit_mkv = "mkv_flac" in deliv
        emit_mp4 = "mp4_aac" in deliv
        dest_dir = Path(output_dir) if output_dir else (self.output_dir / "masters" / batch_id / song_id)
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        scratch = tempfile.TemporaryDirectory(dir=dest_dir.parent, prefix=".audio-master-")
        scratch_dir = Path(scratch.name)
        safe_stem = source_media_path.stem

        def _execute() -> dict[str, Any]:
            master_res = run_audio_mastering_pipeline(
                source_media_path,
                scratch_dir,
                profile=audio_profile,
                stem_name=safe_stem,
            )
            remux_res = remux_dual_deliverables(
                video_master_path,
                Path(master_res.archival_wav_24bit_path),
                Path(master_res.lossy_wav_path),
                scratch_dir,
                stem_name=safe_stem,
                emit_mkv_flac=emit_mkv,
                emit_mp4_aac=emit_mp4,
            )
            targets = [Path(path) for path in (remux_res.mkv_flac_path, remux_res.mp4_aac_path) if path]
            sync_results = [verify_av_sync(source_media_path, target) for target in targets]
            sync_res = next((result for result in sync_results if not result.passed), sync_results[0])
            if not sync_res.passed:
                raise ValueError(f"Sincronia del entregable {sync_res.status}: {' '.join(sync_res.notes)}")
            archival_lufs, archival_peak = (
                measure_ebur128(Path(remux_res.mkv_flac_path)) if remux_res.mkv_flac_path
                else (master_res.archival_lufs, master_res.archival_true_peak_dbtp)
            )
            lossy_lufs, lossy_peak = (
                measure_ebur128(Path(remux_res.mp4_aac_path)) if remux_res.mp4_aac_path
                else (master_res.lossy_lufs, master_res.lossy_true_peak_dbtp)
            )
            audio_sync_block = {
                "profile_requested": master_res.requested_profile,
                "profile_effective": master_res.effective_profile,
                "fallback_reason": master_res.fallback_reason,
                "archival_lufs": archival_lufs,
                "archival_true_peak_dbtp": archival_peak,
                "lossy_lufs": lossy_lufs,
                "lossy_true_peak_dbtp": lossy_peak,
                "tpdf_dither_applied": master_res.tpdf_dither_applied,
                "downmix_applied": master_res.downmix_applied,
                "downmix_info": master_res.downmix_info,
                "offset_ms": sync_res.offset_ms,
                "drift_ms": sync_res.drift_ms,
                "passed": sync_res.passed,
                "status": sync_res.status,
                "video_duration_s": sync_res.video_duration_s,
                "audio_duration_s": sync_res.audio_duration_s,
                "av_duration_diff_ms": sync_res.av_duration_diff_ms,
                "windows": [w.model_dump() for w in sync_res.windows],
                "mkv_flac_path": remux_res.mkv_flac_path,
                "mp4_aac_path": remux_res.mp4_aac_path,
                "notes": sync_res.notes,
            }
            return {
                "master": master_res.model_dump(),
                "remux": remux_res.model_dump(),
                "audio_sync": audio_sync_block,
            }

        worker = asyncio.create_task(asyncio.to_thread(_execute))
        try:
            bundle = await asyncio.shield(worker)
        except asyncio.CancelledError:
            def cleanup_when_finished(task: asyncio.Task[dict[str, Any]]) -> None:
                if not task.cancelled():
                    task.exception()
                scratch.cleanup()

            worker.add_done_callback(cleanup_when_finished)
            raise
        except Exception:
            scratch.cleanup()
            raise

        audio_sync = bundle["audio_sync"]
        now = utc_now_iso()
        with scratch, self.db.write_tx() as conn:
            row = conn.execute(
                "SELECT telemetry_json, qa_report_path FROM songs WHERE id = ? AND status = 'running'",
                (song_id,),
            ).fetchone()
            if row is None:
                raise PermissionError("El remux local fue cancelado.")
            dest_dir.mkdir(parents=True, exist_ok=True)
            for key in ("mkv_flac_path", "mp4_aac_path"):
                if audio_sync[key]:
                    temp = Path(audio_sync[key])
                    dest = dest_dir / temp.name
                    os.replace(temp, dest)
                    audio_sync[key] = str(dest)
                    bundle["remux"][key] = str(dest)
            mkv_path = audio_sync.get("mkv_flac_path")
            mp4_path = audio_sync.get("mp4_aac_path")
            telemetry: dict[str, Any] = {}
            if row and row["telemetry_json"]:
                with contextlib.suppress(Exception):
                    loaded = json.loads(str(row["telemetry_json"]))
                    if isinstance(loaded, dict):
                        telemetry = loaded
            telemetry["audio_sync"] = audio_sync
            conn.execute(
                """
                UPDATE songs
                SET output_mkv_path = COALESCE(?, output_mkv_path),
                    output_mp4_path = COALESCE(?, output_mp4_path),
                    telemetry_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (mkv_path, mp4_path, json.dumps(telemetry, ensure_ascii=False), now, song_id),
            )

        # Persist audio_sync into qa_report.json if a report file already exists
        if row and row["qa_report_path"]:
            report_p = Path(str(row["qa_report_path"]))
            if report_p.is_file():
                with contextlib.suppress(Exception):
                    existing = json.loads(report_p.read_text(encoding="utf-8"))
                    existing["audio_sync"] = audio_sync
                    atomic_write_bytes(report_p, json.dumps(existing, indent=2, ensure_ascii=False).encode("utf-8"))

        await self.ws_hub.emit_log(
            "STAGE-3",
            (
                f"[AUDIO-MASTER] Cancion '{song_id}' ({audio_sync['profile_effective']}): "
                f"LUFS={audio_sync['archival_lufs']:.2f}, TP={audio_sync['archival_true_peak_dbtp']:.2f} dBTP, "
                f"GCC-PHAT offset={audio_sync['offset_ms']:+.2f} ms, drift={audio_sync['drift_ms']:+.2f} ms "
                f"[{audio_sync['status']}]."
            ),
        )
        return bundle

    async def run_audio_only_remux_batch(
        self,
        *,
        asset_ids: list[str],
        audio_profile: AudioProfile = "purista",
        deliverables: list[str] | None = None,
        name: str = "",
    ) -> dict[str, Any]:
        """Run local-only ADR-05 Audio Master + Dual Remux + GCC-PHAT sync at $0.00 Modal cost."""
        if not asset_ids:
            raise ValueError("Debe seleccionar al menos un activo de biblioteca para Solo Audio + Remux.")

        placeholders = ",".join("?" for _ in asset_ids)
        with self.db.read_conn() as conn:
            rows = conn.execute(
                f"""
                SELECT id, file_path, filename, duration_s, width, height,
                       source_type, staged_local_path
                FROM media_assets
                WHERE id IN ({placeholders})
                """,
                asset_ids,
            ).fetchall()
        by_id = {str(r["id"]): dict(r) for r in rows}
        ordered_assets = []
        for aid in asset_ids:
            if aid not in by_id:
                raise KeyError(f"Activo de biblioteca no encontrado: {aid}")
            ordered_assets.append(by_id[aid])

        deliv = list(deliverables or ["mkv_flac", "mp4_aac"])
        batch_id = f"bat_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        batch_name = name.strip() or f"Solo Audio + Remux ({audio_profile})"
        created_songs: list[tuple[str, dict[str, Any]]] = []

        with self.db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO batches (
                    id, name, preset_id, status, max_usd_cap, max_daily_usd,
                    estimated_usd, buffered_usd, actual_usd, budget_override_ack,
                    kill_switch_frozen, cinema_finish_preset, cinema_finish_base_preset,
                    cinema_finish_overrides_json, audio_profile, deliverables_json,
                    created_at, updated_at
                ) VALUES (?, ?, NULL, 'running', 0.0, 25.0, 0.0, 0.0, 0.0, 0, 0,
                          ?, ?, '{}', ?, ?, ?, ?)
                """,
                (
                    batch_id,
                    batch_name,
                    DEFAULT_CINEMA_FINISH_PRESET,
                    DEFAULT_CINEMA_FINISH_PRESET,
                    audio_profile,
                    json.dumps(deliv, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            for asset in ordered_assets:
                song_id = f"sng_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO songs (
                        id, batch_id, asset_id, status, temporal_policy, enable_rife_vfi,
                        total_segments, completed_segments, estimated_usd, actual_usd,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, 'running', '29.97p', 0, 1, 0, 0.0, 0.0, ?, ?)
                    """,
                    (song_id, batch_id, asset["id"], now, now),
                )
                created_songs.append((song_id, asset))

        self._batch_phases[batch_id] = "AUDIO_REMUX_LOCAL"
        async def process_audio() -> list[dict[str, Any]]:
            await self.ws_hub.emit_log(
                "STAGE-3",
                f"[AUDIO-ONLY $0.00] Iniciando Solo Audio + Remux ({audio_profile}) para {len(created_songs)} pista(s).",
            )
            results: list[dict[str, Any]] = []
            try:
                for song_id, asset in created_songs:
                    src_path = self._resolve_asset_local_path(asset)
                    if not src_path.is_file():
                        raise FileNotFoundError(f"Archivo local no encontrado: {src_path}")
                    res = await self.finalize_local_audio_and_remux(
                        batch_id=batch_id,
                        song_id=song_id,
                        source_media_path=src_path,
                        video_master_path=src_path,
                        audio_profile=audio_profile,
                        deliverables=deliv,
                    )
                    results.append({"song_id": song_id, **res["audio_sync"]})
                    done_ts = utc_now_iso()
                    with self.db.write_tx() as conn:
                        conn.execute(
                            "UPDATE songs SET status = 'done', completed_segments = 1, updated_at = ? WHERE id = ?",
                            (done_ts, song_id),
                        )
                fin_ts = utc_now_iso()
                with self.db.write_tx() as conn:
                    conn.execute(
                        "UPDATE batches SET status = 'done', updated_at = ? WHERE id = ?",
                        (fin_ts, batch_id),
                    )
                self._batch_phases[batch_id] = "COMPLETADO"
            except Exception as exc:
                err = redact_secrets(f"Fallo en Solo Audio + Remux: {exc}")
                await self._fail_batch(batch_id, err)
                await self.ws_hub.emit_log("STAGE-3", f"[ERROR] {err}", level="ERROR")
                raise

            return results

        task = asyncio.create_task(process_audio(), name=f"audio-remux-{batch_id}")
        self._batch_dispatch_tasks[batch_id] = task
        try:
            results = await task
        except asyncio.CancelledError:
            self.db.cancel_batch_records(batch_id)
            raise PermissionError("El lote Solo Audio + Remux fue cancelado.") from None
        finally:
            if self._batch_dispatch_tasks.get(batch_id) is task:
                self._batch_dispatch_tasks.pop(batch_id, None)

        detail = self.get_batch_detail(batch_id)
        await self.ws_hub.emit("batch.progress", detail, tag="STAGE-3")
        return {
            "batch": detail,
            "audio_sync_results": results,
            "cost_usd": 0.0,
        }
