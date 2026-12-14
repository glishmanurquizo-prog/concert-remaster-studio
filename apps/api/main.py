"""FastAPI application for Concert Remaster Studio v2.0 (ADR-07)."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import secrets
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from math import ceil
from pathlib import Path
from typing import Any, Literal

import torch
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import AwareDatetime, BaseModel, Field, StrictBool

from apps.api.config import StudioSettings
from apps.api.db.connection import StudioDatabase, utc_now_iso
from apps.api.logging_utils import configure_studio_logging
from apps.api.services.fs_picker_helper import PickerResult, pick_local_paths
from apps.api.services.gdrive_rclone import (
    DriveBrowseResponse,
    DriveStageResponse,
    DriveStatusResponse,
    GDriveRcloneService,
)
from apps.api.services.media_scanner import (
    MediaAssetRecord,
    list_persisted_assets,
    probe_media_file,
    scan_and_persist_assets,
    upsert_media_asset_record,
)
from apps.api.services.modal_orchestrator import ModalOrchestrator
from apps.api.services.vault import (
    CredentialVault,
    ModalCredentialTestResult,
    VaultStatusResponse,
    test_modal_credentials_live,
)
from apps.api.services.ws_hub import StudioWebSocketHub
from core.color_and_vfi.cinema_finish import DEFAULT_CINEMA_FINISH_PRESET
from core.color_and_vfi.smart_cinema import (
    list_smart_studio_presets,
    preview_smart_single_frame,
    resolve_smart_cinema_config,
    scale_smart_config_for_resolution,
)
from core.ingest_premaster.cadence_probe import (
    PremasterMode,
    detect_ingest_tools,
    probe_cadence,
    write_premaster_plan_json,
)
from core.ingest_premaster.runner import (
    PremasterCodec,
    PremasterEncodeConfig,
    run_premaster_pipeline,
)
from core.qa_lab.frame_extractor import FrameExtractor, encode_rgb_chw_to_webp
from core.qa_lab.mpv_ipc import MpvActionResult, MpvIpcController
from core.qa_lab.runner import QALabRunner
from core.vsr_cloud.budget_guard import TemporalPolicy

# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------


class PickRequest(BaseModel):
    mode: Literal["files", "folder"] = "files"
    title: str = ""


class RevealPathRequest(BaseModel):
    path: str


class LibraryScanRequest(BaseModel):
    paths: list[str] = Field(default_factory=list)


class ProbeCadenceRequest(BaseModel):
    hero_2x_mode: bool = False
    mode_override: PremasterMode | None = None
    enable_composite_restore: bool = False
    enable_bbmod: bool = False


class PremasterStartRequest(BaseModel):
    mode: PremasterMode = "standard_2997p"
    codec: PremasterCodec = "x264_10bit"
    crf: int = Field(default=10, ge=0, le=28)
    enable_composite_restore: bool = False
    enable_bbmod: bool = False
    wait: bool = False


class DriveStageRequest(BaseModel):
    remote_paths: list[str] = Field(default_factory=list)


class PresetCreateRequest(BaseModel):
    name: str
    description: str = ""
    config: dict[str, Any] = Field(default_factory=dict)


class CustomFinishPresetUpsertRequest(BaseModel):
    name: str = Field(default="", max_length=80)
    base_preset: str = DEFAULT_CINEMA_FINISH_PRESET
    overrides: dict[str, Any] = Field(default_factory=dict)
    # QA Lab keeps update-in-place semantics; the Recipe 'Nuevo perfil' form sends False -> 409 on duplicates.
    allow_overwrite: bool = True


class MasteringConfigValues(BaseModel):
    preset_id: str = "archival-45m-oklab-10bit"
    cinema_finish_preset: str = DEFAULT_CINEMA_FINISH_PRESET
    intelligence_level: Literal["off", "analytic_v1", "neural_3d_v2", "span_ultra"] = "analytic_v1"
    vsr_routing_mode: Literal["fixed_2_5x", "adaptive_2x_2_5x", "fixed_2_0x"] = "fixed_2_5x"
    cloud_provider: Literal["modal", "nebius_ondemand", "nebius_spot_capped"] = "modal"
    vae_decoder_backend: Literal["compiled_graph", "tensorrt_fp16"] = "compiled_graph"
    audio_profile: Literal["purista", "dsp_clasico", "hibrido_ia"] = "purista"
    temporal_policy: Literal["29.97p", "23.976p", "59.94p_hero_2x"] = "29.97p"
    enable_rife_vfi: bool = False
    vae_accel_mode: Literal["compiled_graph", "compiled", "eager"] = "eager"
    max_usd_cap: float = Field(default=10.0, gt=0.0)
    batch_name: str = "Concierto Master 10-bit"
    dispatch_cloud: bool = False


class MasteringConfigUpsertRequest(BaseModel):
    name: str = Field(default="", max_length=80)
    config: MasteringConfigValues = Field(default_factory=MasteringConfigValues)
    allow_overwrite: bool = True


class SubtitleRequest(BaseModel):
    language: str = Field(default="es", pattern=r"^(multi|[a-z]{2,3}(-[A-Za-z]{2,4})?)$")
    model: Literal["nova-3"] = "nova-3"
    formats: list[Literal["srt", "vtt"]] = Field(default_factory=lambda: ["srt", "vtt"], min_length=1, max_length=2)


class BatchEstimateRequest(BaseModel):
    cpu_offload_mode: Literal["local", "daytona"] = "local"
    routing_mode: Literal["modal_only", "multicloud"] = "modal_only"
    asset_ids: list[str] = Field(default_factory=list)
    preset_id: str = "archival-45m-oklab-10bit"
    temporal_policy: TemporalPolicy = TemporalPolicy.STANDARD_2997
    enable_rife_vfi: bool = False
    enable_rife: bool | None = None
    max_usd_cap: float = Field(default=10.0, gt=0.0)
    max_daily_usd: float | None = Field(default=None, gt=0.0)
    current_volume_gib: float = Field(default=0.0, ge=0.0)
    budget_override_ack: StrictBool = False
    cinema_finish_preset: str = DEFAULT_CINEMA_FINISH_PRESET
    cinema_finish_overrides: dict[str, Any] | None = None
    intelligence_level: Literal["off", "analytic_v1", "neural_3d_v2", "span_ultra"] | None = None
    audio_profile: Literal["purista", "dsp_clasico", "hibrido_ia"] = "purista"
    deliverables: list[Literal["mkv_flac", "mp4_aac"]] = Field(
        default_factory=lambda: ["mkv_flac", "mp4_aac"]
    )
    vsr_routing_mode: Literal["fixed_2_5x", "adaptive_2x_2_5x", "fixed_2_0x"] = "fixed_2_5x"
    vae_accel_mode: Literal["compiled_graph", "compiled", "eager"] = "eager"
    cloud_provider: Literal["modal", "nebius_ondemand", "nebius_spot_capped"] = "modal"
    vae_decoder_backend: Literal["compiled_graph", "tensorrt_fp16"] = "compiled_graph"


class BatchCreateRequest(BatchEstimateRequest):
    name: str = ""
    dispatch_cloud: bool = False
    dispatch_modal: bool | None = None
    canary_start_sec: float = Field(default=0.0, ge=0.0)


class AudioOnlyRemuxRequest(BaseModel):
    asset_ids: list[str] = Field(default_factory=list)
    audio_profile: Literal["purista", "dsp_clasico", "hibrido_ia"] = "purista"
    deliverables: list[Literal["mkv_flac", "mp4_aac"]] = Field(
        default_factory=lambda: ["mkv_flac", "mp4_aac"]
    )
    name: str = ""


class ProviderUpdate(BaseModel, extra="forbid", allow_inf_nan=False):
    enabled: StrictBool = False
    credits_total_usd: float = Field(default=0, ge=0)
    hard_cap_usd: float = Field(default=0, ge=0)
    expires_at: AwareDatetime | None = None
    max_concurrency: int = Field(default=1, gt=0, le=2**63 - 1, strict=True)
    priority_override: int | None = Field(default=None, ge=-(2**63), le=2**63 - 1, strict=True)


class VaultUpdateRequest(BaseModel):
    LIGHTNING_USER_ID: str | None = None
    LIGHTNING_API_KEY: str | None = None
    UPCLOUD_S3_ACCESS_KEY_ID: str | None = None
    UPCLOUD_S3_SECRET_ACCESS_KEY: str | None = None
    CEREBRIUM_SERVICE_ACCOUNT_TOKEN: str | None = None
    CEREBRIUM_API_KEY: str | None = None
    DAYTONA_API_KEY: str | None = None
    DEEPGRAM_API_KEY: str | None = None
    MODAL_TOKEN_ID: str | None = None
    MODAL_TOKEN_SECRET: str | None = None
    HF_TOKEN: str | None = None
    RUNPOD_API_KEY: str | None = None
    NEBIUS_API_KEY: str | None = None
    NEBIUS_PROJECT_ID: str | None = None
    R2_ACCOUNT_ID: str | None = None
    R2_ACCESS_KEY_ID: str | None = None
    R2_SECRET_ACCESS_KEY: str | None = None
    R2_BUCKET: str | None = None


class VaultTestModalRequest(BaseModel):
    token_id: str | None = None
    token_secret: str | None = None


class MpvControlRequest(BaseModel):
    action: Literal["open", "seek", "pause", "status"]
    pts_s: float | None = Field(default=None, ge=0.0)


# ---------------------------------------------------------------------------
# Code Fingerprint & FastAPI App Factory
# ---------------------------------------------------------------------------


def compute_studio_code_fingerprint(repo_root: Path | None = None) -> str:
    """Fingerprint the deployed source content independently of Git metadata."""
    root = repo_root or Path(__file__).resolve().parents[2]
    paths = (
        "core/vsr_cloud/modal_app.py", "core/vsr_cloud/versions.lock.json",
        "apps/api/main.py", "apps/api/services/modal_orchestrator.py",
    )
    hasher = hashlib.sha256()
    for rel in paths:
        fpath = root / rel
        hasher.update(rel.encode("utf-8"))
        hasher.update(fpath.read_bytes().replace(b"\r\n", b"\n") if fpath.is_file() else b"<missing>")
    return f"source-v1:{hasher.hexdigest()[:24]}"


def create_app(
    settings: StudioSettings | None = None,
    *,
    orchestrator_kwargs: dict[str, Any] | None = None,
    drive_service_kwargs: dict[str, Any] | None = None,
    code_fingerprint: str | None = None,
    premaster_runner_cb: Any | None = None,
) -> FastAPI:
    """Create configured FastAPI app bound to local SQLite WAL, DPAPI Vault, and WS Hub."""
    cfg = settings or StudioSettings()
    logger = configure_studio_logging()
    started_at = time.monotonic()

    db = StudioDatabase(cfg.resolved_db_path)
    vault = CredentialVault(cfg.resolved_vault_path)
    ws_hub = StudioWebSocketHub(db)
    orchestrator = ModalOrchestrator(
        db=db,
        vault=vault,
        ws_hub=ws_hub,
        app_name=cfg.modal_app_name,
        output_dir=cfg.resolved_outputs_dir,
        **(orchestrator_kwargs or {}),
    )
    drive_service = GDriveRcloneService(
        db=db,
        ws_hub=ws_hub,
        staging_dir=cfg.resolved_staging_dir,
        **(drive_service_kwargs or {}),
    )
    qa_runner = QALabRunner()
    frame_extractor = FrameExtractor()
    preview_compute_lock = threading.Lock()
    mpv_controller = MpvIpcController(configured_mpv_path=db.get_setting("mpv_path", ""))
    premaster_jobs: dict[str, dict[str, Any]] = {}
    premaster_tasks: dict[str, asyncio.Task[Any]] = {}
    premaster_cancel_events: dict[str, threading.Event] = {}

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        current_fp = code_fingerprint or compute_studio_code_fingerprint()
        stored_fp = db.get_setting("code_fingerprint", "")
        # Legacy Git-based fingerprints are migrated without disrupting a running batch.
        legacy_fingerprint = current_fp.startswith("source-v1:") and not stored_fp.startswith("source-v1:")
        if stored_fp and not legacy_fingerprint and stored_fp != current_fp:
            await orchestrator.stop_and_drain_all_queues(
                "actualizacion de version / reinicio limpio"
            )
        db.set_setting("code_fingerprint", current_fp)
        orchestrator.start_watchers_for_running_batches()
        try:
            yield
        finally:
            for ev in premaster_cancel_events.values():
                ev.set()
            if premaster_tasks:
                await asyncio.gather(*list(premaster_tasks.values()), return_exceptions=True)
            await orchestrator.stop_all_watchers()
            await orchestrator.stop_studio_op_tasks()
            frame_extractor.close()
            mpv_controller.close()

    app = FastAPI(
        title="Concert Remaster Studio v2.0",
        version="2.0.0",
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.db = db
    app.state.vault = vault
    app.state.ws_hub = ws_hub
    app.state.orchestrator = orchestrator
    app.state.drive_service = drive_service
    app.state.qa_runner = qa_runner
    app.state.frame_extractor = frame_extractor
    app.state.mpv_controller = mpv_controller
    app.state.started_at = started_at
    session_token_bytes = cfg.session_token.encode("utf-8")

    def valid_session(token: str) -> bool:
        return bool(token) and secrets.compare_digest(token.encode("utf-8"), session_token_bytes)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        if request.url.path.startswith(("/api/vault/", "/api/cloud/providers")):
            return JSONResponse(status_code=422, content={"detail": "Formato de credenciales invalido."})
        return await request_validation_exception_handler(request, exc)

    # Mandatory CSRF / Local Session Gate on every /api/* endpoint (ADR-07)
    @app.middleware("http")
    async def enforce_studio_session(request: Request, call_next: Any) -> Any:
        if request.url.path.startswith("/api/"):
            header_token = request.headers.get("X-Studio-Session", "")
            if not valid_session(header_token):
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Acceso denegado: cabecera X-Studio-Session invalida."},
                )
        return await call_next(request)

    # ------------------------------------------------------------------
    # Health & System
    # ------------------------------------------------------------------

    @app.get("/api/health")
    async def get_health() -> dict[str, Any]:
        tools = await asyncio.to_thread(detect_ingest_tools)
        return {
            "status": "ok",
            "service": "concert-remaster-studio",
            "version": "2.0.0",
            "db_mode": db.get_journal_mode(),
            "db_path": str(db.db_path),
            "kill_switch_frozen": db.is_kill_switch_frozen(),
            "uptime_s": round(time.monotonic() - started_at, 3),
            "tools": tools,
        }

    # ------------------------------------------------------------------
    # Native Windows File/Folder Picker (STA Micro-Subprocess)
    # ------------------------------------------------------------------

    @app.post("/api/fs/pick", response_model=PickerResult)
    async def post_fs_pick(body: PickRequest) -> PickerResult:
        try:
            return await pick_local_paths(mode=body.mode, title=body.title)
        except Exception as exc:
            logger.error("Fallo en selector nativo: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/fs/reveal")
    async def post_fs_reveal(body: RevealPathRequest) -> dict[str, Any]:
        """Open Windows Explorer strictly inside ``outputs_dir`` or ``staging_dir``."""
        target = Path(body.path).resolve()
        allowed_roots = (
            cfg.resolved_outputs_dir.resolve(),
            cfg.resolved_staging_dir.resolve(),
        )
        if not any(target == root or root in target.parents for root in allowed_roots):
            raise HTTPException(
                status_code=403,
                detail="Ruta fuera de directorios permitidos (outputs / staging).",
            )
        if not target.exists():
            raise HTTPException(status_code=404, detail="Archivo o carpeta no encontrado.")

        if sys.platform == "win32":
            if target.is_file():
                subprocess.Popen(
                    ["explorer.exe", f"/select,{target}"],
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            else:
                subprocess.Popen(
                    ["explorer.exe", str(target)],
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
        return {"revealed": True, "path": str(target)}

    # ------------------------------------------------------------------
    # Media Library (ffprobe + Local AI Traffic Light)
    # ------------------------------------------------------------------

    @app.post("/api/library/scan", response_model=list[MediaAssetRecord])
    async def post_library_scan(body: LibraryScanRequest) -> list[MediaAssetRecord]:
        if not body.paths:
            raise HTTPException(status_code=400, detail="Debe indicar al menos una ruta local.")
        assets = scan_and_persist_assets(db, body.paths)
        await ws_hub.emit_log(
            "STAGE-1",
            f"Escaneo de biblioteca completado: {len(assets)} activos registrados.",
        )
        return assets

    @app.get("/api/library/assets", response_model=list[MediaAssetRecord])
    async def get_library_assets() -> list[MediaAssetRecord]:
        return list_persisted_assets(db)

    def _load_asset_row(asset_id: str) -> dict[str, Any]:
        with db.read_conn() as conn:
            row = conn.execute(
                """
                SELECT id, file_path, filename, source_type, staged_local_path
                FROM media_assets
                WHERE id = ?
                """,
                (asset_id,),
            ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Activo no encontrado: {asset_id}")
        return dict(row)

    @app.post("/api/library/assets/{asset_id}/probe-cadence")
    async def post_asset_probe_cadence(
        asset_id: str,
        body: ProbeCadenceRequest | None = None,
    ) -> dict[str, Any]:
        """Run ADR-04 3-layer forensic cadence probe, persist semaphore/plan, and return PremasterPlan."""
        rec = _load_asset_row(asset_id)
        req = body or ProbeCadenceRequest()
        is_staged = rec.get("source_type") == "GDRIVE_RCLONE" and bool(rec.get("staged_local_path"))
        target_path = Path(str(rec["staged_local_path"] if is_staged else rec["file_path"]))

        plan = await asyncio.to_thread(
            probe_cadence,
            target_path,
            hero_2x_mode=req.hero_2x_mode,
            mode_override=req.mode_override,
            run_layer2=True,
            run_layer3=True,
            enable_composite_restore=req.enable_composite_restore,
            enable_bbmod=req.enable_bbmod,
            is_staged_local=is_staged,
        )
        plans_dir = cfg.resolved_staging_dir / "premaster_plans"
        plan_dest = plans_dir / f"{asset_id}_premaster_plan.json"
        await asyncio.to_thread(write_premaster_plan_json, plan_dest, plan)

        with db.write_tx() as conn:
            conn.execute(
                """
                UPDATE media_assets
                SET ai_traffic_light = ?, ai_notes = ?, cadence_type = ?, cadence_label = ?,
                    premaster_plan_path = ?, post_seedvr2_unpad_json = ?, scanned_at = ?
                WHERE id = ?
                """,
                (
                    plan.ai_traffic_light,
                    plan.ai_notes,
                    plan.cadence_type,
                    plan.cadence_label,
                    str(plan_dest),
                    json.dumps(plan.geometry.post_seedvr2_unpad.model_dump(), ensure_ascii=False),
                    utc_now_iso(),
                    asset_id,
                ),
            )
        await ws_hub.emit_log(
            "STAGE-1",
            f"Diagnostico forense ADR-04 [{plan.ai_readiness}] para {rec['filename']}: {plan.cadence_label}.",
        )
        return {
            "asset_id": asset_id,
            "plan_path": str(plan_dest),
            "plan": plan.model_dump(),
        }

    @app.post("/api/library/assets/{asset_id}/premaster")
    async def post_asset_premaster(
        asset_id: str,
        body: PremasterStartRequest | None = None,
    ) -> dict[str, Any]:
        """Run ``core/ingest_premaster/runner.py`` in background, emitting WS progress and registering GREEN premaster."""
        rec = _load_asset_row(asset_id)
        req = body or PremasterStartRequest()
        is_staged = rec.get("source_type") == "GDRIVE_RCLONE" and bool(rec.get("staged_local_path"))
        src_path = Path(str(rec["staged_local_path"] if is_staged else rec["file_path"]))
        if not src_path.is_file():
            raise HTTPException(
                status_code=400,
                detail="El archivo origen no existe localmente; copia o descarga a SSD primero.",
            )

        if any(job["asset_id"] == asset_id and jid in premaster_tasks for jid, job in premaster_jobs.items()):
            raise HTTPException(status_code=409, detail="Ya hay un premaster en curso para este archivo.")
        job_id = f"pm_{uuid.uuid4().hex[:10]}"
        out_dir = cfg.resolved_outputs_dir / "premasters" / asset_id
        cancel_ev = threading.Event()
        premaster_cancel_events[job_id] = cancel_ev

        job_state: dict[str, Any] = {
            "job_id": job_id,
            "asset_id": asset_id,
            "filename": str(rec["filename"]),
            "mode": req.mode,
            "codec": req.codec,
            "status": "running",
            "percent": 5,
            "stage": "starting",
            "message": f"Iniciando premaster 10-bit ADR-04 ({req.mode})...",
            "premaster_asset_id": None,
            "premaster_path": None,
            "plan_path": None,
            "post_seedvr2_unpad": None,
            "error": None,
        }
        premaster_jobs[job_id] = job_state
        loop = asyncio.get_running_loop()

        def _on_progress(stage: str, pct: int, msg: str) -> None:
            def publish() -> None:
                if job_state["status"] != "running" or cancel_ev.is_set():
                    return
                job_state.update(stage=stage, percent=int(pct), message=msg)
                asyncio.create_task(ws_hub.emit("premaster.progress", dict(job_state), tag="STAGE-1"))

            loop.call_soon_threadsafe(publish)

        encode_cfg = PremasterEncodeConfig(
            codec=req.codec,
            crf=req.crf,
            mode_override=req.mode,
            hero_2x_mode=(req.mode == "hero_5994p"),
            enable_composite_restore=req.enable_composite_restore,
            enable_bbmod=req.enable_bbmod,
        )

        async def _execute_job() -> None:
            try:
                if premaster_runner_cb is not None:
                    plan, handoff = await asyncio.to_thread(
                        premaster_runner_cb,
                        src_path,
                        out_dir,
                        encode_cfg,
                        cancel_ev,
                        _on_progress,
                    )
                else:
                    plan, handoff = await asyncio.to_thread(
                        run_premaster_pipeline,
                        src_path,
                        out_dir,
                        encode_cfg=encode_cfg,
                        cancel_event=cancel_ev,
                        progress_cb=_on_progress,
                    )

                if cancel_ev.is_set():
                    raise RuntimeError("Premaster cancelado.")
                if not handoff.verified:
                    raise RuntimeError("El premaster no supero la verificacion.")
                pm_path = Path(handoff.premaster_path)
                unpad_dict = handoff.post_seedvr2_unpad.model_dump()
                if pm_path.is_file():
                    probed = await asyncio.to_thread(
                        probe_media_file,
                        pm_path,
                        run_layer2=False,
                        run_layer3=False,
                        is_staged_local=True,
                        premaster_plan_path=handoff.plan_path,
                        post_seedvr2_unpad=unpad_dict,
                    )
                    pm_rec = probed.model_copy(
                        update={
                            "width": handoff.width or probed.width,
                            "height": handoff.height or probed.height,
                            "total_frames": handoff.total_frames or probed.total_frames,
                            "segment_count_600f": (handoff.total_frames + 599) // 600 if handoff.total_frames else probed.segment_count_600f,
                            "sar": handoff.out_sar,
                            "dar": probed.dar,
                            "pix_fmt": handoff.pix_fmt or "yuv420p10le",
                            "ai_traffic_light": "VERDE",
                            "ai_readiness": "GREEN",
                            "ai_notes": (
                                f"Premaster 10-bit ADR-04 verificado ({handoff.width}x{handoff.height} "
                                f"BT.709 {handoff.fps}, unpad={unpad_dict}). Listo para SeedVR2."
                            ),
                            "cadence_type": (
                                "progressive_23976"
                                if handoff.fps == "24000/1001"
                                else "progressive_2997"
                            ),
                            "cadence_label": (
                                "23.976p (IVTC -20%)"
                                if handoff.fps == "24000/1001"
                                else ("59.94p Hero" if handoff.fps == "60000/1001" else "29.97p")
                            ),
                            "premaster_plan_path": handoff.plan_path,
                            "post_seedvr2_unpad": unpad_dict,
                        }
                    )
                else:
                    fps_parts = handoff.fps.split("/")
                    f_num = int(fps_parts[0]) if len(fps_parts) == 2 else 30000
                    f_den = int(fps_parts[1]) if len(fps_parts) == 2 else 1001
                    pm_rec = MediaAssetRecord(
                        id=f"ast_pm_{uuid.uuid4().hex[:12]}",
                        file_path=str(pm_path),
                        filename=pm_path.name,
                        duration_s=plan.layer1.duration_s,
                        width=handoff.width,
                        height=handoff.height,
                        fps_num=f_num,
                        fps_den=f_den,
                        fps_display=handoff.fps,
                        sar=handoff.out_sar,
                        dar=handoff.out_dar,
                        pix_fmt=handoff.pix_fmt,
                        codec_name="h264",
                        audio_codec="pcm_s24le",
                        audio_channels=2,
                        total_frames=max(1, plan.layer1.total_frames),
                        segment_count_600f=max(1, (plan.layer1.total_frames + 599) // 600),
                        ai_traffic_light="VERDE",
                        ai_readiness="GREEN",
                        ai_notes="Premaster 10-bit ADR-04 verificado. Listo para SeedVR2.",
                        cadence_type="progressive_23976" if f_num == 24000 else "progressive_2997",
                        cadence_label="23.976p (IVTC -20%)" if f_num == 24000 else "29.97p",
                        premaster_plan_path=handoff.plan_path,
                        post_seedvr2_unpad=unpad_dict,
                        scanned_at=utc_now_iso(),
                    )
                upsert_media_asset_record(db, pm_rec)

                job_state.update(
                    {
                        "status": "done",
                        "percent": 100,
                        "stage": "done",
                        "message": f"Premaster 10-bit registrado en Biblioteca: {pm_rec.filename}",
                        "premaster_asset_id": pm_rec.id,
                        "premaster_path": pm_rec.file_path,
                        "plan_path": handoff.plan_path,
                        "post_seedvr2_unpad": unpad_dict,
                    }
                )
                await ws_hub.emit("premaster.progress", dict(job_state), tag="STAGE-1")
                await ws_hub.emit_log("STAGE-1", job_state["message"])
            except Exception as exc:
                cancelled = cancel_ev.is_set()
                status = "cancelled" if cancelled else "failed"
                job_state.update(
                    {
                        "status": status,
                        "stage": status,
                        "error": None if cancelled else str(exc),
                        "message": "Premaster cancelado." if cancelled else f"Premaster fallido: {exc}",
                    }
                )
                await ws_hub.emit("premaster.progress", dict(job_state), tag="STAGE-1")
                await ws_hub.emit_log("STAGE-1", job_state["message"], level="ERROR")
            finally:
                premaster_cancel_events.pop(job_id, None)
                premaster_tasks.pop(job_id, None)

        task = asyncio.create_task(_execute_job(), name=f"premaster-{job_id}")
        premaster_tasks[job_id] = task
        if req.wait:
            await task
        return dict(job_state)

    @app.get("/api/library/premaster/jobs/{job_id}")
    async def get_premaster_job(job_id: str) -> dict[str, Any]:
        job = premaster_jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Trabajo de premaster no encontrado: {job_id}")
        return dict(job)

    @app.post("/api/library/premaster/jobs/{job_id}/cancel")
    async def post_cancel_premaster_job(job_id: str) -> dict[str, Any]:
        job = premaster_jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Trabajo de premaster no encontrado: {job_id}")
        ev = premaster_cancel_events.get(job_id)
        if ev is not None and job["status"] == "running":
            ev.set()
            job["stage"] = "cancelling"
            job["message"] = "Cancelando premaster..."
        return dict(job)

    @app.delete("/api/library/assets/{asset_id}")
    async def delete_library_asset(asset_id: str) -> dict[str, Any]:
        deleted, conflict = db.delete_library_entry_safe(asset_id)
        if conflict is not None:
            raise HTTPException(status_code=409, detail=conflict)
        if not deleted:
            raise HTTPException(status_code=404, detail="Activo no encontrado.")
        return {"deleted": True, "asset_id": asset_id}

    def subtitle_song(song_id: str) -> dict[str, Any]:
        with db.read_conn() as conn:
            row = conn.execute(
                """SELECT output_mkv_path,output_mp4_path,subtitle_srt_path,
                subtitle_vtt_path,subtitle_metadata_json FROM songs WHERE id=?""",
                (song_id,),
            ).fetchone()
        if not row:
            raise HTTPException(404, "Canción no encontrada")
        return dict(row)

    @app.get("/api/songs/{song_id}/subtitles")
    def get_subtitles(song_id: str) -> dict[str, Any]:
        row = subtitle_song(song_id)
        metadata = json.loads(row["subtitle_metadata_json"] or "{}")
        paths = {fmt + "_path": row[f"subtitle_{fmt}_path"] for fmt in ("srt", "vtt")}
        files = [Path(p) for p in paths.values() if p]
        status = "ready" if files and all(p.is_file() for p in files) else "missing"
        return {**metadata, **paths, "song_id": song_id, "status": status}

    @app.post("/api/songs/{song_id}/subtitles")
    def post_subtitles(song_id: str, body: SubtitleRequest) -> dict[str, Any]:
        from core.audio_master.subtitles_deepgram import generate_subtitles

        row = subtitle_song(song_id)
        master = next(
            (
                Path(p)
                for p in (row["output_mkv_path"], row["output_mp4_path"])
                if p and Path(p).is_file()
            ),
            None,
        )
        if master is None:
            raise HTTPException(409, "No hay máster disponible")
        try:
            key = vault.get_provider_env("deepgram").get("DEEPGRAM_API_KEY", "")
            summary = generate_subtitles(
                master,
                db=db,
                api_key=key,
                song_id=song_id,
                language=body.language,
                formats=tuple(body.formats),
            )
        except ValueError:
            raise HTTPException(
                409, "Compruebe el saldo, la vigencia, la clave y el audio de Deepgram"
            ) from None
        except RuntimeError as exc:
            if str(exc).startswith("Falta deepgram-sdk"):
                raise HTTPException(
                    503, "Falta deepgram-sdk. Se requiere el extra deepgram."
                ) from None
            raise HTTPException(502, "No se pudo transcribir el audio") from None
        except Exception:
            raise HTTPException(502, "No se pudieron generar los subtítulos") from None
        with db.write_tx() as conn:
            conn.execute(
                """UPDATE songs SET subtitle_srt_path=?, subtitle_vtt_path=?,
                subtitle_metadata_json=?,updated_at=? WHERE id=?""",
                (
                    summary["srt_path"],
                    summary["vtt_path"],
                    json.dumps(summary),
                    utc_now_iso(),
                    song_id,
                ),
            )
        return get_subtitles(song_id)

    @app.delete("/api/library/songs/{song_id}")
    async def delete_library_song(song_id: str) -> dict[str, Any]:
        """Remove a song/asset from the SQLite library without deleting files on disk."""
        deleted, conflict = db.delete_library_entry_safe(song_id)
        if conflict is not None:
            raise HTTPException(status_code=409, detail=conflict)
        if not deleted:
            raise HTTPException(status_code=404, detail="Cancion o activo no encontrado en biblioteca.")
        return {"deleted": True, "song_id": song_id}

    @app.post("/api/library/clear")
    async def post_library_clear() -> dict[str, Any]:
        """Clear all library assets not referenced by active RUNNING/QUEUED batches (SQLite only)."""
        try:
            result = db.clear_inactive_library_assets()
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        await ws_hub.emit_log(
            "STAGE-1", f"Biblioteca depurada: {result['deleted_assets']} registros SQLite eliminados."
        )
        return {"cleared": True, **result}

    # ------------------------------------------------------------------
    # Google Drive Real-Time Connector (rclone)
    # ------------------------------------------------------------------

    @app.get("/api/drive/status", response_model=DriveStatusResponse)
    async def get_drive_status() -> DriveStatusResponse:
        return await asyncio.to_thread(drive_service.get_status)

    @app.get("/api/drive/browse", response_model=DriveBrowseResponse)
    async def get_drive_browse(path: str = Query(default="REMASTERS")) -> DriveBrowseResponse:
        try:
            return await asyncio.to_thread(drive_service.list_remote_files, path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/library/drive/stage", response_model=DriveStageResponse)
    async def post_library_drive_stage(body: DriveStageRequest) -> DriveStageResponse:
        if not body.remote_paths:
            raise HTTPException(
                status_code=400,
                detail="Debe seleccionar al menos un archivo de Google Drive.",
            )
        staged: list[MediaAssetRecord] = []
        failed: list[dict[str, str]] = []
        for remote_path in body.remote_paths:
            try:
                asset = await drive_service.stage_remote_file(remote_path)
                staged.append(asset)
            except Exception as exc:
                failed.append({"remote_path": remote_path, "error": str(exc)})
        return DriveStageResponse(staged_assets=staged, failed=failed)

    # ------------------------------------------------------------------
    # Presets (with Built-in Archival 45M + Canario 129f)
    # ------------------------------------------------------------------

    @app.get("/api/presets")
    async def get_presets() -> list[dict[str, Any]]:
        with db.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT id, name, description, is_builtin, config_json, created_at, updated_at
                FROM presets
                ORDER BY is_builtin DESC, name ASC
                """
            ).fetchall()
        return [
            {
                "id": str(r["id"]),
                "name": str(r["name"]),
                "description": str(r["description"]),
                "is_builtin": bool(r["is_builtin"]),
                "config": json.loads(r["config_json"]),
                "created_at": str(r["created_at"]),
                "updated_at": str(r["updated_at"]),
            }
            for r in rows
        ]

    @app.post("/api/presets", status_code=201)
    async def post_preset(body: PresetCreateRequest) -> dict[str, Any]:
        preset_id = f"prs_{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        with db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO presets (id, name, description, is_builtin, config_json, created_at, updated_at)
                VALUES (?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    preset_id,
                    body.name.strip(),
                    body.description.strip(),
                    json.dumps(body.config, ensure_ascii=False),
                    now,
                    now,
                ),
            )
        return {
            "id": preset_id,
            "name": body.name.strip(),
            "description": body.description.strip(),
            "is_builtin": False,
            "config": body.config,
            "created_at": now,
            "updated_at": now,
        }

    @app.get("/api/cinema-finish/presets")
    async def get_cinema_finish_presets() -> list[dict[str, Any]]:
        """Return the 5 closed ADR-08/ADR-09 factory presets plus all saved custom SQLite presets."""
        items: list[dict[str, Any]] = []
        for factory in list_smart_studio_presets():
            items.append(
                {
                    **factory,
                    "preset_id": None,
                    "name": factory["preset_name"],
                    "base_preset": factory["preset_name"],
                    "overrides": {},
                    "is_custom": False,
                }
            )
        for custom in db.list_custom_finish_presets():
            try:
                resolved = resolve_smart_cinema_config(
                    custom["base_preset"], custom["overrides"] or None
                ).to_dict()
            except ValueError:
                resolved = resolve_smart_cinema_config(DEFAULT_CINEMA_FINISH_PRESET).to_dict()
            items.append(
                {
                    **resolved,
                    "preset_name": custom["name"],
                    "preset_id": custom["preset_id"],
                    "name": custom["name"],
                    "base_preset": custom["base_preset"],
                    "overrides": custom["overrides"],
                    "is_custom": True,
                    "created_at": custom["created_at"],
                    "updated_at": custom["updated_at"],
                }
            )
        return items

    @app.post("/api/cinema-finish/presets")
    async def post_cinema_finish_preset(body: CustomFinishPresetUpsertRequest) -> JSONResponse:
        """Create or update a user custom Cinema Finish preset persisted in SQLite WAL."""
        clean_name = body.name.strip()
        if not clean_name:
            raise HTTPException(status_code=400, detail="El nombre del perfil no puede estar vacio.")
        try:
            resolve_smart_cinema_config(clean_name)
        except ValueError:
            pass
        else:
            raise HTTPException(
                status_code=400,
                detail="No se puede sobrescribir un perfil de fabrica; elige un nombre personalizado.",
            )
        limits = {
            "cas_sharpness": (0.0, 1.0),
            "soft_toe": (0.0, 0.02),
            "filmic_contrast": (0.5, 1.6),
            "temperature": (-1.0, 1.0),
            "oklab_vibrance": (-0.5, 0.6),
            "grain_strength_luma": (0.0, 0.05),
            "halation_strength": (0.0, 0.5),
            "lut_blend": (0.0, 1.0),
            "dehaze_strength": (0.0, 0.85),
            "glow_shield": (0.0, 1.0),
            "skin_recovery": (0.0, 0.75),
            "depth_sculpt": (0.0, 1.0),
        }
        if not body.allow_overwrite and db.get_custom_finish_preset(clean_name) is not None:
            raise HTTPException(
                status_code=409,
                detail=f"Ya existe un perfil personalizado llamado '{clean_name}'; elige otro nombre.",
            )
        valid_levels = ("off", "analytic_v1", "neural_3d_v2", "span_ultra")
        overrides: dict[str, Any] = {}
        for key, value in body.overrides.items():
            if value is None:
                continue
            if key == "intelligence_level":
                # Sent by the QA Lab and the Recipe form on every save (ADR-09); a valid string level.
                if value not in valid_levels:
                    raise HTTPException(
                        status_code=400,
                        detail=f"intelligence_level debe ser uno de: {', '.join(valid_levels)}.",
                    )
                overrides[key] = value
                continue
            if key not in limits:
                raise HTTPException(status_code=400, detail=f"Ajuste de perfil no admitido: {key}.")
            low, high = limits[key]
            if type(value) not in (int, float) or not low <= value <= high:
                raise HTTPException(status_code=400, detail=f"{key} debe estar entre {low} y {high}.")
            overrides[key] = float(value)

        # Duplicating a custom profile: base_preset may be a custom name/id -> flatten to factory base.
        base_name = body.base_preset
        parent = db.get_custom_finish_preset(base_name)
        if parent is not None:
            overrides = {**dict(parent.get("overrides") or {}), **overrides}
            base_name = str(parent["base_preset"])
        try:
            resolved_cfg = resolve_smart_cinema_config(base_name, overrides)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        record, created = db.upsert_custom_finish_preset(
            name=clean_name,
            base_preset=resolved_cfg.preset_name,
            overrides=overrides,
        )
        payload = {
            **resolved_cfg.to_dict(),
            "preset_name": record["name"],
            **record,
        }
        await ws_hub.emit_log(
            "SYSTEM",
            f"Perfil personalizado de Acabado Cine {'guardado' if created else 'actualizado'}: '{record['name']}' (base: {record['base_preset']}).",
        )
        return JSONResponse(status_code=201 if created else 200, content=payload)

    @app.delete("/api/cinema-finish/presets/{preset_id}")
    async def delete_cinema_finish_preset(preset_id: str) -> dict[str, Any]:
        """Delete a user-saved custom Cinema Finish preset from SQLite."""
        deleted = db.delete_custom_finish_preset(preset_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Perfil personalizado no encontrado.")
        return {"deleted": True, "preset_id": preset_id}

    # ------------------------------------------------------------------
    # Saved Mastering Configurations (RecipePanel full-state profiles)
    # ------------------------------------------------------------------

    @app.get("/api/mastering-configs")
    async def get_mastering_configs() -> list[dict[str, Any]]:
        """List all saved Mastering configurations persisted in SQLite WAL."""
        return db.list_mastering_configs()

    @app.post("/api/mastering-configs")
    async def post_mastering_config(body: MasteringConfigUpsertRequest) -> JSONResponse:
        """Create or update a named Mastering configuration in SQLite WAL."""
        clean_name = body.name.strip()
        if not clean_name:
            raise HTTPException(
                status_code=400, detail="El nombre de la configuracion no puede estar vacio."
            )
        if not body.allow_overwrite and db.get_mastering_config(clean_name) is not None:
            raise HTTPException(
                status_code=409,
                detail=f"Ya existe una configuracion guardada llamada '{clean_name}'; elige otro nombre.",
            )
        record, created = db.upsert_mastering_config(
            name=clean_name,
            config=body.config.model_dump(),
        )
        await ws_hub.emit_log(
            "SYSTEM",
            f"Configuracion de Masterizacion {'guardada' if created else 'actualizada'}: '{record['name']}'.",
        )
        return JSONResponse(status_code=201 if created else 200, content=record)

    @app.delete("/api/mastering-configs/{config_id}")
    async def delete_mastering_config(config_id: str) -> dict[str, Any]:
        """Delete a saved Mastering configuration from SQLite WAL."""
        deleted = db.delete_mastering_config(config_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Configuracion de Masterizacion no encontrada.")
        return {"deleted": True, "config_id": config_id}

    # ------------------------------------------------------------------
    # Batches & FinOps Pre-Calculator / Budget Guard (409 Conflict)
    # ------------------------------------------------------------------

    @app.post("/api/batches/estimate")
    async def post_batches_estimate(body: BatchEstimateRequest) -> dict[str, Any]:
        eff_rife = bool(body.enable_rife_vfi or body.enable_rife)
        try:
            return orchestrator.estimate_batch(
                body.asset_ids,
                preset_id=body.preset_id,
                temporal_policy=body.temporal_policy,
                enable_rife_vfi=eff_rife,
                max_usd_cap=body.max_usd_cap,
                max_daily_usd=body.max_daily_usd,
                current_volume_gib=body.current_volume_gib,
                budget_override_ack=body.budget_override_ack,
                cinema_finish_preset=body.cinema_finish_preset,
                cinema_finish_overrides=body.cinema_finish_overrides,
                intelligence_level=body.intelligence_level,
                audio_profile=body.audio_profile,
                deliverables=list(body.deliverables),
                routing_mode=body.routing_mode,
                cpu_offload_mode=body.cpu_offload_mode,
                vsr_routing_mode=body.vsr_routing_mode,
                vae_accel_mode=body.vae_accel_mode,
                cloud_provider=body.cloud_provider,
                vae_decoder_backend=body.vae_decoder_backend,
            )
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/batches")
    async def post_batches(body: BatchCreateRequest) -> JSONResponse:
        eff_rife = bool(body.enable_rife_vfi or body.enable_rife)
        try:
            status_code, payload = await orchestrator.create_and_launch_batch(
                name=body.name,
                asset_ids=body.asset_ids,
                preset_id=body.preset_id,
                temporal_policy=body.temporal_policy,
                enable_rife_vfi=eff_rife,
                max_usd_cap=body.max_usd_cap,
                max_daily_usd=body.max_daily_usd,
                current_volume_gib=body.current_volume_gib,
                budget_override_ack=body.budget_override_ack,
                dispatch_cloud=(body.dispatch_cloud or bool(body.dispatch_modal)),
                canary_start_sec=body.canary_start_sec,
                cinema_finish_preset=body.cinema_finish_preset,
                cinema_finish_overrides=body.cinema_finish_overrides,
                intelligence_level=body.intelligence_level,
                audio_profile=body.audio_profile,
                deliverables=list(body.deliverables),
                routing_mode=body.routing_mode,
                cpu_offload_mode=body.cpu_offload_mode,
                vsr_routing_mode=body.vsr_routing_mode,
                vae_accel_mode=body.vae_accel_mode,
                cloud_provider=body.cloud_provider,
                vae_decoder_backend=body.vae_decoder_backend,
            )
            return JSONResponse(status_code=status_code, content=payload)
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/batches/audio-only-remux")
    async def post_batches_audio_only_remux(body: AudioOnlyRemuxRequest) -> dict[str, Any]:
        """Run local ADR-05 audio mastering + dual remux + GCC-PHAT sync ($0.00 Modal cost)."""
        try:
            return await orchestrator.run_audio_only_remux_batch(
                asset_ids=body.asset_ids,
                audio_profile=body.audio_profile,
                deliverables=list(body.deliverables),
                name=body.name,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ValueError, KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Error en Solo Audio + Remux: {exc}") from exc

    @app.get("/api/batches")
    async def get_batches() -> list[dict[str, Any]]:
        return orchestrator.list_batches()

    @app.post("/api/batches/clear-history")
    async def post_batches_clear_history() -> dict[str, Any]:
        """Purge all non-active batches (done/failed/cancelled/frozen) from SQLite history."""
        try:
            result = db.clear_inactive_batches()
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        frame_extractor.clear_cache()
        await ws_hub.emit_log("SYSTEM", f"Historial purgado: {result['deleted_batches']} lotes eliminados.")
        return {"cleared": True, **result}

    @app.post("/api/batches/clear-stuck")
    async def post_batches_clear_stuck() -> dict[str, Any]:
        """Cancel and purge stuck ``queued``/``running`` batches with zero live Modal containers + history."""
        result = await orchestrator.clear_stuck_batches()
        frame_extractor.clear_cache()
        return result

    @app.post("/api/batches/{batch_id}/cancel")
    async def post_batch_cancel(batch_id: str) -> dict[str, Any]:
        """Cancel local upload/watcher tasks and any live Modal calls for ``batch_id``."""
        try:
            return await orchestrator.cancel_batch(batch_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/batches/{batch_id}")
    async def delete_batch(
        batch_id: str,
        force: bool = Query(default=False),
    ) -> dict[str, Any]:
        """Delete a batch from SQLite queue/history (409 if active unless ``force=true``)."""
        if force:
            try:
                res = await orchestrator.force_delete_batch(batch_id)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            frame_extractor.clear_cache()
            return res

        deleted, conflict = db.delete_batch_safe(batch_id, force=False)
        if conflict is not None:
            raise HTTPException(status_code=409, detail=conflict)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Lote no encontrado: {batch_id}")
        await ws_hub.emit_log("SYSTEM", f"Lote eliminado del historial local: {batch_id}.")
        return {"deleted": True, "batch_id": batch_id}

    @app.post("/api/monitor/logs/clear")
    async def post_monitor_logs_clear() -> dict[str, Any]:
        """Clear historical console events in SQLite ``app_events`` and notify clients via WebSocket."""
        deleted_events = db.clear_app_events()
        await ws_hub.emit(
            "console.cleared",
            {"deleted_events": deleted_events},
            tag="SYSTEM",
        )
        return {"cleared": True, "deleted_events": deleted_events}

    @app.get("/api/batches/{batch_id}")
    async def get_batch(batch_id: str) -> dict[str, Any]:
        try:
            return orchestrator.get_batch_detail(batch_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/batches/{batch_id}/resume")
    async def post_batch_resume(batch_id: str) -> dict[str, Any]:
        if db.is_kill_switch_frozen():
            raise HTTPException(
                status_code=409,
                detail="No se puede reanudar mientras Kill-Switch mantiene la cola congelada.",
            )
        try:
            report = await orchestrator.resume_batch(batch_id)
            return report.model_dump()
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except RuntimeError:
            raise HTTPException(status_code=502, detail="No se pudo reanudar el lote en Modal.") from None
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/batches/{batch_id}/retry")
    async def post_batch_retry(batch_id: str) -> dict[str, Any]:
        if db.is_kill_switch_frozen():
            raise HTTPException(
                status_code=409,
                detail="No se puede reintentar mientras Kill-Switch mantiene la cola congelada.",
            )
        try:
            return await orchestrator.retry_batch(batch_id)
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from None
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Cloud Status, Redeploy & 4-Stage Kill-Switch
    # ------------------------------------------------------------------

    @app.get("/api/cloud/providers")
    def get_cloud_providers() -> list[dict[str, Any]]:
        configured = vault.configured_providers()
        now = datetime.now(UTC)
        rows = db.list_cloud_providers()
        for row in rows:
            row.pop("config_json")
            expiry = datetime.fromisoformat(row["expires_at"]) if row["expires_at"] else None
            row["days_to_expiration"] = ceil((expiry - now).total_seconds() / 86400) if expiry else None
            row["expired"] = bool(expiry and expiry <= now)
            row["credits_remaining_usd"] = max(0, row["credits_total_usd"] - row["credits_used_usd"])
            row["configured"] = configured.get(row["provider_id"], False)
        return rows

    @app.put("/api/cloud/providers/{provider_id}")
    def put_cloud_provider(provider_id: str, body: ProviderUpdate) -> dict[str, Any]:
        if provider_id not in {"modal", "lightning", "cerebrium", "daytona", "deepgram"}:
            raise HTTPException(422, "Proveedor desconocido")
        db.upsert_cloud_provider(provider_id, **body.model_dump(mode="json", exclude_unset=True))
        return next(row for row in get_cloud_providers() if row["provider_id"] == provider_id)

    @app.get("/api/cloud/status")
    async def get_cloud_status(live: bool = Query(default=False)) -> dict[str, Any]:
        return orchestrator.get_cloud_status(query_live_cli=live).model_dump()

    @app.get("/api/studio/state")
    async def get_studio_state() -> dict[str, Any]:
        """Consolidated live studio summary including real daily spend from ``cost_ledger``."""
        cloud = orchestrator.get_cloud_status(query_live_cli=False).model_dump()
        batches = orchestrator.list_batches()
        active_cnt = sum(
            1 for b in batches if str(b.get("status", "")).lower() in ("running", "queued", "resuming")
        )
        return {
            "spent_today_usd": cloud["spent_today_usd"],
            "max_daily_usd": cloud["max_daily_usd"],
            "kill_switch_frozen": cloud["kill_switch_frozen"],
            "live_containers": cloud["live_containers"],
            "batches_count": len(batches),
            "active_batches_count": active_cnt,
            "cloud": cloud,
            "ops": orchestrator.get_studio_ops_status(),
        }

    @app.get("/api/studio/ops-status")
    async def get_studio_ops_status() -> dict[str, Any]:
        """Return latest background status for redeploy, weight sync, and GPU smoke test."""
        return orchestrator.get_studio_ops_status()

    @app.post("/api/studio/sync-weights")
    async def post_studio_sync_weights(wait: bool = Query(default=False)) -> dict[str, Any]:
        """Trigger ``stage0_sync_weights`` in background streaming live progress via WebSocket."""
        try:
            return await orchestrator.start_sync_weights(wait=wait)
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from None

    @app.post("/api/studio/gpu-smoke-test")
    async def post_studio_gpu_smoke_test(
        wait: bool = Query(default=False),
        frames: int = Query(default=8, ge=4, le=16),
        height: int = Query(default=240, ge=64, le=512),
        width: int = Query(default=320, ge=64, le=512),
    ) -> dict[str, Any]:
        """Trigger 10s (~$0.01) real-GPU preflight across all 5 Blackwell engines in background."""
        try:
            return await orchestrator.start_gpu_smoke_test(
                frames=frames,
                height=height,
                width=width,
                wait=wait,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from None

    @app.post("/api/studio/redeploy-modal")
    async def post_studio_redeploy_modal(wait: bool = Query(default=False)) -> dict[str, Any]:
        """Drain active queues and redeploy Modal app streaming live lines to Telemetry WS."""
        try:
            return await orchestrator.start_redeploy_modal_background(
                reason="actualizacion/redespliegue",
                wait=wait,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from None

    @app.post("/api/cloud/redeploy")
    async def post_cloud_redeploy() -> dict[str, Any]:
        """Drain active queues cleanly and redeploy ``core/vsr_cloud/modal_app.py``."""
        try:
            return await orchestrator.redeploy_modal_app(reason="actualizacion/redespliegue")
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from None

    @app.post("/api/cloud/kill-switch")
    async def post_cloud_kill_switch() -> dict[str, Any]:
        report = await orchestrator.trigger_kill_switch()
        return report.model_dump()

    @app.post("/api/cloud/kill-switch/reset")
    async def post_cloud_kill_switch_reset() -> dict[str, Any]:
        if db.is_kill_switch_frozen() and (
            orchestrator.poll_live_container_count() != 0
            or not await asyncio.to_thread(orchestrator.external_workers_idle)
        ):
            raise HTTPException(
                status_code=409,
                detail="La cola sigue congelada hasta verificar cero contenedores activos.",
            )
        db.set_kill_switch_frozen(False)
        await ws_hub.emit_log(
            "KILLSWITCH",
            "Cola local descongelada manualmente por el operador.",
        )
        await ws_hub.emit(
            "gpu.slots",
            {"slots": [s.model_dump() for s in orchestrator.get_gpu_slots()]},
            tag="KILLSWITCH",
        )
        return {"kill_switch_frozen": False}

    # ------------------------------------------------------------------
    # Automated QA Lab & Dual-Path A/B Viewer (ADR-06 / ADR-07)
    # ------------------------------------------------------------------

    def _load_song_qa_context(song_id: str, *, require_master: bool = True) -> dict[str, Any]:
        with db.read_conn() as conn:
            row = conn.execute(
                """
                SELECT s.id, s.batch_id, s.asset_id, s.status, s.temporal_policy,
                       s.enable_rife_vfi, s.estimated_usd, s.actual_usd,
                       s.output_mkv_path, s.output_mp4_path, s.canary_start_sec,
                       s.qa_report_path, s.telemetry_json,
                       b.name AS batch_name, b.preset_id,
                       b.actual_usd AS batch_actual_usd,
                       b.cinema_finish_preset, b.cinema_finish_base_preset,
                       (SELECT COUNT(*) FROM songs s2 WHERE s2.batch_id = s.batch_id) AS batch_song_count,
                       a.filename, a.file_path, a.staged_local_path, a.source_type,
                       a.sar, a.dar, a.total_frames, a.width AS src_width, a.height AS src_height
                FROM songs s
                JOIN batches b ON b.id = s.batch_id
                LEFT JOIN media_assets a ON a.id = s.asset_id
                WHERE s.id = ?
                """,
                (song_id,),
            ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Cancion no encontrada: {song_id}")

        rec = dict(row)
        raw_master = rec.get("output_mp4_path") or rec.get("output_mkv_path") or ""
        master_path = Path(str(raw_master)) if raw_master else None
        if master_path is not None and not master_path.is_file():
            master_path = None
        if require_master and master_path is None:
            raise HTTPException(
                status_code=404,
                detail="La cancion aun no cuenta con un archivo Master en disco.",
            )

        premaster_path: Path | None = None
        if rec.get("source_type") == "GDRIVE_RCLONE" and rec.get("staged_local_path"):
            cand = Path(str(rec["staged_local_path"]))
            if cand.is_file():
                premaster_path = cand
        if premaster_path is None and rec.get("file_path"):
            cand = Path(str(rec["file_path"]))
            if cand.is_file():
                premaster_path = cand

        if not require_master and master_path is None and premaster_path is None:
            raise HTTPException(
                status_code=404,
                detail="No se encontro ni Master ni Premaster local para vista previa.",
            )

        telemetry: dict[str, Any] = {}
        with contextlib.suppress(Exception):
            loaded_tel = json.loads(str(rec.get("telemetry_json") or "{}"))
            if isinstance(loaded_tel, dict):
                telemetry = loaded_tel
        song_actual_usd = float(rec.get("actual_usd") or 0.0)
        batch_actual_usd = float(rec.get("batch_actual_usd") or 0.0)
        batch_song_cnt = int(rec.get("batch_song_count") or 1)
        effective_actual_usd = (
            song_actual_usd
            if song_actual_usd > 0.0
            else (batch_actual_usd if batch_song_cnt == 1 else song_actual_usd)
        )
        if effective_actual_usd > 0.0 or "actual_usd" not in telemetry:
            telemetry["actual_usd"] = round(effective_actual_usd, 6)
        telemetry["batch_actual_usd"] = round(batch_actual_usd, 6)
        telemetry.setdefault("estimated_usd", float(rec.get("estimated_usd") or 0.0))
        telemetry.setdefault("batch_name", str(rec.get("batch_name") or ""))
        telemetry.setdefault("preset_id", str(rec.get("preset_id") or ""))
        finish_profile = str(rec.get("cinema_finish_preset") or "").strip()
        if finish_profile:
            telemetry.setdefault("cinema_finish_preset", finish_profile)
            telemetry.setdefault("cinema_finish_profile_name", finish_profile)
        finish_base = str(rec.get("cinema_finish_base_preset") or "").strip()
        if finish_base:
            telemetry.setdefault("cinema_finish_base_preset", finish_base)
        fallback_name = master_path.name if master_path else (premaster_path.name if premaster_path else song_id)
        telemetry.setdefault("filename", str(rec.get("filename") or fallback_name))

        is_canary = str(rec.get("preset_id") or "") == "canary-129f"
        rife_enabled = int(rec.get("enable_rife_vfi") or 0) == 1
        expected_frames: int | None = (258 if rife_enabled else 129) if is_canary else (
            int(rec["total_frames"]) if int(rec.get("total_frames") or 0) > 0 else None
        )
        if not is_canary and expected_frames and rife_enabled:
            expected_frames = expected_frames * 2

        return {
            "song_id": str(rec["id"]),
            "batch_id": str(rec["batch_id"]),
            "preset_id": str(rec.get("preset_id") or ""),
            "is_canary": is_canary,
            "master_path": master_path,
            "premaster_path": premaster_path,
            "canary_start_sec": float(rec.get("canary_start_sec") or 0.0),
            "expected_frames": expected_frames,
            "expected_sar": str(rec.get("sar") or "") or None,
            "expected_dar": str(rec.get("dar") or "") or None,
            "qa_report_path": str(rec.get("qa_report_path") or "") or None,
            "telemetry": telemetry,
        }

    @app.get("/api/qa/{song_id}/report")
    async def get_qa_report(song_id: str, force: bool = Query(default=False)) -> dict[str, Any]:
        ctx = _load_song_qa_context(song_id)
        master_path: Path = ctx["master_path"]
        default_report_path = master_path.with_name(f"{master_path.stem}_qa_report.json")
        cached_path = Path(ctx["qa_report_path"]) if ctx["qa_report_path"] else default_report_path

        if (
            not force
            and cached_path.is_file()
            and cached_path.stat().st_mtime >= master_path.stat().st_mtime
        ):
            with contextlib.suppress(Exception):
                cached_report = json.loads(cached_path.read_text(encoding="utf-8"))
                if not cached_report.get("audio_sync") and isinstance(ctx["telemetry"].get("audio_sync"), dict):
                    cached_report["audio_sync"] = ctx["telemetry"]["audio_sync"]
                cached_tel = cached_report.setdefault("telemetry", {})
                if isinstance(cached_tel, dict):
                    db_actual_usd = float(ctx["telemetry"].get("actual_usd") or 0.0)
                    if db_actual_usd > 0.0 and float(cached_tel.get("actual_usd") or 0.0) <= 0.0:
                        cached_tel["actual_usd"] = round(db_actual_usd, 6)
                    for meta_key in (
                        "batch_actual_usd",
                        "estimated_usd",
                        "cinema_finish_preset",
                        "cinema_finish_profile_name",
                        "cinema_finish_base_preset",
                    ):
                        if ctx["telemetry"].get(meta_key) and not cached_tel.get(meta_key):
                            cached_tel[meta_key] = ctx["telemetry"][meta_key]
                return cached_report

        try:
            report = await asyncio.to_thread(
                qa_runner.run,
                master_path,
                song_id=ctx["song_id"],
                batch_id=ctx["batch_id"],
                premaster_path=ctx["premaster_path"],
                expected_width=1800,
                expected_height=1200,
                expected_frames=ctx["expected_frames"],
                expected_sar=ctx["expected_sar"],
                expected_dar=ctx["expected_dar"],
                canary_start_sec=ctx["canary_start_sec"],
                telemetry=ctx["telemetry"],
                report_path=default_report_path,
                also_write_folder_report=True,
            )
        except Exception as exc:
            logger.error("Fallo ejecutando QA Lab para %s: %s", song_id, exc)
            raise HTTPException(status_code=500, detail=f"Error en auditoria QA: {exc}") from exc

        now = utc_now_iso()
        with db.write_tx() as conn:
            conn.execute(
                "UPDATE songs SET qa_report_path = ?, updated_at = ? WHERE id = ?",
                (str(default_report_path), now, song_id),
            )

        await ws_hub.emit(
            "qa.ready",
            {
                "song_id": song_id,
                "batch_id": ctx["batch_id"],
                "verdict": report.verdict,
                "exit_code": report.exit_code,
                "report_path": report.report_path,
            },
            tag="QA",
        )
        await ws_hub.emit_log(
            "QA",
            (
                f"Auditoria QA [{report.verdict}] completada para {master_path.name} "
                f"({report.atoms.width}x{report.atoms.height}, {report.atoms.nb_read_packets}f, "
                f"alertas={len(report.alerts)})."
            ),
        )
        report_dict = report.model_dump()
        if isinstance(ctx["telemetry"].get("audio_sync"), dict):
            report_dict["audio_sync"] = ctx["telemetry"]["audio_sync"]
            with contextlib.suppress(Exception):
                default_report_path.write_text(
                    json.dumps(report_dict, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
        return report_dict

    @app.delete("/api/qa/{song_id}")
    async def delete_qa_entry(song_id: str) -> dict[str, Any]:
        """Clear a completed song's QA selector linkage and report reference in SQLite."""
        cleared, conflict = db.clear_song_qa_entry(song_id)
        if conflict is not None:
            raise HTTPException(status_code=409, detail=conflict)
        if cleared is None:
            raise HTTPException(status_code=404, detail=f"Cancion QA no encontrada: {song_id}")

        cache_paths: list[Path] = []
        for p_str in (cleared.get("output_mp4_path"), cleared.get("output_mkv_path")):
            if p_str:
                cache_paths.append(Path(p_str))
        if cache_paths:
            frame_extractor.clear_cache(cache_paths)

        await ws_hub.emit_log(
            "QA",
            f"Entrada QA despejada para {song_id} (archivos de video intactos en disco).",
        )
        return {
            "deleted": True,
            "song_id": song_id,
            "removed_report": False,
        }

    @app.post("/api/viewer/cache/clear")
    async def post_viewer_cache_clear(song_id: str | None = Query(default=None)) -> dict[str, Any]:
        """Purge in-RAM WebP/RGB/metadata LRU caches in FrameExtractor (all or filtered by song_id)."""
        if song_id:
            ctx = _load_song_qa_context(song_id, require_master=False)
            paths = [p for p in (ctx["master_path"], ctx["premaster_path"]) if p is not None]
            removed = frame_extractor.clear_cache(paths, song_id=song_id)
        else:
            removed = frame_extractor.clear_cache()
        return {
            "cleared": True,
            "song_id": song_id,
            "removed_entries": removed,
        }

    @app.get("/api/viewer/{song_id}/frame")
    async def get_viewer_frame(
        song_id: str,
        track: Literal["premaster", "master"] = Query(default="master"),
        frame: int = Query(default=0, ge=0),
        cb: str | None = Query(default=None),
    ) -> Response:
        ctx = _load_song_qa_context(song_id)
        master_path: Path = ctx["master_path"]
        try:
            master_meta = await asyncio.to_thread(frame_extractor.get_source_meta, master_path)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Error leyendo metadatos del Master: {exc}") from exc

        target_w = master_meta.width if master_meta.width > 0 else 1800
        target_h = master_meta.height if master_meta.height > 0 else 1200

        if track == "master":
            src_path = master_path
            start_sec = 0.0
        else:
            premaster_path: Path | None = ctx["premaster_path"]
            if premaster_path is None:
                raise HTTPException(
                    status_code=404,
                    detail="El archivo Premaster original no se encuentra disponible localmente.",
                )
            src_path = premaster_path
            start_sec = ctx["canary_start_sec"]

        try:
            webp_bytes = await asyncio.to_thread(
                frame_extractor.extract_frame,
                src_path,
                frame,
                target_w=target_w,
                target_h=target_h,
                start_sec=start_sec,
                fps=master_meta.fps,
                index_from_start=ctx["is_canary"],
                max_frame_count=master_meta.total_frames or None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"No se pudo decodificar el cuadro {frame} ({track}): {exc}",
            ) from exc

        return Response(
            content=webp_bytes,
            media_type="image/webp",
            headers={"Cache-Control": "no-store" if cb else "max-age=3600"},
        )

    @app.get("/api/viewer/{song_id}/preview-finish")
    async def get_viewer_preview_finish(
        song_id: str,
        frame: int = Query(default=0, ge=0),
        preset: str = Query(default=DEFAULT_CINEMA_FINISH_PRESET),
        quality: Literal["fast", "full"] = Query(default="fast"),
        source_track: Literal["master", "premaster"] | None = Query(default=None),
        cas_sharpness: float | None = Query(default=None, ge=0.0, le=1.0),
        soft_toe: float | None = Query(default=None, ge=0.0, le=0.02),
        filmic_contrast: float | None = Query(default=None, ge=0.5, le=1.6),
        contrast: float | None = Query(default=None, ge=0.5, le=1.6),
        temperature: float | None = Query(default=None, ge=-1.0, le=1.0),
        oklab_vibrance: float | None = Query(default=None, ge=-0.5, le=0.6),
        vibrance: float | None = Query(default=None, ge=-0.5, le=0.6),
        grain_strength_luma: float | None = Query(default=None, ge=0.0, le=0.05),
        grain: float | None = Query(default=None, ge=0.0, le=0.05),
        halation_strength: float | None = Query(default=None, ge=0.0, le=0.5),
        lut_blend: float | None = Query(default=None, ge=0.0, le=1.0),
        dehaze_strength: float | None = Query(default=None, ge=0.0, le=0.85),
        glow_shield: float | None = Query(default=None, ge=0.0, le=1.0),
        skin_recovery: float | None = Query(default=None, ge=0.0, le=0.75),
        depth_sculpt: float | None = Query(default=None, ge=0.0, le=1.0),
        intelligence_level: Literal["off", "analytic_v1", "neural_3d_v2", "span_ultra"] | None = Query(default=None),
        debug_mask: bool = Query(default=False),
    ) -> Response:
        """Apply ADR-08 + ADR-09 Level 1 Cinema Finish live on local GPU/CPU ($0.00 Modal).

        - ``quality="fast"`` (default): runs at max 900px width with proportionally scaled kernels
          and fast lossy WebP (q=90, method=0) for responsive <180 ms slider interaction.
        - ``quality="full"``: runs at native Master canvas resolution (1800x1200) and WebP lossless
          for 1:1 and 200%/400% loupe inspection.
        """
        ctx = _load_song_qa_context(song_id, require_master=False)
        master_path: Path | None = ctx["master_path"]
        premaster_path: Path | None = ctx["premaster_path"]

        eff_contrast = filmic_contrast if filmic_contrast is not None else contrast
        eff_vibrance = oklab_vibrance if oklab_vibrance is not None else vibrance
        eff_grain = grain_strength_luma if grain_strength_luma is not None else grain

        overrides: dict[str, Any] = {}
        if cas_sharpness is not None:
            overrides["cas_sharpness"] = float(cas_sharpness)
        if eff_contrast is not None:
            overrides["filmic_contrast"] = float(eff_contrast)
        if soft_toe is not None:
            overrides["soft_toe"] = float(soft_toe)
        if eff_grain is not None:
            overrides["grain_strength_luma"] = float(eff_grain)
        if temperature is not None:
            overrides["temperature"] = float(temperature)
        if eff_vibrance is not None:
            overrides["oklab_vibrance"] = float(eff_vibrance)
        if halation_strength is not None:
            overrides["halation_strength"] = float(halation_strength)
        if lut_blend is not None:
            overrides["lut_blend"] = float(lut_blend)
        if dehaze_strength is not None:
            overrides["dehaze_strength"] = float(dehaze_strength)
        if glow_shield is not None:
            overrides["glow_shield"] = float(glow_shield)
        if skin_recovery is not None:
            overrides["skin_recovery"] = float(skin_recovery)
        if depth_sculpt is not None:
            overrides["depth_sculpt"] = float(depth_sculpt)
        if intelligence_level is not None:
            overrides["intelligence_level"] = intelligence_level

        try:
            custom_row = db.get_custom_finish_preset(preset)
            if custom_row is not None:
                merged_ov = {**dict(custom_row.get("overrides") or {}), **overrides}
                finish_cfg = resolve_smart_cinema_config(
                    str(custom_row["base_preset"]), merged_ov or None
                )
            else:
                finish_cfg = resolve_smart_cinema_config(preset, overrides or None)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if source_track == "premaster":
            if premaster_path is None:
                raise HTTPException(
                    status_code=404,
                    detail="El archivo Premaster original no se encuentra disponible localmente.",
                )
            src_path = premaster_path
            resolved_source = "premaster"
            start_sec = float(ctx["canary_start_sec"])
        elif source_track == "master":
            if master_path is None:
                raise HTTPException(
                    status_code=404,
                    detail="La cancion aun no cuenta con un archivo Master en disco.",
                )
            src_path = master_path
            resolved_source = "master"
            start_sec = 0.0
        else:
            if master_path is not None:
                src_path = master_path
                resolved_source = "master"
                start_sec = 0.0
            else:
                assert premaster_path is not None
                src_path = premaster_path
                resolved_source = "premaster"
                start_sec = float(ctx["canary_start_sec"])

        try:
            # Align canvas resolution & fps to Master when available so A/B pixels match 1:1
            ref_meta = await asyncio.to_thread(
                frame_extractor.get_source_meta,
                master_path if master_path is not None else src_path,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Error leyendo metadatos para vista previa: {exc}"
            ) from exc

        target_w = ref_meta.width if ref_meta.width > 0 else 1800
        target_h = ref_meta.height if ref_meta.height > 0 else 1200

        def _render_preview_webp() -> tuple[bytes, float, str]:
            t_start = time.monotonic()
            preview_tel: dict[str, Any] = {}
            with preview_compute_lock:
                frame_chw = frame_extractor.extract_frame_rgb_fp32(
                    src_path,
                    frame,
                    target_w=target_w,
                    target_h=target_h,
                    start_sec=start_sec,
                    fps=ref_meta.fps,
                    index_from_start=ctx["is_canary"],
                    quality=quality,
                    max_fast_width=900,
                )
                eff_cfg = finish_cfg
                if quality == "fast" and target_w > 0:
                    scale_factor = float(frame_chw.shape[2]) / float(target_w)
                    eff_cfg = scale_smart_config_for_resolution(finish_cfg, scale_factor)

                scene_3d = None
                if not eff_cfg.bypass and eff_cfg.intelligence_level in ("neural_3d_v2", "span_ultra"):
                    scene_3d = frame_extractor.get_local_3d_proxy_maps(
                        song_id,
                        frame,
                        frame_chw,
                        subsample=eff_cfg.guided_upsample_subsample,
                    )

                compute_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                frame_dev = (
                    frame_chw.to(device=compute_device, non_blocking=True)
                    if compute_device.type == "cuda"
                    else frame_chw
                )
                result = preview_smart_single_frame(
                    frame_dev,
                    eff_cfg,
                    return_debug_mask=debug_mask,
                    frame_idx=frame,
                    scene_3d=scene_3d,
                    telemetry_out=preview_tel,
                )
                preview_chw = result[1] if debug_mask else result
                assert not isinstance(preview_chw, tuple)
                webp = encode_rgb_chw_to_webp(
                    preview_chw,
                    lossless=(quality == "full"),
                    quality=90,
                    method=0,
                )
            elapsed_ms = (time.monotonic() - t_start) * 1000.0
            depth_backend = str(preview_tel.get("depth_backend") or "analytic_v1")
            return webp, elapsed_ms, depth_backend

        try:
            webp_bytes, elapsed_ms, depth_backend = await asyncio.to_thread(_render_preview_webp)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Error renderizando vista previa de Acabado Cine en cuadro {frame}: {exc}",
            ) from exc

        return Response(
            content=webp_bytes,
            media_type="image/webp",
            headers={
                "Cache-Control": "no-store",
                "X-Cinema-Finish-Preset": finish_cfg.preset_name.encode("ascii", "ignore").decode(
                    "ascii"
                ),
                "X-Cinema-Finish-Source": resolved_source,
                "X-Cinema-Finish-Quality": quality,
                "X-Cinema-Finish-Ms": f"{elapsed_ms:.1f}",
                "X-Depth-Backend": depth_backend,
                "X-Intelligence-Level": finish_cfg.intelligence_level,
            },
        )

    @app.post("/api/viewer/{song_id}/mpv", response_model=MpvActionResult)
    async def post_viewer_mpv(song_id: str, body: MpvControlRequest) -> MpvActionResult:
        ctx = _load_song_qa_context(song_id)
        mpv_controller.configured_mpv_path = db.get_setting("mpv_path", "")
        if body.action == "status":
            return await asyncio.to_thread(mpv_controller.status)
        if body.action == "open":
            return await asyncio.to_thread(
                mpv_controller.open_comparison,
                ctx["master_path"],
                premaster_path=ctx["premaster_path"],
                pts_s=body.pts_s,
            )
        if body.action == "seek":
            return await asyncio.to_thread(mpv_controller.seek, float(body.pts_s or 0.0))
        return await asyncio.to_thread(mpv_controller.pause)

    # ------------------------------------------------------------------
    # DPAPI + Fernet Credential Vault
    # ------------------------------------------------------------------

    @app.get("/api/vault/credentials", response_model=VaultStatusResponse)
    async def get_vault_credentials() -> VaultStatusResponse:
        return vault.get_masked_status()

    @app.put("/api/vault/credentials", response_model=VaultStatusResponse)
    async def put_vault_credentials(body: VaultUpdateRequest) -> VaultStatusResponse:
        status = vault.save_credentials(body.model_dump(exclude_unset=True))
        await ws_hub.emit_log("SYSTEM", "Boveda cifrada DPAPI+Fernet actualizada.")
        return status

    @app.post("/api/vault/test-modal", response_model=ModalCredentialTestResult)
    async def post_vault_test_modal(body: VaultTestModalRequest) -> ModalCredentialTestResult:
        result = await test_modal_credentials_live(
            vault,
            override_token_id=body.token_id,
            override_token_secret=body.token_secret,
        )
        await ws_hub.emit_log(
            "SYSTEM",
            result.detail,
            level="INFO" if result.ok else "WARNING",
        )
        return result

    # ------------------------------------------------------------------
    # WebSocket Telemetry Hub (/ws/studio?last_seq=N&token=<session>)
    # ------------------------------------------------------------------

    @app.websocket("/ws/studio")
    async def ws_studio(
        websocket: WebSocket,
        last_seq: int = Query(default=0, ge=0),
        token: str = Query(default=""),
    ) -> None:
        if not valid_session(websocket.headers.get("X-Studio-Session", token)):
            await websocket.close(code=4403)
            return

        try:
            await ws_hub.connect(websocket, last_seq=last_seq)
            while True:
                msg = await websocket.receive_text()
                if msg == "ping":
                    await websocket.send_json({"type": "pong"})
        except WebSocketDisconnect:
            pass
        finally:
            await ws_hub.disconnect(websocket)

    # ------------------------------------------------------------------
    # Static Frontend Bundle (apps/web/dist)
    # ------------------------------------------------------------------

    dist_dir = Path(cfg.web_dist_dir)
    public_fallback_dir = dist_dir.parent / "public"
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="web-assets")

    def _find_brand_asset(filename: str) -> Path | None:
        for base in (dist_dir, public_fallback_dir):
            cand = base / filename
            if cand.is_file():
                return cand
        return None

    @app.get("/favicon.ico", include_in_schema=False)
    async def serve_favicon_ico() -> Any:
        ico = _find_brand_asset("favicon.ico")
        if ico is not None:
            return FileResponse(str(ico), media_type="image/x-icon")
        raise HTTPException(status_code=404, detail="favicon.ico no encontrado.")

    @app.get("/studio-logo.svg", include_in_schema=False)
    async def serve_studio_logo_svg() -> Any:
        svg = _find_brand_asset("studio-logo.svg")
        if svg is not None:
            return FileResponse(str(svg), media_type="image/svg+xml")
        raise HTTPException(status_code=404, detail="studio-logo.svg no encontrado.")

    @app.get("/", include_in_schema=False)
    async def serve_spa_root() -> Any:
        index_html = dist_dir / "index.html"
        if index_html.is_file():
            return FileResponse(str(index_html))
        return JSONResponse(
            status_code=200,
            content={
                "service": "concert-remaster-studio",
                "ui_built": False,
                "hint": "Ejecute 'npm run build' en apps/web para compilar la interfaz.",
            },
        )

    return app
