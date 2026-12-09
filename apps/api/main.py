"""FastAPI application for Concert Remaster Studio v2.0 (ADR-07)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import secrets
import subprocess
import sys
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictBool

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
    scan_and_persist_assets,
)
from apps.api.services.modal_orchestrator import ModalOrchestrator
from apps.api.services.vault import (
    CredentialVault,
    ModalCredentialTestResult,
    VaultStatusResponse,
    test_modal_credentials_live,
)
from apps.api.services.ws_hub import StudioWebSocketHub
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


class DriveStageRequest(BaseModel):
    remote_paths: list[str] = Field(default_factory=list)


class PresetCreateRequest(BaseModel):
    name: str
    description: str = ""
    config: dict[str, Any] = Field(default_factory=dict)


class BatchEstimateRequest(BaseModel):
    asset_ids: list[str] = Field(default_factory=list)
    preset_id: str = "archival-45m-oklab-10bit"
    temporal_policy: TemporalPolicy = TemporalPolicy.STANDARD_2997
    enable_rife_vfi: bool = False
    max_usd_cap: float = Field(default=10.0, gt=0.0)
    max_daily_usd: float | None = Field(default=None, gt=0.0)
    current_volume_gib: float = Field(default=0.0, ge=0.0)
    budget_override_ack: StrictBool = False


class BatchCreateRequest(BatchEstimateRequest):
    name: str = ""
    dispatch_cloud: bool = False
    dispatch_modal: bool | None = None


class VaultUpdateRequest(BaseModel):
    MODAL_TOKEN_ID: str | None = None
    MODAL_TOKEN_SECRET: str | None = None
    HF_TOKEN: str | None = None
    RUNPOD_API_KEY: str | None = None


class VaultTestModalRequest(BaseModel):
    token_id: str | None = None
    token_secret: str | None = None


# ---------------------------------------------------------------------------
# FastAPI App Factory
# ---------------------------------------------------------------------------


def create_app(
    settings: StudioSettings | None = None,
    *,
    orchestrator_kwargs: dict[str, Any] | None = None,
    drive_service_kwargs: dict[str, Any] | None = None,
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

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        orchestrator.start_watchers_for_running_batches()
        try:
            yield
        finally:
            await orchestrator.stop_all_watchers()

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
    app.state.started_at = started_at
    session_token_bytes = cfg.session_token.encode("utf-8")

    def valid_session(token: str) -> bool:
        return bool(token) and secrets.compare_digest(token.encode("utf-8"), session_token_bytes)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        if request.url.path.startswith("/api/vault/"):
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
        return {
            "status": "ok",
            "service": "concert-remaster-studio",
            "version": "2.0.0",
            "db_mode": db.get_journal_mode(),
            "db_path": str(db.db_path),
            "kill_switch_frozen": db.is_kill_switch_frozen(),
            "uptime_s": round(time.monotonic() - started_at, 3),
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
                subprocess.Popen(["explorer.exe", f"/select,{target}"])
            else:
                subprocess.Popen(["explorer.exe", str(target)])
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

    @app.delete("/api/library/assets/{asset_id}")
    async def delete_library_asset(asset_id: str) -> dict[str, Any]:
        with db.write_tx() as conn:
            cur = conn.execute("DELETE FROM media_assets WHERE id = ?", (asset_id,))
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Activo no encontrado.")
        return {"deleted": True, "asset_id": asset_id}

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

    # ------------------------------------------------------------------
    # Batches & FinOps Pre-Calculator / Budget Guard (409 Conflict)
    # ------------------------------------------------------------------

    @app.post("/api/batches/estimate")
    async def post_batches_estimate(body: BatchEstimateRequest) -> dict[str, Any]:
        try:
            return orchestrator.estimate_batch(
                body.asset_ids,
                preset_id=body.preset_id,
                temporal_policy=body.temporal_policy,
                enable_rife_vfi=body.enable_rife_vfi,
                max_usd_cap=body.max_usd_cap,
                max_daily_usd=body.max_daily_usd,
                current_volume_gib=body.current_volume_gib,
                budget_override_ack=body.budget_override_ack,
            )
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/batches")
    async def post_batches(body: BatchCreateRequest) -> JSONResponse:
        try:
            status_code, payload = await orchestrator.create_and_launch_batch(
                name=body.name,
                asset_ids=body.asset_ids,
                preset_id=body.preset_id,
                temporal_policy=body.temporal_policy,
                enable_rife_vfi=body.enable_rife_vfi,
                max_usd_cap=body.max_usd_cap,
                max_daily_usd=body.max_daily_usd,
                current_volume_gib=body.current_volume_gib,
                budget_override_ack=body.budget_override_ack,
                dispatch_cloud=(body.dispatch_cloud or bool(body.dispatch_modal)),
            )
            return JSONResponse(status_code=status_code, content=payload)
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/batches")
    async def get_batches() -> list[dict[str, Any]]:
        return orchestrator.list_batches()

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
        except RuntimeError:
            raise HTTPException(status_code=502, detail="El reintento Modal no pudo completarse.") from None
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Cloud Status & 4-Stage Kill-Switch
    # ------------------------------------------------------------------

    @app.get("/api/cloud/status")
    async def get_cloud_status(live: bool = Query(default=False)) -> dict[str, Any]:
        return orchestrator.get_cloud_status(query_live_cli=live).model_dump()

    @app.post("/api/cloud/kill-switch")
    async def post_cloud_kill_switch() -> dict[str, Any]:
        report = await orchestrator.trigger_kill_switch()
        return report.model_dump()

    @app.post("/api/cloud/kill-switch/reset")
    async def post_cloud_kill_switch_reset() -> dict[str, Any]:
        if db.is_kill_switch_frozen() and orchestrator.poll_live_container_count() != 0:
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
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="web-assets")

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
