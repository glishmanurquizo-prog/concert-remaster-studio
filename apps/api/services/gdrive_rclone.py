"""Real-time Google Drive connector via isolated ``rclone`` subprocesses (ADR-07).

Hard guards:
- NEVER reads or writes the Drive for Desktop virtual drive ``G:\\``.
- All listing, staging, and master uploads run via ``rclone`` child processes bound
  automatically to the parent Windows Job Object (``KILL_ON_JOB_CLOSE``).
- Streams live ``rclone`` transfer statistics over ``StudioWebSocketHub`` and probes
  landed files with ``ffprobe`` (``media_scanner.py``) to persist ``GDRIVE_RCLONE``
  assets with ``staged_local_path`` in SQLite WAL.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
from collections.abc import Awaitable, Callable
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, Field

from apps.api.db.connection import StudioDatabase
from apps.api.services.media_scanner import (
    SUPPORTED_VIDEO_EXTS,
    MediaAssetRecord,
    scan_and_persist_staged_drive_asset,
)
from apps.api.services.ws_hub import StudioWebSocketHub
from core.process_utils import hidden_subprocess_kwargs
from core.vsr_cloud.kill_switch import redact_secrets

DriveCategory = Literal["PREMASTER", "MASTER_DONE", "RAW_DVD", "OTHER"]

_STATS_PCT_RE = re.compile(r"(\d{1,3})%")
_STATS_SPEED_RE = re.compile(r",\s*([0-9.]+\s*[KMGTP]?i?B/s)", re.IGNORECASE)
_STATS_ETA_RE = re.compile(r"ETA\s+([^\s,]+)", re.IGNORECASE)

RcloneSyncRunner = Callable[[list[str], float], tuple[int, str, str]]
RcloneAsyncStreamRunner = Callable[
    [list[str], Callable[[str], Awaitable[None]]], Awaitable[tuple[int, str]]
]


class DriveStatusResponse(BaseModel):
    """Health and reachability report for ``GET /api/drive/status``."""

    rclone_installed: bool
    rclone_path: str | None = None
    remote_name: str
    base_folder: str
    remote_reachable: bool
    staging_dir: str
    detail: str


class DriveFolderEntry(BaseModel):
    """Remote folder listed via ``rclone lsjson --dirs-only``."""

    name: str
    remote_path: str
    mod_time: str = ""


class DriveFileEntry(BaseModel):
    """Remote file listed via ``rclone lsjson --files-only`` with auto-classification."""

    name: str
    remote_path: str
    size_bytes: int = 0
    mod_time: str = ""
    category: DriveCategory = "OTHER"
    staged_local: bool = False
    staged_local_path: str | None = None


class DriveBrowseResponse(BaseModel):
    """Real-time folder listing returned by ``GET /api/drive/browse``."""

    remote_name: str
    current_path: str
    parent_path: str | None = None
    folders: list[DriveFolderEntry] = Field(default_factory=list)
    files: list[DriveFileEntry] = Field(default_factory=list)


class DriveStageResponse(BaseModel):
    """Result of staging remote Google Drive files onto local SSD."""

    staged_assets: list[MediaAssetRecord] = Field(default_factory=list)
    failed: list[dict[str, str]] = Field(default_factory=list)


def validate_not_virtual_gdrive_mount(path: Path) -> None:
    """Reject paths pointing to Google Drive for Desktop virtual mount ``G:\\``."""
    raw = str(path).strip()
    if len(raw) >= 2 and raw[0].upper() == "G" and raw[1] == ":":
        raise ValueError(
            "Prohibido operar sobre la unidad virtual G:\\ de Drive for Desktop; "
            "use staging local via rclone."
        )


def normalize_remote_subpath(subpath: str) -> str:
    """Normalize a POSIX relative remote path and reject directory traversal."""
    cleaned = subpath.replace("\\", "/").strip().strip("/")
    if not cleaned:
        return ""
    parts = [p for p in cleaned.split("/") if p and p != "."]
    if any(p == ".." for p in parts):
        raise ValueError(f"Ruta remota invalida (traversal detectado): {subpath}")
    return "/".join(parts)


def classify_drive_file(name: str, remote_path: str) -> DriveCategory:
    """Classify remote Drive media automatically into PREMASTER, MASTER_DONE, or RAW_DVD."""
    norm_path = remote_path.replace("\\", "/").lower()
    upper_name = name.upper()
    parts = [p for p in norm_path.split("/") if p]

    if "remasterizados" in parts[:-1] or norm_path.startswith("remasterizados/"):
        return "MASTER_DONE"
    if "PREMASTER" in upper_name or "premaster" in norm_path:
        return "PREMASTER"
    ext = PurePosixPath(name).suffix.lower()
    if ext in SUPPORTED_VIDEO_EXTS:
        return "RAW_DVD"
    return "OTHER"


def parse_rclone_stats_line(line: str) -> dict[str, Any] | None:
    """Parse ``rclone --stats-one-line`` output into percentage, speed, and ETA."""
    pct_m = _STATS_PCT_RE.search(line)
    if not pct_m:
        return None
    pct = max(0, min(100, int(pct_m.group(1))))
    speed_m = _STATS_SPEED_RE.search(line)
    eta_m = _STATS_ETA_RE.search(line)
    return {
        "percent": pct,
        "speed": speed_m.group(1).strip() if speed_m else "",
        "eta": eta_m.group(1).strip() if eta_m else "",
    }


def _default_sync_runner(cmd: list[str], timeout_s: float) -> tuple[int, str, str]:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
        **hidden_subprocess_kwargs(),
    )
    return proc.returncode, proc.stdout, proc.stderr


async def _default_async_stream_runner(
    cmd: list[str],
    on_line: Callable[[str], Awaitable[None]],
) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        **hidden_subprocess_kwargs(),
    )
    assert proc.stdout is not None
    tail_lines: list[str] = []
    while True:
        raw = await proc.stdout.readline()
        if not raw:
            break
        text = raw.decode("utf-8", errors="replace").strip()
        if text:
            tail_lines = (tail_lines + [text])[-20:]
            await on_line(text)
    rc = await proc.wait()
    return rc, "\n".join(tail_lines)


class GDriveRcloneService:
    """Google Drive live browser, SSD stager, and master uploader backed by ``rclone``."""

    def __init__(
        self,
        db: StudioDatabase,
        ws_hub: StudioWebSocketHub,
        *,
        staging_dir: Path,
        sync_runner: RcloneSyncRunner | None = None,
        stream_runner: RcloneAsyncStreamRunner | None = None,
    ) -> None:
        validate_not_virtual_gdrive_mount(staging_dir)
        self.db = db
        self.ws_hub = ws_hub
        self.staging_dir = Path(staging_dir)
        self._sync_runner = sync_runner or _default_sync_runner
        self._stream_runner = stream_runner or _default_async_stream_runner

    def resolve_rclone_binary(self) -> str | None:
        """Resolve ``rclone`` executable from ``app_settings.rclone_path`` or system PATH."""
        configured = self.db.get_setting("rclone_path", "").strip()
        if configured:
            p = Path(configured)
            if p.is_file():
                return str(p)
            found_cfg = shutil.which(configured)
            if found_cfg:
                return found_cfg
        return shutil.which("rclone") or shutil.which("rclone.exe")

    def get_remote_name(self) -> str:
        return self.db.get_setting("rclone_remote", "gdrive").strip().rstrip(":") or "gdrive"

    def get_base_folder(self) -> str:
        raw = self.db.get_setting("rclone_base_folder", "REMASTERS").strip()
        return normalize_remote_subpath(raw) or "REMASTERS"

    def _remote_spec(self, subpath: str) -> str:
        remote = self.get_remote_name()
        clean = normalize_remote_subpath(subpath)
        return f"{remote}:{clean}" if clean else f"{remote}:"

    def _local_staged_lookup(self) -> dict[str, str]:
        """Map normalized remote_path -> staged_local_path for files already on local SSD."""
        with self.db.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT remote_path, staged_local_path
                FROM media_assets
                WHERE source_type = 'GDRIVE_RCLONE' AND remote_path IS NOT NULL
                """
            ).fetchall()
        mapping: dict[str, str] = {}
        for r in rows:
            rp = normalize_remote_subpath(str(r["remote_path"]))
            lp = str(r["staged_local_path"] or "")
            if rp and lp and Path(lp).is_file():
                mapping[rp] = lp
        return mapping

    def get_status(self) -> DriveStatusResponse:
        """Check whether ``rclone`` binary exists and configured remote responds."""
        rclone = self.resolve_rclone_binary()
        remote = self.get_remote_name()
        base_folder = self.get_base_folder()

        if not rclone:
            return DriveStatusResponse(
                rclone_installed=False,
                rclone_path=None,
                remote_name=remote,
                base_folder=base_folder,
                remote_reachable=False,
                staging_dir=str(self.staging_dir),
                detail="rclone no encontrado en PATH ni en app_settings.rclone_path.",
            )

        try:
            rc, stdout, stderr = self._sync_runner([rclone, "listremotes"], 10.0)
            if rc != 0:
                return DriveStatusResponse(
                    rclone_installed=True,
                    rclone_path=rclone,
                    remote_name=remote,
                    base_folder=base_folder,
                    remote_reachable=False,
                    staging_dir=str(self.staging_dir),
                    detail=redact_secrets(f"rclone listremotes fallo: {stderr.strip()}"),
                )
            remotes = {line.strip().rstrip(":") for line in stdout.splitlines() if line.strip()}
            if remote not in remotes:
                return DriveStatusResponse(
                    rclone_installed=True,
                    rclone_path=rclone,
                    remote_name=remote,
                    base_folder=base_folder,
                    remote_reachable=False,
                    staging_dir=str(self.staging_dir),
                    detail=f"Remoto '{remote}:' no configurado en rclone (disponibles: {sorted(remotes)}).",
                )

            rc_lsd, _, err_lsd = self._sync_runner(
                [rclone, "lsd", self._remote_spec(base_folder), "--max-depth", "1"],
                15.0,
            )
            if rc_lsd != 0:
                return DriveStatusResponse(
                    rclone_installed=True,
                    rclone_path=rclone,
                    remote_name=remote,
                    base_folder=base_folder,
                    remote_reachable=False,
                    staging_dir=str(self.staging_dir),
                    detail=redact_secrets(
                        f"Remoto '{remote}:{base_folder}' no accesible: {err_lsd.strip()}"
                    ),
                )
        except Exception as exc:
            return DriveStatusResponse(
                rclone_installed=True,
                rclone_path=rclone,
                remote_name=remote,
                base_folder=base_folder,
                remote_reachable=False,
                staging_dir=str(self.staging_dir),
                detail=redact_secrets(f"Error consultando rclone: {exc}"),
            )

        return DriveStatusResponse(
            rclone_installed=True,
            rclone_path=rclone,
            remote_name=remote,
            base_folder=base_folder,
            remote_reachable=True,
            staging_dir=str(self.staging_dir),
            detail=f"Conectado a {remote}:{base_folder} via rclone.",
        )

    def list_remote_files(self, subpath: str | None = None) -> DriveBrowseResponse:
        """List folders and files at ``subpath`` via ``rclone lsjson`` with auto-classification."""
        rclone = self.resolve_rclone_binary()
        if not rclone:
            raise RuntimeError("rclone no esta instalado o configurado.")

        clean_path = normalize_remote_subpath(
            self.get_base_folder() if subpath is None else subpath
        )
        target = self._remote_spec(clean_path)

        rc_dirs, out_dirs, err_dirs = self._sync_runner(
            [rclone, "lsjson", "--dirs-only", target], 30.0
        )
        if rc_dirs != 0:
            raise RuntimeError(
                redact_secrets(f"rclone lsjson --dirs-only fallo: {err_dirs.strip()}")
            )

        rc_files, out_files, err_files = self._sync_runner(
            [rclone, "lsjson", "--files-only", target], 30.0
        )
        if rc_files != 0:
            raise RuntimeError(
                redact_secrets(f"rclone lsjson --files-only fallo: {err_files.strip()}")
            )

        raw_dirs = json.loads(out_dirs or "[]")
        raw_files = json.loads(out_files or "[]")
        staged_map = self._local_staged_lookup()

        folders: list[DriveFolderEntry] = []
        for entry in raw_dirs:
            name = str(entry.get("Name") or "").strip()
            if not name:
                continue
            rel = f"{clean_path}/{name}" if clean_path else name
            folders.append(
                DriveFolderEntry(
                    name=name,
                    remote_path=rel,
                    mod_time=str(entry.get("ModTime") or ""),
                )
            )
        folders.sort(key=lambda f: f.name.lower())

        files: list[DriveFileEntry] = []
        for entry in raw_files:
            name = str(entry.get("Name") or "").strip()
            if not name:
                continue
            rel = f"{clean_path}/{name}" if clean_path else name
            staged_path = staged_map.get(rel)
            if not staged_path:
                candidate = self.staging_dir / Path(*rel.split("/"))
                if candidate.is_file():
                    staged_path = str(candidate.resolve())

            files.append(
                DriveFileEntry(
                    name=name,
                    remote_path=rel,
                    size_bytes=max(0, int(entry.get("Size") or 0)),
                    mod_time=str(entry.get("ModTime") or ""),
                    category=classify_drive_file(name, rel),
                    staged_local=bool(staged_path),
                    staged_local_path=staged_path,
                )
            )
        files.sort(key=lambda f: f.name.lower())

        parent_path: str | None = None
        if clean_path:
            parts = clean_path.split("/")
            parent_path = "/".join(parts[:-1]) if len(parts) > 1 else ""

        return DriveBrowseResponse(
            remote_name=self.get_remote_name(),
            current_path=clean_path,
            parent_path=parent_path,
            folders=folders,
            files=files,
        )

    def build_stage_copy_cmd(
        self,
        rclone_bin: str,
        remote_path: str,
        dest_dir: Path,
    ) -> list[str]:
        """Build ADR-07 optimized ``rclone copy`` command for Drive staging."""
        return [
            rclone_bin,
            "copy",
            self._remote_spec(remote_path),
            str(dest_dir),
            "--transfers",
            "4",
            "--drive-chunk-size",
            "64M",
            "--tpslimit",
            "8",
            "--stats",
            "1s",
            "--stats-one-line",
            "--stats-log-level",
            "NOTICE",
        ]

    async def stage_remote_file(
        self,
        remote_path: str,
        staging_dir: Path | None = None,
    ) -> MediaAssetRecord:
        """Download a Google Drive file to local SSD staging, emit WS progress, and run ffprobe."""
        rclone = self.resolve_rclone_binary()
        if not rclone:
            raise RuntimeError("rclone no esta instalado o configurado.")

        clean_remote = normalize_remote_subpath(remote_path)
        if not clean_remote:
            raise ValueError("Debe especificar una ruta de archivo remoto valida.")

        base_staging = Path(staging_dir) if staging_dir is not None else self.staging_dir
        validate_not_virtual_gdrive_mount(base_staging)

        rel_parts = clean_remote.split("/")
        filename = rel_parts[-1]
        dest_dir = base_staging / Path(*rel_parts[:-1]) if len(rel_parts) > 1 else base_staging
        dest_dir.mkdir(parents=True, exist_ok=True)
        local_file = dest_dir / filename

        cmd = self.build_stage_copy_cmd(rclone, clean_remote, dest_dir)

        await self.ws_hub.emit(
            "drive.stage.progress",
            {
                "remote_path": clean_remote,
                "filename": filename,
                "percent": 0,
                "speed": "",
                "eta": "",
                "status": "downloading",
                "local_path": str(local_file),
            },
            tag="STAGE-1",
        )
        await self.ws_hub.emit_log(
            "STAGE-1",
            f"Iniciando staging Google Drive via rclone: {clean_remote} -> {local_file}",
        )

        async def _on_output(line: str) -> None:
            parsed = parse_rclone_stats_line(line)
            if parsed is not None:
                await self.ws_hub.emit(
                    "drive.stage.progress",
                    {
                        "remote_path": clean_remote,
                        "filename": filename,
                        "percent": parsed["percent"],
                        "speed": parsed["speed"],
                        "eta": parsed["eta"],
                        "status": "downloading",
                        "local_path": str(local_file),
                    },
                    tag="STAGE-1",
                )

        rc, tail = await self._stream_runner(cmd, _on_output)
        if rc != 0:
            err_msg = redact_secrets(f"rclone copy fallo (rc={rc}): {tail}")
            await self.ws_hub.emit(
                "drive.stage.progress",
                {
                    "remote_path": clean_remote,
                    "filename": filename,
                    "percent": 0,
                    "speed": "",
                    "eta": "",
                    "status": "error",
                    "error": err_msg,
                },
                tag="STAGE-1",
            )
            raise RuntimeError(err_msg)

        if not local_file.is_file():
            raise FileNotFoundError(
                f"rclone finalizo sin aterrizar el archivo esperado en {local_file}"
            )

        await self.ws_hub.emit(
            "drive.stage.progress",
            {
                "remote_path": clean_remote,
                "filename": filename,
                "percent": 100,
                "speed": "",
                "eta": "0s",
                "status": "scanning",
                "local_path": str(local_file),
            },
            tag="STAGE-1",
        )

        asset = await asyncio.to_thread(
            scan_and_persist_staged_drive_asset, self.db, local_file, clean_remote
        )

        await self.ws_hub.emit(
            "drive.stage.progress",
            {
                "remote_path": clean_remote,
                "filename": filename,
                "percent": 100,
                "speed": "",
                "eta": "0s",
                "status": "done",
                "local_path": asset.staged_local_path,
                "asset_id": asset.id,
            },
            tag="STAGE-1",
        )
        await self.ws_hub.emit_log(
            "STAGE-1",
            f"Staging completado y verificado con ffprobe: {asset.filename} ({asset.width}x{asset.height}, {asset.fps_display}).",
        )
        return asset

    async def upload_master_to_drive(
        self,
        local_path: Path,
        remote_dir: str = "REMASTERS/Remasterizados",
    ) -> dict[str, Any]:
        """Resumable upload of a finished Master file to Google Drive via ``rclone copy``."""
        rclone = self.resolve_rclone_binary()
        if not rclone:
            raise RuntimeError("rclone no esta instalado o configurado.")

        resolved = Path(local_path).resolve()
        validate_not_virtual_gdrive_mount(resolved)
        if not resolved.is_file():
            raise FileNotFoundError(f"Master local no encontrado para subir: {resolved}")

        clean_dir = normalize_remote_subpath(remote_dir)
        cmd = [
            rclone,
            "copy",
            str(resolved),
            self._remote_spec(clean_dir),
            "--transfers",
            "4",
            "--drive-chunk-size",
            "64M",
            "--tpslimit",
            "8",
            "--stats",
            "1s",
            "--stats-one-line",
            "--stats-log-level",
            "NOTICE",
        ]

        async def _on_line(line: str) -> None:
            parsed = parse_rclone_stats_line(line)
            if parsed is not None:
                await self.ws_hub.emit_log(
                    "STAGE-3",
                    f"Subida Drive {resolved.name}: {parsed['percent']}% ({parsed['speed']})",
                )

        rc, tail = await self._stream_runner(cmd, _on_line)
        if rc != 0:
            raise RuntimeError(redact_secrets(f"Subida rclone a Drive fallo (rc={rc}): {tail}"))

        remote_file = f"{clean_dir}/{resolved.name}" if clean_dir else resolved.name
        await self.ws_hub.emit_log(
            "STAGE-3",
            f"Master subido a Google Drive: {self.get_remote_name()}:{remote_file}",
        )
        return {
            "uploaded": True,
            "local_path": str(resolved),
            "remote_path": remote_file,
        }
