"""Path 2 A/B Viewer: Native 10-bit ``mpv.exe`` controller via Windows Named Pipe (ADR-07).

Degrades gracefully returning ``mpv_available: false`` whenever ``mpv.exe`` is not installed
in ``PATH`` or configured in studio settings.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

DEFAULT_MPV_PIPE = r"\\.\pipe\crs-mpv-studio"


class MpvActionResult(BaseModel):
    """Structured response for ``POST /api/viewer/{song_id}/mpv``."""

    mpv_available: bool
    ok: bool
    action: Literal["open", "seek", "pause", "status"]
    pipe_name: str = DEFAULT_MPV_PIPE
    mpv_path: str | None = None
    detail: str = ""


def find_mpv_executable(configured_path: str = "") -> str | None:
    """Locate ``mpv.exe`` / ``mpv`` from studio setting or system ``PATH``."""
    cleaned = (configured_path or "").strip()
    if cleaned:
        p = Path(cleaned)
        if p.is_file():
            return str(p)
    for candidate in ("mpv.exe", "mpv"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


class MpvIpcController:
    """Launches and controls native 10-bit ``mpv.exe`` through ``\\\\.\\pipe\\crs-mpv-studio``."""

    def __init__(
        self,
        *,
        pipe_name: str = DEFAULT_MPV_PIPE,
        configured_mpv_path: str = "",
    ) -> None:
        self.pipe_name = pipe_name
        self.configured_mpv_path = configured_mpv_path
        self._proc: subprocess.Popen[bytes] | None = None

    def resolve_executable(self) -> str | None:
        return find_mpv_executable(self.configured_mpv_path)

    def status(self) -> MpvActionResult:
        exe = self.resolve_executable()
        if not exe:
            return MpvActionResult(
                mpv_available=False,
                ok=False,
                action="status",
                pipe_name=self.pipe_name,
                detail="mpv.exe no detectado en PATH ni en ajustes locales.",
            )
        return MpvActionResult(
            mpv_available=True,
            ok=True,
            action="status",
            pipe_name=self.pipe_name,
            mpv_path=exe,
            detail="mpv.exe disponible para reproduccion nativa 10-bit.",
        )

    def _send_pipe_command(self, command: list[Any]) -> tuple[bool, str]:
        payload = (json.dumps({"command": command}) + "\n").encode("utf-8")
        try:
            with open(self.pipe_name, "r+b", buffering=0) as pipe:
                pipe.write(payload)
                pipe.flush()
            return True, "Comando IPC enviado correctamente a mpv."
        except OSError as exc:
            return False, f"No se pudo comunicar con Named Pipe {self.pipe_name}: {exc}"

    def open_comparison(
        self,
        master_path: Path,
        *,
        premaster_path: Path | None = None,
        pts_s: float | None = None,
    ) -> MpvActionResult:
        """Launch ``mpv.exe`` with 10-bit GPU output and optional ``--external-files`` A/B track."""
        exe = self.resolve_executable()
        if not exe:
            return MpvActionResult(
                mpv_available=False,
                ok=False,
                action="open",
                pipe_name=self.pipe_name,
                detail="mpv.exe no instalado. Use el visor <canvas> A/B WebP Lossless o instale mpv en PATH.",
            )

        master = Path(master_path)
        if not master.is_file():
            return MpvActionResult(
                mpv_available=True,
                ok=False,
                action="open",
                pipe_name=self.pipe_name,
                mpv_path=exe,
                detail=f"Master no encontrado en disco: {master}",
            )

        cmd = [
            exe,
            f"--input-ipc-server={self.pipe_name}",
            "--idle=yes",
            "--keep-open=yes",
            "--vo=gpu-next",
            "--target-colorspace-hint=yes",
            "--force-window=yes",
        ]
        if pts_s is not None and pts_s > 0:
            cmd.append(f"--start={pts_s:.3f}")
        if premaster_path is not None and Path(premaster_path).is_file():
            cmd.append(f"--external-files={Path(premaster_path)}")
        cmd.append(str(master))

        kwargs: dict[str, Any] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        try:
            # Close previous tracked mpv instance if still alive
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()
            self._proc = subprocess.Popen(cmd, **kwargs)
        except OSError as exc:
            return MpvActionResult(
                mpv_available=True,
                ok=False,
                action="open",
                pipe_name=self.pipe_name,
                mpv_path=exe,
                detail=f"Error al lanzar mpv.exe: {exc}",
            )

        return MpvActionResult(
            mpv_available=True,
            ok=True,
            action="open",
            pipe_name=self.pipe_name,
            mpv_path=exe,
            detail=f"mpv 10-bit abierto con PID {self._proc.pid}.",
        )

    def seek(self, pts_s: float) -> MpvActionResult:
        exe = self.resolve_executable()
        if not exe:
            return MpvActionResult(
                mpv_available=False,
                ok=False,
                action="seek",
                pipe_name=self.pipe_name,
                detail="mpv.exe no instalado.",
            )
        ok, detail = self._send_pipe_command(["seek", max(0.0, float(pts_s)), "absolute", "exact"])
        return MpvActionResult(
            mpv_available=True,
            ok=ok,
            action="seek",
            pipe_name=self.pipe_name,
            mpv_path=exe,
            detail=detail,
        )

    def pause(self) -> MpvActionResult:
        exe = self.resolve_executable()
        if not exe:
            return MpvActionResult(
                mpv_available=False,
                ok=False,
                action="pause",
                pipe_name=self.pipe_name,
                detail="mpv.exe no instalado.",
            )
        ok, detail = self._send_pipe_command(["cycle", "pause"])
        return MpvActionResult(
            mpv_available=True,
            ok=ok,
            action="pause",
            pipe_name=self.pipe_name,
            mpv_path=exe,
            detail=detail,
        )

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except OSError:
                pass
        self._proc = None


__all__ = [
    "DEFAULT_MPV_PIPE",
    "MpvActionResult",
    "MpvIpcController",
    "find_mpv_executable",
]
