"""Windows Native Launcher for Concert Remaster Studio v2.0 (ADR-07).

Responsibilities:
- Enforce ``WindowsProactorEventLoopPolicy`` on Windows.
- Attach current process to a Windows Job Object (``KILL_ON_JOB_CLOSE``) so all
  descendant tools (ffmpeg, vspipe, mpv, fs_picker_helper) terminate cleanly on exit.
- Bind FastAPI/Uvicorn strictly to ``127.0.0.1:<port>`` with ephemeral ``X-Studio-Session``.
- Open dedicated ``msedge.exe --app=http://127.0.0.1:<port>/?token=<ephemeral>`` using
  an isolated profile under ``%LOCALAPPDATA%\\ConcertRemasterStudio\\edge_profile``.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import uvicorn

from apps.api.config import StudioSettings
from apps.api.logging_utils import configure_studio_logging
from apps.api.main import create_app
from apps.api.services.windows_job import WindowsJobGuard

EDGE_CANDIDATE_PATHS: tuple[Path, ...] = (
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
)


def find_msedge_executable() -> str | None:
    """Locate Microsoft Edge binary on Windows."""
    from_path = shutil.which("msedge") or shutil.which("msedge.exe")
    if from_path:
        return from_path
    for candidate in EDGE_CANDIDATE_PATHS:
        if candidate.is_file():
            return str(candidate)
    return None


def pick_available_port(host: str = "127.0.0.1", preferred: int = 8765) -> int:
    """Return ``preferred`` port if free on ``host``, otherwise an OS-assigned ephemeral port."""
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
                return int(sock.getsockname()[1])
            except OSError:
                continue
    raise RuntimeError(f"No se pudo asignar puerto local en {host}.")


def wait_for_health(
    *,
    host: str,
    port: int,
    session_token: str,
    timeout_s: float = 10.0,
) -> bool:
    """Poll ``GET /api/health`` with ``X-Studio-Session`` until server responds HTTP 200."""
    url = f"http://{host}:{port}/api/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        req = urllib.request.Request(url, headers={"X-Studio-Session": session_token})
        try:
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.08)
    return False


def launch_edge_app(
    *,
    host: str,
    port: int,
    session_token: str,
    profile_dir: Path,
) -> subprocess.Popen[bytes] | None:
    """Launch dedicated Edge ``--app`` window bound to local Studio URL + ephemeral token."""
    edge = find_msedge_executable()
    if not edge:
        return None
    profile_dir.mkdir(parents=True, exist_ok=True)
    url = f"http://{host}:{port}/?token={session_token}"
    return subprocess.Popen(
        [
            edge,
            f"--app={url}",
            f"--user-data-dir={profile_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-mode",
            "--window-size=1440,920",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Concert Remaster Studio v2.0 Launcher")
    parser.add_argument("--port", type=int, default=8765, help="Preferred localhost port")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Start API server without opening msedge.exe --app",
    )
    parser.add_argument(
        "--session-token",
        default="",
        help="Optional explicit ephemeral token (auto-generated if omitted)",
    )
    args = parser.parse_args(argv)

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

    logger = configure_studio_logging()
    job_guard = WindowsJobGuard()
    job_attached = job_guard.attach_current_process()
    logger.info("Windows Job Object KILL_ON_JOB_CLOSE activo=%s", job_attached)
    if sys.platform == "win32" and not job_attached:
        logger.error("No se pudo proteger el arbol de procesos de Studio.")
        return 1

    host = "127.0.0.1"
    port = pick_available_port(host=host, preferred=args.port)
    token = args.session_token or os.environ.get("STUDIO_SESSION_TOKEN") or secrets.token_urlsafe(32)

    settings = StudioSettings(host=host, port=port, session_token=token)
    app = create_app(settings)

    uv_config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
        loop="asyncio",
        timeout_graceful_shutdown=5,
    )
    server = uvicorn.Server(uv_config)

    def _open_browser_when_ready() -> None:
        if not wait_for_health(host=host, port=port, session_token=token, timeout_s=10.0):
            logger.error("Servidor local no respondio en /api/health dentro del limite.")
            return
        logger.info("Servidor listo en http://%s:%d (SQLite WAL activo)", host, port)
        if args.no_browser:
            return
        profile_root = settings.resolved_edge_profile_dir
        try:
            profile_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=profile_root, ignore_cleanup_errors=True) as profile:
                proc = launch_edge_app(
                    host=host, port=port, session_token=token, profile_dir=Path(profile)
                )
                if proc is None:
                    logger.warning("msedge.exe no encontrado; abra http://%s:%d manualmente.", host, port)
                    return
                proc.wait()
                server.should_exit = True
        except OSError:
            logger.error("No se pudo iniciar la ventana de Microsoft Edge.")

    t = threading.Thread(target=_open_browser_when_ready, daemon=True)
    t.start()

    # Closing this handle here would kill the launcher itself before normal Python exit.
    # Windows closes it at process teardown, terminating any remaining descendants.
    server.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
