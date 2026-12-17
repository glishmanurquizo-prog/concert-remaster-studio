"""Headless FastAPI/Uvicorn backend entrypoint for the Electron desktop shell (ADR-07).

Responsibilities:
- Enforce ``WindowsProactorEventLoopPolicy`` on Windows.
- Attach current process to a Windows Job Object (``KILL_ON_JOB_CLOSE``) so descendant
  media/picker processes never outlive the backend.
- Bind strictly to ``127.0.0.1:<port>`` with an ephemeral ``X-Studio-Session`` token
  (accepted via ``STUDIO_SESSION_TOKEN`` env var or ``--session-token`` flag; never logged).
- Emit a single secret-free JSON readiness line on stdout (``CRS_BACKEND_BIND ...``)
  and run Uvicorn cleanly without launching any browser or console window.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import secrets
import signal
import sys
from pathlib import Path
from typing import Any

import uvicorn

from apps.api.config import StudioSettings
from apps.api.launcher import (
    configure_launcher_file_logging,
    pick_available_port,
    resolve_default_launcher_log_path,
)
from apps.api.main import create_app
from apps.api.services.windows_job import WindowsJobGuard

LOOPBACK_HOST = "127.0.0.1"
READY_MARKER = "CRS_BACKEND_BIND"


def resolve_session_token(cli_token: str = "") -> str:
    """Resolve ephemeral session token from CLI, environment, or CSPRNG fallback."""
    if cli_token.strip():
        return cli_token.strip()
    env_token = os.environ.get("STUDIO_SESSION_TOKEN", "").strip()
    if env_token:
        return env_token
    return secrets.token_urlsafe(32)


def build_headless_settings(
    *,
    port: int,
    session_token: str,
    web_dist: str = "",
) -> StudioSettings:
    """Construct ``StudioSettings`` strictly bound to ``127.0.0.1``."""
    kwargs: dict[str, Any] = {
        "host": LOOPBACK_HOST,
        "port": int(port),
        "session_token": session_token,
    }
    if web_dist.strip():
        kwargs["web_dist_dir"] = Path(web_dist).resolve()
    return StudioSettings(**kwargs)


def build_uvicorn_config(app: Any, *, port: int) -> uvicorn.Config:
    """Build silent, graceful Uvicorn configuration for headless desktop execution."""
    return uvicorn.Config(
        app,
        host=LOOPBACK_HOST,
        port=int(port),
        log_level="warning",
        log_config=None,
        access_log=False,
        loop="asyncio",
        timeout_graceful_shutdown=3,
    )


def format_bind_announcement(*, host: str, port: int, pid: int) -> str:
    """Return a secret-free single-line JSON announcement for the Electron host."""
    payload = {
        "host": host,
        "port": int(port),
        "pid": int(pid),
    }
    return f"{READY_MARKER} {json.dumps(payload, separators=(',', ':'))}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Concert Remaster Studio v2.0 Headless Desktop Backend"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Preferred loopback port (0 selects an ephemeral OS port)",
    )
    parser.add_argument(
        "--session-token",
        default="",
        help="Optional explicit ephemeral token (prefers STUDIO_SESSION_TOKEN env var)",
    )
    parser.add_argument(
        "--log-file",
        default="",
        help="Path to rotating backend log file (default: data/studio_launcher.log)",
    )
    parser.add_argument(
        "--web-dist",
        default="",
        help="Optional override path for compiled frontend dist directory",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

    log_path = Path(args.log_file) if args.log_file else resolve_default_launcher_log_path()
    logger = configure_launcher_file_logging(log_path)
    logger.info("Iniciando backend headless Concert Remaster Studio v2.0 (log=%s)", log_path)

    job_guard = WindowsJobGuard()
    job_attached = job_guard.attach_current_process()
    logger.info("Windows Job Object KILL_ON_JOB_CLOSE activo=%s", job_attached)

    port = pick_available_port(host=LOOPBACK_HOST, preferred=int(args.port))
    token = resolve_session_token(args.session_token)
    settings = build_headless_settings(
        port=port,
        session_token=token,
        web_dist=args.web_dist,
    )
    app = create_app(settings)
    server = uvicorn.Server(build_uvicorn_config(app, port=port))

    def _request_graceful_exit(_signum: int, _frame: Any) -> None:
        server.should_exit = True

    with contextlib.suppress(Exception):
        signal.signal(signal.SIGTERM, _request_graceful_exit)
    with contextlib.suppress(Exception):
        signal.signal(signal.SIGINT, _request_graceful_exit)
    if hasattr(signal, "SIGBREAK"):
        with contextlib.suppress(Exception):
            signal.signal(signal.SIGBREAK, _request_graceful_exit)

    # Announce chosen loopback port to Electron parent (never include session token).
    announcement = format_bind_announcement(host=LOOPBACK_HOST, port=port, pid=os.getpid())
    with contextlib.suppress(Exception):
        sys.stdout.write(announcement + "\n")
        sys.stdout.flush()

    logger.info("Backend headless escuchando en http://%s:%d (pid=%d)", LOOPBACK_HOST, port, os.getpid())
    try:
        server.run()
    finally:
        with contextlib.suppress(Exception):
            logger.info("Backend headless Concert Remaster Studio v2.0 finalizado limpiamente.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
