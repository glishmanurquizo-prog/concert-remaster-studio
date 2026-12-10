"""Safe Modal deployment script for Concert Remaster Studio v2.0.

Usage (PowerShell):
    .\\.venv\\Scripts\\python.exe ops/safe_deploy.py

Protocol:
1. Drain all active local/remote queues in SQLite via ``stop_and_drain_all_queues``.
2. Verify ``0`` live Modal containers (forcing ``modal container stop`` if any linger).
3. Run ``modal deploy core/vsr_cloud/modal_app.py`` using DPAPI Vault credentials.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

# Ensure repo root is importable when executed directly as ``python ops/safe_deploy.py``
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from apps.api.config import StudioSettings  # noqa: E402
from apps.api.db.connection import StudioDatabase  # noqa: E402
from apps.api.services.modal_orchestrator import ModalOrchestrator  # noqa: E402
from apps.api.services.vault import CredentialVault  # noqa: E402
from apps.api.services.ws_hub import StudioWebSocketHub  # noqa: E402
from core.vsr_cloud.kill_switch import (  # noqa: E402
    CmdRunner,
    redact_modal_cli_output,
)
from core.vsr_cloud.modal_app import APP_NAME  # noqa: E402


async def run_safe_deploy(
    *,
    settings: StudioSettings | None = None,
    reason: str = "actualizacion/redespliegue",
    cmd_runner: CmdRunner | None = None,
    cancel_call_cb: Callable[[str], None] | None = None,
    poll_interval_s: float = 1.0,
    max_poll_attempts: int = 5,
    on_deploy_line: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Drain queues in SQLite + Modal, verify 0 live containers, and deploy ``modal_app.py``."""
    cfg = settings or StudioSettings()
    db = StudioDatabase(cfg.resolved_db_path)
    vault = CredentialVault(cfg.resolved_vault_path)
    ws_hub = StudioWebSocketHub(db)
    orchestrator = ModalOrchestrator(
        db=db,
        vault=vault,
        ws_hub=ws_hub,
        app_name=cfg.modal_app_name or APP_NAME,
        output_dir=cfg.resolved_outputs_dir,
        cmd_runner=cmd_runner,
        cancel_call_cb=cancel_call_cb,
        auto_watch=False,
    )

    return await orchestrator.redeploy_modal_app(
        reason=reason,
        max_poll_attempts=max_poll_attempts,
        poll_interval_s=poll_interval_s,
        on_deploy_line=on_deploy_line,
    )


def _print_console(message: str, stream: TextIO) -> None:
    try:
        print(message, file=stream, flush=True)
    except UnicodeEncodeError as exc:
        encoding = exc.encoding
        escaped = message.encode(encoding, errors="backslashreplace").decode(encoding)
        print(escaped, file=stream, flush=True)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfig = getattr(stream, "reconfigure", None)
        if callable(reconfig):
            with contextlib.suppress(OSError, ValueError):
                reconfig(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Despliegue seguro de Concert Remaster Studio v2.0 en Modal."
    )
    parser.add_argument(
        "--reason",
        default="actualizacion/redespliegue",
        help="Motivo registrado en el corte automatico de colas.",
    )
    args = parser.parse_args(argv)

    try:
        report = asyncio.run(
            run_safe_deploy(
                reason=args.reason,
                on_deploy_line=lambda line: _print_console(line, sys.stdout),
            )
        )
    except Exception as exc:
        _print_console(f"[SAFE-DEPLOY] ERROR: {redact_modal_cli_output(str(exc))}", sys.stderr)
        return 1

    _print_console(report["drain"]["message"], sys.stdout)
    _print_console(
        f"[SAFE-DEPLOY] OK: '{report['app_name']}' desplegada "
        f"(contenedores previos={report['live_containers_before_deploy']}).",
        sys.stdout,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
