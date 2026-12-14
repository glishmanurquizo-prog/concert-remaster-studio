"""Global 4-Stage Emergency Kill-Switch for Modal Serverless (ADR-07).

Executes four deterministic containment stages:
1. Freeze local orchestration queue (injectable SQLite ``BEGIN IMMEDIATE`` hook).
2. Cancel every tracked Modal ``FunctionCall`` with ``terminate_containers=True``.
3. Stop the deployed Modal ``App`` and invoke optional secondary provider stops.
4. Poll ``modal container list --json`` and force ``modal container stop <id> -y``
   until ``live_containers == 0`` is confirmed.

All telemetry output is in technical Spanish without emojis and strictly redacted for
credential prefixes (``ak-``, ``as-``, ``hf_``, ``rpa_``, ``ya29.``).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.process_utils import hidden_subprocess_kwargs

_provider_secrets: tuple[str, ...] = ()


def register_provider_secrets(credentials: dict[str, str]) -> None:
    """Cover opaque bearer values even if a library logs them without a field name."""
    global _provider_secrets
    _provider_secrets = tuple(sorted({
        value for k in (
            "CEREBRIUM_API_KEY", "CEREBRIUM_SERVICE_ACCOUNT_TOKEN", "DAYTONA_API_KEY",
            "DEEPGRAM_API_KEY", "LIGHTNING_API_KEY", "LIGHTNING_USER_ID",
            "UPCLOUD_S3_ACCESS_KEY_ID", "UPCLOUD_S3_SECRET_ACCESS_KEY",
            "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY",
        )
        for value in (credentials.get(k), os.getenv(k)) if value
    }, key=len, reverse=True))


_SECRET_PATTERN = re.compile(
    r"(?:ak-|as-|hf_|rpa_|ya29\.|nb-|nebius_|r2_|lit_sa_|dtn_|csk_|csa_|csat_|cst_)[A-Za-z0-9._\-]{4,}"
    r"|(?i:bearer|token)\s+\S+"
    r"|(?i:daytona_api_key|deepgram_api_key|cerebrium_service_account_token|cerebrium_api_key|token(?:_id|_secret)?|secret|password|api_key|secret_access_key|access_key_id|lightning_user_id|x-amz-(?:signature|credential|security-token))"
    r"""["']?\s*[=:]\s*(?:"[^"]*"|'[^']*'|[^\s,;&"']+)"""
)


def redact_secrets(text: str) -> str:
    """Redact Modal, HuggingFace, RunPod, and Google OAuth tokens from logs/telemetry."""
    if not text:
        return text
    for value in _provider_secrets:
        text = text.replace(value, "[REDACTED]")
    return _SECRET_PATTERN.sub("[REDACTED]", text)


def redact_modal_cli_output(text: str, extra_env: dict[str, str] | None = None) -> str:
    """Remove the exact Modal credentials given to the CLI, then apply general redaction."""
    overrides = extra_env or {}
    credentials = {
        overrides.get(key, os.environ.get(key))
        for key in (
            "MODAL_TOKEN_ID",
            "MODAL_TOKEN_SECRET",
            "NEBIUS_API_KEY",
            "R2_ACCESS_KEY_ID",
            "R2_SECRET_ACCESS_KEY",
            "LIGHTNING_USER_ID",
            "LIGHTNING_API_KEY",
            "UPCLOUD_S3_ACCESS_KEY_ID",
            "UPCLOUD_S3_SECRET_ACCESS_KEY",
            "CEREBRIUM_API_KEY",
            "CEREBRIUM_SERVICE_ACCOUNT_TOKEN",
            "DAYTONA_API_KEY",
            "DEEPGRAM_API_KEY",
        )
    }
    for secret in sorted(filter(None, credentials), key=len, reverse=True):
        text = text.replace(secret, "[REDACTED]")
    return redact_secrets(text)


class StageResult(BaseModel):
    """Execution record for a single Kill-Switch containment stage."""

    stage: int
    name: str
    status: Literal["ok", "warn", "error"]
    detail: str


class KillSwitchReport(BaseModel):
    """Structured final verdict returned after executing the 4-stage / multi-cloud Kill-Switch."""

    verified_zero: bool
    live_containers: int
    nebius_live_instances: int = 0
    remaining_container_ids: list[str] = Field(default_factory=list)
    cancelled_call_ids: list[str] = Field(default_factory=list)
    stopped_container_ids: list[str] = Field(default_factory=list)
    nebius_deleted_instance_ids: list[str] = Field(default_factory=list)
    nebius_deleted_disk_ids: list[str] = Field(default_factory=list)
    nebius_actions: list[str] = Field(default_factory=list)
    stages: list[StageResult] = Field(default_factory=list)
    elapsed_s: float
    telemetry_message: str


CmdRunner = Callable[[list[str], float], tuple[int, str, str]]


def _default_cmd_runner(
    cmd: list[str],
    timeout_s: float,
    extra_env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    """Run a CLI command safely without shell=True and with optional secret env injection."""
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    completed = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        check=False,
        env=env,
        **hidden_subprocess_kwargs(),
    )
    return completed.returncode, completed.stdout, completed.stderr


def _parse_modal_containers(stdout: str, app_name: str | None = None) -> list[str]:
    """Extract live container IDs from ``modal container list --json`` output."""
    data = json.loads(stdout)
    if isinstance(data, dict):
        items = data.get("containers")
    else:
        items = data
    if not isinstance(items, list):
        raise ValueError("Respuesta de contenedores Modal invalida.")

    container_ids: list[str] = []
    for entry in items:
        if not isinstance(entry, dict):
            raise ValueError("Registro de contenedor Modal invalido.")
        cid = (
            entry.get("Container ID")
            or entry.get("container_id")
            or entry.get("id")
            or entry.get("task_id")
        )
        if not cid:
            raise ValueError("Registro de contenedor Modal sin identificador.")

        entry_app = (
            entry.get("App Name")
            or entry.get("app_name")
            or entry.get("App")
            or entry.get("app")
        )
        if app_name and entry_app != app_name:
            continue

        container_ids.append(str(cid))
    return container_ids


def _default_cancel_modal_call(call_id: str) -> None:
    """Cancel an active Modal FunctionCall and immediately terminate its container."""
    import modal  # type: ignore[import-untyped]

    fc = modal.FunctionCall.from_id(call_id)
    fc.cancel(terminate_containers=True)


class KillSwitchExecutor:
    """Orchestrates the 4-stage emergency shutdown guaranteeing ``live_containers == 0``."""

    def __init__(
        self,
        *,
        app_name: str = "concert-remaster-studio-v2",
        modal_cli: str = "modal",
        modal_env: dict[str, str] | None = None,
        freeze_queue_cb: Callable[[], None] | None = None,
        cancel_call_cb: Callable[[str], None] | None = None,
        stop_app_cb: Callable[[str], None] | None = None,
        secondary_stop_cbs: Sequence[tuple[str, Callable[[], None]]] = (),
        cmd_runner: CmdRunner | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        max_poll_attempts: int = 6,
        poll_interval_s: float = 2.0,
        cmd_timeout_s: float = 20.0,
    ) -> None:
        self.app_name = app_name
        self.modal_cli = modal_cli
        self.modal_env = modal_env
        self.freeze_queue_cb = freeze_queue_cb
        self.cancel_call_cb = cancel_call_cb or _default_cancel_modal_call
        self.stop_app_cb = stop_app_cb
        self.secondary_stop_cbs = list(secondary_stop_cbs)
        self.cmd_runner = cmd_runner or (
            lambda cmd, timeout: _default_cmd_runner(cmd, timeout, self.modal_env)
        )
        self.sleep_fn = sleep_fn
        self.max_poll_attempts = max(1, max_poll_attempts)
        self.poll_interval_s = max(0.0, poll_interval_s)
        self.cmd_timeout_s = cmd_timeout_s

    def execute(self, active_call_ids: Sequence[str] = ()) -> KillSwitchReport:
        """Run all 4 Kill-Switch stages and verify ``live_containers == 0``."""
        t0 = time.monotonic()
        stages: list[StageResult] = []
        cancelled_call_ids: list[str] = []
        stopped_container_ids: list[str] = []

        def redacted(detail: str) -> str:
            return redact_modal_cli_output(detail, self.modal_env)

        # Stage 1: Freeze local queue
        try:
            if self.freeze_queue_cb is not None:
                self.freeze_queue_cb()
                detail = "Cola local congelada correctamente."
            else:
                detail = "Sin cola local adjunta; estado de paro registrado."
            stages.append(
                StageResult(stage=1, name="freeze_local_queue", status="ok", detail=detail)
            )
        except Exception as exc:
            stages.append(
                StageResult(
                    stage=1,
                    name="freeze_local_queue",
                    status="error",
                    detail=redacted(f"Fallo al congelar cola local: {exc}"),
                )
            )

        # Stage 2: Cancel active FunctionCalls (terminate_containers=True)
        cancel_errors: list[str] = []
        for call_id in active_call_ids:
            try:
                self.cancel_call_cb(call_id)
                cancelled_call_ids.append(call_id)
            except Exception as exc:
                cancel_errors.append(redacted(f"{call_id}: {exc}"))

        if cancel_errors:
            stages.append(
                StageResult(
                    stage=2,
                    name="cancel_function_calls",
                    status="warn",
                    detail=(
                        f"Cancelados {len(cancelled_call_ids)}/{len(active_call_ids)} calls; "
                        f"incidencias: {'; '.join(cancel_errors)}"
                    ),
                )
            )
        else:
            stages.append(
                StageResult(
                    stage=2,
                    name="cancel_function_calls",
                    status="ok",
                    detail=f"Cancelados {len(cancelled_call_ids)} FunctionCalls activos.",
                )
            )

        # Stage 3: Stop Modal App + optional secondary providers (RunPod/Colab)
        stop_errors: list[str] = []
        try:
            if self.stop_app_cb is not None:
                self.stop_app_cb(self.app_name)
            else:
                rc, _, stderr = self.cmd_runner(
                    [self.modal_cli, "app", "stop", self.app_name, "-y"],
                    self.cmd_timeout_s,
                )
                if rc != 0 and "not found" not in stderr.lower():
                    stop_errors.append(
                        redacted(f"modal app stop rc={rc}: {stderr.strip()}")
                    )
        except Exception as exc:
            stop_errors.append(redacted(f"app.stop error: {exc}"))

        for provider_name, stop_cb in self.secondary_stop_cbs:
            try:
                stop_cb()
            except Exception as exc:
                stop_errors.append(redacted(f"{provider_name}: {exc}"))

        stages.append(
            StageResult(
                stage=3,
                name="stop_app_and_providers",
                status="warn" if stop_errors else "ok",
                detail=(
                    redacted(f"Detencion con alertas: {'; '.join(stop_errors)}")
                    if stop_errors
                    else f"App '{self.app_name}' y proveedores secundarios detenidos."
                ),
            )
        )

        # Stage 4: Poll `modal container list --json` and force stop until live_containers == 0
        remaining: list[str] = []
        stage4_errors: list[str] = []
        verified_zero = False

        for attempt in range(1, self.max_poll_attempts + 1):
            try:
                rc, stdout, stderr = self.cmd_runner(
                    [self.modal_cli, "container", "list", "--json"],
                    self.cmd_timeout_s,
                )
                if rc != 0:
                    stage4_errors.append(
                        redacted(f"poll #{attempt} rc={rc}: {stderr.strip()}")
                    )
                    if attempt < self.max_poll_attempts:
                        self.sleep_fn(self.poll_interval_s)
                    continue

                remaining = _parse_modal_containers(stdout, app_name=self.app_name)
            except Exception as exc:
                stage4_errors.append(redacted(f"poll #{attempt} parse/exec error: {exc}"))
                if attempt < self.max_poll_attempts:
                    self.sleep_fn(self.poll_interval_s)
                continue

            if len(remaining) == 0:
                verified_zero = True
                break

            # Force-stop every live container
            for cid in remaining:
                try:
                    stop_rc, _, stop_err = self.cmd_runner(
                        [self.modal_cli, "container", "stop", cid, "-y"],
                        self.cmd_timeout_s,
                    )
                    if stop_rc == 0:
                        if cid not in stopped_container_ids:
                            stopped_container_ids.append(cid)
                    else:
                        stage4_errors.append(
                            redacted(f"stop {cid} rc={stop_rc}: {stop_err.strip()}")
                        )
                except Exception as exc:
                    stage4_errors.append(redacted(f"stop {cid} error: {exc}"))

            if attempt < self.max_poll_attempts:
                self.sleep_fn(self.poll_interval_s)

        live_count = 0 if verified_zero else (len(remaining) if remaining else -1)
        if verified_zero:
            s4_status: Literal["ok", "warn", "error"] = "ok"
            s4_detail = (
                f"Verificado live_containers == 0 "
                f"(contenedores forzados: {len(stopped_container_ids)})."
            )
        else:
            s4_status = "error"
            s4_detail = redacted(
                f"NO se pudo confirmar live_containers == 0 "
                f"(restantes={live_count}, errores={'; '.join(stage4_errors)})."
            )

        stages.append(
            StageResult(
                stage=4,
                name="verify_zero_live_containers",
                status=s4_status,
                detail=s4_detail,
            )
        )

        elapsed_s = round(time.monotonic() - t0, 3)
        telemetry = (
            f"Kill-Switch completado en {elapsed_s:.2f}s: live_containers=0 confirmado."
            if verified_zero
            else f"ALERTA Kill-Switch ({elapsed_s:.2f}s): live_containers={live_count}; "
            f"revisar consola Modal inmediatamente."
        )

        return KillSwitchReport(
            verified_zero=verified_zero,
            live_containers=live_count,
            remaining_container_ids=[] if verified_zero else remaining,
            cancelled_call_ids=cancelled_call_ids,
            stopped_container_ids=stopped_container_ids,
            stages=stages,
            elapsed_s=elapsed_s,
            telemetry_message=redacted(telemetry),
        )


def universal_kill_switch(
    *,
    app_name: str = "concert-remaster-studio-v2",
    active_call_ids: Sequence[str] = (),
    modal_cli: str = "modal",
    modal_env: dict[str, str] | None = None,
    freeze_queue_cb: Callable[[], None] | None = None,
    cancel_call_cb: Callable[[str], None] | None = None,
    stop_app_cb: Callable[[str], None] | None = None,
    secondary_stop_cbs: Sequence[tuple[str, Callable[[], None]]] = (),
    cmd_runner: CmdRunner | None = None,
    providers: Sequence[Any] = (),
    nebius_backend: Any | None = None,
    nebius_project_id: str | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_poll_attempts: int = 6,
    poll_interval_s: float = 2.0,
    cmd_timeout_s: float = 20.0,
) -> KillSwitchReport:
    """Universal Multi-Cloud Kill-Switch (Modal 4-Stage + Nebius Strict DELETE, ADR-10 Phase C).

    - Executes full 4-stage Modal termination (``modal_live_containers == 0``).
    - If ``nebius_backend`` is provided, executes STRICT **``DELETE``** of all studio-managed
      instances AND SSD disks on Nebius AI Cloud (NEVER ``STOP``) and verifies
      ``nebius_live_instances == 0``.
    - Final ``verified_zero`` is True ONLY when BOTH ``live_containers == 0`` AND
      ``nebius_live_instances == 0``.
    """
    t0 = time.monotonic()
    executor = KillSwitchExecutor(
        app_name=app_name,
        modal_cli=modal_cli,
        modal_env=modal_env,
        freeze_queue_cb=freeze_queue_cb,
        cancel_call_cb=cancel_call_cb,
        stop_app_cb=stop_app_cb,
        secondary_stop_cbs=secondary_stop_cbs,
        cmd_runner=cmd_runner,
        sleep_fn=sleep_fn,
        max_poll_attempts=max_poll_attempts,
        poll_interval_s=poll_interval_s,
        cmd_timeout_s=cmd_timeout_s,
    )
    modal_report = executor.execute(active_call_ids=active_call_ids)
    if providers:
        from .provider_router import ShutdownError
        from .provider_router import universal_kill_switch as shutdown_workers

        try:
            workers = shutdown_workers(providers, max_poll_attempts, poll_interval_s)
        except ShutdownError as exc:
            workers = exc.report
        for key, ids in workers.remaining.items():
            detail = workers.termination_errors.get(key) or (
                "No se pudo verificar el apagado" if ids is None else f"Instancias o ejecuciones activas: {len(ids)}"
            )
            modal_report.stages.append(StageResult(
                stage=len(modal_report.stages)+1, name=key,
                status="ok" if ids == [] and key not in workers.termination_errors else "error",
                detail=detail,
            ))
        modal_report.verified_zero = modal_report.verified_zero and workers.verified_zero
        if not workers.verified_zero:
            modal_report.telemetry_message = "Apagado sin verificar. " + " ".join(
                f"{s.name}: {s.detail}" for s in modal_report.stages if s.status == "error"
            )
        modal_report.elapsed_s = round(time.monotonic() - t0, 3)
        if modal_report.verified_zero:
            modal_report.telemetry_message = (
                f"Apagado verificado en {modal_report.elapsed_s:.2f}s. "
                f"Modal y {', '.join(workers.remaining)} sin instancias activas."
            )
    if nebius_backend is None:
        return modal_report

    # Stage 5: Strict DELETE of Nebius instances and SSD disks (NEVER STOP)
    from core.vsr_cloud.providers.nebius_backend import NebiusTeardownReport

    try:
        nebius_report = nebius_backend.delete_all_studio_resources(
            project_id=nebius_project_id,
            max_poll_attempts=max_poll_attempts,
            poll_interval_s=poll_interval_s,
            sleep_fn=sleep_fn,
        )
    except Exception:
        nebius_report = NebiusTeardownReport(
            verified_zero=False, nebius_live_instances=-1,
            errors=["No se pudo verificar el borrado de recursos Nebius."],
        )
    stages = list(modal_report.stages)
    if nebius_report.verified_zero:
        neb_status: Literal["ok", "warn", "error"] = "ok"
        neb_detail = (
            f"Nebius DELETE estricto confirmado: nebius_live_instances == 0 "
            f"(instancias eliminadas: {len(nebius_report.deleted_instance_ids)}, "
            f"discos SSD eliminados: {len(nebius_report.deleted_disk_ids)})."
        )
    else:
        neb_status = "error"
        neb_detail = redact_modal_cli_output(
            f"ALERTA Nebius DELETE: nebius_live_instances={nebius_report.nebius_live_instances}, "
            f"DELETE sin confirmar para instancias o discos ({len(nebius_report.errors)} errores).",
            modal_env,
        )
    stages.append(
        StageResult(
            stage=len(stages) + 1,
            name="nebius_strict_delete",
            status=neb_status,
            detail=neb_detail,
        )
    )

    combined_zero = bool(modal_report.verified_zero and nebius_report.verified_zero)
    elapsed_s = round(time.monotonic() - t0, 3)
    telemetry = (
        f"Kill-Switch universal completado en {elapsed_s:.2f}s: "
        f"modal_live_containers=0 y nebius_live_instances=0 confirmados (DELETE estricto)."
        if combined_zero
        else f"ALERTA Kill-Switch universal ({elapsed_s:.2f}s): "
        f"modal_live_containers={modal_report.live_containers}, "
        f"nebius_live_instances={nebius_report.nebius_live_instances}; revisar consolas Cloud."
    )

    if providers and not modal_report.verified_zero:
        telemetry += " " + modal_report.telemetry_message
    return KillSwitchReport(
        verified_zero=combined_zero,
        live_containers=modal_report.live_containers,
        nebius_live_instances=nebius_report.nebius_live_instances,
        remaining_container_ids=modal_report.remaining_container_ids,
        cancelled_call_ids=modal_report.cancelled_call_ids,
        stopped_container_ids=modal_report.stopped_container_ids,
        nebius_deleted_instance_ids=list(nebius_report.deleted_instance_ids),
        nebius_deleted_disk_ids=list(nebius_report.deleted_disk_ids),
        nebius_actions=list(nebius_report.actions_issued),
        stages=stages,
        elapsed_s=elapsed_s,
        telemetry_message=redact_modal_cli_output(telemetry, modal_env),
    )
