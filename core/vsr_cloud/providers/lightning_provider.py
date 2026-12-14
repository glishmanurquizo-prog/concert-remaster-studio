"""One bounded Lightning Job per segment. No persistent Studio GPU."""

import json
import re
import shlex
import uuid
from typing import Any

from ..kill_switch import redact_secrets
from ..rate_card import DEFAULT_RATE_CARD, RateCard
from .base import (
    ActiveInstanceInfo,
    CloudWorkerProvider,
    ProviderCapabilities,
    SegmentDispatchHandle,
    SegmentDispatchRequest,
    SegmentStatusResult,
)

_PREFIX = "crs-vsr-"
_TERMINAL = {
    "completed": "completed",
    "failed": "failed",
    "stopped": "cancelled",
    "cancelled": "cancelled",
    "preempted": "preempted",
}


def _status(job: Any) -> str:
    value = job.status
    return str(getattr(value, "name", value)).lower()


class LightningProvider(CloudWorkerProvider):
    def __init__(
        self,
        *,
        teamspace: str,
        image: str,
        worker_env: dict[str, str],
        interruptible: bool = True,
        allow_on_demand_fallback: bool = False,
        max_concurrency: int = 2,
        rate_card: RateCard = DEFAULT_RATE_CARD,
        sdk: Any = None,
    ):
        self.teamspace = teamspace
        self.image = image
        self.worker_env = {
            key: value
            for key, value in worker_env.items()
            if key
            in {
                "AWS_ACCESS_KEY_ID",
                "AWS_SECRET_ACCESS_KEY",
                "AWS_SESSION_TOKEN",
                "S3_ENDPOINT_URL",
                "S3_REGION",
                "S3_BUCKET",
                "S3_ADDRESSING_STYLE",
                "S3_TRIAL_STARTED_AT",
            }
        }
        self.interruptible = interruptible
        self.allow_on_demand_fallback = allow_on_demand_fallback
        self.max_concurrency = max_concurrency
        self.rate_card = rate_card
        self._sdk = sdk

    @property
    def sdk(self) -> Any:
        if self._sdk is None:
            try:
                import lightning_sdk
            except ImportError as exc:
                raise RuntimeError("Se requiere lightning-sdk (extra multicloud)") from exc
            self._sdk = lightning_sdk
        return self._sdk

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            "lightning",
            "RTX PRO 6000",
            96,
            True,
            self.max_concurrency,
            self.rate_card.lightning_ondemand_usd_per_hour / 3600,
            self.rate_card.lightning_interruptible_discount if self.interruptible else 0,
        )

    def estimate_segment_cost(self, request: SegmentDispatchRequest) -> float:
        cap = self.capabilities()
        discount = 0 if self.allow_on_demand_fallback else cap.interruptible_discount
        return request.estimated_gpu_sec * cap.cost_per_gpu_sec_usd * (1 - discount)

    def _job(self, name: str) -> Any:
        return self.sdk.Job(name, teamspace=self.teamspace)

    def submit_segment(self, request: SegmentDispatchRequest) -> SegmentDispatchHandle:
        config = request.config | {"work_scale": request.scale_tier}
        payload = json.dumps(config, allow_nan=False)
        if redact_secrets(payload) != payload or re.search(
            r'(?i)"[^"]*(?:credential|password|secret|token|api_key|access_key)[^"]*"\s*:', payload
        ):
            raise ValueError("Credenciales no permitidas en la configuración del segmento")
        if len(self.list_active_instances()) >= self.max_concurrency:
            raise RuntimeError("Sin cupo Lightning")
        command = shlex.join(
            [
                "timeout",
                "-k",
                "30s",
                "1800s",
                "python",
                "-m",
                "ops.lightning_worker",
                "--job-id",
                request.job_id,
                "--segment-id",
                str(request.segment_id),
                "--artifact-prefix",
                request.artifact_prefix,
                "--config-json",
                payload,
            ]
        )
        modes = [self.interruptible]
        if self.interruptible and self.allow_on_demand_fallback:
            modes.append(False)
        for mode in modes:
            name = _PREFIX + uuid.uuid4().hex
            try:
                self.sdk.Job.run(
                    name=name,
                    teamspace=self.teamspace,
                    image=self.image,
                    command=command,
                    machine=self.sdk.Machine.RTXP_6000,
                    interruptible=mode,
                    env=self.worker_env,
                    max_run_attempts=1,
                )
            except BaseException as exc:
                # A timeout may arrive after the service accepted the submission.
                try:
                    submitted = self._job(name)
                    submitted.stop()
                except Exception:
                    raise RuntimeError(f"No se pudo verificar el apagado de {name}") from None
                if not isinstance(exc, Exception):
                    raise
                if (
                    not mode
                    or not self.allow_on_demand_fallback
                    or _status(submitted) not in {"failed", "stopped"}
                ):
                    raise RuntimeError("Falló el envío a Lightning") from None
                continue
            return SegmentDispatchHandle("lightning", name, request.job_id, request.segment_id)
        raise RuntimeError("No hay capacidad Lightning")

    def poll_segment(self, handle: SegmentDispatchHandle) -> SegmentStatusResult:
        job = self._job(handle.instance_id)
        stop = True
        try:
            status = _status(job)
            if status in _TERMINAL:
                code = getattr(job, "exit_code", None)
                terminal = "preempted" if str(code) == "75" else _TERMINAL[status]
                metrics = {
                    key: value
                    for key in ("cost_usd", "elapsed_s")
                    if isinstance((value := getattr(job, key, None)), (int, float))
                }
                return SegmentStatusResult(terminal, metrics or None)
            stop = False
            return SegmentStatusResult("running" if status == "running" else "pending")
        finally:
            if stop:
                job.stop()

    def cancel_segment(self, handle: SegmentDispatchHandle) -> None:
        self._job(handle.instance_id).stop()

    def _jobs(self) -> list[Any]:
        if not self.teamspace:
            raise RuntimeError("Falta LIGHTNING_TEAMSPACE")
        return [
            job
            for job in self.sdk.Teamspace(name=self.teamspace).list_jobs()
            if job.name.startswith(_PREFIX)
        ]

    def list_active_instances(self) -> list[ActiveInstanceInfo]:
        return [
            ActiveInstanceInfo(job.name, "lightning")
            for job in self._jobs()
            if _status(job) not in _TERMINAL
        ]

    def terminate_all(self) -> None:
        failures = []
        for job in self._jobs():
            try:
                job.stop()
            except Exception:
                failures.append(job.name)
        if failures:
            raise RuntimeError(f"Falló el apagado de {failures}")

    def health_check(self) -> bool:
        try:
            self.list_active_instances()
            return True
        except Exception:
            return False
