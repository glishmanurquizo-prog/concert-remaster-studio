"""Cerebrium asynchronous runs and service-account control plane."""

import re
import threading
from typing import Any

import httpx

from ..rate_card import DEFAULT_RATE_CARD, RateCard
from .base import (
    ActiveInstanceInfo,
    CloudWorkerProvider,
    ProviderCapabilities,
    SegmentDispatchHandle,
    SegmentDispatchRequest,
    SegmentStatusResult,
)


class MissingServiceToken(RuntimeError):
    def __init__(self):
        super().__init__(
            "Falta el token de cuenta de servicio de Cerebrium para cancelar remotamente y verificar el apagado"
        )


def _id(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", value):
        raise ValueError("Identificador Cerebrium no válido")
    return value


_SUBMIT_LOCK = threading.Lock()


class CerebriumProvider(CloudWorkerProvider):
    def __init__(
        self,
        *,
        endpoint: str,
        api_key: str,
        service_token: str = "",
        compute_tier: str = "interruptible",
        rate_card: RateCard = DEFAULT_RATE_CARD,
        http: Any = httpx,
        run_ids: tuple[str, ...] = (),
    ):
        self.rate = rate_card.cerebrium_worker_usd_per_sec(compute_tier)
        self.endpoint = endpoint.rstrip("/")
        self._key = api_key
        self._token = service_token
        self._http = http
        self._runs = set(run_ids)

    def _app(self, version: int = 2) -> str:
        if not self._token.strip():
            raise MissingServiceToken()
        match = re.fullmatch(
            r"https://[a-zA-Z0-9.-]+\.cerebrium\.ai/v4/([\w-]+)/([\w-]+)/run_segment", self.endpoint
        )
        if not match:
            raise ValueError("Configure CEREBRIUM_ENDPOINT con la URL de run_segment")
        project, app = match.groups()
        return f"https://rest.cerebrium.ai/v{version}/projects/{project}/apps/{app}"

    def _request(self, method: str, url: str, **kwargs: Any) -> Any:
        key = self._key if method == "POST" else self._token
        try:
            response = self._http.request(
                method,
                url,
                headers={"Authorization": f"Bearer {key}"},
                timeout=20,
                follow_redirects=False,
                **kwargs,
            )
            response.raise_for_status()
            if method != "DELETE":
                return response.json()
        except Exception:
            raise RuntimeError("Error HTTP de Cerebrium") from None

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities("cerebrium", "L40S", 48, True, 5, self.rate)

    def estimate_segment_cost(self, request: SegmentDispatchRequest) -> float:
        if request.scale_tier != "2.0x":
            raise ValueError("L40S solo admite 2.0x. 2.5x requiere 80 GB de VRAM")
        return request.estimated_gpu_sec * self.rate

    def submit_segment(self, request: SegmentDispatchRequest) -> SegmentDispatchHandle:
        self.estimate_segment_cost(request)
        self._app()
        if not self._key or len(self._runs) >= 5:
            raise RuntimeError("Falta clave API o cupo Cerebrium")
        payload = dict(
            job_id=request.job_id,
            segment_id=request.segment_id,
            artifact_prefix=request.artifact_prefix,
            config=request.config | {"work_scale": request.scale_tier},
        )
        # Serialize snapshot + acceptance across local batches sharing this app.
        with _SUBMIT_LOCK:
            before = self._active_runs() | self._runs
            try:
                result = self._request("POST", self.endpoint, params={"async": "true"}, json=payload)
                run = _id(result["run_id"])
            except Exception:
                new_runs = self._active_runs() - before
                self._runs.update(new_runs)
                failures = 0
                for orphan in new_runs:
                    try:
                        self.cancel_segment(SegmentDispatchHandle("cerebrium", orphan, "", 0))
                        self._runs.discard(orphan)
                    except Exception:
                        failures += 1
                if failures:
                    raise RuntimeError("Cancelación de Cerebrium sin confirmar") from None
                raise
            self._runs.add(run)
        return SegmentDispatchHandle("cerebrium", run, request.job_id, request.segment_id)

    def poll_segment(self, handle: SegmentDispatchHandle) -> SegmentStatusResult:
        run = self._request("GET", f"{self._app()}/runs/{_id(handle.instance_id)}")
        status = run["status"].lower()
        status = {
            "success": "completed",
            "failure": "failed",
            "canceled": "cancelled",
            "queued": "pending",
            "processing": "running",
            "interrupted": "preempted",
        }.get(status, status)
        if str(run.get("exitCode")) == "75":
            status = "preempted"
        if status in {"pending", "running"}:
            return SegmentStatusResult(status)
        if status not in {"completed", "failed", "cancelled", "preempted"}:
            raise RuntimeError("Estado de ejecución Cerebrium desconocido")
        self._runs.discard(handle.instance_id)
        return SegmentStatusResult(
            status, {k: run[k] for k in ("runtimeMs", "cost_usd") if k in run}
        )

    def cancel_segment(self, handle: SegmentDispatchHandle) -> None:
        self._request("DELETE", f"{self._app()}/runs/{_id(handle.instance_id)}")

    def list_active_instances(self) -> list[ActiveInstanceInfo]:
        containers = self._request("GET", self._app(3) + "/containers/active")
        if not isinstance(containers, list):
            raise RuntimeError("Lista de contenedores no verificable")
        ids = [_id(c["containerId"]) for c in containers]
        return [ActiveInstanceInfo(cid, "cerebrium") for cid in ids]

    def _active_runs(self) -> set[str]:
        active = set()
        params = {}
        seen = set()
        while True:
            page = self._request("GET", self._app() + "/runs", params=params)
            if not isinstance(page["items"], list) or page.get("hitMaxLoops"):
                raise RuntimeError("Lista de ejecuciones incompleta")
            for run in page["items"]:
                if run["status"].lower() not in {
                    "success",
                    "completed",
                    "failure",
                    "failed",
                    "cancelled",
                    "canceled",
                    "preempted",
                }:
                    active.add(_id(run["id"]))
            if not page.get("nextToken"):
                return active
            if page["nextToken"] in seen:
                raise RuntimeError("Paginación Cerebrium no verificable")
            seen.add(page["nextToken"])
            params = {"nextToken": page["nextToken"]}

    def verify_shutdown(self) -> list[ActiveInstanceInfo]:
        active = self._active_runs()
        for run in self._runs.copy():
            if run not in active:
                if self.poll_segment(SegmentDispatchHandle("cerebrium", run, "", 0)).status in {
                    "running",
                    "pending",
                }:
                    active.add(run)
        return self.list_active_instances() + [
            ActiveInstanceInfo(run, "cerebrium") for run in active
        ]

    def terminate_all(self) -> None:
        failures = 0
        self._app()
        try:
            self._runs.update(self._active_runs())
        except Exception:
            failures += 1
        for run in self._runs.copy():
            try:
                self.cancel_segment(SegmentDispatchHandle("cerebrium", run, "", 0))
            except Exception:
                failures += 1
        for container in self.list_active_instances():
            try:
                self._request("DELETE", self._app() + "/containers/" + container.instance_id)
            except Exception:
                failures += 1
        if failures:
            raise RuntimeError("Apagado incompleto de Cerebrium")

    def health_check(self) -> bool:
        try:
            self.list_active_instances()
            return bool(self._key)
        except Exception:
            return False
