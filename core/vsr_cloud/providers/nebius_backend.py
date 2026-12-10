"""ADR-10 Phase C: Nebius AI Cloud Adapter (RTX PRO 6000 Blackwell + Strict DELETE FinOps).

Implements:
- Hardware preset ``gpu-rtx6000-a`` on ``ubuntu24.04-cuda13.0``.
- Modes:
  * ``on_demand``: ``$1.80/h`` all-in.
  * ``spot_capped``: mandatory ``SpotPricingPolicy`` capped strictly at ``<= $1.35/h``.
    HARD REJECTION of uncapped ``follows_spot_price`` and any cap ``> $1.35/h``.
- ``SIGTERM`` preemption handler atomically flushing completed segment checkpoints
  (``seg_XXXX.done.json``) to ``R2Store`` for zero-loss resume.
- Strict ``DELETE`` teardown of studio-managed instances AND SSD disks (NEVER ``STOP``)
  with verification loop confirming ``nebius_live_instances == 0``.
"""

from __future__ import annotations

import json
import signal
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field, model_validator

from core.vsr_cloud.providers.r2_store import R2Store

NEBIUS_GPU_PRESET: str = "gpu-rtx6000-a"
NEBIUS_OS_IMAGE: str = "ubuntu24.04-cuda13.0"
NEBIUS_ONDEMAND_USD_H: float = 1.80
NEBIUS_SPOT_MAX_CAP_USD_H: float = 1.35

STUDIO_MANAGED_LABEL_KEY: str = "managed_by"
STUDIO_MANAGED_LABEL_VAL: str = "concert-remaster-studio"

NebiusPricingMode = Literal["on_demand", "spot_capped"]


class SpotPricingPolicy(BaseModel):
    """Mandatory Nebius Spot pricing cap policy (ADR-10 Phase C).

    - PROHIBIDO ``follows_spot_price=True`` (uncapped market price following).
    - PROHIBIDO ``max_spot_usd_h > 1.35`` USD/h.
    """

    max_spot_usd_h: float = Field(default=NEBIUS_SPOT_MAX_CAP_USD_H)
    follows_spot_price: bool = Field(default=False)

    @model_validator(mode="after")
    def _enforce_adr10_spot_guardrails(self) -> SpotPricingPolicy:
        if self.follows_spot_price:
            raise ValueError(
                "PROHIBIDO (ADR-10 Fase C): 'follows_spot_price' sin techo esta vetado en Nebius; "
                f"usar SpotPricingPolicy con techo explicito <= ${NEBIUS_SPOT_MAX_CAP_USD_H:.2f}/h."
            )
        if self.max_spot_usd_h <= 0.0:
            raise ValueError(
                f"PROHIBIDO (ADR-10 Fase C): max_spot_usd_h debe ser > 0.0 (recibido {self.max_spot_usd_h})."
            )
        if self.max_spot_usd_h > NEBIUS_SPOT_MAX_CAP_USD_H:
            raise ValueError(
                f"PROHIBIDO (ADR-10 Fase C): techo Spot ${self.max_spot_usd_h:.2f}/h supera el "
                f"maximo permitido de ${NEBIUS_SPOT_MAX_CAP_USD_H:.2f}/h."
            )
        return self


class NebiusInstanceSpec(BaseModel):
    """Typed specification for launching a Nebius RTX PRO 6000 Blackwell worker."""

    project_id: str = Field(min_length=1)
    name: str = "crs-rtx6000-worker"
    pricing_mode: NebiusPricingMode = "on_demand"
    preset: str = NEBIUS_GPU_PRESET
    os_image: str = NEBIUS_OS_IMAGE
    boot_disk_size_gib: int = Field(default=200, ge=50, le=2048)
    spot_policy: SpotPricingPolicy | None = None
    follows_spot_price: bool = False
    labels: dict[str, str] = Field(
        default_factory=lambda: {STUDIO_MANAGED_LABEL_KEY: STUDIO_MANAGED_LABEL_VAL}
    )

    @model_validator(mode="after")
    def _validate_pricing_and_labels(self) -> NebiusInstanceSpec:
        if self.follows_spot_price:
            raise ValueError(
                "PROHIBIDO (ADR-10 Fase C): 'follows_spot_price' sin techo esta vetado en Nebius."
            )
        if self.pricing_mode == "spot_capped":
            if self.spot_policy is None:
                raise ValueError(
                    "PROHIBIDO (ADR-10 Fase C): el modo 'spot_capped' exige SpotPricingPolicy "
                    f"con techo <= ${NEBIUS_SPOT_MAX_CAP_USD_H:.2f}/h."
                )
        self.labels = {
            **self.labels,
            STUDIO_MANAGED_LABEL_KEY: STUDIO_MANAGED_LABEL_VAL,
        }
        return self


class NebiusTeardownReport(BaseModel):
    """Final verification report for strict Nebius DELETE teardown (instances + SSD disks)."""

    verified_zero: bool
    nebius_live_instances: int
    remaining_instance_ids: list[str] = Field(default_factory=list)
    deleted_instance_ids: list[str] = Field(default_factory=list)
    deleted_disk_ids: list[str] = Field(default_factory=list)
    actions_issued: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class NebiusApiClientProtocol(Protocol):
    """Minimal Nebius Compute v1 client interface (strictly DELETE, never STOP)."""

    def create_instance(self, payload: dict[str, Any]) -> dict[str, Any]: ...

    def list_instances(self, project_id: str) -> list[dict[str, Any]]: ...

    def delete_instance(self, instance_id: str) -> None: ...

    def list_disks(self, project_id: str) -> list[dict[str, Any]]: ...

    def delete_disk(self, disk_id: str) -> None: ...


class NebiusRestClient:
    """HTTP/JSON Nebius Compute API client using Bearer token from Vault (never logged)."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.eu-north1.nebius.cloud/compute/v1",
        timeout_s: float = 20.0,
    ) -> None:
        self._api_key = api_key.strip()
        self._base_url = base_url.rstrip("/")
        self._timeout_s = float(timeout_s)

    def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self._base_url}/{path.lstrip('/')}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            method=method.upper(),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                raw = resp.read()
                return json.loads(raw.decode("utf-8")) if raw else {}
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Nebius API {method} {path} fallo HTTP {exc.code}.") from None

    def create_instance(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "instances", payload)

    def list_instances(self, project_id: str) -> list[dict[str, Any]]:
        data = self._request("GET", f"instances?parent_id={project_id}")
        items = data.get("items") or data.get("instances") or []
        return list(items) if isinstance(items, list) else []

    def delete_instance(self, instance_id: str) -> None:
        self._request("DELETE", f"instances/{instance_id}")

    def list_disks(self, project_id: str) -> list[dict[str, Any]]:
        data = self._request("GET", f"disks?parent_id={project_id}")
        items = data.get("items") or data.get("disks") or []
        return list(items) if isinstance(items, list) else []

    def delete_disk(self, disk_id: str) -> None:
        self._request("DELETE", f"disks/{disk_id}")


def _is_studio_managed_resource(resource: dict[str, Any]) -> bool:
    """Return True when a Nebius instance or SSD disk carries our studio management label."""
    meta = resource.get("metadata") if isinstance(resource.get("metadata"), dict) else {}
    labels = resource.get("labels") or meta.get("labels") or {}
    if isinstance(labels, dict):
        if labels.get(STUDIO_MANAGED_LABEL_KEY) == STUDIO_MANAGED_LABEL_VAL:
            return True
    name = str(resource.get("name") or meta.get("name") or "")
    return name.startswith("crs-")


def _extract_resource_id(resource: dict[str, Any]) -> str:
    meta = resource.get("metadata") if isinstance(resource.get("metadata"), dict) else {}
    return str(resource.get("id") or meta.get("id") or "")


class NebiusBackend:
    """Nebius AI Cloud Blackwell worker manager with Spot cap, SIGTERM R2 checkpointing & strict DELETE."""

    def __init__(
        self,
        *,
        project_id: str,
        api_key: str = "",
        r2_store: R2Store | None = None,
        api_client: NebiusApiClientProtocol | None = None,
    ) -> None:
        self.project_id = project_id.strip()
        self._api_key = api_key.strip()
        self.r2_store = r2_store
        self._api_client = api_client
        self._completed_segments: dict[tuple[str, int], dict[str, Any]] = {}
        self._flushed_checkpoints: set[tuple[str, int]] = set()
        self.preempted: bool = False

    def _get_client(self) -> NebiusApiClientProtocol:
        if self._api_client is not None:
            return self._api_client
        if not self._api_key:
            raise RuntimeError("NEBIUS_API_KEY no configurada para operaciones Nebius AI Cloud.")
        self._api_client = NebiusRestClient(api_key=self._api_key)
        return self._api_client

    @staticmethod
    def build_instance_payload(spec: NebiusInstanceSpec) -> dict[str, Any]:
        """Construct validated Nebius Compute v1 payload for ``gpu-rtx6000-a`` / ``ubuntu24.04-cuda13.0``."""
        payload: dict[str, Any] = {
            "metadata": {
                "parent_id": spec.project_id,
                "name": spec.name,
                "labels": dict(spec.labels),
            },
            "spec": {
                "resources": {
                    "platform": "gpu-rtx6000",
                    "preset": spec.preset,
                },
                "boot_disk": {
                    "os_image": spec.os_image,
                    "size_gib": spec.boot_disk_size_gib,
                    "type": "NETWORK_SSD",
                    "auto_delete": True,
                },
                "pricing_mode": spec.pricing_mode,
            },
        }
        if spec.pricing_mode == "spot_capped":
            assert spec.spot_policy is not None
            payload["spec"]["preemptible"] = {
                "on_preemption": "DELETE",
                "priority": 1,
                "pricing_policy": {
                    "type": "SpotPricingPolicy",
                    "follows_spot_price": False,
                    "max_price_usd_per_hour": round(spec.spot_policy.max_spot_usd_h, 4),
                },
            }
        else:
            payload["spec"]["hourly_rate_usd"] = NEBIUS_ONDEMAND_USD_H
        return payload

    def provision_worker(self, spec: NebiusInstanceSpec) -> dict[str, Any]:
        """Provision a validated Nebius Blackwell worker instance."""
        payload = self.build_instance_payload(spec)
        return self._get_client().create_instance(payload)

    def register_completed_segment(
        self,
        batch_id: str,
        segment_index: int,
        payload: dict[str, Any],
    ) -> None:
        """Record a completed segment so ``SIGTERM`` can flush its checkpoint atomically to R2."""
        self._completed_segments[(batch_id, int(segment_index))] = dict(payload)

    def handle_sigterm_preemption(
        self,
        signum: int | None = None,
        _frame: Any | None = None,
    ) -> list[str]:
        """SIGTERM handler: atomically flush every completed ``seg_XXXX.done.json`` checkpoint to R2."""
        self.preempted = True
        flushed_keys: list[str] = []
        if self.r2_store is None:
            return flushed_keys

        for (batch_id, seg_idx), payload in sorted(self._completed_segments.items()):
            if (batch_id, seg_idx) in self._flushed_checkpoints:
                continue
            enriched = {
                **payload,
                "batch_id": batch_id,
                "segment_index": seg_idx,
                "preemption_sigterm": True,
                "signal": int(signum) if signum is not None else int(signal.SIGTERM),
                "flushed_at_unix": round(time.time(), 3),
            }
            key = self.r2_store.write_segment_checkpoint(batch_id, seg_idx, enriched)
            self._flushed_checkpoints.add((batch_id, seg_idx))
            flushed_keys.append(key)
        return flushed_keys

    def install_sigterm_handler(self) -> Any:
        """Install ``handle_sigterm_preemption`` on ``signal.SIGTERM`` returning prior handler."""
        return signal.signal(signal.SIGTERM, self.handle_sigterm_preemption)

    def delete_all_studio_resources(
        self,
        *,
        project_id: str | None = None,
        max_poll_attempts: int = 5,
        poll_interval_s: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> NebiusTeardownReport:
        """Issue STRICT ``DELETE`` (NEVER ``STOP``) for all studio instances and SSD disks on Nebius."""
        pid = (project_id or self.project_id).strip()
        if not pid:
            return NebiusTeardownReport(
                verified_zero=True,
                nebius_live_instances=0,
                errors=[],
            )

        client = self._get_client()
        deleted_instances: list[str] = []
        deleted_disks: list[str] = []
        actions_issued: list[str] = []
        errors: list[str] = []
        remaining_ids: list[str] = []
        verified_zero = False

        # 1. Strict DELETE on every studio-managed instance (poll until nebius_live_instances == 0)
        for attempt in range(1, max(1, max_poll_attempts) + 1):
            try:
                instances = client.list_instances(pid)
                studio_instances = [inst for inst in instances if _is_studio_managed_resource(inst)]
                remaining_ids = [
                    iid for inst in studio_instances if (iid := _extract_resource_id(inst))
                ]
            except Exception as exc:
                errors.append(f"list_instances intento #{attempt}: {exc}")
                if attempt < max_poll_attempts:
                    sleep_fn(poll_interval_s)
                continue

            if not remaining_ids:
                verified_zero = True
                break

            for iid in remaining_ids:
                try:
                    # ADR-10 Phase C: STRICT DELETE ONLY (NEVER STOP)
                    client.delete_instance(iid)
                    actions_issued.append(f"DELETE:instance:{iid}")
                    if iid not in deleted_instances:
                        deleted_instances.append(iid)
                except Exception as exc:
                    errors.append(f"DELETE instance {iid}: {exc}")

            if attempt < max_poll_attempts:
                sleep_fn(poll_interval_s)

        # 2. Strict DELETE on every studio-managed SSD disk (prevents lingering storage billing)
        try:
            disks = client.list_disks(pid)
            for disk in disks:
                if not _is_studio_managed_resource(disk):
                    continue
                did = _extract_resource_id(disk)
                if not did:
                    continue
                try:
                    client.delete_disk(did)
                    actions_issued.append(f"DELETE:disk:{did}")
                    if did not in deleted_disks:
                        deleted_disks.append(did)
                except Exception as exc:
                    errors.append(f"DELETE disk {did}: {exc}")
        except Exception as exc:
            errors.append(f"list_disks: {exc}")

        live_count = 0 if verified_zero else (len(remaining_ids) if remaining_ids else -1)
        return NebiusTeardownReport(
            verified_zero=verified_zero,
            nebius_live_instances=live_count,
            remaining_instance_ids=[] if verified_zero else remaining_ids,
            deleted_instance_ids=deleted_instances,
            deleted_disk_ids=deleted_disks,
            actions_issued=actions_issued,
            errors=errors,
        )


__all__ = [
    "NEBIUS_GPU_PRESET",
    "NEBIUS_ONDEMAND_USD_H",
    "NEBIUS_OS_IMAGE",
    "NEBIUS_SPOT_MAX_CAP_USD_H",
    "NebiusApiClientProtocol",
    "NebiusBackend",
    "NebiusInstanceSpec",
    "NebiusPricingMode",
    "NebiusRestClient",
    "NebiusTeardownReport",
    "STUDIO_MANAGED_LABEL_KEY",
    "STUDIO_MANAGED_LABEL_VAL",
    "SpotPricingPolicy",
]
