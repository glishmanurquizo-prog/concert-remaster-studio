"""FinOps Rate Card for Modal Serverless (SDK 1.7.0 Starter) and Secondary GPUs.

Empirical finding (Dec 2026, Modal SDK 1.7.0 Starter):
``Workspace.billing.rates()`` and ``Workspace.billing.summary()`` return ``None``/``False``
on Starter workspaces. Therefore this local verified rate card is the primary source of
truth, with optional live refresh when a higher-tier workspace exposes billing APIs.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class RateCardSource(StrEnum):
    """Origin of the active FinOps tariff table."""

    LOCAL_VERIFIED = "local_verified"
    MODAL_LIVE = "modal_live"


class WorkerResourceSpec(BaseModel):
    """ADR-03 optimized container resource allocation per Stage 2 worker."""

    gpu: str = "RTX-PRO-6000"
    cpu_request: float = Field(default=2.0, gt=0.0)
    cpu_limit: float = Field(default=4.0, gt=0.0)
    memory_mib_request: int = Field(default=16384, gt=0)
    memory_mib_limit: int = Field(default=32768, gt=0)
    scaledown_window_s: int = Field(default=5, ge=1, le=60)

    @property
    def billable_cpu_cores(self) -> float:
        """Conservative billable CPU core estimate (midpoint between request and burst cap)."""
        return 0.5 * (self.cpu_request + self.cpu_limit)

    @property
    def billable_memory_gib(self) -> float:
        """Conservative billable memory in GiB."""
        return (0.5 * (self.memory_mib_request + self.memory_mib_limit)) / 1024.0


class RateCard(BaseModel):
    """Verified Modal December 2026 tariff card and empirical throughput baselines."""

    source: RateCardSource = RateCardSource.LOCAL_VERIFIED
    effective_date: str = "2026-12-08"
    gpu_usd_per_sec: dict[str, float] = Field(
        default_factory=lambda: {
            "RTX-PRO-6000": 0.000942,
            "B200": 0.001736,
            "L40S": 0.000542,
            "A10": 0.000306,
            "L4": 0.000222,
            "T4": 0.000164,
        }
    )
    cpu_usd_per_core_sec: float = Field(default=0.0000131, gt=0.0)
    ram_usd_per_gib_sec: float = Field(default=0.00000222, gt=0.0)
    volume_free_tier_gib: float = Field(default=1024.0, gt=0.0)
    volume_guard_gib: float = Field(default=850.0, gt=0.0)

    # Empirical throughput baselines on RTX-PRO-6000 (sm_120) with 2x2 VAE + fp16_conv3d
    stage1_cpu_sec_per_video_min: float = Field(default=12.0, gt=0.0)
    stage2_gpu_sec_per_video_min_2997p: float = Field(default=38.0, gt=0.0)
    hot_seal_gpu_sec_per_video_min: float = Field(default=6.0, gt=0.0)
    # Real billable GPU-seconds per 600f segment (29.97p, 2.5x): billed per segment, parallel or not.
    stage2_gpu_sec_per_segment_600f_2997p: float = Field(default=95.0, gt=0.0)
    segment_useful_frames: int = Field(default=600, gt=0)
    max_parallel_gpus: int = Field(default=9, gt=0)
    vfi_rife_addon_usd_per_video_min: float = Field(default=0.030, ge=0.0)

    # ADR-10 Phase C: Nebius AI Cloud (gpu-rtx6000-a) + Cloudflare R2 ($0.00 egress)
    nebius_ondemand_usd_per_hour: float = Field(default=1.80, gt=0.0)
    nebius_spot_capped_usd_per_hour: float = Field(default=1.35, gt=0.0, le=1.35)
    nebius_boot_overhead_sec: float = Field(default=180.0, ge=0.0)
    r2_egress_usd_per_gb: float = Field(default=0.0, ge=0.0)
    nebius_archive_threshold_hours: float = Field(default=10.0, gt=0)

    def nebius_usd_per_sec(self, *, spot_capped: bool = False) -> float:
        """Return Nebius all-in USD/second (On-Demand $1.80/h or Spot Capped <= $1.35/h)."""
        hourly = self.nebius_spot_capped_usd_per_hour if spot_capped else self.nebius_ondemand_usd_per_hour
        return hourly / 3600.0

    def gpu_rate(self, gpu_name: str) -> float:
        """Return USD/second for ``gpu_name`` or raise ``KeyError`` if unknown/banned."""
        if gpu_name == "A10G":
            raise ValueError("GPU 'A10G' is prohibited by ADR-03; use ['L4', 'A10', 'T4', 'L40S'].")
        if gpu_name not in self.gpu_usd_per_sec:
            raise KeyError(f"Unknown GPU tariff for '{gpu_name}'.")
        return self.gpu_usd_per_sec[gpu_name]

    def worker_usd_per_sec(self, spec: WorkerResourceSpec | None = None) -> float:
        """Compute total container USD/second (GPU + CPU + RAM)."""
        s = spec or WorkerResourceSpec()
        gpu_cost = self.gpu_rate(s.gpu)
        cpu_cost = s.billable_cpu_cores * self.cpu_usd_per_core_sec
        ram_cost = s.billable_memory_gib * self.ram_usd_per_gib_sec
        return gpu_cost + cpu_cost + ram_cost


DEFAULT_RATE_CARD = RateCard()


def _fetch_modal_live_rates() -> dict[str, Any] | None:
    """Best-effort optional query to Modal billing API (returns None on Starter plans)."""
    try:
        import modal  # type: ignore[import-untyped]

        workspace = getattr(modal, "Workspace", None)
        billing = getattr(workspace, "billing", None) if workspace is not None else None
        rates_fn = getattr(billing, "rates", None) if billing is not None else None
        if not callable(rates_fn):
            return None
        payload = rates_fn()
        if not payload or not isinstance(payload, dict):
            return None
        return payload
    except Exception:
        return None


def load_rate_card(
    *,
    try_live_modal: bool = False,
    live_fetcher: Callable[[], dict[str, Any] | None] | None = None,
) -> RateCard:
    """Return active ``RateCard`` using local verified rates as primary source.

    When ``try_live_modal=True``, attempts optional refresh via ``live_fetcher`` (or
    ``Workspace.billing.rates()``). Any ``None``/``False`` response or error silently
    preserves ``DEFAULT_RATE_CARD``.
    """
    if not try_live_modal:
        return DEFAULT_RATE_CARD.model_copy(deep=True)

    fetcher = live_fetcher if live_fetcher is not None else _fetch_modal_live_rates
    try:
        live = fetcher()
    except Exception:
        return DEFAULT_RATE_CARD.model_copy(deep=True)

    if not live or not isinstance(live, dict):
        return DEFAULT_RATE_CARD.model_copy(deep=True)

    updated_gpus = dict(DEFAULT_RATE_CARD.gpu_usd_per_sec)
    live_gpus = live.get("gpu_usd_per_sec")
    if isinstance(live_gpus, dict):
        for gpu_name, rate in live_gpus.items():
            if gpu_name != "A10G" and isinstance(rate, (int, float)) and rate > 0:
                updated_gpus[str(gpu_name)] = float(rate)

    cpu_rate = live.get("cpu_usd_per_core_sec")
    ram_rate = live.get("ram_usd_per_gib_sec")

    return DEFAULT_RATE_CARD.model_copy(
        update={
            "source": RateCardSource.MODAL_LIVE,
            "gpu_usd_per_sec": updated_gpus,
            "cpu_usd_per_core_sec": (
                float(cpu_rate)
                if isinstance(cpu_rate, (int, float)) and cpu_rate > 0
                else DEFAULT_RATE_CARD.cpu_usd_per_core_sec
            ),
            "ram_usd_per_gib_sec": (
                float(ram_rate)
                if isinstance(ram_rate, (int, float)) and ram_rate > 0
                else DEFAULT_RATE_CARD.ram_usd_per_gib_sec
            ),
        }
    )
