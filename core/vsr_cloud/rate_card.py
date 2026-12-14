"""FinOps Rate Card for Modal Serverless (SDK 1.7.0 Starter) and Secondary GPUs.

Empirical finding (Dec 2026, Modal SDK 1.7.0 Starter):
``Workspace.billing.rates()`` and ``Workspace.billing.summary()`` return ``None``/``False``
on Starter workspaces. Therefore this local verified rate card is the primary source of
truth, with optional live refresh when a higher-tier workspace exposes billing APIs.
"""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


def daytona_cost_usd(seconds: float, cpu: int = 8, memory_gb: int = 16, disk_gib: int = 10) -> float:
    """Conservatively bill the entire allocated disk, without assuming a free tier."""
    if cpu <= 0 or memory_gb <= 0 or disk_gib < 0 or seconds < 0:
        raise ValueError("Recursos Daytona inválidos")
    hourly = Decimal("0.0504") * cpu + Decimal("0.0162") * memory_gb + Decimal("0.000108") * disk_gib
    return float(hourly * Decimal(str(seconds)) / 3600)


def deepgram_cost_usd(seconds: float, language: str = "es") -> float:
    if seconds <= 0:
        raise ValueError("Duración de audio inválida")
    rate = Decimal("0.0052" if language == "multi" else "0.0043")
    return float(rate * Decimal(str(seconds)) / 60)


class RateCardSource(StrEnum):
    """Origin of the active FinOps tariff table."""

    LOCAL_VERIFIED = "local_verified"
    MODAL_LIVE = "modal_live"


class WorkerResourceSpec(BaseModel):
    """ADR-03 optimized container resource allocation per Stage 2 worker."""

    gpu: str = "RTX-PRO-6000"
    cpu_request: float = Field(default=2.0, gt=0.0)
    cpu_limit: float = Field(default=4.0, gt=0.0)
    memory_mib_request: int = Field(default=40960, gt=0)
    memory_mib_limit: int = Field(default=40960, gt=0)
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
    # Cerebrium interruptible, USD per second, 4 vCPU and 32 GB.
    cerebrium_l40s_usd_per_sec: float = Field(default=0.000542, gt=0)
    cerebrium_vcpu_usd_per_sec: float = Field(default=0.00000655, gt=0)
    cerebrium_memory_gb_usd_per_sec: float = Field(default=0.00000222, gt=0)

    def cerebrium_worker_usd_per_sec(self, compute_tier: str = "interruptible") -> float:
        if compute_tier != "interruptible":
            raise ValueError("Solo se permite Cerebrium interruptible. Tier protected bloqueado")
        return (self.cerebrium_l40s_usd_per_sec + 4 * self.cerebrium_vcpu_usd_per_sec
                + 32 * self.cerebrium_memory_gb_usd_per_sec)

    lightning_ondemand_usd_per_hour: float = Field(default=4.64, gt=0)
    lightning_interruptible_discount: float = Field(default=0.0, ge=0, lt=1)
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

    # Empirical throughput baselines on RTX-PRO-6000 (sm_120) calibrated from real Blackwell telemetry:
    # Measured 129f (157f padded, 2.5x, eager, Nivel 3 Ultra):
    # VAEEncode=27.17s, DiT=7.19s, VAEDecode=33.63s, Lane3(3D+SPAN+NVENC)=28.31s (96.30s + ~36.6s boot = ~$0.1375)
    stage1_cpu_sec_per_video_min: float = Field(default=12.0, gt=0.0)
    stage2_gpu_sec_per_video_min_2997p: float = Field(default=810.0, gt=0.0)
    hot_seal_gpu_sec_per_video_min: float = Field(default=6.0, gt=0.0)
    # Calibrated 600f segment components (29.97p, fixed 2.5x, eager) on RTX-PRO-6000 Blackwell:
    segment_600f_vae_encode_s_eager: float = Field(default=104.6, gt=0.0)
    segment_600f_dit_s: float = Field(default=14.4, gt=0.0)
    segment_600f_vae_decode_s_eager: float = Field(default=129.5, gt=0.0)
    segment_600f_lane3_s_by_level: dict[str, float] = Field(
        default_factory=lambda: {
            "off": 18.0,
            "analytic_v1": 22.0,
            "neural_3d_v2": 55.0,
            "span_ultra": 82.0,
        }
    )
    # Calibrated 129f canary components (157f padded, fixed 2.5x, eager) from real Blackwell run:
    canary_vae_encode_s_eager: float = Field(default=27.17, gt=0.0)
    canary_dit_s: float = Field(default=7.19, gt=0.0)
    canary_vae_decode_s_eager: float = Field(default=33.63, gt=0.0)
    canary_lane3_s_by_level: dict[str, float] = Field(
        default_factory=lambda: {
            "off": 8.5,
            "analytic_v1": 11.5,
            "neural_3d_v2": 20.5,
            "span_ultra": 28.31,
        }
    )
    canary_boot_overhead_s: float = Field(default=36.6, ge=0.0)
    # Real billable GPU-seconds per 600f segment baseline (29.97p, 2.5x, eager, Nivel 1 Analitico):
    stage2_gpu_sec_per_segment_600f_2997p: float = Field(default=270.5, gt=0.0)
    # Modal warm-pool cold-start amortization (paid once per active container per batch, not per song):
    modal_boot_sec_per_container: float = Field(default=38.0, ge=0.0)
    modal_batch_init_sec: float = Field(default=18.0, ge=0.0)
    # Acceleration multipliers (eager vs compiled/compiled_graph/TensorRT FP16):
    vae_encode_accel_multiplier: dict[str, float] = Field(
        default_factory=lambda: {
            "eager": 1.0,
            "compiled": 0.86,
            "compiled_graph": 0.82,
        }
    )
    vae_decode_accel_multiplier: dict[str, float] = Field(
        default_factory=lambda: {
            "eager": 1.0,
            "compiled": 0.82,
            "compiled_graph": 0.76,
        }
    )
    vae_decode_trt_multiplier: float = Field(default=0.58, gt=0.0)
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

    def cpu_worker_usd_per_sec(
        self,
        *,
        cpu_cores: float = 3.0,
        memory_gib: float = 6.0,
    ) -> float:
        """Compute CPU-only container USD/second (used by ``stage3_cpu_seal``)."""
        return (float(cpu_cores) * self.cpu_usd_per_core_sec) + (
            float(memory_gib) * self.ram_usd_per_gib_sec
        )

    def compute_segment_600f_gpu_sec(
        self,
        *,
        routing_multiplier: float = 1.0,
        vae_accel_mode: str = "eager",
        vae_decoder_backend: str = "compiled_graph",
        intelligence_level: str = "analytic_v1",
    ) -> float:
        """Return calibrated Blackwell GPU-seconds for one 600f 29.97p segment."""
        accel = str(vae_accel_mode or "eager").strip().lower()
        dec_backend = str(vae_decoder_backend or "compiled_graph").strip().lower()
        intel = str(intelligence_level or "analytic_v1").strip().lower()

        enc_mult = self.vae_encode_accel_multiplier.get(accel, 1.0)
        dec_mult = (
            self.vae_decode_trt_multiplier
            if dec_backend == "tensorrt_fp16"
            else self.vae_decode_accel_multiplier.get(accel, 1.0)
        )
        vsr_sec = (
            self.segment_600f_vae_encode_s_eager * enc_mult
            + self.segment_600f_dit_s
            + self.segment_600f_vae_decode_s_eager * dec_mult
        ) * float(routing_multiplier)
        lane3_sec = self.segment_600f_lane3_s_by_level.get(
            intel, self.segment_600f_lane3_s_by_level["analytic_v1"]
        )
        return round(vsr_sec + lane3_sec, 3)

    def compute_canary_129f_gpu_sec(
        self,
        *,
        routing_multiplier: float = 1.0,
        vae_accel_mode: str = "eager",
        vae_decoder_backend: str = "compiled_graph",
        intelligence_level: str = "analytic_v1",
    ) -> tuple[float, float]:
        """Return ``(compute_sec, boot_sec)`` calibrated for a 129f (157f padded) Blackwell canary."""
        accel = str(vae_accel_mode or "eager").strip().lower()
        dec_backend = str(vae_decoder_backend or "compiled_graph").strip().lower()
        intel = str(intelligence_level or "analytic_v1").strip().lower()

        enc_mult = self.vae_encode_accel_multiplier.get(accel, 1.0)
        dec_mult = (
            self.vae_decode_trt_multiplier
            if dec_backend == "tensorrt_fp16"
            else self.vae_decode_accel_multiplier.get(accel, 1.0)
        )
        vsr_sec = (
            self.canary_vae_encode_s_eager * enc_mult
            + self.canary_dit_s
            + self.canary_vae_decode_s_eager * dec_mult
        ) * float(routing_multiplier)
        lane3_sec = self.canary_lane3_s_by_level.get(
            intel, self.canary_lane3_s_by_level["analytic_v1"]
        )
        return round(vsr_sec + lane3_sec, 3), round(self.canary_boot_overhead_s, 3)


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
