"""FinOps Pre-Calculator and Pre-Flight Budget Guard (ADR-03 / ADR-07).

Enforces:
- Blocking rule ``est_usd * 1.15 > max_usd_cap`` (HTTP 409 Conflict unless overridden).
- Daily spend cap ``spent_today_usd + est_usd * 1.15 > max_daily_usd``.
- Rolling Volume v2 cap ``projected_volume_gib > 850.0`` (of 1,024 GiB free tier).
- Validation against banned Modal hidden cost multipliers (Sandboxes, non-preemptible,
  region pinning, GPU snapshots, A10G).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from enum import StrEnum
from fractions import Fraction
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.vsr_cloud.rate_card import (
    DEFAULT_RATE_CARD,
    RateCard,
    RateCardSource,
    WorkerResourceSpec,
)


class TemporalPolicy(StrEnum):
    """ADR-04 temporal policies impacting Stage 2 frame volume and Modal cost."""

    IVTC_23976 = "23.976p"  # -20% cost vs 29.97p
    STANDARD_2997 = "29.97p"  # 1.0x baseline
    HERO_5994 = "59.94p_hero_2x"  # 2.0x native SeedVR2, omits RIFE


_TEMPORAL_FRAME_MULTIPLIER: dict[TemporalPolicy, float] = {
    TemporalPolicy.IVTC_23976: 24.0 / 30.0,  # exact 0.80 (-20%)
    TemporalPolicy.STANDARD_2997: 1.0,
    TemporalPolicy.HERO_5994: 2.0,
}


class VsrRoutingPolicy(StrEnum):
    """ADR-10 Phase A+ VSR spatial routing impacting Stage 2 VAE/DiT GPU time and USD."""

    FIXED_2_5X = "fixed_2_5x"          # 1.00x native 1800x1200 (640x960 tiles)
    ADAPTIVE_2X_2_5X = "adaptive_2x_2_5x"  # ~0.73x (-20% to -35% time/USD)
    FIXED_2_0X = "fixed_2_0x"          # ~0.65x (-35% time/USD)


_VSR_ROUTING_GPU_MULTIPLIER: dict[VsrRoutingPolicy, float] = {
    VsrRoutingPolicy.FIXED_2_5X: 1.0,
    VsrRoutingPolicy.ADAPTIVE_2X_2_5X: 0.73,
    VsrRoutingPolicy.FIXED_2_0X: 0.65,
}


class IntelligenceLevelPolicy(StrEnum):
    """ADR-09 scene-aware finishing intelligence level."""

    OFF = "off"
    ANALYTIC_V1 = "analytic_v1"
    NEURAL_3D_V2 = "neural_3d_v2"
    SPAN_ULTRA = "span_ultra"


CloudProvider = Literal["modal", "nebius_ondemand", "nebius_spot_capped"]
VALID_CLOUD_PROVIDERS: tuple[CloudProvider, ...] = (
    "modal",
    "nebius_ondemand",
    "nebius_spot_capped",
)
DEFAULT_CLOUD_PROVIDER: CloudProvider = "modal"


def normalize_cloud_provider(raw: str | None = None) -> CloudProvider:
    """Resolve cloud provider identifier with safe default ``'modal'``."""
    cleaned = str(raw or DEFAULT_CLOUD_PROVIDER).strip().lower()
    if cleaned in VALID_CLOUD_PROVIDERS:
        return cleaned  # type: ignore[return-value]
    return DEFAULT_CLOUD_PROVIDER


class CloudProviderQuote(BaseModel):
    """Single provider cost & billing quote for ADR-10 Phase C multi-cloud comparison."""

    provider: CloudProvider
    label: str
    estimated_usd: float
    buffered_usd: float
    hourly_rate_usd: float
    egress_usd: float = 0.0
    savings_vs_modal_usd: float = 0.0
    savings_vs_modal_pct: float = 0.0


class CloudArbitrageComparison(BaseModel):
    """Side-by-side FinOps comparison across Modal, Nebius On-Demand, and Nebius Spot Capped."""

    selected_provider: CloudProvider
    recommended_provider: CloudProvider
    recommendation_reason: str
    song_count: int
    is_canary: bool = False
    modal: CloudProviderQuote
    nebius_ondemand: CloudProviderQuote
    nebius_spot_capped: CloudProviderQuote


class SongEstimateInput(BaseModel):
    """Input descriptor for pre-calculating one song's cloud remaster cost."""

    song_id: str
    duration_s: float = Field(..., gt=0.0)
    total_frames: int | None = Field(default=None, gt=0)
    temporal_policy: TemporalPolicy = TemporalPolicy.STANDARD_2997
    enable_rife_vfi: bool = False
    estimated_temp_gib: float = Field(default=4.5, ge=0.0)
    vsr_routing_mode: VsrRoutingPolicy = VsrRoutingPolicy.FIXED_2_5X
    intelligence_level: IntelligenceLevelPolicy = IntelligenceLevelPolicy.ANALYTIC_V1
    vae_accel_mode: str = "eager"
    vae_decoder_backend: str = "compiled_graph"


class BudgetPolicy(BaseModel):
    """User-configured FinOps guardrails (ADR-03 / ADR-07)."""

    max_usd_cap: float = Field(default=10.0, gt=0.0)
    max_daily_usd: float = Field(default=25.0, gt=0.0)
    spent_today_usd: float = Field(default=0.0, ge=0.0)
    current_volume_gib: float = Field(default=0.0, ge=0.0)
    max_volume_gib: float = Field(default=850.0, gt=0.0, le=1024.0)
    safety_margin: float = Field(default=1.15, ge=1.0)
    budget_override_ack: bool = False


class CostEstimate(BaseModel):
    """Itemized FinOps pre-calculation for a batch of songs."""

    song_count: int
    total_video_minutes: float
    stage1_usd: float
    stage2_gpu_usd: float
    stage2_cpu_ram_usd: float
    boot_overhead_usd: float = 0.0
    boot_amortization_savings_usd: float = 0.0
    vfi_usd: float
    seal_usd: float
    estimated_usd: float
    buffered_usd: float
    safety_margin: float
    projected_volume_gib: float
    rate_card_source: RateCardSource
    intelligence_level: str = "analytic_v1"
    enable_rife_vfi: bool = False
    total_segments: int = 0
    max_parallel_gpus: int = 1
    gpu_seconds_billable: float = 0.0
    eta_wall_s: float = 0.0


class BudgetDecision(BaseModel):
    """Result of evaluating the FinOps pre-flight gate."""

    allowed: bool
    http_status: int
    reasons: list[str] = Field(default_factory=list)
    estimate: CostEstimate


class BudgetExceededError(RuntimeError):
    """Raised when ``enforce_budget_guard`` blocks a launch (HTTP 409 Conflict)."""

    def __init__(self, decision: BudgetDecision) -> None:
        self.decision = decision
        self.http_status = decision.http_status
        summary = "; ".join(decision.reasons) or "Limite financiero excedido."
        super().__init__(summary)


def estimate_batch_cost(
    songs: Sequence[SongEstimateInput],
    *,
    rate_card: RateCard | None = None,
    worker_spec: WorkerResourceSpec | None = None,
    safety_margin: float = 1.15,
    current_volume_gib: float = 0.0,
    cloud_provider: CloudProvider = DEFAULT_CLOUD_PROVIDER,
) -> CostEstimate:
    """Compute deterministic pre-flight cost breakdown for Modal or Nebius + R2."""
    if not songs:
        raise ValueError("At least one song is required for batch cost estimation.")

    rc = rate_card or DEFAULT_RATE_CARD
    spec = worker_spec or WorkerResourceSpec()
    provider = normalize_cloud_provider(cloud_provider)

    if provider == "modal":
        gpu_rate = rc.gpu_rate(spec.gpu)
        cpu_ram_rate = (
            spec.billable_cpu_cores * rc.cpu_usd_per_core_sec
            + spec.billable_memory_gib * rc.ram_usd_per_gib_sec
        )
        stage1_cpu_rate = 2.0 * rc.cpu_usd_per_core_sec + 4.0 * rc.ram_usd_per_gib_sec
        rife_scale = 1.0
        boot_overhead_usd = 0.0
    else:
        is_spot = provider == "nebius_spot_capped"
        # Nebius is all-in per GPU hour ($1.80/h On-Demand or <= $1.35/h Spot) + $0.00 R2 egress
        gpu_rate = rc.nebius_usd_per_sec(spot_capped=is_spot)
        cpu_ram_rate = 0.0
        stage1_cpu_rate = 0.0
        modal_worker_rate = max(1e-9, rc.worker_usd_per_sec(spec))
        rife_scale = gpu_rate / modal_worker_rate
        # Fixed VM boot + container warmup overhead amortized across the concert batch
        boot_overhead_usd = rc.nebius_boot_overhead_sec * gpu_rate

    total_minutes = 0.0
    stage1_usd = 0.0
    stage2_gpu_usd = 0.0
    stage2_cpu_ram_usd = 0.0
    vfi_usd = 0.0
    seal_usd = 0.0
    temp_gib = 0.0
    total_segments = 0
    gpu_seconds = 0.0
    segment_groups: list[tuple[float, int]] = []
    per_song_segments: list[int] = []

    for song in songs:
        minutes = song.duration_s / 60.0
        total_minutes += minutes
        temp_gib += song.estimated_temp_gib

        # Stage 1 CPU preparation
        s1_sec = minutes * rc.stage1_cpu_sec_per_video_min
        stage1_usd += s1_sec * stage1_cpu_rate

        # Stage 2 Blackwell VSR scaled by temporal policy, ADR-10 routing, VAE accel/TRT & ADR-09 level
        # Probed frame counts already reflect the source cadence.
        mult = 1.0 if song.total_frames is not None else _TEMPORAL_FRAME_MULTIPLIER[song.temporal_policy]
        routing_mult = _VSR_ROUTING_GPU_MULTIPLIER[song.vsr_routing_mode]
        # Billable GPU time = sum over ALL segments (parallelism only lowers wall-clock ETA).
        frames = song.total_frames or max(1, round(Fraction(str(song.duration_s)) * Fraction(30000, 1001)))
        segments = math.ceil(Fraction(frames, rc.segment_useful_frames))
        per_song_segments.append(segments)
        base_seg_sec = rc.compute_segment_600f_gpu_sec(
            routing_multiplier=routing_mult,
            vae_accel_mode=song.vae_accel_mode,
            vae_decoder_backend=song.vae_decoder_backend,
            intelligence_level=song.intelligence_level.value,
        )
        seg_sec = base_seg_sec * mult
        s2_sec = segments * seg_sec
        gpu_seconds += s2_sec
        segment_groups.append((seg_sec, segments))
        stage2_gpu_usd += s2_sec * gpu_rate
        stage2_cpu_ram_usd += s2_sec * cpu_ram_rate

        # Optional RIFE v4.25 TRT VFI on warm RTX (omitted if already native 59.94p Hero 2x)
        if song.enable_rife_vfi and song.temporal_policy != TemporalPolicy.HERO_5994:
            vfi_usd += minutes * rc.vfi_rife_addon_usd_per_video_min * rife_scale

        # Stage 3 Hot RTX Seal (0 s Pending on warm worker)
        seal_sec = minutes * rc.hot_seal_gpu_sec_per_video_min
        seal_usd += seal_sec * (gpu_rate + cpu_ram_rate)

    # Pack the longest segments first. Each wave takes as long as its slowest segment.
    waves = 0
    eta_wall_s = 0.0
    for seg_sec, segments in sorted(segment_groups, reverse=True):
        total_segments += segments
        new_waves = math.ceil(Fraction(total_segments, rc.max_parallel_gpus))
        eta_wall_s += (new_waves - waves) * seg_sec
        waves = new_waves

    # Boot amortization: queueing 2+ songs in a single batch reuses warm containers instead of
    # paying container cold-start + batch init overhead once per individual song.
    worker_rate = gpu_rate + cpu_ram_rate
    if provider == "modal":
        batch_boot_containers = min(total_segments, rc.max_parallel_gpus)
        batch_boot_s = batch_boot_containers * rc.modal_boot_sec_per_container + rc.modal_batch_init_sec
        standalone_boot_s = sum(
            min(seg_cnt, rc.max_parallel_gpus) * rc.modal_boot_sec_per_container + rc.modal_batch_init_sec
            for seg_cnt in per_song_segments
        )
        boot_saved_s = max(0.0, standalone_boot_s - batch_boot_s)
        boot_overhead_usd = batch_boot_s * worker_rate
        boot_amortization_savings_usd = boot_saved_s * worker_rate
        eta_wall_s += rc.modal_boot_sec_per_container
    else:
        # Nebius VM boot paid once per batch rather than once per song
        standalone_boot_usd = len(songs) * boot_overhead_usd
        boot_amortization_savings_usd = max(0.0, standalone_boot_usd - boot_overhead_usd)
        eta_wall_s += rc.nebius_boot_overhead_sec

    estimated_usd = (
        stage1_usd
        + stage2_gpu_usd
        + stage2_cpu_ram_usd
        + boot_overhead_usd
        + vfi_usd
        + seal_usd
    )
    buffered_usd = estimated_usd * safety_margin

    return CostEstimate(
        song_count=len(songs),
        total_segments=total_segments,
        max_parallel_gpus=rc.max_parallel_gpus,
        gpu_seconds_billable=round(gpu_seconds, 3),
        eta_wall_s=round(eta_wall_s, 3),
        total_video_minutes=round(total_minutes, 4),
        stage1_usd=round(stage1_usd, 6),
        stage2_gpu_usd=round(stage2_gpu_usd, 6),
        stage2_cpu_ram_usd=round(stage2_cpu_ram_usd, 6),
        boot_overhead_usd=round(boot_overhead_usd, 6),
        boot_amortization_savings_usd=round(boot_amortization_savings_usd, 6),
        vfi_usd=round(vfi_usd, 6),
        seal_usd=round(seal_usd, 6),
        estimated_usd=round(estimated_usd, 6),
        buffered_usd=buffered_usd,
        safety_margin=safety_margin,
        projected_volume_gib=current_volume_gib + temp_gib,
        rate_card_source=rc.source,
        intelligence_level=songs[0].intelligence_level.value,
        enable_rife_vfi=any(
            s.enable_rife_vfi and s.temporal_policy != TemporalPolicy.HERO_5994 for s in songs
        ),
    )


def compare_cloud_providers(
    songs: Sequence[SongEstimateInput],
    *,
    selected_provider: CloudProvider = DEFAULT_CLOUD_PROVIDER,
    is_canary: bool = False,
    rate_card: RateCard | None = None,
    worker_spec: WorkerResourceSpec | None = None,
    safety_margin: float = 1.15,
    modal_override_usd: float | None = None,
) -> CloudArbitrageComparison:
    """Compare real USD costs across Modal, Nebius On-Demand ($1.80/h), and Nebius Spot (<= $1.35/h).

    FinOps Policy (ADR-10 Phase C):
    - Canaries and batches through 10 hours default to Modal Serverless.
    - Archive batches over 10 hours can favor Nebius + Cloudflare R2.
    """
    rc = rate_card or DEFAULT_RATE_CARD
    spec = worker_spec or WorkerResourceSpec()
    sel = normalize_cloud_provider(selected_provider)

    est_modal = estimate_batch_cost(
        songs,
        rate_card=rc,
        worker_spec=spec,
        safety_margin=safety_margin,
        cloud_provider="modal",
    )
    modal_usd = float(modal_override_usd) if modal_override_usd is not None else est_modal.estimated_usd
    modal_buf = round(modal_usd * safety_margin, 6)

    est_neb_od = estimate_batch_cost(
        songs,
        rate_card=rc,
        worker_spec=spec,
        safety_margin=safety_margin,
        cloud_provider="nebius_ondemand",
    )
    est_neb_spot = estimate_batch_cost(
        songs,
        rate_card=rc,
        worker_spec=spec,
        safety_margin=safety_margin,
        cloud_provider="nebius_spot_capped",
    )

    modal_hourly = round(rc.worker_usd_per_sec(spec) * 3600.0, 2)

    def _quote(
        provider: CloudProvider,
        label: str,
        est_usd: float,
        buf_usd: float,
        hourly: float,
    ) -> CloudProviderQuote:
        sav_usd = round(modal_usd - est_usd, 6)
        sav_pct = round((sav_usd / modal_usd) * 100.0, 1) if modal_usd > 0 else 0.0
        return CloudProviderQuote(
            provider=provider,
            label=label,
            estimated_usd=round(est_usd, 6),
            buffered_usd=round(buf_usd, 6),
            hourly_rate_usd=hourly,
            egress_usd=0.0,
            savings_vs_modal_usd=sav_usd,
            savings_vs_modal_pct=sav_pct,
        )

    q_modal = _quote("modal", "Modal Serverless (Zero-Idle)", modal_usd, modal_buf, modal_hourly)
    q_od = _quote(
        "nebius_ondemand",
        "Nebius On-Demand ($1.80/h) + R2",
        est_neb_od.estimated_usd,
        est_neb_od.buffered_usd,
        rc.nebius_ondemand_usd_per_hour,
    )
    q_spot = _quote(
        "nebius_spot_capped",
        "Nebius Spot Acotado (<= $1.35/h) + R2",
        est_neb_spot.estimated_usd,
        est_neb_spot.buffered_usd,
        rc.nebius_spot_capped_usd_per_hour,
    )

    song_count = len(songs)
    hours = sum(song.duration_s for song in songs) / 3600
    if is_canary or hours <= rc.nebius_archive_threshold_hours or q_spot.savings_vs_modal_usd <= 0:
        recommended: CloudProvider = "modal"
        reason = (
            "Modal Serverless recomendado para este lote: "
            "arranque rapido y Zero-Idle (scaledown_window=5)."
        )
    else:
        recommended = "nebius_spot_capped"
        reason = (
            f"Nebius + Cloudflare R2 para archivo de {hours:.1f} h: "
            f"ahorro estimado de ${q_spot.savings_vs_modal_usd:.2f} USD ({q_spot.savings_vs_modal_pct:.1f}%) "
            f"en Spot <= $1.35/h o ${q_od.savings_vs_modal_usd:.2f} USD en On-Demand ($1.80/h) con $0 egress."
        )

    return CloudArbitrageComparison(
        selected_provider=sel,
        recommended_provider=recommended,
        recommendation_reason=reason,
        song_count=song_count,
        is_canary=is_canary,
        modal=q_modal,
        nebius_ondemand=q_od,
        nebius_spot_capped=q_spot,
    )


def evaluate_budget_guard(
    songs: Sequence[SongEstimateInput],
    policy: BudgetPolicy,
    *,
    rate_card: RateCard | None = None,
    worker_spec: WorkerResourceSpec | None = None,
    cloud_provider: CloudProvider = DEFAULT_CLOUD_PROVIDER,
) -> BudgetDecision:
    """Evaluate batch estimate against ADR-03/ADR-07 financial and Volume guardrails."""
    estimate = estimate_batch_cost(
        songs,
        rate_card=rate_card,
        worker_spec=worker_spec,
        safety_margin=policy.safety_margin,
        current_volume_gib=policy.current_volume_gib,
        cloud_provider=cloud_provider,
    )

    reasons: list[str] = []
    hard_block = False

    # 1. Rolling Volume v2 cap (850 GiB of 1,024 GiB free tier) — hard block
    if estimate.projected_volume_gib > policy.max_volume_gib:
        hard_block = True
        reasons.append(
            f"Bloqueo de Volumen v2: uso proyectado {estimate.projected_volume_gib:.1f} GiB "
            f"supera el tope seguro de {policy.max_volume_gib:.1f} GiB."
        )

    # 2. Per-batch cap: est_usd * 1.15 > max_usd_cap
    if estimate.buffered_usd > policy.max_usd_cap and not policy.budget_override_ack:
        reasons.append(
            f"Bloqueo de presupuesto de lote: estimado con margen ({policy.safety_margin:.2f}x) "
            f"${estimate.buffered_usd:.4f} USD supera max_usd_cap=${policy.max_usd_cap:.2f} USD."
        )

    # 3. Daily cap: spent_today_usd + est_usd * 1.15 > max_daily_usd
    projected_daily = policy.spent_today_usd + estimate.buffered_usd
    if projected_daily > policy.max_daily_usd and not policy.budget_override_ack:
        reasons.append(
            f"Bloqueo de presupuesto diario: acumulado proyectado ${projected_daily:.4f} USD "
            f"supera max_daily_usd=${policy.max_daily_usd:.2f} USD."
        )

    allowed = (not hard_block) and (len(reasons) == 0)
    return BudgetDecision(
        allowed=allowed,
        http_status=200 if allowed else 409,
        reasons=reasons,
        estimate=estimate,
    )


def enforce_budget_guard(
    songs: Sequence[SongEstimateInput],
    policy: BudgetPolicy,
    *,
    rate_card: RateCard | None = None,
    worker_spec: WorkerResourceSpec | None = None,
) -> BudgetDecision:
    """Evaluate FinOps guard and raise ``BudgetExceededError`` (409) when blocked."""
    decision = evaluate_budget_guard(
        songs,
        policy,
        rate_card=rate_card,
        worker_spec=worker_spec,
    )
    if not decision.allowed:
        raise BudgetExceededError(decision)
    return decision


def validate_modal_finops_spec(spec: dict[str, Any]) -> list[str]:
    """Validate Modal worker kwargs against ADR-03 banned hidden multipliers & GPU rules.

    Returns a list of violation messages (empty list == compliant).
    """
    violations: list[str] = []

    if spec.get("nonpreemptible") or spec.get("non_preemptible"):
        violations.append("PROHIBIDO: non-preemptible activa multiplicador 3x CPU/RAM (ADR-03).")
    if spec.get("sandbox") or spec.get("use_sandbox"):
        violations.append("PROHIBIDO: Modal Sandboxes activan multiplicador 3x CPU/RAM (ADR-03).")
    if spec.get("region") is not None:
        violations.append("PROHIBIDO: region pinning activa recargo 1.15x-1.75x (ADR-03).")
    if spec.get("enable_gpu_snapshot"):
        violations.append("PROHIBIDO: GPU Memory Snapshots incompatibles con NVENC (ADR-03).")

    gpu = spec.get("gpu")
    gpu_list = [gpu] if isinstance(gpu, str) else list(gpu or [])
    if "A10G" in gpu_list:
        violations.append("PROHIBIDO: GPU 'A10G' vetada en ADR-03; usar L4/A10/T4/L40S.")

    scaledown = spec.get("scaledown_window")
    if isinstance(scaledown, (int, float)) and scaledown > 60:
        violations.append(
            f"PROHIBIDO: scaledown_window={scaledown}s excede ventana Zero-Idle (<=60s)."
        )

    return violations
