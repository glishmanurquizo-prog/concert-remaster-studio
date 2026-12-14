"""Shared contracts for one Stage 2 segment."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

from core.vsr_cloud.adaptive_router import ScaleTier


@dataclass(frozen=True)
class ProviderCapabilities:
    provider_id: str
    gpu_model: str
    vram_gb: int
    supports_nvenc_10bit: bool
    max_concurrency: int
    cost_per_gpu_sec_usd: float
    interruptible_discount: float = 0.0


@dataclass(frozen=True)
class ProviderBudgetState:
    enabled: bool
    credits_total_usd: float
    credits_used_usd: float
    hard_cap_usd: float
    expires_at_iso: str | None = None
    priority_override: int | None = None
    max_concurrency: int | None = None

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "ProviderBudgetState":
        return cls(
            enabled=bool(row["enabled"]),
            credits_total_usd=row["credits_total_usd"],
            credits_used_usd=row["credits_used_usd"],
            hard_cap_usd=row["hard_cap_usd"],
            expires_at_iso=row["expires_at"],
            priority_override=row["priority_override"],
            max_concurrency=row["max_concurrency"],
        )


@dataclass(frozen=True)
class SegmentDispatchRequest:
    job_id: str
    segment_id: int
    artifact_prefix: str
    scale_tier: ScaleTier
    estimated_gpu_sec: float
    config: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class SegmentDispatchHandle:
    provider_id: str
    instance_id: str
    job_id: str
    segment_id: int


@dataclass(frozen=True)
class SegmentStatusResult:
    status: Literal["pending", "running", "completed", "failed", "cancelled", "preempted"]
    result: Any = field(default=None, repr=False)


@dataclass(frozen=True)
class ActiveInstanceInfo:
    instance_id: str
    provider_id: str


class CloudWorkerProvider(ABC):
    @abstractmethod
    def capabilities(self) -> ProviderCapabilities: ...

    @abstractmethod
    def estimate_segment_cost(self, request: SegmentDispatchRequest) -> float: ...

    @abstractmethod
    def submit_segment(self, request: SegmentDispatchRequest) -> SegmentDispatchHandle: ...

    @abstractmethod
    def poll_segment(self, handle: SegmentDispatchHandle) -> SegmentStatusResult: ...

    @abstractmethod
    def cancel_segment(self, handle: SegmentDispatchHandle) -> None: ...

    @abstractmethod
    def list_active_instances(self) -> list[ActiveInstanceInfo]: ...

    @abstractmethod
    def terminate_all(self) -> None: ...

    @abstractmethod
    def health_check(self) -> bool: ...
