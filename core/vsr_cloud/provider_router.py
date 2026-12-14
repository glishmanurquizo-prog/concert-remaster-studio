"""Deterministic admission and verified shutdown across Stage 2 providers."""

import math
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from fractions import Fraction

from .providers.base import CloudWorkerProvider, ProviderBudgetState, SegmentDispatchRequest


@dataclass(frozen=True)
class RoutingDecision:
    provider_id: str | None
    reason: str
    rejected: dict[str, str]
    est_cost_usd: float | None = None


class ProviderRouter:
    def __init__(self, providers: Iterable[CloudWorkerProvider]) -> None:
        self.providers = tuple(providers)
        ids = {p.capabilities().provider_id for p in self.providers}
        if len(ids) != len(self.providers):
            raise ValueError("Identificadores de proveedor duplicados")

    def route(
        self,
        request: SegmentDispatchRequest,
        budgets: Mapping[str, ProviderBudgetState],
        *,
        now_utc: datetime | None = None,
        activity: Mapping[str, int] | None = None,
        prefer_cerebrium: bool = False,
    ) -> RoutingDecision:
        now = now_utc or datetime.now(UTC)
        required = {"2.5x": 80, "2.0x": 48}[request.scale_tier]
        rejected: dict[str, str] = {}
        ranked = []
        if not math.isfinite(request.estimated_gpu_sec) or request.estimated_gpu_sec <= 0:
            raise ValueError("Duración GPU inválida")
        for provider in self.providers:
            cap = provider.capabilities()
            key = cap.provider_id
            state = budgets.get(key)
            if not state or not state.enabled:
                rejected[key] = "Proveedor deshabilitado o sin presupuesto"
                continue
            if cap.vram_gb < required or not cap.supports_nvenc_10bit:
                rejected[key] = f"Requiere {required} GB VRAM y NVENC de 10 bits"
                continue
            try:
                expiry = (
                    datetime.fromisoformat(state.expires_at_iso) if state.expires_at_iso else None
                )
                if expiry and expiry <= now:
                    rejected[key] = "Créditos vencidos"
                    continue
                cost = provider.estimate_segment_cost(request)
                amounts = (cost, state.hard_cap_usd, state.credits_used_usd)
                if not all(math.isfinite(v) and v >= 0 for v in amounts):
                    raise ValueError
                estimate, limit, used = map(lambda v: Decimal(str(v)), amounts)
                if estimate * Decimal("1.15") > limit - used:
                    rejected[key] = "Coste × 1.15 supera hard_cap_usd disponible"
                    continue
                slots = cap.max_concurrency
                if state.max_concurrency is not None:
                    slots = min(slots, state.max_concurrency)
                active = len(provider.list_active_instances()) if activity is None else activity.get(key, 0)
                if active >= slots:
                    rejected[key] = "Sin cupo de concurrencia"
                    continue
            except Exception as exc:
                rejected[key] = f"No se pudo verificar elegibilidad ({type(exc).__name__})"
                continue
            priority = state.priority_override
            deadline = (
                expiry
                if expiry and expiry <= now + timedelta(days=14)
                else datetime.max.replace(tzinfo=UTC)
            )
            ranked.append(
                (priority is None, priority or 0, deadline, cost, Fraction(active, slots), key)
            )
        if not ranked:
            return RoutingDecision(None, "Sin candidatos elegibles", rejected)
        if prefer_cerebrium and request.scale_tier == "2.0x":
            for candidate in ranked:
                if candidate[-1] == "cerebrium":
                    return RoutingDecision("cerebrium", "L40S disponible para 2.0x", rejected, candidate[3])
        ranked.sort()
        winner = ranked[0]
        labels = (
            "prioridad explícita",
            "prioridad menor",
            "vencimiento próximo",
            "menor coste",
            "mayor holgura relativa",
            "identificador",
        )
        reason = "Único proveedor elegible"
        for other in ranked[1:]:
            index = next(i for i, value in enumerate(winner) if value != other[i])
            detail = f"{labels[index]} ({winner[index]} frente a {other[index]})"
            if other == ranked[1]:
                reason = detail
            rejected[other[-1]] = f"Preferencia por {winner[-1]} por {detail}"
        return RoutingDecision(winner[-1], reason, rejected, winner[3])


@dataclass(frozen=True)
class ShutdownReport:
    rounds: int
    remaining: dict[str, list[str] | None]
    termination_errors: dict[str, str]

    @property
    def verified_zero(self) -> bool:
        return not self.termination_errors and all(ids == [] for ids in self.remaining.values())


class ShutdownError(RuntimeError):
    def __init__(self, report: ShutdownReport) -> None:
        self.report = report
        super().__init__(f"Instancias residuales o sin verificar: {report.remaining}")


def universal_kill_switch(
    providers: Iterable[CloudWorkerProvider], max_verify_rounds: int = 5, sleep_sec: float = 0.0
) -> ShutdownReport:
    from .providers.cerebrium_provider import CerebriumProvider, MissingServiceToken

    registered: dict[str, CloudWorkerProvider] = {}
    missing_token = False
    errors = {}
    for index, provider in enumerate(providers):
        try:
            key = provider.capabilities().provider_id
        except Exception:
            key = f"provider-{index}"
        while key in registered:
            key += f"#{index}"
        registered[key] = provider
    for key, provider in registered.items():
        try:
            provider.terminate_all()
        except Exception as exc:
            if isinstance(exc, MissingServiceToken):
                errors[key] = str(exc)
                missing_token = True
            else:
                errors[key] = type(exc).__name__
    for attempt in range(1, max(1, max_verify_rounds) + 1):
        remaining: dict[str, list[str] | None] = {}
        for key, provider in registered.items():
            try:
                instances = (provider.verify_shutdown() if isinstance(provider, CerebriumProvider)
                             else provider.list_active_instances())
                remaining[key] = [item.instance_id for item in instances]
            except Exception:
                remaining[key] = None
        report = ShutdownReport(attempt, remaining, errors)
        if missing_token:
            raise ShutdownError(report)
        if report.verified_zero:
            return report
        if attempt < max_verify_rounds and sleep_sec > 0:
            time.sleep(sleep_sec)
    raise ShutdownError(report)
