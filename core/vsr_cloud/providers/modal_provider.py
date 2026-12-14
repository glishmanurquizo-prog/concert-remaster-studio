"""Adapter for the existing durable Modal deployment."""

from typing import Any

from ..kill_switch import KillSwitchExecutor, _parse_modal_containers
from ..rate_card import DEFAULT_RATE_CARD, RateCard, WorkerResourceSpec
from .base import (
    ActiveInstanceInfo,
    CloudWorkerProvider,
    ProviderCapabilities,
    SegmentDispatchHandle,
    SegmentDispatchRequest,
    SegmentStatusResult,
)


class ModalProvider(CloudWorkerProvider):
    def __init__(
        self,
        *,
        executor: KillSwitchExecutor | None = None,
        rate_card: RateCard = DEFAULT_RATE_CARD,
        sdk: Any = None,
    ):
        self.executor = executor or KillSwitchExecutor()
        self.rate_card = rate_card
        self.resources = WorkerResourceSpec()
        self.calls: set[str] = set()
        self._sdk = sdk

    @property
    def sdk(self) -> Any:
        if self._sdk is None:
            import modal

            self._sdk = modal
        return self._sdk

    def capabilities(self) -> ProviderCapabilities:
        gpu = self.resources.gpu
        return ProviderCapabilities("modal", gpu, 96, True, 10, self.rate_card.gpu_rate(gpu))

    def estimate_segment_cost(self, request: SegmentDispatchRequest) -> float:
        return request.estimated_gpu_sec * self.rate_card.worker_usd_per_sec(self.resources)

    def submit_segment(self, request: SegmentDispatchRequest) -> SegmentDispatchHandle:
        worker = self.sdk.Cls.from_name(self.executor.app_name, "SeedVR2Worker")
        keys = {
            "width",
            "height",
            "fps_num",
            "fps_den",
            "cinema_finish_preset",
            "cinema_finish_overrides",
            "cinema_finish_profile_name",
            "vae_accel_mode",
            "vae_decoder_backend",
            "vsr_routing_mode",
            "enable_rife",
        }
        args = {k: v for k, v in request.config.items() if k in keys}
        call = worker().process_segment.spawn(
            job_id=request.job_id, segment_index=request.segment_id, **args
        )
        self.calls.add(call.object_id)
        return SegmentDispatchHandle("modal", call.object_id, request.job_id, request.segment_id)

    def poll_segment(self, handle: SegmentDispatchHandle) -> SegmentStatusResult:
        call = self.sdk.FunctionCall.from_id(handle.instance_id)
        try:
            result = call.get(timeout=0)
        except TimeoutError:
            return SegmentStatusResult("running")
        except Exception:
            return SegmentStatusResult("failed")
        self.calls.discard(handle.instance_id)
        return SegmentStatusResult("completed", result)

    def cancel_segment(self, handle: SegmentDispatchHandle) -> None:
        self.sdk.FunctionCall.from_id(handle.instance_id).cancel(terminate_containers=True)
        self.calls.discard(handle.instance_id)

    def list_active_instances(self) -> list[ActiveInstanceInfo]:
        ex = self.executor
        rc, output, _ = ex.cmd_runner(
            [ex.modal_cli, "container", "list", "--json"], ex.cmd_timeout_s
        )
        if rc:
            raise RuntimeError("No se pudo consultar Modal")
        return [
            ActiveInstanceInfo(cid, "modal") for cid in _parse_modal_containers(output, ex.app_name)
        ]

    def terminate_all(self) -> None:
        if not self.executor.execute(tuple(self.calls)).verified_zero:
            raise RuntimeError("No se pudo confirmar el apagado Modal")
        self.calls.clear()

    def health_check(self) -> bool:
        try:
            self.list_active_instances()
            return True
        except Exception:
            return False
