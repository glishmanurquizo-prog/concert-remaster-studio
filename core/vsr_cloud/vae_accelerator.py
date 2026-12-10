"""ADR-10 Phase A Silicon Acceleration: Portable Mega-Cache, torch.compile & Manual CUDA Graphs.

Implements safe Blackwell (``sm_120``) Causal 3D VAE acceleration without breaking
``CausalMemoryCache`` or exceeding the 3-lane peak VRAM budget (``<= 68.53 GiB / 95.50 GiB``):

- Partitioned runtime cache key: ``{gpu_sku}_{torch}_{triton}_{trt}`` stored strictly at
  runtime under ``/work/.mega_cache/{key}/`` (never touched at Modal image build time).
- Portable Mega-Cache via ``torch.compiler.load_cache_artifacts(...)`` on worker enter and
  atomic ``torch.compiler.save_cache_artifacts()`` + Volume commit after cold compilation.
- Controlled Causal 3D VAE compilation (``mode="max-autotune-no-cudagraphs"``) combined with
  exactly **2 manual static CUDA Graphs (``INIT`` and ``ACTIVE``)** per tile resolution
  (``640x960`` for ``2.5x``, ``512x752`` for ``2.0x``) over pre-allocated static buffers on
  ``cuda:0``, exploiting ``pad_frames_to_causal_slice8`` (``29 + 32*(S-1)``) and
  ``InflatedCausalConv3d.memory_limit = float("inf")``.
- Safe rollback switch ``VAE_ACCEL_MODE`` (``"compiled_graph"`` | ``"compiled"`` | ``"eager"``)
  with automatic clean fallback to ``"eager"`` and explicit telemetry if any kernel fails.

Hard Bans Preserved:
- ZERO ``@torch.inference_mode()`` (strictly ``@torch.no_grad()``).
- ZERO ``BF16`` outputs (enforces FP16/FP32).
- ZERO ``batch_size=4`` parallel tile execution (strictly 1 tile at a time).
- ZERO ``cudnn.benchmark = True``.
- ZERO ``TORCH_COMPILE_CACHE_DIR`` usage.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import torch

VaeAccelMode = Literal["compiled_graph", "compiled", "eager"]
VALID_VAE_ACCEL_MODES: tuple[VaeAccelMode, ...] = ("compiled_graph", "compiled", "eager")
DEFAULT_VAE_ACCEL_MODE: VaeAccelMode = "compiled_graph"

# Supported static 2x2 tile resolutions (H, W) in pixels for 2.5x and 2.0x canvases
TILE_HW_2_5X: tuple[int, int] = (640, 960)
TILE_HW_2_0X: tuple[int, int] = (512, 752)
SUPPORTED_TILE_RESOLUTIONS: tuple[tuple[int, int], ...] = (TILE_HW_2_5X, TILE_HW_2_0X)

# Hard peak VRAM ceiling for 3-lane execution on RTX PRO 6000 Blackwell (95.50 GiB usable)
MAX_3LANE_VRAM_GIB: float = 68.53


def normalize_vae_accel_mode(raw: str | None = None) -> VaeAccelMode:
    """Resolve ``VAE_ACCEL_MODE`` from explicit argument or environment with safe validation."""
    candidate = (raw if raw is not None else os.environ.get("VAE_ACCEL_MODE", DEFAULT_VAE_ACCEL_MODE))
    cleaned = str(candidate or DEFAULT_VAE_ACCEL_MODE).strip().lower()
    if cleaned in VALID_VAE_ACCEL_MODES:
        return cleaned  # type: ignore[return-value]
    return DEFAULT_VAE_ACCEL_MODE


def _sanitize_key_part(value: str | None, default: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return default
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_").lower()
    return cleaned or default


def detect_silicon_versions() -> dict[str, str]:
    """Detect runtime GPU SKU, PyTorch, Triton, and TensorRT versions without side effects."""
    gpu_sku = "cpu"
    if torch.cuda.is_available():
        try:
            name = torch.cuda.get_device_name(0)
            major, minor = torch.cuda.get_device_capability(0)
            gpu_sku = f"{name}_sm{major}{minor}"
        except Exception:
            gpu_sku = "cuda_unknown"

    torch_ver = getattr(torch, "__version__", "unknown")

    triton_ver = "none"
    try:
        import triton  # type: ignore[import-not-found]

        triton_ver = str(getattr(triton, "__version__", "unknown"))
    except Exception:
        triton_ver = "none"

    trt_ver = "none"
    try:
        import tensorrt  # type: ignore[import-not-found]

        trt_ver = str(getattr(tensorrt, "__version__", "unknown"))
    except Exception:
        trt_ver = "none"

    return {
        "gpu_sku": gpu_sku,
        "torch": str(torch_ver),
        "triton": triton_ver,
        "trt": trt_ver,
    }


def build_mega_cache_key(
    *,
    gpu_sku: str | None = None,
    torch_version: str | None = None,
    triton_version: str | None = None,
    trt_version: str | None = None,
) -> str:
    """Build partitioned Mega-Cache fingerprint ``{gpu_sku}_{torch}_{triton}_{trt}``."""
    detected = detect_silicon_versions()
    sku_s = _sanitize_key_part(gpu_sku or detected["gpu_sku"], "cpu")
    torch_s = _sanitize_key_part(torch_version or detected["torch"], "torch")
    triton_s = _sanitize_key_part(triton_version or detected["triton"], "none")
    trt_s = _sanitize_key_part(trt_version or detected["trt"], "none")
    return f"{sku_s}_{torch_s}_{triton_s}_{trt_s}"


def resolve_mega_cache_dir(
    *,
    work_mount: Path = Path("/work"),
    cache_key: str | None = None,
    fallback_root: Path = Path("/tmp/runtime_mega_cache"),
) -> Path:
    """Resolve runtime Mega-Cache directory ``/work/.mega_cache/{key}/`` (created at runtime only).

    Never invoked at image build time; falls back to ``/tmp`` when ``work_mount`` is absent
    or not writable (e.g. local CPU tests).
    """
    key = cache_key or build_mega_cache_key()
    if work_mount.is_dir() and os.access(work_mount, os.W_OK):
        base = work_mount / ".mega_cache" / key
    else:
        base = fallback_root / key
    with contextlib.suppress(OSError):
        base.mkdir(parents=True, exist_ok=True)
    return base


def _atomic_write_file(dest: Path, payload: bytes) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(payload)
            tmp.close()
            if tmp_path.stat().st_size != len(payload):
                raise OSError(f"Atomic write size mismatch for {dest}")
            os.replace(tmp_path, dest)
        finally:
            tmp.close()
            tmp_path.unlink(missing_ok=True)
    return dest


class CompilerCacheAPI(Protocol):
    """Protocol matching ``torch.compiler.{load,save}_cache_artifacts`` for testability."""

    def load_cache_artifacts(self, artifact_bytes: bytes) -> Any: ...

    def save_cache_artifacts(self) -> tuple[bytes, Any] | None: ...


class PortableMegaCache:
    """Portable TorchInductor/Triton Mega-Cache persisted atomically on Modal Volume v2."""

    ARTIFACTS_FILENAME = "cache_artifacts.bin"
    MANIFEST_FILENAME = "mega_cache_manifest.json"

    def __init__(
        self,
        cache_dir: Path,
        *,
        cache_key: str,
        compiler_api: Any | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_key = cache_key
        self._compiler_api = compiler_api if compiler_api is not None else getattr(torch, "compiler", None)
        self.hit: bool = False
        self.loaded_bytes: int = 0
        self.saved_bytes: int = 0
        self.last_error: str | None = None

    @property
    def artifacts_path(self) -> Path:
        return self.cache_dir / self.ARTIFACTS_FILENAME

    @property
    def manifest_path(self) -> Path:
        return self.cache_dir / self.MANIFEST_FILENAME

    def load(self) -> bool:
        """Load serialized Mega-Cache artifacts into ``torch.compiler`` on worker startup."""
        self.hit = False
        self.loaded_bytes = 0
        self.last_error = None
        load_fn = getattr(self._compiler_api, "load_cache_artifacts", None)
        if not callable(load_fn):
            self.last_error = "torch.compiler.load_cache_artifacts no disponible en este runtime."
            return False
        try:
            if not self.artifacts_path.is_file() or self.artifacts_path.stat().st_size == 0:
                return False
            payload = self.artifacts_path.read_bytes()
            if self.manifest_path.is_file():
                meta = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                expected_sha = str(meta.get("sha256") or "")
                actual_sha = hashlib.sha256(payload).hexdigest()
                if expected_sha and expected_sha != actual_sha:
                    self.last_error = "Hash SHA-256 de Mega-Cache invalido; se recompilara en frio."
                    return False
                if meta.get("cache_key") and meta.get("cache_key") != self.cache_key:
                    self.last_error = "Clave particionada de Mega-Cache no coincide."
                    return False
            load_fn(payload)
            self.hit = True
            self.loaded_bytes = len(payload)
            return True
        except Exception as exc:
            self.last_error = f"Fallo cargando Mega-Cache ({type(exc).__name__}): {exc}"
            self.hit = False
            return False

    def save(self, *, commit_cb: Callable[[], None] | None = None) -> bool:
        """Serialize current compiled artifacts atomically and optionally commit Volume v2."""
        save_fn = getattr(self._compiler_api, "save_cache_artifacts", None)
        if not callable(save_fn):
            self.last_error = "torch.compiler.save_cache_artifacts no disponible en este runtime."
            return False
        try:
            saved = save_fn()
            if not saved:
                return False
            artifact_bytes = saved[0] if isinstance(saved, tuple) else saved
            if not isinstance(artifact_bytes, (bytes, bytearray)) or len(artifact_bytes) == 0:
                return False
            raw = bytes(artifact_bytes)
            sha = hashlib.sha256(raw).hexdigest()
            manifest = {
                "schema_version": "1.0.0",
                "cache_key": self.cache_key,
                "size_bytes": len(raw),
                "sha256": sha,
                "saved_at_unix": round(time.time(), 3),
            }
            _atomic_write_file(self.artifacts_path, raw)
            _atomic_write_file(
                self.manifest_path,
                json.dumps(manifest, indent=2).encode("utf-8"),
            )
            self.saved_bytes = len(raw)
            if callable(commit_cb):
                commit_cb()
            return True
        except Exception as exc:
            self.last_error = f"Fallo guardando Mega-Cache ({type(exc).__name__}): {exc}"
            return False


# ---------------------------------------------------------------------------
# Manual Static CUDA Graphs (INIT / ACTIVE) for Causal Slice=8 Execution
# ---------------------------------------------------------------------------


class CudaGraphLike(Protocol):
    """Minimal protocol satisfied by ``torch.cuda.CUDAGraph`` and CPU test doubles."""

    def replay(self) -> None: ...


class GraphCaptureBackend(Protocol):
    """Abstraction allowing real ``torch.cuda.CUDAGraph`` capture or CPU simulation in tests."""

    def is_available(self, device: torch.device) -> bool: ...

    def capture(self, fn: Callable[[], None], device: torch.device) -> CudaGraphLike: ...


class RealTorchCudaGraphBackend:
    """Real CUDA Graph capture/replay backend on ``cuda:0`` (strictly ``@torch.no_grad()``)."""

    def is_available(self, device: torch.device) -> bool:
        return device.type == "cuda" and torch.cuda.is_available()

    @torch.no_grad()
    def capture(self, fn: Callable[[], None], device: torch.device) -> CudaGraphLike:
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            # Mandatory warmup iterations prior to capture so cuBLAS/cuDNN workspaces are allocated
            for _ in range(2):
                fn()
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            fn()
        torch.cuda.synchronize(device)
        return graph


@dataclass
class _CapturedSliceGraph:
    """Static pre-allocated VRAM buffers + captured CUDA Graph for one (phase, tile, stage)."""

    key: str
    stage: Literal["INIT", "ACTIVE"]
    static_input: torch.Tensor
    static_output: torch.Tensor
    static_cache_in: list[torch.Tensor]
    static_cache_out: list[torch.Tensor]
    graph: CudaGraphLike
    replay_count: int = 0


def validate_no_bf16(tensor: torch.Tensor, label: str = "vae_tensor") -> None:
    """Enforce ADR-02/ADR-10 ban on BF16 outputs from VAE/color stages."""
    if tensor.dtype == torch.bfloat16:
        raise ValueError(
            f"Prohibido ADR-10: {label} en formato BF16 detectado; se requiere FP16 o FP32."
        )


def _split_causal_slices(
    x_5d: torch.Tensor,
    *,
    is_encode: bool,
    slice_latents: int = 8,
) -> list[torch.Tensor]:
    """Split a 5D ``(B, C, T, H, W)`` tile tensor into causal ``INIT`` + ``ACTIVE`` slices.

    - Encode (pixel domain):
      * ``INIT`` slice: first ``29`` frames (when ``T >= 29``, else full ``T``) -> produces ``8`` latents.
      * ``ACTIVE`` slices: exact ``32``-frame slices (``4 * slice_latents``) -> ``8`` latents each.
      Matches ``pad_frames_to_causal_slice8`` length ``29 + 32*(S-1)`` with zero ragged tails.
    - Decode (latent domain):
      * ``INIT`` slice: first ``slice_latents`` (``8``) latents -> ``29`` frames.
      * ``ACTIVE`` slices: exact ``slice_latents`` (``8``) latents -> ``32`` frames each.
    """
    if x_5d.ndim != 5:
        raise ValueError(f"Expected 5D tensor (B, C, T, H, W), got shape {tuple(x_5d.shape)}.")
    total_t = int(x_5d.shape[2])
    if is_encode:
        step = 4 * int(slice_latents)  # 32 frames
        init_len = step - 3            # 29 frames
        if total_t <= init_len:
            return [x_5d]
        slices = [x_5d[:, :, :init_len, :, :]]
        pos = init_len
        while pos < total_t:
            end = min(pos + step, total_t)
            slices.append(x_5d[:, :, pos:end, :, :])
            pos = end
        return slices

    step = int(slice_latents)  # 8 latents
    if total_t <= step:
        return [x_5d]
    return [x_5d[:, :, pos : min(pos + step, total_t), :, :] for pos in range(0, total_t, step)]


@dataclass
class AcceleratorTelemetry:
    """Telemetry reported per segment/canary for ADR-10 Phase A silicon acceleration."""

    vae_accel_requested: VaeAccelMode = DEFAULT_VAE_ACCEL_MODE
    vae_accel_mode: VaeAccelMode = DEFAULT_VAE_ACCEL_MODE
    mega_cache_key: str = ""
    mega_cache_hit: bool = False
    mega_cache_saved: bool = False
    graphs_captured: list[str] = field(default_factory=list)
    graph_replays: int = 0
    fallback_reason: str | None = None
    compile_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "vae_accel_requested": self.vae_accel_requested,
            "vae_accel_mode": self.vae_accel_mode,
            "mega_cache_key": self.mega_cache_key,
            "mega_cache_hit": self.mega_cache_hit,
            "mega_cache_saved": self.mega_cache_saved,
            "graphs_captured": list(self.graphs_captured),
            "graph_replays": int(self.graph_replays),
            "vae_accel_fallback_reason": self.fallback_reason,
            "vae_compile_s": round(self.compile_s, 4),
        }


class VaeSiliconAccelerator:
    """ADR-10 Phase A controller: Portable Mega-Cache + ``torch.compile`` + 2 static CUDA Graphs.

    Captures and replays **exactly 2 static graphs (``INIT`` and ``ACTIVE``)** per
    ``(phase, tile_hw)`` pair on pre-allocated static buffers while preserving
    ``CausalMemoryCache`` state between slices. Any runtime failure in ``torch.compile``
    or CUDA Graph capture cleanly degrades to ``"eager"`` with explicit telemetry.
    """

    def __init__(
        self,
        *,
        mode: str | None = None,
        work_mount: Path = Path("/work"),
        cache_key: str | None = None,
        compiler_api: Any | None = None,
        graph_backend: GraphCaptureBackend | None = None,
        compile_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.requested_mode: VaeAccelMode = normalize_vae_accel_mode(mode)
        self.effective_mode: VaeAccelMode = self.requested_mode
        self.cache_key: str = cache_key or build_mega_cache_key()
        self.cache_dir: Path = resolve_mega_cache_dir(
            work_mount=work_mount, cache_key=self.cache_key
        )
        self.mega_cache = PortableMegaCache(
            self.cache_dir, cache_key=self.cache_key, compiler_api=compiler_api
        )
        self._graph_backend: GraphCaptureBackend = graph_backend or RealTorchCudaGraphBackend()
        self._compile_fn = compile_fn or getattr(torch, "compile", None)
        self._compiled_callables: dict[str, Any] = {}
        self._graphs: dict[str, _CapturedSliceGraph] = {}
        self.fallback_reason: str | None = None
        self.compile_s: float = 0.0
        self._dirty_cache: bool = False

    def load_mega_cache(self) -> bool:
        """Load portable Mega-Cache artifacts on container/session boot."""
        if self.effective_mode == "eager":
            return False
        return self.mega_cache.load()

    def save_mega_cache(self, *, commit_cb: Callable[[], None] | None = None) -> bool:
        """Persist portable Mega-Cache artifacts atomically after cold compilation."""
        if self.effective_mode == "eager" or not self._dirty_cache:
            return False
        saved = self.mega_cache.save(commit_cb=commit_cb)
        if saved:
            self._dirty_cache = False
        return saved

    def _degrade_to_eager(self, reason: str) -> None:
        self.effective_mode = "eager"
        self.fallback_reason = reason
        self._graphs.clear()
        self._compiled_callables.clear()

    def get_compiled_callable(
        self,
        key: str,
        fn: Callable[..., Any],
    ) -> Callable[..., Any]:
        """Compile a Causal 3D VAE slice callable with ``max-autotune-no-cudagraphs``."""
        if self.effective_mode == "eager":
            return fn
        cached = self._compiled_callables.get(key)
        if cached is not None:
            return cached
        if not callable(self._compile_fn):
            self._degrade_to_eager("torch.compile no disponible; degradacion limpia a eager.")
            return fn
        t0 = time.monotonic()
        try:
            compiled = self._compile_fn(
                fn,
                mode="max-autotune-no-cudagraphs",
                fullgraph=False,
                dynamic=False,
            )
            self._compiled_callables[key] = compiled
            self._dirty_cache = True
            self.compile_s += time.monotonic() - t0
            return compiled
        except Exception as exc:
            self._degrade_to_eager(
                f"Fallo torch.compile ({type(exc).__name__}: {exc}); degradado a eager."
            )
            return fn

    def _graph_key(
        self,
        phase: Literal["encode", "decode"],
        tile_hw: tuple[int, int],
        stage: Literal["INIT", "ACTIVE"],
        shape: tuple[int, ...],
        dtype: torch.dtype,
    ) -> str:
        return f"{phase}_{tile_hw[0]}x{tile_hw[1]}_{stage}_{tuple(shape)}_{str(dtype)}"

    def captured_stages_for(
        self, phase: Literal["encode", "decode"], tile_hw: tuple[int, int]
    ) -> list[str]:
        """Return captured graph stage names (subset of ``['INIT', 'ACTIVE']``) for ``(phase, tile_hw)``."""
        prefix = f"{phase}_{tile_hw[0]}x{tile_hw[1]}_"
        stages = {
            g.stage for key, g in self._graphs.items() if key.startswith(prefix)
        }
        return sorted(stages)

    @torch.no_grad()
    def run_causal_tile_slices(
        self,
        tile_5d: torch.Tensor,
        slice_fn: Callable[[torch.Tensor, list[torch.Tensor]], tuple[torch.Tensor, list[torch.Tensor]]],
        *,
        phase: Literal["encode", "decode"],
        tile_hw: tuple[int, int],
        slice_latents: int = 8,
    ) -> torch.Tensor:
        """Execute a single tile ``(B, C, T, H, W)`` sequentially through causal ``INIT``/``ACTIVE`` slices.

        - Preserves ``CausalMemoryCache`` tensors explicitly across slices without bypassing causal
          conv state.
        - Never batches 4 tiles in parallel (strictly 1 tile at a time to honor ``<= 68.53 GiB`` VRAM).
        - Captures at most 2 static graphs (``INIT`` and ``ACTIVE``) per ``(phase, tile_hw)``.
        - Automatically degrades to ``eager`` on any compilation or graph capture/replay error.
        """
        validate_no_bf16(tile_5d, f"{phase}_input")
        is_encode = phase == "encode"
        slices = _split_causal_slices(tile_5d, is_encode=is_encode, slice_latents=slice_latents)
        if not slices:
            raise ValueError("No causal slices produced for tile input.")

        # Try accelerated path; degrade cleanly to eager on any runtime error
        if self.effective_mode != "eager":
            try:
                return self._execute_slices_accelerated(
                    slices=slices,
                    slice_fn=slice_fn,
                    phase=phase,
                    tile_hw=tile_hw,
                )
            except Exception as exc:
                self._degrade_to_eager(
                    f"Fallo aceleracion VAE ({self.requested_mode} -> eager): "
                    f"{type(exc).__name__}: {exc}"
                )

        return self._execute_slices_eager(slices=slices, slice_fn=slice_fn, phase=phase)

    @torch.no_grad()
    def _execute_slices_eager(
        self,
        *,
        slices: list[torch.Tensor],
        slice_fn: Callable[[torch.Tensor, list[torch.Tensor]], tuple[torch.Tensor, list[torch.Tensor]]],
        phase: Literal["encode", "decode"],
    ) -> torch.Tensor:
        cache_state: list[torch.Tensor] = []
        outputs: list[torch.Tensor] = []
        for slc in slices:
            out, cache_state = slice_fn(slc, cache_state)
            validate_no_bf16(out, f"{phase}_output")
            outputs.append(out)
        return torch.cat(outputs, dim=2) if len(outputs) > 1 else outputs[0]

    @torch.no_grad()
    def _execute_slices_accelerated(
        self,
        *,
        slices: list[torch.Tensor],
        slice_fn: Callable[[torch.Tensor, list[torch.Tensor]], tuple[torch.Tensor, list[torch.Tensor]]],
        phase: Literal["encode", "decode"],
        tile_hw: tuple[int, int],
    ) -> torch.Tensor:
        compiled_key = f"{phase}_{tile_hw[0]}x{tile_hw[1]}"
        exec_fn = self.get_compiled_callable(compiled_key, slice_fn)

        use_graphs = (
            self.effective_mode == "compiled_graph"
            and self._graph_backend.is_available(slices[0].device)
        )
        if not use_graphs:
            return self._execute_slices_eager(slices=slices, slice_fn=exec_fn, phase=phase)

        cache_state: list[torch.Tensor] = []
        outputs: list[torch.Tensor] = []
        active_ref_t = int(slices[1].shape[2]) if len(slices) > 1 else int(slices[0].shape[2])

        for idx, slc in enumerate(slices):
            stage: Literal["INIT", "ACTIVE"] = "INIT" if idx == 0 else "ACTIVE"
            # If a final non-aligned tail slice has a different T than ACTIVE, run compiled without
            # capturing a 3rd graph (strictly max 2 static graphs: INIT and ACTIVE).
            if stage == "ACTIVE" and int(slc.shape[2]) != active_ref_t:
                out, cache_state = exec_fn(slc, cache_state)
                validate_no_bf16(out, f"{phase}_output")
                outputs.append(out)
                continue

            gkey = self._graph_key(phase, tile_hw, stage, tuple(slc.shape), slc.dtype)
            entry = self._graphs.get(gkey)
            if entry is None:
                entry = self._capture_slice_graph(
                    gkey=gkey,
                    stage=stage,
                    sample_slice=slc,
                    sample_cache=cache_state,
                    exec_fn=exec_fn,
                    phase=phase,
                )
                self._graphs[gkey] = entry

            # Copy live input & causal memory state into static buffers and replay
            entry.static_input.copy_(slc)
            for dst_c, src_c in zip(entry.static_cache_in, cache_state, strict=True):
                dst_c.copy_(src_c)

            entry.graph.replay()
            entry.replay_count += 1

            out_clone = entry.static_output.clone()
            validate_no_bf16(out_clone, f"{phase}_output")
            outputs.append(out_clone)
            cache_state = [c.clone() for c in entry.static_cache_out]

        return torch.cat(outputs, dim=2) if len(outputs) > 1 else outputs[0]

    @torch.no_grad()
    def _capture_slice_graph(
        self,
        *,
        gkey: str,
        stage: Literal["INIT", "ACTIVE"],
        sample_slice: torch.Tensor,
        sample_cache: list[torch.Tensor],
        exec_fn: Callable[[torch.Tensor, list[torch.Tensor]], tuple[torch.Tensor, list[torch.Tensor]]],
        phase: Literal["encode", "decode"],
    ) -> _CapturedSliceGraph:
        static_in = sample_slice.detach().clone().contiguous()
        static_cache_in = [c.detach().clone().contiguous() for c in sample_cache]

        # Probe output shapes once to pre-allocate static output & cache_out buffers
        probe_out, probe_cache_out = exec_fn(static_in, static_cache_in)
        validate_no_bf16(probe_out, f"{phase}_probe_output")
        static_out = torch.empty_like(probe_out).contiguous()
        static_cache_out = [torch.empty_like(c).contiguous() for c in probe_cache_out]

        def _graph_body() -> None:
            res_out, res_cache = exec_fn(static_in, static_cache_in)
            static_out.copy_(res_out)
            for dst_c, src_c in zip(static_cache_out, res_cache, strict=True):
                dst_c.copy_(src_c)

        graph = self._graph_backend.capture(_graph_body, static_in.device)
        return _CapturedSliceGraph(
            key=gkey,
            stage=stage,
            static_input=static_in,
            static_output=static_out,
            static_cache_in=static_cache_in,
            static_cache_out=static_cache_out,
            graph=graph,
            replay_count=0,
        )

    @contextlib.contextmanager
    def accelerate_comfy_vae(
        self,
        vae_object: Any,
        *,
        phase: Literal["encode", "decode"],
        tile_hw: tuple[int, int],
    ) -> Any:
        """Context manager applying controlled ``torch.compile`` to ComfyUI SeedVR2 encoder/decoder.

        Preserves ``CausalMemoryCache`` intact inside ``first_stage_model.{encoder,decoder}``
        and restores original modules on exit. On any error, degrades cleanly to ``eager``.
        """
        if self.effective_mode == "eager" or vae_object is None:
            yield self
            return

        root = getattr(vae_object, "first_stage_model", None)
        attr_name = "encoder" if phase == "encode" else "decoder"
        target_mod = getattr(root, attr_name, None) if root is not None else None
        if target_mod is None or not isinstance(target_mod, torch.nn.Module):
            yield self
            return

        # Comfy's encoder and decoder own mutable Python causal caches. Only
        # the explicit tensor-state adapter can safely replay a static graph.
        if self.effective_mode == "compiled_graph":
            self.effective_mode = "compiled"
            self.fallback_reason = "ComfyUI SeedVR2 conserva el estado causal interno; usando torch.compile sin CUDA Graphs."
        cache_key = f"comfy_{phase}_{tile_hw[0]}x{tile_hw[1]}"
        orig_mod = target_mod
        compiled_mod = self.get_compiled_callable(cache_key, orig_mod)
        if compiled_mod is orig_mod:
            yield self
            return

        setattr(root, attr_name, compiled_mod)
        try:
            yield self
        except Exception as exc:
            # Degrade cleanly and restore original eager submodule
            setattr(root, attr_name, orig_mod)
            self._degrade_to_eager(
                f"Fallo ejecucion VAE compilado en {phase} ({type(exc).__name__}): {exc}"
            )
            raise
        finally:
            setattr(root, attr_name, orig_mod)

    def snapshot_telemetry(self) -> AcceleratorTelemetry:
        return AcceleratorTelemetry(
            vae_accel_requested=self.requested_mode,
            vae_accel_mode=self.effective_mode,
            mega_cache_key=self.cache_key,
            mega_cache_hit=self.mega_cache.hit,
            mega_cache_saved=(self.mega_cache.saved_bytes > 0),
            graphs_captured=sorted(self._graphs.keys()),
            graph_replays=sum(g.replay_count for g in self._graphs.values()),
            fallback_reason=self.fallback_reason,
            compile_s=self.compile_s,
        )
