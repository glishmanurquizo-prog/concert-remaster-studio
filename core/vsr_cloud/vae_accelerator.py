"""ADR-10 Phase A Silicon Acceleration: Portable Mega-Cache, torch.compile & Manual CUDA Graphs.

Implements safe Blackwell (``sm_120``) Causal 3D VAE acceleration without breaking
``CausalMemoryCache`` or exceeding the 3-lane peak VRAM budget (``<= 68.53 GiB / 95.50 GiB``):

- Partitioned runtime cache key: ``{gpu_sku}_{torch}_{triton}_{trt}`` stored strictly at
  runtime under ``/work/.mega_cache/{key}/`` (never touched at Modal image build time).
- Portable Mega-Cache via ``torch.compiler.load_cache_artifacts(...)`` on worker enter and
  atomic ``torch.compiler.save_cache_artifacts()`` + Volume commit after cold compilation.
- Controlled Causal 3D VAE compilation (``mode="default"`` with ATen Conv3D backend and
  disabled ``coordinate_descent_tuning``) combined with
  exactly **2 manual static CUDA Graphs (``INIT`` and ``ACTIVE``)** per tile resolution
  (``640x960`` for ``2.5x``, ``512x752`` for ``2.0x``) over pre-allocated static buffers on
  ``cuda:0``, exploiting ``pad_frames_to_causal_slice8`` (``29 + 32*(S-1)``) and
  ``InflatedCausalConv3d.memory_limit = float("inf")``.
- Safe default ``VAE_ACCEL_MODE="eager"`` (with explicit ``"compiled"`` and ``"compiled_graph"``
  opt-in modes) and automatic clean fallback to ``"eager"`` with explicit telemetry if any kernel fails.

Hard Bans Preserved:
- ZERO ``@torch.inference_mode()`` (strictly ``@torch.no_grad()``).
- ZERO ``BF16`` outputs (enforces FP16/FP32).
- ZERO ``batch_size=4`` parallel tile execution (strictly 1 tile at a time).
- ZERO ``cudnn.benchmark = True``.
- ZERO ``TORCH_COMPILE_CACHE_DIR`` usage.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import inspect
import json
import os
import re
import sys
import tempfile
import time
import types
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import torch

VaeAccelMode = Literal["compiled_graph", "compiled", "eager"]
VALID_VAE_ACCEL_MODES: tuple[VaeAccelMode, ...] = ("compiled_graph", "compiled", "eager")
DEFAULT_VAE_ACCEL_MODE: VaeAccelMode = "eager"

# Supported static 2x2 tile resolutions (H, W) in pixels for 2.5x and 2.0x canvases
TILE_HW_2_5X: tuple[int, int] = (640, 960)
TILE_HW_2_0X: tuple[int, int] = (512, 752)
SUPPORTED_TILE_RESOLUTIONS: tuple[tuple[int, int], ...] = (TILE_HW_2_5X, TILE_HW_2_0X)

# Hard peak VRAM ceiling for 3-lane execution on RTX PRO 6000 Blackwell (95.50 GiB usable)
MAX_3LANE_VRAM_GIB: float = 68.53

# Accelerated VAEDecode temporal slice cap: 2 latents (<= 8 frames/step) in FP16 -> < 2.4 GiB peak tensor
# (avoids the 18.75 GiB single-tensor FP32 allocation seen at slice=8 latents / 32 frames on sm_120).
DECODE_TEMPORAL_SLICE_LATENTS: int = 2
MAX_DECODE_PEAK_TENSOR_GIB: float = 2.5

_CAUSAL_CACHE_DYNAMO_DISABLE_METHODS: tuple[str, ...] = (
    "_store",
    "store",
    "__setitem__",
    "__getitem__",
    "get",
    "pop",
    "clear",
    "free",
    "update",
    "_pack",
    "_unpack",
    "_load",
    "_offload",
    "_put",
)
_CACHE_PARAM_NAMES: frozenset[str] = frozenset(
    {"memory_cache", "memory_state", "cache", "causal_cache"}
)


def release_cuda_vram() -> None:
    """Force GC and release cached CUDA memory blocks between phases or before fallbacks."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def resolve_safe_decode_slice_latents(requested_slice: int | None = None) -> int:
    """Cap accelerated VAEDecode temporal slicing to ``DECODE_TEMPORAL_SLICE_LATENTS`` (2 latents / <= 8f)."""
    if requested_slice is None:
        return DECODE_TEMPORAL_SLICE_LATENTS
    return max(1, min(int(requested_slice), DECODE_TEMPORAL_SLICE_LATENTS))


def estimate_decode_peak_tensor_gib(
    slice_latents: int = DECODE_TEMPORAL_SLICE_LATENTS,
    *,
    tile_hw: tuple[int, int] = TILE_HW_2_5X,
    channels: int = 256,
    dtype: torch.dtype = torch.float16,
) -> float:
    """Estimate the largest intermediate Decoder 5D tensor ``(1, C, 4*slice_latents, H, W)`` in GiB."""
    frames = max(1, int(slice_latents) * 4)
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    total_bytes = int(channels) * frames * int(tile_hw[0]) * int(tile_hw[1]) * elem_bytes
    return float(total_bytes) / float(1024 ** 3)


def disable_dynamo_on_causal_cache(vae_module_or_cls: Any) -> list[str]:
    """Mark ``CausalMemoryCache`` dict-mutator methods (and ``_ck_buffered``) with ``torch._dynamo.disable``.

    Prevents TorchDynamo from guarding ``len(memory_cache.plain)`` or ``dict.keys(memory_cache.plain)``
    across causal slices, eliminating ``config.recompile_limit (8)`` recompilations.
    """
    if vae_module_or_cls is None:
        return []
    dynamo = getattr(torch, "_dynamo", None)
    disable_fn = getattr(dynamo, "disable", None)
    if not callable(disable_fn):
        return []

    wrapped_names: list[str] = []
    cache_cls: Any
    vae_mod: Any | None = None
    if isinstance(vae_module_or_cls, type):
        cache_cls = vae_module_or_cls
    else:
        vae_mod = vae_module_or_cls
        cache_cls = getattr(vae_module_or_cls, "CausalMemoryCache", None)

    if isinstance(cache_cls, type):
        for method_name in _CAUSAL_CACHE_DYNAMO_DISABLE_METHODS:
            raw = cache_cls.__dict__.get(method_name)
            if raw is None:
                # Check inherited Python methods (skip built-in C/object descriptors)
                for base in cache_cls.__mro__[1:]:
                    if base is object:
                        continue
                    if method_name in base.__dict__:
                        raw = base.__dict__[method_name]
                        break
            if raw is None or isinstance(
                raw,
                (
                    classmethod,
                    staticmethod,
                    types.BuiltinFunctionType,
                    types.WrapperDescriptorType,
                    types.MethodDescriptorType,
                ),
            ):
                continue
            if not callable(raw) or getattr(raw, "_crs_dynamo_disabled", False):
                continue
            wrapped = disable_fn(raw)
            with contextlib.suppress(AttributeError, TypeError):
                wrapped._crs_dynamo_disabled = True
            setattr(cache_cls, method_name, wrapped)
            wrapped_names.append(f"{cache_cls.__name__}.{method_name}")

    if vae_mod is not None:
        ck_buf = getattr(vae_mod, "_ck_buffered", None)
        if callable(ck_buf) and not getattr(ck_buf, "_crs_dynamo_disabled", False):
            wrapped_ck = disable_fn(ck_buf)
            with contextlib.suppress(AttributeError, TypeError):
                wrapped_ck._crs_dynamo_disabled = True
            vae_mod._ck_buffered = wrapped_ck
            wrapped_names.append("_ck_buffered")

    return wrapped_names


def _module_accepts_cache_args(module: torch.nn.Module) -> bool:
    try:
        sig = inspect.signature(module.forward)
    except (ValueError, TypeError):
        return False
    return any(name in _CACHE_PARAM_NAMES for name in sig.parameters)


def _has_stateful_or_causal_descendant(
    module: torch.nn.Module,
    conv_cls: type[Any] | None = None,
) -> bool:
    for sub in module.modules():
        if _is_inflated_causal_conv3d(sub, conv_cls):
            return True
        if _module_accepts_cache_args(sub):
            return True
        if any(hasattr(sub, attr) for attr in ("plain", "causal_cache", "_causal_cache")):
            return True
    return False


def find_pure_tensor_submodules(
    root_module: torch.nn.Module,
    *,
    conv_cls: type[Any] | None = None,
    skip_names: Sequence[str] = (),
    skip_groupnorm: bool = False,
) -> list[tuple[torch.nn.Module, str, torch.nn.Module]]:
    """Discover pure tensor submodules (no Python dict / ``CausalMemoryCache`` state) for safe ``torch.compile``.

    Selects pure blocks and leaves (``GroupNorm`` ``norm1``/``norm2``/``conv_norm_out``,
    ``ResnetBlock``, ``Downsample``, ``Upsample``, ``Attention``, ``InflatedCausalConv3d.conv``,
    ``nn.Conv3d``/``nn.Conv2d``/``nn.Linear``) without ever wrapping outer stateful ``forward``
    methods that mutate ``memory_cache.plain``.
    """
    skip_set = {s.lower() for s in skip_names}
    found: list[tuple[torch.nn.Module, str, torch.nn.Module]] = []

    def _visit(parent: torch.nn.Module) -> None:
        for child_name, child in list(parent.named_children()):
            if child_name.lower() in skip_set:
                continue
            if skip_groupnorm and isinstance(child, torch.nn.GroupNorm):
                continue

            is_causal = _is_inflated_causal_conv3d(child, conv_cls) or _module_accepts_cache_args(child)
            if is_causal:
                # Never compile stateful InflatedCausalConv3d wrapper directly; descend into pure `.conv` if present
                _visit(child)
                continue

            is_container = isinstance(
                child, (torch.nn.ModuleList, torch.nn.ModuleDict, torch.nn.Sequential)
            )
            has_stateful_child = _has_stateful_or_causal_descendant(child, conv_cls)
            has_gn_child = skip_groupnorm and any(
                isinstance(m, torch.nn.GroupNorm) for m in child.modules()
            )
            has_skip_descendant = bool(skip_set) and any(
                n.lower() in skip_set for n, _ in child.named_modules() if n
            )
            if is_container or has_stateful_child or has_gn_child or has_skip_descendant:
                _visit(child)
                continue

            has_params = any(True for _ in child.parameters())
            if has_params or isinstance(
                child, (torch.nn.Conv3d, torch.nn.Conv2d, torch.nn.Linear, torch.nn.GroupNorm)
            ):
                found.append((parent, child_name, child))

    _visit(root_module)
    return found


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


def _atomic_write_file(dest: Path, *parts: bytes) -> Path:
    """Write ``parts`` into a process/UUID-unique ``.tmp`` file and atomically promote via ``os.replace``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    unique_prefix = f".{dest.name}.pid{os.getpid()}.{uuid.uuid4().hex[:8]}."
    with tempfile.NamedTemporaryFile(
        dir=dest.parent, prefix=unique_prefix, suffix=".tmp", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
        try:
            for part in parts:
                tmp.write(part)
            tmp.close()
            if tmp_path.stat().st_size != sum(map(len, parts)):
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


VaeCachePhase = Literal["encode", "decode"]


def configure_inductor_conv_backends() -> bool:
    """Force ATen (cuDNN) for Conv3D autotune and disable coordinate_descent_tuning on Blackwell."""
    os.environ["TORCHINDUCTOR_MAX_AUTOTUNE_CONV_BACKENDS"] = "ATEN"
    os.environ["TORCHINDUCTOR_COORDINATE_DESCENT_TUNING"] = "0"
    try:
        import torch._inductor.config as inductor_config
    except Exception:
        return False
    if hasattr(inductor_config, "coordinate_descent_tuning"):
        inductor_config.coordinate_descent_tuning = False
    if hasattr(inductor_config, "max_autotune_conv_backends"):
        inductor_config.max_autotune_conv_backends = "ATEN"
        return True
    return False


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
        for path in (self.artifacts_path, self._checkpoint_path("encode"), self._checkpoint_path("decode")):
            try:
                if not path.is_file():
                    continue
                if path == self.artifacts_path:
                    meta = json.loads(self.manifest_path.read_bytes())
                    payload = path.read_bytes()
                else:
                    with path.open("rb") as stream:
                        meta = json.loads(stream.readline(4096))
                        payload = stream.read()
                if (
                    meta["cache_key"] != self.cache_key
                    or meta["size_bytes"] != len(payload)
                    or meta["sha256"] != hashlib.sha256(payload).hexdigest()
                ):
                    raise ValueError("Integridad de Mega-Cache invalida.")
                if load_fn(payload) is None:
                    raise ValueError("PyTorch rechazo los artefactos de Mega-Cache.")
                self.hit = True
                self.loaded_bytes += len(payload)
            except Exception as exc:
                self.last_error = f"Fallo cargando Mega-Cache ({type(exc).__name__}): {exc}"
        return self.hit

    def _checkpoint_path(self, phase: VaeCachePhase) -> Path:
        return self.cache_dir / f"{phase}.cache"

    def save(
        self, *, phase: VaeCachePhase = "decode", commit_cb: Callable[[], None] | None = None
    ) -> bool:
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
                "schema_version": "2.0.0",
                "cache_key": self.cache_key,
                "size_bytes": len(raw),
                "sha256": sha,
                "saved_at_unix": round(time.time(), 3),
            }
            header = json.dumps(manifest).encode("utf-8") + b"\n"
            _atomic_write_file(self._checkpoint_path(phase), header, raw)
            if callable(commit_cb):
                commit_cb()
            self.saved_bytes = len(raw)
            return True
        except Exception as exc:
            self.last_error = f"Fallo guardando Mega-Cache ({type(exc).__name__}): {exc}"
            return False


# ---------------------------------------------------------------------------
# Explicit CausalMemoryCache Adapter for InflatedCausalConv3d (INIT / ACTIVE)
# ---------------------------------------------------------------------------

_CAUSAL_ATTR_CANDIDATES: tuple[str, ...] = (
    "causal_cache",
    "_causal_cache",
    "cache_tensor",
    "_cache_tensor",
    "temporal_cache",
)


def _is_inflated_causal_conv3d(module: torch.nn.Module, conv_cls: type[Any] | None = None) -> bool:
    if conv_cls is not None and isinstance(module, conv_cls):
        return True
    return type(module).__name__ == "InflatedCausalConv3d" or (
        hasattr(module, "get_causal_state") and hasattr(module, "set_causal_state")
    )


class CausalMemoryCacheAdapter:
    """Explicit state adapter bridging ``InflatedCausalConv3d`` / ``CausalMemoryCache`` to static CUDA Graphs.

    Extracts and injects per-layer causal temporal tail tensors as a deterministic flat
    ordered dictionary / tuple of fixed pre-allocated buffers on ``cuda:0`` (or active device),
    enabling static ``INIT`` (zero prior state) and ``ACTIVE`` (in-place buffer update) CUDA Graph
    capture/replay while enforcing strict state isolation across the 4 tiles of the ``2x2`` grid.
    """

    def __init__(
        self,
        root_module: torch.nn.Module,
        *,
        conv_cls: type[Any] | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.root_module = root_module
        self._conv_cls = conv_cls
        self.device = device
        self.causal_modules: list[tuple[str, torch.nn.Module]] = [
            (name or f"causal_{idx}", mod)
            for idx, (name, mod) in enumerate(root_module.named_modules())
            if _is_inflated_causal_conv3d(mod, conv_cls)
        ]
        self.layer_names: list[str] = [name for name, _ in self.causal_modules]
        self._fixed_buffers: dict[str, torch.Tensor] = {}

    @property
    def num_causal_layers(self) -> int:
        return len(self.causal_modules)

    @property
    def has_causal_layers(self) -> bool:
        return len(self.causal_modules) > 0

    def _get_cache_map(self, cache_obj: Any | None) -> dict[Any, Any] | None:
        if cache_obj is None:
            return None
        if isinstance(cache_obj, dict):
            return cache_obj
        for attr in ("_cache", "cache", "tensors", "state", "_state", "memory"):
            val = getattr(cache_obj, attr, None)
            if isinstance(val, dict):
                return val
        return None

    def _read_layer_tensor(
        self,
        name: str,
        mod: torch.nn.Module,
        cache_obj: Any | None = None,
    ) -> torch.Tensor | None:
        cache_map = self._get_cache_map(cache_obj)
        if cache_map is not None:
            for key in (name, mod, id(mod)):
                val = cache_map.get(key)
                if isinstance(val, torch.Tensor):
                    return val
        get_fn = getattr(mod, "get_causal_state", None)
        if callable(get_fn):
            val = get_fn()
            if isinstance(val, torch.Tensor):
                return val
        for attr in _CAUSAL_ATTR_CANDIDATES:
            val = getattr(mod, attr, None)
            if isinstance(val, torch.Tensor):
                return val
        return None

    def _write_layer_tensor(
        self,
        name: str,
        mod: torch.nn.Module,
        tensor: torch.Tensor | None,
        cache_obj: Any | None = None,
        *,
        in_place: bool = True,
    ) -> None:
        if tensor is not None:
            validate_no_bf16(tensor, f"causal_state[{name}]")
        cache_map = self._get_cache_map(cache_obj)
        if cache_map is not None:
            if tensor is None:
                for key in (name, mod, id(mod)):
                    cache_map.pop(key, None)
            else:
                target_key = next((k for k in (name, mod, id(mod)) if k in cache_map), name)
                existing = cache_map.get(target_key)
                if (
                    in_place
                    and isinstance(existing, torch.Tensor)
                    and existing.shape == tensor.shape
                    and existing.dtype == tensor.dtype
                    and existing.device == tensor.device
                ):
                    existing.copy_(tensor)
                else:
                    cache_map[target_key] = tensor
            return

        set_fn = getattr(mod, "set_causal_state", None)
        if callable(set_fn):
            set_fn(tensor)
            return

        for attr in _CAUSAL_ATTR_CANDIDATES:
            if hasattr(mod, attr):
                existing = getattr(mod, attr)
                if (
                    tensor is not None
                    and in_place
                    and isinstance(existing, torch.Tensor)
                    and existing.shape == tensor.shape
                    and existing.dtype == tensor.dtype
                    and existing.device == tensor.device
                ):
                    existing.copy_(tensor)
                else:
                    setattr(mod, attr, tensor)
                return

        if tensor is not None:
            mod.causal_cache = tensor  # type: ignore[attr-defined]

    @torch.no_grad()
    def reset_tile_state(self, cache_obj: Any | None = None) -> None:
        """Clear all causal tail buffers to guarantee strict 2x2 per-tile isolation."""
        clear_fn = getattr(cache_obj, "clear", None) if cache_obj is not None else None
        if callable(clear_fn):
            clear_fn()
        for name, mod in self.causal_modules:
            self._write_layer_tensor(name, mod, None, cache_obj=cache_obj, in_place=False)

    @torch.no_grad()
    def extract_state_dict(self, cache_obj: Any | None = None) -> dict[str, torch.Tensor]:
        """Extract all active causal tail tensors as a deterministic flat dictionary."""
        extracted: dict[str, torch.Tensor] = {}
        for name, mod in self.causal_modules:
            tensor = self._read_layer_tensor(name, mod, cache_obj=cache_obj)
            if tensor is not None:
                validate_no_bf16(tensor, f"causal_extract[{name}]")
                extracted[name] = tensor
        return extracted

    @torch.no_grad()
    def extract_state_tuple(self, cache_obj: Any | None = None) -> tuple[torch.Tensor, ...]:
        """Extract causal tail tensors in fixed layer order for CUDA Graph / ONNX I/O."""
        state = self.extract_state_dict(cache_obj=cache_obj)
        return tuple(state[name] for name in self.layer_names if name in state)

    @torch.no_grad()
    def allocate_fixed_buffers(
        self,
        sample_state: dict[str, torch.Tensor] | Sequence[torch.Tensor],
        *,
        device: torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        """Pre-allocate fixed contiguous causal state buffers on ``cuda:0`` (or active device)."""
        target_dev = device or self.device
        items: list[tuple[str, torch.Tensor]]
        if isinstance(sample_state, dict):
            items = list(sample_state.items())
        else:
            items = list(zip(self.layer_names, sample_state, strict=False))

        allocated: dict[str, torch.Tensor] = {}
        for name, tensor in items:
            validate_no_bf16(tensor, f"causal_buffer[{name}]")
            dev = target_dev or tensor.device
            buf = torch.empty(tensor.shape, dtype=tensor.dtype, device=dev).contiguous()
            buf.copy_(tensor.to(device=dev))
            allocated[name] = buf
        self._fixed_buffers = allocated
        return allocated

    @torch.no_grad()
    def inject_state(
        self,
        state: dict[str, torch.Tensor] | Sequence[torch.Tensor],
        cache_obj: Any | None = None,
        *,
        in_place: bool = True,
    ) -> None:
        """Inject flat causal state dict/sequence back into ``InflatedCausalConv3d`` modules."""
        if isinstance(state, dict):
            for name, mod in self.causal_modules:
                if name in state:
                    self._write_layer_tensor(
                        name, mod, state[name], cache_obj=cache_obj, in_place=in_place
                    )
            return

        if len(state) == 0:
            self.reset_tile_state(cache_obj=cache_obj)
            return

        for (name, mod), tensor in zip(self.causal_modules, state, strict=True):
            self._write_layer_tensor(name, mod, tensor, cache_obj=cache_obj, in_place=in_place)

    def make_slice_callable(
        self,
        *,
        forward_fn: Callable[..., torch.Tensor] | None = None,
        cache_obj: Any | None = None,
    ) -> Callable[[torch.Tensor, list[torch.Tensor]], tuple[torch.Tensor, list[torch.Tensor]]]:
        """Build a pure ``(slice_x, flat_cache_in) -> (out, flat_cache_out)`` adapter callable.

        Safe for static ``INIT`` / ``ACTIVE`` CUDA Graph capture and TensorRT ONNX export.
        """
        call_fn = forward_fn or self.root_module

        @torch.no_grad()
        def _adapted_slice(
            x_slice: torch.Tensor,
            flat_cache_in: list[torch.Tensor],
        ) -> tuple[torch.Tensor, list[torch.Tensor]]:
            validate_no_bf16(x_slice, "causal_adapter_input")
            if not flat_cache_in:
                # INIT stage: guarantee clean state with zero leftover tails from previous tiles
                self.reset_tile_state(cache_obj=cache_obj)
            else:
                # ACTIVE stage: inject static causal state buffers in-place
                self.inject_state(flat_cache_in, cache_obj=cache_obj, in_place=True)

            out = call_fn(x_slice, cache_obj) if cache_obj is not None else call_fn(x_slice)
            validate_no_bf16(out, "causal_adapter_output")
            next_state = [t.clone() for t in self.extract_state_tuple(cache_obj=cache_obj)]
            return out, next_state

        return _adapted_slice


def make_comfy_causal_slice(
    model: torch.nn.Module, vae_module: Any, *, phase: Literal["encode", "decode"]
) -> Callable[[torch.Tensor, list[torch.Tensor]], tuple[torch.Tensor, list[torch.Tensor]]]:
    """Flatten the pinned ComfyUI tensor cache with one fresh native cache per invocation."""
    disable_dynamo_on_causal_cache(vae_module)
    layer = model.encoder if phase == "encode" else model.decoder
    native_call = model._encode if phase == "encode" else model._decode
    slice_size = {"head_frames": None} if phase == "encode" else {"tail_frames": None}
    layout: tuple[Any, ...] | None = None

    class _DenseCache(vae_module.CausalMemoryCache):
        def _packable(self, value: torch.Tensor) -> bool:
            return False

    disable_dynamo_on_causal_cache(_DenseCache)

    @torch.no_grad()
    def slice_call(x: torch.Tensor, state: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        nonlocal layout
        cache = _DenseCache()
        try:
            if state:
                if layout is None:
                    raise RuntimeError("Cache causal ACTIVE sin esquema INIT.")
                cache.plain.update(zip(layout, state, strict=True))
            mode = vae_module.MemoryState.ACTIVE if state else vae_module.MemoryState.INITIALIZING
            out = native_call(x, memory_state=mode, memory_cache=cache, **slice_size)
            if cache.packed or cache._rings:
                raise RuntimeError("El adaptador causal requiere colas densas de ComfyUI.")
            if layout is None:
                layout = tuple(cache.plain)
            if cache.plain.keys() != set(layout):
                raise RuntimeError("Los slots del cache causal cambiaron entre INIT y ACTIVE.")
            return out, [cache.plain[key].clone() for key in layout]
        finally:
            cache.free()

    slice_call.export_module = layer  # type: ignore[attr-defined]
    slice_call.vae_module = vae_module  # type: ignore[attr-defined]
    return slice_call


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
        self._mega_cache_checked: bool = False

    def load_mega_cache(self) -> bool:
        """Load portable Mega-Cache artifacts on container/session boot (even if default mode is eager)."""
        self._mega_cache_checked = True
        return self.mega_cache.load()

    def save_mega_cache(
        self, *, phase: VaeCachePhase = "decode", commit_cb: Callable[[], None] | None = None
    ) -> bool:
        """Persist portable Mega-Cache artifacts atomically after cold compilation."""
        if self.effective_mode == "eager":
            return False
        phase_missing = (
            not self.mega_cache._checkpoint_path(phase).is_file()
            and any(k.startswith(phase) or f"_{phase}_" in k for k in self._compiled_callables)
        )
        if not self._dirty_cache and not phase_missing:
            return False
        saved = self.mega_cache.save(phase=phase, commit_cb=commit_cb)
        if saved:
            self._dirty_cache = False
        return saved

    def _degrade_to_compiled(self, reason: str) -> None:
        self.effective_mode = "compiled"
        self.fallback_reason = reason
        self._graphs.clear()
        release_cuda_vram()
        print(f"[VAE-ACCEL] fallback_to_compiled reason={reason}", flush=True)

    def _degrade_to_eager(self, reason: str) -> None:
        self.effective_mode = "eager"
        self.fallback_reason = reason
        self._graphs.clear()
        self._compiled_callables.clear()
        release_cuda_vram()
        print(f"[VAE-ACCEL] fallback_to_eager reason={reason}", flush=True)

    def get_compiled_callable(
        self,
        key: str,
        fn: Callable[..., Any],
    ) -> Callable[..., Any]:
        """Compile a Causal 3D VAE slice callable with fast ``mode="default"`` (ATen Conv3D)."""
        if self.effective_mode == "eager":
            return fn
        cached = self._compiled_callables.get(key)
        if cached is not None:
            return cached
        if not callable(self._compile_fn):
            self._degrade_to_eager("torch.compile no disponible; degradacion limpia a eager.")
            return fn
        # Lazy Mega-Cache hydration before compiling if boot did not check yet
        if not self.mega_cache.hit and not self._mega_cache_checked:
            self.load_mega_cache()
        t0 = time.monotonic()
        print(
            f"[VAE-ACCEL] compile_start key={key} mode={self.effective_mode} torch_compile_mode=default",
            flush=True,
        )
        try:
            if not configure_inductor_conv_backends():
                raise RuntimeError("No se pudo fijar el backend de convolucion Inductor en ATEN.")
            compiled = self._compile_fn(
                fn,
                mode="default",
                fullgraph=False,
                dynamic=False,
            )
            self._compiled_callables[key] = compiled
            self._dirty_cache = True
            elapsed_s = time.monotonic() - t0
            self.compile_s += elapsed_s
            print(
                f"[VAE-ACCEL] compile_done key={key} elapsed_s={elapsed_s:.2f}",
                flush=True,
            )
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
        slice_latents: int | None = None,
    ) -> torch.Tensor:
        """Execute a single tile ``(B, C, T, H, W)`` sequentially through causal ``INIT``/``ACTIVE`` slices.

        - Preserves ``CausalMemoryCache`` tensors explicitly across slices without bypassing causal
          conv state.
        - Never batches 4 tiles in parallel (strictly 1 tile at a time to honor ``<= 68.53 GiB`` VRAM).
        - Uses ``DECODE_TEMPORAL_SLICE_LATENTS = 2`` (``<= 8`` frames/step) by default for decode.
        - Captures at most 2 static graphs (``INIT`` and ``ACTIVE``) per ``(phase, tile_hw)``.
        - Automatically degrades cleanly to ``compiled`` / ``eager`` releasing VRAM on error.
        """
        validate_no_bf16(tile_5d, f"{phase}_input")
        is_encode = phase == "encode"
        eff_slice = (
            (8 if is_encode else DECODE_TEMPORAL_SLICE_LATENTS)
            if slice_latents is None
            else int(slice_latents)
        )
        slices = _split_causal_slices(tile_5d, is_encode=is_encode, slice_latents=eff_slice)
        if not slices:
            raise ValueError("No causal slices produced for tile input.")

        # Try accelerated path; degrade cleanly releasing VRAM on any runtime error
        if self.effective_mode != "eager":
            try:
                return self._execute_slices_accelerated(
                    slices=slices,
                    slice_fn=slice_fn,
                    phase=phase,
                    tile_hw=tile_hw,
                )
            except Exception as exc:
                release_cuda_vram()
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
        export_mod = getattr(slice_fn, "export_module", None)
        vae_mod = getattr(slice_fn, "vae_module", None)
        if vae_mod is not None:
            disable_dynamo_on_causal_cache(vae_mod)

        # If slice_fn wraps a stateful ComfyUI encoder/decoder module, compile its pure tensor
        # submodules instead of wrapping the outer Python dict-mutating slice_call in torch.compile.
        compiled_swaps: list[tuple[torch.nn.Module, str, torch.nn.Module]] = []
        if isinstance(export_mod, torch.nn.Module):
            conv_cls = getattr(vae_mod, "InflatedCausalConv3d", None) if vae_mod is not None else None
            skip_names = ("conv_out",) if phase == "decode" else ()
            pure_targets = find_pure_tensor_submodules(
                export_mod,
                conv_cls=conv_cls,
                skip_names=skip_names,
                skip_groupnorm=False,
            )
            if pure_targets:
                for idx, (parent, child_name, orig_child) in enumerate(pure_targets):
                    sub_key = f"{compiled_key}_sub{idx}_{child_name}"
                    comp_child = self.get_compiled_callable(sub_key, orig_child)
                    if comp_child is not orig_child:
                        setattr(parent, child_name, comp_child)
                        compiled_swaps.append((parent, child_name, orig_child))
                exec_fn = slice_fn
            else:
                exec_fn = self.get_compiled_callable(compiled_key, slice_fn)
        else:
            exec_fn = self.get_compiled_callable(compiled_key, slice_fn)

        try:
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
        finally:
            for parent, child_name, orig_child in reversed(compiled_swaps):
                setattr(parent, child_name, orig_child)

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
        t_cap0 = time.monotonic()
        stage_tag = "graph_capture_init" if stage == "INIT" else "graph_capture_active"
        print(
            f"[VAE-ACCEL] {stage_tag} start phase={phase} key={gkey} shape={tuple(sample_slice.shape)}",
            flush=True,
        )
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
        print(
            f"[VAE-ACCEL] {stage_tag} done phase={phase} key={gkey} elapsed_s={time.monotonic() - t_cap0:.2f}",
            flush=True,
        )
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

    @torch.no_grad()
    def run_adapted_causal_tile(
        self,
        tile_5d: torch.Tensor,
        root_module: torch.nn.Module,
        *,
        phase: Literal["encode", "decode"],
        tile_hw: tuple[int, int],
        slice_latents: int = 8,
        adapter: CausalMemoryCacheAdapter | None = None,
        conv_cls: type[Any] | None = None,
        cache_obj: Any | None = None,
        forward_fn: Callable[..., torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Execute one tile through ``CausalMemoryCacheAdapter`` + static ``INIT``/``ACTIVE`` CUDA Graphs.

        Resets causal buffers before slice 0 (``INIT``) and updates pre-allocated fixed buffers
        in-place across ``ACTIVE`` slices, guaranteeing zero cross-tile state leakage. Falls back
        safely to ``compiled`` / ``eager`` on any capture or execution error.
        """
        causal_adapter = adapter or CausalMemoryCacheAdapter(
            root_module, conv_cls=conv_cls, device=tile_5d.device
        )
        causal_adapter.reset_tile_state(cache_obj=cache_obj)
        slice_callable = causal_adapter.make_slice_callable(
            forward_fn=forward_fn, cache_obj=cache_obj
        )
        try:
            return self.run_causal_tile_slices(
                tile_5d,
                slice_callable,
                phase=phase,
                tile_hw=tile_hw,
                slice_latents=slice_latents,
            )
        finally:
            # Always leave module clean so subsequent tiles in 2x2 grid cannot inherit state
            causal_adapter.reset_tile_state(cache_obj=cache_obj)

    @torch.no_grad()
    def run_adapted_2x2_tiles(
        self,
        tiles_5d: Sequence[torch.Tensor],
        root_module: torch.nn.Module,
        *,
        phase: Literal["encode", "decode"],
        tile_hw: tuple[int, int],
        slice_latents: int = 8,
        conv_cls: type[Any] | None = None,
        cache_factory: Callable[[], Any] | None = None,
        forward_fn: Callable[..., torch.Tensor] | None = None,
    ) -> list[torch.Tensor]:
        """Run all tiles of a static ``2x2`` grid sequentially with strict causal isolation per tile.

        Reuses the same 2 captured static CUDA Graphs (``INIT`` and ``ACTIVE``) across all 4 tiles
        while isolating causal state buffers per tile (zero cross-tile contamination) and never
        batching 4 tiles simultaneously (respecting ``<= 68.53 GiB`` peak VRAM).
        """
        if not tiles_5d:
            return []
        adapter = CausalMemoryCacheAdapter(
            root_module, conv_cls=conv_cls, device=tiles_5d[0].device
        )
        results: list[torch.Tensor] = []
        total_tiles = len(tiles_5d)
        for idx, tile in enumerate(tiles_5d, start=1):
            t_tile0 = time.monotonic()
            print(
                f"[VAE-ACCEL] {phase} tile {idx}/{total_tiles} start shape={tuple(tile.shape)}",
                flush=True,
            )
            tile_cache = cache_factory() if callable(cache_factory) else None
            out = self.run_adapted_causal_tile(
                tile,
                root_module,
                phase=phase,
                tile_hw=tile_hw,
                slice_latents=slice_latents,
                adapter=adapter,
                cache_obj=tile_cache,
                forward_fn=forward_fn,
            )
            print(
                f"[VAE-ACCEL] {phase} tile {idx}/{total_tiles} done elapsed_s={time.monotonic() - t_tile0:.2f}",
                flush=True,
            )
            results.append(out)
        return results

    @contextlib.contextmanager
    def accelerate_comfy_vae(
        self,
        vae_object: Any,
        *,
        phase: Literal["encode", "decode"],
        tile_hw: tuple[int, int],
        conv_cls: type[Any] | None = None,
        vae_module: Any | None = None,
    ) -> Any:
        """Compile pure tensor submodules of ComfyUI VAE without tracing ``memory_cache.plain``."""
        if self.effective_mode == "eager" or vae_object is None:
            yield self
            return

        root = getattr(vae_object, "first_stage_model", None)
        attr_name = "encoder" if phase == "encode" else "decoder"
        target_mod = getattr(root, attr_name, None) if root is not None else None
        if target_mod is None or not isinstance(target_mod, torch.nn.Module):
            yield self
            return

        resolved_vae_mod = vae_module
        if resolved_vae_mod is None and conv_cls is not None:
            resolved_vae_mod = sys.modules.get(getattr(conv_cls, "__module__", ""))
        if resolved_vae_mod is not None:
            disable_dynamo_on_causal_cache(resolved_vae_mod)

        adapter = CausalMemoryCacheAdapter(target_mod, conv_cls=conv_cls)
        if self.effective_mode == "compiled_graph":
            self.effective_mode = "compiled"
            self.fallback_reason = "Ruta nativa compilada (bloques tensoriales puros sin captura CUDA Graph)."

        cache_key = f"comfy_{phase}_{tile_hw[0]}x{tile_hw[1]}"
        # Compile GroupNorms (norm1/norm2/conv_norm_out) in-place on both Encoder and Decoder;
        # only keep conv_out untouched in Decoder.
        skip_names = ("conv_out",) if phase == "decode" else ()
        pure_targets = find_pure_tensor_submodules(
            target_mod,
            conv_cls=conv_cls,
            skip_names=skip_names,
            skip_groupnorm=False,
        )

        swapped: list[tuple[Any, str, Any]] = []
        if pure_targets:
            for idx, (parent, child_name, orig_child) in enumerate(pure_targets):
                sub_key = f"{cache_key}_sub{idx}_{child_name}"
                compiled_child = self.get_compiled_callable(sub_key, orig_child)
                if compiled_child is not orig_child:
                    setattr(parent, child_name, compiled_child)
                    swapped.append((parent, child_name, orig_child))
            norm_count = sum(
                1
                for _parent, child_name, orig_child in pure_targets
                if isinstance(orig_child, torch.nn.GroupNorm) or "norm" in child_name.lower()
            )
            print(
                f"[VAE-ACCEL] pure_submodules_compiled phase={phase} "
                f"count={len(swapped)}/{len(pure_targets)} norms={norm_count}",
                flush=True,
            )
        else:
            orig_mod = target_mod
            compiled_mod = self.get_compiled_callable(cache_key, orig_mod)
            if compiled_mod is not orig_mod:
                setattr(root, attr_name, compiled_mod)
                swapped.append((root, attr_name, orig_mod))

        if not swapped:
            yield self
            return

        try:
            yield self
        except Exception as exc:
            # Restore original eager submodules and release VRAM before degrading
            for parent, child_name, orig_child in reversed(swapped):
                setattr(parent, child_name, orig_child)
            swapped.clear()
            release_cuda_vram()
            self._degrade_to_eager(
                f"Fallo ejecucion VAE compilado en {phase} ({type(exc).__name__}): {exc}"
            )
            raise
        finally:
            for parent, child_name, orig_child in reversed(swapped):
                setattr(parent, child_name, orig_child)
            if adapter.has_causal_layers:
                adapter.reset_tile_state()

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
