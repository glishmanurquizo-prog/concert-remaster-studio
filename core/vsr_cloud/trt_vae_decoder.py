"""ADR-10 Phase B: TensorRT 10.15.1.29 Stateful STRONGLY_TYPED VAE Decoder Only.

Implements the ADR-10 Phase B contract on Blackwell (``sm_120`` RTX-PRO-6000):
- Strictly pinned to ``tensorrt-cu13==10.15.1.29``:
  * BANNED: ``TensorRT-RTX 1.5/1.6/1.7`` on ``cu130`` (gVisor ABI/runtime conflict).
  * BANNED: ``TensorRT 10.16.1.11`` (``TensorRT#4906`` regression on RTX PRO 6000).
- Scope: **VAE Decoder ONLY** (VAE Encoder remains in Phase A ``torch.compile``).
- ONNX Export: strictly ``dynamo=False, opset_version=17`` (BANNED: ``opset=20``) with
  causal conv3d tail states exposed as explicit named inputs/outputs.
- Engine Matrix: up to **4 static ``.plan`` engines** persisted at runtime under
  ``/work/.trt_cache/{gpu_sku}_trt10.15.1.29/`` (NEVER written at image build time):
  * ``INIT`` & ``ACTIVE`` x ``640x960`` (2.5x) and ``512x752`` (2.0x).
- Numerical Safety:
  * ``NetworkDefinitionCreationFlag.STRONGLY_TYPED`` mandatory.
  * Every ``GroupNorm`` and ``conv_out`` layer locked strictly to **FP32**.
  * BANNED: FP8 / INT8 ConvRot on VAE Conv3d layers, BANNED: BF16 outputs.
  * Mandatory numerical gate ``PSNR >= 58.0 dB`` vs. PyTorch FP16 reference prior to
    atomic ``.plan.tmp -> .plan`` promotion (``os.replace``).
- Instant Rollback Switch: ``VAE_DECODER_BACKEND`` (``"compiled_graph"`` | ``"tensorrt_fp16"``,
  safe default ``"compiled_graph"``) with automatic traceable degradation to
  ``"compiled_graph"`` if TensorRT is unavailable, version-mismatched, or fails PSNR.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import torch
import torch.nn as nn

from core.vsr_cloud.vae_accelerator import (
    DECODE_TEMPORAL_SLICE_LATENTS,
    SUPPORTED_TILE_RESOLUTIONS,
    VaeSiliconAccelerator,
    detect_silicon_versions,
    release_cuda_vram,
    resolve_safe_decode_slice_latents,
    validate_no_bf16,
)

VaeDecoderBackend = Literal["compiled_graph", "tensorrt_fp16"]
EffectiveVaeDecoderBackend = Literal["tensorrt_fp16", "compiled_graph", "compiled", "eager"]
VALID_VAE_DECODER_BACKENDS: tuple[VaeDecoderBackend, ...] = (
    "compiled_graph",
    "tensorrt_fp16",
)
DEFAULT_VAE_DECODER_BACKEND: VaeDecoderBackend = "compiled_graph"

DEFAULT_TRT_DECODE_TEMPORAL_SLICE: int = DECODE_TEMPORAL_SLICE_LATENTS
MAX_TRT_WORKSPACE_GIB: int = 8
MAX_TRT_WORKSPACE_BYTES: int = MAX_TRT_WORKSPACE_GIB * (1024 ** 3)
DEFAULT_TRT_BUILD_TIMEOUT_S: float = 14.0

PINNED_TENSORRT_VERSION: str = "10.15.1.29"
PINNED_TENSORRT_SPEC: str = f"tensorrt-cu13=={PINNED_TENSORRT_VERSION}"
BANNED_TENSORRT_VERSIONS: tuple[str, ...] = ("10.16.1.11",)
BANNED_TENSORRT_RTX_PATTERNS: tuple[str, ...] = (
    "tensorrt-rtx",
    "tensorrt_rtx",
    "trt-rtx",
)

REQUIRED_ONNX_OPSET: int = 17
REQUIRED_ONNX_DYNAMO: bool = False
MIN_TRT_PSNR_DB: float = 58.0

# Exact 4-engine runtime matrix (INIT/ACTIVE x 640x960 and 512x752)
TRT_DECODER_STAGES: tuple[Literal["INIT", "ACTIVE"], ...] = ("INIT", "ACTIVE")
TRT_DECODER_MATRIX: tuple[tuple[Literal["INIT", "ACTIVE"], tuple[int, int]], ...] = (
    ("INIT", (640, 960)),
    ("ACTIVE", (640, 960)),
    ("INIT", (512, 752)),
    ("ACTIVE", (512, 752)),
)


def normalize_vae_decoder_backend(raw: str | None = None) -> VaeDecoderBackend:
    """Resolve ``VAE_DECODER_BACKEND`` with safe default ``'compiled_graph'``."""
    candidate = (
        raw if raw is not None else os.environ.get("VAE_DECODER_BACKEND", DEFAULT_VAE_DECODER_BACKEND)
    )
    cleaned = str(candidate or DEFAULT_VAE_DECODER_BACKEND).strip().lower()
    if cleaned in VALID_VAE_DECODER_BACKENDS:
        return cleaned  # type: ignore[return-value]
    return DEFAULT_VAE_DECODER_BACKEND


def validate_tensorrt_version_policy(spec_or_version: str | None) -> str:
    """Enforce strict ADR-10 Phase B pin to ``tensorrt-cu13==10.15.1.29``.

    Rejects:
    - ``TensorRT-RTX 1.5/1.6/1.7`` on ``cu130``
    - ``TensorRT 10.16.1.11`` (``TensorRT#4906`` on RTX PRO 6000)
    - Any version other than exact ``10.15.1.29``
    """
    raw = str(spec_or_version or "").strip()
    lower = raw.lower()
    if not raw:
        raise ValueError(
            f"PROHIBIDO (ADR-10 Fase B): especificacion TensorRT vacia; fijar {PINNED_TENSORRT_SPEC}."
        )
    for banned_pkg in BANNED_TENSORRT_RTX_PATTERNS:
        if banned_pkg in lower:
            raise ValueError(
                f"PROHIBIDO (ADR-10 Fase B): TensorRT-RTX ({raw!r}) vetado en cu130; "
                f"usar exclusivamente {PINNED_TENSORRT_SPEC}."
            )
    for banned_ver in BANNED_TENSORRT_VERSIONS:
        if banned_ver in lower:
            raise ValueError(
                f"PROHIBIDO (ADR-10 Fase B): TensorRT {banned_ver} vetado (TensorRT#4906 en RTX PRO 6000); "
                f"fijar estrictamente {PINNED_TENSORRT_SPEC}."
            )
    if lower not in {PINNED_TENSORRT_SPEC, PINNED_TENSORRT_VERSION}:
        raise ValueError(
            f"PROHIBIDO (ADR-10 Fase B): version TensorRT no autorizada ({raw!r}); "
            f"se exige pin exacto {PINNED_TENSORRT_SPEC}."
        )
    return PINNED_TENSORRT_VERSION


def validate_onnx_export_policy(*, dynamo: bool, opset_version: int) -> None:
    """Enforce ADR-10 Phase B ONNX export contract: ``dynamo=False, opset=17`` (ban ``opset=20``)."""
    if dynamo is not False:
        raise ValueError(
            "PROHIBIDO (ADR-10 Fase B): la exportacion ONNX del VAE Decoder exige dynamo=False."
        )
    if int(opset_version) != REQUIRED_ONNX_OPSET:
        raise ValueError(
            f"PROHIBIDO (ADR-10 Fase B): opset={opset_version} rechazado (opset=20 vetado); "
            f"se exige estrictamente opset={REQUIRED_ONNX_OPSET}."
        )


def validate_trt_precision_policy(
    *,
    strongly_typed: bool = True,
    allow_fp8_conv: bool = False,
    allow_int8_conv: bool = False,
) -> None:
    """Enforce ``STRONGLY_TYPED`` and hard ban on FP8/INT8 ConvRot in VAE Conv3d."""
    if not strongly_typed:
        raise ValueError(
            "PROHIBIDO (ADR-10 Fase B): el motor TensorRT VAE Decoder exige STRONGLY_TYPED."
        )
    if allow_fp8_conv or allow_int8_conv:
        raise ValueError(
            "PROHIBIDO (ADR-10 Fase B): FP8/INT8 ConvRot vetados en Conv3d del VAE; "
            "mantener FP16 con GroupNorm y conv_out bloqueados en FP32."
        )


@torch.no_grad()
def compute_psnr_db(
    reference: torch.Tensor,
    candidate: torch.Tensor,
    *,
    max_val: float = 1.0,
) -> float:
    """Compute FP32 PSNR (dB) between PyTorch FP16 reference and TensorRT candidate output."""
    validate_no_bf16(reference, "trt_psnr_reference")
    validate_no_bf16(candidate, "trt_psnr_candidate")
    ref_f32 = reference.detach().to(dtype=torch.float32)
    cand_f32 = candidate.detach().to(device=ref_f32.device, dtype=torch.float32)
    if ref_f32.shape != cand_f32.shape:
        raise ValueError(
            f"Desajuste de forma en validacion PSNR TRT: ref={tuple(ref_f32.shape)} vs cand={tuple(cand_f32.shape)}."
        )
    if not torch.isfinite(cand_f32).all():
        return 0.0
    mse = float(torch.mean((ref_f32 - cand_f32) ** 2).item())
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10((max_val * max_val) / mse))


def _sanitize_gpu_sku(gpu_sku: str | None) -> str:
    raw = str(gpu_sku or "").strip()
    if not raw:
        raw = detect_silicon_versions()["gpu_sku"]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_").lower()
    return cleaned or "cpu"


def resolve_trt_cache_dir(
    *,
    work_mount: Path = Path("/work"),
    gpu_sku: str | None = None,
    fallback_root: Path = Path("/tmp/runtime_trt_cache"),
) -> Path:
    """Resolve runtime TRT cache dir ``/work/.trt_cache/{gpu_sku}_trt10.15.1.29/`` (runtime only)."""
    sku = _sanitize_gpu_sku(gpu_sku)
    subdir = f"{sku}_trt{PINNED_TENSORRT_VERSION}"
    if work_mount.is_dir() and os.access(work_mount, os.W_OK):
        target = work_mount / ".trt_cache" / subdir
    else:
        target = fallback_root / subdir
    with contextlib.suppress(OSError):
        target.mkdir(parents=True, exist_ok=True)
    return target


def plan_filename_for(stage: Literal["INIT", "ACTIVE"], tile_hw: tuple[int, int]) -> str:
    """Return canonical ``.plan`` filename for ``(stage, tile_hw)`` in the 4-engine matrix."""
    if stage not in TRT_DECODER_STAGES:
        raise ValueError(f"Etapa TRT invalida: {stage!r}; usar 'INIT' o 'ACTIVE'.")
    hw = (int(tile_hw[0]), int(tile_hw[1]))
    if hw not in SUPPORTED_TILE_RESOLUTIONS:
        raise ValueError(
            f"Resolucion de tile TRT no soportada: {hw}; permitidas: {SUPPORTED_TILE_RESOLUTIONS}."
        )
    return f"vae_dec_{stage.lower()}_{hw[0]}x{hw[1]}.plan"


def _atomic_promote_plan(plan_bytes: bytes, dest_path: Path) -> Path:
    """Atomically write ``.plan.tmp``, verify byte size, and promote via ``os.replace``."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not plan_bytes:
        raise ValueError("Motor TensorRT serializado vacio; abortando promocion atomica.")
    with tempfile.NamedTemporaryFile(
        dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(plan_bytes)
            tmp.flush()
            tmp.close()
            if tmp_path.stat().st_size != len(plan_bytes):
                raise OSError(f"Escritura atomica incompleta para {dest}")
            os.replace(tmp_path, dest)
        finally:
            tmp.close()
            tmp_path.unlink(missing_ok=True)
    return dest


class _StatefulDecoderOnnxWrapper(nn.Module):
    """Wraps a stateful decoder callable so causal caches become explicit ONNX I/O tensors."""

    def __init__(
        self,
        slice_fn: Callable[[torch.Tensor, list[torch.Tensor]], tuple[torch.Tensor, list[torch.Tensor]]],
        *,
        stage: Literal["INIT", "ACTIVE"],
    ) -> None:
        super().__init__()
        self._slice_fn = slice_fn
        module = getattr(slice_fn, "export_module", None)
        if isinstance(module, nn.Module):
            self.decoder = module
        self._stage = stage

    def forward(
        self,
        latent_slice: torch.Tensor,
        *cache_in: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        in_state = [] if self._stage == "INIT" else list(cache_in)
        out, cache_out = self._slice_fn(latent_slice, in_state)
        return (out, *cache_out)


class TrtRunnerProtocol(Protocol):
    """Minimal protocol for executing a compiled TRT engine plan (real TRT or test double)."""

    def execute(
        self,
        latent_slice: torch.Tensor,
        cache_in: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]: ...


@dataclass
class TrtBuildArtifact:
    """Metadata and validation record for one compiled TRT ``.plan`` engine."""

    stage: Literal["INIT", "ACTIVE"]
    tile_hw: tuple[int, int]
    plan_path: Path
    onnx_path: Path
    trt_version: str = PINNED_TENSORRT_VERSION
    opset_version: int = REQUIRED_ONNX_OPSET
    dynamo: bool = REQUIRED_ONNX_DYNAMO
    strongly_typed: bool = True
    fp32_locked_layers: list[str] = field(default_factory=list)
    psnr_db: float = 0.0
    passed_psnr_gate: bool = False
    input_names: list[str] = field(default_factory=list)
    output_names: list[str] = field(default_factory=list)
    build_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "tile_hw": list(self.tile_hw),
            "plan_path": str(self.plan_path),
            "onnx_path": str(self.onnx_path),
            "trt_version": self.trt_version,
            "opset_version": self.opset_version,
            "dynamo": self.dynamo,
            "strongly_typed": self.strongly_typed,
            "fp32_locked_layers": list(self.fp32_locked_layers),
            "psnr_db": round(self.psnr_db, 3),
            "passed_psnr_gate": bool(self.passed_psnr_gate),
            "input_names": list(self.input_names),
            "output_names": list(self.output_names),
            "build_s": round(self.build_s, 4),
        }


@dataclass
class TrtDecoderTelemetry:
    """Telemetry snapshot emitted for ADR-10 Phase B VAE Decoder backend selection."""

    vae_decoder_backend_requested: VaeDecoderBackend = DEFAULT_VAE_DECODER_BACKEND
    vae_decoder_backend: EffectiveVaeDecoderBackend = DEFAULT_VAE_DECODER_BACKEND
    trt_version: str = "none"
    trt_cache_dir: str = ""
    plans_ready: list[str] = field(default_factory=list)
    trt_psnr_db: float | None = None
    fp32_locked_layers_count: int = 0
    trt_fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "vae_decoder_backend_requested": self.vae_decoder_backend_requested,
            "vae_decoder_backend": self.vae_decoder_backend,
            "trt_version": self.trt_version,
            "trt_cache_dir": self.trt_cache_dir,
            "trt_plans_ready": list(self.plans_ready),
            "trt_psnr_db": round(self.trt_psnr_db, 3) if self.trt_psnr_db is not None else None,
            "trt_fp32_locked_layers_count": int(self.fp32_locked_layers_count),
            "trt_fallback_reason": self.trt_fallback_reason,
        }


def _configure_strongly_typed_fp32_guards(network: Any, trt_mod: Any) -> list[str]:
    """Verify FP32 at the math nodes of the already typed ONNX graph."""
    locked: list[str] = []
    has_norm = False
    has_conv_out = False
    float_dt = trt_mod.DataType.FLOAT
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        name, kind = str(layer.name), str(layer.type).lower()
        lower = name.lower()
        is_norm = "normalization" in kind or "instancenormalization" in lower
        is_conv_out = "convolution" in kind and ("conv_out" in lower or "out_conv" in lower)
        if not (is_norm or is_conv_out):
            continue
        tensors = [layer.get_input(0), layer.get_output(0)]
        if any(tensor is None or tensor.dtype != float_dt for tensor in tensors):
            raise RuntimeError(f"TensorRT VAE sin FP32 en la capa {name}.")
        locked.append(name)
        has_norm |= is_norm
        has_conv_out |= is_conv_out
    if not (has_norm and has_conv_out):
        raise RuntimeError("TensorRT VAE no pudo verificar GroupNorm y conv_out en FP32.")
    return locked


class _RealTensorRtPlanRunner:
    """Executes a deserialized TensorRT 10.15.1.29 ``.plan`` on ``cuda:0`` with ``@torch.no_grad()``."""

    def __init__(
        self,
        plan_bytes: bytes,
        *,
        trt_module: Any,
        input_names: Sequence[str],
        output_names: Sequence[str],
    ) -> None:
        self._trt = trt_module
        self._logger = trt_module.Logger(trt_module.Logger.WARNING)
        self._runtime = trt_module.Runtime(self._logger)
        self._engine = self._runtime.deserialize_cuda_engine(plan_bytes)
        if self._engine is None:
            raise RuntimeError("No se pudo deserializar el motor TensorRT (.plan).")
        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError("No se pudo crear el contexto de ejecucion TensorRT.")
        self._input_names = list(input_names)
        self._output_names = list(output_names)

    def _torch_dtype(self, name: str) -> torch.dtype:
        dtype = self._engine.get_tensor_dtype(name)
        if dtype == self._trt.DataType.HALF:
            return torch.float16
        if dtype == self._trt.DataType.FLOAT:
            return torch.float32
        raise RuntimeError(f"Tipo TensorRT prohibido para {name}: {dtype}.")

    @torch.no_grad()
    def execute(
        self,
        latent_slice: torch.Tensor,
        cache_in: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        validate_no_bf16(latent_slice, "trt_decoder_input")
        dev = latent_slice.device
        inputs = [latent_slice.contiguous(), *[c.contiguous() for c in cache_in]]
        for name, tensor in zip(self._input_names, inputs, strict=True):
            if tensor.dtype != self._torch_dtype(name) or not tensor.is_cuda:
                raise RuntimeError(f"TensorRT VAE recibio un tensor incompatible para {name}.")
            if not self._context.set_input_shape(name, tuple(tensor.shape)):
                raise RuntimeError(f"TensorRT VAE rechazo la forma de {name}.")
            if not self._context.set_tensor_address(name, int(tensor.data_ptr())):
                raise RuntimeError(f"TensorRT VAE rechazo la direccion de {name}.")

        outputs: list[torch.Tensor] = []
        for name in self._output_names:
            shape = tuple(int(d) for d in self._context.get_tensor_shape(name))
            buf = torch.empty(shape, dtype=self._torch_dtype(name), device=dev)
            if not self._context.set_tensor_address(name, int(buf.data_ptr())):
                raise RuntimeError(f"TensorRT VAE rechazo el buffer de {name}.")
            outputs.append(buf)

        stream = torch.cuda.current_stream(dev)
        ok = self._context.execute_async_v3(int(stream.cuda_stream))
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 devolvio False en VAE Decoder.")
        stream.synchronize()
        out_frame = outputs[0]
        validate_no_bf16(out_frame, "trt_decoder_output")
        return out_frame, outputs[1:]


class StatefulTrtVaeDecoder:
    """ADR-10 Phase B TensorRT ``10.15.1.29`` Stateful ``STRONGLY_TYPED`` VAE Decoder controller.

    - Strictly **Decoder ONLY** (never compiles VAE Encoder).
    - Exports ONNX with ``dynamo=False, opset=17`` and explicit causal tail I/O.
    - Builds up to 4 ``.plan`` engines (``INIT``/``ACTIVE`` x ``640x960``/``512x752``)
      under ``/work/.trt_cache/{gpu_sku}_trt10.15.1.29/``.
    - Locks ``GroupNorm`` and ``conv_out`` to FP32 under ``STRONGLY_TYPED`` (zero FP8/INT8).
    - Enforces ``PSNR >= 58.0 dB`` before atomic ``.tmp -> .plan`` promotion.
    - Degrades cleanly and traceably to ``"compiled_graph"`` on any failure or rollback.
    """

    def __init__(
        self,
        *,
        backend: str | None = None,
        work_mount: Path = Path("/work"),
        gpu_sku: str | None = None,
        min_psnr_db: float = MIN_TRT_PSNR_DB,
        decode_temporal_slice: int = DEFAULT_TRT_DECODE_TEMPORAL_SLICE,
        workspace_limit_bytes: int = MAX_TRT_WORKSPACE_BYTES,
        build_timeout_s: float = DEFAULT_TRT_BUILD_TIMEOUT_S,
        trt_module: Any | None = None,
        onnx_export_fn: Callable[..., Any] | None = None,
        runner_factory: Callable[[bytes, Sequence[str], Sequence[str]], TrtRunnerProtocol] | None = None,
        fallback_accelerator: VaeSiliconAccelerator | None = None,
    ) -> None:
        self.requested_backend: VaeDecoderBackend = normalize_vae_decoder_backend(backend)
        self.effective_backend: EffectiveVaeDecoderBackend = self.requested_backend
        self.work_mount = Path(work_mount)
        self.gpu_sku = _sanitize_gpu_sku(gpu_sku)
        self.cache_dir = resolve_trt_cache_dir(work_mount=self.work_mount, gpu_sku=self.gpu_sku)
        self.min_psnr_db = float(min_psnr_db)
        self.decode_temporal_slice: int = resolve_safe_decode_slice_latents(decode_temporal_slice)
        if int(workspace_limit_bytes) <= 0 or int(workspace_limit_bytes) > MAX_TRT_WORKSPACE_BYTES:
            raise ValueError(
                f"PROHIBIDO (OOM VRAM): workspace TensorRT ({workspace_limit_bytes}) debe ser <= {MAX_TRT_WORKSPACE_GIB} GiB."
            )
        self.workspace_limit_bytes: int = int(workspace_limit_bytes)
        self.build_timeout_s: float = max(0.05, float(build_timeout_s))
        self._trt_module = trt_module
        self._onnx_export_fn = onnx_export_fn
        self._runner_factory = runner_factory
        self._explicit_fallback_accelerator: bool = fallback_accelerator is not None
        self.fallback_accelerator = fallback_accelerator or VaeSiliconAccelerator(
            mode="compiled", work_mount=self.work_mount
        )
        self.artifacts: dict[tuple[Literal["INIT", "ACTIVE"], tuple[int, int]], TrtBuildArtifact] = {}
        self._runners: dict[tuple[Literal["INIT", "ACTIVE"], tuple[int, int]], TrtRunnerProtocol] = {}
        self.trt_version: str = "none"
        self.fallback_reason: str | None = None
        self.last_psnr_db: float | None = None

    def _resolve_trt_module(self) -> Any:
        if self._trt_module is not None:
            mod = self._trt_module
        else:
            import tensorrt as mod  # type: ignore[import-not-found]

        version = str(getattr(mod, "__version__", ""))
        validate_tensorrt_version_policy(version)
        self.trt_version = version
        return mod

    def _degrade_to_compiled(self, reason: str) -> None:
        self.effective_backend = "compiled"
        self.fallback_reason = reason
        release_cuda_vram()

    def _degrade_to_compiled_graph(self, reason: str) -> None:
        self.effective_backend = "compiled_graph"
        self.fallback_reason = reason
        release_cuda_vram()

    def _degrade_to_eager(self, reason: str) -> None:
        self.effective_backend = "eager"
        self.fallback_reason = reason
        release_cuda_vram()

    def plan_path(self, stage: Literal["INIT", "ACTIVE"], tile_hw: tuple[int, int]) -> Path:
        return self.cache_dir / plan_filename_for(stage, tile_hw)

    @torch.no_grad()
    def export_decoder_onnx(
        self,
        slice_fn: Callable[[torch.Tensor, list[torch.Tensor]], tuple[torch.Tensor, list[torch.Tensor]]],
        *,
        stage: Literal["INIT", "ACTIVE"],
        tile_hw: tuple[int, int],
        sample_latent: torch.Tensor,
        sample_cache_in: Sequence[torch.Tensor] = (),
        phase: Literal["encode", "decode"] = "decode",
        dynamo: bool = REQUIRED_ONNX_DYNAMO,
        opset_version: int = REQUIRED_ONNX_OPSET,
    ) -> tuple[Path, list[str], list[str]]:
        """Export **VAE Decoder ONLY** to ONNX with ``dynamo=False, opset=17`` and explicit causal I/O."""
        if phase != "decode":
            raise ValueError(
                "PROHIBIDO (ADR-10 Fase B): TensorRT se aplica SOLO al VAE Decoder "
                "(el Encoder permanece en Fase A compilada)."
            )
        validate_onnx_export_policy(dynamo=dynamo, opset_version=opset_version)
        validate_no_bf16(sample_latent, "onnx_export_latent")
        if sample_latent.ndim == 5 and int(sample_latent.shape[2]) > self.decode_temporal_slice:
            raise ValueError(
                f"PROHIBIDO (OOM VRAM): la exportacion ONNX/TRT del VAE Decoder exige "
                f"temporal_slice <= {self.decode_temporal_slice} latentes "
                f"(recibido T={int(sample_latent.shape[2])})."
            )
        for idx, c in enumerate(sample_cache_in):
            validate_no_bf16(c, f"onnx_export_cache_in_{idx}")

        wrapper = _StatefulDecoderOnnxWrapper(slice_fn, stage=stage).eval()
        probe_in = [] if stage == "INIT" else [c.detach() for c in sample_cache_in]
        probe_out, probe_cache_out = slice_fn(sample_latent.detach(), probe_in)
        validate_no_bf16(probe_out, "onnx_export_output")

        input_names = ["latent_slice"] + [f"cache_in_{i}" for i in range(len(probe_in))]
        output_names = ["decoded_rgb"] + [f"cache_out_{i}" for i in range(len(probe_cache_out))]

        onnx_path = self.cache_dir / f"vae_dec_{stage.lower()}_{tile_hw[0]}x{tile_hw[1]}.onnx"
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        export_args: tuple[torch.Tensor, ...] = (sample_latent.detach(), *probe_in)

        export_fn = self._onnx_export_fn or torch.onnx.export
        export_fn(
            wrapper,
            export_args,
            str(onnx_path),
            export_params=True,
            opset_version=REQUIRED_ONNX_OPSET,
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            dynamo=REQUIRED_ONNX_DYNAMO,
        )
        return onnx_path, input_names, output_names

    @torch.no_grad()
    def build_and_validate_engine(
        self,
        slice_fn: Callable[[torch.Tensor, list[torch.Tensor]], tuple[torch.Tensor, list[torch.Tensor]]],
        *,
        stage: Literal["INIT", "ACTIVE"],
        tile_hw: tuple[int, int],
        sample_latent: torch.Tensor,
        sample_cache_in: Sequence[torch.Tensor] = (),
        phase: Literal["encode", "decode"] = "decode",
        allow_fp8_conv: bool = False,
        allow_int8_conv: bool = False,
        strongly_typed: bool = True,
        force_rebuild: bool = False,
    ) -> TrtBuildArtifact:
        """Export ONNX (opset=17, dynamo=False), build ``STRONGLY_TYPED`` TRT 10.15.1.29 plan,
        lock ``GroupNorm`` & ``conv_out`` to FP32, validate ``PSNR >= 58 dB``, and promote atomically.
        """
        if phase != "decode":
            raise ValueError(
                "PROHIBIDO (ADR-10 Fase B): TensorRT solo permitido en VAE Decoder."
            )
        validate_trt_precision_policy(
            strongly_typed=strongly_typed,
            allow_fp8_conv=allow_fp8_conv,
            allow_int8_conv=allow_int8_conv,
        )
        t0 = time.monotonic()
        trt_mod = self._resolve_trt_module()
        plan_dest = self.plan_path(stage, tile_hw)
        onnx_path, input_names, output_names = self.export_decoder_onnx(
            slice_fn,
            stage=stage,
            tile_hw=tile_hw,
            sample_latent=sample_latent,
            sample_cache_in=sample_cache_in,
            phase="decode",
        )

        # Reference PyTorch FP16 (or FP32 on CPU) baseline for numerical PSNR >= 58 dB check
        ref_in = [] if stage == "INIT" else [c.detach().clone() for c in sample_cache_in]
        ref_out, ref_cache = slice_fn(sample_latent.detach().clone(), ref_in)
        validate_no_bf16(ref_out, "trt_reference_output")

        plan_bytes = b""
        meta_file = plan_dest.with_suffix(".meta.json")
        onnx_bytes = onnx_path.read_bytes()
        onnx_sha = hashlib.sha256(onnx_bytes).hexdigest()
        if not force_rebuild:
            with contextlib.suppress(OSError, ValueError, TypeError, AttributeError):
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                raw_plan = plan_dest.read_bytes()
                if (
                    meta.get("onnx_sha256") == onnx_sha
                    and meta.get("plan_sha256") == hashlib.sha256(raw_plan).hexdigest()
                    and meta.get("fp32_locked_layers")
                ):
                    plan_bytes = raw_plan
                    fp32_locked = list(meta["fp32_locked_layers"])
        if not plan_bytes:
            remaining_before = self.build_timeout_s - (time.monotonic() - t0)
            if remaining_before <= 0.0:
                release_cuda_vram()
                raise TimeoutError(
                    f"TensorRT builder excedio el limite de {self.build_timeout_s:.1f}s antes de compilar."
                )

            build_result: dict[str, Any] = {}
            build_error: list[BaseException] = []

            def _build_plan_worker() -> None:
                try:
                    if torch.cuda.is_available():
                        torch.cuda.set_device(0)
                    logger = trt_mod.Logger(trt_mod.Logger.WARNING)
                    builder = trt_mod.Builder(logger)
                    flags = 1 << int(trt_mod.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
                    network = builder.create_network(flags)
                    parser = trt_mod.OnnxParser(network, logger)
                    if not parser.parse(onnx_bytes):
                        errs = []
                        for idx in range(int(getattr(parser, "num_errors", 0))):
                            errs.append(str(parser.get_error(idx)))
                        raise RuntimeError(
                            f"Error parseando ONNX en TensorRT 10.15.1.29: {'; '.join(errs)}"
                        )

                    locked_layers = _configure_strongly_typed_fp32_guards(network, trt_mod)
                    config = builder.create_builder_config()
                    if (
                        hasattr(config, "set_memory_pool_limit")
                        and hasattr(trt_mod, "MemoryPoolType")
                        and hasattr(trt_mod.MemoryPoolType, "WORKSPACE")
                    ):
                        config.set_memory_pool_limit(
                            trt_mod.MemoryPoolType.WORKSPACE,
                            int(self.workspace_limit_bytes),
                        )
                    elif hasattr(config, "max_workspace_size"):
                        config.max_workspace_size = int(self.workspace_limit_bytes)
                    if hasattr(config, "builder_optimization_level"):
                        with contextlib.suppress(Exception):
                            config.builder_optimization_level = 1
                    if hasattr(trt_mod, "BuilderFlag") and hasattr(trt_mod.BuilderFlag, "TF32"):
                        config.clear_flag(trt_mod.BuilderFlag.TF32)
                    serialized = builder.build_serialized_network(network, config)
                    if serialized is None:
                        raise RuntimeError("TensorRT build_serialized_network devolvio None.")
                    build_result["plan_bytes"] = bytes(serialized)
                    build_result["fp32_locked"] = locked_layers
                except BaseException as exc:  # noqa: BLE001
                    build_error.append(exc)

            worker = threading.Thread(target=_build_plan_worker, daemon=True)
            worker.start()
            worker.join(timeout=remaining_before)
            if worker.is_alive():
                release_cuda_vram()
                raise TimeoutError(
                    f"TensorRT builder excedio el limite rapido de {self.build_timeout_s:.1f}s "
                    f"(< 15s); abortando hacia compiled."
                )
            if build_error:
                release_cuda_vram()
                raise build_error[0]
            plan_bytes = build_result["plan_bytes"]
            fp32_locked = build_result["fp32_locked"]

        runner = self._instantiate_runner(plan_bytes, trt_mod, input_names, output_names)
        cand_out, cand_cache = runner.execute(
            sample_latent.detach().clone(),
            [] if stage == "INIT" else [c.detach().clone() for c in sample_cache_in],
        )
        state_pairs = zip(ref_cache, cand_cache, strict=True)
        scores = [compute_psnr_db(ref_out, cand_out)]
        scores.extend(compute_psnr_db(ref, cand) for ref, cand in state_pairs)
        psnr_db = min(scores)
        self.last_psnr_db = min(psnr_db, 120.0)
        passed = psnr_db >= self.min_psnr_db
        if not passed:
            raise RuntimeError(
                f"Compuerta numerica TRT fallida en {stage} {tile_hw[0]}x{tile_hw[1]}: "
                f"PSNR={psnr_db:.2f} dB < {self.min_psnr_db:.1f} dB; motor .plan rechazado."
            )

        # Promote atomically ONLY after passing PSNR >= 58 dB
        _atomic_promote_plan(plan_bytes, plan_dest)
        artifact = TrtBuildArtifact(
            stage=stage,
            tile_hw=(int(tile_hw[0]), int(tile_hw[1])),
            plan_path=plan_dest,
            onnx_path=onnx_path,
            trt_version=self.trt_version,
            opset_version=REQUIRED_ONNX_OPSET,
            dynamo=REQUIRED_ONNX_DYNAMO,
            strongly_typed=True,
            fp32_locked_layers=fp32_locked,
            psnr_db=self.last_psnr_db,
            passed_psnr_gate=True,
            input_names=input_names,
            output_names=output_names,
            build_s=time.monotonic() - t0,
        )
        _atomic_promote_plan(
            json.dumps({
                **artifact.to_dict(),
                "onnx_sha256": onnx_sha,
                "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
            }, indent=2).encode("utf-8"),
            plan_dest.with_suffix(".meta.json"),
        )
        key = (stage, (int(tile_hw[0]), int(tile_hw[1])))
        self.artifacts[key] = artifact
        self._runners[key] = runner
        return artifact

    def _instantiate_runner(
        self,
        plan_bytes: bytes,
        trt_mod: Any,
        input_names: Sequence[str],
        output_names: Sequence[str],
    ) -> TrtRunnerProtocol:
        if self._runner_factory is not None:
            return self._runner_factory(plan_bytes, input_names, output_names)
        return _RealTensorRtPlanRunner(
            plan_bytes,
            trt_module=trt_mod,
            input_names=input_names,
            output_names=output_names,
        )

    @torch.no_grad()
    def decode_tile_slices(
        self,
        tile_5d: torch.Tensor,
        slice_fn: Callable[[torch.Tensor, list[torch.Tensor]], tuple[torch.Tensor, list[torch.Tensor]]],
        *,
        tile_hw: tuple[int, int],
        slice_latents: int = DEFAULT_TRT_DECODE_TEMPORAL_SLICE,
        output_buffer: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode one latent tile ``(B, C, T_lat, H_lat, W_lat)`` using TRT 10.15.1.29 or safe fallback.

        Always caps temporal slicing to ``decode_temporal_slice`` (default ``2`` latents / ``<= 8``
        frames) to prevent single-tensor OOM on 96 GB Blackwell, and degrades first to ``compiled``
        (releasing VRAM) before ever falling back to ``eager``.
        """
        validate_no_bf16(tile_5d, "vae_decoder_tile_in")
        hw = (int(tile_hw[0]), int(tile_hw[1]))
        effective_slice = max(1, min(int(slice_latents), self.decode_temporal_slice))

        if self.effective_backend != "tensorrt_fp16":
            out = self.fallback_accelerator.run_causal_tile_slices(
                tile_5d,
                slice_fn,
                phase="decode",
                tile_hw=hw,
                slice_latents=effective_slice,
            )
            self.effective_backend = self.fallback_accelerator.effective_mode
            if output_buffer is not None and out is not output_buffer:
                return output_buffer.copy_(out)
            return out

        try:
            # Split into bounded temporal slices (<= 2 latents = <= 8 frames/step)
            total_t = int(tile_5d.shape[2])
            step = effective_slice
            slices = (
                [tile_5d]
                if total_t <= step
                else [tile_5d[:, :, p : min(p + step, total_t), :, :] for p in range(0, total_t, step)]
            )
            cache_state: list[torch.Tensor] = []
            outputs: list[torch.Tensor] = []
            offset = 0

            def emit(out: torch.Tensor) -> None:
                nonlocal offset
                if output_buffer is None:
                    outputs.append(out)
                else:
                    end = offset + out.size(2)
                    output_buffer[:, :, offset:end].copy_(out)
                    offset = end
            active_ref_t = int(slices[1].shape[2]) if len(slices) > 1 else int(slices[0].shape[2])

            for idx, slc in enumerate(slices):
                stage: Literal["INIT", "ACTIVE"] = "INIT" if idx == 0 else "ACTIVE"
                if stage == "ACTIVE" and int(slc.shape[2]) != active_ref_t:
                    out, cache_state = slice_fn(slc, cache_state)
                    validate_no_bf16(out, "vae_decoder_tail_out")
                    emit(out)
                    continue

                key = (stage, hw)
                if key not in self._runners:
                    self.build_and_validate_engine(
                        slice_fn,
                        stage=stage,
                        tile_hw=hw,
                        sample_latent=slc,
                        sample_cache_in=cache_state,
                        phase="decode",
                    )
                runner = self._runners[key]
                out, cache_state = runner.execute(slc, cache_state)
                validate_no_bf16(out, "trt_vae_decoder_out")
                emit(out)

            if output_buffer is not None:
                if offset != output_buffer.size(2):
                    raise RuntimeError("El decoder TRT produjo un conteo de cuadros incorrecto.")
                return output_buffer
            return torch.cat(outputs, dim=2) if len(outputs) > 1 else outputs[0]
        except Exception as exc:
            release_cuda_vram()
            # Degrade first to compiled (or explicit fallback accelerator mode) before eager
            if self._explicit_fallback_accelerator and self.fallback_accelerator.effective_mode == "compiled_graph":
                self._degrade_to_compiled_graph(
                    f"Degradacion automatica VAE Decoder TRT -> compiled_graph ({type(exc).__name__}): {exc}"
                )
            else:
                if self.fallback_accelerator.effective_mode != "compiled":
                    self.fallback_accelerator.effective_mode = "compiled"
                self._degrade_to_compiled(
                    f"Degradacion automatica VAE Decoder TRT -> compiled ({type(exc).__name__}): {exc}"
                )
            out = self.fallback_accelerator.run_causal_tile_slices(
                tile_5d,
                slice_fn,
                phase="decode",
                tile_hw=hw,
                slice_latents=effective_slice,
            )
            # Reflect the true executed backend (e.g. compiled or eager if compiled also failed)
            self.effective_backend = self.fallback_accelerator.effective_mode
            if output_buffer is not None and out is not output_buffer:
                return output_buffer.copy_(out)
            return out

    def snapshot_telemetry(self) -> TrtDecoderTelemetry:
        locked_total = sum(len(a.fp32_locked_layers) for a in self.artifacts.values())
        return TrtDecoderTelemetry(
            vae_decoder_backend_requested=self.requested_backend,
            vae_decoder_backend=self.effective_backend,
            trt_version=self.trt_version,
            trt_cache_dir=str(self.cache_dir),
            plans_ready=sorted(a.plan_path.name for a in self.artifacts.values()),
            trt_psnr_db=self.last_psnr_db,
            fp32_locked_layers_count=locked_total,
            trt_fallback_reason=self.fallback_reason,
        )


__all__ = [
    "BANNED_TENSORRT_RTX_PATTERNS",
    "BANNED_TENSORRT_VERSIONS",
    "DEFAULT_TRT_BUILD_TIMEOUT_S",
    "DEFAULT_TRT_DECODE_TEMPORAL_SLICE",
    "DEFAULT_VAE_DECODER_BACKEND",
    "EffectiveVaeDecoderBackend",
    "MAX_TRT_WORKSPACE_BYTES",
    "MAX_TRT_WORKSPACE_GIB",
    "MIN_TRT_PSNR_DB",
    "PINNED_TENSORRT_SPEC",
    "PINNED_TENSORRT_VERSION",
    "REQUIRED_ONNX_DYNAMO",
    "REQUIRED_ONNX_OPSET",
    "StatefulTrtVaeDecoder",
    "TRT_DECODER_MATRIX",
    "TRT_DECODER_STAGES",
    "TrtBuildArtifact",
    "TrtDecoderTelemetry",
    "TrtRunnerProtocol",
    "VALID_VAE_DECODER_BACKENDS",
    "VaeDecoderBackend",
    "compute_psnr_db",
    "normalize_vae_decoder_backend",
    "plan_filename_for",
    "resolve_trt_cache_dir",
    "validate_onnx_export_policy",
    "validate_tensorrt_version_policy",
    "validate_trt_precision_policy",
]
