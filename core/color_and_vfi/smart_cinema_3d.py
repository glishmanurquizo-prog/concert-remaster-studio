"""ADR-09 Level 2/3 Neural 3D Scene Engine & Local ONNX A/B Viewer Proxies.

Implements the commercial-license-clean (Apache-2.0 / MIT) neural 3D stack:
- Strictly ``@torch.no_grad()`` throughout (NEVER ``@torch.inference_mode()``).
- Streaming micro-batches ``batch_size <= 8`` keeping extra VRAM ``< 2.0 GiB``.
- Hard BF16 rejection on ``Video-Depth-Anything-Small`` (FP16 on GPU, FP32 on CPU only).
- Components:
  1. ``VideoDepthAnythingSmallEngine`` (Apache-2.0): temporal relative depth estimation.
  2. ``BiRefNetLiteMattingEngine`` (MIT): fine foreground alpha matting preserving
     musicians, guitars, drums, and cymbals.
  3. ``fast_guided_upsample`` (``s=4``, zero halos): edge-aligned upsampling to 1800x1200.
  4. ``FaceParsingEngine`` (``YuNet`` MIT + ``BiSeNet`` MIT): soft facial mask feeding
     partial CAT16 skin recovery (``D <= 0.55``) and SPAN 2x facial attenuation.
  5. ``StabilizedConcertAutoColor``: deterministic concert ``CubeLUT3D`` bank modulated
     by Hampel + cut-aware Bilateral FIR (``R=8``) statistics (zero flicker on strobes).
  6. ``LocalOnnxProxyEngine``: local ``Depth-Anything-V2-Small`` ONNX FP16 (Apache-2.0)
     + ``MODNet`` ONNX (Apache-2.0) cached in RAM per ``(song_id, frame)`` with clean
     fallback to ``analytic_v1`` reporting ``depth_backend`` for <150 ms A/B previews.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import threading
import traceback
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.color_and_vfi.cinema_finish import (
    CubeLUT3D,
    _box_filter_separable,
    _smoothstep,
    _validate_not_bf16,
)
from core.color_and_vfi.oklab_p010 import oklab_to_rgb, rgb_to_oklab

logger = logging.getLogger(__name__)


class _DropXFormersWarningFilter(logging.Filter):
    """Filter cosmetic ``dinov2: xFormers not available`` log warnings on Blackwell sm_120."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage().lower()
        except Exception:
            return True
        return "xformers" not in msg


def _silence_dinov2_xformers_warnings() -> None:
    """Suppress cosmetic xFormers availability warnings from DINOv2 / Video-Depth-Anything."""
    warnings.filterwarnings("ignore", message=r".*xFormers.*", category=UserWarning)
    filt = _DropXFormersWarningFilter()
    for log_name in ("dinov2", "video_depth_anything"):
        lg = logging.getLogger(log_name)
        if not any(isinstance(f, _DropXFormersWarningFilter) for f in lg.filters):
            lg.addFilter(filt)


def _configure_opencv_cpu_dnn_safely(cv2_mod: Any) -> tuple[int, int]:
    """Return safe CPU DNN backend/target IDs without triggering OpenCV CUDA target warnings."""
    with contextlib.suppress(Exception):
        utils = getattr(cv2_mod, "utils", None)
        cv_log = getattr(utils, "logging", None)
        if cv_log is not None and hasattr(cv_log, "setLogLevel") and hasattr(cv_log, "LOG_LEVEL_ERROR"):
            cv_log.setLogLevel(cv_log.LOG_LEVEL_ERROR)
    dnn = getattr(cv2_mod, "dnn", None)
    backend_id = int(getattr(dnn, "DNN_BACKEND_OPENCV", 0)) if dnn is not None else 0
    target_id = int(getattr(dnn, "DNN_TARGET_CPU", 0)) if dnn is not None else 0
    return backend_id, target_id


_silence_dinov2_xformers_warnings()

MAX_3D_STREAM_BATCH_SIZE: int = 8
MAX_3D_EXTRA_VRAM_GIB: float = 2.0

DEFAULT_DEPTH3D_WEIGHTS_DIR = Path("/cache/models/finishing/depth3d")
DEFAULT_LOCAL_ONNX_PROXY_DIR = Path(
    os.environ.get("LOCALAPPDATA", str(Path.home()))
) / "ConcertRemasterStudio" / "models" / "proxies"

# Locked commercial-clean (Apache-2.0 / MIT) checkpoint filenames
VIDEO_DEPTH_SMALL_FILENAME = "video_depth_anything_vits.pth"
BIREFNET_LITE_MATTING_FILENAME = "birefnet_lite_matting.safetensors"
YUNET_MIT_FILENAME = "face_detection_yunet_2023mar.onnx"
BISENET_MIT_FILENAME = "bisenet_face_parsing_mit.onnx"

# Local ONNX A/B preview proxies (Apache-2.0)
LOCAL_DEPTH_V2_SMALL_ONNX = "depth_anything_v2_vits_fp16.onnx"
LOCAL_MODNET_ONNX = "modnet_photographic_portrait_matting.onnx"

_FORBIDDEN_DEPTH3D_PATTERNS: tuple[str, ...] = (
    "video-depth-anything-base",
    "video_depth_anything_base",
    "video-depth-anything-large",
    "video_depth_anything_large",
    "jonathandinu",
    "fastsam",
    "robustvideomatting",
    "2xliveactionv1",
    "ridcp",
)

_KR_709: float = 0.2126
_KG_709: float = 0.7152
_KB_709: float = 0.0722


def _reject_forbidden_checkpoint_name(path_or_id: str | Path | None) -> None:
    if not path_or_id:
        return
    lower = str(path_or_id).lower().replace("\\", "/")
    for bad in _FORBIDDEN_DEPTH3D_PATTERNS:
        if bad in lower:
            raise ValueError(
                f"Bloqueo legal ADR-09: checkpoint prohibido detectado ({bad!r}) en {path_or_id!r}. "
                "Usar solo pesos comerciales limpios Apache-2.0 / MIT."
            )


def _reject_bf16_precision(
    *,
    dtype: torch.dtype | None = None,
    precision: str | None = None,
    tensor: torch.Tensor | None = None,
    component: str = "Video-Depth-Anything-Small",
) -> None:
    """Enforce hard ADR-09 ban on BF16 in depth/3D estimation."""
    if dtype == torch.bfloat16:
        raise ValueError(
            f"PROHIBIDO (ADR-09): {component} no admite BF16 (torch.bfloat16). "
            "Usar FP16 en GPU o FP32 en CPU."
        )
    if precision is not None and precision.strip().lower() in {"bf16", "bfloat16"}:
        raise ValueError(
            f"PROHIBIDO (ADR-09): {component} no admite precision={precision!r} (BF16). "
            "Usar 'fp16' en GPU o 'fp32' en CPU."
        )
    if tensor is not None and tensor.dtype == torch.bfloat16:
        raise ValueError(
            f"PROHIBIDO (ADR-09): tensor de entrada en BF16 rechazado por {component}. "
            "Convertir a FP16 (GPU) o FP32 (CPU)."
        )


def _extract_luma_b1hw(rgb_bchw: torch.Tensor) -> torch.Tensor:
    x = rgb_bchw.to(dtype=torch.float32).clamp(0.0, 1.0)
    return _KR_709 * x[:, 0:1] + _KG_709 * x[:, 1:2] + _KB_709 * x[:, 2:3]


# ---------------------------------------------------------------------------
# Fast Guided Upsampling (s=4, Zero Halos, Edge-Aligned to 1800x1200)
# ---------------------------------------------------------------------------


@torch.no_grad()
def fast_guided_upsample(
    guide_hr: torch.Tensor,
    mask_lr: torch.Tensor,
    *,
    subsample: int = 4,
    radius: int = 8,
    eps: float = 1e-3,
) -> torch.Tensor:
    """Fast Guided Filter upsampling (He & Sun, ``s=4``) producing crisp zero-halo masks.

    Args:
        guide_hr: High-resolution guide ``(B, 1|3, H, W)`` or ``(1|3, H, W)`` in ``[0, 1]`` FP32/FP16.
        mask_lr: Low-resolution depth/alpha/face mask ``(B, 1, h, w)`` or ``(1, h, w)`` in ``[0, 1]``.
        subsample: Subsampling factor ``s`` (default ``4`` per ADR-09).
        radius: Effective HR filter radius before subsampling (``r_lr = max(1, radius // s)``).
        eps: Regularization floor preventing division instability in flat regions.
    """
    _validate_not_bf16(guide_hr, "guide_hr")
    _validate_not_bf16(mask_lr, "mask_lr")

    squeeze_b = guide_hr.ndim == 3
    g_hr = guide_hr.unsqueeze(0) if squeeze_b else guide_hr
    m_lr = mask_lr.unsqueeze(0) if mask_lr.ndim == 3 else mask_lr
    if m_lr.ndim == 2:
        m_lr = m_lr.unsqueeze(0).unsqueeze(0)

    g_hr = torch.nan_to_num(g_hr.to(dtype=torch.float32), nan=0.0, posinf=1.0, neginf=0.0).clamp(
        0.0, 1.0
    )
    if g_hr.shape[1] == 3:
        g_luma = _extract_luma_b1hw(g_hr)
    else:
        g_luma = g_hr[:, 0:1]

    m_lr = torch.nan_to_num(
        m_lr.to(device=g_luma.device, dtype=torch.float32), nan=0.0, posinf=1.0, neginf=0.0
    ).clamp(0.0, 1.0)
    if m_lr.shape[1] > 1:
        m_lr = m_lr[:, 0:1]

    _, _, h_hr, w_hr = g_luma.shape
    s = max(1, int(subsample))
    h_sub = max(4, h_hr // s)
    w_sub = max(4, w_hr // s)
    r_lr = max(1, int(radius) // s)
    eps_safe = max(1e-5, float(eps))

    g_sub = F.interpolate(g_luma, size=(h_sub, w_sub), mode="area")
    if m_lr.shape[2] != h_sub or m_lr.shape[3] != w_sub:
        p_sub = F.interpolate(m_lr, size=(h_sub, w_sub), mode="bilinear", align_corners=False)
    else:
        p_sub = m_lr

    mean_g = _box_filter_separable(g_sub, radius=r_lr)
    mean_p = _box_filter_separable(p_sub, radius=r_lr)
    mean_gp = _box_filter_separable(g_sub * p_sub, radius=r_lr)
    mean_gg = _box_filter_separable(g_sub * g_sub, radius=r_lr)

    cov_gp = mean_gp - mean_g * mean_p
    var_g = (mean_gg - mean_g * mean_g).clamp_min(0.0)

    a_sub = cov_gp / (var_g + eps_safe)
    b_sub = mean_p - a_sub * mean_g

    mean_a_sub = _box_filter_separable(a_sub, radius=r_lr)
    mean_b_sub = _box_filter_separable(b_sub, radius=r_lr)

    mean_a_hr = F.interpolate(mean_a_sub, size=(h_hr, w_hr), mode="bilinear", align_corners=False)
    mean_b_hr = F.interpolate(mean_b_sub, size=(h_hr, w_hr), mode="bilinear", align_corners=False)

    # Zero-halo clamp bounded strictly within local [min, max] envelope of input mask
    p_min = p_sub.amin(dim=(2, 3), keepdim=True)
    p_max = p_sub.amax(dim=(2, 3), keepdim=True)
    out = (mean_a_hr * g_luma + mean_b_hr).clamp(min=0.0, max=1.0)
    out = torch.minimum(torch.maximum(out, p_min), p_max)
    out = torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    return out.squeeze(0) if squeeze_b else out


# ---------------------------------------------------------------------------
# Data Contract for Per-Batch 3D Scene Maps
# ---------------------------------------------------------------------------


@dataclass
class Scene3DMaps:
    """High-resolution 3D depth, subject matte, and facial masks aligned to ``(B, 1, H, W)``."""

    depth_hr: torch.Tensor | None = None
    subject_matte_hr: torch.Tensor | None = None
    face_mask_hr: torch.Tensor | None = None
    depth_backend: str = "analytic_v1"
    neural_3d_active: bool = False
    fallback_reasons: list[str] = field(default_factory=list)
    auto_color_lut_name: str | None = None


# ---------------------------------------------------------------------------
# ONNX Runtime Helper (Optional Local Dependency)
# ---------------------------------------------------------------------------


def _create_onnx_session(onnx_path: Path, *, prefer_cuda: bool = True) -> Any | None:
    try:
        import onnxruntime as ort  # type: ignore[import-untyped]
    except Exception:
        return None
    available = set(ort.get_available_providers())
    providers: list[str] = []
    if prefer_cuda and "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    if "DmlExecutionProvider" in available:
        providers.append("DmlExecutionProvider")
    providers.append("CPUExecutionProvider")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)


def _run_onnx_spatial_model(
    session: Any,
    rgb_bchw: torch.Tensor,
    *,
    input_hw: tuple[int, int] = (518, 518),
    normalize_imagenet: bool = True,
) -> torch.Tensor:
    """Run an ONNX spatial model over FP32/FP16 ``(B, 3, H, W)`` and return ``(B, 1, h, w)`` FP32."""
    inp_meta = session.get_inputs()[0]
    inp_name = inp_meta.name
    inp_type = str(getattr(inp_meta, "type", "tensor(float)")).lower()
    want_fp16 = "float16" in inp_type

    x = F.interpolate(
        rgb_bchw.to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0),
        size=input_hw,
        mode="bilinear",
        align_corners=False,
    )
    if normalize_imagenet:
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        x = (x - mean) / std
    arr = x.numpy().astype(np.float16 if want_fp16 else np.float32, copy=False)
    outputs = session.run(None, {inp_name: arr})
    raw = np.asarray(outputs[0], dtype=np.float32)
    if raw.ndim == 2:
        raw = raw[None, None, :, :]
    elif raw.ndim == 3:
        raw = raw[:, None, :, :]
    elif raw.ndim == 4 and raw.shape[1] != 1 and raw.shape[-1] == 1:
        raw = np.transpose(raw, (0, 3, 1, 2))
    out = torch.from_numpy(np.ascontiguousarray(raw[:, :1, :, :])).to(
        device=rgb_bchw.device, dtype=torch.float32
    )
    return torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)


def _normalize_per_frame_01(x_b1hw: torch.Tensor) -> torch.Tensor:
    """Normalize a ``(B, 1, H, W)`` map robustly per frame into ``[0.0, 1.0]``."""
    b = x_b1hw.shape[0]
    flat = x_b1hw.reshape(b, -1)
    lo = torch.quantile(flat, 0.02, dim=1).view(b, 1, 1, 1)
    hi = torch.quantile(flat, 0.98, dim=1).view(b, 1, 1, 1)
    span = (hi - lo).clamp_min(1e-5)
    return ((x_b1hw - lo) / span).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# 1. Video-Depth-Anything-Small (Apache-2.0, Strict FP16 GPU / FP32 CPU, NO BF16)
# ---------------------------------------------------------------------------


class VideoDepthAnythingSmallEngine:
    """Blackwell-safe wrapper for ``Video-Depth-Anything-Small`` (Apache-2.0).

    - Hard-rejects BF16 (``torch.bfloat16`` / ``"bf16"``) per ADR-09.
    - Runs strictly in FP16 on CUDA or FP32 on CPU in streaming micro-batches ``<= 8``.
    - Degrades cleanly to ``available=False`` with traceable ``fallback_reason`` when
      checkpoint weights are absent.
    """

    LICENSE = "Apache-2.0"
    REPO_ID = "depth-anything/Video-Depth-Anything-Small"

    def __init__(
        self,
        weights_path: str | Path | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        precision: str | None = None,
        input_hw: tuple[int, int] = (518, 518),
        model_override: nn.Module | None = None,
    ) -> None:
        _reject_bf16_precision(dtype=dtype, precision=precision, component="Video-Depth-Anything-Small")
        _reject_forbidden_checkpoint_name(weights_path)

        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if dtype is not None:
            resolved_dtype = dtype
        elif precision is not None:
            p = precision.strip().lower()
            if p == "fp16":
                resolved_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            elif p == "fp32":
                resolved_dtype = torch.float32
            else:
                raise ValueError(f"Precision no soportada para Video-Depth-Anything-Small: {precision!r}")
        else:
            resolved_dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        _reject_bf16_precision(dtype=resolved_dtype, component="Video-Depth-Anything-Small")
        self.dtype = resolved_dtype
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self._native_temporal_model = False
        self.weights_path = (
            Path(weights_path) if weights_path else (DEFAULT_DEPTH3D_WEIGHTS_DIR / VIDEO_DEPTH_SMALL_FILENAME)
        )
        self.model: nn.Module | None = None
        self.onnx_session: Any | None = None
        self.available: bool = False
        self.backend: str = "analytic_v1"
        self.fallback_reason: str = ""

        if model_override is not None:
            # Keep weights in FP32 and use CUDA FP16 autocast in forward() — NEVER blind .half()
            # (dpt_temporal.py casts activations to .float() before output_conv2).
            self.model = model_override.to(device=self.device, dtype=torch.float32).eval()
            self.available = True
            self.backend = "video_depth_anything_small_fp16" if self.dtype == torch.float16 else "video_depth_anything_small_fp32"
            return

        if not self.weights_path.is_file():
            self.fallback_reason = (
                f"Checkpoint Video-Depth-Anything-Small no encontrado en {self.weights_path}; "
                "fallback trazable a Nivel 1 analitico."
            )
            logger.info(self.fallback_reason)
            return

        self._load_checkpoint(self.weights_path)

    def _load_checkpoint(self, ckpt_path: Path) -> None:
        suffix = ckpt_path.suffix.lower()
        try:
            if suffix == ".onnx":
                sess = _create_onnx_session(ckpt_path, prefer_cuda=(self.device.type == "cuda"))
                if sess is None:
                    self.fallback_reason = "onnxruntime no disponible para Video-Depth-Anything-Small ONNX."
                    return
                self.onnx_session = sess
                self.available = True
                self.backend = "video_depth_anything_small_onnx"
                return

            if suffix in {".pt", ".ts"}:
                loaded = torch.jit.load(str(ckpt_path), map_location=self.device)
                self.model = loaded.to(device=self.device, dtype=torch.float32).eval()
                self.available = True
                self.backend = (
                    "video_depth_anything_small_fp16"
                    if self.dtype == torch.float16
                    else "video_depth_anything_small_fp32"
                )
                return

            # PyTorch .pth / .safetensors checkpoint: attempt official VideoDepthAnything if installed
            _silence_dinov2_xformers_warnings()
            from video_depth_anything.video_depth import VideoDepthAnything  # type: ignore[import-untyped]

            model = VideoDepthAnything(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
            if suffix == ".safetensors":
                from safetensors.torch import load_file  # type: ignore[import-untyped]

                state = load_file(str(ckpt_path), device="cpu")
            else:
                state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            # Keep weights strictly in FP32; GPU execution uses torch.amp.autocast("cuda", float16).
            self.model = model.to(device=self.device, dtype=torch.float32).eval()
            self._native_temporal_model = True
            self.available = True
            self.backend = (
                "video_depth_anything_small_fp16"
                if self.dtype == torch.float16
                else "video_depth_anything_small_fp32"
            )
        except Exception as exc:
            self.fallback_reason = (
                f"No se pudo cargar Video-Depth-Anything-Small ({exc}); fallback a Nivel 1 analitico."
            )
            logger.warning(self.fallback_reason)

    @torch.no_grad()
    def infer_depth(
        self,
        rgb_bchw: torch.Tensor,
        *,
        dtype: torch.dtype | None = None,
        precision: str | None = None,
    ) -> torch.Tensor | None:
        """Estimate normalized inverse depth ``(B, 1, h, w)`` in ``[0, 1]`` (1=near subject, 0=far bg)."""
        _reject_bf16_precision(
            dtype=dtype, precision=precision, tensor=rgb_bchw, component="Video-Depth-Anything-Small"
        )
        if not self.available:
            return None

        x = rgb_bchw.unsqueeze(0) if rgb_bchw.ndim == 3 else rgb_bchw
        if x.shape[0] > MAX_3D_STREAM_BATCH_SIZE:
            parts = [
                self.infer_depth(sub, dtype=dtype, precision=precision)
                for sub in x.split(MAX_3D_STREAM_BATCH_SIZE)
            ]
            return torch.cat([p for p in parts if p is not None], dim=0)

        if self.onnx_session is not None:
            raw = _run_onnx_spatial_model(self.onnx_session, x, input_hw=self.input_hw)
            return _normalize_per_frame_01(raw)

        assert self.model is not None
        eff_dtype = dtype if dtype is not None else self.dtype
        _reject_bf16_precision(dtype=eff_dtype, component="Video-Depth-Anything-Small")
        if self.device.type == "cpu" and eff_dtype == torch.float16:
            eff_dtype = torch.float32

        x_in = F.interpolate(
            x.to(device=self.device, dtype=torch.float32).clamp(0.0, 1.0),
            size=self.input_hw,
            mode="bilinear",
            align_corners=False,
        )
        use_cuda_fp16 = self.device.type == "cuda" and eff_dtype == torch.float16
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.float16)
            if use_cuda_fp16
            else contextlib.nullcontext()
        )
        with torch.no_grad(), amp_ctx:
            if self._native_temporal_model:
                mean = x_in.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
                std = x_in.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
                x_norm = (x_in - mean) / std
                out = self.model(x_norm.unsqueeze(0)).squeeze(0)
            else:
                out = self.model(x_in)
        if isinstance(out, (tuple, list)):
            out = out[0]
        out_f = out.to(device=rgb_bchw.device, dtype=torch.float32)
        if out_f.ndim == 3:
            out_f = out_f.unsqueeze(1)
        elif out_f.ndim == 2:
            out_f = out_f.unsqueeze(0).unsqueeze(0)
        return _normalize_per_frame_01(torch.nan_to_num(out_f[:, :1], nan=0.0, posinf=1.0, neginf=0.0))


# ---------------------------------------------------------------------------
# 2. BiRefNet_lite-matting (MIT, Musicians / Guitars / Drums / Cymbals)
# ---------------------------------------------------------------------------


class BiRefNetLiteMattingEngine:
    """MIT-licensed ``BiRefNet_lite-matting`` foreground alpha matting engine (ADR-09)."""

    LICENSE = "MIT"
    REPO_ID = "ZhengPeng7/BiRefNet_lite-matting"

    def __init__(
        self,
        weights_path: str | Path | None = None,
        *,
        device: torch.device | str | None = None,
        input_hw: tuple[int, int] = (512, 512),
        model_override: nn.Module | None = None,
    ) -> None:
        _reject_forbidden_checkpoint_name(weights_path)
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.weights_path = (
            Path(weights_path)
            if weights_path
            else (DEFAULT_DEPTH3D_WEIGHTS_DIR / BIREFNET_LITE_MATTING_FILENAME)
        )
        self.model: nn.Module | None = None
        self._native_model = False
        self.onnx_session: Any | None = None
        self.available: bool = False
        self.backend: str = "analytic_v1"
        self.fallback_reason: str = ""

        if model_override is not None:
            # Keep weights strictly FP32 and run CUDA forward under autocast(float16).
            self.model = model_override.to(device=self.device, dtype=torch.float32).eval()
            self.available = True
            self.backend = "birefnet_lite_matting"
            return

        if not self.weights_path.is_file():
            self.fallback_reason = (
                f"Checkpoint BiRefNet_lite-matting no encontrado en {self.weights_path}; "
                "fallback a mascara estructural analitica."
            )
            logger.info(self.fallback_reason)
            return

        self._load_checkpoint(self.weights_path)

    def _load_checkpoint(self, ckpt_path: Path) -> None:
        suffix = ckpt_path.suffix.lower()
        try:
            if suffix == ".onnx":
                sess = _create_onnx_session(ckpt_path, prefer_cuda=(self.device.type == "cuda"))
                if sess is None:
                    self.fallback_reason = "onnxruntime no disponible para BiRefNet_lite-matting ONNX."
                    return
                self.onnx_session = sess
                self.available = True
                self.backend = "birefnet_lite_matting_onnx"
                return
            if suffix in {".pt", ".ts"}:
                loaded = torch.jit.load(str(ckpt_path), map_location=self.device)
                self.model = loaded.to(device=self.device, dtype=torch.float32).eval()
                self.available = True
                self.backend = "birefnet_lite_matting"
                return
            from crs_birefnet.birefnet import BiRefNet  # type: ignore[import-untyped]
            from safetensors.torch import load_file

            model = BiRefNet(bb_pretrained=False)
            model.load_state_dict(load_file(str(ckpt_path), device="cpu"), strict=True)
            self.model = model.to(device=self.device, dtype=torch.float32).eval()
            self._native_model = True
            self.available = True
            self.backend = "birefnet_lite_matting"
        except Exception as exc:
            self.fallback_reason = (
                f"No se pudo cargar BiRefNet_lite-matting ({exc}); fallback a mascara analitica."
            )
            logger.warning(self.fallback_reason)

    @torch.no_grad()
    def infer_matte(self, rgb_bchw: torch.Tensor) -> torch.Tensor | None:
        """Predict soft foreground alpha matte ``(B, 1, h, w)`` in ``[0.0, 1.0]``."""
        _validate_not_bf16(rgb_bchw, "rgb_bchw")
        if not self.available:
            return None

        x = rgb_bchw.unsqueeze(0) if rgb_bchw.ndim == 3 else rgb_bchw
        if x.shape[0] > MAX_3D_STREAM_BATCH_SIZE:
            parts = [self.infer_matte(sub) for sub in x.split(MAX_3D_STREAM_BATCH_SIZE)]
            return torch.cat([p for p in parts if p is not None], dim=0)

        if self.onnx_session is not None:
            raw = _run_onnx_spatial_model(self.onnx_session, x, input_hw=self.input_hw)
            if float(raw.min().item()) < 0.0 or float(raw.max().item()) > 1.0:
                raw = torch.sigmoid(raw)
            return raw.clamp(0.0, 1.0)

        assert self.model is not None
        x_in = F.interpolate(
            x.to(device=self.device, dtype=torch.float32).clamp(0.0, 1.0),
            size=self.input_hw,
            mode="bilinear",
            align_corners=False,
        )
        if self._native_model:
            mean = x_in.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
            std = x_in.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
            x_in = (x_in - mean) / std
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.float16)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        with torch.no_grad(), amp_ctx:
            out = self.model(x_in)
        if isinstance(out, (tuple, list)):
            out = out[-1]
        out_f = torch.nan_to_num(out.to(device=rgb_bchw.device, dtype=torch.float32), nan=0.0, posinf=1.0, neginf=0.0)
        if out_f.ndim == 3:
            out_f = out_f.unsqueeze(1)
        if float(out_f.min().item()) < 0.0 or float(out_f.max().item()) > 1.0:
            out_f = torch.sigmoid(out_f)
        return torch.nan_to_num(out_f[:, :1], nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# 3. Temporal Geometric Gate Fusion (Depth + Matte -> Fast Guided Upsampling s=4)
# ---------------------------------------------------------------------------


class TemporalGeometricGate:
    """Cut-aware temporal geometric gate fusing Depth + Matte and upsampling with ``s=4``."""

    def __init__(
        self,
        *,
        temporal_alpha: float = 0.72,
        cut_mad_thresh: float = 0.08,
        subsample: int = 4,
        guided_radius: int = 8,
        guided_eps: float = 1e-3,
    ) -> None:
        self.temporal_alpha = max(0.0, min(1.0, float(temporal_alpha)))
        self.cut_mad_thresh = max(1e-4, float(cut_mad_thresh))
        self.subsample = max(1, int(subsample))
        self.guided_radius = max(2, int(guided_radius))
        self.guided_eps = max(1e-5, float(guided_eps))
        self._prev_thumb: torch.Tensor | None = None
        self._prev_fused_lr: torch.Tensor | None = None

    def reset(self) -> None:
        self._prev_thumb = None
        self._prev_fused_lr = None

    @torch.no_grad()
    def fuse_and_upsample(
        self,
        rgb_hr_bchw: torch.Tensor,
        *,
        depth_lr: torch.Tensor | None,
        matte_lr: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Fuse ``depth_lr`` & ``matte_lr`` via temporal geometric gate and upsample (``s=4``)."""
        _validate_not_bf16(rgb_hr_bchw, "rgb_hr_bchw")
        if depth_lr is None and matte_lr is None:
            return None, None

        x = rgb_hr_bchw.to(dtype=torch.float32).clamp(0.0, 1.0)
        b, _, h_hr, w_hr = x.shape
        target_lr_hw = (max(8, h_hr // self.subsample), max(8, w_hr // self.subsample))

        d_sub: torch.Tensor | None = None
        m_sub: torch.Tensor | None = None
        if depth_lr is not None:
            d_sub = F.interpolate(
                depth_lr.to(device=x.device, dtype=torch.float32),
                size=target_lr_hw,
                mode="bilinear",
                align_corners=False,
            ).clamp(0.0, 1.0)
        if matte_lr is not None:
            m_sub = F.interpolate(
                matte_lr.to(device=x.device, dtype=torch.float32),
                size=target_lr_hw,
                mode="bilinear",
                align_corners=False,
            ).clamp(0.0, 1.0)

        # Geometric fusion: combine depth foreground prior with fine BiRefNet/MODNet alpha matte
        if d_sub is not None and m_sub is not None:
            # Geometric mean preserves thin instruments/cymbals present in matte while
            # rejecting distant bright background clutter via depth gate.
            geom = torch.sqrt((d_sub.clamp_min(1e-4)) * (m_sub.clamp_min(1e-4)))
            fused_lr = (0.55 * m_sub + 0.30 * geom + 0.15 * d_sub).clamp(0.0, 1.0)
        elif m_sub is not None:
            fused_lr = m_sub
        else:
            assert d_sub is not None
            fused_lr = d_sub

        # Cut-aware temporal stabilization across batch frames (resets cleanly on camera cuts)
        thumbs = F.adaptive_avg_pool2d(x, (16, 16))
        stabilized_list: list[torch.Tensor] = []
        for i in range(b):
            cur_thumb = thumbs[i]
            cur_map = fused_lr[i : i + 1]
            is_cut = False
            if self._prev_thumb is not None:
                mad = float((cur_thumb - self._prev_thumb.to(cur_thumb.device)).abs().mean().item())
                is_cut = mad >= self.cut_mad_thresh
            if (
                self._prev_fused_lr is not None
                and not is_cut
                and self._prev_fused_lr.shape == cur_map.shape
            ):
                prev_m = self._prev_fused_lr.to(device=cur_map.device)
                cur_map = self.temporal_alpha * cur_map + (1.0 - self.temporal_alpha) * prev_m
            self._prev_thumb = cur_thumb.detach().cpu()
            self._prev_fused_lr = cur_map.detach().cpu()
            stabilized_list.append(cur_map)

        fused_stable_lr = torch.cat(stabilized_list, dim=0)
        subject_hr = fast_guided_upsample(
            x,
            fused_stable_lr,
            subsample=self.subsample,
            radius=self.guided_radius,
            eps=self.guided_eps,
        )
        depth_hr = (
            fast_guided_upsample(
                x,
                d_sub,
                subsample=self.subsample,
                radius=self.guided_radius,
                eps=self.guided_eps,
            )
            if d_sub is not None
            else subject_hr
        )
        return depth_hr, subject_hr


# ---------------------------------------------------------------------------
# 4. Facial Parsing Engine (YuNet MIT + BiSeNet MIT)
# ---------------------------------------------------------------------------


class FaceParsingEngine:
    """MIT-licensed ``YuNet`` + ``BiSeNet`` facial parsing engine producing soft face masks.

    Feeds partial CAT16 skin recovery (``D <= 0.55``) and attenuates ``SPAN 2x`` high-pass
    sharpening on faces to keep natural skin texture.
    """

    YUNET_LICENSE = "MIT"
    BISENET_LICENSE = "MIT"

    def __init__(
        self,
        *,
        yunet_path: str | Path | None = None,
        bisenet_path: str | Path | None = None,
        device: torch.device | str | None = None,
        face_detector_override: Any | None = None,
        parser_override: nn.Module | None = None,
    ) -> None:
        _reject_forbidden_checkpoint_name(yunet_path)
        _reject_forbidden_checkpoint_name(bisenet_path)

        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.yunet_path = (
            Path(yunet_path) if yunet_path else (DEFAULT_DEPTH3D_WEIGHTS_DIR / YUNET_MIT_FILENAME)
        )
        self.bisenet_path = (
            Path(bisenet_path) if bisenet_path else (DEFAULT_DEPTH3D_WEIGHTS_DIR / BISENET_MIT_FILENAME)
        )
        self._detector_override = face_detector_override
        self._parser_override = (
            parser_override.to(device=self.device, dtype=torch.float32).eval()
            if parser_override is not None
            else None
        )
        self._bisenet_onnx: Any | None = None
        self._cv2_yunet: Any | None = None
        self.available: bool = False
        self.backend: str = "analytic_oklch"
        self.fallback_reason: str = ""

        if self._detector_override is not None or self._parser_override is not None:
            self.available = True
            self.backend = "yunet_bisenet_mit"
            return

        if self.bisenet_path.is_file() and self.bisenet_path.suffix.lower() == ".onnx":
            self._bisenet_onnx = _create_onnx_session(
                self.bisenet_path, prefer_cuda=(self.device.type == "cuda")
            )

        if self.yunet_path.is_file():
            try:
                import cv2  # type: ignore[import-untyped]

                if hasattr(cv2, "FaceDetectorYN_create"):
                    backend_id, target_id = _configure_opencv_cpu_dnn_safely(cv2)
                    self._cv2_yunet = cv2.FaceDetectorYN_create(
                        str(self.yunet_path),
                        "",
                        (320, 320),
                        0.72,
                        0.3,
                        12,
                        backend_id,
                        target_id,
                    )
            except Exception:
                self._cv2_yunet = None

        if self._cv2_yunet is not None or self._bisenet_onnx is not None:
            self.available = True
            parts = []
            if self._cv2_yunet is not None:
                parts.append("yunet_mit")
            if self._bisenet_onnx is not None:
                parts.append("bisenet_mit")
            self.backend = "+".join(parts)
        else:
            self.fallback_reason = (
                "Checkpoints YuNet/BiSeNet MIT no encontrados localmente; "
                "usando compuerta facial analitica OkLCh."
            )

    @torch.no_grad()
    def _detect_face_boxes(self, rgb_chw: torch.Tensor) -> list[tuple[int, int, int, int]]:
        _, h, w = rgb_chw.shape
        if self._detector_override is not None:
            raw_boxes = self._detector_override(rgb_chw)
            return [
                (
                    max(0, int(x0)),
                    max(0, int(y0)),
                    min(w, int(x1)),
                    min(h, int(y1)),
                )
                for (x0, y0, x1, y1) in raw_boxes
                if x1 > x0 and y1 > y0
            ]
        if self._cv2_yunet is None:
            return []
        try:
            u8 = (
                rgb_chw.detach()
                .to(device="cpu", dtype=torch.float32)
                .clamp(0.0, 1.0)
                .mul(255.0)
                .round()
                .to(dtype=torch.uint8)
                .permute(1, 2, 0)
                .numpy()
            )
            bgr = u8[:, :, ::-1].copy()
            self._cv2_yunet.setInputSize((w, h))
            _, faces = self._cv2_yunet.detect(bgr)
            if faces is None:
                return []
            boxes: list[tuple[int, int, int, int]] = []
            for row in faces:
                fx, fy, fw, fh = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                x0 = max(0, fx)
                y0 = max(0, fy)
                x1 = min(w, fx + max(1, fw))
                y1 = min(h, fy + max(1, fh))
                if x1 > x0 and y1 > y0:
                    boxes.append((x0, y0, x1, y1))
            return boxes
        except Exception:
            return []

    @torch.no_grad()
    def _parse_face_crop(self, crop_1chw: torch.Tensor) -> torch.Tensor:
        """Run BiSeNet MIT parser on a single face crop ``(1, 3, ch, cw)`` -> ``(1, 1, ch, cw)``."""
        _, _, ch, cw = crop_1chw.shape
        if self._parser_override is not None:
            amp_ctx = (
                torch.amp.autocast(device_type="cuda", dtype=torch.float16)
                if self.device.type == "cuda"
                else contextlib.nullcontext()
            )
            with torch.no_grad(), amp_ctx:
                out = self._parser_override(crop_1chw.to(device=self.device, dtype=torch.float32))
            if isinstance(out, (tuple, list)):
                out = out[0]
            out = torch.nan_to_num(
                out.to(device=crop_1chw.device, dtype=torch.float32), nan=0.0, posinf=1.0, neginf=0.0
            )
            if out.ndim == 3:
                out = out.unsqueeze(1)
            if out.shape[1] > 1:
                # Standard CelebAMask-HQ BiSeNet classes: 1=skin, 2..13=facial features
                probs = torch.softmax(out, dim=1)
                face_prob = probs[:, 1 : min(14, out.shape[1])].sum(dim=1, keepdim=True)
            else:
                face_prob = torch.sigmoid(out) if (out.min() < 0.0 or out.max() > 1.0) else out
            return torch.nan_to_num(
                F.interpolate(face_prob, size=(ch, cw), mode="bilinear", align_corners=False),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ).clamp(0.0, 1.0)

        if self._bisenet_onnx is not None:
            raw = _run_onnx_spatial_model(self._bisenet_onnx, crop_1chw, input_hw=(512, 512))
            if raw.shape[1] > 1:
                probs = torch.softmax(raw, dim=1)
                face_prob = probs[:, 1 : min(14, raw.shape[1])].sum(dim=1, keepdim=True)
            else:
                face_prob = torch.sigmoid(raw) if (raw.min() < 0.0 or raw.max() > 1.0) else raw
            return F.interpolate(face_prob, size=(ch, cw), mode="bilinear", align_corners=False).clamp(0.0, 1.0)

        # Smooth elliptical soft-feather mask inside YuNet face bounding box when BiSeNet is absent
        yy = torch.linspace(-1.0, 1.0, ch, device=crop_1chw.device, dtype=torch.float32)
        xx = torch.linspace(-1.0, 1.0, cw, device=crop_1chw.device, dtype=torch.float32)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        r = torch.sqrt(gx * gx + gy * gy + 1e-6)
        soft = (1.0 - _smoothstep(0.65, 1.0, r)).view(1, 1, ch, cw)
        return soft

    @torch.no_grad()
    def infer_face_mask(self, rgb_bchw: torch.Tensor) -> torch.Tensor | None:
        """Return smooth facial mask ``(B, 1, H, W)`` in ``[0, 1]`` or ``None`` if unavailable."""
        _validate_not_bf16(rgb_bchw, "rgb_bchw")
        if not self.available:
            return None

        x = rgb_bchw.unsqueeze(0) if rgb_bchw.ndim == 3 else rgb_bchw
        x = x.to(dtype=torch.float32).clamp(0.0, 1.0)
        b, _, h, w = x.shape
        out_mask = torch.zeros((b, 1, h, w), dtype=torch.float32, device=x.device)

        for i in range(b):
            boxes = self._detect_face_boxes(x[i])
            if boxes:
                for x0, y0, x1, y1 in boxes:
                    # Slight context expansion for natural chin/forehead parsing
                    pad_x = max(2, int((x1 - x0) * 0.12))
                    pad_y = max(2, int((y1 - y0) * 0.12))
                    cx0 = max(0, x0 - pad_x)
                    cy0 = max(0, y0 - pad_y)
                    cx1 = min(w, x1 + pad_x)
                    cy1 = min(h, y1 + pad_y)
                    crop = x[i : i + 1, :, cy0:cy1, cx0:cx1]
                    parsed = self._parse_face_crop(crop)
                    out_mask[i : i + 1, :, cy0:cy1, cx0:cx1] = torch.maximum(
                        out_mask[i : i + 1, :, cy0:cy1, cx0:cx1], parsed
                    )
            elif self._parser_override is not None or self._bisenet_onnx is not None:
                # Full-frame BiSeNet fallback if no face detector boxes were provided
                out_mask[i : i + 1] = self._parse_face_crop(x[i : i + 1])

        return out_mask.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# 5. Stabilized Concert Auto-Color Bank (CubeLUT3D + Hampel/FIR R=8)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=16)
@torch.no_grad()
def _build_concert_base_lut(profile_name: str, size: int = 17, device_str: str = "cpu") -> CubeLUT3D:
    """Deterministically synthesize calibrated concert base LUTs over ``CubeLUT3D``."""
    if profile_name == "concert_neutral_2383":
        return CubeLUT3D.create_builtin_film_2383(size=size, device=device_str)

    n = int(size)
    dev = torch.device(device_str)
    grid = torch.linspace(0.0, 1.0, n, dtype=torch.float32, device=dev)
    rr, gg, bb = torch.meshgrid(grid, grid, grid, indexing="ij")
    rgb = torch.stack((rr, gg, bb), dim=-1)
    is_neutral = (rr == gg) & (gg == bb)

    lab = rgb_to_oklab(rgb)
    L, a, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = torch.sqrt(a * a + b_ch * b_ch + 1e-12)
    mid_w = _smoothstep(0.14, 0.35, L) * (1.0 - _smoothstep(0.78, 0.96, L))

    if profile_name == "concert_magenta_tame":
        # Gently tame excessive magenta/purple concert wash while preserving stage mood
        a_out = a - 0.016 * mid_w * _smoothstep(0.04, 0.14, a)
        b_out = b_ch + 0.012 * mid_w * _smoothstep(0.04, 0.14, -b_ch)
        L_out = (L + 0.015 * torch.sin(math.pi * L) * (L - 0.35)).clamp(0.0, 1.0)
    elif profile_name == "concert_cool_arena":
        # Rich deep blues with warm tungsten midtone highlight separation
        a_out = a + 0.006 * mid_w * _smoothstep(0.45, 0.78, L)
        b_out = b_ch - 0.012 * _smoothstep(0.10, 0.35, L) * (1.0 - _smoothstep(0.45, 0.72, L))
        L_out = L
    else:  # concert_warm_tungsten
        # Warm filmic balance for overly cool/cyan stage rigs
        a_out = a + 0.008 * mid_w * (chroma / (chroma + 0.06))
        b_out = b_ch + 0.014 * mid_w * (chroma / (chroma + 0.06))
        L_out = L

    a_out = torch.where(is_neutral, torch.zeros_like(a), a_out)
    b_out = torch.where(is_neutral, torch.zeros_like(b_ch), b_out)
    out_rgb = oklab_to_rgb(torch.stack((L_out, a_out, b_out), dim=-1)).clamp(0.0, 1.0)
    neutral_val = rgb[..., 0:1].expand_as(out_rgb)
    out_rgb = torch.where(is_neutral.unsqueeze(-1), neutral_val, out_rgb)
    return CubeLUT3D(out_rgb, title=profile_name)


class StabilizedConcertAutoColor:
    """Deterministic concert LUT bank modulated by cut-aware Hampel + FIR (R=8) stats."""

    LUT_BANK: tuple[str, ...] = (
        "concert_neutral_2383",
        "concert_magenta_tame",
        "concert_cool_arena",
        "concert_warm_tungsten",
    )

    def __init__(self, *, strength: float = 0.25, lut_size: int = 17) -> None:
        self.strength = max(0.0, min(0.50, float(strength)))
        self.lut_size = max(9, int(lut_size))

    @torch.no_grad()
    def extract_frame_stats(self, rgb_bchw: torch.Tensor) -> torch.Tensor:
        """Extract compact 4-D per-frame Oklab statistics ``(B, 4)``: ``[L_mean, a_mean, b_mean, C_mean]``."""
        x = rgb_bchw.to(dtype=torch.float32).clamp(0.0, 1.0)
        small = F.adaptive_avg_pool2d(x, (32, 32))
        lab = rgb_to_oklab(small.permute(0, 2, 3, 1))
        L = lab[..., 0].mean(dim=(1, 2))
        a = lab[..., 1].mean(dim=(1, 2))
        b = lab[..., 2].mean(dim=(1, 2))
        c = torch.sqrt(lab[..., 1].square() + lab[..., 2].square() + 1e-12).mean(dim=(1, 2))
        return torch.stack((L, a, b, c), dim=1)

    def select_lut_profile(self, stats_1x4: torch.Tensor) -> str:
        """Select a deterministic concert LUT profile from stabilized Oklab frame stats."""
        s = stats_1x4.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        a_mean = float(s[1].item())
        b_mean = float(s[2].item())
        if a_mean > 0.035 and b_mean < -0.015:
            return "concert_magenta_tame"
        if b_mean < -0.035:
            return "concert_warm_tungsten"
        if b_mean > 0.035:
            return "concert_cool_arena"
        return "concert_neutral_2383"

    @torch.no_grad()
    def apply(
        self,
        rgb_bchw: torch.Tensor,
        *,
        stabilized_stats: torch.Tensor | None = None,
        strength_override: float | None = None,
    ) -> tuple[torch.Tensor, str]:
        """Apply stabilized concert base LUT over ``CubeLUT3D`` (zero flicker on strobes)."""
        _validate_not_bf16(rgb_bchw, "rgb_bchw")
        mix = self.strength if strength_override is None else max(0.0, min(0.50, float(strength_override)))
        if mix <= 0.0:
            return rgb_bchw.to(dtype=torch.float32), "off"

        squeeze_b = rgb_bchw.ndim == 3
        x = rgb_bchw.unsqueeze(0) if squeeze_b else rgb_bchw
        x = x.to(dtype=torch.float32).clamp(0.0, 1.0)
        stats = stabilized_stats if stabilized_stats is not None else self.extract_frame_stats(x)

        outs: list[torch.Tensor] = []
        last_name = "concert_neutral_2383"
        dev_str = str(x.device)
        for i in range(x.shape[0]):
            s_i = stats[min(i, stats.shape[0] - 1)]
            prof = self.select_lut_profile(s_i)
            last_name = prof
            lut = _build_concert_base_lut(prof, size=self.lut_size, device_str=dev_str)
            graded = lut.apply(x[i : i + 1], channels_first=True)
            outs.append((x[i : i + 1] + mix * (graded - x[i : i + 1])).clamp(0.0, 1.0))

        out = torch.cat(outs, dim=0)
        return (out.squeeze(0) if squeeze_b else out), last_name


# ---------------------------------------------------------------------------
# 6. Local ONNX A/B Viewer Proxy Engine (Depth-Anything-V2-Small + MODNet)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalProxyMaps:
    """Cached local ONNX depth/matte maps for sub-150 ms interactive slider previews."""

    depth_lr: torch.Tensor | None
    matte_lr: torch.Tensor | None
    depth_backend: str
    fallback_reason: str = ""


class LocalOnnxProxyEngine:
    """Local A/B preview proxy running ``Depth-Anything-V2-Small`` ONNX FP16 + ``MODNet`` ONNX.

    - Strictly commercial clean (Apache-2.0 for both models).
    - Caches low-res maps per ``(song_id, frame_idx, width, height)`` in RAM so interactive
      slider changes skip ONNX inference and stay ``< 150 ms``.
    - Degrades cleanly to ``depth_backend="analytic_v1"`` if local ONNX weights are absent.
    """

    DEPTH_V2_LICENSE = "Apache-2.0"
    MODNET_LICENSE = "Apache-2.0"

    def __init__(
        self,
        *,
        proxies_dir: str | Path | None = None,
        max_cache_entries: int = 64,
        depth_onnx_override: Any | None = None,
        modnet_onnx_override: Any | None = None,
    ) -> None:
        self.proxies_dir = Path(proxies_dir) if proxies_dir else DEFAULT_LOCAL_ONNX_PROXY_DIR
        self.max_cache_entries = max(8, int(max_cache_entries))
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, int, int, int], LocalProxyMaps] = OrderedDict()

        self._depth_sess = depth_onnx_override
        self._modnet_sess = modnet_onnx_override
        self._initialized = depth_onnx_override is not None or modnet_onnx_override is not None
        self.depth_backend: str = self._compute_backend_label()
        self.fallback_reason: str = ""

    def _compute_backend_label(self) -> str:
        has_d = self._depth_sess is not None
        has_m = self._modnet_sess is not None
        if has_d and has_m:
            return "onnx_depth_v2_small+modnet"
        if has_d:
            return "onnx_depth_v2_small"
        if has_m:
            return "onnx_modnet"
        return "analytic_v1"

    def _ensure_loaded(self) -> None:
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            depth_path = self.proxies_dir / LOCAL_DEPTH_V2_SMALL_ONNX
            modnet_path = self.proxies_dir / LOCAL_MODNET_ONNX
            reasons: list[str] = []

            if depth_path.is_file():
                self._depth_sess = _create_onnx_session(depth_path, prefer_cuda=True)
                if self._depth_sess is None:
                    reasons.append("onnxruntime no instalado para Depth-Anything-V2-Small ONNX")
            else:
                reasons.append(f"Peso local ONNX ausente ({depth_path.name})")

            if modnet_path.is_file():
                self._modnet_sess = _create_onnx_session(modnet_path, prefer_cuda=True)
                if self._modnet_sess is None:
                    reasons.append("onnxruntime no instalado para MODNet ONNX")
            else:
                reasons.append(f"Peso local ONNX ausente ({modnet_path.name})")

            self.depth_backend = self._compute_backend_label()
            self.fallback_reason = "; ".join(reasons) if self.depth_backend == "analytic_v1" else ""
            self._initialized = True

    @torch.no_grad()
    def get_or_compute(
        self,
        song_id: str,
        frame_idx: int,
        frame_chw: torch.Tensor,
        *,
        subsample: int = 4,
    ) -> Scene3DMaps:
        """Return RAM-cached local proxy 3D maps upsampled via ``fast_guided_upsample(s=4)``."""
        _validate_not_bf16(frame_chw, "frame_chw")
        self._ensure_loaded()

        bchw = frame_chw.unsqueeze(0) if frame_chw.ndim == 3 else frame_chw
        _, _, h, w = bchw.shape
        key = (str(song_id), int(frame_idx), int(w), int(h))

        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)

        if cached is None:
            depth_lr: torch.Tensor | None = None
            matte_lr: torch.Tensor | None = None
            target_lr = (max(8, h // max(1, subsample)), max(8, w // max(1, subsample)))

            if self._depth_sess is not None:
                if callable(self._depth_sess):
                    d_raw = self._depth_sess(bchw)
                else:
                    d_raw = _run_onnx_spatial_model(self._depth_sess, bchw, input_hw=(518, 518))
                depth_lr = F.interpolate(
                    _normalize_per_frame_01(d_raw.to(device="cpu", dtype=torch.float32)),
                    size=target_lr,
                    mode="bilinear",
                    align_corners=False,
                ).clamp(0.0, 1.0)

            if self._modnet_sess is not None:
                if callable(self._modnet_sess):
                    m_raw = self._modnet_sess(bchw)
                else:
                    m_raw = _run_onnx_spatial_model(
                        self._modnet_sess, bchw, input_hw=(512, 512), normalize_imagenet=False
                    )
                if float(m_raw.min().item()) < 0.0 or float(m_raw.max().item()) > 1.0:
                    m_raw = torch.sigmoid(m_raw)
                matte_lr = F.interpolate(
                    m_raw.to(device="cpu", dtype=torch.float32),
                    size=target_lr,
                    mode="bilinear",
                    align_corners=False,
                ).clamp(0.0, 1.0)

            cached = LocalProxyMaps(
                depth_lr=depth_lr,
                matte_lr=matte_lr,
                depth_backend=self.depth_backend,
                fallback_reason=self.fallback_reason,
            )
            with self._lock:
                self._cache[key] = cached
                self._cache.move_to_end(key)
                while len(self._cache) > self.max_cache_entries:
                    self._cache.popitem(last=False)

        if cached.depth_lr is None and cached.matte_lr is None:
            return Scene3DMaps(
                depth_hr=None,
                subject_matte_hr=None,
                face_mask_hr=None,
                depth_backend="analytic_v1",
                neural_3d_active=False,
                fallback_reasons=[cached.fallback_reason] if cached.fallback_reason else [],
            )

        gate = TemporalGeometricGate(temporal_alpha=1.0, subsample=subsample)
        depth_hr, subject_hr = gate.fuse_and_upsample(
            bchw,
            depth_lr=cached.depth_lr,
            matte_lr=cached.matte_lr,
        )
        return Scene3DMaps(
            depth_hr=depth_hr,
            subject_matte_hr=subject_hr,
            face_mask_hr=None,
            depth_backend=cached.depth_backend,
            neural_3d_active=True,
            fallback_reasons=[],
        )

    def clear_cache(self, song_id: str | None = None) -> int:
        with self._lock:
            if song_id is None:
                n = len(self._cache)
                self._cache.clear()
                return n
            removed = 0
            for k in [k for k in self._cache if k[0] == song_id]:
                self._cache.pop(k, None)
                removed += 1
            return removed

    def cache_size(self) -> int:
        with self._lock:
            return len(self._cache)


# ---------------------------------------------------------------------------
# 7. Unified SmartCinema3DEngine (Blackwell Stage 2 Level 2/3 Orchestrator)
# ---------------------------------------------------------------------------


class SmartCinema3DEngine:
    """Unified ADR-09 Level 2/3 neural 3D engine (``batch_size <= 8``, ``< 2.0 GiB`` extra VRAM)."""

    def __init__(
        self,
        *,
        weights_dir: str | Path | None = None,
        device: torch.device | str | None = None,
        subsample: int = 4,
        depth_engine: VideoDepthAnythingSmallEngine | None = None,
        matte_engine: BiRefNetLiteMattingEngine | None = None,
        face_engine: FaceParsingEngine | None = None,
        auto_color: StabilizedConcertAutoColor | None = None,
    ) -> None:
        base_dir = Path(weights_dir) if weights_dir else DEFAULT_DEPTH3D_WEIGHTS_DIR
        self.weights_dir = base_dir
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.subsample = max(1, int(subsample))
        self.depth_engine = depth_engine or VideoDepthAnythingSmallEngine(
            base_dir / VIDEO_DEPTH_SMALL_FILENAME, device=self.device
        )
        self.matte_engine = matte_engine or BiRefNetLiteMattingEngine(
            base_dir / BIREFNET_LITE_MATTING_FILENAME, device=self.device
        )
        self.face_engine = face_engine or FaceParsingEngine(
            yunet_path=base_dir / YUNET_MIT_FILENAME,
            bisenet_path=base_dir / BISENET_MIT_FILENAME,
            device=self.device,
        )
        self.gate = TemporalGeometricGate(subsample=self.subsample)
        self.auto_color = auto_color or StabilizedConcertAutoColor()
        self.runtime_fallback_reasons: list[str] = []

    def _record_submodule_fallback(self, label: str, exc: Exception, engine_obj: Any | None = None) -> None:
        tb = traceback.format_exc()
        msg = f"{label}: {type(exc).__name__}: {exc}\n{tb}".strip()
        if engine_obj is not None:
            engine_obj.available = False
            engine_obj.fallback_reason = msg
        self.runtime_fallback_reasons.append(msg)
        logger.warning("[ADR-09-3D FALLBACK] %s fallo en tiempo de ejecucion; degradando a Nivel 1 Analitico: %s", label, exc)
        print(
            f"[ADR-09-3D FALLBACK] {label} fallo en ejecucion; degradando a Nivel 1 Analitico: {type(exc).__name__}: {exc}\n{tb}",
            flush=True,
        )
        if torch.cuda.is_available():
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()

    @property
    def available(self) -> bool:
        return bool(
            self.depth_engine.available
            or self.matte_engine.available
            or self.face_engine.available
        )

    @property
    def depth_backend(self) -> str:
        parts: list[str] = []
        if self.depth_engine.available:
            parts.append(self.depth_engine.backend)
        if self.matte_engine.available:
            parts.append(self.matte_engine.backend)
        if self.face_engine.available:
            parts.append(self.face_engine.backend)
        return "+".join(parts) if parts else "analytic_v1"

    @property
    def fallback_reasons(self) -> list[str]:
        reasons: list[str] = list(self.runtime_fallback_reasons)
        for eng in (self.depth_engine, self.matte_engine, self.face_engine):
            if not eng.available and eng.fallback_reason and eng.fallback_reason not in reasons:
                reasons.append(eng.fallback_reason)
        return reasons

    def reset_temporal_state(self) -> None:
        self.gate.reset()

    @torch.no_grad()
    def infer_scene_maps(self, rgb_bchw: torch.Tensor) -> Scene3DMaps:
        """Compute edge-aligned HR 3D depth, subject matte, and face masks for ``(B<=8, 3, H, W)``."""
        _validate_not_bf16(rgb_bchw, "rgb_bchw")
        x = rgb_bchw.unsqueeze(0) if rgb_bchw.ndim == 3 else rgb_bchw
        if x.shape[0] > MAX_3D_STREAM_BATCH_SIZE:
            raise ValueError(
                f"SmartCinema3DEngine batch_size={x.shape[0]} excede limite streaming ({MAX_3D_STREAM_BATCH_SIZE})."
            )

        if not self.available:
            return Scene3DMaps(
                depth_hr=None,
                subject_matte_hr=None,
                face_mask_hr=None,
                depth_backend="analytic_v1",
                neural_3d_active=False,
                fallback_reasons=self.fallback_reasons,
            )

        depth_lr: torch.Tensor | None = None
        if self.depth_engine.available:
            try:
                depth_lr = self.depth_engine.infer_depth(x)
            except Exception as exc:
                self._record_submodule_fallback("Video-Depth-Anything-Small", exc, self.depth_engine)
                depth_lr = None

        matte_lr: torch.Tensor | None = None
        if self.matte_engine.available:
            try:
                matte_lr = self.matte_engine.infer_matte(x)
            except Exception as exc:
                self._record_submodule_fallback("BiRefNet_lite-matting", exc, self.matte_engine)
                matte_lr = None

        depth_hr: torch.Tensor | None = None
        subject_hr: torch.Tensor | None = None
        if depth_lr is not None or matte_lr is not None:
            try:
                depth_hr, subject_hr = self.gate.fuse_and_upsample(
                    x, depth_lr=depth_lr, matte_lr=matte_lr
                )
            except Exception as exc:
                self._record_submodule_fallback("TemporalGeometricGate", exc)
                depth_hr, subject_hr = None, None

        face_hr: torch.Tensor | None = None
        if self.face_engine.available:
            try:
                face_hr = self.face_engine.infer_face_mask(x)
            except Exception as exc:
                self._record_submodule_fallback("FaceParsingEngine", exc, self.face_engine)
                face_hr = None

        neural_active = any(m is not None for m in (depth_hr, subject_hr, face_hr))
        return Scene3DMaps(
            depth_hr=depth_hr,
            subject_matte_hr=subject_hr,
            face_mask_hr=face_hr,
            depth_backend=self.depth_backend if neural_active else "analytic_v1",
            neural_3d_active=neural_active,
            fallback_reasons=self.fallback_reasons,
        )


__all__ = [
    "BIREFNET_LITE_MATTING_FILENAME",
    "BISENET_MIT_FILENAME",
    "BiRefNetLiteMattingEngine",
    "DEFAULT_DEPTH3D_WEIGHTS_DIR",
    "DEFAULT_LOCAL_ONNX_PROXY_DIR",
    "FaceParsingEngine",
    "LOCAL_DEPTH_V2_SMALL_ONNX",
    "LOCAL_MODNET_ONNX",
    "LocalOnnxProxyEngine",
    "LocalProxyMaps",
    "MAX_3D_EXTRA_VRAM_GIB",
    "MAX_3D_STREAM_BATCH_SIZE",
    "Scene3DMaps",
    "SmartCinema3DEngine",
    "StabilizedConcertAutoColor",
    "TemporalGeometricGate",
    "VIDEO_DEPTH_SMALL_FILENAME",
    "VideoDepthAnythingSmallEngine",
    "YUNET_MIT_FILENAME",
    "fast_guided_upsample",
]
