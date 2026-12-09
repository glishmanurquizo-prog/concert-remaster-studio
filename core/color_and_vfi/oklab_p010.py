"""10-bit Oklab FP32 Color Engine, Cut-Aware Bilateral Temporal FIR, and P010LE Packer.

Implements ADR-02 invariants:
- Pure PyTorch with ``@torch.no_grad()`` (never ``@torch.inference_mode()``).
- Rejects ``torch.bfloat16`` inputs (requires ``FP16`` or ``FP32``).
- Exact sRGB/BT.709 linearization and Björn Ottosson Oklab FP32 conversion
  (0.00 deg hue shift on pure blue).
- ROI-scoped statistics excluding overscan borders.
- Cut-aware Bilateral Temporal FIR (default radius R=8) with compact support
  ``[t-R, t+R]`` guaranteeing ``0.00e+00`` seam error across 8-frame chunk overlaps.
- BT.709 TV-range (1-1-1 tv) 4:2:0 chroma subsampling in FP32, zero-mean
  Bayer 8x8 ordered dithering (+-0.5 LSB), and MSB-aligned ``P010LE`` packing
  (``val_10bit << 6``).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

# Bound pixel-sized FP32 scratch tensors independently of segment length.
_COLOR_BATCH_FRAMES = 8

# BT.709 (Rec. 709) luma coefficients (ITU-R BT.709-6)
_KR_709: float = 0.2126
_KG_709: float = 0.7152
_KB_709: float = 0.0722
_CB_DENOM_709: float = 2.0 * (1.0 - _KB_709)  # 1.8556
_CR_DENOM_709: float = 2.0 * (1.0 - _KR_709)  # 1.5748

# 10-bit limited (TV) range bounds per ITU-R BT.709-6 / H.265 VUI 1-1-1 tv
_Y10_MIN: int = 64
_Y10_MAX: int = 940
_Y10_RANGE: float = 876.0
_C10_MIN: int = 64
_C10_MAX: int = 960
_C10_CENTER: float = 512.0
_C10_RANGE: float = 896.0

# Standard 8x8 Bayer ordered dithering matrix (entries 0..63)
_BAYER_8X8_TABLE: tuple[tuple[int, ...], ...] = (
    (0, 32, 8, 40, 2, 34, 10, 42),
    (48, 16, 56, 24, 50, 18, 58, 26),
    (12, 44, 4, 36, 14, 46, 6, 38),
    (60, 28, 52, 20, 62, 30, 54, 22),
    (3, 35, 11, 43, 1, 33, 9, 41),
    (51, 19, 59, 27, 49, 17, 57, 25),
    (15, 47, 7, 39, 13, 45, 5, 37),
    (63, 31, 55, 23, 61, 29, 53, 21),
)


@dataclass(frozen=True)
class RoiCrop:
    """Overscan margins (in pixels) excluded when computing per-frame color statistics."""

    top: int = 0
    bottom: int = 0
    left: int = 0
    right: int = 0

    def validate(self, height: int, width: int) -> tuple[int, int, int, int]:
        """Return ``(y0, y1, x0, x1)`` slice indices after validating bounds."""
        if min(self.top, self.bottom, self.left, self.right) < 0:
            raise ValueError("RoiCrop margins must be non-negative.")
        y0 = self.top
        y1 = height - self.bottom
        x0 = self.left
        x1 = width - self.right
        if y1 <= y0 or x1 <= x0:
            raise ValueError(
                f"RoiCrop leaves empty ROI for canvas {height}x{width}: "
                f"y=[{y0}:{y1}], x=[{x0}:{x1}]."
            )
        return y0, y1, x0, x1


@dataclass(frozen=True)
class BilateralFirConfig:
    """Configuration for cut-aware Bilateral Temporal FIR color transfer."""

    radius: int = 8
    sigma_temporal: float = 4.0
    sigma_range: float = 0.04
    cut_threshold: float = 0.12
    min_gain: float = 0.5
    max_gain: float = 2.0
    std_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.radius < 0:
            raise ValueError("Bilateral FIR radius must be >= 0.")
        if self.sigma_temporal <= 0.0 or self.sigma_range <= 0.0:
            raise ValueError("Bilateral FIR sigmas must be strictly positive.")
        if self.cut_threshold <= 0.0:
            raise ValueError("cut_threshold must be strictly positive.")
        fp32 = torch.finfo(torch.float32)
        if not fp32.tiny <= self.std_eps <= fp32.max:
            raise ValueError("std_eps must be a positive normal FP32 value.")
        if not (0.0 < self.min_gain <= 1.0 <= self.max_gain):
            raise ValueError("Gain bounds must satisfy 0 < min_gain <= 1.0 <= max_gain.")


@dataclass(frozen=True)
class P010FrameBatch:
    """MSB-aligned semi-planar P010LE 4:2:0 10-bit batch."""

    y_plane: torch.Tensor
    uv_plane: torch.Tensor
    packed: torch.Tensor

    def to_le_bytes(self) -> bytes:
        """Serialize contiguous little-endian P010LE buffer for FFmpeg/NVENC stdin."""
        arr = self.packed.detach().contiguous().cpu().numpy()
        return np.asarray(arr, dtype="<u2").tobytes()


def _validate_rgb_tensor(tensor: torch.Tensor, name: str) -> None:
    """Enforce ADR-02 dtype (FP16/FP32 only, never BF16) and THWC shape."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}.")
    if tensor.dtype == torch.bfloat16:
        raise ValueError(
            f"{name} uses BF16 which is prohibited by ADR-02 (ULP too coarse for 10-bit TV). "
            "Provide FP16 or FP32."
        )
    if tensor.dtype not in (torch.float16, torch.float32):
        raise TypeError(f"{name} must be float16 or float32, got {tensor.dtype}.")
    if tensor.ndim != 4 or tensor.shape[-1] != 3:
        raise ValueError(f"{name} must have shape (T, H, W, 3), got {tuple(tensor.shape)}.")


def _signed_cbrt(x: torch.Tensor) -> torch.Tensor:
    """Compute signed cube root without NaN on zero or negative values."""
    return torch.sign(x) * torch.abs(x).pow(1.0 / 3.0)


@torch.no_grad()
def srgb_to_linear(rgb: torch.Tensor) -> torch.Tensor:
    """Convert gamma-encoded sRGB/BT.709 display RGB in ``[0, 1]`` to linear RGB FP32."""
    x = rgb.to(dtype=torch.float32).clamp(0.0, 1.0)
    low = x / 12.92
    high = ((x + 0.055) / 1.055).clamp_min(0.0).pow(2.4)
    return torch.where(x <= 0.04045, low, high)


@torch.no_grad()
def linear_to_srgb(rgb_lin: torch.Tensor) -> torch.Tensor:
    """Convert linear RGB FP32 to gamma-encoded sRGB/BT.709 display RGB in ``[0, 1]``."""
    x = rgb_lin.to(dtype=torch.float32).clamp(0.0, 1.0)
    low = x * 12.92
    high = 1.055 * x.clamp_min(0.0).pow(1.0 / 2.4) - 0.055
    return torch.where(x <= 0.0031308, low, high).clamp(0.0, 1.0)


@torch.no_grad()
def linear_rgb_to_oklab(rgb_lin: torch.Tensor) -> torch.Tensor:
    """Convert linear RGB ``(..., 3)`` to Björn Ottosson Oklab ``(L, a, b)`` in FP32."""
    r = rgb_lin[..., 0]
    g = rgb_lin[..., 1]
    b = rgb_lin[..., 2]

    l_cone = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_cone = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_cone = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_ = _signed_cbrt(l_cone)
    m_ = _signed_cbrt(m_cone)
    s_ = _signed_cbrt(s_cone)

    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ch = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return torch.stack((L, a, b_ch), dim=-1)


@torch.no_grad()
def oklab_to_linear_rgb(oklab: torch.Tensor) -> torch.Tensor:
    """Convert Oklab ``(..., 3)`` FP32 back to linear RGB ``(..., 3)``."""
    L = oklab[..., 0]
    a = oklab[..., 1]
    b_ch = oklab[..., 2]

    l_ = L + 0.3963377774 * a + 0.2158037573 * b_ch
    m_ = L - 0.1055613458 * a - 0.0638541728 * b_ch
    s_ = L - 0.0894841775 * a - 1.2914855480 * b_ch

    l_cone = l_ * l_ * l_
    m_cone = m_ * m_ * m_
    s_cone = s_ * s_ * s_

    r = +4.0767416621 * l_cone - 3.3077115913 * m_cone + 0.2309699292 * s_cone
    g = -1.2684380046 * l_cone + 2.6097574011 * m_cone - 0.3413193965 * s_cone
    b = -0.0041960863 * l_cone - 0.7034186147 * m_cone + 1.7076147010 * s_cone
    return torch.stack((r, g, b), dim=-1)


@torch.no_grad()
def rgb_to_oklab(rgb: torch.Tensor) -> torch.Tensor:
    """Convert display-referred RGB ``(..., 3)`` in ``[0, 1]`` to Oklab FP32."""
    return linear_rgb_to_oklab(srgb_to_linear(rgb))


@torch.no_grad()
def oklab_to_rgb(oklab: torch.Tensor) -> torch.Tensor:
    """Convert Oklab FP32 ``(..., 3)`` back to display-referred RGB in ``[0, 1]``."""
    return linear_to_srgb(oklab_to_linear_rgb(oklab))


@torch.no_grad()
def _compute_roi_oklab_stats(
    oklab: torch.Tensor,
    roi: RoiCrop | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-frame ``(mu_lab [T, 3], std_L [T], std_C [T])`` over active ROI.

    Uses isotropic radial chroma standard deviation ``std_C = sqrt(var_a + var_b)``
    so chroma gain scaling never shears hue angles (0.00 deg blue hue drift).
    """
    _, height, width, _ = oklab.shape
    if roi is not None:
        y0, y1, x0, x1 = roi.validate(height, width)
        region = oklab[:, y0:y1, x0:x1, :]
    else:
        region = oklab

    mu = region.mean(dim=(1, 2))  # (T, 3)
    centered = region - mu[:, None, None, :]
    var_L = centered[..., 0].square().mean(dim=(1, 2))
    var_C = (centered[..., 1].square() + centered[..., 2].square()).mean(dim=(1, 2))
    std_L = torch.sqrt(var_L.clamp_min(0.0))
    std_C = torch.sqrt(var_C.clamp_min(0.0))
    return mu, std_L, std_C


def _sequence_oklab_stats(
    rgb: torch.Tensor, roi: RoiCrop | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    stats = rgb.new_empty((rgb.shape[0], 5), dtype=torch.float32)
    for start in range(0, rgb.shape[0], _COLOR_BATCH_FRAMES):
        batch = slice(start, start + _COLOR_BATCH_FRAMES)
        mu, std_L, std_C = _compute_roi_oklab_stats(rgb_to_oklab(rgb[batch]), roi)
        stats[batch, :3] = mu
        stats[batch, 3] = std_L
        stats[batch, 4] = std_C
    return stats[:, :3], stats[:, 3], stats[:, 4]


@torch.no_grad()
def detect_reference_cuts(
    ref_mu: torch.Tensor,
    ref_std_L: torch.Tensor,
    cut_threshold: float,
) -> torch.Tensor:
    """Detect consecutive scene cuts on reference Oklab statistics.

    Returns a boolean tensor ``cuts`` of shape ``(T,)`` where ``cuts[t]`` is True
    when a hard transition occurs between frame ``t - 1`` and frame ``t`` (``cuts[0] == False``).
    """
    num_frames = ref_mu.shape[0]
    cuts = torch.zeros(num_frames, dtype=torch.bool, device=ref_mu.device)
    if num_frames <= 1:
        return cuts

    d_mu = ref_mu[1:] - ref_mu[:-1]
    d_std_L = ref_std_L[1:] - ref_std_L[:-1]
    dist = torch.sqrt(
        d_mu[:, 0].square()
        + 2.0 * d_mu[:, 1].square()
        + 2.0 * d_mu[:, 2].square()
        + d_std_L.square()
        + 1e-12
    )
    cuts[1:] = dist > cut_threshold
    return cuts


@torch.no_grad()
def _bilateral_temporal_fir(
    params: torch.Tensor,
    ref_mu: torch.Tensor,
    cuts: torch.Tensor,
    cfg: BilateralFirConfig,
) -> torch.Tensor:
    """Apply cut-aware Bilateral Temporal FIR of exact radius ``cfg.radius``.

    Every output ``out[t]`` depends strictly on indices inside
    ``[max(0, t - R), min(T - 1, t + R)]``, guaranteeing ``0.00e+00`` discrepancy
    between chunked execution with ``R`` exterior overlap frames and continuous execution.
    """
    num_frames = params.shape[0]
    radius = cfg.radius
    if radius == 0 or num_frames <= 1:
        return params.clone()

    device = params.device
    dtype = params.dtype
    inv_2sig_t2 = 0.5 / (cfg.sigma_temporal * cfg.sigma_temporal)
    inv_2sig_r2 = 0.5 / (cfg.sigma_range * cfg.sigma_range)

    # Accumulate numerator and denominator in FP32 with strictly deterministic tap order
    # so identical [t-R .. t+R] windows produce bit-identical results across chunks.
    acc_num = params.clone()
    acc_den = torch.ones((num_frames, 1), dtype=dtype, device=device)

    for sign in (-1, 1):
        # Track whether any cut has been crossed while stepping outward from t
        blocked = torch.zeros(num_frames, dtype=torch.bool, device=device)
        for step in range(1, radius + 1):
            offset = sign * step
            w_time = float(np.exp(-(step * step) * inv_2sig_t2))

            if offset > 0:
                valid_len = num_frames - step
                if valid_len <= 0:
                    break
                # Transition entering t + step is cuts[t + step]
                blocked[:valid_len] = blocked[:valid_len] | cuts[step:]
                valid_mask = ~blocked[:valid_len]

                d_ref = ref_mu[step:] - ref_mu[:valid_len]
                range_sq = (
                    d_ref[:, 0].square()
                    + 2.0 * d_ref[:, 1].square()
                    + 2.0 * d_ref[:, 2].square()
                )
                w = torch.exp(-range_sq * inv_2sig_r2) * w_time
                w = torch.where(valid_mask, w, torch.zeros_like(w))
                w_col = w.unsqueeze(-1)
                acc_num[:valid_len] = acc_num[:valid_len] + w_col * params[step:]
                acc_den[:valid_len] = acc_den[:valid_len] + w_col
            else:
                valid_len = num_frames - step
                if valid_len <= 0:
                    break
                # Transition stepping backward from t - step + 1 to t - step is cuts[t - step + 1]
                blocked[step:] = blocked[step:] | cuts[1 : valid_len + 1]
                valid_mask = ~blocked[step:]

                d_ref = ref_mu[:valid_len] - ref_mu[step:]
                range_sq = (
                    d_ref[:, 0].square()
                    + 2.0 * d_ref[:, 1].square()
                    + 2.0 * d_ref[:, 2].square()
                )
                w = torch.exp(-range_sq * inv_2sig_r2) * w_time
                w = torch.where(valid_mask, w, torch.zeros_like(w))
                w_col = w.unsqueeze(-1)
                acc_num[step:] = acc_num[step:] + w_col * params[:valid_len]
                acc_den[step:] = acc_den[step:] + w_col

    return acc_num / acc_den


@torch.no_grad()
def match_oklab_temporal_fir(
    src_rgb: torch.Tensor,
    ref_rgb: torch.Tensor,
    roi: RoiCrop | None = None,
    config: BilateralFirConfig | None = None,
    src_roi: RoiCrop | None = None,
    ref_roi: RoiCrop | None = None,
) -> torch.Tensor:
    """Match SeedVR2 RGB sequence ``src_rgb`` to reference ``ref_rgb`` in Oklab FP32.

    Args:
        src_rgb: Upscaled VAE output tensor ``(T, H_s, W_s, 3)`` in ``FP16`` or ``FP32``.
        ref_rgb: Color reference tensor ``(T, H_r, W_r, 3)`` in ``FP16`` or ``FP32``.
            Spatial dimensions may differ from ``src_rgb`` (e.g., native premaster ref).
        roi: Default overscan exclusion crop applied to both ``src_rgb`` and ``ref_rgb``
            unless overridden by ``src_roi`` / ``ref_roi``.
        config: Bilateral Temporal FIR parameters (default ``R=8`` cut-aware).
        src_roi: Optional explicit ROI crop for ``src_rgb``.
        ref_roi: Optional explicit ROI crop for ``ref_rgb``.

    Returns:
        Color-matched RGB tensor ``(T, H_s, W_s, 3)`` in ``FP32`` clamped to ``[0.0, 1.0]``.
    """
    src_mu, params = _match_parameters(src_rgb, ref_rgb, roi, config, src_roi, ref_roi)
    matched = torch.empty_like(src_rgb, dtype=torch.float32, memory_format=torch.contiguous_format)
    for start in range(0, src_rgb.shape[0], _COLOR_BATCH_FRAMES):
        batch = slice(start, start + _COLOR_BATCH_FRAMES)
        matched[batch] = _apply_color_match(src_rgb[batch], src_mu[batch], params[batch])
    return matched


def _match_parameters(
    src_rgb: torch.Tensor,
    ref_rgb: torch.Tensor,
    roi: RoiCrop | None,
    config: BilateralFirConfig | None,
    src_roi: RoiCrop | None = None,
    ref_roi: RoiCrop | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_rgb_tensor(src_rgb, "src_rgb")
    _validate_rgb_tensor(ref_rgb, "ref_rgb")
    if src_rgb.shape[0] != ref_rgb.shape[0]:
        raise ValueError(
            f"Temporal length mismatch: src_rgb has {src_rgb.shape[0]} frames, "
            f"ref_rgb has {ref_rgb.shape[0]} frames."
        )

    cfg = config or BilateralFirConfig()
    effective_src_roi = src_roi if src_roi is not None else roi
    effective_ref_roi = ref_roi if ref_roi is not None else roi

    src_mu, src_std_L, src_std_C = _sequence_oklab_stats(src_rgb, effective_src_roi)
    ref_mu, ref_std_L, ref_std_C = _sequence_oklab_stats(ref_rgb, effective_ref_roi)

    # Raw affine transfer parameters per frame:
    # delta_mu = mu_ref - mu_src (3 channels), log_gain_L, log_gain_C (2 channels)
    delta_mu = ref_mu - src_mu

    safe_gain_L = torch.where(
        (src_std_L > cfg.std_eps) & (ref_std_L > cfg.std_eps),
        ref_std_L / src_std_L.clamp_min(cfg.std_eps),
        torch.ones_like(src_std_L),
    ).clamp(cfg.min_gain, cfg.max_gain)

    safe_gain_C = (ref_std_C / src_std_C.clamp_min(cfg.std_eps)).clamp(
        cfg.min_gain, cfg.max_gain
    )
    # Fade the radial adjustment to unity around the noise floor before filtering.
    chroma_weight = (torch.minimum(src_std_C, ref_std_C) / cfg.std_eps - 1.0).clamp(0.0, 1.0)

    raw_params = torch.cat(
        (delta_mu, safe_gain_L.log().unsqueeze(-1), (chroma_weight * safe_gain_C.log()).unsqueeze(-1)),
        dim=-1,
    )  # (T, 5)

    cuts = detect_reference_cuts(ref_mu, ref_std_L, cfg.cut_threshold)
    smooth_params = _bilateral_temporal_fir(raw_params, ref_mu, cuts, cfg)
    return src_mu, torch.cat(
        (smooth_params[:, :3], smooth_params[:, 3:].exp().clamp(cfg.min_gain, cfg.max_gain)),
        dim=1,
    )


def _apply_color_match(
    src_rgb: torch.Tensor, src_mu: torch.Tensor, params: torch.Tensor
) -> torch.Tensor:
    src_lab = rgb_to_oklab(src_rgb)
    gain_L = params[:, 3, None, None]
    gain_C = params[:, 4, None, None]

    # Apply per-frame affine transfer in Oklab FP32:
    # L_out = (L - mu_L_src) * gain_L + (mu_L_src + smooth_delta_L)
    # a_out = (a - mu_a_src) * gain_C + (mu_a_src + smooth_delta_a)
    # b_out = (b - mu_b_src) * gain_C + (mu_b_src + smooth_delta_b)
    target_mu = src_mu + params[:, :3]
    L_out = (src_lab[..., 0] - src_mu[:, 0:1, None]) * gain_L + target_mu[
        :, 0:1, None
    ]
    a_out = (src_lab[..., 1] - src_mu[:, 1:2, None]) * gain_C + target_mu[
        :, 1:2, None
    ]
    b_out = (src_lab[..., 2] - src_mu[:, 2:3, None]) * gain_C + target_mu[
        :, 2:3, None
    ]

    out_lab = torch.stack((L_out.clamp(0.0, 1.0), a_out, b_out), dim=-1)
    return oklab_to_rgb(out_lab)


@torch.no_grad()
def _bayer_8x8_dither_grid(
    height: int,
    width: int,
    device: torch.device,
) -> torch.Tensor:
    """Return zero-mean Bayer 8x8 dither matrix tiled to ``(1, height, width)`` in ``[-0.5, +0.5]``."""
    base = torch.tensor(_BAYER_8X8_TABLE, dtype=torch.float32, device=device)
    base = (base + 0.5) / 64.0 - 0.5  # exact mean 0.0, strictly within +-0.5 LSB
    reps_y = (height + 7) // 8
    reps_x = (width + 7) // 8
    tiled = base.repeat(reps_y, reps_x)[:height, :width]
    return tiled.unsqueeze(0)


@torch.no_grad()
def rgb_fp32_to_p010le(
    rgb: torch.Tensor,
    *,
    apply_dither: bool = True,
) -> P010FrameBatch:
    """Convert BT.709 RGB FP16/FP32 ``(T, H, W, 3)`` to MSB-aligned ``P010LE`` (``val_10bit << 6``).

    - Uses exact ITU-R BT.709-6 matrix and 10-bit TV limited range (Y: 64..940, Cb/Cr: 64..960).
    - Performs 4:2:0 chroma subsampling in FP32 prior to dithering.
    - Applies zero-mean Bayer 8x8 ordered dithering (+-0.5 LSB) when ``apply_dither=True``.
    - Packs 10-bit codewords into the 10 MSBs of ``uint16`` (6 LSBs strictly zero).
    """
    _validate_rgb_tensor(rgb, "rgb")
    packed = _allocate_p010(rgb, rgb.shape[0])
    for start in range(0, rgb.shape[0], _COLOR_BATCH_FRAMES):
        batch = slice(start, start + _COLOR_BATCH_FRAMES)
        packed[batch] = _pack_p010_batch(rgb[batch], apply_dither=apply_dither)
    return _p010_planes(packed, rgb.shape[1])


def _allocate_p010(rgb: torch.Tensor, num_frames: int) -> torch.Tensor:
    _, height, width, _ = rgb.shape
    if height % 2 != 0 or width % 2 != 0:
        raise ValueError(
            f"P010LE 4:2:0 requires even dimensions, got height={height}, width={width}."
        )
    return rgb.new_empty((num_frames, height + height // 2, width), dtype=torch.uint16)


def _p010_planes(packed: torch.Tensor, height: int) -> P010FrameBatch:
    return P010FrameBatch(y_plane=packed[:, :height], uv_plane=packed[:, height:], packed=packed)


def _pack_p010_batch(rgb: torch.Tensor, *, apply_dither: bool) -> torch.Tensor:
    rgb_f32 = rgb.to(dtype=torch.float32).clamp(0.0, 1.0)
    num_frames, height, width, _ = rgb_f32.shape

    r = rgb_f32[..., 0]
    g = rgb_f32[..., 1]
    b = rgb_f32[..., 2]

    y = _KR_709 * r + _KG_709 * g + _KB_709 * b
    cb = (b - y) / _CB_DENOM_709
    cr = (r - y) / _CR_DENOM_709

    # 4:2:0 chroma subsampling in FP32 (2x2 box filter)
    cb_420 = F.avg_pool2d(cb.unsqueeze(1), kernel_size=2, stride=2).squeeze(1)
    cr_420 = F.avg_pool2d(cr.unsqueeze(1), kernel_size=2, stride=2).squeeze(1)

    y_10f = _Y10_MIN + _Y10_RANGE * y
    cb_10f = _C10_CENTER + _C10_RANGE * cb_420
    cr_10f = _C10_CENTER + _C10_RANGE * cr_420

    if apply_dither:
        dither_y = _bayer_8x8_dither_grid(height, width, rgb_f32.device)
        dither_c = _bayer_8x8_dither_grid(height // 2, width // 2, rgb_f32.device)
        y_10f = y_10f + dither_y
        cb_10f = cb_10f + dither_c
        cr_10f = cr_10f + dither_c

    y_10 = torch.round(y_10f).to(torch.int32).clamp(_Y10_MIN, _Y10_MAX)
    cb_10 = torch.round(cb_10f).to(torch.int32).clamp(_C10_MIN, _C10_MAX)
    cr_10 = torch.round(cr_10f).to(torch.int32).clamp(_C10_MIN, _C10_MAX)

    # MSB-align 10-bit values into 16-bit container (bits 15..6; bits 5..0 == 0)
    y_p010 = (y_10 << 6).to(torch.uint16)
    cb_p010 = (cb_10 << 6).to(torch.uint16)
    cr_p010 = (cr_10 << 6).to(torch.uint16)

    uv_p010 = torch.stack((cb_p010, cr_p010), dim=-1).reshape(num_frames, height // 2, width)
    return torch.cat((y_p010, uv_p010), dim=1)


@torch.no_grad()
def oklab_color_match_to_p010le(
    src_rgb: torch.Tensor,
    ref_rgb: torch.Tensor,
    *,
    trim_left: int = 0,
    trim_right: int = 0,
    roi: RoiCrop | None = None,
    config: BilateralFirConfig | None = None,
    apply_dither: bool = True,
) -> P010FrameBatch:
    """End-to-end Stage 2 color pipeline: Oklab FP32 + Bilateral FIR -> trim overlap -> P010LE.

    Computes the Bilateral Temporal FIR across the full padded chunk (including exterior
    overlap frames), trims ``[trim_left : T - trim_right]`` to retain only useful frames,
    and packs directly into MSB-aligned ``P010LE``.
    """
    _validate_rgb_tensor(src_rgb, "src_rgb")
    end_idx = _overlap_end(src_rgb.shape[0], trim_left, trim_right)
    packed = _allocate_p010(src_rgb, end_idx - trim_left)
    for start, batch in enumerate(iter_oklab_p010le(
        src_rgb, ref_rgb, trim_left=trim_left, trim_right=trim_right,
        roi=roi, config=config, apply_dither=apply_dither,
    )):
        offset = start * _COLOR_BATCH_FRAMES
        packed[offset : offset + batch.packed.shape[0]] = batch.packed
    return _p010_planes(packed, src_rgb.shape[1])


def _overlap_end(total_frames: int, trim_left: int, trim_right: int) -> int:
    end_idx = total_frames - trim_right if trim_right > 0 else total_frames
    if trim_left < 0 or trim_right < 0 or trim_left >= end_idx:
        raise ValueError(
            f"Invalid overlap trim [{trim_left}:{end_idx}] for total_frames={total_frames}."
        )
    return end_idx


@torch.no_grad()
def iter_oklab_matched_rgb(
    src_rgb: torch.Tensor,
    ref_rgb: torch.Tensor,
    *,
    trim_left: int = 0,
    trim_right: int = 0,
    roi: RoiCrop | None = None,
    config: BilateralFirConfig | None = None,
    batch_frames: int = _COLOR_BATCH_FRAMES,
) -> Iterator[torch.Tensor]:
    """Yield up to eight Oklab-matched RGB FP32 frames ``(B, H, W, 3)`` at a time.

    Computes cut-aware Bilateral Temporal FIR statistics across the full padded segment before
    streaming ``[trim_left : T - trim_right]`` in bounded FP32 micro-batches.
    """
    src_mu, params = _match_parameters(src_rgb, ref_rgb, roi, config)
    end_idx = _overlap_end(src_rgb.shape[0], trim_left, trim_right)
    step = min(_COLOR_BATCH_FRAMES, max(1, int(batch_frames)))
    for start in range(trim_left, end_idx, step):
        end = min(start + step, end_idx)
        batch = slice(start, end)
        yield _apply_color_match(src_rgb[batch], src_mu[batch], params[batch])


@torch.no_grad()
def iter_oklab_p010le(
    src_rgb: torch.Tensor,
    ref_rgb: torch.Tensor,
    *,
    trim_left: int = 0,
    trim_right: int = 0,
    roi: RoiCrop | None = None,
    config: BilateralFirConfig | None = None,
    apply_dither: bool = True,
) -> Iterator[P010FrameBatch]:
    """Pack up to eight useful frames at a time, using FIR statistics across the padded segment."""
    _, height, width, _ = src_rgb.shape
    if height % 2 or width % 2:
        raise ValueError(f"P010LE 4:2:0 requires even dimensions, got {height}x{width}.")
    for matched in iter_oklab_matched_rgb(
        src_rgb,
        ref_rgb,
        trim_left=trim_left,
        trim_right=trim_right,
        roi=roi,
        config=config,
    ):
        packed = _pack_p010_batch(matched, apply_dither=apply_dither)
        yield _p010_planes(packed, height)


# Explicit GPU/CPU alias referenced by ADR-02 / ADR-08
rgb_fp32_to_p010le_gpu = rgb_fp32_to_p010le
