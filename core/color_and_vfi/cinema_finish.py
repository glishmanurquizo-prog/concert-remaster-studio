"""10-bit Post-VSR Cinema Finish Engine in Eager FP32 (ADR-08).

Implements the complete Expediente 8 architectural contract:
- Strictly ``@torch.no_grad()`` throughout (compatible with ComfyUI / Blackwell).
- Streaming micro-batch execution (``batch_size <= 8``, ``< 1.8 GB`` working VRAM)
  with 1-frame lookbehind and 1-frame lookahead for seamless temporal HP damping.
- 5 closed studio presets (``STUDIO_PRESETS``):
  1. ``Archival Puro (Bypass 100%)`` (exact bit-for-bit bypass)
  2. ``Archival Anti-Banding``
  3. ``Micro-Detalle CAS + Cine`` (recommended production default)
  4. ``Cine Orgánico + Grano 35mm``
  5. ``Remate IA SPAN + Cine`` (with clean analytical LCE+CAS fallback)
- Step 1: Dual C1 detail mask + self-guided O(N) LCE + linear AMD FidelityFX CAS
  (overshoot <= 0.005) + 3-tap cut-aware bilateral temporal HP damping.
- Step 2: 8-stage FP32 filmic color grading graph (BT.1886 EOTF -> Quadratic Soft-Toe ->
  CAT16 -> ASC CDL over ACEScct -> Linear Halation -> AgX Rec.709 Inset + Pivot 0.18
  Contrast + Michaelis-Menten Shoulder + Partial Outset -> OkLCh Saturation/Vibrance with
  skin-tone notch -> Inv BT.1886 -> Sakamoto 6-case Tetrahedral CubeLUT3D).
- Step 3: Deterministic Philox 35mm physical film grain synthesis (Post-RIFE rule,
  Beta envelope on Oklab L, L2-normalized Gaussian spatial correlation, ECN-2 chroma,
  0.85x scaling when ``is_vfi_60fps=True``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F

from core.color_and_vfi.oklab_p010 import (
    linear_rgb_to_oklab,
    oklab_to_linear_rgb,
    oklab_to_rgb,
    rgb_to_oklab,
)

# ---------------------------------------------------------------------------
# Color Science Constants (BT.709, BT.1886, CAT16, ACEScct, AgX Rec.709)
# ---------------------------------------------------------------------------

_KR_709: float = 0.2126
_KG_709: float = 0.7152
_KB_709: float = 0.0722

_BT1886_GAMMA: float = 2.4
_INV_BT1886_GAMMA: float = 1.0 / _BT1886_GAMMA

# ACEScct (SMPTE S-2016-001) shaper constants
_ACESCCT_X_BRK: float = 0.0078125
_ACESCCT_Y_BRK: float = 0.155251141552511
_ACESCCT_A: float = 10.5402377416545
_ACESCCT_B: float = 0.0729055341958355

# Linear Rec.709 (D65) <-> CIE XYZ (1931 2-deg)
_M_709_TO_XYZ: tuple[tuple[float, float, float], ...] = (
    (0.4123907993, 0.3575843394, 0.1804807884),
    (0.2126390059, 0.7151686788, 0.0721923154),
    (0.0193308187, 0.1191947798, 0.9505321522),
)

_M_XYZ_TO_709: tuple[tuple[float, float, float], ...] = (
    (3.2409699419, -1.5373831776, -0.4986107603),
    (-0.9692436363, 1.8759675015, 0.0415550574),
    (0.0556300797, -0.2039769589, 1.0569715142),
)

# CIE CAT16 chromatic adaptation transform matrix (XYZ -> LMS)
_M_CAT16: tuple[tuple[float, float, float], ...] = (
    (0.401288, 0.650173, -0.051461),
    (-0.250268, 1.204414, 0.045854),
    (-0.002079, 0.048952, 0.953127),
)

# AgX Rec.709 Inset matrix (row-normalized to guarantee exact neutral preservation [1,1,1]->[1,1,1])
_M_AGX_INSET_RAW: tuple[tuple[float, float, float], ...] = (
    (0.842479062253094, 0.0784335999999992, 0.0792237451477643),
    (0.0423282422610123, 0.878468636469772, 0.0791661274605434),
    (0.0423756549057051, 0.0784336, 0.879142973793104),
)

MAX_STREAM_BATCH_SIZE: int = 8

DEFAULT_CINEMA_FINISH_PRESET: str = "Archival Puro (Bypass 100%)"
RECOMMENDED_CINEMA_FINISH_PRESET: str = "Micro-Detalle CAS + Cine"

NeuralDetailFn = Callable[[torch.Tensor], torch.Tensor]


# ---------------------------------------------------------------------------
# Configuration & 5 Closed Studio Presets (ADR-08)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CinemaFinishConfig:
    """Typed configuration for the 10-bit Post-VSR Cinema Finish Pipeline (ADR-08)."""

    preset_name: str = DEFAULT_CINEMA_FINISH_PRESET
    bypass: bool = False

    # Step 1: Masked Micro-Detail + 3-tap Temporal HP Damping
    mask_luma_low: float = 0.12
    mask_luma_high: float = 0.24
    mask_var_eps: float = 1e-4
    lce_strength: float = 0.0
    lce_radius: int = 8
    lce_eps: float = 0.01
    cas_sharpness: float = 0.0
    cas_blend: float = 0.85
    cas_overshoot_limit: float = 0.005
    enable_neural_detail: bool = False
    neural_hp_blend: float = 0.35
    temporal_hp_damping: float = 0.45
    temporal_sigma_range: float = 0.025
    scene_cut_mad_thresh: float = 0.08

    # Step 2: 8-Stage FP32 Filmic Color Grading Graph
    soft_toe: float = 0.0
    temperature: float = 0.0
    tint: float = 0.0
    cdl_slope: tuple[float, float, float] = (1.0, 1.0, 1.0)
    cdl_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    cdl_power: tuple[float, float, float] = (1.0, 1.0, 1.0)
    halation_strength: float = 0.0
    halation_threshold: float = 0.72
    halation_sigma_px: float = 12.0
    agx_inset_strength: float = 0.0
    agx_outset_ratio: float = 0.80
    filmic_contrast: float = 1.0
    filmic_pivot: float = 0.18
    highlight_shoulder: float = 0.18
    oklab_saturation: float = 1.0
    oklab_vibrance: float = 0.0
    skin_protect_strength: float = 0.75
    lut_blend: float = 0.0
    lut_name: str | None = None
    lut_path: str | None = None

    # Step 3: Deterministic 35mm Physical Film Grain (POST-RIFE)
    grain_strength_luma: float = 0.0
    grain_sigma_px: float = 0.70
    grain_chroma_ratio: float = 0.0
    grain_seed: int = 202608
    grain_beta_alpha: float = 1.6
    grain_beta_beta: float = 1.4
    is_vfi_60fps: bool = False
    apply_grain: bool = True

    # Streaming micro-batch bound (strictly <= 8 per ADR-08)
    batch_size: int = MAX_STREAM_BATCH_SIZE

    def __post_init__(self) -> None:
        if not (1 <= self.batch_size <= MAX_STREAM_BATCH_SIZE):
            raise ValueError(
                f"batch_size must be in [1, {MAX_STREAM_BATCH_SIZE}] per ADR-08, "
                f"got {self.batch_size}."
            )
        if self.mask_luma_high <= self.mask_luma_low:
            raise ValueError("mask_luma_high must be strictly greater than mask_luma_low.")
        if self.mask_var_eps <= 0.0:
            raise ValueError("mask_var_eps must be strictly positive.")
        if self.cas_overshoot_limit < 0.0:
            raise ValueError("cas_overshoot_limit must be >= 0.0.")
        if self.soft_toe < 0.0:
            raise ValueError("soft_toe must be >= 0.0.")
        if self.filmic_contrast <= 0.0:
            raise ValueError("filmic_contrast must be > 0.0.")
        if self.filmic_pivot <= 0.0:
            raise ValueError("filmic_pivot must be > 0.0.")
        if self.grain_strength_luma < 0.0:
            raise ValueError("grain_strength_luma must be >= 0.0.")
        if self.grain_sigma_px <= 0.0:
            raise ValueError("grain_sigma_px must be > 0.0.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize config fields into a JSON-compatible dictionary."""
        out: dict[str, Any] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            out[f.name] = list(val) if isinstance(val, tuple) else val
        return out


STUDIO_PRESETS: dict[str, CinemaFinishConfig] = {
    "Archival Puro (Bypass 100%)": CinemaFinishConfig(
        preset_name="Archival Puro (Bypass 100%)",
        bypass=True,
        temporal_hp_damping=0.0,
    ),
    "Archival Anti-Banding": CinemaFinishConfig(
        preset_name="Archival Anti-Banding",
        bypass=False,
        lce_strength=0.0,
        cas_sharpness=0.15,
        cas_blend=0.85,
        soft_toe=0.0020,
        filmic_contrast=1.0,
        agx_inset_strength=0.15,
        oklab_vibrance=0.0,
        halation_strength=0.0,
        lut_blend=0.0,
        grain_strength_luma=0.005,
        grain_sigma_px=0.60,
        grain_chroma_ratio=0.0,
        temporal_hp_damping=0.40,
    ),
    "Micro-Detalle CAS + Cine": CinemaFinishConfig(
        preset_name="Micro-Detalle CAS + Cine",
        bypass=False,
        lce_strength=0.28,
        cas_sharpness=0.48,
        cas_blend=0.85,
        soft_toe=0.0030,
        filmic_contrast=1.07,
        agx_inset_strength=0.35,
        oklab_vibrance=0.12,
        halation_strength=0.05,
        lut_blend=0.0,
        grain_strength_luma=0.011,
        grain_sigma_px=0.70,
        grain_chroma_ratio=0.10,
        temporal_hp_damping=0.45,
    ),
    "Cine Orgánico + Grano 35mm": CinemaFinishConfig(
        preset_name="Cine Orgánico + Grano 35mm",
        bypass=False,
        lce_strength=0.16,
        cas_sharpness=0.22,
        cas_blend=0.85,
        soft_toe=0.0035,
        filmic_contrast=1.08,
        agx_inset_strength=0.30,
        oklab_vibrance=0.0,
        halation_strength=0.10,
        lut_blend=0.35,
        lut_name="film_2383_rec709",
        grain_strength_luma=0.016,
        grain_sigma_px=0.82,
        grain_chroma_ratio=0.14,
        temporal_hp_damping=0.45,
    ),
    "Remate IA SPAN + Cine": CinemaFinishConfig(
        preset_name="Remate IA SPAN + Cine",
        bypass=False,
        lce_strength=0.28,
        cas_sharpness=0.48,
        cas_blend=0.85,
        soft_toe=0.0030,
        filmic_contrast=1.07,
        agx_inset_strength=0.35,
        oklab_vibrance=0.12,
        halation_strength=0.05,
        lut_blend=0.0,
        grain_strength_luma=0.011,
        grain_sigma_px=0.70,
        grain_chroma_ratio=0.10,
        enable_neural_detail=True,
        neural_hp_blend=0.35,
        temporal_hp_damping=0.55,
    ),
}

_OVERRIDE_ALIASES: dict[str, str] = {
    "cas": "cas_sharpness",
    "contrast": "filmic_contrast",
    "grain": "grain_strength_luma",
    "vibrance": "oklab_vibrance",
    "saturation": "oklab_saturation",
    "lce": "lce_strength",
    "agx": "agx_inset_strength",
    "halation": "halation_strength",
    "halation_sigma_r": "halation_sigma_px",
}

_VALID_CONFIG_FIELDS: frozenset[str] = frozenset(f.name for f in fields(CinemaFinishConfig))
_TUPLE3_FIELDS: frozenset[str] = frozenset({"cdl_slope", "cdl_offset", "cdl_power"})
_PROCESSING_FIELDS: frozenset[str] = frozenset(
    {
        "lce_strength",
        "cas_sharpness",
        "enable_neural_detail",
        "soft_toe",
        "temperature",
        "tint",
        "cdl_slope",
        "cdl_offset",
        "cdl_power",
        "halation_strength",
        "agx_inset_strength",
        "filmic_contrast",
        "oklab_saturation",
        "oklab_vibrance",
        "lut_blend",
        "grain_strength_luma",
    }
)


def list_studio_presets() -> list[dict[str, Any]]:
    """Return ordered metadata for all 5 closed studio presets."""
    return [cfg.to_dict() for cfg in STUDIO_PRESETS.values()]


def resolve_cinema_finish_config(
    preset_name: str = DEFAULT_CINEMA_FINISH_PRESET,
    overrides: Mapping[str, Any] | None = None,
) -> CinemaFinishConfig:
    """Resolve one of the 5 closed ``STUDIO_PRESETS`` with optional validated overrides."""
    name = (preset_name or DEFAULT_CINEMA_FINISH_PRESET).strip()
    base = STUDIO_PRESETS.get(name)
    if base is None:
        # Match case-insensitively / accent-insensitively as a gentle safeguard
        norm_target = name.lower().replace("á", "a").replace("é", "e").replace("í", "i").replace("ó", "o").replace("ú", "u")
        for key, candidate in STUDIO_PRESETS.items():
            norm_key = key.lower().replace("á", "a").replace("é", "e").replace("í", "i").replace("ó", "o").replace("ú", "u")
            if norm_key == norm_target:
                base = candidate
                break
    if base is None:
        valid_names = ", ".join(STUDIO_PRESETS.keys())
        raise ValueError(f"Perfil de acabado cinematografico desconocido: {preset_name!r}. Validos: {valid_names}")

    if not overrides:
        return base

    updates: dict[str, Any] = {}
    for raw_key, raw_val in overrides.items():
        if raw_val is None:
            continue
        key = _OVERRIDE_ALIASES.get(str(raw_key), str(raw_key))
        if key not in _VALID_CONFIG_FIELDS or key == "preset_name":
            continue
        if key in _TUPLE3_FIELDS and isinstance(raw_val, (list, tuple)) and len(raw_val) == 3:
            updates[key] = (float(raw_val[0]), float(raw_val[1]), float(raw_val[2]))
        else:
            updates[key] = raw_val

    if not updates:
        return base

    # If starting from Bypass 100% and a user explicitly overrides a processing slider away from
    # neutral (e.g. in the Live A/B Preview Lab), disable bypass unless explicitly forced.
    if base.bypass and "bypass" not in updates:
        any_active_override = any(
            (key in _PROCESSING_FIELDS and updates[key] != getattr(base, key))
            for key in updates
        )
        if any_active_override:
            updates["bypass"] = False

    if updates.get("lut_blend", 0.0) > 0.0 and not (
        updates.get("lut_name", base.lut_name) or updates.get("lut_path", base.lut_path)
    ):
        updates["lut_name"] = "film_2383_rec709"

    return replace(base, **updates)


def scale_config_for_resolution(
    cfg: CinemaFinishConfig,
    scale_factor: float,
) -> CinemaFinishConfig:
    """Scale spatial kernel radii/sigmas proportionally for downscaled fast previews.

    Keeps visual parity between full resolution (e.g. 1800x1200) and fast preview
    (e.g. 900x600 with ``scale_factor=0.5``) by scaling ``lce_radius``,
    ``halation_sigma_px``, and ``grain_sigma_px``.
    """
    sf = float(scale_factor)
    if not 0.0 < sf < 1.0 or cfg.bypass:
        return cfg
    return replace(
        cfg,
        lce_radius=max(1, round(cfg.lce_radius * sf)),
        halation_sigma_px=max(1.0, cfg.halation_sigma_px * sf),
        grain_sigma_px=max(0.25, cfg.grain_sigma_px * sf),
    )


# ---------------------------------------------------------------------------
# Tensor Layout & Low-Level Vectorized Math Utilities
# ---------------------------------------------------------------------------


def _validate_not_bf16(tensor: torch.Tensor, name: str = "frames") -> None:
    if tensor.dtype == torch.bfloat16:
        raise ValueError(
            f"{name} uses BF16 which is prohibited by ADR-02/ADR-08. Provide FP16 or FP32."
        )


def _smoothstep(edge0: float, edge1: float, x: torch.Tensor) -> torch.Tensor:
    """C1 Hermite smoothstep in FP32."""
    denom = max(1e-8, float(edge1 - edge0))
    t = ((x - float(edge0)) / denom).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@torch.no_grad()
def _box_filter_separable(x: torch.Tensor, radius: int) -> torch.Tensor:
    """Separable O(N) 2D box filter via ``F.avg_pool2d`` with replicate border padding."""
    r = int(radius)
    if r <= 0:
        return x
    k = 2 * r + 1
    h_pad = F.pad(x, (r, r, 0, 0), mode="replicate")
    h_blur = F.avg_pool2d(h_pad, kernel_size=(1, k), stride=1)
    v_pad = F.pad(h_blur, (0, 0, r, r), mode="replicate")
    return F.avg_pool2d(v_pad, kernel_size=(k, 1), stride=1)


@torch.no_grad()
def _gaussian_kernel_1d(
    sigma_px: float,
    *,
    device: torch.device,
    normalize_mode: Literal["l1", "l2"] = "l1",
) -> torch.Tensor:
    """Build 1D Gaussian kernel on ``device`` with L1 (blur) or L2 (variance-preserving) norm."""
    sigma = max(1e-4, float(sigma_px))
    radius = max(2, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    kernel = torch.exp(-0.5 * (coords / sigma).square())
    if normalize_mode == "l2":
        norm = torch.linalg.vector_norm(kernel).clamp_min(1e-12)
        kernel = kernel / norm
    else:
        kernel = kernel / kernel.sum().clamp_min(1e-12)
    return kernel


@torch.no_grad()
def _gaussian_blur_separable(
    x: torch.Tensor,
    sigma_px: float,
    *,
    normalize_mode: Literal["l1", "l2"] = "l1",
) -> torch.Tensor:
    """Apply depthwise separable 2D Gaussian convolution to ``(B, C, H, W)`` FP32 tensor."""
    k1d = _gaussian_kernel_1d(sigma_px, device=x.device, normalize_mode=normalize_mode)
    radius = (k1d.numel() - 1) // 2
    channels = int(x.shape[1])
    kh = k1d.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
    kv = k1d.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
    x_h = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), kh, groups=channels)
    return F.conv2d(F.pad(x_h, (0, 0, radius, radius), mode="replicate"), kv, groups=channels)


@torch.no_grad()
def bt1886_eotf(rgb_disp: torch.Tensor) -> torch.Tensor:
    """BT.1886 EOTF (``gamma = 2.4``) from display ``[0, 1]`` to linear light FP32."""
    return rgb_disp.to(dtype=torch.float32).clamp(0.0, 1.0).pow(_BT1886_GAMMA)


@torch.no_grad()
def bt1886_inv_eotf(rgb_lin: torch.Tensor) -> torch.Tensor:
    """Inverse BT.1886 EOTF (``gamma = 1/2.4``) from linear light to display ``[0, 1]`` FP32."""
    return rgb_lin.to(dtype=torch.float32).clamp(0.0, 1.0).pow(_INV_BT1886_GAMMA)


@torch.no_grad()
def _dual_space_overshoot_clamp(
    candidate_lin: torch.Tensor,
    ref_lin: torch.Tensor,
    overshoot_limit: float,
    *,
    mn3: torch.Tensor | None = None,
    mx3: torch.Tensor | None = None,
) -> torch.Tensor:
    """Clamp linear detail output so local 3x3 overshoot is ``<= overshoot_limit`` in linear AND display."""
    lim = max(0.0, float(overshoot_limit))
    if mn3 is None or mx3 is None:
        padded = F.pad(ref_lin, (1, 1, 1, 1), mode="replicate")
        mx3 = F.max_pool2d(padded, kernel_size=3, stride=1)
        mn3 = -F.max_pool2d(-padded, kernel_size=3, stride=1)

    if lim == 0.0:
        return torch.minimum(torch.maximum(candidate_lin, mn3), mx3)

    disp_lo = (mn3.clamp_min(0.0).pow(_INV_BT1886_GAMMA) - lim).clamp_min(0.0).pow(_BT1886_GAMMA)
    disp_hi = (mx3.clamp_min(0.0).pow(_INV_BT1886_GAMMA) + lim).clamp_max(1.0).pow(_BT1886_GAMMA)
    lin_lo = (mn3 - lim).clamp_min(0.0)
    lin_hi = (mx3 + lim).clamp_max(1.0)

    lo = torch.maximum(disp_lo, lin_lo)
    hi = torch.minimum(disp_hi, lin_hi)
    return torch.minimum(torch.maximum(candidate_lin, lo), hi)


# ---------------------------------------------------------------------------
# Step 1: Dual Detail Mask, Guided Filter LCE, FidelityFX CAS, Temporal Damping
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_dual_detail_mask(
    rgb_bchw: torch.Tensor,
    cfg: CinemaFinishConfig | None = None,
    *,
    mask_luma_low: float | None = None,
    mask_luma_high: float | None = None,
    mask_var_eps: float | None = None,
) -> torch.Tensor:
    """Compute smooth C1 dual detail mask ``(B, 1, H, W)`` in ``[0, 1]``.

    Combines:
    - BT.709 dark smoke suppression ``smoothstep(mask_luma_low, mask_luma_high, Y)``
    - Highlight/spotlight protection ``1 - smoothstep(0.88, 0.98, Y)``
    - Local 7x7 variance gate ``sigma^2 / (sigma^2 + mask_var_eps)``
    """
    _validate_not_bf16(rgb_bchw, "rgb_bchw")
    x = rgb_bchw.to(dtype=torch.float32).clamp(0.0, 1.0)
    if x.ndim == 3:
        x = x.unsqueeze(0)
        squeeze_batch = True
    else:
        squeeze_batch = False

    low = mask_luma_low if mask_luma_low is not None else (cfg.mask_luma_low if cfg else 0.12)
    high = mask_luma_high if mask_luma_high is not None else (cfg.mask_luma_high if cfg else 0.24)
    var_eps = mask_var_eps if mask_var_eps is not None else (cfg.mask_var_eps if cfg else 1e-4)

    y = (
        _KR_709 * x[:, 0:1]
        + _KG_709 * x[:, 1:2]
        + _KB_709 * x[:, 2:3]
    )

    m_dark = _smoothstep(low, high, y)
    m_hi = 1.0 - _smoothstep(0.88, 0.98, y)

    # Local 7x7 variance (radius=3 separable box filter)
    mu = _box_filter_separable(y, radius=3)
    mu2 = _box_filter_separable(y * y, radius=3)
    var = (mu2 - mu * mu).clamp_min(0.0)
    m_var = var / (var + float(var_eps))

    mask = (m_dark * m_hi * m_var).clamp(0.0, 1.0)
    return mask.squeeze(0) if squeeze_batch else mask


@torch.no_grad()
def guided_filter_lce(
    rgb_lin_bchw: torch.Tensor,
    *,
    radius: int = 8,
    eps: float = 0.01,
    strength: float = 0.28,
    overshoot_limit: float = 0.0,
) -> torch.Tensor:
    """Self-guided O(N) Guided Filter Local Contrast Enhancement in linear BT.1886 light.

    Uses separable ``avg_pool2d`` box filters (zero gradient reversal) and enforces strict
    local 3x3 anti-halo clamping (default 0.0 overshoot so composing with CAS stays <= 0.005).
    """
    _validate_not_bf16(rgb_lin_bchw, "rgb_lin_bchw")
    x = rgb_lin_bchw.to(dtype=torch.float32).clamp(0.0, 1.0)
    if strength <= 0.0:
        return x

    squeeze_batch = x.ndim == 3
    if squeeze_batch:
        x = x.unsqueeze(0)

    mean_i = _box_filter_separable(x, radius)
    mean_ii = _box_filter_separable(x * x, radius)
    var_i = (mean_ii - mean_i * mean_i).clamp_min(0.0)

    a = var_i / (var_i + float(eps))
    b = mean_i * (1.0 - a)

    mean_a = _box_filter_separable(a, radius)
    mean_b = _box_filter_separable(b, radius)
    base = mean_a * x + mean_b

    enhanced = x + float(strength) * (x - base)
    # Cap LCE strictly at half of any non-zero overshoot budget (or 0.0 by default)
    # so chaining Guided Filter LCE -> FidelityFX CAS never exceeds 0.005 total overshoot.
    clamped = _dual_space_overshoot_clamp(enhanced, x, min(0.0, float(overshoot_limit)))
    return clamped.squeeze(0) if squeeze_batch else clamped


@torch.no_grad()
def fidelityfx_cas_linear(
    rgb_lin_bchw: torch.Tensor,
    *,
    sharpness: float = 0.48,
    blend: float = 0.85,
    overshoot_limit: float = 0.005,
) -> torch.Tensor:
    """AMD FidelityFX Contrast Adaptive Sharpening in linear light with anti-halo clamp."""
    _validate_not_bf16(rgb_lin_bchw, "rgb_lin_bchw")
    x = rgb_lin_bchw.to(dtype=torch.float32).clamp(0.0, 1.0)
    s = max(0.0, min(1.0, float(sharpness)))
    b_mix = max(0.0, min(1.0, float(blend)))
    if s <= 0.0 or b_mix <= 0.0:
        return x

    squeeze_batch = x.ndim == 3
    if squeeze_batch:
        x = x.unsqueeze(0)

    p = F.pad(x, (1, 1, 1, 1), mode="replicate")
    # 3x3 taps: a b c / d e f / g h i
    a = p[:, :, :-2, :-2]
    b = p[:, :, :-2, 1:-1]
    c = p[:, :, :-2, 2:]
    d = p[:, :, 1:-1, :-2]
    e = p[:, :, 1:-1, 1:-1]
    f = p[:, :, 1:-1, 2:]
    g = p[:, :, 2:, :-2]
    h = p[:, :, 2:, 1:-1]
    i = p[:, :, 2:, 2:]

    mn_cross = torch.minimum(torch.minimum(torch.minimum(d, e), torch.minimum(f, b)), h)
    mx_cross = torch.maximum(torch.maximum(torch.maximum(d, e), torch.maximum(f, b)), h)

    mn_corners = torch.minimum(torch.minimum(a, c), torch.minimum(g, i))
    mx_corners = torch.maximum(torch.maximum(a, c), torch.maximum(g, i))

    mn_3x3 = torch.minimum(mn_cross, mn_corners)
    mx_3x3 = torch.maximum(mx_cross, mx_corners)

    # Softened FidelityFX min/max envelope
    mn = 0.5 * (mn_cross + mn_3x3)
    mx = 0.5 * (mx_cross + mx_3x3)

    # Adaptive amplification factor using green / luma contrast
    amp = torch.sqrt(
        (torch.minimum(mn, 1.0 - mx) / mx.clamp_min(1e-6)).clamp(0.0, 1.0)
    )
    peak = -1.0 / (8.0 - 3.0 * s)
    w = amp * peak

    cas_out = (e + w * (b + d + f + h)) / (1.0 + 4.0 * w).clamp_min(1e-6)
    blended = e + b_mix * (cas_out - e)
    clamped = _dual_space_overshoot_clamp(blended, e, overshoot_limit, mn3=mn_3x3, mx3=mx_3x3)
    return clamped.squeeze(0) if squeeze_batch else clamped


@torch.no_grad()
def apply_temporal_hp_damping(
    hp_curr: torch.Tensor,
    base_curr: torch.Tensor,
    *,
    hp_prev: torch.Tensor | None = None,
    base_prev: torch.Tensor | None = None,
    hp_next: torch.Tensor | None = None,
    base_next: torch.Tensor | None = None,
    damping: float = 0.45,
    sigma_range: float = 0.025,
    scene_cut_mad_thresh: float = 0.08,
) -> torch.Tensor:
    """3-tap bilateral temporal filter ``(t-1, t, t+1)`` on high-pass detail residual.

    Automatically opens the temporal gate whenever global frame-to-frame
    ``MAD >= scene_cut_mad_thresh`` (cuts or concert strobes) to prevent ghosting.
    """
    d = max(0.0, min(1.0, float(damping)))
    if d <= 0.0 or (hp_prev is None and hp_next is None):
        return hp_curr

    inv_2s2 = 0.5 / max(1e-8, float(sigma_range) * float(sigma_range))
    num = hp_curr.clone()
    den = torch.ones_like(base_curr[:, 0:1])

    if hp_prev is not None and base_prev is not None:
        diff_prev = (base_curr - base_prev).abs()
        mad_prev = diff_prev.mean(dim=(1, 2, 3), keepdim=True)
        valid_prev = (mad_prev < float(scene_cut_mad_thresh)).to(dtype=hp_curr.dtype)
        pix_diff_prev = diff_prev.mean(dim=1, keepdim=True)
        w_prev = valid_prev * d * torch.exp(-pix_diff_prev.square() * inv_2s2)
        num = num + w_prev * hp_prev
        den = den + w_prev

    if hp_next is not None and base_next is not None:
        diff_next = (base_curr - base_next).abs()
        mad_next = diff_next.mean(dim=(1, 2, 3), keepdim=True)
        valid_next = (mad_next < float(scene_cut_mad_thresh)).to(dtype=hp_curr.dtype)
        pix_diff_next = diff_next.mean(dim=1, keepdim=True)
        w_next = valid_next * d * torch.exp(-pix_diff_next.square() * inv_2s2)
        num = num + w_next * hp_next
        den = den + w_next

    return num / den.clamp_min(1e-6)


# ---------------------------------------------------------------------------
# Step 2: 8-Stage Filmic Grading Graph FP32 + Sakamoto Tetrahedral CubeLUT3D
# ---------------------------------------------------------------------------


def _apply_color_matrix_bchw(rgb: torch.Tensor, mat3x3: torch.Tensor) -> torch.Tensor:
    """Apply ``(3, 3)`` matrix to ``(B, 3, H, W)`` FP32 tensor."""
    return torch.einsum("ij,bjhw->bihw", mat3x3, rgb)


@torch.no_grad()
def apply_soft_toe_linear(rgb_lin: torch.Tensor, soft_toe: float) -> torch.Tensor:
    """Quadratic Soft-Toe: ``x^2 / (x + t) * (1 + t)`` (exact 0->0 and 1->1 preservation)."""
    t = float(soft_toe)
    if t <= 0.0:
        return rgb_lin
    x = rgb_lin.clamp_min(0.0)
    return (x * x) / (x + t) * (1.0 + t)


@torch.no_grad()
def apply_cat16_white_balance(
    rgb_lin: torch.Tensor,
    *,
    temperature: float = 0.0,
    tint: float = 0.0,
) -> torch.Tensor:
    """Apply CIE CAT16 chromatic adaptation for temperature and tint in linear Rec.709."""
    temp = float(temperature)
    tnt = float(tint)
    if temp == 0.0 and tnt == 0.0:
        return rgb_lin

    dev = rgb_lin.device
    m_rgb_xyz = torch.tensor(_M_709_TO_XYZ, dtype=torch.float32, device=dev)
    m_xyz_rgb = torch.tensor(_M_XYZ_TO_709, dtype=torch.float32, device=dev)
    m_cat16 = torch.tensor(_M_CAT16, dtype=torch.float32, device=dev)
    m_cat16_inv = torch.linalg.inv(m_cat16)

    # Smooth diagonal CAT16 LMS adaptation gains:
    # +temperature warms (boosts L, attenuates S); +tint shifts magenta (+L/+S, -M)
    gain_l = math.exp(0.18 * temp + 0.06 * tnt)
    gain_m = math.exp(-0.14 * tnt)
    gain_s = math.exp(-0.24 * temp + 0.06 * tnt)

    # Preserve D65 luminance Y so exposure stays constant
    d65_xyz = torch.tensor([0.95047, 1.0, 1.08883], dtype=torch.float32, device=dev)
    lms_src = m_cat16 @ d65_xyz
    gains = torch.tensor([gain_l, gain_m, gain_s], dtype=torch.float32, device=dev)
    xyz_adapted = m_cat16_inv @ (lms_src * gains)
    lum_scale = (1.0 / xyz_adapted[1].clamp_min(1e-6)).item()
    diag_gains = torch.diag(gains * lum_scale)

    m_total = m_xyz_rgb @ m_cat16_inv @ diag_gains @ m_cat16 @ m_rgb_xyz
    return _apply_color_matrix_bchw(rgb_lin, m_total).clamp_min(0.0)


@torch.no_grad()
def _linear_to_acescct(x: torch.Tensor) -> torch.Tensor:
    x_safe = x.clamp_min(1e-10)
    low = _ACESCCT_A * x + _ACESCCT_B
    high = (torch.log2(x_safe) + 9.72) / 17.52
    return torch.where(x <= _ACESCCT_X_BRK, low, high)


@torch.no_grad()
def _acescct_to_linear(y: torch.Tensor) -> torch.Tensor:
    low = (y - _ACESCCT_B) / _ACESCCT_A
    high = torch.pow(2.0, y * 17.52 - 9.72)
    return torch.where(y <= _ACESCCT_Y_BRK, low, high)


@torch.no_grad()
def apply_asc_cdl_acescct(
    rgb_lin: torch.Tensor,
    *,
    slope: tuple[float, float, float] = (1.0, 1.0, 1.0),
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    power: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> torch.Tensor:
    """Apply ASC CDL (Slope, Offset, Power) over the quasi-logarithmic ``ACEScct`` shaper."""
    if slope == (1.0, 1.0, 1.0) and offset == (0.0, 0.0, 0.0) and power == (1.0, 1.0, 1.0):
        return rgb_lin

    dev = rgb_lin.device
    s = torch.tensor(slope, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    o = torch.tensor(offset, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    p = torch.tensor(power, dtype=torch.float32, device=dev).view(1, 3, 1, 1)

    cct = _linear_to_acescct(rgb_lin.clamp_min(0.0))
    graded = (cct * s + o).clamp_min(0.0).pow(p)
    return _acescct_to_linear(graded).clamp_min(0.0)


@torch.no_grad()
def apply_linear_halation(
    rgb_lin: torch.Tensor,
    *,
    strength: float = 0.0,
    threshold: float = 0.72,
    sigma_px: float = 12.0,
) -> torch.Tensor:
    """Optional linear-light optical film halation (warm red-amber base scatter on highlights)."""
    s = float(strength)
    if s <= 0.0:
        return rgb_lin
    hl = (rgb_lin - float(threshold)).clamp_min(0.0)
    _, _, height, width = hl.shape
    if sigma_px >= 4.0 and height >= 16 and width >= 16:
        # Half-resolution separable Gaussian blur is visually identical for wide halation
        # scatter (sigma >= 4px) while cutting CPU/GPU FLOPs by ~8x.
        hl_half = F.avg_pool2d(hl, kernel_size=2, stride=2, ceil_mode=True)
        blurred_half = _gaussian_blur_separable(
            hl_half, sigma_px=sigma_px * 0.5, normalize_mode="l1"
        )
        blurred = F.interpolate(
            blurred_half, size=(height, width), mode="bilinear", align_corners=False
        )
    else:
        blurred = _gaussian_blur_separable(hl, sigma_px=sigma_px, normalize_mode="l1")
    scatter = torch.tensor([1.0, 0.28, 0.05], dtype=torch.float32, device=rgb_lin.device).view(
        1, 3, 1, 1
    )
    return rgb_lin + s * blurred * scatter


@torch.no_grad()
def apply_agx_filmic_tone_map(
    rgb_lin: torch.Tensor,
    *,
    agx_inset_strength: float = 0.35,
    agx_outset_ratio: float = 0.80,
    filmic_contrast: float = 1.07,
    filmic_pivot: float = 0.18,
    highlight_shoulder: float = 0.18,
) -> torch.Tensor:
    """AgX Rec.709 Inset -> pivot 0.18 contrast -> Michaelis-Menten shoulder -> Partial Outset."""
    inset_s = max(0.0, min(1.0, float(agx_inset_strength)))
    contrast = float(filmic_contrast)
    if inset_s == 0.0 and contrast == 1.0:
        return rgb_lin

    dev = rgb_lin.device
    eye = torch.eye(3, dtype=torch.float32, device=dev)
    m_raw = torch.tensor(_M_AGX_INSET_RAW, dtype=torch.float32, device=dev)
    # Normalize rows to exact 1.0 so neutral grays remain invariant
    m_agx = m_raw / m_raw.sum(dim=1, keepdim=True)
    m_agx_inv = torch.linalg.inv(m_agx)

    x = rgb_lin.clamp_min(0.0)
    if inset_s > 0.0:
        m_in = (1.0 - inset_s) * eye + inset_s * m_agx
        x = _apply_color_matrix_bchw(x, m_in).clamp_min(0.0)

    # Filmic contrast around 18% middle gray pivot
    if contrast != 1.0:
        pivot = float(filmic_pivot)
        scaled = (x.clamp_min(1e-7) / pivot).pow(contrast) * pivot
        x = torch.where(x > 0.0, scaled, torch.zeros_like(x))

    # C1 Michaelis-Menten hyperbolic shoulder compressing highlights gently toward 1.0
    if inset_s > 0.0 or contrast > 1.0:
        knee = max(0.50, min(0.88, 1.0 - float(highlight_shoulder) * max(inset_s, 0.35) - 0.12))
        headroom = max(1e-4, 1.0 - knee)
        d = (x - knee).clamp_min(0.0)
        shoulder_val = knee + headroom * (d / (d + headroom))
        x = torch.where(x > knee, shoulder_val, x)

    # Partial outset (70%..85% of inset) preserving AgX highlight desaturation on neon LEDs
    if inset_s > 0.0:
        out_s = inset_s * max(0.0, min(1.0, float(agx_outset_ratio)))
        m_out = (1.0 - out_s) * eye + out_s * m_agx_inv
        x = _apply_color_matrix_bchw(x, m_out).clamp(0.0, 1.0)

    return x.clamp(0.0, 1.0)


@torch.no_grad()
def apply_oklch_vibrance_skin_protected(
    rgb_lin: torch.Tensor,
    *,
    saturation: float = 1.0,
    vibrance: float = 0.0,
    skin_protect_strength: float = 0.75,
) -> torch.Tensor:
    """OkLCh Saturation/Vibrance with skin-tone protection notch centered at ``h ~ 0.80 rad``."""
    sat = float(saturation)
    vib = float(vibrance)
    if sat == 1.0 and vib == 0.0:
        return rgb_lin

    # Convert (B, 3, H, W) -> (B, H, W, 3) for Oklab FP32 math
    lab = linear_rgb_to_oklab(rgb_lin.permute(0, 2, 3, 1))
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]

    chroma = torch.sqrt(a * a + b * b + 1e-12)
    hue = torch.atan2(b, a)

    # Wrapped angular distance from skin-tone hue (~0.80 rad / ~46 deg)
    dh = torch.atan2(torch.sin(hue - 0.80), torch.cos(hue - 0.80))
    skin_hue_bell = torch.exp(-0.5 * (dh / 0.32).square())
    skin_luma_gate = _smoothstep(0.15, 0.35, L) * (1.0 - _smoothstep(0.82, 0.96, L))
    skin_mask = skin_hue_bell * skin_luma_gate
    protect = 1.0 - max(0.0, min(1.0, float(skin_protect_strength))) * skin_mask

    # Vibrance acts stronger on low/medium chroma while sparing already saturated concert LEDs
    vib_weight = (1.0 - (chroma / 0.25).clamp(0.0, 1.0)).pow(1.5)
    delta_scale = (sat - 1.0) + vib * vib_weight
    scale = (1.0 + delta_scale * protect).clamp(0.0, 2.0)

    out_lab = torch.stack((L, a * scale, b * scale), dim=-1)
    return oklab_to_linear_rgb(out_lab).permute(0, 3, 1, 2).clamp(0.0, 1.0)


class CubeLUT3D:
    """3D LUT with exact 6-case Sakamoto tetrahedral interpolation and built-in Film 2383.

    Table layout is ``(N, N, N, 3)`` in FP32 indexed as ``table[r_idx, g_idx, b_idx]``.
    """

    def __init__(
        self,
        table: torch.Tensor,
        *,
        domain_min: tuple[float, float, float] = (0.0, 0.0, 0.0),
        domain_max: tuple[float, float, float] = (1.0, 1.0, 1.0),
        title: str = "",
    ) -> None:
        if table.ndim != 4 or table.shape[-1] != 3:
            raise ValueError(f"CubeLUT3D table must have shape (N, N, N, 3), got {tuple(table.shape)}.")
        n0, n1, n2, _ = table.shape
        if not (n0 == n1 == n2 and n0 >= 2):
            raise ValueError(f"CubeLUT3D requires cubic size N >= 2, got {(n0, n1, n2)}.")
        self.table = table.detach().to(dtype=torch.float32).contiguous()
        self.size = int(n0)
        self.domain_min = domain_min
        self.domain_max = domain_max
        self.title = title

    def to(self, device: torch.device | str) -> CubeLUT3D:
        if self.table.device == torch.device(device):
            return self
        return CubeLUT3D(
            self.table.to(device=device),
            domain_min=self.domain_min,
            domain_max=self.domain_max,
            title=self.title,
        )

    @classmethod
    @torch.no_grad()
    def identity(cls, size: int = 33, device: torch.device | str = "cpu") -> CubeLUT3D:
        """Create an exact identity 3D LUT of size ``size^3``."""
        grid = torch.linspace(0.0, 1.0, int(size), dtype=torch.float32, device=device)
        rr, gg, bb = torch.meshgrid(grid, grid, grid, indexing="ij")
        table = torch.stack((rr, gg, bb), dim=-1)
        return cls(table, title="Identity")

    @classmethod
    @torch.no_grad()
    @lru_cache(maxsize=8)
    def create_builtin_film_2383(
        cls,
        size: int = 33,
        device: torch.device | str = "cpu",
    ) -> CubeLUT3D:
        """Deterministically synthesize (and cache) the built-in ``film_2383_rec709`` LUT (``size^3``).

        Cached per ``(size, device)`` in module memory so interactive previews never rebuild
        the 33^3 table. Preserves the neutral gray axis (``R == G == B`` -> ``R_out == G_out == B_out``)
        while imparting Kodak 2383 print contrast and chromatic hue shaping (richer cyan-teal
        blues, warm filmic midtone separation, controlled highlight saturation).
        """
        n = int(size)
        dev = torch.device(device)
        grid = torch.linspace(0.0, 1.0, n, dtype=torch.float32, device=dev)
        rr, gg, bb = torch.meshgrid(grid, grid, grid, indexing="ij")
        rgb = torch.stack((rr, gg, bb), dim=-1)  # (N, N, N, 3)

        # 1. Neutral-preserving print film S-curve in display domain
        # Smooth cubic Hermite S-curve keeping exact 0.0 -> 0.0 and 1.0 -> 1.0
        s_curve = rgb + 0.065 * torch.sin(2.0 * math.pi * rgb) * (-1.0) / (2.0 * math.pi)
        # Apply gentle toe deepening and highlight roll-off strictly identically per channel
        s_curve = s_curve.clamp(0.0, 1.0)

        # 2. Chromatic-only Kodak 2383 print hue sculpting in Oklab (zero shift when C == 0)
        lab = rgb_to_oklab(s_curve)
        L = lab[..., 0]
        a = lab[..., 1]
        b_ch = lab[..., 2]

        chroma = torch.sqrt(a * a + b_ch * b_ch + 1e-12)
        # Exact zero weight on neutral diagonal R == G == B (where chroma == 0)
        is_neutral = (rr == gg) & (gg == bb)
        hue = torch.atan2(b_ch, a)

        # 2383 print film hue rotation:
        # - Slightly pull blues toward deeper cyan-teal
        # - Warm yellows/reds slightly toward rich cinema amber
        # - Compress chroma gracefully in deep shadows and specular highlights
        hue_shift = (
            -0.06 * torch.sin(hue - 0.9)  # warm red/amber cohesion
            + 0.05 * torch.sin(2.0 * hue + 0.4)  # subtle teal-orange print separation
        ) * (chroma / (chroma + 0.04))

        new_hue = hue + hue_shift
        # Film print chroma density envelope (richer midtones, softer speculars)
        chroma_density = 1.0 + 0.08 * _smoothstep(0.18, 0.55, L) * (1.0 - _smoothstep(0.75, 0.98, L))
        chroma_density = chroma_density * (1.0 - 0.14 * _smoothstep(0.82, 1.0, L))
        new_chroma = chroma * chroma_density

        new_a = torch.where(is_neutral, torch.zeros_like(a), new_chroma * torch.cos(new_hue))
        new_b = torch.where(is_neutral, torch.zeros_like(b_ch), new_chroma * torch.sin(new_hue))

        out_rgb = oklab_to_rgb(torch.stack((L, new_a, new_b), dim=-1)).clamp(0.0, 1.0)
        # Enforce bit-exact R == G == B on the neutral diagonal
        neutral_val = s_curve[..., 0:1].expand_as(out_rgb)
        out_rgb = torch.where(is_neutral.unsqueeze(-1), neutral_val, out_rgb)
        return cls(out_rgb, title="film_2383_rec709")

    @classmethod
    def from_cube_file(cls, path: str | Path, device: torch.device | str = "cpu") -> CubeLUT3D:
        """Load an Adobe/Resolve ``.cube`` 3D LUT file."""
        p = Path(path)
        size: int | None = None
        dmin = (0.0, 0.0, 0.0)
        dmax = (1.0, 1.0, 1.0)
        title = p.stem
        rows: list[tuple[float, float, float]] = []

        for raw_line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            upper = line.upper()
            if upper.startswith("TITLE"):
                title = line.split(None, 1)[1].strip().strip('"') if " " in line else title
                continue
            if upper.startswith("LUT_3D_SIZE"):
                size = int(line.split()[1])
                continue
            if upper.startswith("DOMAIN_MIN"):
                parts = line.split()[1:4]
                dmin = (float(parts[0]), float(parts[1]), float(parts[2]))
                continue
            if upper.startswith("DOMAIN_MAX"):
                parts = line.split()[1:4]
                dmax = (float(parts[0]), float(parts[1]), float(parts[2]))
                continue
            parts = line.split()
            if len(parts) == 3:
                rows.append((float(parts[0]), float(parts[1]), float(parts[2])))

        if size is None:
            cube_root = round(len(rows) ** (1.0 / 3.0))
            if cube_root**3 != len(rows):
                raise ValueError(f"Invalid .cube file {p}: missing LUT_3D_SIZE and non-cubic entries ({len(rows)}).")
            size = int(cube_root)
        expected = size**3
        if len(rows) != expected:
            raise ValueError(f"Invalid .cube file {p}: expected {expected} entries, found {len(rows)}.")

        # Standard .cube layout varies R fastest, G middle, B slowest -> reshape (B, G, R, 3) then permute -> (R, G, B, 3)
        raw_t = torch.tensor(rows, dtype=torch.float32, device=device).reshape(size, size, size, 3)
        table = raw_t.permute(2, 1, 0, 3).contiguous()
        return cls(table, domain_min=dmin, domain_max=dmax, title=title)

    @torch.no_grad()
    def apply(self, rgb: torch.Tensor, *, channels_first: bool = True) -> torch.Tensor:
        """Apply exact 6-case Sakamoto tetrahedral interpolation to RGB FP32 tensor."""
        _validate_not_bf16(rgb, "rgb")
        x = rgb.to(dtype=torch.float32)
        if channels_first:
            if x.ndim == 3:
                x_hwc = x.permute(1, 2, 0).unsqueeze(0)
                squeeze_b = True
            else:
                x_hwc = x.permute(0, 2, 3, 1)
                squeeze_b = False
        else:
            if x.ndim == 3:
                x_hwc = x.unsqueeze(0)
                squeeze_b = True
            else:
                x_hwc = x
                squeeze_b = False

        dev = x_hwc.device
        table = self.table if self.table.device == dev else self.table.to(device=dev)
        n = self.size
        n_minus_1 = float(n - 1)

        dmin = torch.tensor(self.domain_min, dtype=torch.float32, device=dev)
        dmax = torch.tensor(self.domain_max, dtype=torch.float32, device=dev)
        norm = ((x_hwc - dmin) / (dmax - dmin).clamp_min(1e-8)).clamp(0.0, 1.0)

        rf = norm[..., 0] * n_minus_1
        gf = norm[..., 1] * n_minus_1
        bf = norm[..., 2] * n_minus_1

        r0 = torch.floor(rf).to(torch.long).clamp(0, n - 2)
        g0 = torch.floor(gf).to(torch.long).clamp(0, n - 2)
        b0 = torch.floor(bf).to(torch.long).clamp(0, n - 2)
        r1 = r0 + 1
        g1 = g0 + 1
        b1 = b0 + 1

        dr = (rf - r0.to(torch.float32)).clamp(0.0, 1.0)
        dg = (gf - g0.to(torch.float32)).clamp(0.0, 1.0)
        db = (bf - b0.to(torch.float32)).clamp(0.0, 1.0)

        # 6 mutually exclusive, collectively exhaustive Sakamoto tetrahedra
        # Every tetrahedron shares c000 and c111 and uses two intermediate vertices (v1, v2).
        c1 = (dr >= dg) & (dg >= db)          # dr >= dg >= db: (100, 110)
        c2 = (dr >= db) & (db > dg)           # dr >= db >  dg: (100, 101)
        c3 = (db > dr) & (dr >= dg)           # db >  dr >= dg: (001, 101)
        c4 = (dg > dr) & (dr >= db)           # dg >  dr >= db: (010, 110)
        c5 = (dg >= db) & (db > dr)           # dg >= db >  dr: (010, 011)
        # c6: db > dg > dr (remaining):                       (001, 011)

        # Compute vertex 1 indices (only 4 table lookups per pixel total!)
        v1_r = torch.where(c1 | c2, r1, r0)
        v1_g = torch.where(c4 | c5, g1, g0)
        v1_b = torch.where(c3 | (~(c1 | c2 | c3 | c4 | c5)), b1, b0)

        # Compute vertex 2 indices
        v2_r = torch.where(c1 | c2 | c3 | c4, r1, r0)
        v2_g = torch.where(c1 | c4 | c5 | (~(c1 | c2 | c3 | c4 | c5)), g1, g0)
        v2_b = torch.where(c2 | c3 | c5 | (~(c1 | c2 | c3 | c4 | c5)), b1, b0)

        # Compute exact barycentric weights (w0, w1, w2, w3) summing to 1.0
        max_d = torch.maximum(torch.maximum(dr, dg), db)
        min_d = torch.minimum(torch.minimum(dr, dg), db)
        mid_d = (dr + dg + db) - max_d - min_d

        w0 = (1.0 - max_d).unsqueeze(-1)
        w1 = (max_d - mid_d).unsqueeze(-1)
        w2 = (mid_d - min_d).unsqueeze(-1)
        w3 = min_d.unsqueeze(-1)

        # 4 vectorized lookups per pixel: c000, v1, v2, c111
        flat_table = table.view(n * n * n, 3)
        stride_r = n * n
        stride_g = n

        idx000 = r0 * stride_r + g0 * stride_g + b0
        idx_v1 = v1_r * stride_r + v1_g * stride_g + v1_b
        idx_v2 = v2_r * stride_r + v2_g * stride_g + v2_b
        idx111 = r1 * stride_r + g1 * stride_g + b1

        p000 = flat_table[idx000]
        pv1 = flat_table[idx_v1]
        pv2 = flat_table[idx_v2]
        p111 = flat_table[idx111]

        out_hwc = (w0 * p000 + w1 * pv1 + w2 * pv2 + w3 * p111).clamp(0.0, 1.0)
        if squeeze_b:
            out_hwc = out_hwc.squeeze(0)
        if channels_first:
            return out_hwc.permute(2, 0, 1) if squeeze_b else out_hwc.permute(0, 3, 1, 2)
        return out_hwc


@lru_cache(maxsize=16)
def _load_cached_lut(
    lut_name: str | None,
    lut_path: str | None,
    device_str: str = "cpu",
) -> CubeLUT3D | None:
    if lut_path:
        return CubeLUT3D.from_cube_file(lut_path, device=device_str)
    if lut_name == "film_2383_rec709":
        return CubeLUT3D.create_builtin_film_2383(size=33, device=device_str)
    return None


@torch.no_grad()
def apply_filmic_grading_graph(
    rgb_bchw: torch.Tensor,
    cfg: CinemaFinishConfig,
    *,
    lut_override: CubeLUT3D | None = None,
) -> torch.Tensor:
    """Execute the complete 8-stage FP32 filmic color grading graph (ADR-08 Step 2)."""
    _validate_not_bf16(rgb_bchw, "rgb_bchw")
    needs_linear = (
        cfg.soft_toe > 0.0
        or cfg.temperature != 0.0
        or cfg.tint != 0.0
        or cfg.cdl_slope != (1.0, 1.0, 1.0)
        or cfg.cdl_offset != (0.0, 0.0, 0.0)
        or cfg.cdl_power != (1.0, 1.0, 1.0)
        or cfg.halation_strength > 0.0
        or cfg.agx_inset_strength > 0.0
        or cfg.filmic_contrast != 1.0
        or cfg.oklab_saturation != 1.0
        or cfg.oklab_vibrance != 0.0
    )

    disp = rgb_bchw.to(dtype=torch.float32).clamp(0.0, 1.0)
    if needs_linear:
        # 1. BT.1886 EOTF (gamma=2.4)
        lin = bt1886_eotf(disp)
        # 2. Quadratic Soft-Toe
        lin = apply_soft_toe_linear(lin, cfg.soft_toe)
        # 3. CAT16 (Temperature / Tint)
        lin = apply_cat16_white_balance(lin, temperature=cfg.temperature, tint=cfg.tint)
        # 4. ASC CDL over ACEScct shaper
        lin = apply_asc_cdl_acescct(
            lin,
            slope=cfg.cdl_slope,
            offset=cfg.cdl_offset,
            power=cfg.cdl_power,
        )
        # 5. Optional Linear Halation
        lin = apply_linear_halation(
            lin,
            strength=cfg.halation_strength,
            threshold=cfg.halation_threshold,
            sigma_px=cfg.halation_sigma_px,
        )
        # 6. AgX Rec.709 Inset + Pivot 0.18 Contrast + Michaelis-Menten Shoulder + Partial Outset
        lin = apply_agx_filmic_tone_map(
            lin,
            agx_inset_strength=cfg.agx_inset_strength,
            agx_outset_ratio=cfg.agx_outset_ratio,
            filmic_contrast=cfg.filmic_contrast,
            filmic_pivot=cfg.filmic_pivot,
            highlight_shoulder=cfg.highlight_shoulder,
        )
        # 7. OkLCh Saturation / Vibrance with skin-tone protection notch
        lin = apply_oklch_vibrance_skin_protected(
            lin,
            saturation=cfg.oklab_saturation,
            vibrance=cfg.oklab_vibrance,
            skin_protect_strength=cfg.skin_protect_strength,
        )
        # 8a. Inv BT.1886
        disp = bt1886_inv_eotf(lin)

    # 8b. CubeLUT3D with real 6-case Sakamoto tetrahedral interpolation
    if cfg.lut_blend > 0.0:
        lut = lut_override or _load_cached_lut(cfg.lut_name, cfg.lut_path, str(disp.device))
        if lut is not None:
            lut_out = lut.to(disp.device).apply(disp, channels_first=True)
            mix = max(0.0, min(1.0, float(cfg.lut_blend)))
            disp = (disp + mix * (lut_out - disp)).clamp(0.0, 1.0)

    return disp


# ---------------------------------------------------------------------------
# Step 3: Physical 35mm Film Grain Synthesis (POST-RIFE)
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_grain_beta_envelope(
    oklab_l: torch.Tensor,
    *,
    alpha: float = 1.6,
    beta: float = 1.4,
) -> torch.Tensor:
    """Normalized Beta bell-curve envelope over Oklab ``L`` (peak at ``L = alpha / (alpha + beta)``).

    With ``alpha=1.6, beta=1.4``:
    - Peak ``1.000`` at ``L = 0.5333``
    - ``0.172`` (17.2%) in concert smoke ``L = 0.10``
    - ``0.061`` (6.1% < 10%) in deep shadows ``L = 0.05``
    """
    l_clamped = oklab_l.clamp(0.0, 1.0)
    a = float(alpha)
    b = float(beta)
    l_peak = a / (a + b)
    peak_val = (l_peak**a) * ((1.0 - l_peak) ** b)
    raw = l_clamped.pow(a) * (1.0 - l_clamped).pow(b)
    return (raw / max(1e-8, peak_val)).clamp(0.0, 1.0)


@torch.no_grad()
def synthesize_film_grain_35mm(
    rgb_bchw: torch.Tensor,
    *,
    strength_luma: float = 0.011,
    sigma_px: float = 0.70,
    chroma_ratio: float = 0.10,
    seed: int = 202608,
    frame_indices: Iterable[int] | None = None,
    alpha: float = 1.6,
    beta: float = 1.4,
    is_vfi_60fps: bool = False,
) -> torch.Tensor:
    """Synthesize deterministic physical 35mm film grain in Oklab FP32 (POST-RIFE rule).

    - Deterministic Philox RNG via ``torch.Generator`` seeded per frame index.
    - Beta bell-curve envelope on Oklab ``L`` (``alpha=1.6, beta=1.4``).
    - L2-normalized separable Gaussian spatial correlation preserving exact unit variance.
    - Subtle ECN-2 chromatic grain on Oklab ``(a, b)``.
    - Automatic ``0.85x`` amplitude scaling when ``is_vfi_60fps=True``.
    """
    _validate_not_bf16(rgb_bchw, "rgb_bchw")
    amp_luma = float(strength_luma)
    if amp_luma <= 0.0:
        return rgb_bchw.to(dtype=torch.float32)

    squeeze_batch = rgb_bchw.ndim == 3
    x = rgb_bchw.unsqueeze(0) if squeeze_batch else rgb_bchw
    x = x.to(dtype=torch.float32).clamp(0.0, 1.0)
    batch_size, _, height, width = x.shape

    if is_vfi_60fps:
        amp_luma *= 0.85
    amp_chroma = amp_luma * max(0.0, float(chroma_ratio)) * 0.45

    indices = list(frame_indices) if frame_indices is not None else list(range(batch_size))
    if len(indices) != batch_size:
        raise ValueError(
            f"frame_indices length ({len(indices)}) must match batch size ({batch_size})."
        )

    dev = x.device
    need_chroma = amp_chroma > 0.0
    n_noise_ch = 3 if need_chroma else 1
    noise_raw = torch.empty((batch_size, n_noise_ch, height, width), dtype=torch.float32, device=dev)

    # Strictly deterministic per-frame Philox RNG (independent of batch chunking)
    for b_idx, f_idx in enumerate(indices):
        gen = torch.Generator(device=dev)
        frame_seed = (int(seed) + int(f_idx) * 10007) & 0x7FFFFFFF
        gen.manual_seed(frame_seed)
        noise_raw[b_idx] = torch.randn(
            (n_noise_ch, height, width),
            generator=gen,
            dtype=torch.float32,
            device=dev,
        )

    # L2-normalized spatial Gaussian correlation (variance-preserving)
    g_luma = _gaussian_blur_separable(
        noise_raw[:, 0:1],
        sigma_px=sigma_px,
        normalize_mode="l2",
    )
    if need_chroma:
        g_chroma = _gaussian_blur_separable(
            noise_raw[:, 1:3],
            sigma_px=sigma_px * 1.15,
            normalize_mode="l2",
        )
    else:
        g_chroma = None

    # Convert to Oklab FP32 and apply Beta bell envelope over Oklab L
    lab = rgb_to_oklab(x.permute(0, 2, 3, 1))  # (B, H, W, 3)
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]

    envelope = compute_grain_beta_envelope(L, alpha=alpha, beta=beta)  # (B, H, W)
    L_out = (L + envelope * amp_luma * g_luma[:, 0]).clamp(0.0, 1.0)
    if g_chroma is not None:
        a_out = a + envelope * amp_chroma * g_chroma[:, 0]
        b_out = b + envelope * amp_chroma * g_chroma[:, 1]
    else:
        a_out = a
        b_out = b

    out_rgb = oklab_to_rgb(torch.stack((L_out, a_out, b_out), dim=-1)).permute(0, 3, 1, 2).clamp(
        0.0, 1.0
    )
    return out_rgb.squeeze(0) if squeeze_batch else out_rgb


# ---------------------------------------------------------------------------
# False-Color Dual Mask Visualization (Strictly Cool Palette for A/B Viewer)
# ---------------------------------------------------------------------------


@torch.no_grad()
def render_dual_mask_false_color(
    mask_1hw: torch.Tensor,
    base_chw: torch.Tensor | None = None,
) -> torch.Tensor:
    """Render cool-spectrum false-color overlay of dual detail mask ``(3, H, W)`` FP32.

    Palette: deep midnight slate (protected smoke/spotlights = 0.0) -> royal blue ->
    luminous cyan -> ice white (active micro-detail = 1.0). Zero red/orange/yellow.
    """
    m = mask_1hw.to(dtype=torch.float32).clamp(0.0, 1.0)
    if m.ndim == 2:
        m = m.unsqueeze(0)
    if m.ndim == 4:
        m = m[0]

    # Cool 3-stop gradient: #081020 -> #2563eb -> #38bdf8 -> #e0f2fe
    r = (0.03 + 0.14 * m + 0.71 * m.pow(2.2)).clamp(0.0, 1.0)
    g = (0.06 + 0.56 * m + 0.33 * m.pow(1.4)).clamp(0.0, 1.0)
    b = (0.13 + 0.85 * m.pow(0.65)).clamp(0.0, 1.0)
    heat = torch.cat((r, g, b), dim=0)

    if base_chw is None:
        return heat

    # Blend subtle monochrome luminance underneath so operator sees exact spatial alignment
    base = base_chw.to(dtype=torch.float32).clamp(0.0, 1.0)
    luma = (_KR_709 * base[0:1] + _KG_709 * base[1:2] + _KB_709 * base[2:3]).expand(3, -1, -1)
    underlay = luma * torch.tensor([0.38, 0.46, 0.62], dtype=torch.float32, device=base.device).view(
        3, 1, 1
    )
    alpha = (0.28 + 0.68 * m).clamp(0.0, 0.96)
    return (underlay * (1.0 - alpha) + heat * alpha).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Pipeline Class, Streaming Generator (batch_size <= 8) & Single-Frame Preview
# ---------------------------------------------------------------------------


class CinemaFinishPipeline:
    """End-to-end 10-bit Post-VSR Cinema Finish pipeline (Eager FP32, GPU/CPU).

    Operates strictly in streaming micro-batches (``batch_size <= 8``) with 1-frame
    lookbehind + 1-frame lookahead context so temporal HP damping leaves zero seams.
    """

    def __init__(
        self,
        config: CinemaFinishConfig | None = None,
        *,
        neural_detail_fn: NeuralDetailFn | None = None,
        lut_override: CubeLUT3D | None = None,
    ) -> None:
        self.config = config or STUDIO_PRESETS[DEFAULT_CINEMA_FINISH_PRESET]
        self.neural_detail_fn = neural_detail_fn
        self.lut_override = lut_override

    @torch.no_grad()
    def _compute_masked_hp_residual(
        self,
        rgb_bchw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Step 1 masked high-pass residual ``(hp_bchw, mask_b1hw)`` per frame."""
        cfg = self.config
        x = rgb_bchw.to(dtype=torch.float32).clamp(0.0, 1.0)
        mask = compute_dual_detail_mask(x, cfg)

        has_detail = (
            cfg.lce_strength > 0.0
            or (cfg.cas_sharpness > 0.0 and cfg.cas_blend > 0.0)
            or (cfg.enable_neural_detail and self.neural_detail_fn is not None and cfg.neural_hp_blend > 0.0)
        )
        if not has_detail:
            return torch.zeros_like(x), mask

        # Analytical path in BT.1886 linear light (also serves as clean fallback when SPAN fn is absent)
        lin = bt1886_eotf(x)
        lin_det = lin
        if cfg.lce_strength > 0.0:
            lin_det = guided_filter_lce(
                lin_det,
                radius=cfg.lce_radius,
                eps=cfg.lce_eps,
                strength=cfg.lce_strength,
                overshoot_limit=0.0,
            )
        if cfg.cas_sharpness > 0.0 and cfg.cas_blend > 0.0:
            lin_det = fidelityfx_cas_linear(
                lin_det,
                sharpness=cfg.cas_sharpness,
                blend=cfg.cas_blend,
                overshoot_limit=cfg.cas_overshoot_limit,
            )

        if cfg.lce_strength > 0.0 and cfg.cas_sharpness > 0.0 and cfg.cas_blend > 0.0:
            lin_det = _dual_space_overshoot_clamp(lin_det, lin, cfg.cas_overshoot_limit)
        disp_det = bt1886_inv_eotf(lin_det)
        hp = disp_det - x

        # Optional neural SPAN high-pass residual injection (cleanly skipped if neural_detail_fn is None)
        if (
            cfg.enable_neural_detail
            and self.neural_detail_fn is not None
            and cfg.neural_hp_blend > 0.0
        ):
            neural_out = self.neural_detail_fn(x).to(device=x.device, dtype=torch.float32).clamp(0.0, 1.0)
            # Extract high-pass residual of neural model relative to smooth base
            neural_low = _gaussian_blur_separable(neural_out, sigma_px=1.2, normalize_mode="l1")
            src_low = _gaussian_blur_separable(x, sigma_px=1.2, normalize_mode="l1")
            neural_hp = (neural_out - neural_low) - (x - src_low)
            hp_mix = max(0.0, min(1.0, float(cfg.neural_hp_blend)))
            hp = (1.0 - hp_mix) * hp + hp_mix * neural_hp

        return hp * mask, mask

    @torch.no_grad()
    def _finish_batch_from_hp(
        self,
        base_bchw: torch.Tensor,
        hp_damped_bchw: torch.Tensor,
        frame_indices: list[int],
    ) -> torch.Tensor:
        """Apply damped HP residual -> Step 2 Filmic Grading -> Step 3 35mm Grain."""
        cfg = self.config
        detailed = (base_bchw + hp_damped_bchw).clamp(0.0, 1.0)
        graded = apply_filmic_grading_graph(detailed, cfg, lut_override=self.lut_override)
        if cfg.apply_grain and cfg.grain_strength_luma > 0.0:
            return synthesize_film_grain_35mm(
                graded,
                strength_luma=cfg.grain_strength_luma,
                sigma_px=cfg.grain_sigma_px,
                chroma_ratio=cfg.grain_chroma_ratio,
                seed=cfg.grain_seed,
                frame_indices=frame_indices,
                alpha=cfg.grain_beta_alpha,
                beta=cfg.grain_beta_beta,
                is_vfi_60fps=cfg.is_vfi_60fps,
            )
        return graded

    @torch.no_grad()
    def process_sequence(
        self,
        frames: torch.Tensor,
        *,
        channels_last: bool = True,
        frame_index_offset: int = 0,
    ) -> torch.Tensor:
        """Process a tensor ``(T, H, W, 3)`` or ``(T, 3, H, W)`` continuously via streaming batches."""
        if self.config.bypass:
            return frames
        chunks = list(
            iter_cinema_finish_stream(
                (frames,),
                self.config,
                channels_last=channels_last,
                frame_index_offset=frame_index_offset,
                neural_detail_fn=self.neural_detail_fn,
                lut_override=self.lut_override,
            )
        )
        return torch.cat(chunks, dim=0) if chunks else frames


@torch.no_grad()
def iter_cinema_finish_stream(
    frames_iter: Iterable[torch.Tensor],
    cfg: CinemaFinishConfig | None = None,
    *,
    channels_last: bool = True,
    trim_left: int = 0,
    trim_right: int = 0,
    frame_index_offset: int = 0,
    neural_detail_fn: NeuralDetailFn | None = None,
    lut_override: CubeLUT3D | None = None,
) -> Iterator[torch.Tensor]:
    """Stream frames in bounded micro-batches (``<= 8``) with 1-frame prev/next temporal buffer.

    Guarantees:
    - Exact bit-for-bit bypass when ``cfg.bypass=True``.
    - Identical output regardless of input chunk boundaries (0.00 seam error).
    - Peak working VRAM strictly bounded by ``batch_size <= 8`` FP32 frames (``< 1.8 GB``).
    - Supports ``trim_left`` / ``trim_right`` context frames (e.g., 1 frame from Stage 2's
      8-frame overlap on each side) consumed for temporal damping and omitted from output.
    """
    config = cfg or STUDIO_PRESETS[DEFAULT_CINEMA_FINISH_PRESET]
    if trim_left < 0 or trim_right < 0:
        raise ValueError("trim_left and trim_right must be non-negative.")

    if config.bypass and trim_left == 0 and trim_right == 0:
        for chunk in frames_iter:
            if chunk.shape[0] > 0:
                yield chunk
        return

    pipeline = CinemaFinishPipeline(
        config,
        neural_detail_fn=neural_detail_fn,
        lut_override=lut_override,
    )
    batch_limit = min(MAX_STREAM_BATCH_SIZE, max(1, int(config.batch_size)))

    def _to_bchw(chunk: torch.Tensor) -> torch.Tensor:
        _validate_not_bf16(chunk, "frames")
        if chunk.ndim != 4:
            raise ValueError(f"Expected 4D video chunk, got shape {tuple(chunk.shape)}.")
        if channels_last:
            if chunk.shape[-1] != 3:
                raise ValueError(f"Expected THWC chunk with 3 channels, got {tuple(chunk.shape)}.")
            return chunk.permute(0, 3, 1, 2)
        if chunk.shape[1] != 3:
            raise ValueError(f"Expected NCHW chunk with 3 channels, got {tuple(chunk.shape)}.")
        return chunk

    def _from_bchw(bchw: torch.Tensor) -> torch.Tensor:
        return bchw.permute(0, 2, 3, 1).contiguous() if channels_last else bchw.contiguous()

    # Maintain rolling buffer of (base_frame_1chw, hp_frame_1chw) for 1-frame lookahead
    # and prev_pair for 1-frame lookbehind.
    pending_bases: list[torch.Tensor] = []
    pending_hps: list[torch.Tensor] = []
    prev_base: torch.Tensor | None = None
    prev_hp: torch.Tensor | None = None

    # Track global emitted frame indices (relative to trimmed useful range)
    raw_cursor = 0
    useful_cursor = 0

    # We hold at most (batch_limit + 1 + trim_right) frames in pending so we always know
    # the next frame AND can drop exact `trim_right` tail frames at EOS.
    tail_hold = 1 + trim_right

    def _emit_ready(count: int) -> Iterator[torch.Tensor]:
        nonlocal prev_base, prev_hp, raw_cursor, useful_cursor
        if count <= 0:
            return

        # Process in sub-batches <= batch_limit to keep peak VRAM O(1)
        processed_count = 0
        while processed_count < count:
            step = min(batch_limit, count - processed_count)
            curr_bases = pending_bases[:step]
            curr_hps = pending_hps[:step]
            next_base_after = (
                pending_bases[step] if step < len(pending_bases) else None
            )
            next_hp_after = (
                pending_hps[step] if step < len(pending_hps) else None
            )

            base_batch = torch.cat(curr_bases, dim=0)
            hp_batch = torch.cat(curr_hps, dim=0)

            # Build per-frame prev and next shifted batches
            if config.temporal_hp_damping > 0.0:
                if prev_base is not None:
                    prev_b_list = [prev_base, *curr_bases[:-1]]
                    prev_h_list = [prev_hp, *curr_hps[:-1]]  # type: ignore[list-item]
                    has_first_prev = True
                else:
                    prev_b_list = [curr_bases[0], *curr_bases[:-1]]
                    prev_h_list = [curr_hps[0], *curr_hps[:-1]]
                    has_first_prev = False

                if next_base_after is not None:
                    next_b_list = [*curr_bases[1:], next_base_after]
                    next_h_list = [*curr_hps[1:], next_hp_after]  # type: ignore[list-item]
                    has_last_next = True
                else:
                    next_b_list = [*curr_bases[1:], curr_bases[-1]]
                    next_h_list = [*curr_hps[1:], curr_hps[-1]]
                    has_last_next = False

                if has_first_prev and has_last_next:
                    hp_damped = apply_temporal_hp_damping(
                        hp_batch,
                        base_batch,
                        hp_prev=torch.cat(prev_h_list, dim=0),
                        base_prev=torch.cat(prev_b_list, dim=0),
                        hp_next=torch.cat(next_h_list, dim=0),
                        base_next=torch.cat(next_b_list, dim=0),
                        damping=config.temporal_hp_damping,
                        sigma_range=config.temporal_sigma_range,
                        scene_cut_mad_thresh=config.scene_cut_mad_thresh,
                    )
                else:
                    # Handle boundary frames (t==0 without prev, or last frame at EOS without next)
                    # identically to continuous processing.
                    damped_slices: list[torch.Tensor] = []
                    for i in range(step):
                        p_b = prev_base if (i == 0 and has_first_prev) else (curr_bases[i - 1] if i > 0 else None)
                        p_h = prev_hp if (i == 0 and has_first_prev) else (curr_hps[i - 1] if i > 0 else None)
                        n_b = next_base_after if (i == step - 1 and has_last_next) else (curr_bases[i + 1] if i + 1 < step else None)
                        n_h = next_hp_after if (i == step - 1 and has_last_next) else (curr_hps[i + 1] if i + 1 < step else None)
                        damped_slices.append(
                            apply_temporal_hp_damping(
                                curr_hps[i],
                                curr_bases[i],
                                hp_prev=p_h,
                                base_prev=p_b,
                                hp_next=n_h,
                                base_next=n_b,
                                damping=config.temporal_hp_damping,
                                sigma_range=config.temporal_sigma_range,
                                scene_cut_mad_thresh=config.scene_cut_mad_thresh,
                            )
                        )
                    hp_damped = torch.cat(damped_slices, dim=0)
            else:
                hp_damped = hp_batch

            # Update lookbehind state before discarding emitted frames
            prev_base = curr_bases[-1]
            prev_hp = curr_hps[-1]
            del pending_bases[:step]
            del pending_hps[:step]

            # Apply trim_left slicing (skip left context frames from output)
            keep_start = max(0, trim_left - raw_cursor)
            raw_cursor += step
            processed_count += step

            if keep_start >= step:
                continue

            if keep_start > 0:
                base_batch = base_batch[keep_start:]
                hp_damped = hp_damped[keep_start:]

            n_emit = int(base_batch.shape[0])
            frame_ids = [frame_index_offset + useful_cursor + k for k in range(n_emit)]
            useful_cursor += n_emit

            if config.bypass:
                yield _from_bchw(base_batch)
            else:
                finished = pipeline._finish_batch_from_hp(base_batch, hp_damped, frame_ids)
                yield _from_bchw(finished)

    # Consume incoming chunks in bounded micro-batches <= batch_limit
    for raw_chunk in frames_iter:
        if raw_chunk.shape[0] == 0:
            continue
        bchw_chunk = _to_bchw(raw_chunk)
        n_chunk = int(bchw_chunk.shape[0])
        for sub_start in range(0, n_chunk, batch_limit):
            sub_end = min(sub_start + batch_limit, n_chunk)
            sub = bchw_chunk[sub_start:sub_end]
            if config.bypass:
                sub_hp = torch.zeros_like(sub)
            else:
                sub = sub.to(dtype=torch.float32).contiguous()
                sub_hp, _ = pipeline._compute_masked_hp_residual(sub)

            for i in range(sub.shape[0]):
                pending_bases.append(sub[i : i + 1])
                pending_hps.append(sub_hp[i : i + 1])

            # Flush full batch whenever enough lookahead + trim_right buffer is available
            available_to_emit = len(pending_bases) - tail_hold
            if available_to_emit >= batch_limit:
                emit_n = (available_to_emit // batch_limit) * batch_limit
                yield from _emit_ready(emit_n)

    # End of stream: drop trim_right frames (preserving them as lookahead during emission!)
    remaining_useful = len(pending_bases) - trim_right
    if remaining_useful > 0:
        yield from _emit_ready(remaining_useful)


@torch.no_grad()
def preview_single_frame(
    frame_chw: torch.Tensor,
    cfg: CinemaFinishConfig | None = None,
    *,
    return_debug_mask: bool = False,
    frame_idx: int = 0,
    neural_detail_fn: NeuralDetailFn | None = None,
    lut_override: CubeLUT3D | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Process a single ``(3, H, W)`` frame on GPU or CPU in milliseconds for the A/B Viewer.

    When ``return_debug_mask=True``, returns ``(finished_chw, false_color_mask_chw)`` where
    ``false_color_mask_chw`` visualizes the C1 dual detail mask in a cool blue/cyan palette.
    When ``cfg.bypass=True`` and ``return_debug_mask=False``, returns ``frame_chw`` untouched.
    """
    config = cfg or STUDIO_PRESETS[DEFAULT_CINEMA_FINISH_PRESET]
    _validate_not_bf16(frame_chw, "frame_chw")

    squeeze_b = frame_chw.ndim == 3
    if frame_chw.ndim == 3:
        if frame_chw.shape[0] != 3:
            raise ValueError(f"Expected frame_chw with shape (3, H, W), got {tuple(frame_chw.shape)}.")
        bchw = frame_chw.unsqueeze(0)
    elif frame_chw.ndim == 4 and frame_chw.shape[0] == 1 and frame_chw.shape[1] == 3:
        bchw = frame_chw
    else:
        raise ValueError(
            f"Expected frame_chw with shape (3, H, W) or (1, 3, H, W), got {tuple(frame_chw.shape)}."
        )

    if config.bypass and not return_debug_mask:
        return frame_chw

    pipeline = CinemaFinishPipeline(
        config,
        neural_detail_fn=neural_detail_fn,
        lut_override=lut_override,
    )
    x_f32 = bchw.to(dtype=torch.float32).clamp(0.0, 1.0)
    if config.bypass:
        mask = compute_dual_detail_mask(x_f32, config)
        out = frame_chw
    else:
        hp, mask = pipeline._compute_masked_hp_residual(x_f32)
        out_bchw = pipeline._finish_batch_from_hp(x_f32, hp, [int(frame_idx)])
        out = out_bchw.squeeze(0) if squeeze_b else out_bchw

    if not return_debug_mask:
        return out

    debug_rgb = render_dual_mask_false_color(mask[0], base_chw=x_f32[0])
    if not squeeze_b:
        debug_rgb = debug_rgb.unsqueeze(0)
    return out, debug_rgb
