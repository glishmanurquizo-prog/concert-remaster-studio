"""Scene-Aware Smart Cinema Finish Engine (ADR-09: Level 1 Analytic + Real SPAN 2x ch48).

Implements the ADR-09 contract on top of ADR-08 ``cinema_finish.py``:
- Strictly ``@torch.no_grad()`` throughout (compatible with ComfyUI / Blackwell).
- Streaming micro-batch execution (``batch_size <= 8``, ``< 1.8 GB`` VRAM).
- Level 1 (``intelligence_level="analytic_v1"``, zero extra model weights):
  1. ``DepthGuidedConcertDehazer``: BT.1886 linear guided midtone veil removal with
     Glow Shield protecting volumetric beams & saturated concert spotlights.
  2. 3D Shadow/Midtone/Specular depth sculpting (``bg_depth_ev in [-0.25, 0.0]``,
     ``fg_sculpt_ev in [0.0, +0.22]``, ``specular_protect``).
  3. Partial skin recovery via OkLCh gate + CAT16 chromatic adaptation (``D <= 0.55``).
  4. ``EditorialTemporalStabilizer``: cut-aware Hampel outlier filter + Bilateral FIR (R=8).
- Level 2 (``intelligence_level="span_ultra"``):
  - ``Span2xDetailRefiner``: real ``2xSPAN_ch48_clean`` (Apache-2.0, 48 ch, 6 SPAB blocks)
    in FP16/FP32 over 640x640 tiles with 2D raised-cosine blending, antialiased 2x->1x
    downscale, and high-pass-only residual injection through the ADR-08 dual detail mask.
  - Clean fallback to analytical LCE+CAS with telemetry note when weights are absent.
"""

from __future__ import annotations

import contextlib
import logging
import math
import traceback
from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.color_and_vfi.cinema_finish import (
    _M_709_TO_XYZ,
    _M_CAT16,
    _M_XYZ_TO_709,
    DEFAULT_CINEMA_FINISH_PRESET,
    MAX_STREAM_BATCH_SIZE,
    STUDIO_PRESETS,
    CinemaFinishConfig,
    CinemaFinishPipeline,
    CubeLUT3D,
    _apply_color_matrix_bchw,
    _box_filter_separable,
    _gaussian_blur_separable,
    _smoothstep,
    _validate_not_bf16,
    bt1886_eotf,
    bt1886_inv_eotf,
    compute_dual_detail_mask,
    iter_cinema_finish_stream,
    preview_single_frame,
    render_dual_mask_false_color,
    resolve_cinema_finish_config,
    scale_config_for_resolution,
)
from core.color_and_vfi.oklab_p010 import linear_rgb_to_oklab, oklab_to_linear_rgb
from core.color_and_vfi.smart_cinema_3d import (
    Scene3DMaps,
    SmartCinema3DEngine,
    StabilizedConcertAutoColor,
)

logger = logging.getLogger(__name__)

IntelligenceLevel = Literal["off", "analytic_v1", "neural_3d_v2", "span_ultra"]

DEFAULT_SPAN_WEIGHTS_PATH = Path("/cache/models/finishing/detail/2xSPAN_ch48_clean.safetensors")
SPAN_REPO_ID = "oylo-io/2xSPAN_ch48_clean"
SPAN_WEIGHTS_FILENAME = "2xSPAN_ch48_clean.safetensors"

_KR_709: float = 0.2126
_KG_709: float = 0.7152
_KB_709: float = 0.0722


# ---------------------------------------------------------------------------
# SmartCinemaConfig (Extends ADR-08 CinemaFinishConfig)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SmartCinemaConfig(CinemaFinishConfig):
    """Scene-aware extension of ``CinemaFinishConfig`` implementing ADR-09."""

    intelligence_level: IntelligenceLevel = "off"

    # Guided Concert Dehaze + Glow Shield (Linear BT.1886 FP32)
    dehaze_strength: float = 0.0
    glow_shield: float = 0.75
    dehaze_radius: int = 16
    dehaze_eps: float = 0.02

    # 3D Depth Sculpt (Shadows / Subject Relief / Specular Metal Protection)
    depth_sculpt: float = 0.0
    bg_depth_ev: float = -0.18
    fg_sculpt_ev: float = 0.16
    specular_protect: float = 0.85
    depth_radius_small: int = 3
    depth_radius_large: int = 7

    # Partial Skin Recovery (OkLCh Gate + CAT16 D <= 0.55)
    skin_recovery: float = 0.0
    skin_cat16_d_max: float = 0.55

    # Editorial Temporal Stabilizer (Hampel + Cut-Aware FIR R=8)
    temporal_stabilizer_radius: int = 8
    temporal_hampel_k: float = 3.0

    # Real SPAN 2x ch48 Detail Refiner (Apache-2.0)
    span_weights_path: str | None = None
    span_tile_size: int = 640
    span_tile_overlap: int = 32

    # Level 2/3 Neural 3D & Stabilized Auto-Color (ADR-09)
    depth3d_weights_dir: str | None = None
    auto_color_strength: float = 0.0
    face_span_attenuation: float = 0.55
    guided_upsample_subsample: int = 4

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.intelligence_level not in ("off", "analytic_v1", "neural_3d_v2", "span_ultra"):
            raise ValueError(f"Unsupported intelligence_level: {self.intelligence_level!r}")
        if not (0.0 <= self.dehaze_strength <= 0.85):
            raise ValueError(f"dehaze_strength must be in [0.0, 0.85], got {self.dehaze_strength}.")
        if not (0.0 <= self.glow_shield <= 1.0):
            raise ValueError(f"glow_shield must be in [0.0, 1.0], got {self.glow_shield}.")
        if not (0.0 <= self.depth_sculpt <= 1.0):
            raise ValueError(f"depth_sculpt must be in [0.0, 1.0], got {self.depth_sculpt}.")
        if not (-0.25 <= self.bg_depth_ev <= 0.0):
            raise ValueError(f"bg_depth_ev must be in [-0.25, 0.0], got {self.bg_depth_ev}.")
        if not (0.0 <= self.fg_sculpt_ev <= 0.22):
            raise ValueError(f"fg_sculpt_ev must be in [0.0, 0.22], got {self.fg_sculpt_ev}.")
        if not (0.0 <= self.specular_protect <= 1.0):
            raise ValueError(f"specular_protect must be in [0.0, 1.0], got {self.specular_protect}.")
        if not (0.0 <= self.skin_recovery <= 0.75):
            raise ValueError(f"skin_recovery must be in [0.0, 0.75], got {self.skin_recovery}.")
        if not (0.0 < self.skin_cat16_d_max <= 0.55):
            raise ValueError(
                f"skin_cat16_d_max must be in (0.0, 0.55] per ADR-09, got {self.skin_cat16_d_max}."
            )
        if not (0.0 <= self.auto_color_strength <= 0.50):
            raise ValueError(
                f"auto_color_strength must be in [0.0, 0.50], got {self.auto_color_strength}."
            )
        if not (0.0 <= self.face_span_attenuation <= 0.85):
            raise ValueError(
                f"face_span_attenuation must be in [0.0, 0.85], got {self.face_span_attenuation}."
            )
        if self.guided_upsample_subsample < 1:
            raise ValueError("guided_upsample_subsample must be >= 1.")
        if self.span_tile_size < 64 or self.span_tile_overlap < 0:
            raise ValueError("Invalid SPAN tile geometry.")


_SMART_ONLY_FIELDS: frozenset[str] = frozenset(
    {
        "intelligence_level",
        "dehaze_strength",
        "glow_shield",
        "dehaze_radius",
        "dehaze_eps",
        "depth_sculpt",
        "bg_depth_ev",
        "fg_sculpt_ev",
        "specular_protect",
        "depth_radius_small",
        "depth_radius_large",
        "skin_recovery",
        "skin_cat16_d_max",
        "temporal_stabilizer_radius",
        "temporal_hampel_k",
        "span_weights_path",
        "span_tile_size",
        "span_tile_overlap",
        "depth3d_weights_dir",
        "auto_color_strength",
        "face_span_attenuation",
        "guided_upsample_subsample",
    }
)

_SMART_ALIASES: dict[str, str] = {
    "dehaze": "dehaze_strength",
    "skin": "skin_recovery",
    "sculpt": "depth_sculpt",
}

_BASE_FIELD_NAMES: tuple[str, ...] = tuple(f.name for f in fields(CinemaFinishConfig))

# Calibrated ADR-09 factory defaults layered cleanly over ADR-08 STUDIO_PRESETS
SMART_STUDIO_PRESET_DEFAULTS: dict[str, dict[str, Any]] = {
    "Archival Puro (Bypass 100%)": {
        "intelligence_level": "off",
        "dehaze_strength": 0.0,
        "glow_shield": 0.0,
        "skin_recovery": 0.0,
        "depth_sculpt": 0.0,
    },
    "Archival Anti-Banding": {
        "intelligence_level": "off",
        "dehaze_strength": 0.0,
        "glow_shield": 0.0,
        "skin_recovery": 0.0,
        "depth_sculpt": 0.0,
    },
    "Micro-Detalle CAS + Cine": {
        "intelligence_level": "analytic_v1",
        "dehaze_strength": 0.26,
        "glow_shield": 0.75,
        "skin_recovery": 0.28,
        "depth_sculpt": 0.30,
    },
    "Cine Orgánico + Grano 35mm": {
        "intelligence_level": "analytic_v1",
        "dehaze_strength": 0.36,
        "glow_shield": 0.80,
        "skin_recovery": 0.35,
        "depth_sculpt": 0.42,
    },
    "Remate IA SPAN + Cine": {
        "intelligence_level": "span_ultra",
        "dehaze_strength": 0.32,
        "glow_shield": 0.78,
        "skin_recovery": 0.35,
        "depth_sculpt": 0.40,
    },
}


def list_smart_studio_presets() -> list[dict[str, Any]]:
    """Return ordered metadata for all 5 factory presets including calibrated ADR-09 fields."""
    return [resolve_smart_cinema_config(name).to_dict() for name in STUDIO_PRESETS]


def resolve_smart_cinema_config(
    preset_name: str = DEFAULT_CINEMA_FINISH_PRESET,
    overrides: Mapping[str, Any] | None = None,
) -> SmartCinemaConfig:
    """Resolve factory preset + ADR-08/ADR-09 overrides into a validated ``SmartCinemaConfig``."""
    base_cfg = resolve_cinema_finish_config(preset_name, overrides)
    base_kwargs = {name: getattr(base_cfg, name) for name in _BASE_FIELD_NAMES}

    smart_updates: dict[str, Any] = dict(SMART_STUDIO_PRESET_DEFAULTS.get(base_cfg.preset_name, {}))
    explicit_level = False
    if overrides:
        for raw_key, raw_val in overrides.items():
            if raw_val is None:
                continue
            key = _SMART_ALIASES.get(str(raw_key), str(raw_key))
            if key in _SMART_ONLY_FIELDS:
                smart_updates[key] = raw_val
                if key == "intelligence_level":
                    explicit_level = True

    has_level1 = (
        float(smart_updates.get("dehaze_strength", 0.0)) > 0.0
        or float(smart_updates.get("skin_recovery", 0.0)) > 0.0
        or float(smart_updates.get("depth_sculpt", 0.0)) > 0.0
    )

    if not explicit_level:
        if base_cfg.enable_neural_detail:
            smart_updates["intelligence_level"] = "span_ultra"
        elif has_level1:
            smart_updates["intelligence_level"] = "analytic_v1"
        else:
            smart_updates["intelligence_level"] = "off"

    # If user enables Level 1 overrides on top of Bypass 100%, disable bypass automatically
    if base_kwargs.get("bypass") and not (overrides or {}).get("bypass") and (
        has_level1 or smart_updates["intelligence_level"] != "off"
    ):
        base_kwargs["bypass"] = False

    if smart_updates["intelligence_level"] == "span_ultra":
        base_kwargs["enable_neural_detail"] = True
    elif smart_updates["intelligence_level"] in ("off", "analytic_v1", "neural_3d_v2") and explicit_level:
        if not (overrides or {}).get("enable_neural_detail"):
            base_kwargs["enable_neural_detail"] = False
    if (
        smart_updates["intelligence_level"] in ("neural_3d_v2", "span_ultra")
        and "auto_color_strength" not in (overrides or {})
        and "auto_color_strength" not in smart_updates
    ):
        smart_updates["auto_color_strength"] = 0.16 if smart_updates["intelligence_level"] == "neural_3d_v2" else 0.0
    return SmartCinemaConfig(**base_kwargs, **smart_updates)


def scale_smart_config_for_resolution(
    cfg: SmartCinemaConfig,
    scale_factor: float,
) -> SmartCinemaConfig:
    """Scale spatial kernels for fast preview resolution while preserving ADR-09 fidelity."""
    base_scaled = scale_config_for_resolution(cfg, scale_factor)
    sf = float(scale_factor)
    if not 0.0 < sf < 1.0 or cfg.bypass:
        return cfg
    base_kwargs = {name: getattr(base_scaled, name) for name in _BASE_FIELD_NAMES}
    smart_kwargs = {name: getattr(cfg, name) for name in _SMART_ONLY_FIELDS}
    smart_kwargs["dehaze_radius"] = max(2, round(cfg.dehaze_radius * sf))
    smart_kwargs["depth_radius_small"] = max(1, round(cfg.depth_radius_small * sf))
    smart_kwargs["depth_radius_large"] = max(1, round(cfg.depth_radius_large * sf))
    return SmartCinemaConfig(**base_kwargs, **smart_kwargs)


# ---------------------------------------------------------------------------
# Level 1A: Guided Concert Dehaze with Glow Shield (Linear BT.1886 FP32)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _guided_filter_single_channel(
    guide: torch.Tensor,
    src: torch.Tensor,
    *,
    radius: int = 16,
    eps: float = 0.02,
) -> torch.Tensor:
    """Edge-preserving O(N) guided filter smoothing ``src`` guided by ``guide``."""
    mean_g = _box_filter_separable(guide, radius)
    mean_s = _box_filter_separable(src, radius)
    mean_gs = _box_filter_separable(guide * src, radius)
    mean_gg = _box_filter_separable(guide * guide, radius)

    cov_gs = mean_gs - mean_g * mean_s
    var_g = (mean_gg - mean_g * mean_g).clamp_min(0.0)

    a = cov_gs / (var_g + float(eps))
    b = mean_s - a * mean_g

    mean_a = _box_filter_separable(a, radius)
    mean_b = _box_filter_separable(b, radius)
    return mean_a * guide + mean_b


class DepthGuidedConcertDehazer:
    """Linear-light Guided Concert Dehazer with Glow Shield (zero naive DCP).

    Estimates atmospheric haze veil in midtones (``Y in [0.20, 0.65]``) via edge-preserving
    guided filtering while shielding bright volumetric beams and saturated concert spotlights.
    """

    def __init__(
        self,
        *,
        dehaze_strength: float = 0.40,
        glow_shield: float = 0.75,
        radius: int = 16,
        eps: float = 0.02,
    ) -> None:
        self.dehaze_strength = max(0.0, min(0.85, float(dehaze_strength)))
        self.glow_shield = max(0.0, min(1.0, float(glow_shield)))
        self.radius = max(2, int(radius))
        self.eps = max(1e-5, float(eps))

    @torch.no_grad()
    def estimate_frame_veil(self, rgb_bchw: torch.Tensor) -> torch.Tensor:
        """Estimate per-frame scalar midtone atmospheric veil strength ``(B, 1)`` for temporal stabilization."""
        x = rgb_bchw.to(dtype=torch.float32).clamp(0.0, 1.0)
        lin = bt1886_eotf(x)
        y_disp = _KR_709 * x[:, 0:1] + _KG_709 * x[:, 1:2] + _KB_709 * x[:, 2:3]
        y_lin = _KR_709 * lin[:, 0:1] + _KG_709 * lin[:, 1:2] + _KB_709 * lin[:, 2:3]

        peak_c = x.amax(dim=1, keepdim=True)
        min_c = x.amin(dim=1, keepdim=True)
        sat = (peak_c - min_c) / peak_c.clamp_min(1e-4)

        # Midtone non-saturated smoke band Y in [0.20, 0.65]
        mid_w = (
            _smoothstep(0.16, 0.24, y_disp)
            * (1.0 - _smoothstep(0.60, 0.70, y_disp))
            * (1.0 - _smoothstep(0.35, 0.70, sat))
        )
        num = (y_lin * mid_w).sum(dim=(2, 3))
        den = mid_w.sum(dim=(2, 3)).clamp_min(1e-4)
        fallback = y_lin.mean(dim=(2, 3))
        has_mid = (mid_w.sum(dim=(2, 3)) > 16.0).to(dtype=torch.float32)
        return has_mid * (num / den) + (1.0 - has_mid) * fallback

    @torch.no_grad()
    def apply(
        self,
        rgb_bchw: torch.Tensor,
        *,
        strength_override: float | None = None,
        glow_shield_override: float | None = None,
        stabilized_veil: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Remove atmospheric midtone haze in BT.1886 linear light while protecting spotlights."""
        _validate_not_bf16(rgb_bchw, "rgb_bchw")
        strength = self.dehaze_strength if strength_override is None else float(strength_override)
        strength = max(0.0, min(0.85, strength))
        if strength <= 0.0:
            return rgb_bchw.to(dtype=torch.float32)

        g_shield = self.glow_shield if glow_shield_override is None else float(glow_shield_override)
        g_shield = max(0.0, min(1.0, g_shield))

        squeeze_b = rgb_bchw.ndim == 3
        x = rgb_bchw.unsqueeze(0) if squeeze_b else rgb_bchw
        x = x.to(dtype=torch.float32).clamp(0.0, 1.0)

        lin = bt1886_eotf(x)
        y_disp = _KR_709 * x[:, 0:1] + _KG_709 * x[:, 1:2] + _KB_709 * x[:, 2:3]
        y_lin = _KR_709 * lin[:, 0:1] + _KG_709 * lin[:, 1:2] + _KB_709 * lin[:, 2:3]

        # Glow Shield: protect bright volumetric beams and saturated concert LED spotlights
        peak_c = x.amax(dim=1, keepdim=True)
        min_c = x.amin(dim=1, keepdim=True)
        sat = (peak_c - min_c) / peak_c.clamp_min(1e-4)

        bright_shield = _smoothstep(0.62, 0.88, peak_c)
        sat_shield = _smoothstep(0.40, 0.78, sat) * _smoothstep(0.18, 0.45, peak_c)
        shield = (1.0 - g_shield * torch.maximum(bright_shield, sat_shield)).clamp(0.0, 1.0)

        # Protect true blacks from black crush
        shadow_guard = _smoothstep(0.03, 0.14, y_disp)

        # Guided block-smoothed atmospheric veil field (zero single-channel DCP color bias)
        y_block = _box_filter_separable(y_lin, radius=max(2, self.radius // 2))
        veil_field = _guided_filter_single_channel(
            y_lin, y_block, radius=self.radius, eps=self.eps
        ).clamp_min(0.0)

        if stabilized_veil is not None:
            stab = stabilized_veil.to(device=x.device, dtype=torch.float32).view(-1, 1, 1, 1)
            veil_field = 0.70 * veil_field + 0.30 * torch.minimum(veil_field, stab)

        # Chromaticity-neutralized veil estimate (cleans milky/pink haze while preserving hue)
        lin_smooth = _box_filter_separable(lin, radius=max(2, self.radius // 2))
        veil_rgb = (0.65 * veil_field + 0.35 * lin_smooth).clamp_min(0.0)

        # Scale veil removal strictly inside safe physical bounds (never negative, zero NaN)
        eff_w = strength * shield * shadow_guard
        veil_sub = torch.minimum(0.46 * eff_w * veil_rgb, 0.55 * lin)
        trans = (1.0 - 0.18 * eff_w).clamp(0.55, 1.0)
        lin_clean = ((lin - veil_sub) / trans).clamp(0.0, 1.0)

        out = bt1886_inv_eotf(lin_clean)
        return out.squeeze(0) if squeeze_b else out


# ---------------------------------------------------------------------------
# Level 1B: 3D Shadow / Subject Depth Sculpt with Specular Protection
# ---------------------------------------------------------------------------


@torch.no_grad()
def apply_depth_sculpt_3d(
    rgb_bchw: torch.Tensor,
    *,
    depth_sculpt: float = 0.0,
    bg_depth_ev: float = -0.18,
    fg_sculpt_ev: float = 0.16,
    specular_protect: float = 0.85,
    radius_small: int = 3,
    radius_large: int = 7,
    subject_matte: torch.Tensor | None = None,
    depth_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Deepen low-structure background smoke and sculpt midtone subject relief in linear light.

    Strictly bounded to ``bg_depth_ev in [-0.25, 0.0]`` and ``fg_sculpt_ev in [0.0, +0.22]``,
    protecting specular metal highlights (cymbals, stage hardware) via ``specular_protect``.
    When neural 3D ``subject_matte`` / ``depth_map`` are provided (ADR-09 Level 2/3), they
    refine the foreground/background separation cleanly.
    """
    _validate_not_bf16(rgb_bchw, "rgb_bchw")
    amount = max(0.0, min(1.0, float(depth_sculpt)))
    if amount <= 0.0:
        return rgb_bchw.to(dtype=torch.float32)

    bg_ev = max(-0.25, min(0.0, float(bg_depth_ev)))
    fg_ev = max(0.0, min(0.22, float(fg_sculpt_ev)))
    spec_p = max(0.0, min(1.0, float(specular_protect)))

    squeeze_b = rgb_bchw.ndim == 3
    x = rgb_bchw.unsqueeze(0) if squeeze_b else rgb_bchw
    x = x.to(dtype=torch.float32).clamp(0.0, 1.0)

    y = _KR_709 * x[:, 0:1] + _KG_709 * x[:, 1:2] + _KB_709 * x[:, 2:3]
    # Multi-scale local structure score distinguishing detailed subject from flat smoke
    mu7 = _box_filter_separable(y, radius=radius_small)
    var7 = (_box_filter_separable(y * y, radius=radius_small) - mu7 * mu7).clamp_min(0.0)
    mu15 = _box_filter_separable(y, radius=radius_large)
    var15 = (_box_filter_separable(y * y, radius=radius_large) - mu15 * mu15).clamp_min(0.0)
    struct = (0.6 * var7 + 0.4 * var15)
    struct_map = (struct / (struct + 4e-4)).clamp(0.0, 1.0)

    if subject_matte is not None or depth_map is not None:
        neural_fg = subject_matte if subject_matte is not None else depth_map
        assert neural_fg is not None
        n_fg = neural_fg.to(device=x.device, dtype=torch.float32)
        if n_fg.ndim == 3:
            n_fg = n_fg.unsqueeze(0)
        if n_fg.shape[2:] != y.shape[2:]:
            n_fg = F.interpolate(n_fg, size=y.shape[2:], mode="bilinear", align_corners=False)
        n_fg = n_fg[:, :1].clamp(0.0, 1.0)
        fg_prior = (0.72 * n_fg + 0.28 * struct_map).clamp(0.0, 1.0)
        bg_prior = (1.0 - fg_prior).clamp(0.0, 1.0)
    else:
        fg_prior = struct_map
        bg_prior = 1.0 - struct_map

    peak_c = x.amax(dim=1, keepdim=True)
    spec_guard = 1.0 - spec_p * _smoothstep(0.74, 0.94, peak_c)

    bg_mask = (
        bg_prior
        * (1.0 - _smoothstep(0.30, 0.58, y))
        * _smoothstep(0.03, 0.10, y)
        * spec_guard
    )
    fg_mask = (
        fg_prior
        * _smoothstep(0.12, 0.28, y)
        * (1.0 - _smoothstep(0.76, 0.92, y))
        * spec_guard
    )

    ev_map = amount * (bg_ev * bg_mask + fg_ev * fg_mask)
    lin = bt1886_eotf(x)
    lin_sculpted = (lin * torch.pow(2.0, ev_map)).clamp(0.0, 1.0)
    out = bt1886_inv_eotf(lin_sculpted)
    return out.squeeze(0) if squeeze_b else out


# ---------------------------------------------------------------------------
# Level 1C: Partial Skin Recovery (CAT16 D <= 0.55 + OkLCh Gate)
# ---------------------------------------------------------------------------


@torch.no_grad()
def apply_skin_recovery_cat16(
    rgb_bchw: torch.Tensor,
    *,
    skin_recovery: float = 0.0,
    d_max: float = 0.55,
    stabilized_gains: torch.Tensor | None = None,
    face_mask: torch.Tensor | None = None,
    _estimate_only: bool = False,
) -> torch.Tensor:
    """Rescue magenta/blue-shifted facial skin tones via OkLCh gate + CAT16 partial adaptation.

    - Strictly caps CAT16 adaptation degree ``D <= min(0.55, d_max)`` to preserve stage mood.
    - Gate drops strictly to ``0.0`` on dark/black backgrounds (``L < 0.16``) so black smoke
      is never tinted.
    """
    _validate_not_bf16(rgb_bchw, "rgb_bchw")
    strength = max(0.0, min(0.75, float(skin_recovery)))
    if strength <= 0.0:
        return rgb_bchw.to(dtype=torch.float32)

    cap_d = max(0.0, min(0.55, float(d_max)))
    degree_d = min(cap_d, strength * (cap_d / 0.75))

    squeeze_b = rgb_bchw.ndim == 3
    x = rgb_bchw.unsqueeze(0) if squeeze_b else rgb_bchw
    x = x.to(dtype=torch.float32).clamp(0.0, 1.0)
    dev = x.device

    lin = bt1886_eotf(x)
    lab = linear_rgb_to_oklab(lin.permute(0, 2, 3, 1))  # (B, H, W, 3)
    L = lab[..., 0]
    a = lab[..., 1]
    b_ch = lab[..., 2]

    chroma = torch.sqrt(a * a + b_ch * b_ch + 1e-12)
    hue = torch.atan2(b_ch, a)

    # Skin-under-concert-light gate: active only on luminous chromatic warm/magenta-shifted skin
    l_gate = _smoothstep(0.18, 0.30, L) * (1.0 - _smoothstep(0.82, 0.95, L))
    c_gate = _smoothstep(0.02, 0.045, chroma) * (1.0 - _smoothstep(0.28, 0.42, chroma))
    # Covers magenta-cast skin (h ~ -0.45 rad) through natural peach skin (h ~ 0.90 rad)
    dh_band = torch.atan2(torch.sin(hue - 0.35), torch.cos(hue - 0.35))
    h_gate = torch.exp(-0.5 * (dh_band / 0.75).square()) * _smoothstep(0.008, 0.030, a)
    skin_mask = (l_gate * c_gate * h_gate).clamp(0.0, 1.0)  # (B, H, W)
    if face_mask is not None:
        fm = face_mask.to(device=dev, dtype=torch.float32)
        if fm.ndim == 3:
            fm = fm.unsqueeze(0)
        if fm.shape[2:] != L.shape[1:]:
            fm = F.interpolate(fm, size=L.shape[1:], mode="bilinear", align_corners=False)
        fm_bhw = fm[:, 0].clamp(0.0, 1.0)
        # YuNet/BiSeNet face parsing reinforces facial skin while l_gate guarantees 0.0 on black bg
        skin_mask = (0.35 * skin_mask + 0.65 * (l_gate * fm_bhw)).clamp(0.0, 1.0)

    # 1. Partial CAT16 chromatic adaptation correcting magenta/blue illuminant cast on skin
    m_rgb_xyz = torch.tensor(_M_709_TO_XYZ, dtype=torch.float32, device=dev)
    m_xyz_rgb = torch.tensor(_M_XYZ_TO_709, dtype=torch.float32, device=dev)
    m_cat16 = torch.tensor(_M_CAT16, dtype=torch.float32, device=dev)
    m_cat16_inv = torch.linalg.inv(m_cat16)
    m_rgb_to_lms = m_cat16 @ m_rgb_xyz
    m_lms_to_rgb = m_xyz_rgb @ m_cat16_inv

    # Estimate magenta/blue cast severity on skin pixels: negative b_ch (blue/magenta excess)
    # and depressed M cone relative to L/S cones
    w_sum = skin_mask.sum(dim=(1, 2), keepdim=True).clamp_min(1e-4)  # (B, 1, 1)
    mask_4d = skin_mask.unsqueeze(1)  # (B, 1, H, W)
    lms = _apply_color_matrix_bchw(lin, m_rgb_to_lms).clamp_min(1e-6)

    # Measure mean LMS over skin-gated region per frame
    mean_lms = (lms * mask_4d).sum(dim=(2, 3)) / w_sum.view(-1, 1)  # (B, 3)
    # Natural D65 skin LMS ratios (~ L:M:S = 1.00 : 0.88 : 0.62)
    ref_m_ratio = 0.88
    ref_s_ratio = 0.62
    l_ref = mean_lms[:, 0:1].clamp_min(1e-4)
    gain_l = torch.ones_like(l_ref)
    gain_m = (ref_m_ratio * l_ref / mean_lms[:, 1:2].clamp_min(1e-4)).clamp(0.85, 1.35)
    gain_s = (ref_s_ratio * l_ref / mean_lms[:, 2:3].clamp_min(1e-4)).clamp(0.60, 1.15)

    # Partial CAT16 adaptation with degree D <= 0.55 (strictly preserving luminance)
    gains = torch.cat((gain_l, gain_m, gain_s), dim=1)
    if _estimate_only:
        return gains
    if stabilized_gains is not None:
        gains = stabilized_gains.to(device=dev, dtype=torch.float32)
    partial_gains = 1.0 + degree_d * (gains - 1.0)
    d65_xyz = torch.tensor([0.95047, 1.0, 1.08883], dtype=torch.float32, device=dev)
    d65_lms = m_cat16 @ d65_xyz
    adapted_d65_y = (m_cat16_inv[1:2, :] @ (d65_lms.unsqueeze(0) * partial_gains).T).T.clamp_min(1e-5)
    partial_gains = partial_gains / adapted_d65_y  # (B, 3)

    lms_adapted = lms * partial_gains.view(-1, 3, 1, 1)
    lin_cat16 = _apply_color_matrix_bchw(lms_adapted, m_lms_to_rgb).clamp(0.0, 1.0)

    # 2. Refine hue gently toward natural skin hue (h_target = 0.80 rad) in OkLCh
    lab_cat = linear_rgb_to_oklab(lin_cat16.permute(0, 2, 3, 1))
    L_c = lab_cat[..., 0]
    a_c = lab_cat[..., 1]
    b_c = lab_cat[..., 2]
    c_c = torch.sqrt(a_c * a_c + b_c * b_c + 1e-12)
    h_c = torch.atan2(b_c, a_c)

    # Pull magenta/red-shifted skin hues smoothly toward 0.80 rad proportional to degree_d
    h_target = 0.80
    delta_h = torch.atan2(torch.sin(h_target - h_c), torch.cos(h_target - h_c))
    # Only correct significant magenta/cool shift (delta_h > 0 means hue is below 0.80 toward magenta)
    h_new = h_c + (0.65 * degree_d) * delta_h
    # Gently tame excessive magenta chroma spikes while keeping natural warmth
    c_new = c_c * (1.0 - 0.20 * degree_d * _smoothstep(0.10, 0.22, c_c))

    lab_rec = torch.stack((L_c, c_new * torch.cos(h_new), c_new * torch.sin(h_new)), dim=-1)
    lin_rec = oklab_to_linear_rgb(lab_rec).permute(0, 3, 1, 2).clamp(0.0, 1.0)

    # Blend strictly through skin_mask (exact 0.0 on black background!)
    lin_out = lin + mask_4d * (lin_rec - lin)
    out = bt1886_inv_eotf(lin_out.clamp(0.0, 1.0))
    return out.squeeze(0) if squeeze_b else out


# ---------------------------------------------------------------------------
# Level 1D: Editorial Temporal Stabilizer (Hampel + Cut-Aware Bilateral FIR R=8)
# ---------------------------------------------------------------------------


class EditorialTemporalStabilizer:
    """Cut-aware Hampel + Bilateral Temporal FIR (R=8) parameter stabilizer (zero flicker)."""

    def __init__(
        self,
        *,
        radius: int = 8,
        hampel_k: float = 3.0,
        cut_mad_thresh: float = 0.08,
        sigma_temporal: float = 3.5,
        sigma_range: float = 0.04,
    ) -> None:
        self.radius = max(0, int(radius))
        self.hampel_k = max(1.0, float(hampel_k))
        self.cut_mad_thresh = max(1e-4, float(cut_mad_thresh))
        self.sigma_temporal = max(0.5, float(sigma_temporal))
        self.sigma_range = max(1e-4, float(sigma_range))

    @torch.no_grad()
    def detect_cuts(self, frame_mads: torch.Tensor) -> torch.Tensor:
        """Return boolean cut tensor ``(T,)`` where ``cuts[t]`` is True if ``MAD(t, t-1) >= thresh``."""
        t = int(frame_mads.shape[0])
        cuts = torch.zeros(t, dtype=torch.bool, device=frame_mads.device)
        if t > 1:
            cuts[1:] = frame_mads[1:] >= self.cut_mad_thresh
        return cuts

    @torch.no_grad()
    def stabilize(
        self,
        params: torch.Tensor,
        *,
        cuts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply cut-aware Hampel outlier rejection followed by Bilateral Temporal FIR (R=8).

        Args:
            params: Tensor ``(T, K)`` or ``(T,)`` of per-frame editorial parameters.
            cuts: Optional boolean tensor ``(T,)`` marking hard cuts/flashes.
        """
        squeeze_k = params.ndim == 1
        x = params.unsqueeze(-1) if squeeze_k else params
        x = x.to(dtype=torch.float32)
        t_len, k_dim = x.shape
        if t_len <= 1 or self.radius == 0:
            return x.squeeze(-1) if squeeze_k else x.clone()

        dev = x.device
        cut_mask = cuts.to(device=dev, dtype=torch.bool) if cuts is not None else torch.zeros(
            t_len, dtype=torch.bool, device=dev
        )

        # Partition sequence into continuous cut-free segments
        seg_starts = [0] + [i for i in range(1, t_len) if bool(cut_mask[i].item())]
        seg_ends = seg_starts[1:] + [t_len]

        out = torch.empty_like(x)
        hampel_r = min(3, self.radius)
        inv_2st2 = 0.5 / (self.sigma_temporal * self.sigma_temporal)
        inv_2sr2 = 0.5 / (self.sigma_range * self.sigma_range)

        for s0, s1 in zip(seg_starts, seg_ends, strict=True):
            seg = x[s0:s1]
            n = s1 - s0
            if n <= 1:
                out[s0:s1] = seg
                continue

            # 1. Hampel outlier rejection inside segment
            cleaned = seg.clone()
            if n >= 3 and hampel_r >= 1:
                for i in range(n):
                    lo = max(0, i - hampel_r)
                    hi = min(n, i + hampel_r + 1)
                    win = seg[lo:hi]
                    med = win.median(dim=0).values
                    mad = (win - med).abs().median(dim=0).values
                    thresh = self.hampel_k * 1.4826 * mad.clamp_min(1e-6)
                    is_outlier = (seg[i] - med).abs() > thresh
                    cleaned[i] = torch.where(is_outlier, med, seg[i])

            # 2. Bilateral Temporal FIR (R=8) inside segment
            smoothed = torch.empty_like(cleaned)
            for i in range(n):
                lo = max(0, i - self.radius)
                hi = min(n, i + self.radius + 1)
                idx = torch.arange(lo, hi, dtype=torch.float32, device=dev)
                dt = idx - float(i)
                w_time = torch.exp(-(dt * dt) * inv_2st2).unsqueeze(-1)  # (W, 1)
                diff = cleaned[lo:hi] - cleaned[i : i + 1]  # (W, K)
                w_range = torch.exp(-(diff * diff) * inv_2sr2)
                w = w_time * w_range
                smoothed[i] = (w * cleaned[lo:hi]).sum(dim=0) / w.sum(dim=0).clamp_min(1e-8)

            out[s0:s1] = smoothed

        return out.squeeze(-1) if squeeze_k else out


# ---------------------------------------------------------------------------
# Level 2: Real SPAN 2x ch48 Network & Tiled 2D-Cosine High-Pass Refiner
# ---------------------------------------------------------------------------


class _Conv3XC(nn.Module):
    """Parameter-free inference-compatible Conv3XC block matching ``2xSPAN_ch48_clean``."""

    def __init__(self, c_in: int, c_out: int, gain1: int = 2, s: int = 1) -> None:
        super().__init__()
        self.stride = s
        self.gain = gain1
        self.c_in = c_in
        self.c_out = c_out
        self.sk = nn.Conv2d(c_in, c_out, kernel_size=1, stride=s, padding=0, bias=True)
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, c_in * gain1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Conv2d(c_in * gain1, c_out * gain1, kernel_size=3, stride=s, padding=0, bias=True),
            nn.Conv2d(c_out * gain1, c_out, kernel_size=1, stride=1, padding=0, bias=True),
        )
        self.eval_conv = nn.Conv2d(c_in, c_out, kernel_size=3, stride=s, padding=1, bias=True)
        self.use_eval_conv = False

    @torch.no_grad()
    def fuse(self) -> None:
        first, middle, last = self.conv
        kernel = torch.einsum(
            "om,mnhw,ni->oihw", last.weight[:, :, 0, 0], middle.weight, first.weight[:, :, 0, 0]
        )
        bias = middle.bias + middle.weight.sum(dim=(2, 3)) @ first.bias
        self.eval_conv.weight.copy_(kernel + F.pad(self.sk.weight, (1, 1, 1, 1)))
        self.eval_conv.bias.copy_(last.bias + last.weight[:, :, 0, 0] @ bias + self.sk.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_eval_conv:
            return self.eval_conv(x)
        return self.conv(F.pad(x, (1, 1, 1, 1))) + self.sk(x)


class _SPAB(nn.Module):
    """Swift Parameter-free Attention Block (SPAN 48ch, 6 blocks)."""

    def __init__(self, in_channels: int, mid_channels: int | None = None, out_channels: int | None = None) -> None:
        super().__init__()
        mid = mid_channels or in_channels
        out = out_channels or in_channels
        self.c1_r = _Conv3XC(in_channels, mid, gain1=2, s=1)
        self.c2_r = _Conv3XC(mid, mid, gain1=2, s=1)
        self.c3_r = _Conv3XC(mid, out, gain1=2, s=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out1 = self.c1_r(x)
        out2 = self.c2_r(F.silu(out1))
        out3 = self.c3_r(F.silu(out2))
        sim_att = torch.sigmoid(out3) - 0.5
        out = (out3 + x) * sim_att
        return out, out1, sim_att


class Span2xNet(nn.Module):
    """Clean PyTorch implementation of ``2xSPAN_ch48_clean`` (48 ch, 6 SPAB blocks, 2x PixelShuffle).

    Zero third-party framework dependencies; loads standard ``2xSPAN_ch48_clean.safetensors``
    (both fused ``eval_conv`` and unfused ``Conv3XC`` checkpoint layouts).
    """

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        feature_channels: int = 48,
        upscale: int = 2,
    ) -> None:
        super().__init__()
        self.upscale = int(upscale)
        self.normalize_input = True
        self.register_buffer(
            "rgb_mean", torch.tensor([0.4488, 0.4371, 0.4040]).view(1, 3, 1, 1), persistent=False
        )
        self.conv_1 = _Conv3XC(num_in_ch, feature_channels, gain1=2, s=1)
        self.block_1 = _SPAB(feature_channels)
        self.block_2 = _SPAB(feature_channels)
        self.block_3 = _SPAB(feature_channels)
        self.block_4 = _SPAB(feature_channels)
        self.block_5 = _SPAB(feature_channels)
        self.block_6 = _SPAB(feature_channels)
        self.conv_cat = nn.Conv2d(feature_channels * 4, feature_channels, kernel_size=1, bias=True)
        self.conv_2 = _Conv3XC(feature_channels, feature_channels, gain1=2, s=1)
        self.upsampler = nn.Sequential(
            nn.Conv2d(feature_channels, num_out_ch * (self.upscale**2), kernel_size=3, padding=1, bias=True),
            nn.PixelShuffle(self.upscale),
        )

    def load_safetensors_weights(self, weights_path: Path) -> bool:
        """Load ``2xSPAN_ch48_clean.safetensors`` handling fused or unfused Conv3XC layouts."""
        from safetensors.torch import load_file  # type: ignore[import-untyped]

        state = load_file(str(weights_path), device="cpu")
        if not state:
            return False

        cleaned: dict[str, torch.Tensor] = {}
        for key, tensor in state.items():
            for prefix in ("module.", "model.", "net."):
                key = key.removeprefix(prefix)
            if key in cleaned:
                raise ValueError(f"Duplicate SPAN weight: {key}")
            cleaned[key] = tensor

        normalize_input = cleaned.pop("no_norm", None) is None
        expected = self.state_dict()
        unexpected = cleaned.keys() - expected.keys()
        if unexpected:
            raise ValueError(f"Unexpected SPAN weights: {sorted(unexpected)}")
        rebuild_fused = {}
        for name, mod in self.named_modules():
            if not isinstance(mod, _Conv3XC):
                continue
            prefix = f"{name}."
            fused = {key for key in expected if key.startswith(f"{prefix}eval_conv.")}
            unfused = {key for key in expected if key.startswith(prefix)} - fused
            if unfused <= cleaned.keys():
                rebuild_fused[name] = True
                inactive = fused
            elif fused <= cleaned.keys():
                rebuild_fused[name] = False
                inactive = unfused
            else:
                raise ValueError(f"Incomplete SPAN convolution: {name}")
            # Fill only inactive branches, preserving strict validation for all loaded weights.
            for key in inactive - cleaned.keys():
                cleaned[key] = expected[key]
        self.load_state_dict(cleaned, strict=True)
        for name, rebuild in rebuild_fused.items():
            mod = self.get_submodule(name)
            if rebuild:
                mod.fuse()
            mod.use_eval_conv = True
        self.normalize_input = normalize_input
        return True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.normalize_input:
            x = (x - self.rgb_mean) * 255.0
        out_feature = self.conv_1(x)
        out_b1, _, _ = self.block_1(out_feature)
        out_b2, _, _ = self.block_2(out_b1)
        out_b3, _, _ = self.block_3(out_b2)
        out_b4, _, _ = self.block_4(out_b3)
        out_b5, _, _ = self.block_5(out_b4)
        out_b6, out_b5_2, _ = self.block_6(out_b5)
        out_b6 = self.conv_2(out_b6)
        out = self.conv_cat(torch.cat([out_feature, out_b6, out_b1, out_b5_2], dim=1))
        return self.upsampler(out).clamp(0.0, 1.0)


def _build_2d_cosine_window(
    tile_h: int,
    tile_w: int,
    *,
    pad_top: int,
    pad_bottom: int,
    pad_left: int,
    pad_right: int,
    device: torch.device,
) -> torch.Tensor:
    """Build 2D raised-cosine blending window with flat 1.0 interior and seamless overlap ramps."""
    wy = torch.ones(tile_h, dtype=torch.float32, device=device)
    wx = torch.ones(tile_w, dtype=torch.float32, device=device)

    if pad_top > 0:
        r = min(pad_top, tile_h)
        t = torch.linspace(0.0, math.pi, r + 2, dtype=torch.float32, device=device)[1:-1]
        wy[:r] = 0.5 * (1.0 - torch.cos(t))
    if pad_bottom > 0:
        r = min(pad_bottom, tile_h)
        t = torch.linspace(0.0, math.pi, r + 2, dtype=torch.float32, device=device)[1:-1]
        wy[tile_h - r :] = torch.minimum(wy[tile_h - r :], 0.5 * (1.0 + torch.cos(t)))
    if pad_left > 0:
        r = min(pad_left, tile_w)
        t = torch.linspace(0.0, math.pi, r + 2, dtype=torch.float32, device=device)[1:-1]
        wx[:r] = 0.5 * (1.0 - torch.cos(t))
    if pad_right > 0:
        r = min(pad_right, tile_w)
        t = torch.linspace(0.0, math.pi, r + 2, dtype=torch.float32, device=device)[1:-1]
        wx[tile_w - r :] = torch.minimum(wx[tile_w - r :], 0.5 * (1.0 + torch.cos(t)))

    return (wy.unsqueeze(1) * wx.unsqueeze(0)).view(1, 1, tile_h, tile_w)


class Span2xDetailRefiner:
    """Tiled 2D-cosine ``2xSPAN_ch48_clean`` high-pass detail refiner (ADR-09).

    - Runs SPAN 2x in FP16 (CUDA) / FP32 (CPU) across ``640x640`` tiles with 2D cosine
      feathering, antialiased 2x->1x downscale, and extracts ONLY the high-pass residual.
    - Degrades cleanly (``available == False`` + ``fallback_reason``) when weights are absent.
    """

    def __init__(
        self,
        weights_path: str | Path | None = None,
        *,
        device: torch.device | str | None = None,
        tile_size: int = 640,
        tile_overlap: int = 32,
        model_override: nn.Module | None = None,
    ) -> None:
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_SPAN_WEIGHTS_PATH
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.tile_size = max(64, int(tile_size))
        self.tile_overlap = max(0, min(self.tile_size // 4, int(tile_overlap)))
        self.model: nn.Module | None = None
        self.available: bool = False
        self.fallback_reason: str = ""

        if model_override is not None:
            # Keep weights in FP32 and use CUDA FP16 autocast during forward() (never blind .half()).
            self.model = model_override.to(device=self.device, dtype=torch.float32).eval()
            self.available = True
            return

        if not self.weights_path.is_file():
            self.fallback_reason = (
                f"Pesos SPAN 2x no encontrados en {self.weights_path}; "
                "usando fallback analitico LCE+CAS."
            )
            logger.info(self.fallback_reason)
            return

        try:
            net = Span2xNet(num_in_ch=3, num_out_ch=3, feature_channels=48, upscale=2)
            ok = net.load_safetensors_weights(self.weights_path)
            if not ok:
                self.fallback_reason = (
                    f"Checkpoint SPAN invalido en {self.weights_path}; fallback analitico LCE+CAS."
                )
                logger.warning(self.fallback_reason)
                return
            net = net.to(device=self.device, dtype=torch.float32).eval()
            self.model = net
            self.available = True
        except Exception as exc:
            self.fallback_reason = f"Error cargando SPAN 2x ({exc}); fallback analitico LCE+CAS."
            logger.warning(self.fallback_reason)

    @classmethod
    def get_cached(
        cls,
        weights_path: str | Path | None = None,
        *,
        device: torch.device | str | None = None,
        tile_size: int = 640,
        tile_overlap: int = 32,
    ) -> Span2xDetailRefiner:
        resolved_path = str(Path(weights_path) if weights_path else DEFAULT_SPAN_WEIGHTS_PATH)
        dev_str = str(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        if not Path(resolved_path).is_file():
            return cls(resolved_path, device=dev_str, tile_size=tile_size, tile_overlap=tile_overlap)
        return cls._get_cached_existing(
            resolved_path, dev_str, tile_size, tile_overlap, Path(resolved_path).stat().st_mtime_ns
        )

    @classmethod
    @lru_cache(maxsize=2)
    def _get_cached_existing(
        cls, path: str, device: str, tile_size: int, tile_overlap: int, mtime_ns: int,
    ) -> Span2xDetailRefiner:
        return cls(path, device=device, tile_size=tile_size, tile_overlap=tile_overlap)

    @torch.no_grad()
    def infer_tiled_2x_downscaled(self, rgb_bchw: torch.Tensor) -> torch.Tensor:
        """Run SPAN 2x over ``640x640`` tiles with 2D cosine window and antialiased 2x->1x downscale."""
        if not self.available or self.model is None:
            return rgb_bchw.to(dtype=torch.float32)

        _validate_not_bf16(rgb_bchw, "rgb_bchw")
        squeeze_b = rgb_bchw.ndim == 3
        x = rgb_bchw.unsqueeze(0) if squeeze_b else rgb_bchw
        x = x.to(device=self.device, dtype=torch.float32).clamp(0.0, 1.0)
        b, c, h, w = x.shape

        tile = min(self.tile_size, max(h, w))
        ov = min(self.tile_overlap, tile // 4) if (h > tile or w > tile) else 0
        stride = max(1, tile - ov)

        y_starts = list(range(0, max(1, h - tile + 1), stride))
        if y_starts[-1] + tile < h:
            y_starts.append(max(0, h - tile))
        x_starts = list(range(0, max(1, w - tile + 1), stride))
        if x_starts[-1] + tile < w:
            x_starts.append(max(0, w - tile))

        accum = torch.zeros((b, c, h, w), dtype=torch.float32, device=self.device)
        weight_sum = torch.zeros((1, 1, h, w), dtype=torch.float32, device=self.device)
        use_fp16 = self.device.type == "cuda"

        for yi, y0 in enumerate(y_starts):
            y1 = min(h, y0 + tile)
            th = y1 - y0
            for xi, x0 in enumerate(x_starts):
                x1 = min(w, x0 + tile)
                tw = x1 - x0

                patch = x[:, :, y0:y1, x0:x1]
                amp_ctx = (
                    torch.amp.autocast(device_type="cuda", dtype=torch.float16)
                    if use_fp16
                    else contextlib.nullcontext()
                )
                with torch.no_grad(), amp_ctx:
                    up_raw = self.model(patch)
                up = torch.nan_to_num(
                    up_raw.to(dtype=torch.float32), nan=0.0, posinf=1.0, neginf=0.0
                )
                if up.shape[2] != th or up.shape[3] != tw:
                    down = F.interpolate(
                        up,
                        size=(th, tw),
                        mode="bicubic",
                        align_corners=False,
                        antialias=True,
                    ).clamp(0.0, 1.0)
                else:
                    down = up.clamp(0.0, 1.0)

                win = _build_2d_cosine_window(
                    th,
                    tw,
                    pad_top=ov if yi > 0 else 0,
                    pad_bottom=ov if yi < len(y_starts) - 1 else 0,
                    pad_left=ov if xi > 0 else 0,
                    pad_right=ov if xi < len(x_starts) - 1 else 0,
                    device=self.device,
                )
                accum[:, :, y0:y1, x0:x1] += down * win
                weight_sum[:, :, y0:y1, x0:x1] += win

        blended = torch.nan_to_num(
            (accum / weight_sum.clamp_min(1e-6)), nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)
        blended = blended.to(device=rgb_bchw.device, dtype=torch.float32)
        return blended.squeeze(0) if squeeze_b else blended

    @torch.no_grad()
    def extract_highpass_residual(
        self,
        rgb_bchw: torch.Tensor,
        *,
        sigma_lowpass: float = 1.25,
        max_residual: float = 0.08,
    ) -> torch.Tensor:
        """Return strictly high-pass detail residual ``(zero DC / low-frequency color shift)``."""
        x = rgb_bchw.to(dtype=torch.float32).clamp(0.0, 1.0)
        squeeze_b = x.ndim == 3
        if squeeze_b:
            x = x.unsqueeze(0)

        refined = self.infer_tiled_2x_downscaled(x)
        ref_low = _gaussian_blur_separable(refined, sigma_px=sigma_lowpass, normalize_mode="l1")
        src_low = _gaussian_blur_separable(x, sigma_px=sigma_lowpass, normalize_mode="l1")
        hp = ((refined - ref_low) - (x - src_low)).clamp(-max_residual, max_residual)
        return hp.squeeze(0) if squeeze_b else hp

    @torch.no_grad()
    def inject_masked_highpass(
        self,
        rgb_bchw: torch.Tensor,
        cfg: CinemaFinishConfig | None = None,
        *,
        blend: float = 0.35,
        subject_matte: torch.Tensor | None = None,
        face_mask: torch.Tensor | None = None,
        face_attenuation: float = 0.55,
    ) -> torch.Tensor:
        """Inject ONLY SPAN high-pass residual through dual detail mask, subject matte & face attenuation."""
        x = rgb_bchw.to(dtype=torch.float32).clamp(0.0, 1.0)
        if not self.available or blend <= 0.0:
            return x
        squeeze_b = x.ndim == 3
        if squeeze_b:
            x = x.unsqueeze(0)
        hp = self.extract_highpass_residual(x)
        mask = compute_dual_detail_mask(x, cfg)
        if subject_matte is not None:
            sm = subject_matte.to(device=x.device, dtype=torch.float32)
            if sm.ndim == 3:
                sm = sm.unsqueeze(0)
            if sm.shape[2:] != x.shape[2:]:
                sm = F.interpolate(sm, size=x.shape[2:], mode="bilinear", align_corners=False)
            mask = mask * (0.30 + 0.70 * sm[:, :1].clamp(0.0, 1.0))
        if face_mask is not None and face_attenuation > 0.0:
            fm = face_mask.to(device=x.device, dtype=torch.float32)
            if fm.ndim == 3:
                fm = fm.unsqueeze(0)
            if fm.shape[2:] != x.shape[2:]:
                fm = F.interpolate(fm, size=x.shape[2:], mode="bilinear", align_corners=False)
            att = max(0.0, min(0.85, float(face_attenuation)))
            mask = mask * (1.0 - att * fm[:, :1].clamp(0.0, 1.0))
        out = (x + float(blend) * hp * mask).clamp(0.0, 1.0)
        return out.squeeze(0) if squeeze_b else out

    def __call__(self, rgb_bchw: torch.Tensor) -> torch.Tensor:
        """Callable adapter compatible with ``CinemaFinishPipeline(..., neural_detail_fn=...)``."""
        return self.infer_tiled_2x_downscaled(rgb_bchw)


# ---------------------------------------------------------------------------
# Integrated SmartCinemaPipeline (Streaming batch_size <= 8 + Single-Frame Preview)
# ---------------------------------------------------------------------------


@torch.no_grad()
def apply_level1_scene_intelligence(
    rgb_bchw: torch.Tensor,
    cfg: SmartCinemaConfig,
    *,
    stabilized_veil: torch.Tensor | None = None,
    stabilized_gains: torch.Tensor | None = None,
    stabilized_auto_color_stats: torch.Tensor | None = None,
    scene_3d: Scene3DMaps | None = None,
    auto_color: StabilizedConcertAutoColor | None = None,
) -> torch.Tensor:
    """Apply ADR-09 Level 1/2 stages (Dehaze + 3D Depth Sculpt + CAT16 Skin + Auto-Color) on ``(B,3,H,W)``."""
    if cfg.bypass or cfg.intelligence_level == "off":
        return rgb_bchw
    x = rgb_bchw.to(dtype=torch.float32).clamp(0.0, 1.0)

    if cfg.dehaze_strength > 0.0:
        dehazer = DepthGuidedConcertDehazer(
            dehaze_strength=cfg.dehaze_strength,
            glow_shield=cfg.glow_shield,
            radius=cfg.dehaze_radius,
            eps=cfg.dehaze_eps,
        )
        x = dehazer.apply(x, stabilized_veil=stabilized_veil)

    if cfg.depth_sculpt > 0.0:
        x = apply_depth_sculpt_3d(
            x,
            depth_sculpt=cfg.depth_sculpt,
            bg_depth_ev=cfg.bg_depth_ev,
            fg_sculpt_ev=cfg.fg_sculpt_ev,
            specular_protect=cfg.specular_protect,
            radius_small=cfg.depth_radius_small,
            radius_large=cfg.depth_radius_large,
            subject_matte=scene_3d.subject_matte_hr if scene_3d is not None else None,
            depth_map=scene_3d.depth_hr if scene_3d is not None else None,
        )

    if cfg.skin_recovery > 0.0:
        x = apply_skin_recovery_cat16(
            x,
            skin_recovery=cfg.skin_recovery,
            d_max=cfg.skin_cat16_d_max,
            stabilized_gains=stabilized_gains,
            face_mask=scene_3d.face_mask_hr if scene_3d is not None else None,
        )

    if cfg.intelligence_level in ("neural_3d_v2", "span_ultra") and cfg.auto_color_strength > 0.0:
        ac = auto_color or StabilizedConcertAutoColor(strength=cfg.auto_color_strength)
        x, lut_name = ac.apply(
            x,
            stabilized_stats=stabilized_auto_color_stats,
            strength_override=cfg.auto_color_strength,
        )
        if scene_3d is not None:
            scene_3d.auto_color_lut_name = lut_name

    return x


class SmartCinemaPipeline:
    """Streaming ADR-09 + ADR-08 pipeline combining Level 1/2 3D Intelligence, SPAN 2x, Grading & Grain."""

    def __init__(
        self,
        config: SmartCinemaConfig | None = None,
        *,
        span_refiner: Span2xDetailRefiner | None = None,
        engine_3d: SmartCinema3DEngine | None = None,
        lut_override: CubeLUT3D | None = None,
    ) -> None:
        self.config = config or SmartCinemaConfig(**{
            f.name: getattr(STUDIO_PRESETS[DEFAULT_CINEMA_FINISH_PRESET], f.name)
            for f in fields(CinemaFinishConfig)
        })
        self.lut_override = lut_override
        self.span_refiner = span_refiner
        self.engine_3d = engine_3d
        self.auto_color = StabilizedConcertAutoColor(strength=self.config.auto_color_strength)
        self.telemetry: dict[str, Any] = {
            "intelligence_level": self.config.intelligence_level,
            "depth_backend": "off" if self.config.intelligence_level == "off" else "analytic_v1",
            "neural_3d_active": False,
            "neural_3d_fallback_reason": "",
            "span_active": False,
            "span_fallback_reason": "",
            "finishing_fallback_reason": "",
            "auto_color_lut": "off",
        }

        if not self.config.bypass and self.config.intelligence_level in ("neural_3d_v2", "span_ultra"):
            if self.engine_3d is None:
                try:
                    self.engine_3d = SmartCinema3DEngine(
                        weights_dir=self.config.depth3d_weights_dir,
                        subsample=self.config.guided_upsample_subsample,
                    )
                except Exception as exc:
                    self._record_finishing_fallback("SmartCinema3DEngine(init)", exc)
                    self.engine_3d = None
            if self.engine_3d is not None:
                self.telemetry["depth_backend"] = self.engine_3d.depth_backend
                self.telemetry["neural_3d_active"] = bool(self.engine_3d.available)
                if not self.engine_3d.available and self.engine_3d.fallback_reasons:
                    self.telemetry["neural_3d_fallback_reason"] = "; ".join(
                        self.engine_3d.fallback_reasons
                    )

        if not self.config.bypass and self.config.intelligence_level == "span_ultra" and self.span_refiner is None:
            try:
                refiner = Span2xDetailRefiner.get_cached(
                    self.config.span_weights_path,
                    tile_size=self.config.span_tile_size,
                    tile_overlap=self.config.span_tile_overlap,
                )
                self.span_refiner = refiner
            except Exception as exc:
                self._record_finishing_fallback("Span2xDetailRefiner(init)", exc)
                self.span_refiner = None

        if self.span_refiner is not None:
            self.telemetry["span_active"] = bool(self.span_refiner.available)
            self.telemetry["span_fallback_reason"] = self.span_refiner.fallback_reason

    def _append_fallback_reason(self, msg: str) -> None:
        clean = msg.strip()
        if not clean:
            return
        existing = str(self.telemetry.get("finishing_fallback_reason") or "").strip()
        if clean in existing:
            return
        self.telemetry["finishing_fallback_reason"] = f"{existing}\n---\n{clean}" if existing else clean

    def _record_finishing_fallback(self, component: str, exc: Exception) -> None:
        """Post-SeedVR2 Anti-Loss Shield: capture traceback, free CUDA cache, degrade to Analytic Level 1."""
        tb = traceback.format_exc()
        detail = f"[{component}] {type(exc).__name__}: {exc}\n{tb}".strip()
        self._append_fallback_reason(detail)
        logger.warning(
            "[ADR-09 SHIELD] %s fallo en acabado post-SeedVR2; degradando a Nivel 1 Analitico: %s",
            component,
            exc,
        )
        print(
            f"[ADR-09 SHIELD] {component} fallo en acabado post-SeedVR2; degradando a Nivel 1 Analitico: "
            f"{type(exc).__name__}: {exc}\n{tb}",
            flush=True,
        )
        if torch.cuda.is_available():
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()

    @torch.no_grad()
    def iter_stream(
        self,
        frames_iter: Iterable[torch.Tensor],
        *,
        channels_last: bool = True,
        trim_left: int = 0,
        trim_right: int = 0,
        frame_index_offset: int = 0,
        defer_grain: bool = False,
    ) -> Iterator[torch.Tensor]:
        """Stream frames in bounded micro-batches (``<= 8``) through Level 1/2/3 -> ADR-08 + SPAN 2x.

        Set ``defer_grain=True`` when ``enable_rife=True`` so 35mm film grain is strictly
        applied AFTER Practical-RIFE v4.25 interpolation (ADR-02 / ADR-09 closing order).
        """
        cfg = replace(self.config, apply_grain=False) if (defer_grain and self.config.apply_grain) else self.config
        if cfg.bypass and trim_left == 0 and trim_right == 0:
            for chunk in frames_iter:
                if chunk.shape[0] > 0:
                    yield chunk
            return

        batch_limit = min(MAX_STREAM_BATCH_SIZE, max(1, int(cfg.batch_size)))
        latest_scene_3d: dict[str, Scene3DMaps | None] = {"maps": None}

        if cfg.intelligence_level == "span_ultra" and self.span_refiner is not None and self.span_refiner.available:
            refiner = self.span_refiner

            def _masked_span_fn(rgb_bchw: torch.Tensor) -> torch.Tensor:
                if not refiner.available:
                    return torch.nan_to_num(
                        rgb_bchw.to(dtype=torch.float32), nan=0.0, posinf=1.0, neginf=0.0
                    ).clamp(0.0, 1.0)
                try:
                    refined = refiner.infer_tiled_2x_downscaled(rgb_bchw)
                    maps = latest_scene_3d["maps"]
                    if maps is None or (maps.subject_matte_hr is None and maps.face_mask_hr is None):
                        return refined
                    mod = torch.ones(
                        (rgb_bchw.shape[0], 1, rgb_bchw.shape[2], rgb_bchw.shape[3]),
                        dtype=torch.float32,
                        device=rgb_bchw.device,
                    )
                    if maps.subject_matte_hr is not None:
                        sm = maps.subject_matte_hr[: rgb_bchw.shape[0]].to(
                            device=rgb_bchw.device, dtype=torch.float32
                        )
                        if sm.shape[2:] != rgb_bchw.shape[2:]:
                            sm = F.interpolate(sm, size=rgb_bchw.shape[2:], mode="bilinear", align_corners=False)
                        mod = mod * (0.30 + 0.70 * sm[:, :1].clamp(0.0, 1.0))
                    if maps.face_mask_hr is not None and cfg.face_span_attenuation > 0.0:
                        fm = maps.face_mask_hr[: rgb_bchw.shape[0]].to(
                            device=rgb_bchw.device, dtype=torch.float32
                        )
                        if fm.shape[2:] != rgb_bchw.shape[2:]:
                            fm = F.interpolate(fm, size=rgb_bchw.shape[2:], mode="bilinear", align_corners=False)
                        mod = mod * (1.0 - float(cfg.face_span_attenuation) * fm[:, :1].clamp(0.0, 1.0))
                    return torch.nan_to_num(
                        (rgb_bchw.to(dtype=torch.float32) + mod * (refined - rgb_bchw.to(dtype=torch.float32))),
                        nan=0.0,
                        posinf=1.0,
                        neginf=0.0,
                    ).clamp(0.0, 1.0)
                except Exception as exc:
                    refiner.available = False
                    refiner.fallback_reason = f"SPAN 2x runtime fallback: {type(exc).__name__}: {exc}"
                    self.telemetry["span_active"] = False
                    self.telemetry["span_fallback_reason"] = refiner.fallback_reason
                    self._record_finishing_fallback("SPAN 2x", exc)
                    return torch.nan_to_num(
                        rgb_bchw.to(dtype=torch.float32), nan=0.0, posinf=1.0, neginf=0.0
                    ).clamp(0.0, 1.0)

            neural_fn: Any = _masked_span_fn
        else:
            neural_fn = None

        def _level1_stage() -> Iterator[torch.Tensor]:
            stabilize_veil = not cfg.bypass and cfg.intelligence_level != "off" and cfg.dehaze_strength > 0
            stabilize_skin = not cfg.bypass and cfg.intelligence_level != "off" and cfg.skin_recovery > 0
            stabilize_ac = (
                not cfg.bypass
                and cfg.intelligence_level in ("neural_3d_v2", "span_ultra")
                and cfg.auto_color_strength > 0.0
            )
            stabilizer = EditorialTemporalStabilizer(
                radius=cfg.temporal_stabilizer_radius,
                hampel_k=cfg.temporal_hampel_k,
                cut_mad_thresh=cfg.scene_cut_mad_thresh,
            )
            context = stabilizer.radius + min(3, stabilizer.radius)
            past: deque[tuple[torch.Tensor, torch.Tensor]] = deque(maxlen=context)
            pending: deque[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = deque()
            previous: torch.Tensor | None = None
            dehazer = DepthGuidedConcertDehazer()
            device: torch.device | None = None

            def render(laid_out: torch.Tensor, **params: torch.Tensor) -> torch.Tensor:
                if cfg.bypass:
                    return laid_out
                bchw = laid_out.permute(0, 3, 1, 2) if channels_last else laid_out
                maps: Scene3DMaps | None = None
                if (
                    not cfg.bypass
                    and cfg.intelligence_level in ("neural_3d_v2", "span_ultra")
                    and self.engine_3d is not None
                ):
                    try:
                        maps = self.engine_3d.infer_scene_maps(bchw)
                        if self.engine_3d.runtime_fallback_reasons:
                            for reason in self.engine_3d.runtime_fallback_reasons:
                                self._append_fallback_reason(reason)
                            self.telemetry["depth_backend"] = maps.depth_backend
                            self.telemetry["neural_3d_active"] = bool(maps.neural_3d_active)
                            self.telemetry["neural_3d_fallback_reason"] = "; ".join(
                                self.engine_3d.fallback_reasons
                            )
                    except Exception as exc:
                        self._record_finishing_fallback("SmartCinema3DEngine", exc)
                        self.engine_3d = None
                        self.telemetry["depth_backend"] = "analytic_v1"
                        self.telemetry["neural_3d_active"] = False
                        self.telemetry["neural_3d_fallback_reason"] = str(
                            self.telemetry.get("finishing_fallback_reason") or exc
                        )
                        maps = None
                latest_scene_3d["maps"] = maps
                try:
                    smart_out = apply_level1_scene_intelligence(
                        bchw,
                        cfg,
                        scene_3d=maps,
                        auto_color=self.auto_color,
                        **params,
                    )
                except Exception as exc:
                    self._record_finishing_fallback("Level1SceneIntelligence", exc)
                    smart_out = bchw.to(dtype=torch.float32)
                smart_out = torch.nan_to_num(
                    smart_out.to(dtype=torch.float32), nan=0.0, posinf=1.0, neginf=0.0
                ).clamp(0.0, 1.0)
                if maps is not None and maps.auto_color_lut_name:
                    self.telemetry["auto_color_lut"] = maps.auto_color_lut_name
                return smart_out.permute(0, 2, 3, 1).contiguous() if channels_last else smart_out

            def emit() -> torch.Tensor:
                window = list(past) + [(params, cut) for _, params, cut in pending]
                estimates, cuts = zip(*window, strict=True)
                stable = stabilizer.stabilize(torch.cat(estimates), cuts=torch.cat(cuts))
                frame, params, cut = pending.popleft()
                current = stable[len(past) : len(past) + 1]
                past.append((params, cut))
                overrides: dict[str, torch.Tensor] = {}
                col = 0
                if stabilize_veil:
                    overrides["stabilized_veil"] = current[:, col : col + 1]
                    col += 1
                if stabilize_skin:
                    overrides["stabilized_gains"] = current[:, col : col + 3]
                    col += 3
                if stabilize_ac:
                    overrides["stabilized_auto_color_stats"] = current[:, col : col + 4]
                return render(frame.to(device=device), **overrides)

            for chunk in frames_iter:
                if chunk.shape[0] == 0:
                    continue
                _validate_not_bf16(chunk, "frames")
                for sub in chunk.split(batch_limit):
                    if not (stabilize_veil or stabilize_skin or stabilize_ac):
                        yield render(sub)
                        continue
                    device = sub.device
                    batch = sub.permute(0, 3, 1, 2) if channels_last else sub
                    estimates = []
                    if stabilize_veil:
                        estimates.append(dehazer.estimate_frame_veil(batch))
                    if stabilize_skin:
                        estimates.append(
                            apply_skin_recovery_cat16(
                                batch, skin_recovery=cfg.skin_recovery, _estimate_only=True
                            )
                        )
                    if stabilize_ac:
                        estimates.append(self.auto_color.extract_frame_stats(batch))
                    compact = torch.cat(estimates, dim=1).cpu()
                    thumbnails = F.adaptive_avg_pool2d(batch.float(), (16, 16)).cpu()
                    # Hold lookahead on host so it does not accumulate full CUDA frames.
                    for frame, params, thumbnail in zip(sub.cpu(), compact, thumbnails, strict=True):
                        cut = previous is not None and bool(
                            (thumbnail - previous).abs().mean() >= stabilizer.cut_mad_thresh
                        )
                        previous = thumbnail
                        pending.append((frame.unsqueeze(0), params.unsqueeze(0), torch.tensor([cut])))
                        if len(pending) > context:
                            yield emit()
            while pending:
                yield emit()

        yield from iter_cinema_finish_stream(
            _level1_stage(),
            cfg,
            channels_last=channels_last,
            trim_left=trim_left,
            trim_right=trim_right,
            frame_index_offset=frame_index_offset,
            neural_detail_fn=neural_fn,
            lut_override=self.lut_override,
        )


@torch.no_grad()
def preview_smart_single_frame(
    frame_chw: torch.Tensor,
    cfg: SmartCinemaConfig,
    *,
    return_debug_mask: bool = False,
    frame_idx: int = 0,
    span_refiner: Span2xDetailRefiner | None = None,
    lut_override: CubeLUT3D | None = None,
    scene_3d: Scene3DMaps | None = None,
    engine_3d: SmartCinema3DEngine | None = None,
    telemetry_out: dict[str, Any] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Single-frame preview combining ADR-09 Level 1/2/3 + ADR-08 grading/grain for local A/B Viewer."""
    _validate_not_bf16(frame_chw, "frame_chw")
    if telemetry_out is not None:
        telemetry_out["intelligence_level"] = cfg.intelligence_level
        telemetry_out["depth_backend"] = "off" if cfg.intelligence_level == "off" else "analytic_v1"

    if cfg.bypass and not return_debug_mask:
        return frame_chw

    squeeze_b = frame_chw.ndim == 3
    bchw = frame_chw.unsqueeze(0) if squeeze_b else frame_chw

    maps = scene_3d
    if (
        maps is None
        and not cfg.bypass
        and cfg.intelligence_level in ("neural_3d_v2", "span_ultra")
        and engine_3d is not None
    ):
        try:
            maps = engine_3d.infer_scene_maps(bchw)
            if engine_3d.runtime_fallback_reasons and telemetry_out is not None:
                telemetry_out["finishing_fallback_reason"] = "\n---\n".join(
                    engine_3d.runtime_fallback_reasons
                )
        except Exception as exc:
            tb = traceback.format_exc()
            print(
                f"[ADR-09 SHIELD] Preview 3D fallo; degradando a Nivel 1 Analitico: {type(exc).__name__}: {exc}\n{tb}",
                flush=True,
            )
            if torch.cuda.is_available():
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()
            if telemetry_out is not None:
                telemetry_out["finishing_fallback_reason"] = f"[Preview3D] {type(exc).__name__}: {exc}\n{tb}".strip()
            maps = None

    if maps is not None and telemetry_out is not None:
        telemetry_out["depth_backend"] = maps.depth_backend
        telemetry_out["neural_3d_active"] = maps.neural_3d_active

    if not cfg.bypass and cfg.intelligence_level != "off":
        x_l1 = apply_level1_scene_intelligence(bchw, cfg, scene_3d=maps)
    else:
        x_l1 = bchw.to(dtype=torch.float32).clamp(0.0, 1.0)

    neural_fn: Any = None
    if not cfg.bypass and cfg.intelligence_level == "span_ultra":
        ref = span_refiner or Span2xDetailRefiner.get_cached(
            cfg.span_weights_path,
            device=x_l1.device,
            tile_size=cfg.span_tile_size,
            tile_overlap=cfg.span_tile_overlap,
        )
        if ref.available:
            if maps is not None and (maps.subject_matte_hr is not None or maps.face_mask_hr is not None):
                def _masked_preview_span(t_bchw: torch.Tensor) -> torch.Tensor:
                    up = ref.infer_tiled_2x_downscaled(t_bchw)
                    mod = torch.ones(
                        (t_bchw.shape[0], 1, t_bchw.shape[2], t_bchw.shape[3]),
                        dtype=torch.float32,
                        device=t_bchw.device,
                    )
                    if maps.subject_matte_hr is not None:
                        sm = maps.subject_matte_hr[: t_bchw.shape[0]].to(device=t_bchw.device, dtype=torch.float32)
                        if sm.shape[2:] != t_bchw.shape[2:]:
                            sm = F.interpolate(sm, size=t_bchw.shape[2:], mode="bilinear", align_corners=False)
                        mod = mod * (0.30 + 0.70 * sm[:, :1].clamp(0.0, 1.0))
                    if maps.face_mask_hr is not None and cfg.face_span_attenuation > 0.0:
                        fm = maps.face_mask_hr[: t_bchw.shape[0]].to(device=t_bchw.device, dtype=torch.float32)
                        if fm.shape[2:] != t_bchw.shape[2:]:
                            fm = F.interpolate(fm, size=t_bchw.shape[2:], mode="bilinear", align_corners=False)
                        mod = mod * (1.0 - float(cfg.face_span_attenuation) * fm[:, :1].clamp(0.0, 1.0))
                    return (t_bchw + mod * (up - t_bchw)).clamp(0.0, 1.0)

                neural_fn = _masked_preview_span
            else:
                neural_fn = ref

    if return_debug_mask and cfg.bypass:
        mask = compute_dual_detail_mask(x_l1, cfg)
        dbg = render_dual_mask_false_color(mask[0], base_chw=x_l1[0])
        return (frame_chw, dbg) if squeeze_b else (frame_chw, dbg.unsqueeze(0))

    in_chw = x_l1.squeeze(0) if squeeze_b else x_l1
    return preview_single_frame(
        in_chw,
        cfg,
        return_debug_mask=return_debug_mask,
        frame_idx=frame_idx,
        neural_detail_fn=neural_fn,
        lut_override=lut_override,
    )


__all__ = [
    "CinemaFinishPipeline",
    "DEFAULT_SPAN_WEIGHTS_PATH",
    "DepthGuidedConcertDehazer",
    "EditorialTemporalStabilizer",
    "IntelligenceLevel",
    "SPAN_REPO_ID",
    "SPAN_WEIGHTS_FILENAME",
    "SMART_STUDIO_PRESET_DEFAULTS",
    "SmartCinemaConfig",
    "SmartCinemaPipeline",
    "Span2xDetailRefiner",
    "Span2xNet",
    "apply_depth_sculpt_3d",
    "apply_level1_scene_intelligence",
    "apply_skin_recovery_cat16",
    "list_smart_studio_presets",
    "preview_smart_single_frame",
    "resolve_smart_cinema_config",
    "scale_smart_config_for_resolution",
]
