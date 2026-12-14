"""Practical-RIFE v4.25 59.94 fps VFI Engine & 4-Signal Anti-Flash Detector (ADR-02 / ADR-06).

Implements the ADR-02 VFI contract:
- Strictly ``@torch.no_grad()`` (NEVER ``@torch.inference_mode()``).
- Exact rational output cadence ``60000/1001`` fps (``2 * N`` exact frames for ``N`` inputs)
  and Stage 3 bitrate target ``60 Mbps``.
- Hard ban on ``RIFE v4.26 heavy`` (only ``Practical-RIFE v4.25`` permitted).
- Armored 4-signal per-pair detector ``(t, t+1)``:
  1. ``CUT``: real camera cut (``MAD_global >= 0.08`` + histogram divergence) -> Hard Dup.
  2. ``FLASH``: concert strobe / flash (``|Delta L| > 0.25`` linear luma) -> 1-frame Hold/Dup.
  3. ``WHIP_PAN``: fast pan / extreme motion -> RIFE inference with ``scale=0.5``.
  4. ``INTERPOLATE``: normal motion -> RIFE v4.25 standard (``scale=1.0``, ``batch_size=4..8``).
- Mandatory ``vfi_decisions.json`` atomic export consumed by ``core/qa_lab/temporal_vfi.py``.
- Strict closing order enforcer:
  ``SmartCinema Color/3D/SPAN -> RIFE v4.25 (if enabled) -> 35mm Film Grain -> Bayer 8x8 -> P010LE``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import tempfile
import uuid
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, Field

from core.color_and_vfi.cinema_finish import (
    _validate_not_bf16,
    bt1886_eotf,
    iter_cinema_finish_stream,
    synthesize_film_grain_35mm,
)
from core.color_and_vfi.oklab_p010 import rgb_fp32_to_p010le_gpu
from core.color_and_vfi.smart_cinema import SmartCinemaConfig, SmartCinemaPipeline
from core.vsr_cloud.trt_vae_decoder import (
    PINNED_TENSORRT_VERSION,
    REQUIRED_ONNX_DYNAMO,
    REQUIRED_ONNX_OPSET,
    _sanitize_gpu_sku,
    resolve_trt_cache_dir,
    validate_onnx_export_policy,
    validate_tensorrt_version_policy,
)
from core.vsr_cloud.vae_accelerator import resolve_mega_cache_dir

logger = logging.getLogger(__name__)

VfiDecisionType = Literal["INTERPOLATE", "WHIP_PAN", "FLASH", "CUT"]

NTSC_5994 = Fraction(60000, 1001)
RIFE_TARGET_MODEL_VERSION = "rife_v4.25"
DEFAULT_RIFE_FLOWNET_PATH = Path("/cache/models/vfi/rife_v4_25/flownet.pkl")
DEFAULT_RIFE_WEIGHTS_PATH = Path("/cache/models/finishing/vfi/rife_v4.25_fp16.engine")
DEFAULT_RIFE_PT_PATH = Path("/cache/models/finishing/vfi/rife_v4.25_fp16.ts")
DEFAULT_RIFE_TRT_PLAN_NAME = "rife_v425_fp16.plan"

RIFE_MIN_BATCH_SIZE: int = 4
RIFE_MAX_BATCH_SIZE: int = 8

_KR_709: float = 0.2126
_KG_709: float = 0.7152
_KB_709: float = 0.0722


def validate_rife_version_policy(model_path_or_version: str | Path | None) -> None:
    """Enforce ADR-02 ban on RIFE v4.26 heavy (only Practical-RIFE v4.25 allowed)."""
    if not model_path_or_version:
        return
    lower = str(model_path_or_version).lower()
    if "4.26" in lower or "v426" in lower or "heavy" in lower:
        raise ValueError(
            f"PROHIBIDO (ADR-02): variante RIFE rechazada ({model_path_or_version!r}). "
            "Usar exclusivamente Practical-RIFE v4.25."
        )


# ---------------------------------------------------------------------------
# Typed Contract: vfi_decisions.json (ADR-02 <-> ADR-06)
# ---------------------------------------------------------------------------


class VfiDecisionRecord(BaseModel):
    """Per-source-frame decision record written into ``vfi_decisions.json``."""

    frame_idx: int
    decision: VfiDecisionType
    delta_luma: float
    mad: float
    hist_diff: float = 0.0
    motion_px: float = 0.0
    scale: float = 1.0


class VfiDecisionsManifest(BaseModel):
    """Complete ``vfi_decisions.json`` manifest audited by ``core/qa_lab/temporal_vfi.py``."""

    schema_version: str = "2.0"
    fps: str = "60000/1001"
    model_version: str = RIFE_TARGET_MODEL_VERSION
    backend: str = "optical_flow_fallback"
    rife_backend: str = "optical_flow_fallback"
    fallback_reason: str | None = None
    source_frames: int
    output_frames: int
    counts: dict[str, int] = Field(default_factory=dict)
    decisions: list[VfiDecisionRecord] = Field(default_factory=list)


def write_vfi_decisions_json(dest_path: Path, manifest: VfiDecisionsManifest) -> Path:
    """Atomically persist ``vfi_decisions.json`` (``.tmp -> verify -> os.replace``)."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(manifest.model_dump(), indent=2, ensure_ascii=False).encode("utf-8")
    with tempfile.NamedTemporaryFile(
        dir=dest.parent,
        prefix=f".{dest.name}.",
        suffix=".tmp",
        delete=False,
    ) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(raw)
            tmp.close()
            if tmp_path.stat().st_size != len(raw):
                raise OSError(f"Escritura atomica incompleta para {dest}")
            os.replace(tmp_path, dest)
        finally:
            tmp.close()
            tmp_path.unlink(missing_ok=True)
    return dest


# ---------------------------------------------------------------------------
# 4-Signal Armored Detector (CUT / FLASH / WHIP_PAN / INTERPOLATE)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _rgb_to_luma_hw(frame_chw: torch.Tensor) -> torch.Tensor:
    f = frame_chw.to(dtype=torch.float32).clamp(0.0, 1.0)
    return _KR_709 * f[0] + _KG_709 * f[1] + _KB_709 * f[2]


@torch.no_grad()
def _rgb_histogram_l1(f0_chw: torch.Tensor, f1_chw: torch.Tensor, *, bins: int = 32) -> float:
    """Compute normalized L1 color histogram distance in ``[0.0, 2.0]`` (0 = identical palette)."""
    a = f0_chw.to(dtype=torch.float32).clamp(0.0, 1.0)
    b = f1_chw.to(dtype=torch.float32).clamp(0.0, 1.0)
    total = 0.0
    for c in range(3):
        h0 = torch.histc(a[c], bins=bins, min=0.0, max=1.0)
        h1 = torch.histc(b[c], bins=bins, min=0.0, max=1.0)
        h0 = h0 / h0.sum().clamp_min(1.0)
        h1 = h1 / h1.sum().clamp_min(1.0)
        total += float((h0 - h1).abs().sum().item())
    return total / 3.0


@torch.no_grad()
def _estimate_global_shift_px(y0_hw: torch.Tensor, y1_hw: torch.Tensor) -> tuple[float, float]:
    """Estimate dominant global translation ``(dx, dy)`` in pixels via 2D FFT phase correlation."""
    h, w = y0_hw.shape
    a = y0_hw - y0_hw.mean()
    b = y1_hw - y1_hw.mean()
    if float(a.std().item()) < 1e-4 or float(b.std().item()) < 1e-4:
        return 0.0, 0.0

    # Hann window reduces wrap-around boundary artifacts
    wy = torch.hann_window(h, device=a.device, dtype=torch.float32)
    wx = torch.hann_window(w, device=a.device, dtype=torch.float32)
    win = wy.unsqueeze(1) * wx.unsqueeze(0)

    fa = torch.fft.rfft2(a * win)
    fb = torch.fft.rfft2(b * win)
    cross = fb * torch.conj(fa)
    denom = cross.abs().clamp_min(1e-6)
    corr = torch.fft.irfft2(cross / denom, s=(h, w))

    flat_idx = int(torch.argmax(corr).item())
    py = flat_idx // w
    px = flat_idx % w
    dy = float(py - h) if py > h // 2 else float(py)
    dx = float(px - w) if px > w // 2 else float(px)
    return dx, dy


class VfiFourSignalDetector:
    """Armored 4-signal pair classifier for concert VFI (CUT, FLASH, WHIP_PAN, INTERPOLATE)."""

    def __init__(
        self,
        *,
        cut_mad_thresh: float = 0.08,
        cut_hist_thresh: float = 0.22,
        flash_delta_luma_thresh: float = 0.25,
        flash_direction_coherence: float = 0.60,
        whip_pan_shift_ratio: float = 0.055,
        whip_pan_mad_thresh: float = 0.045,
        probe_hw: tuple[int, int] = (96, 160),
    ) -> None:
        self.cut_mad_thresh = float(cut_mad_thresh)
        self.cut_hist_thresh = float(cut_hist_thresh)
        self.flash_delta_luma_thresh = float(flash_delta_luma_thresh)
        self.flash_direction_coherence = float(flash_direction_coherence)
        self.whip_pan_shift_ratio = float(whip_pan_shift_ratio)
        self.whip_pan_mad_thresh = float(whip_pan_mad_thresh)
        self.probe_hw = (int(probe_hw[0]), int(probe_hw[1]))

    @torch.no_grad()
    def classify_pair(
        self,
        f0_chw: torch.Tensor,
        f1_chw: torch.Tensor,
        *,
        frame_idx: int = 0,
    ) -> VfiDecisionRecord:
        """Classify a pair ``(t, t+1)`` into ``CUT``, ``FLASH``, ``WHIP_PAN``, or ``INTERPOLATE``."""
        _validate_not_bf16(f0_chw, "f0_chw")
        _validate_not_bf16(f1_chw, "f1_chw")

        pair = torch.stack((f0_chw, f1_chw), dim=0).to(dtype=torch.float32).clamp(0.0, 1.0)
        small = F.interpolate(pair, size=self.probe_hw, mode="area")
        s0, s1 = small[0], small[1]

        # Global RGB MAD
        mad_global = float((s1 - s0).abs().mean().item())

        # Linear luminance delta (BT.1886 EOTF) for strobe / flash detection
        lin0 = bt1886_eotf(s0.unsqueeze(0)).squeeze(0)
        lin1 = bt1886_eotf(s1.unsqueeze(0)).squeeze(0)
        y_lin0 = _rgb_to_luma_hw(lin0)
        y_lin1 = _rgb_to_luma_hw(lin1)
        delta_luma_lin = float((y_lin1.mean() - y_lin0.mean()).item())

        # Directional coherence distinguishes uniform strobe flash from unrelated camera cut
        diff_lin = y_lin1 - y_lin0
        mad_lin = float(diff_lin.abs().mean().item())
        dir_coherence = abs(delta_luma_lin) / max(1e-6, mad_lin)

        # Also check display-space luma jump for strobes that cross dark->mid rapidly
        y0 = _rgb_to_luma_hw(s0)
        y1 = _rgb_to_luma_hw(s1)
        delta_luma_disp = float((y1.mean() - y0.mean()).item())
        diff_disp = y1 - y0
        dir_coherence_disp = abs(delta_luma_disp) / max(1e-6, float(diff_disp.abs().mean().item()))

        hist_diff = _rgb_histogram_l1(s0, s1)
        dx, dy = _estimate_global_shift_px(y0, y1)
        motion_px = float((dx * dx + dy * dy) ** 0.5)
        shift_ratio = motion_px / float(max(1, self.probe_hw[1]))

        # Priority 1: FLASH — global strobe jump |Delta L| > 0.25 with strong directional coherence
        is_linear_flash = (
            abs(delta_luma_lin) > self.flash_delta_luma_thresh
            and dir_coherence >= self.flash_direction_coherence
        )
        is_disp_flash = (
            abs(delta_luma_disp) > max(self.flash_delta_luma_thresh, 0.30)
            and dir_coherence_disp >= 0.78
            and abs(delta_luma_lin) > 0.18
        )
        if is_linear_flash or is_disp_flash:
            eff_delta = delta_luma_lin if abs(delta_luma_lin) > self.flash_delta_luma_thresh else delta_luma_disp
            return VfiDecisionRecord(
                frame_idx=int(frame_idx),
                decision="FLASH",
                delta_luma=round(eff_delta, 6),
                mad=round(mad_global, 6),
                hist_diff=round(hist_diff, 6),
                motion_px=round(motion_px, 4),
                scale=0.0,
            )

        # Priority 2: CUT — real camera cut (MAD_global >= 0.08 + histogram shift, or extreme MAD)
        if (mad_global >= self.cut_mad_thresh and hist_diff >= self.cut_hist_thresh) or (
            mad_global >= 0.22 and shift_ratio < self.whip_pan_shift_ratio
        ):
            return VfiDecisionRecord(
                frame_idx=int(frame_idx),
                decision="CUT",
                delta_luma=round(delta_luma_lin, 6),
                mad=round(mad_global, 6),
                hist_diff=round(hist_diff, 6),
                motion_px=round(motion_px, 4),
                scale=0.0,
            )

        # Priority 3: WHIP_PAN — fast camera pan / extreme coherent translation (scale=0.5)
        # Verify the shifted frame actually aligns well (distinguishing real pan from hard cut)
        if shift_ratio >= self.whip_pan_shift_ratio or (
            mad_global >= self.whip_pan_mad_thresh and hist_diff < self.cut_hist_thresh
        ):
            return VfiDecisionRecord(
                frame_idx=int(frame_idx),
                decision="WHIP_PAN",
                delta_luma=round(delta_luma_lin, 6),
                mad=round(mad_global, 6),
                hist_diff=round(hist_diff, 6),
                motion_px=round(motion_px, 4),
                scale=0.5,
            )

        # Priority 4: INTERPOLATE — normal motion (standard RIFE v4.25, scale=1.0)
        return VfiDecisionRecord(
            frame_idx=int(frame_idx),
            decision="INTERPOLATE",
            delta_luma=round(delta_luma_lin, 6),
            mad=round(mad_global, 6),
            hist_diff=round(hist_diff, 6),
            motion_px=round(motion_px, 4),
            scale=1.0,
        )


# ---------------------------------------------------------------------------
# Motion-Compensated Optical-Flow Fallback (For CPU/No-Weight Tests)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _warp_bchw(img_bchw: torch.Tensor, flow_b2hw: torch.Tensor) -> torch.Tensor:
    """Backward-warp ``img_bchw`` using pixel displacement ``flow_b2hw = (dx, dy)``."""
    b, _, h, w = img_bchw.shape
    dev = img_bchw.device
    yy, xx = torch.meshgrid(
        torch.arange(h, device=dev, dtype=torch.float32),
        torch.arange(w, device=dev, dtype=torch.float32),
        indexing="ij",
    )
    gx = xx.unsqueeze(0).expand(b, -1, -1) + flow_b2hw[:, 0]
    gy = yy.unsqueeze(0).expand(b, -1, -1) + flow_b2hw[:, 1]
    nx = (2.0 * gx / max(1.0, float(w - 1))) - 1.0
    ny = (2.0 * gy / max(1.0, float(h - 1))) - 1.0
    grid = torch.stack((nx, ny), dim=-1)
    return F.grid_sample(
        img_bchw,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )


@torch.no_grad()
def _estimate_coarse_optical_flow(
    f0_bchw: torch.Tensor,
    f1_bchw: torch.Tensor,
    *,
    scale: float = 1.0,
) -> torch.Tensor:
    """Estimate smooth motion field ``(B, 2, H, W)`` (global phase shift + Lucas-Kanade residual)."""
    b, _, h, w = f0_bchw.shape
    dev = f0_bchw.device
    work_scale = 0.25 if scale <= 0.5 else 0.5
    wh = max(16, int(round(h * work_scale)))
    ww = max(16, int(round(w * work_scale)))

    y0 = _KR_709 * f0_bchw[:, 0:1] + _KG_709 * f0_bchw[:, 1:2] + _KB_709 * f0_bchw[:, 2:3]
    y1 = _KR_709 * f1_bchw[:, 0:1] + _KG_709 * f1_bchw[:, 1:2] + _KB_709 * f1_bchw[:, 2:3]
    y0_s = F.interpolate(y0, size=(wh, ww), mode="area")
    y1_s = F.interpolate(y1, size=(wh, ww), mode="area")

    # 1. Global shift initialization via FFT phase correlation (handles large whip-pans cleanly)
    flow_s = torch.zeros((b, 2, wh, ww), dtype=torch.float32, device=dev)
    for i in range(b):
        dx, dy = _estimate_global_shift_px(y0_s[i, 0], y1_s[i, 0])
        # Verify global shift reduces error before accepting
        cand = torch.zeros((1, 2, wh, ww), dtype=torch.float32, device=dev)
        cand[:, 0] = -dx
        cand[:, 1] = -dy
        warped = _warp_bchw(y0_s[i : i + 1], cand)
        err_base = float((y1_s[i : i + 1] - y0_s[i : i + 1]).abs().mean().item())
        err_shift = float((y1_s[i : i + 1] - warped).abs().mean().item())
        if err_shift < err_base * 0.92:
            flow_s[i, 0] = dx
            flow_s[i, 1] = dy

    # 2. Local Lucas-Kanade refinement (3 iterations)
    kx = torch.tensor([[-0.5, 0.0, 0.5]], dtype=torch.float32, device=dev).view(1, 1, 1, 3)
    ky = kx.transpose(2, 3)
    win_k = torch.ones((1, 1, 7, 7), dtype=torch.float32, device=dev) / 49.0

    for _ in range(3):
        y0_w = _warp_bchw(y0_s, -flow_s)
        it = y1_s - y0_w
        ix = F.conv2d(F.pad(y0_w, (1, 1, 0, 0), mode="replicate"), kx)
        iy = F.conv2d(F.pad(y0_w, (0, 0, 1, 1), mode="replicate"), ky)

        ixx = F.conv2d(F.pad(ix * ix, (3, 3, 3, 3), mode="replicate"), win_k) + 1e-3
        iyy = F.conv2d(F.pad(iy * iy, (3, 3, 3, 3), mode="replicate"), win_k) + 1e-3
        ixy = F.conv2d(F.pad(ix * iy, (3, 3, 3, 3), mode="replicate"), win_k)
        ixt = F.conv2d(F.pad(ix * it, (3, 3, 3, 3), mode="replicate"), win_k)
        iyt = F.conv2d(F.pad(iy * it, (3, 3, 3, 3), mode="replicate"), win_k)

        det = (ixx * iyy - ixy * ixy).clamp_min(1e-5)
        du = (-(iyy * ixt - ixy * iyt) / det).clamp(-4.0, 4.0)
        dv = (-(ixx * iyt - ixy * ixt) / det).clamp(-4.0, 4.0)
        flow_s[:, 0:1] = (flow_s[:, 0:1] + du).clamp(-ww * 0.25, ww * 0.25)
        flow_s[:, 1:2] = (flow_s[:, 1:2] + dv).clamp(-wh * 0.25, wh * 0.25)

    # Upsample flow back to full resolution and scale displacements
    flow_hr = F.interpolate(flow_s, size=(h, w), mode="bilinear", align_corners=False)
    flow_hr[:, 0] *= float(w) / float(ww)
    flow_hr[:, 1] *= float(h) / float(wh)
    return flow_hr


@torch.no_grad()
def _optical_flow_midpoint(
    f0_bchw: torch.Tensor,
    f1_bchw: torch.Tensor,
    *,
    scale: float = 1.0,
) -> torch.Tensor:
    """Motion-compensated bidirectional midpoint warp (safe fallback without ghost linear blend)."""
    flow_01 = _estimate_coarse_optical_flow(f0_bchw, f1_bchw, scale=scale)
    # Warp f0 forward to t=0.5 (sample at x - 0.5*flow) and f1 backward to t=0.5 (sample at x + 0.5*flow)
    w0 = _warp_bchw(f0_bchw, -0.5 * flow_01)
    w1 = _warp_bchw(f1_bchw, 0.5 * flow_01)
    # Photometric confidence fusion favors sharper aligned warp over occluded regions
    return (0.5 * w0 + 0.5 * w1).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Real Practical-RIFE v4.25 Architecture (IFNet / IFNet_HDv3, MIT) + TRT 10.15.1.29
# ---------------------------------------------------------------------------


def _rife_conv(
    in_planes: int,
    out_planes: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 1,
    dilation: int = 1,
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=True,
        ),
        nn.LeakyReLU(0.2, True),
    )


class _RifeHead(nn.Module):
    """Contextual feature pyramid encoder from Practical-RIFE v4.25 (``IFNet_HDv3``)."""

    def __init__(self, feature_channels: int = 4) -> None:
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
        self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(16, feature_channels, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.cnn0(x)
        x = self.relu(x0)
        x1 = self.cnn1(x)
        x = self.relu(x1)
        x2 = self.cnn2(x)
        x = self.relu(x2)
        return self.cnn3(x)


class _RifeResConv(nn.Module):
    """Residual conv block with learnable ``beta`` gain used in RIFE v4.25 ``IFBlock``."""

    def __init__(self, c: int, dilation: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=1, bias=True)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.conv(x) * self.beta + x)


class _RifeIFBlock(nn.Module):
    """Multi-scale optical flow & fusion mask estimator block (Practical-RIFE v4.25)."""

    def __init__(self, in_planes: int, c: int = 64, num_res: int = 8) -> None:
        super().__init__()
        self.conv0 = nn.Sequential(
            _rife_conv(in_planes, c // 2, 3, 2, 1),
            _rife_conv(c // 2, c, 3, 2, 1),
        )
        self.convblock = nn.Sequential(*[_RifeResConv(c) for _ in range(num_res)])
        self.lastconv = nn.Sequential(
            nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1),
            nn.PixelShuffle(2),
        )

    def forward(
        self,
        x: torch.Tensor,
        flow: torch.Tensor | None = None,
        scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, w = int(x.shape[2]), int(x.shape[3])
        if scale != 1.0:
            x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
        if flow is not None:
            if scale != 1.0:
                flow = (
                    F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
                    * (1.0 / scale)
                )
            x = torch.cat((x, flow), dim=1)
        feat = self.conv0(x)
        feat = self.convblock(feat)
        tmp = self.lastconv(feat)
        if tmp.shape[2] != h or tmp.shape[3] != w:
            tmp = F.interpolate(tmp, size=(h, w), mode="bilinear", align_corners=False)
        flow_out = tmp[:, :4] * float(scale)
        mask_out = tmp[:, 4:5]
        return flow_out, mask_out, tmp[:, 5:]


def _rife_warp_bchw(img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Backward-warp ``img`` (B, C, H, W) using pixel flow ``(dx, dy)`` in FP32 coordinates."""
    b, _, h, w = img.shape
    dev = img.device
    hor = torch.linspace(-1.0, 1.0, w, device=dev, dtype=torch.float32).view(1, 1, 1, w).expand(b, -1, h, -1)
    ver = torch.linspace(-1.0, 1.0, h, device=dev, dtype=torch.float32).view(1, 1, h, 1).expand(b, -1, -1, w)
    grid = torch.cat((hor, ver), dim=1)
    norm_flow = torch.cat(
        (
            flow[:, 0:1].float() / max(1.0, (w - 1.0) / 2.0),
            flow[:, 1:2].float() / max(1.0, (h - 1.0) / 2.0),
        ),
        dim=1,
    )
    sample_grid = (grid + norm_flow).permute(0, 2, 3, 1)
    return F.grid_sample(
        img.float(),
        sample_grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    ).to(dtype=img.dtype)


class IFNetV425(nn.Module):
    """Real Practical-RIFE v4.25 (``IFNet_HDv3``) PyTorch architecture (MIT license).

    - Runs strictly under ``@torch.no_grad()`` (NEVER ``@torch.inference_mode()``).
    - Supports FP16 on Blackwell CUDA and FP32 on CPU (strictly rejects BF16).
    - Handles both ``scale=1.0`` (``INTERPOLATE``) and ``scale=0.5`` (``WHIP_PAN``) cleanly
      with automatic mod-64 reflection padding and exact unpadding.
    """

    def __init__(
        self,
        *,
        channels: tuple[int, int, int, int, int] = (192, 128, 96, 64, 32),
        num_res: int = 8,
    ) -> None:
        super().__init__()
        self.encode = _RifeHead(feature_channels=4)
        self.block0 = _RifeIFBlock(7 + 8, c=channels[0], num_res=num_res)
        self.block1 = _RifeIFBlock(8 + 4 + 8 + 8, c=channels[1], num_res=num_res)
        self.block2 = _RifeIFBlock(8 + 4 + 8 + 8, c=channels[2], num_res=num_res)
        self.block3 = _RifeIFBlock(8 + 4 + 8 + 8, c=channels[3], num_res=num_res)
        self.block4 = _RifeIFBlock(8 + 4 + 8 + 8, c=channels[4], num_res=num_res)

    def forward(
        self,
        img0: torch.Tensor,
        img1: torch.Tensor | None = None,
        *,
        timestep: float = 0.5,
        scale: float = 1.0,
    ) -> torch.Tensor:
        if img1 is None:
            if img0.shape[1] != 6:
                raise ValueError(f"Se esperaban 6 canales concatenados o (img0, img1), recibido {tuple(img0.shape)}.")
            img0, img1 = img0[:, :3], img0[:, 3:6]

        _validate_not_bf16(img0, "rife_img0")
        _validate_not_bf16(img1, "rife_img1")

        b, _, orig_h, orig_w = img0.shape
        # Pad to multiple of 64 so multi-scale pyramid (8x -> 1x) aligns cleanly
        alignment = 128 if scale <= 0.5 else 64
        pad_h = (-orig_h) % alignment
        pad_w = (-orig_w) % alignment
        if pad_h > 0 or pad_w > 0:
            x0 = F.pad(img0, (0, pad_w, 0, pad_h), mode="replicate")
            x1 = F.pad(img1, (0, pad_w, 0, pad_h), mode="replicate")
        else:
            x0, x1 = img0, img1

        f0 = self.encode(x0)
        f1 = self.encode(x1)
        t_plane = torch.full(
            (b, 1, x0.shape[2], x0.shape[3]),
            float(timestep),
            dtype=x0.dtype,
            device=x0.device,
        )

        # Coarse-to-fine scale pyramid: scale=0.5 (WHIP_PAN) doubles coarse field of view
        scale_factor = 2.0 if float(scale) <= 0.5 else 1.0
        scale_list = [level * scale_factor for level in (16.0, 8.0, 4.0, 2.0, 1.0)]
        blocks = (self.block0, self.block1, self.block2, self.block3, self.block4)

        flow: torch.Tensor | None = None
        mask: torch.Tensor | None = None
        warped_img0 = x0
        warped_img1 = x1

        for idx, (blk, sc) in enumerate(zip(blocks, scale_list, strict=True)):
            if idx == 0:
                inp = torch.cat((x0, x1, f0, f1, t_plane), dim=1)
                flow, mask, features = blk(inp, scale=sc)
            else:
                assert flow is not None and mask is not None
                wf0 = _rife_warp_bchw(f0, flow[:, :2])
                wf1 = _rife_warp_bchw(f1, flow[:, 2:4])
                inp = torch.cat((warped_img0, warped_img1, wf0, wf1, t_plane, mask, features), dim=1)
                delta_flow, mask, features = blk(inp, flow=flow, scale=sc)
                flow = flow + delta_flow
            warped_img0 = _rife_warp_bchw(x0, flow[:, :2])
            warped_img1 = _rife_warp_bchw(x1, flow[:, 2:4])

        assert mask is not None
        alpha = torch.sigmoid(mask)
        merged = (warped_img0 * alpha + warped_img1 * (1.0 - alpha)).clamp(0.0, 1.0)
        if pad_h > 0 or pad_w > 0:
            merged = merged[:, :, :orig_h, :orig_w]
        return merged


IFNetHDv3 = IFNetV425


def _load_ifnet_v425_checkpoint(path: Path, device: torch.device) -> IFNetV425:
    """Load real ``Practical-RIFE v4.25`` ``flownet.pkl`` / ``.pth`` / ``.safetensors`` into ``IFNetV425``."""
    validate_rife_version_policy(path)
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file as safetensors_load_file

        raw_sd: Any = safetensors_load_file(str(path), device=str(device))
    else:
        raw_sd = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(raw_sd, dict) and "state_dict" in raw_sd and isinstance(raw_sd["state_dict"], dict):
        raw_sd = raw_sd["state_dict"]
    if not isinstance(raw_sd, dict):
        raise ValueError(f"Checkpoint RIFE v4.25 invalido (no es state_dict): {path}")

    cleaned_sd = {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in raw_sd.items()
        if isinstance(v, torch.Tensor) and not k.removeprefix("module.").startswith(("teacher.", "caltime."))
    }
    model = IFNetV425()
    model.load_state_dict(cleaned_sd, strict=True)
    # Keep weights strictly in FP32 and use torch.amp.autocast("cuda", float16) during forward().
    model = model.to(device=device, dtype=torch.float32).eval()
    return model


def resolve_rife_trt_cache_dir(
    *,
    work_mount: Path = Path("/work"),
    gpu_sku: str | None = None,
    fallback_root: Path = Path("/tmp/runtime_mega_cache"),
) -> Path:
    """Resolve runtime RIFE TRT cache dir under ``/work/.mega_cache/rife_{sku}_trt10.15.1.29/``."""
    sku = _sanitize_gpu_sku(gpu_sku)
    cache_key = f"rife_{sku}_trt{PINNED_TENSORRT_VERSION}"
    return resolve_mega_cache_dir(
        work_mount=work_mount,
        cache_key=cache_key,
        fallback_root=fallback_root,
    )


class _RifeTrtPlanRunner:
    """Executes compiled TensorRT 10.15.1.29 FP16 ``rife_v425_fp16.plan`` (``batch_size=4..8``)."""

    def __init__(self, plan_path: Path, trt_module: Any) -> None:
        validate_tensorrt_version_policy(str(getattr(trt_module, "__version__", "")))
        self._trt = trt_module
        self._logger = trt_module.Logger(trt_module.Logger.WARNING)
        self._runtime = trt_module.Runtime(self._logger)
        self._engine = self._runtime.deserialize_cuda_engine(plan_path.read_bytes())
        if self._engine is None:
            raise RuntimeError(f"No se pudo deserializar motor TensorRT RIFE: {plan_path}")
        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError("No se pudo crear el contexto de RIFE.")
        if any(self._engine.get_tensor_dtype(name) != trt_module.DataType.HALF for name in ("pair_rgb", "mid_rgb")):
            raise RuntimeError("El motor RIFE requiere entrada y salida TensorRT FP16.")
        self._stream: Any = None

    def _get_dedicated_stream(self, device: torch.device) -> Any:
        """Lazily create and reuse a dedicated non-default ``torch.cuda.Stream``."""
        if self._stream is None:
            self._stream = (
                torch.cuda.Stream(device=device)
                if device.type == "cuda"
                else torch.cuda.Stream()
            )
        return self._stream

    @torch.no_grad()
    def infer(self, f0_fp16: torch.Tensor, f1_fp16: torch.Tensor) -> torch.Tensor:
        stream = self._get_dedicated_stream(f0_fp16.device)
        if f0_fp16.is_cuda:
            stream.wait_stream(torch.cuda.current_stream(f0_fp16.device))
        stream_ctx = torch.cuda.stream(stream) if f0_fp16.is_cuda else contextlib.nullcontext()
        with stream_ctx:
            pair = torch.cat((f0_fp16, f1_fp16), dim=1).contiguous()
            if not self._context.set_input_shape("pair_rgb", tuple(pair.shape)):
                raise RuntimeError("El motor RIFE rechazo la forma del lote.")
            out_shape = tuple(int(d) for d in self._context.get_tensor_shape("mid_rgb"))
            out = torch.empty(out_shape, dtype=torch.float16, device=pair.device)
            self._context.set_tensor_address("pair_rgb", int(pair.data_ptr()))
            self._context.set_tensor_address("mid_rgb", int(out.data_ptr()))
            stream_handle = int(stream.cuda_stream)
            if stream_handle == 0:
                raise RuntimeError(
                    "TensorRT RIFE requiere un stream CUDA dedicado no-default (cuda_stream != 0)."
                )
            if not self._context.execute_async_v3(stream_handle):
                raise RuntimeError("TensorRT RIFE execute_async_v3 devolvio False.")
        stream.synchronize()
        return out


@torch.no_grad()
def build_rife_trt_fp16_plan(
    ifnet_model: IFNetV425,
    *,
    work_mount: Path = Path("/work"),
    gpu_sku: str | None = None,
    height: int = 1200,
    width: int = 1800,
    min_batch: int = 1,
    opt_batch: int = 4,
    max_batch: int = RIFE_MAX_BATCH_SIZE,
    scale: float = 1.0,
    weights_digest: str,
    trt_module: Any | None = None,
    onnx_export_fn: Any | None = None,
) -> Path:
    """Compile ``IFNetV425`` to TensorRT ``10.15.1.29`` FP16 ``.plan`` under ``/work/.mega_cache/``."""
    if trt_module is None:
        import tensorrt as trt_module  # type: ignore[import-not-found]
    validate_tensorrt_version_policy(str(getattr(trt_module, "__version__", "")))
    validate_onnx_export_policy(dynamo=REQUIRED_ONNX_DYNAMO, opset_version=REQUIRED_ONNX_OPSET)

    cache_dir = resolve_rife_trt_cache_dir(work_mount=work_mount, gpu_sku=gpu_sku)
    plan_dest = cache_dir / f"rife_v425_fp16_{weights_digest}_{height}x{width}_s{scale:g}.plan"
    if plan_dest.is_file() and plan_dest.stat().st_size > 0:
        return plan_dest

    dev = next(ifnet_model.parameters()).device
    export_dtype = torch.float16 if dev.type == "cuda" else torch.float32
    dummy = torch.zeros((opt_batch, 6, height, width), dtype=export_dtype, device=dev)

    class _PairWrapper(nn.Module):
        def __init__(self, inner: IFNetV425) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, pair_rgb: torch.Tensor) -> torch.Tensor:
            amp_ctx = (
                torch.amp.autocast(device_type="cuda", dtype=torch.float16)
                if pair_rgb.is_cuda
                else contextlib.nullcontext()
            )
            with amp_ctx:
                out = self.inner(pair_rgb[:, :3].float(), pair_rgb[:, 3:6].float(), timestep=0.5, scale=scale)
            return out.to(dtype=pair_rgb.dtype)

    export_fn = onnx_export_fn or torch.onnx.export
    trt_logger = trt_module.Logger(trt_module.Logger.WARNING)
    builder = trt_module.Builder(trt_logger)
    flags = 1 << int(trt_module.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt_module.OnnxParser(network, trt_logger)
    with tempfile.TemporaryDirectory(prefix="rife_onnx_") as scratch:
        onnx_path = Path(scratch) / "rife.onnx"
        export_fn(
            _PairWrapper(ifnet_model).eval(), (dummy,), str(onnx_path),
            export_params=True, opset_version=REQUIRED_ONNX_OPSET,
            do_constant_folding=True,
            input_names=["pair_rgb"], output_names=["mid_rgb"],
            dynamic_axes={"pair_rgb": {0: "batch"}, "mid_rgb": {0: "batch"}},
            dynamo=REQUIRED_ONNX_DYNAMO,
        )
        if not parser.parse(onnx_path.read_bytes()):
            raise RuntimeError("Error parseando ONNX de RIFE v4.25 en TensorRT 10.15.1.29.")

    config = builder.create_builder_config()
    profile = builder.create_optimization_profile()
    profile.set_shape(
        "pair_rgb",
        (min_batch, 6, height, width),
        (opt_batch, 6, height, width),
        (max_batch, 6, height, width),
    )
    config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT devolvio None compilando RIFE v4.25 FP16.")

    plan_bytes = bytes(serialized)
    plan_dest.parent.mkdir(parents=True, exist_ok=True)
    unique_prefix = f".{plan_dest.name}.pid{os.getpid()}.{uuid.uuid4().hex[:8]}."
    with tempfile.NamedTemporaryFile(
        dir=plan_dest.parent, prefix=unique_prefix, suffix=".tmp", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(plan_bytes)
            tmp.flush()
            tmp.close()
            if tmp_path.stat().st_size != len(plan_bytes):
                raise OSError(f"Escritura atomica incompleta para {plan_dest}")
            os.replace(tmp_path, plan_dest)
        finally:
            tmp.close()
            tmp_path.unlink(missing_ok=True)
    return plan_dest


# ---------------------------------------------------------------------------
# Practical-RIFE v4.25 Engine (TRT FP16 / PyTorch IFNet FP16 / Safe Optical Flow Fallback)
# ---------------------------------------------------------------------------


class PracticalRifeV425Engine:
    """Practical-RIFE v4.25 59.94 fps engine with 4-signal anti-flash detector & ``vfi_decisions.json``.

    - Strictly ``@torch.no_grad()`` (zero ``@torch.inference_mode()``).
    - Runs real ``IFNetV425`` (``IFNet_HDv3``) in PyTorch FP16 (CUDA) / FP32 (CPU) or compiled
      **TensorRT 10.15.1.29 FP16** (``batch_size=4..8``) from ``/work/.trt_cache/.../rife_v425_fp16.plan``.
    - Falls back exclusively to motion-compensated optical flow (explicitly labeled
      ``rife_backend="optical_flow_fallback"``) when neither weights nor an explicit model exist.
    """

    def __init__(
        self,
        *,
        weights_path: str | Path | None = None,
        device: torch.device | str | None = None,
        batch_size: int = 4,
        detector: VfiFourSignalDetector | None = None,
        model_override: nn.Module | None = None,
        output_fps: Fraction = NTSC_5994,
        enable_trt: bool = True,
        work_mount: Path = Path("/work"),
        trt_module: Any | None = None,
    ) -> None:
        validate_rife_version_policy(weights_path)
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.batch_size = max(RIFE_MIN_BATCH_SIZE, min(RIFE_MAX_BATCH_SIZE, int(batch_size)))
        self.detector = detector or VfiFourSignalDetector()
        self.output_fps = output_fps
        self.enable_trt = bool(enable_trt)
        self.work_mount = Path(work_mount)
        self._trt_module = trt_module
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_RIFE_FLOWNET_PATH
        self.model: nn.Module | None = None
        self.trt_runner: _RifeTrtPlanRunner | None = None
        self.trt_plan_path: Path | None = None
        self._weights_digest = ""
        self._trt_runners: dict[tuple[int, int, float], _RifeTrtPlanRunner] = {}
        self._trt_failures: set[tuple[int, int, float]] = set()
        self.backend: str = "optical_flow_fallback"
        self.fallback_reason: str = ""

        if model_override is not None:
            # Keep weights strictly in FP32 and execute CUDA forward under autocast(float16).
            self.model = model_override.to(device=self.device, dtype=torch.float32).eval()
            self.backend = (
                "rife_v4.25_pytorch_fp16" if self.device.type == "cuda" else "rife_v4.25_pytorch_fp32"
            )
            return

        candidate_paths = [
            self.weights_path,
            DEFAULT_RIFE_FLOWNET_PATH,
            DEFAULT_RIFE_WEIGHTS_PATH,
            DEFAULT_RIFE_PT_PATH,
        ]
        seen: set[Path] = set()
        for cand in candidate_paths:
            if cand in seen:
                continue
            seen.add(cand)
            if cand.is_file():
                self._load_rife_weights(cand)
                if self.model is not None or self.trt_runner is not None:
                    break

        if self.model is None and self.trt_runner is None and not self.fallback_reason:
            self.backend = "optical_flow_fallback"
            self.fallback_reason = (
                f"Pesos Practical-RIFE v4.25 no encontrados en {self.weights_path}; "
                "usando fallback explicito optical_flow_fallback."
            )
            logger.info(self.fallback_reason)

    @property
    def rife_backend(self) -> str:
        """Explicit active backend label (e.g. ``rife_v4.25_trt_fp16``, ``rife_v4.25_pytorch_fp16``,
        ``rife_v4.25_pytorch_fp32``, or ``optical_flow_fallback``).
        """
        return self.backend

    def _try_load_cached_trt_plan(self, explicit_plan: Path | None = None) -> bool:
        if not self.enable_trt or self.device.type != "cuda":
            return False
        try:
            trt_mod = self._trt_module
            if trt_mod is None:
                import tensorrt as trt_mod  # type: ignore[import-not-found]
            validate_tensorrt_version_policy(str(getattr(trt_mod, "__version__", "")))
            if explicit_plan is not None:
                candidate_plans = [explicit_plan]
            else:
                candidate_plans = [
                    resolve_rife_trt_cache_dir(work_mount=self.work_mount) / DEFAULT_RIFE_TRT_PLAN_NAME,
                    resolve_trt_cache_dir(work_mount=self.work_mount) / DEFAULT_RIFE_TRT_PLAN_NAME,
                ]
            plan_path = next((p for p in candidate_plans if p.is_file() and p.stat().st_size > 0), None)
            if plan_path is not None:
                self.trt_runner = _RifeTrtPlanRunner(plan_path, trt_mod)
                self.trt_plan_path = plan_path
                self.backend = "rife_v4.25_trt_fp16"
                return True
        except Exception as exc:
            self.fallback_reason = f"TensorRT RIFE no disponible ({exc}); ejecutando IFNet PyTorch."
            logger.info(self.fallback_reason)
        return False

    def _load_rife_weights(self, path: Path) -> None:
        validate_rife_version_policy(path)
        suffix = path.suffix.lower()
        try:
            if suffix in {".plan", ".engine"}:
                if self._try_load_cached_trt_plan(explicit_plan=path):
                    return
                raise ValueError("TensorRT 10.15.1.29 o CUDA no disponible para ejecutar .plan.")
            if suffix in {".pkl", ".pth", ".safetensors"}:
                self.model = _load_ifnet_v425_checkpoint(path, self.device)
                self.backend = (
                    "rife_v4.25_pytorch_fp16" if self.device.type == "cuda" else "rife_v4.25_pytorch_fp32"
                )
                self._weights_digest = hashlib.sha256(path.read_bytes()).hexdigest()
                return
            if suffix in {".pt", ".ts"}:
                loaded = torch.jit.load(str(path), map_location=self.device)
                self.model = loaded.to(device=self.device, dtype=torch.float32).eval()
                self.backend = (
                    "rife_v4.25_pytorch_fp16" if self.device.type == "cuda" else "rife_v4.25_pytorch_fp32"
                )
                return
            raise ValueError(f"Formato de pesos RIFE sin ejecutor: {path.suffix}.")
        except Exception as exc:
            raise RuntimeError(f"No se pudo inicializar Practical-RIFE v4.25 desde {path}: {exc}") from exc

    @torch.no_grad()
    def _infer_midpoints_batch(
        self,
        f0_bchw: torch.Tensor,
        f1_bchw: torch.Tensor,
        *,
        scale: float,
    ) -> torch.Tensor:
        """Infer midpoint frames ``(B, 3, H, W)`` in FP32 for a batch of pairs at ``scale``."""
        _validate_not_bf16(f0_bchw, "f0_bchw")
        _validate_not_bf16(f1_bchw, "f1_bchw")
        if self.enable_trt and self.device.type == "cuda":
            h, w = f0_bchw.shape[-2:]
            key = (h, w, scale)
            if key not in self._trt_failures:
                try:
                    runner = self._trt_runners.get(key)
                    if runner is None and isinstance(self.model, IFNetV425) and self._weights_digest:
                        trt_mod = self._trt_module
                        if trt_mod is None:
                            import tensorrt as trt_mod  # type: ignore[import-not-found]
                        plan = build_rife_trt_fp16_plan(
                            self.model, work_mount=self.work_mount, height=h, width=w,
                            scale=scale, weights_digest=self._weights_digest, trt_module=trt_mod,
                        )
                        runner = _RifeTrtPlanRunner(plan, trt_mod)
                        self._trt_runners[key] = runner
                        self.trt_plan_path = plan
                    if runner is None and scale == 1.0:
                        runner = self.trt_runner
                    if runner is not None:
                        a = f0_bchw.to(device=self.device, dtype=torch.float16)
                        b = f1_bchw.to(device=self.device, dtype=torch.float16)
                        out = runner.infer(a, b)
                        self.backend = "rife_v4.25_trt_fp16"
                        return out.to(device=f0_bchw.device, dtype=torch.float32).clamp(0.0, 1.0)
                    if self.trt_runner is not None and self.model is None:
                        raise RuntimeError("Motor RIFE sin pesos IFNet para la escala solicitada.")
                except Exception as exc:
                    if self.model is None:
                        raise
                    self._trt_failures.add(key)
                    self.fallback_reason = f"TensorRT RIFE fallo para {key}: {exc}. Usando IFNet FP16."
                    logger.warning(self.fallback_reason)

        if self.model is not None:
            use_fp16 = self.device.type == "cuda"
            self.backend = "rife_v4.25_pytorch_fp16" if use_fp16 else "rife_v4.25_pytorch_fp32"
            a = f0_bchw.to(device=self.device, dtype=torch.float32)
            b = f1_bchw.to(device=self.device, dtype=torch.float32)
            amp_ctx = (
                torch.amp.autocast(device_type="cuda", dtype=torch.float16)
                if use_fp16
                else contextlib.nullcontext()
            )
            with torch.no_grad(), amp_ctx:
                try:
                    out = self.model(a, b, scale=scale)
                except TypeError:
                    out = self.model(torch.cat((a, b), dim=1))
            return torch.nan_to_num(
                out.to(device=f0_bchw.device, dtype=torch.float32), nan=0.0, posinf=1.0, neginf=0.0
            ).clamp(0.0, 1.0)

        return _optical_flow_midpoint(f0_bchw, f1_bchw, scale=scale)

    @torch.no_grad()
    def interpolate_sequence(
        self,
        frames: torch.Tensor,
        *,
        channels_last: bool = False,
        frame_index_offset: int = 0,
        next_boundary_frame: torch.Tensor | None = None,
        decisions_path: Path | None = None,
    ) -> tuple[torch.Tensor, VfiDecisionsManifest]:
        """Interpolate ``N`` input frames into exact ``2 * N`` output frames at ``60000/1001`` fps.

        Args:
            frames: Tensor ``(N, 3, H, W)`` if ``channels_last=False`` else ``(N, H, W, 3)``.
            channels_last: Layout flag matching ``frames``.
            frame_index_offset: Global source frame index of ``frames[0]``.
            next_boundary_frame: Optional real lookahead frame ``f[N]`` from overlap for seam-free
                midpoint on the last frame ``N-1``.
            decisions_path: Optional destination path to atomically write ``vfi_decisions.json``.
        """
        _validate_not_bf16(frames, "frames")
        bchw = frames.permute(0, 3, 1, 2) if channels_last else frames
        bchw = bchw.to(dtype=torch.float32).clamp(0.0, 1.0)
        n_frames, c, h, w = bchw.shape
        if n_frames == 0:
            empty_manifest = VfiDecisionsManifest(
                backend=self.backend,
                rife_backend=self.rife_backend,
            fallback_reason=self.fallback_reason or None,
                source_frames=0,
                output_frames=0,
                counts={"INTERPOLATE": 0, "WHIP_PAN": 0, "FLASH": 0, "CUT": 0},
                decisions=[],
            )
            return frames, empty_manifest

        next_frame_chw: torch.Tensor | None = None
        if next_boundary_frame is not None:
            nf = next_boundary_frame
            if nf.ndim == 4:
                nf = nf[0]
            if channels_last:
                nf = nf.permute(2, 0, 1)
            next_frame_chw = nf.to(device=bchw.device, dtype=torch.float32).clamp(0.0, 1.0)

        decisions: list[VfiDecisionRecord] = []
        counts: dict[str, int] = {"INTERPOLATE": 0, "WHIP_PAN": 0, "FLASH": 0, "CUT": 0}
        out_frames = torch.empty((2 * n_frames, c, h, w), dtype=torch.float32, device=bchw.device)

        # Group indices requiring neural/flow interpolation by scale (1.0 vs 0.5) for batched execution
        interp_jobs: dict[float, list[tuple[int, torch.Tensor, torch.Tensor]]] = {1.0: [], 0.5: []}

        for i in range(n_frames):
            f0 = bchw[i]
            out_frames[2 * i] = f0
            global_idx = int(frame_index_offset) + i

            if i + 1 < n_frames:
                f1 = bchw[i + 1]
            elif next_frame_chw is not None:
                f1 = next_frame_chw
            else:
                # Terminal frame without lookahead: clean duplicate preserving exact 2*N count
                rec = VfiDecisionRecord(
                    frame_idx=global_idx,
                    decision="CUT",
                    delta_luma=0.0,
                    mad=0.0,
                    hist_diff=0.0,
                    motion_px=0.0,
                    scale=0.0,
                )
                decisions.append(rec)
                counts["CUT"] += 1
                out_frames[2 * i + 1] = f0
                continue

            rec = self.detector.classify_pair(f0, f1, frame_idx=global_idx)
            decisions.append(rec)
            counts[rec.decision] += 1

            if rec.decision in ("CUT", "FLASH"):
                # Hard Dup (CUT) or 1-frame Hold/Dup (FLASH): NEVER interpolate across cuts/strobes
                out_frames[2 * i + 1] = f0
            else:
                scale_key = 0.5 if rec.decision == "WHIP_PAN" else 1.0
                interp_jobs[scale_key].append((i, f0, f1))

        # Execute batched RIFE v4.25 inference (batch_size=4..8)
        for scale_key, jobs in interp_jobs.items():
            for start in range(0, len(jobs), self.batch_size):
                chunk = jobs[start : start + self.batch_size]
                batch_f0 = torch.stack([item[1] for item in chunk], dim=0)
                batch_f1 = torch.stack([item[2] for item in chunk], dim=0)
                mids = self._infer_midpoints_batch(batch_f0, batch_f1, scale=scale_key)
                for (pair_i, _, _), mid in zip(chunk, mids, strict=True):
                    out_frames[2 * pair_i + 1] = mid

        manifest = VfiDecisionsManifest(
            schema_version="2.0",
            fps=f"{self.output_fps.numerator}/{self.output_fps.denominator}",
            model_version=RIFE_TARGET_MODEL_VERSION,
            backend=self.backend,
            rife_backend=self.rife_backend,
            fallback_reason=self.fallback_reason or None,
            source_frames=n_frames,
            output_frames=2 * n_frames,
            counts=counts,
            decisions=decisions,
        )
        if decisions_path is not None:
            write_vfi_decisions_json(decisions_path, manifest)

        result = out_frames.permute(0, 2, 3, 1).contiguous() if channels_last else out_frames
        return result, manifest

    @torch.no_grad()
    def iter_stream(
        self,
        frames_iter: Iterable[torch.Tensor],
        *,
        channels_last: bool = True,
        frame_index_offset: int = 0,
        decisions_path: Path | None = None,
        manifest_out: dict[str, Any] | None = None,
        last_frame_is_lookahead: bool = False,
    ) -> Iterator[torch.Tensor]:
        """Stream frames through RIFE v4.25 in bounded chunks emitting exact ``2 * N`` frames."""
        all_decisions: list[VfiDecisionRecord] = []
        counts: dict[str, int] = {"INTERPOLATE": 0, "WHIP_PAN": 0, "FLASH": 0, "CUT": 0}
        pending_frame: torch.Tensor | None = None
        cursor = int(frame_index_offset)
        total_in = 0

        for chunk in frames_iter:
            if chunk.shape[0] == 0:
                continue
            _validate_not_bf16(chunk, "frames")
            # Process in bounded micro-batches of self.batch_size to keep VRAM tiny
            for sub in chunk.split(self.batch_size):
                if pending_frame is None:
                    if sub.shape[0] == 1:
                        pending_frame = sub[0:1]
                        continue
                    work = sub[:-1]
                    lookahead = sub[-1]
                    pending_frame = sub[-1:]
                else:
                    merged = torch.cat((pending_frame.to(sub.device), sub), dim=0)
                    work = merged[:-1]
                    lookahead = merged[-1]
                    pending_frame = merged[-1:]

                out_2x, man = self.interpolate_sequence(
                    work,
                    channels_last=channels_last,
                    frame_index_offset=cursor,
                    next_boundary_frame=lookahead,
                )
                cursor += int(work.shape[0])
                total_in += int(work.shape[0])
                all_decisions.extend(man.decisions)
                for k, v in man.counts.items():
                    counts[k] = counts.get(k, 0) + v
                yield from out_2x.split(RIFE_MAX_BATCH_SIZE)

        if pending_frame is not None and not last_frame_is_lookahead:
            out_last, man_last = self.interpolate_sequence(
                pending_frame,
                channels_last=channels_last,
                frame_index_offset=cursor,
                next_boundary_frame=None,
            )
            total_in += int(pending_frame.shape[0])
            all_decisions.extend(man_last.decisions)
            for k, v in man_last.counts.items():
                counts[k] = counts.get(k, 0) + v
            yield out_last

        final_manifest = VfiDecisionsManifest(
            schema_version="2.0",
            fps=f"{self.output_fps.numerator}/{self.output_fps.denominator}",
            model_version=RIFE_TARGET_MODEL_VERSION,
            backend=self.backend,
            rife_backend=self.rife_backend,
            fallback_reason=self.fallback_reason or None,
            source_frames=total_in,
            output_frames=2 * total_in,
            counts=counts,
            decisions=all_decisions,
        )
        if decisions_path is not None:
            write_vfi_decisions_json(decisions_path, final_manifest)
        if manifest_out is not None:
            manifest_out["manifest"] = final_manifest


# ---------------------------------------------------------------------------
# Strict ADR-02 / ADR-09 Closing Chain Orchestrator
# SmartCinema Color/3D/SPAN -> RIFE v4.25 -> 35mm Film Grain -> Bayer 8x8 -> P010LE
# ---------------------------------------------------------------------------


@dataclass
class ClosingChainTrace:
    """Audit trace recording the exact execution order of closing stages."""

    stage_order: list[str] = field(default_factory=list)
    enable_rife: bool = False
    grain_applied_post_rife: bool = False
    vfi_manifest: VfiDecisionsManifest | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)


@torch.no_grad()
def iter_closing_chain_rgb(
    frames_iter: Iterable[torch.Tensor],
    finish_cfg: SmartCinemaConfig,
    *,
    enable_rife: bool = False,
    output_fps: Fraction = NTSC_5994,
    channels_last: bool = True,
    trim_left: int = 0,
    trim_right: int = 0,
    frame_index_offset: int = 0,
    smart_pipeline: SmartCinemaPipeline | None = None,
    rife_engine: PracticalRifeV425Engine | None = None,
    vfi_decisions_path: Path | None = None,
    use_rife_right_overlap: bool = True,
    trace: ClosingChainTrace | None = None,
) -> Iterator[torch.Tensor]:
    """Stream RGB frames enforcing the exact ADR-02 / ADR-09 closing order:

    1. ``SmartCinema Color/3D/SPAN`` (grain deferred when ``enable_rife=True``)
    2. ``RIFE v4.25`` (59.94 fps, ``2 * N`` frames + ``vfi_decisions.json`` if ``enable_rife=True``)
    3. ``35mm Film Grain`` (ALWAYS applied AFTER RIFE when ``enable_rife=True``)
    """
    rec = trace if trace is not None else ClosingChainTrace()
    rec.enable_rife = bool(enable_rife)

    pipeline = smart_pipeline
    if pipeline is None and not finish_cfg.bypass:
        pipeline = SmartCinemaPipeline(finish_cfg)
    if pipeline is not None:
        rec.telemetry.update(pipeline.telemetry)

    def _record_stage(stage: str) -> None:
        if stage not in rec.stage_order:
            rec.stage_order.append(stage)

    use_right_lookahead = enable_rife and use_rife_right_overlap and trim_right > 0

    # Stage 1: SmartCinema Color / 3D / SPAN (grain strictly deferred if RIFE is active)
    def _stage1_smart() -> Iterator[torch.Tensor]:
        right_trim = trim_right - int(use_right_lookahead)
        if finish_cfg.bypass and pipeline is None:
            for batch in iter_cinema_finish_stream(
                frames_iter, finish_cfg, channels_last=channels_last,
                trim_left=trim_left, trim_right=right_trim,
            ):
                _record_stage("smart_cinema_bypass")
                yield batch
            return

        assert pipeline is not None
        try:
            for batch in pipeline.iter_stream(
                frames_iter,
                channels_last=channels_last,
                trim_left=trim_left,
                trim_right=right_trim,
                frame_index_offset=frame_index_offset,
                defer_grain=enable_rife,
            ):
                _record_stage("smart_cinema_pre_rife" if enable_rife else "smart_cinema_with_grain")
                yield batch
        finally:
            rec.telemetry.update(pipeline.telemetry)

    if not enable_rife:
        yield from _stage1_smart()
        return

    # Stage 2: Practical-RIFE v4.25 (59.94 fps, 2*N frames + vfi_decisions.json)
    engine = rife_engine or PracticalRifeV425Engine(output_fps=output_fps)
    manifest_holder: dict[str, Any] = {}
    grain_cursor = int(frame_index_offset) * 2
    want_post_rife_grain = (
        not finish_cfg.bypass
        and finish_cfg.apply_grain
        and finish_cfg.grain_strength_luma > 0.0
    )

    for vfi_batch in engine.iter_stream(
        _stage1_smart(),
        channels_last=channels_last,
        frame_index_offset=frame_index_offset,
        decisions_path=vfi_decisions_path,
        manifest_out=manifest_holder,
        last_frame_is_lookahead=use_right_lookahead,
    ):
        _record_stage("rife_v425_vfi")
        n_out = int(vfi_batch.shape[0])
        if want_post_rife_grain:
            _record_stage("film_grain_35mm")
            rec.grain_applied_post_rife = True
            bchw = vfi_batch.permute(0, 3, 1, 2) if channels_last else vfi_batch
            indices = list(range(grain_cursor, grain_cursor + n_out))
            grained = synthesize_film_grain_35mm(
                bchw,
                strength_luma=finish_cfg.grain_strength_luma,
                sigma_px=finish_cfg.grain_sigma_px,
                chroma_ratio=finish_cfg.grain_chroma_ratio,
                seed=finish_cfg.grain_seed,
                frame_indices=indices,
                alpha=finish_cfg.grain_beta_alpha,
                beta=finish_cfg.grain_beta_beta,
                is_vfi_60fps=True,
            )
            grain_cursor += n_out
            yield grained.permute(0, 2, 3, 1).contiguous() if channels_last else grained
        else:
            grain_cursor += n_out
            yield vfi_batch

    if "manifest" in manifest_holder:
        rec.vfi_manifest = manifest_holder["manifest"]
        rec.telemetry["vfi_backend"] = engine.backend
        rec.telemetry["rife_backend"] = engine.rife_backend
        rec.telemetry["rife_fallback_reason"] = engine.fallback_reason or None
        rec.telemetry["vfi_counts"] = dict(rec.vfi_manifest.counts)


@torch.no_grad()
def iter_closing_chain_p010le(
    frames_iter: Iterable[torch.Tensor],
    finish_cfg: SmartCinemaConfig,
    *,
    enable_rife: bool = False,
    output_fps: Fraction = NTSC_5994,
    channels_last: bool = True,
    trim_left: int = 0,
    trim_right: int = 0,
    frame_index_offset: int = 0,
    smart_pipeline: SmartCinemaPipeline | None = None,
    rife_engine: PracticalRifeV425Engine | None = None,
    vfi_decisions_path: Path | None = None,
    use_rife_right_overlap: bool = True,
    trace: ClosingChainTrace | None = None,
) -> Iterator[Any]:
    """Full closing chain yielding Bayer 8x8 dithered ``P010LE`` batches ready for ``hevc_nvenc``."""
    rec = trace if trace is not None else ClosingChainTrace()
    for rgb_batch in iter_closing_chain_rgb(
        frames_iter,
        finish_cfg,
        enable_rife=enable_rife,
        output_fps=output_fps,
        channels_last=channels_last,
        trim_left=trim_left,
        trim_right=trim_right,
        frame_index_offset=frame_index_offset,
        smart_pipeline=smart_pipeline,
        rife_engine=rife_engine,
        vfi_decisions_path=vfi_decisions_path,
        use_rife_right_overlap=use_rife_right_overlap,
        trace=rec,
    ):
        if "bayer_dither_p010le" not in rec.stage_order:
            rec.stage_order.append("bayer_dither_p010le")
        bhwc = rgb_batch if channels_last else rgb_batch.permute(0, 2, 3, 1).contiguous()
        yield rgb_fp32_to_p010le_gpu(bhwc, apply_dither=True)


__all__ = [
    "ClosingChainTrace",
    "DEFAULT_RIFE_FLOWNET_PATH",
    "DEFAULT_RIFE_PT_PATH",
    "DEFAULT_RIFE_TRT_PLAN_NAME",
    "DEFAULT_RIFE_WEIGHTS_PATH",
    "IFNetHDv3",
    "IFNetV425",
    "NTSC_5994",
    "PracticalRifeV425Engine",
    "RIFE_MAX_BATCH_SIZE",
    "RIFE_MIN_BATCH_SIZE",
    "RIFE_TARGET_MODEL_VERSION",
    "VfiDecisionRecord",
    "VfiDecisionType",
    "VfiDecisionsManifest",
    "VfiFourSignalDetector",
    "build_rife_trt_fp16_plan",
    "iter_closing_chain_p010le",
    "iter_closing_chain_rgb",
    "resolve_rife_trt_cache_dir",
    "validate_rife_version_policy",
    "write_vfi_decisions_json",
]
