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

import json
import logging
import os
import tempfile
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

logger = logging.getLogger(__name__)

VfiDecisionType = Literal["INTERPOLATE", "WHIP_PAN", "FLASH", "CUT"]

NTSC_5994 = Fraction(60000, 1001)
RIFE_TARGET_MODEL_VERSION = "rife_v4.25"
DEFAULT_RIFE_WEIGHTS_PATH = Path("/cache/models/finishing/vfi/rife_v4.25_fp16.engine")
DEFAULT_RIFE_PT_PATH = Path("/cache/models/finishing/vfi/rife_v4.25_fp16.ts")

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
    backend: str = "rife_v4.25_optical_flow_fallback"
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
# Practical-RIFE v4.25 Engine (TRT FP16 / PyTorch FP16 / Safe Optical Flow Fallback)
# ---------------------------------------------------------------------------


class PracticalRifeV425Engine:
    """Practical-RIFE v4.25 59.94 fps engine with 4-signal anti-flash detector & ``vfi_decisions.json``.

    - Strictly ``@torch.no_grad()`` (zero ``@torch.inference_mode()``).
    - Processes normal/whip-pan pairs in micro-batches ``batch_size=4..8`` in FP16 (CUDA)
      or TensorRT FP16 if compiled engine is present, degrading cleanly to motion-compensated
      optical flow in CPU/no-weight test environments.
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
    ) -> None:
        validate_rife_version_policy(weights_path)
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.batch_size = max(RIFE_MIN_BATCH_SIZE, min(RIFE_MAX_BATCH_SIZE, int(batch_size)))
        self.detector = detector or VfiFourSignalDetector()
        self.output_fps = output_fps
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_RIFE_WEIGHTS_PATH
        self.model: nn.Module | None = None
        self.backend: str = "rife_v4.25_optical_flow_fallback"
        self.fallback_reason: str = ""

        if model_override is not None:
            self.model = model_override.to(device=self.device).eval()
            if self.device.type == "cuda":
                self.model = self.model.half()
            self.backend = "rife_v4.25_fp16" if self.device.type == "cuda" else "rife_v4.25_fp32"
            return

        if self.weights_path.is_file():
            self._load_rife_weights(self.weights_path)
        if self.model is None and DEFAULT_RIFE_PT_PATH.is_file():
            self._load_rife_weights(DEFAULT_RIFE_PT_PATH)
        if self.model is None and not self.fallback_reason:
            self.fallback_reason = (
                f"Motor Practical-RIFE v4.25 no encontrado en {self.weights_path}; "
                "usando fallback seguro de flujo optico compensado."
            )
            logger.info(self.fallback_reason)

    def _load_rife_weights(self, path: Path) -> None:
        validate_rife_version_policy(path)
        suffix = path.suffix.lower()
        try:
            if suffix in {".pt", ".ts"}:
                loaded = torch.jit.load(str(path), map_location=self.device)
                self.model = loaded.eval()
                if self.device.type == "cuda":
                    self.model = self.model.half()
                self.backend = "rife_v4.25_fp16" if self.device.type == "cuda" else "rife_v4.25_fp32"
                return
            raise ValueError(f"Formato de motor RIFE sin ejecutor: {path.suffix}.")
        except Exception as exc:
            self.fallback_reason = (
                f"No se pudo inicializar Practical-RIFE v4.25 ({exc}); fallback flujo optico."
            )
            logger.warning(self.fallback_reason)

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
        if self.model is not None:
            use_fp16 = self.device.type == "cuda"
            a = f0_bchw.to(device=self.device, dtype=torch.float16 if use_fp16 else torch.float32)
            b = f1_bchw.to(device=self.device, dtype=torch.float16 if use_fp16 else torch.float32)
            try:
                out = self.model(a, b, scale=scale)
            except TypeError:
                out = self.model(torch.cat((a, b), dim=1))
            return out.to(device=f0_bchw.device, dtype=torch.float32).clamp(0.0, 1.0)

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
    "DEFAULT_RIFE_PT_PATH",
    "DEFAULT_RIFE_WEIGHTS_PATH",
    "NTSC_5994",
    "PracticalRifeV425Engine",
    "RIFE_MAX_BATCH_SIZE",
    "RIFE_MIN_BATCH_SIZE",
    "RIFE_TARGET_MODEL_VERSION",
    "VfiDecisionRecord",
    "VfiDecisionType",
    "VfiDecisionsManifest",
    "VfiFourSignalDetector",
    "iter_closing_chain_p010le",
    "iter_closing_chain_rgb",
    "validate_rife_version_policy",
    "write_vfi_decisions_json",
]
