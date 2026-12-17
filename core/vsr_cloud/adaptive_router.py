"""ADR-10 Phase A+ Adaptive Complexity Router (2.0x vs 2.5x) on Real Camera Cuts.

Implements an ultrafast Stage 1 scene complexity router (``< 2 s / song`` over a
``320x240`` RGB proxy) that classifies contiguous camera shots strictly between real
cuts (``MAD_global >= 0.08`` or histogram discontinuity) — never switching resolution
in the middle of a continuous shot:

- Wide shots, dense dark concert smoke (``Y < 0.15``), or low-detail backlights ->
  **``2.0x``** (``1440x960``, static 2x2 tiles ``512x752``, ``-37.3%`` VAE pixels) +
  masked detail finisher (``2xSPAN_ch48_clean`` / Guided LCE+CAS) to uniform
  **``1800x1200``** output canvas.
- Close-ups, faces (OpenCV ``YuNet`` with deterministic skin/contrast fallback), and
  high-texture shots -> **``2.5x``** native (``1800x1200``, static 2x2 tiles ``640x960``).

Hard Bans Preserved:
- ZERO ``@torch.inference_mode()`` (strictly ``@torch.no_grad()``).
- ZERO ``BF16`` outputs (FP16/FP32 only).
- ZERO ``cv2.VideoCapture`` on 10-bit streams (uses FFmpeg proxy pipe).
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from core.process_utils import hidden_subprocess_kwargs

if TYPE_CHECKING:
    import torch

VsrRoutingMode = Literal["fixed_2_5x", "adaptive_2x_2_5x", "fixed_2_0x"]
ScaleTier = Literal["2.5x", "2.0x"]

VALID_VSR_ROUTING_MODES: tuple[VsrRoutingMode, ...] = (
    "fixed_2_5x",
    "adaptive_2x_2_5x",
    "fixed_2_0x",
)
DEFAULT_VSR_ROUTING_MODE: VsrRoutingMode = "fixed_2_5x"

PROXY_WIDTH: int = 320
PROXY_HEIGHT: int = 240

# Exact canvas & static 2x2 tile geometries
CANVAS_2_5X_HW: tuple[int, int] = (1200, 1800)
TILE_2_5X_HW: tuple[int, int] = (640, 960)
TILE_2_5X_OVERLAP_HW: tuple[int, int] = (80, 112)

CANVAS_2_0X_HW: tuple[int, int] = (960, 1440)
TILE_2_0X_HW: tuple[int, int] = (512, 752)
TILE_2_0X_OVERLAP_HW: tuple[int, int] = (64, 64)

# Real camera cut & complexity thresholds (calibrated on live concert DVD footage)
DEFAULT_CUT_MAD_THRESHOLD: float = 0.08
DEFAULT_CUT_HIST_THRESHOLD: float = 0.35
DEFAULT_DARK_LUMA_CUTOFF: float = 0.18
DEFAULT_DARK_SMOKE_FRACTION: float = 0.45
DEFAULT_HF_HIGH_THRESHOLD: float = 0.068
DEFAULT_HF_LOW_THRESHOLD: float = 0.036
DEFAULT_FACE_AREA_CLOSEUP: float = 0.040
DEFAULT_MOTION_FAST_THRESHOLD: float = 0.032
DEFAULT_CHUNK_PROMOTE_2_5X_FRACTION: float = 0.35
DEFAULT_CHUNK_FACE_MIN_FRAMES: int = 12

DEFAULT_YUNET_ONNX_CANDIDATES: tuple[Path, ...] = (
    Path("/cache/models/qa/face_detection_yunet_2023mar.onnx"),
    Path("/app/models/face_detection_yunet_2023mar.onnx"),
)


def normalize_vsr_routing_mode(raw: str | None) -> VsrRoutingMode:
    """Validate and normalize ``vsr_routing_mode`` with safe fallback to ``fixed_2_5x``."""
    cleaned = str(raw or DEFAULT_VSR_ROUTING_MODE).strip().lower()
    if cleaned in VALID_VSR_ROUTING_MODES:
        return cleaned  # type: ignore[return-value]
    return DEFAULT_VSR_ROUTING_MODE


def resolve_vsr_target_resolution(
    src_width: int | None,
    src_height: int | None,
) -> tuple[int, int]:
    """Resolve VSR mastering target ``(target_w, target_h)`` from source resolution.

    - Standard SD NTSC DVD (``720x480`` or ``<= 720x480`` / unspecified): exact ``(1800, 1200)``
      (identical to ``canary_129f`` -> 2.5x canvas ``1800x1200`` / tiles ``640x960``, and
      2.0x adaptive canvas ``1440x960`` / tiles ``512x752`` -> masked upscale to ``1800x1200``).
    - SD PAL (``<= 720x576``, height > 480): ``round_to_16(src * 2.5)`` with floor ``(1800, 1200)``.
    - Already high-res target (``w >= 1440`` and ``h >= 960``): preserved as-is.
    - Mid-res sources (between SD and 1440w): scaled ``2.5x`` rounded to mod-16.
    """
    sw = int(src_width or 0)
    sh = int(src_height or 0)
    if sw <= 0 or sh <= 0:
        return (CANVAS_2_5X_HW[1], CANVAS_2_5X_HW[0])  # (1800, 1200)
    if sw <= 720 and sh <= 480:
        return (CANVAS_2_5X_HW[1], CANVAS_2_5X_HW[0])  # (1800, 1200)
    if sw <= 720 and sh <= 576:
        tw = max(CANVAS_2_5X_HW[1], int(round((sw * 2.5) / 16.0)) * 16)
        th = max(CANVAS_2_5X_HW[0], int(round((sh * 2.5) / 16.0)) * 16)
        return (tw, th)
    if sw >= 1440 and sh >= 960:
        return (sw, sh)
    tw = max(CANVAS_2_5X_HW[1], int(round((sw * 2.5) / 16.0)) * 16)
    th = max(CANVAS_2_5X_HW[0], int(round((sh * 2.5) / 16.0)) * 16)
    return (tw, th)


def enforce_vsr_target_resolution(
    target_w: int,
    target_h: int,
    *,
    src_w: int | None = None,
    src_h: int | None = None,
    scale_tier: ScaleTier | None = None,
) -> tuple[int, int]:
    """Defensive VSR resolution guard: never let SD inputs (<= 720x576) decode at SD target."""
    tw, th = int(target_w or 0), int(target_h or 0)
    sw, sh = int(src_w or 0), int(src_h or 0)
    is_sd_source = (sw > 0 and sh > 0 and sw <= 720 and sh <= 576) or (
        sw == 0 and tw > 0 and th > 0 and tw <= 720 and th <= 576
    )
    if is_sd_source and (tw < 1440 or th < 960):
        tw, th = resolve_vsr_target_resolution(sw or tw, sh or th)
    if is_sd_source:
        if tw < 1440:
            raise ValueError(
                f"Guarda VSR SD violada: target_w={tw} < 1440 para origen SD ({sw}x{sh})."
            )
        if scale_tier is not None:
            geom = resolve_work_geometry_for_scale(scale_tier, output_h=th, output_w=tw)
            if int(geom["work_w"]) < 1280:
                raise ValueError(
                    f"Guarda VSR SD violada: work_w={geom['work_w']} < 1280 para origen SD ({sw}x{sh})."
                )
    return (tw, th)


def resolve_work_geometry_for_scale(
    scale_tier: ScaleTier,
    *,
    output_h: int = 1200,
    output_w: int = 1800,
) -> dict[str, Any]:
    """Return working canvas and static 2x2 tile geometry for ``2.5x`` or ``2.0x``."""
    if scale_tier == "2.0x":
        if output_h == 1200 and output_w == 1800:
            work_h, work_w = CANVAS_2_0X_HW
            tile_hw = TILE_2_0X_HW
            ov_hw = TILE_2_0X_OVERLAP_HW
        else:
            # Proportional 0.8x (2.0 / 2.5) rounded to mod-16 for non-standard test canvases
            work_h = max(32, int(round((output_h * 0.8) / 16.0)) * 16)
            work_w = max(32, int(round((output_w * 0.8) / 16.0)) * 16)
            tile_hw = (min(work_h, 512), min(work_w, 752))
            ov_hw = (min(64, max(0, tile_hw[0] // 4)), min(64, max(0, tile_hw[1] // 4)))
        return {
            "scale_tier": "2.0x",
            "work_h": work_h,
            "work_w": work_w,
            "output_h": output_h,
            "output_w": output_w,
            "tile_hw": tile_hw,
            "tile_overlap_hw": ov_hw,
            "requires_masked_upscale": (work_h != output_h or work_w != output_w),
        }

    return {
        "scale_tier": "2.5x",
        "work_h": output_h,
        "work_w": output_w,
        "output_h": output_h,
        "output_w": output_w,
        "tile_hw": TILE_2_5X_HW if (output_h == 1200 and output_w == 1800) else (min(output_h, 640), min(output_w, 960)),
        "tile_overlap_hw": TILE_2_5X_OVERLAP_HW,
        "requires_masked_upscale": False,
    }


@dataclass(frozen=True)
class ShotRoutingDecision:
    """Uniform scale routing decision for a single contiguous camera shot ``[start, end)``."""

    shot_index: int
    start_frame: int
    end_frame: int  # exclusive
    scale_tier: ScaleTier
    dark_smoke_fraction: float
    hf_energy: float
    face_area_ratio: float
    has_closeup_face: bool
    reason: str
    motion_energy: float = 0.0

    @property
    def frame_count(self) -> int:
        return max(0, self.end_frame - self.start_frame)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shot_index": self.shot_index,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "frame_count": self.frame_count,
            "scale_tier": self.scale_tier,
            "dark_smoke_fraction": round(self.dark_smoke_fraction, 4),
            "hf_energy": round(self.hf_energy, 5),
            "motion_energy": round(self.motion_energy, 5),
            "face_area_ratio": round(self.face_area_ratio, 4),
            "has_closeup_face": self.has_closeup_face,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class VideoRoutingPlan:
    """Complete Stage 1 routing plan across real camera shots and optional Stage 1 chunks."""

    routing_mode: VsrRoutingMode
    total_frames: int
    cut_frames: list[int]
    shots: list[ShotRoutingDecision]
    per_chunk_scale: dict[int, ScaleTier] = field(default_factory=dict)
    ratio_2_0x: float = 0.0
    ratio_2_5x: float = 1.0
    estimated_vae_pixel_saving_pct: float = 0.0
    face_detector_backend: str = "deterministic_fallback"
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "routing_mode": self.routing_mode,
            "total_frames": self.total_frames,
            "cut_frames": list(self.cut_frames),
            "shot_count": len(self.shots),
            "shots": [s.to_dict() for s in self.shots],
            "per_chunk_scale": {str(k): v for k, v in self.per_chunk_scale.items()},
            "ratio_2_0x": round(self.ratio_2_0x, 4),
            "ratio_2_5x": round(self.ratio_2_5x, 4),
            "estimated_vae_pixel_saving_pct": round(self.estimated_vae_pixel_saving_pct, 2),
            "face_detector_backend": self.face_detector_backend,
            "elapsed_s": round(self.elapsed_s, 4),
        }


def _rgb_to_luma_f32(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert ``(..., 3)`` uint8 RGB to Rec.709 float32 luma in ``[0, 1]``."""
    arr = rgb_u8.astype(np.float32, copy=False) * (1.0 / 255.0)
    return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]


def detect_camera_cuts(
    frames_rgb_u8: np.ndarray,
    *,
    mad_threshold: float = DEFAULT_CUT_MAD_THRESHOLD,
    hist_threshold: float = DEFAULT_CUT_HIST_THRESHOLD,
) -> list[int]:
    """Detect real camera cut indices via global MAD (``>= 0.08``) + luma histogram L1 distance."""
    if frames_rgb_u8.ndim != 4 or frames_rgb_u8.shape[-1] != 3:
        raise ValueError(f"Expected (T, H, W, 3) proxy frames, got {frames_rgb_u8.shape}.")
    n_frames = int(frames_rgb_u8.shape[0])
    if n_frames <= 1:
        return []

    luma = _rgb_to_luma_f32(frames_rgb_u8)
    # Vectorized global MAD across consecutive frames
    diffs = np.abs(luma[1:] - luma[:-1]).mean(axis=(1, 2))

    # Fast 32-bin normalized histograms for confirming/catching abrupt exposure cuts
    bins = np.clip((luma * 31.999).astype(np.int32), 0, 31)
    cuts: list[int] = []
    prev_hist: np.ndarray | None = None
    for idx in range(n_frames):
        hist = np.bincount(bins[idx].ravel(), minlength=32).astype(np.float32)
        hist /= max(1.0, float(hist.sum()))
        if idx > 0 and prev_hist is not None:
            mad_val = float(diffs[idx - 1])
            hist_l1 = 0.5 * float(np.abs(hist - prev_hist).sum())
            if mad_val >= mad_threshold or hist_l1 >= hist_threshold:
                cuts.append(idx)
        prev_hist = hist
    return cuts


def _compute_hf_energy(luma_2d: np.ndarray) -> float:
    """Compute fast 2D Laplacian + Sobel high-frequency energy in ``[0, 1]``."""
    if luma_2d.shape[0] < 3 or luma_2d.shape[1] < 3:
        return 0.0
    center = luma_2d[1:-1, 1:-1]
    lap = np.abs(
        luma_2d[:-2, 1:-1]
        + luma_2d[2:, 1:-1]
        + luma_2d[1:-1, :-2]
        + luma_2d[1:-1, 2:]
        - 4.0 * center
    )
    gx = np.abs(luma_2d[1:-1, 2:] - luma_2d[1:-1, :-2])
    gy = np.abs(luma_2d[2:, 1:-1] - luma_2d[:-2, 1:-1])
    sobel = 0.5 * (gx + gy)
    return float(0.5 * lap.mean() + 0.5 * sobel.mean())


def _detect_face_ratio_yunet(
    frame_rgb_u8: np.ndarray,
    *,
    yunet_onnx_path: Path | None = None,
) -> tuple[float, str] | None:
    """Detect face area ratio via OpenCV ``FaceDetectorYN`` (YuNet) when available."""
    try:
        import cv2  # type: ignore[import-not-found]
    except Exception:
        return None

    model_path: Path | None = None
    if yunet_onnx_path is not None and yunet_onnx_path.is_file():
        model_path = yunet_onnx_path
    else:
        for cand in DEFAULT_YUNET_ONNX_CANDIDATES:
            if cand.is_file():
                model_path = cand
                break
    if model_path is None or not hasattr(cv2, "FaceDetectorYN"):
        return None

    h, w = int(frame_rgb_u8.shape[0]), int(frame_rgb_u8.shape[1])
    bgr = frame_rgb_u8[:, :, ::-1].copy()
    detector = cv2.FaceDetectorYN.create(str(model_path), "", (w, h), 0.6, 0.3, 10)
    _, faces = detector.detect(bgr)
    if faces is None or len(faces) == 0:
        return 0.0, "opencv_yunet"
    total_area = float(max(1, w * h))
    max_ratio = 0.0
    for row in faces:
        fw, fh = max(0.0, float(row[2])), max(0.0, float(row[3]))
        max_ratio = max(max_ratio, (fw * fh) / total_area)
    return max_ratio, "opencv_yunet"


def _detect_face_ratio_deterministic(frame_rgb_u8: np.ndarray) -> float:
    """Deterministic skin-tone + portrait-region contrast fallback when YuNet ONNX is absent."""
    h, w = int(frame_rgb_u8.shape[0]), int(frame_rgb_u8.shape[1])
    if h < 16 or w < 16:
        return 0.0
    # Focus on central 70% portrait frame (excludes stage corners / audience edge lights)
    y0, y1 = int(h * 0.10), int(h * 0.85)
    x0, x1 = int(w * 0.15), int(w * 0.85)
    roi = frame_rgb_u8[y0:y1, x0:x1].astype(np.float32)
    r, g, b = roi[..., 0], roi[..., 1], roi[..., 2]
    y_val = (0.299 * r + 0.587 * g + 0.114 * b)
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    # Standard YCbCr skin-tone cluster with warm luminance and concert amber/red spotlight guard
    skin_mask = (
        (y_val > 55.0)
        & (y_val < 235.0)
        & (cb >= 77.0)
        & (cb <= 127.0)
        & (cr >= 133.0)
        & (cr <= 168.0)
        & (r > g)
        & (r > b)
        & ((r - b) < 125.0)
    )
    skin_frac = float(skin_mask.mean())
    if skin_frac < 0.055:
        return 0.0
    # Require internal facial feature structure (edges/eyes/nose) so flat warm wall isn't a face
    roi_luma = y_val * (1.0 / 255.0)
    local_hf = _compute_hf_energy(roi_luma)
    if local_hf < 0.012:
        return 0.0
    # Scale ROI skin fraction back to full-frame face ratio estimate
    roi_area_frac = float((y1 - y0) * (x1 - x0)) / float(max(1, h * w))
    return skin_frac * roi_area_frac


def analyze_proxy_frames(
    frames_rgb_u8: np.ndarray,
    *,
    routing_mode: VsrRoutingMode = "adaptive_2x_2_5x",
    chunk_useful_ranges: Sequence[tuple[int, int, int]] | None = None,
    yunet_onnx_path: Path | None = None,
    cut_mad_threshold: float = DEFAULT_CUT_MAD_THRESHOLD,
    cut_hist_threshold: float = DEFAULT_CUT_HIST_THRESHOLD,
) -> VideoRoutingPlan:
    """Classify contiguous camera shots on ``320x240`` proxy frames and assign ``2.0x``/``2.5x``.

    ``chunk_useful_ranges`` is an optional sequence of ``(segment_index, useful_start, useful_end)``.
    Guarantees zero mid-shot scale switches: every frame in a shot shares one constant tier, and
    any chunk overlapping a ``2.5x`` shot runs safely at ``2.5x``.
    """
    t0 = time.monotonic()
    mode = normalize_vsr_routing_mode(routing_mode)
    if frames_rgb_u8.ndim != 4 or frames_rgb_u8.shape[-1] != 3:
        raise ValueError(f"Expected (T, H, W, 3) proxy frames, got {frames_rgb_u8.shape}.")
    total_frames = int(frames_rgb_u8.shape[0])
    if total_frames <= 0:
        raise ValueError("Proxy frames must be non-empty.")

    cuts = detect_camera_cuts(
        frames_rgb_u8,
        mad_threshold=cut_mad_threshold,
        hist_threshold=cut_hist_threshold,
    )
    luma_all = _rgb_to_luma_f32(frames_rgb_u8)
    inter_frame_mad = (
        np.abs(luma_all[1:] - luma_all[:-1]).mean(axis=(1, 2))
        if total_frames > 1
        else np.zeros((0,), dtype=np.float32)
    )
    boundaries = [0, *cuts, total_frames]
    shots: list[ShotRoutingDecision] = []
    face_backend = "deterministic_fallback"

    for shot_idx in range(len(boundaries) - 1):
        s_start = boundaries[shot_idx]
        s_end = boundaries[shot_idx + 1]
        shot_len = s_end - s_start
        if shot_len <= 0:
            continue

        # Sample up to 6 evenly spaced frames per shot (< 2 s/song)
        k = min(6, shot_len)
        sample_indices = np.linspace(s_start, s_end - 1, num=k, dtype=np.int64)
        dark_vals: list[float] = []
        hf_vals: list[float] = []
        face_vals: list[float] = []

        for f_idx in sample_indices:
            frame = frames_rgb_u8[int(f_idx)]
            luma = luma_all[int(f_idx)]
            dark_vals.append(float((luma < DEFAULT_DARK_LUMA_CUTOFF).mean()))
            hf_vals.append(_compute_hf_energy(luma))

            yunet_res = _detect_face_ratio_yunet(frame, yunet_onnx_path=yunet_onnx_path)
            if yunet_res is not None:
                ratio, face_backend = yunet_res
                face_vals.append(ratio)
            else:
                face_vals.append(_detect_face_ratio_deterministic(frame))

        motion_vals = (
            [float(x) for x in inter_frame_mad[s_start : s_end - 1]]
            if shot_len > 1
            else []
        )
        shots.append(
            _classify_shot_metrics(
                shot_index=shot_idx,
                start_frame=s_start,
                end_frame=s_end,
                mode=mode,
                dark_vals=dark_vals,
                hf_vals=hf_vals,
                face_vals=face_vals,
                motion_vals=motion_vals,
            )
        )

    return _finalize_routing_plan(
        mode=mode,
        total_frames=total_frames,
        cuts=cuts,
        shots=shots,
        chunk_useful_ranges=chunk_useful_ranges,
        face_backend=face_backend,
        elapsed_s=time.monotonic() - t0,
    )


def _compute_luma_hist32(luma_2d: np.ndarray) -> np.ndarray:
    """Compute normalized 32-bin float32 luma histogram for a single 2D frame."""
    bins = np.clip((luma_2d * 31.999).astype(np.int32), 0, 31)
    hist = np.bincount(bins.ravel(), minlength=32).astype(np.float32)
    hist /= max(1.0, float(hist.sum()))
    return hist


def _classify_shot_metrics(
    *,
    shot_index: int,
    start_frame: int,
    end_frame: int,
    mode: VsrRoutingMode,
    dark_vals: list[float],
    hf_vals: list[float],
    face_vals: list[float],
    motion_vals: list[float] | None = None,
) -> ShotRoutingDecision:
    dark_frac = float(np.mean(dark_vals)) if dark_vals else 0.0
    hf_energy = float(np.mean(hf_vals)) if hf_vals else 0.0
    motion_energy = float(np.mean(motion_vals)) if motion_vals else 0.0
    face_ratio = float(np.max(face_vals)) if face_vals else 0.0
    has_face = face_ratio >= DEFAULT_FACE_AREA_CLOSEUP

    if mode == "fixed_2_5x":
        tier: ScaleTier = "2.5x"
        reason = "modo_fijo_2_5x"
    elif mode == "fixed_2_0x":
        tier = "2.0x"
        reason = "modo_fijo_2_0x"
    else:
        if has_face:
            tier = "2.5x"
            reason = "primer_plano_rostro"
        elif motion_energy >= DEFAULT_MOTION_FAST_THRESHOLD:
            tier = "2.0x"
            reason = "movimiento_rapido_2_0x"
        elif dark_frac >= DEFAULT_DARK_SMOKE_FRACTION and hf_energy < DEFAULT_HF_HIGH_THRESHOLD:
            tier = "2.0x"
            reason = "humo_oscuro_denso"
        elif hf_energy >= DEFAULT_HF_HIGH_THRESHOLD:
            tier = "2.5x"
            reason = "alta_textura_detalle"
        elif dark_frac >= 0.35 or hf_energy < DEFAULT_HF_LOW_THRESHOLD:
            tier = "2.0x"
            reason = "plano_general_o_contraluz"
        else:
            tier = "2.0x"
            reason = "plano_general_estandar_2_0x"

    return ShotRoutingDecision(
        shot_index=shot_index,
        start_frame=start_frame,
        end_frame=end_frame,
        scale_tier=tier,
        dark_smoke_fraction=dark_frac,
        hf_energy=hf_energy,
        face_area_ratio=face_ratio,
        has_closeup_face=has_face,
        reason=reason,
        motion_energy=motion_energy,
    )


def _finalize_routing_plan(
    *,
    mode: VsrRoutingMode,
    total_frames: int,
    cuts: list[int],
    shots: list[ShotRoutingDecision],
    chunk_useful_ranges: Sequence[tuple[int, int, int]] | None,
    face_backend: str,
    elapsed_s: float,
) -> VideoRoutingPlan:
    # Classify each Stage 1 chunk from its overlapping shots:
    # - Always promote to 2.5x if the chunk contains a close-up face (>=12f) or >=35% high-detail 2.5x shots.
    # - Route wide/dark/fast concert chunks to 2.0x (512x752 tiles -> ~91s VAEDecode vs ~153s).
    # - Avoid transitive contagion across fixed 600f boundaries while preserving single-shot continuity
    #   when an unbroken shot spans an entire chunk into an adjacent 2.5x chunk.
    per_chunk_scale: dict[int, ScaleTier] = {}
    frames_2x = sum(shot.frame_count for shot in shots if shot.scale_tier == "2.0x")
    if chunk_useful_ranges:
        sorted_chunks = sorted(chunk_useful_ranges, key=lambda item: item[1])
        shot_cuts = set(cuts)
        chunk_tiers: list[ScaleTier] = []
        chunk_has_internal_cut: list[bool] = []

        for _seg_idx, u_start, u_end in sorted_chunks:
            chunk_len = max(1, int(u_end) - int(u_start))
            has_internal = any(u_start < c < u_end for c in shot_cuts)
            chunk_has_internal_cut.append(has_internal)
            if mode == "fixed_2_5x":
                chunk_tiers.append("2.5x")
                continue
            if mode == "fixed_2_0x":
                chunk_tiers.append("2.0x")
                continue

            overlapping = [s for s in shots if s.end_frame > u_start and s.start_frame < u_end]
            if not overlapping:
                chunk_tiers.append("2.5x")
                continue

            face_frames = 0
            frames_25x = 0
            for shot in overlapping:
                ov = max(0, min(shot.end_frame, u_end) - max(shot.start_frame, u_start))
                if shot.has_closeup_face:
                    face_frames += ov
                if shot.scale_tier == "2.5x":
                    frames_25x += ov

            min_face_frames = min(
                DEFAULT_CHUNK_FACE_MIN_FRAMES,
                max(1, int(round(chunk_len * 0.15))),
            )
            if face_frames >= min_face_frames or (
                frames_25x / float(chunk_len)
            ) >= DEFAULT_CHUNK_PROMOTE_2_5X_FRACTION:
                chunk_tiers.append("2.5x")
            else:
                chunk_tiers.append("2.0x")

        # Local continuity guard: if an entire chunk lies within ONE unbroken shot (no internal cuts)
        # that continues directly across a non-cut boundary into a 2.5x neighbor, match its neighbor.
        if mode == "adaptive_2x_2_5x" and len(sorted_chunks) > 1:
            base_tiers = list(chunk_tiers)
            for i, (_seg_idx, u_start, _u_end) in enumerate(sorted_chunks):
                if base_tiers[i] != "2.0x" or chunk_has_internal_cut[i]:
                    continue
                if (
                    i + 1 < len(sorted_chunks)
                    and sorted_chunks[i + 1][1] not in shot_cuts
                    and base_tiers[i + 1] == "2.5x"
                ):
                    chunk_tiers[i] = "2.5x"
                elif i > 0 and u_start not in shot_cuts and base_tiers[i - 1] == "2.5x":
                    chunk_tiers[i] = "2.5x"

        frames_2x = 0
        for (seg_idx, u_start, u_end), tier in zip(sorted_chunks, chunk_tiers, strict=True):
            per_chunk_scale[int(seg_idx)] = tier
            if tier == "2.0x":
                frames_2x += max(0, int(u_end) - int(u_start))

    ratio_2x = frames_2x / float(max(1, total_frames))
    ratio_25x = 1.0 - ratio_2x
    # 512x752 vs 640x960 tiles saves 37.33% VAE pixels on 2.0x shots
    pixel_saving_pct = ratio_2x * 37.33

    return VideoRoutingPlan(
        routing_mode=mode,
        total_frames=total_frames,
        cut_frames=cuts,
        shots=shots,
        per_chunk_scale=per_chunk_scale,
        ratio_2_0x=ratio_2x,
        ratio_2_5x=ratio_25x,
        estimated_vae_pixel_saving_pct=pixel_saving_pct,
        face_detector_backend=face_backend,
        elapsed_s=elapsed_s,
    )


def analyze_proxy_stream(
    frames_iter: Iterable[np.ndarray],
    *,
    routing_mode: VsrRoutingMode = "adaptive_2x_2_5x",
    chunk_useful_ranges: Sequence[tuple[int, int, int]] | None = None,
    yunet_onnx_path: Path | None = None,
    cut_mad_threshold: float = DEFAULT_CUT_MAD_THRESHOLD,
    cut_hist_threshold: float = DEFAULT_CUT_HIST_THRESHOLD,
    sample_stride: int = 10,
    max_samples_per_shot: int = 6,
) -> VideoRoutingPlan:
    """Stream-classify ``320x240`` proxy frames in strict ``O(1)`` RAM (current + previous frame only).

    Never accumulates full video frames in Python lists or NumPy arrays. Only the current frame's
    luma/histogram and previous frame's luma/histogram are retained across iterations, plus at most
    ``max_samples_per_shot`` scalar metrics per active shot.
    """
    t0 = time.monotonic()
    mode = normalize_vsr_routing_mode(routing_mode)
    stride = max(1, int(sample_stride))
    max_samples = max(1, int(max_samples_per_shot))

    cuts: list[int] = []
    shots: list[ShotRoutingDecision] = []
    face_backend = "deterministic_fallback"

    prev_luma: np.ndarray | None = None
    prev_hist: np.ndarray | None = None
    shot_start = 0
    shot_dark: list[float] = []
    shot_hf: list[float] = []
    shot_face: list[float] = []
    shot_motion: list[float] = []
    total_frames = 0

    def _sample_frame_metrics(frame_rgb_u8: np.ndarray, luma_2d: np.ndarray) -> None:
        nonlocal face_backend
        shot_dark.append(float((luma_2d < DEFAULT_DARK_LUMA_CUTOFF).mean()))
        shot_hf.append(_compute_hf_energy(luma_2d))
        yunet_res = _detect_face_ratio_yunet(frame_rgb_u8, yunet_onnx_path=yunet_onnx_path)
        if yunet_res is not None:
            ratio, face_backend = yunet_res
            shot_face.append(ratio)
        else:
            shot_face.append(_detect_face_ratio_deterministic(frame_rgb_u8))

    for idx, frame in enumerate(frames_iter):
        if frame.ndim != 3 or frame.shape[-1] != 3:
            raise ValueError(f"Expected (H, W, 3) proxy frame, got {frame.shape}.")
        total_frames = idx + 1
        luma = _rgb_to_luma_f32(frame)
        hist = _compute_luma_hist32(luma)

        is_cut = False
        mad_val: float | None = None
        if idx > 0 and prev_luma is not None and prev_hist is not None:
            mad_val = float(np.abs(luma - prev_luma).mean())
            hist_l1 = 0.5 * float(np.abs(hist - prev_hist).sum())
            if mad_val >= cut_mad_threshold or hist_l1 >= cut_hist_threshold:
                is_cut = True

        if is_cut:
            shots.append(
                _classify_shot_metrics(
                    shot_index=len(shots),
                    start_frame=shot_start,
                    end_frame=idx,
                    mode=mode,
                    dark_vals=shot_dark,
                    hf_vals=shot_hf,
                    face_vals=shot_face,
                    motion_vals=shot_motion,
                )
            )
            cuts.append(idx)
            shot_start = idx
            shot_dark = []
            shot_hf = []
            shot_face = []
            shot_motion = []
        elif mad_val is not None and len(shot_motion) < max_samples * 4:
            shot_motion.append(mad_val)

        offset_in_shot = idx - shot_start
        if len(shot_dark) < max_samples and (offset_in_shot == 0 or offset_in_shot % stride == 0):
            _sample_frame_metrics(frame, luma)

        # Retain strictly O(1) state: only the previous frame's luma & histogram
        prev_luma = luma
        prev_hist = hist

    if total_frames <= 0:
        raise ValueError("Proxy frames must be non-empty.")

    shots.append(
        _classify_shot_metrics(
            shot_index=len(shots),
            start_frame=shot_start,
            end_frame=total_frames,
            mode=mode,
            dark_vals=shot_dark,
            hf_vals=shot_hf,
            face_vals=shot_face,
            motion_vals=shot_motion,
        )
    )

    return _finalize_routing_plan(
        mode=mode,
        total_frames=total_frames,
        cuts=cuts,
        shots=shots,
        chunk_useful_ranges=chunk_useful_ranges,
        face_backend=face_backend,
        elapsed_s=time.monotonic() - t0,
    )


def iter_proxy_rgb24_frames(
    video_path: Path,
    *,
    width: int = PROXY_WIDTH,
    height: int = PROXY_HEIGHT,
    start_sec: float = 0.0,
    max_frames: int | None = None,
) -> Iterator[np.ndarray]:
    """Yield ``320x240`` RGB24 proxy frames one at a time via streaming FFmpeg pipe (O(1) RAM)."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "2"]
    if start_sec > 0.0:
        cmd.extend(["-ss", f"{start_sec:.6f}"])
    cmd.extend(["-i", str(video_path)])
    if max_frames is not None:
        cmd.extend(["-frames:v", str(int(max_frames))])
    cmd.extend(
        [
            "-vf",
            f"scale={int(width)}:{int(height)}:flags=fast_bilinear",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
    )
    frame_bytes = int(width) * int(height) * 3
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=frame_bytes,
        **hidden_subprocess_kwargs(),
    )
    assert proc.stdout is not None and proc.stderr is not None
    yielded = 0
    buf = bytearray(frame_bytes)
    view = memoryview(buf)
    try:
        while True:
            filled = 0
            while filled < frame_bytes:
                chunk = proc.stdout.read(frame_bytes - filled)
                if not chunk:
                    break
                n = len(chunk)
                view[filled : filled + n] = chunk
                filled += n
            if filled < frame_bytes:
                break
            yielded += 1
            yield np.frombuffer(buf, dtype=np.uint8).reshape(int(height), int(width), 3).copy()
    finally:
        proc.stdout.close()
        stderr_data = proc.stderr.read()
        proc.stderr.close()
        returncode = proc.wait()
    if returncode != 0:
        raise RuntimeError(
            f"FFmpeg proxy decode failed for {video_path}: "
            f"{stderr_data.decode(errors='replace').strip()}"
        )
    if yielded <= 0:
        raise RuntimeError(f"FFmpeg proxy decode returned 0 frames for {video_path}")


def decode_proxy_rgb24(
    video_path: Path,
    *,
    width: int = PROXY_WIDTH,
    height: int = PROXY_HEIGHT,
    start_sec: float = 0.0,
    max_frames: int | None = None,
) -> np.ndarray:
    """Decode a small ``320x240`` RGB24 proxy clip into a single array (prefer ``iter_proxy_rgb24_frames``)."""
    frames = list(
        iter_proxy_rgb24_frames(
            video_path,
            width=width,
            height=height,
            start_sec=start_sec,
            max_frames=max_frames,
        )
    )
    return np.stack(frames, axis=0)


def classify_video_routing(
    video_path: Path,
    *,
    routing_mode: VsrRoutingMode = "adaptive_2x_2_5x",
    chunk_useful_ranges: Sequence[tuple[int, int, int]] | None = None,
    start_sec: float = 0.0,
    max_frames: int | None = None,
    yunet_onnx_path: Path | None = None,
) -> VideoRoutingPlan:
    """Run full Stage 1 streaming proxy decode + shot-boundary adaptive complexity classification (O(1) RAM)."""
    mode = normalize_vsr_routing_mode(routing_mode)
    if mode == "fixed_2_5x" and chunk_useful_ranges is not None:
        total = max((u_end for _, _, u_end in chunk_useful_ranges), default=max_frames or 1)
        return VideoRoutingPlan(
            routing_mode=mode,
            total_frames=total,
            cut_frames=[],
            shots=[
                ShotRoutingDecision(
                    shot_index=0,
                    start_frame=0,
                    end_frame=total,
                    scale_tier="2.5x",
                    dark_smoke_fraction=0.0,
                    hf_energy=0.0,
                    face_area_ratio=0.0,
                    has_closeup_face=False,
                    reason="modo_fijo_2_5x",
                )
            ],
            per_chunk_scale={int(idx): "2.5x" for idx, _, _ in chunk_useful_ranges},
            ratio_2_0x=0.0,
            ratio_2_5x=1.0,
            estimated_vae_pixel_saving_pct=0.0,
            face_detector_backend="bypass_fixed_2_5x",
            elapsed_s=0.0,
        )

    return analyze_proxy_stream(
        iter_proxy_rgb24_frames(
            video_path,
            width=PROXY_WIDTH,
            height=PROXY_HEIGHT,
            start_sec=start_sec,
            max_frames=max_frames,
        ),
        routing_mode=mode,
        chunk_useful_ranges=chunk_useful_ranges,
        yunet_onnx_path=yunet_onnx_path,
    )


# ---------------------------------------------------------------------------
# Masked 2.0x (1440x960) -> Uniform 1800x1200 Finisher (SPAN 2x / Guided LCE+CAS)
# ---------------------------------------------------------------------------


def upscale_2x_to_canvas_masked(
    frames_thwc: torch.Tensor,
    *,
    target_h: int = 1200,
    target_w: int = 1800,
    cas_strength: float = 0.28,
    use_span_if_available: bool = True,
    span_weights_path: Path | None = None,
    batch_frames: int = 8,
) -> tuple[torch.Tensor, str]:
    """Upscale ``2.0x`` restored frames (``1440x960``) to exact uniform ``1800x1200`` canvas.

    - Strictly ``torch.no_grad()`` and rejects ``BF16`` (FP16/FP32 only).
    - Uses ``2xSPAN_ch48_clean`` (if weights exist and ``use_span_if_available`` is True) or
      masked Guided LCE+CAS detail refinement gated by a dark-smoke protection mask so dark
      concert haze is never sharpened into noise while real edges stay crisp.
    - Returns ``(upscaled_thwc, finisher_backend_name)`` with exact shape
      ``(T, target_h, target_w, 3)`` matching input dtype (FP16 or FP32).
    """
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        if frames_thwc.dtype == torch.bfloat16:
            raise ValueError("Prohibido ADR-10: upscale_2x_to_canvas_masked no admite BF16.")
        if frames_thwc.ndim != 4 or frames_thwc.shape[-1] != 3:
            raise ValueError(f"Expected (T, H, W, 3) tensor, got {tuple(frames_thwc.shape)}.")

        orig_dtype = frames_thwc.dtype
        orig_device = frames_thwc.device
        t_total, src_h, src_w, _ = frames_thwc.shape
        if src_h == target_h and src_w == target_w:
            return frames_thwc, "native_passthrough"

        # Attempt real 2xSPAN_ch48_clean refiner if weights are available on disk
        span_refiner = None
        backend_name = "masked_guided_lce_cas"
        if use_span_if_available:
            try:
                from core.color_and_vfi.smart_cinema import (
                    DEFAULT_SPAN_WEIGHTS_PATH,
                    Span2xDetailRefiner,
                )

                w_path = span_weights_path or DEFAULT_SPAN_WEIGHTS_PATH
                if w_path.is_file():
                    span_refiner = Span2xDetailRefiner(weights_path=w_path)
                    if getattr(span_refiner, "available", False):
                        backend_name = "masked_span2x_ch48"
                    else:
                        span_refiner = None
            except Exception:
                span_refiner = None

        compute_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        out = torch.empty((t_total, target_h, target_w, 3), dtype=orig_dtype, device=orig_device)

        for start in range(0, t_total, max(1, int(batch_frames))):
            end = min(start + max(1, int(batch_frames)), t_total)
            chunk_bchw = (
                frames_thwc[start:end]
                .to(device=compute_device, dtype=torch.float32)
                .permute(0, 3, 1, 2)
                .contiguous()
            )
            # Base antialiased bicubic upscale from 1440x960 -> 1800x1200 (1.25x)
            upscaled = F.interpolate(
                chunk_bchw,
                size=(target_h, target_w),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            ).clamp_(0.0, 1.0)

            # Dual dark-smoke protection mask: suppress micro-sharpening in dark smooth haze (Y < 0.14)
            luma = (
                0.2126 * upscaled[:, 0:1]
                + 0.7152 * upscaled[:, 1:2]
                + 0.0722 * upscaled[:, 2:3]
            )
            luma_gate = ((luma - 0.10) / 0.16).clamp(0.0, 1.0)
            luma_gate = luma_gate * luma_gate * (3.0 - 2.0 * luma_gate)

            # Local detail / edge energy mask via 3x3 average residual
            blur_3 = F.avg_pool2d(upscaled, kernel_size=3, stride=1, padding=1)
            hp = upscaled - blur_3
            edge_mag = hp.abs().mean(dim=1, keepdim=True)
            edge_gate = ((edge_mag - 0.004) / 0.024).clamp(0.0, 1.0)
            detail_mask = luma_gate * edge_gate

            if span_refiner is not None and hasattr(span_refiner, "refine_highpass"):
                try:
                    refined = span_refiner.refine_highpass(upscaled, detail_mask=detail_mask)
                except Exception:
                    refined = (upscaled + float(cas_strength) * hp * detail_mask).clamp(0.0, 1.0)
            else:
                # Guided LCE + CAS high-pass detail recovery strictly within non-smoke edges
                refined = (upscaled + float(cas_strength) * hp * detail_mask).clamp(0.0, 1.0)

            out[start:end] = refined.permute(0, 2, 3, 1).to(device=orig_device, dtype=orig_dtype)

        return out, backend_name
