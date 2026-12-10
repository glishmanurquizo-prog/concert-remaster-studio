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
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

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

# Real camera cut & complexity thresholds (calibrated on concert footage)
DEFAULT_CUT_MAD_THRESHOLD: float = 0.08
DEFAULT_CUT_HIST_THRESHOLD: float = 0.35
DEFAULT_DARK_LUMA_CUTOFF: float = 0.15
DEFAULT_DARK_SMOKE_FRACTION: float = 0.55
DEFAULT_HF_HIGH_THRESHOLD: float = 0.042
DEFAULT_HF_LOW_THRESHOLD: float = 0.022
DEFAULT_FACE_AREA_CLOSEUP: float = 0.028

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
    # Standard YCbCr skin-tone cluster with warm luminance and non-saturated red spotlight guard
    skin_mask = (
        (y_val > 45.0)
        & (y_val < 235.0)
        & (cb >= 77.0)
        & (cb <= 127.0)
        & (cr >= 133.0)
        & (cr <= 173.0)
        & (r > g)
        & (r > b)
    )
    skin_frac = float(skin_mask.mean())
    if skin_frac < 0.025:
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
            luma = _rgb_to_luma_f32(frame)
            dark_vals.append(float((luma < DEFAULT_DARK_LUMA_CUTOFF).mean()))
            hf_vals.append(_compute_hf_energy(luma))

            yunet_res = _detect_face_ratio_yunet(frame, yunet_onnx_path=yunet_onnx_path)
            if yunet_res is not None:
                ratio, face_backend = yunet_res
                face_vals.append(ratio)
            else:
                face_vals.append(_detect_face_ratio_deterministic(frame))

        dark_frac = float(np.mean(dark_vals))
        hf_energy = float(np.mean(hf_vals))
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
            elif dark_frac >= DEFAULT_DARK_SMOKE_FRACTION and hf_energy < DEFAULT_HF_HIGH_THRESHOLD:
                tier = "2.0x"
                reason = "humo_oscuro_denso"
            elif hf_energy < DEFAULT_HF_LOW_THRESHOLD:
                tier = "2.0x"
                reason = "plano_abierto_baja_textura"
            elif hf_energy >= DEFAULT_HF_HIGH_THRESHOLD:
                tier = "2.5x"
                reason = "alta_textura_detalle"
            elif dark_frac >= 0.45:
                tier = "2.0x"
                reason = "contraluz_humo"
            else:
                tier = "2.5x"
                reason = "detalle_estandar_2_5x"

        shots.append(
            ShotRoutingDecision(
                shot_index=shot_idx,
                start_frame=s_start,
                end_frame=s_end,
                scale_tier=tier,
                dark_smoke_fraction=dark_frac,
                hf_energy=hf_energy,
                face_area_ratio=face_ratio,
                has_closeup_face=has_face,
                reason=reason,
            )
        )

    # Adjacent chunks spanning the same shot must use the same scale. A mixed
    # chunk promotes its entire group to 2.5x until an exact cut at a boundary.
    per_chunk_scale: dict[int, ScaleTier] = {}
    frames_2x = sum(shot.frame_count for shot in shots if shot.scale_tier == "2.0x")
    if chunk_useful_ranges:
        groups: list[list[tuple[int, int, int]]] = []
        shot_cuts = set(cuts)
        for chunk in sorted(chunk_useful_ranges, key=lambda item: item[1]):
            if not groups or chunk[1] in shot_cuts:
                groups.append([])
            groups[-1].append(chunk)
        frames_2x = 0
        for group in groups:
            start, end = group[0][1], group[-1][2]
            overlapping = [shot for shot in shots if shot.end_frame > start and shot.start_frame < end]
            tier = "2.0x" if overlapping and all(shot.scale_tier == "2.0x" for shot in overlapping) else "2.5x"
            for seg_idx, u_start, u_end in group:
                per_chunk_scale[int(seg_idx)] = tier
                if tier == "2.0x":
                    frames_2x += u_end - u_start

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
        elapsed_s=time.monotonic() - t0,
    )


def decode_proxy_rgb24(
    video_path: Path,
    *,
    width: int = PROXY_WIDTH,
    height: int = PROXY_HEIGHT,
    start_sec: float = 0.0,
    max_frames: int | None = None,
) -> np.ndarray:
    """Decode an ultrafast ``320x240`` RGB24 proxy via FFmpeg (never uses ``cv2.VideoCapture``)."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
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
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg proxy decode failed for {video_path}: "
            f"{proc.stderr.decode(errors='replace').strip()}"
        )
    frame_bytes = int(width) * int(height) * 3
    n_frames = len(proc.stdout) // frame_bytes
    if n_frames <= 0:
        raise RuntimeError(f"FFmpeg proxy decode returned 0 frames for {video_path}")
    raw = proc.stdout[: n_frames * frame_bytes]
    return np.frombuffer(raw, dtype=np.uint8).reshape(n_frames, int(height), int(width), 3).copy()


def classify_video_routing(
    video_path: Path,
    *,
    routing_mode: VsrRoutingMode = "adaptive_2x_2_5x",
    chunk_useful_ranges: Sequence[tuple[int, int, int]] | None = None,
    start_sec: float = 0.0,
    max_frames: int | None = None,
    yunet_onnx_path: Path | None = None,
) -> VideoRoutingPlan:
    """Run full Stage 1 proxy decode + shot-boundary adaptive complexity classification."""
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

    proxy = decode_proxy_rgb24(
        video_path,
        width=PROXY_WIDTH,
        height=PROXY_HEIGHT,
        start_sec=start_sec,
        max_frames=max_frames,
    )
    return analyze_proxy_frames(
        proxy,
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
