"""Forensic QA detectors for Concert Remaster Studio (ADR-06): SeamAuditor & VisualMetrics.

Strictly decodes 10-bit/8-bit video streams via FFmpeg rawvideo pipes (never ``cv2.VideoCapture``)
into NumPy arrays for:
- ``SeamAuditor``: boundary luma/chroma jump inspection at 600f/1200f segment seams.
- ``VisualMetrics``: fast-gate black/smoke floor, frozen/black frame check, and overscan-immune
  2D FFT anti-checkerboard spectral ratio (evaluating the 2nd highest value across 6 frames).
"""

from __future__ import annotations

import math
import subprocess
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from core.process_utils import hidden_subprocess_kwargs

QAStatus = Literal["PASS", "WARN", "FAIL"]


class SeamAlert(BaseModel):
    """Clickable boundary seam inspection record."""

    frame: int
    pair_label: str
    timestamp_sec: float
    delta_luma: float
    delta_chroma: float
    z_score: float
    status: QAStatus
    message: str
    source_delta_luma: float | None = None
    source_delta_chroma: float | None = None


class SeamAuditReport(BaseModel):
    """Aggregated segment-boundary seam audit report."""

    status: QAStatus
    segment_size: int
    seams_checked: int
    max_delta_luma: float = 0.0
    max_delta_chroma: float = 0.0
    alerts: list[SeamAlert] = Field(default_factory=list)


class VisualAlert(BaseModel):
    """Clickable visual fast-gate anomaly alert."""

    frame: int
    timestamp_sec: float
    category: Literal["black_frame", "frozen_frame", "checkerboard_fft", "smoke_floor"]
    status: QAStatus
    metric_value: float
    message: str
    source_mean_luma: float | None = None


class VisualMetricsReport(BaseModel):
    """Fast-gate visual sanity, smoke/black floor, frozen check, and 2D FFT spectral report."""

    status: QAStatus
    sampled_frames: int
    black_frames_detected: int = 0
    frozen_pairs_detected: int = 0
    mean_luma: float = 0.0
    std_luma: float = 0.0
    black_floor_p05: float = 0.0
    fft_hpr_nyq_diag_db_2nd_max: float = 0.0
    fft_hpr_per_frame: list[dict[str, float | int]] = Field(default_factory=list)
    alerts: list[VisualAlert] = Field(default_factory=list)


def _worst_status(statuses: Sequence[QAStatus]) -> QAStatus:
    if "FAIL" in statuses:
        return "FAIL"
    if "WARN" in statuses:
        return "WARN"
    return "PASS"


def _rgb_to_ycbcr_bt709(rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert ``(H, W, 3)`` uint8 RGB to normalized BT.709 ``(Y, Cb, Cr)`` float32 arrays."""
    rgb = rgb_u8.astype(np.float32) / 255.0
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = (b - y) / 1.8556
    cr = (r - y) / 1.5748
    return y, cb, cr


def _decode_rgb24_frames_by_indices(
    video_path: Path,
    frame_indices: Sequence[int],
    *,
    fps: Fraction,
    scale_w: int,
    scale_h: int,
) -> dict[int, np.ndarray]:
    """Decode specific 0-based frame indices via FFmpeg into ``(H, W, 3)`` uint8 arrays."""
    unique_sorted = sorted({int(i) for i in frame_indices if i >= 0})
    if not unique_sorted:
        return {}

    # For small contiguous windows, seek near start and decode sequentially (fast & exact)
    span = unique_sorted[-1] - unique_sorted[0] + 1
    frame_bytes = scale_w * scale_h * 3
    fps_f = float(fps) if float(fps) > 0 else 29.97

    if span <= 32:
        start_idx = unique_sorted[0]
        start_sec = max(0.0, start_idx / fps_f)
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
        if start_idx > 0:
            cmd.extend(["-ss", f"{start_sec:.6f}"])
        cmd.extend(
            [
                "-i",
                str(video_path),
                "-frames:v",
                str(span),
                "-vf",
                f"scale={scale_w}:{scale_h}:flags=bicubic,format=rgb24",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ]
        )
        proc = subprocess.run(
            cmd, capture_output=True, timeout=30, check=False, **hidden_subprocess_kwargs()
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"FFmpeg decode failed for {video_path}: {proc.stderr.decode(errors='replace').strip()}"
            )
        decoded_count = len(proc.stdout) // frame_bytes
        if decoded_count <= 0:
            return {}
        buf = np.frombuffer(proc.stdout[: decoded_count * frame_bytes], dtype=np.uint8).reshape(
            decoded_count, scale_h, scale_w, 3
        )
        out: dict[int, np.ndarray] = {}
        for idx in unique_sorted:
            rel = idx - start_idx
            if 0 <= rel < decoded_count:
                out[idx] = buf[rel].copy()
        return out

    # Scattered frame indices: seek individually (very fast for 6-12 frames on long concerts)
    results: dict[int, np.ndarray] = {}
    for idx in unique_sorted:
        ts = max(0.0, idx / fps_f)
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{ts:.6f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            f"scale={scale_w}:{scale_h}:flags=bicubic,format=rgb24",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        proc = subprocess.run(
            cmd, capture_output=True, timeout=20, check=False, **hidden_subprocess_kwargs()
        )
        if proc.returncode == 0 and len(proc.stdout) >= frame_bytes:
            results[idx] = (
                np.frombuffer(proc.stdout[:frame_bytes], dtype=np.uint8)
                .reshape(scale_h, scale_w, 3)
                .copy()
            )
    return results


def _probe_video_fps_safe(video_path: Path) -> Fraction:
    """Probe rational FPS via ffprobe with safe 29.97p fallback."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=r_frame_rate",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
        **hidden_subprocess_kwargs(),
    )
    raw = (proc.stdout or "").strip().splitlines()
    if proc.returncode == 0 and raw:
        try:
            frac = Fraction(raw[0].strip())
            if frac > 0:
                return frac
        except (ValueError, ZeroDivisionError):
            pass
    return Fraction(30000, 1001)


def _decode_rgb24_frame_at_timestamp(
    video_path: Path,
    timestamp_sec: float,
    *,
    scale_w: int,
    scale_h: int,
) -> np.ndarray | None:
    """Decode a single RGB24 frame at ``timestamp_sec`` from ``video_path`` via FFmpeg."""
    frame_bytes = scale_w * scale_h * 3
    ts = max(0.0, float(timestamp_sec))
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        *(["-ss", f"{ts:.6f}"] if ts > 0.0 else []),
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-vf",
        f"scale={scale_w}:{scale_h}:flags=bicubic,format=rgb24",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    proc = subprocess.run(
        cmd, capture_output=True, timeout=20, check=False, **hidden_subprocess_kwargs()
    )
    if proc.returncode == 0 and len(proc.stdout) >= frame_bytes:
        return (
            np.frombuffer(proc.stdout[:frame_bytes], dtype=np.uint8)
            .reshape(scale_h, scale_w, 3)
            .copy()
        )
    return None


def compute_checkerboard_hpr_db(luma_2d: np.ndarray) -> float:
    """Compute overscan-immune 2D FFT Nyquist-diagonal high-frequency power ratio (dB).

    Implements ADR-06 anti-checkerboard detector:
    1. Active-area crop immune to dark overscan borders (p95 threshold + inset up to 16 px).
    2. Discrete 2D Laplacian (``ksize=1``).
    3. 2D Hann window + ``rfft2`` (up to ``1024x1024``).
    4. Ratio in dB of diagonal Nyquist corner energy vs mid-frequency baseline energy.
    """
    h, w = luma_2d.shape
    if h < 16 or w < 16:
        return 0.0

    # Active crop ignoring near-black overscan bars
    row_p95 = np.percentile(luma_2d, 95, axis=1)
    col_p95 = np.percentile(luma_2d, 95, axis=0)
    active_rows = np.where(row_p95 > 0.02)[0]
    active_cols = np.where(col_p95 > 0.02)[0]
    if active_rows.size >= 16 and active_cols.size >= 16:
        y0, y1 = int(active_rows[0]), int(active_rows[-1]) + 1
        x0, x1 = int(active_cols[0]), int(active_cols[-1]) + 1
    else:
        y0, y1, x0, x1 = 0, h, 0, w

    inset_y = min(16, max(0, (y1 - y0 - 16) // 4))
    inset_x = min(16, max(0, (x1 - x0 - 16) // 4))
    crop = luma_2d[y0 + inset_y : y1 - inset_y, x0 + inset_x : x1 - inset_x].astype(np.float32)
    ch, cw = crop.shape
    if ch < 8 or cw < 8:
        return 0.0

    # 2D discrete Laplacian (ksize=1)
    lap = (
        -4.0 * crop[1:-1, 1:-1]
        + crop[:-2, 1:-1]
        + crop[2:, 1:-1]
        + crop[1:-1, :-2]
        + crop[1:-1, 2:]
    )
    lh, lw = lap.shape
    if lh < 6 or lw < 6:
        return 0.0

    # Zero-mean + 2D Hann window
    lap = lap - float(lap.mean())
    win = np.outer(np.hanning(lh).astype(np.float32), np.hanning(lw).astype(np.float32))
    windowed = lap * win

    # Choose power-of-2 FFT size up to 1024 for speed and resolution
    fft_n = 1024 if max(lh, lw) >= 512 else 512 if max(lh, lw) >= 256 else 256
    spec = np.abs(np.fft.rfft2(windowed, s=(fft_n, fft_n))) ** 2

    fy = np.abs(np.fft.fftfreq(fft_n))[:, None]
    fx = np.abs(np.fft.rfftfreq(fft_n))[None, :]
    radial = np.hypot(fy, fx)

    # Diagonal Nyquist corner where 2x2 pixel checkerboard concentrates (|fx|,|fy| >= 0.42)
    nyq_diag_mask = (fy >= 0.42) & (fx >= 0.42)
    mid_band_mask = (radial >= 0.14) & (radial <= 0.34)

    nyq_energy = float(spec[nyq_diag_mask].mean()) if np.any(nyq_diag_mask) else 0.0
    mid_energy = float(spec[mid_band_mask].mean()) if np.any(mid_band_mask) else 1e-12

    if nyq_energy <= 1e-12 and mid_energy <= 1e-12:
        return 0.0
    ratio = (nyq_energy + 1e-12) / (mid_energy + 1e-12)
    return round(10.0 * math.log10(max(ratio, 1e-12)), 3)


class SeamAuditor:
    """Audits segment boundaries (``599|600``, ``1199|1200``, ...) for luma/chroma steps."""

    def __init__(
        self,
        *,
        luma_warn: float = 0.06,
        luma_fail: float = 0.14,
        chroma_warn: float = 0.035,
        chroma_fail: float = 0.08,
        z_warn: float = 2.5,
        z_fail: float = 4.0,
        source_cut_ratio: float = 0.65,
    ) -> None:
        self.luma_warn = luma_warn
        self.luma_fail = luma_fail
        self.chroma_warn = chroma_warn
        self.chroma_fail = chroma_fail
        self.z_warn = z_warn
        self.z_fail = z_fail
        self.source_cut_ratio = source_cut_ratio

    def audit(
        self,
        video_path: Path,
        *,
        total_frames: int,
        fps: Fraction = Fraction(30000, 1001),
        segment_size: int | None = None,
        boundary_frames: Sequence[int] | None = None,
        window_radius: int = 4,
        analysis_width: int = 360,
        analysis_height: int = 240,
        premaster_path: Path | None = None,
        canary_start_sec: float = 0.0,
    ) -> SeamAuditReport:
        """Inspect luma and chroma continuity across every segment boundary."""
        effective_seg = (
            int(segment_size)
            if segment_size is not None
            else (1200 if fps >= Fraction(50, 1) else 600)
        )
        if boundary_frames is not None:
            boundaries = [int(b) for b in boundary_frames if 1 <= int(b) < total_frames]
        else:
            boundaries = list(range(effective_seg, total_frames, effective_seg))

        if not boundaries:
            return SeamAuditReport(
                status="PASS",
                segment_size=effective_seg,
                seams_checked=0,
                max_delta_luma=0.0,
                max_delta_chroma=0.0,
                alerts=[],
            )

        fps_f = float(fps) if float(fps) > 0 else 29.97
        src_path = Path(premaster_path) if premaster_path is not None else None
        has_premaster = src_path is not None and src_path.is_file()
        src_fps: Fraction | None = None
        alerts: list[SeamAlert] = []
        max_dl = 0.0
        max_dc = 0.0

        for b in boundaries:
            lo = max(0, b - window_radius)
            hi = min(total_frames - 1, b + window_radius - 1)
            indices = list(range(lo, hi + 1))
            frames = _decode_rgb24_frames_by_indices(
                video_path,
                indices,
                fps=fps,
                scale_w=analysis_width,
                scale_h=analysis_height,
            )
            if (b - 1) not in frames or b not in frames:
                continue

            # Compute per-frame mean Y, Cb, Cr across the local window
            sorted_idx = sorted(frames.keys())
            means: dict[int, tuple[float, float, float]] = {}
            for idx in sorted_idx:
                y, cb, cr = _rgb_to_ycbcr_bt709(frames[idx])
                means[idx] = (float(y.mean()), float(cb.mean()), float(cr.mean()))

            y_prev, cb_prev, cr_prev = means[b - 1]
            y_curr, cb_curr, cr_curr = means[b]
            delta_luma = abs(y_curr - y_prev)
            delta_chroma = math.hypot(cb_curr - cb_prev, cr_curr - cr_prev)

            # Local baseline differences excluding the seam itself for MAD Z-score
            neighbor_luma_diffs: list[float] = []
            for left_i, right_i in zip(sorted_idx, sorted_idx[1:], strict=False):
                if right_i - left_i == 1 and right_i != b:
                    neighbor_luma_diffs.append(abs(means[right_i][0] - means[left_i][0]))

            if neighbor_luma_diffs:
                arr = np.array(neighbor_luma_diffs, dtype=np.float32)
                med = float(np.median(arr))
                mad = float(np.median(np.abs(arr - med)))
                scale = max(1.4826 * mad, 0.005)
                z_score = (delta_luma - med) / scale
            else:
                z_score = delta_luma / 0.01

            max_dl = max(max_dl, delta_luma)
            max_dc = max(max_dc, delta_chroma)

            if (
                (delta_luma >= self.luma_fail or delta_chroma >= self.chroma_fail)
                and (z_score >= self.z_fail or delta_luma >= 0.22 or delta_chroma >= 0.12)
            ):
                st: QAStatus = "FAIL"
                msg = (
                    f"Salto severo en costura {b - 1}|{b}: "
                    f"dL={delta_luma:.4f}, dC={delta_chroma:.4f}, Z={z_score:.2f}."
                )
            elif (
                (delta_luma >= self.luma_warn or delta_chroma >= self.chroma_warn)
                and (z_score >= self.z_warn or delta_luma >= 0.10 or delta_chroma >= 0.06)
            ):
                st = "WARN"
                msg = (
                    f"Variacion perceptible en costura {b - 1}|{b}: "
                    f"dL={delta_luma:.4f}, dC={delta_chroma:.4f}, Z={z_score:.2f}."
                )
            else:
                st = "PASS"
                msg = (
                    f"Costura {b - 1}|{b} continua "
                    f"(dL={delta_luma:.4f}, dC={delta_chroma:.4f})."
                )

            src_dl: float | None = None
            src_dc: float | None = None
            if st in ("FAIL", "WARN") and has_premaster and src_path is not None:
                if src_fps is None:
                    src_fps = _probe_video_fps_safe(src_path)
                boundary_ts = max(0.0, float(canary_start_sec) + (b / fps_f))
                src_b = max(1, int(round(boundary_ts * float(src_fps))))
                src_indices = list(range(max(0, src_b - 2), src_b + 3))
                try:
                    src_frames = _decode_rgb24_frames_by_indices(
                        src_path,
                        src_indices,
                        fps=src_fps,
                        scale_w=analysis_width,
                        scale_h=analysis_height,
                    )
                except Exception:
                    src_frames = {}
                if src_frames:
                    src_means: dict[int, tuple[float, float, float]] = {}
                    for s_idx, s_arr in src_frames.items():
                        sy, scb, scr = _rgb_to_ycbcr_bt709(s_arr)
                        src_means[s_idx] = (float(sy.mean()), float(scb.mean()), float(scr.mean()))
                    cand_dl: list[float] = []
                    cand_dc: list[float] = []
                    for k in (src_b - 1, src_b, src_b + 1):
                        if (k - 1) in src_means and k in src_means:
                            cand_dl.append(abs(src_means[k][0] - src_means[k - 1][0]))
                            cand_dc.append(
                                math.hypot(
                                    src_means[k][1] - src_means[k - 1][1],
                                    src_means[k][2] - src_means[k - 1][2],
                                )
                            )
                    if cand_dl:
                        src_dl = max(cand_dl)
                        src_dc = max(cand_dc)
                        luma_cut_in_src = (
                            delta_luma >= self.luma_warn
                            and src_dl >= self.source_cut_ratio * delta_luma
                        )
                        chroma_cut_in_src = (
                            delta_luma < self.luma_warn
                            and delta_chroma >= self.chroma_warn
                            and src_dc >= self.source_cut_ratio * delta_chroma
                        )
                        if luma_cut_in_src or chroma_cut_in_src:
                            st = "PASS"
                            msg = (
                                f"Costura {b - 1}|{b}: corte/flash presente en origen "
                                f"(dL={delta_luma:.4f}, dL_src={src_dl:.4f}, "
                                f"dC={delta_chroma:.4f}, Z={z_score:.2f})."
                            )
                        else:
                            msg = (
                                f"{msg[:-1]} (Premaster dL_src={src_dl:.4f}, dC_src={src_dc:.4f})."
                            )

            alerts.append(
                SeamAlert(
                    frame=b,
                    pair_label=f"{b - 1}|{b}",
                    timestamp_sec=round(b / fps_f, 3),
                    delta_luma=round(delta_luma, 5),
                    delta_chroma=round(delta_chroma, 5),
                    z_score=round(float(z_score), 3),
                    status=st,
                    message=msg,
                    source_delta_luma=round(src_dl, 5) if src_dl is not None else None,
                    source_delta_chroma=round(src_dc, 5) if src_dc is not None else None,
                )
            )

        overall = _worst_status([a.status for a in alerts]) if alerts else "PASS"
        return SeamAuditReport(
            status=overall,
            segment_size=effective_seg,
            seams_checked=len(alerts),
            max_delta_luma=round(max_dl, 5),
            max_delta_chroma=round(max_dc, 5),
            alerts=alerts,
        )


class VisualMetrics:
    """Fast-gate visual auditor: smoke/black floor, black/frozen frames, 2D FFT anti-checkerboard."""

    def __init__(
        self,
        *,
        min_mean_luma: float = 0.008,
        min_std_luma: float = 0.004,
        fft_warn_db: float = 15.0,
        fft_fail_db: float = 26.0,
    ) -> None:
        self.min_mean_luma = min_mean_luma
        self.min_std_luma = min_std_luma
        self.fft_warn_db = fft_warn_db
        self.fft_fail_db = fft_fail_db

    def fast_gate(
        self,
        video_path: Path,
        *,
        total_frames: int,
        fps: Fraction = Fraction(30000, 1001),
        sample_count: int = 6,
        analysis_width: int = 640,
        analysis_height: int = 426,
        premaster_path: Path | None = None,
        canary_start_sec: float = 0.0,
    ) -> VisualMetricsReport:
        """Run fast-gate visual sampling on the sealed master video."""
        if total_frames <= 0:
            return VisualMetricsReport(
                status="FAIL",
                sampled_frames=0,
                alerts=[
                    VisualAlert(
                        frame=0,
                        timestamp_sec=0.0,
                        category="black_frame",
                        status="FAIL",
                        metric_value=0.0,
                        message="Video sin cuadros decodificables.",
                    )
                ],
            )

        fps_f = float(fps) if float(fps) > 0 else 29.97
        k = max(1, min(sample_count, total_frames))
        if k == 1:
            sample_indices = [0]
        else:
            raw_pts = np.linspace(0, max(0, total_frames - 1), num=k)
            sample_indices = sorted({int(round(float(x))) for x in raw_pts})

        # Add 3 adjacent follow-up frames to check for frozen/duplicated frames
        pair_bases = [idx for idx in sample_indices[:3] if idx + 1 < total_frames]
        decode_indices = sorted(set(sample_indices) | {idx + 1 for idx in pair_bases})

        frames = _decode_rgb24_frames_by_indices(
            video_path,
            decode_indices,
            fps=fps,
            scale_w=analysis_width,
            scale_h=analysis_height,
        )
        if not frames:
            return VisualMetricsReport(
                status="FAIL",
                sampled_frames=0,
                alerts=[
                    VisualAlert(
                        frame=0,
                        timestamp_sec=0.0,
                        category="black_frame",
                        status="FAIL",
                        metric_value=0.0,
                        message="FFmpeg no devolvio cuadros para muestreo visual.",
                    )
                ],
            )

        alerts: list[VisualAlert] = []
        luma_means: list[float] = []
        luma_stds: list[float] = []
        black_p05s: list[float] = []
        fft_entries: list[dict[str, float | int]] = []
        black_frames = 0

        src_path = Path(premaster_path) if premaster_path is not None else None
        has_premaster = src_path is not None and src_path.is_file()

        for idx in sample_indices:
            arr = frames.get(idx)
            if arr is None:
                continue
            y, _, _ = _rgb_to_ycbcr_bt709(arr)
            mean_y = float(y.mean())
            std_y = float(y.std())
            p05_y = float(np.percentile(y, 5))
            luma_means.append(mean_y)
            luma_stds.append(std_y)
            black_p05s.append(p05_y)

            if mean_y < self.min_mean_luma or std_y < self.min_std_luma:
                src_mean_y: float | None = None
                legitimate_blackout = False
                if has_premaster and src_path is not None:
                    src_ts = max(0.0, float(canary_start_sec) + (idx / fps_f))
                    src_arr = _decode_rgb24_frame_at_timestamp(
                        src_path,
                        src_ts,
                        scale_w=analysis_width,
                        scale_h=analysis_height,
                    )
                    if src_arr is not None:
                        y_src, _, _ = _rgb_to_ycbcr_bt709(src_arr)
                        src_mean_y = float(y_src.mean())
                        src_std_y = float(y_src.std())
                        dark_ref_thresh = max(self.min_mean_luma * 2.5, 0.025)
                        flat_ref_thresh = max(self.min_std_luma * 2.5, 0.012)
                        legitimate_blackout = (
                            mean_y < self.min_mean_luma and src_mean_y < dark_ref_thresh
                        ) or (
                            std_y < self.min_std_luma
                            and (src_std_y < flat_ref_thresh or src_mean_y < dark_ref_thresh)
                        )

                if legitimate_blackout and src_mean_y is not None:
                    alerts.append(
                        VisualAlert(
                            frame=idx,
                            timestamp_sec=round(idx / fps_f, 3),
                            category="black_frame",
                            status="PASS",
                            metric_value=round(mean_y, 5),
                            source_mean_luma=round(src_mean_y, 5),
                            message=(
                                f"Apagon legitimo de concierto en frame {idx} "
                                f"(Master mean={mean_y:.4f}, Premaster mean={src_mean_y:.4f})."
                            ),
                        )
                    )
                else:
                    black_frames += 1
                    src_note = (
                        f"; Premaster mean={src_mean_y:.4f}"
                        if src_mean_y is not None
                        else ""
                    )
                    alerts.append(
                        VisualAlert(
                            frame=idx,
                            timestamp_sec=round(idx / fps_f, 3),
                            category="black_frame",
                            status="FAIL",
                            metric_value=round(mean_y, 5),
                            source_mean_luma=round(src_mean_y, 5) if src_mean_y is not None else None,
                            message=(
                                f"Posible cuadro negro o plano en frame {idx} "
                                f"(mean={mean_y:.4f}, std={std_y:.4f}{src_note})."
                            ),
                        )
                    )

            hpr_db = compute_checkerboard_hpr_db(y)
            fft_entries.append({"frame": idx, "hpr_nyq_diag_db": hpr_db})

        # Evaluate 2nd highest FFT HPR across sampled frames (ADR-06)
        hpr_sorted = sorted(
            (float(e["hpr_nyq_diag_db"]) for e in fft_entries),
            reverse=True,
        )
        second_max_hpr = (
            hpr_sorted[1]
            if len(hpr_sorted) >= 2
            else (hpr_sorted[0] if hpr_sorted else 0.0)
        )
        if second_max_hpr > self.fft_fail_db:
            worst_frame = int(
                max(fft_entries, key=lambda e: float(e["hpr_nyq_diag_db"]))["frame"]
            )
            alerts.append(
                VisualAlert(
                    frame=worst_frame,
                    timestamp_sec=round(worst_frame / fps_f, 3),
                    category="checkerboard_fft",
                    status="FAIL",
                    metric_value=round(second_max_hpr, 3),
                    message=(
                        f"Alerta FFT 2D anti-checkerboard: 2.o pico HPR={second_max_hpr:.2f} dB "
                        f"(> {self.fft_fail_db:.1f} dB)."
                    ),
                )
            )
        elif second_max_hpr >= self.fft_warn_db:
            worst_frame = int(
                max(fft_entries, key=lambda e: float(e["hpr_nyq_diag_db"]))["frame"]
            )
            alerts.append(
                VisualAlert(
                    frame=worst_frame,
                    timestamp_sec=round(worst_frame / fps_f, 3),
                    category="checkerboard_fft",
                    status="WARN",
                    metric_value=round(second_max_hpr, 3),
                    message=(
                        f"Energia alta en diagonal Nyquist FFT 2D: 2.o pico={second_max_hpr:.2f} dB "
                        f"(umbral WARN {self.fft_warn_db:.1f} dB)."
                    ),
                )
            )

        # Frozen / duplicate consecutive frame check
        frozen_pairs = 0
        for base_idx in pair_bases:
            f0 = frames.get(base_idx)
            f1 = frames.get(base_idx + 1)
            if f0 is None or f1 is None:
                continue
            mae = float(np.abs(f1.astype(np.float32) - f0.astype(np.float32)).mean()) / 255.0
            if mae < 1e-4:
                frozen_pairs += 1
        if len(pair_bases) >= 2 and frozen_pairs == len(pair_bases):
            alerts.append(
                VisualAlert(
                    frame=pair_bases[0],
                    timestamp_sec=round(pair_bases[0] / fps_f, 3),
                    category="frozen_frame",
                    status="WARN",
                    metric_value=float(frozen_pairs),
                    message=(
                        f"Se detectaron {frozen_pairs}/{len(pair_bases)} pares consecutivos "
                        "congelados (MAE < 0.0001)."
                    ),
                )
            )

        overall = _worst_status([a.status for a in alerts]) if alerts else "PASS"
        return VisualMetricsReport(
            status=overall,
            sampled_frames=len(luma_means),
            black_frames_detected=black_frames,
            frozen_pairs_detected=frozen_pairs,
            mean_luma=round(float(np.mean(luma_means)) if luma_means else 0.0, 5),
            std_luma=round(float(np.mean(luma_stds)) if luma_stds else 0.0, 5),
            black_floor_p05=round(float(np.mean(black_p05s)) if black_p05s else 0.0, 5),
            fft_hpr_nyq_diag_db_2nd_max=round(second_max_hpr, 3),
            fft_hpr_per_frame=fft_entries,
            alerts=alerts,
        )
