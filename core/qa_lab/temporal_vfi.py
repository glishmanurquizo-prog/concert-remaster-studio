"""VFI 59.94p Temporal Triplet Auditor (ADR-02 <-> ADR-06 Contract).

Cross-references rendered 59.94 fps frames (scanned at ``360x240`` via FFmpeg or supplied
in-memory during tests) against ``vfi_decisions.json`` exported by ``core/color_and_vfi/vfi_rife.py``:
- Excludes legitimate ``FLASH`` (``|Delta L| > 0.25``) and ``CUT`` 1-frame holds recorded in
  ``vfi_decisions.json`` so strobes and scene cuts NEVER inflate ``false_freeze_pct``.
- Validates ADR-06 thresholds:
  * ``false_freeze_pct < 0.8%``
  * ``linear_blend_pct < 0.5%``
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from core.process_utils import hidden_subprocess_kwargs

QAStatus = Literal["PASS", "WARN", "FAIL"]

FALSE_FREEZE_WARN_PCT: float = 0.8
LINEAR_BLEND_WARN_PCT: float = 0.5
FALSE_FREEZE_FAIL_PCT: float = 5.0
LINEAR_BLEND_FAIL_PCT: float = 5.0


class VfiAuditAlert(BaseModel):
    """Clickable VFI anomaly alert referencing the exact 59.94p frame index."""

    frame: int
    timestamp_sec: float
    category: Literal["vfi_false_freeze", "vfi_linear_blend"]
    status: QAStatus
    metric_value: float
    message: str


class VfiAuditReport(BaseModel):
    """Consolidated ADR-06 VFI triplet audit report."""

    status: QAStatus
    passed: bool
    total_pairs: int
    evaluated_pairs: int
    false_freeze_count: int
    false_freeze_pct: float
    linear_blend_count: int
    linear_blend_pct: float
    flash_count: int
    cut_count: int
    whip_pan_count: int
    interpolate_count: int
    excluded_legit_holds: int
    decisions_path: str | None = None
    alerts: list[VfiAuditAlert] = Field(default_factory=list)


def load_vfi_decisions_map(
    decisions_source: Path | str | dict[str, Any] | list[dict[str, Any]] | None,
) -> tuple[dict[int, dict[str, Any]], str | None]:
    """Load ``vfi_decisions.json`` into a dict keyed by ``frame_idx``."""
    if decisions_source is None:
        return {}, None

    source_str: str | None = None
    if isinstance(decisions_source, (str, Path)):
        p = Path(decisions_source)
        if not p.is_file():
            return {}, None
        source_str = str(p)
        payload = json.loads(p.read_text(encoding="utf-8"))
    else:
        payload = decisions_source

    entries: list[dict[str, Any]] = []
    if isinstance(payload, dict):
        raw_list = payload.get("decisions", [])
        if isinstance(raw_list, list):
            entries = [e for e in raw_list if isinstance(e, dict)]
    elif isinstance(payload, list):
        entries = [e for e in payload if isinstance(e, dict)]

    by_idx: dict[int, dict[str, Any]] = {}
    for entry in entries:
        if "frame_idx" in entry:
            by_idx[int(entry["frame_idx"])] = entry
    return by_idx, source_str


def discover_vfi_decisions_path(video_path: Path) -> Path | None:
    """Locate ``<stem>_vfi_decisions.json`` or ``vfi_decisions.json`` beside ``video_path``."""
    vp = Path(video_path)
    candidates = (
        vp.with_name(f"{vp.stem}_vfi_decisions.json"),
        vp.parent / "vfi_decisions.json",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _decode_video_luma_360x240(
    video_path: Path,
    *,
    width: int = 360,
    height: int = 240,
    max_frames: int = 2400,
) -> np.ndarray:
    """Decode video stream to ``(T, H, W)`` float32 luma in ``[0, 1]`` at ``360x240``."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"scale={width}:{height}:flags=area,format=gray",
        "-frames:v",
        str(max_frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    ]
    proc = subprocess.run(
        cmd, capture_output=True, timeout=60, check=False, **hidden_subprocess_kwargs()
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg VFI scan fallo para {video_path}: {proc.stderr.decode(errors='replace').strip()}"
        )
    frame_bytes = width * height
    if frame_bytes <= 0 or len(proc.stdout) < frame_bytes:
        return np.zeros((0, height, width), dtype=np.float32)
    n_frames = len(proc.stdout) // frame_bytes
    arr = np.frombuffer(proc.stdout[: n_frames * frame_bytes], dtype=np.uint8)
    return (arr.reshape(n_frames, height, width).astype(np.float32)) / 255.0


def _to_luma_thw(frames: np.ndarray) -> np.ndarray:
    """Convert ``(T, H, W)``, ``(T, H, W, 3)``, or ``(T, 3, H, W)`` float/uint8 array to ``(T, H, W)`` FP32 ``[0, 1]``."""
    arr = np.asarray(frames)
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32, copy=False)

    if arr.ndim == 3:
        return np.clip(arr, 0.0, 1.0)
    if arr.ndim == 4 and arr.shape[-1] == 3:
        y = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        return np.clip(y, 0.0, 1.0)
    if arr.ndim == 4 and arr.shape[1] == 3:
        y = 0.2126 * arr[:, 0] + 0.7152 * arr[:, 1] + 0.0722 * arr[:, 2]
        return np.clip(y, 0.0, 1.0)
    raise ValueError(f"Forma de secuencia no soportada para auditoria VFI: {arr.shape}")


class VfiTemporalAuditor:
    """Audits 59.94 fps VFI triplets against ``vfi_decisions.json`` per ADR-02 / ADR-06."""

    def __init__(
        self,
        *,
        freeze_mad_thresh: float = 0.0025,
        motion_mad_thresh: float = 0.012,
        linear_blend_tol: float = 0.004,
        flash_delta_luma_thresh: float = 0.25,
        fps: float = 60000.0 / 1001.0,
    ) -> None:
        self.freeze_mad_thresh = float(freeze_mad_thresh)
        self.motion_mad_thresh = float(motion_mad_thresh)
        self.linear_blend_tol = float(linear_blend_tol)
        self.flash_delta_luma_thresh = float(flash_delta_luma_thresh)
        self.fps = float(fps)

    def audit_frames(
        self,
        frames: np.ndarray,
        *,
        decisions_source: Path | str | dict[str, Any] | list[dict[str, Any]] | None = None,
    ) -> VfiAuditReport:
        """Audit an in-memory 59.94p sequence ``(2*N, ...)`` against ``vfi_decisions.json``."""
        luma = _to_luma_thw(frames)
        decisions_map, decisions_path = load_vfi_decisions_map(decisions_source)
        t_len = int(luma.shape[0])
        total_pairs = t_len // 2

        flash_count = sum(1 for d in decisions_map.values() if d.get("decision") == "FLASH")
        cut_count = sum(1 for d in decisions_map.values() if d.get("decision") == "CUT")
        whip_pan_count = sum(1 for d in decisions_map.values() if d.get("decision") == "WHIP_PAN")
        interpolate_count = sum(
            1 for d in decisions_map.values() if d.get("decision") == "INTERPOLATE"
        )

        if total_pairs == 0:
            return VfiAuditReport(
                status="PASS",
                passed=True,
                total_pairs=0,
                evaluated_pairs=0,
                false_freeze_count=0,
                false_freeze_pct=0.0,
                linear_blend_count=0,
                linear_blend_pct=0.0,
                flash_count=flash_count,
                cut_count=cut_count,
                whip_pan_count=whip_pan_count,
                interpolate_count=interpolate_count,
                excluded_legit_holds=0,
                decisions_path=decisions_path,
                alerts=[],
            )

        evaluated_pairs = 0
        excluded_legit_holds = 0
        false_freeze_count = 0
        linear_blend_count = 0
        alerts: list[VfiAuditAlert] = []

        source_offset = min(decisions_map, default=0)
        for pair_idx in range(total_pairs):
            i0 = 2 * pair_idx
            i_mid = i0 + 1
            i1 = i0 + 2
            dec_entry = decisions_map.get(source_offset + pair_idx)
            dec_label = str(dec_entry.get("decision", "")) if dec_entry is not None else ""
            dec_delta_luma = abs(float(dec_entry.get("delta_luma", 0.0))) if dec_entry is not None else 0.0

            # Exclude terminal pair (no i1 lookahead) and legitimate FLASH / CUT holds
            if i1 >= t_len:
                if dec_label in ("CUT", "FLASH"):
                    excluded_legit_holds += 1
                continue

            f0 = luma[i0]
            f_mid = luma[i_mid]
            f1 = luma[i1]

            # Observed linear-like luma jump across source pair
            obs_delta_luma = abs(float(np.mean(f1**2.4) - np.mean(f0**2.4)))
            if (
                dec_label in ("FLASH", "CUT")
                or dec_delta_luma > self.flash_delta_luma_thresh
                or obs_delta_luma > self.flash_delta_luma_thresh
            ):
                excluded_legit_holds += 1
                continue

            evaluated_pairs += 1
            mad_01 = float(np.mean(np.abs(f1 - f0)))
            if mad_01 < self.motion_mad_thresh:
                # Static shot: identical midpoint is expected, not a false freeze
                continue

            mad_0_mid = float(np.mean(np.abs(f_mid - f0)))
            mad_mid_1 = float(np.mean(np.abs(f1 - f_mid)))

            # 1. False freeze: midpoint duplicates f0 or f1 despite real scene motion and non-FLASH/CUT
            if mad_0_mid <= self.freeze_mad_thresh or mad_mid_1 <= self.freeze_mad_thresh:
                false_freeze_count += 1
                if len(alerts) < 32:
                    alerts.append(
                        VfiAuditAlert(
                            frame=i_mid,
                            timestamp_sec=round(i_mid / max(1.0, self.fps), 4),
                            category="vfi_false_freeze",
                            status="WARN",
                            metric_value=round(min(mad_0_mid, mad_mid_1), 6),
                            message=(
                                f"Duplicado/congelado inesperado en cuadro {i_mid} "
                                f"(MAD_01={mad_01:.4f}, MAD_mid={min(mad_0_mid, mad_mid_1):.5f})."
                            ),
                        )
                    )
                continue

            # 2. Linear blend detector: check specifically over moving pixels (|f1 - f0| > 0.05)
            # so static backgrounds never bias the measurement against motion-compensated warps.
            diff_01 = np.abs(f1 - f0)
            moving_mask = diff_01 > 0.05
            if int(np.count_nonzero(moving_mask)) >= 32:
                naive_avg = 0.5 * (f0 + f1)
                err_on_moving = float(np.mean(np.abs(f_mid[moving_mask] - naive_avg[moving_mask])))
                mad_on_moving = float(np.mean(diff_01[moving_mask]))
                if err_on_moving <= max(self.linear_blend_tol * 2.5, 0.01) and err_on_moving < mad_on_moving * 0.12:
                    linear_blend_count += 1
                    if len(alerts) < 32:
                        alerts.append(
                            VfiAuditAlert(
                                frame=i_mid,
                                timestamp_sec=round(i_mid / max(1.0, self.fps), 4),
                                category="vfi_linear_blend",
                                status="WARN",
                                metric_value=round(err_on_moving, 6),
                                message=(
                                    f"Mezcla lineal (ghosting) detectada en cuadro {i_mid} "
                                    f"(err_moving={err_on_moving:.5f}, MAD_moving={mad_on_moving:.4f})."
                                ),
                            )
                        )

        denom = max(1, total_pairs)
        false_freeze_pct = round(100.0 * false_freeze_count / denom, 4)
        linear_blend_pct = round(100.0 * linear_blend_count / denom, 4)

        if false_freeze_pct >= FALSE_FREEZE_FAIL_PCT or linear_blend_pct >= LINEAR_BLEND_FAIL_PCT:
            status: QAStatus = "FAIL"
        elif false_freeze_pct >= FALSE_FREEZE_WARN_PCT or linear_blend_pct >= LINEAR_BLEND_WARN_PCT:
            status = "WARN"
        else:
            status = "PASS"

        passed = (
            false_freeze_pct < FALSE_FREEZE_WARN_PCT
            and linear_blend_pct < LINEAR_BLEND_WARN_PCT
        )

        return VfiAuditReport(
            status=status,
            passed=passed,
            total_pairs=total_pairs,
            evaluated_pairs=evaluated_pairs,
            false_freeze_count=false_freeze_count,
            false_freeze_pct=false_freeze_pct,
            linear_blend_count=linear_blend_count,
            linear_blend_pct=linear_blend_pct,
            flash_count=flash_count,
            cut_count=cut_count,
            whip_pan_count=whip_pan_count,
            interpolate_count=interpolate_count,
            excluded_legit_holds=excluded_legit_holds,
            decisions_path=decisions_path,
            alerts=alerts,
        )

    def audit_video(
        self,
        video_path: Path,
        *,
        decisions_path: Path | None = None,
        max_frames: int = 2400,
    ) -> VfiAuditReport:
        """Decode ``video_path`` at ``360x240`` and audit against ``vfi_decisions.json``."""
        vp = Path(video_path)
        dec_path = decisions_path or discover_vfi_decisions_path(vp)
        luma = _decode_video_luma_360x240(vp, max_frames=max_frames)
        return self.audit_frames(luma, decisions_source=dec_path)


__all__ = [
    "FALSE_FREEZE_FAIL_PCT",
    "FALSE_FREEZE_WARN_PCT",
    "LINEAR_BLEND_FAIL_PCT",
    "LINEAR_BLEND_WARN_PCT",
    "VfiAuditAlert",
    "VfiAuditReport",
    "VfiTemporalAuditor",
    "discover_vfi_decisions_path",
    "load_vfi_decisions_map",
]
