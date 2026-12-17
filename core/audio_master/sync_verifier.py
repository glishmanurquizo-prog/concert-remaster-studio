"""GCC-PHAT 3-Window A/V Synchronization Certifier (ADR-05).

Measures exact audio-to-reference lag across 3 windows (Start / Center / End) using
Generalized Cross-Correlation with Phase Transform (GCC-PHAT) plus container A/V duration
validation. Blocking pass criteria: ``|offset_ms| < 5.0`` and ``|drift_ms| < 1.0``.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from core.audio_master.analyzer import (
    AUDIO_SAMPLE_RATE,
    NoAudioStreamError,
    build_safe_audio_extract_cmd,
    probe_audio_stream,
    read_wav_float32,
)
from core.process_utils import hidden_subprocess_kwargs

MAX_ALLOWED_OFFSET_MS = 5.0
MAX_ALLOWED_DRIFT_MS = 1.0


class WindowSyncMeasurement(BaseModel):
    """Single GCC-PHAT window measurement."""

    window: str
    start_s: float
    duration_s: float
    offset_ms: float
    peak_correlation: float


class SyncVerificationResult(BaseModel):
    """Structured A/V sync certificate integrable into ``qa_report.json``."""

    passed: bool
    status: str  # PASS | FAIL | SKIP
    offset_ms: float
    drift_ms: float
    max_offset_ms_limit: float = MAX_ALLOWED_OFFSET_MS
    max_drift_ms_limit: float = MAX_ALLOWED_DRIFT_MS
    video_duration_s: float | None = None
    audio_duration_s: float | None = None
    av_duration_diff_ms: float | None = None
    windows: list[WindowSyncMeasurement] = Field(default_factory=list)
    deliverable_path: str = ""
    notes: list[str] = Field(default_factory=list)

    def to_qa_dict(self) -> dict[str, Any]:
        return self.model_dump()


def _to_mono(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        return arr
    return np.mean(arr[:, : min(2, arr.shape[1])], axis=1)


def gcc_phat_offset_ms(
    reference: np.ndarray,
    target: np.ndarray,
    *,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    max_tau_ms: float = 250.0,
) -> tuple[float, float]:
    """Compute lag (ms) of ``target`` relative to ``reference`` via GCC-PHAT with parabolic refinement.

    Positive ``offset_ms`` means ``target`` is delayed relative to ``reference``.
    """
    ref = _to_mono(reference)
    tgt = _to_mono(target)
    n = min(len(ref), len(tgt))
    if n < 32:
        return 0.0, 0.0
    ref = ref[:n] - np.mean(ref[:n])
    tgt = tgt[:n] - np.mean(tgt[:n])

    if float(np.max(np.abs(ref))) < 1e-9 or float(np.max(np.abs(tgt))) < 1e-9:
        return 0.0, 0.0

    n_fft = 1 << int(math.ceil(math.log2(2 * n)))
    spec_ref = np.fft.rfft(ref, n=n_fft)
    spec_tgt = np.fft.rfft(tgt, n=n_fft)
    cross = spec_tgt * np.conj(spec_ref)
    denom = np.abs(cross)
    cross_phat = cross / np.where(denom > 1e-12, denom, 1e-12)
    cc = np.fft.irfft(cross_phat, n=n_fft)

    max_shift = min(n - 1, max(1, int(round((max_tau_ms / 1000.0) * sample_rate))))
    cc_shifted = np.concatenate((cc[-max_shift:], cc[: max_shift + 1]))

    peak_idx = int(np.argmax(cc_shifted))
    peak_val = float(cc_shifted[peak_idx])

    # Parabolic sub-sample interpolation around peak
    frac = 0.0
    if 0 < peak_idx < len(cc_shifted) - 1:
        y_m1 = float(cc_shifted[peak_idx - 1])
        y_0 = float(cc_shifted[peak_idx])
        y_p1 = float(cc_shifted[peak_idx + 1])
        denom_p = y_m1 - 2.0 * y_0 + y_p1
        if abs(denom_p) > 1e-12:
            frac = max(-0.5, min(0.5, 0.5 * (y_m1 - y_p1) / denom_p))

    lag_samples = (peak_idx - max_shift) + frac
    offset_ms = (lag_samples / float(sample_rate)) * 1000.0
    return round(offset_ms, 4), round(peak_val, 5)


def _probe_av_durations(media_path: Path) -> tuple[float | None, float | None]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(media_path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        **hidden_subprocess_kwargs(),
    )
    if proc.returncode != 0:
        return None, None
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or []
    fmt_dur = data.get("format", {}).get("duration")

    def _f(v: object) -> float | None:
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    v_dur = _f(v_stream.get("duration")) if v_stream else None
    a_dur = _f(a_stream.get("duration")) if a_stream else None
    if v_dur is None and v_stream is not None:
        v_dur = _f(fmt_dur)
    if a_dur is None and a_stream is not None:
        a_dur = _f(fmt_dur)
    return v_dur, a_dur


def _load_or_extract_audio(path: Path, tmp_dir: Path, tag: str) -> tuple[np.ndarray, int]:
    from core.audio_master.pipeline import downmix_51_to_stereo

    probe = probe_audio_stream(path)
    wav_out = tmp_dir / f"{tag}_48k.wav"
    cmd = build_safe_audio_extract_cmd(path, wav_out, av_start_offset_s=probe.av_start_offset_s)
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        **hidden_subprocess_kwargs(),
    )
    if proc.returncode != 0 or not wav_out.is_file():
        raise RuntimeError(f"No se pudo extraer audio de {path} para verificacion GCC-PHAT: {proc.stderr.strip()}")
    audio, rate = read_wav_float32(wav_out)
    if audio.shape[1] != 2:
        audio, _ = downmix_51_to_stereo(audio)
    return audio, rate


def verify_av_sync(
    reference_audio_or_media: Path,
    deliverable_media: Path,
    *,
    max_offset_ms: float = MAX_ALLOWED_OFFSET_MS,
    max_drift_ms: float = MAX_ALLOWED_DRIFT_MS,
    window_sec: float = 8.0,
) -> SyncVerificationResult:
    """Certify A/V sync of ``deliverable_media`` against ``reference_audio_or_media`` via 3-window GCC-PHAT."""
    reference_audio_or_media = Path(reference_audio_or_media)
    deliverable_media = Path(deliverable_media)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        try:
            ref_wave, sr_ref = _load_or_extract_audio(reference_audio_or_media, tmp_dir, "ref")
        except NoAudioStreamError:
            return SyncVerificationResult(
                passed=False, status="SKIP", offset_ms=0.0, drift_ms=0.0,
                deliverable_path=str(deliverable_media), notes=["El origen carece de pista de audio."],
            )
        try:
            del_wave, sr_del = _load_or_extract_audio(deliverable_media, tmp_dir, "del")
        except NoAudioStreamError:
            return SyncVerificationResult(
                passed=False, status="FAIL", offset_ms=0.0, drift_ms=0.0,
                deliverable_path=str(deliverable_media), notes=["El entregable carece de pista de audio."],
            )

    sr = sr_ref if sr_ref == sr_del else AUDIO_SAMPLE_RATE
    total_samples = min(ref_wave.shape[0], del_wave.shape[0])
    total_sec = total_samples / float(sr)

    win_sec = min(window_sec, max(0.25, total_sec / 3.0))
    win_samples = max(64, min(total_samples, int(round(win_sec * sr))))

    starts = [
        ("start", 0),
        ("center", max(0, (total_samples - win_samples) // 2)),
        ("end", max(0, total_samples - win_samples)),
    ]

    windows: list[WindowSyncMeasurement] = []
    for label, s0 in starts:
        s1 = min(total_samples, s0 + win_samples)
        off_ms, corr = gcc_phat_offset_ms(
            ref_wave[s0:s1],
            del_wave[s0:s1],
            sample_rate=sr,
        )
        windows.append(
            WindowSyncMeasurement(
                window=label,
                start_s=round(s0 / float(sr), 3),
                duration_s=round((s1 - s0) / float(sr), 3),
                offset_ms=off_ms,
                peak_correlation=corr,
            )
        )

    offsets = [w.offset_ms for w in windows]
    median_offset_ms = round(float(np.median(offsets)), 4) if offsets else 0.0
    drift_ms = round(windows[-1].offset_ms - windows[0].offset_ms, 4) if len(windows) >= 2 else 0.0

    v_dur, a_dur = _probe_av_durations(deliverable_media)
    av_diff_ms = round(abs(v_dur - a_dur) * 1000.0, 3) if (v_dur is not None and a_dur is not None) else None

    notes: list[str] = []
    confident = all(w.peak_correlation >= 0.05 for w in windows)
    worst_offset = max(offsets, key=abs)
    passed = confident and abs(worst_offset) < max_offset_ms and abs(drift_ms) < max_drift_ms
    if not confident:
        notes.append("Correlacion insuficiente para certificar la sincronia.")
    if abs(worst_offset) >= max_offset_ms:
        notes.append(
            f"Desfase A/V fuera de norma: |{worst_offset:+.2f} ms| >= {max_offset_ms:.1f} ms."
        )
    if abs(drift_ms) >= max_drift_ms:
        notes.append(
            f"Deriva temporal A/V fuera de norma: |{drift_ms:+.2f} ms| >= {max_drift_ms:.1f} ms."
        )
    if passed:
        notes.append(
            f"Sincronia GCC-PHAT certificada (offset={median_offset_ms:+.2f} ms, drift={drift_ms:+.2f} ms)."
        )

    return SyncVerificationResult(
        passed=passed,
        status="PASS" if passed else "FAIL" if confident else "SKIP",
        offset_ms=median_offset_ms,
        drift_ms=drift_ms,
        max_offset_ms_limit=max_offset_ms,
        max_drift_ms_limit=max_drift_ms,
        video_duration_s=round(v_dur, 4) if v_dur is not None else None,
        audio_duration_s=round(a_dur, 4) if a_dur is not None else None,
        av_duration_diff_ms=av_diff_ms,
        windows=windows,
        deliverable_path=str(deliverable_media),
        notes=notes,
    )
