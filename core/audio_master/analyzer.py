"""Safe AC-3/DVD audio extraction and acoustic evidence analyzer (ADR-05).

Invariants:
- Always injects ``-drc_scale 0`` BEFORE ``-i`` on every FFmpeg decode command.
- Aligns ``audio_start_time - video_start_time`` to ``PTS = 0`` in ``float32 @ 48 kHz``.
- Measures integrated LUFS (``ebur128=peak=true``), 4x oversampled True Peak (dBTP),
  consecutive clipping runs, sub-120 Hz stereo phase correlation, and 5.1 / 5.1(side)
  front vs. surround RMS balance.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from core.process_utils import hidden_subprocess_kwargs

AUDIO_SAMPLE_RATE = 48_000
CLIP_SAMPLE_THRESHOLD = 0.999
CLIP_RUN_MIN_SAMPLES = 3
SURROUND_EXCESS_DB_THRESHOLD = -6.0

_EBUR128_I_RE = re.compile(r"^\s*I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", re.MULTILINE)
_EBUR128_PEAK_RE = re.compile(r"^\s*Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", re.MULTILINE)


class NoAudioStreamError(ValueError):
    """The source exists but has no audio stream."""


class AudioStreamProbe(BaseModel):
    """Metadata probed from source container audio & video streams."""

    codec_name: str = "unknown"
    channels: int = 2
    channel_layout: str = "stereo"
    sample_rate: int = AUDIO_SAMPLE_RATE
    duration_s: float = 0.0
    audio_start_time: float = 0.0
    video_start_time: float = 0.0
    av_start_offset_s: float = 0.0


class AudioAnalysisReport(BaseModel):
    """Acoustic evidence produced by ``analyzer.py`` for ADR-05 profile routing."""

    probe: AudioStreamProbe
    integrated_lufs: float
    true_peak_dbtp: float
    sample_peak_dbfs: float
    clipped_runs: int
    low_freq_phase_corr: float
    front_rms_db: float
    surround_rms_db: float | None = None
    surround_vs_front_db: float | None = None
    recommended_profile: Literal["purista", "dsp_clasico"] = "purista"
    notes: list[str] = Field(default_factory=list)


def probe_audio_stream(media_path: Path) -> AudioStreamProbe:
    """Inspect source audio/video stream timing and channel layout via ``ffprobe``."""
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
        raise RuntimeError(f"ffprobe fallo analizando audio en {media_path}: {proc.stderr.strip()}")
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or []
    fmt = data.get("format") or {}

    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if a_stream is None:
        raise NoAudioStreamError(f"No se encontro pista de audio en {media_path}")

    def _f(val: object, default: float = 0.0) -> float:
        try:
            return float(val) if val is not None else default
        except (TypeError, ValueError):
            return default

    a_start = _f(a_stream.get("start_time"), 0.0)
    v_start = _f(v_stream.get("start_time"), a_start) if v_stream is not None else a_start
    dur = _f(a_stream.get("duration"), _f(fmt.get("duration"), 0.0))
    channels = int(a_stream.get("channels") or 2)
    layout = str(a_stream.get("channel_layout") or ("5.1" if channels == 6 else "stereo"))

    return AudioStreamProbe(
        codec_name=str(a_stream.get("codec_name") or "unknown"),
        channels=channels,
        channel_layout=layout,
        sample_rate=int(a_stream.get("sample_rate") or AUDIO_SAMPLE_RATE),
        duration_s=round(dur, 6),
        audio_start_time=round(a_start, 6),
        video_start_time=round(v_start, 6),
        av_start_offset_s=round(a_start - v_start, 6),
    )


def build_safe_audio_extract_cmd(
    media_path: Path,
    output_wav: Path,
    *,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    av_start_offset_s: float = 0.0,
    channels: int | None = None,
) -> list[str]:
    """Build FFmpeg command decoding audio to float32 48 kHz with ``-drc_scale 0`` BEFORE ``-i``."""
    af_parts = ["asetpts=PTS-STARTPTS"]
    if av_start_offset_s < 0:
        af_parts.append(f"atrim=start={abs(av_start_offset_s):.6f},asetpts=PTS-STARTPTS")
    af_parts.append(f"aresample={sample_rate}")
    delay_samples = round(max(0.0, av_start_offset_s) * sample_rate)
    if delay_samples:
        af_parts.append(f"adelay=delays={delay_samples}S:all=1")

    cmd: list[str] = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-drc_scale",
        "0",
        "-i",
        str(media_path),
        "-map",
        "0:a:0",
        "-vn",
        "-af",
        ",".join(af_parts),
        "-ar",
        str(sample_rate),
    ]
    if channels is not None:
        cmd.extend(["-ac", str(channels)])
    cmd.extend(["-c:a", "pcm_f32le", "-rf64", "auto", str(output_wav)])
    return cmd


def read_wav_float32(wav_path: Path) -> tuple[np.ndarray, int]:
    """Read PCM (16/24/32-bit) or IEEE float32 WAV into contiguous ``float32`` ``[N, C]``."""
    raw = wav_path.read_bytes()
    if len(raw) < 44 or raw[0:4] not in (b"RIFF", b"RF64") or raw[8:12] != b"WAVE":
        raise ValueError(f"Archivo WAV invalido: {wav_path}")

    pos = 12
    audio_fmt = 1
    channels = 2
    sample_rate = AUDIO_SAMPLE_RATE
    bits_per_sample = 32
    data_bytes = b""

    while pos + 8 <= len(raw):
        chunk_id = raw[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", raw, pos + 4)[0]
        body_start = pos + 8
        body_end = min(len(raw), body_start + chunk_size)
        if chunk_id == b"fmt " and body_end - body_start >= 16:
            audio_fmt, channels, sample_rate, _, _, bits_per_sample = struct.unpack_from(
                "<HHIIHH", raw, body_start
            )
            if audio_fmt == 0xFFFE and body_end - body_start >= 40:
                sub_fmt = struct.unpack_from("<H", raw, body_start + 24)[0]
                audio_fmt = sub_fmt
        elif chunk_id == b"data":
            data_bytes = raw[body_start:body_end]
        pos = body_start + chunk_size + (chunk_size & 1)

    if not data_bytes:
        return np.zeros((0, channels), dtype=np.float32), sample_rate

    if audio_fmt == 3 and bits_per_sample == 32:
        samples = np.frombuffer(data_bytes, dtype="<f4").astype(np.float32, copy=True)
    elif audio_fmt == 1 and bits_per_sample == 16:
        samples = np.frombuffer(data_bytes, dtype="<i2").astype(np.float32) / 32768.0
    elif audio_fmt == 1 and bits_per_sample == 24:
        b = np.frombuffer(data_bytes, dtype=np.uint8)
        n_samp = len(b) // 3
        b = b[: n_samp * 3].reshape(n_samp, 3)
        ints = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        ints = np.where(ints >= 0x800000, ints - 0x1000000, ints)
        samples = ints.astype(np.float32) / float(1 << 23)
    elif audio_fmt == 1 and bits_per_sample == 32:
        samples = np.frombuffer(data_bytes, dtype="<i4").astype(np.float32) / float(1 << 31)
    else:
        raise ValueError(f"Formato WAV no soportado: fmt={audio_fmt}, bits={bits_per_sample}")

    n_frames = len(samples) // max(1, channels)
    return samples[: n_frames * channels].reshape(n_frames, channels), sample_rate


def write_wav_float32(wav_path: Path, audio: np.ndarray, sample_rate: int = AUDIO_SAMPLE_RATE) -> Path:
    """Atomically write ``[N, C]`` float32 audio as IEEE float32 WAV."""
    arr = np.asarray(audio, dtype="<f4")
    if arr.ndim == 1:
        arr = arr[:, None]
    n_frames, channels = arr.shape
    pcm_bytes = np.ascontiguousarray(arr).tobytes()
    byte_rate = sample_rate * channels * 4
    block_align = channels * 4
    riff_size = 36 + len(pcm_bytes)

    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        3,  # IEEE float
        channels,
        sample_rate,
        byte_rate,
        block_align,
        32,
        b"data",
        len(pcm_bytes),
    )
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = wav_path.with_name(f".{wav_path.name}.tmp")
    tmp_path.write_bytes(header + pcm_bytes)
    os.replace(tmp_path, wav_path)
    return wav_path


def write_wav_pcm24_tpdf(
    wav_path: Path,
    audio: np.ndarray,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    *,
    apply_tpdf_dither: bool = True,
    seed: int = 42,
) -> Path:
    """Quantize float32 audio to 24-bit PCM WAV with optional 1-LSB TPDF dither (atomic write)."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_frames, channels = arr.shape
    scale = float(1 << 23)

    if apply_tpdf_dither and n_frames > 0:
        rng = np.random.default_rng(seed)
        dither = rng.uniform(-0.5, 0.5, size=arr.shape) + rng.uniform(-0.5, 0.5, size=arr.shape)
        scaled = np.rint(arr * scale + dither)
    else:
        scaled = np.rint(arr * scale)

    ints = np.clip(scaled, -(1 << 23), (1 << 23) - 1).astype(np.int32)
    u = ints.astype(np.uint32)
    out_bytes = np.empty((n_frames, channels, 3), dtype=np.uint8)
    out_bytes[:, :, 0] = (u & 0xFF).astype(np.uint8)
    out_bytes[:, :, 1] = ((u >> 8) & 0xFF).astype(np.uint8)
    out_bytes[:, :, 2] = ((u >> 16) & 0xFF).astype(np.uint8)
    pcm_bytes = np.ascontiguousarray(out_bytes).tobytes()

    byte_rate = sample_rate * channels * 3
    block_align = channels * 3
    riff_size = 36 + len(pcm_bytes)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        channels,
        sample_rate,
        byte_rate,
        block_align,
        24,
        b"data",
        len(pcm_bytes),
    )
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = wav_path.with_name(f".{wav_path.name}.tmp")
    tmp_path.write_bytes(header + pcm_bytes)
    os.replace(tmp_path, wav_path)
    return wav_path


def _linear_to_db(val: float, floor_db: float = -120.0) -> float:
    if val <= 0.0 or not math.isfinite(val):
        return floor_db
    return max(floor_db, 20.0 * math.log10(val))


def compute_true_peak_dbtp(audio: np.ndarray, oversample: int = 4) -> float:
    """Measure inter-sample True Peak (dBTP) via 4x zero-padded FFT oversampling."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return -120.0
    if arr.ndim == 1:
        arr = arr[:, None]

    # Process in 65536-sample blocks with overlap to stay fast & bounded in RAM
    block = 32768
    n_frames, n_ch = arr.shape
    max_peak = float(np.max(np.abs(arr)))

    for start in range(0, n_frames, block):
        left = max(0, start - 64)
        end = min(n_frames, start + block)
        chunk = arr[left : min(n_frames, end + 64)]
        n = chunk.shape[0]
        if n < 8:
            continue
        spec = np.fft.rfft(chunk.astype(np.float64), axis=0)
        up_n = n * oversample
        up_spec = np.zeros((up_n // 2 + 1, n_ch), dtype=np.complex128)
        up_spec[: spec.shape[0], :] = spec * oversample
        if n % 2 == 0:
            up_spec[spec.shape[0] - 1, :] *= 0.5
        up_wave = np.fft.irfft(up_spec, n=up_n, axis=0)
        chunk_peak = float(np.max(np.abs(up_wave[(start - left) * oversample : (end - left) * oversample])))
        if chunk_peak > max_peak:
            max_peak = chunk_peak

    return round(_linear_to_db(max_peak), 3)


def count_clipped_runs(
    audio: np.ndarray,
    *,
    threshold: float = CLIP_SAMPLE_THRESHOLD,
    min_run: int = CLIP_RUN_MIN_SAMPLES,
) -> int:
    """Count consecutive sample clipping runs (``>= min_run`` samples at ``|x| >= threshold``)."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return 0
    if arr.ndim == 1:
        arr = arr[:, None]

    total_runs = 0
    for ch in range(arr.shape[1]):
        clipped = np.abs(arr[:, ch]) >= threshold
        if not np.any(clipped):
            continue
        padded = np.concatenate(([False], clipped, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1)
        lengths = ends - starts
        total_runs += int(np.sum(lengths >= min_run))
    return total_runs


def measure_low_freq_phase_correlation(
    audio: np.ndarray,
    *,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    cutoff_hz: float = 120.0,
) -> float:
    """Measure L/R phase correlation strictly below ``cutoff_hz`` (returns ``[-1.0, +1.0]``)."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1 or arr.shape[1] < 2 or arr.shape[0] < 64:
        return 1.0

    # Use first 2 channels (FL/FR) for stereo low-end phase coherence
    left = arr[:, 0].astype(np.float64)
    right = arr[:, 1].astype(np.float64)
    n = len(left)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    mask = (freqs >= 20.0) & (freqs <= cutoff_hz)
    if not np.any(mask):
        return 1.0

    spec_l = np.fft.rfft(left) * mask
    spec_r = np.fft.rfft(right) * mask
    low_l = np.fft.irfft(spec_l, n=n)
    low_r = np.fft.irfft(spec_r, n=n)

    denom = math.sqrt(float(np.sum(low_l * low_l) * np.sum(low_r * low_r)))
    if denom <= 1e-12:
        return 1.0
    corr = float(np.sum(low_l * low_r)) / denom
    return round(max(-1.0, min(1.0, corr)), 4)


def measure_ebur128(wav_path: Path, fallback_audio: np.ndarray | None = None) -> tuple[float, float]:
    """Measure integrated LUFS and True Peak (dBTP) via FFmpeg ``ebur128=peak=true``."""
    cmd = [
        "ffmpeg",
        "-v",
        "info",
        "-drc_scale",
        "0",
        "-i",
        str(wav_path),
        "-af",
        "ebur128=peak=true",
        "-f",
        "null",
        "-",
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
        raise RuntimeError(f"Medicion EBU R128 fallo: {proc.stderr.strip()}")
    stderr = proc.stderr or ""
    lufs_matches = _EBUR128_I_RE.findall(stderr)
    peak_matches = _EBUR128_PEAK_RE.findall(stderr)

    lufs = float(lufs_matches[-1]) if lufs_matches else -70.0
    peak = float(peak_matches[-1]) if peak_matches else -120.0

    if fallback_audio is not None and (not lufs_matches or lufs <= -69.5):
        rms = float(np.sqrt(np.mean(np.square(fallback_audio.astype(np.float64))))) if fallback_audio.size else 0.0
        lufs = round(_linear_to_db(rms) - 0.691, 3) if rms > 0.0 else -70.0
    if not peak_matches:
        if fallback_audio is None:
            raise RuntimeError("FFmpeg no devolvio una medicion True Peak.")
        peak = compute_true_peak_dbtp(fallback_audio)
    return round(lufs, 3), round(peak, 3)


def analyze_audio(
    media_path: Path,
    *,
    work_dir: Path | None = None,
) -> tuple[AudioAnalysisReport, np.ndarray]:
    """Extract float32 48 kHz audio safely (``-drc_scale 0``) and return evidence + waveform."""
    probe = probe_audio_stream(media_path)
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work_dir) as tmp:
        base_dir = Path(tmp)
        extracted_wav = base_dir / f"{media_path.stem}_extracted_f32_48k.wav"

        cmd = build_safe_audio_extract_cmd(
            media_path,
            extracted_wav,
            sample_rate=AUDIO_SAMPLE_RATE,
            av_start_offset_s=probe.av_start_offset_s,
        )
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            **hidden_subprocess_kwargs(),
        )
        if proc.returncode != 0 or not extracted_wav.is_file():
            raise RuntimeError(f"Extraccion segura de audio fallo: {proc.stderr.strip()}")

        audio, _ = read_wav_float32(extracted_wav)
        lufs, ff_peak = measure_ebur128(extracted_wav, fallback_audio=audio)
        tp_4x = compute_true_peak_dbtp(audio)
        true_peak = round(max(ff_peak, tp_4x), 3)
        sample_peak = round(_linear_to_db(float(np.max(np.abs(audio))) if audio.size else 0.0), 3)
        clipped = count_clipped_runs(audio)
        phase_corr = measure_low_freq_phase_correlation(audio, sample_rate=AUDIO_SAMPLE_RATE)

        front_rms = float(np.sqrt(np.mean(np.square(audio[:, : min(2, audio.shape[1])].astype(np.float64))))) if audio.size else 0.0
        front_rms_db = round(_linear_to_db(front_rms), 3)

        surround_rms_db: float | None = None
        surround_vs_front_db: float | None = None
        if audio.shape[1] >= 6:
            # Standard SMPTE 5.1 & 5.1(side) order: FL(0), FR(1), FC(2), LFE(3), SL/BL(4), SR/BR(5)
            sur_rms = float(np.sqrt(np.mean(np.square(audio[:, 4:6].astype(np.float64)))))
            surround_rms_db = round(_linear_to_db(sur_rms), 3)
            surround_vs_front_db = round(surround_rms_db - front_rms_db, 3)

        notes: list[str] = []
        needs_dsp = False
        if clipped >= 5:
            needs_dsp = True
            notes.append(f"Clipping detectado ({clipped} rachas >= 3 muestras): activar adeclip.")
        if phase_corr < 0.30:
            needs_dsp = True
            notes.append(f"Correlacion de fase <120 Hz baja ({phase_corr:+.2f}): activar HPF 90 Hz Side.")
        if true_peak > -1.0:
            needs_dsp = True
            notes.append(f"True Peak elevado ({true_peak:+.2f} dBTP): requiere limitador True Peak 4x.")
        if surround_vs_front_db is not None and surround_vs_front_db > SURROUND_EXCESS_DB_THRESHOLD:
            notes.append(
                f"Surrounds 5.1 elevados ({surround_vs_front_db:+.1f} dB vs frente): atenuar SL/SR."
            )
        if not needs_dsp:
            notes.append("Senal limpia sin clipping ni defectos graves: Perfil A (Purista) recomendado.")

        report = AudioAnalysisReport(
            probe=probe,
            integrated_lufs=lufs,
            true_peak_dbtp=true_peak,
            sample_peak_dbfs=sample_peak,
            clipped_runs=clipped,
            low_freq_phase_corr=phase_corr,
            front_rms_db=front_rms_db,
            surround_rms_db=surround_rms_db,
            surround_vs_front_db=surround_vs_front_db,
            recommended_profile="dsp_clasico" if needs_dsp else "purista",
            notes=notes,
        )
        return report, audio
