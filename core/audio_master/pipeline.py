"""Concert Audio Mastering Pipeline (ADR-05: Profiles A / B / C + 5.1->2.0 Downmix).

Hard invariants:
- Internal processing strictly in ``float32 @ 48 kHz``; 24-bit quantization with TPDF
  dither happens ONLY at export.
- NEVER invokes FFmpeg ``loudnorm`` filter. Loudness alignment uses ``ebur128=peak=true``
  linear gain + 4x oversampled True Peak brickwall limiter (``-1.0 dBTP`` archival FLAC /
  ``-1.5 dBTP`` lossy AAC).
- Profile C (``hibrido_ia``) provides a documented, traceable fallback to Profile B
  (``dsp_clasico``) when local ``BS-RoFormer`` weights are not installed.
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from core.audio_master.analyzer import (
    AUDIO_SAMPLE_RATE,
    SURROUND_EXCESS_DB_THRESHOLD,
    AudioAnalysisReport,
    analyze_audio,
    compute_true_peak_dbtp,
    measure_ebur128,
    read_wav_float32,
    write_wav_float32,
    write_wav_pcm24_tpdf,
)
from core.process_utils import hidden_subprocess_kwargs

AudioProfile = Literal["purista", "dsp_clasico", "hibrido_ia"]

ARCHIVAL_TRUE_PEAK_CEILING_DB = -1.0
LOSSY_TRUE_PEAK_CEILING_DB = -1.5
DEFAULT_TARGET_LUFS = -14.0
MAX_EQ_GAIN_DB = 2.0
MAX_COMP_GR_DB = 2.0


class AudioMasterResult(BaseModel):
    """Structured telemetry and output paths from ``run_audio_mastering_pipeline``."""

    requested_profile: AudioProfile
    effective_profile: Literal["purista", "dsp_clasico", "hibrido_ia"]
    fallback_reason: str | None = None
    downmix_applied: bool = False
    downmix_info: dict[str, Any] = Field(default_factory=dict)
    adeclip_applied: bool = False
    ms_side_hpf_applied: bool = False
    compressor_max_gr_db: float = 0.0
    linear_gain_db: float = 0.0
    archival_wav_24bit_path: str
    lossy_wav_path: str
    archival_lufs: float
    archival_true_peak_dbtp: float
    lossy_lufs: float
    lossy_true_peak_dbtp: float
    tpdf_dither_applied: bool
    analysis: AudioAnalysisReport
    stages_applied: list[str] = Field(default_factory=list)


def _db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _linear_to_db(val: float, floor_db: float = -120.0) -> float:
    if val <= 0.0 or not math.isfinite(val):
        return floor_db
    return max(floor_db, 20.0 * math.log10(val))


def _biquad_process_1d(x: np.ndarray, b: tuple[float, float, float], a: tuple[float, float, float]) -> np.ndarray:
    """Direct Form II Transposed minimum-phase biquad with float32 waveform storage."""
    b0, b1, b2 = b
    a0, a1, a2 = a
    b0 /= a0
    b1 /= a0
    b2 /= a0
    a1 /= a0
    a2 /= a0

    y = np.empty(len(x), dtype=np.float32)
    z1 = 0.0
    z2 = 0.0
    for i in range(len(x)):
        xi = float(x[i])
        yi = b0 * xi + z1
        z1 = b1 * xi - a1 * yi + z2
        z2 = b2 * xi - a2 * yi
        y[i] = yi
    return y


def apply_butterworth_hpf_2nd_order(
    audio: np.ndarray,
    cutoff_hz: float,
    sample_rate: int = AUDIO_SAMPLE_RATE,
) -> np.ndarray:
    """Apply 2nd-order minimum-phase Butterworth HPF (12 dB/oct) per channel."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[0] < 4:
        return arr.astype(np.float32)

    w0 = 2.0 * math.pi * (cutoff_hz / float(sample_rate))
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    q = 1.0 / math.sqrt(2.0)  # Butterworth Q = 0.7071
    alpha = sin_w0 / (2.0 * q)

    b0 = (1.0 + cos_w0) / 2.0
    b1 = -(1.0 + cos_w0)
    b2 = (1.0 + cos_w0) / 2.0
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha

    out = np.empty_like(arr)
    for ch in range(arr.shape[1]):
        out[:, ch] = _biquad_process_1d(arr[:, ch], (b0, b1, b2), (a0, a1, a2))
    return out.astype(np.float32)


def _apply_peaking_eq(
    audio: np.ndarray,
    *,
    freq_hz: float,
    gain_db: float,
    q: float = 1.0,
    sample_rate: int = AUDIO_SAMPLE_RATE,
) -> np.ndarray:
    clamped_db = max(-MAX_EQ_GAIN_DB, min(MAX_EQ_GAIN_DB, float(gain_db)))
    if abs(clamped_db) < 1e-3:
        return np.asarray(audio, dtype=np.float32)

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]

    a_amp = 10.0 ** (clamped_db / 40.0)
    w0 = 2.0 * math.pi * (freq_hz / float(sample_rate))
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)

    b0 = 1.0 + alpha * a_amp
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_amp
    a0 = 1.0 + alpha / a_amp
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_amp

    out = np.empty_like(arr)
    for ch in range(arr.shape[1]):
        out[:, ch] = _biquad_process_1d(arr[:, ch], (b0, b1, b2), (a0, a1, a2))
    return out.astype(np.float32)


def downmix_51_to_stereo(
    audio: np.ndarray,
    *,
    include_lfe: bool = False,
    surround_excess_threshold_db: float = SURROUND_EXCESS_DB_THRESHOLD,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Intelligent 5.1 / 5.1(side) -> 2.0 downmix per ADR-05 & ITU-R BS.775-4.

    - Channel order: ``FL(0), FR(1), FC(2), LFE(3), SL(4), SR(5)``.
    - LFE is discarded by default (``include_lfe=False``).
    - If surround RMS exceeds ``surround_excess_threshold_db`` (``-6.0 dB``) relative to
      front L/R RMS, surrounds are attenuated proportionally so crowd/reverb never swamps vocals.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1 or arr.shape[1] == 1:
        mono = arr.reshape(-1)
        stereo = np.stack([mono, mono], axis=1)
        return stereo, {"mode": "mono_to_stereo", "lfe_included": False}
    if arr.shape[1] == 2:
        return arr.copy(), {"mode": "passthrough_stereo", "lfe_included": False}
    if arr.shape[1] < 6:
        return arr[:, :2].copy(), {"mode": f"truncate_{arr.shape[1]}ch_to_2ch", "lfe_included": False}

    fl = arr[:, 0]
    fr = arr[:, 1]
    fc = arr[:, 2]
    lfe = arr[:, 3]
    sl = arr[:, 4]
    sr = arr[:, 5]

    front_rms = math.sqrt(float(np.mean(0.5 * (fl * fl + fr * fr)))) if fl.size else 0.0
    sur_rms = math.sqrt(float(np.mean(0.5 * (sl * sl + sr * sr)))) if sl.size else 0.0
    front_db = _linear_to_db(front_rms)
    sur_db = _linear_to_db(sur_rms)
    sur_vs_front_db = round(sur_db - front_db, 3)

    inv_sqrt2 = 1.0 / math.sqrt(2.0)  # -3.01 dB per ITU-R BS.775-4
    extra_sur_att_db = 0.0
    if sur_rms > 0.0 and front_rms > 0.0 and sur_vs_front_db > surround_excess_threshold_db:
        extra_sur_att_db = max(-12.0, -(sur_vs_front_db - surround_excess_threshold_db))
    sur_gain = inv_sqrt2 * _db_to_linear(extra_sur_att_db)

    out_l = fl + inv_sqrt2 * fc + sur_gain * sl
    out_r = fr + inv_sqrt2 * fc + sur_gain * sr
    if include_lfe:
        out_l = out_l + 0.5 * lfe
        out_r = out_r + 0.5 * lfe

    stereo = np.stack([out_l, out_r], axis=1)
    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    norm_scale = 1.0
    if peak > 0.99:
        norm_scale = 0.98 / peak
        stereo = stereo * norm_scale

    return stereo.astype(np.float32), {
        "mode": "5.1_to_2.0_itu_bs775",
        "lfe_included": bool(include_lfe),
        "front_rms_db": round(front_db, 3),
        "surround_rms_db": round(sur_db, 3),
        "surround_vs_front_db": sur_vs_front_db,
        "surround_extra_attenuation_db": round(extra_sur_att_db, 3),
        "surround_gain_linear": round(sur_gain, 5),
        "headroom_norm_scale": round(norm_scale, 5),
    }


def _apply_ffmpeg_adeclip(audio: np.ndarray, sample_rate: int = AUDIO_SAMPLE_RATE) -> np.ndarray:
    """Run FFmpeg ``adeclip=method=s`` (save mode) on float32 audio when clipping >= 5 runs."""
    with tempfile.TemporaryDirectory() as tmp:
        in_wav = Path(tmp) / "in_clip.wav"
        out_wav = Path(tmp) / "out_declip.wav"
        write_wav_float32(in_wav, audio, sample_rate)
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-drc_scale",
            "0",
            "-i",
            str(in_wav),
            "-af",
            "adeclip=method=s",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_f32le",
            str(out_wav),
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
        if proc.returncode != 0 or not out_wav.is_file():
            raise RuntimeError(f"FFmpeg adeclip fallo: {proc.stderr.strip()}")
        declipped, _ = read_wav_float32(out_wav)
        return declipped if declipped.shape == audio.shape else audio


def _apply_ms_side_hpf(
    stereo: np.ndarray,
    *,
    cutoff_hz: float = 90.0,
    sample_rate: int = AUDIO_SAMPLE_RATE,
) -> np.ndarray:
    """High-pass filter ONLY the Side (L - R) component below ``cutoff_hz`` to tighten low-end phase."""
    arr = np.asarray(stereo, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return arr
    mid = 0.5 * (arr[:, 0] + arr[:, 1])
    side = 0.5 * (arr[:, 0] - arr[:, 1])
    side_filt = apply_butterworth_hpf_2nd_order(side[:, None], cutoff_hz, sample_rate=sample_rate)[:, 0]
    out_l = mid + side_filt
    out_r = mid - side_filt
    return np.stack([out_l, out_r], axis=1).astype(np.float32)


def _apply_gentle_compressor(
    stereo: np.ndarray,
    *,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    threshold_db: float = -16.0,
    ratio: float = 1.6,
    max_gr_db: float = MAX_COMP_GR_DB,
    attack_ms: float = 30.0,
    release_ms: float = 180.0,
) -> tuple[np.ndarray, float]:
    """Conditional concert bus compressor strictly capped at ``GR <= 2.0 dB``."""
    arr = np.asarray(stereo, dtype=np.float32)
    if arr.size == 0:
        return stereo.astype(np.float32), 0.0

    # Block-level envelope (2 ms blocks = 96 samples @ 48 kHz) for fast CPU execution
    hop = max(1, int(round(sample_rate * 0.002)))
    n = arr.shape[0]
    n_blocks = (n + hop - 1) // hop
    env_db = np.empty(n_blocks, dtype=np.float64)
    for idx in range(n_blocks):
        blk = arr[idx * hop : min(n, (idx + 1) * hop)]
        rms = math.sqrt(float(np.mean(blk * blk))) if blk.size else 0.0
        env_db[idx] = _linear_to_db(rms)

    att_coeff = math.exp(-hop / max(1.0, sample_rate * (attack_ms / 1000.0)))
    rel_coeff = math.exp(-hop / max(1.0, sample_rate * (release_ms / 1000.0)))

    gr_blocks = np.zeros(n_blocks, dtype=np.float64)
    cur_gr = 0.0
    max_observed = 0.0
    for idx in range(n_blocks):
        over = max(0.0, env_db[idx] - threshold_db)
        target_gr = min(max_gr_db, over * (1.0 - 1.0 / ratio))
        if target_gr > cur_gr:
            cur_gr = att_coeff * cur_gr + (1.0 - att_coeff) * target_gr
        else:
            cur_gr = rel_coeff * cur_gr + (1.0 - rel_coeff) * target_gr
        gr_blocks[idx] = cur_gr
        if cur_gr > max_observed:
            max_observed = cur_gr

    gains = np.repeat(np.power(10.0, -gr_blocks / 20.0).astype(np.float32), hop)[:n]
    return (arr * gains[:, None]).astype(np.float32), round(max_observed, 3)


def apply_true_peak_brickwall_limiter(
    audio: np.ndarray,
    *,
    ceiling_dbtp: float = ARCHIVAL_TRUE_PEAK_CEILING_DB,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    release_ms: float = 80.0,
) -> np.ndarray:
    """4x oversampled True Peak brickwall limiter (uses ``pedalboard.Limiter`` if installed)."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()
    if arr.ndim == 1:
        arr = arr[:, None]

    # Try Spotify Pedalboard Limiter if available in local environment
    try:
        import pedalboard  # type: ignore[import-not-found]

        limiter = pedalboard.Limiter(threshold_db=float(ceiling_dbtp), release_ms=float(release_ms))
        limited = limiter(arr.T, sample_rate).T.astype(np.float32)
        if compute_true_peak_dbtp(limited) <= ceiling_dbtp - 0.01:
            return limited
        arr = limited
    except Exception:
        pass

    # Pure-NumPy 4x True Peak lookahead brickwall limiter
    ceiling_lin = _db_to_linear(ceiling_dbtp - 0.04)  # 0.04 dB safety margin for 4x inter-sample peaks
    n_frames, n_ch = arr.shape
    hop = max(1, int(round(sample_rate * 0.001)))  # 1 ms blocks
    n_blocks = (n_frames + hop - 1) // hop

    block_peaks = np.empty(n_blocks, dtype=np.float64)
    for b in range(n_blocks):
        s0 = b * hop
        s1 = min(n_frames, s0 + hop)
        block_peaks[b] = float(np.max(np.abs(arr[s0:s1])))

    # 3 ms lookahead peak max + smooth release envelope
    lookahead_blocks = 3
    rel_coeff = math.exp(-hop / max(1.0, sample_rate * (release_ms / 1000.0)))
    gain_blocks = np.ones(n_blocks, dtype=np.float64)
    cur_gain = 1.0
    for b in range(n_blocks):
        win_peak = float(np.max(block_peaks[b : min(n_blocks, b + lookahead_blocks + 1)]))
        target_gain = min(1.0, ceiling_lin / win_peak) if win_peak > ceiling_lin else 1.0
        if target_gain < cur_gain:
            cur_gain = target_gain
        else:
            cur_gain = rel_coeff * cur_gain + (1.0 - rel_coeff) * target_gain
        gain_blocks[b] = cur_gain

    sample_gains = np.interp(
        np.arange(n_frames, dtype=np.float64),
        np.arange(n_blocks, dtype=np.float64) * hop,
        gain_blocks,
    )
    out = arr * sample_gains[:, None].astype(np.float32)

    # Final 4x True Peak verification & exact safety ceiling trim (guarantees <= ceiling_dbtp)
    for _ in range(3):
        tp = compute_true_peak_dbtp(out)
        if tp <= ceiling_dbtp:
            break
        trim = _db_to_linear((ceiling_dbtp - 0.03) - tp)
        out = (out * trim).astype(np.float32)
    return out


def _has_bs_roformer_weights(weights_dir: Path | None) -> bool:
    if weights_dir is None or not weights_dir.is_dir():
        return False
    return any(
        p.suffix.lower() in (".ckpt", ".safetensors", ".pt", ".pth")
        for p in weights_dir.iterdir()
        if p.is_file()
    )


def run_audio_mastering_pipeline(
    source_media_path: Path,
    output_dir: Path,
    *,
    profile: AudioProfile = "purista",
    target_lufs: float = DEFAULT_TARGET_LUFS,
    include_lfe: bool = False,
    bs_roformer_weights_dir: Path | None = None,
    stem_name: str | None = None,
) -> AudioMasterResult:
    """Execute full ADR-05 mastering pipeline (Profiles A / B / C) from source media to 24-bit WAVs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = stem_name or source_media_path.stem

    analysis, raw_audio = analyze_audio(source_media_path)

    stages_applied: list[str] = ["extract_f32_48k_drc_scale_0"]
    downmix_info: dict[str, Any] = {}
    downmix_applied = False
    if raw_audio.ndim == 2 and raw_audio.shape[1] != 2:
        stereo, downmix_info = downmix_51_to_stereo(raw_audio, include_lfe=include_lfe)
        downmix_applied = True
        stages_applied.append(f"downmix:{downmix_info.get('mode', 'stereo')}")
    elif raw_audio.ndim == 1:
        stereo, downmix_info = downmix_51_to_stereo(raw_audio, include_lfe=include_lfe)
        downmix_applied = True
        stages_applied.append("downmix:mono_to_stereo")
    else:
        stereo = raw_audio.astype(np.float32, copy=True)

    effective_profile: Literal["purista", "dsp_clasico", "hibrido_ia"] = profile
    fallback_reason: str | None = None
    if profile == "hibrido_ia":
        effective_profile = "dsp_clasico"
        fallback_reason = (
            ("Procesamiento BS-RoFormer local no disponible; " if _has_bs_roformer_weights(bs_roformer_weights_dir)
             else "Pesos locales de separacion BS-RoFormer no instalados; ")
            + "fallback trazable a Perfil B (DSP Clasico)."
        )
        stages_applied.append("profile_c_fallback_to_dsp_clasico")

    adeclip_applied = False
    ms_side_hpf_applied = False
    compressor_max_gr_db = 0.0
    linear_gain_db = 0.0
    tpdf_applied = False

    archival_wav = output_dir / f"{safe_stem}_master_24bit_48k.wav"
    lossy_wav = output_dir / f"{safe_stem}_lossy_prep_24bit_48k.wav"

    if effective_profile == "purista":
        # Profile A: bit-exact / spectral & dynamic bypass
        stages_applied.append("profile_a_purista_bypass")
        peak = compute_true_peak_dbtp(stereo)
        archival_audio = stereo if peak <= ARCHIVAL_TRUE_PEAK_CEILING_DB else (
            stereo * _db_to_linear(ARCHIVAL_TRUE_PEAK_CEILING_DB - 0.03 - peak)
        ).astype(np.float32)
        lossy_audio = stereo if peak <= LOSSY_TRUE_PEAK_CEILING_DB else (
            stereo * _db_to_linear(LOSSY_TRUE_PEAK_CEILING_DB - 0.03 - peak)
        ).astype(np.float32)
        exact_pcm24 = np.equal(stereo * (1 << 23), np.rint(stereo * (1 << 23))).all()
        dither_archive = archival_audio is not stereo or not exact_pcm24
        dither_lossy = lossy_audio is not stereo or not exact_pcm24
        tpdf_applied = dither_archive or dither_lossy
        if archival_audio is not stereo or lossy_audio is not stereo:
            stages_applied.append("profile_a_uniform_true_peak_trim")
        write_wav_pcm24_tpdf(archival_wav, archival_audio, AUDIO_SAMPLE_RATE, apply_tpdf_dither=dither_archive)
        write_wav_pcm24_tpdf(lossy_wav, lossy_audio, AUDIO_SAMPLE_RATE, apply_tpdf_dither=dither_lossy)
    else:
        # Profile B: ADR-05 Classic DSP chain in float32 @ 48 kHz
        work = stereo.copy()
        # 1. DC offset removal + 28 Hz minimum-phase Butterworth HPF (12 dB/oct)
        if work.size > 0:
            work = work - np.mean(work, axis=0, keepdims=True)
        work_f32 = apply_butterworth_hpf_2nd_order(work, 28.0, sample_rate=AUDIO_SAMPLE_RATE)
        stages_applied.append("dc_offset_and_hpf_28hz_12db_oct")

        # 2. Conditional adeclip when clipped_runs >= 5
        if analysis.clipped_runs >= 5:
            work_f32 = _apply_ffmpeg_adeclip(work_f32, sample_rate=AUDIO_SAMPLE_RATE)
            adeclip_applied = True
            stages_applied.append("adeclip_method_save")

        # 3. Conditional M/S 90 Hz Side HPF when phase < 120 Hz is < +0.30
        if analysis.low_freq_phase_corr < 0.30:
            work_f32 = _apply_ms_side_hpf(work_f32, cutoff_hz=90.0, sample_rate=AUDIO_SAMPLE_RATE)
            ms_side_hpf_applied = True
            stages_applied.append("ms_side_hpf_90hz")

        # 4. Gentle concert mastering EQ (strictly <= +/-2 dB)
        work_f32 = _apply_peaking_eq(work_f32, freq_hz=320.0, gain_db=-0.8, q=1.1, sample_rate=AUDIO_SAMPLE_RATE)
        work_f32 = _apply_peaking_eq(work_f32, freq_hz=10000.0, gain_db=+0.8, q=0.8, sample_rate=AUDIO_SAMPLE_RATE)
        stages_applied.append("gentle_eq_le_2db")

        # 5. Conditional gentle compressor (GR <= 2 dB)
        work_f32, compressor_max_gr_db = _apply_gentle_compressor(work_f32, sample_rate=AUDIO_SAMPLE_RATE)
        stages_applied.append(f"gentle_compressor_gr_{compressor_max_gr_db:.2f}db")

        # 6. Linear loudness gain via ebur128=peak=true (NEVER FFmpeg loudnorm)
        with tempfile.TemporaryDirectory() as scratch:
            pre_lim_wav = Path(scratch) / "pre_limiter_f32.wav"
            write_wav_float32(pre_lim_wav, work_f32, AUDIO_SAMPLE_RATE)
            measured_lufs, _ = measure_ebur128(pre_lim_wav, fallback_audio=work_f32)
        if measured_lufs > -60.0:
            linear_gain_db = round(max(-6.0, min(6.0, target_lufs - measured_lufs)), 3)
            work_f32 = (work_f32 * _db_to_linear(linear_gain_db)).astype(np.float32)
        stages_applied.append(f"ebur128_linear_gain_{linear_gain_db:+.2f}db")

        # 7. Dual 4x True Peak brickwall limiting (-1.0 dBTP archival FLAC / -1.5 dBTP lossy AAC)
        archival_audio = apply_true_peak_brickwall_limiter(
            work_f32,
            ceiling_dbtp=ARCHIVAL_TRUE_PEAK_CEILING_DB,
            sample_rate=AUDIO_SAMPLE_RATE,
        )
        lossy_audio = apply_true_peak_brickwall_limiter(
            work_f32,
            ceiling_dbtp=LOSSY_TRUE_PEAK_CEILING_DB,
            sample_rate=AUDIO_SAMPLE_RATE,
        )
        stages_applied.append("true_peak_limiter_4x_dual_ceiling")

        # 8. Quantize to 24-bit PCM with TPDF dither at export only
        tpdf_applied = True
        write_wav_pcm24_tpdf(archival_wav, archival_audio, AUDIO_SAMPLE_RATE, apply_tpdf_dither=True)
        write_wav_pcm24_tpdf(lossy_wav, lossy_audio, AUDIO_SAMPLE_RATE, apply_tpdf_dither=True)
        stages_applied.append("quantize_24bit_tpdf_dither")

    archival_lufs, _ = measure_ebur128(archival_wav, fallback_audio=archival_audio)
    lossy_lufs, _ = measure_ebur128(lossy_wav, fallback_audio=lossy_audio)
    archival_tp = compute_true_peak_dbtp(archival_audio)
    lossy_tp = compute_true_peak_dbtp(lossy_audio)

    return AudioMasterResult(
        requested_profile=profile,
        effective_profile=effective_profile,
        fallback_reason=fallback_reason,
        downmix_applied=downmix_applied,
        downmix_info=downmix_info,
        adeclip_applied=adeclip_applied,
        ms_side_hpf_applied=ms_side_hpf_applied,
        compressor_max_gr_db=compressor_max_gr_db,
        linear_gain_db=linear_gain_db,
        archival_wav_24bit_path=str(archival_wav),
        lossy_wav_path=str(lossy_wav),
        archival_lufs=round(archival_lufs, 3),
        archival_true_peak_dbtp=round(archival_tp, 3),
        lossy_lufs=round(lossy_lufs, 3),
        lossy_true_peak_dbtp=round(lossy_tp, 3),
        tpdf_dither_applied=tpdf_applied,
        analysis=analysis,
        stages_applied=stages_applied,
    )
