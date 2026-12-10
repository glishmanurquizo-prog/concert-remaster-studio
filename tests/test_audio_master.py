"""Unit & real-FFmpeg integration tests for ADR-05 ``core/audio_master/``."""

from __future__ import annotations

import ast
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from core.audio_master import (
    ARCHIVAL_TRUE_PEAK_CEILING_DB,
    AUDIO_SAMPLE_RATE,
    LOSSY_TRUE_PEAK_CEILING_DB,
    build_mkv_flac_remux_cmd,
    build_mp4_aac_remux_cmd,
    build_safe_audio_extract_cmd,
    compute_true_peak_dbtp,
    downmix_51_to_stereo,
    gcc_phat_offset_ms,
    read_wav_float32,
    remux_dual_deliverables,
    run_audio_mastering_pipeline,
    verify_av_sync,
    write_wav_float32,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIO_MASTER_DIR = REPO_ROOT / "core" / "audio_master"

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)


def _make_impulse_and_sine_stereo(duration_s: float = 3.0, sr: int = AUDIO_SAMPLE_RATE, amp: float = 0.5) -> np.ndarray:
    """Create stereo signal with 440 Hz tone + broadband Dirac impulses for exact GCC-PHAT lock."""
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    tone = amp * 0.4 * np.sin(2.0 * math.pi * 440.0 * t)
    sig = np.stack([tone, tone * 0.95], axis=1)
    # Inject crisp impulses across start, center, and end windows
    for frac in (0.10, 0.20, 0.45, 0.55, 0.80, 0.90):
        idx = int(frac * n)
        if 4 < idx < n - 4:
            sig[idx, 0] += amp * 0.9
            sig[idx, 1] += amp * 0.9
    return np.clip(sig, -0.95, 0.95).astype(np.float32)


def _mux_synthetic_video_with_wav(tmp_path: Path, wav_path: Path, out_mkv: Path, duration_s: float = 3.0) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=320x180:rate=30:duration={duration_s}",
        "-i",
        str(wav_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx265",
        "-preset",
        "ultrafast",
        "-x265-params",
        "log-level=error:pools=2",
        "-pix_fmt",
        "yuv420p10le",
        "-c:a",
        "pcm_s24le",
        str(out_mkv),
    ]
    subprocess.run(cmd, check=True)
    return out_mkv


def test_drc_scale_zero_before_input_and_loudnorm_strictly_banned() -> None:
    """Verify -drc_scale 0 always precedes -i and FFmpeg loudnorm is never used in core/audio_master/."""
    cmd = build_safe_audio_extract_cmd(Path("concert.vob"), Path("out.wav"))
    assert "-drc_scale" in cmd and "-i" in cmd
    drc_idx = cmd.index("-drc_scale")
    i_idx = cmd.index("-i")
    assert drc_idx < i_idx, "-drc_scale 0 must appear strictly BEFORE -i"
    assert cmd[drc_idx + 1] == "0"

    # AST + string-literal scan across all core/audio_master/*.py modules
    for py_file in AUDIO_MASTER_DIR.glob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                # Ignore module/function docstrings; forbid loudnorm in any runtime string/filter
                if "loudnorm" in node.value.lower() and not (
                    isinstance(node, ast.Constant) and node.value.strip().startswith(("Concert Audio", "Safe AC-3"))
                ):
                    pytest.fail(f"Prohibited 'loudnorm' string found in {py_file.name}: {node.value!r}")

    # Remux commands must never include -shortest
    mkv_cmd = build_mkv_flac_remux_cmd(Path("v.mp4"), Path("a.wav"), Path("out.mkv"))
    mp4_cmd = build_mp4_aac_remux_cmd(Path("v.mp4"), Path("a.wav"), Path("out.mp4"))
    assert "-shortest" not in mkv_cmd
    assert "-shortest" not in mp4_cmd
    assert "-cues_to_front" in mkv_cmd and "flac" in mkv_cmd
    assert "+faststart" in mp4_cmd[mp4_cmd.index("-movflags") + 1] and "320k" in mp4_cmd
    for command in (mkv_cmd, mp4_cmd):
        assert all(command[i - 2 : i] == ["-drc_scale", "0"] for i, flag in enumerate(command) if flag == "-i")


def test_downmix_51_discards_lfe_and_attenuates_excessive_surrounds() -> None:
    """5.1 -> 2.0 downmix discards LFE by default and attenuates loud SL/SR (> -6 dB vs front)."""
    n = AUDIO_SAMPLE_RATE  # 1 second
    t = np.arange(n, dtype=np.float64) / float(AUDIO_SAMPLE_RATE)
    front_tone = 0.25 * np.sin(2.0 * math.pi * 440.0 * t)
    lfe_tone = 0.90 * np.sin(2.0 * math.pi * 50.0 * t)
    loud_surround = 0.25 * np.sin(2.0 * math.pi * 1000.0 * t)  # 0 dB vs front (> -6 dB)

    audio_51 = np.zeros((n, 6), dtype=np.float32)
    audio_51[:, 0] = front_tone  # FL
    audio_51[:, 1] = front_tone  # FR
    audio_51[:, 3] = lfe_tone  # LFE (must be discarded by default)
    audio_51[:, 4] = loud_surround  # SL
    audio_51[:, 5] = loud_surround  # SR

    stereo, info = downmix_51_to_stereo(audio_51, include_lfe=False)
    assert stereo.shape == (n, 2)
    assert info["lfe_included"] is False
    assert info["surround_extra_attenuation_db"] < -5.0

    # Verify 50 Hz LFE energy is absent from output spectrum
    spec = np.abs(np.fft.rfft(stereo[:, 0].astype(np.float64)))
    freqs = np.fft.rfftfreq(n, d=1.0 / AUDIO_SAMPLE_RATE)
    bin_50 = int(np.argmin(np.abs(freqs - 50.0)))
    bin_440 = int(np.argmin(np.abs(freqs - 440.0)))
    assert spec[bin_50] < spec[bin_440] * 1e-4


@requires_ffmpeg
def test_profile_a_purista_and_profile_b_dsp_true_peak_ceilings_and_profile_c_fallback(
    tmp_path: Path,
) -> None:
    """Profile A preserves signal cleanly; Profile B obeys -1.0/-1.5 dBTP + TPDF; Profile C falls back."""
    # Hot signal (+0 dBFS peaks + DC offset) to stress Profile B limiter
    n = int(AUDIO_SAMPLE_RATE * 2.0)
    t = np.arange(n, dtype=np.float64) / float(AUDIO_SAMPLE_RATE)
    hot = 0.96 * np.sin(2.0 * math.pi * 1000.0 * t) + 0.03  # DC offset + near-0dBFS sine
    stereo = np.stack([hot, hot], axis=1).astype(np.float32)
    src_wav = write_wav_float32(tmp_path / "hot_source.wav", stereo, AUDIO_SAMPLE_RATE)

    # A clean source already on the 24-bit grid is preserved exactly.
    clean = (np.rint(stereo * (1 << 22)) / (1 << 23)).astype(np.float32)
    clean_wav = write_wav_float32(tmp_path / "clean_source.wav", clean)
    res_a = run_audio_mastering_pipeline(clean_wav, tmp_path / "out_a", profile="purista")
    assert res_a.effective_profile == "purista"
    assert res_a.tpdf_dither_applied is False
    out_a, sr_a = read_wav_float32(Path(res_a.archival_wav_24bit_path))
    assert sr_a == AUDIO_SAMPLE_RATE
    np.testing.assert_array_equal(out_a, clean)
    hot_a = run_audio_mastering_pipeline(src_wav, tmp_path / "out_hot_a", profile="purista")
    assert hot_a.archival_true_peak_dbtp <= -1.0
    assert hot_a.lossy_true_peak_dbtp <= -1.5
    assert hot_a.tpdf_dither_applied

    # Profile B (DSP Clasico): enforces -1.0 dBTP (archival) & -1.5 dBTP (lossy) + TPDF 24-bit
    res_b = run_audio_mastering_pipeline(src_wav, tmp_path / "out_b", profile="dsp_clasico")
    assert res_b.effective_profile == "dsp_clasico"
    assert res_b.tpdf_dither_applied is True
    assert res_b.archival_true_peak_dbtp <= ARCHIVAL_TRUE_PEAK_CEILING_DB + 0.05
    assert res_b.lossy_true_peak_dbtp <= LOSSY_TRUE_PEAK_CEILING_DB + 0.05
    out_b_arch, _ = read_wav_float32(Path(res_b.archival_wav_24bit_path))
    out_b_lossy, _ = read_wav_float32(Path(res_b.lossy_wav_path))
    assert compute_true_peak_dbtp(out_b_arch) <= ARCHIVAL_TRUE_PEAK_CEILING_DB + 0.05
    assert compute_true_peak_dbtp(out_b_lossy) <= LOSSY_TRUE_PEAK_CEILING_DB + 0.05

    # Profile C (Hibrido IA) without BS-RoFormer weights -> explicit traceable fallback to Profile B
    res_c = run_audio_mastering_pipeline(
        src_wav,
        tmp_path / "out_c",
        profile="hibrido_ia",
        bs_roformer_weights_dir=tmp_path / "nonexistent_weights",
    )
    assert res_c.requested_profile == "hibrido_ia"
    assert res_c.effective_profile == "dsp_clasico"
    assert res_c.fallback_reason is not None and "BS-RoFormer" in res_c.fallback_reason


@requires_ffmpeg
def test_dual_deliverables_and_gcc_phat_sync_pass_and_25ms_drift_detection(tmp_path: Path) -> None:
    """Verify .mkv (FLAC 24-bit, 0 priming) + .mp4 (AAC 320k +faststart) & GCC-PHAT +/-25 ms detection."""
    sig = _make_impulse_and_sine_stereo(duration_s=3.0)
    src_wav = write_wav_float32(tmp_path / "src_sync.wav", sig, AUDIO_SAMPLE_RATE)
    src_mkv = _mux_synthetic_video_with_wav(tmp_path, src_wav, tmp_path / "concert_src.mkv", duration_s=3.0)

    master_res = run_audio_mastering_pipeline(src_mkv, tmp_path / "audio_work", profile="purista")
    deliv = remux_dual_deliverables(
        src_mkv,
        Path(master_res.archival_wav_24bit_path),
        Path(master_res.lossy_wav_path),
        tmp_path / "deliverables",
        stem_name="concert_live",
    )
    assert deliv.mkv_flac_path is not None and Path(deliv.mkv_flac_path).is_file()
    assert deliv.mp4_aac_path is not None and Path(deliv.mp4_aac_path).is_file()

    # Probe MKV audio stream: FLAC 24-bit / 48 kHz
    mkv_probe = json.loads(
        subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", deliv.mkv_flac_path],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert any(stream.get("pix_fmt") == "yuv420p10le" and stream["codec_name"] == "hevc" for stream in mkv_probe["streams"])
    mkv_audio = next(s for s in mkv_probe["streams"] if s["codec_type"] == "audio")
    assert mkv_audio["codec_name"] == "flac"
    assert int(mkv_audio.get("bits_per_raw_sample") or 0) == 24
    assert int(mkv_audio["sample_rate"]) == AUDIO_SAMPLE_RATE

    # Probe MP4 audio stream: AAC-LC 48 kHz + faststart (moov before mdat)
    mp4_bytes = Path(deliv.mp4_aac_path).read_bytes()
    assert mp4_bytes.find(b"moov") < mp4_bytes.find(b"mdat")
    mp4_probe = json.loads(
        subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", deliv.mp4_aac_path],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert any(stream.get("pix_fmt") == "yuv420p10le" and stream["codec_name"] == "hevc" for stream in mp4_probe["streams"])
    mp4_audio = next(s for s in mp4_probe["streams"] if s["codec_type"] == "audio")
    assert mp4_audio["codec_name"] == "aac"
    assert int(mp4_audio["sample_rate"]) == AUDIO_SAMPLE_RATE
    from core.audio_master.analyzer import measure_ebur128

    assert measure_ebur128(Path(deliv.mp4_aac_path))[1] <= -1.5
    for path in (src_mkv, Path(deliv.mkv_flac_path), Path(deliv.mp4_aac_path)):
        packets = subprocess.check_output([
            "ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path),
        ], text=True)
        assert packets.strip() == "90"

    # GCC-PHAT on aligned MKV FLAC deliverable must PASS (|offset_ms| < 5.0, |drift_ms| < 1.0)
    sync_ok = verify_av_sync(src_mkv, Path(deliv.mkv_flac_path))
    assert sync_ok.passed is True
    assert sync_ok.status == "PASS"
    assert abs(sync_ok.offset_ms) < 5.0
    assert abs(sync_ok.drift_ms) < 1.0
    assert len(sync_ok.windows) == 3

    # Inject an artificial +25 ms delay -> GCC-PHAT MUST detect ~+25 ms and FAIL
    delay_samples = int(round(0.025 * AUDIO_SAMPLE_RATE))
    delayed = np.vstack([np.zeros((delay_samples, 2), dtype=np.float32), sig[:-delay_samples]])
    off_ms, _ = gcc_phat_offset_ms(sig, delayed, sample_rate=AUDIO_SAMPLE_RATE)
    assert 23.0 <= off_ms <= 27.0

    delayed_wav = write_wav_float32(tmp_path / "delayed_25ms.wav", delayed, AUDIO_SAMPLE_RATE)
    sync_bad = verify_av_sync(src_wav, delayed_wav)
    assert sync_bad.passed is False
    assert sync_bad.status == "FAIL"
    assert 23.0 <= sync_bad.offset_ms <= 27.0


@requires_ffmpeg
def test_sync_with_broadband_noise_and_missing_audio(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    reference = rng.normal(0, 0.08, (AUDIO_SAMPLE_RATE, 2)).astype(np.float32)
    noise = rng.normal(0, 0.02, reference.shape).astype(np.float32)
    ref = write_wav_float32(tmp_path / "reference.wav", reference)
    aligned = write_wav_float32(tmp_path / "aligned.wav", reference + noise)
    assert verify_av_sync(ref, aligned).status == "PASS"
    delay_samples = AUDIO_SAMPLE_RATE // 40
    delayed = np.pad(reference[:-delay_samples], ((delay_samples, 0), (0, 0))) + noise
    mismatch = verify_av_sync(ref, write_wav_float32(tmp_path / "delayed.wav", delayed))
    assert mismatch.status == "FAIL"
    assert mismatch.offset_ms == pytest.approx(25, abs=0.1)
    silent_video = tmp_path / "no-audio.mkv"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=32x24:duration=0.5",
        "-c:v", "ffv1", str(silent_video),
    ], check=True)
    assert verify_av_sync(silent_video, silent_video).status == "SKIP"
    assert verify_av_sync(ref, silent_video).status == "FAIL"
