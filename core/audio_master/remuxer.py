"""Dual Certified Deliverable Remuxer (ADR-05).

Produces both broadcast/archive deliverables from a mastered video stream (``-c:v copy``)
without ever passing ``-shortest``:
1. Master Archive / YouTube Upload (``.mkv``): video copy + ``FLAC 24-bit / 48 kHz``
   with ``-cues_to_front 1`` (0 priming samples, 0 ``elst`` atom).
2. Universal Distribution (``.mp4``): video copy + ``AAC-LC 320k CBR / 48 kHz``
   with ``-movflags +faststart``.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path

from pydantic import BaseModel

from core.audio_master.analyzer import AUDIO_SAMPLE_RATE, measure_ebur128
from core.process_utils import hidden_subprocess_kwargs


class DualDeliverableResult(BaseModel):
    """Paths and codec summary for the certified dual deliverables."""

    mkv_flac_path: str | None = None
    mp4_aac_path: str | None = None
    mkv_audio_codec: str = "flac"
    mkv_bits_per_raw_sample: int = 24
    mp4_audio_codec: str = "aac"
    mp4_audio_bitrate: str = "320k"


def build_mkv_flac_remux_cmd(
    video_path: Path,
    archival_audio_wav: Path,
    output_mkv: Path,
) -> list[str]:
    """Build FFmpeg command for Master Archive ``.mkv`` (``-c:v copy`` + FLAC 24-bit 48 kHz)."""
    return [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-drc_scale",
        "0",
        "-i",
        str(video_path),
        "-drc_scale",
        "0",
        "-i",
        str(archival_audio_wav),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "flac",
        "-sample_fmt",
        "s32",
        "-bits_per_raw_sample",
        "24",
        "-ar",
        str(AUDIO_SAMPLE_RATE),
        "-compression_level",
        "8",
        "-cues_to_front",
        "1",
        str(output_mkv),
    ]


def build_mp4_aac_remux_cmd(
    video_path: Path,
    lossy_audio_wav: Path,
    output_mp4: Path,
    *,
    use_libfdk_aac: bool = False,
) -> list[str]:
    """Build FFmpeg command for Universal ``.mp4`` (``-c:v copy`` + AAC-LC 320k + ``+faststart``)."""
    return [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-drc_scale",
        "0",
        "-i",
        str(video_path),
        "-drc_scale",
        "0",
        "-i",
        str(lossy_audio_wav),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "libfdk_aac" if use_libfdk_aac else "aac",
        *(["-cutoff", "18000"] if use_libfdk_aac else []),
        "-profile:a",
        "aac_low",
        "-b:a",
        "320k",
        "-ar",
        str(AUDIO_SAMPLE_RATE),
        "-movflags",
        "+write_colr+faststart",
        str(output_mp4),
    ]


def _use_fdk_for_legacy_ffmpeg() -> bool:
    version = subprocess.run(
        ["ffmpeg", "-version"],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        **hidden_subprocess_kwargs(),
    ).stdout
    release = re.search(r"^ffmpeg version (\d+)\.(\d+)", version)
    return (
        release is not None
        and tuple(map(int, release.groups())) < (9, 1)
        and "--enable-libfdk-aac" in version
    )


def remux_dual_deliverables(
    video_path: Path,
    archival_audio_wav: Path,
    lossy_audio_wav: Path,
    output_dir: Path,
    *,
    stem_name: str | None = None,
    emit_mkv_flac: bool = True,
    emit_mp4_aac: bool = True,
) -> DualDeliverableResult:
    """Atomically remux mastered video + audio into certified ``.mkv`` (FLAC 24-bit) & ``.mp4`` (AAC 320k)."""
    video_path = Path(video_path)
    archival_audio_wav = Path(archival_audio_wav)
    lossy_audio_wav = Path(lossy_audio_wav)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = stem_name or video_path.stem

    mkv_final: str | None = None
    mp4_final: str | None = None

    with tempfile.TemporaryDirectory(dir=output_dir, prefix=".audio-remux-") as scratch:
        staged: list[tuple[Path, Path]] = []
        if emit_mkv_flac:
            dest = output_dir / f"{safe_stem}_master_flac24.mkv"
            temp = Path(scratch) / dest.name
            _run_remux(build_mkv_flac_remux_cmd(video_path, archival_audio_wav, temp), temp)
            staged.append((temp, dest))
            mkv_final = str(dest)

        if emit_mp4_aac:
            dest = output_dir / f"{safe_stem}_master_aac320.mp4"
            temp = Path(scratch) / dest.name
            cmd = build_mp4_aac_remux_cmd(
                video_path, lossy_audio_wav, temp, use_libfdk_aac=_use_fdk_for_legacy_ffmpeg(),
            )
            gain_db = 0.0
            for _ in range(4):
                _run_remux([*cmd[:-1], "-af", f"volume={gain_db:.3f}dB", cmd[-1]], temp)
                _, peak = measure_ebur128(temp)
                if peak <= -1.5:
                    break
                gain_db -= peak + 1.6
            else:
                raise RuntimeError("El AAC codificado no cumple el techo de -1.5 dBTP.")
            staged.append((temp, dest))
            mp4_final = str(dest)

        for temp, dest in staged:
            os.replace(temp, dest)

    return DualDeliverableResult(mkv_flac_path=mkv_final, mp4_aac_path=mp4_final)


def _run_remux(cmd: list[str], output: Path) -> None:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        **hidden_subprocess_kwargs(),
    )
    if proc.returncode != 0 or not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError(f"Remux {output.suffix} fallo: {proc.stderr.strip()}")
