"""ADR-04 Forensic DVD Premaster Pipeline Runner & Post-Encode Auditor.

Orchestrates:
1. ``cadence_probe.py`` -> atomically writes ``premaster_plan.json``.
2. Pipes ``vspipe -c y4m premaster.vpy - | ffmpeg`` to 10-bit ``x264_10bit`` (CRF 10 default)
   or ``ffv1_10bit`` stamping exact SAR and BT.709 ``1-1-1 tv`` VUI metadata, preserving audio
   with ``-drc_scale 0`` before ``-i`` (for AC-3) and zero orphan processes on cancel/SIGINT/SIGTERM.
3. ``verify_premaster()`` audits dimensions, mod-16 ``seedvr2_target``, BT.709 tagging,
   progressive 10-bit pixel format, and writes ``seedvr2_handoff.json`` containing
   ``post_seedvr2_unpad``, ``out_sar``, ``fps``, and ``vfi_policy``.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.ingest_premaster.cadence_probe import (
    PostSeedVR2Unpad,
    PremasterMode,
    PremasterPlan,
    VfiPolicy,
    probe_cadence,
    write_premaster_plan_json,
)
from core.process_utils import hidden_subprocess_kwargs

PremasterCodec = Literal["x264_10bit", "ffv1_10bit"]
PREMASTER_VPY_PATH = Path(__file__).resolve().parent / "premaster.vpy"


class PremasterEncodeConfig(BaseModel):
    """Configuration for executing the ADR-04 10-bit premaster pipeline."""

    codec: PremasterCodec = "x264_10bit"
    crf: int = Field(default=10, ge=0, le=28)
    preset: str = "slow"
    mode_override: PremasterMode | None = None
    hero_2x_mode: bool = False
    enable_composite_restore: bool = False
    enable_bbmod: bool = False
    copy_audio: bool = True
    vsr_scale: float = Field(default=2.5, gt=0.0)
    pad_mod: int = Field(default=32, ge=16)


class PremasterCheckItem(BaseModel):
    """Individual post-encode audit check result."""

    name: str
    passed: bool
    expected: str
    actual: str
    detail: str = ""


class SeedVR2HandoffManifest(BaseModel):
    """Verified handoff manifest consumed by Stage 1 / Stage 3 (``post_seedvr2_unpad``)."""

    schema_version: str = "2.0"
    premaster_path: str
    plan_path: str
    verified: bool
    width: int
    height: int
    total_frames: int = 0
    seedvr2_target_width: int
    seedvr2_target_height: int
    post_seedvr2_unpad: PostSeedVR2Unpad
    out_sar: str
    out_dar: str
    fps: str
    vfi_policy: VfiPolicy
    pix_fmt: str
    color_primaries: str
    color_trc: str
    color_space: str
    field_order: str
    checks: list[PremasterCheckItem] = Field(default_factory=list)


def _atomic_write_json(dest: Path, payload: dict[str, Any]) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    with tempfile.NamedTemporaryFile(
        dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp", delete=False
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


def build_vspipe_cmd(
    plan_path: Path,
    *,
    vpy_path: Path = PREMASTER_VPY_PATH,
    vspipe_bin: str = "vspipe",
) -> list[str]:
    """Build ``vspipe -c y4m premaster.vpy - --arg plan_path=...`` command."""
    return [
        vspipe_bin,
        "-c",
        "y4m",
        str(vpy_path),
        "-",
        "--arg",
        f"plan_path={plan_path}",
    ]


def build_premaster_ffmpeg_cmd(
    plan: PremasterPlan,
    output_path: Path,
    *,
    encode_cfg: PremasterEncodeConfig | None = None,
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """Build FFmpeg command reading Y4M from stdin (``vspipe``) and encoding 10-bit BT.709 premaster."""
    cfg = encode_cfg or PremasterEncodeConfig()
    sar_rat = plan.geometry.out_sar.replace(":", "/")
    has_audio = cfg.copy_audio and len(plan.layer1.audio_tracks) > 0
    has_ac3 = any(t.get("codec_name") == "ac3" for t in plan.layer1.audio_tracks)

    cmd: list[str] = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "yuv4mpegpipe",
        "-i",
        "pipe:0",
    ]

    if has_audio:
        if has_ac3:
            # ADR-05 mandatory rule: -drc_scale 0 strictly BEFORE -i for AC-3
            cmd.extend(["-drc_scale", "0"])
        cmd.extend(["-i", plan.source_path])

    cmd.extend(["-map", "0:v:0"])
    if has_audio:
        cmd.extend(["-map", "1:a?"])

    cmd.extend(
        [
            "-vf",
            f"setsar={sar_rat}:max=65535,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
            "-r",
            plan.target_fps_str,
        ]
    )

    if cfg.codec == "ffv1_10bit":
        cmd.extend(
            [
                "-c:v",
                "ffv1",
                "-level",
                "3",
                "-coder",
                "1",
                "-context",
                "1",
                "-g",
                "1",
                "-slices",
                "24",
                "-pix_fmt",
                "yuv420p10le",
            ]
        )
    else:
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-profile:v",
                "high10",
                "-pix_fmt",
                "yuv420p10le",
                "-preset",
                cfg.preset,
                "-crf",
                str(cfg.crf),
                "-x264-params",
                "colorprim=bt709:transfer=bt709:colormatrix=bt709:range=tv",
            ]
        )

    cmd.extend(
        [
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-color_range",
            "tv",
        ]
    )

    if has_audio:
        cmd.extend(["-c:a", "pcm_s24le" if has_ac3 else "copy"])

    cmd.append(str(output_path))
    return cmd


def _kill_process_tree(proc: subprocess.Popen[Any] | None) -> None:
    """Terminate a child process and its descendants cleanly with zero Windows orphans."""
    if proc is None or proc.poll() is not None:
        return
    if sys.platform == "win32":
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True, timeout=5, check=False, **hidden_subprocess_kwargs(),
            )
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
    proc.wait(timeout=5)


def verify_premaster(
    premaster_path: Path,
    plan: PremasterPlan,
    *,
    plan_path: Path | None = None,
    ffprobe_exec: Callable[[list[str], float], tuple[int, str, str]] | None = None,
) -> SeedVR2HandoffManifest:
    """Audit encoded 10-bit Premaster with ``ffprobe`` and build ``SeedVR2HandoffManifest``."""
    target = Path(premaster_path)
    if ffprobe_exec is None:
        def _run_probe(cmd: list[str], timeout_s: float) -> tuple[int, str, str]:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                check=False,
                **hidden_subprocess_kwargs(),
            )
            return proc.returncode, proc.stdout, proc.stderr

        ffprobe_exec = _run_probe

    rc, stdout, stderr = ffprobe_exec(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_streams",
            "-of",
            "json",
            str(target),
        ],
        20.0,
    )
    if rc != 0:
        raise RuntimeError(f"verify_premaster fallo ffprobe: {stderr.strip()}")

    data = json.loads(stdout or "{}")
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError(f"verify_premaster: sin pista de video en {target}")
    v = streams[0]

    width = int(v.get("width") or 0)
    height = int(v.get("height") or 0)
    pix_fmt = str(v.get("pix_fmt") or "unknown").lower()
    cp = str(v.get("color_primaries") or "unknown").lower()
    ctrc = str(v.get("color_transfer") or "unknown").lower()
    csp = str(v.get("color_space") or "unknown").lower()
    field_order = str(v.get("field_order") or "unknown").lower()
    color_range = str(v.get("color_range") or "")
    sar = str(v.get("sample_aspect_ratio") or "")
    fps = str(v.get("r_frame_rate") or "")
    frames = int(v.get("nb_read_packets") or 0)

    geom = plan.geometry
    checks: list[PremasterCheckItem] = [
        PremasterCheckItem(
            name="dimensions_match_plan",
            passed=(width == geom.premaster_width and height == geom.premaster_height),
            expected=f"{geom.premaster_width}x{geom.premaster_height}",
            actual=f"{width}x{height}",
        ),
        PremasterCheckItem(
            name="seedvr2_target_mod16",
            passed=(
                geom.seedvr2_target_width > 0
                and geom.seedvr2_target_height > 0
                and geom.seedvr2_target_width % 16 == 0
                and geom.seedvr2_target_height % 16 == 0
            ),
            expected="mod-16",
            actual=f"{geom.seedvr2_target_width}x{geom.seedvr2_target_height}",
        ),
        PremasterCheckItem(
            name="bt709_tagged",
            passed=(cp == ctrc == csp == "bt709" and color_range == "tv"),
            expected="bt709/bt709/bt709/tv",
            actual=f"{cp}/{ctrc}/{csp}/{color_range}",
        ),
        PremasterCheckItem(
            name="progressive_10bit",
            passed=(
                field_order in ("progressive", "unknown", "")
                and ("10le" in pix_fmt or "p010" in pix_fmt or "10be" in pix_fmt)
            ),
            expected="progressive + 10-bit",
            actual=f"{field_order} + {pix_fmt}",
        ),
    ]

    for name, measured, expected in (
        ("sar", sar, geom.out_sar),
        ("fps", fps, plan.target_fps_str),
    ):
        try:
            matches = Fraction(measured.replace(":", "/")) == Fraction(expected.replace(":", "/"))
        except (ValueError, ZeroDivisionError):
            matches = False
        checks.append(PremasterCheckItem(name=name, passed=matches, expected=expected, actual=measured))
    checks.append(PremasterCheckItem(name="video_packets", passed=frames > 0, expected=">0", actual=str(frames)))

    verified = all(c.passed for c in checks)
    return SeedVR2HandoffManifest(
        premaster_path=str(target),
        plan_path=str(plan_path or target.with_name(f"{target.stem}_premaster_plan.json")),
        verified=verified,
        width=width,
        height=height,
        total_frames=frames,
        seedvr2_target_width=geom.seedvr2_target_width,
        seedvr2_target_height=geom.seedvr2_target_height,
        post_seedvr2_unpad=geom.post_seedvr2_unpad,
        out_sar=geom.out_sar,
        out_dar=geom.out_dar,
        fps=plan.target_fps_str,
        vfi_policy=plan.vfi_policy,
        pix_fmt=pix_fmt,
        color_primaries=cp,
        color_trc=ctrc,
        color_space=csp,
        field_order=field_order,
        checks=checks,
    )


def _run_premaster_pipe(
    vspipe_cmd: list[str], ffmpeg_cmd: list[str], cancel_event: threading.Event | None
) -> None:
    if shutil.which(vspipe_cmd[0]) is None:
        raise RuntimeError(
            "vspipe no esta instalado en PATH. Instale VapourSynth y vs-jetpack al ejecutar el premaster."
        )
    if shutil.which(ffmpeg_cmd[0]) is None:
        raise RuntimeError("ffmpeg no esta instalado en PATH.")
    interrupted = threading.Event()
    previous: dict[int, Any] = {}

    def _on_signal(_signum: int, _frame: Any) -> None:
        interrupted.set()

    try:
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous[sig] = signal.signal(sig, _on_signal)
        with tempfile.TemporaryFile() as vs_log, tempfile.TemporaryFile() as ff_log, contextlib.ExitStack() as stack:
            vspipe = subprocess.Popen(
                vspipe_cmd, stdout=subprocess.PIPE, stderr=vs_log, **hidden_subprocess_kwargs()
            )
            assert vspipe.stdout is not None
            stack.callback(_kill_process_tree, vspipe)
            try:
                ffmpeg = subprocess.Popen(
                    ffmpeg_cmd,
                    stdin=vspipe.stdout,
                    stdout=subprocess.DEVNULL,
                    stderr=ff_log,
                    **hidden_subprocess_kwargs(),
                )
                stack.callback(_kill_process_tree, ffmpeg)
            finally:
                vspipe.stdout.close()
            while True:
                if interrupted.is_set() or (cancel_event is not None and cancel_event.is_set()):
                    raise RuntimeError("Premastering cancelado limpiamente por senal/operador.")
                ff_rc, vs_rc = ffmpeg.poll(), vspipe.poll()
                if ff_rc not in (None, 0) or vs_rc not in (None, 0):
                    vs_log.seek(0)
                    ff_log.seek(0)
                    vs_err = vs_log.read(1000).decode("utf-8", "replace")
                    ff_err = ff_log.read(1000).decode("utf-8", "replace")
                    raise RuntimeError(
                        f"Error en tuberia premaster (vspipe rc={vs_rc}, ffmpeg rc={ff_rc}): {vs_err} {ff_err}"
                    )
                if ff_rc == vs_rc == 0:
                    return
                interrupted.wait(0.1)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def run_premaster_pipeline(
    source_path: Path | str,
    output_dir: Path | str,
    *,
    encode_cfg: PremasterEncodeConfig | None = None,
    plan_override: PremasterPlan | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[str, int, str], None] | None = None,
    pipe_executor: Callable[[list[str], list[str], Path], None] | None = None,
    ffprobe_exec: Callable[[list[str], float], tuple[int, str, str]] | None = None,
) -> tuple[PremasterPlan, SeedVR2HandoffManifest]:
    """Execute full ADR-04 pipeline: probe -> ``premaster_plan.json`` -> ``vspipe | ffmpeg`` -> verify."""
    cfg = encode_cfg or PremasterEncodeConfig()
    src = Path(source_path)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    def _emit(stage: str, pct: int, msg: str) -> None:
        if callable(progress_cb):
            progress_cb(stage, pct, msg)

    _emit("probing", 10, f"Diagnosticando cadencia forense ADR-04 de {src.name}...")
    plan = plan_override or probe_cadence(
        src,
        hero_2x_mode=cfg.hero_2x_mode,
        mode_override=cfg.mode_override,
        vsr_scale=cfg.vsr_scale,
        pad_mod=cfg.pad_mod,
        enable_composite_restore=cfg.enable_composite_restore,
        enable_bbmod=cfg.enable_bbmod,
    )
    if plan.ai_readiness == "RED":
        raise ValueError(f"Premaster bloqueado (RED): {plan.ai_notes}")

    safe_stem = "".join(c if (c.isalnum() or c in "-_") else "_" for c in src.stem)
    plan_path = out_root / f"{safe_stem}_premaster_plan.json"
    handoff_path = out_root / f"{safe_stem}_seedvr2_handoff.json"
    ext = ".mkv"
    dest_video = out_root / f"{safe_stem}_premaster_10bit{ext}"


    write_premaster_plan_json(plan_path, plan)
    _emit("plan_ready", 25, f"Plan ADR-04 generado ({plan.cadence_label}, {plan.cleanup_profile}).")

    with tempfile.TemporaryDirectory(prefix=".premaster_", dir=out_root) as scratch:
        tmp_video = Path(scratch) / dest_video.name
        vspipe_cmd = build_vspipe_cmd(plan_path)
        ffmpeg_cmd = build_premaster_ffmpeg_cmd(plan, tmp_video, encode_cfg=cfg)
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Premastering cancelado.")
        _emit("encoding", 40, f"Iniciando vspipe | ffmpeg ({cfg.codec} CRF {cfg.crf})...")
        if pipe_executor is not None:
            pipe_executor(vspipe_cmd, ffmpeg_cmd, tmp_video)
        else:
            _run_premaster_pipe(vspipe_cmd, ffmpeg_cmd, cancel_event)

        if not tmp_video.is_file() or tmp_video.stat().st_size == 0:
            raise RuntimeError(f"Archivo premaster temporal vacio o ausente: {tmp_video}")
        _emit("verifying", 85, "Verificando premaster 10-bit BT.709 con ffprobe...")
        handoff = verify_premaster(tmp_video, plan, plan_path=plan_path, ffprobe_exec=ffprobe_exec)
        if not handoff.verified:
            failed = [f"{c.name}({c.actual}!={c.expected})" for c in handoff.checks if not c.passed]
            raise RuntimeError(f"Verificacion post-premaster fallida: {', '.join(failed)}")
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Premastering cancelado.")
        os.replace(tmp_video, dest_video)
        handoff.premaster_path = str(dest_video)
        _atomic_write_json(handoff_path, handoff.model_dump())

    _emit("done", 100, f"Premaster 10-bit listo: {dest_video.name}")
    return plan, handoff


__all__ = [
    "PREMASTER_VPY_PATH",
    "PremasterCheckItem",
    "PremasterCodec",
    "PremasterEncodeConfig",
    "SeedVR2HandoffManifest",
    "build_premaster_ffmpeg_cmd",
    "build_vspipe_cmd",
    "run_premaster_pipeline",
    "verify_premaster",
]
