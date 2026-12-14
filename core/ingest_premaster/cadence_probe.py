"""ADR-04 Forensic 3-Layer DVD NTSC Cadence Probe, Geometry & Premaster Planner.

Implements:
- Layer 1 (``ffprobe``): ``repeat_pict`` (RFF >= 98% -> ``soft_telecine_23976``),
  ``field_order``, ``SAR/DAR``, ``bit_rate``, colorimetry (BT.601 / BT.709), audio tracks.
- Layer 2 (``ffmpeg idet`` + ``vfrdet`` multi-window at 20%, 50%, 80%): true field polarity
  (``TFF`` / ``BFF`` / ``PROGRESSIVE``) and VFR suspicion (``vfr_suspect``).
- Layer 3 (Optional VapourSynth with safe Windows fallback): ``VFM _Combed`` + ``VDecimate``
  dryrun + Bob MD/FD (PAL->NTSC ``field_blended``) + multi-shot black overscan detection.
- Arbitrated Temporal Policy:
  * ``soft_telecine_23976`` / ``hard_telecine_23976`` -> ``24000/1001`` (``-20%`` Modal cost).
  * ``field_blended`` -> ``QTempGaussMC(tr=1)`` + ``sRestore/deblendS`` (``25p`` or ``23.976p``).
  * ``interlaced_2997`` -> default ``29.97p`` (``fps_divisor=2`` -> SeedVR2 -> RIFE ``59.94p``)
    or opt-in ``Hero 2x`` (``59.94p`` native, omitting RIFE).
- Static-TRT-Compatible Geometry (``compute_geometry``): clean overscan crop +
  sacrificable ``mirror_pad_mod32`` -> fixed mod-32/mod-64 premaster canvas, mod-16
  ``seedvr2_target_width/height``, exact rational ``out_sar``, and exact scaled
  ``post_seedvr2_unpad``.
- Automatic ``cleanup_profile`` selection: ``minimal`` (> 6.8 Mbps), ``balanced`` (4.2-6.8 Mbps),
  ``full_dpir`` (< 4.2 Mbps).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.process_utils import hidden_subprocess_kwargs

CadenceType = Literal[
    "soft_telecine_23976",
    "hard_telecine_23976",
    "field_blended",
    "interlaced_2997",
    "progressive_2997",
    "progressive_23976",
    "vfr_suspect",
    "unknown",
]
CleanupProfile = Literal["minimal", "balanced", "full_dpir"]
PremasterMode = Literal["standard_2997p", "ivtc_23976p", "hero_5994p"]
AiReadinessLight = Literal["GREEN", "AMBER", "RED"]
TrafficLightEs = Literal["VERDE", "AMARILLO", "ROJO"]
DeinterlaceMethod = Literal[
    "none",
    "bestsource_rff_off",
    "vivtc_nnedi3",
    "qtgmc_standard_2997p",
    "qtgmc_hero_5994p",
    "qtgmc_srestore_25p",
    "qtgmc_srestore_23976p",
]
VfiPolicy = Literal[
    "rife_5994",
    "omit_rife_native_5994",
    "keep_23976_cfr",
    "keep_25_cfr",
]

READINESS_TO_TRAFFIC_ES: dict[AiReadinessLight, TrafficLightEs] = {
    "GREEN": "VERDE",
    "AMBER": "AMARILLO",
    "RED": "ROJO",
}

TRAFFIC_ES_TO_READINESS: dict[TrafficLightEs, AiReadinessLight] = {
    "VERDE": "GREEN",
    "AMARILLO": "AMBER",
    "ROJO": "RED",
}

IDET_SAMPLE_WINDOWS: tuple[float, float, float] = (0.20, 0.50, 0.80)

# Thresholds per ADR-04
RFF_SOFT_TELECINE_THRESHOLD: float = 0.98
CLEANUP_MINIMAL_MBPS: float = 6.8
CLEANUP_BALANCED_MBPS: float = 4.2


class OverscanCrop(BaseModel):
    """Even pixel overscan crop margins removed prior to ``mirror_pad``."""

    left: int = Field(default=0, ge=0)
    right: int = Field(default=0, ge=0)
    top: int = Field(default=0, ge=0)
    bottom: int = Field(default=0, ge=0)


class MirrorPad(BaseModel):
    """Sacrificable reflection padding applied to reach a fixed mod-32/mod-64 canvas."""

    left: int = Field(default=0, ge=0)
    right: int = Field(default=0, ge=0)
    top: int = Field(default=0, ge=0)
    bottom: int = Field(default=0, ge=0)


class PostSeedVR2Unpad(BaseModel):
    """Exact post-VSR unpad margins in SeedVR2 target pixel space (applied in Stage 3)."""

    left: int = Field(default=0, ge=0)
    right: int = Field(default=0, ge=0)
    top: int = Field(default=0, ge=0)
    bottom: int = Field(default=0, ge=0)

    def has_unpad(self) -> bool:
        return any(v > 0 for v in (self.left, self.right, self.top, self.bottom))


class PremasterGeometry(BaseModel):
    """Complete deterministic geometry contract bridging Premaster -> SeedVR2 -> Stage 3 unpad."""

    source_width: int
    source_height: int
    source_sar: str
    source_dar: str
    overscan_crop: OverscanCrop
    cropped_width: int
    cropped_height: int
    mirror_pad: MirrorPad
    pad_mod: int = 32
    premaster_width: int
    premaster_height: int
    vsr_scale: float = 2.5
    seedvr2_target_width: int
    seedvr2_target_height: int
    post_seedvr2_unpad: PostSeedVR2Unpad
    final_width: int
    final_height: int
    out_sar: str
    out_dar: str


class Layer1FfprobeSummary(BaseModel):
    """Layer 1 forensic ffprobe inspection summary."""

    width: int = 0
    height: int = 0
    fps_num: int = 30000
    fps_den: int = 1001
    fps_str: str = "30000/1001"
    field_order: str = "unknown"
    sar: str = "1:1"
    dar: str = "N/A"
    bit_rate_mbps: float = 0.0
    color_primaries: str = "unknown"
    color_trc: str = "unknown"
    color_space: str = "unknown"
    pix_fmt: str = "unknown"
    codec_name: str = "unknown"
    duration_s: float = 0.0
    total_frames: int = 0
    rff_sampled_frames: int = 0
    rff_repeat_frames: int = 0
    rff_ratio: float = 0.0
    is_dvd_anamorphic_720x480: bool = False
    audio_tracks: list[dict[str, Any]] = Field(default_factory=list)


class Layer2IdetSummary(BaseModel):
    """Layer 2 multi-window ``ffmpeg idet`` + ``vfrdet`` inspection summary."""

    windows_sampled: list[float] = Field(default_factory=lambda: list(IDET_SAMPLE_WINDOWS))
    tff_frames: int = 0
    bff_frames: int = 0
    progressive_frames: int = 0
    undetermined_frames: int = 0
    dominant_polarity: Literal["TFF", "BFF", "PROGRESSIVE", "UNKNOWN"] = "UNKNOWN"
    vfr_suspect: bool = False
    vfr_ratio: float = 0.0
    executed: bool = False
    note: str = ""


class Layer3VapourSynthSummary(BaseModel):
    """Layer 3 optional VapourSynth analysis (graceful fallback when unavailable on Windows)."""

    available: bool = False
    executed: bool = False
    reason: str = ""
    vfm_combed_ratio: float = 0.0
    vdecimate_dup_ratio: float = 0.0
    bob_blend_ratio: float = 0.0
    detected_overscan: OverscanCrop = Field(default_factory=OverscanCrop)


class PremasterPlan(BaseModel):
    """Serializable ``premaster_plan.json`` contract produced by ``cadence_probe.py``."""

    schema_version: str = "2.0"
    source_path: str
    cadence_type: CadenceType
    cadence_label: str
    ai_readiness: AiReadinessLight
    ai_traffic_light: TrafficLightEs
    ai_notes: str
    premaster_mode: PremasterMode = "standard_2997p"
    hero_2x_mode: bool = False
    target_fps_num: int = 30000
    target_fps_den: int = 1001
    target_fps_str: str = "30000/1001"
    modal_cost_delta_pct: float = 0.0
    vfi_policy: VfiPolicy = "rife_5994"
    deinterlace_method: DeinterlaceMethod = "none"
    field_order: Literal["TFF", "BFF", "PROGRESSIVE"] = "PROGRESSIVE"
    cleanup_profile: CleanupProfile = "balanced"
    enable_composite_restore: bool = False
    enable_bbmod: bool = False
    source_matrix: str = "170m"
    target_matrix: str = "709"
    geometry: PremasterGeometry
    layer1: Layer1FfprobeSummary
    layer2: Layer2IdetSummary
    layer3: Layer3VapourSynthSummary
    recommended_recipe: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pure Helpers: Virtual Drive Detection, Cleanup Profile & Exact Geometry
# ---------------------------------------------------------------------------


_VIRTUAL_GDRIVE_SEGMENTS: tuple[str, ...] = (
    "my drive",
    "mi unidad",
    "shared drives",
    "unidades compartidas",
    ".shortcut-targets-by-id",
)


def is_virtual_streaming_drive_path(path: Path | str) -> bool:
    """Return True when ``path`` points directly to a streamed virtual Google Drive (e.g. ``G:\\``)."""
    raw = str(path or "").strip()
    if not raw:
        return False
    norm = raw.replace("/", "\\").lower()
    # Direct Windows Google Drive Desktop virtual mount letter G:\
    if re.match(r"^g:\\", norm):
        return True
    parts = [p for p in norm.split("\\") if p]
    return any(seg in parts for seg in _VIRTUAL_GDRIVE_SEGMENTS)


def select_cleanup_profile(bit_rate_mbps: float) -> CleanupProfile:
    """Select ADR-04 16-bit cleanup profile from source video bitrate (Mbps).

    - ``> 6.8 Mbps`` -> ``"minimal"`` (high-bitrate concert DVD: preserve organic grain)
    - ``4.2 .. 6.8 Mbps`` -> ``"balanced"`` (standard concert DVD: gentle deblock_qed + masked deband)
    - ``< 4.2 Mbps`` -> ``"full_dpir"`` (starved/compressed DVD: vsmlrt.DPIR str<=8)
    """
    if bit_rate_mbps > CLEANUP_MINIMAL_MBPS:
        return "minimal"
    if bit_rate_mbps >= CLEANUP_BALANCED_MBPS:
        return "balanced"
    return "full_dpir"


def parse_aspect_fraction(raw: str | None, fallback: Fraction = Fraction(1, 1)) -> Fraction:
    """Parse ``num:den`` or ``num/den`` into an exact positive ``Fraction``."""
    text = str(raw or "").strip()
    if not text or text in ("N/A", "0:1", "0/1", "0:0", "0/0"):
        return fallback
    sep = ":" if ":" in text else ("/" if "/" in text else "")
    try:
        if sep:
            a_s, b_s = text.split(sep, 1)
            a, b = int(a_s), int(b_s)
            if a > 0 and b > 0:
                return Fraction(a, b)
        else:
            val = float(text)
            if val > 0:
                return Fraction(val).limit_denominator(1001)
    except Exception:
        pass
    return fallback


def _even_nonneg(val: int) -> int:
    iv = max(0, int(val))
    return iv - (iv % 2)


def _even_round(val: float) -> int:
    rounded = max(0, int(round(val)))
    return rounded if rounded % 2 == 0 else rounded + 1


def _ceil_multiple(val: int, mod: int) -> int:
    if mod <= 1:
        return val
    rem = val % mod
    return val if rem == 0 else val + (mod - rem)


def compute_geometry(
    source_width: int,
    source_height: int,
    *,
    source_sar: str = "1:1",
    overscan_crop: OverscanCrop | None = None,
    vsr_scale: float = 2.5,
    pad_mod: int = 32,
) -> PremasterGeometry:
    """Compute ADR-04 static-TRT-compatible geometry with ``mirror_pad_mod32`` & ``post_seedvr2_unpad``.

    Guarantees:
    - ``premaster_width`` and ``premaster_height`` are strictly divisible by ``pad_mod`` (default 32).
    - ``seedvr2_target_width`` and ``seedvr2_target_height`` are strictly divisible by 16.
    - ``mirror_pad`` and ``post_seedvr2_unpad`` are exact even margins preserving 4:2:0 alignment.
    - ``out_sar`` is an exact rational ``num:den`` matching ``source_sar`` under uniform VSR scaling.
    """
    src_w = max(0, int(source_width))
    src_h = max(0, int(source_height))
    sar_frac = parse_aspect_fraction(source_sar, fallback=Fraction(1, 1))
    sar_str = f"{sar_frac.numerator}:{sar_frac.denominator}"

    if src_w == 0 or src_h == 0:
        return PremasterGeometry(
            source_width=0,
            source_height=0,
            source_sar=sar_str,
            source_dar="N/A",
            overscan_crop=OverscanCrop(),
            cropped_width=0,
            cropped_height=0,
            mirror_pad=MirrorPad(),
            pad_mod=pad_mod,
            premaster_width=0,
            premaster_height=0,
            vsr_scale=vsr_scale,
            seedvr2_target_width=0,
            seedvr2_target_height=0,
            post_seedvr2_unpad=PostSeedVR2Unpad(),
            final_width=0,
            final_height=0,
            out_sar=sar_str,
            out_dar="N/A",
        )

    raw_crop = overscan_crop or OverscanCrop()
    crop_l = _even_nonneg(raw_crop.left)
    crop_r = _even_nonneg(raw_crop.right)
    crop_t = _even_nonneg(raw_crop.top)
    crop_b = _even_nonneg(raw_crop.bottom)

    # Guard against degenerate over-cropping
    if crop_l + crop_r >= src_w - 32:
        crop_l = crop_r = 0
    if crop_t + crop_b >= src_h - 32:
        crop_t = crop_b = 0

    cropped_w = src_w - crop_l - crop_r
    cropped_h = src_h - crop_t - crop_b

    eff_mod = max(2, int(pad_mod))
    if eff_mod % 2 != 0:
        eff_mod += 1

    scale_frac = Fraction(str(vsr_scale)).limit_denominator(100)

    def _align_dim(dim: int) -> tuple[int, int]:
        cand = _ceil_multiple(dim, eff_mod)
        while True:
            scaled = cand * scale_frac
            if scaled.denominator == 1 and int(scaled) % 16 == 0:
                return cand, int(scaled)
            cand += eff_mod

    pre_w, target_w = _align_dim(cropped_w)
    pre_h, target_h = _align_dim(cropped_h)

    pad_w = pre_w - cropped_w
    pad_h = pre_h - cropped_h
    pad_l = (pad_w // 4) * 2
    pad_r = pad_w - pad_l
    pad_t = (pad_h // 4) * 2
    pad_b = pad_h - pad_t

    total_unpad_w = _even_round(pad_w * float(scale_frac))
    total_unpad_h = _even_round(pad_h * float(scale_frac))

    if pad_l == pad_r:
        unpad_l = (total_unpad_w // 4) * 2
        unpad_r = total_unpad_w - unpad_l
    else:
        unpad_l = min(total_unpad_w, _even_round(pad_l * float(scale_frac)))
        unpad_r = total_unpad_w - unpad_l

    if pad_t == pad_b:
        unpad_t = (total_unpad_h // 4) * 2
        unpad_b = total_unpad_h - unpad_t
    else:
        unpad_t = min(total_unpad_h, _even_round(pad_t * float(scale_frac)))
        unpad_b = total_unpad_h - unpad_t

    final_w = max(2, target_w - unpad_l - unpad_r)
    final_h = max(2, target_h - unpad_t - unpad_b)

    # Exact rational out_sar: uniform VSR scale preserves source SAR identically
    scale_x = Fraction(target_w, pre_w)
    scale_y = Fraction(target_h, pre_h)
    out_sar_frac = sar_frac * (scale_y / scale_x)
    out_sar_str = f"{out_sar_frac.numerator}:{out_sar_frac.denominator}"

    src_dar_frac = Fraction(src_w, src_h) * sar_frac
    out_dar_frac = Fraction(final_w, final_h) * out_sar_frac

    return PremasterGeometry(
        source_width=src_w,
        source_height=src_h,
        source_sar=sar_str,
        source_dar=f"{src_dar_frac.numerator}:{src_dar_frac.denominator}",
        overscan_crop=OverscanCrop(left=crop_l, right=crop_r, top=crop_t, bottom=crop_b),
        cropped_width=cropped_w,
        cropped_height=cropped_h,
        mirror_pad=MirrorPad(left=pad_l, right=pad_r, top=pad_t, bottom=pad_b),
        pad_mod=eff_mod,
        premaster_width=pre_w,
        premaster_height=pre_h,
        vsr_scale=float(scale_frac),
        seedvr2_target_width=target_w,
        seedvr2_target_height=target_h,
        post_seedvr2_unpad=PostSeedVR2Unpad(
            left=unpad_l, right=unpad_r, top=unpad_t, bottom=unpad_b
        ),
        final_width=final_w,
        final_height=final_h,
        out_sar=out_sar_str,
        out_dar=f"{out_dar_frac.numerator}:{out_dar_frac.denominator}",
    )


# ---------------------------------------------------------------------------
# Tool Availability & Output Parsers (Layer 1, Layer 2, Layer 3)
# ---------------------------------------------------------------------------


def detect_ingest_tools() -> dict[str, Any]:
    """Check availability of ``ffmpeg``, ``ffprobe``, ``vspipe``, ``mpv``, and Python ``vapoursynth``."""
    vs_available = False
    vs_version = ""
    try:
        import vapoursynth as vs  # type: ignore[import-not-found]

        vs_available = True
        vs_version = str(getattr(vs, "__version__", "installed"))
    except Exception:
        vs_available = False

    vspipe_path = shutil.which("vspipe")
    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    mpv_path = shutil.which("mpv")

    return {
        "ffmpeg": {"available": ffmpeg_path is not None, "path": ffmpeg_path},
        "ffprobe": {"available": ffprobe_path is not None, "path": ffprobe_path},
        "vspipe": {"available": vspipe_path is not None, "path": vspipe_path},
        "vapoursynth": {"available": vs_available, "version": vs_version or None},
        "mpv": {"available": mpv_path is not None, "path": mpv_path},
    }


def parse_idet_and_vfrdet_stderr(stderr_text: str) -> dict[str, Any]:
    """Parse ``ffmpeg`` ``idet`` + ``vfrdet`` diagnostic lines from stderr."""
    tff = 0
    bff = 0
    prog = 0
    und = 0
    vfr_ratio = 0.0
    vfr_hits = 0

    multi_re = re.compile(
        r"Multi frame detection:\s*TFF:\s*(\d+)\s+BFF:\s*(\d+)\s+Progressive:\s*(\d+)\s+Undetermined:\s*(\d+)",
        re.IGNORECASE,
    )
    single_re = re.compile(
        r"Single frame detection:\s*TFF:\s*(\d+)\s+BFF:\s*(\d+)\s+Progressive:\s*(\d+)\s+Undetermined:\s*(\d+)",
        re.IGNORECASE,
    )
    vfr_re = re.compile(
        r"VFR:\s*([0-9.]+)(?:\s*\(\d+/\d+\))?(?:\s*min:\s*(\d+)\s*max:\s*(\d+))?",
        re.IGNORECASE,
    )

    matches = multi_re.findall(stderr_text) or single_re.findall(stderr_text)
    for m_tff, m_bff, m_prog, m_und in matches:
        tff += int(m_tff)
        bff += int(m_bff)
        prog += int(m_prog)
        und += int(m_und)

    for ratio_s, min_s, max_s in vfr_re.findall(stderr_text):
        try:
            ratio_val = float(ratio_s)
            # Matroska 1ms timebase rounds 30000/1001 into 33/34ms (delta <= 1 tick = pure CFR)
            if min_s and max_s and (int(max_s) - int(min_s)) <= 1:
                continue
            vfr_ratio = max(vfr_ratio, ratio_val)
            vfr_hits += 1
        except ValueError:
            pass

    interlaced = tff + bff
    classified = interlaced + prog
    polarity: Literal["TFF", "BFF", "PROGRESSIVE", "UNKNOWN"] = "UNKNOWN"
    if classified > 0:
        if interlaced >= max(10, int(0.15 * classified)):
            polarity = "TFF" if tff >= bff else "BFF"
        else:
            polarity = "PROGRESSIVE"

    return {
        "tff_frames": tff,
        "bff_frames": bff,
        "progressive_frames": prog,
        "undetermined_frames": und,
        "dominant_polarity": polarity,
        "vfr_ratio": round(vfr_ratio, 4),
        "vfr_suspect": bool(vfr_hits > 0 and vfr_ratio >= 0.05),
    }


CmdExecFn = Callable[[list[str], float], tuple[int, str, str]]


def _default_exec(cmd: list[str], timeout_s: float) -> tuple[int, str, str]:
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


def run_layer1_ffprobe(
    video_path: Path,
    *,
    exec_fn: CmdExecFn | None = None,
    sample_rff: bool = True,
) -> Layer1FfprobeSummary:
    """Layer 1: Inspect stream metadata + optional ``repeat_pict`` RFF sampling via ``ffprobe``."""
    runner = exec_fn or _default_exec
    rc, stdout, _ = runner(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(video_path),
        ],
        30.0,
    )
    if rc != 0:
        return Layer1FfprobeSummary()

    data = json.loads(stdout or "{}")
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not v_stream:
        return Layer1FfprobeSummary()

    width = int(v_stream.get("width") or 0)
    height = int(v_stream.get("height") or 0)
    fps = parse_aspect_fraction(
        v_stream.get("r_frame_rate") or v_stream.get("avg_frame_rate"),
        fallback=Fraction(30000, 1001),
    )
    sar_frac = parse_aspect_fraction(v_stream.get("sample_aspect_ratio"), fallback=Fraction(1, 1))
    sar_str = f"{sar_frac.numerator}:{sar_frac.denominator}"
    raw_dar = str(v_stream.get("display_aspect_ratio") or "").strip()
    if raw_dar and raw_dar not in ("N/A", "0:1", "0/1"):
        dar_str = raw_dar
    elif width > 0 and height > 0:
        dar_f = Fraction(width, height) * sar_frac
        dar_str = f"{dar_f.numerator}:{dar_f.denominator}"
    else:
        dar_str = "N/A"

    duration_s = float(v_stream.get("duration") or fmt.get("duration") or 0.0)
    nb_raw = v_stream.get("nb_frames")
    if nb_raw and str(nb_raw).isdigit():
        total_frames = int(nb_raw)
    elif duration_s > 0:
        total_frames = max(1, int(round(duration_s * float(fps))))
    else:
        total_frames = 0

    br_raw = v_stream.get("bit_rate") or fmt.get("bit_rate") or 0
    try:
        bit_rate_mbps = round(float(br_raw) / 1_000_000.0, 3)
    except Exception:
        bit_rate_mbps = 0.0

    audio_tracks = [
        {
            "index": int(s.get("index", idx)),
            "codec_name": str(s.get("codec_name") or "unknown"),
            "channels": int(s.get("channels") or 0),
            "sample_rate": int(s.get("sample_rate") or 0),
            "language": str((s.get("tags") or {}).get("language") or "und"),
        }
        for idx, s in enumerate(streams)
        if s.get("codec_type") == "audio"
    ]

    rff_sampled = 0
    rff_repeats = 0
    rff_ratio = 0.0
    codec_name = str(v_stream.get("codec_name") or "unknown").lower()
    if sample_rff and codec_name in ("mpeg2video", "mpeg1video", "h264", "vob"):
        r_rc, r_out, _ = runner(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-read_intervals",
                "%+#120",
                "-show_entries",
                "frame=repeat_pict",
                "-of",
                "csv=p=0",
                str(video_path),
            ],
            15.0,
        )
        if r_rc == 0 and r_out.strip():
            vals = [int(line.strip()) for line in r_out.splitlines() if line.strip().isdigit()]
            rff_sampled = len(vals)
            # Standard 3:2 soft telecine sets repeat_pict=1 on every 2nd coded frame (pattern 0,1,0,1 -> 50% frames have repeat_pict=1)
            # Or full cadence ratio: 2 * repeat_frames / sampled_frames >= 0.98
            rff_repeats = sum(1 for v in vals if v >= 1)
            if rff_sampled >= 20:
                rff_ratio = min(1.0, (2.0 * rff_repeats) / float(rff_sampled))

    is_dvd_anamorphic = (
        width in (704, 720)
        and height in (480, 486)
        and sar_frac != Fraction(1, 1)
    )

    return Layer1FfprobeSummary(
        width=width,
        height=height,
        fps_num=fps.numerator,
        fps_den=fps.denominator,
        fps_str=f"{fps.numerator}/{fps.denominator}",
        field_order=str(v_stream.get("field_order") or "unknown").lower(),
        sar=sar_str,
        dar=dar_str,
        bit_rate_mbps=bit_rate_mbps,
        color_primaries=str(v_stream.get("color_primaries") or "unknown").lower(),
        color_trc=str(v_stream.get("color_transfer") or "unknown").lower(),
        color_space=str(v_stream.get("color_space") or "unknown").lower(),
        pix_fmt=str(v_stream.get("pix_fmt") or "unknown").lower(),
        codec_name=codec_name,
        duration_s=round(duration_s, 3),
        total_frames=total_frames,
        rff_sampled_frames=rff_sampled,
        rff_repeat_frames=rff_repeats,
        rff_ratio=round(rff_ratio, 4),
        is_dvd_anamorphic_720x480=is_dvd_anamorphic,
        audio_tracks=audio_tracks,
    )


def run_layer2_idet(
    video_path: Path,
    *,
    duration_s: float,
    exec_fn: CmdExecFn | None = None,
    windows: tuple[float, ...] = IDET_SAMPLE_WINDOWS,
    frames_per_window: int = 90,
) -> Layer2IdetSummary:
    """Layer 2: Multi-window ``ffmpeg idet`` + ``vfrdet`` at 20%, 50%, and 80% of duration."""
    runner = exec_fn or _default_exec
    combined_stderr: list[str] = []
    used_windows: list[float] = []

    positions = [max(0.0, duration_s * w) for w in windows] if duration_s > 6.0 else [0.0]
    for w_frac, seek_s in zip(windows[: len(positions)], positions, strict=False):
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-ss",
            f"{seek_s:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            str(frames_per_window),
            "-vf",
            "idet,vfrdet",
            "-an",
            "-f",
            "null",
            "-",
        ]
        rc, _, stderr = runner(cmd, 20.0)
        if rc == 0 or "idet" in stderr.lower():
            combined_stderr.append(stderr)
            used_windows.append(w_frac)

    if not combined_stderr:
        return Layer2IdetSummary(
            windows_sampled=[],
            executed=False,
            note="ffmpeg idet/vfrdet no pudo muestrear ventanas del origen.",
        )

    parsed = parse_idet_and_vfrdet_stderr("\n".join(combined_stderr))
    return Layer2IdetSummary(
        windows_sampled=used_windows,
        tff_frames=parsed["tff_frames"],
        bff_frames=parsed["bff_frames"],
        progressive_frames=parsed["progressive_frames"],
        undetermined_frames=parsed["undetermined_frames"],
        dominant_polarity=parsed["dominant_polarity"],
        vfr_suspect=parsed["vfr_suspect"],
        vfr_ratio=parsed["vfr_ratio"],
        executed=True,
        note=f"Ventanas muestreadas: {len(used_windows)} (idet + vfrdet).",
    )


def run_layer3_vapoursynth_optional(video_path: Path) -> Layer3VapourSynthSummary:
    """Layer 3: Optional VapourSynth VFM/VDecimate/Bob/Overscan analysis with clean fallback."""
    try:
        import vapoursynth as vs  # type: ignore[import-not-found]
    except Exception:
        return Layer3VapourSynthSummary(
            available=False,
            executed=False,
            reason="VapourSynth no instalado en este host; diagnostico completado con Capas 1 y 2.",
        )

    try:
        core = vs.core
        if not hasattr(core, "bs"):
            return Layer3VapourSynthSummary(
                available=True,
                executed=False,
                reason="Plugin BestSource (core.bs) ausente; Capa 3 degradada limpiamente.",
            )
        import numpy as np

        clip = core.bs.VideoSource(source=str(video_path), rff=False)
        # Lightweight multi-shot overscan probe (20%, 50%, 80%) via luma row/col mean < 18
        total = max(1, clip.num_frames)
        sample_indices = sorted({min(total - 1, int(total * f)) for f in IDET_SAMPLE_WINDOWS})
        crop_l = crop_r = crop_t = crop_b = 0
        if clip.width >= 320 and clip.height >= 240:
            l_vals: list[int] = []
            r_vals: list[int] = []
            t_vals: list[int] = []
            b_vals: list[int] = []
            for idx in sample_indices:
                frame = clip.get_frame(idx)
                plane = np.asarray(frame[0])
                h, w = plane.shape
                black_threshold = 18 << max(0, frame.format.bits_per_sample - 8)
                # Inspect up to 24px border margins
                max_h_scan = min(24, w // 10)
                max_v_scan = min(24, h // 10)
                l_m = 0
                while l_m < max_h_scan and plane[::4, l_m].mean() < black_threshold:
                    l_m += 2
                r_m = 0
                while r_m < max_h_scan and plane[::4, w - 1 - r_m].mean() < black_threshold:
                    r_m += 2
                t_m = 0
                while t_m < max_v_scan and plane[t_m, ::4].mean() < black_threshold:
                    t_m += 2
                b_m = 0
                while b_m < max_v_scan and plane[h - 1 - b_m, ::4].mean() < black_threshold:
                    b_m += 2
                l_vals.append(l_m)
                r_vals.append(r_m)
                t_vals.append(t_m)
                b_vals.append(b_m)
            crop_l = min(l_vals) if l_vals else 0
            crop_r = min(r_vals) if r_vals else 0
            crop_t = min(t_vals) if t_vals else 0
            crop_b = min(b_vals) if b_vals else 0

        vfm_combed_ratio = vdecimate_dup_ratio = 0.0
        reason = "Overscan VapourSynth medido."
        if hasattr(core, "vivtc") and total >= 25:
            try:
                order = int(clip.get_frame(sample_indices[0]).props.get("_FieldBased", 0))
                if order in (1, 2):
                    matched = core.vivtc.VFM(clip, order=int(order == 2))
                    dryrun = core.vivtc.VDecimate(matched, cycle=5, dryrun=True)
                    window = sorted({
                        n for center in sample_indices
                        for n in range(max(1, center - 10), min(total, center + 10))
                    })
                    block_threshold = ((1 << clip.format.bits_per_sample) - 1) * 32 * 32 * 0.011
                    props = [dryrun.get_frame(n).props for n in window]
                    vfm_combed_ratio = sum(bool(p.get("_Combed", 0)) for p in props) / len(props)
                    vdecimate_dup_ratio = sum(
                        bool(p.get("VDecimateDrop", 0))
                        and int(p.get("VDecimateMaxBlockDiff", block_threshold + 1)) <= block_threshold
                        for p in props
                    ) / len(props)
                    reason = "Overscan y cadencia VFM/VDecimate medidos."
            except Exception:
                reason = "Overscan medido; no se pudo completar VFM/VDecimate."
        return Layer3VapourSynthSummary(
            available=True,
            executed=True,
            reason=reason,
            vfm_combed_ratio=vfm_combed_ratio,
            vdecimate_dup_ratio=vdecimate_dup_ratio,
            detected_overscan=OverscanCrop(
                left=_even_nonneg(crop_l),
                right=_even_nonneg(crop_r),
                top=_even_nonneg(crop_t),
                bottom=_even_nonneg(crop_b),
            ),
        )
    except Exception as exc:
        return Layer3VapourSynthSummary(
            available=True,
            executed=False,
            reason=f"Capa 3 VapourSynth degradada limpiamente: {exc}",
        )


# ---------------------------------------------------------------------------
# Decision Arbitrator: 3 Layers -> PremasterPlan & AI Readiness Semaphore
# ---------------------------------------------------------------------------


def build_premaster_plan_from_layers(
    source_path: str | Path,
    *,
    layer1: Layer1FfprobeSummary,
    layer2: Layer2IdetSummary,
    layer3: Layer3VapourSynthSummary | None = None,
    hero_2x_mode: bool = False,
    mode_override: PremasterMode | None = None,
    overscan_override: OverscanCrop | None = None,
    vsr_scale: float = 2.5,
    pad_mod: int = 32,
    enable_composite_restore: bool = False,
    enable_bbmod: bool = False,
    blended_target_23976: bool = False,
    is_staged_local: bool = False,
) -> PremasterPlan:
    """Arbitrate Layers 1+2+3 into a deterministic ``PremasterPlan`` (ADR-04)."""
    l3 = layer3 or Layer3VapourSynthSummary()
    src_str = str(source_path)

    # Check hard RED blockers first (virtual streaming drive or unreadable/corrupt media)
    virtual_drive = (not is_staged_local) and is_virtual_streaming_drive_path(src_str)
    corrupt_media = layer1.width <= 0 or layer1.height <= 0 or layer1.total_frames <= 0

    overscan = overscan_override or l3.detected_overscan
    geom = compute_geometry(
        layer1.width,
        layer1.height,
        source_sar=layer1.sar,
        overscan_crop=overscan,
        vsr_scale=vsr_scale,
        pad_mod=pad_mod,
    )
    cleanup = select_cleanup_profile(layer1.bit_rate_mbps)
    is_sd_ntsc = layer1.height <= 576 and layer1.width <= 768
    declared_matrix = layer1.color_space.lower()
    src_matrix = "170m" if (
        "170m" in declared_matrix or "601" in declared_matrix
        or (is_sd_ntsc and declared_matrix in {"", "unknown", "unspecified", "n/a"})
    ) else "709"

    # Determine dominant field polarity
    field_order: Literal["TFF", "BFF", "PROGRESSIVE"] = "PROGRESSIVE"
    if layer2.dominant_polarity in ("TFF", "BFF"):
        field_order = layer2.dominant_polarity
    elif layer1.field_order in ("tt", "tb", "tff"):
        field_order = "TFF"
    elif layer1.field_order in ("bb", "bt", "bff"):
        field_order = "BFF"

    # Classify cadence across 3 layers
    fps_val = layer1.fps_num / max(1, layer1.fps_den)
    cadence_type: CadenceType
    if corrupt_media:
        cadence_type = "unknown"
    elif layer2.vfr_suspect:
        cadence_type = "vfr_suspect"
    elif layer1.rff_ratio >= RFF_SOFT_TELECINE_THRESHOLD:
        cadence_type = "soft_telecine_23976"
    elif l3.executed and l3.bob_blend_ratio >= 0.20:
        cadence_type = "field_blended"
    elif l3.executed and l3.vdecimate_dup_ratio >= 0.16 and l3.vfm_combed_ratio < 0.08:
        cadence_type = "hard_telecine_23976"
    elif field_order in ("TFF", "BFF"):
        cadence_type = "interlaced_2997"
    elif abs(fps_val - (24000 / 1001)) < 0.1:
        cadence_type = "progressive_23976"
    else:
        cadence_type = "progressive_2997"

    # Apply temporal policy arbitration (ADR-04)
    effective_hero = bool(hero_2x_mode or mode_override == "hero_5994p")
    target_fps_num, target_fps_den = 30000, 1001
    modal_cost_delta_pct = 0.0
    vfi_policy: VfiPolicy = "rife_5994"
    deinterlace_method: DeinterlaceMethod = "none"
    premaster_mode: PremasterMode = "standard_2997p"
    cadence_label = "29.97p"

    if mode_override == "ivtc_23976p" or cadence_type in ("soft_telecine_23976", "hard_telecine_23976"):
        target_fps_num, target_fps_den = 24000, 1001
        modal_cost_delta_pct = -20.0
        vfi_policy = "keep_23976_cfr"
        premaster_mode = "ivtc_23976p"
        deinterlace_method = (
            "bestsource_rff_off" if cadence_type == "soft_telecine_23976" else "vivtc_nnedi3"
        )
        cadence_label = "Telecine 23.976p (-20%)"
    elif cadence_type == "field_blended":
        if blended_target_23976:
            target_fps_num, target_fps_den = 24000, 1001
            modal_cost_delta_pct = -20.0
            vfi_policy = "keep_23976_cfr"
            deinterlace_method = "qtgmc_srestore_23976p"
            premaster_mode = "ivtc_23976p"
        else:
            target_fps_num, target_fps_den = 25, 1
            modal_cost_delta_pct = -16.6
            vfi_policy = "keep_25_cfr"
            deinterlace_method = "qtgmc_srestore_25p"
            premaster_mode = "standard_2997p"
        cadence_label = "Blended"
    elif cadence_type == "interlaced_2997":
        if effective_hero:
            target_fps_num, target_fps_den = 60000, 1001
            modal_cost_delta_pct = 100.0
            vfi_policy = "omit_rife_native_5994"
            deinterlace_method = "qtgmc_hero_5994p"
            premaster_mode = "hero_5994p"
            cadence_label = "29.97i · Hero 59.94p"
        else:
            target_fps_num, target_fps_den = 30000, 1001
            modal_cost_delta_pct = 0.0
            vfi_policy = "rife_5994"
            deinterlace_method = "qtgmc_standard_2997p"
            premaster_mode = "standard_2997p"
            cadence_label = "29.97i"
    elif cadence_type == "progressive_23976":
        target_fps_num, target_fps_den = 24000, 1001
        modal_cost_delta_pct = -20.0
        vfi_policy = "keep_23976_cfr"
        premaster_mode = "ivtc_23976p"
        cadence_label = "23.976p"
    elif cadence_type == "vfr_suspect":
        cadence_label = "VFR"
    elif cadence_type == "unknown":
        cadence_label = "Corrupto"
    else:
        target_fps_num, target_fps_den = layer1.fps_num, layer1.fps_den
        cadence_label = "29.97p"

    # Compute AI Readiness Semaphore (GREEN / AMBER / RED)
    notes: list[str] = []
    if virtual_drive:
        readiness: AiReadinessLight = "RED"
        notes.append(
            "Bloqueado: ruta en disco virtual en streaming de Google Drive (G:\\) sin copia local en SSD. "
            "Usa la pestana Google Drive (rclone) para staging local."
        )
    elif corrupt_media:
        readiness = "RED"
        notes.append("Bloqueado: archivo corrupto o sin pista de video valida.")
    elif cadence_type == "vfr_suspect":
        readiness = "RED"
        notes.append(
            f"Bloqueado: VFR no resuelto detectado (vfrdet={layer2.vfr_ratio:.2f}); "
            "requiere conformacion CFR antes de SeedVR2."
        )
    else:
        needs_premaster = False
        if cadence_type in ("soft_telecine_23976", "hard_telecine_23976"):
            needs_premaster = True
            notes.append(
                f"Telecine 3:2 ({cadence_type}): IVTC a 23.976p ahorra -20% USD en Modal."
            )
        elif cadence_type == "field_blended":
            needs_premaster = True
            notes.append("Mezcla de campos PAL->NTSC detectada: requiere QTempGaussMC + sRestore.")
        elif cadence_type == "interlaced_2997":
            needs_premaster = True
            notes.append(
                f"Entrelazado real {field_order}: requiere premaster QTempGaussMC "
                f"({'Hero 59.94p' if effective_hero else '29.97p + RIFE'})."
            )
        if layer1.is_dvd_anamorphic_720x480:
            needs_premaster = True
            notes.append(
                f"DVD anamorfico {layer1.width}x{layer1.height} (SAR {layer1.sar}): "
                "preseleccionada receta ADR-04 10-bit BT.709 + mirror_pad."
            )
        has_ac3 = any(t.get("codec_name") == "ac3" for t in layer1.audio_tracks)
        if has_ac3:
            needs_premaster = True
            notes.append("Audio AC-3 detectado: aplicar -drc_scale 0 obligatorio.")

        if needs_premaster:
            readiness = "AMBER"
        else:
            readiness = "GREEN"
            notes.append("Progresivo CFR sano: listo para Stage 1 / SeedVR2 10-bit.")

    traffic_es = READINESS_TO_TRAFFIC_ES[readiness]

    recommended_recipe = {
        "temporal_policy": (
            "23.976p"
            if target_fps_num == 24000
            else ("59.94p_hero_2x" if target_fps_num == 60000 else "29.97p")
        ),
        "enable_rife_vfi": vfi_policy == "rife_5994",
        "deinterlace_method": deinterlace_method,
        "cleanup_profile": cleanup,
        "premaster_mode": premaster_mode,
        "post_seedvr2_unpad": geom.post_seedvr2_unpad.model_dump(),
        "out_sar": geom.out_sar,
    }

    return PremasterPlan(
        source_path=src_str,
        cadence_type=cadence_type,
        cadence_label=cadence_label,
        ai_readiness=readiness,
        ai_traffic_light=traffic_es,
        ai_notes=" ".join(notes),
        premaster_mode=premaster_mode,
        hero_2x_mode=effective_hero,
        target_fps_num=target_fps_num,
        target_fps_den=target_fps_den,
        target_fps_str=f"{target_fps_num}/{target_fps_den}",
        modal_cost_delta_pct=modal_cost_delta_pct,
        vfi_policy=vfi_policy,
        deinterlace_method=deinterlace_method,
        field_order=field_order,
        cleanup_profile=cleanup,
        enable_composite_restore=bool(enable_composite_restore),
        enable_bbmod=bool(enable_bbmod),
        source_matrix=src_matrix,
        target_matrix="709",
        geometry=geom,
        layer1=layer1,
        layer2=layer2,
        layer3=l3,
        recommended_recipe=recommended_recipe,
    )


def probe_cadence(
    video_path: Path | str,
    *,
    exec_fn: CmdExecFn | None = None,
    hero_2x_mode: bool = False,
    mode_override: PremasterMode | None = None,
    run_layer2: bool = True,
    run_layer3: bool = True,
    vsr_scale: float = 2.5,
    pad_mod: int = 32,
    enable_composite_restore: bool = False,
    enable_bbmod: bool = False,
    is_staged_local: bool = False,
) -> PremasterPlan:
    """Run full 3-layer ADR-04 forensic cadence probe and emit ``PremasterPlan``."""
    target = Path(video_path)
    if (not is_staged_local) and is_virtual_streaming_drive_path(target):
        return build_premaster_plan_from_layers(
            target,
            layer1=Layer1FfprobeSummary(),
            layer2=Layer2IdetSummary(executed=False, note="Ruta virtual bloqueada."),
            layer3=Layer3VapourSynthSummary(available=False, executed=False),
            hero_2x_mode=hero_2x_mode,
            mode_override=mode_override,
            vsr_scale=vsr_scale,
            pad_mod=pad_mod,
            is_staged_local=False,
        )

    l1 = run_layer1_ffprobe(target, exec_fn=exec_fn) if target.is_file() else Layer1FfprobeSummary()
    if run_layer2 and target.is_file() and l1.width > 0 and l1.height > 0:
        l2 = run_layer2_idet(target, duration_s=l1.duration_s, exec_fn=exec_fn)
    else:
        l2 = Layer2IdetSummary(executed=False)

    l3 = (
        run_layer3_vapoursynth_optional(target)
        if (run_layer3 and target.is_file() and l1.width > 0)
        else Layer3VapourSynthSummary(available=False, executed=False)
    )

    return build_premaster_plan_from_layers(
        target,
        layer1=l1,
        layer2=l2,
        layer3=l3,
        hero_2x_mode=hero_2x_mode,
        mode_override=mode_override,
        vsr_scale=vsr_scale,
        pad_mod=pad_mod,
        enable_composite_restore=enable_composite_restore,
        enable_bbmod=enable_bbmod,
        is_staged_local=is_staged_local,
    )


def write_premaster_plan_json(dest_path: Path, plan: PremasterPlan) -> Path:
    """Atomically persist ``premaster_plan.json`` (``.tmp -> verify -> os.replace``)."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(plan.model_dump(), indent=2, ensure_ascii=False).encode("utf-8")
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


__all__ = [
    "AiReadinessLight",
    "CLEANUP_BALANCED_MBPS",
    "CLEANUP_MINIMAL_MBPS",
    "CadenceType",
    "CleanupProfile",
    "DeinterlaceMethod",
    "IDET_SAMPLE_WINDOWS",
    "Layer1FfprobeSummary",
    "Layer2IdetSummary",
    "Layer3VapourSynthSummary",
    "MirrorPad",
    "OverscanCrop",
    "PostSeedVR2Unpad",
    "PremasterGeometry",
    "PremasterMode",
    "PremasterPlan",
    "READINESS_TO_TRAFFIC_ES",
    "RFF_SOFT_TELECINE_THRESHOLD",
    "TRAFFIC_ES_TO_READINESS",
    "TrafficLightEs",
    "VfiPolicy",
    "build_premaster_plan_from_layers",
    "compute_geometry",
    "detect_ingest_tools",
    "is_virtual_streaming_drive_path",
    "parse_aspect_fraction",
    "parse_idet_and_vfrdet_stderr",
    "probe_cadence",
    "run_layer1_ffprobe",
    "run_layer2_idet",
    "run_layer3_vapoursynth_optional",
    "select_cleanup_profile",
    "write_premaster_plan_json",
]
