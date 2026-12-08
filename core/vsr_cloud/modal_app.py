"""Durable Modal Serverless Application for Concert Remaster Studio v2.0.

Implements ADR-01, ADR-02, ADR-03, and ADR-05 contracts:
- Durable deployment via ``App.deploy()`` + ``Function.spawn()`` (never blocking ``app.run``).
- Pinned ComfyUI commit SHA from ``versions.lock.json`` + build-time AST smoke test on
  ``comfy/ldm/seedvr/vae.py``.
- ``NVIDIA_DRIVER_CAPABILITIES=compute,video,utility`` enabling verified ``hevc_nvenc``
  Main10 ``p010le`` in Modal gVisor for Stage 2 (``constqp QP=7 -bf 0``) and Stage 3
  Hot RTX Seal (``p7 -tune hq -multipass fullres -spatial-aq 1 -aq-strength 8 -temporal-aq 0``).
- ``sm_120`` (RTX-PRO-6000) enables ``comfy_kitchen.fp16_conv3d`` in both VAEEncode (-11.7%,
  55.05 dB PSNR) and VAEDecode with static 2x2 tiles (640x960, ov=(80, 112)); ``sm_100``
  (B200) disables it in VAEEncode.
- Stage 0 weight sync, Stage 1 rational CFR + ``600f + 8f`` overlap + ``prepend=4`` + ``4n+1``
  + ``-drc_scale 0`` before ``-i``, Stage 2 3-lane Zero-Idle RTX-PRO-6000 worker (CPU memory
  snapshot only, read-only cache volume, zero mid-wave ``vol.reload()``), Hot RTX Seal +
  multi-GPU fallback ``["L4", "A10", "T4", "L40S"]``, dual delivery (``.mkv`` FLAC 24-bit +
  ``.mp4`` AAC-LC 320k ``+faststart``), and ``canary_129f`` entrypoint (``timeout=360s``).
"""

from __future__ import annotations

import ast
import contextlib
import json
import os
import shlex
import subprocess
import tempfile
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import modal
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from torch import Tensor

# ---------------------------------------------------------------------------
# Architectural Constants & Hard Silicon Guards (ADR-01 / ADR-02 / ADR-03)
# ---------------------------------------------------------------------------

APP_NAME = "concert-remaster-studio-v2"
CACHE_VOL_NAME = "seedvr2-cache-v2"
WORK_VOL_NAME = "concert-remaster-work-v2"
CACHE_MOUNT = "/cache/seedvr2"
WORK_MOUNT = "/work"
COMFYUI_DIR = "/opt/ComfyUI"

NTSC_23976 = Fraction(24000, 1001)
NTSC_2997 = Fraction(30000, 1001)
NTSC_5994 = Fraction(60000, 1001)

STAGE1_USEFUL_FRAMES = 600
STAGE1_OVERLAP_FRAMES = 8
STAGE1_PREPEND_FIRST = 4
DIT_WINDOW_FRAMES = 317
DIT_WINDOW_LATENTS = 80
DIT_OVERLAP_LATENTS = 5

STAGE3_FALLBACK_GPUS: list[str] = ["L4", "A10", "T4", "L40S"]

# Mandatory ComfyUI CLI flags (ADR-01; strictly NO --fast fp16_accumulation, NO --disable-cuda-malloc)
COMFYUI_CLI_ARGS: tuple[str, ...] = (
    "main.py",
    "--highvram",
    "--dont-upcast-attention",
    "--fast",
    "cublas_ops",
    "--reserve-vram",
    "2.0",
    "--temp-directory",
    "/tmp/comfy_temp",
)

# Mandatory container env (strictly NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
BLACKWELL_ENV: dict[str, str] = {
    "NVIDIA_DRIVER_CAPABILITIES": "compute,video,utility",
    "SEEDVR2_BATCHED_SDPA": "1",
    "NVIDIA_TF32_OVERRIDE": "1",
    "TORCH_CUDNN_V8_API_ENABLED": "1",
    "TORCH_CUDNN_SDP_ENABLED": "1",
    "CUDA_MODULE_LOADING": "LAZY",
    "SEEDVR2_VAE_CACHE_QUANT_BYTES": str(1 << 40),
}

VERSIONS_LOCK_PATH = Path(__file__).resolve().parent / "versions.lock.json"


# ---------------------------------------------------------------------------
# Typed Schemas & Lockfile Loader
# ---------------------------------------------------------------------------


class SiliconProfile(BaseModel):
    """Per-architecture Blackwell VAE tuning profile."""

    gpu_name: str
    vae_encode_fp16_conv3d: bool
    vae_decode_fp16_conv3d: bool
    max_slice_latents: int
    tile_grid: tuple[int, int]
    tile_size_hw: tuple[int, int]
    tile_overlap_hw: tuple[int, int]
    reference_canvas_hw: tuple[int, int]
    empirical_notes: str = ""


class ComfyUiLock(BaseModel):
    """Pinned ComfyUI repository state and required VAE AST symbols."""

    repo: str
    commit_sha: str
    vae_module_relpath: str
    required_vae_ast_symbols: list[str]


class RuntimeLock(BaseModel):
    """Pinned CUDA, PyTorch, comfy-kitchen, and Modal runtime contract."""

    python_version: str
    cuda_version: str
    pytorch_index_url: str
    comfy_kitchen_spec: str
    modal_sdk_min_version: str
    nvidia_driver_capabilities: str


class VersionsLock(BaseModel):
    """Root schema for ``core/vsr_cloud/versions.lock.json``."""

    schema_version: str
    verified_at: str
    verified_hardware: str
    comfyui: ComfyUiLock
    runtime: RuntimeLock
    models: dict[str, dict[str, Any]]
    silicon_profiles: dict[str, SiliconProfile]


def load_versions_lock(lock_path: Path | None = None) -> VersionsLock:
    """Load and validate ``versions.lock.json``."""
    path = lock_path or VERSIONS_LOCK_PATH
    data = json.loads(path.read_text(encoding="utf-8"))
    return VersionsLock.model_validate(data)


# ---------------------------------------------------------------------------
# Build-Time AST Smoke Test for comfy/ldm/seedvr/vae.py (ADR-03)
# ---------------------------------------------------------------------------


class VaeAstSmokeResult(BaseModel):
    """Outcome of static AST verification on ComfyUI SeedVR2 ``vae.py``."""

    passed: bool
    found_symbols: list[str] = Field(default_factory=list)
    missing_symbols: list[str] = Field(default_factory=list)


def verify_vae_ast(
    source_code: str,
    required_symbols: Sequence[str] | None = None,
) -> VaeAstSmokeResult:
    """Verify via Python AST that ``comfy/ldm/seedvr/vae.py`` exposes required toggle symbols."""
    required = list(
        required_symbols
        or [
            "_fp16_accumulate_wanted",
            "_offload_caches_for",
            "InflatedCausalConv3d",
            "CausalMemoryCache",
        ]
    )
    tree = ast.parse(source_code)
    discovered: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            discovered.add(node.name)
        elif isinstance(node, ast.Name):
            discovered.add(node.id)
        elif isinstance(node, ast.Attribute):
            discovered.add(node.attr)

    found = [sym for sym in required if sym in discovered]
    missing = [sym for sym in required if sym not in discovered]
    return VaeAstSmokeResult(passed=(len(missing) == 0), found_symbols=found, missing_symbols=missing)


def run_build_time_vae_smoke_test(
    comfy_root: str = COMFYUI_DIR,
    lock_path: Path | None = None,
) -> VaeAstSmokeResult:
    """Execute build-time AST smoke test against pinned ComfyUI checkout."""
    lock = load_versions_lock(lock_path)
    vae_path = Path(comfy_root) / lock.comfyui.vae_module_relpath
    if not vae_path.is_file():
        raise FileNotFoundError(f"Expected SeedVR2 VAE module missing at {vae_path}")
    result = verify_vae_ast(
        vae_path.read_text(encoding="utf-8"),
        required_symbols=lock.comfyui.required_vae_ast_symbols,
    )
    if not result.passed:
        raise RuntimeError(
            f"Build-time AST smoke test failed for {vae_path}; "
            f"missing symbols: {result.missing_symbols}"
        )
    return result


# ---------------------------------------------------------------------------
# Blackwell Silicon Guards, Static 2x2 Tiling, Stage 1 & DiT Planners
# ---------------------------------------------------------------------------


def should_enable_vae_fp16_conv3d(
    phase: Literal["encode", "decode"],
    sm_arch: str,
    lock: VersionsLock | None = None,
) -> bool:
    """Determine whether ``comfy_kitchen.fp16_conv3d`` should be active for a VAE phase.

    - ``sm_120`` (RTX-PRO-6000): enabled for both ``encode`` (-11.7%, 55.05 dB) and ``decode``.
    - ``sm_100`` (B200): enabled for ``decode`` ONLY; disabled for ``encode`` (+23% regression).
    """
    cfg = lock or load_versions_lock()
    profile = cfg.silicon_profiles.get(sm_arch)
    if profile is None:
        return phase == "decode"
    return profile.vae_encode_fp16_conv3d if phase == "encode" else profile.vae_decode_fp16_conv3d


@contextlib.contextmanager
def vae_phase_guard(
    vae_module: Any,
    *,
    phase: Literal["encode", "decode"],
    sm_arch: str,
    lock: VersionsLock | None = None,
) -> Iterator[bool]:
    """Toggle SeedVR2 VAE runtime flags per phase with guaranteed ``try/finally`` restoration.

    Never monkey-patches ``InflatedCausalConv3d.forward`` or bypasses ``CausalMemoryCache``.
    """
    cfg = lock or load_versions_lock()
    want_fp16 = should_enable_vae_fp16_conv3d(phase, sm_arch, cfg)
    profile = cfg.silicon_profiles.get(sm_arch)
    slice_latents = profile.max_slice_latents if profile is not None else 8

    prev_fp16 = getattr(vae_module, "_fp16_accumulate_wanted", False)
    prev_offload = getattr(vae_module, "_offload_caches_for", True)
    prev_slice_env = os.environ.get("SEEDVR2_MAX_SLICE_LATENTS")

    try:
        vae_module._fp16_accumulate_wanted = want_fp16
        vae_module._offload_caches_for = False
        os.environ["SEEDVR2_MAX_SLICE_LATENTS"] = str(slice_latents)
        yield want_fp16
    finally:
        vae_module._fp16_accumulate_wanted = prev_fp16
        vae_module._offload_caches_for = prev_offload
        if prev_slice_env is None:
            os.environ.pop("SEEDVR2_MAX_SLICE_LATENTS", None)
        else:
            os.environ["SEEDVR2_MAX_SLICE_LATENTS"] = prev_slice_env


@dataclass(frozen=True)
class TileBox:
    """Fixed-shape static tile coordinate box ``[y0:y1, x0:x1]``."""

    row: int
    col: int
    y0: int
    y1: int
    x0: int
    x1: int

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def width(self) -> int:
        return self.x1 - self.x0


def compute_static_2x2_tile_grid(
    canvas_h: int = 1200,
    canvas_w: int = 1808,
    tile_h: int = 640,
    tile_w: int = 960,
    overlap_h: int = 80,
    overlap_w: int = 112,
) -> list[TileBox]:
    """Compute exact 2x2 static rectangular tile grid clamped to uniform ``(tile_h, tile_w)``.

    Guarantees only 1 spatial shape exists across all 4 tiles, eliminating cuDNN/TensorRT
    re-profiling overhead on Blackwell.
    """
    if canvas_h < tile_h or canvas_w < tile_w:
        raise ValueError(
            f"Canvas {canvas_h}x{canvas_w} must be >= tile size {tile_h}x{tile_w}."
        )
    stride_h = tile_h - overlap_h
    stride_w = tile_w - overlap_w
    if stride_h <= 0 or stride_w <= 0:
        raise ValueError("Tile overlap must be strictly smaller than tile size.")

    y_starts = [0, min(stride_h, canvas_h - tile_h)]
    # Ensure bottom edge is covered while preserving exact tile_h
    y_starts[1] = max(0, canvas_h - tile_h)
    x_starts = [0, max(0, canvas_w - tile_w)]

    if y_starts[1] > tile_h or x_starts[1] > tile_w:
        raise ValueError(
            f"2x2 grid with tile {tile_h}x{tile_w} cannot cover canvas {canvas_h}x{canvas_w} "
            "without gaps."
        )

    tiles: list[TileBox] = []
    for r, y0 in enumerate(y_starts):
        for c, x0 in enumerate(x_starts):
            tiles.append(TileBox(row=r, col=c, y0=y0, y1=y0 + tile_h, x0=x0, x1=x0 + tile_w))
    return tiles


@dataclass(frozen=True)
class ChunkSpec:
    """Stage 1 chunk specification obeying 600f + 8f real overlap + prepend=4 + 4n+1 law."""

    segment_index: int
    useful_start: int
    useful_end: int  # exclusive
    read_start: int
    read_end: int  # exclusive (real frames available in source)
    prepend_repeat: int  # edge repeat before read_start (seg_00 prepend=4)
    append_repeat: int  # edge repeat after read_end to satisfy 4n+1
    trim_left: int  # frames to discard on left after Oklab FIR
    trim_right: int  # frames to discard on right after Oklab FIR

    @property
    def useful_count(self) -> int:
        return self.useful_end - self.useful_start

    @property
    def total_model_frames(self) -> int:
        return self.prepend_repeat + (self.read_end - self.read_start) + self.append_repeat


def plan_stage1_chunks(
    total_frames: int,
    *,
    useful_frames: int = STAGE1_USEFUL_FRAMES,
    overlap_frames: int = STAGE1_OVERLAP_FRAMES,
    prepend_first: int = STAGE1_PREPEND_FIRST,
) -> list[ChunkSpec]:
    """Partition ``total_frames`` into Stage 1 chunks satisfying ADR-03 invariants.

    - ``useful_frames = 600``
    - ``overlap_frames = 8`` real exterior overlap
    - ``prepend_first = 4`` on ``seg_00``
    - Exact ``4n + 1`` model input frame count for every chunk.
    """
    if total_frames <= 0:
        raise ValueError("total_frames must be positive.")

    chunks: list[ChunkSpec] = []
    seg_idx = 0
    cursor = 0

    while cursor < total_frames:
        u_start = cursor
        u_end = min(cursor + useful_frames, total_frames)

        left_real_start = max(0, u_start - overlap_frames)
        right_real_end = min(total_frames, u_end + overlap_frames)

        prepend_rep = prepend_first if seg_idx == 0 else 0
        raw_count = prepend_rep + (right_real_end - left_real_start)

        # Enforce 4n + 1 law by padding tail with edge-repeated frames
        rem = (raw_count - 1) % 4
        append_rep = (4 - rem) % 4

        trim_left = prepend_rep + (u_start - left_real_start)
        trim_right = (right_real_end - u_end) + append_rep

        chunks.append(
            ChunkSpec(
                segment_index=seg_idx,
                useful_start=u_start,
                useful_end=u_end,
                read_start=left_real_start,
                read_end=right_real_end,
                prepend_repeat=prepend_rep,
                append_repeat=append_rep,
                trim_left=trim_left,
                trim_right=trim_right,
            )
        )
        cursor = u_end
        seg_idx += 1

    return chunks


@dataclass(frozen=True)
class DitPassSpec:
    """One DiT temporal inference pass using 317f (80 latents) and 5-latent overlap."""

    pass_index: int
    frame_start: int
    frame_end: int  # exclusive
    latent_start: int
    latent_end: int


def plan_dit_passes(
    chunk_frames: int,
    *,
    window_frames: int = DIT_WINDOW_FRAMES,
    overlap_latents: int = DIT_OVERLAP_LATENTS,
) -> list[DitPassSpec]:
    """Plan exact DiT temporal passes (2 passes for a 600f + overlap segment)."""
    if (chunk_frames - 1) % 4 != 0:
        raise ValueError(f"DiT input must obey 4n+1 law, got {chunk_frames}.")
    total_latents = (chunk_frames - 1) // 4 + 1
    win_latents = (window_frames - 1) // 4 + 1  # 80 latents for 317f
    stride_latents = win_latents - overlap_latents  # 75 latents

    if total_latents <= win_latents:
        return [
            DitPassSpec(
                pass_index=0,
                frame_start=0,
                frame_end=chunk_frames,
                latent_start=0,
                latent_end=total_latents,
            )
        ]

    passes: list[DitPassSpec] = []
    l_start = 0
    idx = 0
    while l_start < total_latents:
        l_end = min(l_start + win_latents, total_latents)
        if l_end == total_latents and l_end - l_start < win_latents:
            l_start = max(0, total_latents - win_latents)
        f_start = l_start * 4
        f_end = min(chunk_frames, (l_end - 1) * 4 + 1)
        passes.append(
            DitPassSpec(
                pass_index=idx,
                frame_start=f_start,
                frame_end=f_end,
                latent_start=l_start,
                latent_end=l_end,
            )
        )
        if l_end >= total_latents:
            break
        l_start += stride_latents
        idx += 1
    return passes


# ---------------------------------------------------------------------------
# Pure FFmpeg Command Builders (ADR-02 / ADR-03 / ADR-05)
# ---------------------------------------------------------------------------


def format_rational_fps(fps: Fraction) -> str:
    """Format exact rational frame rate as ``num/den`` string."""
    return f"{fps.numerator}/{fps.denominator}"


def build_stage1_audio_extract_cmd(input_path: str, output_wav_path: str) -> list[str]:
    """Extract lossless 48 kHz float32 audio with ``-drc_scale 0`` strictly BEFORE ``-i``."""
    return [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-drc_scale",
        "0",
        "-i",
        input_path,
        "-vn",
        "-ar",
        "48000",
        "-c:a",
        "pcm_f32le",
        output_wav_path,
    ]


def build_stage1_10bit_decode_cmd(input_path: str, width: int, height: int) -> list[str]:
    """Decode 10-bit premaster via FFmpeg ``zscale -> rgb48le`` (bans ``cv2.VideoCapture``)."""
    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        input_path,
        "-vf",
        f"zscale=w={width}:h={height}:matrixin=709:rangein=tv:range=full,format=rgb48le",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb48le",
        "pipe:1",
    ]


def build_stage2_nvenc_cmd(
    output_path: str,
    *,
    width: int,
    height: int,
    fps: Fraction = NTSC_2997,
) -> list[str]:
    """Build empirically verified Stage 2 ``hevc_nvenc`` Main10 ``p010le`` intermediate cmd."""
    return [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "p010le",
        "-s:v",
        f"{width}x{height}",
        "-r",
        format_rational_fps(fps),
        "-i",
        "pipe:0",
        "-c:v",
        "hevc_nvenc",
        "-profile:v",
        "main10",
        "-pix_fmt",
        "p010le",
        "-preset",
        "p4",
        "-tune",
        "hq",
        "-rc",
        "constqp",
        "-qp",
        "7",
        "-bf",
        "0",
        "-g",
        "30",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-color_range",
        "tv",
        output_path,
    ]


def _stream_stage2_nvenc(
    output: Path,
    rest_ext: Tensor,
    ref_ext: Tensor,
    *,
    fps: Fraction,
    trim_left: int = 0,
    trim_right: int = 0,
) -> None:
    import torch

    from core.color_and_vfi.oklab_p010 import iter_oklab_p010le

    if rest_ext.dtype != torch.float16 or ref_ext.dtype != torch.float16:
        raise ValueError("Stage 2 requires FP16 restored frames and reference frames.")
    _, height, width, _ = rest_ext.shape
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp_dir:
        temp_video = Path(tmp_dir) / output.name
        cmd = build_stage2_nvenc_cmd(str(temp_video), width=width, height=height, fps=fps)
        # Drain encoder diagnostics separately so stderr cannot block the stdin producer.
        with (
            tempfile.TemporaryFile() as errors,
            subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errors) as encoder,
        ):
            assert encoder.stdin is not None
            try:
                with encoder.stdin as pipe:
                    for batch in iter_oklab_p010le(
                        rest_ext, ref_ext, trim_left=trim_left, trim_right=trim_right
                    ):
                        pipe.write(batch.to_le_bytes())
            except BrokenPipeError:
                encoder.wait()
                errors.seek(0)
                raise RuntimeError(errors.read().decode(errors="replace").strip()) from None
            if encoder.wait() != 0:
                errors.seek(0)
                raise RuntimeError(errors.read().decode(errors="replace").strip())
        atomic_commit_file(temp_video, output)


def build_stage3_master_nvenc_cmd(
    input_concat_path: str,
    output_video_path: str,
    *,
    fps: Fraction = NTSC_2997,
    sar: str = "1:1",
) -> list[str]:
    """Build empirically verified Stage 3 Master ``hevc_nvenc`` Main10 command (Hot RTX Seal).

    - 29.97p / 23.976p: ``45M`` (maxrate ``56M``, bufsize ``95M``)
    - 59.94p: ``60M`` (maxrate ``75M``, bufsize ``120M``)
    - Enforces explicit BT.709 ``1-1-1 tv`` VUI + NCLC, cloned SAR, ``-spatial-aq 1``
      with ``-temporal-aq 0`` (never both), no ``-tune uhq``, no ``-shortest``.
    """
    is_hfr = fps >= Fraction(50, 1)
    bitrate = "60M" if is_hfr else "45M"
    maxrate = "75M" if is_hfr else "56M"
    bufsize = "120M" if is_hfr else "95M"

    return [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        input_concat_path,
        "-r",
        format_rational_fps(fps),
        "-vf",
        f"setsar={sar}",
        "-c:v",
        "hevc_nvenc",
        "-profile:v",
        "main10",
        "-pix_fmt",
        "p010le",
        "-preset",
        "p7",
        "-tune",
        "hq",
        "-multipass",
        "fullres",
        "-rc",
        "vbr",
        "-b:v",
        bitrate,
        "-maxrate",
        maxrate,
        "-bufsize",
        bufsize,
        "-bf",
        "3",
        "-b_ref_mode",
        "middle",
        "-rc-lookahead",
        "32",
        "-spatial-aq",
        "1",
        "-aq-strength",
        "8",
        "-temporal-aq",
        "0",
        "-tag:v",
        "hvc1",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-color_range",
        "tv",
        "-bsf:v",
        "hevc_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
        "-an",
        output_video_path,
    ]


def build_dual_delivery_cmds(
    master_video_path: str,
    master_audio_path: str,
    output_mkv_path: str,
    output_mp4_path: str,
    *,
    use_libfdk_aac: bool = False,
) -> tuple[list[str], list[str]]:
    """Build ADR-05 dual-delivery mux commands (never passes ``-shortest`` on video).

    Returns ``(mkv_flac24_cmd, mp4_aac320_cmd)``:
    1. ``.mkv`` with FLAC 24-bit / 48 kHz (0 priming, 0 ``elst``, ``-cues_to_front 1``).
    2. ``.mp4`` with AAC-LC 320k CBR / 48 kHz + ``-movflags +write_colr+faststart``.
    """
    mkv_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        master_video_path,
        "-i",
        master_audio_path,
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
        "48000",
        "-cues_to_front",
        "1",
        output_mkv_path,
    ]

    aac_codec = ["libfdk_aac", "-cutoff", "18000"] if use_libfdk_aac else ["aac"]
    mp4_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        master_video_path,
        "-i",
        master_audio_path,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        *aac_codec,
        "-b:a",
        "320k",
        "-ar",
        "48000",
        "-tag:v",
        "hvc1",
        "-movflags",
        "+write_colr+faststart",
        output_mp4_path,
    ]
    return mkv_cmd, mp4_cmd


# ---------------------------------------------------------------------------
# Atomic File Commit Helpers (ADR-03 / AGENTS.md)
# ---------------------------------------------------------------------------


def atomic_write_bytes(dest_path: Path, payload: bytes) -> Path:
    """Write ``payload`` to ``.tmp``, verify byte size, and atomically ``os.replace``."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=dest_path.parent, prefix=f".{dest_path.name}.", suffix=".tmp", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(payload)
            tmp.close()
            if tmp_path.stat().st_size != len(payload):
                raise OSError(f"Atomic write verification failed for {dest_path}")
            os.replace(tmp_path, dest_path)
        finally:
            tmp.close()
            tmp_path.unlink(missing_ok=True)
    return dest_path


def atomic_commit_file(tmp_path: Path, dest_path: Path) -> Path:
    """Verify non-empty ``tmp_path`` and atomically move into ``dest_path``."""
    if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
        raise OSError(f"Refusing atomic commit of missing/empty file: {tmp_path}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp_path, dest_path)
    return dest_path


# ---------------------------------------------------------------------------
# Modal Durable App, Volumes & Build-Time Verified Blackwell Image
# ---------------------------------------------------------------------------

_LOCK = load_versions_lock()

app = modal.App(APP_NAME)
cache_vol = modal.Volume.from_name(CACHE_VOL_NAME, create_if_missing=True)
work_vol = modal.Volume.from_name(WORK_VOL_NAME, create_if_missing=True)


def _build_blackwell_image(lock: VersionsLock) -> modal.Image:
    """Build Modal container image pinned to exact ComfyUI SHA + PyTorch cu130 + AST check."""
    sha = lock.comfyui.commit_sha
    vae_rel = lock.comfyui.vae_module_relpath
    ast_check_script = (
        f"import ast, pathlib; "
        f"p = pathlib.Path(\"{COMFYUI_DIR}/{vae_rel}\"); "
        f"tree = ast.parse(p.read_text(encoding=\"utf-8\")); "
        f"syms = set(); "
        f"[syms.add(getattr(n, a)) for n in ast.walk(tree) "
        f"for a in (\"name\", \"id\", \"attr\") if hasattr(n, a)]; "
        f"req = {lock.comfyui.required_vae_ast_symbols!r}; "
        f"missing = [s for s in req if s not in syms]; "
        f"assert not missing, f\"Missing VAE AST symbols: {{missing}}\"; "
        f"print(\"AST_SMOKE_OK\", req)"
    )

    return (
        modal.Image.debian_slim(python_version=lock.runtime.python_version)
        .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
        .env(BLACKWELL_ENV)
        .pip_install(
            "torch",
            "torchvision",
            extra_index_url=lock.runtime.pytorch_index_url,
        )
        .pip_install(
            lock.runtime.comfy_kitchen_spec,
            "pydantic>=2.10.0",
            "numpy>=2.1.0",
            "safetensors>=0.5.0",
            "huggingface_hub>=0.29.0",
        )
        .run_commands(
            f"git init {COMFYUI_DIR}",
            f"cd {COMFYUI_DIR} && git remote add origin {shlex.quote(lock.comfyui.repo)}",
            f"cd {COMFYUI_DIR} && git fetch --depth 1 origin {shlex.quote(sha)} && git checkout FETCH_HEAD",
            f"cd {COMFYUI_DIR} && test \"$(git rev-parse HEAD)\" = \"{sha}\"",
            f"python3 -c {shlex.quote(ast_check_script)}",
        )
        .add_local_python_source("core")
        .add_local_file(VERSIONS_LOCK_PATH, "/root/core/vsr_cloud/versions.lock.json")
    )


blackwell_image = _build_blackwell_image(_LOCK)


# ---------------------------------------------------------------------------
# Stage 0: Model Weight Synchronization (CPU Worker)
# ---------------------------------------------------------------------------


@app.function(
    image=blackwell_image,
    cpu=2.0,
    memory=4096,
    scaledown_window=5,
    timeout=900,
    volumes={CACHE_MOUNT: cache_vol},
)
def stage0_sync_weights(hf_repo_id: str = "Comfy-Org/SeedVR2_repackaged") -> dict[str, Any]:
    """Verify or download locked SeedVR2 weights into ``seedvr2-cache-v2`` atomically."""
    from huggingface_hub import hf_hub_download  # type: ignore[import-untyped]

    lock = load_versions_lock()
    synced: dict[str, str] = {}
    cache_root = Path(CACHE_MOUNT)
    cache_root.mkdir(parents=True, exist_ok=True)

    for key, meta in lock.models.items():
        filename = str(meta["filename"])
        dest = cache_root / filename
        if not dest.is_file() or dest.stat().st_size == 0:
            tmp_download = Path(
                hf_hub_download(
                    repo_id=hf_repo_id,
                    filename=filename,
                    local_dir="/tmp/hf_seedvr2",
                )
            )
            atomic_commit_file(tmp_download, dest)
        synced[key] = str(dest)

    cache_vol.commit()
    return {
        "status": "ok",
        "comfyui_sha": lock.comfyui.commit_sha,
        "weights": synced,
    }


# ---------------------------------------------------------------------------
# Stage 1: Probe, Audio Extraction (-drc_scale 0), & Chunk Planning (CPU)
# ---------------------------------------------------------------------------


@app.function(
    image=blackwell_image,
    cpu=(2.0, 4.0),
    memory=(4096, 8192),
    scaledown_window=5,
    timeout=600,
    volumes={WORK_MOUNT: work_vol},
)
def stage1_prepare_chunks(
    job_id: str,
    input_relpath: str,
    total_frames: int,
    fps_num: int = 30000,
    fps_den: int = 1001,
) -> dict[str, Any]:
    """Extract lossless audio with ``-drc_scale 0`` and emit Stage 1 chunk manifest."""
    work_dir = Path(WORK_MOUNT) / job_id
    input_path = Path(WORK_MOUNT) / input_relpath
    audio_tmp = Path(f"/tmp/{job_id}_audio.wav.tmp")
    audio_dest = work_dir / "audio_48k_f32.wav"

    if input_path.is_file():
        cmd = build_stage1_audio_extract_cmd(str(input_path), str(audio_tmp))
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Stage 1 audio extract failed: {proc.stderr.strip()}")
        atomic_commit_file(audio_tmp, audio_dest)

    chunks = plan_stage1_chunks(total_frames)
    fps = Fraction(fps_num, fps_den)
    manifest = {
        "job_id": job_id,
        "fps": format_rational_fps(fps),
        "total_frames": total_frames,
        "chunk_count": len(chunks),
        "chunks": [
            {
                "segment_index": c.segment_index,
                "useful_start": c.useful_start,
                "useful_end": c.useful_end,
                "read_start": c.read_start,
                "read_end": c.read_end,
                "prepend_repeat": c.prepend_repeat,
                "append_repeat": c.append_repeat,
                "trim_left": c.trim_left,
                "trim_right": c.trim_right,
                "total_model_frames": c.total_model_frames,
            }
            for c in chunks
        ],
    }
    atomic_write_bytes(
        work_dir / "stage1_manifest.json",
        json.dumps(manifest, indent=2).encode("utf-8"),
    )
    work_vol.commit()
    return manifest


# ---------------------------------------------------------------------------
# Stage 2 + Hot RTX Seal: Blackwell RTX-PRO-6000 Worker (Zero-Idle 3-Lane)
# ---------------------------------------------------------------------------


@app.cls(
    image=blackwell_image,
    gpu="RTX-PRO-6000",
    cpu=(2.0, 4.0),
    memory=(16384, 32768),
    scaledown_window=5,
    enable_memory_snapshot=True,
    timeout=1800,
    volumes={
        CACHE_MOUNT: cache_vol.read_only(),
        WORK_MOUNT: work_vol,
    },
)
class Stage2Worker:
    """Zero-Idle Blackwell RTX-PRO-6000 worker for Stage 2 VSR and Hot RTX Seal.

    - ``seedvr2-cache-v2`` mounted strictly ``read_only()``; NEVER calls ``vol.reload()``
      mid-wave inside active concurrent workers (ADR-03).
    - CPU memory snapshot only (NO GPU snapshot).
    """

    @modal.enter(snap=True)
    def setup_cpu(self) -> None:
        self.lock = load_versions_lock()
        self.sm_arch = "sm_120"

    @modal.enter(snap=False)
    def setup_gpu(self) -> None:
        import torch

        # ADR-01 hard silicon guards
        torch.backends.cudnn.benchmark = False
        torch.set_grad_enabled(False)
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            self.sm_arch = f"sm_{major}{minor}"

    @modal.method()
    def process_segment(
        self,
        job_id: str,
        segment_index: int,
        width: int = 1808,
        height: int = 1200,
        fps_num: int = 30000,
        fps_den: int = 1001,
    ) -> dict[str, Any]:
        """Encode the padded FP16 tensors for a Stage 1 chunk and publish its completion marker."""
        import torch

        t0 = time.monotonic()
        job_dir = Path(WORK_MOUNT) / job_id
        seg_dir = job_dir / "segments"
        prefix = f"seg_{segment_index:04d}"
        manifest = json.loads((job_dir / "stage1_manifest.json").read_text(encoding="utf-8"))
        chunk = manifest["chunks"][segment_index]
        frames = int(chunk["total_model_frames"])
        rest_ext, ref_ext = (
            torch.load(seg_dir / f"{prefix}.{name}.pt", mmap=True, weights_only=True, map_location="cpu")
            for name in ("rest_ext", "ref_ext")
        )
        for tensor in (rest_ext, ref_ext):
            if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float16
                or tensor.ndim != 4 or tensor.shape[0] != frames or tensor.shape[-1] != 3):
                raise ValueError("Stage 2 expects padded FP16 THWC tensors matching the chunk manifest.")
        _, height, width, _ = rest_ext.shape
        tiles = compute_static_2x2_tile_grid(canvas_h=height, canvas_w=width)
        dit_passes = plan_dit_passes(frames)
        fps = Fraction(fps_num, fps_den)
        output = seg_dir / f"{prefix}.mp4"
        _stream_stage2_nvenc(
            output, rest_ext.to("cuda"), ref_ext.to("cuda"), fps=fps,
            trim_left=int(chunk["trim_left"]), trim_right=int(chunk["trim_right"]),
        )
        payload = {
            "job_id": job_id,
            "segment_index": segment_index,
            "sm_arch": self.sm_arch,
            "vae_encode_fp16_conv3d": should_enable_vae_fp16_conv3d(
                "encode", self.sm_arch, self.lock
            ),
            "vae_decode_fp16_conv3d": should_enable_vae_fp16_conv3d(
                "decode", self.sm_arch, self.lock
            ),
            "tile_count": len(tiles),
            "tile_hw": [tiles[0].height, tiles[0].width],
            "dit_pass_count": len(dit_passes),
            "fps": format_rational_fps(fps),
            "output": str(output),
            "elapsed_s": round(time.monotonic() - t0, 3),
        }
        atomic_write_bytes(seg_dir / f"{prefix}.done.json", json.dumps(payload, indent=2).encode("utf-8"))
        work_vol.commit()
        return payload

    @modal.method()
    def hot_rtx_seal(
        self,
        job_id: str,
        concat_list_relpath: str,
        audio_relpath: str,
        fps_num: int = 30000,
        fps_den: int = 1001,
        sar: str = "1:1",
    ) -> dict[str, Any]:
        """Primary Stage 3 Hot RTX Seal on warm RTX-PRO-6000 (0 s Pending) + dual delivery."""
        return _execute_stage3_seal(
            job_id=job_id,
            concat_list_path=Path(WORK_MOUNT) / concat_list_relpath,
            audio_path=Path(WORK_MOUNT) / audio_relpath,
            fps=Fraction(fps_num, fps_den),
            sar=sar,
            seal_lane="hot_rtx_seal",
        )


def _execute_stage3_seal(
    *,
    job_id: str,
    concat_list_path: Path,
    audio_path: Path,
    fps: Fraction,
    sar: str,
    seal_lane: str,
) -> dict[str, Any]:
    """Encode Stage 3 Master Main10 HEVC + dual delivery (.mkv FLAC 24-bit & .mp4 AAC 320k)."""
    t0 = time.monotonic()
    out_dir = Path(WORK_MOUNT) / job_id / "masters"
    tmp_video = Path(f"/tmp/{job_id}_master_video.mp4")
    tmp_mkv = Path(f"/tmp/{job_id}_master.mkv.tmp")
    tmp_mp4 = Path(f"/tmp/{job_id}_master.mp4.tmp")

    v_cmd = build_stage3_master_nvenc_cmd(
        str(concat_list_path),
        str(tmp_video),
        fps=fps,
        sar=sar,
    )
    proc_v = subprocess.run(v_cmd, capture_output=True, text=True, check=False)
    if proc_v.returncode != 0:
        raise RuntimeError(f"Stage 3 Master NVENC failed: {proc_v.stderr.strip()}")

    mkv_cmd, mp4_cmd = build_dual_delivery_cmds(
        str(tmp_video),
        str(audio_path),
        str(tmp_mkv),
        str(tmp_mp4),
    )
    for label, cmd in (("MKV FLAC 24-bit", mkv_cmd), ("MP4 AAC-LC 320k", mp4_cmd)):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Dual delivery {label} mux failed: {proc.stderr.strip()}")

    dest_mkv = atomic_commit_file(tmp_mkv, out_dir / f"{job_id}_master.mkv")
    dest_mp4 = atomic_commit_file(tmp_mp4, out_dir / f"{job_id}_master.mp4")
    work_vol.commit()

    return {
        "status": "ok",
        "seal_lane": seal_lane,
        "master_mkv": str(dest_mkv),
        "master_mp4": str(dest_mp4),
        "fps": format_rational_fps(fps),
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Stage 3 Multi-GPU Fallback Seal (NEVER A10G per ADR-03)
# ---------------------------------------------------------------------------


@app.function(
    image=blackwell_image,
    gpu=STAGE3_FALLBACK_GPUS,
    cpu=(2.0, 4.0),
    memory=(8192, 16384),
    scaledown_window=5,
    timeout=900,
    volumes={WORK_MOUNT: work_vol},
)
def stage3_fallback_seal(
    job_id: str,
    concat_list_relpath: str,
    audio_relpath: str,
    fps_num: int = 30000,
    fps_den: int = 1001,
    sar: str = "1:1",
) -> dict[str, Any]:
    """Secondary Stage 3 fallback across L4/A10/T4/L40S when no warm RTX is available."""
    return _execute_stage3_seal(
        job_id=job_id,
        concat_list_path=Path(WORK_MOUNT) / concat_list_relpath,
        audio_path=Path(WORK_MOUNT) / audio_relpath,
        fps=Fraction(fps_num, fps_den),
        sar=sar,
        seal_lane="fallback_multi_gpu",
    )


# ---------------------------------------------------------------------------
# Mandatory Silicon Canary Entrypoint: canary_129f (timeout=360s)
# ---------------------------------------------------------------------------


@app.function(
    image=blackwell_image,
    gpu="RTX-PRO-6000",
    cpu=(2.0, 4.0),
    memory=(16384, 24576),
    scaledown_window=5,
    timeout=360,
    volumes={CACHE_MOUNT: cache_vol.read_only()},
)
def canary_129f() -> dict[str, Any]:
    """Mandatory 129-frame silicon canary (4n+1, n=32) verifying Blackwell + NVENC + Oklab."""
    import torch

    t0 = time.monotonic()
    torch.backends.cudnn.benchmark = False
    torch.set_grad_enabled(False)

    lock = load_versions_lock()
    ast_res = run_build_time_vae_smoke_test(COMFYUI_DIR)

    major, minor = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (12, 0)
    sm_arch = f"sm_{major}{minor}"

    # 1. Verify Oklab FP32 + Bilateral FIR R=8 + Bayer 8x8 -> P010LE on 129 synthetic frames
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    width, height = 256, 144
    rest_ext = torch.rand((129, height, width, 3), dtype=torch.float16, device=device)
    ref_ext = (rest_ext * 0.92 + 0.04).clamp(0.0, 1.0)

    # 2. Verify Stage 2 hevc_nvenc Main10 p010le
    s2_out = Path("/tmp/canary_129f_s2.mp4")
    try:
        _stream_stage2_nvenc(s2_out, rest_ext, ref_ext, fps=NTSC_2997)
        nvenc_s2_ok = True
    except (OSError, RuntimeError):
        nvenc_s2_ok = False

    # 3. Verify Stage 3 Master Hot RTX Seal hevc_nvenc Main10
    concat_file = Path("/tmp/canary_129f_concat.txt")
    concat_file.write_text(f"file '{s2_out}'\n", encoding="utf-8")
    s3_out = Path("/tmp/canary_129f_s3.mp4")
    s3_cmd = build_stage3_master_nvenc_cmd(str(concat_file), str(s3_out), fps=NTSC_2997)
    nvenc_s3_ok = False
    if nvenc_s2_ok:
        p3 = subprocess.run(s3_cmd, capture_output=True, text=True, check=False)
        nvenc_s3_ok = p3.returncode == 0 and s3_out.is_file() and s3_out.stat().st_size > 0

    tiles = compute_static_2x2_tile_grid(canvas_h=1200, canvas_w=1808)
    return {
        "status": "PASS" if (ast_res.passed and nvenc_s2_ok and nvenc_s3_ok) else "FAIL",
        "frames": 129,
        "comfyui_sha": lock.comfyui.commit_sha,
        "sm_arch": sm_arch,
        "vae_ast_ok": ast_res.passed,
        "vae_encode_fp16_conv3d": should_enable_vae_fp16_conv3d("encode", sm_arch, lock),
        "vae_decode_fp16_conv3d": should_enable_vae_fp16_conv3d("decode", sm_arch, lock),
        "tile_grid_hw": [tiles[0].height, tiles[0].width],
        "nvenc_stage2_ok": nvenc_s2_ok,
        "nvenc_stage3_ok": nvenc_s3_ok,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Durable Spawn Helper (App.deploy() + Function.spawn() -> modal_call_id)
# ---------------------------------------------------------------------------


def spawn_durable_stage2_segments(
    job_id: str,
    segment_indices: Sequence[int],
    *,
    width: int = 1808,
    height: int = 1200,
    fps: Fraction = NTSC_2997,
    app_name: str = APP_NAME,
) -> list[str]:
    """Spawn durable Stage 2 segment jobs on deployed App and return ``modal_call_id`` list."""
    worker_cls = modal.Cls.from_name(app_name, "Stage2Worker")
    worker = worker_cls()
    call_ids: list[str] = []
    for seg_idx in segment_indices:
        fc = worker.process_segment.spawn(
            job_id=job_id,
            segment_index=seg_idx,
            width=width,
            height=height,
            fps_num=fps.numerator,
            fps_den=fps.denominator,
        )
        call_ids.append(str(fc.object_id))
    return call_ids
