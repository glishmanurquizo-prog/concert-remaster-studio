"""Durable Modal Serverless Application for Concert Remaster Studio v2.0.

Implements ADR-01, ADR-02, ADR-03, and ADR-05 contracts with real ComfyUI Headless +
SeedVR2-3B MXFP8 inference (zero pre-generated ``.pt`` dependencies):
- Durable deployment via ``App.deploy()`` + ``Function.spawn()`` (never blocking ``app.run``).
- Pinned ComfyUI commit SHA from ``versions.lock.json`` via ``git fetch --depth 1`` +
  build-time AST smoke test on ``comfy/ldm/seedvr/vae.py``.
- ``NVIDIA_DRIVER_CAPABILITIES=compute,video,utility`` enabling verified ``hevc_nvenc``
  Main10 ``p010le`` in Modal gVisor for Stage 2 (``constqp QP=7 -bf 0``) and Stage 3
  Hot RTX Seal (``p7 -tune hq -multipass fullres -spatial-aq 1 -aq-strength 8 -temporal-aq 0``).
- Resident ComfyUI Headless worker (``SeedVR2Worker``) loading ``seedvr2_ema_vae_fp16.safetensors``
  and ``seedvr2_3b_mxfp8.safetensors`` once in VRAM via ``mm.load_models_gpu([vae.patcher, dit])``.
- ``sm_120`` (RTX-PRO-6000) enables ``comfy_kitchen.fp16_conv3d`` in VAEDecode
  with static 2x2 tiles (640x960, ov=(80, 112), ``slice=8``);
  ``sm_100`` (B200, ``slice=12``) disables it in VAEEncode.
- Visual anti-black / anti-NaN gate (24 sampled frames: finite >= 0.9999, mean >= 0.008,
  std >= 0.004), 8-frame ``P010LE`` Oklab streaming, ``ffprobe -count_packets`` validation
  prior to ``.done.json`` publication, ``psutil`` peak host RAM + peak VRAM telemetry, and
  end-to-end 10-bit Master sealed ``canary_129f`` (``timeout=480s``).
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import errno
import gc
import hashlib
import importlib.resources
import inspect
import json
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from textwrap import dedent
from typing import TYPE_CHECKING, Any, Literal, Protocol

import modal
import numpy as np
import psutil
from pydantic import BaseModel, Field

from core.process_utils import hidden_subprocess_kwargs
from core.vsr_cloud.adaptive_router import (
    DEFAULT_VSR_ROUTING_MODE,
    classify_video_routing,
    enforce_vsr_target_resolution,
    normalize_vsr_routing_mode,
    resolve_vsr_target_resolution,
    resolve_work_geometry_for_scale,
    upscale_2x_to_canvas_masked,
)

# GPU-only modules import torch; keep modal_app.py 100% importable on CPU-only Modal images
# (cpu_image for stage0_sync_weights/stage1_prepare_chunks and nvenc_fallback_image for Stage 3).
try:
    from core.vsr_cloud.trt_vae_decoder import (
        DEFAULT_VAE_DECODER_BACKEND,
        PINNED_TENSORRT_SPEC,
        StatefulTrtVaeDecoder,
        normalize_vae_decoder_backend,
        validate_tensorrt_version_policy,
    )
    from core.vsr_cloud.vae_accelerator import (
        DECODE_TEMPORAL_SLICE_LATENTS,
        DEFAULT_VAE_ACCEL_MODE,
        VaeSiliconAccelerator,
        make_comfy_causal_slice,
        normalize_vae_accel_mode,
        release_cuda_vram,
        resolve_safe_decode_slice_latents,
    )
    from core.vsr_cloud.zero_copy_io import (
        FALLBACK_NVENC_PRESET,
        Lane2Result,
        Lane3EncodeReport,
        NvCodecProbeResult,
        ThreeLaneZeroIdlePipeline,
        commit_lane3_segment,
        encode_p010_batches_lane3,
        probe_nvcodec_zero_copy,
        stage_segment_to_tmp,
    )
except ImportError:  # pragma: no cover - CPU-only Modal container without torch
    DEFAULT_VAE_DECODER_BACKEND = "compiled_graph"  # type: ignore[assignment]
    PINNED_TENSORRT_SPEC = "tensorrt-cu13==10.15.1.29"
    DEFAULT_VAE_ACCEL_MODE = "eager"  # type: ignore[assignment]
    DECODE_TEMPORAL_SLICE_LATENTS = 2
    FALLBACK_NVENC_PRESET = "p6"

    def release_cuda_vram() -> None:
        gc.collect()

    def resolve_safe_decode_slice_latents(requested_slice: int | None = None) -> int:
        if requested_slice is None:
            return DECODE_TEMPORAL_SLICE_LATENTS
        return max(1, min(int(requested_slice), DECODE_TEMPORAL_SLICE_LATENTS))
    StatefulTrtVaeDecoder = None  # type: ignore[assignment,misc]
    VaeSiliconAccelerator = None  # type: ignore[assignment,misc]
    make_comfy_causal_slice = None  # type: ignore[assignment]
    Lane2Result = Any  # type: ignore[assignment,misc]
    Lane3EncodeReport = Any  # type: ignore[assignment,misc]
    NvCodecProbeResult = Any  # type: ignore[assignment,misc]
    ThreeLaneZeroIdlePipeline = None  # type: ignore[assignment,misc]
    commit_lane3_segment = None  # type: ignore[assignment]
    encode_p010_batches_lane3 = None  # type: ignore[assignment]
    probe_nvcodec_zero_copy = None  # type: ignore[assignment]
    stage_segment_to_tmp = None  # type: ignore[assignment]

    def normalize_vae_accel_mode(raw: str | None = None) -> Any:
        cleaned = str(raw or DEFAULT_VAE_ACCEL_MODE).strip().lower()
        return cleaned if cleaned in ("compiled_graph", "compiled", "eager") else DEFAULT_VAE_ACCEL_MODE

    def normalize_vae_decoder_backend(raw: str | None = None) -> Any:
        cleaned = str(raw or DEFAULT_VAE_DECODER_BACKEND).strip().lower()
        return cleaned if cleaned in ("compiled_graph", "tensorrt_fp16") else DEFAULT_VAE_DECODER_BACKEND

    def validate_tensorrt_version_policy(spec_or_version: str | None) -> str:
        raw = str(spec_or_version or "").strip()
        low = raw.lower()
        if "tensorrt-rtx" in low or "tensorrt_rtx" in low or "10.16.1.11" in low or "10.15.1.29" not in low:
            raise ValueError(f"PROHIBIDO (ADR-10 Fase B): usar estrictamente {PINNED_TENSORRT_SPEC}.")
        return "10.15.1.29"

if TYPE_CHECKING:
    from torch import Tensor

# ---------------------------------------------------------------------------
# Architectural Constants & Hard Silicon Guards (ADR-01 / ADR-02 / ADR-03)
# ---------------------------------------------------------------------------

APP_NAME = "concert-remaster-studio-v2"
CACHE_VOL_NAME = "seedvr2-cache-v2"
WORK_VOL_NAME = "concert-remaster-work-v2"
CACHE_MOUNT = os.getenv("CRS_CACHE_MOUNT", "/cache")
WORK_MOUNT = os.getenv("CRS_WORK_MOUNT", "/work")

# Image code/artifact root. Volume mount points (/work, /cache) MUST stay absent or 100% empty
# in every image layer: Modal refuses to mount a Volume on a non-empty path at container start
# ("cannot mount volume on non-empty path"). Code, lockfile and WORKDIR therefore live in /app.
APP_CODE_DIR = "/app"
COMFYUI_DIR = os.getenv("CRS_COMFYUI_DIR", "/app/comfy")
VOLUME_MOUNT_POINTS: tuple[str, ...] = (WORK_MOUNT, CACHE_MOUNT)
# Container-local ephemeral Inductor/Triton caches (NEVER shared /work -> prevents multi-GPU JSONDecodeError)
RUNTIME_INDUCTOR_CACHE_DIR = "/tmp/inductor_cache"
RUNTIME_TRITON_CACHE_DIR = "/tmp/triton_cache"

# Build-time scratch caches: every torch/comfy import during image build writes here (never /work).
BUILD_SCRATCH_ENV: dict[str, str] = {
    "TORCHINDUCTOR_CACHE_DIR": "/tmp/build_inductor_cache",
    "TRITON_CACHE_DIR": "/tmp/build_triton_cache",
    "XDG_CACHE_HOME": "/tmp/build_xdg_cache",
    "HF_HOME": "/tmp/build_hf_home",
    "PYTHONDONTWRITEBYTECODE": "1",
}

# Final build step of every image: leave both Volume mount points nonexistent.
VOLUME_MOUNT_SANITIZE_COMMAND = (
    f"rm -rf {WORK_MOUNT} {CACHE_MOUNT} && test ! -e {WORK_MOUNT} && test ! -e {CACHE_MOUNT}"
)


def path_targets_volume_mount(path: str) -> bool:
    """Return True when ``path`` is a Volume mount point or lives underneath one."""
    clean = str(path).strip().strip("'\"").replace("\\", "/")
    if not clean.startswith("/"):
        return False
    normalized = posixpath.normpath("/" + clean.lstrip("/"))
    return any(
        normalized == mount or normalized.startswith(mount + "/") for mount in VOLUME_MOUNT_POINTS
    )


def with_build_scratch_env(command: str) -> str:
    """Prefix a build command so torch/triton/HF caches resolve under ``/tmp`` (never ``/work``)."""
    prefix = " ".join(f"{key}={shlex.quote(val)}" for key, val in BUILD_SCRATCH_ENV.items())
    return f"env {prefix} {command}"


def configure_runtime_cache_dirs(work_mount: Path = Path(WORK_MOUNT)) -> dict[str, str]:
    """Point Inductor/Triton caches strictly to ephemeral container-local ``/tmp`` dirs.

    Prevents concurrent multi-GPU workers from corrupting shared ``best_config`` JSON files on
    ``/work`` (shared ``/work`` is reserved exclusively for atomic ``PortableMegaCache`` artifacts).
    """
    _ = work_mount
    inductor = Path(RUNTIME_INDUCTOR_CACHE_DIR)
    triton = Path(RUNTIME_TRITON_CACHE_DIR)
    resolved: dict[str, str] = {}
    for key, target in (("TORCHINDUCTOR_CACHE_DIR", inductor), ("TRITON_CACHE_DIR", triton)):
        with contextlib.suppress(OSError):
            target.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(target)
        resolved[key] = str(target)
    return resolved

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
    "--fp16-vae",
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
    "TORCH_CUDNN_V8_API_ENABLED": "1",
    "TORCH_CUDNN_SDP_ENABLED": "1",
    "CUDA_MODULE_LOADING": "LAZY",
    "SEEDVR2_VAE_CACHE_QUANT_BYTES": str(1 << 40),
    # ADR-10 Phase A: Mega-Cache + cuDNN Graph Retention guard
    "CUDNN_CUDA_GRAPH_RETENTION": "none",
    "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
    "TORCHINDUCTOR_AUTOGRAD_CACHE": "1",
    # Triton Conv3D autotune was ~180 s of useless work on sm_120: force ATen/cuDNN for convs.
    "TORCHINDUCTOR_MAX_AUTOTUNE_CONV_BACKENDS": "ATEN",
    "TORCHINDUCTOR_COORDINATE_DESCENT_TUNING": "0",
    # Container-local ephemeral Inductor/Triton caches (isolated per GPU container; zero /work corruption).
    "TORCHINDUCTOR_CACHE_DIR": RUNTIME_INDUCTOR_CACHE_DIR,
    "TRITON_CACHE_DIR": RUNTIME_TRITON_CACHE_DIR,
}

# Strict ADR-09 legal blacklist for model weights synced in Stage 0
LEGAL_LICENSE_BLACKLIST: tuple[str, ...] = (
    "cc-by-nc",
    "cc_by_nc",
    "cc-by-nc-sa",
    "cc-by-nc-nd",
    "non-commercial",
    "noncommercial",
    "gpl-3.0",
    "gplv3",
    "gpl-3",
    "gpl3",
    "agpl-3.0",
    "agplv3",
    "agpl-3",
    "agpl3",
    "2xliveactionv1",
    "ridcp",
    "video-depth-anything-base",
    "video-depth-anything-large",
    "jonathandinu/face-parsing",
    "jonathandinu",
    "robustvideomatting",
    "robust-video-matting",
    "fastsam",
)

# Exact token-level blacklist (avoids false positives on substrings while blocking RVM / NC)
LEGAL_TOKEN_BLACKLIST: frozenset[str] = frozenset({"rvm", "nc", "ridcp", "fastsam"})

SPAN_DEFAULT_REPO_ID = "oylo-io/2xSPAN_ch48_clean"
SPAN_DEFAULT_FILENAME = "2xSPAN_ch48_clean.safetensors"
SPAN_DEFAULT_LICENSE = "Apache-2.0"
SPAN_DEFAULT_REVISION = "97799fd2fcf111e4c157ef6cc9d35215b691eada"
SPAN_DEFAULT_SHA256 = "f6e2ab451dd03d008c09d921d16af8722597277c2311e341a9362a21e35a8c4a"
SEEDVR2_DEFAULT_REPO = "Comfy-Org/SeedVR2"
SEEDVR2_DEFAULT_REVISION = "a31b4bb015e3c4c5e0f518cfbe071c808e3929ce"
SEEDVR2_DEFAULT_SHA256 = {
    "seedvr2_3b_mxfp8.safetensors": "768623e3bfb1752b4d0668782751b5fead58b1bcb153f0b5e03a423095630297",
    "seedvr2_ema_vae_fp16.safetensors": "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1",
}

VIDEO_DEPTH_CODE_SHA = "4f5ae23172ba60fd7bc11ef671cca678842c7072"
BIREFNET_CODE_SHA = "99c33412e3f58e1f33187abdc8c435c645243690"

# Commercial-clean (Apache-2.0 / MIT) Level 2 3D checkpoints synced under /cache/models/finishing/depth3d/
DEPTH3D_DEFAULT_MODELS: tuple[dict[str, str], ...] = (
    {
        "key": "video_depth_anything_small",
        "repo_id": "depth-anything/Video-Depth-Anything-Small",
        "filename": "video_depth_anything_vits.pth",
        "local_filename": "video_depth_anything_vits.pth",
        "license": "Apache-2.0",
        "revision": "256875362cff76724b920335dfb4b29dd611f66e",
        "sha256": "13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609",
    },
    {
        "key": "birefnet_lite_matting",
        "repo_id": "ZhengPeng7/BiRefNet_lite-matting",
        "filename": "model.safetensors",
        "local_filename": "birefnet_lite_matting.safetensors",
        "license": "MIT",
        "revision": BIREFNET_CODE_SHA,
        "sha256": "ce8bcfc045e336322c0424a5863dcfb7e9ce8fed0a5fd4d1b2b20adf12d97243",
    },
    {
        "key": "yunet_mit",
        "repo_id": "opencv/face_detection_yunet",
        "filename": "face_detection_yunet_2023mar.onnx",
        "local_filename": "face_detection_yunet_2023mar.onnx",
        "license": "MIT",
        "revision": "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310",
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    },
)

# Commercial-clean (MIT) Practical-RIFE v4.25 weights synced under /cache/models/vfi/rife_v4_25/
RIFE_V425_DEFAULT_MODEL: dict[str, str] = {
    "key": "rife_v4_25_ifnet",
    "repo_id": "Upsampler/rife-4-25",
    "revision": "f0fcc3b4c1d3a536baef3b496a235b7128a497c6",
    "sha256": "6615790efd627772917205db291f51cd392528a157ecbb2ecaeec3bff8eb6de2",
    "filename": "flownet.pkl",
    "local_filename": "flownet.pkl",
    "subdir": "vfi/rife_v4_25",
    "architecture": "IFNet_HDv3",
    "version": "rife_v4.25",
    "license": "MIT",
}



def format_cinema_finish_log_label(
    cinema_finish_preset: str,
    cinema_finish_overrides: dict[str, Any] | None = None,
    cinema_finish_profile_name: str | None = None,
) -> str:
    """Format explicit Cinema Finish profile label for GPU worker telemetry logs."""
    ov_count = len(cinema_finish_overrides) if isinstance(cinema_finish_overrides, dict) else 0
    profile = str(cinema_finish_profile_name or "").strip()
    if profile and profile != cinema_finish_preset:
        return (
            f"cinema_finish={profile!r} "
            f"(base={cinema_finish_preset!r}, overrides={ov_count})"
        )
    return f"cinema_finish={cinema_finish_preset!r} (overrides={ov_count})"


def _save_mega_cache_incremental(
    backend: SeedVR2InferenceBackend,
    phase: Literal["encode", "decode"],
    commit_cb: Callable[[], None] | None,
) -> bool:
    """Persist the Mega-Cache right after VAEEncode/VAEDecode so interrupted cold runs keep it."""
    accel = getattr(backend, "vae_accelerator", None)
    if accel is None or not hasattr(accel, "save_mega_cache"):
        return False
    try:
        saved = bool(accel.save_mega_cache(phase=phase, commit_cb=commit_cb))
    except Exception as exc:
        print(f"[MegaCache] Error de guardado tras {phase}: {type(exc).__name__}", flush=True)
        return False
    print(f"[MegaCache] Guardado tras {phase}: {saved}", flush=True)
    return saved


def validate_model_license_policy(
    repo_id: str,
    *,
    license_id: str | None = None,
    url: str | None = None,
) -> None:
    """Block prohibited non-commercial or copyleft weights (CC-BY-NC, GPL-3.0, AGPL-3.0) per ADR-09."""
    raw_parts = [
        part.strip().lower()
        for part in (repo_id or "", license_id or "", url or "")
        if part and part.strip()
    ]
    joined = " ".join(raw_parts)
    haystack = joined.replace("_", "-").replace(" ", "-")
    for forbidden in LEGAL_LICENSE_BLACKLIST:
        if forbidden in haystack or forbidden in joined:
            raise ValueError(
                f"Bloqueo legal ADR-09: licencia/repositorio prohibido ({forbidden!r}) en "
                f"repo={repo_id!r}, license={license_id!r}. Usar solo pesos comerciales limpios "
                f"(Apache-2.0 / MIT, ej. {SPAN_DEFAULT_REPO_ID} {SPAN_DEFAULT_LICENSE})."
            )
    tokens = {tok for tok in re.split(r"[^a-z0-9.]+", joined) if tok}
    for tok in sorted(tokens & LEGAL_TOKEN_BLACKLIST):
        raise ValueError(
            f"Bloqueo legal ADR-09: licencia/modelo en lista negra ({tok!r}) en "
            f"repo={repo_id!r}, license={license_id!r}. Usar solo modelos Apache-2.0 / MIT."
        )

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
    tile_size_2x_hw: tuple[int, int] = (512, 752)
    tile_overlap_2x_hw: tuple[int, int] = (64, 64)
    reference_canvas_2x_hw: tuple[int, int] = (960, 1440)
    empirical_notes: str = ""


class ComfyUiLock(BaseModel):
    """Pinned ComfyUI repository state and required VAE AST symbols."""

    repo: str
    commit_sha: str
    vae_module_relpath: str
    required_vae_ast_symbols: list[str]


class RuntimeLock(BaseModel):
    """Pinned CUDA, PyTorch, comfy-kitchen, PyNvVideoCodec, TensorRT 10.15.1.29, and Modal runtime contract."""

    python_version: str
    cuda_version: str
    pytorch_index_url: str
    comfy_kitchen_spec: str
    pynvcodec_spec: str = "PyNvVideoCodec==2.2.4"
    tensorrt_spec: str = PINNED_TENSORRT_SPEC
    onnx_spec: str = "onnx>=1.16.0,<1.18.0"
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


def resolve_versions_lock_path(
    lock_path: Path | None = None,
    *,
    module_file: Path | None = None,
) -> Path:
    """Resolve ``versions.lock.json`` reliably both locally and inside Modal ``/root/modal_app.py``."""
    if lock_path is not None:
        return lock_path

    base_dir = (module_file or Path(__file__)).resolve().parent
    candidates = (
        base_dir / "versions.lock.json",
        base_dir / "core" / "vsr_cloud" / "versions.lock.json",
        Path(f"{APP_CODE_DIR}/versions.lock.json"),
        Path(f"{APP_CODE_DIR}/core/vsr_cloud/versions.lock.json"),
        Path("/root/core/vsr_cloud/versions.lock.json"),
        Path("/root/versions.lock.json"),
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    try:
        resource = importlib.resources.files("core.vsr_cloud").joinpath("versions.lock.json")
        if resource.is_file():
            return Path(str(resource))
    except Exception:
        pass

    return candidates[0]


def load_versions_lock(
    lock_path: Path | None = None,
    *,
    module_file: Path | None = None,
) -> VersionsLock:
    """Load and validate ``versions.lock.json`` using multi-path + importlib.resources fallback."""
    if lock_path is not None:
        data = json.loads(lock_path.read_text(encoding="utf-8"))
        return VersionsLock.model_validate(data)

    resolved = resolve_versions_lock_path(None, module_file=module_file)
    if resolved.is_file():
        data = json.loads(resolved.read_text(encoding="utf-8"))
        return VersionsLock.model_validate(data)

    # Final fallback reading directly from package resources (e.g. zipped/mounted package)
    resource = importlib.resources.files("core.vsr_cloud").joinpath("versions.lock.json")
    data = json.loads(resource.read_text(encoding="utf-8"))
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
# Blackwell Silicon Guards, VAE Phase Config, Static 2x2 Tiling & Planners
# ---------------------------------------------------------------------------


def apply_blackwell_silicon_guards() -> str:
    """Apply mandatory ADR-01 silicon guards and return detected ``sm_XXX`` code.

    Enforces:
    - ``torch.set_grad_enabled(False)`` (never ``torch.inference_mode()``)
    - ``torch.backends.cudnn.benchmark = False``
    - ``allow_tf32 = True``, ``enable_flash_sdp(True)``, ``enable_mem_efficient_sdp(True)``
    """
    import torch

    torch.set_grad_enabled(False)
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch.backends, "cuda"):
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(True)
        if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
            torch.backends.cuda.enable_mem_efficient_sdp(True)

    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        return f"sm_{major}{minor}"
    return "sm_120"


def should_enable_vae_fp16_conv3d(
    phase: Literal["encode", "decode"],
    sm_arch: str,
    lock: VersionsLock | None = None,
) -> bool:
    """Determine whether ``comfy_kitchen.fp16_conv3d`` should be active for a VAE phase.

    - ``sm_120`` (RTX-PRO-6000): enabled consistently for both ``encode`` and ``decode``.
    - ``sm_100`` (B200): enabled for ``decode`` ONLY; disabled for ``encode`` (+23% regression).
    """
    cfg = lock or load_versions_lock()
    profile = cfg.silicon_profiles.get(sm_arch)
    if profile is None:
        return True if sm_arch == "sm_120" else phase == "decode"
    return profile.vae_encode_fp16_conv3d if phase == "encode" else profile.vae_decode_fp16_conv3d


def resolve_vae_slice_latents(sm_arch: str, lock: VersionsLock | None = None) -> int:
    """Return optimal ``SEEDVR2_MAX_SLICE_LATENTS`` for ``sm_arch`` (8 on sm_120, 12 on sm_100)."""
    cfg = lock or load_versions_lock()
    profile = cfg.silicon_profiles.get(sm_arch)
    if profile is not None:
        return int(profile.max_slice_latents)
    return 12 if sm_arch == "sm_100" else 8


_MISSING = object()


@contextlib.contextmanager
def configure_vae_phase(
    vae_module: Any,
    *,
    fp16_conv: bool,
    no_offload: bool,
    max_slice: int,
    gpu_storage: bool,
    mm_module: Any | None = None,
    vae_object: Any | None = None,
) -> Iterator[dict[str, Any]]:
    """Configure SeedVR2 VAE phase controls with guaranteed ``try/finally`` restoration.

    Enforces ComfyUI ``4c2b826d`` callable contracts:
    - ``vae_module._offload_caches_for`` is always a callable ``(frame_pixels) -> bool``.
    - ``vae_module._fp16_accumulate_wanted`` is always a callable ``(x) -> bool``.
    - ``mm_module.intermediate_device`` is always a callable ``() -> torch.device``.
    - ``vae_object.output_device`` is a ``torch.device`` attribute.
    - ``vae_module.SEEDVR2_MAX_SLICE_LATENTS`` and ``SEEDVR2_VAE_CACHE_QUANT_BYTES`` are patched
      directly on ``vae_module`` as ``int`` values.

    Never monkey-patches ``InflatedCausalConv3d.forward`` or bypasses ``CausalMemoryCache``.
    """
    import torch

    prev_fp16 = getattr(vae_module, "_fp16_accumulate_wanted", _MISSING)
    prev_offload = getattr(vae_module, "_offload_caches_for", _MISSING)
    prev_max_slice = getattr(vae_module, "SEEDVR2_MAX_SLICE_LATENTS", _MISSING)
    prev_cache_quant = getattr(vae_module, "SEEDVR2_VAE_CACHE_QUANT_BYTES", _MISSING)
    prev_slice_env = os.environ.get("SEEDVR2_MAX_SLICE_LATENTS")
    prev_quant_env = os.environ.get("SEEDVR2_VAE_CACHE_QUANT_BYTES")
    prev_inter_fn = (
        getattr(mm_module, "intermediate_device", _MISSING) if mm_module is not None else _MISSING
    )
    prev_out_dev = (
        getattr(vae_object, "output_device", _MISSING) if vae_object is not None else _MISSING
    )
    conv_type = getattr(vae_module, "InflatedCausalConv3d", None)
    saved_conv_limits: list[tuple[Any, Any]] = []

    gpu_dev = (
        (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
        if gpu_storage
        else None
    )
    ck_eligible = getattr(vae_module, "_ck_eligible", None)

    try:
        if fp16_conv:
            if callable(ck_eligible):
                vae_module._fp16_accumulate_wanted = lambda x, _ck=ck_eligible: bool(_ck(x))
            else:
                vae_module._fp16_accumulate_wanted = lambda _x: True
        else:
            vae_module._fp16_accumulate_wanted = lambda _x: False

        if no_offload:
            vae_module._offload_caches_for = lambda _frame_pixels: False
        elif not callable(prev_offload):
            vae_module._offload_caches_for = lambda _frame_pixels: True

        vae_module.SEEDVR2_MAX_SLICE_LATENTS = int(max_slice)
        os.environ["SEEDVR2_MAX_SLICE_LATENTS"] = str(int(max_slice))
        if no_offload:
            vae_module.SEEDVR2_VAE_CACHE_QUANT_BYTES = 1 << 60
            os.environ["SEEDVR2_VAE_CACHE_QUANT_BYTES"] = str(1 << 60)
        if gpu_dev is not None:
            if mm_module is not None:
                mm_module.intermediate_device = lambda _d=gpu_dev: _d
            if vae_object is not None:
                vae_object.output_device = gpu_dev
            # ADR-10 Phase A: suppress internal 3D conv sub-splitting on 96 GB Blackwell (SeedVR#54)
            root_mod = getattr(vae_object, "first_stage_model", vae_object) if vae_object is not None else None
            modules_fn = getattr(root_mod, "modules", None) if root_mod is not None else None
            if callable(modules_fn):
                for mod in modules_fn():
                    if isinstance(conv_type, type) and isinstance(mod, conv_type):
                        saved_conv_limits.append((mod, mod.memory_limit))
                        mod.memory_limit = float("inf")
        yield {
            "fp16_conv": bool(fp16_conv),
            "no_offload": bool(no_offload),
            "max_slice": int(max_slice),
            "gpu_storage": bool(gpu_storage),
            "cache_quant_bytes": int(getattr(vae_module, "SEEDVR2_VAE_CACHE_QUANT_BYTES", 0)),
            "vae_conv_max_mem_patched": len(saved_conv_limits),
        }
    finally:
        for mod, orig_limit in saved_conv_limits:
            mod.memory_limit = orig_limit
        if prev_fp16 is _MISSING:
            with contextlib.suppress(AttributeError):
                delattr(vae_module, "_fp16_accumulate_wanted")
        else:
            vae_module._fp16_accumulate_wanted = prev_fp16

        if prev_offload is _MISSING:
            with contextlib.suppress(AttributeError):
                delattr(vae_module, "_offload_caches_for")
        else:
            vae_module._offload_caches_for = prev_offload

        if prev_max_slice is _MISSING:
            with contextlib.suppress(AttributeError):
                delattr(vae_module, "SEEDVR2_MAX_SLICE_LATENTS")
        else:
            vae_module.SEEDVR2_MAX_SLICE_LATENTS = prev_max_slice

        if prev_cache_quant is _MISSING:
            with contextlib.suppress(AttributeError):
                delattr(vae_module, "SEEDVR2_VAE_CACHE_QUANT_BYTES")
        else:
            vae_module.SEEDVR2_VAE_CACHE_QUANT_BYTES = prev_cache_quant

        if prev_slice_env is None:
            os.environ.pop("SEEDVR2_MAX_SLICE_LATENTS", None)
        else:
            os.environ["SEEDVR2_MAX_SLICE_LATENTS"] = prev_slice_env
        if prev_quant_env is None:
            os.environ.pop("SEEDVR2_VAE_CACHE_QUANT_BYTES", None)
        else:
            os.environ["SEEDVR2_VAE_CACHE_QUANT_BYTES"] = prev_quant_env
        if gpu_dev is not None and mm_module is not None:
            if prev_inter_fn is _MISSING:
                del mm_module.intermediate_device
            else:
                mm_module.intermediate_device = prev_inter_fn
        if gpu_dev is not None and vae_object is not None:
            if prev_out_dev is _MISSING:
                del vae_object.output_device
            else:
                vae_object.output_device = prev_out_dev


@contextlib.contextmanager
def override_static_2x2_tiled_vae(
    vae_module: Any,
    *,
    tile_size_hw: tuple[int, int],
    tile_overlap_hw: tuple[int, int],
) -> Iterator[tuple[tuple[int, int], tuple[int, int]]]:
    """Force static rectangular ``2x2`` ``(H, W)`` pixel tile size/overlap on ``vae_module.tiled_vae``.

    ComfyUI ``comfy/ldm/seedvr/vae.py:96`` expects ``tile_size=(tile_h, tile_w)`` and
    ``tile_overlap=(ov_h, ov_w)`` in ``(H, W)`` pixel units for both ``encode=True`` and
    ``encode=False`` (dividing internally by ``sf_s=8`` on decode).
    """
    fixed_size = (int(tile_size_hw[0]), int(tile_size_hw[1]))
    fixed_overlap = (int(tile_overlap_hw[0]), int(tile_overlap_hw[1]))
    orig_tiled_vae = getattr(vae_module, "tiled_vae", _MISSING)
    if not callable(orig_tiled_vae):
        yield fixed_size, fixed_overlap
        return

    def _static_2x2_tiled_vae(
        x: Any,
        vae_model: Any,
        tile_size: tuple[int, int] = (512, 512),
        tile_overlap: tuple[int, int] = (64, 64),
        encode: bool = True,
    ) -> Any:
        return orig_tiled_vae(
            x,
            vae_model,
            tile_size=fixed_size,
            tile_overlap=fixed_overlap,
            encode=encode,
        )

    vae_module.tiled_vae = _static_2x2_tiled_vae
    try:
        yield fixed_size, fixed_overlap
    finally:
        vae_module.tiled_vae = orig_tiled_vae


@contextlib.contextmanager
def vae_phase_guard(
    vae_module: Any,
    *,
    phase: Literal["encode", "decode"],
    sm_arch: str,
    lock: VersionsLock | None = None,
    mm_module: Any | None = None,
    vae_object: Any | None = None,
) -> Iterator[bool]:
    """Convenience phase guard wrapping ``configure_vae_phase`` for ``encode``/``decode``."""
    cfg = lock or load_versions_lock()
    want_fp16 = should_enable_vae_fp16_conv3d(phase, sm_arch, cfg)
    slice_latents = resolve_vae_slice_latents(sm_arch, cfg)
    with configure_vae_phase(
        vae_module,
        fp16_conv=want_fp16,
        no_offload=True,
        max_slice=slice_latents,
        gpu_storage=True,
        mm_module=mm_module,
        vae_object=vae_object,
    ):
        yield want_fp16


def link_cache_models(
    cache_mount: Path = Path(CACHE_MOUNT),
    comfy_dir: Path = Path(COMFYUI_DIR),
    lock: VersionsLock | None = None,
) -> dict[str, str]:
    """Symlink ``/cache/models/{diffusion_models,vae}`` into ``/app/comfy/models/``.

    Also supports fallback symlinking if weights reside directly under ``cache_mount``.
    """
    cfg = lock or load_versions_lock()
    models_root = comfy_dir / "models"
    models_root.mkdir(parents=True, exist_ok=True)
    linked: dict[str, str] = {}

    subdir_map = {
        "diffusion_models": str(cfg.models["dit"]["filename"]),
        "vae": str(cfg.models["vae"]["filename"]),
    }

    for subdir, filename in subdir_map.items():
        src_dir = cache_mount / "models" / subdir
        dst_dir = models_root / subdir
        if src_dir.is_dir():
            if dst_dir.is_symlink() or dst_dir.is_file():
                dst_dir.unlink()
            elif dst_dir.is_dir():
                shutil.rmtree(dst_dir)
            os.symlink(src_dir, dst_dir)
            linked[subdir] = str(src_dir)
        else:
            dst_dir.mkdir(parents=True, exist_ok=True)
            for candidate in (
                cache_mount / filename,
                cache_mount / "seedvr2" / filename,
            ):
                if candidate.is_file():
                    dst_file = dst_dir / filename
                    if dst_file.is_symlink() or dst_file.exists():
                        dst_file.unlink()
                    os.symlink(candidate, dst_file)
                    linked[subdir] = str(candidate)
                    break
    return linked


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

    y_starts = [0, max(0, canvas_h - tile_h)]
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


def resolve_static_2x2_tiles_for_canvas(canvas_h: int, canvas_w: int) -> list[TileBox]:
    """Resolve static 2x2 tile grid (640x960 on 1200x1808, 512x752 on 960x1440, scaled mod-64 otherwise)."""
    if canvas_h == 1200 and canvas_w == 1808:
        return compute_static_2x2_tile_grid(1200, 1808, 640, 960, 80, 112)
    if canvas_h == 960 and canvas_w == 1440:
        return compute_static_2x2_tile_grid(960, 1440, 512, 752, 64, 64)
    if canvas_h >= 640 and canvas_w >= 960 and canvas_h <= 1280 and canvas_w <= 1920:
        return compute_static_2x2_tile_grid(canvas_h, canvas_w, 640, 960, 80, 112)
    tile_h = min(canvas_h, max(64, ((canvas_h // 2 + 64 + 63) // 64) * 64))
    tile_w = min(canvas_w, max(64, ((canvas_w // 2 + 64 + 63) // 64) * 64))
    ov_h = min(tile_h // 4, max(16, 2 * tile_h - canvas_h))
    ov_w = min(tile_w // 4, max(16, 2 * tile_w - canvas_w))
    return compute_static_2x2_tile_grid(canvas_h, canvas_w, tile_h, tile_w, ov_h, ov_w)


def resolve_static_2x2_tile_params(
    tiles: Sequence[TileBox],
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Derive exact ``(tile_size_hw, tile_overlap_hw)`` in ``(H, W)`` pixel units for ``tiled_vae``.

    For ``(1200, 1808)`` returns ``((640, 960), (80, 112))``; for ``2.0x`` ``(960, 1440)``
    returns ``((512, 752), (64, 64))`` so encode & decode share 1 static tile shape.
    """
    if not tiles:
        raise ValueError("At least one TileBox is required to compute static 2x2 tile parameters.")
    tile_h = int(tiles[0].height)
    tile_w = int(tiles[0].width)
    canvas_h = max(int(t.y1) for t in tiles)
    canvas_w = max(int(t.x1) for t in tiles)
    if (canvas_h, canvas_w) == (1200, 1808) and (tile_h, tile_w) == (640, 960):
        return (640, 960), (80, 112)
    if (canvas_h, canvas_w) == (960, 1440) and (tile_h, tile_w) == (512, 752):
        return (512, 752), (64, 64)
    ov_h = (2 * tile_h - canvas_h) if canvas_h > tile_h else min(tile_h // 4, 64)
    ov_w = (2 * tile_w - canvas_w) if canvas_w > tile_w else min(tile_w // 4, 64)
    ov_h = max(0, min(ov_h, max(0, tile_h - 8)))
    ov_w = max(0, min(ov_w, max(0, tile_w - 8)))
    return (tile_h, tile_w), (ov_h, ov_w)


def normalize_decoded_frames_4d(decoded: Tensor) -> Tensor:
    """Normalize ``VAEDecodeTiled`` output from 5D ``[B, T, H, W, C]`` or 4D ``[T, H, W, C]`` to 4D."""
    if decoded.ndim == 5:
        return decoded.reshape(-1, decoded.shape[-3], decoded.shape[-2], decoded.shape[-1])
    if decoded.ndim == 4:
        return decoded
    raise ValueError(
        f"Expected 4D or 5D decoded frame tensor from VAEDecodeTiled, got shape {tuple(decoded.shape)}."
    )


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
    if useful_frames <= 0:
        raise ValueError("useful_frames must be positive.")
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
    if window_frames < 1 or (window_frames - 1) % 4:
        raise ValueError("window_frames must be positive and obey 4n+1.")
    if not 0 <= overlap_latents < (window_frames - 1) // 4 + 1:
        raise ValueError("overlap_latents must be smaller than the window.")
    if chunk_frames < 1 or (chunk_frames - 1) % 4 != 0:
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
# Tensor Utilities: Reflection Pad mod-16, FP32 Latent Crossfade, Visual Gate
# ---------------------------------------------------------------------------


def safe_reflection_pad_mod16(frames_thwc: Tensor) -> tuple[Tensor, int, int]:
    """Reflect-pad THWC tensor spatial dimensions to multiples of 16 (ADR-01)."""
    import torch.nn.functional as F

    _, height, width, _ = frames_thwc.shape
    pad_h = (16 - (height % 16)) % 16
    pad_w = (16 - (width % 16)) % 16
    if pad_h == 0 and pad_w == 0:
        return frames_thwc, 0, 0

    nchw = frames_thwc.permute(0, 3, 1, 2)
    mode = "reflect" if (pad_h < height and pad_w < width) else "replicate"
    padded = F.pad(nchw, (0, pad_w, 0, pad_h), mode=mode)
    return padded.permute(0, 2, 3, 1).contiguous(), pad_h, pad_w


def causal_slice8_target_length(num_frames: int, *, slice_latents: int = 8) -> int:
    """Return exact aligned causal frame count ``29 + 32*(S-1)`` (for ``slice_latents=8``) >= ``num_frames``."""
    n = int(num_frames)
    if n <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}.")
    if slice_latents < 1:
        raise ValueError("slice_latents must be positive.")
    step = 4 * int(slice_latents)  # 32 for slice=8
    base = step - 3                # 29 for slice=8
    if n <= base:
        return base
    rem = (n - base) % step
    return n if rem == 0 else n + (step - rem)


def pad_frames_to_causal_slice8(
    frames: Tensor,
    *,
    slice_latents: int = 8,
) -> tuple[Tensor, int]:
    """ADR-10 Phase A: pad temporal axis (dim 0) to exact ``29 + 32*(S-1)`` by tail-frame replication.

    Returns ``(padded_frames, original_frame_count)`` so callers can crop back cleanly
    with ``crop_frames_from_causal_slice8(decoded, original_frame_count)``.
    """
    import torch

    with torch.no_grad():
        orig_n = int(frames.shape[0])
        target_n = causal_slice8_target_length(orig_n, slice_latents=slice_latents)
        pad_n = target_n - orig_n
        if pad_n <= 0:
            return frames, orig_n
        tail = frames[-1:].expand(pad_n, *frames.shape[1:])
        return torch.cat((frames, tail), dim=0).contiguous(), orig_n


def crop_frames_from_causal_slice8(frames: Tensor, original_count: int) -> Tensor:
    """Crop decoded sequence back to exact ``original_count`` frames after ``pad_frames_to_causal_slice8``."""
    orig = int(original_count)
    if orig <= 0 or orig > int(frames.shape[0]):
        raise ValueError(
            f"Cannot crop {orig} frames from tensor of length {int(frames.shape[0])}."
        )
    return frames[:orig]


def blend_latent_windows_fp32(
    windows: Sequence[tuple[DitPassSpec, Tensor]],
    total_latents: int,
    *,
    overlap_latents: int = DIT_OVERLAP_LATENTS,
) -> Tensor:
    """Stitch overlapping DiT latent windows ``(B, C, T_lat, H_lat, W_lat)`` with linear FP32 blend."""
    import torch

    if not windows:
        raise ValueError("At least one DiT latent window is required.")
    if len(windows) == 1:
        return windows[0][1].to(dtype=torch.float32)

    first = windows[0][1]
    batch, channels, _, lat_h, lat_w = first.shape
    acc = torch.zeros((batch, channels, total_latents, lat_h, lat_w), dtype=torch.float32, device=first.device)
    weights = torch.zeros((1, 1, total_latents, 1, 1), dtype=torch.float32, device=first.device)

    for idx, (spec, lat) in enumerate(windows):
        seg_len = spec.latent_end - spec.latent_start
        w = torch.ones((seg_len,), dtype=torch.float32, device=first.device)
        if idx > 0 and overlap_latents > 0:
            ov = min(overlap_latents, seg_len)
            ramp_in = torch.linspace(1.0 / (ov + 1), ov / (ov + 1), ov, dtype=torch.float32, device=first.device)
            w[:ov] = ramp_in
        if idx < len(windows) - 1 and overlap_latents > 0:
            ov = min(overlap_latents, seg_len)
            ramp_out = torch.linspace(ov / (ov + 1), 1.0 / (ov + 1), ov, dtype=torch.float32, device=first.device)
            w[-ov:] = torch.minimum(w[-ov:], ramp_out)

        w_view = w.view(1, 1, seg_len, 1, 1)
        acc[:, :, spec.latent_start : spec.latent_end] += lat.to(dtype=torch.float32) * w_view
        weights[:, :, spec.latent_start : spec.latent_end] += w_view

    return acc / weights.clamp_min(1e-6)


class VisualSanityReport(BaseModel):
    """Anti-black / anti-NaN visual sanity gate report (Issue #17014 protection)."""

    passed: bool
    sampled_frames: int
    finite_ratio: float
    mean_luma: float
    std_luma: float
    reason: str = ""


class VisualSanityGateError(RuntimeError):
    """Raised when decoded frames fail the anti-black / anti-NaN sanity gate."""

    def __init__(self, report: VisualSanityReport) -> None:
        self.report = report
        super().__init__(report.reason or "Compuerta visual anti-negro/anti-NaN rechazada.")


def verify_visual_sanity_gate(
    frames_thwc: Tensor,
    *,
    sample_count: int = 24,
    min_finite_ratio: float = 0.9999,
    min_mean: float = 0.008,
    min_std: float = 0.004,
) -> VisualSanityReport:
    """Sample up to 24 evenly spaced frames and reject NaN/Inf or black-screen outputs."""
    import torch

    with torch.no_grad():
        total_frames = int(frames_thwc.shape[0])
        if total_frames <= 0:
            rep = VisualSanityReport(
                passed=False,
                sampled_frames=0,
                finite_ratio=0.0,
                mean_luma=0.0,
                std_luma=0.0,
                reason="Tensor sin cuadros para compuerta visual.",
            )
            raise VisualSanityGateError(rep)

        k = min(sample_count, total_frames)
        indices = torch.linspace(0, total_frames - 1, steps=k).round().long().unique()
        sampled = frames_thwc[indices].to(dtype=torch.float32)

        finite_mask = torch.isfinite(sampled)
        finite_ratio = float(finite_mask.float().mean().item())
        if finite_mask.any():
            finite_vals = sampled[finite_mask]
            mean_val = float(finite_vals.mean().item())
            std_val = float(finite_vals.std(unbiased=False).item())
        else:
            mean_val = 0.0
            std_val = 0.0

        failures: list[str] = []
        if finite_ratio < min_finite_ratio:
            failures.append(f"finite={finite_ratio:.6f} < {min_finite_ratio}")
        if mean_val < min_mean:
            failures.append(f"mean={mean_val:.6f} < {min_mean}")
        if std_val < min_std:
            failures.append(f"std={std_val:.6f} < {min_std}")

        report = VisualSanityReport(
            passed=(len(failures) == 0),
            sampled_frames=int(indices.numel()),
            finite_ratio=round(finite_ratio, 6),
            mean_luma=round(mean_val, 6),
            std_luma=round(std_val, 6),
            reason="; ".join(failures),
        )
        if not report.passed:
            raise VisualSanityGateError(report)
        return report


class HostMemoryTracker:
    """Tracks peak process RSS in GiB via ``psutil`` and peak CUDA VRAM in GB."""

    def __init__(self) -> None:
        self._proc = psutil.Process(os.getpid())
        self.peak_host_ram_gib: float = 0.0
        self.sample()

    def sample(self) -> float:
        rss_gib = self._proc.memory_info().rss / float(1024**3)
        if rss_gib > self.peak_host_ram_gib:
            self.peak_host_ram_gib = rss_gib
        return self.peak_host_ram_gib

    def peak_vram_gb(self) -> float:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / float(1024**3), 4)
        return 0.0


# ---------------------------------------------------------------------------
# Pure FFmpeg & FFprobe Helpers (ADR-02 / ADR-03 / ADR-05)
# ---------------------------------------------------------------------------


def format_rational_fps(fps: Fraction) -> str:
    """Format exact rational frame rate as ``num/den`` string."""
    return f"{fps.numerator}/{fps.denominator}"


def probe_video_stream_metadata(video_path: Path, *, concat: bool = False) -> dict[str, Any]:
    """Probe resolution, SAR/DAR, FPS, duration, and packet count using ``ffprobe -count_packets``."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            *(["-f", "concat", "-safe", "0", "-read_intervals", "%+#1"] if concat else ["-count_packets"]),
            "-show_entries",
            "stream=nb_read_packets,width,height,sample_aspect_ratio,display_aspect_ratio,r_frame_rate,pix_fmt,codec_name,duration:format=duration",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        **hidden_subprocess_kwargs(),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {video_path}: {proc.stderr.strip()}")
    payload = json.loads(proc.stdout or "{}")
    streams = payload.get("streams", [])
    if not streams:
        raise RuntimeError(f"No video stream found in {video_path}")
    s = streams[0]
    fmt = payload.get("format", {})
    sar = str(s.get("sample_aspect_ratio") or "1:1")
    if sar in ("0:1", "N/A", ""):
        sar = "1:1"
    dar = str(s.get("display_aspect_ratio") or "")
    if not _parse_ratio_fraction(dar) and s.get("width") and s.get("height"):
        _, dar = resolve_output_sar_dar(int(s["width"]), int(s["height"]), sar=sar)
    r_fps_str = str(s.get("r_frame_rate") or "30000/1001")
    nb_packets = int(s.get("nb_read_packets") or 0) if not concat else 0
    duration_s = 0.0
    for candidate in (s.get("duration"), fmt.get("duration")):
        if candidate is not None and str(candidate) not in ("", "N/A"):
            with contextlib.suppress(ValueError, TypeError):
                val = float(candidate)
                if val > 0:
                    duration_s = val
                    break
    if duration_s <= 0.0 and nb_packets > 0:
        with contextlib.suppress(ValueError, ZeroDivisionError):
            fps_f = float(Fraction(r_fps_str))
            if fps_f > 0:
                duration_s = nb_packets / fps_f
    return {
        "width": int(s.get("width") or 0),
        "height": int(s.get("height") or 0),
        "nb_read_packets": nb_packets,
        "sar": sar,
        "dar": dar,
        "r_frame_rate": r_fps_str,
        "pix_fmt": str(s.get("pix_fmt") or "unknown"),
        "codec_name": str(s.get("codec_name") or "").lower(),
        "duration_s": round(duration_s, 6),
    }


def count_video_packets(video_path: Path) -> int:
    """Return exact decoded packet count from ``ffprobe -count_packets``."""
    return int(probe_video_stream_metadata(video_path)["nb_read_packets"])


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
        "-f",
        "wav",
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


def build_stage1_segment_mkv_cmd(
    input_path: str,
    output_mkv_path: str,
    chunk: ChunkSpec,
    *,
    fps: Fraction = NTSC_2997,
) -> list[str]:
    """Extract a lossless 10-bit ``.mkv`` chunk with exact ``prepend``, real overlap, and ``4n+1``."""
    fps_str = format_rational_fps(fps)
    filters: list[str] = [
        f"fps={fps_str}",
        f"trim=start_frame={chunk.read_start}:end_frame={chunk.read_end}",
        "setpts=PTS-STARTPTS",
    ]
    if chunk.prepend_repeat > 0 or chunk.append_repeat > 0:
        filters.append(
            f"tpad=start={chunk.prepend_repeat}:start_mode=clone:"
            f"stop={chunk.append_repeat}:stop_mode=clone"
        )
        # Re-stamp monotonic CFR timestamps AFTER tpad so older FFmpeg builds
        # (e.g. Debian Bookworm FFmpeg 5.1) never drop prepended start clones.
        filters.append(f"setpts=N/({fps_str})/TB")
    return [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "2",
        "-i",
        input_path,
        "-vf",
        ",".join(filters),
        "-fps_mode",
        "passthrough",
        "-an",
        "-c:v",
        "ffv1",
        "-level",
        "3",
        "-pix_fmt",
        "yuv420p10le",
        "-f",
        "matroska",
        output_mkv_path,
    ]


def _parse_ratio_fraction(raw: str | None) -> Fraction | None:
    """Parse ``num:den`` or ``num/den`` positive aspect ratio into a reduced ``Fraction``."""
    if not raw:
        return None
    cleaned = str(raw).strip()
    if cleaned in ("", "N/A", "0:1", "0/1", "0:0", "0/0"):
        return None
    norm = cleaned.replace(":", "/")
    if "/" in norm:
        parts = norm.split("/", 1)
        try:
            num, den = int(parts[0]), int(parts[1])
            if num > 0 and den > 0:
                return Fraction(num, den)
        except ValueError:
            return None
    return None


def resolve_output_sar_dar(
    target_w: int,
    target_h: int,
    *,
    sar: str | None = None,
    dar: str | None = None,
    source_sar: str | None = None,
    source_dar: str | None = None,
) -> tuple[str, str]:
    """Resolve coherent ``(sar, dar)`` for a ``target_w x target_h`` Master canvas.

    - Prefers explicit non-1:1 ``sar`` or ``source_sar`` when available;
    - When ``dar`` / ``source_dar`` is declared, computes the exact output ``SAR`` satisfying
      ``(target_w / target_h) * SAR == DAR`` so ``ffprobe`` reports the exact original ``DAR``
      on ``1800x1200`` (e.g. DVD NTSC ``720x480`` 4:3 -> ``SAR=8:9, DAR=4:3``).
    - Falls back cleanly to ``("1:1", reduced(target_w:target_h))`` when undeclared.
    """
    canvas_ratio = Fraction(max(1, int(target_w)), max(1, int(target_h)))
    declared_dar = _parse_ratio_fraction(dar) or _parse_ratio_fraction(source_dar)
    if declared_dar is None:
        output_sar = _parse_ratio_fraction(sar) or _parse_ratio_fraction(source_sar) or Fraction(1)
        declared_dar = canvas_ratio * output_sar
    else:
        output_sar = declared_dar / canvas_ratio
    return (
        f"{output_sar.numerator}:{output_sar.denominator}",
        f"{declared_dar.numerator}:{declared_dar.denominator}",
    )


def _normalize_aspect_rational(raw: str | None, default: str = "1/1") -> str:
    """Normalize ``num:den`` or ``num/den`` aspect ratio string to ``num/den``."""
    if not raw:
        return default
    cleaned = str(raw).strip()
    if cleaned in ("", "N/A", "0:1", "0/1"):
        return default
    norm = cleaned.replace(":", "/")
    if "/" in norm:
        parts = norm.split("/", 1)
        try:
            num, den = int(parts[0]), int(parts[1])
            if num > 0 and den > 0:
                return f"{num}/{den}"
        except ValueError:
            pass
    return default


def build_hevc_bt709_metadata_bsf(sar: str = "1:1") -> str:
    """Build FFmpeg ``hevc_metadata`` BSF enforcing BT.709 1-1-1 tv and optional non-1:1 SAR."""
    base = (
        "hevc_metadata=colour_primaries=1:transfer_characteristics=1:"
        "matrix_coefficients=1:video_full_range_flag=0"
    )
    sar_rat = _normalize_aspect_rational(sar, default="1/1")
    if sar_rat != "1/1":
        return f"{base}:sample_aspect_ratio={sar_rat}"
    return base


def build_stage2_nvenc_cmd(
    output_path: str,
    *,
    width: int,
    height: int,
    fps: Fraction = NTSC_2997,
    sar: str = "1:1",
    dar: str | None = None,
    preset: str = "p4",
) -> list[str]:
    """Build empirically verified Stage 2 ``hevc_nvenc`` Main10 ``p010le`` intermediate cmd.

    Enforces all 3 mandatory BT.709 1-1-1 tv bitstream/container layers:
    1. Output color flags (``-color_primaries/trc/colorspace bt709 -color_range tv``)
    2. ``-bsf:v hevc_metadata=...`` (with optional ``sample_aspect_ratio``)
    3. ``-movflags +write_colr+faststart``
    """
    sar, dar = resolve_output_sar_dar(width, height, sar=sar, dar=dar)
    sar_rat = _normalize_aspect_rational(sar, default="1/1")
    vf = (
        f"setsar={sar_rat}:max=65535,"
        "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
    )
    cmd = [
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
        "-vf",
        vf,
        "-c:v",
        "hevc_nvenc",
        "-profile:v",
        "main10",
        "-pix_fmt",
        "p010le",
        "-preset",
        str(preset or "p4"),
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
        "-bsf:v",
        build_hevc_bt709_metadata_bsf(sar),
    ]
    if Path(output_path).suffix.lower() == ".mp4":
        cmd.extend(["-movflags", "+write_colr+faststart"])
    clean_dar = _normalize_aspect_rational(dar, default="")
    if clean_dar:
        cmd.extend(["-aspect", clean_dar.replace("/", ":")])
    cmd.append(output_path)
    return cmd


def _stream_stage2_nvenc(
    output: Path,
    rest_ext: Tensor,
    ref_ext: Tensor,
    *,
    fps: Fraction,
    trim_left: int = 0,
    trim_right: int = 0,
    cinema_finish_preset: str = "Archival Puro (Bypass 100%)",
    cinema_finish_overrides: dict[str, Any] | None = None,
    cinema_finish_profile_name: str | None = None,
    frame_index_offset: int = 0,
    sar: str = "1:1",
    dar: str | None = None,
    nvcodec_probe: NvCodecProbeResult | None = None,
    enable_rife: bool = False,
    vfi_decisions_path: Path | None = None,
    use_rife_right_overlap: bool = False,
    closing_telemetry_out: dict[str, Any] | None = None,
) -> Lane3EncodeReport:
    """Stream up to 8 P010LE frames at a time through Lane 3 (PyNvVideoCodec or double-buffered NVENC p6).

    Strictly enforces ADR-02 / ADR-09 closing order:
    ``SmartCinema Color/3D/SPAN -> RIFE v4.25 (59.94 fps if enabled) -> 35mm Grain -> Bayer 8x8 -> P010LE``.
    """
    import torch

    from core.color_and_vfi.oklab_p010 import (
        iter_oklab_matched_rgb,
        iter_oklab_p010le,
        rgb_fp32_to_p010le_gpu,
    )
    from core.color_and_vfi.smart_cinema import (
        SmartCinemaPipeline,
        resolve_smart_cinema_config,
    )
    from core.color_and_vfi.vfi_rife import (
        ClosingChainTrace,
        iter_closing_chain_p010le,
    )

    if rest_ext.dtype != torch.float16 or ref_ext.dtype != torch.float16:
        raise ValueError("Stage 2 requires FP16 restored frames and reference frames.")
    if rest_ext.shape != ref_ext.shape:
        raise ValueError(
            f"Stage 2 shape mismatch: rest_ext={tuple(rest_ext.shape)} != ref_ext={tuple(ref_ext.shape)}."
        )
    finish_cfg = resolve_smart_cinema_config(cinema_finish_preset, cinema_finish_overrides)
    init_fallback_reasons: list[str] = []
    smart_pipeline: Any = None
    if not finish_cfg.bypass:
        try:
            smart_pipeline = SmartCinemaPipeline(finish_cfg)
        except Exception as exc:
            tb = traceback.format_exc()
            reason = f"[SmartCinemaInit] {type(exc).__name__}: {exc}\n{tb}".strip()
            init_fallback_reasons.append(reason)
            print(
                f"[ADR-09 SHIELD] Error inicializando SmartCinemaPipeline ({finish_cfg.intelligence_level}); "
                f"degradando a Nivel 1 Analitico sin perder SeedVR2: {type(exc).__name__}: {exc}\n{tb}",
                flush=True,
            )
            if torch.cuda.is_available():
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()
            try:
                degraded_cfg = replace(
                    finish_cfg,
                    intelligence_level="analytic_v1" if finish_cfg.intelligence_level != "off" else "off",
                    enable_neural_detail=False,
                )
                finish_cfg = degraded_cfg
                smart_pipeline = SmartCinemaPipeline(degraded_cfg)
                smart_pipeline.telemetry["finishing_fallback_reason"] = reason
            except Exception as exc2:
                tb2 = traceback.format_exc()
                reason2 = f"[SmartCinemaAnalyticInit] {type(exc2).__name__}: {exc2}\n{tb2}".strip()
                init_fallback_reasons.append(reason2)
                print(
                    f"[ADR-09 SHIELD] Error en fallback Nivel 1 Analitico; degradando a bypass Oklab 10-bit: "
                    f"{type(exc2).__name__}: {exc2}\n{tb2}",
                    flush=True,
                )
                finish_cfg = replace(finish_cfg, bypass=True, intelligence_level="off", enable_neural_detail=False)
                smart_pipeline = None
    if smart_pipeline is not None:
        if smart_pipeline.telemetry.get("span_fallback_reason"):
            print(f"[ADR-09] {smart_pipeline.telemetry['span_fallback_reason']}", flush=True)
        if smart_pipeline.telemetry.get("neural_3d_fallback_reason"):
            print(f"[ADR-09-3D] {smart_pipeline.telemetry['neural_3d_fallback_reason']}", flush=True)

    _, height, width, _ = rest_ext.shape
    effective_fps = 2 * fps if enable_rife else fps
    trace = ClosingChainTrace(enable_rife=bool(enable_rife))

    def _p010_batch_generator() -> Iterator[Any]:
        if (finish_cfg.bypass or smart_pipeline is None) and not enable_rife:
            yield from iter_oklab_p010le(
                rest_ext, ref_ext, trim_left=trim_left, trim_right=trim_right
            )
            return

        # Consume 1 real overlap frame on each border when available for
        # seamless 3-tap temporal HP damping across Stage 2 segment seams.
        left_ctx = 1 if (not finish_cfg.bypass and trim_left >= 1) else 0
        rife_lookahead = enable_rife and use_rife_right_overlap and trim_right > 0
        right_ctx = int(trim_right > 0 and (not finish_cfg.bypass or rife_lookahead))
        matched_stream = iter_oklab_matched_rgb(
            rest_ext,
            ref_ext,
            trim_left=trim_left - left_ctx,
            trim_right=trim_right - right_ctx,
            batch_frames=finish_cfg.batch_size,
        )
        if enable_rife:
            yield from iter_closing_chain_p010le(
                matched_stream,
                finish_cfg,
                enable_rife=True,
                output_fps=effective_fps,
                channels_last=True,
                trim_left=left_ctx,
                trim_right=right_ctx,
                use_rife_right_overlap=rife_lookahead,
                frame_index_offset=frame_index_offset,
                smart_pipeline=smart_pipeline,
                vfi_decisions_path=vfi_decisions_path,
                trace=trace,
            )
            return

        assert smart_pipeline is not None
        finished_stream = smart_pipeline.iter_stream(
            matched_stream,
            channels_last=True,
            trim_left=left_ctx,
            trim_right=right_ctx,
            frame_index_offset=frame_index_offset,
        )
        for finished_rgb in finished_stream:
            yield rgb_fp32_to_p010le_gpu(finished_rgb, apply_dither=True)

    eff_sar, eff_dar = resolve_output_sar_dar(width, height, sar=sar, dar=dar)
    report = encode_p010_batches_lane3(
        _p010_batch_generator(),
        output_path=output,
        width=width,
        height=height,
        fps=effective_fps,
        sar=eff_sar,
        dar=eff_dar,
        probe=nvcodec_probe,
        nvenc_cmd_builder=build_stage2_nvenc_cmd,
        atomic_commit_fn=atomic_commit_file,
        preset=FALLBACK_NVENC_PRESET,
        hevc_metadata_bsf=build_hevc_bt709_metadata_bsf(eff_sar),
    )
    if closing_telemetry_out is not None:
        closing_telemetry_out["cinema_finish_profile_name"] = (
            str(cinema_finish_profile_name or "").strip() or cinema_finish_preset
        )
        closing_telemetry_out["cinema_finish_overrides_count"] = (
            len(cinema_finish_overrides) if isinstance(cinema_finish_overrides, dict) else 0
        )
        closing_telemetry_out["intelligence_level"] = finish_cfg.intelligence_level
        closing_telemetry_out["depth_backend"] = (
            smart_pipeline.telemetry.get("depth_backend", "analytic_v1")
            if smart_pipeline is not None
            else "off"
        )
        closing_telemetry_out["enable_rife"] = bool(enable_rife)
        closing_telemetry_out["closing_stage_order"] = list(trace.stage_order)
        fallback_parts: list[str] = list(init_fallback_reasons)
        for src_tel in (
            smart_pipeline.telemetry if smart_pipeline is not None else {},
            trace.telemetry,
        ):
            fb = str(src_tel.get("finishing_fallback_reason") or "").strip()
            if fb and fb not in fallback_parts:
                fallback_parts.append(fb)
        if fallback_parts:
            closing_telemetry_out["finishing_fallback_reason"] = "\n---\n".join(fallback_parts)
        if trace.vfi_manifest is not None:
            closing_telemetry_out["rife_fallback_reason"] = trace.vfi_manifest.fallback_reason
            closing_telemetry_out["vfi_summary"] = {
                "fps": trace.vfi_manifest.fps,
                "backend": trace.vfi_manifest.backend,
                "source_frames": trace.vfi_manifest.source_frames,
                "output_frames": trace.vfi_manifest.output_frames,
                "counts": dict(trace.vfi_manifest.counts),
            }
    smart_pipeline = None
    gc.collect()
    return report


def build_post_seedvr2_unpad_crop_filter(
    post_seedvr2_unpad: dict[str, int] | None,
) -> str | None:
    """Build exact FFmpeg ``crop`` filter removing sacrificable ADR-04 ``mirror_pad`` margins."""
    if not post_seedvr2_unpad:
        return None
    left = int(post_seedvr2_unpad.get("left", 0) or 0)
    right = int(post_seedvr2_unpad.get("right", 0) or 0)
    top = int(post_seedvr2_unpad.get("top", 0) or 0)
    bottom = int(post_seedvr2_unpad.get("bottom", 0) or 0)
    if left == 0 and right == 0 and top == 0 and bottom == 0:
        return None
    if any(v < 0 or v % 2 for v in (left, right, top, bottom)):
        raise ValueError(
            f"post_seedvr2_unpad exige margenes pares para 4:2:0 10-bit: {post_seedvr2_unpad!r}"
        )
    return f"crop=iw-{left + right}:ih-{top + bottom}:{left}:{top}"


def build_stage3_master_nvenc_cmd(
    input_concat_path: str,
    output_video_path: str,
    *,
    fps: Fraction = NTSC_2997,
    sar: str = "1:1",
    dar: str | None = None,
    post_seedvr2_unpad: dict[str, int] | None = None,
) -> list[str]:
    """Build empirically verified Stage 3 Master ``hevc_nvenc`` Main10 command (Hot RTX Seal).

    - 29.97p / 23.976p: ``45M`` (maxrate ``56M``, bufsize ``95M``)
    - 59.94p: ``60M`` (maxrate ``75M``, bufsize ``120M``)
    - Optional ADR-04 ``post_seedvr2_unpad`` exact ``crop`` before sealing (removes ``mirror_pad``).
    - Enforces all 3 mandatory BT.709 ``1-1-1 tv`` VUI + NCLC layers, exact cloned SAR/DAR
      (``setsar`` + ``hevc_metadata`` ``sample_aspect_ratio`` + ``-aspect``), ``-spatial-aq 1``
      with ``-temporal-aq 0`` (never both), no ``-tune uhq``, no ``-shortest``.
    """
    is_hfr = fps >= Fraction(50, 1)
    bitrate = "60M" if is_hfr else "45M"
    maxrate = "75M" if is_hfr else "56M"
    bufsize = "120M" if is_hfr else "95M"

    sar_rat = _normalize_aspect_rational(sar, default="1/1")
    vf_parts: list[str] = []
    crop_expr = build_post_seedvr2_unpad_crop_filter(post_seedvr2_unpad)
    if crop_expr:
        vf_parts.append(crop_expr)
    vf_parts.append(f"setsar={sar_rat}:max=65535")
    vf_parts.append("setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv")
    vf = ",".join(vf_parts)
    clean_dar = _normalize_aspect_rational(dar, default="")

    cmd = [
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
        vf,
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
        build_hevc_bt709_metadata_bsf(sar),
        "-movflags",
        "+write_colr+faststart",
    ]
    if clean_dar:
        cmd.extend(["-aspect", clean_dar.replace("/", ":")])
    cmd.extend(
        [
            "-an",
            "-f",
            "mp4",
            output_video_path,
        ]
    )
    return cmd


def build_stage3_concat_copy_cmd(
    input_concat_path: str,
    output_video_path: str,
    *,
    dar: str | None = None,
    include_hvc1_tag: bool = True,
) -> list[str]:
    """Build ultrafast Stage 3 CPU concat-copy command (zero re-encode, single ``master_video.mp4``)."""
    clean_dar = _normalize_aspect_rational(dar, default="")
    cmd = [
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
        "-map",
        "0:v:0",
        "-c",
        "copy",
        *(["-tag:v", "hvc1"] if include_hvc1_tag else []),
        "-an",
        "-movflags",
        "+write_colr+faststart",
    ]
    if clean_dar:
        cmd.extend(["-aspect", clean_dar.replace("/", ":")])
    cmd.extend(["-f", "mp4", output_video_path])
    return cmd


def _parse_concat_list_paths(concat_list_path: Path) -> list[Path]:
    """Extract ordered segment ``Path`` entries from an FFmpeg concat demuxer list file."""
    paths: list[Path] = []
    for raw_line in concat_list_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or not line.lower().startswith("file "):
            continue
        raw_target = line[5:].strip()
        if len(raw_target) >= 2 and raw_target[0] == raw_target[-1] and raw_target[0] in ("'", '"'):
            raw_target = raw_target[1:-1].replace("'\\''", "'")
        if raw_target:
            paths.append(Path(raw_target))
    if not paths:
        raise ValueError(f"Lista concat vacia o invalida en {concat_list_path}")
    return paths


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
        "-f",
        "matroska",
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
        "-f",
        "mp4",
        output_mp4_path,
    ]
    return mkv_cmd, mp4_cmd


# ---------------------------------------------------------------------------
# Direct Video Decode + GPU Bicubic Antialiased Pre-Scale (Zero .pt Files)
# ---------------------------------------------------------------------------


def decode_and_prescale_video(
    video_path: Path,
    *,
    target_h: int,
    target_w: int,
    work_h: int | None = None,
    work_w: int | None = None,
    start_sec: float = 0.0,
    max_frames: int | None = None,
    force_cfr_fps: Fraction | None = None,
    device: str = "cuda",
    batch_frames: int = 16,
    align_causal_slices: bool = False,
) -> tuple[Tensor, Tensor, tuple[int, int]]:
    """Decode local video via FFmpeg and pre-scale in GPU FP32 bicubic antialiased batches.

    Returns ``(ref_ext_fp16_cpu, resized_padded_fp16_cpu, (pad_h, pad_w))`` while keeping
    the decoded 16-bit source on scratch storage and scaling one batch at a time.
    When ``work_h``/``work_w`` differ from ``target_h``/``target_w`` (e.g. ADR-10 ``2.0x``
    ``960x1440`` working canvas for ``1200x1800`` final output), ``ref_ext`` remains at full
    ``(target_h, target_w)`` while ``resized_padded`` is generated at ``(work_h, work_w)``.
    """
    import torch
    import torch.nn.functional as F

    if start_sec < 0.0:
        raise ValueError(f"start_sec must be >= 0.0, got {start_sec}")

    eff_work_h = int(work_h) if work_h is not None else int(target_h)
    eff_work_w = int(work_w) if work_w is not None else int(target_w)

    meta = probe_video_stream_metadata(video_path)
    src_w, src_h = int(meta["width"]), int(meta["height"])
    if src_w <= 0 or src_h <= 0:
        raise ValueError(f"Invalid source video dimensions {src_w}x{src_h} for {video_path}")
    duration_s = float(meta.get("duration_s") or 0.0)
    if start_sec > 0.0 and duration_s > 0.0 and start_sec >= duration_s:
        raise ValueError(
            f"start_sec={start_sec:.3f}s exceeds video duration {duration_s:.3f}s for {video_path}"
        )

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if start_sec > 0.0:
        cmd.extend(["-ss", f"{start_sec:.6f}"])
    cmd.extend(["-i", str(video_path)])
    vf_parts: list[str] = []
    if force_cfr_fps is not None:
        vf_parts.append(f"fps={format_rational_fps(force_cfr_fps)}")
    if vf_parts:
        cmd.extend(["-vf", ",".join(vf_parts)])
    if max_frames is not None:
        cmd.extend(["-frames:v", str(int(max_frames))])
    cmd.extend(["-f", "rawvideo", "-pix_fmt", "rgb48le", "pipe:1"])
    with tempfile.TemporaryFile() as raw:
        proc = subprocess.run(
            cmd, stdout=raw, stderr=subprocess.PIPE, check=False, **hidden_subprocess_kwargs()
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"FFmpeg decode failed for {video_path}: {proc.stderr.decode(errors='replace').strip()}"
            )
        frame_bytes = src_h * src_w * 3 * 2
        decoded_count, partial = divmod(raw.tell(), frame_bytes)
        if not decoded_count or partial:
            raise RuntimeError(f"Invalid raw frame count or incomplete frame from {video_path}")
        raw.seek(0)
        n_frames = max_frames if max_frames is not None else decoded_count
        n_frames += (1 - n_frames) % 4

        pad_h = (16 - (eff_work_h % 16)) % 16
        pad_w = (16 - (eff_work_w % 16)) % 16

        ref_ext = torch.empty((n_frames, target_h, target_w, 3), dtype=torch.float16, device="cpu")
        model_frames = causal_slice8_target_length(n_frames) if align_causal_slices and n_frames >= 29 else n_frames
        resized_padded = torch.empty(
            (model_frames, eff_work_h + pad_h, eff_work_w + pad_w, 3), dtype=torch.float16, device="cpu"
        )

        compute_device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")

        with torch.no_grad():
            for start in range(0, n_frames, batch_frames):
                end = min(start + batch_frames, n_frames)
                # Repeat the last real frame for a short canary and temporal padding.
                count = max(0, min(end, decoded_count) - start)
                if count:
                    pixels = np.frombuffer(raw.read(count * frame_bytes), dtype="<u2").reshape(
                        count, src_h, src_w, 3
                    )
                    last = pixels[-1:].copy()
                if count < end - start:
                    tail = np.repeat(last, end - start - count, axis=0)
                    pixels = np.concatenate((pixels, tail)) if count else tail
                chunk_t = (
                    torch.from_numpy(pixels.copy())
                    .to(device=compute_device, dtype=torch.float32)
                    .div_(65535.0)
                    .permute(0, 3, 1, 2)
                )
                if src_h != target_h or src_w != target_w:
                    scaled = F.interpolate(
                        chunk_t,
                        size=(target_h, target_w),
                        mode="bicubic",
                        align_corners=False,
                        antialias=True,
                    ).clamp_(0.0, 1.0)
                else:
                    scaled = chunk_t.clamp_(0.0, 1.0)

                scaled_thwc = scaled.permute(0, 2, 3, 1)
                ref_ext[start:end] = scaled_thwc.to(device="cpu", dtype=torch.float16)

                if eff_work_h != target_h or eff_work_w != target_w:
                    work_scaled = F.interpolate(
                        chunk_t,
                        size=(eff_work_h, eff_work_w),
                        mode="bicubic",
                        align_corners=False,
                        antialias=True,
                    ).clamp_(0.0, 1.0)
                    work_thwc = work_scaled.permute(0, 2, 3, 1)
                    padded_thwc, _, _ = safe_reflection_pad_mod16(work_thwc)
                    del work_scaled, work_thwc
                else:
                    padded_thwc, _, _ = safe_reflection_pad_mod16(scaled_thwc)
                resized_padded[start:end] = padded_thwc.to(device="cpu", dtype=torch.float16)

                del chunk_t, scaled, scaled_thwc, padded_thwc
            if model_frames > n_frames:
                resized_padded[n_frames:] = resized_padded[n_frames - 1]

    gc.collect()
    return ref_ext, resized_padded, (pad_h, pad_w)


# ---------------------------------------------------------------------------
# ComfyUI Headless SeedVR2 Producer Session + Real Inference Pipeline
# ---------------------------------------------------------------------------


class SeedVR2InferenceBackend(Protocol):
    """Protocol implemented by ``ComfySeedVR2Session`` (and testable doubles)."""

    sm_arch: str

    def preprocess(self, resized_padded_fp16: Tensor) -> Tensor: ...

    def vae_encode_tiled(
        self,
        preprocessed: Tensor,
        tiles: list[TileBox],
        *,
        fp16_conv: bool,
        max_slice: int,
    ) -> Tensor: ...

    def dit_sample_window(self, latent_window: Tensor, *, seed: int) -> Tensor: ...

    def vae_decode_tiled(
        self,
        latents: Tensor,
        tiles: list[TileBox],
        *,
        fp16_conv: bool,
        max_slice: int,
    ) -> Tensor: ...


def _resolve_comfy_node_callable(node_cls: Any) -> Any:
    """Resolve executable callable for ComfyUI V3 (``execute``) or legacy (``FUNCTION``) nodes."""
    if inspect.isclass(node_cls):
        raw_exec = inspect.getattr_static(node_cls, "execute", _MISSING)
        if raw_exec is not _MISSING:
            if isinstance(raw_exec, (classmethod, staticmethod)):
                return node_cls.execute
            inst = node_cls()
            return inst.execute
        inst = node_cls()
        fn_name = getattr(node_cls, "FUNCTION", None) or inst.FUNCTION
        return getattr(inst, fn_name)

    if hasattr(node_cls, "execute") and callable(node_cls.execute):
        return node_cls.execute
    fn_name = node_cls.FUNCTION
    return getattr(node_cls, fn_name)


def _extract_comfy_node_defaults(node_cls: Any) -> dict[str, Any] | None:
    """Return declared inputs, using _MISSING for inputs without a default."""
    defaults: dict[str, Any] = {}
    define_schema = getattr(node_cls, "define_schema", None)
    if callable(define_schema):
        for inp in define_schema().inputs:
            name = getattr(inp, "id", None) or getattr(inp, "name", None)
            if not name:
                continue
            value = getattr(inp, "default", _MISSING)
            if value is None and not getattr(inp, "optional", False):
                value = _MISSING
            options = getattr(inp, "options", None)
            if value is _MISSING and isinstance(options, (tuple, list)) and options:
                value = options[0]
            defaults[name] = value
        return defaults

    input_types = getattr(node_cls, "INPUT_TYPES", None)
    if not callable(input_types):
        return None
    sections = input_types()
    for section in ("required", "optional", "hidden"):
        for name, spec in sections.get(section, {}).items():
            value = _MISSING
            if isinstance(spec, (tuple, list)) and spec:
                if len(spec) > 1 and isinstance(spec[1], dict):
                    value = spec[1].get("default", _MISSING)
                if value is _MISSING and isinstance(spec[0], (list, tuple)) and spec[0]:
                    value = spec[0][0]
            defaults[name] = value
    return defaults


def _bind_comfy_node_call(
    node_cls: Any, *args: Any, **kwargs: Any,
) -> tuple[Any, inspect.BoundArguments]:
    """Bind explicit parameters and restrict variadic keywords to declared node inputs."""
    target_fn = _resolve_comfy_node_callable(node_cls)
    sig = inspect.signature(target_fn)
    schema = _extract_comfy_node_defaults(node_cls)
    supplied = sig.bind_partial(*args).arguments
    variadic = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
    call_kwargs = {}
    for name, value in kwargs.items():
        param = sig.parameters.get(name)
        explicit = param is not None and param.kind in (param.KEYWORD_ONLY, param.POSITIONAL_OR_KEYWORD)
        if name not in supplied and (explicit or (variadic and (schema is None or name in schema))):
            call_kwargs[name] = value

    pos_args = list(args)
    for name, param in sig.parameters.items():
        if param.kind == param.POSITIONAL_ONLY and name not in supplied:
            value = kwargs.get(name, (schema or {}).get(name, _MISSING))
            if value is _MISSING:
                if param.default is param.empty:
                    break
                value = param.default
            pos_args.append(value)
            call_kwargs.pop(name, None)
    for name, value in (schema or {}).items():
        if value is _MISSING or name in supplied or name in call_kwargs:
            continue
        param = sig.parameters.get(name)
        if (param is None and variadic) or (
            param is not None and param.default is param.empty
            and param.kind in (param.KEYWORD_ONLY, param.POSITIONAL_OR_KEYWORD)
        ):
            call_kwargs[name] = value
    return target_fn, sig.bind(*pos_args, **call_kwargs)


def _unpack_comfy_node_output(res: Any) -> Any:
    """Unpack ComfyUI V3 ``NodeOutput.args`` / ``.result`` or legacy tuple returns."""
    if hasattr(res, "args") and isinstance(res.args, tuple) and not isinstance(res, BaseException):
        res = res.args
    elif hasattr(res, "result"):
        res = res.result
    if isinstance(res, tuple):
        return res[0] if len(res) == 1 else res
    return res


def _invoke_comfy_node(node_cls: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke a ComfyUI node with real signature introspection, schema defaults, and output unpacking."""
    target_fn, bound = _bind_comfy_node_call(node_cls, *args, **kwargs)
    res = target_fn(*bound.args, **bound.kwargs)
    return _unpack_comfy_node_output(res)


class ComfySeedVR2Session:
    """Resident ComfyUI Headless session keeping VAE FP16 + DiT 3B MXFP8 pinned in VRAM."""

    def __init__(
        self,
        lock: VersionsLock | None = None,
        comfy_dir: Path = Path(COMFYUI_DIR),
        vae_accel_mode: str | None = None,
        vae_decoder_backend: str | None = None,
    ) -> None:
        self.lock = lock or load_versions_lock()
        self.comfy_dir = comfy_dir
        self.sm_arch = "sm_120"
        self._booted = False
        self.mm: Any = None
        self.vae_mod: Any = None
        self.vae: Any = None
        self.dit: Any = None
        self.node_mappings: dict[str, Any] = {}
        self._requested_vae_accel_mode = normalize_vae_accel_mode(vae_accel_mode)
        self._requested_vae_decoder_backend = normalize_vae_decoder_backend(vae_decoder_backend)
        self.vae_accelerator: VaeSiliconAccelerator | None = None
        self.trt_vae_decoder: StatefulTrtVaeDecoder | None = None
        self.nvcodec_probe: NvCodecProbeResult | None = None
        self._comfy_slice_calls: dict[tuple[str, int, int, bool], Any] = {}
        self._decoder_fp32_params: dict[str, Any] = {}

    def set_vae_accel_mode(self, mode: str | None) -> None:
        """Update requested ``VAE_ACCEL_MODE`` for the next inference pass."""
        norm = normalize_vae_accel_mode(mode)
        self._requested_vae_accel_mode = norm
        if self.vae_accelerator is not None and self.vae_accelerator.requested_mode != norm:
            prev_hit = bool(self.vae_accelerator.mega_cache.hit)
            prev_bytes = int(self.vae_accelerator.mega_cache.loaded_bytes)
            self.vae_accelerator = VaeSiliconAccelerator(
                mode=norm, work_mount=Path(WORK_MOUNT)
            )
            if prev_hit:
                self.vae_accelerator.mega_cache.hit = True
                self.vae_accelerator.mega_cache.loaded_bytes = prev_bytes
            else:
                self.vae_accelerator.load_mega_cache()
            if self.trt_vae_decoder is not None:
                self.trt_vae_decoder.fallback_accelerator = self.vae_accelerator

    def set_vae_decoder_backend(self, backend: str | None) -> None:
        """Update requested ``VAE_DECODER_BACKEND`` (``compiled_graph`` | ``tensorrt_fp16``)."""
        norm = normalize_vae_decoder_backend(backend)
        self._requested_vae_decoder_backend = norm
        if self.trt_vae_decoder is not None and self.trt_vae_decoder.requested_backend != norm:
            self.trt_vae_decoder = StatefulTrtVaeDecoder(
                backend=norm,
                work_mount=Path(WORK_MOUNT),
                fallback_accelerator=self.vae_accelerator,
            )

    def boot(self) -> None:
        """Apply silicon guards, load Mega-Cache, probe PyNvVideoCodec, boot ComfyUI & pin models."""
        if self._booted:
            return

        configure_runtime_cache_dirs()
        self.sm_arch = apply_blackwell_silicon_guards()
        self.vae_accelerator = VaeSiliconAccelerator(
            mode=self._requested_vae_accel_mode,
            work_mount=Path(WORK_MOUNT),
        )
        mega_hit = self.vae_accelerator.load_mega_cache()
        self.trt_vae_decoder = StatefulTrtVaeDecoder(
            backend=self._requested_vae_decoder_backend,
            work_mount=Path(WORK_MOUNT),
            fallback_accelerator=self.vae_accelerator,
        )
        self.nvcodec_probe = probe_nvcodec_zero_copy()
        print(
            f"[ADR-10-BOOT] vae_accel={self.vae_accelerator.effective_mode} "
            f"vae_decoder_backend_requested={self.trt_vae_decoder.requested_backend} "
            f"mega_cache_hit={mega_hit} key={self.vae_accelerator.cache_key} "
            f"nvcodec_zero_copy={self.nvcodec_probe.zero_copy_active} "
            f"probe_ms={self.nvcodec_probe.probe_ms:.1f}",
            flush=True,
        )
        link_cache_models(Path(CACHE_MOUNT), self.comfy_dir, self.lock)

        comfy_str = str(self.comfy_dir)
        if comfy_str not in sys.path:
            sys.path.insert(0, comfy_str)

        # Mandatory headless ComfyUI CLI args (no --fast fp16_accumulation, no --disable-cuda-malloc)
        sys.argv = list(COMFYUI_CLI_ARGS)
        Path("/tmp/comfy_temp").mkdir(parents=True, exist_ok=True)

        import comfy.options as comfy_options  # type: ignore[import-not-found]

        comfy_options.enable_args_parsing()

        import comfy.ldm.seedvr.vae as seedvr_vae_mod  # type: ignore[import-not-found]
        import comfy.model_management as mm  # type: ignore[import-not-found]
        import comfy_extras.nodes_seedvr as nodes_seedvr  # type: ignore[import-not-found]
        import nodes  # type: ignore[import-not-found]
        init_extra = getattr(nodes, "init_builtin_extra_nodes", None)
        if callable(init_extra):
            res = init_extra()
            if inspect.isawaitable(res):
                asyncio.run(res)

        self.mm = mm
        self.vae_mod = seedvr_vae_mod
        self.node_mappings = dict(nodes.NODE_CLASS_MAPPINGS)
        for node_name in ("SeedVR2Preprocess", "SeedVR2Conditioning"):
            if node_name not in self.node_mappings and hasattr(nodes_seedvr, node_name):
                self.node_mappings[node_name] = getattr(nodes_seedvr, node_name)

        vae_filename = str(self.lock.models["vae"]["filename"])
        dit_filename = str(self.lock.models["dit"]["filename"])

        vae_loader = self.node_mappings["VAELoader"]
        unet_loader = self.node_mappings.get("UNETLoader") or self.node_mappings["DiffusionModelLoader"]

        self.vae = _invoke_comfy_node(vae_loader, vae_name=vae_filename)
        self.dit = _invoke_comfy_node(unet_loader, unet_name=dit_filename, weight_dtype="default")

        # Keep both VAE (478 MB) and DiT 3B MXFP8 (3.56 GB) permanently resident in VRAM
        self.mm.load_models_gpu([self.vae.patcher, self.dit])
        self._booted = True

    @contextlib.contextmanager
    def _decode_fp16_autocast_fp32_guards(self) -> Iterator[None]:
        """Run VAEDecode activations under FP16 autocast while keeping GroupNorm and conv_out strictly FP32.

        Reduces peak intermediate Decoder tensor from 18.75 GiB (slice=8 FP32) to < 2.4 GiB (slice=2 FP16).
        """
        import torch

        root = getattr(self.vae, "first_stage_model", None)
        with contextlib.ExitStack() as stack:
            if torch.cuda.is_available():
                stack.enter_context(torch.amp.autocast("cuda", dtype=torch.float16))

            orig_norm = getattr(self.vae_mod, "causal_norm_wrapper", None)
            if callable(orig_norm):
                def _fp32_norm(layer: Any, x: Tensor, silu: bool = False) -> Tensor:
                    with (
                        torch.amp.autocast("cuda", enabled=False)
                        if torch.cuda.is_available()
                        else contextlib.nullcontext()
                    ):
                        y = x.transpose(1, 2).flatten(0, 1).float()
                        weight = layer.weight.float() if layer.weight is not None else None
                        bias = layer.bias.float() if layer.bias is not None else None
                        y = torch.nn.functional.group_norm(y, layer.num_groups, weight, bias, layer.eps)
                        if silu:
                            y = torch.nn.functional.silu(y)
                        return (
                            y.reshape(x.shape[0], x.shape[2], x.shape[1], *x.shape[3:])
                            .transpose(1, 2)
                            .to(x.dtype)
                        )

                self.vae_mod.causal_norm_wrapper = _fp32_norm
                stack.callback(setattr, self.vae_mod, "causal_norm_wrapper", orig_norm)

            decoder_mod = getattr(root, "decoder", None) if root is not None else None
            conv_out = getattr(decoder_mod, "conv_out", None) if decoder_mod is not None else None
            if conv_out is not None and isinstance(conv_out, torch.nn.Module):
                for name, param in conv_out.named_parameters(recurse=False):
                    if name not in self._decoder_fp32_params:
                        self._decoder_fp32_params[name] = torch.nn.Parameter(
                            param.detach().float(), requires_grad=False
                        )
                    setattr(conv_out, name, self._decoder_fp32_params[name])
                    stack.callback(setattr, conv_out, name, param)

                orig_conv_forward = conv_out.forward

                def _fp32_conv_out_forward(x_in: Tensor, *args: Any, **kwargs: Any) -> Tensor:
                    with (
                        torch.amp.autocast("cuda", enabled=False)
                        if torch.cuda.is_available()
                        else contextlib.nullcontext()
                    ):
                        return orig_conv_forward(x_in.float(), *args, **kwargs)

                conv_out.forward = _fp32_conv_out_forward  # type: ignore[method-assign]
                stack.callback(setattr, conv_out, "forward", orig_conv_forward)

            yield

    @contextlib.contextmanager
    def _override_causal_slicing(
        self, phase: Literal["encode", "decode"], max_slice: int
    ) -> Iterator[bool]:
        import torch

        accel = self.vae_accelerator
        trt_decoder = self.trt_vae_decoder if phase == "decode" else None
        trt_enabled = trt_decoder is not None and trt_decoder.effective_backend == "tensorrt_fp16"
        root = getattr(self.vae, "first_stage_model", None)
        method = f"slicing_{phase}"
        native = getattr(root, method, None)
        # In VAEDecode compiled / compiled_graph modes (without experimental TensorRT), ALWAYS stay on
        # ComfyUI's native slicing_decode flow (zero external decode_temporal_slice=2 Python loop).
        if phase == "decode" and not trt_enabled:
            yield False
            return
        if (
            accel is None
            or (accel.effective_mode != "compiled_graph" and not trt_enabled)
            or not callable(native)
            or not hasattr(self.vae_mod, "CausalMemoryCache")
            or not hasattr(self.vae_mod, "_ck_eligible")
            or not torch.cuda.is_available()
        ):
            yield False
            return

        effective_slice = (
            resolve_safe_decode_slice_latents(max_slice)
            if (phase == "decode" and trt_enabled)
            else int(max_slice)
        )

        def adapted(tile: Tensor, output_buffer: Tensor | None = None) -> Tensor:
            size = tuple(tile.shape[-2:])
            key = (phase, *size, trt_enabled)
            slice_call = self._comfy_slice_calls.get(key)
            if slice_call is None:
                slice_call = make_comfy_causal_slice(root, self.vae_mod, phase=phase)
                self._comfy_slice_calls[key] = slice_call
            tile = tile.to(root.device)
            with contextlib.ExitStack() as stack:
                # Only disable custom comfy_kitchen kernels & wrap FP32 GN/conv_out during TRT ONNX export.
                if trt_enabled:
                    old_eligible = self.vae_mod._ck_eligible
                    self.vae_mod._ck_eligible = lambda _: False
                    stack.callback(setattr, self.vae_mod, "_ck_eligible", old_eligible)
                    stack.enter_context(self._decode_fp16_autocast_fp32_guards())

                if trt_enabled and trt_decoder is not None:
                    result = trt_decoder.decode_tile_slices(
                        tile,
                        slice_call,
                        tile_hw=tuple(n * root.spatial_downsample_factor for n in size),
                        slice_latents=effective_slice,
                        output_buffer=output_buffer,
                    )
                    if trt_decoder.effective_backend != "tensorrt_fp16":
                        # Abort experimental TRT loop cleanly so _run_vae_with_oom_fallback runs
                        # the fast native ComfyUI compiled decoder (max_slice=8 + compiled norms).
                        raise RuntimeError(
                            trt_decoder.fallback_reason
                            or "TensorRT degraded; switching to native compiled ComfyUI decoder."
                        )
                else:
                    result = accel.run_causal_tile_slices(
                        tile,
                        slice_call,
                        phase=phase,
                        tile_hw=size,
                        slice_latents=effective_slice,
                    )
                if output_buffer is not None and result is not output_buffer:
                    return output_buffer.copy_(result)
                return result

        vars_root = vars(root)
        old_override = vars_root.get(method, _MISSING)
        setattr(root, method, adapted)
        try:
            yield True
        finally:
            if old_override is _MISSING:
                delattr(root, method)
            else:
                setattr(root, method, old_override)

    @contextlib.contextmanager
    def _trace_vae_tiles(
        self, phase: Literal["encode", "decode"], total_tiles: int = 4
    ) -> Iterator[None]:
        """Log live per-tile progress (tile 1/4..4/4) around ComfyUI slicing_encode/slicing_decode."""
        root = getattr(self.vae, "first_stage_model", None)
        method = f"slicing_{phase}"
        current = getattr(root, method, None) if root is not None else None
        if root is None or not callable(current):
            yield
            return

        tag = "VAEEncode" if phase == "encode" else "VAEDecode"
        counter = 0

        def _traced(*args: Any, **kwargs: Any) -> Any:
            nonlocal counter
            counter += 1
            tile_idx = counter
            t_tile0 = time.monotonic()
            shape_info = tuple(args[0].shape) if args and hasattr(args[0], "shape") else ()
            print(
                f"[{tag}] tile {tile_idx}/{total_tiles} start shape={shape_info}",
                flush=True,
            )
            out = current(*args, **kwargs)
            print(
                f"[{tag}] tile {tile_idx}/{total_tiles} done elapsed_s={time.monotonic() - t_tile0:.2f}",
                flush=True,
            )
            return out

        vars_root = vars(root)
        old_override = vars_root.get(method, _MISSING)
        setattr(root, method, _traced)
        try:
            yield
        finally:
            if old_override is _MISSING:
                with contextlib.suppress(AttributeError):
                    delattr(root, method)
            else:
                setattr(root, method, old_override)

    def _run_vae_with_oom_fallback(
        self,
        fn: Any,
        *,
        fp16_conv: bool,
        max_slice: int,
        phase: Literal["encode", "decode"] = "encode",
        tile_hw: tuple[int, int] = (640, 960),
        total_tiles: int = 4,
    ) -> Any:
        import torch

        accel = self.vae_accelerator
        trt_decode_active = (
            phase == "decode"
            and self.trt_vae_decoder is not None
            and self.trt_vae_decoder.effective_backend == "tensorrt_fp16"
        )
        # Only cap to decode_temporal_slice=2 for experimental TRT; native ComfyUI compiled/eager
        # uses native max_slice (8 on sm_120 -> ~17.4 GB VRAM, 0 OOM, zero 20-slice Python overhead).
        step1_slice = (
            resolve_safe_decode_slice_latents(max_slice) if trt_decode_active else int(max_slice)
        )
        native_slice = int(max_slice)
        # Fast native eager path: skip causal slicing override & 29-submodule torch.compile overhead
        # completely (~135s vs ~152s on VAEDecode) unless TRT FP16 or compiled/compiled_graph is active.
        if trt_decode_active or (accel is not None and accel.effective_mode == "compiled_graph"):
            try:
                with (
                    configure_vae_phase(
                        self.vae_mod, fp16_conv=fp16_conv, no_offload=True, max_slice=step1_slice,
                        gpu_storage=True, mm_module=self.mm, vae_object=self.vae,
                    ),
                    self._override_causal_slicing(phase, step1_slice) as adapted,
                    self._trace_vae_tiles(phase, total_tiles=total_tiles),
                ):
                    if adapted:
                        return fn()
            except Exception as exc:
                release_cuda_vram()
                # Degrade first to compiled (NEVER straight to eager!) so native pure-submodule torch.compile runs.
                if phase == "decode" and self.trt_vae_decoder is not None:
                    self.trt_vae_decoder._degrade_to_compiled(
                        f"Ruta causal/TRT fallo ({type(exc).__name__}): {exc}"
                    )
                if accel is not None and accel.effective_mode == "compiled_graph":
                    accel._degrade_to_compiled(f"Ruta causal CUDA Graph fallo: {exc}")

        if accel is not None and accel.effective_mode != "eager":
            try:
                with (
                    configure_vae_phase(
                        self.vae_mod, fp16_conv=fp16_conv, no_offload=True, max_slice=native_slice,
                        gpu_storage=True, mm_module=self.mm, vae_object=self.vae,
                    ),
                    accel.accelerate_comfy_vae(
                        self.vae,
                        phase=phase,
                        tile_hw=tile_hw,
                        conv_cls=getattr(self.vae_mod, "InflatedCausalConv3d", None),
                        vae_module=self.vae_mod,
                    ),
                    self._trace_vae_tiles(phase, total_tiles=total_tiles),
                ):
                    result = fn()
                if phase == "decode" and self.trt_vae_decoder is not None:
                    self.trt_vae_decoder.effective_backend = "compiled"
                return result
            except Exception as exc:
                release_cuda_vram()
                if accel.effective_mode != "eager":
                    accel._degrade_to_eager(f"Respaldo compilado {phase} fallo: {exc}")
                if phase == "decode" and self.trt_vae_decoder is not None:
                    self.trt_vae_decoder._degrade_to_eager(
                        f"Respaldo compilado {phase} fallo ({type(exc).__name__}): {exc}"
                    )
                print(f"[ADR-10] Respaldo {phase} -> eager: {exc}", flush=True)

        try:
            with (
                configure_vae_phase(
                    self.vae_mod,
                    fp16_conv=fp16_conv,
                    no_offload=True,
                    max_slice=native_slice,
                    gpu_storage=True,
                    mm_module=self.mm,
                    vae_object=self.vae,
                ),
                self._trace_vae_tiles(phase, total_tiles=total_tiles),
            ):
                result = fn()
            if phase == "decode" and self.trt_vae_decoder is not None:
                self.trt_vae_decoder.effective_backend = "eager"
            return result
        except torch.cuda.OutOfMemoryError:
            pass
        # Release the failed call traceback and its tensors before retrying.
        release_cuda_vram()
        safe_slice = max(2, native_slice // 2)
        with (
            configure_vae_phase(
                self.vae_mod,
                fp16_conv=fp16_conv,
                no_offload=False,
                max_slice=safe_slice,
                gpu_storage=False,
                mm_module=self.mm,
                vae_object=self.vae,
            ),
            self._trace_vae_tiles(phase, total_tiles=total_tiles),
        ):
            result = fn()
        if phase == "decode" and self.trt_vae_decoder is not None:
            self.trt_vae_decoder.effective_backend = "eager"
        return result

    def preprocess(self, resized_padded_fp16: Tensor) -> Tensor:
        import torch

        node = self.node_mappings.get("SeedVR2Preprocess")
        device = self.vae.device if self.vae is not None else resized_padded_fp16.device
        tensor_fp32 = resized_padded_fp16.to(device=device, dtype=torch.float32)
        if node is None:
            return tensor_fp32
        out = _invoke_comfy_node(
            node,
            resized_images=tensor_fp32,
            images=tensor_fp32,
            image=tensor_fp32,
        )
        del tensor_fp32
        if isinstance(out, tuple):
            out = out[0]
        return out

    def vae_encode_tiled(
        self,
        preprocessed: Tensor,
        tiles: list[TileBox],
        *,
        fp16_conv: bool,
        max_slice: int,
    ) -> Tensor:
        tile_size_hw, tile_overlap_hw = resolve_static_2x2_tile_params(tiles)
        tile_h, tile_w = tile_size_hw
        ov_h, ov_w = tile_overlap_hw
        node = self.node_mappings["VAEEncodeTiled"]

        def _call() -> Tensor:
            with override_static_2x2_tiled_vae(
                self.vae_mod,
                tile_size_hw=tile_size_hw,
                tile_overlap_hw=tile_overlap_hw,
            ):
                out = _invoke_comfy_node(
                    node,
                    pixels=preprocessed,
                    vae=self.vae,
                    tile_size=max(tile_h, tile_w),
                    overlap=max(ov_h, ov_w),
                    temporal_size=64,
                    temporal_overlap=8,
                )
            if isinstance(out, tuple):
                out = out[0]
            latents = out["samples"] if isinstance(out, dict) else out
            if latents.ndim == 4:
                latents = latents.unsqueeze(2)
            return latents

        return self._run_vae_with_oom_fallback(
            _call,
            fp16_conv=fp16_conv,
            max_slice=max_slice,
            phase="encode",
            tile_hw=tile_size_hw,
            total_tiles=max(1, len(tiles)),
        )

    def dit_sample_window(self, latent_window: Tensor, *, seed: int) -> Tensor:
        cond_node = self.node_mappings["SeedVR2Conditioning"]
        sampler_node = self.node_mappings["KSampler"]
        lat_dict = {"samples": latent_window.contiguous()}
        cond = _invoke_comfy_node(
            cond_node,
            model=self.dit,
            vae_conditioning=lat_dict,
            latent=lat_dict,
            samples=lat_dict,
        )
        if not isinstance(cond, tuple) or len(cond) != 2:
            raise ValueError("SeedVR2Conditioning must return positive and negative conditioning.")
        positive, negative = cond
        sampled = _invoke_comfy_node(
            sampler_node,
            model=self.dit,
            seed=seed,
            steps=1,
            cfg=1.0,
            sampler_name="euler",
            scheduler="simple",
            positive=positive,
            negative=negative,
            latent_image=lat_dict,
            denoise=1.0,
        )
        if isinstance(sampled, tuple):
            sampled = sampled[0]
        return sampled["samples"] if isinstance(sampled, dict) else sampled

    def vae_decode_tiled(
        self,
        latents: Tensor,
        tiles: list[TileBox],
        *,
        fp16_conv: bool,
        max_slice: int,
    ) -> Tensor:
        tile_size_hw, tile_overlap_hw = resolve_static_2x2_tile_params(tiles)
        tile_h, tile_w = tile_size_hw
        ov_h, ov_w = tile_overlap_hw
        node = self.node_mappings["VAEDecodeTiled"]

        def _call() -> Tensor:
            with override_static_2x2_tiled_vae(
                self.vae_mod,
                tile_size_hw=tile_size_hw,
                tile_overlap_hw=tile_overlap_hw,
            ):
                out = _invoke_comfy_node(
                    node,
                    samples={"samples": latents},
                    vae=self.vae,
                    tile_size=max(tile_h, tile_w),
                    overlap=max(ov_h, ov_w),
                    temporal_size=64,
                    temporal_overlap=8,
                )
            if isinstance(out, tuple):
                out = out[0]
            return normalize_decoded_frames_4d(out)

        return self._run_vae_with_oom_fallback(
            _call,
            fp16_conv=fp16_conv,
            max_slice=max_slice,
            phase="decode",
            tile_hw=tile_size_hw,
            total_tiles=max(1, len(tiles)),
        )


def resolve_effective_trim_bounds(
    n_in: int,
    *,
    trim_left: int,
    trim_right: int,
    expected_useful_frames: int | None = None,
    prepend_repeat: int = 0,
    frame_index_offset: int = 0,
) -> tuple[int, int]:
    """Reconcile ``(trim_left, trim_right)`` against actual decoded ``n_in`` frames.

    Protects ``seg_0000`` (``left_overlap == 0``) when an already-staged MKV is missing its
    synthetic ``prepend_repeat`` frames (e.g. ``n_in=609`` instead of ``613`` for
    ``useful=600, trim_left=4, trim_right=9``): trimming ``trim_left=4`` would discard real
    frames ``0..3`` and emit ``596`` (``1192`` at RIFE 2x) instead of ``600`` (``1200``).
    Also absorbs small tail ``4n+1`` padding (``<= 3`` frames) into ``trim_right``.
    """
    eff_left = max(0, int(trim_left))
    eff_right = max(0, int(trim_right))
    if expected_useful_frames is None:
        return eff_left, eff_right

    expected = int(expected_useful_frames)
    if expected <= 0:
        return eff_left, eff_right

    current_useful = int(n_in) - eff_left - eff_right
    if current_useful == expected:
        return eff_left, eff_right

    if current_useful < expected:
        deficit = expected - current_useful
        max_left_adjust = (
            min(eff_left, int(prepend_repeat))
            if int(prepend_repeat) > 0
            else (eff_left if int(frame_index_offset) == 0 else 0)
        )
        if 0 < deficit <= max_left_adjust:
            eff_left -= deficit
            return eff_left, eff_right
    elif current_useful > expected:
        surplus = current_useful - expected
        if surplus <= 3:
            eff_right += surplus
            return eff_left, eff_right

    return eff_left, eff_right


def run_seedvr2_video_inference(
    backend: SeedVR2InferenceBackend,
    *,
    video_path: Path,
    output_stage2_path: Path,
    target_h: int,
    target_w: int,
    fps: Fraction,
    start_sec: float = 0.0,
    trim_left: int = 0,
    trim_right: int = 0,
    prepend_repeat: int = 0,
    max_frames: int | None = None,
    force_cfr_fps: Fraction | None = None,
    expected_useful_frames: int | None = None,
    lock: VersionsLock | None = None,
    device: str = "cuda",
    cinema_finish_preset: str = "Archival Puro (Bypass 100%)",
    cinema_finish_overrides: dict[str, Any] | None = None,
    cinema_finish_profile_name: str | None = None,
    frame_index_offset: int = 0,
    sar: str = "1:1",
    dar: str | None = None,
    vae_accel_mode: str | None = None,
    vae_decoder_backend: str | None = None,
    vsr_routing_mode: str = DEFAULT_VSR_ROUTING_MODE,
    work_scale_override: str | None = None,
    nvcodec_probe: NvCodecProbeResult | None = None,
    enable_rife: bool = False,
    vfi_decisions_path: Path | None = None,
    use_rife_right_overlap: bool = False,
    mega_cache_commit_cb: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Execute full end-to-end SeedVR2 inference + Oklab P010LE streaming without ``.pt`` files."""
    import torch

    cfg = lock or load_versions_lock()
    mem = HostMemoryTracker()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.monotonic()

    # Optional dynamic VAE_ACCEL_MODE & VAE_DECODER_BACKEND selection on resident session
    if vae_accel_mode is not None and hasattr(backend, "set_vae_accel_mode"):
        backend.set_vae_accel_mode(vae_accel_mode)
    if vae_decoder_backend is not None and hasattr(backend, "set_vae_decoder_backend"):
        backend.set_vae_decoder_backend(vae_decoder_backend)

    # Resolve ADR-10 Phase A+ working scale tier (2.5x native vs 2.0x -> masked 1800x1200)
    norm_routing = normalize_vsr_routing_mode(vsr_routing_mode)
    if work_scale_override in ("2.0x", "2.5x"):
        scale_tier = work_scale_override
    elif norm_routing == "fixed_2_0x":
        scale_tier = "2.0x"
    elif norm_routing == "adaptive_2x_2_5x":
        plan = classify_video_routing(
            video_path,
            routing_mode="adaptive_2x_2_5x",
            chunk_useful_ranges=[(0, 0, int(max_frames))] if max_frames else None,
            start_sec=start_sec,
            max_frames=max_frames,
        )
        if 0 in plan.per_chunk_scale:
            scale_tier = plan.per_chunk_scale[0]
        else:
            has_face = any(s.has_closeup_face for s in plan.shots)
            scale_tier = "2.0x" if (plan.shots and not has_face and plan.ratio_2_0x >= 0.65) else "2.5x"
    else:
        scale_tier = "2.5x"

    geom = resolve_work_geometry_for_scale(
        scale_tier, output_h=target_h, output_w=target_w  # type: ignore[arg-type]
    )
    work_h = int(geom["work_h"])
    work_w = int(geom["work_w"])

    # 1. Decode via FFmpeg -> GPU FP32 bicubic antialiased -> FP16 CPU ref_ext + resized_padded
    max_slice = resolve_vae_slice_latents(backend.sm_arch, cfg)
    ref_ext, resized_padded, _ = decode_and_prescale_video(
        video_path,
        target_h=target_h,
        target_w=target_w,
        work_h=work_h,
        work_w=work_w,
        start_sec=start_sec,
        max_frames=max_frames,
        force_cfr_fps=force_cfr_fps,
        device=device,
        align_causal_slices=backend.sm_arch == "sm_120" and max_slice == 8,
    )
    n_in = int(ref_ext.shape[0])
    padded_h, padded_w = int(resized_padded.shape[1]), int(resized_padded.shape[2])
    n_model = int(resized_padded.shape[0])
    eff_trim_left, eff_trim_right = resolve_effective_trim_bounds(
        n_in,
        trim_left=trim_left,
        trim_right=trim_right,
        expected_useful_frames=expected_useful_frames,
        prepend_repeat=prepend_repeat,
        frame_index_offset=frame_index_offset,
    )
    if eff_trim_left != trim_left or eff_trim_right != trim_right:
        print(
            f"[Stage2-Trim] Ajuste de recorte para n_in={n_in} (expected_useful={expected_useful_frames}): "
            f"trim_left {trim_left}->{eff_trim_left}, trim_right {trim_right}->{eff_trim_right}",
            flush=True,
        )
    mem.sample()

    # 2. SeedVR2Preprocess -> immediately free resized_padded
    t_gpu_start = time.monotonic()
    preprocessed = backend.preprocess(resized_padded)
    del resized_padded
    gc.collect()
    mem.sample()

    # 3. VAEEncodeTiled (sm_120: slice=8; sm_100: slice=12)
    tiles = resolve_static_2x2_tiles_for_canvas(padded_h, padded_w)
    encode_fp16 = should_enable_vae_fp16_conv3d("encode", backend.sm_arch, cfg)
    decode_fp16 = should_enable_vae_fp16_conv3d("decode", backend.sm_arch, cfg)
    print(
        f"[CANARY-HW] sm={backend.sm_arch} frames={n_in} padded_slice8={n_model} "
        f"scale={scale_tier} work={work_w}x{work_h} target={target_w}x{target_h} "
        f"tiles=2x2({tiles[0].height}x{tiles[0].width}) slice={max_slice}",
        flush=True,
    )
    print(f"[VAEEncode] fp16_conv3d={encode_fp16} starting...", flush=True)

    t_enc0 = time.monotonic()
    encoded_latents = backend.vae_encode_tiled(
        preprocessed,
        tiles,
        fp16_conv=encode_fp16,
        max_slice=max_slice,
    )
    vae_encode_s = round(time.monotonic() - t_enc0, 4)
    print(
        f"[VAEEncode] VAEEncode done elapsed_s={vae_encode_s:.2f} latents={tuple(encoded_latents.shape)}",
        flush=True,
    )
    _save_mega_cache_incremental(backend, "encode", mega_cache_commit_cb)
    del preprocessed
    gc.collect()
    release_cuda_vram()
    mem.sample()

    # 4. DiT 3B MXFP8 in 317f (80 latents, overlap 5) windows with FP32 linear crossfade
    dit_passes = plan_dit_passes(n_in)
    total_latents = (n_in - 1) // 4 + 1
    vae_latents = int(encoded_latents.shape[2])
    if vae_latents != (n_model - 1) // 4 + 1:
        raise RuntimeError(f"Unexpected VAE latent count: {vae_latents} for {n_model} frames.")
    print(f"[DiT] passes={len(dit_passes)} latents={total_latents}", flush=True)
    t_dit0 = time.monotonic()
    window_outputs: list[tuple[DitPassSpec, Tensor]] = []
    for spec in dit_passes:
        lat_slice = encoded_latents[:, :, spec.latent_start : spec.latent_end].contiguous()
        sampled = backend.dit_sample_window(lat_slice, seed=42 + spec.pass_index)
        window_outputs.append((spec, sampled))

    del encoded_latents
    stitched_latents = blend_latent_windows_fp32(window_outputs, total_latents=total_latents)
    dit_s = round(time.monotonic() - t_dit0, 4)
    print(
        f"[DiT] DiT done elapsed_s={dit_s:.2f} passes={len(dit_passes)} latents={total_latents}",
        flush=True,
    )
    del window_outputs
    if vae_latents > total_latents:
        tail = stitched_latents[:, :, -1:].expand(-1, -1, vae_latents - total_latents, -1, -1)
        stitched_latents = torch.cat((stitched_latents, tail), dim=2)
        del tail
    gc.collect()
    release_cuda_vram()
    mem.sample()

    # 5. VAEDecodeTiled -> normalize 5D/4D -> crop to (n_in, work_h, work_w, 3) -> FP16 CPU
    trt_dec_active = getattr(getattr(backend, "trt_vae_decoder", None), "effective_backend", None) == "tensorrt_fp16"
    decode_max_slice = resolve_safe_decode_slice_latents(max_slice) if trt_dec_active else int(max_slice)
    print(
        f"[VAEDecode] fp16_conv3d={decode_fp16} max_slice={decode_max_slice} starting...",
        flush=True,
    )
    t_dec0 = time.monotonic()
    decoded = backend.vae_decode_tiled(
        stitched_latents,
        tiles,
        fp16_conv=decode_fp16,
        max_slice=decode_max_slice,
    )
    vae_decode_s = round(time.monotonic() - t_dec0, 4)
    print(
        f"[VAEDecode] VAEDecode done elapsed_s={vae_decode_s:.2f}",
        flush=True,
    )
    _save_mega_cache_incremental(backend, "decode", mega_cache_commit_cb)
    del stitched_latents

    decoded_4d = crop_frames_from_causal_slice8(normalize_decoded_frames_4d(decoded), n_in)
    rest_work = (
        decoded_4d[:, :work_h, :work_w, :3]
        .to(device="cpu", dtype=torch.float16)
        .contiguous()
    )
    del decoded_4d, decoded
    gc.collect()
    release_cuda_vram()

    upscale_2x_backend = "native_passthrough"
    if work_h != target_h or work_w != target_w:
        rest_ext, upscale_2x_backend = upscale_2x_to_canvas_masked(
            rest_work,
            target_h=target_h,
            target_w=target_w,
        )
        del rest_work
        gc.collect()
    else:
        rest_ext = rest_work

    lane2_gpu_s = round(time.monotonic() - t_gpu_start, 4)

    if rest_ext.shape != ref_ext.shape or tuple(rest_ext.shape) != (n_in, target_h, target_w, 3):
        raise RuntimeError(
            f"Decoded frame shape mismatch: rest_ext={tuple(rest_ext.shape)}, "
            f"ref_ext={tuple(ref_ext.shape)}, expected={(n_in, target_h, target_w, 3)}"
        )
    mem.sample()

    # 6. Anti-black / anti-NaN visual sanity gate (24 sampled frames)
    visual_report = verify_visual_sanity_gate(rest_ext)

    # 7. Stream rest_ext & ref_ext (FP16) through Oklab -> SmartCinema -> [RIFE v4.25 -> 35mm Grain] -> P010LE NVENC
    eff_probe = nvcodec_probe if nvcodec_probe is not None else getattr(backend, "nvcodec_probe", None)
    effective_fps = 2 * fps if enable_rife else fps
    finish_log_label = format_cinema_finish_log_label(
        cinema_finish_preset,
        cinema_finish_overrides,
        cinema_finish_profile_name,
    )
    print(
        f"[Oklab+NVENC] streaming p010le fps={format_rational_fps(effective_fps)} "
        f"{finish_log_label} enable_rife={enable_rife} "
        f"zero_copy={bool(eff_probe and eff_probe.zero_copy_active)}",
        flush=True,
    )
    stream_dev = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    closing_telemetry: dict[str, Any] = {}
    t_nv0 = time.monotonic()
    rest_stream = rest_ext.to(stream_dev)
    ref_stream = ref_ext.to(stream_dev)
    del rest_ext, ref_ext
    gc.collect()
    try:
        lane3_report = _stream_stage2_nvenc(
            output_stage2_path,
            rest_stream,
            ref_stream,
            fps=fps,
            trim_left=eff_trim_left,
            trim_right=eff_trim_right,
            cinema_finish_preset=cinema_finish_preset,
            cinema_finish_overrides=cinema_finish_overrides,
            cinema_finish_profile_name=cinema_finish_profile_name,
            frame_index_offset=frame_index_offset,
            sar=sar,
            dar=dar,
            nvcodec_probe=eff_probe,
            enable_rife=enable_rife,
            vfi_decisions_path=vfi_decisions_path,
            use_rife_right_overlap=use_rife_right_overlap,
            closing_telemetry_out=closing_telemetry,
        )
    finally:
        del rest_stream, ref_stream
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if lane3_report is None:
        base_out_frames = max(0, n_in - eff_trim_left - eff_trim_right)
        lane3_report = Lane3EncodeReport(
            nvcodec_zero_copy_active=bool(eff_probe and eff_probe.zero_copy_active),
            encoder_backend="mock_stream",
            frames_encoded=base_out_frames * 2 if enable_rife else base_out_frames,
            nvenc_s=round(time.monotonic() - t_nv0, 4),
            commit_s=0.0,
            fallback_reason=eff_probe.fallback_reason if eff_probe is not None else None,
        )
    mem.sample()

    # 8. Confirm exact packet count with ffprobe BEFORE reporting success
    verified_frames = count_video_packets(output_stage2_path)
    base_expected = (
        expected_useful_frames
        if expected_useful_frames is not None
        else (n_in - eff_trim_left - eff_trim_right)
    )
    expected = base_expected * 2 if enable_rife else base_expected
    if verified_frames != expected:
        raise RuntimeError(
            f"Packet count mismatch on {output_stage2_path}: "
            f"verified_frames={verified_frames}, expected={expected}"
        )

    accel_obj = getattr(backend, "vae_accelerator", None)
    accel_tel = (
        accel_obj.snapshot_telemetry().to_dict()
        if accel_obj is not None and hasattr(accel_obj, "snapshot_telemetry")
        else {
            "vae_accel_requested": normalize_vae_accel_mode(vae_accel_mode),
            "vae_accel_mode": "eager",
            "mega_cache_key": "",
            "mega_cache_hit": False,
            "mega_cache_saved": False,
            "graphs_captured": [],
            "graph_replays": 0,
            "vae_accel_fallback_reason": None,
            "vae_compile_s": 0.0,
        }
    )

    trt_dec_obj = getattr(backend, "trt_vae_decoder", None)
    if trt_dec_obj is not None and hasattr(trt_dec_obj, "snapshot_telemetry"):
        trt_dec_tel = trt_dec_obj.snapshot_telemetry().to_dict()
        # Ensure reported executed decoder backend never claims compiled_graph if graphs were not captured
        if (
            trt_dec_tel.get("vae_decoder_backend") == "compiled_graph"
            and accel_tel.get("vae_accel_mode") in ("compiled", "eager")
            and not accel_tel.get("graphs_captured")
        ):
            trt_dec_tel["vae_decoder_backend"] = accel_tel["vae_accel_mode"]
    else:
        req_dec = normalize_vae_decoder_backend(vae_decoder_backend)
        trt_dec_tel = {
            "vae_decoder_backend_requested": req_dec,
            "vae_decoder_backend": accel_tel.get("vae_accel_mode", "eager"),
            "trt_version": "none",
            "trt_cache_dir": "",
            "trt_plans_ready": [],
            "trt_psnr_db": None,
            "trt_fp32_locked_layers_count": 0,
            "trt_fallback_reason": None,
        }

    return {
        "sm_arch": backend.sm_arch,
        "vae_encode_fp16_conv3d": encode_fp16,
        "vae_decode_fp16_conv3d": decode_fp16,
        "max_slice_latents": max_slice,
        "tile_count": len(tiles),
        "tile_hw": [tiles[0].height, tiles[0].width],
        "dit_pass_count": len(dit_passes),
        "fps": format_rational_fps(effective_fps),
        "enable_rife": bool(enable_rife),
        "rife_fallback_reason": closing_telemetry.get("rife_fallback_reason"),
        "rife_backend": (
            (closing_telemetry.get("vfi_summary") or {}).get("backend")
            if isinstance(closing_telemetry.get("vfi_summary"), dict)
            else None
        ),
        "verified_frames": verified_frames,
        "cinema_finish_preset": cinema_finish_preset,
        "cinema_finish_profile_name": str(cinema_finish_profile_name or "").strip() or cinema_finish_preset,
        "cinema_finish_overrides_count": (
            len(cinema_finish_overrides) if isinstance(cinema_finish_overrides, dict) else 0
        ),
        "intelligence_level": closing_telemetry.get("intelligence_level"),
        "depth_backend": closing_telemetry.get("depth_backend"),
        "vfi_summary": closing_telemetry.get("vfi_summary"),
        "visual_gate": visual_report.model_dump(),
        "peak_host_ram_gib": round(mem.peak_host_ram_gib, 4),
        "peak_vram_gb": mem.peak_vram_gb(),
        "vae_encode_s": vae_encode_s,
        "dit_s": dit_s,
        "vae_decode_s": vae_decode_s,
        "nvenc_s": lane3_report.nvenc_s,
        "lane1_prefetch_s": 0.0,
        "lane2_gpu_s": lane2_gpu_s,
        "lane3_nvenc_s": lane3_report.nvenc_s,
        "lane3_commit_s": lane3_report.commit_s,
        "nvcodec_zero_copy_active": lane3_report.nvcodec_zero_copy_active,
        "nvcodec_encoder_backend": lane3_report.encoder_backend,
        "nvcodec_fallback_reason": lane3_report.fallback_reason,
        "vsr_routing_mode": norm_routing,
        "effective_scale_mode": scale_tier,
        "work_resolution": f"{work_w}x{work_h}",
        "output_resolution": f"{target_w}x{target_h}",
        "upscale_2x_backend": upscale_2x_backend,
        **accel_tel,
        **trt_dec_tel,
        "output": str(output_stage2_path),
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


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
    try:
        os.replace(tmp_path, dest_path)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        # The container scratch directory and a Modal Volume are separate mounts.
        with tempfile.TemporaryDirectory(dir=dest_path.parent) as staging:
            staged = Path(staging) / dest_path.name
            shutil.copyfile(tmp_path, staged)
            if staged.stat().st_size != tmp_path.stat().st_size:
                raise OSError(f"Incomplete copy to {dest_path}") from exc
            os.replace(staged, dest_path)
        tmp_path.unlink()
    return dest_path


# ---------------------------------------------------------------------------
# Modal Durable App, Volumes & Build-Time Verified Blackwell Image
# ---------------------------------------------------------------------------

_LOCK = load_versions_lock()

app = modal.App(APP_NAME)
cache_vol = modal.Volume.from_name(CACHE_VOL_NAME, create_if_missing=True)
work_vol = modal.Volume.from_name(WORK_VOL_NAME, create_if_missing=True, version=2)


def _resolve_local_core_dir() -> Path:
    """Local ``core`` package directory (falls back to ``/app/core`` when evaluated in-container)."""
    candidate = Path(__file__).resolve().parents[1]
    if (candidate / "vsr_cloud").is_dir() and candidate.name == "core":
        return candidate
    return Path(f"{APP_CODE_DIR}/core")


IMAGE_CODE_IGNORE: tuple[str, ...] = ("**/__pycache__", "**/__pycache__/**", "**/*.pyc", "**/*.pyo")


def _attach_core_and_lockfile(
    image: modal.Image, lock_source: Path, *, runtime_env: dict[str, str] | None = None
) -> modal.Image:
    """Finalize image layout: wipe Volume mount points, then attach code under ``/app`` only.

    Order matters: ``run_commands``/``workdir``/``env`` are build layers and must precede the
    runtime-attached ``add_local_*`` entries. Nothing here ever targets ``/work`` or ``/cache``.
    """
    return (
        image.run_commands(VOLUME_MOUNT_SANITIZE_COMMAND)
        .workdir(APP_CODE_DIR)
        .env({"PYTHONPATH": APP_CODE_DIR, **(runtime_env or {})})
        .add_local_dir(
            _resolve_local_core_dir(),
            remote_path=f"{APP_CODE_DIR}/core",
            ignore=list(IMAGE_CODE_IGNORE),
        )
        .add_local_file(lock_source, f"{APP_CODE_DIR}/versions.lock.json")
    )


def _build_cpu_image(lock: VersionsLock) -> modal.Image:
    """Lightweight CPU image for Stage 0 weight sync and Stage 1 lossless chunking."""
    lock_source = resolve_versions_lock_path()
    base = (
        modal.Image.debian_slim(python_version=lock.runtime.python_version)
        .apt_install("ffmpeg")
        .pip_install(
            "psutil>=6.0.0",
            "pydantic>=2.10.0",
            "numpy>=2.1.0",
            "huggingface_hub>=0.29.0",
        )
    )
    return _attach_core_and_lockfile(base, lock_source)


def _build_nvenc_fallback_image(lock: VersionsLock) -> modal.Image:
    """Lightweight NVENC image for Stage 3 multi-GPU fallback (L4/A10/T4/L40S)."""
    lock_source = resolve_versions_lock_path()
    base = (
        modal.Image.debian_slim(python_version=lock.runtime.python_version)
        .apt_install("ffmpeg")
        .env({"NVIDIA_DRIVER_CAPABILITIES": lock.runtime.nvidia_driver_capabilities})
        .pip_install(
            "psutil>=6.0.0",
            "pydantic>=2.10.0",
            "numpy>=2.1.0",
        )
    )
    return _attach_core_and_lockfile(base, lock_source)


COMFY_EXCLUDED_REQUIREMENTS: frozenset[str] = frozenset(
    {"torch", "torchvision", "torchaudio", "xformers", "sageattention"}
)


def filter_comfy_requirements(
    req_text: str,
    comfy_kitchen_spec: str = "comfy-kitchen[cublas]>=0.2.42",
) -> list[str]:
    """Filter ``/app/comfy/requirements.txt`` preserving cu130 torch and enforcing cublas extras."""
    import re

    filtered: list[str] = []
    has_comfy_kitchen = False
    for raw_line in req_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        pkg_match = re.match(r"^([A-Za-z0-9_.-]+)", line)
        if not pkg_match:
            filtered.append(line)
            continue
        pkg_norm = pkg_match.group(1).lower().replace("_", "-")
        if pkg_norm in COMFY_EXCLUDED_REQUIREMENTS:
            continue
        if pkg_norm == "comfy-kitchen":
            has_comfy_kitchen = True
            if "[" not in line.split("=", 1)[0].split(">", 1)[0].split("<", 1)[0]:
                line = re.sub(
                    r"^comfy[-_]kitchen",
                    "comfy-kitchen[cublas]",
                    line,
                    count=1,
                    flags=re.IGNORECASE,
                )
        filtered.append(line)

    if not has_comfy_kitchen:
        filtered.append(comfy_kitchen_spec)
    return filtered


def build_comfy_import_smoke_script(comfy_dir: str = COMFYUI_DIR) -> str:
    """Build real Python import + 7-node signature + VAE phase + CPU execution verification script."""
    embedded_helpers = "\n\n".join(
        inspect.getsource(fn)
        for fn in (
            configure_vae_phase,
            override_static_2x2_tiled_vae,
            _resolve_comfy_node_callable,
            _extract_comfy_node_defaults,
            _bind_comfy_node_call,
            _unpack_comfy_node_output,
            _invoke_comfy_node,
        )
    )
    return (
        "from __future__ import annotations\n"
        f"comfy_dir = {comfy_dir!r}\n"
        + dedent("""
        import contextlib
        import inspect
        import os
        import shutil
        import sys
        import types
        from collections.abc import Iterator
        from typing import Any

        _MISSING = object()
        """)
        + "\n"
        + embedded_helpers
        + "\n"
        + dedent("""
        sys.path.insert(0, comfy_dir)
        sys.argv = ['main.py', '--cpu']
        import comfy.options
        comfy.options.enable_args_parsing()

        import torch, comfy_kitchen, comfy_aimdo.host_buffer, psutil, numpy, einops, scipy, safetensors
        assert torch.version.cuda and torch.version.cuda.startswith('13.'), (
            f'Expected CUDA 13.x torch, got {torch.version.cuda}'
        )
        import comfy.cli_args, comfy.model_management, comfy.ldm.seedvr.constants
        import comfy.ldm.seedvr.vae as vae_mod
        import nodes
        import comfy_extras.nodes_seedvr as seedvr_nodes

        assert comfy.cli_args.args.cpu
        for sym in ('_ck_eligible', '_fp16_accumulate_wanted', '_offload_caches_for',
                    'SEEDVR2_MAX_SLICE_LATENTS', 'SEEDVR2_VAE_CACHE_QUANT_BYTES', 'tiled_vae'):
            assert hasattr(vae_mod, sym), f'Missing comfy.ldm.seedvr.vae.{sym}'
        for sym in ('VAELoader', 'UNETLoader', 'VAEEncodeTiled', 'VAEDecodeTiled', 'KSampler'):
            assert hasattr(nodes, sym), f'Missing nodes.{sym}'
        for sym in ('SeedVR2Preprocess', 'SeedVR2Conditioning'):
            assert hasattr(seedvr_nodes, sym), f'Missing comfy_extras.nodes_seedvr.{sym}'
        assert shutil.which('ffmpeg'), 'Missing ffmpeg in PATH'
        assert shutil.which('ffprobe'), 'Missing ffprobe in PATH'

        # Print real signatures and return declarations for all 5 pipeline execution nodes
        def _describe_returns(node_cls: Any, fn: Any) -> Any:
            if hasattr(node_cls, 'define_schema') and callable(node_cls.define_schema):
                schema = node_cls.define_schema()
                return [getattr(o, 'display_name', None) or getattr(o, 'io_type', str(o)) for o in schema.outputs]
            return getattr(node_cls, 'RETURN_TYPES', inspect.signature(fn).return_annotation)

        pre_fn = _resolve_comfy_node_callable(seedvr_nodes.SeedVR2Preprocess)
        cond_fn = _resolve_comfy_node_callable(seedvr_nodes.SeedVR2Conditioning)
        enc_fn = _resolve_comfy_node_callable(nodes.VAEEncodeTiled)
        samp_fn = _resolve_comfy_node_callable(nodes.KSampler)
        dec_fn = _resolve_comfy_node_callable(nodes.VAEDecodeTiled)
        print('BUILD_SIG SeedVR2Preprocess.execute:', inspect.signature(pre_fn), 'RETURNS:', _describe_returns(seedvr_nodes.SeedVR2Preprocess, pre_fn))
        print('BUILD_SIG SeedVR2Conditioning.execute:', inspect.signature(cond_fn), 'RETURNS:', _describe_returns(seedvr_nodes.SeedVR2Conditioning, cond_fn))
        print('BUILD_SIG VAEEncodeTiled:', inspect.signature(enc_fn), 'RETURNS:', _describe_returns(nodes.VAEEncodeTiled, enc_fn))
        print('BUILD_SIG KSampler:', inspect.signature(samp_fn), 'RETURNS:', _describe_returns(nodes.KSampler, samp_fn))
        print('BUILD_SIG VAEDecodeTiled:', inspect.signature(dec_fn), 'RETURNS:', _describe_returns(nodes.VAEDecodeTiled, dec_fn))

        # Verify configure_vae_phase and override_static_2x2_tiled_vae directly on real ComfyUI modules
        orig_offload = vae_mod._offload_caches_for
        orig_fp16 = vae_mod._fp16_accumulate_wanted
        orig_max_slice = vae_mod.SEEDVR2_MAX_SLICE_LATENTS
        orig_quant_bytes = vae_mod.SEEDVR2_VAE_CACHE_QUANT_BYTES
        orig_inter_dev = comfy.model_management.intermediate_device
        orig_tiled_vae = vae_mod.tiled_vae
        conv = vae_mod.InflatedCausalConv3d(1, 1, kernel_size=3, padding=1)
        conv.memory_limit = vae_mod.BYTEDANCE_VAE_CONV_MEM_GIB
        orig_conv_limit = conv.memory_limit
        dummy_vae_obj = types.SimpleNamespace(
            output_device=torch.device('cpu'), first_stage_model=torch.nn.Sequential(conv)
        )
        orig_out_dev = dummy_vae_obj.output_device
        dummy_5d = torch.zeros((1, 3, 1, 16, 16), dtype=torch.float32)

        with configure_vae_phase(
            vae_mod,
            fp16_conv=True,
            no_offload=True,
            max_slice=8,
            gpu_storage=True,
            mm_module=comfy.model_management,
            vae_object=dummy_vae_obj,
        ):
            assert callable(vae_mod._offload_caches_for)
            offload_val = vae_mod._offload_caches_for(1200 * 1808)
            assert type(offload_val) is bool and offload_val is False, f'Bad offload return: {offload_val!r}'
            assert callable(vae_mod._fp16_accumulate_wanted)
            fp16_val = vae_mod._fp16_accumulate_wanted(dummy_5d)
            assert type(fp16_val) is bool, f'Bad fp16 return: {fp16_val!r}'
            assert callable(comfy.model_management.intermediate_device)
            inter_dev = comfy.model_management.intermediate_device()
            assert isinstance(inter_dev, torch.device), f'Expected torch.device, got {type(inter_dev)}'
            assert isinstance(dummy_vae_obj.output_device, torch.device)
            assert conv.memory_limit == float('inf')
            assert type(vae_mod.SEEDVR2_MAX_SLICE_LATENTS) is int and vae_mod.SEEDVR2_MAX_SLICE_LATENTS == 8
            assert type(vae_mod.SEEDVR2_VAE_CACHE_QUANT_BYTES) is int and vae_mod.SEEDVR2_VAE_CACHE_QUANT_BYTES == (1 << 60)

        assert vae_mod._offload_caches_for is orig_offload
        assert vae_mod._fp16_accumulate_wanted is orig_fp16
        assert vae_mod.SEEDVR2_MAX_SLICE_LATENTS is orig_max_slice
        assert vae_mod.SEEDVR2_VAE_CACHE_QUANT_BYTES is orig_quant_bytes
        assert comfy.model_management.intermediate_device is orig_inter_dev
        assert dummy_vae_obj.output_device is orig_out_dev
        assert conv.memory_limit == orig_conv_limit

        with configure_vae_phase(
            vae_mod,
            fp16_conv=False,
            no_offload=False,
            max_slice=4,
            gpu_storage=False,
            mm_module=comfy.model_management,
            vae_object=dummy_vae_obj,
        ):
            assert callable(vae_mod._fp16_accumulate_wanted)
            assert vae_mod._fp16_accumulate_wanted(dummy_5d) is False
            assert callable(vae_mod._offload_caches_for)
            assert type(vae_mod.SEEDVR2_MAX_SLICE_LATENTS) is int and vae_mod.SEEDVR2_MAX_SLICE_LATENTS == 4

        assert vae_mod._offload_caches_for is orig_offload
        assert vae_mod._fp16_accumulate_wanted is orig_fp16
        assert vae_mod.SEEDVR2_MAX_SLICE_LATENTS is orig_max_slice
        assert vae_mod.SEEDVR2_VAE_CACHE_QUANT_BYTES is orig_quant_bytes
        assert comfy.model_management.intermediate_device is orig_inter_dev
        assert dummy_vae_obj.output_device is orig_out_dev

        tiled_sig = inspect.signature(orig_tiled_vae)
        for param_name in ('x', 'vae_model', 'tile_size', 'tile_overlap', 'encode'):
            assert param_name in tiled_sig.parameters, f'tiled_vae missing param {param_name}'
        with override_static_2x2_tiled_vae(vae_mod, tile_size_hw=(640, 960), tile_overlap_hw=(80, 112)):
            assert callable(vae_mod.tiled_vae) and vae_mod.tiled_vae is not orig_tiled_vae
        assert vae_mod.tiled_vae is orig_tiled_vae
        print('BUILD_VAE_PHASE_CONTRACT_OK')

        # Bind-verify all 7 nodes with exact ComfySeedVR2Session parameter names ($0.00 GPU gate)
        dummy_img = torch.zeros((5, 64, 64, 3), dtype=torch.float32)
        dummy_lat = {'samples': torch.zeros((1, 16, 2, 8, 8), dtype=torch.float32)}
        node_bind_checks = [
            ('VAELoader', nodes.VAELoader, {'vae_name': 'seedvr2_ema_vae_fp16.safetensors'}),
            ('UNETLoader', nodes.UNETLoader, {'unet_name': 'seedvr2_3b_mxfp8.safetensors', 'weight_dtype': 'default'}),
            ('SeedVR2Preprocess', seedvr_nodes.SeedVR2Preprocess, {
                'resized_images': dummy_img, 'images': dummy_img, 'image': dummy_img,
            }),
            ('VAEEncodeTiled', nodes.VAEEncodeTiled, {
                'pixels': dummy_img, 'vae': object(), 'tile_size': 960, 'overlap': 112,
                'temporal_size': 64, 'temporal_overlap': 8,
            }),
            ('SeedVR2Conditioning', seedvr_nodes.SeedVR2Conditioning, {
                'model': object(), 'vae_conditioning': dummy_lat, 'latent': dummy_lat, 'samples': dummy_lat,
            }),
            ('KSampler', nodes.KSampler, {
                'model': object(), 'seed': 42, 'steps': 1, 'cfg': 1.0,
                'sampler_name': 'euler', 'scheduler': 'simple',
                'positive': [], 'negative': [], 'latent_image': dummy_lat, 'denoise': 1.0,
            }),
            ('VAEDecodeTiled', nodes.VAEDecodeTiled, {
                'samples': dummy_lat, 'vae': object(), 'tile_size': 960, 'overlap': 112,
                'temporal_size': 64, 'temporal_overlap': 8,
            }),
        ]
        for label, node_cls, call_kwargs in node_bind_checks:
            fn, bound = _bind_comfy_node_call(node_cls, **call_kwargs)
            inspect.signature(fn).bind(*bound.args, **bound.kwargs)
            print(f'BUILD_BIND_OK {label}: {sorted(bound.arguments.keys())}')

        # Real CPU execution check on SeedVR2Preprocess with (5, 64, 64, 3) FP32 tensor
        pre_out = _invoke_comfy_node(
            seedvr_nodes.SeedVR2Preprocess,
            resized_images=dummy_img,
            images=dummy_img,
            image=dummy_img,
        )
        if isinstance(pre_out, tuple):
            pre_out = pre_out[0]
        assert isinstance(pre_out, torch.Tensor), f'Expected Tensor from SeedVR2Preprocess, got {type(pre_out)}'
        assert pre_out.device.type == 'cpu' and pre_out.dtype == torch.float32
        assert tuple(pre_out.shape) == (1, 5, 64, 64, 3), (
            f'Unexpected SeedVR2Preprocess output shape: {tuple(pre_out.shape)}'
        )
        print('BUILD_CPU_PREPROCESS_OK', tuple(pre_out.shape), pre_out.dtype)

        # Real CPU execution check on SeedVR2Conditioning with weightless model stub
        dummy_dit = types.SimpleNamespace(
            model=types.SimpleNamespace(
                diffusion_model=types.SimpleNamespace(
                    positive_conditioning=torch.zeros((1, 5120), dtype=torch.float32),
                    negative_conditioning=torch.zeros((1, 5120), dtype=torch.float32),
                )
            )
        )
        cond_out = _invoke_comfy_node(
            seedvr_nodes.SeedVR2Conditioning,
            model=dummy_dit,
            vae_conditioning=dummy_lat,
            latent=dummy_lat,
            samples=dummy_lat,
        )
        assert isinstance(cond_out, tuple) and len(cond_out) == 2, (
            f'Expected 2-tuple (positive, negative) from SeedVR2Conditioning, got {type(cond_out)}'
        )
        pos_cond, neg_cond = cond_out
        assert isinstance(pos_cond, list) and len(pos_cond) == 1 and isinstance(pos_cond[0], list)
        assert isinstance(neg_cond, list) and len(neg_cond) == 1 and isinstance(neg_cond[0], list)
        assert 'condition' in pos_cond[0][1] and 'condition' in neg_cond[0][1]
        assert tuple(pos_cond[0][1]['condition'].shape) == (1, 17, 2, 8, 8), (
            f'Unexpected SeedVR2Conditioning tensor shape: {tuple(pos_cond[0][1]["condition"].shape)}'
        )
        print('BUILD_CPU_CONDITIONING_OK', tuple(pos_cond[0][1]['condition'].shape))
        print('BUILD_IMPORT_SMOKE_OK', torch.__version__, torch.version.cuda)
        """)
    )


def _build_blackwell_image(lock: VersionsLock) -> modal.Image:
    """Build Modal GPU container image pinned to exact ComfyUI SHA + filtered reqs + import gate."""
    validate_tensorrt_version_policy(lock.runtime.tensorrt_spec)
    if lock.runtime.tensorrt_spec != PINNED_TENSORRT_SPEC:
        raise ValueError(f"La imagen requiere exactamente {PINNED_TENSORRT_SPEC}.")
    lock_source = resolve_versions_lock_path()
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
    upstream_requirements = f"{COMFYUI_DIR}/requirements.txt"
    filter_reqs_script = (
        "from pathlib import Path\n"
        f"COMFY_EXCLUDED_REQUIREMENTS = {tuple(sorted(COMFY_EXCLUDED_REQUIREMENTS))!r}\n"
        + inspect.getsource(filter_comfy_requirements)
        + f"src = Path({upstream_requirements!r}).read_text(encoding='utf-8')\n"
        f"out = filter_comfy_requirements(src, {lock.runtime.comfy_kitchen_spec!r})\n"
        "Path('/tmp/comfy_reqs.txt').write_text('\\n'.join(out) + '\\n', encoding='utf-8')\n"
    )
    import_smoke_script = build_comfy_import_smoke_script(COMFYUI_DIR)

    base = (
        modal.Image.debian_slim(python_version=lock.runtime.python_version)
        .apt_install("git", "curl", "ffmpeg", "libgl1", "libglib2.0-0")
        .pip_install(
            "torch",
            "torchvision",
            index_url=lock.runtime.pytorch_index_url,
        )
        .run_commands(
            f"git init {COMFYUI_DIR}",
            f"cd {COMFYUI_DIR} && git remote add origin {shlex.quote(lock.comfyui.repo)}",
            f"cd {COMFYUI_DIR} && git fetch --depth 1 origin {shlex.quote(sha)} && git checkout FETCH_HEAD",
            f"cd {COMFYUI_DIR} && test \"$(git rev-parse HEAD)\" = \"{sha}\"",
            f"python3 -c {shlex.quote(f'exec({filter_reqs_script!r})')}",
            "pip install --no-cache-dir -r /tmp/comfy_reqs.txt",
            "pip install --no-cache-dir huggingface_hub safetensors einops scipy psutil pydantic numpy",
            "pip install --no-cache-dir easydict opencv-python-headless onnxruntime transformers timm kornia",
            f"mkdir -p {APP_CODE_DIR}/crs_birefnet",
            *(
                f"curl -fsSL https://huggingface.co/ZhengPeng7/BiRefNet_lite-matting/raw/"
                f"{BIREFNET_CODE_SHA}/{name} -o {APP_CODE_DIR}/crs_birefnet/{name}"
                for name in ("birefnet.py", "BiRefNet_config.py")
            ),
            "git init /tmp/video_depth_anything",
            "git -C /tmp/video_depth_anything fetch --depth 1 "
            f"https://github.com/DepthAnything/Video-Depth-Anything.git {VIDEO_DEPTH_CODE_SHA}",
            "git -C /tmp/video_depth_anything checkout FETCH_HEAD",
            f"mkdir -p {APP_CODE_DIR} && cp -r /tmp/video_depth_anything/video_depth_anything {APP_CODE_DIR}/",
            f"cp -r /tmp/video_depth_anything/utils {APP_CODE_DIR}/video_depth_anything/",
            "sed -i 's/^from utils.util import /from .utils.util import /' "
            f"{APP_CODE_DIR}/video_depth_anything/video_depth.py",
            with_build_scratch_env(
                f"PYTHONPATH={APP_CODE_DIR} python3 -c "
                "'from video_depth_anything.video_depth import VideoDepthAnything; "
                "from crs_birefnet.birefnet import BiRefNet'"
            ),
            "rm -rf /tmp/video_depth_anything",
            with_build_scratch_env(
                f"pip install --no-cache-dir {shlex.quote(lock.runtime.pynvcodec_spec)}"
            ),
            with_build_scratch_env(
                f"pip install --no-cache-dir "
                f"{shlex.quote(lock.runtime.tensorrt_spec)} "
                f"{shlex.quote(lock.runtime.onnx_spec)}"
            ),
            with_build_scratch_env(f"python3 -c {shlex.quote(ast_check_script)}"),
            with_build_scratch_env(f"python3 -c {shlex.quote(f'exec({import_smoke_script!r})')}"),
            "rm -rf /tmp/build_inductor_cache /tmp/build_triton_cache /tmp/build_xdg_cache /tmp/build_hf_home",
        )
    )
    return _attach_core_and_lockfile(base, lock_source, runtime_env=BLACKWELL_ENV)


cpu_image = _build_cpu_image(_LOCK)
gpu_image = _build_blackwell_image(_LOCK)
nvenc_fallback_image = _build_nvenc_fallback_image(_LOCK)
blackwell_image = gpu_image


# ---------------------------------------------------------------------------
# Stage 0: Model Weight Synchronization (CPU Worker, Zero torch, Strict Timeouts)
# ---------------------------------------------------------------------------

STAGE0_TIMEOUT_S: int = 300
STAGE0_CONNECT_TIMEOUT_S: int = 15
STAGE0_READ_TIMEOUT_S: int = 60


def _validate_rife_version_policy_cpu(model_path_or_version: str | Path | None) -> None:
    """Pure-Python ADR-02 RIFE v4.26 heavy guard (zero torch import for ``cpu_image``)."""
    if not model_path_or_version:
        return
    lower = str(model_path_or_version).lower()
    if "4.26" in lower or "v426" in lower or "heavy" in lower:
        raise ValueError(
            f"PROHIBIDO (ADR-02): variante RIFE rechazada ({model_path_or_version!r}). "
            "Usar exclusivamente Practical-RIFE v4.25."
        )


def _parse_stage0_json_arg(raw: Any, *, field_name: str, expected_type: type) -> Any:
    """Parse CLI JSON string OR direct Python list/dict for Stage 0 overrides."""
    if raw is None:
        return None
    if isinstance(raw, expected_type):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        parsed = json.loads(text)
        if not isinstance(parsed, expected_type):
            raise ValueError(f"{field_name} debe ser JSON de tipo {expected_type.__name__}.")
        return parsed
    if expected_type is list and isinstance(raw, Sequence):
        return list(raw)
    raise ValueError(f"{field_name} invalido: se esperaba {expected_type.__name__} o JSON.")


@dataclass(frozen=True)
class _Stage0Weight:
    label: str
    repo: str
    filename: str
    dest: Path
    revision: str | None = None
    sha256: str | None = None
    license_id: str | None = None

    @property
    def source(self) -> list[str | None]:
        return [self.repo, self.revision, self.filename]


def _stage0_local_filename(name: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", name) or name.lower().endswith((".verified", ".")):
        raise ValueError(f"Nombre local de peso invalido: {name!r}.")
    return name


def _stage0_weight_sha256(path: Path) -> str:
    with path.open("rb") as fin:
        return hashlib.file_digest(fin, "sha256").hexdigest()


def _write_verified_marker(weight: _Stage0Weight, sha256: str) -> None:
    st = weight.dest.stat()
    payload = {
        "size_bytes": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha256, "source": weight.source,
    }
    marker = weight.dest.with_name(weight.dest.name + ".verified")
    atomic_write_bytes(marker, json.dumps(payload).encode("utf-8"))


def _stage0_cache_status(weight: _Stage0Weight) -> Literal["missing", "verified", "adopted"]:
    """Check file contents against the pinned or previously verified digest before skipping."""
    dest = weight.dest
    if not dest.is_file():
        return "missing"
    try:
        if dest.stat().st_size <= 0:
            return "missing"
        digest = _stage0_weight_sha256(dest)
    except FileNotFoundError:
        return "missing"
    if weight.sha256 is not None and digest != weight.sha256:
        return "missing"
    marker = dest.with_name(dest.name + ".verified")
    with contextlib.suppress(OSError, ValueError, AttributeError, TypeError):
        meta = json.loads(marker.read_text(encoding="utf-8"))
        if meta.get("source") == weight.source and meta.get("sha256") == digest:
            return "verified"
    if weight.sha256 is not None:
        _write_verified_marker(weight, digest)
        return "adopted"
    return "missing"


_STAGE0_HF_WORKER = """
import json
import os
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

request = json.load(sys.stdin)
operation = request["operation"]
quote = urllib.parse.quote
repo = quote(request["repo_id"], safe="/")
revision = request.get("revision")
if operation == "metadata":
    url = "https://huggingface.co/api/models/" + repo
    if revision is not None:
        url += "/revision/" + quote(revision, safe="")
else:
    url = (
        "https://huggingface.co/" + repo + "/resolve/" + quote(revision, safe="")
        + "/" + quote(request["filename"], safe="/")
    )

headers = urllib.request.Request(url)
token = os.environ.get("HF_TOKEN")
if not token and os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN") not in ("1", "true", "TRUE"):
    default_home = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "huggingface"
    hf_home = Path(os.environ.get("HF_HOME") or default_home)
    token_path = Path(os.environ.get("HF_TOKEN_PATH") or hf_home / "token")
    if token_path.is_file():
        token = token_path.read_text(encoding="utf-8").strip()
if token:
    # Do not forward the HF bearer token to a redirected CDN URL.
    headers.add_unredirected_header("Authorization", "Bearer " + token)

try:
    with urllib.request.urlopen(headers, timeout=request["io_timeout_s"]) as response:
        if operation == "metadata":
            info = json.load(response)
            result = {"revision": info["sha"], "license": (info.get("cardData") or {}).get("license")}
        else:
            path = Path(request["local_dir"]) / "weight.part"
            with path.open("wb") as stream:
                shutil.copyfileobj(response, stream, length=1024 * 1024)
            expected = response.headers.get("Content-Length")
            if expected is not None and path.stat().st_size != int(expected):
                raise OSError("Incomplete transfer")
            result = {"path": str(path)}
except Exception as exc:
    result = {"error": type(exc).__name__, "http_status": getattr(exc, "code", None)}
print(json.dumps(result))
"""


def _run_stage0_hf(operation: str, *, timeout_s: float, **request: Any) -> dict[str, Any]:
    """Bound socket inactivity and total wall time, including redirects and transfers."""
    request["io_timeout_s"] = STAGE0_CONNECT_TIMEOUT_S if operation == "metadata" else STAGE0_READ_TIMEOUT_S
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _STAGE0_HF_WORKER],
            input=json.dumps({"operation": operation, **request}),
            timeout=timeout_s,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=True,
            **hidden_subprocess_kwargs(),
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Hugging Face {operation} excedio el limite de {timeout_s:.1f}s.") from None
    except subprocess.CalledProcessError:
        raise RuntimeError(f"El proceso de Hugging Face fallo durante {operation}.") from None
    result = json.loads(proc.stdout)
    if "error" in result:
        status = result.get("http_status")
        detail = f" HTTP {status}" if status is not None else ""
        raise RuntimeError(f"Hugging Face {operation} fallo ({result['error']}{detail}).")
    return result


def _sync_weights_impl(
    *,
    hf_repo_id: str,
    span_repo_id: str,
    span_filename: str,
    span_license: str,
    sync_span: bool,
    sync_depth3d: bool,
    depth3d_models: Any,
    sync_rife: bool,
    rife_model: Any,
) -> dict[str, Any]:
    """Verify every configured source before publishing any downloaded artifact."""
    started = time.monotonic()
    deadline = started + STAGE0_TIMEOUT_S
    lock = load_versions_lock()
    root = Path(CACHE_MOUNT) / "models"
    default_seed = hf_repo_id == SEEDVR2_DEFAULT_REPO
    subdirs = {"dit": "diffusion_models", "vae": "vae"}
    weights = []
    for key, meta in lock.models.items():
        filename = _stage0_local_filename(str(meta["filename"]))
        subdir = subdirs.get(key, key)
        weights.append(_Stage0Weight(
            key, hf_repo_id, f"{subdir}/{filename}" if default_seed else filename, root / subdir / filename,
            revision=SEEDVR2_DEFAULT_REVISION if default_seed else None,
            sha256=SEEDVR2_DEFAULT_SHA256.get(filename) if default_seed else None,
            license_id="apache-2.0" if default_seed else None,
        ))

    if sync_span:
        name = _stage0_local_filename(span_filename)
        if not name.endswith(".safetensors"):
            raise ValueError("Expected a SPAN .safetensors filename.")
        default_span = span_repo_id == SPAN_DEFAULT_REPO_ID
        weights.append(_Stage0Weight(
            "span_2x", span_repo_id, name, root / "finishing" / "detail" / name,
            revision=SPAN_DEFAULT_REVISION if default_span else None,
            sha256=SPAN_DEFAULT_SHA256 if default_span and name == SPAN_DEFAULT_FILENAME else None,
            license_id=span_license,
        ))

    def add_spec(spec: dict[str, str], label: str, directory: Path) -> None:
        name = spec["filename"]
        dest = directory / _stage0_local_filename(spec.get("local_filename") or posixpath.basename(name))
        weights.append(_Stage0Weight(
            label, spec["repo_id"], name, dest, spec.get("revision"), spec.get("sha256"), spec.get("license"),
        ))

    if sync_depth3d:
        parsed = _parse_stage0_json_arg(depth3d_models, field_name="depth3d_models", expected_type=list)
        for spec in DEPTH3D_DEFAULT_MODELS if parsed is None else parsed:
            if not isinstance(spec, dict):
                raise ValueError("Cada modelo depth3d debe ser un objeto JSON.")
            key = spec.get("key") or posixpath.basename(spec["filename"])
            add_spec(spec, f"depth3d:{key}", root / "finishing" / "depth3d")

    if sync_rife:
        parsed = _parse_stage0_json_arg(rife_model, field_name="rife_model", expected_type=dict)
        spec = RIFE_V425_DEFAULT_MODEL if parsed is None else parsed
        for field in ("version", "filename", "local_filename", "repo_id"):
            _validate_rife_version_policy_cpu(spec.get(field))
        add_spec(spec, "vfi:rife_v4_25", root / "vfi" / "rife_v4_25")

    dests: set[str] = set()
    for weight in weights:
        validate_model_license_policy(weight.repo, license_id=weight.license_id, url=weight.filename)
        if not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?", weight.repo):
            raise ValueError(f"Repositorio Hugging Face invalido: {weight.repo!r}.")
        if any(part in {"", ".", ".."} for part in weight.filename.split("/")) or "\\" in weight.filename:
            raise ValueError(f"Ruta remota de peso invalida: {weight.filename!r}.")
        if weight.sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", weight.sha256):
            raise ValueError(f"SHA-256 invalido para {weight.label}.")
        cache_key = str(weight.dest).casefold()
        if cache_key in dests:
            raise ValueError(f"Destino Stage 0 duplicado: {weight.dest}.")
        dests.add(cache_key)

    def remaining_time() -> float:
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise RuntimeError("Stage 0 excedio el tiempo maximo de sincronizacion.")
        return seconds

    synced: dict[str, str] = {}
    skipped: list[str] = []
    downloaded: list[str] = []
    revisions: dict[tuple[str, str | None], str] = {}
    for weight in weights:
        cache_status = _stage0_cache_status(weight)
        if cache_status != "missing":
            if cache_status == "adopted" and not modal.is_local():
                cache_vol.commit()
            print(f"[STAGE-0] [SKIP] {weight.label} verificado en {weight.dest}", flush=True)
            skipped.append(weight.label)
        else:
            repo_key = (weight.repo, weight.revision)
            if repo_key not in revisions:
                info = _run_stage0_hf(
                    "metadata", timeout_s=min(remaining_time(), STAGE0_CONNECT_TIMEOUT_S),
                    repo_id=weight.repo, revision=weight.revision,
                )
                validate_model_license_policy(weight.repo, license_id=info["license"])
                license_id = info["license"] or weight.license_id
                if not license_id or license_id.lower() not in {"mit", "apache-2.0"}:
                    raise ValueError(f"Licencia MIT o Apache-2.0 sin confirmar para {weight.repo}.")
                revision = info["revision"]
                if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
                    raise RuntimeError(f"Hugging Face no devolvio una revision valida para {weight.repo}.")
                revisions[repo_key] = revision
            print(f"[STAGE-0] [DOWNLOAD-START] {weight.label} desde {weight.repo}/{weight.filename}", flush=True)
            with tempfile.TemporaryDirectory(prefix="crs_stage0_") as scratch:
                result = _run_stage0_hf(
                    "download", timeout_s=remaining_time(),
                    repo_id=weight.repo, filename=weight.filename, revision=revisions[repo_key],
                    local_dir=scratch,
                )
                path = Path(result["path"])
                digest = _stage0_weight_sha256(path)
                if weight.sha256 is not None and digest != weight.sha256:
                    raise RuntimeError(f"SHA-256 invalido para {weight.label}.")
                atomic_commit_file(path, weight.dest)
                _write_verified_marker(weight, digest)
            if not modal.is_local():
                cache_vol.commit()
            downloaded.append(weight.label)
            print(f"[STAGE-0] [DOWNLOAD-OK] {weight.label}", flush=True)
        synced[weight.label] = str(weight.dest)

    elapsed = round(time.monotonic() - started, 2)
    print(f"[STAGE-0] [DONE] Descargados={len(downloaded)}, omitidos={len(skipped)} ({elapsed}s).", flush=True)
    return {
        "status": "ok", "comfyui_sha": lock.comfyui.commit_sha, "weights": synced,
        "downloaded": downloaded, "skipped": skipped, "elapsed_s": elapsed,
    }


@app.function(
    image=cpu_image,
    cpu=2.0,
    memory=4096,
    scaledown_window=5,
    timeout=STAGE0_TIMEOUT_S,
    retries=0,
    max_containers=1,
    volumes={CACHE_MOUNT: cache_vol},
)
def stage0_sync_weights(
    hf_repo_id: str = SEEDVR2_DEFAULT_REPO,
    span_repo_id: str = SPAN_DEFAULT_REPO_ID,
    span_filename: str = SPAN_DEFAULT_FILENAME,
    span_license: str = SPAN_DEFAULT_LICENSE,
    sync_span: bool = True,
    sync_depth3d: bool = True,
    depth3d_models: str | None = None,
    sync_rife: bool = True,
    rife_model: str | None = None,
) -> dict[str, Any]:
    """Verify or download locked SeedVR2, SPAN 2x, Level 2 3D, and MIT RIFE v4.25 weights.

    CLI-compatible signature (``modal run core/vsr_cloud/modal_app.py::stage0_sync_weights``):
    pass optional ``depth3d_models`` / ``rife_model`` overrides as JSON strings (or Python objects
    when invoked programmatically).
    """
    return _sync_weights_impl(
        hf_repo_id=hf_repo_id,
        span_repo_id=span_repo_id,
        span_filename=span_filename,
        span_license=span_license,
        sync_span=sync_span,
        sync_depth3d=sync_depth3d,
        depth3d_models=depth3d_models,
        sync_rife=sync_rife,
        rife_model=rife_model,
    )


# ---------------------------------------------------------------------------
# Stage 1: Probe, Audio Extraction (-drc_scale 0), & Lossless MKV Chunking
# ---------------------------------------------------------------------------


STAGE1_CPU_MEMORY_MIB: int = 16384
STAGE1_CPU_RETRIES: int = 0


@app.function(
    image=cpu_image,
    cpu=(2.0, 4.0),
    memory=STAGE1_CPU_MEMORY_MIB,
    retries=STAGE1_CPU_RETRIES,
    scaledown_window=5,
    timeout=1200,
    volumes={WORK_MOUNT: work_vol},
)
def stage1_prepare_chunks(
    job_id: str,
    input_relpath: str,
    total_frames: int,
    fps_num: int = 30000,
    fps_den: int = 1001,
    vsr_routing_mode: str = DEFAULT_VSR_ROUTING_MODE,
) -> dict[str, Any]:
    """Extract lossless audio (``-drc_scale 0``), run O(1) ADR-10 router, and stream ``seg_XXXX.mkv`` chunks."""
    work_dir = Path(WORK_MOUNT) / job_id
    seg_dir = work_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    input_path = Path(WORK_MOUNT) / input_relpath
    safe_job = re.sub(r"[^A-Za-z0-9._-]+", "_", job_id).strip("_") or "stage1"
    # Stage temp files directly on /work (never /tmp tmpfs which counts against container RAM)
    audio_tmp = work_dir / f".{safe_job}_audio.wav.tmp"
    audio_dest = work_dir / "audio_48k_f32.wav"

    fps = Fraction(fps_num, fps_den)
    chunks = plan_stage1_chunks(total_frames)
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    source_meta = probe_video_stream_metadata(input_path)

    # ADR-10 Phase A+: O(1)-RAM streaming 320x240 proxy adaptive 2.0x/2.5x routing strictly on camera cuts
    norm_routing = normalize_vsr_routing_mode(vsr_routing_mode)
    routing_plan = classify_video_routing(
        input_path,
        routing_mode=norm_routing,
        chunk_useful_ranges=[(c.segment_index, c.useful_start, c.useful_end) for c in chunks],
    )
    gc.collect()

    try:
        cmd = build_stage1_audio_extract_cmd(str(input_path), str(audio_tmp))
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, **hidden_subprocess_kwargs())
        if proc.returncode != 0:
            raise RuntimeError(f"Stage 1 audio extract failed: {proc.stderr.strip()}")
        atomic_commit_file(audio_tmp, audio_dest)
    finally:
        audio_tmp.unlink(missing_ok=True)
        gc.collect()

    # Process strictly 1 segment at a time (max 1 concurrent ffmpeg) and clean temp immediately per segment
    for ch in chunks:
        seg_name = f"seg_{ch.segment_index:04d}.mkv"
        tmp_mkv = seg_dir / f".{safe_job}_{seg_name}.tmp"
        try:
            seg_cmd = build_stage1_segment_mkv_cmd(str(input_path), str(tmp_mkv), ch, fps=fps)
            seg_proc = subprocess.run(
                seg_cmd, capture_output=True, text=True, check=False, **hidden_subprocess_kwargs()
            )
            if seg_proc.returncode != 0:
                raise RuntimeError(
                    f"Stage 1 lossless chunk {seg_name} failed: {seg_proc.stderr.strip()}"
                )
            atomic_commit_file(tmp_mkv, seg_dir / seg_name)
        finally:
            tmp_mkv.unlink(missing_ok=True)
            gc.collect()

    src_w = int(source_meta.get("width") or 0)
    src_h = int(source_meta.get("height") or 0)
    tgt_w, tgt_h = resolve_vsr_target_resolution(src_w, src_h)
    manifest = {
        "job_id": job_id,
        "input_relpath": input_relpath,
        "fps": format_rational_fps(fps),
        "source_width": src_w,
        "source_height": src_h,
        "target_width": tgt_w,
        "target_height": tgt_h,
        "sar": source_meta.get("sar", "1:1"),
        "dar": source_meta.get("dar", ""),
        "total_frames": total_frames,
        "vsr_routing_mode": norm_routing,
        "routing_plan": routing_plan.to_dict(),
        "chunk_count": len(chunks),
        "chunks": [
            {
                "segment_index": c.segment_index,
                "mkv_filename": f"seg_{c.segment_index:04d}.mkv",
                "useful_start": c.useful_start,
                "useful_end": c.useful_end,
                "read_start": c.read_start,
                "read_end": c.read_end,
                "prepend_repeat": c.prepend_repeat,
                "append_repeat": c.append_repeat,
                "trim_left": c.trim_left,
                "trim_right": c.trim_right,
                "useful_count": c.useful_count,
                "total_model_frames": c.total_model_frames,
                "work_scale": routing_plan.per_chunk_scale.get(c.segment_index, "2.5x"),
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
# Stage 2 + Hot RTX Seal: Resident ComfyUI Headless SeedVR2Worker (Blackwell)
# ---------------------------------------------------------------------------


@app.cls(
    image=gpu_image,
    gpu="RTX-PRO-6000",
    cpu=(2.0, 4.0),
    memory=40960,
    scaledown_window=5,
    enable_memory_snapshot=False,
    retries=0,
    timeout=1800,
    volumes={
        CACHE_MOUNT: cache_vol.read_only(),
        WORK_MOUNT: work_vol,
    },
)
class SeedVR2Worker:
    """Zero-Idle Resident ComfyUI + SeedVR2-3B MXFP8 Worker on RTX-PRO-6000.

    - ``seedvr2-cache-v2`` mounted strictly ``read_only()``; NEVER calls ``vol.reload()``
      mid-wave inside active concurrent workers (ADR-03).
    - 40 GiB host RAM (``memory=40960``), ``enable_memory_snapshot=False``, ``retries=0``
      to prevent SIGKILL 137 snapshot-restore loops on 600f + 3D + SPAN + RIFE segments.
    """

    @modal.enter()
    def setup_cpu(self) -> None:
        self.lock = load_versions_lock()
        self.sm_arch = "sm_120"
        self.session: ComfySeedVR2Session | None = None
        self.nvcodec_probe: NvCodecProbeResult | None = None

    @modal.enter()
    def setup_gpu(self) -> None:
        if not hasattr(self, "lock") or self.lock is None:
            self.lock = load_versions_lock()
        self.session = ComfySeedVR2Session(lock=self.lock, comfy_dir=Path(COMFYUI_DIR))
        self.session.boot()
        self.sm_arch = self.session.sm_arch
        self.nvcodec_probe = self.session.nvcodec_probe

    def _configure_vae_phase(
        self,
        fp16_conv: bool,
        no_offload: bool,
        max_slice: int,
        gpu_storage: bool,
    ) -> contextlib.AbstractContextManager[dict[str, Any]]:
        assert self.session is not None
        return configure_vae_phase(
            self.session.vae_mod,
            fp16_conv=fp16_conv,
            no_offload=no_offload,
            max_slice=max_slice,
            gpu_storage=gpu_storage,
            mm_module=self.session.mm,
            vae_object=self.session.vae,
        )

    @modal.method()
    def process_segment(
        self,
        job_id: str,
        segment_index: int,
        width: int = 1800,
        height: int = 1200,
        fps_num: int = 30000,
        fps_den: int = 1001,
        cinema_finish_preset: str = "Archival Puro (Bypass 100%)",
        cinema_finish_overrides: dict[str, Any] | None = None,
        cinema_finish_profile_name: str | None = None,
        vae_accel_mode: str | None = None,
        vae_decoder_backend: str | None = None,
        vsr_routing_mode: str = DEFAULT_VSR_ROUTING_MODE,
        enable_rife: bool = False,
    ) -> dict[str, Any]:
        """Run real ComfyUI + SeedVR2-3B MXFP8 inference on Stage 1 ``seg_XXXX.mkv``."""
        assert self.session is not None

        job_dir = Path(WORK_MOUNT) / job_id
        seg_dir = job_dir / "segments"
        prefix = f"seg_{segment_index:04d}"
        print(
            f"[SeedVR2Worker] {prefix} {format_cinema_finish_log_label(cinema_finish_preset, cinema_finish_overrides, cinema_finish_profile_name)} "
            f"enable_rife={enable_rife}",
            flush=True,
        )
        manifest = json.loads((job_dir / "stage1_manifest.json").read_text(encoding="utf-8"))
        chunk = manifest["chunks"][segment_index]

        input_mkv = seg_dir / str(chunk.get("mkv_filename", f"{prefix}.mkv"))
        if not input_mkv.is_file():
            raise FileNotFoundError(
                f"Missing Stage 1 lossless segment MKV at {input_mkv} (zero .pt fallback)."
            )

        fps = _parse_ratio_fraction(manifest.get("fps")) or Fraction(fps_num, fps_den)
        output_mp4 = seg_dir / f"{prefix}.mp4"
        vfi_decisions_file = (seg_dir / f"{prefix}_vfi_decisions.json") if enable_rife else None
        expected_useful = int(chunk["useful_end"]) - int(chunk["useful_start"])
        eff_routing = manifest.get("vsr_routing_mode", vsr_routing_mode)
        work_scale = chunk.get("work_scale")

        # Defensive VSR target resolution guard: never let SD inputs (<= 720x576) run at SD target
        src_w = int(manifest.get("source_width") or 0)
        src_h = int(manifest.get("source_height") or 0)
        if src_w <= 0 or src_h <= 0:
            with contextlib.suppress(Exception):
                seg_meta = probe_video_stream_metadata(input_mkv)
                src_w = int(seg_meta.get("width") or 0)
                src_h = int(seg_meta.get("height") or 0)
        resolved_w, resolved_h = enforce_vsr_target_resolution(
            width,
            height,
            src_w=src_w or None,
            src_h=src_h or None,
            scale_tier=work_scale if work_scale in ("2.0x", "2.5x") else None,
        )

        # Lane 1: Stage MKV into bounded /tmp scratch so Volume read does not stall GPU
        prefetched = stage_segment_to_tmp(
            input_mkv,
            segment_index=segment_index,
            tmp_root=Path(tempfile.gettempdir()),
            meta={"chunk": chunk},
        )
        try:
            telemetry = run_seedvr2_video_inference(
                self.session,
                video_path=prefetched.local_mkv_path,
                output_stage2_path=output_mp4,
                target_h=resolved_h,
                target_w=resolved_w,
                fps=fps,
                trim_left=int(chunk["trim_left"]),
                trim_right=int(chunk["trim_right"]),
                prepend_repeat=int(chunk.get("prepend_repeat", 0)),
                expected_useful_frames=expected_useful,
                lock=self.lock,
                cinema_finish_preset=cinema_finish_preset,
                cinema_finish_overrides=cinema_finish_overrides,
                cinema_finish_profile_name=cinema_finish_profile_name,
                frame_index_offset=int(chunk["useful_start"]),
                sar=manifest.get("sar", "1:1"),
                dar=manifest.get("dar"),
                vae_accel_mode=vae_accel_mode,
                vae_decoder_backend=vae_decoder_backend,
                vsr_routing_mode=eff_routing,
                work_scale_override=work_scale,
                nvcodec_probe=getattr(self, "nvcodec_probe", None),
                enable_rife=enable_rife,
                vfi_decisions_path=vfi_decisions_file,
                use_rife_right_overlap=int(chunk.get("read_end", chunk["useful_end"])) > int(chunk["useful_end"]),
                mega_cache_commit_cb=work_vol.commit,
            )
        finally:
            if prefetched.scratch_dir is not None:
                shutil.rmtree(prefetched.scratch_dir, ignore_errors=True)
            gc.collect()
            release_cuda_vram()

        if vfi_decisions_file is not None and vfi_decisions_file.is_file():
            telemetry["vfi_decisions_relpath"] = f"{job_id}/segments/{vfi_decisions_file.name}"

        telemetry["lane1_prefetch_s"] = prefetched.prefetch_s
        accel_obj = getattr(self.session, "vae_accelerator", None)
        if accel_obj is not None and hasattr(accel_obj, "save_mega_cache"):
            saved = accel_obj.save_mega_cache(commit_cb=None)
            if saved:
                telemetry["mega_cache_saved"] = True

        payload = {
            "job_id": job_id,
            "segment_index": segment_index,
            **telemetry,
        }
        atomic_write_bytes(
            seg_dir / f"{prefix}.done.json",
            json.dumps(payload, indent=2).encode("utf-8"),
        )
        work_vol.commit()
        del manifest, chunk
        gc.collect()
        release_cuda_vram()
        return payload

    @modal.method()
    def process_segments_wave(
        self,
        job_id: str,
        segment_indices: list[int],
        width: int = 1800,
        height: int = 1200,
        fps_num: int = 30000,
        fps_den: int = 1001,
        cinema_finish_preset: str = "Archival Puro (Bypass 100%)",
        cinema_finish_overrides: dict[str, Any] | None = None,
        cinema_finish_profile_name: str | None = None,
        vae_accel_mode: str | None = None,
        vae_decoder_backend: str | None = None,
        vsr_routing_mode: str = DEFAULT_VSR_ROUTING_MODE,
        enable_rife: bool = False,
    ) -> list[dict[str, Any]]:
        """Execute multiple segments on one warm worker via overlapped 3-lane Zero-Idle pipeline."""
        assert self.session is not None
        job_dir = Path(WORK_MOUNT) / job_id
        seg_dir = job_dir / "segments"
        manifest = json.loads((job_dir / "stage1_manifest.json").read_text(encoding="utf-8"))
        fps = _parse_ratio_fraction(manifest.get("fps")) or Fraction(fps_num, fps_den)
        eff_routing = manifest.get("vsr_routing_mode", vsr_routing_mode)
        tmp_root = Path(tempfile.gettempdir())

        def _prefetch(seg_idx: int) -> Any:
            prefix = f"seg_{seg_idx:04d}"
            chunk = manifest["chunks"][seg_idx]
            src_mkv = seg_dir / str(chunk.get("mkv_filename", f"{prefix}.mkv"))
            if not src_mkv.is_file():
                raise FileNotFoundError(f"Missing Stage 1 lossless segment MKV at {src_mkv}.")
            return stage_segment_to_tmp(
                src_mkv, segment_index=seg_idx, tmp_root=tmp_root, meta={"chunk": chunk}
            )

        def _infer(prefetched: Any) -> Lane2Result:
            seg_idx = int(prefetched.segment_index)
            prefix = f"seg_{seg_idx:04d}"
            chunk = prefetched.meta["chunk"]
            expected_useful = int(chunk["useful_end"]) - int(chunk["useful_start"])
            temp_out = (prefetched.scratch_dir or tmp_root) / f"{prefix}.mp4"
            vfi_decisions_file = (seg_dir / f"{prefix}_vfi_decisions.json") if enable_rife else None
            work_scale = chunk.get("work_scale")
            src_w = int(manifest.get("source_width") or 0)
            src_h = int(manifest.get("source_height") or 0)
            resolved_w, resolved_h = enforce_vsr_target_resolution(
                width,
                height,
                src_w=src_w or None,
                src_h=src_h or None,
                scale_tier=work_scale if work_scale in ("2.0x", "2.5x") else None,
            )
            print(
                f"[SeedVR2Worker] {prefix} {format_cinema_finish_log_label(cinema_finish_preset, cinema_finish_overrides, cinema_finish_profile_name)} "
                f"enable_rife={enable_rife}",
                flush=True,
            )
            try:
                telemetry = run_seedvr2_video_inference(
                    self.session,
                    video_path=prefetched.local_mkv_path,
                    output_stage2_path=temp_out,
                    target_h=resolved_h,
                    target_w=resolved_w,
                    fps=fps,
                    trim_left=int(chunk["trim_left"]),
                    trim_right=int(chunk["trim_right"]),
                    prepend_repeat=int(chunk.get("prepend_repeat", 0)),
                    expected_useful_frames=expected_useful,
                    lock=self.lock,
                    cinema_finish_preset=cinema_finish_preset,
                    cinema_finish_overrides=cinema_finish_overrides,
                    cinema_finish_profile_name=cinema_finish_profile_name,
                    frame_index_offset=int(chunk["useful_start"]),
                    sar=manifest.get("sar", "1:1"),
                    dar=manifest.get("dar"),
                    vae_accel_mode=vae_accel_mode,
                    vae_decoder_backend=vae_decoder_backend,
                    vsr_routing_mode=eff_routing,
                    work_scale_override=chunk.get("work_scale"),
                    nvcodec_probe=getattr(self, "nvcodec_probe", None),
                    enable_rife=enable_rife,
                    vfi_decisions_path=vfi_decisions_file,
                    use_rife_right_overlap=int(chunk.get("read_end", chunk["useful_end"])) > int(chunk["useful_end"]),
                    mega_cache_commit_cb=work_vol.commit,
                )
            finally:
                gc.collect()
                release_cuda_vram()
            if vfi_decisions_file is not None and vfi_decisions_file.is_file():
                telemetry["vfi_decisions_relpath"] = f"{job_id}/segments/{vfi_decisions_file.name}"
            telemetry["job_id"] = job_id
            accel_obj = self.session.vae_accelerator
            if accel_obj is not None and accel_obj.save_mega_cache():
                telemetry["mega_cache_saved"] = True
            return Lane2Result(
                segment_index=seg_idx,
                temp_output_path=temp_out,
                dest_output_path=seg_dir / f"{prefix}.mp4",
                done_json_path=seg_dir / f"{prefix}.done.json",
                telemetry=telemetry,
                scratch_dir=prefetched.scratch_dir,
            )

        def _commit(res: Lane2Result) -> dict[str, Any]:
            return commit_lane3_segment(
                res,
                atomic_commit_fn=atomic_commit_file,
                atomic_write_bytes_fn=atomic_write_bytes,
                vol_commit_cb=work_vol.commit,
            )

        pipeline = ThreeLaneZeroIdlePipeline(
            prefetch_fn=_prefetch,
            gpu_infer_fn=_infer,
            commit_fn=_commit,
            max_prefetch_queue=1,
            max_commit_queue=2,
        )
        return pipeline.run(segment_indices)

    @modal.method()
    def hot_rtx_seal(
        self,
        job_id: str,
        concat_list_relpath: str,
        audio_relpath: str = "",
        fps_num: int = 30000,
        fps_den: int = 1001,
        sar: str = "1:1",
        dar: str | None = None,
        post_seedvr2_unpad: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """GPU Stage 3 Hot RTX Seal (used when crop unpad requires NVENC or as fallback)."""
        return _execute_stage3_seal(
            job_id=job_id,
            concat_list_path=Path(WORK_MOUNT) / concat_list_relpath,
            audio_path=(Path(WORK_MOUNT) / audio_relpath) if audio_relpath else None,
            fps=Fraction(fps_num, fps_den),
            sar=sar,
            dar=dar,
            post_seedvr2_unpad=post_seedvr2_unpad,
            seal_lane="hot_rtx_seal",
        )


# Backward-compatible symbol alias for Milestone 1.1/1.2 callers
Stage2Worker = SeedVR2Worker


def _execute_stage3_seal(
    *,
    job_id: str,
    concat_list_path: Path,
    audio_path: Path | None = None,
    fps: Fraction,
    sar: str,
    dar: str | None = None,
    post_seedvr2_unpad: dict[str, int] | None = None,
    seal_lane: str,
    work_mount: Path = Path(WORK_MOUNT),
    tmp_root: Path | None = None,
    vol_commit_cb: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Copy Stage 2 segments to local ``/tmp``, concat into ONE ``master_video.mp4``, and commit to ``/work/{job_id}/``.

    When ``post_seedvr2_unpad`` is absent (standard production), runs pure stream-copy
    (``ffmpeg -f concat -safe 0 -i list.txt -c copy -movflags +write_colr+faststart``) in
    ~15-25s on a cheap CPU container (< $0.01), avoiding GPU re-encoding and duplicate cloud muxing.
    Local audio mastering & dual deliverables (.mkv FLAC 24-bit + .mp4 AAC 320k) run locally with ``-c:v copy``.
    """
    _ = audio_path
    t0 = time.monotonic()
    safe_job = re.sub(r"[^A-Za-z0-9._-]+", "_", job_id).strip("_") or "stage3"
    job_dir = Path(work_mount) / job_id
    dest_video = job_dir / "master_video.mp4"
    commit_fn = vol_commit_cb if vol_commit_cb is not None else work_vol.commit

    segment_paths = _parse_concat_list_paths(concat_list_path)
    stage3_tmp_dir = Path(
        tempfile.mkdtemp(
            prefix=f"{safe_job}_stage3_",
            dir=str(tmp_root) if tmp_root is not None else None,
        )
    )
    local_list_path = stage3_tmp_dir / "list.txt"
    tmp_video = stage3_tmp_dir / "master_video.mp4"

    try:
        # 1. Copy all Stage 2 segments from Modal Volume FUSE into fast container-local /tmp
        t_copy0 = time.monotonic()
        local_list_lines: list[str] = []
        for idx, src_seg in enumerate(segment_paths):
            if not src_seg.is_file():
                raise FileNotFoundError(f"Segmento Stage 2 faltante para Stage 3: {src_seg}")
            suffix = src_seg.suffix or ".mp4"
            local_seg = stage3_tmp_dir / f"seg_{idx:04d}{suffix}"
            shutil.copyfile(src_seg, local_seg)
            escaped = local_seg.as_posix().replace("'", "'\\''")
            local_list_lines.append(f"file '{escaped}'\n")
        local_list_path.write_text("".join(local_list_lines), encoding="utf-8")
        copy_s = round(time.monotonic() - t_copy0, 3)

        # 2. Probe local metadata and verify geometry / SAR / DAR
        input_meta = probe_video_stream_metadata(local_list_path, concat=True)
        input_fps = _parse_ratio_fraction(input_meta["r_frame_rate"])
        if input_fps == 2 * fps:
            fps = input_fps
        unpad = post_seedvr2_unpad or {}
        final_w = int(input_meta["width"]) - int(unpad.get("left", 0)) - int(unpad.get("right", 0))
        final_h = int(input_meta["height"]) - int(unpad.get("top", 0)) - int(unpad.get("bottom", 0))
        crop_filter = build_post_seedvr2_unpad_crop_filter(post_seedvr2_unpad)
        if min(final_w, final_h) < 2 or final_w % 2 or final_h % 2:
            raise ValueError("El recorte Stage 3 deja un lienzo invalido para HEVC 4:2:0.")
        sar, dar = resolve_output_sar_dar(
            final_w,
            final_h,
            sar=sar,
            dar=dar,
            source_sar=input_meta["sar"],
            source_dar=(
                input_meta["dar"]
                if crop_filter is None and (not _parse_ratio_fraction(sar) or sar == "1:1")
                else None
            ),
        )

        # 3. Single master_video.mp4 via ultrafast local -c copy (or NVENC only when crop_filter requires re-encode)
        t_mux0 = time.monotonic()
        if crop_filter is None:
            codec_name = str(input_meta.get("codec_name") or "").lower()
            v_cmd = build_stage3_concat_copy_cmd(
                str(local_list_path),
                str(tmp_video),
                dar=dar,
                include_hvc1_tag=(codec_name in ("", "hevc")),
            )
            step_label = "Stage 3 concat -c copy"
        else:
            if seal_lane == "stage3_cpu_seal":
                raise RuntimeError(
                    "stage3_cpu_seal no ejecuta recorte NVENC (post_seedvr2_unpad); usar carril GPU."
                )
            v_cmd = build_stage3_master_nvenc_cmd(
                str(local_list_path),
                str(tmp_video),
                fps=fps,
                sar=sar,
                dar=dar,
                post_seedvr2_unpad=post_seedvr2_unpad,
            )
            step_label = "Stage 3 Master NVENC unpad"

        proc_v = subprocess.run(
            v_cmd, capture_output=True, text=True, check=False, **hidden_subprocess_kwargs()
        )
        if proc_v.returncode != 0:
            raise RuntimeError(f"{step_label} failed: {proc_v.stderr.strip()}")
        concat_s = round(time.monotonic() - t_mux0, 3)

        # 4. Atomic move to /work/{job_id}/master_video.mp4 and single Volume commit
        t_commit0 = time.monotonic()
        committed_video = atomic_commit_file(tmp_video, dest_video)
        video_size = committed_video.stat().st_size
        commit_fn()
        commit_s = round(time.monotonic() - t_commit0, 3)
    finally:
        shutil.rmtree(stage3_tmp_dir, ignore_errors=True)

    return {
        "status": "ok",
        "seal_lane": seal_lane,
        "copy_mode": crop_filter is None,
        "segments_copied": len(segment_paths),
        "master_video": str(committed_video),
        "master_video_relpath": f"{job_id}/master_video.mp4",
        "master_mp4": str(committed_video),
        "master_mp4_relpath": f"{job_id}/master_video.mp4",
        "video_size_bytes": video_size,
        "copy_s": copy_s,
        "concat_s": concat_s,
        "commit_s": commit_s,
        "fps": format_rational_fps(fps),
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Stage 3 Dedicated CPU Seal (< $0.01, ~15-25s) + Multi-GPU Fallback (NEVER A10G)
# ---------------------------------------------------------------------------


@app.function(
    image=cpu_image,
    cpu=(2.0, 4.0),
    memory=(4096, 8192),
    scaledown_window=5,
    enable_memory_snapshot=False,
    timeout=600,
    volumes={WORK_MOUNT: work_vol},
)
def stage3_cpu_seal(
    job_id: str,
    concat_list_relpath: str,
    audio_relpath: str = "",
    fps_num: int = 30000,
    fps_den: int = 1001,
    sar: str = "1:1",
    dar: str | None = None,
    post_seedvr2_unpad: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Primary ultrafast Stage 3 CPU Seal: local ``/tmp`` ``-c copy`` -> single ``master_video.mp4``."""
    return _execute_stage3_seal(
        job_id=job_id,
        concat_list_path=Path(WORK_MOUNT) / concat_list_relpath,
        audio_path=(Path(WORK_MOUNT) / audio_relpath) if audio_relpath else None,
        fps=Fraction(fps_num, fps_den),
        sar=sar,
        dar=dar,
        post_seedvr2_unpad=post_seedvr2_unpad,
        seal_lane="stage3_cpu_seal",
    )


@app.function(
    image=nvenc_fallback_image,
    gpu=STAGE3_FALLBACK_GPUS,
    cpu=(2.0, 4.0),
    memory=(8192, 16384),
    scaledown_window=5,
    enable_memory_snapshot=False,
    timeout=900,
    volumes={WORK_MOUNT: work_vol},
)
def stage3_fallback_seal(
    job_id: str,
    concat_list_relpath: str,
    audio_relpath: str = "",
    fps_num: int = 30000,
    fps_den: int = 1001,
    sar: str = "1:1",
    dar: str | None = None,
    post_seedvr2_unpad: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Secondary Stage 3 fallback across L4/A10/T4/L40S when CPU seal is unavailable or crop requires NVENC."""
    return _execute_stage3_seal(
        job_id=job_id,
        concat_list_path=Path(WORK_MOUNT) / concat_list_relpath,
        audio_path=(Path(WORK_MOUNT) / audio_relpath) if audio_relpath else None,
        fps=Fraction(fps_num, fps_den),
        sar=sar,
        dar=dar,
        post_seedvr2_unpad=post_seedvr2_unpad,
        seal_lane="fallback_multi_gpu",
    )


# ---------------------------------------------------------------------------
# Mandatory Real Silicon Canary Entrypoint: canary_129f (timeout=480s)
# ---------------------------------------------------------------------------


@app.function(
    image=gpu_image,
    gpu="RTX-PRO-6000",
    cpu=(2.0, 4.0),
    memory=40960,
    scaledown_window=5,
    enable_memory_snapshot=False,
    retries=0,
    timeout=480,
    volumes={
        CACHE_MOUNT: cache_vol.read_only(),
        WORK_MOUNT: work_vol,
    },
)
def canary_129f(
    input_relpath: str = "",
    stem: str = "canary_129f",
    target_h: int = 1200,
    target_w: int = 1800,
    fps_num: int = 30000,
    fps_den: int = 1001,
    sar: str = "",
    dar: str = "",
    start_sec: float = 0.0,
    cinema_finish_preset: str = "Archival Puro (Bypass 100%)",
    cinema_finish_overrides: dict[str, Any] | None = None,
    cinema_finish_profile_name: str | None = None,
    vae_accel_mode: str = DEFAULT_VAE_ACCEL_MODE,
    vae_decoder_backend: str = DEFAULT_VAE_DECODER_BACKEND,
    vsr_routing_mode: str = DEFAULT_VSR_ROUTING_MODE,
    enable_rife: bool = False,
) -> dict[str, Any]:
    """Run real 129-frame CFR 30000/1001 (or 258f 60000/1001 with RIFE v4.25) canary and seal 10-bit MP4."""
    t0 = time.monotonic()
    lock = load_versions_lock()
    ast_res = run_build_time_vae_smoke_test(COMFYUI_DIR)

    if start_sec < 0.0:
        raise ValueError(f"canary_129f start_sec must be >= 0.0, got {start_sec}")

    if not input_relpath:
        raise ValueError(
            "canary_129f requires a real uploaded video path (input_relpath) on Volume v2."
        )
    source_path = Path(WORK_MOUNT) / input_relpath
    if not source_path.is_file():
        raise FileNotFoundError(f"Uploaded canary source video not found at {source_path}")

    source_meta = probe_video_stream_metadata(source_path)
    duration_s = float(source_meta.get("duration_s") or 0.0)
    if start_sec > 0.0 and duration_s > 0.0 and start_sec >= duration_s:
        raise ValueError(
            f"canary_129f start_sec={start_sec:.3f}s exceeds video duration {duration_s:.3f}s."
        )
    effective_sar, effective_dar = resolve_output_sar_dar(
        target_w,
        target_h,
        sar=sar,
        dar=dar,
        source_sar=str(source_meta.get("sar") or ""),
        source_dar=str(source_meta.get("dar") or ""),
    )
    fps = Fraction(fps_num, fps_den)
    seal_fps = 2 * fps if enable_rife else fps
    expected_sealed_frames = 258 if enable_rife else 129

    session = ComfySeedVR2Session(
        lock=lock,
        comfy_dir=Path(COMFYUI_DIR),
        vae_accel_mode=vae_accel_mode,
        vae_decoder_backend=vae_decoder_backend,
    )
    session.boot()

    safe_stem = "".join(c if (c.isalnum() or c in "-_") else "_" for c in (stem or "canary_129f"))
    s2_out = Path(f"/tmp/{safe_stem}_canary_129f_s2.mp4")
    tmp_vfi_decisions = Path(f"/tmp/{safe_stem}_canary_129f_vfi_decisions.json") if enable_rife else None

    inference_report = run_seedvr2_video_inference(
        session,
        video_path=source_path,
        output_stage2_path=s2_out,
        target_h=target_h,
        target_w=target_w,
        fps=fps,
        start_sec=start_sec,
        max_frames=129,
        force_cfr_fps=fps,
        expected_useful_frames=129,
        sar=effective_sar,
        dar=effective_dar or None,
        lock=lock,
        cinema_finish_preset=cinema_finish_preset,
        cinema_finish_overrides=cinema_finish_overrides,
        cinema_finish_profile_name=cinema_finish_profile_name,
        vae_accel_mode=vae_accel_mode,
        vae_decoder_backend=vae_decoder_backend,
        vsr_routing_mode=vsr_routing_mode,
        nvcodec_probe=session.nvcodec_probe,
        enable_rife=enable_rife,
        vfi_decisions_path=tmp_vfi_decisions,
        mega_cache_commit_cb=work_vol.commit,
    )
    if session.vae_accelerator is not None:
        if session.vae_accelerator.save_mega_cache(commit_cb=None):
            inference_report["mega_cache_saved"] = True

    # Seal 10-bit BT.709 Master directly into /work/canary/<stem>/ cloning SAR/DAR
    # (60 Mbps @ 60000/1001 when enable_rife=True, 45 Mbps @ 30000/1001 otherwise)
    canary_dir = Path(WORK_MOUNT) / "canary" / safe_stem
    canary_dir.mkdir(parents=True, exist_ok=True)
    concat_file = Path(f"/tmp/{safe_stem}_canary_concat.txt")
    concat_file.write_text(f"file '{s2_out}'\n", encoding="utf-8")

    tmp_sealed = Path(f"/tmp/{safe_stem}_canary_129f.mp4.tmp")
    s3_cmd = build_stage3_master_nvenc_cmd(
        str(concat_file),
        str(tmp_sealed),
        fps=seal_fps,
        sar=effective_sar,
        dar=effective_dar or None,
    )
    p3 = subprocess.run(
        s3_cmd, capture_output=True, text=True, check=False, **hidden_subprocess_kwargs()
    )
    if p3.returncode != 0:
        raise RuntimeError(f"Canary Stage 3 Master NVENC failed: {p3.stderr.strip()}")

    dest_mp4 = atomic_commit_file(tmp_sealed, canary_dir / f"{safe_stem}_canary_129f.mp4")
    vfi_decisions_relpath: str | None = None
    if tmp_vfi_decisions is not None and tmp_vfi_decisions.is_file():
        dest_vfi = atomic_commit_file(
            tmp_vfi_decisions, canary_dir / f"{safe_stem}_canary_129f_vfi_decisions.json"
        )
        vfi_decisions_relpath = f"canary/{safe_stem}/{dest_vfi.name}"

    sealed_meta = probe_video_stream_metadata(dest_mp4)
    verified_frames = int(sealed_meta["nb_read_packets"])
    if verified_frames != expected_sealed_frames:
        raise RuntimeError(
            f"Canary sealed MP4 frame count mismatch: {verified_frames} != {expected_sealed_frames}"
        )
    if int(sealed_meta["width"]) != target_w or int(sealed_meta["height"]) != target_h:
        raise RuntimeError(
            f"Canary sealed MP4 resolution mismatch: "
            f"{sealed_meta['width']}x{sealed_meta['height']} != {target_w}x{target_h}"
        )

    remote_relpath = f"canary/{safe_stem}/{dest_mp4.name}"
    work_vol.commit()

    return {
        **inference_report,
        "status": "PASS" if (ast_res.passed and verified_frames == expected_sealed_frames) else "FAIL",
        "frames": expected_sealed_frames,
        "width": target_w,
        "height": target_h,
        "verified_frames": verified_frames,
        "remote_output_relpath": remote_relpath,
        "vfi_decisions_relpath": vfi_decisions_relpath,
        "enable_rife": bool(enable_rife),
        "fps": format_rational_fps(seal_fps),
        "output": str(dest_mp4),
        "comfyui_sha": lock.comfyui.commit_sha,
        "vae_ast_ok": ast_res.passed,
        "sar": effective_sar,
        "dar": effective_dar,
        "start_sec": float(start_sec),
        "nvenc_stage2_ok": True,
        "nvenc_stage3_ok": True,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Fast 10s Real-Silicon GPU Preflight Smoke Test (~$0.01 USD on RTX-PRO-6000)
# ---------------------------------------------------------------------------


def _run_gpu_preflight_smoke_test_impl(
    frames: int = 8,
    height: int = 240,
    width: int = 320,
    *,
    cache_mount: str = CACHE_MOUNT,
    work_mount: str = WORK_MOUNT,
    device: str | None = None,
    depth_model_override: Any | None = None,
    matte_model_override: Any | None = None,
    span_model_override: Any | None = None,
    rife_model_override: Any | None = None,
    nvenc_cmd_builder: Callable[..., list[str]] | None = None,
) -> dict[str, Any]:
    """Exercise all 5 real GPU finishing/VFI/NVENC paths on a small synthetic tensor (8f 320x240)."""
    import torch

    from core.color_and_vfi.oklab_p010 import rgb_fp32_to_p010le_gpu
    from core.color_and_vfi.smart_cinema import Span2xDetailRefiner
    from core.color_and_vfi.smart_cinema_3d import (
        BIREFNET_LITE_MATTING_FILENAME,
        VIDEO_DEPTH_SMALL_FILENAME,
        BiRefNetLiteMattingEngine,
        VideoDepthAnythingSmallEngine,
    )
    from core.color_and_vfi.vfi_rife import PracticalRifeV425Engine

    t_all = time.monotonic()
    sm_arch = apply_blackwell_silicon_guards()
    configure_runtime_cache_dirs(Path(work_mount))

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    gpu_name = torch.cuda.get_device_name(0) if (dev.type == "cuda" and torch.cuda.is_available()) else "cpu"
    n_frames = max(4, int(frames))
    h = max(64, int(height))
    w = max(64, int(width))

    print(
        f"[PREFLIGHT] Iniciando auto-diagnostico GPU real ({n_frames}f {w}x{h}) en {gpu_name} ({sm_arch})...",
        flush=True,
    )

    # Deterministic synthetic concert-like tensor (B, 3, H, W) in FP32 [0.05, 0.95]
    yy = torch.linspace(0.05, 0.90, h, device=dev, dtype=torch.float32).view(1, 1, h, 1)
    xx = torch.linspace(0.10, 0.85, w, device=dev, dtype=torch.float32).view(1, 1, 1, w)
    tt = torch.linspace(0.0, 0.08, n_frames, device=dev, dtype=torch.float32).view(n_frames, 1, 1, 1)
    r = (0.5 * yy + 0.3 * xx + tt).clamp(0.0, 1.0)
    g = (0.3 * yy + 0.4 * xx + 0.5 * tt).clamp(0.0, 1.0)
    b = (0.6 * (1.0 - yy) + 0.25 * xx + 0.25 * tt).clamp(0.0, 1.0)
    synth_bchw = torch.cat((r, g, b), dim=1).contiguous()

    cache_root = Path(cache_mount)
    depth3d_dir = cache_root / "models" / "finishing" / "depth3d"
    span_path = cache_root / "models" / "finishing" / "detail" / SPAN_DEFAULT_FILENAME
    rife_path = cache_root / "models" / "vfi" / "rife_v4_25" / RIFE_V425_DEFAULT_MODEL["local_filename"]

    engines: dict[str, dict[str, Any]] = {}

    def _check_fp32_weights(mod: Any, label: str) -> None:
        if mod is None or not hasattr(mod, "parameters"):
            return
        for p in mod.parameters():
            if p.is_floating_point() and p.dtype != torch.float32:
                raise RuntimeError(
                    f"{label}: pesos convertidos a {p.dtype} en lugar de FP32 (autocast obligatorio)."
                )

    def _clear_cuda() -> None:
        if torch.cuda.is_available():
            with contextlib.suppress(Exception):
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

    # 1. Video-Depth-Anything-Small (autocast FP16, weights FP32, NO BF16)
    t0 = time.monotonic()
    try:
        vda = VideoDepthAnythingSmallEngine(
            weights_path=depth3d_dir / VIDEO_DEPTH_SMALL_FILENAME,
            device=dev,
            model_override=depth_model_override,
        )
        if not vda.available:
            raise RuntimeError(vda.fallback_reason or "Video-Depth-Anything-Small no disponible en /cache.")
        _check_fp32_weights(vda.model, "Video-Depth-Anything-Small")
        depth_out = vda.infer_depth(synth_bchw)
        if depth_out is None:
            raise RuntimeError("infer_depth devolvio None.")
        if depth_out.dtype != torch.float32 or not bool(torch.isfinite(depth_out).all().item()):
            raise RuntimeError(f"Salida depth invalida: dtype={depth_out.dtype}")
        if int(depth_out.shape[0]) != n_frames:
            raise RuntimeError(f"Conteo frames depth invalido: {depth_out.shape[0]} != {n_frames}")
        ms = round((time.monotonic() - t0) * 1000.0, 1)
        engines["video_depth_anything_small"] = {
            "label": "Video-Depth-Anything-Small (FP16 autocast)",
            "status": "PASS",
            "elapsed_ms": ms,
            "backend": vda.backend,
            "detail": f"shape={tuple(depth_out.shape)}, dtype=float32, finite=True",
            "error": None,
        }
        del vda, depth_out
    except Exception as exc:
        ms = round((time.monotonic() - t0) * 1000.0, 1)
        engines["video_depth_anything_small"] = {
            "label": "Video-Depth-Anything-Small (FP16 autocast)",
            "status": "FAIL",
            "elapsed_ms": ms,
            "backend": "error",
            "detail": "",
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        _clear_cuda()
    print(
        f"[PREFLIGHT] video_depth_anything_small: {engines['video_depth_anything_small']['status']} "
        f"({engines['video_depth_anything_small']['elapsed_ms']} ms)",
        flush=True,
    )

    # 2. BiRefNet_lite-matting (MIT)
    t0 = time.monotonic()
    try:
        biref = BiRefNetLiteMattingEngine(
            weights_path=depth3d_dir / BIREFNET_LITE_MATTING_FILENAME,
            device=dev,
            model_override=matte_model_override,
        )
        if not biref.available:
            raise RuntimeError(biref.fallback_reason or "BiRefNet_lite-matting no disponible en /cache.")
        _check_fp32_weights(biref.model, "BiRefNet_lite-matting")
        matte_out = biref.infer_matte(synth_bchw)
        if matte_out is None:
            raise RuntimeError("infer_matte devolvio None.")
        if matte_out.dtype != torch.float32 or not bool(torch.isfinite(matte_out).all().item()):
            raise RuntimeError(f"Salida matte invalida: dtype={matte_out.dtype}")
        ms = round((time.monotonic() - t0) * 1000.0, 1)
        engines["birefnet_lite_matting"] = {
            "label": "BiRefNet_lite-matting (MIT)",
            "status": "PASS",
            "elapsed_ms": ms,
            "backend": biref.backend,
            "detail": f"shape={tuple(matte_out.shape)}, dtype=float32, finite=True",
            "error": None,
        }
        del biref, matte_out
    except Exception as exc:
        ms = round((time.monotonic() - t0) * 1000.0, 1)
        engines["birefnet_lite_matting"] = {
            "label": "BiRefNet_lite-matting (MIT)",
            "status": "FAIL",
            "elapsed_ms": ms,
            "backend": "error",
            "detail": "",
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        _clear_cuda()
    print(
        f"[PREFLIGHT] birefnet_lite_matting: {engines['birefnet_lite_matting']['status']} "
        f"({engines['birefnet_lite_matting']['elapsed_ms']} ms)",
        flush=True,
    )

    # 3. 2xSPAN_ch48_clean (Apache-2.0)
    t0 = time.monotonic()
    try:
        span = Span2xDetailRefiner(
            weights_path=span_path,
            device=dev,
            tile_size=320,
            tile_overlap=16,
            model_override=span_model_override,
        )
        if not span.available:
            raise RuntimeError(span.fallback_reason or "2xSPAN_ch48_clean no disponible en /cache.")
        _check_fp32_weights(span.model, "2xSPAN_ch48_clean")
        span_out = span.infer_tiled_2x_downscaled(synth_bchw)
        if span_out.dtype != torch.float32 or not bool(torch.isfinite(span_out).all().item()):
            raise RuntimeError(f"Salida SPAN invalida: dtype={span_out.dtype}")
        if tuple(span_out.shape) != tuple(synth_bchw.shape):
            raise RuntimeError(f"Forma SPAN invalida: {tuple(span_out.shape)} != {tuple(synth_bchw.shape)}")
        ms = round((time.monotonic() - t0) * 1000.0, 1)
        engines["span_2x_ch48"] = {
            "label": "2xSPAN_ch48_clean (Apache-2.0)",
            "status": "PASS",
            "elapsed_ms": ms,
            "backend": "span_2x_fp16_autocast" if dev.type == "cuda" else "span_2x_fp32",
            "detail": f"shape={tuple(span_out.shape)}, dtype=float32, finite=True",
            "error": None,
        }
        del span, span_out
    except Exception as exc:
        ms = round((time.monotonic() - t0) * 1000.0, 1)
        engines["span_2x_ch48"] = {
            "label": "2xSPAN_ch48_clean (Apache-2.0)",
            "status": "FAIL",
            "elapsed_ms": ms,
            "backend": "error",
            "detail": "",
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        _clear_cuda()
    print(
        f"[PREFLIGHT] span_2x_ch48: {engines['span_2x_ch48']['status']} "
        f"({engines['span_2x_ch48']['elapsed_ms']} ms)",
        flush=True,
    )

    # 4. Practical-RIFE v4.25 (IFNet + TRT si disponible)
    t0 = time.monotonic()
    try:
        rife = PracticalRifeV425Engine(
            weights_path=rife_path,
            device=dev,
            batch_size=4,
            enable_trt=(dev.type == "cuda" and rife_model_override is None),
            work_mount=Path(work_mount),
            model_override=rife_model_override,
        )
        if rife.backend == "optical_flow_fallback":
            raise RuntimeError(rife.fallback_reason or "Pesos Practical-RIFE v4.25 ausentes en /cache.")
        _check_fp32_weights(rife.model, "Practical-RIFE v4.25")
        rife_in = synth_bchw[:4]
        rife_out, rife_manifest = rife.interpolate_sequence(rife_in, channels_last=False)
        if int(rife_out.shape[0]) != 2 * int(rife_in.shape[0]):
            raise RuntimeError(f"RIFE conteo 2*N invalido: {rife_out.shape[0]} != {2 * rife_in.shape[0]}")
        if rife_out.dtype != torch.float32 or not bool(torch.isfinite(rife_out).all().item()):
            raise RuntimeError(f"Salida RIFE invalida: dtype={rife_out.dtype}")
        ms = round((time.monotonic() - t0) * 1000.0, 1)
        engines["rife_v425"] = {
            "label": "Practical-RIFE v4.25 (IFNet / TRT)",
            "status": "PASS",
            "elapsed_ms": ms,
            "backend": rife.rife_backend,
            "detail": f"2*N={rife_manifest.output_frames}f, dtype=float32, finite=True",
            "error": None,
        }
        del rife, rife_out
    except Exception as exc:
        ms = round((time.monotonic() - t0) * 1000.0, 1)
        engines["rife_v425"] = {
            "label": "Practical-RIFE v4.25 (IFNet / TRT)",
            "status": "FAIL",
            "elapsed_ms": ms,
            "backend": "error",
            "detail": "",
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        _clear_cuda()
    print(
        f"[PREFLIGHT] rife_v425: {engines['rife_v425']['status']} "
        f"({engines['rife_v425']['elapsed_ms']} ms)",
        flush=True,
    )

    # 5. hevc_nvenc Main10 p010le
    t0 = time.monotonic()
    tmp_mp4 = Path(tempfile.gettempdir()) / f"crs_preflight_{os.getpid()}_{int(time.time() * 1000)}.mp4"
    try:
        bhwc = synth_bchw.permute(0, 2, 3, 1).contiguous()
        p010 = rgb_fp32_to_p010le_gpu(bhwc, apply_dither=True)
        raw_bytes = p010.to_le_bytes()
        cmd_fn = nvenc_cmd_builder or build_stage2_nvenc_cmd
        cmd = cmd_fn(str(tmp_mp4), width=w, height=h, fps=NTSC_2997)
        proc = subprocess.run(
            cmd,
            input=raw_bytes,
            capture_output=True,
            timeout=45,
            check=False,
            **hidden_subprocess_kwargs(),
        )
        if proc.returncode != 0:
            err_tail = (proc.stderr or b"").decode("utf-8", errors="replace").strip()[-400:]
            raise RuntimeError(f"hevc_nvenc fallo (rc={proc.returncode}): {err_tail}")
        pkts = count_video_packets(tmp_mp4)
        if pkts != n_frames:
            raise RuntimeError(f"hevc_nvenc conteo de paquetes invalido: {pkts} != {n_frames}")
        ms = round((time.monotonic() - t0) * 1000.0, 1)
        engines["hevc_nvenc_p010le"] = {
            "label": "hevc_nvenc Main10 p010le",
            "status": "PASS",
            "elapsed_ms": ms,
            "backend": "hevc_nvenc_main10_p010le",
            "detail": f"packets={pkts}, size_bytes={tmp_mp4.stat().st_size}",
            "error": None,
        }
    except Exception as exc:
        ms = round((time.monotonic() - t0) * 1000.0, 1)
        engines["hevc_nvenc_p010le"] = {
            "label": "hevc_nvenc Main10 p010le",
            "status": "FAIL",
            "elapsed_ms": ms,
            "backend": "error",
            "detail": "",
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        tmp_mp4.unlink(missing_ok=True)
        _clear_cuda()
    print(
        f"[PREFLIGHT] hevc_nvenc_p010le: {engines['hevc_nvenc_p010le']['status']} "
        f"({engines['hevc_nvenc_p010le']['elapsed_ms']} ms)",
        flush=True,
    )

    passed = all(entry["status"] == "PASS" for entry in engines.values())
    total_ms = round((time.monotonic() - t_all) * 1000.0, 1)
    overall = "PASS" if passed else "FAIL"
    print(f"[PREFLIGHT] Resultado global: {overall} ({total_ms} ms).", flush=True)
    return {
        "status": overall,
        "passed": passed,
        "device": str(dev),
        "gpu_name": gpu_name,
        "sm_arch": sm_arch,
        "frames": n_frames,
        "width": w,
        "height": h,
        "elapsed_ms": total_ms,
        "engines": engines,
    }


@app.function(
    image=gpu_image,
    gpu="RTX-PRO-6000",
    cpu=(2.0, 4.0),
    memory=(16384, 24576),
    scaledown_window=5,
    enable_memory_snapshot=False,
    timeout=120,
    retries=0,
    volumes={
        CACHE_MOUNT: cache_vol.read_only(),
        WORK_MOUNT: work_vol,
    },
)
def gpu_preflight_smoke_test(
    frames: int = 8,
    height: int = 240,
    width: int = 320,
) -> dict[str, Any]:
    """Run 10s (~$0.01 USD) real-GPU preflight across all 5 Blackwell finishing/VFI/NVENC engines."""
    return _run_gpu_preflight_smoke_test_impl(frames=frames, height=height, width=width)


# ---------------------------------------------------------------------------
# Durable Spawn Helper (App.deploy() + Function.spawn() -> modal_call_id)
# ---------------------------------------------------------------------------


def spawn_durable_stage2_segments(
    job_id: str,
    segment_indices: Sequence[int],
    *,
    width: int = 1800,
    height: int = 1200,
    fps: Fraction = NTSC_2997,
    app_name: str = APP_NAME,
    cinema_finish_preset: str = "Archival Puro (Bypass 100%)",
    cinema_finish_overrides: dict[str, Any] | None = None,
    cinema_finish_profile_name: str | None = None,
    vae_accel_mode: str = DEFAULT_VAE_ACCEL_MODE,
    vae_decoder_backend: str = DEFAULT_VAE_DECODER_BACKEND,
    vsr_routing_mode: str = DEFAULT_VSR_ROUTING_MODE,
    enable_rife: bool = False,
) -> list[str]:
    """Spawn durable Stage 2 segment jobs on deployed App and return ``modal_call_id`` list."""
    worker_cls = modal.Cls.from_name(app_name, "SeedVR2Worker")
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
            cinema_finish_preset=cinema_finish_preset,
            cinema_finish_overrides=cinema_finish_overrides,
            cinema_finish_profile_name=cinema_finish_profile_name,
            vae_accel_mode=vae_accel_mode,
            vae_decoder_backend=vae_decoder_backend,
            vsr_routing_mode=vsr_routing_mode,
            enable_rife=enable_rife,
        )
        call_ids.append(str(fc.object_id))
    return call_ids
