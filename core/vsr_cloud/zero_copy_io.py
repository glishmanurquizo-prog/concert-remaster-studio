"""ADR-10 Zero-Copy 3-Lane Pipeline & PyNvVideoCodec 2.2.4 Dual Encoder.

Implements:
1. Fast runtime probe ``probe_nvcodec_zero_copy()`` (~50 ms in ``@modal.enter()``)
   verifying whether Modal ``gVisor nvproxy`` permits direct VRAM ``P010LE`` encoding
   through ``PyNvVideoCodec 2.2.4`` (MIT license).
2. Dual Lane 3 encoder with transparent automatic degradation:
   - Zero-Copy active: direct ``P010 -> VRAM -> HEVC Main10`` via ``PyNvVideoCodec``
     (``constqp QP=7``, ``bf=0``, ``gop=30``, zero ``-tune uhq``) followed by lossless
     FFmpeg remux enforcing BT.709 ``1-1-1 tv`` VUI+NCLC, SAR/DAR, and
     ``-movflags +write_colr+faststart``.
   - Fallback active (e.g. ``gVisor nvproxy`` blocks direct surfaces): double-buffered
     ``pin_memory=True`` host staging + dedicated writer thread streaming ``p010le`` into
     ``hevc_nvenc -preset p6 -tune hq`` in parallel while the GPU computes the next batch.
3. Bounded 3-Lane Zero-Idle pipeline (``ThreeLaneZeroIdlePipeline``):
   - Lane 1: CPU prefetch to ``/tmp`` with bounded ``max_queue_size=1``.
   - Lane 2: GPU inference (``VAE -> DiT -> Oklab -> SmartCinema``).
   - Lane 3: Async NVENC encode + atomic commit ``/tmp -> Volume v2`` + ``seg_XXXX.done.json``.

Hard Bans Preserved:
- ZERO ``@torch.inference_mode()`` (strictly ``@torch.no_grad()``).
- ZERO ``-tune uhq``.
- ZERO ``BF16`` pixel inputs.
- ZERO ``vol.reload()``.
"""

from __future__ import annotations

import importlib
import json
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.color_and_vfi.oklab_p010 import P010FrameBatch
from core.process_utils import hidden_subprocess_kwargs

PYNVCODEC_REQUIRED_VERSION = "2.2.4"
FALLBACK_NVENC_PRESET = "p6"


@dataclass(frozen=True)
class NvCodecProbeResult:
    """Result of the fast runtime ``PyNvVideoCodec 2.2.4`` zero-copy probe."""

    available: bool
    zero_copy_active: bool
    version: str | None = None
    probe_ms: float = 0.0
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "nvcodec_available": self.available,
            "nvcodec_zero_copy_active": self.zero_copy_active,
            "nvcodec_version": self.version,
            "nvcodec_probe_ms": round(self.probe_ms, 2),
            "nvcodec_fallback_reason": self.fallback_reason,
        }


class _CudaPlane:
    def __init__(self, tensor: torch.Tensor) -> None:
        self.__cuda_array_interface__ = {
            "shape": tuple(tensor.shape),
            "strides": tuple(step * tensor.element_size() for step in tensor.stride()),
            "typestr": "<u2",
            "data": (tensor.data_ptr(), False),
            "version": 3,
        }


class _NvCodecP010Frame:
    def __init__(self, packed: torch.Tensor, width: int, height: int) -> None:
        self.packed = packed
        self.planes = [
            _CudaPlane(packed[:height].view(height, width, 1)),
            _CudaPlane(packed[height:].view(height // 2, width // 2, 2)),
        ]

    def cuda(self) -> list[_CudaPlane]:
        return self.planes


def _build_nvcodec_encoder_params(
    *,
    width: int,
    height: int,
    fps: Fraction,
) -> dict[str, Any]:
    """Build ADR-02/ADR-10 compliant PyNvVideoCodec Main10 P010 parameters (zero -tune uhq)."""
    return {
        "width": int(width),
        "height": int(height),
        "fmt": "P010",
        "usecpuinputbuffer": False,
        "codec": "hevc",
        "profile": "main10",
        "preset": "P6",
        "tuning_info": "high_quality",
        "rc": "constqp",
        "constqp": "7",
        "gop": 30,
        "bf": 0,
        # The SDK takes integer FPS. The raw HEVC remux supplies the
        # exact rational timestamps and applies the BT.709 VUI.
        "fps": round(fps),
    }


@torch.no_grad()
def probe_nvcodec_zero_copy(
    *,
    width: int = 256,
    height: int = 128,
    fps: Fraction = Fraction(30000, 1001),
    nvcodec_module: Any | None = None,
    cuda_available: bool | None = None,
) -> NvCodecProbeResult:
    """Fast (~50 ms) runtime probe verifying if ``gVisor nvproxy`` allows VRAM P010 encoding.

    Attempts to instantiate ``PyNvVideoCodec.CreateEncoder`` on a tiny GPU ``P010`` surface
    and encode 1 frame + ``EndEncode()``. Never raises; returns structured fallback telemetry.
    """
    t0 = time.monotonic()
    has_cuda = torch.cuda.is_available() if cuda_available is None else bool(cuda_available)
    if not has_cuda:
        return NvCodecProbeResult(
            available=False,
            zero_copy_active=False,
            version=None,
            probe_ms=(time.monotonic() - t0) * 1000.0,
            fallback_reason="CUDA no disponible; usando fallback doble buffer pin_memory + hevc_nvenc p6.",
        )

    mod = nvcodec_module
    if mod is None:
        try:
            mod = importlib.import_module("PyNvVideoCodec")
        except Exception as exc:
            return NvCodecProbeResult(
                available=False,
                zero_copy_active=False,
                version=None,
                probe_ms=(time.monotonic() - t0) * 1000.0,
                fallback_reason=(
                    f"PyNvVideoCodec no instalado ({type(exc).__name__}); "
                    "degradacion a doble buffer pin_memory + hevc_nvenc p6."
                ),
            )

    version = str(getattr(mod, "__version__", PYNVCODEC_REQUIRED_VERSION))
    create_enc = getattr(mod, "CreateEncoder", None)
    if not callable(create_enc):
        return NvCodecProbeResult(
            available=False,
            zero_copy_active=False,
            version=version,
            probe_ms=(time.monotonic() - t0) * 1000.0,
            fallback_reason="PyNvVideoCodec.CreateEncoder no expuesto; degradacion a fallback p6.",
        )

    try:
        params = _build_nvcodec_encoder_params(width=width, height=height, fps=fps)
        device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        if device.type == "cuda":
            params["cudastream"] = torch.cuda.current_stream(device).cuda_stream
        encoder = create_enc(**params)
        # Single tiny MSB-aligned P010 frame (height * 3 // 2, width) uint16
        probe_frame = torch.full((height * 3 // 2, width), 64 << 6, dtype=torch.uint16, device=device)
        pkt_a = encoder.Encode(_NvCodecP010Frame(probe_frame, width, height))
        pkt_b = encoder.EndEncode()
        total_bytes = sum(len(bytes(pkt)) for pkt in (pkt_a, pkt_b) if pkt is not None)
        if total_bytes <= 0:
            raise RuntimeError("PyNvVideoCodec devolvio bitstream HEVC vacio durante la sonda.")
        return NvCodecProbeResult(
            available=True,
            zero_copy_active=True,
            version=version,
            probe_ms=(time.monotonic() - t0) * 1000.0,
            fallback_reason=None,
        )
    except Exception as exc:
        print(
            f"[zero_copy] Sonda NVENC P010 directa fallida ({type(exc).__name__}); se usara el fallback.",
            flush=True,
        )
        return NvCodecProbeResult(
            available=True,
            zero_copy_active=False,
            version=version,
            probe_ms=(time.monotonic() - t0) * 1000.0,
            fallback_reason=(
                f"gVisor nvproxy / NVENC bloqueo superficie directa P010 ({type(exc).__name__}: {exc}); "
                "degradacion automatica a doble buffer pin_memory + hevc_nvenc -preset p6 -tune hq."
            ),
        )


def build_hevc_remux_cmd(
    raw_hevc_path: str,
    output_path: str,
    *,
    fps: Fraction,
    sar: str = "1:1",
    dar: str | None = None,
    hevc_metadata_bsf: str | None = None,
) -> list[str]:
    """Losslessly wrap raw Main10 HEVC bitstream with BT.709 ``1-1-1 tv``, SAR/DAR & faststart."""
    bsf = hevc_metadata_bsf or (
        "hevc_metadata=colour_primaries=1:transfer_characteristics=1:"
        "matrix_coefficients=1:video_full_range_flag=0"
    )
    if hevc_metadata_bsf is None and sar and sar not in ("1:1", "1/1", "0:1", "N/A"):
        sar_rat = sar.replace(":", "/")
        bsf = f"{bsf}:sample_aspect_ratio={sar_rat}"

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-r",
        f"{fps.numerator}/{fps.denominator}",
        "-i",
        raw_hevc_path,
        "-c:v",
        "copy",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-color_range",
        "tv",
        "-bsf:v",
        bsf,
    ]
    if Path(output_path).suffix.lower() == ".mp4":
        cmd.extend(["-tag:v", "hvc1", "-movflags", "+write_colr+faststart"])
    if dar and dar not in ("", "N/A", "0:1"):
        cmd.extend(["-aspect", dar.replace("/", ":")])
    cmd.append(output_path)
    return cmd


@dataclass
class Lane3EncodeReport:
    """Telemetry returned after Lane 3 finishes encoding and committing a segment."""

    nvcodec_zero_copy_active: bool
    encoder_backend: str
    frames_encoded: int
    nvenc_s: float
    commit_s: float
    fallback_reason: str | None = None


def _batch_to_pinned_le_bytes(batch: P010FrameBatch, *, use_pinned: bool) -> bytes | memoryview:
    """Transfer P010LE tensor via ``pin_memory=True`` double-buffer when on CUDA."""
    packed = batch.packed.detach().contiguous()
    if use_pinned and packed.device.type == "cuda":
        host_buf = torch.empty(packed.shape, dtype=packed.dtype, pin_memory=True)
        host_buf.copy_(packed, non_blocking=True)
        torch.cuda.current_stream(packed.device).synchronize()
        arr = host_buf.numpy()
        return memoryview(np.asarray(arr, dtype="<u2")).cast("B")
    return batch.to_le_bytes()


def encode_p010_batches_lane3(
    batches: Iterable[P010FrameBatch],
    *,
    output_path: Path,
    width: int,
    height: int,
    fps: Fraction,
    sar: str = "1:1",
    dar: str | None = None,
    probe: NvCodecProbeResult | None = None,
    nvenc_cmd_builder: Callable[..., list[str]],
    atomic_commit_fn: Callable[[Path, Path], Path],
    nvcodec_module: Any | None = None,
    preset: str = FALLBACK_NVENC_PRESET,
    hevc_metadata_bsf: str | None = None,
) -> Lane3EncodeReport:
    """Encode an iterable of ``P010FrameBatch`` using Lane 3 dual backend + atomic commit.

    - When ``probe.zero_copy_active`` is True, encodes directly in VRAM via ``PyNvVideoCodec``.
    - Otherwise streams through a double-buffered ``pin_memory=True`` queue (``maxsize=2``) into a
      dedicated background thread running ``hevc_nvenc -preset p6 -tune hq`` concurrently with GPU.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    use_zero_copy = bool(probe and probe.zero_copy_active)

    encoder = None
    fallback_reason = probe.fallback_reason if probe is not None else "probe_not_run"
    t0 = time.monotonic()
    if use_zero_copy:
        try:
            mod = nvcodec_module or importlib.import_module("PyNvVideoCodec")
            params = _build_nvcodec_encoder_params(width=width, height=height, fps=fps)
            if torch.cuda.is_available():
                params["cudastream"] = torch.cuda.current_stream().cuda_stream
            encoder = mod.CreateEncoder(**params)
        except Exception as exc:
            fallback_reason = f"No se pudo inicializar PyNvVideoCodec para {width}x{height}: {exc}"

    if encoder is not None:
        try:
            frames_count = 0
            with tempfile.TemporaryDirectory(dir=output_path.parent) as tmp_dir:
                raw_hevc = Path(tmp_dir) / f"{output_path.stem}.hevc"
                temp_video = Path(tmp_dir) / output_path.name
                with raw_hevc.open("wb") as fh:
                    for batch in batches:
                        packed = batch.packed.detach().contiguous()
                        t_frames = int(packed.shape[0])
                        for idx in range(t_frames):
                            pkt = encoder.Encode(_NvCodecP010Frame(packed[idx], width, height))
                            if pkt is not None:
                                fh.write(bytes(pkt))
                            frames_count += 1
                    tail = encoder.EndEncode()
                    if tail is not None:
                        fh.write(bytes(tail))

                remux_cmd = build_hevc_remux_cmd(
                    str(raw_hevc),
                    str(temp_video),
                    fps=fps,
                    sar=sar,
                    dar=dar,
                    hevc_metadata_bsf=hevc_metadata_bsf,
                )
                proc = subprocess.run(
                    remux_cmd,
                    capture_output=True,
                    text=True,
                    check=False,
                    **hidden_subprocess_kwargs(),
                )
                if proc.returncode != 0:
                    raise RuntimeError(f"Remux HEVC Zero-Copy fallo: {proc.stderr.strip()}")
                t_enc_done = time.monotonic()
                atomic_commit_fn(temp_video, output_path)
                t_commit_done = time.monotonic()
            return Lane3EncodeReport(
                nvcodec_zero_copy_active=True,
                encoder_backend="pynvcodec_zero_copy",
                frames_encoded=frames_count,
                nvenc_s=round(t_enc_done - t0, 4),
                commit_s=round(t_commit_done - t_enc_done, 4),
                fallback_reason=None,
            )
        except Exception as exc:
            # If zero-copy failed before consuming all frames, propagate if iterator was exhausted;
            # callers with reusable streams can fallback cleanly.
            raise RuntimeError(f"PyNvVideoCodec Zero-Copy fallo en tiempo de ejecucion: {exc}") from exc

    # Fallback Path B: Double-buffer pin_memory=True + dedicated Lane 3 thread -> hevc_nvenc p6
    frames_count = 0
    buf_queue: queue.Queue[bytes | memoryview | None] = queue.Queue(maxsize=2)
    writer_error: list[BaseException] = []
    use_pinned = torch.cuda.is_available()

    with tempfile.TemporaryDirectory(dir=output_path.parent) as tmp_dir:
        temp_video = Path(tmp_dir) / output_path.name
        cmd = nvenc_cmd_builder(
            str(temp_video),
            width=width,
            height=height,
            fps=fps,
            sar=sar,
            dar=dar,
            preset=preset,
        )
        with (
            tempfile.TemporaryFile() as errors,
            subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stderr=errors, **hidden_subprocess_kwargs()
            ) as encoder_proc,
        ):
            assert encoder_proc.stdin is not None

            writer_done = threading.Event()

            def _enqueue(payload: bytes | memoryview | None) -> bool:
                while not writer_done.is_set():
                    try:
                        buf_queue.put(payload, timeout=0.1)
                        return True
                    except queue.Full:
                        continue
                return False

            def _lane3_writer() -> None:
                try:
                    assert encoder_proc.stdin is not None
                    with encoder_proc.stdin as pipe:
                        while True:
                            chunk = buf_queue.get()
                            if chunk is None:
                                break
                            pipe.write(chunk)
                except BaseException as exc:
                    writer_error.append(exc)
                finally:
                    writer_done.set()

            writer_thread = threading.Thread(
                target=_lane3_writer, name="lane3-nvenc-writer", daemon=True
            )
            writer_thread.start()
            try:
                for batch in batches:
                    if writer_error:
                        break
                    payload = _batch_to_pinned_le_bytes(batch, use_pinned=use_pinned)
                    if not _enqueue(payload):
                        break
                    frames_count += int(batch.packed.shape[0])
            except BaseException:
                encoder_proc.kill()
                raise
            finally:
                _enqueue(None)
                writer_thread.join()

            if writer_error:
                err = writer_error[0]
                encoder_proc.wait()
                errors.seek(0)
                stderr_txt = errors.read().decode(errors="replace").strip()
                if isinstance(err, BrokenPipeError):
                    raise RuntimeError(stderr_txt or "BrokenPipeError en hevc_nvenc Lane 3.") from None
                raise RuntimeError(f"Error en hilo Lane 3 NVENC: {err}; {stderr_txt}") from err

            if encoder_proc.wait() != 0:
                errors.seek(0)
                raise RuntimeError(errors.read().decode(errors="replace").strip())

        t_enc_done = time.monotonic()
        atomic_commit_fn(temp_video, output_path)
        t_commit_done = time.monotonic()

    return Lane3EncodeReport(
        nvcodec_zero_copy_active=False,
        encoder_backend="pinned_double_buffer_nvenc_p6",
        frames_encoded=frames_count,
        nvenc_s=round(t_enc_done - t0, 4),
        commit_s=round(t_commit_done - t_enc_done, 4),
        fallback_reason=fallback_reason,
    )


# ---------------------------------------------------------------------------
# Real 3-Lane Zero-Idle Pipeline (Lane 1 Prefetch / Lane 2 GPU / Lane 3 Commit)
# ---------------------------------------------------------------------------


@dataclass
class PrefetchedSegment:
    """Item produced by Lane 1 (bounded ``max_queue_size=1``) and consumed by Lane 2."""

    segment_index: int
    local_mkv_path: Path
    scratch_dir: Path | None
    prefetch_s: float
    meta: dict[str, Any]


@dataclass
class Lane2Result:
    """Item produced by Lane 2 (GPU) and consumed by Lane 3 (commit + done.json)."""

    segment_index: int
    temp_output_path: Path
    dest_output_path: Path
    done_json_path: Path
    telemetry: dict[str, Any]
    scratch_dir: Path | None


class ThreeLaneZeroIdlePipeline:
    """Real 3-lane overlapped worker pipeline with strictly bounded queues.

    - Lane 1 (CPU Prefetch): copies/stages Volume v2 MKV to ``/tmp`` (`max_queue_size=1`).
    - Lane 2 (GPU Inference): runs SeedVR2 VAE -> DiT -> Oklab -> SmartCinema -> NVENC.
    - Lane 3 (Atomic Commit): verifies + commits ``/tmp -> Volume v2`` + writes
      ``seg_XXXX.done.json`` + triggers Volume commit callback.
    """

    def __init__(
        self,
        *,
        prefetch_fn: Callable[[int], PrefetchedSegment],
        gpu_infer_fn: Callable[[PrefetchedSegment], Lane2Result],
        commit_fn: Callable[[Lane2Result], dict[str, Any]],
        max_prefetch_queue: int = 1,
        max_commit_queue: int = 2,
    ) -> None:
        if max_prefetch_queue != 1:
            raise ValueError("ADR-10 requires Lane 1 prefetch queue bounded to max_queue_size=1.")
        self._prefetch_fn = prefetch_fn
        self._gpu_infer_fn = gpu_infer_fn
        self._commit_fn = commit_fn
        self._max_prefetch_queue = max_prefetch_queue
        self._max_commit_queue = max(1, int(max_commit_queue))

    def run(self, segment_indices: Iterable[int]) -> list[dict[str, Any]]:
        """Execute all segments through overlapped Lane 1 -> Lane 2 -> Lane 3 threads."""
        indices = list(segment_indices)
        if not indices:
            return []

        q_l1_to_l2: queue.Queue[PrefetchedSegment | None] = queue.Queue(
            maxsize=self._max_prefetch_queue
        )
        q_l2_to_l3: queue.Queue[Lane2Result | None] = queue.Queue(
            maxsize=self._max_commit_queue
        )
        stop_event = threading.Event()
        errors: list[BaseException] = []
        results: list[dict[str, Any]] = []

        def _lane1_prefetch() -> None:
            try:
                for seg_idx in indices:
                    if stop_event.is_set():
                        break
                    item = self._prefetch_fn(seg_idx)
                    q_l1_to_l2.put(item)
            except BaseException as exc:
                errors.append(exc)
                stop_event.set()
            finally:
                q_l1_to_l2.put(None)

        def _lane3_commit() -> None:
            while True:
                res = q_l2_to_l3.get()
                if res is None:
                    break
                try:
                    if not stop_event.is_set():
                        t_c0 = time.monotonic()
                        committed = self._commit_fn(res)
                        committed.setdefault("lane3_commit_s", round(time.monotonic() - t_c0, 4))
                        results.append(committed)
                except BaseException as exc:
                    errors.append(exc)
                    stop_event.set()
                finally:
                    if res.scratch_dir is not None:
                        shutil.rmtree(res.scratch_dir, ignore_errors=True)

        t_l1 = threading.Thread(target=_lane1_prefetch, name="lane1-prefetch", daemon=True)
        t_l3 = threading.Thread(target=_lane3_commit, name="lane3-commit", daemon=True)
        t_l1.start()
        t_l3.start()

        try:
            while True:
                prefetched = q_l1_to_l2.get()
                if prefetched is None:
                    break
                handed_off = False
                try:
                    if not stop_event.is_set():
                        t_gpu0 = time.monotonic()
                        l2_out = self._gpu_infer_fn(prefetched)
                        l2_out.telemetry["lane1_prefetch_s"] = round(prefetched.prefetch_s, 4)
                        l2_out.telemetry["lane2_gpu_s"] = round(time.monotonic() - t_gpu0, 4)
                        q_l2_to_l3.put(l2_out)
                        handed_off = True
                except BaseException as exc:
                    errors.append(exc)
                    stop_event.set()
                finally:
                    if not handed_off and prefetched.scratch_dir is not None:
                        shutil.rmtree(prefetched.scratch_dir, ignore_errors=True)
        finally:
            q_l2_to_l3.put(None)
            t_l1.join()
            t_l3.join()

        if errors:
            raise errors[0]

        results.sort(key=lambda item: int(item.get("segment_index", 0)))
        return results


def stage_segment_to_tmp(
    src_mkv: Path,
    *,
    segment_index: int,
    tmp_root: Path = Path("/tmp"),
    meta: dict[str, Any] | None = None,
) -> PrefetchedSegment:
    """Lane 1 helper: copy one Stage 1 MKV into an isolated ``/tmp`` scratch folder."""
    t0 = time.monotonic()
    tmp_root.mkdir(parents=True, exist_ok=True)
    scratch_dir = Path(tempfile.mkdtemp(prefix=f"lane1_seg_{segment_index:04d}_", dir=str(tmp_root)))
    dst = scratch_dir / src_mkv.name
    try:
        shutil.copyfile(src_mkv, dst)
    except BaseException:
        shutil.rmtree(scratch_dir, ignore_errors=True)
        raise
    return PrefetchedSegment(
        segment_index=segment_index,
        local_mkv_path=dst,
        scratch_dir=scratch_dir,
        prefetch_s=round(time.monotonic() - t0, 4),
        meta=dict(meta or {}),
    )


def commit_lane3_segment(
    res: Lane2Result,
    *,
    atomic_commit_fn: Callable[[Path, Path], Path],
    atomic_write_bytes_fn: Callable[[Path, bytes], Path],
    vol_commit_cb: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Lane 3 helper: commit ``/tmp`` MP4 -> Volume v2, write ``seg_XXXX.done.json``, and commit."""
    t0 = time.monotonic()
    if res.temp_output_path.resolve() != res.dest_output_path.resolve():
        atomic_commit_fn(res.temp_output_path, res.dest_output_path)
    payload = {
        **res.telemetry,
        "segment_index": res.segment_index,
        "output": str(res.dest_output_path),
        "lane3_commit_s": round(time.monotonic() - t0, 4),
    }
    atomic_write_bytes_fn(
        res.done_json_path,
        json.dumps(payload, indent=2).encode("utf-8"),
    )
    if callable(vol_commit_cb):
        vol_commit_cb()
    return payload


def iter_batches_from_list(items: list[P010FrameBatch]) -> Iterator[P010FrameBatch]:
    """Small helper for replaying pre-materialized P010 batches in tests."""
    yield from items
