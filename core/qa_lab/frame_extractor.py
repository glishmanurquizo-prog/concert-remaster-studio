"""Path 1 A/B Frame Extractor: FFmpeg ``zscale`` -> Lossless WebP + LRU ±15 Prefetch (ADR-07).

Avoids unreliable browser HEVC 10-bit ``<video>`` decoding by decoding any exact frame on
demand with explicit BT.601/BT.709 ``zscale`` color-space conversion, scaling the premaster
to match the master canvas (default ``1800x1200``, bicubic), and caching Lossless WebP bytes
in an in-memory LRU cache with asynchronous ``±15``-frame prefetching.
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from core.color_and_vfi.smart_cinema_3d import LocalOnnxProxyEngine, Scene3DMaps
from core.process_utils import hidden_subprocess_kwargs
from core.qa_lab.mp4_atoms import _parse_fraction_safe


@dataclass(frozen=True)
class SourceColorMeta:
    """Cached ffprobe geometry and color metadata for accurate ``zscale`` conversion."""

    width: int
    height: int
    pix_fmt: str
    color_space: str
    color_primaries: str
    color_trc: str
    color_range: str
    fps: Fraction
    total_frames: int
    duration_s: float


def probe_source_color_meta(video_path: Path) -> SourceColorMeta:
    """Probe geometry, FPS, and BT.601/BT.709 color tags via ``ffprobe``."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            (
                "stream=width,height,pix_fmt,color_space,color_primaries,"
                "color_transfer,color_range,r_frame_rate,nb_read_packets,duration"
                ":format=duration"
            ),
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
        **hidden_subprocess_kwargs(),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe fallo para {video_path}: {proc.stderr.strip()}")
    payload = json.loads(proc.stdout or "{}")
    streams = payload.get("streams", [])
    if not streams:
        raise RuntimeError(f"Sin stream de video en {video_path}")
    s = streams[0]
    fmt = payload.get("format", {})
    width = int(s.get("width") or 0)
    height = int(s.get("height") or 0)
    fps = _parse_fraction_safe(str(s.get("r_frame_rate") or "30000/1001"))
    total_frames = int(s.get("nb_read_packets") or 0)
    duration_s = 0.0
    for cand in (s.get("duration"), fmt.get("duration")):
        if cand is not None and str(cand) not in ("", "N/A"):
            with contextlib.suppress(ValueError, TypeError):
                v = float(cand)
                if v > 0:
                    duration_s = v
                    break
    if duration_s <= 0.0 and total_frames > 0 and float(fps) > 0:
        duration_s = total_frames / float(fps)
    return SourceColorMeta(
        width=width,
        height=height,
        pix_fmt=str(s.get("pix_fmt") or "yuv420p"),
        color_space=str(s.get("color_space") or "unknown").lower(),
        color_primaries=str(s.get("color_primaries") or "unknown").lower(),
        color_trc=str(s.get("color_transfer") or "unknown").lower(),
        color_range=str(s.get("color_range") or "tv").lower(),
        fps=fps,
        total_frames=total_frames,
        duration_s=duration_s,
    )


def build_zscale_rgb_filter(
    meta: SourceColorMeta,
    *,
    target_w: int,
    target_h: int,
) -> str:
    """Build deterministic FFmpeg ``zscale`` color-managed filter graph to RGB24."""
    is_rgb = meta.pix_fmt.startswith(("rgb", "bgr", "gbr", "rgba", "bgra", "argb", "abgr"))
    if is_rgb:
        return (
            f"zscale=w={target_w}:h={target_h}:filter=bicubic:"
            "matrixin=gbr:primariesin=709:transferin=709:rangein=full:"
            "matrix=gbr:primaries=709:transfer=709:range=full,format=gbrp,format=rgb24"
        )

    # Determine explicit BT.601 (SD DVD) vs BT.709 (HD Master)
    is_bt601 = (
        meta.color_space in {"smpte170m", "bt470bg", "fcc"}
        or meta.color_primaries in {"smpte170m", "bt470bg"}
        or (meta.color_space in {"unknown", "reserved", ""} and meta.height <= 576)
    )
    matrix_in = "170m" if is_bt601 else "709"
    primaries_in = "170m" if is_bt601 else "709"
    transfer_in = "709"
    range_in = "full" if meta.color_range in {"pc", "full", "jpeg"} else "tv"

    return (
        f"zscale=w={target_w}:h={target_h}:filter=bicubic:"
        f"matrixin={matrix_in}:primariesin={primaries_in}:transferin={transfer_in}:rangein={range_in}:"
        "matrix=gbr:primaries=709:transfer=709:range=full,format=gbrp,format=rgb24"
    )


class FrameExtractor:
    """Thread-safe Lossless WebP frame decoder with LRU cache and ``±15``-frame prefetch."""

    def __init__(
        self,
        *,
        max_cache_entries: int = 160,
        prefetch_radius: int = 15,
        prefetch_workers: int = 2,
        onnx_proxies_dir: Path | str | None = None,
        local_proxy_engine: LocalOnnxProxyEngine | None = None,
    ) -> None:
        self.max_cache_entries = max(32, int(max_cache_entries))
        self.prefetch_radius = max(0, int(prefetch_radius))
        self._lock = threading.Lock()
        self._cache_generation = 0
        self._cache: OrderedDict[tuple[str, int, int, int, float, str, bool], bytes] = OrderedDict()
        self._rgb_cache: OrderedDict[tuple[str, int, int, int, int, int, float, str, bool], torch.Tensor] = OrderedDict()
        self._rgb_fast_cache: OrderedDict[tuple[str, int, int, int, int, int, float, str, bool], torch.Tensor] = OrderedDict()
        self._meta_cache: OrderedDict[tuple[str, int, int], SourceColorMeta] = OrderedDict()
        self._inflight: set[tuple[str, int, int, int, float, str, bool]] = set()
        self._local_proxy_engine = local_proxy_engine or LocalOnnxProxyEngine(
            proxies_dir=onnx_proxies_dir
        )
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, int(prefetch_workers)),
            thread_name_prefix="qa-frame-prefetch",
        )

    def get_local_3d_proxy_maps(
        self,
        song_id: str,
        frame_index: int,
        frame_chw: torch.Tensor,
        *,
        subsample: int = 4,
    ) -> Scene3DMaps:
        """Return RAM-cached local ONNX Depth-Anything-V2-Small + MODNet maps (or clean analytic_v1 fallback)."""
        return self._local_proxy_engine.get_or_compute(
            song_id, frame_index, frame_chw, subsample=subsample
        )

    def get_source_meta(self, video_path: Path) -> SourceColorMeta:
        path = Path(video_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Archivo de video no encontrado: {path}")
        stat = path.stat()
        meta_key = (str(path), stat.st_mtime_ns, stat.st_size)
        with self._lock:
            generation = self._cache_generation
            cached = self._meta_cache.get(meta_key)
            if cached is not None:
                self._meta_cache.move_to_end(meta_key)
                return cached
        meta = probe_source_color_meta(path)
        with self._lock:
            if generation != self._cache_generation:
                return meta
            self._meta_cache[meta_key] = meta
            while len(self._meta_cache) > 64:
                self._meta_cache.popitem(last=False)
        return meta

    @staticmethod
    def _frame_seek(
        frame_index: int, start_sec: float, fps: Fraction, *, index_from_start: bool,
    ) -> tuple[float, str]:
        if index_from_start:
            return start_sec, (
                f"fps={fps.numerator}/{fps.denominator},tpad=stop=129:stop_mode=clone,"
                f"select=eq(n\\,{frame_index}),"
            )
        return max(0.0, start_sec + frame_index / float(fps)), ""

    def _decode_single_webp(
        self,
        video_path: Path,
        meta: SourceColorMeta,
        frame_index: int,
        *,
        target_w: int,
        target_h: int,
        start_sec: float,
        fps: Fraction,
        index_from_start: bool = False,
    ) -> bytes:
        fps_f = float(fps) if float(fps) > 0 else 29.97
        target_ts, selector = self._frame_seek(
            frame_index, start_sec, fps, index_from_start=index_from_start,
        )
        vf = build_zscale_rgb_filter(meta, target_w=target_w, target_h=target_h)

        def _run_ffmpeg(ts: float) -> bytes:
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
            if ts > 0.0:
                cmd.extend(["-ss", f"{ts:.6f}"])
            cmd.extend(
                [
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-vf",
                    selector + vf,
                    "-c:v",
                    "libwebp",
                    "-lossless",
                    "1",
                    "-compression_level",
                    "1",
                    "-f",
                    "webp",
                    "pipe:1",
                ]
            )
            proc = subprocess.run(
                cmd, capture_output=True, timeout=25, check=False, **hidden_subprocess_kwargs()
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"FFmpeg zscale->WebP fallo en frame {frame_index}: "
                    f"{proc.stderr.decode(errors='replace').strip()}"
                )
            return proc.stdout

        data = _run_ffmpeg(target_ts)
        if not data and target_ts > 0.0 and not index_from_start:
            # Handle end-of-stream rounding by backing up half a frame duration
            fallback_ts = max(0.0, target_ts - (0.6 / fps_f))
            data = _run_ffmpeg(fallback_ts)
        if not data or len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
            raise RuntimeError(f"No se pudo extraer WebP lossless valido para frame {frame_index}.")
        return data

    def extract_frame(
        self,
        video_path: Path,
        frame_index: int,
        *,
        target_w: int = 1800,
        target_h: int = 1200,
        start_sec: float = 0.0,
        fps: Fraction | None = None,
        index_from_start: bool = False,
        trigger_prefetch: bool = True,
        max_frame_count: int | None = None,
    ) -> bytes:
        """Extract exact ``frame_index`` as Lossless WebP bytes, serving from LRU cache if present."""
        if frame_index < 0:
            raise ValueError(f"frame_index debe ser >= 0, recibido {frame_index}")

        path = Path(video_path).resolve()
        meta = self.get_source_meta(path)
        eff_fps = fps or meta.fps
        fps_key = f"{eff_fps.numerator}/{eff_fps.denominator}"
        norm_start = round(max(0.0, float(start_sec)), 6)
        cache_key = (str(path), int(frame_index), int(target_w), int(target_h), norm_start, fps_key, index_from_start)

        with self._lock:
            generation = self._cache_generation
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)

        if cached is not None:
            if trigger_prefetch and self.prefetch_radius > 0:
                self.prefetch_window(
                    path,
                    center_frame=frame_index,
                    target_w=target_w,
                    target_h=target_h,
                    start_sec=norm_start,
                    fps=eff_fps,
                    index_from_start=index_from_start,
                    max_frame_count=max_frame_count or meta.total_frames or None,
                )
            return cached

        webp_bytes = self._decode_single_webp(
            path,
            meta,
            frame_index,
            target_w=target_w,
            target_h=target_h,
            start_sec=norm_start,
            fps=eff_fps,
            index_from_start=index_from_start,
        )

        with self._lock:
            if generation != self._cache_generation:
                return webp_bytes
            self._cache[cache_key] = webp_bytes
            self._cache.move_to_end(cache_key)
            while len(self._cache) > self.max_cache_entries:
                self._cache.popitem(last=False)

        if trigger_prefetch and self.prefetch_radius > 0:
            self.prefetch_window(
                path,
                center_frame=frame_index,
                target_w=target_w,
                target_h=target_h,
                start_sec=norm_start,
                fps=eff_fps,
                index_from_start=index_from_start,
                max_frame_count=max_frame_count or meta.total_frames or None,
            )
        return webp_bytes

    def prefetch_window(
        self,
        video_path: Path,
        *,
        center_frame: int,
        target_w: int = 1800,
        target_h: int = 1200,
        start_sec: float = 0.0,
        fps: Fraction | None = None,
        index_from_start: bool = False,
        radius: int | None = None,
        max_frame_count: int | None = None,
    ) -> int:
        """Schedule background decoding for ``[center_frame - R .. center_frame + R]``."""
        rad = self.prefetch_radius if radius is None else max(0, int(radius))
        if rad <= 0:
            return 0
        path = Path(video_path).resolve()
        meta = self.get_source_meta(path)
        eff_fps = fps or meta.fps
        fps_key = f"{eff_fps.numerator}/{eff_fps.denominator}"
        norm_start = round(max(0.0, float(start_sec)), 6)

        hi_bound = (
            min(center_frame + rad, max_frame_count - 1)
            if (max_frame_count is not None and max_frame_count > 0)
            else (center_frame + rad)
        )
        lo_bound = max(0, center_frame - rad)

        # Prioritize closest neighbors outward from center_frame
        offsets = sorted(
            (f for f in range(lo_bound, hi_bound + 1) if f != center_frame),
            key=lambda f: abs(f - center_frame),
        )
        scheduled = 0
        for f_idx in offsets:
            key = (str(path), int(f_idx), int(target_w), int(target_h), norm_start, fps_key, index_from_start)
            with self._lock:
                if key in self._cache or key in self._inflight:
                    continue
                self._inflight.add(key)
                generation = self._cache_generation

            def _worker(
                _key: tuple[str, int, int, int, float, str, bool] = key,
                _idx: int = f_idx,
                _generation: int = generation,
            ) -> None:
                try:
                    data = self._decode_single_webp(
                        path,
                        meta,
                        _idx,
                        target_w=target_w,
                        target_h=target_h,
                        start_sec=norm_start,
                        fps=eff_fps,
                        index_from_start=index_from_start,
                    )
                    with self._lock:
                        if _generation != self._cache_generation:
                            return
                        self._cache[_key] = data
                        self._cache.move_to_end(_key)
                        while len(self._cache) > self.max_cache_entries:
                            self._cache.popitem(last=False)
                except Exception:
                    pass
                finally:
                    with self._lock:
                        self._inflight.discard(_key)

            with contextlib.suppress(RuntimeError):
                self._executor.submit(_worker)
                scheduled += 1
        return scheduled

    def cache_size(self) -> int:
        with self._lock:
            return len(self._cache)

    def _decode_single_rgb_fp32(
        self,
        video_path: Path,
        meta: SourceColorMeta,
        frame_index: int,
        *,
        target_w: int,
        target_h: int,
        start_sec: float,
        fps: Fraction,
        index_from_start: bool = False,
    ) -> torch.Tensor:
        """Decode exact frame with explicit ``zscale`` into FP32 ``(3, H, W)`` in ``[0, 1]``."""
        fps_f = float(fps) if float(fps) > 0 else 29.97
        target_ts, selector = self._frame_seek(
            frame_index, start_sec, fps, index_from_start=index_from_start,
        )
        vf_rgb24 = build_zscale_rgb_filter(meta, target_w=target_w, target_h=target_h)
        # Upgrade terminal format to rgb48le so 10-bit masters retain full precision in RAM
        vf_rgb48 = vf_rgb24.replace("format=rgb24", "format=rgb48le")
        expected_bytes = int(target_h) * int(target_w) * 3 * 2

        def _run_ffmpeg(ts: float) -> bytes:
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
            if ts > 0.0:
                cmd.extend(["-ss", f"{ts:.6f}"])
            cmd.extend(
                [
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-vf",
                    selector + vf_rgb48,
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb48le",
                    "pipe:1",
                ]
            )
            proc = subprocess.run(
                cmd, capture_output=True, timeout=25, check=False, **hidden_subprocess_kwargs()
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"FFmpeg zscale->rgb48le fallo en frame {frame_index}: "
                    f"{proc.stderr.decode(errors='replace').strip()}"
                )
            return proc.stdout

        raw = _run_ffmpeg(target_ts)
        if len(raw) != expected_bytes and target_ts > 0.0 and not index_from_start:
            fallback_ts = max(0.0, target_ts - (0.6 / fps_f))
            raw = _run_ffmpeg(fallback_ts)
        if len(raw) != expected_bytes:
            raise RuntimeError(
                f"No se pudo decodificar cuadro RGB 16-bit valido para frame {frame_index} "
                f"(recibido={len(raw)} B, esperado={expected_bytes} B)."
            )
        arr = np.frombuffer(raw, dtype="<u2").reshape(target_h, target_w, 3).copy()
        tensor = torch.from_numpy(arr).to(dtype=torch.float32).div_(65535.0)
        return tensor.permute(2, 0, 1).contiguous()

    @staticmethod
    def compute_fast_dimensions(
        target_w: int,
        target_h: int,
        *,
        max_fast_width: int = 900,
    ) -> tuple[int, int, float]:
        """Compute even-dimension fast preview size (max width ``900 px``) and scale factor."""
        w = max(2, int(target_w))
        h = max(2, int(target_h))
        if w <= max_fast_width:
            return w, h, 1.0
        scale = float(max_fast_width) / float(w)
        fast_w = max(2, int(round(w * scale)) // 2 * 2)
        fast_h = max(2, int(round(h * scale)) // 2 * 2)
        return fast_w, fast_h, float(fast_w) / float(w)

    def extract_frame_rgb_fp32(
        self,
        video_path: Path,
        frame_index: int,
        *,
        target_w: int = 1800,
        target_h: int = 1200,
        start_sec: float = 0.0,
        fps: Fraction | None = None,
        index_from_start: bool = False,
        quality: str = "full",
        max_fast_width: int = 900,
    ) -> torch.Tensor:
        """Extract exact ``frame_index`` as cached FP32 ``(3, H, W)`` tensor in ``[0, 1]``.

        Supports ``quality="full"`` (native ``target_w x target_h``) and ``quality="fast"``
        (downscaled to max ``900 px`` wide, 4x fewer pixels) with separate LRU caches so
        interactive slider drags never re-invoke FFmpeg.
        """
        if frame_index < 0:
            raise ValueError(f"frame_index debe ser >= 0, recibido {frame_index}")

        path = Path(video_path).resolve()
        meta = self.get_source_meta(path)
        eff_fps = fps or meta.fps
        fps_key = f"{eff_fps.numerator}/{eff_fps.denominator}"
        norm_start = round(max(0.0, float(start_sec)), 6)
        if quality == "fast":
            width, height, _ = self.compute_fast_dimensions(
                target_w, target_h, max_fast_width=max_fast_width
            )
            cache, capacity = self._rgb_fast_cache, 32
        else:
            width, height = target_w, target_h
            cache, capacity = self._rgb_cache, 16

        stat = path.stat()
        key = (
            str(path), stat.st_mtime_ns, stat.st_size, frame_index,
            width, height, norm_start, fps_key, index_from_start,
        )
        with self._lock:
            generation = self._cache_generation
            cached = cache.get(key)
            if cached is not None:
                cache.move_to_end(key)
                return cached

        frame_chw = self._decode_single_rgb_fp32(
            path,
            meta,
            frame_index,
            target_w=width,
            target_h=height,
            start_sec=norm_start,
            fps=eff_fps,
            index_from_start=index_from_start,
        )
        with self._lock:
            if generation != self._cache_generation:
                return frame_chw
            cache[key] = frame_chw
            cache.move_to_end(key)
            while len(cache) > capacity:
                cache.popitem(last=False)
        return frame_chw

    def clear_cache(
        self,
        paths: list[Path] | tuple[Path, ...] | None = None,
        *,
        song_id: str | None = None,
    ) -> dict[str, int]:
        """Clear all or path-filtered LRU WebP, RGB FP32, fast RGB, local 3D proxy, and ffprobe metadata caches."""
        removed_proxy = self._local_proxy_engine.clear_cache(song_id=song_id if paths is not None else None)
        with self._lock:
            self._cache_generation += 1
            if paths is None:
                counts = {
                    "webp": len(self._cache),
                    "rgb_full": len(self._rgb_cache),
                    "rgb_fast": len(self._rgb_fast_cache),
                    "meta": len(self._meta_cache),
                    "depth3d_proxy": removed_proxy,
                }
                self._cache.clear()
                self._rgb_cache.clear()
                self._rgb_fast_cache.clear()
                self._meta_cache.clear()
                counts["total"] = sum(counts.values())
                return counts

            target_strs = {str(Path(p).resolve()) for p in paths}
            removed_webp = 0
            for key in [k for k in self._cache if k[0] in target_strs]:
                self._cache.pop(key, None)
                removed_webp += 1
            removed_full = 0
            for key in [k for k in self._rgb_cache if k[0] in target_strs]:
                self._rgb_cache.pop(key, None)
                removed_full += 1
            removed_fast = 0
            for key in [k for k in self._rgb_fast_cache if k[0] in target_strs]:
                self._rgb_fast_cache.pop(key, None)
                removed_fast += 1
            removed_meta = 0
            for key in [k for k in self._meta_cache if k[0] in target_strs]:
                self._meta_cache.pop(key, None)
                removed_meta += 1
            return {
                "webp": removed_webp,
                "rgb_full": removed_full,
                "rgb_fast": removed_fast,
                "meta": removed_meta,
                "depth3d_proxy": removed_proxy,
                "total": removed_webp + removed_full + removed_fast + removed_meta + removed_proxy,
            }

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


@torch.no_grad()
def encode_rgb_chw_to_webp(
    rgb_chw: torch.Tensor,
    *,
    lossless: bool = True,
    quality: int = 90,
    method: int = 0,
) -> bytes:
    """Encode an FP32 ``(3, H, W)`` RGB tensor in ``[0, 1]`` to WebP bytes via FFmpeg.

    - ``lossless=True``: lossless WebP for 1:1 / 200%-400% loupe QA inspection.
    - ``lossless=False``: fast WebP (``quality=90, method=0``) for <180 ms interactive previews.
    """
    if rgb_chw.ndim != 3 or rgb_chw.shape[0] != 3:
        raise ValueError(f"Se esperaba tensor (3, H, W), recibido {tuple(rgb_chw.shape)}.")
    _, height, width = rgb_chw.shape
    u8 = (
        rgb_chw.detach()
        .to(device="cpu", dtype=torch.float32)
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(dtype=torch.uint8)
        .permute(1, 2, 0)
        .contiguous()
        .numpy()
    )
    codec_args = (
        ["-c:v", "libwebp", "-lossless", "1", "-compression_level", "0"]
        if lossless
        else [
            "-c:v",
            "libwebp",
            "-lossless",
            "0",
            "-quality",
            str(max(1, min(100, int(quality)))),
            "-compression_level",
            str(max(0, min(6, int(method)))),
        ]
    )
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{width}x{height}",
        "-i",
        "pipe:0",
        "-frames:v",
        "1",
        *codec_args,
        "-f",
        "webp",
        "pipe:1",
    ]
    proc = subprocess.run(
        cmd,
        input=u8.tobytes(),
        capture_output=True,
        timeout=25,
        check=False,
        **hidden_subprocess_kwargs(),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg libwebp fallo: {proc.stderr.decode(errors='replace').strip()}"
        )
    data = proc.stdout
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        raise RuntimeError("Salida WebP invalida.")
    return data


@torch.no_grad()
def encode_rgb_chw_to_lossless_webp(rgb_chw: torch.Tensor) -> bytes:
    """Encode an FP32 ``(3, H, W)`` RGB tensor in ``[0, 1]`` to Lossless WebP bytes via FFmpeg."""
    return encode_rgb_chw_to_webp(rgb_chw, lossless=True)
