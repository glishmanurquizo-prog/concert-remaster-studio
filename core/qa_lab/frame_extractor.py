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
    ) -> None:
        self.max_cache_entries = max(32, int(max_cache_entries))
        self.prefetch_radius = max(0, int(prefetch_radius))
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, int, int, int, float, str], bytes] = OrderedDict()
        self._meta_cache: dict[tuple[str, float], SourceColorMeta] = {}
        self._inflight: set[tuple[str, int, int, int, float, str]] = set()
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, int(prefetch_workers)),
            thread_name_prefix="qa-frame-prefetch",
        )

    def get_source_meta(self, video_path: Path) -> SourceColorMeta:
        path = Path(video_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Archivo de video no encontrado: {path}")
        mtime = path.stat().st_mtime
        meta_key = (str(path), mtime)
        with self._lock:
            cached = self._meta_cache.get(meta_key)
        if cached is not None:
            return cached
        meta = probe_source_color_meta(path)
        with self._lock:
            self._meta_cache[meta_key] = meta
        return meta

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
    ) -> bytes:
        fps_f = float(fps) if float(fps) > 0 else 29.97
        target_ts = max(0.0, float(start_sec) + (int(frame_index) / fps_f))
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
                    vf,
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
            proc = subprocess.run(cmd, capture_output=True, timeout=25, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"FFmpeg zscale->WebP fallo en frame {frame_index}: "
                    f"{proc.stderr.decode(errors='replace').strip()}"
                )
            return proc.stdout

        data = _run_ffmpeg(target_ts)
        if not data and target_ts > 0.0:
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
        cache_key = (str(path), int(frame_index), int(target_w), int(target_h), norm_start, fps_key)

        with self._lock:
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
        )

        with self._lock:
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
            key = (str(path), int(f_idx), int(target_w), int(target_h), norm_start, fps_key)
            with self._lock:
                if key in self._cache or key in self._inflight:
                    continue
                self._inflight.add(key)

            def _worker(
                _key: tuple[str, int, int, int, float, str] = key,
                _idx: int = f_idx,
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
                    )
                    with self._lock:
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

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
