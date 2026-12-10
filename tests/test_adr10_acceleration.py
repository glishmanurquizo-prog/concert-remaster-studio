"""Tests for Milestone 2.4 / ADR-10 Phase A & A+ Acceleration, 3-Lane Zero-Copy I/O & Adaptive Routing."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from apps.api.config import StudioSettings
from apps.api.main import create_app
from core.color_and_vfi.oklab_p010 import rgb_fp32_to_p010le_gpu
from core.vsr_cloud import modal_app
from core.vsr_cloud.adaptive_router import (
    CANVAS_2_0X_HW,
    TILE_2_0X_HW,
    TILE_2_5X_HW,
    analyze_proxy_frames,
    detect_camera_cuts,
    resolve_work_geometry_for_scale,
    upscale_2x_to_canvas_masked,
)
from core.vsr_cloud.modal_app import (
    NTSC_2997,
    atomic_commit_file,
    atomic_write_bytes,
    build_stage2_nvenc_cmd,
    pad_frames_to_causal_slice8,
    resolve_static_2x2_tile_params,
    resolve_static_2x2_tiles_for_canvas,
)
from core.vsr_cloud.vae_accelerator import (
    VaeSiliconAccelerator,
    build_mega_cache_key,
    resolve_mega_cache_dir,
)
from core.vsr_cloud.zero_copy_io import (
    Lane2Result,
    ThreeLaneZeroIdlePipeline,
    commit_lane3_segment,
    encode_p010_batches_lane3,
    probe_nvcodec_zero_copy,
    stage_segment_to_tmp,
)


class _FakeGraph:
    def __init__(self, body: Callable[[], None]) -> None:
        self._body = body
        self.replays = 0

    def replay(self) -> None:
        self.replays += 1
        self._body()


class _FakeGraphBackend:
    def __init__(self, *, fail_on_capture: bool = False) -> None:
        self.fail_on_capture = fail_on_capture
        self.captured_count = 0

    def is_available(self, _device: torch.device) -> bool:
        return True

    def capture(self, fn: Callable[[], None], _device: torch.device) -> _FakeGraph:
        if self.fail_on_capture:
            raise RuntimeError("CUDA Graph capture unsupported on simulated sm_120 kernel")
        self.captured_count += 1
        return _FakeGraph(fn)


def test_mega_cache_partitioned_key_save_load_and_safe_eager_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify partitioned Mega-Cache key, atomic save/load + commit, and clean compiled_graph -> eager fallback."""
    key = build_mega_cache_key(
        gpu_sku="RTX-PRO-6000 sm_120",
        torch_version="2.10.0+cu130",
        triton_version="3.3.0",
        trt_version="none",
    )
    assert key == "rtx-pro-6000_sm_120_2.10.0_cu130_3.3.0_none"

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    cache_dir = resolve_mega_cache_dir(work_mount=work_dir, cache_key=key)
    assert cache_dir == work_dir / ".mega_cache" / key
    assert cache_dir.is_dir()

    loaded_payloads: list[bytes] = []
    commits: list[str] = []
    payload = b"MEGACACHE_ENCODE"

    class FakeCompilerApi:
        def load_cache_artifacts(self, data: bytes) -> dict[str, int]:
            loaded_payloads.append(data)
            return {"entries": 4}

        def save_cache_artifacts(self) -> tuple[bytes, dict[str, int]]:
            return payload, {"entries": 4}

    # Cold worker: cache miss -> compile -> atomic save + volume commit
    cold_accel = VaeSiliconAccelerator(
        mode="compiled_graph",
        work_mount=work_dir,
        cache_key=key,
        compiler_api=FakeCompilerApi(),
        graph_backend=_FakeGraphBackend(),
        compile_fn=lambda fn, **_kw: fn,
    )
    assert cold_accel.load_mega_cache() is False
    assert cold_accel.snapshot_telemetry().mega_cache_hit is False

    cold_accel.get_compiled_callable("encode_640x960", lambda x: x)
    assert cold_accel.save_mega_cache(phase="encode", commit_cb=lambda: commits.append("commit"))
    payload = b"MEGACACHE_DECODE"
    cold_accel.get_compiled_callable("decode_640x960", lambda x: x)
    assert cold_accel.save_mega_cache(commit_cb=lambda: commits.append("commit")) is True
    assert commits == ["commit", "commit"]

    # Interrupt publication of a new decode checkpoint. Both prior checkpoints are still readable.
    def fail_replace(*_args: Any) -> None:
        raise OSError("publicacion interrumpida")

    payload = b"INCOMPLETE"
    cold_accel.get_compiled_callable("decode_512x752", lambda x: x)
    with monkeypatch.context() as interrupted:
        interrupted.setattr(os, "replace", fail_replace)
        assert cold_accel.save_mega_cache(commit_cb=lambda: commits.append("commit")) is False
    assert commits == ["commit", "commit"]
    assert not list(cache_dir.glob("*.tmp"))

    # Warm worker: cache hit on startup
    warm_accel = VaeSiliconAccelerator(
        mode="compiled_graph",
        work_mount=work_dir,
        cache_key=key,
        compiler_api=FakeCompilerApi(),
        graph_backend=_FakeGraphBackend(),
        compile_fn=lambda fn, **_kw: fn,
    )
    assert warm_accel.load_mega_cache() is True
    assert warm_accel.snapshot_telemetry().mega_cache_hit is True
    assert loaded_payloads == [b"MEGACACHE_ENCODE", b"MEGACACHE_DECODE"]

    # Safe fallback: failing torch.compile cleanly degrades compiled_graph -> eager without crashing
    def _broken_compile(_fn: Any, **_kw: Any) -> Any:
        raise RuntimeError("Inductor sm_120 kernel failure")

    fallback_accel = VaeSiliconAccelerator(
        mode="compiled_graph",
        work_mount=work_dir,
        cache_key=key,
        compiler_api=FakeCompilerApi(),
        graph_backend=_FakeGraphBackend(),
        compile_fn=_broken_compile,
    )

    def _causal_slice(x: torch.Tensor, cache: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        prev = cache[0] if cache else torch.zeros_like(x[:, :, :1])
        out = x + 0.1 * prev.mean(dim=2, keepdim=True)
        return out, [x[:, :, -1:].clone()]

    sample = torch.rand((1, 3, 29, 16, 16), dtype=torch.float32)
    out = fallback_accel.run_causal_tile_slices(
        sample, _causal_slice, phase="encode", tile_hw=(640, 960), slice_latents=8
    )
    assert out.shape == sample.shape
    tel = fallback_accel.snapshot_telemetry()
    assert tel.vae_accel_requested == "compiled_graph"
    assert tel.vae_accel_mode == "eager"
    assert tel.fallback_reason is not None and "eager" in tel.fallback_reason.lower()


def test_manual_cuda_graphs_init_active_respect_causal_slice8_and_exact_math() -> None:
    """Exactly 2 static graphs (INIT & ACTIVE) are captured per tile resolution with exact causal equivalence."""
    # Pad 70 frames -> exact 93 frames = 29 (INIT) + 32 (ACTIVE #1) + 32 (ACTIVE #2)
    raw_frames = torch.rand((70, 16, 16, 3), dtype=torch.float16)
    padded_thwc, orig_n = pad_frames_to_causal_slice8(raw_frames, slice_latents=8)
    assert orig_n == 70
    assert int(padded_thwc.shape[0]) == 93  # 29 + 32 * 2

    # Convert to 5D (B=1, C=3, T=93, H=16, W=16)
    tile_5d = padded_thwc.permute(3, 0, 1, 2).unsqueeze(0).contiguous()

    def _causal_conv_sim(
        x_slice: torch.Tensor,
        cache_state: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # Uses CausalMemoryCache tail frame across slices (INIT has empty cache, ACTIVE uses tail)
        tail = cache_state[0] if cache_state else x_slice[:, :, :1]
        shifted = torch.cat((tail, x_slice[:, :, :-1]), dim=2)
        out = (0.75 * x_slice.float() + 0.25 * shifted.float()).to(dtype=torch.float16)
        new_cache = [x_slice[:, :, -1:].clone()]
        return out, new_cache

    backend = _FakeGraphBackend()
    accel = VaeSiliconAccelerator(
        mode="compiled_graph",
        graph_backend=backend,
        compile_fn=lambda fn, **_kw: fn,
    )
    eager = VaeSiliconAccelerator(mode="eager")

    out_graph = accel.run_causal_tile_slices(
        tile_5d, _causal_conv_sim, phase="encode", tile_hw=(640, 960), slice_latents=8
    )
    out_eager = eager.run_causal_tile_slices(
        tile_5d, _causal_conv_sim, phase="encode", tile_hw=(640, 960), slice_latents=8
    )

    assert out_graph.shape == tile_5d.shape
    assert out_graph.dtype == torch.float16
    assert torch.allclose(out_graph, out_eager, atol=1e-5)

    # Exactly 2 static graphs captured for (encode, 640x960): INIT (1 replay) and ACTIVE (2 replays)
    assert accel.captured_stages_for("encode", (640, 960)) == ["ACTIVE", "INIT"]
    assert backend.captured_count == 2
    assert accel.snapshot_telemetry().graph_replays == 3

    # Re-running a second tile of the same shape reuses both graphs without capturing new ones
    out_graph_2 = accel.run_causal_tile_slices(
        tile_5d * 0.5, _causal_conv_sim, phase="encode", tile_hw=(640, 960), slice_latents=8
    )
    assert out_graph_2.shape == tile_5d.shape
    assert backend.captured_count == 2
    assert accel.snapshot_telemetry().graph_replays == 6

    # BF16 must be strictly rejected per ADR-10
    with pytest.raises(ValueError, match="BF16"):
        accel.run_causal_tile_slices(
            tile_5d.to(torch.bfloat16), _causal_conv_sim, phase="decode", tile_hw=(512, 752)
        )


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed in PATH",
)
def test_nvcodec_zero_copy_probe_and_pinned_fallback_three_lane_pipeline(tmp_path: Path) -> None:
    """Verify probe_nvcodec_zero_copy (pass & gVisor nvproxy fail), Lane 3 fallback p6, and 3-lane pipeline."""

    # 1. Probe success with simulated PyNvVideoCodec 2.2.4
    class _FakeNvEncoderOk:
        def Encode(self, frame: Any) -> bytes:
            y, uv = [plane.__cuda_array_interface__ for plane in frame.cuda()]
            assert y["shape"] == (128, 256, 1)
            assert uv["shape"] == (64, 128, 2)
            assert uv["data"][0] - y["data"][0] == 128 * 256 * 2
            return b"\x00\x00\x00\x01\x40\x01"

        def EndEncode(self) -> bytes:
            return b"\x00\x00\x00\x01\x42\x01"

    fake_mod_ok = SimpleNamespace(
        __version__="2.2.4",
        CreateEncoder=lambda **_kw: _FakeNvEncoderOk(),
    )
    res_ok = probe_nvcodec_zero_copy(nvcodec_module=fake_mod_ok, cuda_available=True)
    assert res_ok.available is True
    assert res_ok.zero_copy_active is True
    assert res_ok.version == "2.2.4"
    assert res_ok.fallback_reason is None

    # 2. Probe failure (simulated gVisor nvproxy blocking direct P010 CUDA surface)
    def _fail_create(**_kw: Any) -> Any:
        raise RuntimeError("gVisor nvproxy: cuCtxCreate / P010 surface rejected")

    fake_mod_fail = SimpleNamespace(__version__="2.2.4", CreateEncoder=_fail_create)
    res_fail = probe_nvcodec_zero_copy(nvcodec_module=fake_mod_fail, cuda_available=True)
    assert res_fail.available is True
    assert res_fail.zero_copy_active is False
    assert res_fail.fallback_reason is not None and "nvproxy" in res_fail.fallback_reason.lower()

    # 3. Lane 3 fallback uses -preset p6 -tune hq (zero -tune uhq) and encodes exact frames
    seen_presets: list[str] = []

    def _cpu_cmd(output: str, *, width: int, height: int, fps: Fraction, **kw: Any) -> list[str]:
        preset = str(kw.get("preset", "p4"))
        seen_presets.append(preset)
        real = build_stage2_nvenc_cmd(output, width=width, height=height, fps=fps, **kw)
        assert "-preset" in real and real[real.index("-preset") + 1] == "p6"
        assert "-tune" in real and real[real.index("-tune") + 1] == "hq"
        assert "uhq" not in real
        return [*real[: real.index("-c:v")], "-c:v", "ffv1", "-pix_fmt", "yuv420p10le", output]

    rgb_batch = torch.full((6, 32, 32, 3), 0.35, dtype=torch.float32)
    p010_batch = rgb_fp32_to_p010le_gpu(rgb_batch, apply_dither=True)
    out_mkv = tmp_path / "lane3_fallback.mkv"
    report = encode_p010_batches_lane3(
        [p010_batch],
        output_path=out_mkv,
        width=32,
        height=32,
        fps=NTSC_2997,
        probe=res_fail,
        nvenc_cmd_builder=_cpu_cmd,
        atomic_commit_fn=atomic_commit_file,
    )
    assert seen_presets == ["p6"]
    assert report.nvcodec_zero_copy_active is False
    assert report.encoder_backend == "pinned_double_buffer_nvenc_p6"
    assert report.frames_encoded == 6
    assert modal_app.count_video_packets(out_mkv) == 6

    # 4. Real 3-Lane Zero-Idle Pipeline (bounded max_queue_size=1)
    seg_dir = tmp_path / "vol_segs"
    seg_dir.mkdir()
    for idx in (0, 1, 2):
        (seg_dir / f"seg_{idx:04d}.mkv").write_bytes(f"mkv-{idx}".encode())

    vol_commits: list[int] = []
    with pytest.raises(ValueError, match="max_queue_size=1"):
        ThreeLaneZeroIdlePipeline(
            prefetch_fn=lambda i: stage_segment_to_tmp(seg_dir / f"seg_{i:04d}.mkv", segment_index=i),
            gpu_infer_fn=lambda p: Lane2Result(
                p.segment_index, p.local_mkv_path, seg_dir / "x", seg_dir / "y", {}, p.scratch_dir
            ),
            commit_fn=lambda r: {"segment_index": r.segment_index},
            max_prefetch_queue=4,
        )

    def _infer(prefetched: Any) -> Lane2Result:
        idx = prefetched.segment_index
        tmp_mp4 = (prefetched.scratch_dir or tmp_path) / f"seg_{idx:04d}.mp4"
        tmp_mp4.write_bytes(b"mp4data")
        return Lane2Result(
            segment_index=idx,
            temp_output_path=tmp_mp4,
            dest_output_path=seg_dir / f"seg_{idx:04d}.mp4",
            done_json_path=seg_dir / f"seg_{idx:04d}.done.json",
            telemetry={"nvcodec_zero_copy_active": False, "vae_accel_mode": "compiled_graph"},
            scratch_dir=prefetched.scratch_dir,
        )

    pipe = ThreeLaneZeroIdlePipeline(
        prefetch_fn=lambda i: stage_segment_to_tmp(
            seg_dir / f"seg_{i:04d}.mkv", segment_index=i, tmp_root=tmp_path
        ),
        gpu_infer_fn=_infer,
        commit_fn=lambda r: commit_lane3_segment(
            r,
            atomic_commit_fn=atomic_commit_file,
            atomic_write_bytes_fn=atomic_write_bytes,
            vol_commit_cb=lambda: vol_commits.append(r.segment_index),
        ),
        max_prefetch_queue=1,
    )
    results = pipe.run([0, 1, 2])
    assert [r["segment_index"] for r in results] == [0, 1, 2]
    assert len(vol_commits) == 3
    for idx in (0, 1, 2):
        assert (seg_dir / f"seg_{idx:04d}.mp4").is_file()
        assert (seg_dir / f"seg_{idx:04d}.done.json").is_file()
        assert "lane1_prefetch_s" in results[idx]
        assert "lane2_gpu_s" in results[idx]
        assert "lane3_commit_s" in results[idx]


def test_three_lane_drains_after_infer_or_commit_failure(tmp_path: Path) -> None:
    src = tmp_path / "source.mkv"
    src.write_bytes(b"segment")

    def infer(prefetched: Any) -> Lane2Result:
        return Lane2Result(
            prefetched.segment_index, prefetched.local_mkv_path, tmp_path / "out",
            tmp_path / "done", {}, prefetched.scratch_dir,
        )

    def fail(_: Any) -> Any:
        raise RuntimeError("injected failure")

    for gpu, commit in ((fail, lambda _: {}), (infer, fail)):
        pipeline = ThreeLaneZeroIdlePipeline(
            prefetch_fn=lambda i: stage_segment_to_tmp(src, segment_index=i, tmp_root=tmp_path),
            gpu_infer_fn=gpu,
            commit_fn=commit,
        )
        with pytest.raises(RuntimeError, match="injected failure"):
            pipeline.run(range(12))
        assert not list(tmp_path.glob("lane1_seg_*"))



def test_adaptive_router_switches_strictly_at_camera_cuts_and_upscales_2x_to_1800x1200() -> None:
    """Adaptive router switches strictly on real camera cuts: dark smoke -> 2.0x, texture/face -> 2.5x."""
    rng = np.random.default_rng(123)
    h, w = 240, 320

    # Shot 0 (frames 0..19): Dense dark concert smoke (Y < 0.15, low HF) -> 2.0x
    smoke_base = np.full((h, w, 3), 16, dtype=np.uint8)
    shot0 = np.stack([smoke_base for _ in range(20)], axis=0)

    # Shot 1 (frames 20..39): High-texture bright concert close-up with warm skin portrait -> 2.5x
    tex_frame = rng.integers(60, 230, size=(h, w, 3), dtype=np.uint8)
    # Add prominent warm portrait skin patch in center with internal high-frequency edges
    tex_frame[40:180, 90:230, 0] = 205
    tex_frame[40:180, 90:230, 1] = 148
    tex_frame[40:180, 90:230, 2] = 118
    tex_frame[80:95, 115:145, :] = 40  # eye contrast
    tex_frame[80:95, 175:205, :] = 40
    tex_frame[135:148, 130:190, :] = 70  # mouth contrast
    shot1 = np.stack([tex_frame for _ in range(20)], axis=0)

    # Shot 2 (frames 40..59): Dark smooth backlight smoke again -> 2.0x
    smoke2 = np.full((h, w, 3), 12, dtype=np.uint8)
    shot2 = np.stack([smoke2 for _ in range(20)], axis=0)

    proxy = np.concatenate((shot0, shot1, shot2), axis=0)

    cuts = detect_camera_cuts(proxy)
    assert cuts == [20, 40]

    plan = analyze_proxy_frames(
        proxy,
        routing_mode="adaptive_2x_2_5x",
        chunk_useful_ranges=[(0, 0, 20), (1, 20, 40), (2, 40, 60)],
    )
    assert len(plan.shots) == 3
    assert plan.shots[0].scale_tier == "2.0x"
    assert plan.shots[0].dark_smoke_fraction > 0.9
    assert plan.shots[1].scale_tier == "2.5x"
    assert plan.shots[1].has_closeup_face is True
    assert plan.shots[2].scale_tier == "2.0x"

    # Strict camera-cut boundary invariant: zero transitions inside any shot
    assert plan.per_chunk_scale == {0: "2.0x", 1: "2.5x", 2: "2.0x"}
    assert plan.ratio_2_0x == pytest.approx(40.0 / 60.0, abs=1e-3)
    assert plan.estimated_vae_pixel_saving_pct > 20.0

    split_inside_shot = analyze_proxy_frames(
        proxy,
        routing_mode="adaptive_2x_2_5x",
        chunk_useful_ranges=[(0, 0, 10), (1, 10, 40), (2, 40, 60)],
    )
    assert split_inside_shot.per_chunk_scale == {0: "2.5x", 1: "2.5x", 2: "2.0x"}
    assert split_inside_shot.ratio_2_0x == pytest.approx(20 / 60)

    # Verify exact 2.0x tile geometry (512x752 over 960x1440 = -37.33% pixels vs 640x960)
    geom_2x = resolve_work_geometry_for_scale("2.0x", output_h=1200, output_w=1800)
    assert (geom_2x["work_h"], geom_2x["work_w"]) == CANVAS_2_0X_HW == (960, 1440)
    assert geom_2x["tile_hw"] == TILE_2_0X_HW == (512, 752)
    tiles_2x = resolve_static_2x2_tiles_for_canvas(960, 1440)
    assert resolve_static_2x2_tile_params(tiles_2x) == ((512, 752), (64, 64))
    pixel_ratio = (TILE_2_0X_HW[0] * TILE_2_0X_HW[1]) / float(TILE_2_5X_HW[0] * TILE_2_5X_HW[1])
    assert (1.0 - pixel_ratio) * 100.0 == pytest.approx(37.33, abs=0.1)

    # Verify masked 2.0x (1440x960) -> uniform 1800x1200 upscale finisher
    sample_2x = torch.rand((2, 960, 1440, 3), dtype=torch.float16)
    upscaled, backend = upscale_2x_to_canvas_masked(
        sample_2x, target_h=1200, target_w=1800, use_span_if_available=False
    )
    assert upscaled.shape == (2, 1200, 1800, 3)
    assert upscaled.dtype == torch.float16
    assert backend == "masked_guided_lce_cas"


def test_api_finops_adaptive_routing_reduces_estimate_and_persists_modes(tmp_path: Path) -> None:
    """POST /api/batches/estimate and /api/batches wire vsr_routing_mode and vae_accel_mode into FinOps."""
    settings = StudioSettings(app_data_dir=tmp_path / "studio_data", session_token="test-tok-adr10")
    app = create_app(settings=settings, orchestrator_kwargs={"auto_watch": False})
    headers = {"X-Studio-Session": "test-tok-adr10"}

    # Seed one 5-minute concert asset directly into SQLite
    db = app.state.db
    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO media_assets (
                id, file_path, filename, duration_s, width, height,
                fps_num, fps_den, sar, dar, pix_fmt, codec_name,
                audio_codec, audio_channels, total_frames, segment_count_600f,
                ai_traffic_light, ai_notes, ffprobe_json, scanned_at
            ) VALUES (
                'ast_concert_01', 'C:/fake/concert.mkv', 'concert.mkv', 300.0, 720, 480,
                30000, 1001, '8:9', '4:3', 'yuv420p10le', 'ffv1',
                'flac', 2, 8991, 15, 'VERDE', 'OK', '{}', '2026-12-09T00:00:00Z'
            )
            """
        )

    with TestClient(app) as client:
        est_25 = client.post(
            "/api/batches/estimate",
            headers=headers,
            json={
                "asset_ids": ["ast_concert_01"],
                "vsr_routing_mode": "fixed_2_5x",
                "vae_accel_mode": "compiled_graph",
            },
        )
        assert est_25.status_code == 200
        d25 = est_25.json()

        est_adapt = client.post(
            "/api/batches/estimate",
            headers=headers,
            json={
                "asset_ids": ["ast_concert_01"],
                "vsr_routing_mode": "adaptive_2x_2_5x",
                "vae_accel_mode": "compiled_graph",
            },
        )
        assert est_adapt.status_code == 200
        dad = est_adapt.json()

        # Adaptive 2.0x/2.5x must reduce estimated GPU cost and ETA in real time (-20% to -35%)
        assert dad["vsr_routing_mode"] == "adaptive_2x_2_5x"
        assert dad["vae_accel_mode"] == "compiled_graph"
        assert dad["routing_savings_pct"] == pytest.approx(27.0)
        assert dad["estimate"]["stage2_gpu_usd"] < d25["estimate"]["stage2_gpu_usd"]
        assert dad["estimate"]["estimated_usd"] < d25["estimate"]["estimated_usd"]
        assert d25["estimate"]["total_segments"] == 15
        assert d25["estimate"]["eta_wall_s"] == 190
        assert d25["eta_seconds"] == 208
        assert dad["eta_seconds"] < d25["eta_seconds"]

        # Create batch persisting vsr_routing_mode & vae_accel_mode
        created = client.post(
            "/api/batches",
            headers=headers,
            json={
                "name": "Concert ADR-10 Adaptativo",
                "asset_ids": ["ast_concert_01"],
                "vsr_routing_mode": "adaptive_2x_2_5x",
                "vae_accel_mode": "compiled",
                "dispatch_cloud": False,
            },
        )
        assert created.status_code == 201
        body = created.json()
        assert body["vsr_routing_mode"] == "adaptive_2x_2_5x"
        assert body["vae_accel_mode"] == "compiled"


def test_blackwell_env_and_accelerator_force_aten_conv_autotune(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    import torch._inductor.config as ic

    assert modal_app.BLACKWELL_ENV["TORCHINDUCTOR_MAX_AUTOTUNE_CONV_BACKENDS"] == "ATEN"
    assert modal_app.BLACKWELL_ENV["TORCHINDUCTOR_COORDINATE_DESCENT_TUNING"] == "0"
    monkeypatch.setenv("TORCHINDUCTOR_MAX_AUTOTUNE_CONV_BACKENDS", "TRITON")
    calls: list[dict[str, Any]] = []

    def compile_fn(fn: Callable[..., Any], **kwargs: Any) -> Callable[..., Any]:
        assert os.environ["TORCHINDUCTOR_MAX_AUTOTUNE_CONV_BACKENDS"] == "ATEN"
        assert ic.max_autotune_conv_backends == "ATEN"
        if hasattr(ic, "coordinate_descent_tuning"):
            assert ic.coordinate_descent_tuning is False
        calls.append(dict(kwargs))
        return fn

    # Default mode must be eager (safe without torch.compile)
    default_accel = VaeSiliconAccelerator(work_mount=tmp_path, compile_fn=compile_fn)
    assert default_accel.requested_mode == "eager"
    assert default_accel.effective_mode == "eager"
    default_accel.get_compiled_callable("encode", lambda x: x)
    assert calls == []

    # Explicit compiled / compiled_graph must use mode="default" (never max-autotune-no-cudagraphs)
    patch_kwargs: dict[str, Any] = {"max_autotune_conv_backends": "TRITON"}
    if hasattr(ic, "coordinate_descent_tuning"):
        patch_kwargs["coordinate_descent_tuning"] = True
    with ic.patch(**patch_kwargs):
        accel = VaeSiliconAccelerator(mode="compiled", work_mount=tmp_path, compile_fn=compile_fn)
        accel.get_compiled_callable("encode", lambda x: x)
        accel.get_compiled_callable("decode", lambda x: x)
    assert [c.get("mode") for c in calls] == ["default", "default"]
    out = capsys.readouterr().out
    assert "[VAE-ACCEL] compile_start key=encode" in out
    assert "[VAE-ACCEL] compile_done key=encode" in out


def test_vae_accelerator_live_progress_logs_and_graph_replay_watchdog(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify compile/graph/tile live logs and immediate eager fallback on replay failure."""
    tiles = [torch.rand((1, 3, 61, 8, 8), dtype=torch.float16) for _ in range(4)]

    class _SimpleCausalMod(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 0.5

    mod = _SimpleCausalMod()

    def _assert_default_compile(fn: Callable[..., Any], **kw: Any) -> Callable[..., Any]:
        assert kw.get("mode") == "default"
        return fn

    accel = VaeSiliconAccelerator(
        mode="compiled_graph",
        work_mount=tmp_path,
        graph_backend=_FakeGraphBackend(),
        compile_fn=_assert_default_compile,
    )
    outs = accel.run_adapted_2x2_tiles(
        tiles, mod, phase="encode", tile_hw=(640, 960), slice_latents=8
    )
    assert len(outs) == 4
    logs = capsys.readouterr().out
    assert "[VAE-ACCEL] compile_start" in logs
    assert "[VAE-ACCEL] compile_done" in logs
    assert "[VAE-ACCEL] graph_capture_init" in logs
    assert "[VAE-ACCEL] graph_capture_active" in logs
    for idx in range(1, 5):
        assert f"tile {idx}/4" in logs

    # Watchdog: replay failure must immediately degrade to eager without aborting the batch
    class _BrokenReplayGraph:
        def replay(self) -> None:
            raise RuntimeError("CUDA graph replay failure simulated")

    class _BrokenGraphBackend:
        def is_available(self, device: torch.device) -> bool:
            return True

        def capture(self, fn: Callable[[], None], device: torch.device) -> Any:
            fn()
            return _BrokenReplayGraph()

    watchdog_accel = VaeSiliconAccelerator(
        mode="compiled_graph",
        work_mount=tmp_path,
        graph_backend=_BrokenGraphBackend(),
        compile_fn=lambda fn, **_kw: fn,
    )
    res = watchdog_accel.run_adapted_2x2_tiles(
        tiles[:1], mod, phase="decode", tile_hw=(640, 960), slice_latents=8
    )
    assert len(res) == 1
    tel = watchdog_accel.snapshot_telemetry()
    assert tel.vae_accel_requested == "compiled_graph"
    assert tel.vae_accel_mode == "eager"
    assert tel.fallback_reason is not None and "eager" in tel.fallback_reason.lower()
