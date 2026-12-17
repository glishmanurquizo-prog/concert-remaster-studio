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
    analyze_proxy_stream,
    classify_video_routing,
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
    DECODE_TEMPORAL_SLICE_LATENTS,
    MAX_DECODE_PEAK_TENSOR_GIB,
    VaeSiliconAccelerator,
    build_mega_cache_key,
    disable_dynamo_on_causal_cache,
    estimate_decode_peak_tensor_gib,
    find_pure_tensor_submodules,
    release_cuda_vram,
    resolve_mega_cache_dir,
    resolve_safe_decode_slice_latents,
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
        assert d25["estimate"]["eta_wall_s"] > 400.0
        assert d25["eta_seconds"] == pytest.approx(round(d25["estimate"]["eta_wall_s"] + 18.0, 1))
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


def test_zero_dynamo_recompilations_across_mutable_causal_memory_cache_slices(
    tmp_path: Path,
) -> None:
    """Real PyTorch Dynamo must incur 0 recompilations when iterating slices with a mutable memory_cache."""
    import torch._dynamo as dynamo
    from torch._dynamo import utils as dynamo_utils

    class _CausalMemoryCache:
        def __init__(self) -> None:
            self.plain: dict[str, torch.Tensor] = {}

        def _store(self, key: str, value: torch.Tensor) -> None:
            self.plain[key] = value

        def __setitem__(self, key: str, value: torch.Tensor) -> None:
            self.plain[key] = value

        def __getitem__(self, key: str) -> torch.Tensor:
            return self.plain[key]

        def get(self, key: str, default: Any = None) -> Any:
            return self.plain.get(key, default)

        def clear(self) -> None:
            self.plain.clear()

    class _InflatedCausalConv3d(torch.nn.Module):
        def __init__(self, channels: int) -> None:
            super().__init__()
            self.conv = torch.nn.Conv3d(channels, channels, kernel_size=1)

        def forward(
            self, x: torch.Tensor, *, memory_cache: _CausalMemoryCache, cache_key: str
        ) -> torch.Tensor:
            prev = memory_cache.get(cache_key)
            y = self.conv(x)
            if prev is not None:
                y = y + 0.1 * prev[:, :, -1:]
            memory_cache._store(cache_key, y[:, :, -1:].detach())
            return y

    class _ResnetBlock(torch.nn.Module):
        def __init__(self, channels: int) -> None:
            super().__init__()
            self.conv1 = _InflatedCausalConv3d(channels)
            self.attn = torch.nn.Sequential(torch.nn.Conv3d(channels, channels, kernel_size=1))

        def forward(
            self, x: torch.Tensor, *, memory_cache: _CausalMemoryCache, prefix: str
        ) -> torch.Tensor:
            h = self.conv1(x, memory_cache=memory_cache, cache_key=f"{prefix}_c1")
            return h + 0.05 * self.attn(h)

    class _FakeEncoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = _ResnetBlock(4)

        def forward(
            self, x: torch.Tensor, *, memory_cache: _CausalMemoryCache, slice_idx: int
        ) -> torch.Tensor:
            # Mutate cache.plain with growing dict keys on every slice (exact ComfyUI recompile trigger)
            memory_cache[f"extra_slot_{slice_idx}"] = x[:, :, :1].detach()
            return self.block(x, memory_cache=memory_cache, prefix=f"s{slice_idx}")

    class _FakeDecoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = _ResnetBlock(4)
            self.norm_out = torch.nn.GroupNorm(2, 4)
            self.conv_out = torch.nn.Conv3d(4, 3, kernel_size=1)

        def forward(
            self, x: torch.Tensor, *, memory_cache: _CausalMemoryCache, slice_idx: int
        ) -> torch.Tensor:
            memory_cache[f"dec_slot_{slice_idx}"] = x[:, :, :1].detach()
            h = self.block(x, memory_cache=memory_cache, prefix=f"d{slice_idx}")
            return self.conv_out(self.norm_out(h))

    fake_vae_mod = SimpleNamespace(
        CausalMemoryCache=_CausalMemoryCache,
        InflatedCausalConv3d=_InflatedCausalConv3d,
    )
    fake_root = SimpleNamespace(encoder=_FakeEncoder().eval(), decoder=_FakeDecoder().eval())
    fake_vae_obj = SimpleNamespace(first_stage_model=fake_root)

    # 1. Verify pure-submodule discovery compiles Decoder GroupNorms (norm_out/conv_norm_out) while skipping conv_out
    dec_targets = find_pure_tensor_submodules(
        fake_root.decoder,
        conv_cls=_InflatedCausalConv3d,
        skip_names=("conv_out",),
        skip_groupnorm=False,
    )
    dec_target_names = [name for _parent, name, _mod in dec_targets]
    assert "conv" in dec_target_names
    assert "norm_out" in dec_target_names
    assert "conv_out" not in dec_target_names

    # 2. Compile with real TorchDynamo (backend="eager" traces full Dynamo guards without needing nvcc)
    dynamo.reset()
    dynamo_utils.counters.clear()

    def _real_dynamo_compile(fn: Callable[..., Any], **kwargs: Any) -> Callable[..., Any]:
        assert kwargs.get("mode") == "default"
        return torch.compile(fn, backend="eager", fullgraph=False, dynamic=False)

    saved_phases: list[bytes] = []

    class _FakeCompilerApi:
        def load_cache_artifacts(self, _data: bytes) -> dict[str, int]:
            return {"entries": 2}

        def save_cache_artifacts(self) -> tuple[bytes, dict[str, int]]:
            blob = f"MEGA_{len(saved_phases)}".encode()
            saved_phases.append(blob)
            return blob, {"entries": 2}

    accel = VaeSiliconAccelerator(
        mode="compiled",
        work_mount=tmp_path,
        compiler_api=_FakeCompilerApi(),
        compile_fn=_real_dynamo_compile,
    )

    x_sample = torch.randn((1, 4, 4, 8, 8), dtype=torch.float32)
    with accel.accelerate_comfy_vae(
        fake_vae_obj,
        phase="encode",
        tile_hw=(640, 960),
        conv_cls=_InflatedCausalConv3d,
        vae_module=fake_vae_mod,
    ):
        cache = _CausalMemoryCache()
        # First slice triggers initial trace; subsequent 10 slices mutate cache.plain keys/len heavily
        _ = fake_root.encoder(x_sample, memory_cache=cache, slice_idx=0)
        graphs_after_slice0 = int(dynamo_utils.counters["stats"].get("unique_graphs", 0))
        frames_after_slice0 = int(dynamo_utils.counters["frames"].get("total", 0))
        assert graphs_after_slice0 >= 1

        for idx in range(1, 11):
            out = fake_root.encoder(x_sample, memory_cache=cache, slice_idx=idx)
            assert out.shape == x_sample.shape

        assert len(cache.plain) >= 11
        # Zero recompilations across slices 1..10 despite growing mutable memory_cache.plain
        assert int(dynamo_utils.counters["stats"].get("unique_graphs", 0)) == graphs_after_slice0
        assert int(dynamo_utils.counters["frames"].get("total", 0)) == frames_after_slice0
        assert sum(dynamo_utils.counters["recompiles"].values()) == 0

    assert accel.save_mega_cache(phase="encode") is True
    assert (accel.cache_dir / "encode.cache").is_file()

    # 3. Also verify Decode pure submodules compile cleanly and persist decode.cache
    with accel.accelerate_comfy_vae(
        fake_vae_obj,
        phase="decode",
        tile_hw=(640, 960),
        conv_cls=_InflatedCausalConv3d,
        vae_module=fake_vae_mod,
    ):
        dec_cache = _CausalMemoryCache()
        _ = fake_root.decoder(x_sample, memory_cache=dec_cache, slice_idx=0)
        dec_graphs_after_0 = int(dynamo_utils.counters["stats"].get("unique_graphs", 0))
        for idx in range(1, 6):
            dec_out = fake_root.decoder(x_sample, memory_cache=dec_cache, slice_idx=idx)
            assert dec_out.shape == (1, 3, 4, 8, 8)
        assert int(dynamo_utils.counters["stats"].get("unique_graphs", 0)) == dec_graphs_after_0
        assert sum(dynamo_utils.counters["recompiles"].values()) == 0

    assert accel.save_mega_cache(phase="decode") is True
    assert (accel.cache_dir / "decode.cache").is_file()

    # 4. Also verify direct disable_dynamo_on_causal_cache prevents recompiles on a compiled wrapper
    dynamo.reset()
    dynamo_utils.counters.clear()
    wrapped_methods = disable_dynamo_on_causal_cache(_CausalMemoryCache)
    # Already wrapped idempotently above, so re-calling returns empty list without double-wrapping
    assert wrapped_methods == []

    @torch.compile(backend="eager", fullgraph=False, dynamic=False)
    def _direct_cached_step(t: torch.Tensor, mem: _CausalMemoryCache, key: str) -> torch.Tensor:
        prev = mem.get(key)
        res = t * 0.5 if prev is None else (t + prev) * 0.5
        mem._store(key, res.detach())
        return res

    direct_cache = _CausalMemoryCache()
    _ = _direct_cached_step(x_sample, direct_cache, "k0")
    base_graphs = int(dynamo_utils.counters["stats"].get("unique_graphs", 0))
    for i in range(1, 10):
        _ = _direct_cached_step(x_sample, direct_cache, f"k{i}")
    assert len(direct_cache.plain) == 10
    assert int(dynamo_utils.counters["stats"].get("unique_graphs", 0)) == base_graphs
    assert sum(dynamo_utils.counters["recompiles"].values()) == 0


def test_decoder_memory_budget_slice2_fp16_and_cuda_empty_cache_between_phases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Decoder slice=2 FP16 peak tensor is < 2.5 GiB (never 18.75 GiB) and empty_cache runs between phases & fallbacks."""
    # 1. Exact tensor memory budget verification
    assert DECODE_TEMPORAL_SLICE_LATENTS == 2
    assert resolve_safe_decode_slice_latents(8) == 2
    assert resolve_safe_decode_slice_latents(12) == 2

    fp16_slice2_gib = estimate_decode_peak_tensor_gib(
        slice_latents=2, tile_hw=(640, 960), channels=256, dtype=torch.float16
    )
    fp32_slice8_gib = estimate_decode_peak_tensor_gib(
        slice_latents=8, tile_hw=(640, 960), channels=256, dtype=torch.float32
    )
    assert fp32_slice8_gib == pytest.approx(18.75, abs=1e-3)
    assert fp16_slice2_gib == pytest.approx(2.34375, abs=1e-3)
    assert fp16_slice2_gib < MAX_DECODE_PEAK_TENSOR_GIB  # strictly < 2.5 GiB

    # 2. Consistent fp16_conv3d=True for both VAEEncode and VAEDecode on sm_120 (sm_100 encode stays False)
    assert modal_app.should_enable_vae_fp16_conv3d("encode", "sm_120") is True
    assert modal_app.should_enable_vae_fp16_conv3d("decode", "sm_120") is True
    assert modal_app.should_enable_vae_fp16_conv3d("encode", "sm_100") is False
    assert modal_app.should_enable_vae_fp16_conv3d("decode", "sm_100") is True

    # 3. Verify torch.cuda.empty_cache() is invoked on release_cuda_vram and before fallback
    empty_cache_calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_calls.append("empty_cache"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *_a, **_kw: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *_a, **_kw: 0)

    release_cuda_vram()
    assert len(empty_cache_calls) == 1

    # Fallback inside VaeSiliconAccelerator must call empty_cache() before retrying eager
    def _boom_compile(_fn: Any, **_kw: Any) -> Any:
        raise RuntimeError("simulated compile OOM")

    accel = VaeSiliconAccelerator(
        mode="compiled_graph", work_mount=tmp_path, compile_fn=_boom_compile
    )
    before_fb = len(empty_cache_calls)
    sample = torch.rand((1, 16, 4, 8, 8), dtype=torch.float16)
    out = accel.run_causal_tile_slices(
        sample,
        lambda x, c: (x, c),
        phase="decode",
        tile_hw=(640, 960),
    )
    assert out.shape == sample.shape
    assert len(empty_cache_calls) > before_fb

    # 4. Verify run_seedvr2_video_inference calls empty_cache() after VAEEncode, after DiT, and passes max_slice=2 to Decode
    timeline: list[str] = []
    decode_slices_seen: list[int] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: timeline.append("empty_cache"))

    class _FakeBackend:
        sm_arch = "sm_120"

        def preprocess(self, x: torch.Tensor) -> torch.Tensor:
            timeline.append("preprocess")
            return x

        def vae_encode_tiled(
            self, preprocessed: torch.Tensor, _tiles: Any, *, fp16_conv: bool, max_slice: int
        ) -> torch.Tensor:
            assert fp16_conv is True
            assert max_slice == 8
            timeline.append("encode")
            n_frames = int(preprocessed.shape[0])
            n_lat = (n_frames - 1) // 4 + 1
            return torch.zeros((1, 16, n_lat, 16, 16), dtype=torch.float16)

        def dit_sample_window(self, latent_window: torch.Tensor, *, seed: int) -> torch.Tensor:
            timeline.append(f"dit:{seed}")
            return latent_window

        def vae_decode_tiled(
            self, latents: torch.Tensor, _tiles: Any, *, fp16_conv: bool, max_slice: int
        ) -> torch.Tensor:
            assert fp16_conv is True
            decode_slices_seen.append(max_slice)
            timeline.append("decode")
            n_frames = (int(latents.shape[2]) - 1) * 4 + 1
            return torch.rand((n_frames, 128, 128, 3), dtype=torch.float16)

    # Stub FFmpeg decode/encode/probe so this phase-boundary test stays 100% deterministic & fast
    monkeypatch.setattr(
        modal_app,
        "decode_and_prescale_video",
        lambda *_a, **_kw: (
            torch.full((9, 128, 128, 3), 0.35, dtype=torch.float16),
            torch.full((9, 128, 128, 3), 0.35, dtype=torch.float16),
            {},
        ),
    )
    monkeypatch.setattr(modal_app, "_stream_stage2_nvenc", lambda *_a, **_kw: None)
    monkeypatch.setattr(modal_app, "count_video_packets", lambda *_a, **_kw: 9)

    res = modal_app.run_seedvr2_video_inference(
        _FakeBackend(),  # type: ignore[arg-type]
        video_path=tmp_path / "dummy.mkv",
        output_stage2_path=tmp_path / "out.mkv",
        target_h=128,
        target_w=128,
        fps=NTSC_2997,
        device="cpu",
    )
    assert res["vae_encode_fp16_conv3d"] is True
    assert res["vae_decode_fp16_conv3d"] is True
    # Native ComfyUI compiled/eager flow uses max_slice=8 (NEVER forced to decode_temporal_slice=2)
    assert decode_slices_seen == [8]
    # Verify empty_cache() occurred strictly between encode -> dit AND between dit -> decode AND after decode
    idx_enc = timeline.index("encode")
    idx_dit = timeline.index("dit:42")
    idx_dec = timeline.index("decode")
    assert "empty_cache" in timeline[idx_enc + 1 : idx_dit]
    assert "empty_cache" in timeline[idx_dit + 1 : idx_dec]
    assert "empty_cache" in timeline[idx_dec + 1 :]

    # When experimental TensorRT is active, decode still caps to decode_temporal_slice=2
    trt_backend = _FakeBackend()
    trt_backend.trt_vae_decoder = SimpleNamespace(effective_backend="tensorrt_fp16")  # type: ignore[attr-defined]
    decode_slices_seen.clear()
    modal_app.run_seedvr2_video_inference(
        trt_backend,  # type: ignore[arg-type]
        video_path=tmp_path / "dummy.mkv",
        output_stage2_path=tmp_path / "out_trt.mkv",
        target_h=128,
        target_w=128,
        fps=NTSC_2997,
        device="cpu",
    )
    assert decode_slices_seen == [2]


def test_compiled_vae_decode_compiles_decoder_norms_on_native_comfy_flow_without_slice2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """In compiled/compiled_graph mode, VAEDecode compiles >=20 GroupNorms (norm1/norm2/conv_norm_out)
    in-place on ComfyUI's native slicing_decode flow with max_slice=8 (zero decode_temporal_slice=2 loop),
    persists Mega-Cache, and BLACKWELL_ENV must not set NVIDIA_TF32_OVERRIDE='1'.
    """
    # 1. NVIDIA_TF32_OVERRIDE must not be "1" in BLACKWELL_ENV
    assert modal_app.BLACKWELL_ENV.get("NVIDIA_TF32_OVERRIDE") != "1"

    class _CausalMemoryCache:
        def __init__(self) -> None:
            self.plain: dict[str, torch.Tensor] = {}

        def _store(self, key: str, value: torch.Tensor) -> None:
            self.plain[key] = value

    class _InflatedCausalConv3d(torch.nn.Conv3d):
        def __init__(self, in_c: int, out_c: int) -> None:
            super().__init__(in_c, out_c, kernel_size=1)
            self.memory_limit = 1.0

        def forward(
            self, x: torch.Tensor, memory_state: Any = None, memory_cache: Any = None
        ) -> torch.Tensor:
            return super().forward(x)

    class _ResnetBlock3D(torch.nn.Module):
        def __init__(self, channels: int) -> None:
            super().__init__()
            self.norm1 = torch.nn.GroupNorm(2, channels)
            self.conv1 = _InflatedCausalConv3d(channels, channels)
            self.norm2 = torch.nn.GroupNorm(2, channels)
            self.conv2 = _InflatedCausalConv3d(channels, channels)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.conv1(torch.nn.functional.silu(self.norm1(x)))
            h = self.conv2(torch.nn.functional.silu(self.norm2(h)))
            return x + 0.1 * h

    class _SeedVR2LikeDecoder(torch.nn.Module):
        """Mimics real SeedVR2 Decoder: mid_block (2 resnets) + 4 up_blocks (3 resnets each) + conv_norm_out = 29 GroupNorms."""

        def __init__(self, channels: int = 4) -> None:
            super().__init__()
            self.conv_in = _InflatedCausalConv3d(channels, channels)
            self.mid_block = torch.nn.Module()
            self.mid_block.resnets = torch.nn.ModuleList([_ResnetBlock3D(channels) for _ in range(2)])
            self.up_blocks = torch.nn.ModuleList()
            for _ in range(4):
                blk = torch.nn.Module()
                blk.resnets = torch.nn.ModuleList([_ResnetBlock3D(channels) for _ in range(3)])
                blk.upscale_conv = torch.nn.Conv3d(channels, channels, kernel_size=1)
                self.up_blocks.append(blk)
            self.conv_norm_out = torch.nn.GroupNorm(2, channels)
            self.conv_out = _InflatedCausalConv3d(channels, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.conv_in(x)
            for res in self.mid_block.resnets:
                h = res(h)
            for blk in self.up_blocks:
                for res in blk.resnets:
                    h = res(h)
                h = blk.upscale_conv(h)
            return self.conv_out(self.conv_norm_out(h))

    class _FakeFirstStage(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.decoder = _SeedVR2LikeDecoder(4).eval()
            self.native_slicing_calls: list[int] = []
            self.device = torch.device("cpu")

        def slicing_decode(self, z: torch.Tensor) -> torch.Tensor:
            self.native_slicing_calls.append(int(fake_vae_mod.SEEDVR2_MAX_SLICE_LATENTS))
            return self.decoder(z)

    fake_vae_mod = SimpleNamespace(
        CausalMemoryCache=_CausalMemoryCache,
        InflatedCausalConv3d=_InflatedCausalConv3d,
        _fp16_accumulate_wanted=lambda _x: False,
        _offload_caches_for=lambda _px: True,
        _ck_eligible=lambda _x: True,
        SEEDVR2_MAX_SLICE_LATENTS=8,
        SEEDVR2_VAE_CACHE_QUANT_BYTES=0,
    )
    first_stage = _FakeFirstStage()
    fake_vae_obj = SimpleNamespace(first_stage_model=first_stage, output_device=torch.device("cpu"))

    compiled_names: list[str] = []

    def _spy_compile(fn: Any, **kwargs: Any) -> Any:
        assert kwargs.get("mode") == "default"
        compiled_names.append(type(fn).__name__)

        class _CompiledWrap(torch.nn.Module):
            def __init__(self, inner: torch.nn.Module) -> None:
                super().__init__()
                self._inner = inner

            def forward(self, *args: Any, **kw: Any) -> Any:
                return self._inner(*args, **kw)

        return _CompiledWrap(fn) if isinstance(fn, torch.nn.Module) else fn

    class _FakeCompilerApi:
        def load_cache_artifacts(self, _data: bytes) -> dict[str, int]:
            return {"entries": 1}

        def save_cache_artifacts(self) -> tuple[bytes, dict[str, int]]:
            return b"DECODE_MEGACACHE", {"entries": 29}

    # Test both compiled and compiled_graph (native ComfyUI decode flow, no external slice=2 loop)
    for mode in ("compiled", "compiled_graph"):
        compiled_names.clear()
        first_stage.native_slicing_calls.clear()
        session = modal_app.ComfySeedVR2Session(
            vae_accel_mode=mode, vae_decoder_backend="compiled_graph"
        )
        session.vae_mod = fake_vae_mod
        session.vae = fake_vae_obj
        session.mm = SimpleNamespace(intermediate_device=lambda: torch.device("cpu"))
        session.vae_accelerator = VaeSiliconAccelerator(
            mode=mode,
            work_mount=tmp_path / mode,
            compiler_api=_FakeCompilerApi(),
            compile_fn=_spy_compile,
        )
        session.trt_vae_decoder = modal_app.StatefulTrtVaeDecoder(
            backend="compiled_graph",
            work_mount=tmp_path / mode,
            fallback_accelerator=session.vae_accelerator,
        )

        # Even with CUDA available, _override_causal_slicing MUST yield False on decode when TRT is inactive
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        with session._override_causal_slicing("decode", 8) as adapted:
            assert adapted is False
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        z_in = torch.randn((1, 4, 8, 4, 4), dtype=torch.float32)
        out = session._run_vae_with_oom_fallback(
            lambda _z=z_in: first_stage.slicing_decode(_z),
            fp16_conv=True,
            max_slice=8,
            phase="decode",
            tile_hw=(640, 960),
            total_tiles=1,
        )
        assert out.shape == (1, 3, 8, 4, 4)
        # Native ComfyUI slicing_decode executed with max_slice=8 (NOT forced to 2!)
        assert first_stage.native_slicing_calls == [8]
        # >= 20 GroupNorms (norm1/norm2/conv_norm_out) were compiled (29 in SeedVR2-like decoder)
        assert compiled_names.count("GroupNorm") == 29
        # Mega-Cache saves decode.cache cleanly
        assert session.vae_accelerator.save_mega_cache(phase="decode") is True
        assert (session.vae_accelerator.cache_dir / "decode.cache").is_file()

    logs = capsys.readouterr().out
    assert "[VAE-ACCEL] pure_submodules_compiled phase=decode count=33/33 norms=29" in logs


def test_adaptive_router_streams_frames_in_o1_memory_without_buffering_song(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """adaptive_router.analyze_proxy_stream & classify_video_routing retain O(1) frames in RAM."""
    import gc
    import weakref

    rng = np.random.default_rng(7)
    h, w = 240, 320
    dark_smoke = np.full((h, w, 3), 14, dtype=np.uint8)
    bright_detail = rng.integers(70, 235, size=(h, w, 3), dtype=np.uint8)

    # Track live frame buffers via weakrefs across a 600-frame stream (3 shots of 200 frames)
    class _TrackedFrame(np.ndarray):
        pass

    live_refs: list[weakref.ReferenceType[_TrackedFrame]] = []
    max_live_frames = 0

    def _frame_generator() -> Any:
        nonlocal max_live_frames
        for idx in range(600):
            base = bright_detail if 200 <= idx < 400 else dark_smoke
            arr = base.copy().view(_TrackedFrame)
            live_refs.append(weakref.ref(arr))
            if idx % 25 == 0:
                gc.collect()
                alive = sum(1 for r in live_refs if r() is not None)
                max_live_frames = max(max_live_frames, alive)
            yield arr

    plan = analyze_proxy_stream(
        _frame_generator(),
        routing_mode="adaptive_2x_2_5x",
        chunk_useful_ranges=[(0, 0, 200), (1, 200, 400), (2, 400, 600)],
    )
    gc.collect()
    alive_after = sum(1 for r in live_refs if r() is not None)

    # Strict O(1) frame retention: never buffers the 600-frame stream (<= 3 frames alive at any time)
    assert max_live_frames <= 3
    assert alive_after == 0
    assert plan.total_frames == 600
    assert plan.cut_frames == [200, 400]
    assert [s.scale_tier for s in plan.shots] == ["2.0x", "2.5x", "2.0x"]
    assert plan.per_chunk_scale == {0: "2.0x", 1: "2.5x", 2: "2.0x"}

    # Confirm classify_video_routing uses streaming iter_proxy_rgb24_frames (never decode_proxy_rgb24)
    from core.vsr_cloud import adaptive_router as ar_mod

    monkeypatch.setattr(
        ar_mod,
        "decode_proxy_rgb24",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("decode_proxy_rgb24 must not be called")),
    )
    monkeypatch.setattr(
        ar_mod,
        "iter_proxy_rgb24_frames",
        lambda *_a, **_kw: iter([dark_smoke.copy() for _ in range(20)] + [bright_detail.copy() for _ in range(20)]),
    )
    streamed_plan = classify_video_routing(
        Path("dummy.mkv"),
        routing_mode="adaptive_2x_2_5x",
        chunk_useful_ranges=[(0, 0, 20), (1, 20, 40)],
    )
    assert streamed_plan.cut_frames == [20]
    assert streamed_plan.per_chunk_scale == {0: "2.0x", 1: "2.5x"}


def test_mega_cache_loads_on_eager_boot_lazy_hydrates_and_uses_pid_unique_atomic_tmp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mega-Cache loads even when default mode is eager, lazily hydrates before compile, and uses PID-unique .tmp."""
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    key = "rtx-pro-6000_sm120_2.15_3.3_none"

    loaded_blobs: list[bytes] = []
    replace_srcs: list[str] = []
    real_replace = os.replace

    def _spy_replace(src: Any, dst: Any) -> None:
        replace_srcs.append(Path(src).name)
        real_replace(src, dst)

    class _Api:
        def load_cache_artifacts(self, data: bytes) -> dict[str, int]:
            loaded_blobs.append(data)
            return {"entries": 3}

        def save_cache_artifacts(self) -> tuple[bytes, dict[str, int]]:
            return b"PORTABLE_MEGACACHE_BYTES", {"entries": 3}

    # 1. Cold worker saves Mega-Cache using PID+UUID-unique .tmp filename before os.replace
    monkeypatch.setattr(os, "replace", _spy_replace)
    saver = VaeSiliconAccelerator(
        mode="compiled",
        work_mount=work_dir,
        cache_key=key,
        compiler_api=_Api(),
        compile_fn=lambda fn, **_kw: fn,
    )
    saver.get_compiled_callable("encode_640x960", lambda x: x)
    assert saver.save_mega_cache(phase="encode") is True
    assert len(replace_srcs) == 1
    assert f"pid{os.getpid()}." in replace_srcs[0]
    assert replace_srcs[0].endswith(".tmp")

    # 2. Worker booting with default mode="eager" STILL loads existing Mega-Cache on boot
    eager_boot = VaeSiliconAccelerator(
        mode="eager",
        work_mount=work_dir,
        cache_key=key,
        compiler_api=_Api(),
        compile_fn=lambda fn, **_kw: fn,
    )
    assert eager_boot.effective_mode == "eager"
    assert eager_boot.load_mega_cache() is True
    assert eager_boot.snapshot_telemetry().mega_cache_hit is True
    assert loaded_blobs == [b"PORTABLE_MEGACACHE_BYTES"]

    # 3. Lazy Mega-Cache load before compile when boot did not yet hit
    loaded_blobs.clear()
    lazy_accel = VaeSiliconAccelerator(
        mode="compiled",
        work_mount=work_dir,
        cache_key=key,
        compiler_api=_Api(),
        compile_fn=lambda fn, **_kw: fn,
    )
    assert lazy_accel.mega_cache.hit is False
    lazy_accel.get_compiled_callable("decode_640x960", lambda x: x)
    assert lazy_accel.mega_cache.hit is True
    assert loaded_blobs == [b"PORTABLE_MEGACACHE_BYTES"]
