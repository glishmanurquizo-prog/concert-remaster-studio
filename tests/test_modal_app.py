"""Unit and static-contract tests for core/vsr_cloud/modal_app.py (ADR-01/02/03/05)."""

from __future__ import annotations

import inspect
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from core.vsr_cloud import modal_app
from core.vsr_cloud.budget_guard import validate_modal_finops_spec
from core.vsr_cloud.modal_app import (
    BLACKWELL_ENV,
    COMFYUI_CLI_ARGS,
    NTSC_2997,
    NTSC_5994,
    STAGE3_FALLBACK_GPUS,
    atomic_write_bytes,
    build_dual_delivery_cmds,
    build_stage1_10bit_decode_cmd,
    build_stage1_audio_extract_cmd,
    build_stage2_nvenc_cmd,
    build_stage3_master_nvenc_cmd,
    compute_static_2x2_tile_grid,
    load_versions_lock,
    plan_dit_passes,
    plan_stage1_chunks,
    should_enable_vae_fp16_conv3d,
    vae_phase_guard,
    verify_vae_ast,
)


def test_versions_lock_matches_empirically_verified_sha_and_silicon() -> None:
    """versions.lock.json must lock the verified ComfyUI SHA and sm_120/sm_100 profiles."""
    lock = load_versions_lock()
    assert lock.comfyui.commit_sha == "4c2b826d74a1827f5cc4a706608fc4653ed12972"
    assert lock.runtime.cuda_version == "13.0"
    assert lock.runtime.pytorch_index_url == "https://download.pytorch.org/whl/cu130"
    assert lock.runtime.nvidia_driver_capabilities == "compute,video,utility"

    # Empirically verified today: sm_120 enables fp16_conv3d in VAEEncode & VAEDecode;
    # sm_100 (B200) disables it in VAEEncode.
    assert should_enable_vae_fp16_conv3d("encode", "sm_120", lock) is True
    assert should_enable_vae_fp16_conv3d("decode", "sm_120", lock) is True
    assert should_enable_vae_fp16_conv3d("encode", "sm_100", lock) is False
    assert should_enable_vae_fp16_conv3d("decode", "sm_100", lock) is True


def test_vae_ast_smoke_test_detects_present_and_missing_symbols() -> None:
    """Build-time AST smoke test must pass on valid vae.py and fail on broken upstream refactor."""
    valid_source = """
_fp16_accumulate_wanted = False
_offload_caches_for = True

class CausalMemoryCache:
    pass

class InflatedCausalConv3d:
    def forward(self, x, cache: CausalMemoryCache):
        return x
"""
    res_ok = verify_vae_ast(valid_source)
    assert res_ok.passed is True
    assert res_ok.missing_symbols == []

    broken_source = """
class InflatedCausalConv3d:
    pass
"""
    res_fail = verify_vae_ast(broken_source)
    assert res_fail.passed is False
    assert "_fp16_accumulate_wanted" in res_fail.missing_symbols
    assert "_offload_caches_for" in res_fail.missing_symbols
    assert "CausalMemoryCache" in res_fail.missing_symbols


def test_vae_phase_guard_toggles_and_restores_cleanly() -> None:
    """vae_phase_guard must restore attributes and env even when an exception occurs."""
    fake_vae = SimpleNamespace(_fp16_accumulate_wanted=False, _offload_caches_for=True)

    with vae_phase_guard(fake_vae, phase="encode", sm_arch="sm_120") as enabled:
        assert enabled is True
        assert fake_vae._fp16_accumulate_wanted is True
        assert fake_vae._offload_caches_for is False

    assert fake_vae._fp16_accumulate_wanted is False
    assert fake_vae._offload_caches_for is True

    with pytest.raises(RuntimeError):
        with vae_phase_guard(fake_vae, phase="encode", sm_arch="sm_100") as enabled:
            assert enabled is False
            assert fake_vae._fp16_accumulate_wanted is False
            assert fake_vae._offload_caches_for is False
            raise RuntimeError("simulated OOM")

    assert fake_vae._fp16_accumulate_wanted is False
    assert fake_vae._offload_caches_for is True


def test_static_2x2_tile_grid_has_single_uniform_shape() -> None:
    """All 4 tiles in the 2x2 grid must share identical 640x960 dimensions covering 1200x1808."""
    tiles = compute_static_2x2_tile_grid(
        canvas_h=1200,
        canvas_w=1808,
        tile_h=640,
        tile_w=960,
        overlap_h=80,
        overlap_w=112,
    )
    assert len(tiles) == 4
    shapes = {(t.height, t.width) for t in tiles}
    assert shapes == {(640, 960)}
    assert min(t.y0 for t in tiles) == 0
    assert max(t.y1 for t in tiles) == 1200
    assert min(t.x0 for t in tiles) == 0
    assert max(t.x1 for t in tiles) == 1808


def test_stage1_chunk_planner_and_dit_passes_obey_invariants() -> None:
    """Stage 1 chunks: 600 useful, 8f exterior overlap, prepend=4 on seg_00, exact 4n+1 law."""
    chunks = plan_stage1_chunks(total_frames=1850)
    assert len(chunks) == 4
    assert sum(c.useful_count for c in chunks) == 1850

    # seg_00 has prepend=4 and right overlap=8
    assert chunks[0].prepend_repeat == 4
    assert chunks[0].useful_start == 0
    assert chunks[0].useful_end == 600
    assert chunks[0].read_end == 608

    # Interior chunk has 8f left and 8f right real overlap
    assert chunks[1].prepend_repeat == 0
    assert chunks[1].read_start == 592
    assert chunks[1].read_end == 1208

    # Every chunk obeys 4n + 1 and exact trim restores useful_count
    for c in chunks:
        assert (c.total_model_frames - 1) % 4 == 0
        assert c.total_model_frames - c.trim_left - c.trim_right == c.useful_count
        # Exact 2 DiT passes per 600f segment
        if c.useful_count == 600:
            passes = plan_dit_passes(c.total_model_frames)
            assert len(passes) == 2


def test_ffmpeg_cli_builders_obey_adr02_adr03_adr05_rules() -> None:
    """Verify exact NVENC flags, -drc_scale 0 before -i, BT.709 1-1-1 tv, and zero banned flags."""
    # Stage 1 audio extraction: -drc_scale 0 strictly BEFORE -i
    aud_cmd = build_stage1_audio_extract_cmd("in.vob", "out.wav")
    assert aud_cmd.index("-drc_scale") < aud_cmd.index("-i")
    assert aud_cmd[aud_cmd.index("-drc_scale") + 1] == "0"
    assert "pcm_f32le" in aud_cmd

    # Stage 1 10-bit decode: uses zscale -> rgb48le
    dec_cmd = build_stage1_10bit_decode_cmd("premaster.mkv", 720, 480)
    assert "rgb48le" in dec_cmd
    assert any("zscale=" in tok for tok in dec_cmd)

    # Stage 2 verified NVENC Main10 constqp QP=7 -bf 0 -g 30
    s2_cmd = build_stage2_nvenc_cmd("seg_0000.mp4", width=1808, height=1200, fps=NTSC_2997)
    s2_str = " ".join(s2_cmd)
    for required in (
        "-c:v hevc_nvenc",
        "-profile:v main10",
        "-pix_fmt p010le",
        "-preset p4",
        "-tune hq",
        "-rc constqp",
        "-qp 7",
        "-bf 0",
        "-g 30",
        "-r 30000/1001",
    ):
        assert required in s2_str

    # Stage 3 Hot RTX Seal (30p -> 45M, 60p -> 60M)
    s3_30 = " ".join(build_stage3_master_nvenc_cmd("list.txt", "m30.mp4", fps=NTSC_2997, sar="1:1"))
    for required in (
        "-c:v hevc_nvenc",
        "-profile:v main10",
        "-pix_fmt p010le",
        "-preset p7",
        "-tune hq",
        "-multipass fullres",
        "-rc vbr",
        "-b:v 45M",
        "-maxrate 56M",
        "-bufsize 95M",
        "-bf 3",
        "-b_ref_mode middle",
        "-rc-lookahead 32",
        "-spatial-aq 1",
        "-aq-strength 8",
        "-temporal-aq 0",
        "-tag:v hvc1",
        "hevc_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
        "setsar=1:1",
    ):
        assert required in s3_30
    assert "-tune uhq" not in s3_30
    assert "-shortest" not in s3_30

    s3_60 = " ".join(build_stage3_master_nvenc_cmd("list.txt", "m60.mp4", fps=NTSC_5994))
    assert "-b:v 60M" in s3_60
    assert "-r 60000/1001" in s3_60

    # Dual delivery: MKV FLAC 24-bit + MP4 AAC-LC 320k +faststart, zero -shortest
    mkv_cmd, mp4_cmd = build_dual_delivery_cmds("v.mp4", "a.wav", "out.mkv", "out.mp4")
    mkv_str = " ".join(mkv_cmd)
    mp4_str = " ".join(mp4_cmd)
    assert "-c:a flac" in mkv_str
    assert "-bits_per_raw_sample 24" in mkv_str
    assert "-cues_to_front 1" in mkv_str
    assert "-shortest" not in mkv_str
    assert "-b:a 320k" in mp4_str
    assert "+write_colr+faststart" in mp4_str
    assert "-shortest" not in mp4_str


def test_hard_silicon_and_modal_bans_never_appear_in_modal_app() -> None:
    """Audit modal_app.py constants and source against AGENTS.md hard bans."""
    assert BLACKWELL_ENV["NVIDIA_DRIVER_CAPABILITIES"] == "compute,video,utility"
    assert "PYTORCH_CUDA_ALLOC_CONF" not in BLACKWELL_ENV
    assert "fp16_accumulation" not in " ".join(COMFYUI_CLI_ARGS)
    assert "--disable-cuda-malloc" not in COMFYUI_CLI_ARGS
    assert "A10G" not in STAGE3_FALLBACK_GPUS
    assert STAGE3_FALLBACK_GPUS == ["L4", "A10", "T4", "L40S"]

    # Validate Stage2Worker spec through FinOps validator
    violations = validate_modal_finops_spec(
        {
            "gpu": "RTX-PRO-6000",
            "cpu": (2.0, 4.0),
            "memory": (16384, 24576),
            "scaledown_window": 5,
            "enable_memory_snapshot": True,
        }
    )
    assert violations == []

    # AST-level ban verification on executable code (immune to docstring mentions)
    import ast

    tree = ast.parse(inspect.getsource(modal_app))
    called_attrs = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "inference_mode" not in called_attrs
    assert "reload" not in called_attrs

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and target.attr == "benchmark"
                    and isinstance(node.value, ast.Constant)
                ):
                    assert node.value.value is False


def test_atomic_write_bytes_creates_clean_file_without_leftover_tmp(tmp_path: Path) -> None:
    """Atomic writes must replace target cleanly with no lingering .tmp file."""
    target = tmp_path / "nested" / "seg_0000.done.json"
    atomic_write_bytes(target, b'{"ok": true}')
    assert target.read_bytes() == b'{"ok": true}'
    assert not list(target.parent.glob("*.tmp"))


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed in PATH",
)
def test_stage2_stream_preserves_exact_packet_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_command = modal_app.build_stage2_nvenc_cmd

    def cpu_command(output: str, *, width: int, height: int, fps) -> list[str]:
        cmd = real_command(output, width=width, height=height, fps=fps)
        return [*cmd[:cmd.index("-c:v")], "-c:v", "ffv1", "-pix_fmt", "yuv420p10le", output]

    monkeypatch.setattr(modal_app, "build_stage2_nvenc_cmd", cpu_command)
    restored = torch.full((617, 16, 16, 3), 0.25, dtype=torch.float16)
    reference = torch.full_like(restored, 0.4)
    output = tmp_path / "test_segment.mkv"
    with pytest.raises(ValueError, match="requires FP16"):
        modal_app._stream_stage2_nvenc(output, restored.float(), reference, fps=NTSC_2997)
    modal_app._stream_stage2_nvenc(
        output, restored, reference, fps=NTSC_2997, trim_left=8, trim_right=9
    )
    packets = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
        "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(output),
    ], text=True)
    assert int(packets.strip()) == 600
