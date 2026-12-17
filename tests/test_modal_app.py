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
    TileBox,
    VisualSanityGateError,
    apply_blackwell_silicon_guards,
    atomic_write_bytes,
    blend_latent_windows_fp32,
    build_comfy_import_smoke_script,
    build_dual_delivery_cmds,
    build_stage1_10bit_decode_cmd,
    build_stage1_audio_extract_cmd,
    build_stage2_nvenc_cmd,
    build_stage3_master_nvenc_cmd,
    compute_static_2x2_tile_grid,
    configure_vae_phase,
    filter_comfy_requirements,
    link_cache_models,
    load_versions_lock,
    normalize_decoded_frames_4d,
    override_static_2x2_tiled_vae,
    plan_dit_passes,
    plan_stage1_chunks,
    resolve_static_2x2_tile_params,
    resolve_static_2x2_tiles_for_canvas,
    resolve_vae_slice_latents,
    resolve_versions_lock_path,
    run_seedvr2_video_inference,
    safe_reflection_pad_mod16,
    should_enable_vae_fp16_conv3d,
    vae_phase_guard,
    verify_vae_ast,
    verify_visual_sanity_gate,
)


def test_versions_lock_matches_empirically_verified_sha_and_silicon() -> None:
    """versions.lock.json must lock the verified ComfyUI SHA and sm_120/sm_100 profiles."""
    lock = load_versions_lock()
    assert lock.comfyui.commit_sha == "4c2b826d74a1827f5cc4a706608fc4653ed12972"
    assert lock.runtime.cuda_version == "13.0"
    assert lock.runtime.pytorch_index_url == "https://download.pytorch.org/whl/cu130"
    assert lock.runtime.nvidia_driver_capabilities == "compute,video,utility"

    # sm_120 enables fp16_conv3d consistently in both encode and decode; sm_100 decode only.
    assert should_enable_vae_fp16_conv3d("encode", "sm_120", lock) is True
    assert should_enable_vae_fp16_conv3d("decode", "sm_120", lock) is True
    assert should_enable_vae_fp16_conv3d("encode", "sm_100", lock) is False
    assert should_enable_vae_fp16_conv3d("decode", "sm_100", lock) is True
    assert modal_app.BLACKWELL_ENV.get("NVIDIA_TF32_OVERRIDE") != "1"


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
    """vae_phase_guard must patch callables/ints and restore exact originals even on exception."""

    def orig_ck_eligible(x: torch.Tensor) -> bool:
        return x.ndim == 5 and x.dtype == torch.float16

    def orig_fp16(_x: torch.Tensor) -> bool:
        return False

    def orig_offload(_area: int) -> bool:
        return True

    fake_vae = SimpleNamespace(
        _ck_eligible=orig_ck_eligible,
        _fp16_accumulate_wanted=orig_fp16,
        _offload_caches_for=orig_offload,
        SEEDVR2_MAX_SLICE_LATENTS=4,
        SEEDVR2_VAE_CACHE_QUANT_BYTES=64 * 1024 * 1024,
    )
    sample_fp16 = torch.zeros((1, 3, 1, 16, 16), dtype=torch.float16)
    sample_fp32 = torch.zeros((1, 3, 1, 16, 16), dtype=torch.float32)

    with vae_phase_guard(fake_vae, phase="decode", sm_arch="sm_120") as enabled:
        assert enabled is True
        assert callable(fake_vae._fp16_accumulate_wanted)
        assert callable(fake_vae._offload_caches_for)
        assert fake_vae._fp16_accumulate_wanted(sample_fp16) is True
        assert fake_vae._fp16_accumulate_wanted(sample_fp32) is False
        assert fake_vae._offload_caches_for(1200 * 1808) is False
        assert fake_vae.SEEDVR2_MAX_SLICE_LATENTS == 8
        assert fake_vae.SEEDVR2_VAE_CACHE_QUANT_BYTES == (1 << 60)

    assert fake_vae._fp16_accumulate_wanted is orig_fp16
    assert fake_vae._offload_caches_for is orig_offload
    assert fake_vae.SEEDVR2_MAX_SLICE_LATENTS == 4
    assert fake_vae.SEEDVR2_VAE_CACHE_QUANT_BYTES == 64 * 1024 * 1024

    with pytest.raises(RuntimeError):
        with vae_phase_guard(fake_vae, phase="encode", sm_arch="sm_100") as enabled:
            assert enabled is False
            assert callable(fake_vae._fp16_accumulate_wanted)
            assert callable(fake_vae._offload_caches_for)
            assert fake_vae._fp16_accumulate_wanted(sample_fp16) is False
            assert fake_vae._offload_caches_for(1200 * 1808) is False
            assert fake_vae.SEEDVR2_MAX_SLICE_LATENTS == 12
            raise RuntimeError("simulated OOM")

    assert fake_vae._fp16_accumulate_wanted is orig_fp16
    assert fake_vae._offload_caches_for is orig_offload
    assert fake_vae.SEEDVR2_MAX_SLICE_LATENTS == 4
    assert fake_vae.SEEDVR2_VAE_CACHE_QUANT_BYTES == 64 * 1024 * 1024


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
        "setsar=1/1",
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
    # Ensure .pt tensor loading was eliminated completely in Milestone 1.3
    assert "torch.load(" not in inspect.getsource(modal_app)
    assert "git fetch --depth 1 origin" in inspect.getsource(modal_app)
    assert "memory=40960" in inspect.getsource(modal_app)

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

    def cpu_command(output: str, *, width: int, height: int, fps, **aspect) -> list[str]:
        cmd = real_command(output, width=width, height=height, fps=fps, **aspect)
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


def test_configure_vae_phase_silicon_guards_and_cache_symlinks(tmp_path: Path) -> None:
    """Verify silicon guards, sm_120 vs sm_100 slice/fp16 rules, try/finally restore, and symlinks."""
    sm_code = apply_blackwell_silicon_guards()
    assert sm_code.startswith("sm_")
    assert torch.is_grad_enabled() is False
    assert torch.backends.cudnn.benchmark is False

    assert resolve_vae_slice_latents("sm_120") == 8
    assert resolve_vae_slice_latents("sm_100") == 12

    def orig_ck_eligible(x: torch.Tensor) -> bool:
        return x.ndim == 5 and x.dtype == torch.float16

    def orig_fp16(_x: torch.Tensor) -> bool:
        return False

    def orig_offload(_area: int) -> bool:
        return True

    def orig_inter_dev() -> torch.device:
        return torch.device("cpu")

    orig_out_dev = torch.device("cpu")
    orig_quant = 64 * 1024 * 1024
    fake_vae_mod = SimpleNamespace(
        _ck_eligible=orig_ck_eligible,
        _fp16_accumulate_wanted=orig_fp16,
        _offload_caches_for=orig_offload,
        SEEDVR2_MAX_SLICE_LATENTS=4,
        SEEDVR2_VAE_CACHE_QUANT_BYTES=orig_quant,
    )
    fake_mm = SimpleNamespace(intermediate_device=orig_inter_dev)
    fake_vae_obj = SimpleNamespace(output_device=orig_out_dev)
    dummy_t_fp16 = torch.zeros((1, 3, 1, 16, 16), dtype=torch.float16)
    dummy_t_fp32 = torch.zeros((1, 3, 1, 16, 16), dtype=torch.float32)

    with configure_vae_phase(
        fake_vae_mod,
        fp16_conv=True,
        no_offload=True,
        max_slice=8,
        gpu_storage=True,
        mm_module=fake_mm,
        vae_object=fake_vae_obj,
    ) as state:
        assert state["fp16_conv"] is True
        assert callable(fake_vae_mod._fp16_accumulate_wanted)
        assert callable(fake_vae_mod._offload_caches_for)
        assert callable(fake_mm.intermediate_device)
        assert not isinstance(fake_vae_mod._fp16_accumulate_wanted, bool)
        assert not isinstance(fake_vae_mod._offload_caches_for, bool)
        assert not isinstance(fake_mm.intermediate_device, torch.device)
        assert fake_vae_mod._fp16_accumulate_wanted(dummy_t_fp16) is True
        assert fake_vae_mod._fp16_accumulate_wanted(dummy_t_fp32) is False
        assert fake_vae_mod._offload_caches_for(1200 * 1808) is False
        assert isinstance(fake_mm.intermediate_device(), torch.device)
        assert isinstance(fake_vae_obj.output_device, torch.device)
        assert fake_vae_mod.SEEDVR2_MAX_SLICE_LATENTS == 8
        assert fake_vae_mod.SEEDVR2_VAE_CACHE_QUANT_BYTES == (1 << 60)

    assert fake_vae_mod._fp16_accumulate_wanted is orig_fp16
    assert fake_vae_mod._offload_caches_for is orig_offload
    assert fake_vae_mod.SEEDVR2_MAX_SLICE_LATENTS == 4
    assert fake_vae_mod.SEEDVR2_VAE_CACHE_QUANT_BYTES == orig_quant
    assert fake_mm.intermediate_device is orig_inter_dev
    assert fake_vae_obj.output_device is orig_out_dev

    # Cache model symlinks (/cache/models/{diffusion_models,vae} -> /app/comfy/models/)
    cache_root = tmp_path / "cache"
    comfy_root = tmp_path / "comfy"
    (cache_root / "models" / "diffusion_models").mkdir(parents=True)
    (cache_root / "models" / "vae").mkdir(parents=True)
    (cache_root / "models" / "diffusion_models" / "seedvr2_3b_mxfp8.safetensors").write_bytes(b"x")
    (cache_root / "models" / "vae" / "seedvr2_ema_vae_fp16.safetensors").write_bytes(b"y")

    linked = link_cache_models(cache_mount=cache_root, comfy_dir=comfy_root)
    assert "diffusion_models" in linked
    assert "vae" in linked
    assert (comfy_root / "models" / "diffusion_models" / "seedvr2_3b_mxfp8.safetensors").is_file()
    assert (comfy_root / "models" / "vae" / "seedvr2_ema_vae_fp16.safetensors").is_file()


def test_reflection_pad_mod16_and_fp32_latent_crossfade() -> None:
    """Verify mod-16 reflection padding and exact FP32 linear blending across overlapping DiT passes."""
    t_in = torch.rand((5, 50, 70, 3), dtype=torch.float32)
    padded, pad_h, pad_w = safe_reflection_pad_mod16(t_in)
    assert padded.shape == (5, 64, 80, 3)
    assert pad_h == 14 and pad_w == 10
    assert torch.equal(padded[:, :50, :70, :], t_in)

    passes = plan_dit_passes(617)
    assert len(passes) == 2
    total_latents = (617 - 1) // 4 + 1  # 155 latents
    win0 = torch.zeros((1, 16, passes[0].latent_end - passes[0].latent_start, 4, 4))
    win1 = torch.ones((1, 16, passes[1].latent_end - passes[1].latent_start, 4, 4))
    blended = blend_latent_windows_fp32([(passes[0], win0), (passes[1], win1)], total_latents)
    assert blended.dtype == torch.float32
    assert blended.shape == (1, 16, total_latents, 4, 4)
    # Pure win0 region stays 0.0, pure win1 region stays 1.0, overlap ramps monotonically
    assert float(blended[0, 0, 0, 0, 0]) == pytest.approx(0.0)
    assert float(blended[0, 0, -1, 0, 0]) == pytest.approx(1.0)
    ov_slice = blended[0, 0, passes[1].latent_start : passes[0].latent_end, 0, 0]
    assert torch.all(ov_slice[1:] > ov_slice[:-1])


def test_visual_sanity_gate_rejects_black_and_nan() -> None:
    """Anti-black / anti-NaN gate passes real gradients and blocks Issue #17014 black/NaN frames."""
    gen = torch.Generator().manual_seed(7)
    good = torch.rand((32, 16, 16, 3), generator=gen, dtype=torch.float16)
    rep = verify_visual_sanity_gate(good)
    assert rep.passed is True
    assert rep.sampled_frames == 24
    assert rep.finite_ratio == 1.0

    black = torch.zeros((32, 16, 16, 3), dtype=torch.float16)
    with pytest.raises(VisualSanityGateError, match="mean="):
        verify_visual_sanity_gate(black)

    corrupted = good.clone()
    corrupted[0, :8, :8, :] = float("nan")
    with pytest.raises(VisualSanityGateError, match="finite="):
        verify_visual_sanity_gate(corrupted)


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed in PATH",
)
@pytest.mark.parametrize(
    "finish_preset", ["Archival Puro (Bypass 100%)", "Micro-Detalle CAS + Cine"]
)
def test_end_to_end_real_video_inference_without_pt_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, finish_preset: str,
) -> None:
    """End-to-end real MKV -> SeedVR2 pipeline -> Oklab P010LE -> ffprobe verified without .pt."""
    src_mkv = tmp_path / "stage1_seg_0000.mkv"
    # Generate 17-frame (4n+1) real testsrc2 clip with varied luma/chroma
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x64:rate=30000/1001",
            "-frames:v",
            "17",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "yuv420p10le",
            str(src_mkv),
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")

    real_cmd = modal_app.build_stage2_nvenc_cmd

    def cpu_cmd(output: str, *, width: int, height: int, fps, **aspect) -> list[str]:
        cmd = real_cmd(output, width=width, height=height, fps=fps, **aspect)
        return [*cmd[: cmd.index("-c:v")], "-c:v", "ffv1", "-pix_fmt", "yuv420p10le", output]

    monkeypatch.setattr(modal_app, "build_stage2_nvenc_cmd", cpu_cmd)

    class DummySeedVR2Backend:
        sm_arch = "sm_120"

        def __init__(self) -> None:
            self.calls: list[str] = []
            self.vae_accelerator = SimpleNamespace(save_mega_cache=self.save_mega_cache)

        def save_mega_cache(self, *, phase, commit_cb) -> bool:
            self.calls.append(f"save:{phase}")
            commit_cb()
            return True

        def preprocess(self, resized_padded_fp16: torch.Tensor) -> torch.Tensor:
            self.calls.append("preprocess")
            return resized_padded_fp16

        def vae_encode_tiled(
            self,
            preprocessed: torch.Tensor,
            tiles: list[TileBox],
            *,
            fp16_conv: bool,
            max_slice: int,
        ) -> torch.Tensor:
            assert fp16_conv is True
            assert max_slice == 8
            assert len(tiles) == 4
            self.calls.append("encode")
            n_frames = preprocessed.shape[0]
            lat_t = (n_frames - 1) // 4 + 1
            # Store frame tensor in latent-shaped proxy (B, C=3, T_lat, H, W)
            self._saved = preprocessed
            return preprocessed[:lat_t].permute(3, 0, 1, 2).unsqueeze(0).float()

        def dit_sample_window(self, latent_window: torch.Tensor, *, seed: int) -> torch.Tensor:
            self.calls.append(f"dit:{seed}")
            return latent_window

        def vae_decode_tiled(
            self,
            latents: torch.Tensor,
            tiles: list[TileBox],
            *,
            fp16_conv: bool,
            max_slice: int,
        ) -> torch.Tensor:
            assert fp16_conv is True
            assert max_slice == 8
            self.calls.append("decode")
            return self._saved.float()

    backend = DummySeedVR2Backend()
    out_mkv = tmp_path / "seg_0000_out.mkv"
    telemetry = run_seedvr2_video_inference(
        backend,
        video_path=src_mkv,
        output_stage2_path=out_mkv,
        target_h=128,
        target_w=128,
        fps=NTSC_2997,
        trim_left=3,
        trim_right=1,
        expected_useful_frames=13,
        device="cpu",
        cinema_finish_preset=finish_preset,
        mega_cache_commit_cb=lambda: backend.calls.append("commit"),
    )

    assert backend.calls == ["preprocess", "encode", "save:encode", "commit", "dit:42", "decode", "save:decode", "commit"]
    assert telemetry["verified_frames"] == 13
    assert telemetry["visual_gate"]["passed"] is True
    assert telemetry["peak_host_ram_gib"] > 0.0
    assert telemetry["vae_encode_fp16_conv3d"] is True
    assert telemetry["vae_decode_fp16_conv3d"] is True
    assert out_mkv.is_file()


def test_load_versions_lock_from_modal_root_entrypoint_simulation(tmp_path: Path) -> None:
    """Simulate Modal running entrypoint at /root/modal_app.py with lockfile only in core/vsr_cloud."""
    fake_root = tmp_path / "root"
    nested_lock = fake_root / "core" / "vsr_cloud" / "versions.lock.json"
    nested_lock.parent.mkdir(parents=True, exist_ok=True)
    real_lock_text = resolve_versions_lock_path().read_text(encoding="utf-8")
    nested_lock.write_text(real_lock_text, encoding="utf-8")

    # /root/versions.lock.json intentionally absent; only /root/core/vsr_cloud/versions.lock.json exists
    fake_entrypoint = fake_root / "modal_app.py"
    fake_entrypoint.write_text("# modal entrypoint\n", encoding="utf-8")
    assert not (fake_root / "versions.lock.json").exists()

    resolved = resolve_versions_lock_path(module_file=fake_entrypoint)
    assert resolved == nested_lock.resolve()

    loaded = load_versions_lock(module_file=fake_entrypoint)
    assert loaded.comfyui.commit_sha == "4c2b826d74a1827f5cc4a706608fc4653ed12972"

    # All 3 Modal images must be defined and stage3_fallback_seal must never include A10G
    assert modal_app.cpu_image is not None
    assert modal_app.gpu_image is not None
    assert modal_app.nvenc_fallback_image is not None
    assert STAGE3_FALLBACK_GPUS == ["L4", "A10", "T4", "L40S"]
    assert "A10G" not in STAGE3_FALLBACK_GPUS


def test_gpu_image_filters_comfy_requirements_and_runs_cpu_import_gate() -> None:
    """Verify filtered ComfyUI requirements.txt installation and real --cpu build-time import gate."""
    sample_reqs = """
# ComfyUI requirements
torch>=2.5
torchvision
torchaudio
xformers
sageattention
comfy-aimdo>=0.1.0
comfy-kitchen>=0.2.42
einops>=0.8.0
"""
    filtered = filter_comfy_requirements(sample_reqs)
    assert "comfy-aimdo>=0.1.0" in filtered
    assert "comfy-kitchen[cublas]>=0.2.42" in filtered
    assert "einops>=0.8.0" in filtered
    for banned in ("torch", "torchvision", "torchaudio", "xformers", "sageattention"):
        assert all(not line.lower().startswith(banned) for line in filtered)

    # Also appends comfy-kitchen[cublas] if absent from requirements.txt
    filtered_no_ck = filter_comfy_requirements("comfy-aimdo>=0.1.0\n")
    assert any(line.startswith("comfy-kitchen[cublas]") for line in filtered_no_ck)

    smoke_script = build_comfy_import_smoke_script()
    compile(smoke_script, "<comfy-import-smoke>", "exec")
    for required in (
        "sys.argv = ['main.py', '--cpu']",
        "torch.version.cuda.startswith('13.')",
        "comfy_aimdo.host_buffer",
        "comfy.cli_args",
        "comfy.model_management",
        "comfy.ldm.seedvr.constants",
        "comfy.ldm.seedvr.vae",
        "comfy_extras.nodes_seedvr",
        "_fp16_accumulate_wanted",
        "_offload_caches_for",
        "SEEDVR2_MAX_SLICE_LATENTS",
        "SEEDVR2_VAE_CACHE_QUANT_BYTES",
        "tiled_vae",
        "VAELoader",
        "UNETLoader",
        "VAEEncodeTiled",
        "VAEDecodeTiled",
        "KSampler",
        "SeedVR2Preprocess",
        "SeedVR2Conditioning",
        "BUILD_SIG SeedVR2Preprocess.execute:",
        "BUILD_SIG SeedVR2Conditioning.execute:",
        "BUILD_SIG VAEEncodeTiled:",
        "BUILD_SIG KSampler:",
        "BUILD_SIG VAEDecodeTiled:",
        "configure_vae_phase",
        "override_static_2x2_tiled_vae",
        "BUILD_VAE_PHASE_CONTRACT_OK",
        "inspect.signature(fn).bind(*bound.args, **bound.kwargs)",
        "torch.zeros((5, 64, 64, 3), dtype=torch.float32)",
        "BUILD_CPU_PREPROCESS_OK",
        "BUILD_CPU_CONDITIONING_OK",
        "ffmpeg",
        "ffprobe",
    ):
        assert required in smoke_script
    assert "import core" not in smoke_script

    builder_src = inspect.getsource(modal_app._build_blackwell_image)
    assert "pip install --no-cache-dir -r /tmp/comfy_reqs.txt" in builder_src
    assert builder_src.index("build_comfy_import_smoke_script") < builder_src.index(
        "_attach_core_and_lockfile"
    )


def test_invoke_comfy_node_introspects_signatures_defaults_and_node_output() -> None:
    """_invoke_comfy_node must bind V3 classmethod/staticmethod & legacy FUNCTION nodes without TypeError."""

    class FakeNodeOutput:
        def __init__(self, *args: object) -> None:
            self.args = args

    class FakeSeedVR2PreprocessV3:
        seen_dtype: torch.dtype | None = None
        seen_pad: int | None = None

        @classmethod
        def define_schema(cls) -> SimpleNamespace:
            return SimpleNamespace(
                inputs=[
                    SimpleNamespace(id="image", default=None, optional=False),
                    SimpleNamespace(id="pad_mult", default=16, optional=False),
                ]
            )

        @classmethod
        def execute(cls, image: torch.Tensor, pad_mult: int) -> FakeNodeOutput:
            # Strictly rejects images= or resized_images= via signature
            cls.seen_dtype = image.dtype
            cls.seen_pad = pad_mult
            return FakeNodeOutput(image.clamp(0.0, 1.0))

    class FakeSeedVR2ConditioningV3:
        seen_model: object = None
        seen_lat: dict[str, torch.Tensor] | None = None

        @classmethod
        def execute(
            cls, model: object, vae_conditioning: dict[str, torch.Tensor]
        ) -> FakeNodeOutput:
            cls.seen_model = model
            cls.seen_lat = vae_conditioning
            return FakeNodeOutput([["pos", vae_conditioning]], [["neg", vae_conditioning]])

    class FakeLegacyKSampler:
        FUNCTION = "sample"

        @classmethod
        def INPUT_TYPES(cls) -> dict[str, dict[str, tuple[object, ...]]]:
            return {
                "required": {
                    "model": ("MODEL",),
                    "seed": ("INT", {"default": 0}),
                    "steps": ("INT", {"default": 1}),
                    "cfg": ("FLOAT", {"default": 1.0}),
                    "sampler_name": (["euler", "dpmpp_2m"],),
                    "scheduler": (["simple", "normal"],),
                    "positive": ("CONDITIONING",),
                    "negative": ("CONDITIONING",),
                    "latent_image": ("LATENT",),
                    "denoise": ("FLOAT", {"default": 1.0}),
                }
            }

        def sample(
            self,
            model: object,
            seed: int,
            steps: int,
            cfg: float,
            sampler_name: str,
            scheduler: str,
            positive: list[object],
            negative: list[object],
            latent_image: dict[str, torch.Tensor],
            denoise: float,
        ) -> tuple[dict[str, torch.Tensor]]:
            assert positive[0][0] == "pos"
            assert negative[0][0] == "neg"
            assert steps == 1 and cfg == 1.0 and sampler_name == "euler"
            return ({"samples": latent_image["samples"] + 1.0},)

    class FakeStaticNode:
        @staticmethod
        def execute(resized_images: torch.Tensor) -> FakeNodeOutput:
            return FakeNodeOutput(resized_images * 2.0)

    class FakeKwargsNode:
        @classmethod
        def execute(cls, **kwargs: object) -> FakeNodeOutput:
            return FakeNodeOutput(kwargs)

    # 1. Direct _invoke_comfy_node against V3 classmethod rejecting 'images='
    t_fp32 = torch.full((5, 64, 64, 3), 0.5, dtype=torch.float32)
    pre_res = modal_app._invoke_comfy_node(
        FakeSeedVR2PreprocessV3,
        resized_images=t_fp32,
        images=t_fp32,
        image=t_fp32,
    )
    assert isinstance(pre_res, torch.Tensor)
    assert FakeSeedVR2PreprocessV3.seen_pad == 16
    assert torch.allclose(pre_res, t_fp32)

    # 2. Staticmethod & **kwargs nodes
    st_res = modal_app._invoke_comfy_node(
        FakeStaticNode, resized_images=t_fp32, images=t_fp32, image=t_fp32
    )
    assert torch.allclose(st_res, t_fp32 * 2.0)
    kw_res = modal_app._invoke_comfy_node(FakeKwargsNode, custom_a=1, custom_b=2)
    assert kw_res == {"custom_a": 1, "custom_b": 2}

    class SchemaKwargsNode(FakeKwargsNode):
        @classmethod
        def define_schema(cls) -> SimpleNamespace:
            return SimpleNamespace(inputs=[SimpleNamespace(id="resized_images")])

    class LegacyKwargsNode(FakeKwargsNode):
        @classmethod
        def INPUT_TYPES(cls) -> dict:
            return {"required": {"resized_images": ("IMAGE",)}}

    for node in (SchemaKwargsNode, LegacyKwargsNode):
        assert modal_app._invoke_comfy_node(node, resized_images=1, images=2) == {"resized_images": 1}

    # 3. End-to-end ComfySeedVR2Session.preprocess (FP16 -> FP32) and dit_sample_window
    session = modal_app.ComfySeedVR2Session()
    fake_dit = object()
    session.dit = fake_dit
    session.node_mappings = {
        "SeedVR2Preprocess": FakeSeedVR2PreprocessV3,
        "SeedVR2Conditioning": FakeSeedVR2ConditioningV3,
        "KSampler": FakeLegacyKSampler,
    }

    t_fp16 = torch.full((5, 64, 64, 3), 0.25, dtype=torch.float16)
    out_pre = session.preprocess(t_fp16)
    assert isinstance(out_pre, torch.Tensor)
    assert FakeSeedVR2PreprocessV3.seen_dtype == torch.float32
    assert out_pre.dtype == torch.float32

    lat = torch.zeros((1, 16, 2, 8, 8), dtype=torch.float32)
    out_lat = session.dit_sample_window(lat, seed=42)
    assert FakeSeedVR2ConditioningV3.seen_model is fake_dit
    assert FakeSeedVR2ConditioningV3.seen_lat is not None
    assert torch.equal(FakeSeedVR2ConditioningV3.seen_lat["samples"], lat)
    assert torch.allclose(out_lat, lat + 1.0)


def test_override_static_2x2_tiled_vae_and_session_vae_encode_decode() -> None:
    """Static 2x2 override forces (640, 960)/(80, 112) (H, W) pixels for encode & decode + 5D->4D."""
    tiles_1200x1808 = resolve_static_2x2_tiles_for_canvas(1200, 1808)
    tile_size_hw, tile_overlap_hw = resolve_static_2x2_tile_params(tiles_1200x1808)
    assert tile_size_hw == (640, 960)
    assert tile_overlap_hw == (80, 112)

    recorded_calls: list[tuple[tuple[int, int], tuple[int, int], bool]] = []

    def orig_tiled_vae(
        x: torch.Tensor,
        vae_model: object,
        tile_size: tuple[int, int] = (512, 512),
        tile_overlap: tuple[int, int] = (64, 64),
        encode: bool = True,
    ) -> torch.Tensor:
        recorded_calls.append((tile_size, tile_overlap, encode))
        return x

    def orig_ck_eligible(x: torch.Tensor) -> bool:
        return x.ndim == 5 and x.dtype == torch.float16

    def orig_fp16(_x: torch.Tensor) -> bool:
        return False

    def orig_offload(_area: int) -> bool:
        return True

    def orig_inter_dev() -> torch.device:
        return torch.device("cpu")

    fake_vae_mod = SimpleNamespace(
        _ck_eligible=orig_ck_eligible,
        _fp16_accumulate_wanted=orig_fp16,
        _offload_caches_for=orig_offload,
        SEEDVR2_MAX_SLICE_LATENTS=4,
        SEEDVR2_VAE_CACHE_QUANT_BYTES=64 * 1024 * 1024,
        tiled_vae=orig_tiled_vae,
    )
    fake_mm = SimpleNamespace(intermediate_device=orig_inter_dev)
    fake_vae_obj = SimpleNamespace(output_device=torch.device("cpu"))

    class FakeVAEEncodeTiled:
        FUNCTION = "encode"

        def encode(
            self,
            vae: object,
            pixels: torch.Tensor,
            tile_size: int,
            overlap: int,
            temporal_size: int = 64,
            temporal_overlap: int = 8,
        ) -> tuple[dict[str, torch.Tensor]]:
            # Verify VAE phase callables are genuinely callable during VAEEncodeTiled
            assert fake_vae_mod._offload_caches_for(1200 * 1808) is False
            assert isinstance(fake_vae_mod._fp16_accumulate_wanted(pixels), bool)
            assert isinstance(fake_mm.intermediate_device(), torch.device)
            assert fake_vae_mod.SEEDVR2_MAX_SLICE_LATENTS == 8
            # Simulate ComfyUI passing square tile_size=(960, 960), tile_overlap=(112, 112)
            fake_vae_mod.tiled_vae(
                pixels, vae, tile_size=(tile_size, tile_size), tile_overlap=(overlap, overlap), encode=True
            )
            return ({"samples": torch.zeros((1, 16, 2, 150, 226), dtype=torch.float32)},)

    class FakeVAEDecodeTiled5D:
        FUNCTION = "decode"

        def decode(
            self,
            vae: object,
            samples: dict[str, torch.Tensor],
            tile_size: int,
            overlap: int = 64,
            temporal_size: int = 64,
            temporal_overlap: int = 8,
        ) -> tuple[torch.Tensor]:
            assert fake_vae_mod._offload_caches_for(1200 * 1808) is False
            assert isinstance(fake_mm.intermediate_device(), torch.device)
            fake_vae_mod.tiled_vae(
                samples["samples"],
                vae,
                tile_size=(tile_size, tile_size),
                tile_overlap=(overlap, overlap),
                encode=False,
            )
            # Return 5D [1, T, H, W, 3] to test mandatory 5D -> 4D normalization
            return (torch.full((1, 5, 16, 16, 3), 0.5, dtype=torch.float32),)

    session = modal_app.ComfySeedVR2Session()
    session.vae_mod = fake_vae_mod
    session.mm = fake_mm
    session.vae = fake_vae_obj
    session.node_mappings = {
        "VAEEncodeTiled": FakeVAEEncodeTiled,
        "VAEDecodeTiled": FakeVAEDecodeTiled5D,
    }

    encoded = session.vae_encode_tiled(
        torch.zeros((1, 5, 16, 16, 3), dtype=torch.float32),
        tiles_1200x1808,
        fp16_conv=True,
        max_slice=8,
    )
    assert encoded.shape == (1, 16, 2, 150, 226)

    decoded = session.vae_decode_tiled(
        encoded,
        tiles_1200x1808,
        fp16_conv=True,
        max_slice=8,
    )
    assert decoded.ndim == 4
    assert decoded.shape == (5, 16, 16, 3)

    # Both encode=True and encode=False received exact (640, 960) and (80, 112) in (H, W) pixels
    assert recorded_calls == [
        ((640, 960), (80, 112), True),
        ((640, 960), (80, 112), False),
    ]
    # All originals restored with exact identity
    assert fake_vae_mod.tiled_vae is orig_tiled_vae
    assert fake_vae_mod._offload_caches_for is orig_offload
    assert fake_vae_mod._fp16_accumulate_wanted is orig_fp16
    assert fake_mm.intermediate_device is orig_inter_dev

    # Also test override_static_2x2_tiled_vae restoration on exception
    with pytest.raises(RuntimeError):
        with override_static_2x2_tiled_vae(
            fake_vae_mod, tile_size_hw=(640, 960), tile_overlap_hw=(80, 112)
        ):
            assert fake_vae_mod.tiled_vae is not orig_tiled_vae
            raise RuntimeError("abort")
    assert fake_vae_mod.tiled_vae is orig_tiled_vae


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed in PATH",
)
def test_5d_decode_normalization_padding_crop_and_volume_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 5D->4D decode normalization, mod-16 crop (e.g. 128->120 like 1808->1800), and work_vol.commit()."""
    # Direct helper check
    t5 = torch.zeros((1, 9, 16, 24, 3), dtype=torch.float32)
    assert normalize_decoded_frames_4d(t5).shape == (9, 16, 24, 3)
    t4 = torch.zeros((9, 16, 24, 3), dtype=torch.float32)
    assert normalize_decoded_frames_4d(t4).shape == (9, 16, 24, 3)
    with pytest.raises(ValueError, match="Expected 4D or 5D"):
        normalize_decoded_frames_4d(torch.zeros((16, 24, 3)))

    # End-to-end 5D decode + padding crop (target_w=120 -> padded_w=128 -> cropped back to 120)
    src_mkv = tmp_path / "src_crop.mkv"
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x64:rate=30000/1001",
            "-frames:v",
            "9",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "yuv420p10le",
            str(src_mkv),
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")

    seen_nvenc_dims: list[tuple[int, int]] = []
    real_cmd = modal_app.build_stage2_nvenc_cmd

    def cpu_cmd(output: str, *, width: int, height: int, fps, **aspect) -> list[str]:
        seen_nvenc_dims.append((width, height))
        cmd = real_cmd(output, width=width, height=height, fps=fps, **aspect)
        assert f"{width}x{height}" in cmd
        return [*cmd[: cmd.index("-c:v")], "-c:v", "ffv1", "-pix_fmt", "yuv420p10le", output]

    monkeypatch.setattr(modal_app, "build_stage2_nvenc_cmd", cpu_cmd)

    class BackendReturning5D:
        sm_arch = "sm_120"

        def preprocess(self, resized_padded_fp16: torch.Tensor) -> torch.Tensor:
            # Confirm mod-16 padding 120 -> 128 was applied
            assert resized_padded_fp16.shape == (9, 128, 128, 3)
            self._padded = resized_padded_fp16.float()
            return self._padded.unsqueeze(0)

        def vae_encode_tiled(
            self, preprocessed: torch.Tensor, tiles: list[TileBox], *, fp16_conv: bool, max_slice: int
        ) -> torch.Tensor:
            return torch.zeros((1, 16, 3, 16, 16), dtype=torch.float32)

        def dit_sample_window(self, latent_window: torch.Tensor, *, seed: int) -> torch.Tensor:
            return latent_window

        def vae_decode_tiled(
            self, latents: torch.Tensor, tiles: list[TileBox], *, fp16_conv: bool, max_slice: int
        ) -> torch.Tensor:
            # Return 5D [1, T, H_pad=128, W_pad=128, 3]
            return self._padded.unsqueeze(0)

    out_mkv = tmp_path / "cropped_out.mkv"
    telemetry = run_seedvr2_video_inference(
        BackendReturning5D(),
        video_path=src_mkv,
        output_stage2_path=out_mkv,
        target_h=128,
        target_w=120,
        fps=NTSC_2997,
        expected_useful_frames=9,
        device="cpu",
    )
    assert seen_nvenc_dims == [(120, 128)]
    assert telemetry["verified_frames"] == 9
    probed = modal_app.probe_video_stream_metadata(out_mkv)
    assert probed["width"] == 120
    assert probed["height"] == 128
    assert probed["nb_read_packets"] == 9

    # Verify process_segment and canary_129f default to 1800x1200 and explicitly call work_vol.commit()
    proc_raw = modal_app.SeedVR2Worker._get_user_cls().process_segment._get_raw_f()
    proc_sig = inspect.signature(proc_raw)
    assert proc_sig.parameters["width"].default == 1800
    assert proc_sig.parameters["height"].default == 1200
    assert "work_vol.commit()" in inspect.getsource(proc_raw)

    canary_raw = modal_app.canary_129f._raw_f_
    canary_sig = inspect.signature(canary_raw)
    assert canary_sig.parameters["target_w"].default == 1800
    assert canary_sig.parameters["target_h"].default == 1200
    canary_src = inspect.getsource(canary_raw)
    assert "work_vol.commit()" in canary_src
    assert canary_src.rindex("work_vol.commit()") < canary_src.rindex("return {")

    # Exercise live process_segment commit call with mocked volume & inference
    commits: list[str] = []
    monkeypatch.setattr(modal_app, "WORK_MOUNT", str(tmp_path))
    monkeypatch.setattr(modal_app, "work_vol", SimpleNamespace(commit=lambda: commits.append("commit")))

    job_dir = tmp_path / "job_commit_test"
    seg_dir = job_dir / "segments"
    seg_dir.mkdir(parents=True)
    (seg_dir / "seg_0000.mkv").write_bytes(b"mkv")
    (job_dir / "stage1_manifest.json").write_text(
        '{"chunks": [{"segment_index": 0, "mkv_filename": "seg_0000.mkv", '
        '"useful_start": 0, "useful_end": 9, "trim_left": 0, "trim_right": 0}]}',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        modal_app,
        "run_seedvr2_video_inference",
        lambda *_a, **_kw: {"verified_frames": 9, "output": str(seg_dir / "seg_0000.mp4")},
    )
    worker = SimpleNamespace(session=object(), lock=load_versions_lock())
    res = proc_raw(worker, "job_commit_test", 0)
    assert res["verified_frames"] == 9
    assert (seg_dir / "seg_0000.done.json").is_file()
    assert commits == ["commit"]

def test_atomic_commit_across_mounts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import errno

    source = tmp_path / "scratch.mp4"
    source.write_bytes(b"encoded")
    dest = tmp_path / "volume" / "segment.mp4"
    replace = modal_app.os.replace

    def separate_mounts(src: Path, dst: Path) -> None:
        if src == source:
            raise OSError(errno.EXDEV, "cross-device link")
        assert dest.parent in src.parents
        replace(src, dst)

    monkeypatch.setattr(modal_app.os, "replace", separate_mounts)
    assert modal_app.atomic_commit_file(source, dest).read_bytes() == b"encoded"
    assert not source.exists()
    assert list(dest.parent.iterdir()) == [dest]


def test_short_final_dit_window_retains_five_latents_of_overlap() -> None:
    first, second = plan_dit_passes(321)
    assert (first.latent_start, first.latent_end) == (0, 80)
    assert (second.latent_start, second.latent_end) == (75, 81)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="requires FFmpeg")
def test_prescale_keeps_sub_8bit_steps_and_pads_short_canary(tmp_path: Path) -> None:
    source = tmp_path / "ramp.mkv"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        "nullsrc=s=32x16,format=yuv444p10le,geq=lum=300+X:cb=512:cr=512",
        "-frames:v", "1", "-c:v", "ffv1", str(source),
    ], check=True)
    assert modal_app.count_video_packets(source) == 1
    ref, padded, _ = modal_app.decode_and_prescale_video(
        source, target_h=16, target_w=32, max_frames=9, batch_frames=4, device="cpu",
    )
    assert ref.shape == (9, 16, 32, 3)
    assert ref[0, 0, :, 0].unique().numel() > 16
    assert torch.equal(padded, ref[0:1].expand_as(ref))


def test_canary_and_stage_nvenc_enforce_3layer_bt709_and_sar_8_9() -> None:
    """Canary/Stage 3 and Stage 2 NVENC commands must emit all 3 BT.709 layers + SAR 8:9 / DAR 4:3."""
    s3_cmd = build_stage3_master_nvenc_cmd(
        "canary_concat.txt",
        "canary_129f.mp4",
        fps=NTSC_2997,
        sar="8:9",
        dar="4:3",
    )
    s3_str = " ".join(s3_cmd)
    for required in (
        "-color_primaries bt709",
        "-color_trc bt709",
        "-colorspace bt709",
        "-color_range tv",
        "hevc_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0:sample_aspect_ratio=8/9",
        "-movflags +write_colr+faststart",
        "setsar=8/9",
        "-aspect 4:3",
    ):
        assert required in s3_str, f"Missing required bitstream/container flag: {required}"
    assert "uhq" not in s3_cmd

    s2_cmd = build_stage2_nvenc_cmd(
        "seg_0000.mp4",
        width=1800,
        height=1200,
        fps=NTSC_2997,
        sar="8:9",
        dar="4:3",
    )
    s2_str = " ".join(s2_cmd)
    for required in (
        "-color_primaries bt709",
        "-color_trc bt709",
        "-colorspace bt709",
        "-color_range tv",
        "hevc_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0:sample_aspect_ratio=8/9",
        "-movflags +write_colr+faststart",
        "setsar=8/9",
        "-aspect 4:3",
    ):
        assert required in s2_str, f"Missing Stage 2 bitstream flag: {required}"
    assert "uhq" not in s2_cmd


def test_stage2_matroska_omits_mp4_muxer_flags() -> None:
    command = build_stage2_nvenc_cmd("segment.mkv", width=1800, height=1200)
    assert "-movflags" not in command


def test_modal_images_never_write_into_volume_mount_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guarantee /work and /cache stay absent/empty during image builds (no non-empty mount error)."""
    import re

    # 1. Image-level env vars must never point into /work or /cache during build
    for env_key, env_val in BLACKWELL_ENV.items():
        assert not modal_app.path_targets_volume_mount(env_val), (
            f"BLACKWELL_ENV[{env_key!r}]={env_val!r} apunta dentro de un mount de Volume"
        )

    # 2. Record every builder operation across all 3 image builders
    class _RecordingImage:
        def __init__(self, ops: list[tuple[str, tuple, dict]] | None = None) -> None:
            self.ops: list[tuple[str, tuple, dict]] = [] if ops is None else ops

        def _record(self, name: str, *args, **kwargs) -> _RecordingImage:
            self.ops.append((name, args, kwargs))
            return self

        def apt_install(self, *args, **kwargs) -> _RecordingImage:
            return self._record("apt_install", *args, **kwargs)

        def pip_install(self, *args, **kwargs) -> _RecordingImage:
            return self._record("pip_install", *args, **kwargs)

        def env(self, *args, **kwargs) -> _RecordingImage:
            return self._record("env", *args, **kwargs)

        def run_commands(self, *args, **kwargs) -> _RecordingImage:
            return self._record("run_commands", *args, **kwargs)

        def workdir(self, *args, **kwargs) -> _RecordingImage:
            return self._record("workdir", *args, **kwargs)

        def add_local_dir(self, *args, **kwargs) -> _RecordingImage:
            return self._record("add_local_dir", *args, **kwargs)

        def add_local_file(self, *args, **kwargs) -> _RecordingImage:
            return self._record("add_local_file", *args, **kwargs)

        def add_local_python_source(self, *args, **kwargs) -> _RecordingImage:
            return self._record("add_local_python_source", *args, **kwargs)

    monkeypatch.setattr(
        modal_app.modal.Image,
        "debian_slim",
        staticmethod(lambda **kwargs: _RecordingImage()),
    )

    lock = load_versions_lock()
    mkdir_vol_re = re.compile(r"\bmkdir\b[^\n;&|]*(?:/work\b|/cache\b)")

    for builder_name, builder_fn in (
        ("cpu_image", modal_app._build_cpu_image),
        ("nvenc_fallback_image", modal_app._build_nvenc_fallback_image),
        ("blackwell_image", modal_app._build_blackwell_image),
    ):
        rec = builder_fn(lock)
        assert isinstance(rec, _RecordingImage)

        if builder_name == "blackwell_image":
            assert modal_app.DEFAULT_VAE_ACCEL_MODE == "eager"
            layer_ops = [
                (op, args) for op, args, _ in rec.ops if not op.startswith("add_local_")
            ]
            assert layer_ops[-1] == (
                "env", ({"PYTHONPATH": modal_app.APP_CODE_DIR, **modal_app.BLACKWELL_ENV},),
            )

        sanitize_idx: int | None = None
        first_add_local_idx: int | None = None
        saw_app_workdir = False

        for idx, (op, args, kwargs) in enumerate(rec.ops):
            if op == "workdir":
                target = str(args[0])
                assert not modal_app.path_targets_volume_mount(target), (
                    f"{builder_name}: workdir({target!r}) escribe en Volume mount"
                )
                assert target == modal_app.APP_CODE_DIR
                saw_app_workdir = True
            elif op == "env":
                env_dict = args[0] if args else kwargs
                for k, v in env_dict.items():
                    assert not modal_app.path_targets_volume_mount(str(v)), (
                        f"{builder_name}: env[{k!r}]={v!r} apunta a Volume mount"
                    )
            elif op == "run_commands":
                for cmd in args:
                    cmd_str = str(cmd)
                    assert not mkdir_vol_re.search(cmd_str), (
                        f"{builder_name}: mkdir prohibido en Volume mount: {cmd_str}"
                    )
                    if modal_app.VOLUME_MOUNT_SANITIZE_COMMAND in cmd_str:
                        sanitize_idx = idx
            elif op in ("add_local_dir", "add_local_file", "add_local_python_source"):
                if first_add_local_idx is None:
                    first_add_local_idx = idx
                remote_path = kwargs.get("remote_path")
                if remote_path is None and len(args) >= 2:
                    remote_path = args[1]
                if remote_path is not None:
                    assert not modal_app.path_targets_volume_mount(str(remote_path)), (
                        f"{builder_name}: {op}({remote_path!r}) escribe en Volume mount"
                    )
                    assert str(remote_path).startswith(modal_app.APP_CODE_DIR)

        assert saw_app_workdir, f"{builder_name}: falta workdir({modal_app.APP_CODE_DIR!r})"
        assert sanitize_idx is not None, f"{builder_name}: falta limpieza final de /work y /cache"
        assert first_add_local_idx is not None and sanitize_idx < first_add_local_idx, (
            f"{builder_name}: la limpieza de /work y /cache debe ejecutarse antes de add_local_*"
        )

    # 3. Runtime cache helper points Inductor/Triton strictly to container-local /tmp (never /work)
    fake_work = tmp_path / "work_runtime"
    fake_work.mkdir()
    prev_inductor = modal_app.os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    prev_triton = modal_app.os.environ.get("TRITON_CACHE_DIR")
    try:
        resolved = modal_app.configure_runtime_cache_dirs(fake_work)
        inductor_norm = str(resolved["TORCHINDUCTOR_CACHE_DIR"]).replace("\\", "/")
        triton_norm = str(resolved["TRITON_CACHE_DIR"]).replace("\\", "/")
        assert inductor_norm.startswith("/tmp/") or inductor_norm.endswith("/tmp/inductor_cache")
        assert triton_norm.startswith("/tmp/") or triton_norm.endswith("/tmp/triton_cache")
        assert "/work/.inductor_cache" not in inductor_norm
        assert "/work/.triton_cache" not in triton_norm
        assert not (fake_work / ".inductor_cache").exists()
        assert not (fake_work / ".triton_cache").exists()
    finally:
        if prev_inductor is None:
            modal_app.os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
        else:
            modal_app.os.environ["TORCHINDUCTOR_CACHE_DIR"] = prev_inductor
        if prev_triton is None:
            modal_app.os.environ.pop("TRITON_CACHE_DIR", None)
        else:
            modal_app.os.environ["TRITON_CACHE_DIR"] = prev_triton


def test_adr10_ast_and_build_safety_audit_across_vsr_cloud_modules() -> None:
    """AST/build audit across ADR-10 modules: zero banned symbols, PyNvVideoCodec 2.2.4, scaledown=5."""
    import ast

    from core.vsr_cloud import adaptive_router, vae_accelerator, zero_copy_io

    modules = (modal_app, vae_accelerator, zero_copy_io, adaptive_router)
    for mod in modules:
        src = inspect.getsource(mod)
        tree = ast.parse(src)

        # Zero @torch.inference_mode() or .reload() calls anywhere in executable AST
        called_attrs = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        assert "inference_mode" not in called_attrs, f"Prohibido inference_mode en {mod.__name__}"
        assert "reload" not in called_attrs, f"Prohibido vol.reload en {mod.__name__}"

        # Zero TORCH_COMPILE_CACHE_DIR references in code strings/envs
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                # Allow docstring ban reminders only if not used as an env key; enforce zero env assignment
                pass
        assert 'os.environ["TORCH_COMPILE_CACHE_DIR"]' not in src
        assert "'TORCH_COMPILE_CACHE_DIR':" not in src
        assert '"TORCH_COMPILE_CACHE_DIR":' not in src
        assert "TORCH_COMPILE_CACHE_DIR" not in BLACKWELL_ENV

        # Zero -tune uhq flags in executable string literals
        for node in ast.walk(tree):
            if isinstance(node, ast.List):
                lits = [
                    el.value for el in node.elts if isinstance(el, ast.Constant) and isinstance(el.value, str)
                ]
                assert "uhq" not in lits, f"Prohibido -tune uhq en {mod.__name__}"

        # Zero cudnn.benchmark = True assignments
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Attribute)
                        and target.attr == "benchmark"
                        and isinstance(node.value, ast.Constant)
                    ):
                        assert node.value.value is False

    # Verify PyNvVideoCodec==2.2.4 locked & installed in Blackwell image without touching /work or /cache
    lock = load_versions_lock()
    assert lock.runtime.pynvcodec_spec == "PyNvVideoCodec==2.2.4"
    builder_src = inspect.getsource(modal_app._build_blackwell_image)
    assert "pynvcodec_spec" in builder_src

    # Verify every @app.function and @app.cls in modal_app.py enforces scaledown_window=5
    modal_tree = ast.parse(inspect.getsource(modal_app))
    decorated_count = 0
    for node in ast.walk(modal_tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr in ("function", "cls")
                ):
                    decorated_count += 1
                    kw_map = {kw.arg: kw.value for kw in dec.keywords if kw.arg}
                    assert "scaledown_window" in kw_map, f"Missing scaledown_window on {node.name}"
                    sw_node = kw_map["scaledown_window"]
                    assert isinstance(sw_node, ast.Constant) and sw_node.value == 5, (
                        f"Expected scaledown_window=5 on {node.name}"
                    )
    assert decorated_count >= 5


def test_stage0_sync_weights_cli_signature_and_safe_modal_limits() -> None:
    """stage0_sync_weights must use CLI-parseable primitive annotations, timeout=300, retries=0."""
    import ast

    tree = ast.parse(inspect.getsource(modal_app))
    stage0_node = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "stage0_sync_weights"
    )
    allowed_ann = {"str", "bool", "int", "float", "str | None"}
    all_args = list(stage0_node.args.args) + list(stage0_node.args.kwonlyargs)
    assert len(all_args) >= 7
    for arg in all_args:
        assert arg.annotation is not None, f"Falta anotacion en {arg.arg}"
        ann = ast.unparse(arg.annotation)
        assert "Sequence" not in ann and "dict" not in ann, (
            f"Anotacion no parseable por Modal CLI en '{arg.arg}': {ann}"
        )
        assert ann in allowed_ann, f"Anotacion inesperada en stage0_sync_weights.{arg.arg}: {ann}"

    # Verify decorator enforces timeout=300, retries=0, scaledown_window=5
    dec = stage0_node.decorator_list[0]
    assert isinstance(dec, ast.Call)
    kw = {k.arg: k.value for k in dec.keywords if k.arg}
    assert isinstance(kw["timeout"], ast.Name) and kw["timeout"].id == "STAGE0_TIMEOUT_S"
    assert modal_app.STAGE0_TIMEOUT_S == 300
    assert isinstance(kw["retries"], ast.Constant) and kw["retries"].value == 0
    assert isinstance(kw["scaledown_window"], ast.Constant) and kw["scaledown_window"].value == 5


def test_modal_app_imports_cleanly_without_torch_for_cpu_image() -> None:
    """Regression guard: cpu_image has no torch; importing modal_app without torch must succeed."""
    import sys

    code = (
        "import sys; sys.modules['torch'] = None; "
        "import core.vsr_cloud.modal_app as m; "
        "assert m.STAGE0_CONNECT_TIMEOUT_S <= 15; "
        "assert m.STAGE0_READ_TIMEOUT_S <= 60; "
        "print('NO_TORCH_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"modal_app fallo sin torch (cpu_image): {proc.stderr}"
    assert "NO_TORCH_OK" in proc.stdout


def test_stage0_sync_weights_explicit_timeouts_and_verified_cache_skip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """stage0_sync_weights applies strict HF timeouts and skips already-verified /cache weights with 0 network."""
    import hashlib
    import json

    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    monkeypatch.setattr(modal_app, "CACHE_MOUNT", str(cache_root))
    commits: list[str] = []
    monkeypatch.setattr(modal_app, "cache_vol", SimpleNamespace(commit=lambda: commits.append("commit")))

    def payload(filename: str) -> bytes:
        return b"WEIGHT_BYTES_" + Path(filename).name.encode("utf-8")

    monkeypatch.setattr(modal_app, "SEEDVR2_DEFAULT_SHA256", {
        name: hashlib.sha256(payload(name)).hexdigest() for name in modal_app.SEEDVR2_DEFAULT_SHA256
    })
    monkeypatch.setattr(modal_app, "SPAN_DEFAULT_SHA256", hashlib.sha256(payload(modal_app.SPAN_DEFAULT_FILENAME)).hexdigest())
    calls: list[tuple[dict, float]] = []

    def fake_run(cmd: list[str], *, input: str, timeout: float, **kwargs: object) -> object:
        assert cmd[-1] == modal_app._STAGE0_HF_WORKER
        assert kwargs["check"] is True
        req = json.loads(input)
        calls.append((req, timeout))
        if req["operation"] == "metadata":
            assert req["io_timeout_s"] == 15 and timeout <= 15
            result = {"revision": req["revision"] or "a" * 40, "license": "MIT"}
        else:
            assert req["io_timeout_s"] == 60 and 0 < timeout <= 300
            path = Path(req["local_dir"]) / "weight.part"
            path.write_bytes(payload(req["filename"]))
            result = {"path": str(path)}
        return SimpleNamespace(stdout=json.dumps(result))

    monkeypatch.setattr(modal_app.subprocess, "run", fake_run)
    rife_json = json.dumps({
        **modal_app.RIFE_V425_DEFAULT_MODEL,
        "sha256": hashlib.sha256(payload("flownet.pkl")).hexdigest(),
    })
    args = {"sync_depth3d": False, "rife_model": rife_json}

    # .local() writes to the configured filesystem without making a Volume RPC.
    cold = modal_app.stage0_sync_weights.local(**args)
    assert cold["downloaded"] == ["dit", "vae", "span_2x", "vfi:rife_v4_25"]
    assert [req["operation"] for req, _ in calls].count("metadata") == 3
    assert [req["operation"] for req, _ in calls].count("download") == 4
    assert commits == []
    calls.clear()
    with monkeypatch.context() as warm:
        def forbid(*_args: object, **_kwargs: object) -> None:
            pytest.fail("La cache verificada no hace consultas de red.")

        warm.setattr(modal_app.subprocess, "run", forbid)
        result = modal_app.stage0_sync_weights.local(**args)
    assert result["downloaded"] == []
    assert len(result["skipped"]) == 4

    # A legacy copy with the right digest is adopted without a network request.
    span = Path(cold["weights"]["span_2x"])
    span.with_name(span.name + ".verified").unlink()
    assert modal_app.stage0_sync_weights.local(**args)["downloaded"] == []
    assert calls == []

    # Same-size corruption must invalidate the marker even with the original timestamp.
    original = span.stat()
    span.write_bytes(b"X" * original.st_size)
    import os
    os.utime(span, ns=(original.st_atime_ns, original.st_mtime_ns))
    monkeypatch.setattr(modal_app.modal, "is_local", lambda: False)
    recovered = modal_app.stage0_sync_weights.local(**args)
    assert recovered["downloaded"] == ["span_2x"]
    assert span.read_bytes() == payload(span.name)
    assert [req["operation"] for req, _ in calls] == ["metadata", "download"]
    assert commits == ["commit"]


def test_stage0_hf_timeout_aborts_instead_of_retrying(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: list[float] = []

    def time_out(cmd: list[str], *, timeout: float, **_kwargs: object) -> None:
        attempts.append(timeout)
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(modal_app.subprocess, "run", time_out)
    with pytest.raises(RuntimeError, match="excedio el limite"):
        modal_app._run_stage0_hf("download", timeout_s=0.25)
    assert attempts == [0.25]


def test_canary_timeout_480() -> None:
    import ast

    tree = ast.parse(inspect.getsource(modal_app))
    canary = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "canary_129f")
    config = {kw.arg: kw.value for kw in canary.decorator_list[0].keywords}
    assert ast.literal_eval(config["timeout"]) == 480
    assert ast.literal_eval(config["scaledown_window"]) == 5


def test_trace_vae_tiles_and_phase_done_logs(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify live tile 1/4..4/4 progress logging on ComfySeedVR2Session._trace_vae_tiles."""
    import torch

    session = modal_app.ComfySeedVR2Session(lock=load_versions_lock())

    class _FakeRoot:
        def slicing_encode(self, tile: torch.Tensor) -> torch.Tensor:
            return tile

    session.vae = SimpleNamespace(first_stage_model=_FakeRoot())
    with session._trace_vae_tiles("encode", total_tiles=4):
        for _ in range(4):
            session.vae.first_stage_model.slicing_encode(torch.zeros((1, 3, 29, 8, 8)))

    captured = capsys.readouterr().out
    for idx in range(1, 5):
        assert f"[VAEEncode] tile {idx}/4 start" in captured
        assert f"[VAEEncode] tile {idx}/4 done" in captured


def test_modal_app_production_invariants_audit() -> None:
    """Strict audit: zero /work|/cache in build-time, scaledown_window=5, zero inference_mode, zero -tune uhq, eager default."""
    import ast

    repo_root = Path(__file__).resolve().parents[1]
    modal_src = inspect.getsource(modal_app)
    tree = ast.parse(modal_src)

    # 1. Every @app.function and @app.cls MUST declare scaledown_window=5
    decorated_nodes = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.decorator_list
    ]
    modal_entrypoints = []
    for node in decorated_nodes:
        for dec in node.decorator_list:
            if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr in {"function", "cls"}:
                modal_entrypoints.append((node.name, dec))
                kws = {kw.arg: kw.value for kw in dec.keywords if kw.arg}
                assert "scaledown_window" in kws, f"{node.name} carece de scaledown_window"
                assert ast.literal_eval(kws["scaledown_window"]) == 5, (
                    f"{node.name} debe usar scaledown_window=5"
                )
    assert any(name == "gpu_preflight_smoke_test" for name, _ in modal_entrypoints)
    assert any(name == "stage0_sync_weights" for name, _ in modal_entrypoints)

    # 2. stage0_sync_weights CLI signature must accept str | None for depth3d_models and rife_model
    stage0_fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "stage0_sync_weights"
    )
    ann_by_arg = {a.arg: ast.unparse(a.annotation) for a in stage0_fn.args.args if a.annotation is not None}
    assert ann_by_arg.get("depth3d_models") == "str | None"
    assert ann_by_arg.get("rife_model") == "str | None"

    # 3. Build-time image builders never write to /work or /cache and attach BLACKWELL_ENV at the end
    assert not modal_app.path_targets_volume_mount(modal_app.APP_CODE_DIR)
    assert not modal_app.path_targets_volume_mount(modal_app.COMFYUI_DIR)
    for val in modal_app.BUILD_SCRATCH_ENV.values():
        assert not modal_app.path_targets_volume_mount(val)
    build_gpu_src = inspect.getsource(modal_app._build_blackwell_image)
    assert "_attach_core_and_lockfile(base, lock_source, runtime_env=BLACKWELL_ENV)" in build_gpu_src
    assert "/work" not in build_gpu_src
    assert "/cache" not in build_gpu_src

    # 4. Default vae_accel_mode is strictly "eager"
    assert modal_app.DEFAULT_VAE_ACCEL_MODE == "eager"
    from apps.api.main import BatchEstimateRequest

    assert BatchEstimateRequest().vae_accel_mode == "eager"

    # 5. Zero -tune uhq in Stage 2 or Stage 3 NVENC commands
    s2 = " ".join(modal_app.build_stage2_nvenc_cmd("out.mp4", width=1800, height=1200, fps=NTSC_2997))
    s3 = " ".join(modal_app.build_stage3_master_nvenc_cmd("concat.txt", "master.mp4", fps=NTSC_2997))
    assert "-tune uhq" not in s2
    assert "-tune uhq" not in s3

    # 6. Zero @torch.inference_mode() or torch.inference_mode() AST usage across core/ and apps/
    for folder in ("core", "apps"):
        for py_file in (repo_root / folder).rglob("*.py"):
            py_tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(py_tree):
                if isinstance(node, ast.Attribute) and node.attr == "inference_mode":
                    raise AssertionError(f"Prohibido torch.inference_mode en {py_file}")
                if isinstance(node, ast.Name) and node.id == "inference_mode":
                    raise AssertionError(f"Prohibido inference_mode en {py_file}")


def test_stage1_prepare_chunks_memory_retries_and_per_segment_temp_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """stage1_prepare_chunks enforces memory >= 16384, retries == 0, /work staging (no /tmp), and immediate temp cleanup."""
    import ast
    from typing import Any

    # 1. Verify decorator configuration on stage1_prepare_chunks via constants + AST
    assert modal_app.STAGE1_CPU_MEMORY_MIB >= 16384
    assert modal_app.STAGE1_CPU_RETRIES == 0

    src_path = Path(__file__).resolve().parents[1] / "core" / "vsr_cloud" / "modal_app.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    stage1_fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "stage1_prepare_chunks"
    )
    app_fn_dec = stage1_fn.decorator_list[0]
    assert isinstance(app_fn_dec, ast.Call)
    kw_map = {kw.arg: ast.unparse(kw.value) for kw in app_fn_dec.keywords if kw.arg}
    assert kw_map.get("memory") in {"STAGE1_CPU_MEMORY_MIB", "16384"}
    assert kw_map.get("retries") in {"STAGE1_CPU_RETRIES", "0"}

    # 2. Simulate running stage1_prepare_chunks on a 3-segment song (1300 frames) and verify:
    #    - ZERO /tmp temp files created
    #    - At most 1 temp file alive at any moment and cleaned immediately after each segment
    #    - Even on a segment failure, its .tmp file is immediately deleted by finally
    work_root = tmp_path / "work_mount"
    work_root.mkdir()
    src_video = work_root / "inputs" / "concert.mkv"
    src_video.parent.mkdir(parents=True)
    src_video.write_bytes(b"FAKE_MKV_HEADER")

    monkeypatch.setattr(modal_app, "WORK_MOUNT", str(work_root))
    monkeypatch.setattr(modal_app, "work_vol", SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(
        modal_app,
        "probe_video_stream_metadata",
        lambda _p: {"sar": "8:9", "dar": "4:3"},
    )
    monkeypatch.setattr(
        modal_app,
        "classify_video_routing",
        lambda *_a, **kw: SimpleNamespace(
            per_chunk_scale={seg_i: "2.5x" for seg_i, _, _ in kw.get("chunk_useful_ranges", [])},
            to_dict=lambda: {"routing_mode": "fixed_2_5x"},
        ),
    )

    tmp_outputs_seen: list[Path] = []

    def _fake_run(cmd: list[str], **_kw: Any) -> Any:
        out_path = Path(cmd[-1])
        tmp_outputs_seen.append(out_path)
        # Never stage in /tmp (counts against container RAM on Modal)
        assert not str(out_path).replace("\\", "/").startswith("/tmp/")
        # At most 1 active .tmp file across work_root at any point
        active_tmps = list(work_root.rglob("*.tmp"))
        assert len(active_tmps) == 0, f"Leaked temp files before creating {out_path}: {active_tmps}"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"SEGMENT_DATA")
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr(modal_app.subprocess, "run", _fake_run)

    manifest = modal_app.stage1_prepare_chunks.local(
        job_id="job_stream_ok",
        input_relpath="inputs/concert.mkv",
        total_frames=1300,
        fps_num=30000,
        fps_den=1001,
        vsr_routing_mode="fixed_2_5x",
    )
    assert manifest["chunk_count"] == 3
    assert len(tmp_outputs_seen) == 4  # 1 audio + 3 segments
    assert list(work_root.rglob("*.tmp")) == []
    assert (work_root / "job_stream_ok" / "audio_48k_f32.wav").is_file()
    for idx in range(3):
        assert (work_root / "job_stream_ok" / "segments" / f"seg_{idx:04d}.mkv").is_file()

    # 3. Inject failure on segment 1: verify partial .tmp is immediately deleted by finally
    call_idx = 0

    def _failing_run(cmd: list[str], **_kw: Any) -> Any:
        nonlocal call_idx
        call_idx += 1
        out_path = Path(cmd[-1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"PARTIAL_DATA")
        if call_idx == 3:  # audio (1), seg_0000 (2), seg_0001 (3 -> fail)
            return SimpleNamespace(returncode=1, stderr="simulated ffmpeg error", stdout="")
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr(modal_app.subprocess, "run", _failing_run)
    with pytest.raises(RuntimeError, match="seg_0001.mkv"):
        modal_app.stage1_prepare_chunks.local(
            job_id="job_stream_fail",
            input_relpath="inputs/concert.mkv",
            total_frames=1300,
            fps_num=30000,
            fps_den=1001,
            vsr_routing_mode="fixed_2_5x",
        )
    assert list((work_root / "job_stream_fail").rglob("*.tmp")) == []


def test_seedvr2_worker_sd_720x480_resolves_1800x1200_and_inductor_isolated_in_tmp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SeedVR2Worker on SD 720x480 ALWAYS resolves target=(1800,1200), work=(1800,1200) in 2.5x and
    work=(1440,960)->(1800,1200) in 2.0x (never 720x480 or 576x384), and Inductor cache is in /tmp."""
    import json

    from core.vsr_cloud.adaptive_router import (
        enforce_vsr_target_resolution,
        resolve_vsr_target_resolution,
        resolve_work_geometry_for_scale,
    )

    # 1. Inductor/Triton cache env must point strictly to /tmp (never /work/.inductor_cache)
    assert modal_app.BLACKWELL_ENV["TORCHINDUCTOR_CACHE_DIR"].startswith("/tmp/")
    assert modal_app.BLACKWELL_ENV["TRITON_CACHE_DIR"].startswith("/tmp/")
    assert "/work/.inductor_cache" not in modal_app.BLACKWELL_ENV["TORCHINDUCTOR_CACHE_DIR"]
    assert "/work/.triton_cache" not in modal_app.BLACKWELL_ENV["TRITON_CACHE_DIR"]

    # 2. Target resolution & defensive SD guard
    assert resolve_vsr_target_resolution(720, 480) == (1800, 1200)
    assert enforce_vsr_target_resolution(720, 480, src_w=720, src_h=480, scale_tier="2.5x") == (1800, 1200)
    assert enforce_vsr_target_resolution(720, 480, src_w=720, src_h=480, scale_tier="2.0x") == (1800, 1200)

    geom_25 = resolve_work_geometry_for_scale("2.5x", output_h=1200, output_w=1800)
    assert (geom_25["work_w"], geom_25["work_h"]) == (1800, 1200)
    assert geom_25["tile_hw"] == (640, 960)

    geom_20 = resolve_work_geometry_for_scale("2.0x", output_h=1200, output_w=1800)
    assert (geom_20["work_w"], geom_20["work_h"]) == (1440, 960)
    assert (geom_20["output_w"], geom_20["output_h"]) == (1800, 1200)
    assert geom_20["tile_hw"] == (512, 752)

    # 3. Exercise SeedVR2Worker.process_segment logic directly when caller passes buggy width=720, height=480
    work_root = tmp_path / "work"
    job_dir = work_root / "job_sd_guard"
    seg_dir = job_dir / "segments"
    seg_dir.mkdir(parents=True)
    seg_mkv = seg_dir / "seg_0000.mkv"
    seg_mkv.write_bytes(b"FAKE_SD_MKV")
    manifest = {
        "job_id": "job_sd_guard",
        "fps": "30000/1001",
        "source_width": 720,
        "source_height": 480,
        "sar": "8:9",
        "dar": "4:3",
        "vsr_routing_mode": "adaptive_2x_2_5x",
        "chunks": [
            {
                "segment_index": 0,
                "mkv_filename": "seg_0000.mkv",
                "useful_start": 0,
                "useful_end": 600,
                "read_start": 0,
                "read_end": 600,
                "trim_left": 0,
                "trim_right": 0,
                "work_scale": "2.0x",
            }
        ],
    }
    (job_dir / "stage1_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    seen_calls: list[dict[str, object]] = []

    def _capture_infer(_session: object, **kwargs: object) -> dict[str, object]:
        seen_calls.append(dict(kwargs))
        scale = str(kwargs.get("work_scale_override") or "2.5x")
        g = resolve_work_geometry_for_scale(
            scale, output_h=int(kwargs["target_h"]), output_w=int(kwargs["target_w"])  # type: ignore[arg-type]
        )
        return {
            "work_resolution": f"{g['work_w']}x{g['work_h']}",
            "output_resolution": f"{kwargs['target_w']}x{kwargs['target_h']}",
            "effective_scale_mode": scale,
            "verified_frames": 600,
        }

    monkeypatch.setattr(modal_app, "WORK_MOUNT", str(work_root))
    monkeypatch.setattr(modal_app, "work_vol", SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(modal_app, "run_seedvr2_video_inference", _capture_infer)

    worker = SimpleNamespace(
        lock=load_versions_lock(),
        session=SimpleNamespace(vae_accelerator=None),
        nvcodec_probe=None,
    )
    raw_process_segment = modal_app.SeedVR2Worker._get_partial_functions()["process_segment"]._get_raw_f()
    res_20 = raw_process_segment(
        worker,
        job_id="job_sd_guard",
        segment_index=0,
        width=720,
        height=480,
        vsr_routing_mode="adaptive_2x_2_5x",
    )
    assert seen_calls[-1]["target_w"] == 1800
    assert seen_calls[-1]["target_h"] == 1200
    assert res_20["work_resolution"] == "1440x960"
    assert res_20["output_resolution"] == "1800x1200"

    # Also verify 2.5x on SD 720x480 resolves work=1800x1200 -> output=1800x1200
    manifest["chunks"][0]["work_scale"] = "2.5x"
    (job_dir / "stage1_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    res_25 = raw_process_segment(
        worker,
        job_id="job_sd_guard",
        segment_index=0,
        width=720,
        height=480,
        vsr_routing_mode="fixed_2_5x",
    )
    assert seen_calls[-1]["target_w"] == 1800
    assert seen_calls[-1]["target_h"] == 1200
    assert res_25["work_resolution"] == "1800x1200"
    assert res_25["output_resolution"] == "1800x1200"


def test_seedvr2_worker_memory_no_snapshot_retries_zero_and_rate_card() -> None:
    """SeedVR2Worker must enforce memory>=40960, enable_memory_snapshot=False, retries==0, and 40 GiB FinOps."""
    import ast

    from core.vsr_cloud.rate_card import WorkerResourceSpec

    tree = ast.parse(inspect.getsource(modal_app))
    worker_cls_node = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SeedVR2Worker"
    )
    assert len(worker_cls_node.decorator_list) == 1
    dec = worker_cls_node.decorator_list[0]
    assert isinstance(dec, ast.Call)
    kw = {
        k.arg: ast.literal_eval(k.value)
        for k in dec.keywords
        if k.arg in {"memory", "enable_memory_snapshot", "retries"}
    }
    assert isinstance(kw["memory"], int) and kw["memory"] >= 40960
    assert kw["enable_memory_snapshot"] is False
    assert kw["retries"] == 0

    # No @modal.enter(snap=True) anywhere in SeedVR2Worker (illegal when enable_memory_snapshot=False)
    for item in worker_cls_node.body:
        if isinstance(item, ast.FunctionDef):
            for d in item.decorator_list:
                if isinstance(d, ast.Call):
                    for k in d.keywords:
                        if k.arg == "snap":
                            assert ast.literal_eval(k.value) is False

    # Every GPU @app.function in modal_app.py must also keep enable_memory_snapshot=False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            for d in node.decorator_list:
                if isinstance(d, ast.Call):
                    d_kw = {k.arg: k.value for k in d.keywords if k.arg}
                    if "gpu" in d_kw:
                        assert "enable_memory_snapshot" in d_kw, (
                            f"GPU fn {node.name} must explicitly disable snapshot"
                        )
                        assert ast.literal_eval(d_kw["enable_memory_snapshot"]) is False

    # FinOps RateCard WorkerResourceSpec must reflect exact 40 GiB RAM allocation
    spec = WorkerResourceSpec()
    assert spec.memory_mib_request == 40960
    assert spec.memory_mib_limit == 40960
    assert spec.billable_memory_gib == pytest.approx(40.0)


def test_seedvr2_worker_logs_and_propagates_custom_profile_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Custom profile (e.g. REMASTERPRINCIPAL) overrides and explicit label must propagate in SeedVR2Worker."""
    import json

    label = modal_app.format_cinema_finish_log_label(
        "Cine Orgánico + Grano 35mm",
        {"filmic_contrast": 1.16, "grain_strength_luma": 0.015, "intelligence_level": "span_ultra"},
        "REMASTERPRINCIPAL",
    )
    assert label == "cinema_finish='REMASTERPRINCIPAL' (base='Cine Orgánico + Grano 35mm', overrides=3)"

    work_root = tmp_path / "work"
    job_dir = work_root / "job_custom_prof"
    seg_dir = job_dir / "segments"
    seg_dir.mkdir(parents=True)
    (seg_dir / "seg_0000.mkv").write_bytes(b"fake-mkv")
    manifest = {
        "fps": "30000/1001",
        "sar": "1:1",
        "dar": "3:2",
        "source_width": 720,
        "source_height": 480,
        "chunks": [
            {
                "segment_index": 0,
                "mkv_filename": "seg_0000.mkv",
                "useful_start": 0,
                "useful_end": 600,
                "read_start": 0,
                "read_end": 600,
                "trim_left": 0,
                "trim_right": 0,
                "work_scale": "2.5x",
            }
        ],
    }
    (job_dir / "stage1_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    captured: list[dict[str, object]] = []

    def _capture_infer(_session: object, **kwargs: object) -> dict[str, object]:
        captured.append(dict(kwargs))
        return {
            "verified_frames": 600,
            "cinema_finish_profile_name": kwargs.get("cinema_finish_profile_name"),
        }

    monkeypatch.setattr(modal_app, "WORK_MOUNT", str(work_root))
    monkeypatch.setattr(modal_app, "work_vol", SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(modal_app, "run_seedvr2_video_inference", _capture_infer)

    worker = SimpleNamespace(
        lock=load_versions_lock(),
        session=SimpleNamespace(vae_accelerator=None),
        nvcodec_probe=None,
    )
    raw_process_segment = modal_app.SeedVR2Worker._get_partial_functions()["process_segment"]._get_raw_f()
    overrides = {
        "filmic_contrast": 1.16,
        "grain_strength_luma": 0.015,
        "intelligence_level": "span_ultra",
    }
    res = raw_process_segment(
        worker,
        job_id="job_custom_prof",
        segment_index=0,
        width=1800,
        height=1200,
        cinema_finish_preset="Cine Orgánico + Grano 35mm",
        cinema_finish_overrides=overrides,
        cinema_finish_profile_name="REMASTERPRINCIPAL",
    )

    out = capsys.readouterr().out
    assert "cinema_finish='REMASTERPRINCIPAL' (base='Cine Orgánico + Grano 35mm', overrides=3)" in out
    assert captured[-1]["cinema_finish_preset"] == "Cine Orgánico + Grano 35mm"
    assert captured[-1]["cinema_finish_overrides"] == overrides
    assert captured[-1]["cinema_finish_profile_name"] == "REMASTERPRINCIPAL"
    assert res["cinema_finish_profile_name"] == "REMASTERPRINCIPAL"


def test_stage2_rife_2x_exact_frame_counts_seg0000_middle_and_short_tail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduce seg_0000 (left_overlap=0, 609f -> 1200f @ RIFE 2x), middle (617f -> 1200f), and short tail (29f -> 36f)."""
    from core.color_and_vfi.vfi_rife import (
        PracticalRifeV425Engine,
        VfiDecisionRecord,
        VfiFourSignalDetector,
    )
    from core.vsr_cloud.zero_copy_io import Lane3EncodeReport

    # 1. Stage 1 command must re-stamp monotonic CFR timestamps AFTER tpad and use passthrough mode
    chunks_7818 = plan_stage1_chunks(total_frames=7818)
    seg0_chunk = chunks_7818[0]
    seg1_chunk = chunks_7818[1]
    seg13_chunk = chunks_7818[-1]
    assert (seg0_chunk.useful_count, seg0_chunk.prepend_repeat, seg0_chunk.trim_left, seg0_chunk.trim_right) == (
        600,
        4,
        4,
        9,
    )
    assert (seg1_chunk.total_model_frames, seg1_chunk.trim_left, seg1_chunk.trim_right) == (617, 8, 9)
    assert (seg13_chunk.total_model_frames, seg13_chunk.useful_count, seg13_chunk.trim_left, seg13_chunk.trim_right) == (
        29,
        18,
        8,
        3,
    )
    seg0_cmd = modal_app.build_stage1_segment_mkv_cmd("in.mp4", "seg_0000.mkv", seg0_chunk, fps=NTSC_2997)
    vf_idx = seg0_cmd.index("-vf") + 1
    assert "tpad=start=4:start_mode=clone:stop=1:stop_mode=clone,setpts=N/(30000/1001)/TB" in seg0_cmd[vf_idx]
    assert "-fps_mode" in seg0_cmd and seg0_cmd[seg0_cmd.index("-fps_mode") + 1] == "passthrough"

    # 2. resolve_effective_trim_bounds reconciles seg_0000 missing prepend_repeat=4 without masking middle-segment corruption
    assert modal_app.resolve_effective_trim_bounds(
        609, trim_left=4, trim_right=9, expected_useful_frames=600, prepend_repeat=4, frame_index_offset=0
    ) == (0, 9)
    assert modal_app.resolve_effective_trim_bounds(
        609, trim_left=0, trim_right=9, expected_useful_frames=600, prepend_repeat=0, frame_index_offset=0
    ) == (0, 9)
    assert modal_app.resolve_effective_trim_bounds(
        613, trim_left=4, trim_right=9, expected_useful_frames=600, prepend_repeat=4, frame_index_offset=0
    ) == (4, 9)
    assert modal_app.resolve_effective_trim_bounds(
        617, trim_left=8, trim_right=9, expected_useful_frames=600, prepend_repeat=0, frame_index_offset=600
    ) == (8, 9)
    assert modal_app.resolve_effective_trim_bounds(
        29, trim_left=8, trim_right=3, expected_useful_frames=18, prepend_repeat=0, frame_index_offset=7800
    ) == (8, 3)

    # Speed up CPU pair detection & midpoint math while keeping the full Oklab -> SmartCinema -> RIFE streaming state machine intact
    monkeypatch.setattr(
        VfiFourSignalDetector,
        "classify_pair",
        lambda _self, _f0, _f1, *, frame_idx=0: VfiDecisionRecord(
            frame_idx=int(frame_idx),
            decision="INTERPOLATE",
            delta_luma=0.0,
            mad=0.01,
            hist_diff=0.01,
            motion_px=0.5,
            scale=1.0,
        ),
    )
    monkeypatch.setattr(
        PracticalRifeV425Engine,
        "_infer_midpoints_batch",
        lambda _self, f0, f1, *, scale=1.0: (0.5 * (f0 + f1)).clamp(0.0, 1.0),
    )

    emitted_counts: list[int] = []

    def _counting_lane3(batches, *, output_path: Path, **_kwargs: object) -> Lane3EncodeReport:
        total = sum(int(batch.packed.shape[0]) for batch in batches)
        emitted_counts.append(total)
        output_path.write_bytes(b"mock-stage2-mp4")
        return Lane3EncodeReport(
            nvcodec_zero_copy_active=False,
            encoder_backend="counting_mock",
            frames_encoded=total,
            nvenc_s=0.01,
            commit_s=0.0,
        )

    monkeypatch.setattr(modal_app, "encode_p010_batches_lane3", _counting_lane3)

    # 3. Verify _stream_stage2_nvenc across seg_0000 (left_overlap=0, 609f), middle (617f), and short tail (29f)
    cases = [
        # (label, n_in, trim_left, trim_right, use_right_overlap, core_frames, enable_rife, finish_preset)
        ("seg0_rife_finish", 609, 0, 9, True, 600, True, "Cine Orgánico + Grano 35mm"),
        ("seg0_rife_bypass", 609, 0, 9, True, 600, True, "Archival Puro (Bypass 100%)"),
        ("seg0_no_rife", 609, 0, 9, True, 600, False, "Cine Orgánico + Grano 35mm"),
        ("seg1_mid_rife", 617, 8, 9, True, 600, True, "Cine Orgánico + Grano 35mm"),
        ("seg1_mid_no_rife", 617, 8, 9, True, 600, False, "Cine Orgánico + Grano 35mm"),
        ("seg13_tail_rife", 29, 8, 3, False, 18, True, "Cine Orgánico + Grano 35mm"),
        ("seg13_tail_no_rife", 29, 8, 3, False, 18, False, "Cine Orgánico + Grano 35mm"),
    ]
    for label, n_in, t_left, t_right, right_ov, core_f, en_rife, preset in cases:
        emitted_counts.clear()
        rest = torch.full((n_in, 16, 16, 3), 0.35, dtype=torch.float16)
        ref = torch.full((n_in, 16, 16, 3), 0.35, dtype=torch.float16)
        out_p = tmp_path / f"{label}.mp4"
        ov = (
            None
            if "Bypass" in preset
            else {"intelligence_level": "analytic_v1" if n_in <= 32 else "off"}
        )
        report = modal_app._stream_stage2_nvenc(
            out_p,
            rest,
            ref,
            fps=NTSC_2997,
            trim_left=t_left,
            trim_right=t_right,
            cinema_finish_preset=preset,
            cinema_finish_overrides=ov,
            enable_rife=en_rife,
            use_rife_right_overlap=right_ov,
        )
        expected_out = core_f * 2 if en_rife else core_f
        assert report.frames_encoded == expected_out, f"{label}: got {report.frames_encoded}, expected {expected_out}"
        assert emitted_counts == [expected_out], f"{label}: emitted={emitted_counts}, expected [{expected_out}]"

    # 4. End-to-end run_seedvr2_video_inference reproducing exact real-batch seg_0000 (n_in=609, trim_left=4, trim_right=9, RIFE 2x -> 1200)
    class _FastDummyBackend:
        sm_arch = "sm_120"
        vae_accelerator = None
        trt_vae_decoder = None
        nvcodec_probe = None

        def preprocess(self, x: torch.Tensor) -> torch.Tensor:
            return x

        def vae_encode_tiled(self, pre: torch.Tensor, _tiles: list[TileBox], **_kw: object) -> torch.Tensor:
            lat_t = (int(pre.shape[0]) - 1) // 4 + 1
            self._saved = pre
            return pre[:lat_t].permute(3, 0, 1, 2).unsqueeze(0).float()

        def dit_sample_window(self, lat: torch.Tensor, *, seed: int) -> torch.Tensor:
            _ = seed
            return lat

        def vae_decode_tiled(self, _lat: torch.Tensor, _tiles: list[TileBox], **_kw: object) -> torch.Tensor:
            return self._saved.float()

    fake_609 = torch.full((609, 16, 16, 3), 0.35, dtype=torch.float16)
    # Give slight spatial variation so verify_visual_sanity_gate passes (std >= 0.004)
    fake_609[:, :8, :, :] = 0.20
    fake_609[:, 8:, :, :] = 0.55

    monkeypatch.setattr(
        modal_app,
        "decode_and_prescale_video",
        lambda *_a, **_kw: (fake_609.clone(), fake_609.clone(), (0, 0)),
    )
    monkeypatch.setattr(
        modal_app,
        "count_video_packets",
        lambda _p: emitted_counts[-1],
    )
    emitted_counts.clear()
    out_seg0 = tmp_path / "seg_0000_real_case.mp4"
    tel = run_seedvr2_video_inference(
        _FastDummyBackend(),
        video_path=tmp_path / "seg_0000.mkv",
        output_stage2_path=out_seg0,
        target_h=16,
        target_w=16,
        fps=NTSC_2997,
        trim_left=4,
        trim_right=9,
        prepend_repeat=4,
        expected_useful_frames=600,
        frame_index_offset=0,
        device="cpu",
        cinema_finish_preset="Cine Orgánico + Grano 35mm",
        cinema_finish_overrides={"intelligence_level": "off"},
        enable_rife=True,
        use_rife_right_overlap=True,
    )
    assert tel["verified_frames"] == 1200
    assert emitted_counts[-1] == 1200


def test_stage3_cpu_seal_copies_to_tmp_concats_single_master_video_without_reencode(
    tmp_path: Path,
) -> None:
    """stage3_cpu_seal uses CPU image, copies segments to /tmp, concats via -c copy into ONE master_video.mp4."""
    assert hasattr(modal_app, "stage3_cpu_seal")
    copy_cmd = modal_app.build_stage3_concat_copy_cmd("list.txt", "master_video.mp4", dar="4:3")
    cmd_str = " ".join(copy_cmd)
    assert "-f concat -safe 0 -i list.txt" in cmd_str
    assert "-c copy" in cmd_str
    assert "+write_colr+faststart" in cmd_str
    assert "hevc_nvenc" not in cmd_str

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg/ffprobe unavailable")

    work_mount = tmp_path / "work"
    tmp_root = tmp_path / "local_tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    job_id = "bat_stage3_cpu_test"
    seg_dir = work_mount / job_id / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    seg_paths: list[Path] = []
    for idx, color in enumerate(("0x203050", "0x304060")):
        seg_p = seg_dir / f"seg_{idx:04d}.mp4"
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color=c={color}:s=160x120:r=30000/1001",
                "-frames:v",
                "10",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(seg_p),
            ],
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr.decode(errors="replace")
        seg_paths.append(seg_p)

    concat_list = work_mount / job_id / "stage3_concat.txt"
    concat_list.write_text(
        "".join(f"file '{p.as_posix()}'\n" for p in seg_paths),
        encoding="utf-8",
    )

    commits: list[bool] = []
    res = modal_app._execute_stage3_seal(
        job_id=job_id,
        concat_list_path=concat_list,
        fps=NTSC_2997,
        sar="1:1",
        dar="4:3",
        seal_lane="stage3_cpu_seal",
        work_mount=work_mount,
        tmp_root=tmp_root,
        vol_commit_cb=lambda: commits.append(True),
    )

    assert res["status"] == "ok"
    assert res["seal_lane"] == "stage3_cpu_seal"
    assert res["copy_mode"] is True
    assert res["segments_copied"] == 2
    assert res["master_video_relpath"] == f"{job_id}/master_video.mp4"
    assert res["master_mp4_relpath"] == f"{job_id}/master_video.mp4"
    assert commits == [True]

    out_video = work_mount / job_id / "master_video.mp4"
    assert out_video.is_file()
    assert out_video.stat().st_size > 0
    # Must NOT write duplicate MKV/MP4 deliverables in cloud masters/
    assert not (work_mount / job_id / "masters").exists()
    assert modal_app.count_video_packets(out_video) == 20
    # Local /tmp scratch dir must be cleaned up
    assert list(tmp_root.iterdir()) == []


def test_adaptive_router_multi_segment_avoids_contagion_and_routes_fast_dark_to_2x() -> None:
    """Multi-segment concert with non-aligned cuts routes wide/dark/fast chunks to 2.0x while keeping faces 2.5x."""
    import numpy as np

    from core.vsr_cloud.adaptive_router import analyze_proxy_frames

    rng = np.random.default_rng(77)
    h, w = 240, 320

    # Chunk 0 [0, 60): dark wide stage (2.0x) with internal cut at frame 30
    dark_a = np.full((30, h, w, 3), 18, dtype=np.uint8)
    dark_b = np.full((30, h, w, 3), 42, dtype=np.uint8)
    # Chunk 1 [60, 120): fast moving wide shot (high inter-frame motion, no face -> 2.0x) with cut at 90
    fast_frames = []
    for i in range(60):
        frame = np.full((h, w, 3), 35, dtype=np.uint8)
        x0 = (i * 25) % (w - 80)
        frame[:, x0 : x0 + 80, :] = 190
        fast_frames.append(frame)
    fast_block = np.stack(fast_frames, axis=0)
    # Chunk 2 [120, 180): closeup face shot [125, 165) -> 2.5x, surrounded by dark shots crossing boundaries 120 & 180
    face_frame = rng.integers(60, 220, size=(h, w, 3), dtype=np.uint8)
    face_frame[40:180, 90:230, 0] = 205
    face_frame[40:180, 90:230, 1] = 148
    face_frame[40:180, 90:230, 2] = 118
    face_frame[80:95, 115:145, :] = 40
    face_frame[80:95, 175:205, :] = 40
    face_block = np.concatenate(
        [
            np.full((5, h, w, 3), 20, dtype=np.uint8),
            np.stack([face_frame for _ in range(40)], axis=0),
            np.full((15, h, w, 3), 20, dtype=np.uint8),
        ],
        axis=0,
    )
    # Chunk 3 [180, 240): wide dark shots (cuts at 210 -> internal cut present; boundary 180 is inside dark shot)
    dark_c = np.full((30, h, w, 3), 20, dtype=np.uint8)
    dark_d = np.full((30, h, w, 3), 46, dtype=np.uint8)

    proxy = np.concatenate([dark_a, dark_b, fast_block, face_block, dark_c, dark_d], axis=0)
    plan = analyze_proxy_frames(
        proxy,
        routing_mode="adaptive_2x_2_5x",
        chunk_useful_ranges=[(0, 0, 60), (1, 60, 120), (2, 120, 180), (3, 180, 240)],
    )

    assert plan.per_chunk_scale[0] == "2.0x"
    assert plan.per_chunk_scale[1] == "2.0x"
    assert plan.per_chunk_scale[2] == "2.5x"
    assert plan.per_chunk_scale[3] == "2.0x"
    assert plan.ratio_2_0x == pytest.approx(0.75, abs=1e-3)


def test_eager_vae_mode_skips_compiled_submodule_overhead() -> None:
    """In eager mode, _run_vae_with_oom_fallback bypasses accelerate_comfy_vae (zero 29-submodule compile)."""
    import contextlib
    import types

    from core.vsr_cloud.vae_accelerator import VaeSiliconAccelerator

    session = modal_app.ComfySeedVR2Session(vae_accel_mode="eager")
    session.vae_accelerator = VaeSiliconAccelerator(mode="eager")
    session.vae_mod = types.SimpleNamespace(
        _fp16_accumulate_wanted=lambda _x: False,
        _offload_caches_for=lambda _n: True,
        SEEDVR2_MAX_SLICE_LATENTS=8,
        SEEDVR2_VAE_CACHE_QUANT_BYTES=0,
    )
    session.vae = types.SimpleNamespace(output_device=torch.device("cpu"))
    session.mm = types.SimpleNamespace(intermediate_device=lambda: torch.device("cpu"))

    compile_called: list[bool] = []

    @contextlib.contextmanager
    def _forbid_compile(*_a: object, **_kw: object):
        compile_called.append(True)
        raise AssertionError("eager mode must NEVER call accelerate_comfy_vae")
        yield  # pragma: no cover

    session.vae_accelerator.accelerate_comfy_vae = _forbid_compile  # type: ignore[method-assign]
    out = session._run_vae_with_oom_fallback(
        lambda: "native_eager_ok",
        fp16_conv=True,
        max_slice=8,
        phase="decode",
        tile_hw=(640, 960),
    )
    assert out == "native_eager_ok"
    assert compile_called == []



