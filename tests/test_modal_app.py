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
    plan_dit_passes,
    plan_stage1_chunks,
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
    # Ensure .pt tensor loading was eliminated completely in Milestone 1.3
    assert "torch.load(" not in inspect.getsource(modal_app)
    assert "git fetch --depth 1 origin" in inspect.getsource(modal_app)
    assert "memory=(16384, 32768)" in inspect.getsource(modal_app)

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


def test_configure_vae_phase_silicon_guards_and_cache_symlinks(tmp_path: Path) -> None:
    """Verify silicon guards, sm_120 vs sm_100 slice/fp16 rules, try/finally restore, and symlinks."""
    sm_code = apply_blackwell_silicon_guards()
    assert sm_code.startswith("sm_")
    assert torch.is_grad_enabled() is False
    assert torch.backends.cudnn.benchmark is False

    assert resolve_vae_slice_latents("sm_120") == 8
    assert resolve_vae_slice_latents("sm_100") == 12

    fake_vae_mod = SimpleNamespace(_fp16_accumulate_wanted=False, _offload_caches_for=True)
    fake_mm = SimpleNamespace(intermediate_device=lambda: torch.device("cpu"))
    fake_vae_obj = SimpleNamespace(output_device=torch.device("cpu"))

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
        assert fake_vae_mod._fp16_accumulate_wanted is True
        assert fake_vae_mod._offload_caches_for is False

    assert fake_vae_mod._fp16_accumulate_wanted is False
    assert fake_vae_mod._offload_caches_for is True

    # Cache model symlinks (/cache/models/{diffusion_models,vae} -> /opt/comfy/models/)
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
def test_end_to_end_real_video_inference_without_pt_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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

    def cpu_cmd(output: str, *, width: int, height: int, fps) -> list[str]:
        cmd = real_cmd(output, width=width, height=height, fps=fps)
        return [*cmd[: cmd.index("-c:v")], "-c:v", "ffv1", "-pix_fmt", "yuv420p10le", output]

    monkeypatch.setattr(modal_app, "build_stage2_nvenc_cmd", cpu_cmd)

    class DummySeedVR2Backend:
        sm_arch = "sm_120"

        def __init__(self) -> None:
            self.calls: list[str] = []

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
        trim_left=4,
        trim_right=0,
        expected_useful_frames=13,
        device="cpu",
    )

    assert backend.calls == ["preprocess", "encode", "dit:42", "decode"]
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
        "inspect.signature(fn).bind(*bound.args, **bound.kwargs)",
        "torch.zeros((5, 64, 64, 3), dtype=torch.float32)",
        "BUILD_CPU_PREPROCESS_OK",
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
