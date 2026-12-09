"""Unit and integration tests for ADR-08 10-bit Post-VSR Cinema Finish & Live A/B Preview."""

from __future__ import annotations

import ast
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from apps.api.config import StudioSettings
from apps.api.db.connection import utc_now_iso
from apps.api.main import create_app
from core.color_and_vfi.cinema_finish import (
    STUDIO_PRESETS,
    CinemaFinishPipeline,
    CubeLUT3D,
    apply_temporal_hp_damping,
    bt1886_eotf,
    bt1886_inv_eotf,
    compute_dual_detail_mask,
    fidelityfx_cas_linear,
    guided_filter_lce,
    iter_cinema_finish_stream,
    preview_single_frame,
    resolve_cinema_finish_config,
    synthesize_film_grain_35mm,
)
from core.color_and_vfi.oklab_p010 import oklab_to_rgb, rgb_to_oklab
from core.vsr_cloud.modal_app import (
    NTSC_2997,
    build_stage2_nvenc_cmd,
    build_stage3_master_nvenc_cmd,
)

FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _make_test_client(
    tmp_path: Path,
    *,
    session_token: str = "cinema-finish-test-token",
    orchestrator_kwargs: dict | None = None,
) -> tuple[TestClient, StudioSettings, dict[str, str]]:
    settings = StudioSettings(
        session_token=session_token,
        app_data_dir=tmp_path / "app_data",
    )
    app = create_app(settings, orchestrator_kwargs=orchestrator_kwargs)
    client = TestClient(app)
    return client, settings, {"X-Studio-Session": session_token}


def _encode_tiny_mp4(dest: Path, *, width: int = 128, height: int = 96, frames: int = 4) -> None:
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
            f"testsrc2=size={width}x{height}:rate=30000/1001",
            "-frames:v",
            str(frames),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(dest),
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")


# ---------------------------------------------------------------------------
# 1. Archival Puro (Bypass 100%) — Bit-for-Bit Identity (torch.equal)
# ---------------------------------------------------------------------------


def test_archival_puro_bypass_is_bit_exact() -> None:
    """Archival Puro (Bypass 100%) must return the exact input tensor bit-for-bit."""
    cfg = STUDIO_PRESETS["Archival Puro (Bypass 100%)"]
    assert cfg.bypass is True

    gen = torch.Generator().manual_seed(1234)
    seq_thwc = torch.rand((6, 48, 64, 3), generator=gen, dtype=torch.float32)

    pipe = CinemaFinishPipeline(cfg)
    out_seq = pipe.process_sequence(seq_thwc, channels_last=True)
    assert torch.equal(out_seq, seq_thwc)

    streamed = torch.cat(
        list(iter_cinema_finish_stream([seq_thwc[:2], seq_thwc[2:]], cfg, channels_last=True)),
        dim=0,
    )
    assert torch.equal(streamed, seq_thwc)

    single_chw = seq_thwc[0].permute(2, 0, 1).contiguous()
    out_single = preview_single_frame(single_chw, cfg, return_debug_mask=False)
    assert isinstance(out_single, torch.Tensor)
    assert torch.equal(out_single, single_chw)


# ---------------------------------------------------------------------------
# 2. Guided Filter LCE + FidelityFX CAS — Step-Edge Overshoot p99 <= 0.005
# ---------------------------------------------------------------------------


def test_guided_filter_and_cas_step_edge_overshoot_p99_bounded() -> None:
    """Guided Filter LCE + linear CAS must maintain overshoot p99 <= 0.005 on a step edge."""
    h, w = 96, 96
    step_disp = torch.full((1, 3, h, w), 0.20, dtype=torch.float32)
    step_disp[:, :, :, w // 2 :] = 0.80

    step_lin = bt1886_eotf(step_disp)
    after_lce = guided_filter_lce(step_lin, radius=8, eps=0.01, strength=0.28, overshoot_limit=0.005)
    after_cas = fidelityfx_cas_linear(after_lce, sharpness=0.48, blend=0.85, overshoot_limit=0.005)
    out_disp = bt1886_inv_eotf(after_cas)

    # Overshoot above 0.80 or undershoot below 0.20 in both display and linear domains
    disp_over = (out_disp - 0.80).clamp_min(0.0)
    disp_under = (0.20 - out_disp).clamp_min(0.0)
    disp_err = torch.maximum(disp_over, disp_under)
    p99_disp = float(torch.quantile(disp_err.reshape(-1), 0.99).item())
    max_disp = float(disp_err.max().item())

    lin_hi = float(step_lin.max().item())
    lin_lo = float(step_lin.min().item())
    lin_err = torch.maximum((after_cas - lin_hi).clamp_min(0.0), (lin_lo - after_cas).clamp_min(0.0))
    p99_lin = float(torch.quantile(lin_err.reshape(-1), 0.99).item())

    assert p99_disp <= 0.005, f"Display overshoot p99={p99_disp:.6f} > 0.005"
    assert max_disp <= 0.0051, f"Display overshoot max={max_disp:.6f} > 0.005"
    assert p99_lin <= 0.005, f"Linear overshoot p99={p99_lin:.6f} > 0.005"


# ---------------------------------------------------------------------------
# 3. Dual Detail Mask — Dark Smoke Y=0.06 (< 0.02) & Spotlight Y=0.96 Protection
# ---------------------------------------------------------------------------


def test_dual_detail_mask_suppresses_dark_smoke_and_protects_spotlights() -> None:
    """Dual C1 mask must keep gain < 0.02 in dark smoke (Y=0.06) and strongly attenuate spotlights (Y=0.96)."""
    cfg = STUDIO_PRESETS["Micro-Detalle CAS + Cine"]
    gen = torch.Generator().manual_seed(99)
    # Add fine texture everywhere so variance gate alone does not hide smoke/spotlight behavior
    tex = (torch.rand((1, 1, 64, 64), generator=gen) - 0.5) * 0.04

    smoke = (0.06 + tex).clamp(0.0, 0.11).expand(1, 3, 64, 64).contiguous()
    midtone_tex = (0.50 + tex * 4.0).clamp(0.0, 1.0).expand(1, 3, 64, 64).contiguous()
    spotlight = (0.96 + tex * 0.5).clamp(0.95, 1.0).expand(1, 3, 64, 64).contiguous()

    m_smoke = compute_dual_detail_mask(smoke, cfg)
    m_mid = compute_dual_detail_mask(midtone_tex, cfg)
    m_spot = compute_dual_detail_mask(spotlight, cfg)

    assert float(m_smoke.max().item()) < 0.02, f"Dark smoke gain too high: {m_smoke.max().item()}"
    assert float(m_mid.mean().item()) > 0.50, f"Midtone texture mask too low: {m_mid.mean().item()}"
    assert float(m_spot.max().item()) < 0.18, f"Spotlight protection too weak: {m_spot.max().item()}"
    assert float(m_spot.mean().item()) < 0.25 * float(m_mid.mean().item())


# ---------------------------------------------------------------------------
# 4. CubeLUT3D Tetrahedral Sakamoto — Exact Neutral Axis Preservation (< 1e-6)
# ---------------------------------------------------------------------------


def test_cube_lut_3d_tetrahedral_preserves_neutral_axis(tmp_path: Path) -> None:
    """Sakamoto 6-case tetrahedral CubeLUT3D must preserve R==G==B with error < 1e-6."""
    # Dense ramp of 257 neutral gray points (including non-grid-aligned fractions)
    ramp = torch.linspace(0.0, 1.0, 257, dtype=torch.float32)
    neutral_chw = ramp.view(1, 1, 257).expand(3, 4, 257).contiguous()

    # Identity LUT: exact roundtrip AND exact R==G==B
    id_lut = CubeLUT3D.identity(size=33)
    out_id = id_lut.apply(neutral_chw, channels_first=True)
    assert float((out_id - neutral_chw).abs().max().item()) < 1e-6

    # Built-in film_2383_rec709 LUT: must keep R_out == G_out == B_out along neutral diagonal
    lut_2383 = CubeLUT3D.create_builtin_film_2383(size=33)
    out_2383 = lut_2383.apply(neutral_chw, channels_first=True)
    rg_diff = float((out_2383[0] - out_2383[1]).abs().max().item())
    gb_diff = float((out_2383[1] - out_2383[2]).abs().max().item())
    rb_diff = float((out_2383[0] - out_2383[2]).abs().max().item())
    assert max(rg_diff, gb_diff, rb_diff) < 1e-6

    # Custom .cube file roundtrip test
    cube_path = tmp_path / "tiny_identity.cube"
    lines = ['TITLE "Tiny Identity"', "LUT_3D_SIZE 5"]
    vals = [0.0, 0.25, 0.5, 0.75, 1.0]
    for b in vals:
        for g in vals:
            for r in vals:
                lines.append(f"{r:.6f} {g:.6f} {b:.6f}")
    cube_path.write_text("\n".join(lines), encoding="utf-8")

    parsed_lut = CubeLUT3D.from_cube_file(cube_path)
    out_parsed = parsed_lut.apply(neutral_chw, channels_first=True)
    assert float((out_parsed - neutral_chw).abs().max().item()) < 1e-6


# ---------------------------------------------------------------------------
# 5. Physical 35mm Film Grain — Shadow Attenuation (< 10%), Determinism, 0.85x VFI
# ---------------------------------------------------------------------------


def test_film_grain_35mm_shadow_attenuation_determinism_and_vfi_scale() -> None:
    """Grain must attenuate in shadows (L=0.05 < 10% of L=0.53), be deterministic, and scale 0.85x in VFI."""
    h, w = 128, 128

    def _flat_oklab_l(target_l: float) -> torch.Tensor:
        lab = torch.zeros((1, h, w, 3), dtype=torch.float32)
        lab[..., 0] = target_l
        return oklab_to_rgb(lab).permute(0, 3, 1, 2).contiguous()

    shadow_rgb = _flat_oklab_l(0.05)
    mid_rgb = _flat_oklab_l(0.533)

    g_shadow_a = synthesize_film_grain_35mm(
        shadow_rgb, strength_luma=0.016, sigma_px=0.80, chroma_ratio=0.0, seed=777, frame_indices=[3]
    )
    g_shadow_b = synthesize_film_grain_35mm(
        shadow_rgb, strength_luma=0.016, sigma_px=0.80, chroma_ratio=0.0, seed=777, frame_indices=[3]
    )
    g_mid = synthesize_film_grain_35mm(
        mid_rgb, strength_luma=0.016, sigma_px=0.80, chroma_ratio=0.0, seed=777, frame_indices=[3]
    )
    g_mid_60p = synthesize_film_grain_35mm(
        mid_rgb,
        strength_luma=0.016,
        sigma_px=0.80,
        chroma_ratio=0.0,
        seed=777,
        frame_indices=[3],
        is_vfi_60fps=True,
    )

    # Deterministic per seed & frame index
    assert torch.equal(g_shadow_a, g_shadow_b)

    # Measure grain std in Oklab L space
    std_shadow_l = float(
        (rgb_to_oklab(g_shadow_a.permute(0, 2, 3, 1))[..., 0] - 0.05).std(unbiased=False).item()
    )
    std_mid_l = float(
        (rgb_to_oklab(g_mid.permute(0, 2, 3, 1))[..., 0] - 0.533).std(unbiased=False).item()
    )
    std_mid_60p_l = float(
        (rgb_to_oklab(g_mid_60p.permute(0, 2, 3, 1))[..., 0] - 0.533).std(unbiased=False).item()
    )

    assert std_mid_l > 0.005
    ratio_shadow = std_shadow_l / std_mid_l
    assert ratio_shadow < 0.10, f"Shadow grain ratio L=0.05/L=0.53 was {ratio_shadow:.4f} (>= 0.10)"

    # VFI 60fps scaling should be ~0.85x
    ratio_vfi = std_mid_60p_l / std_mid_l
    assert 0.80 <= ratio_vfi <= 0.90, f"Expected ~0.85x VFI grain scale, got {ratio_vfi:.4f}"


# ---------------------------------------------------------------------------
# 6. Streaming Consistency (Zero Micro-Batch Seams) + Scene-Cut Damping Guard + SPAN Fallback
# ---------------------------------------------------------------------------


def test_streaming_matches_continuous_without_microbatch_seams() -> None:
    """iter_cinema_finish_stream must produce identical output regardless of micro-batch chunking."""
    gen = torch.Generator().manual_seed(2026)
    # 19 frames with smooth motion across micro-batch boundaries (batch_size=8 and batch_size=3)
    base = torch.rand((1, 48, 64, 3), generator=gen, dtype=torch.float32) * 0.6 + 0.2
    deltas = torch.randn((19, 48, 64, 3), generator=gen, dtype=torch.float32) * 0.015
    seq = (base + deltas.cumsum(dim=0) * 0.25).clamp(0.0, 1.0).contiguous()

    cfg_b8 = resolve_cinema_finish_config("Micro-Detalle CAS + Cine", {"batch_size": 8})
    cfg_b3 = resolve_cinema_finish_config("Micro-Detalle CAS + Cine", {"batch_size": 3})

    # Continuous single-tensor input vs fragmented irregular chunks
    out_cont = torch.cat(list(iter_cinema_finish_stream([seq], cfg_b8, channels_last=True)), dim=0)
    irregular_chunks = [seq[0:2], seq[2:7], seq[7:8], seq[8:14], seq[14:19]]
    out_stream = torch.cat(
        list(iter_cinema_finish_stream(irregular_chunks, cfg_b3, channels_last=True)),
        dim=0,
    )

    assert out_cont.shape == seq.shape
    assert out_stream.shape == seq.shape
    max_diff = float((out_cont - out_stream).abs().max().item())
    assert max_diff < 1e-6, f"Micro-batch seam mismatch: max_diff={max_diff:.8f}"

    # Verify 1-frame overlap trimming matches exact interior slice of continuous run
    out_trimmed = torch.cat(
        list(
            iter_cinema_finish_stream(
                [seq[3:12]],
                cfg_b3,
                channels_last=True,
                trim_left=1,
                trim_right=1,
                frame_index_offset=4,
            )
        ),
        dim=0,
    )
    assert out_trimmed.shape == (7, 48, 64, 3)
    trim_diff = float((out_trimmed - out_cont[4:11]).abs().max().item())
    assert trim_diff < 1e-6, f"Overlap trim seam error: {trim_diff:.8f}"


def test_trimmed_bypass_preserves_fp16_across_chunks() -> None:
    frames = torch.rand((13, 8, 10, 3), dtype=torch.float16)
    chunks = iter_cinema_finish_stream(
        frames.split(5), trim_left=1, trim_right=2,
    )
    result = torch.cat(list(chunks))
    torch.testing.assert_close(result, frames[1:-2], rtol=0, atol=0)


def test_temporal_hp_damping_opens_gate_on_scene_cut_and_span_fallback() -> None:
    """Scene-cut MAD >= threshold must disable neighbor blending; SPAN preset falls back cleanly."""
    hp_curr = torch.full((1, 3, 16, 16), 0.10, dtype=torch.float32)
    hp_prev = torch.full((1, 3, 16, 16), -0.10, dtype=torch.float32)
    base_curr = torch.full((1, 3, 16, 16), 0.20, dtype=torch.float32)
    base_cut = torch.full((1, 3, 16, 16), 0.85, dtype=torch.float32)  # MAD = 0.65 >> 0.08

    damped = apply_temporal_hp_damping(
        hp_curr,
        base_curr,
        hp_prev=hp_prev,
        base_prev=base_cut,
        damping=0.55,
        scene_cut_mad_thresh=0.08,
    )
    assert torch.allclose(damped, hp_curr, atol=1e-6)

    # SPAN preset without neural_detail_fn runs cleanly via analytical LCE+CAS fallback
    span_cfg = STUDIO_PRESETS["Remate IA SPAN + Cine"]
    assert span_cfg.enable_neural_detail is True
    assert span_cfg.neural_hp_blend == pytest.approx(0.35)
    assert span_cfg.temporal_hp_damping == pytest.approx(0.55)
    sample = torch.rand((3, 32, 32), dtype=torch.float32)
    out = preview_single_frame(sample, span_cfg, return_debug_mask=False)
    assert isinstance(out, torch.Tensor)
    assert out.shape == sample.shape
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# 7. FastAPI Endpoint /api/viewer/{song_id}/preview-finish & Batch Propagation
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="FFmpeg required for WebP preview endpoint test")
def test_api_preview_finish_endpoint_returns_valid_webp_and_propagates_presets(
    tmp_path: Path,
) -> None:
    """GET /api/viewer/{song_id}/preview-finish must return valid Lossless WebP ($0.00) and batches propagate ADR-08."""
    captured_canary_kwargs: dict[str, object] = {}

    def _fake_canary_spawn(**kwargs: object) -> str:
        captured_canary_kwargs.update(kwargs)
        return "fc-cinema-finish-test-001"

    client, settings, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "spawn_canary_cb": _fake_canary_spawn,
            "upload_file_cb": lambda _src, _dst: None,
            "auto_watch": False,
        },
    )

    # Create real tiny video on disk
    premaster_mp4 = tmp_path / "concert_premaster.mp4"
    _encode_tiny_mp4(premaster_mp4, width=128, height=96, frames=4)

    # 1. Verify /api/cinema-finish/presets returns all 5 closed profiles
    presets_resp = client.get("/api/cinema-finish/presets", headers=headers)
    assert presets_resp.status_code == 200
    preset_names = [p["preset_name"] for p in presets_resp.json()]
    assert len(preset_names) == 5
    assert preset_names == list(STUDIO_PRESETS.keys())

    # 2. Scan asset into library
    scan_resp = client.post(
        "/api/library/scan",
        headers=headers,
        json={"paths": [str(premaster_mp4)]},
    )
    assert scan_resp.status_code == 200
    asset_id = scan_resp.json()[0]["id"]

    # 3. Estimate batch with Cinema Finish preset & overrides
    est_resp = client.post(
        "/api/batches/estimate",
        headers=headers,
        json={
            "asset_ids": [asset_id],
            "preset_id": "canary-129f",
            "max_usd_cap": 0.40,
            "cinema_finish_preset": "Cine Orgánico + Grano 35mm",
            "cinema_finish_overrides": {"filmic_contrast": 1.12},
        },
    )
    assert est_resp.status_code == 200
    est_body = est_resp.json()
    assert est_body["cinema_finish_preset"] == "Cine Orgánico + Grano 35mm"
    assert est_body["cinema_finish_overrides"] == {"filmic_contrast": 1.12}

    # 4. Launch canary batch and verify propagation to Modal spawn kwargs
    launch_resp = client.post(
        "/api/batches",
        headers=headers,
        json={
            "name": "Canario Cine 35mm",
            "asset_ids": [asset_id],
            "preset_id": "canary-129f",
            "max_usd_cap": 0.40,
            "dispatch_cloud": True,
            "cinema_finish_preset": "Cine Orgánico + Grano 35mm",
            "cinema_finish_overrides": {"filmic_contrast": 1.12},
        },
    )
    assert launch_resp.status_code == 201
    batch = launch_resp.json()
    song_id = batch["songs"][0]["id"]
    assert batch["cinema_finish_preset"] == "Cine Orgánico + Grano 35mm"
    assert captured_canary_kwargs.get("cinema_finish_preset") == "Cine Orgánico + Grano 35mm"
    assert captured_canary_kwargs.get("cinema_finish_overrides") == {"filmic_contrast": 1.12}

    # 5. Preview finish BEFORE master exists (automatic premaster fallback)
    prev_pre_resp = client.get(
        f"/api/viewer/{song_id}/preview-finish",
        headers=headers,
        params={
            "frame": 0,
            "preset": "Micro-Detalle CAS + Cine",
            "cas_sharpness": 0.50,
            "contrast": 1.09,
            "soft_toe": 0.003,
            "grain": 0.012,
            "temperature": 0.05,
            "vibrance": 0.14,
            "debug_mask": "false",
        },
    )
    assert prev_pre_resp.status_code == 200
    assert prev_pre_resp.headers["content-type"] == "image/webp"
    assert prev_pre_resp.headers["x-cinema-finish-source"] == "premaster"
    assert prev_pre_resp.content[:4] == b"RIFF"
    assert prev_pre_resp.content[8:12] == b"WEBP"

    # 6. Preview with debug_mask=true on Master once master exists on disk
    master_mp4 = settings.resolved_outputs_dir / "master_test.mp4"
    master_mp4.parent.mkdir(parents=True, exist_ok=True)
    _encode_tiny_mp4(master_mp4, width=128, height=96, frames=4)
    with client.app.state.db.write_tx() as conn:
        conn.execute(
            "UPDATE songs SET output_mp4_path = ?, updated_at = ? WHERE id = ?",
            (str(master_mp4), utc_now_iso(), song_id),
        )

    mask_resp = client.get(
        f"/api/viewer/{song_id}/preview-finish",
        headers=headers,
        params={
            "frame": 1,
            "preset": "Cine Orgánico + Grano 35mm",
            "debug_mask": "true",
        },
    )
    assert mask_resp.status_code == 200
    assert mask_resp.headers["content-type"] == "image/webp"
    assert mask_resp.headers["x-cinema-finish-source"] == "master"
    assert mask_resp.content[:4] == b"RIFF"
    assert mask_resp.content[8:12] == b"WEBP"


# ---------------------------------------------------------------------------
# 8. Hard Silicon & Pipeline Bans (No inference_mode, No -tune uhq)
# ---------------------------------------------------------------------------


def test_adr08_hard_bans_enforced() -> None:
    """cinema_finish.py must never use torch.inference_mode; NVENC commands must never use -tune uhq."""
    src = Path("core/color_and_vfi/cinema_finish.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr != "inference_mode", "Prohibited torch.inference_mode found!"
        elif isinstance(node, ast.Name):
            assert node.id != "inference_mode", "Prohibited inference_mode found!"

    s2_cmd = build_stage2_nvenc_cmd("out_s2.mp4", width=1800, height=1200, fps=NTSC_2997)
    s3_cmd = build_stage3_master_nvenc_cmd("concat.txt", "out_s3.mp4", fps=Fraction(60000, 1001))
    assert "uhq" not in s2_cmd
    assert "uhq" not in s3_cmd


def test_builtin_lut_2383_is_cached_in_memory() -> None:
    """CubeLUT3D.create_builtin_film_2383(33) must return the cached singleton per (size, device)."""
    lut_a = CubeLUT3D.create_builtin_film_2383(size=33, device="cpu")
    lut_b = CubeLUT3D.create_builtin_film_2383(size=33, device="cpu")
    assert lut_a is lut_b


@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="FFmpeg required for fast/full preview test")
def test_preview_finish_fast_vs_full_source_track_and_slider_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify quality=fast|full, source_track=master|premaster, RAM cache hit, and all slider overrides."""
    client, settings, headers = _make_test_client(tmp_path)

    # Encode a 1800x1200 master and a distinct-color premaster so source_track is verifiable
    premaster_mp4 = tmp_path / "dvd_premaster.mp4"
    master_mp4 = settings.resolved_outputs_dir / "hd_master.mp4"
    master_mp4.parent.mkdir(parents=True, exist_ok=True)
    _encode_tiny_mp4(premaster_mp4, width=320, height=240, frames=3)
    _encode_tiny_mp4(master_mp4, width=1800, height=1200, frames=3)

    scan_resp = client.post(
        "/api/library/scan",
        headers=headers,
        json={"paths": [str(premaster_mp4)]},
    )
    assert scan_resp.status_code == 200
    asset_id = scan_resp.json()[0]["id"]

    launch_resp = client.post(
        "/api/batches",
        headers=headers,
        json={
            "name": "Fast Preview Test",
            "asset_ids": [asset_id],
            "preset_id": "canary-129f",
            "max_usd_cap": 0.40,
            "dispatch_cloud": False,
        },
    )
    assert launch_resp.status_code == 201
    song_id = launch_resp.json()["songs"][0]["id"]

    with client.app.state.db.write_tx() as conn:
        conn.execute(
            "UPDATE songs SET output_mp4_path = ?, updated_at = ? WHERE id = ?",
            (str(master_mp4), utc_now_iso(), song_id),
        )

    # Spy on _decode_single_rgb_fp32 to prove slider drags hit RAM cache without re-invoking FFmpeg
    extractor = client.app.state.frame_extractor
    decode_calls: list[tuple[int, int]] = []
    orig_decode = extractor._decode_single_rgb_fp32

    def _spy_decode(*args, **kwargs):
        decode_calls.append((int(kwargs["target_w"]), int(kwargs["target_h"])))
        return orig_decode(*args, **kwargs)

    monkeypatch.setattr(extractor, "_decode_single_rgb_fp32", _spy_decode)

    # 1. quality=fast decodes ONCE at 900x600 (<= 900px width)
    fast_base = client.get(
        f"/api/viewer/{song_id}/preview-finish",
        headers=headers,
        params={
            "frame": 0,
            "preset": "Archival Puro (Bypass 100%)",
            "quality": "fast",
            "source_track": "master",
        },
    )
    assert fast_base.status_code == 200
    assert fast_base.headers["x-cinema-finish-quality"] == "fast"
    assert fast_base.headers["x-cinema-finish-source"] == "master"
    assert fast_base.content[:4] == b"RIFF" and fast_base.content[8:12] == b"WEBP"
    assert decode_calls == [(900, 600)]

    # 2. Applying all slider overrides on the same frame MUST NOT call FFmpeg decode again!
    fast_graded = client.get(
        f"/api/viewer/{song_id}/preview-finish",
        headers=headers,
        params={
            "frame": 0,
            "preset": "Cine Orgánico + Grano 35mm",
            "quality": "fast",
            "source_track": "master",
            "cas_sharpness": 0.62,
            "soft_toe": 0.005,
            "filmic_contrast": 1.18,
            "temperature": 0.25,
            "oklab_vibrance": 0.22,
            "grain_strength_luma": 0.020,
            "halation_strength": 0.12,
            "lut_blend": 0.45,
        },
    )
    assert fast_graded.status_code == 200
    assert fast_graded.headers["x-cinema-finish-quality"] == "fast"
    assert decode_calls == [(900, 600)], "Slider update must reuse cached fast tensor without FFmpeg!"
    assert fast_graded.content != fast_base.content

    # 3. quality=full decodes native 1800x1200 and emits lossless WebP (VP8L)
    full_resp = client.get(
        f"/api/viewer/{song_id}/preview-finish",
        headers=headers,
        params={
            "frame": 0,
            "preset": "Micro-Detalle CAS + Cine",
            "quality": "full",
            "source_track": "master",
        },
    )
    assert full_resp.status_code == 200
    assert full_resp.headers["x-cinema-finish-quality"] == "full"
    assert b"VP8L" in full_resp.content[:24]
    assert len(full_resp.content) > len(fast_graded.content)
    assert (1800, 1200) in decode_calls

    # 4. source_track=premaster explicitly renders Cinema Finish over the premaster video
    pre_resp = client.get(
        f"/api/viewer/{song_id}/preview-finish",
        headers=headers,
        params={
            "frame": 0,
            "preset": "Micro-Detalle CAS + Cine",
            "quality": "fast",
            "source_track": "premaster",
        },
    )
    assert pre_resp.status_code == 200
    assert pre_resp.headers["x-cinema-finish-source"] == "premaster"
    assert pre_resp.content[:4] == b"RIFF" and pre_resp.content[8:12] == b"WEBP"


@pytest.mark.parametrize(("slider", "value"), [
    ("cas_sharpness", 0.92), ("soft_toe", 0.017), ("filmic_contrast", 1.30),
    ("temperature", 0.7), ("oklab_vibrance", 0.5), ("grain_strength_luma", 0.04),
    ("halation_strength", 0.41), ("lut_blend", 0.95),
])
def test_each_finish_slider_changes_preview(slider: str, value: float) -> None:
    frame = torch.rand((3, 24, 32), generator=torch.Generator().manual_seed(8))
    preset = "Micro-Detalle CAS + Cine"
    base = preview_single_frame(frame, resolve_cinema_finish_config(preset))
    adjusted = preview_single_frame(frame, resolve_cinema_finish_config(preset, {slider: value}))
    assert isinstance(base, torch.Tensor)
    assert isinstance(adjusted, torch.Tensor)
    assert (adjusted - base).abs().max() > 1e-5
