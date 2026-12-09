"""Verification tests for Hito 2.2A: ADR-09 Smart Cinema Level 1 + SPAN 2x & ADR-10 Phase A.

Covers:
1. DepthGuidedConcertDehazer: reduces atmospheric haze veil in midtones (Y=0.35) while
   protecting saturated/bright concert spotlights via Glow Shield with zero NaN/Inf.
2. Partial skin recovery (CAT16 D<=0.55 + OkLCh gate): reduces magenta shift on skin
   patches without tinting dark/black stage background.
3. Span2xDetailRefiner: 2D cosine-windowed tiled inference without seams, high-pass-only
   residual injection inside dual detail mask, plus clean fallback when weights are absent.
4. ADR-10 Phase A: pad_frames_to_causal_slice8 (exact 29 + 32*(S-1) lengths: 29, 129->157,
   600->605), exact crop restoration, and configure_vae_phase memory_limit=inf +
   InflatedCausalConv3d.memory_limit=inf with guaranteed finally restoration.
5. Legal license blacklist enforcement in validate_model_license_policy & stage0_sync_weights
   rejecting CC-BY-NC / GPL-3.0 / AGPL-3.0 while permitting oylo-io/2xSPAN_ch48_clean (Apache-2.0).
6. EditorialTemporalStabilizer: Hampel outlier rejection + cut-aware Bilateral FIR (R=8).
7. FastAPI /api/viewer/{song_id}/preview-finish & /api/cinema-finish/presets with ADR-09
   Level 1 sliders (dehaze_strength, skin_recovery, depth_sculpt) in fast & full quality.
8. Static AST check confirming zero @torch.inference_mode() usage in smart_cinema.py.
"""

from __future__ import annotations

import ast
import shutil
import subprocess
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi.testclient import TestClient

from apps.api.config import StudioSettings
from apps.api.main import create_app
from core.color_and_vfi.cinema_finish import bt1886_eotf
from core.color_and_vfi.oklab_p010 import linear_rgb_to_oklab
from core.color_and_vfi.smart_cinema import (
    DepthGuidedConcertDehazer,
    EditorialTemporalStabilizer,
    SmartCinemaConfig,
    SmartCinemaPipeline,
    Span2xDetailRefiner,
    Span2xNet,
    apply_depth_sculpt_3d,
    apply_skin_recovery_cat16,
    preview_smart_single_frame,
    resolve_smart_cinema_config,
)
from core.vsr_cloud.modal_app import (
    SPAN_DEFAULT_LICENSE,
    SPAN_DEFAULT_REPO_ID,
    causal_slice8_target_length,
    configure_vae_phase,
    crop_frames_from_causal_slice8,
    pad_frames_to_causal_slice8,
    validate_model_license_policy,
)

FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None


def _encode_tiny_mp4(path: Path, *, width: int = 128, height: int = 96, frames: int = 4) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={width}x{height}:rate=30000/1001:duration=1.0",
        "-frames:v",
        str(frames),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"FFmpeg failed: {res.stderr}"


def _make_test_client(
    tmp_path: Path,
    *,
    orchestrator_kwargs: dict[str, object] | None = None,
) -> tuple[TestClient, StudioSettings, dict[str, str]]:
    settings = StudioSettings(
        app_data_dir=tmp_path / "appdata",
        session_token="smart-cinema-test-token-22a",
        web_dist_dir=tmp_path / "web_dist_missing",
    )
    app = create_app(settings=settings, orchestrator_kwargs=orchestrator_kwargs)
    client = TestClient(app)
    return client, settings, {"X-Studio-Session": settings.session_token}


# ---------------------------------------------------------------------------
# 1. DepthGuidedConcertDehazer + Glow Shield
# ---------------------------------------------------------------------------


def test_depth_guided_concert_dehazer_cleans_midtone_veil_and_protects_spotlights() -> None:
    """Midtone haze veil (Y~0.35) must drop while bright saturated spotlights stay protected."""
    H, W = 96, 128
    # Base scene: hazy midtone stage wash (Y ~ 0.35) with low-contrast pinkish-gray haze
    img = torch.zeros((1, 3, H, W), dtype=torch.float32)
    img[:, 0] = 0.38
    img[:, 1] = 0.34
    img[:, 2] = 0.36

    # Add subtle textured midtone subject in left half
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, H), torch.linspace(0.0, 1.0, W), indexing="ij"
    )
    img[:, 0, 24:72, 16:64] += 0.04 * torch.sin(xx[24:72, 16:64] * 40.0)
    img[:, 1, 24:72, 16:64] += 0.04 * torch.sin(xx[24:72, 16:64] * 40.0)
    img[:, 2, 24:72, 16:64] += 0.04 * torch.sin(xx[24:72, 16:64] * 40.0)

    # Saturated bright concert spotlight beam on right side (protected by Glow Shield)
    spot_mask = ((xx - 0.80) ** 2 + (yy - 0.50) ** 2) < 0.08**2
    img[:, 0, spot_mask] = 0.96
    img[:, 1, spot_mask] = 0.25
    img[:, 2, spot_mask] = 0.98

    # Deep dark corner (must stay finite and non-negative)
    img[:, :, 0:16, 0:16] = 0.02
    img = img.clamp(0.0, 1.0)

    dehazer = DepthGuidedConcertDehazer(dehaze_strength=0.65, glow_shield=0.92, radius=8, eps=0.02)
    veil_est = dehazer.estimate_frame_veil(img)
    out = dehazer.apply(img, stabilized_veil=veil_est)

    assert out.shape == img.shape
    assert torch.isfinite(out).all()
    assert float(out.min().item()) >= 0.0
    assert float(veil_est.item()) > 0.0

    # Midtone hazy region luma must decrease (veil removed)
    mid_in = float(img[:, :, 24:72, 16:64].mean().item())
    mid_out = float(out[:, :, 24:72, 16:64].mean().item())
    assert mid_out < mid_in * 0.95, f"Expected midtone haze reduction, got {mid_out:.4f} vs {mid_in:.4f}"

    # Saturated bright spotlight must be strongly protected by Glow Shield
    spot_in = img[:, :, spot_mask].mean(dim=-1)
    spot_out = out[:, :, spot_mask].mean(dim=-1)
    spot_rel_delta = float(((spot_out - spot_in).abs() / (spot_in + 1e-6)).max().item())
    assert spot_rel_delta < 0.05, f"Glow Shield failed to protect spotlight: rel_delta={spot_rel_delta:.4f}"


# ---------------------------------------------------------------------------
# 2. Partial Skin Recovery (CAT16 D<=0.55 + OkLCh) & 3D Depth Sculpt
# ---------------------------------------------------------------------------


def test_skin_recovery_cat16_reduces_magenta_shift_without_tinting_black_background() -> None:
    """Skin recovery must warm/normalize magenta-cast skin while leaving black background untouched."""
    H, W = 64, 64
    img = torch.zeros((1, 3, H, W), dtype=torch.float32)
    # Dark black stage background in top half (R=G=B=0.02)
    img[:, :, :32, :] = 0.02
    # Magenta-shifted concert skin patch in bottom half (warm skin pushed toward magenta/pink)
    img[:, 0, 32:, :] = 0.72
    img[:, 1, 32:, :] = 0.44
    img[:, 2, 32:, :] = 0.56

    out = apply_skin_recovery_cat16(img, skin_recovery=0.65, d_max=0.55)
    assert torch.isfinite(out).all()

    # Black background must remain completely untouched (zero tinting)
    bg_diff = float((out[:, :, :32, :] - img[:, :, :32, :]).abs().max().item())
    assert bg_diff < 1e-6, f"Black background was tinted by skin recovery: max_diff={bg_diff:.6e}"

    # Magenta-cast skin patch must shift away from negative/low-b magenta toward healthier warm skin
    ok_in = linear_rgb_to_oklab(bt1886_eotf(img[:, :, 32:, :]).permute(0, 2, 3, 1))
    ok_out = linear_rgb_to_oklab(bt1886_eotf(out[:, :, 32:, :]).permute(0, 2, 3, 1))
    a_in = float(ok_in[..., 1].mean().item())
    b_in = float(ok_in[..., 2].mean().item())
    a_out = float(ok_out[..., 1].mean().item())
    b_out = float(ok_out[..., 2].mean().item())

    # Original magenta cast has high +a and low/negative b; recovery raises b and moderates excessive +a
    assert b_out > b_in + 0.005, f"Expected skin warmth recovery (b_out > b_in): {b_out:.4f} vs {b_in:.4f}"
    assert a_out <= a_in, f"Expected excessive magenta +a to decrease: {a_out:.4f} vs {a_in:.4f}"


def test_depth_sculpt_3d_deepens_flat_bg_and_protects_speculars() -> None:
    """3D depth sculpt deepens flat background smoke while protecting bright speculars."""
    H, W = 64, 64
    img = torch.full((1, 3, H, W), 0.16, dtype=torch.float32)  # flat smoky bg
    # Textured foreground patch
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    checker = (((xx // 2) + (yy // 2)) % 2).float()
    img[:, :, 16:48, 16:48] = 0.35 + 0.12 * checker[16:48, 16:48]
    # Bright metallic specular highlight
    img[:, :, 4:10, 50:58] = 0.96

    out = apply_depth_sculpt_3d(
        img,
        depth_sculpt=0.80,
        bg_depth_ev=-0.20,
        fg_sculpt_ev=0.18,
        specular_protect=0.90,
    )
    assert torch.isfinite(out).all()
    assert float(out[:, :, 0:10, 0:10].mean().item()) < float(img[:, :, 0:10, 0:10].mean().item())
    spec_diff = float((out[:, :, 4:10, 50:58] - img[:, :, 4:10, 50:58]).abs().max().item())
    assert spec_diff < 0.02, f"Specular highlight not protected: diff={spec_diff:.4f}"


# ---------------------------------------------------------------------------
# 3. Span2xDetailRefiner: Cosine-Windowed Tiling, High-Pass Only, & Fallback
# ---------------------------------------------------------------------------


class _DeterministicSharpening2xNet(nn.Module):
    """Lightweight deterministic 2x upscaler for fast seam/high-pass verification."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        # Add mild high-frequency unsharp detail while preserving DC on flat regions
        blur = F.avg_pool2d(F.pad(up, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
        return (up + 0.45 * (up - blur)).clamp(0.0, 1.0)


def test_span2x_detail_refiner_cosine_tiling_seamless_and_highpass_only(tmp_path: Path) -> None:
    """Span2xDetailRefiner must blend multi-tile 2D cosine windows seamlessly and inject HP-only."""
    # Force multi-tile execution (160x192 with tile_size=96, overlap=24 -> 2x2 overlapping tiles)
    refiner = Span2xDetailRefiner(
        weights_path=None,
        device="cpu",
        tile_size=96,
        tile_overlap=24,
        model_override=_DeterministicSharpening2xNet(),
    )
    assert refiner.available is True

    # 1. Flat midtone frame: high-pass residual must be ~0 everywhere and zero seams at tile boundaries
    flat = torch.full((1, 3, 160, 192), 0.42, dtype=torch.float32)
    flat_out = refiner.inject_masked_highpass(flat, blend=0.35)
    assert flat_out.shape == flat.shape
    assert torch.isfinite(flat_out).all()
    max_flat_delta = float((flat_out - flat).abs().max().item())
    assert max_flat_delta < 1e-4, f"Tile seam or DC shift on flat frame: max_delta={max_flat_delta:.6f}"

    # 2. Textured midtone vs dark smoke: HP residual injected on midtone texture, suppressed in dark smoke
    scene = torch.full((1, 3, 160, 192), 0.05, dtype=torch.float32)  # dark smoke top half
    yy, xx = torch.meshgrid(torch.arange(160), torch.arange(192), indexing="ij")
    stripes = 0.08 * torch.sin(xx.float() * 1.1) * torch.cos(yy.float() * 0.9)
    scene[:, :, 80:, :] = (0.45 + stripes[80:, :]).clamp(0.0, 1.0)
    scene[:, :, :80, :] = (0.05 + 0.02 * torch.sin(xx[:80, :].float() * 1.1)).clamp(0.0, 1.0)

    out_scene = refiner.inject_masked_highpass(scene, blend=0.40)
    assert torch.isfinite(out_scene).all()
    delta_smoke = float((out_scene[:, :, 16:64, 16:176] - scene[:, :, 16:64, 16:176]).abs().mean().item())
    delta_mid = float((out_scene[:, :, 96:144, 16:176] - scene[:, :, 96:144, 16:176]).abs().mean().item())
    assert delta_mid > 5e-4, f"Expected SPAN high-pass detail on midtone texture, got {delta_mid:.6f}"
    assert delta_smoke < delta_mid * 0.15, (
        f"Dual mask failed to attenuate SPAN residual in dark smoke: smoke={delta_smoke:.6f}, mid={delta_mid:.6f}"
    )

    # 3. Verify real Span2xNet forward shape (48ch, 6 SPAB blocks -> 2x spatial)
    real_net = Span2xNet(num_in_ch=3, num_out_ch=3, feature_channels=48, upscale=2)
    real_net.eval()
    with torch.no_grad():
        y2x = real_net(torch.rand((1, 3, 16, 20), dtype=torch.float32))
    assert y2x.shape == (1, 3, 32, 40)

    # 4. Graceful fallback with telemetry when safetensors weights file does not exist locally
    missing_path = tmp_path / "does_not_exist_2xSPAN_ch48_clean.safetensors"
    missing_refiner = Span2xDetailRefiner(weights_path=missing_path, device="cpu")
    assert missing_refiner.available is False
    assert missing_refiner.fallback_reason != ""
    cfg = resolve_smart_cinema_config(
        "Remate IA SPAN + Cine",
        {"span_weights_path": str(missing_path)},
    )
    pipe = SmartCinemaPipeline(cfg, span_refiner=missing_refiner)
    sample_seq = torch.rand((4, 32, 32, 3), dtype=torch.float32)
    streamed = torch.cat(list(pipe.iter_stream([sample_seq], channels_last=True)), dim=0)
    assert streamed.shape == sample_seq.shape
    assert torch.isfinite(streamed).all()
    assert pipe.telemetry["span_active"] is False
    assert pipe.telemetry["span_fallback_reason"] != ""


# ---------------------------------------------------------------------------
# 4. ADR-10 Phase A: Causal Slice=8 Pad/Crop & per-convolution memory_limit
# ---------------------------------------------------------------------------


def test_pad_frames_to_causal_slice8_exact_multiples_and_crop_back() -> None:
    """pad_frames_to_causal_slice8 must hit exact 29 + 32*(S-1) lengths and crop back identically."""
    assert causal_slice8_target_length(29) == 29
    assert causal_slice8_target_length(129) == 157  # 29 + 32*4 = 157
    assert causal_slice8_target_length(600) == 605  # 29 + 32*18 = 605
    assert causal_slice8_target_length(157) == 157
    assert causal_slice8_target_length(605) == 605

    for n_in, expected_padded in [(29, 29), (129, 157), (600, 605)]:
        frames = torch.arange(n_in * 4 * 4 * 3, dtype=torch.float32).reshape(n_in, 4, 4, 3)
        padded, orig_n = pad_frames_to_causal_slice8(frames)
        assert orig_n == n_in
        assert padded.shape == (expected_padded, 4, 4, 3)
        # Replicated tail frames must equal the last real frame
        if expected_padded > n_in:
            for idx in range(n_in, expected_padded):
                assert torch.equal(padded[idx], frames[-1])
        cropped = crop_frames_from_causal_slice8(padded, orig_n)
        assert torch.equal(cropped, frames)


def test_configure_vae_phase_sets_vae_conv_max_mem_inf_and_restores() -> None:
    """configure_vae_phase must lift InflatedCausalConv3d.memory_limit to inf and restore."""

    class _DummyConv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.memory_limit: float = 0.5

    class InflatedCausalConv3d(_DummyConv):
        pass

    class _DummyVAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = InflatedCausalConv3d()
            self.output_device = torch.device("cpu")

    fake_vae_mod = types.SimpleNamespace(
        InflatedCausalConv3d=InflatedCausalConv3d,
        SEEDVR2_MAX_SLICE_LATENTS=4,
        SEEDVR2_VAE_CACHE_QUANT_BYTES=1024,
    )
    fake_mm = types.SimpleNamespace(
        intermediate_device=lambda: torch.device("cpu"),
    )
    vae = _DummyVAE()

    with configure_vae_phase(
        fake_vae_mod,
        fp16_conv=False,
        no_offload=True,
        max_slice=8,
        gpu_storage=True,
        mm_module=fake_mm,
        vae_object=vae,
    ) as state:
        assert vae.conv.memory_limit == float("inf")
        assert state["vae_conv_max_mem_patched"] == 1

    # Restored cleanly after context exit
    assert vae.conv.memory_limit == 0.5


# ---------------------------------------------------------------------------
# 5. Legal License Blacklist in stage0_sync_weights
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("repo_id", "license_tag"),
    [
        ("someone/RealESRGAN-x4plus", "CC-BY-NC-4.0"),
        ("org/2x-ESRGAN-NC", "cc-by-nc-sa"),
        ("org/video-model-gpl", "GPL-3.0"),
        ("org/agpl-superres", "AGPL-3.0"),
        ("org/model-cc-by-nc-weights", None),
        ("org/model-agpl3", None),
    ],
)
def test_legal_blacklist_rejects_prohibited_licenses_and_repos(
    repo_id: str, license_tag: str | None
) -> None:
    """stage0_sync_weights legal gate must hard-reject CC-BY-NC, GPL-3.0, and AGPL-3.0."""
    with pytest.raises(ValueError, match="Bloqueo legal ADR-09"):
        validate_model_license_policy(repo_id=repo_id, license_id=license_tag)


def test_legal_blacklist_permits_apache2_span_ch48_clean() -> None:
    """oylo-io/2xSPAN_ch48_clean (Apache-2.0) must pass legal policy validation."""
    validate_model_license_policy(
        repo_id=SPAN_DEFAULT_REPO_ID,
        license_id=SPAN_DEFAULT_LICENSE,
    )


# ---------------------------------------------------------------------------
# 6. EditorialTemporalStabilizer (Hampel + Cut-Aware FIR R=8)
# ---------------------------------------------------------------------------


def test_editorial_temporal_stabilizer_suppresses_spike_and_respects_scene_cut() -> None:
    """Hampel + FIR R=8 must suppress a 1-frame outlier spike and not bleed across hard cuts."""
    # Sequence: 9 frames of stable 0.10 with a 1-frame flash spike at index 4 (0.85),
    # then a hard cut at index 9 to a bright scene (0.60)
    values = torch.tensor(
        [0.10, 0.11, 0.09, 0.10, 0.85, 0.10, 0.11, 0.10, 0.09, 0.60, 0.61, 0.59, 0.60],
        dtype=torch.float32,
    )
    mads = torch.tensor(
        [0.0] + [0.01] * 8 + [0.25] + [0.01] * 3,
        dtype=torch.float32,
    )

    stab = EditorialTemporalStabilizer(radius=8, hampel_k=3.0, cut_mad_thresh=0.08)
    cuts = stab.detect_cuts(mads)
    assert bool(cuts[9].item()) is True
    assert bool(cuts[4].item()) is False

    out = stab.stabilize(values, cuts=cuts)
    assert out.shape == values.shape
    # Outlier spike at index 4 must be clamped down close to ~0.10
    assert float(out[4].item()) < 0.15, f"Hampel failed to reject spike at frame 4: {float(out[4].item()):.4f}"
    # Post-cut frame 9 must stay near 0.60 (not dragged down by pre-cut 0.10 frames)
    assert float(out[9].item()) > 0.55, f"FIR bled across scene cut at frame 9: {float(out[9].item()):.4f}"
    # Pre-cut frame 8 must stay near 0.10 (not dragged up by post-cut 0.60 frames)
    assert float(out[8].item()) < 0.15, f"FIR bled backward across scene cut at frame 8: {float(out[8].item()):.4f}"


# ---------------------------------------------------------------------------
# 7. FastAPI Preview Endpoint & Custom Presets with ADR-09 Level 1 Sliders
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="FFmpeg required for WebP preview endpoint test")
def test_api_preview_and_custom_presets_support_level1_smart_controls(tmp_path: Path) -> None:
    """API preview-finish (fast/full) and custom_finish_presets must persist & apply ADR-09 Level 1."""
    captured_canary_kwargs: dict[str, object] = {}

    def _fake_canary_spawn(**kwargs: object) -> str:
        captured_canary_kwargs.update(kwargs)
        return "fc-smart-cinema-22a"

    client, _settings, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "spawn_canary_cb": _fake_canary_spawn,
            "upload_file_cb": lambda _src, _dst: None,
            "auto_watch": False,
        },
    )

    premaster_mp4 = tmp_path / "concert_smart.mp4"
    _encode_tiny_mp4(premaster_mp4, width=128, height=96, frames=3)

    # Save custom profile with ADR-09 Level 1 sliders
    save_resp = client.post(
        "/api/cinema-finish/presets",
        headers=headers,
        json={
            "name": "Estadio Inteligente L1",
            "base_preset": "Micro-Detalle CAS + Cine",
            "overrides": {
                "cas_sharpness": 0.42,
                "dehaze_strength": 0.45,
                "skin_recovery": 0.35,
                "depth_sculpt": 0.50,
            },
        },
    )
    assert save_resp.status_code == 201, save_resp.text
    saved = save_resp.json()
    assert saved["overrides"]["dehaze_strength"] == pytest.approx(0.45)
    assert saved["overrides"]["skin_recovery"] == pytest.approx(0.35)
    assert saved["overrides"]["depth_sculpt"] == pytest.approx(0.50)
    assert saved["intelligence_level"] == "analytic_v1"

    # Scan asset & launch canary referencing custom preset_id -> verify orchestrator resolves overrides
    scan_resp = client.post(
        "/api/library/scan",
        headers=headers,
        json={"paths": [str(premaster_mp4)]},
    )
    assert scan_resp.status_code == 200
    asset_id = scan_resp.json()[0]["id"]

    batch_resp = client.post(
        "/api/batches",
        headers=headers,
        json={
            "name": "Canario Smart L1",
            "asset_ids": [asset_id],
            "preset_id": "canary-129f",
            "max_usd_cap": 0.40,
            "dispatch_cloud": True,
            "cinema_finish_preset": saved["preset_id"],
        },
    )
    assert batch_resp.status_code == 201, batch_resp.text
    song_id = batch_resp.json()["songs"][0]["id"]
    assert captured_canary_kwargs["cinema_finish_preset"] == "Micro-Detalle CAS + Cine"
    ov_sent = captured_canary_kwargs["cinema_finish_overrides"]
    assert isinstance(ov_sent, dict)
    assert ov_sent["dehaze_strength"] == pytest.approx(0.45)
    assert ov_sent["skin_recovery"] == pytest.approx(0.35)
    assert ov_sent["depth_sculpt"] == pytest.approx(0.50)

    batch_id = batch_resp.json()["id"]
    deleted = client.delete(f"/api/cinema-finish/presets/{saved['preset_id']}", headers=headers)
    assert deleted.status_code == 200
    with client.app.state.db.write_tx() as conn:
        conn.execute("UPDATE batches SET status = 'failed' WHERE id = ?", (batch_id,))
        conn.execute("UPDATE segments SET status = 'failed' WHERE song_id = ?", (song_id,))
    captured_canary_kwargs.clear()
    retried = client.post(f"/api/batches/{batch_id}/retry", headers=headers)
    assert retried.status_code == 200, retried.text
    assert captured_canary_kwargs["cinema_finish_overrides"] == ov_sent

    # Preview-finish in fast & full modes with Level 1 sliders must change pixels vs neutral bypass
    bypass_resp = client.get(
        f"/api/viewer/{song_id}/preview-finish",
        headers=headers,
        params={
            "frame": 0,
            "preset": "Archival Puro (Bypass 100%)",
            "quality": "fast",
        },
    )
    assert bypass_resp.status_code == 200
    assert bypass_resp.content[:4] == b"RIFF"
    assert bypass_resp.content[8:12] == b"WEBP"

    smart_fast = client.get(
        f"/api/viewer/{song_id}/preview-finish",
        headers=headers,
        params={
            "frame": 0,
            "preset": "Archival Puro (Bypass 100%)",
            "quality": "fast",
            "dehaze_strength": 0.55,
            "skin_recovery": 0.40,
            "depth_sculpt": 0.60,
        },
    )
    assert smart_fast.status_code == 200
    assert smart_fast.content[:4] == b"RIFF"
    assert smart_fast.content[8:12] == b"WEBP"
    assert smart_fast.content != bypass_resp.content

    smart_full = client.get(
        f"/api/viewer/{song_id}/preview-finish",
        headers=headers,
        params={
            "frame": 0,
            "preset": saved["base_preset"],
            "quality": "full",
            **saved["overrides"],
        },
    )
    assert smart_full.status_code == 200
    assert smart_full.content[:4] == b"RIFF"
    assert smart_full.content[8:12] == b"WEBP"


# ---------------------------------------------------------------------------
# 8. Hard Silicon Ban Audit: Zero @torch.inference_mode()
# ---------------------------------------------------------------------------


def test_smart_cinema_has_zero_inference_mode_calls() -> None:
    """ADR-01 / AGENTS.md ban: smart_cinema.py must never call torch.inference_mode()."""
    src = Path("core/color_and_vfi/smart_cinema.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "inference_mode":
            raise AssertionError("Forbidden torch.inference_mode() detected in smart_cinema.py")
        if isinstance(node, ast.Name) and node.id == "inference_mode":
            raise AssertionError("Forbidden inference_mode symbol detected in smart_cinema.py")


def test_preview_smart_single_frame_bypass_is_bit_exact() -> None:
    """Archival Puro (Bypass 100%) without Level 1 overrides must remain bit-exact."""
    cfg = resolve_smart_cinema_config("Archival Puro (Bypass 100%)")
    assert isinstance(cfg, SmartCinemaConfig)
    assert cfg.bypass is True
    assert cfg.intelligence_level == "off"
    frame = torch.rand((3, 24, 32), dtype=torch.float32)
    out = preview_smart_single_frame(frame, cfg)
    assert isinstance(out, torch.Tensor)
    assert torch.equal(out, frame)


def test_span_loads_both_branches_and_rebuilds_stale_eval_weights(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    from core.color_and_vfi.smart_cinema import Span2xNet

    model = Span2xNet()
    state = model.state_dict()
    for key in state:
        if ".eval_conv." in key:
            state[key] = torch.zeros_like(state[key])
    path = tmp_path / "span.safetensors"
    save_file(state, path)
    assert model.load_safetensors_weights(path)
    x = torch.rand(1, 3, 8, 9)
    fused = model.conv_1(x)
    model.conv_1.use_eval_conv = False
    torch.testing.assert_close(fused, model.conv_1(x))
    del state["upsampler.0.weight"]
    save_file(state, path)
    with pytest.raises(RuntimeError, match="upsampler"):
        model.load_safetensors_weights(path)


def test_smart_editorial_stream_is_independent_of_chunk_boundaries() -> None:
    cfg = resolve_smart_cinema_config(
        "Micro-Detalle CAS + Cine", {"dehaze_strength": 0.6, "skin_recovery": 0.65}
    )
    frames = torch.rand((25, 16, 24, 3), generator=torch.Generator().manual_seed(123)) * 0.6
    frames[7] *= 0.7
    frames[13:] += 0.3
    pipeline = SmartCinemaPipeline(cfg)
    regular = torch.cat(list(pipeline.iter_stream(frames.split(8))))
    irregular = torch.cat(list(pipeline.iter_stream(frames.split([3, 4, 5, 4, 9]))))
    torch.testing.assert_close(regular, irregular, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(("frames", "aligned", "windows", "trim"), [
    (129, 157, [33], (0, 0)),
    (617, 637, [80, 80], (8, 9)),
])
def test_slice_alignment_keeps_editorial_dit_windows_and_output_shape(
    frames: int, aligned: int, windows: list[int], trim: tuple[int, int],
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core.vsr_cloud import modal_app

    source = torch.rand((frames, 16, 16, 3), dtype=torch.float16)
    padded, _ = pad_frames_to_causal_slice8(source)
    picked = []

    class Backend:
        sm_arch = "sm_120"

        def preprocess(self, input_frames):
            assert input_frames.shape[0] == aligned
            return input_frames

        def vae_encode_tiled(self, input_frames, tiles, **kwargs):
            return torch.zeros(1, 16, (input_frames.shape[0] - 1) // 4 + 1, 2, 2)

        def dit_sample_window(self, latents, **kwargs):
            picked.append(latents.shape[2])
            return latents

        def vae_decode_tiled(self, latents, tiles, **kwargs):
            assert (latents.shape[2] - 1) * 4 + 1 == aligned
            return padded

    def stream(output, restored, reference, **kwargs):
        assert restored.shape == reference.shape == (frames, 16, 16, 3)
        assert (kwargs["trim_left"], kwargs["trim_right"]) == trim
        torch.testing.assert_close(restored, reference, atol=0, rtol=0)

    monkeypatch.setattr(modal_app, "decode_and_prescale_video", lambda *a, **kw: (source, padded, (0, 0)))
    monkeypatch.setattr(modal_app, "_stream_stage2_nvenc", stream)
    monkeypatch.setattr(modal_app, "count_video_packets", lambda _: frames - sum(trim))
    modal_app.run_seedvr2_video_inference(
        Backend(), video_path=tmp_path / "input.mkv", output_stage2_path=tmp_path / "out.mp4",
        target_h=16, target_w=16, fps=modal_app.NTSC_2997, trim_left=trim[0], trim_right=trim[1], device="cpu",
    )
    assert picked == windows


@pytest.mark.parametrize("quality_scale", [0.5, 1.0])
def test_smart_sliders_change_the_preview_independently(quality_scale: float) -> None:
    from core.color_and_vfi.smart_cinema import (
        preview_smart_single_frame,
        scale_smart_config_for_resolution,
    )

    frame = torch.full((3, 32, 48), 0.31)
    frame[:, 16:] = torch.tensor([0.72, 0.44, 0.56]).view(3, 1, 1)
    preset = "Micro-Detalle CAS + Cine"
    baseline = preview_smart_single_frame(
        frame, scale_smart_config_for_resolution(resolve_smart_cinema_config(preset), quality_scale)
    )
    for slider in ("dehaze_strength", "skin_recovery", "depth_sculpt"):
        cfg = scale_smart_config_for_resolution(
            resolve_smart_cinema_config(preset, {slider: 0.65}), quality_scale
        )
        assert cfg.dehaze_radius == round(16 * quality_scale)
        assert cfg.depth_radius_large == round(7 * quality_scale)
        actual = preview_smart_single_frame(frame, cfg)
        assert (actual - baseline).abs().max() > 1e-5, slider


def test_factory_presets_calibrated_adr09_defaults_and_api_exposure(tmp_path: Path) -> None:
    """All 5 factory presets must expose recalibrated ADR-09 defaults and Archival Puro stays bit-exact."""
    expected = {
        "Archival Puro (Bypass 100%)": {
            "bypass": True,
            "intelligence_level": "off",
            "dehaze_strength": 0.0,
            "glow_shield": 0.0,
            "skin_recovery": 0.0,
            "depth_sculpt": 0.0,
            "enable_neural_detail": False,
        },
        "Archival Anti-Banding": {
            "bypass": False,
            "intelligence_level": "off",
            "dehaze_strength": 0.0,
            "glow_shield": 0.0,
            "skin_recovery": 0.0,
            "depth_sculpt": 0.0,
            "enable_neural_detail": False,
        },
        "Micro-Detalle CAS + Cine": {
            "bypass": False,
            "intelligence_level": "analytic_v1",
            "dehaze_strength": 0.26,
            "glow_shield": 0.75,
            "skin_recovery": 0.28,
            "depth_sculpt": 0.30,
            "enable_neural_detail": False,
        },
        "Cine Orgánico + Grano 35mm": {
            "bypass": False,
            "intelligence_level": "analytic_v1",
            "dehaze_strength": 0.36,
            "glow_shield": 0.80,
            "skin_recovery": 0.35,
            "depth_sculpt": 0.42,
            "lut_blend": 0.35,
            "halation_strength": 0.10,
            "enable_neural_detail": False,
        },
        "Remate IA SPAN + Cine": {
            "bypass": False,
            "intelligence_level": "span_ultra",
            "dehaze_strength": 0.32,
            "glow_shield": 0.78,
            "skin_recovery": 0.35,
            "depth_sculpt": 0.40,
            "enable_neural_detail": True,
        },
    }

    for name, exp in expected.items():
        cfg = resolve_smart_cinema_config(name)
        for field_name, exp_val in exp.items():
            actual = getattr(cfg, field_name)
            if isinstance(exp_val, float):
                assert actual == pytest.approx(exp_val), f"{name}.{field_name}: {actual} != {exp_val}"
            else:
                assert actual == exp_val, f"{name}.{field_name}: {actual} != {exp_val}"

    # Verify Archival Puro remains 100% bit-exact bypass
    frame = torch.rand((3, 24, 32), dtype=torch.float32)
    out_bypass = preview_smart_single_frame(frame, resolve_smart_cinema_config("Archival Puro (Bypass 100%)"))
    assert isinstance(out_bypass, torch.Tensor)
    assert torch.equal(out_bypass, frame)

    frames = frame.permute(1, 2, 0).unsqueeze(0).expand(11, -1, -1, -1).half()
    bypass = SmartCinemaPipeline(resolve_smart_cinema_config())
    trimmed = torch.cat(list(bypass.iter_stream(frames.split(5), trim_left=1, trim_right=2)))
    assert trimmed.dtype == frames.dtype
    assert torch.equal(trimmed, frames[1:-2])

    # Verify GET /api/cinema-finish/presets returns calibrated ADR-09 fields for all 5 factory presets
    client, _settings, headers = _make_test_client(tmp_path)
    resp = client.get("/api/cinema-finish/presets", headers=headers)
    assert resp.status_code == 200
    by_name = {item["preset_name"]: item for item in resp.json() if not item["is_custom"]}
    assert set(by_name.keys()) == set(expected.keys())
    for name, exp in expected.items():
        for field_name, exp_val in exp.items():
            actual = by_name[name][field_name]
            if isinstance(exp_val, float):
                assert actual == pytest.approx(exp_val), f"API {name}.{field_name}"
            else:
                assert actual == exp_val, f"API {name}.{field_name}"


@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="FFmpeg required for source scan")
def test_factory_presets_resolve_identically_at_modal_dispatch(tmp_path: Path) -> None:
    received = []

    def spawn(**kwargs):
        received.append(kwargs)
        return f"fc-factory-{len(received)}"

    client, _, headers = _make_test_client(
        tmp_path, orchestrator_kwargs={
            "spawn_canary_cb": spawn,
            "upload_file_cb": lambda _src, _dst: None,
            "auto_watch": False,
        },
    )
    source = tmp_path / "source.mp4"
    _encode_tiny_mp4(source, width=64, height=48, frames=3)
    asset = client.post("/api/library/scan", headers=headers, json={"paths": [str(source)]}).json()[0]
    presets = client.get("/api/cinema-finish/presets", headers=headers).json()
    for preset in presets:
        response = client.post("/api/batches", headers=headers, json={
            "name": preset["name"], "asset_ids": [asset["id"]], "preset_id": "canary-129f",
            "max_usd_cap": 0.40, "dispatch_cloud": True, "cinema_finish_preset": preset["name"],
        })
        assert response.status_code == 201, response.text
        config = resolve_smart_cinema_config(
            received[-1]["cinema_finish_preset"], received[-1]["cinema_finish_overrides"],
        )
        for field in ("bypass", "intelligence_level", "dehaze_strength", "glow_shield", "skin_recovery", "depth_sculpt"):
            assert getattr(config, field) == preset[field]
