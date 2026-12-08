"""Unit tests for core/color_and_vfi/oklab_p010.py (ADR-02)."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from core.color_and_vfi.oklab_p010 import (
    BilateralFirConfig,
    RoiCrop,
    match_oklab_temporal_fir,
    oklab_color_match_to_p010le,
    oklab_to_rgb,
    rgb_fp32_to_p010le,
    rgb_to_oklab,
)


def _oklab_hue_deg(rgb: torch.Tensor) -> torch.Tensor:
    lab = rgb_to_oklab(rgb)
    return torch.rad2deg(torch.atan2(lab[..., 2], lab[..., 1]))


def test_pure_blue_zero_degree_hue_deviation() -> None:
    """Pure blue RGB (0, 0, v) must exhibit 0.00 deg hue deviation under Oklab transfer."""
    # Construct a pure-blue concert stage gradient (different intensities in src vs ref)
    h, w = 32, 32
    grad = torch.linspace(0.25, 1.0, w, dtype=torch.float32).view(1, 1, w).expand(17, h, w)
    zeros = torch.zeros_like(grad)

    src_blue = torch.stack((zeros, zeros, grad), dim=-1)
    # Reference has dimmer blue lighting (0.72x) with mild frame-to-frame variation
    scale = torch.linspace(0.65, 0.80, 17, dtype=torch.float32).view(17, 1, 1)
    ref_blue = torch.stack((zeros, zeros, (grad * scale).clamp(0.05, 1.0)), dim=-1)

    matched = match_oklab_temporal_fir(src_blue, ref_blue)

    hue_in = _oklab_hue_deg(src_blue)
    hue_out = _oklab_hue_deg(matched)
    # Angular difference wrapped to [-180, 180]
    delta_deg = torch.remainder(hue_out - hue_in + 180.0, 360.0) - 180.0
    max_hue_err = float(delta_deg.abs().max().item())

    assert max_hue_err < 1e-3, f"Expected 0.00 deg blue hue deviation, got {max_hue_err:.6f} deg"
    # Verify R and G remain strictly near zero (no purple shift)
    assert float(matched[..., 0].abs().max().item()) < 1e-4
    assert float(matched[..., 1].abs().max().item()) < 1e-4


def test_overlap_8f_seam_boundary_exact_zero_error() -> None:
    """Chunked execution with 8f real exterior overlap must match continuous pass with 0.00e+00 error."""
    gen = torch.Generator().manual_seed(2026)
    total_frames = 80
    seam_idx = 40  # boundary between chunk 0 [0..39] and chunk 1 [40..79]
    overlap = 8

    # Smoothly evolving concert scene + slight SeedVR2 color pumping + 1 hard cut inside chunk 0
    t_axis = torch.linspace(0.0, 2.0 * math.pi, total_frames).view(total_frames, 1, 1, 1)
    base = 0.35 + 0.15 * torch.sin(t_axis) + 0.1 * torch.rand((1, 16, 16, 3), generator=gen)
    ref = (base + 0.02 * torch.randn((total_frames, 16, 16, 3), generator=gen)).clamp(0.02, 0.98)
    # Introduce a realistic hard scene cut at frame 15 (far from seam) and strobe at frame 55
    ref[15:25] = (ref[15:25] * 0.4 + 0.3).clamp(0.02, 0.98)
    ref[55] = torch.full((16, 16, 3), 0.95)

    pump = 0.04 * torch.sin(t_axis * 5.0)
    src = (ref + pump).clamp(0.02, 0.98)

    cfg = BilateralFirConfig(radius=overlap)
    # Full continuous pass
    continuous = match_oklab_temporal_fir(src, ref, config=cfg)

    # Chunk 0: useful [0 .. seam_idx - 1], with +8 right overlap [seam_idx .. seam_idx + 7]
    c0_out = match_oklab_temporal_fir(
        src[: seam_idx + overlap], ref[: seam_idx + overlap], config=cfg
    )
    c0_useful = c0_out[:seam_idx]

    # Chunk 1: -8 left overlap [seam_idx - 8 .. seam_idx - 1], useful [seam_idx .. total_frames - 1]
    c1_out = match_oklab_temporal_fir(
        src[seam_idx - overlap :], ref[seam_idx - overlap :], config=cfg
    )
    c1_useful = c1_out[overlap:]

    stitched = torch.cat((c0_useful, c1_useful), dim=0)

    # Exact bit-for-bit 0.00e+00 error across the seam and entire sequence
    seam_window_err = float(
        (stitched[seam_idx - 8 : seam_idx + 8] - continuous[seam_idx - 8 : seam_idx + 8])
        .abs()
        .max()
        .item()
    )
    full_err = float((stitched - continuous).abs().max().item())
    assert seam_window_err == 0.0, f"Expected 0.00e+00 seam error, got {seam_window_err:.3e}"
    assert full_err == 0.0, f"Expected 0.00e+00 full sequence error, got {full_err:.3e}"


def test_cut_aware_fir_blocks_bleed_across_hard_cut() -> None:
    """Hard cut between dark scene and bright scene must not bleed tint across the cut."""
    h, w = 16, 16
    # Frames 0..9: dark blue scene; Frames 10..19: bright warm amber scene
    ref = torch.zeros((20, h, w, 3), dtype=torch.float32)
    ref[:10] = torch.tensor([0.05, 0.08, 0.25])
    ref[10:] = torch.tensor([0.90, 0.65, 0.20])

    # Source matches ref on dark side, has a slight shift on bright side
    src = ref.clone()
    src[:10] = torch.tensor([0.05, 0.08, 0.25])
    src[10:] = torch.tensor([0.85, 0.60, 0.18])

    matched = match_oklab_temporal_fir(src, ref, config=BilateralFirConfig(radius=8))

    # Frame 9 (just before cut) must remain strictly matched to dark blue (zero bright bleed)
    err_before_cut = float((matched[9] - ref[9]).abs().max().item())
    # Frame 10 (just after cut) must remain strictly matched to bright amber (zero dark bleed)
    err_after_cut = float((matched[10] - ref[10]).abs().max().item())
    assert err_before_cut < 1e-4
    assert err_after_cut < 1e-4


def test_roi_excludes_black_overscan_bars() -> None:
    """Black overscan bars outside ROI must not corrupt active image color statistics."""
    h, w = 32, 32
    ref = torch.full((5, h, w, 3), 0.5, dtype=torch.float32)
    src = torch.full((5, h, w, 3), 0.4, dtype=torch.float32)

    # Inject heavy black overscan bars ONLY in src (4px top/bottom, 4px left/right)
    src[:, :4, :, :] = 0.0
    src[:, -4:, :, :] = 0.0
    src[:, :, :4, :] = 0.0
    src[:, :, -4:, :] = 0.0

    roi = RoiCrop(top=4, bottom=4, left=4, right=4)
    matched = match_oklab_temporal_fir(src, ref, roi=roi)

    # Active interior should match ref (0.5) precisely, unaffected by black borders
    interior_err = float((matched[:, 4:-4, 4:-4, :] - 0.5).abs().max().item())
    assert interior_err < 1e-4


def test_bfloat16_is_strictly_rejected() -> None:
    """ADR-02 bans BF16 inputs in VAE output / color processing."""
    bf16_tensor = torch.zeros((4, 16, 16, 3), dtype=torch.bfloat16)
    f16_tensor = torch.zeros((4, 16, 16, 3), dtype=torch.float16)

    with pytest.raises(ValueError, match="BF16"):
        match_oklab_temporal_fir(bf16_tensor, f16_tensor)

    with pytest.raises(ValueError, match="BF16"):
        rgb_fp32_to_p010le(bf16_tensor)


def test_p010le_exact_msb_packing_and_layout() -> None:
    """Verify P010LE MSB alignment (val_10bit << 6), TV range bounds, and byte serialization."""
    # Frame 0: pure black (0, 0, 0) -> Y=64, Cb=512, Cr=512
    # Frame 1: pure white (1, 1, 1) -> Y=940, Cb=512, Cr=512
    rgb = torch.zeros((2, 16, 16, 3), dtype=torch.float32)
    rgb[1] = 1.0

    batch = rgb_fp32_to_p010le(rgb, apply_dither=False)

    assert batch.y_plane.dtype == torch.uint16
    assert batch.uv_plane.dtype == torch.uint16
    assert batch.packed.shape == (2, 24, 16)

    y_int = batch.y_plane.to(torch.int32)
    uv_int = batch.uv_plane.to(torch.int32)

    # 6 LSBs must be strictly zero everywhere
    assert int((y_int & 0x3F).max().item()) == 0
    assert int((uv_int & 0x3F).max().item()) == 0

    # Exact shifted 10-bit TV-range values
    assert torch.all(y_int[0] == (64 << 6))
    assert torch.all(y_int[1] == (940 << 6))
    assert torch.all(uv_int[0] == (512 << 6))
    assert torch.all(uv_int[1] == (512 << 6))

    # Byte length for P010LE: T * H * W * 3 bytes (2 bytes/px Y + 1 byte/px interleaved UV)
    raw = batch.to_le_bytes()
    assert len(raw) == 2 * 16 * 16 * 3
    parsed = np.frombuffer(raw, dtype="<u2").reshape(2, 24, 16)
    assert int(parsed[0, 0, 0]) == (64 << 6)
    assert int(parsed[1, 0, 0]) == (940 << 6)
    assert int(parsed[0, 16, 0]) == (512 << 6)


def test_p010le_bayer_dither_keeps_msb_invariant_and_reduces_quantization_bias() -> None:
    """Bayer 8x8 dithering must preserve zero LSBs and keep mean quantization error near zero."""
    # Mid-gray value halfway between two 10-bit codewords
    # Y_10 = 64 + 876 * v = 502.5 -> v = (502.5 - 64) / 876
    v = (502.5 - 64.0) / 876.0
    rgb = torch.full((1, 64, 64, 3), v, dtype=torch.float32)

    batch = rgb_fp32_to_p010le(rgb, apply_dither=True)
    y_raw = batch.y_plane.to(torch.int32)

    # 6 LSBs strictly 0
    assert int((y_raw & 0x3F).max().item()) == 0

    # Recovered 10-bit codewords should dither symmetrically between 502 and 503
    y_10 = y_raw >> 6
    assert int(y_10.min().item()) == 502
    assert int(y_10.max().item()) == 503
    mean_y10 = float(y_10.float().mean().item())
    assert abs(mean_y10 - 502.5) < 0.05


def test_end_to_end_oklab_color_match_to_p010le_with_overlap_trim() -> None:
    """End-to-end helper trims exterior overlap cleanly and accepts FP16 inputs."""
    src = torch.full((24, 16, 16, 3), 0.3, dtype=torch.float16)
    ref = torch.full((24, 16, 16, 3), 0.5, dtype=torch.float16)

    batch = oklab_color_match_to_p010le(
        src,
        ref,
        trim_left=4,
        trim_right=8,
        apply_dither=True,
    )
    assert batch.packed.shape == (12, 24, 16)
    assert int((batch.packed.to(torch.int32) & 0x3F).max().item()) == 0
    matched = match_oklab_temporal_fir(src, ref)
    expected = rgb_fp32_to_p010le(matched[4:-8], apply_dither=True)
    assert torch.equal(batch.packed, expected.packed)


def test_neutral_chroma_has_no_gain_jump_at_noise_floor() -> None:
    eps = 1e-5
    # Each frame is centered at neutral with radial spread just below or above eps.
    spreads = torch.tensor([0.0, 0.99 * eps, 1.01 * eps, 2.0 * eps])
    lab = torch.zeros((4, 2, 2, 3))
    lab[..., 0] = 0.5
    lab[:, 0, :, 1] = -spreads[:, None]
    lab[:, 1, :, 1] = spreads[:, None]
    src = oklab_to_rgb(lab)
    lab[:, 0, :, 1] = -1e-3
    lab[:, 1, :, 1] = 1e-3
    ref = oklab_to_rgb(lab)

    matched = match_oklab_temporal_fir(src, ref, config=BilateralFirConfig(radius=0, std_eps=eps))
    a = rgb_to_oklab(matched)[..., 1]
    matched_spreads = (a[:, 1, 0] - a[:, 0, 0]) / 2
    assert torch.isfinite(matched).all()
    assert matched_spreads[0] == 0.0
    assert (matched_spreads[2] - matched_spreads[1]).abs() < 5e-7
    assert matched_spreads[3] > 3.9 * eps

    with pytest.raises(ValueError, match="std_eps"):
        BilateralFirConfig(std_eps=-1.0)


def test_oklab_roundtrip_accuracy() -> None:
    """RGB -> Oklab -> RGB roundtrip across primary and concert colors is < 2e-5 (< 0.02 10-bit LSB)."""
    colors = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.12, 0.34, 0.78],
            [0.85, 0.42, 0.15],
        ],
        dtype=torch.float32,
    )
    reconstructed = oklab_to_rgb(rgb_to_oklab(colors))
    assert float((reconstructed - colors).abs().max().item()) < 2e-5


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed in PATH",
)
def test_p010le_ffmpeg_roundtrip_exact_packet_count(tmp_path: Path) -> None:
    """Pipe P010LE bytes directly into FFmpeg and verify exact packet count via ffprobe -count_packets."""
    n_frames, height, width = 5, 32, 32
    rgb = torch.linspace(0.1, 0.9, n_frames, dtype=torch.float32).view(n_frames, 1, 1, 1)
    rgb = rgb.expand(n_frames, height, width, 3).contiguous()
    p010 = rgb_fp32_to_p010le(rgb, apply_dither=True)

    out_mkv = tmp_path / "p010_probe.mkv"
    enc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "p010le",
            "-s:v",
            f"{width}x{height}",
            "-r",
            "30000/1001",
            "-i",
            "pipe:0",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "yuv420p10le",
            str(out_mkv),
        ],
        input=p010.to_le_bytes(),
        capture_output=True,
        check=False,
    )
    assert enc.returncode == 0, enc.stderr.decode(errors="replace")

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_packets",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_packets,pix_fmt,r_frame_rate",
            "-of",
            "json",
            str(out_mkv),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr
    stream = json.loads(probe.stdout)["streams"][0]
    assert int(stream["nb_read_packets"]) == n_frames
    assert stream["pix_fmt"] == "yuv420p10le"
    assert stream["r_frame_rate"] == "30000/1001"
