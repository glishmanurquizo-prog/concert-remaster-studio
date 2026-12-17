"""Verification suite for Milestone 2.5: ADR-09 Level 2/3 Neural 3D & ADR-02 RIFE v4.25 VFI.

Covers:
1. Hard BF16 rejection on ``Video-Depth-Anything-Small``, hard legal license blacklist in
   ``stage0_sync_weights`` (blocking ``Video-Depth-Anything-Base/Large``, ``RVM``, ``FastSAM``,
   ``jonathandinu/face-parsing``, ``2xLiveActionV1_SPAN``, ``RIDCP``), Fast Guided Upsampling
   (``s=4``, zero NaNs/halos), local ONNX proxy RAM cache/fallback, and zero
   ``@torch.inference_mode()`` AST check.
2. Verifiable closing order: when ``enable_rife=True``, 35mm film grain strictly runs AFTER
   ``Practical-RIFE v4.25`` (never before), followed by Bayer 8x8 -> P010LE -> 60 Mbps Stage 3.
3. 4-signal RIFE detector over synthetic sequences (``CUT``, ``FLASH`` with ``|Delta L|>0.25``,
   ``WHIP_PAN``, ``INTERPOLATE``), ``vfi_decisions.json`` export, and ``core/qa_lab/temporal_vfi.py``
   audit confirming legitimate ``FLASH``/``CUT`` holds never inflate ``false_freeze_pct``.
4. End-to-end API propagation of ``intelligence_level="neural_3d_v2"`` and ``enable_rife=True``
   in ``POST /api/batches/estimate``, ``POST /api/batches``, and ``GET /api/viewer/{id}/preview-finish``.
"""

from __future__ import annotations

import ast
import contextlib
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient

from apps.api.config import StudioSettings
from apps.api.main import create_app
from core.color_and_vfi import vfi_rife as vfi_rife_mod
from core.color_and_vfi.smart_cinema import (
    SmartCinemaPipeline,
    resolve_smart_cinema_config,
)
from core.color_and_vfi.smart_cinema_3d import (
    BiRefNetLiteMattingEngine,
    FaceParsingEngine,
    LocalOnnxProxyEngine,
    SmartCinema3DEngine,
    StabilizedConcertAutoColor,
    VideoDepthAnythingSmallEngine,
    fast_guided_upsample,
)
from core.color_and_vfi.vfi_rife import (
    NTSC_5994,
    ClosingChainTrace,
    PracticalRifeV425Engine,
    VfiFourSignalDetector,
    iter_closing_chain_p010le,
    iter_closing_chain_rgb,
    validate_rife_version_policy,
)
from core.qa_lab.temporal_vfi import VfiTemporalAuditor
from core.vsr_cloud.modal_app import (
    DEPTH3D_DEFAULT_MODELS,
    build_stage3_master_nvenc_cmd,
    stage0_sync_weights,
    validate_model_license_policy,
)

FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None


def _make_test_client(
    tmp_path: Path,
    *,
    orchestrator_kwargs: dict[str, Any] | None = None,
) -> tuple[TestClient, StudioSettings, dict[str, str]]:
    settings = StudioSettings(
        app_data_dir=tmp_path / "appdata",
        session_token="adr09-m25-test-token",
        web_dist_dir=tmp_path / "web_dist_missing",
    )
    app = create_app(settings=settings, orchestrator_kwargs=orchestrator_kwargs)
    client = TestClient(app)
    return client, settings, {"X-Studio-Session": settings.session_token}


def _encode_tiny_mp4(path: Path, *, width: int = 128, height: int = 96, frames: int = 6) -> None:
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


# ---------------------------------------------------------------------------
# 1. BF16 Rejection, Legal Blacklist in stage0_sync_weights & Fast Guided s=4
# ---------------------------------------------------------------------------


def test_video_depth_anything_small_rejects_bf16_hard() -> None:
    """Video-Depth-Anything-Small MUST reject BF16 precision, dtype, and input tensors."""
    with pytest.raises(ValueError, match="BF16"):
        VideoDepthAnythingSmallEngine(dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="BF16"):
        VideoDepthAnythingSmallEngine(precision="bf16")

    with pytest.raises(ValueError, match="BF16"):
        VideoDepthAnythingSmallEngine(precision="bfloat16")

    class _DummyDepth(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.mean(dim=1, keepdim=True)

    eng = VideoDepthAnythingSmallEngine(device="cpu", dtype=torch.float32, model_override=_DummyDepth())
    assert eng.available is True

    bf16_in = torch.rand((2, 3, 64, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="BF16"):
        eng.infer_depth(bf16_in)

    fp32_in = torch.rand((2, 3, 64, 64), dtype=torch.float32)
    with pytest.raises(ValueError, match="BF16"):
        eng.infer_depth(fp32_in, dtype=torch.bfloat16)

    out = eng.infer_depth(fp32_in)
    assert out is not None
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


@pytest.mark.parametrize(
    ("repo_id", "license_id"),
    [
        ("depth-anything/Video-Depth-Anything-Base", "cc-by-nc-4.0"),
        ("depth-anything/Video-Depth-Anything-Large", "cc-by-nc-4.0"),
        ("PeterL1n/RVM", "GPL-3.0"),
        ("CASIA-IVA-Lab/FastSAM", "AGPL-3.0"),
        ("jonathandinu/face-parsing", "NC"),
        ("someone/2xLiveActionV1_SPAN", "CC-BY-NC-SA-4.0"),
        ("vendor/RIDCP", "unknown"),
    ],
)
def test_stage0_sync_weights_blocks_legal_blacklist_before_download(
    monkeypatch: pytest.MonkeyPatch,
    repo_id: str,
    license_id: str,
) -> None:
    """stage0_sync_weights must raise ValueError BEFORE invoking model_info or hf_hub_download."""
    network_called = {"called": False}

    def _forbid_network(*_args: Any, **_kwargs: Any) -> Any:
        network_called["called"] = True
        raise AssertionError("Network download should never be reached for blacklisted models")

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.model_info = _forbid_network  # type: ignore[attr-defined]
    fake_hf.hf_hub_download = _forbid_network  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    with pytest.raises(ValueError, match="Bloqueo legal ADR-09"):
        stage0_sync_weights.local(
            sync_span=False,
            sync_depth3d=True,
            depth3d_models=[
                {
                    "key": "forbidden_test",
                    "repo_id": repo_id,
                    "filename": "weights.safetensors",
                    "license": license_id,
                }
            ],
        )
    assert network_called["called"] is False


def test_default_depth3d_models_pass_commercial_license_policy() -> None:
    """All locked Level 2 3D models in DEPTH3D_DEFAULT_MODELS must pass commercial license gate."""
    assert {spec["key"] for spec in DEPTH3D_DEFAULT_MODELS} == {
        "video_depth_anything_small", "birefnet_lite_matting", "yunet_mit",
    }
    for spec in DEPTH3D_DEFAULT_MODELS:
        validate_model_license_policy(
            spec["repo_id"],
            license_id=spec["license"],
            url=spec["filename"],
        )


def test_fast_guided_upsample_s4_edge_aligned_zero_nan_zero_halos() -> None:
    """Fast Guided Upsampling (s=4) must align cleanly to sharp edges with zero NaNs and zero halos."""
    H, W = 128, 192
    # High-res guide: bright foreground subject rectangle on dark stage background
    guide = torch.full((2, 3, H, W), 0.10, dtype=torch.float32)
    guide[:, :, 24:104, 48:144] = 0.88

    # Coarse low-res mask (1/4 resolution = 32x48)
    mask_lr = torch.zeros((2, 1, H // 4, W // 4), dtype=torch.float32)
    mask_lr[:, :, 6:26, 12:36] = 1.0

    up = fast_guided_upsample(guide, mask_lr, subsample=4, radius=8, eps=1e-3)
    assert up.shape == (2, 1, H, W)
    assert torch.isfinite(up).all()
    assert float(up.min().item()) >= 0.0
    assert float(up.max().item()) <= 1.0

    # Zero overshoot / halos: interior high, exterior low, strictly bounded in [0, 1]
    interior_mean = float(up[:, :, 36:92, 60:132].mean().item())
    exterior_mean = float(up[:, :, 0:12, 0:24].mean().item())
    assert interior_mean > 0.90, f"Expected crisp interior >0.90, got {interior_mean:.4f}"
    assert exterior_mean < 0.05, f"Expected clean exterior <0.05, got {exterior_mean:.4f}"


def test_local_onnx_proxy_caches_and_degrades_cleanly_to_analytic_v1(tmp_path: Path) -> None:
    """LocalOnnxProxyEngine degrades cleanly to analytic_v1 when ONNX weights are absent and caches hits."""
    # 1. Missing weights -> clean fallback reporting depth_backend="analytic_v1"
    proxy_missing = LocalOnnxProxyEngine(proxies_dir=tmp_path / "empty_proxies")
    frame = torch.rand((3, 64, 96), dtype=torch.float32)
    maps = proxy_missing.get_or_compute("sng_1", 10, frame)
    assert maps.depth_backend == "analytic_v1"
    assert maps.neural_3d_active is False
    assert maps.depth_hr is None

    # 2. Active proxy with RAM caching per (song_id, frame)
    calls = {"depth": 0, "modnet": 0}

    def _fake_depth(bchw: torch.Tensor) -> torch.Tensor:
        calls["depth"] += 1
        return bchw.mean(dim=1, keepdim=True)

    def _fake_modnet(bchw: torch.Tensor) -> torch.Tensor:
        calls["modnet"] += 1
        return torch.full((bchw.shape[0], 1, 16, 24), 0.75, dtype=torch.float32)

    proxy_live = LocalOnnxProxyEngine(
        depth_onnx_override=_fake_depth,
        modnet_onnx_override=_fake_modnet,
    )
    m1 = proxy_live.get_or_compute("sng_1", 10, frame)
    m2 = proxy_live.get_or_compute("sng_1", 10, frame)
    assert m1.depth_backend == "onnx_depth_v2_small+modnet"
    assert m1.neural_3d_active is True
    assert m2.subject_matte_hr is not None
    assert calls["depth"] == 1 and calls["modnet"] == 1


def test_smart_cinema_3d_engine_and_auto_color_fir_end_to_end() -> None:
    """SmartCinema3DEngine combines Depth + BiRefNet + YuNet/BiSeNet + StabilizedAutoColor."""

    class _DummySpatial(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(x.mean(dim=1, keepdim=True) * 4.0 - 1.5)

    eng3d = SmartCinema3DEngine(
        device="cpu",
        depth_engine=VideoDepthAnythingSmallEngine(device="cpu", model_override=_DummySpatial()),
        matte_engine=BiRefNetLiteMattingEngine(device="cpu", model_override=_DummySpatial()),
        face_engine=FaceParsingEngine(
            device="cpu",
            face_detector_override=lambda _chw: [(16, 12, 48, 44)],
            parser_override=_DummySpatial(),
        ),
        auto_color=StabilizedConcertAutoColor(strength=0.20),
    )
    assert eng3d.available is True

    cfg = resolve_smart_cinema_config(
        "Micro-Detalle CAS + Cine",
        {"intelligence_level": "neural_3d_v2", "auto_color_strength": 0.20},
    )
    pipe = SmartCinemaPipeline(cfg, engine_3d=eng3d)
    assert pipe.telemetry["neural_3d_active"] is True
    assert "video_depth_anything_small" in pipe.telemetry["depth_backend"]

    seq = torch.rand((4, 64, 96, 3), dtype=torch.float32)
    out = torch.cat(list(pipe.iter_stream([seq], channels_last=True)), dim=0)
    assert out.shape == seq.shape
    assert torch.isfinite(out).all()


def test_zero_inference_mode_and_rife_v426_ban() -> None:
    """Static AST check: zero @torch.inference_mode() in new ADR-09/ADR-02 modules & RIFE v4.26 rejected."""
    for rel in (
        "core/color_and_vfi/smart_cinema_3d.py",
        "core/color_and_vfi/smart_cinema.py",
        "core/color_and_vfi/vfi_rife.py",
    ):
        src = Path(rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "inference_mode":
                raise AssertionError(f"Prohibited torch.inference_mode() found in {rel}")

    with pytest.raises(ValueError, match="PROHIBIDO"):
        validate_rife_version_policy("rife_v4.26_heavy.engine")


# ---------------------------------------------------------------------------
# 2. Verifiable Closing Order: Grain 35mm Strictly AFTER RIFE v4.25
# ---------------------------------------------------------------------------


def test_closing_order_applies_35mm_grain_strictly_after_rife_v425(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """When enable_rife=True, 35mm film grain MUST execute strictly AFTER Practical-RIFE v4.25."""
    events: list[str] = []

    orig_grain = vfi_rife_mod.synthesize_film_grain_35mm

    def _spy_grain(*args: Any, **kwargs: Any) -> torch.Tensor:
        events.append(f"grain_post_rife(is_vfi_60fps={kwargs.get('is_vfi_60fps')})")
        return orig_grain(*args, **kwargs)

    monkeypatch.setattr(vfi_rife_mod, "synthesize_film_grain_35mm", _spy_grain)

    # Also fail if ADR-08 CinemaFinishPipeline runs grain BEFORE RIFE
    import core.color_and_vfi.cinema_finish as cf_mod

    orig_cf_grain = cf_mod.synthesize_film_grain_35mm

    def _forbid_pre_rife_grain(*args: Any, **kwargs: Any) -> torch.Tensor:
        events.append("ILLEGAL_PRE_RIFE_GRAIN")
        return orig_cf_grain(*args, **kwargs)

    monkeypatch.setattr(cf_mod, "synthesize_film_grain_35mm", _forbid_pre_rife_grain)

    class _SpyRife(PracticalRifeV425Engine):
        def interpolate_sequence(self, *args: Any, **kwargs: Any) -> Any:
            events.append("rife_v425")
            return super().interpolate_sequence(*args, **kwargs)

    cfg = resolve_smart_cinema_config(
        "Cine Orgánico + Grano 35mm",
        {"intelligence_level": "analytic_v1", "grain_strength_luma": 0.016},
    )
    assert cfg.apply_grain is True and cfg.grain_strength_luma > 0.0

    # 4 frames (H=48, W=64, 3) -> RIFE emits exact 8 frames (2*N)
    frames = torch.linspace(0.15, 0.55, 4 * 48 * 64 * 3, dtype=torch.float32).reshape(4, 48, 64, 3)
    trace = ClosingChainTrace()
    dec_path = tmp_path / "vfi_decisions.json"

    p010_batches = list(
        iter_closing_chain_p010le(
            [frames],
            cfg,
            enable_rife=True,
            channels_last=True,
            rife_engine=_SpyRife(device="cpu", batch_size=4),
            vfi_decisions_path=dec_path,
            trace=trace,
        )
    )
    total_out = sum(int(b.y_plane.shape[0]) for b in p010_batches)
    assert total_out == 8, f"Expected exact 2*N=8 frames, got {total_out}"
    assert "ILLEGAL_PRE_RIFE_GRAIN" not in events
    assert "rife_v425" in events
    assert any(e.startswith("grain_post_rife(is_vfi_60fps=True)") for e in events)
    assert events.index("rife_v425") < next(
        i for i, e in enumerate(events) if e.startswith("grain_post_rife")
    )
    assert trace.grain_applied_post_rife is True
    assert trace.stage_order == [
        "smart_cinema_pre_rife",
        "rife_v425_vfi",
        "film_grain_35mm",
        "bayer_dither_p010le",
    ]
    assert dec_path.is_file()

    # Verify Stage 3 NVENC 60 Mbps @ 60000/1001 contract without banned flags
    s3_cmd = build_stage3_master_nvenc_cmd("concat.txt", "master_60p.mp4", fps=NTSC_5994)
    assert "60000/1001" in s3_cmd
    assert "60M" in s3_cmd
    assert "-spatial-aq" in s3_cmd and s3_cmd[s3_cmd.index("-spatial-aq") + 1] == "1"
    assert "-temporal-aq" in s3_cmd and s3_cmd[s3_cmd.index("-temporal-aq") + 1] == "0"
    assert "uhq" not in s3_cmd
    assert "-shortest" not in s3_cmd


# ---------------------------------------------------------------------------
# 3. 4-Signal RIFE Detector, vfi_decisions.json & QA Lab Temporal VFI Audit
# ---------------------------------------------------------------------------


def _make_textured_scene(
    h: int, w: int, *, shift_x: int = 0, base_color: tuple[float, float, float] = (0.18, 0.24, 0.34)
) -> torch.Tensor:
    """Create a deterministic concert-like frame with sharp moving guitar/spotlight structure."""
    img = torch.zeros((3, h, w), dtype=torch.float32)
    img[0] = base_color[0]
    img[1] = base_color[1]
    img[2] = base_color[2]

    yy, xx = torch.meshgrid(
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        indexing="ij",
    )
    # Periodic vertical truss texture + bright moving guitarist silhouette
    truss = 0.08 * torch.sin((xx - shift_x) * 0.25) * torch.cos(yy * 0.15)
    img += truss.unsqueeze(0)

    cx = 44 + shift_x
    cy = h // 2
    box = (xx >= cx - 10) & (xx <= cx + 10) & (yy >= cy - 16) & (yy <= cy + 16)
    img[0, box] = 0.78
    img[1, box] = 0.62
    img[2, box] = 0.45
    return img.clamp(0.0, 1.0)


def test_rife_four_signal_detector_vfi_decisions_and_qa_lab_audit(tmp_path: Path) -> None:
    """Detector must classify INTERPOLATE, WHIP_PAN, FLASH (|Delta L|>0.25), and CUT accurately,
    and VfiTemporalAuditor must exclude legitimate FLASH/CUT holds from false_freeze_pct."""
    H, W = 96, 160
    detector = VfiFourSignalDetector()

    # Build a synthetic sequence exercising all 4 signals cleanly:
    # Pair 0 (f0 -> f1): INTERPOLATE (smooth 2px shift)
    # Pair 1 (f1 -> f2): INTERPOLATE (smooth 2px shift)
    # Pair 2 (f2 -> f3): WHIP_PAN (fast 14px horizontal camera pan, same palette)
    # Pair 3 (f3 -> f4): FLASH (strobe flash |Delta L_lin| > 0.25)
    # Pair 4 (f4 -> f5): FLASH recovery back to stage (|Delta L_lin| > 0.25)
    # Pair 5 (f5 -> f6): CUT (real camera cut: different scene/palette, MAD >= 0.08 + hist shift)
    # Pair 6 (f6 -> f7): INTERPOLATE (smooth 2px shift in new scene)
    f0 = _make_textured_scene(H, W, shift_x=0)
    f1 = _make_textured_scene(H, W, shift_x=2)
    f2 = _make_textured_scene(H, W, shift_x=4)
    f3 = _make_textured_scene(H, W, shift_x=18)  # 14px fast whip-pan
    f4 = (f3 + 0.62).clamp(0.0, 1.0)  # Bright stage strobe flash (|Delta L_lin| >> 0.25)
    f5 = _make_textured_scene(H, W, shift_x=18)
    # Scene B: totally different color/layout for real CUT (similar overall luma so not FLASH)
    f6 = torch.zeros((3, H, W), dtype=torch.float32)
    f6[0, :, : W // 2] = 0.72
    f6[1, :, : W // 2] = 0.14
    f6[2, :, : W // 2] = 0.18
    f6[0, :, W // 2 :] = 0.06
    f6[1, :, W // 2 :] = 0.56
    f6[2, :, W // 2 :] = 0.62
    f7 = torch.roll(f6, shifts=2, dims=2)

    assert detector.classify_pair(f0, f1, frame_idx=0).decision == "INTERPOLATE"
    assert detector.classify_pair(f2, f3, frame_idx=2).decision == "WHIP_PAN"
    assert detector.classify_pair(f2, f3, frame_idx=2).scale == 0.5
    flash_rec = detector.classify_pair(f3, f4, frame_idx=3)
    assert flash_rec.decision == "FLASH"
    assert abs(flash_rec.delta_luma) > 0.25
    cut_rec = detector.classify_pair(f5, f6, frame_idx=5)
    assert cut_rec.decision == "CUT"
    assert cut_rec.mad >= 0.08

    seq = torch.stack([f0, f1, f2, f3, f4, f5, f6, f7], dim=0)  # (8, 3, H, W)
    engine = PracticalRifeV425Engine(device="cpu", batch_size=4)
    dec_path = tmp_path / "vfi_decisions.json"
    out_2x, manifest = engine.interpolate_sequence(
        seq,
        channels_last=False,
        decisions_path=dec_path,
        frame_index_offset=600,
    )

    assert out_2x.shape == (16, 3, H, W)
    assert manifest.fps == "60000/1001"
    assert manifest.source_frames == 8
    assert manifest.output_frames == 16
    assert dec_path.is_file()

    raw_json = json.loads(dec_path.read_text(encoding="utf-8"))
    assert len(raw_json["decisions"]) == 8
    assert raw_json["counts"]["FLASH"] >= 2
    assert raw_json["counts"]["CUT"] >= 1
    assert raw_json["counts"]["WHIP_PAN"] >= 1
    assert raw_json["counts"]["INTERPOLATE"] >= 2

    # Verify FLASH & CUT midpoints are exact 1-frame holds (zero ghosting)
    assert torch.equal(out_2x[2 * 3 + 1], f3)
    assert torch.equal(out_2x[2 * 5 + 1], f5)

    # Audit in core/qa_lab/temporal_vfi.py -> legitimate FLASH/CUT holds must NOT trigger false_freeze_pct
    auditor = VfiTemporalAuditor()
    audit_report = auditor.audit_frames(out_2x.numpy(), decisions_source=dec_path)
    assert audit_report.passed is True
    assert audit_report.status == "PASS"
    assert audit_report.false_freeze_pct == 0.0
    assert audit_report.linear_blend_pct < 0.5
    assert audit_report.flash_count >= 2
    assert audit_report.cut_count >= 1
    assert audit_report.excluded_legit_holds >= 3

    # Negative check: corrupting an INTERPOLATE pair with a fake duplicate MUST trigger false_freeze_pct
    bad_seq = out_2x.clone()
    bad_seq[1] = bad_seq[0]  # Illegal freeze on moving INTERPOLATE pair 0
    # Boost pair 0 motion so it exceeds motion_mad_thresh cleanly
    bad_seq[2] = _make_textured_scene(H, W, shift_x=10)
    bad_report = auditor.audit_frames(bad_seq.numpy(), decisions_source=dec_path)
    assert bad_report.false_freeze_count >= 1
    assert bad_report.false_freeze_pct >= 0.8
    assert bad_report.passed is False

    # Negative check: naive 50/50 linear blend on a moving INTERPOLATE pair MUST trigger linear_blend_pct
    blend_seq = out_2x.clone()
    blend_seq[2] = _make_textured_scene(H, W, shift_x=10)
    blend_seq[1] = 0.5 * (blend_seq[0] + blend_seq[2])
    blend_report = auditor.audit_frames(blend_seq.numpy(), decisions_source=dec_path)
    assert blend_report.linear_blend_count >= 1
    assert blend_report.linear_blend_pct >= 0.5
    assert blend_report.passed is False


# ---------------------------------------------------------------------------
# 4. API Propagation: intelligence_level="neural_3d_v2" & enable_rife=True
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="FFmpeg required for local media asset scan test")
def test_api_propagates_intelligence_level_neural_3d_v2_and_enable_rife(tmp_path: Path) -> None:
    """/api/batches/estimate, POST /api/batches, and preview-finish must propagate neural_3d_v2 & enable_rife."""
    dispatched: list[dict[str, Any]] = []

    def _fake_spawn_segment(
        batch_id: str,
        seg_idx: int,
        width: int,
        height: int,
        **kwargs: Any,
    ) -> str:
        dispatched.append(
            {
                "batch_id": batch_id,
                "seg_idx": seg_idx,
                "width": width,
                "height": height,
                **kwargs,
            }
        )
        return f"fc-rife-{seg_idx}"

    client, _settings, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "spawn_segment_cb": _fake_spawn_segment,
            "upload_file_cb": lambda _p, _r: None,
            "prepare_stage1_cb": lambda *_a, **_kw: {"status": "ok"},
            "auto_watch": False,
        },
    )

    sample_mp4 = tmp_path / "concert_live.mp4"
    _encode_tiny_mp4(sample_mp4, width=128, height=96, frames=6)

    with client:
        scan_res = client.post(
            "/api/library/scan",
            json={"paths": [str(sample_mp4)]},
            headers=headers,
        )
        assert scan_res.status_code == 200
        asset_id = scan_res.json()[0]["id"]

        # 1. Estimate without RIFE vs with enable_rife=True (+$0.030/min addon)
        est_off = client.post(
            "/api/batches/estimate",
            json={
                "asset_ids": [asset_id],
                "cinema_finish_preset": "Micro-Detalle CAS + Cine",
                "intelligence_level": "neural_3d_v2",
                "enable_rife": False,
            },
            headers=headers,
        )
        assert est_off.status_code == 200
        off_data = est_off.json()
        assert off_data["intelligence_level"] == "neural_3d_v2"
        assert off_data["enable_rife_vfi"] is False
        assert off_data["estimate"]["vfi_usd"] == 0.0

        est_on = client.post(
            "/api/batches/estimate",
            json={
                "asset_ids": [asset_id],
                "cinema_finish_preset": "Micro-Detalle CAS + Cine",
                "intelligence_level": "neural_3d_v2",
                "enable_rife": True,
            },
            headers=headers,
        )
        assert est_on.status_code == 200
        on_data = est_on.json()
        assert on_data["intelligence_level"] == "neural_3d_v2"
        assert on_data["enable_rife_vfi"] is True
        assert on_data["estimate"]["vfi_usd"] > 0.0
        assert on_data["estimate"]["estimated_usd"] > off_data["estimate"]["estimated_usd"]

        hero = client.post(
            "/api/batches/estimate",
            json={"asset_ids": [asset_id], "temporal_policy": "59.94p_hero_2x", "enable_rife": True},
            headers=headers,
        )
        assert hero.status_code == 200
        assert hero.json()["enable_rife_vfi"] is False
        assert hero.json()["estimate"]["vfi_usd"] == 0.0

        # 2. POST /api/batches propagates intelligence_level="neural_3d_v2" & enable_rife=True
        create_res = client.post(
            "/api/batches",
            json={
                "name": "Lote 3D + RIFE 59.94",
                "asset_ids": [asset_id],
                "cinema_finish_preset": "Micro-Detalle CAS + Cine",
                "intelligence_level": "neural_3d_v2",
                "enable_rife": True,
                "dispatch_cloud": True,
            },
            headers=headers,
        )
        assert create_res.status_code == 201, create_res.text
        batch = create_res.json()
        assert batch["intelligence_level"] == "neural_3d_v2"
        assert batch["enable_rife_vfi"] is True
        assert batch["cinema_finish_overrides"]["intelligence_level"] == "neural_3d_v2"
        assert batch["songs"][0]["enable_rife_vfi"] == 1
        assert len(dispatched) == 1
        assert dispatched[0]["enable_rife"] is True
        assert dispatched[0]["cinema_finish_overrides"]["intelligence_level"] == "neural_3d_v2"

        # 3. Preview finish endpoint reports X-Depth-Backend and X-Intelligence-Level cleanly
        song_id = batch["songs"][0]["id"]
        prev_res = client.get(
            f"/api/viewer/{song_id}/preview-finish",
            params={
                "frame": 0,
                "preset": "Micro-Detalle CAS + Cine",
                "intelligence_level": "neural_3d_v2",
                "quality": "fast",
            },
            headers=headers,
        )
        assert prev_res.status_code == 200
        assert prev_res.headers.get("X-Intelligence-Level") == "neural_3d_v2"
        assert prev_res.headers.get("X-Depth-Backend") == "analytic_v1"
        assert prev_res.content[:4] == b"RIFF" and prev_res.content[8:12] == b"WEBP"


def test_archival_rife_stream_uses_right_overlap_without_emitting_it(monkeypatch: pytest.MonkeyPatch) -> None:
    source = torch.linspace(0.10, 0.23, 14).view(14, 1, 1, 1).expand(-1, 8, 8, 3)
    read = []

    def chunks():
        for chunk in source.split(4):
            read.append(len(chunk))
            yield chunk

    engine = PracticalRifeV425Engine(device="cpu", batch_size=8)
    monkeypatch.setattr(engine, "_infer_midpoints_batch", lambda a, b, **kw: (a + b) / 2)
    trace = ClosingChainTrace()
    stream = iter_closing_chain_rgb(
        chunks(),
        resolve_smart_cinema_config("Archival Puro (Bypass 100%)"),
        enable_rife=True,
        trim_right=1,
        rife_engine=engine,
        trace=trace,
    )
    first = next(stream)
    assert sum(read) < len(source)
    batches = [first, *stream]
    assert max(map(len, batches)) <= 8
    result = torch.cat(batches)
    assert torch.equal(result[::2], source[:-1])
    torch.testing.assert_close(result[-1], (source[-2] + source[-1]) / 2)
    assert trace.vfi_manifest is not None and trace.vfi_manifest.source_frames == len(source) - 1


def test_rife_trt_dedicated_cuda_stream_atomic_mega_cache_and_fp16_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RIFE TRT must use a dedicated non-default CUDA stream, save atomically under .mega_cache, and fallback cleanly."""
    from types import SimpleNamespace

    from core.color_and_vfi.vfi_rife import (
        IFNetV425,
        _RifeTrtPlanRunner,
        build_rife_trt_fp16_plan,
        resolve_rife_trt_cache_dir,
    )

    recorded_streams: list[int] = []
    sync_calls: list[int] = []

    class _FakeCudaStream:
        def __init__(self, device: Any = None, handle: int = 0xCAFEBABE) -> None:
            self.device = device
            self.cuda_stream = handle

        def wait_stream(self, _other: Any) -> None:
            return None

        def synchronize(self) -> None:
            sync_calls.append(self.cuda_stream)

    class _FakeContext:
        def __init__(self) -> None:
            self._shape = (2, 6, 64, 64)

        def set_input_shape(self, _name: str, shape: tuple[int, ...]) -> bool:
            self._shape = shape
            return True

        def get_tensor_shape(self, _name: str) -> tuple[int, ...]:
            return (self._shape[0], 3, self._shape[2], self._shape[3])

        def set_tensor_address(self, _name: str, _ptr: int) -> None:
            return None

        def execute_async_v3(self, stream_handle: int) -> bool:
            recorded_streams.append(int(stream_handle))
            return True

    class _FakeEngine:
        def create_execution_context(self) -> _FakeContext:
            return _FakeContext()

        def get_tensor_dtype(self, _name: str) -> str:
            return "HALF"

    class _FakeProfile:
        def set_shape(self, *_args: Any) -> None:
            return None

    class _FakeConfig:
        def add_optimization_profile(self, _p: Any) -> None:
            return None

    class _FakeBuilder:
        def __init__(self, _logger: Any) -> None:
            return None

        def create_network(self, _flags: int) -> object:
            return object()

        def create_builder_config(self) -> _FakeConfig:
            return _FakeConfig()

        def create_optimization_profile(self) -> _FakeProfile:
            return _FakeProfile()

        def build_serialized_network(self, _net: Any, _cfg: Any) -> bytes:
            return b"FAKE_RIFE_TRT_PLAN_BYTES_10_15_1_29"

    class _FakeParser:
        def __init__(self, _net: Any, _logger: Any) -> None:
            return None

        def parse(self, _onnx_bytes: bytes) -> bool:
            return True

    fake_trt = SimpleNamespace(
        __version__="10.15.1.29",
        Logger=SimpleNamespace(WARNING=1, __call__=lambda _lvl: object()),
        DataType=SimpleNamespace(HALF="HALF"),
        NetworkDefinitionCreationFlag=SimpleNamespace(STRONGLY_TYPED=1),
        Builder=_FakeBuilder,
        OnnxParser=_FakeParser,
        Runtime=lambda _logger: SimpleNamespace(deserialize_cuda_engine=lambda _b: _FakeEngine()),
    )
    fake_trt.Logger = type("_FakeLogger", (), {"WARNING": 1, "__init__": lambda self, _lvl: None})

    replace_calls: list[tuple[str, str]] = []
    orig_replace = os.replace

    def _spy_replace(src: Any, dst: Any) -> None:
        replace_calls.append((str(src), str(dst)))
        orig_replace(src, dst)

    monkeypatch.setattr(vfi_rife_mod.os, "replace", _spy_replace)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **kw: _FakeCudaStream(*a, **kw))

    def _fake_onnx_export(_mod: Any, _args: Any, out_path: str, **_kw: Any) -> None:
        Path(out_path).write_bytes(b"FAKE_ONNX")

    model = IFNetV425(channels=(16, 16, 16, 16, 16), num_res=1).eval()
    plan_path = build_rife_trt_fp16_plan(
        model,
        work_mount=tmp_path,
        gpu_sku="RTX-PRO-6000",
        height=64,
        width=64,
        scale=1.0,
        weights_digest="abc123",
        trt_module=fake_trt,
        onnx_export_fn=_fake_onnx_export,
    )

    # 1. Stored under /work/.mega_cache/... with PID/UUID atomic temp promotion
    expected_dir = resolve_rife_trt_cache_dir(work_mount=tmp_path, gpu_sku="RTX-PRO-6000")
    assert ".mega_cache" in plan_path.parts
    assert plan_path.parent == expected_dir
    assert plan_path.is_file() and plan_path.read_bytes() == b"FAKE_RIFE_TRT_PLAN_BYTES_10_15_1_29"
    assert len(replace_calls) == 1
    assert f".pid{os.getpid()}." in replace_calls[0][0]
    assert not list(plan_path.parent.glob("*.tmp"))

    # 2. Dedicated non-default CUDA stream passed to execute_async_v3 + synchronize()
    runner = _RifeTrtPlanRunner(plan_path, fake_trt)
    f0 = torch.zeros((2, 3, 64, 64), dtype=torch.float16)
    f1 = torch.ones((2, 3, 64, 64), dtype=torch.float16)
    out = runner.infer(f0, f1)
    assert out.shape == (2, 3, 64, 64)
    assert recorded_streams == [0xCAFEBABE]
    assert sync_calls == [0xCAFEBABE]

    # Reject default stream handle 0 explicitly
    runner._stream = _FakeCudaStream(handle=0)
    with pytest.raises(RuntimeError, match="no-default"):
        runner.infer(f0, f1)

    # 3. Clean fallback to PyTorch IFNet when TRT builder fails
    class _FailingTrtBuilder(_FakeBuilder):
        def build_serialized_network(self, _net: Any, _cfg: Any) -> None:
            return None

    failing_trt = SimpleNamespace(
        __version__="10.15.1.29",
        Logger=fake_trt.Logger,
        DataType=fake_trt.DataType,
        NetworkDefinitionCreationFlag=fake_trt.NetworkDefinitionCreationFlag,
        Builder=_FailingTrtBuilder,
        OnnxParser=_FakeParser,
        Runtime=fake_trt.Runtime,
    )
    engine = PracticalRifeV425Engine(
        device="cpu",
        model_override=model,
        enable_trt=True,
        work_mount=tmp_path,
        trt_module=failing_trt,
    )
    # Simulate CUDA device check path triggering TRT build failure -> PyTorch fallback
    engine._weights_digest = "digest_fail"
    monkeypatch.setattr(vfi_rife_mod, "build_rife_trt_fp16_plan", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("TRT build failed")))
    # Directly verify fallback on CPU-hosted IFNet (also verify backend & fallback_reason when forced through TRT branch)
    engine.device = SimpleNamespace(type="cuda")  # type: ignore[assignment]
    # Because CPU tensors cannot move to real CUDA without GPU, mock .to() on input pair for pure unit verification
    orig_tensor_to = torch.Tensor.to

    def _cpu_safe_to(self_t: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if "device" in kwargs and getattr(kwargs["device"], "type", None) == "cuda":
            kwargs = {**kwargs, "device": torch.device("cpu")}
        return orig_tensor_to(self_t, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _cpu_safe_to)
    monkeypatch.setattr(torch.amp, "autocast", lambda **_kw: contextlib.nullcontext())

    mid = engine._infer_midpoints_batch(
        torch.rand((2, 3, 64, 64), dtype=torch.float32),
        torch.rand((2, 3, 64, 64), dtype=torch.float32),
        scale=1.0,
    )
    assert mid.shape == (2, 3, 64, 64)
    assert torch.isfinite(mid).all()
    assert engine.backend == "rife_v4.25_pytorch_fp16"
    assert "TRT build failed" in engine.fallback_reason

