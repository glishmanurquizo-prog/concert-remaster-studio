"""Verification suite for Milestone 2.7: ADR-04 Forensic DVD NTSC Ingest & Premastering.

Covers:
1. ``cadence_probe.py`` over simulated metadata/outputs for ``soft_telecine_23976``
   (confirming ``24000/1001`` & ``-20%`` Modal cost), ``interlaced_2997`` (Standard vs Hero 2x),
   ``field_blended`` (``25p`` / ``23.976p``), ``progressive_2997``, ``vfr_suspect``, and
   ``cleanup_profile`` selection (``minimal`` / ``balanced`` / ``full_dpir``).
2. ``compute_geometry`` with ``mirror_pad_mod32``: confirms ``premaster_width/height`` mod-32,
   ``seedvr2_target`` mod-16, exact even ``post_seedvr2_unpad``, and exact rational ``out_sar``.
3. Static AST audit of ``core/ingest_premaster/premaster.vpy``: ZERO ``havsfunc``, ``estdif``,
   ``USM``/``CAS``, ``BM3D``/``SCUNet``; mandatory ``170m -> 709`` + ``dither_type="error_diffusion"``.
4. ``verify_premaster()``, ``post_seedvr2_unpad`` crop in Stage 3 NVENC command, ``GET /api/health``
   tool availability, ``POST /api/library/assets/{id}/probe-cadence``,
   ``POST /api/library/assets/{id}/premaster``, and ``GREEN``/``AMBER``/``RED`` semaphore
   (blocking virtual streaming ``G:\\`` paths without local copy).
"""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import threading
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from apps.api.config import StudioSettings
from apps.api.main import create_app
from core.ingest_premaster.cadence_probe import (
    Layer1FfprobeSummary,
    Layer2IdetSummary,
    Layer3VapourSynthSummary,
    OverscanCrop,
    build_premaster_plan_from_layers,
    compute_geometry,
    is_virtual_streaming_drive_path,
    parse_idet_and_vfrdet_stderr,
    select_cleanup_profile,
)
from core.ingest_premaster.runner import (
    PREMASTER_VPY_PATH,
    PremasterEncodeConfig,
    SeedVR2HandoffManifest,
    _run_premaster_pipe,
    build_premaster_ffmpeg_cmd,
    run_premaster_pipeline,
    verify_premaster,
)
from core.vsr_cloud.modal_app import (
    NTSC_2997,
    build_post_seedvr2_unpad_crop_filter,
    build_stage3_master_nvenc_cmd,
)

# ---------------------------------------------------------------------------
# 1. Cadence Probe Arbitration (Soft Telecine, Interlaced Std/Hero, Blended, Progressive, Cleanup)
# ---------------------------------------------------------------------------


def test_cadence_probe_arbitrates_telecine_interlaced_blended_progressive_and_cleanup() -> None:
    """Verify ADR-04 temporal policy arbitration and bitrate-driven cleanup profile selection."""
    # Cleanup profile thresholds
    assert select_cleanup_profile(7.5) == "minimal"
    assert select_cleanup_profile(6.81) == "minimal"
    assert select_cleanup_profile(5.5) == "balanced"
    assert select_cleanup_profile(4.2) == "balanced"
    assert select_cleanup_profile(3.8) == "full_dpir"

    # Parse idet + vfrdet stderr lines
    parsed_tff = parse_idet_and_vfrdet_stderr(
        "[Parsed_idet_0] Multi frame detection: TFF: 140 BFF: 2 Progressive: 18 Undetermined: 0\n"
        "[Parsed_vfrdet_1] VFR:0.000000 (0/160)"
    )
    assert parsed_tff["dominant_polarity"] == "TFF"
    assert parsed_tff["vfr_suspect"] is False

    parsed_vfr = parse_idet_and_vfrdet_stderr(
        "[Parsed_idet_0] Multi frame detection: TFF: 0 BFF: 0 Progressive: 120 Undetermined: 0\n"
        "[Parsed_vfrdet_1] VFR:0.350000 (42/120)"
    )
    assert parsed_vfr["vfr_suspect"] is True

    # Case A: Soft Telecine 23.976p (RFF >= 98%) -> 24000/1001 & -20% Modal savings
    l1_soft = Layer1FfprobeSummary(
        width=720,
        height=480,
        fps_num=30000,
        fps_den=1001,
        fps_str="30000/1001",
        field_order="tt",
        sar="8:9",
        dar="4:3",
        bit_rate_mbps=7.2,
        codec_name="mpeg2video",
        duration_s=240.0,
        total_frames=7192,
        rff_sampled_frames=120,
        rff_repeat_frames=60,
        rff_ratio=1.0,
        is_dvd_anamorphic_720x480=True,
        audio_tracks=[{"codec_name": "ac3", "channels": 2}],
    )
    plan_soft = build_premaster_plan_from_layers(
        "C:/concerts/track01.vob",
        layer1=l1_soft,
        layer2=Layer2IdetSummary(dominant_polarity="TFF", executed=True),
    )
    assert plan_soft.cadence_type == "soft_telecine_23976"
    assert plan_soft.target_fps_str == "24000/1001"
    assert plan_soft.modal_cost_delta_pct == pytest.approx(-20.0)
    assert plan_soft.deinterlace_method == "bestsource_rff_off"
    assert plan_soft.cleanup_profile == "minimal"
    assert plan_soft.ai_readiness == "AMBER"
    assert plan_soft.ai_traffic_light == "AMARILLO"

    # Case B: Interlaced 29.97i -> Standard (29.97p + RIFE) vs Hero 2x (59.94p native, omit RIFE)
    l1_inter = Layer1FfprobeSummary(
        width=720,
        height=480,
        fps_num=30000,
        fps_den=1001,
        fps_str="30000/1001",
        field_order="tt",
        sar="32:27",
        dar="16:9",
        bit_rate_mbps=5.4,
        codec_name="mpeg2video",
        duration_s=300.0,
        total_frames=8991,
        rff_ratio=0.0,
        is_dvd_anamorphic_720x480=True,
    )
    plan_std = build_premaster_plan_from_layers(
        "C:/concerts/track02.vob",
        layer1=l1_inter,
        layer2=Layer2IdetSummary(dominant_polarity="TFF", executed=True),
        hero_2x_mode=False,
    )
    assert plan_std.cadence_type == "interlaced_2997"
    assert plan_std.target_fps_str == "30000/1001"
    assert plan_std.vfi_policy == "rife_5994"
    assert plan_std.deinterlace_method == "qtgmc_standard_2997p"
    assert plan_std.cleanup_profile == "balanced"
    assert plan_std.ai_readiness == "AMBER"

    plan_hero = build_premaster_plan_from_layers(
        "C:/concerts/track02.vob",
        layer1=l1_inter,
        layer2=Layer2IdetSummary(dominant_polarity="TFF", executed=True),
        hero_2x_mode=True,
    )
    assert plan_hero.target_fps_str == "60000/1001"
    assert plan_hero.vfi_policy == "omit_rife_native_5994"
    assert plan_hero.deinterlace_method == "qtgmc_hero_5994p"
    assert plan_hero.hero_2x_mode is True

    # Case C: Field-Blended PAL->NTSC (25p and 23.976p variants) + full_dpir (<4.2 Mbps)
    l1_lowbr = l1_inter.model_copy(update={"bit_rate_mbps": 3.5})
    l3_blend = Layer3VapourSynthSummary(available=True, executed=True, bob_blend_ratio=0.32)
    plan_blend_25 = build_premaster_plan_from_layers(
        "C:/concerts/pal_ntsc.vob",
        layer1=l1_lowbr,
        layer2=Layer2IdetSummary(dominant_polarity="TFF", executed=True),
        layer3=l3_blend,
        blended_target_23976=False,
    )
    assert plan_blend_25.cadence_type == "field_blended"
    assert plan_blend_25.target_fps_str == "25/1"
    assert plan_blend_25.deinterlace_method == "qtgmc_srestore_25p"
    assert plan_blend_25.cleanup_profile == "full_dpir"

    plan_blend_24 = build_premaster_plan_from_layers(
        "C:/concerts/pal_ntsc.vob",
        layer1=l1_lowbr,
        layer2=Layer2IdetSummary(dominant_polarity="TFF", executed=True),
        layer3=l3_blend,
        blended_target_23976=True,
    )
    assert plan_blend_24.target_fps_str == "24000/1001"
    assert plan_blend_24.deinterlace_method == "qtgmc_srestore_23976p"

    # Case D: Clean Progressive 29.97p Premaster -> GREEN / VERDE
    l1_prog = Layer1FfprobeSummary(
        width=704,
        height=480,
        fps_num=30000,
        fps_den=1001,
        fps_str="30000/1001",
        field_order="progressive",
        sar="1:1",
        dar="22:15",
        bit_rate_mbps=9.5,
        color_primaries="bt709",
        color_trc="bt709",
        color_space="bt709",
        pix_fmt="yuv420p10le",
        codec_name="h264",
        duration_s=210.0,
        total_frames=6294,
        is_dvd_anamorphic_720x480=False,
        audio_tracks=[{"codec_name": "pcm_s24le", "channels": 2}],
    )
    plan_prog = build_premaster_plan_from_layers(
        "C:/concerts/clean_premaster.mkv",
        layer1=l1_prog,
        layer2=Layer2IdetSummary(dominant_polarity="PROGRESSIVE", executed=True),
    )
    assert plan_prog.cadence_type == "progressive_2997"
    assert plan_prog.ai_readiness == "GREEN"
    assert plan_prog.ai_traffic_light == "VERDE"


# ---------------------------------------------------------------------------
# 2. Geometry & mirror_pad_mod32 + Exact post_seedvr2_unpad + Rational out_sar
# ---------------------------------------------------------------------------


def test_compute_geometry_mirror_pad_mod32_seedvr2_mod16_and_exact_unpad() -> None:
    """compute_geometry enforces mod-32 premaster, mod-16 seedvr2 target, exact unpad & rational SAR."""
    geom = compute_geometry(
        720,
        480,
        source_sar="8:9",
        overscan_crop=OverscanCrop(left=6, right=6, top=4, bottom=4),
        vsr_scale=2.5,
        pad_mod=32,
    )
    # Cropped 708x472 -> mirror_pad to mod-32: 736x480
    assert geom.cropped_width == 708
    assert geom.cropped_height == 472
    assert geom.premaster_width % 32 == 0
    assert geom.premaster_height % 32 == 0
    assert geom.premaster_width == 736
    assert geom.premaster_height == 480
    assert geom.mirror_pad.left + geom.mirror_pad.right == 28
    assert geom.mirror_pad.top + geom.mirror_pad.bottom == 8

    # SeedVR2 target strictly mod-16 (736*2.5=1840, 480*2.5=1200)
    assert geom.seedvr2_target_width == 1840
    assert geom.seedvr2_target_height == 1200
    assert geom.seedvr2_target_width % 16 == 0
    assert geom.seedvr2_target_height % 16 == 0

    # Exact scaled post_seedvr2_unpad (even for 4:2:0)
    unpad = geom.post_seedvr2_unpad
    assert unpad.left + unpad.right == 70
    assert unpad.top + unpad.bottom == 20
    assert all(v % 2 == 0 for v in (unpad.left, unpad.right, unpad.top, unpad.bottom))
    assert geom.final_width == 1840 - 70 == 1770
    assert geom.final_height == 1200 - 20 == 1180

    # Exact rational out_sar preserved
    assert geom.out_sar == "8:9"
    expected_dar = Fraction(geom.final_width, geom.final_height) * Fraction(8, 9)
    assert geom.out_dar == f"{expected_dar.numerator}:{expected_dar.denominator}"


# ---------------------------------------------------------------------------
# 3. Static AST Audit of premaster.vpy (ADR-04 Bans + Mandatory 170m -> 709 + error_diffusion)
# ---------------------------------------------------------------------------


def test_premaster_vpy_ast_obeys_adr04_bans_and_bt601_to_bt709_dither() -> None:
    """premaster.vpy must parse cleanly, ban havsfunc/estdif/USM/CAS/BM3D, and convert 170m->709 error_diffusion."""
    source = PREMASTER_VPY_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)

    # Collect all imported module names, attribute names, identifier names, and string constants
    identifiers: set[str] = set()
    str_literals: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                identifiers.add(alias.name.lower())
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                identifiers.add(node.module.lower())
            for alias in node.names:
                identifiers.add(alias.name.lower())
        elif isinstance(node, ast.Name):
            identifiers.add(node.id.lower())
        elif isinstance(node, ast.Attribute):
            identifiers.add(node.attr.lower())
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            str_literals.add(node.value)

    # Hard ADR-04 bans in executable AST symbols
    for forbidden in ("havsfunc", "estdif", "bm3d", "scunet", "usm", "cas", "defconveksa"):
        assert forbidden not in identifiers, f"Simbolo prohibido ADR-04 detectado en premaster.vpy: {forbidden}"

    # Mandatory SD->HD BT.601 (170m) -> BT.709 conversion with error_diffusion
    assert "170m" in str_literals
    assert "709" in str_literals
    assert "error_diffusion" in str_literals
    assert "qtempgaussmc" in identifiers


# ---------------------------------------------------------------------------
# 4. verify_premaster(), Stage 3 post_seedvr2_unpad, Semaphore RED/AMBER/GREEN & API Endpoints
# ---------------------------------------------------------------------------


def test_verify_premaster_and_stage3_post_seedvr2_unpad_and_virtual_drive_red(
    tmp_path: Path,
) -> None:
    """verify_premaster audits BT.709 10-bit mod-16; Stage 3 crops unpad; virtual G:\\ is RED."""
    # 1. Virtual streaming Google Drive path without local copy MUST be blocked as RED/ROJO
    assert is_virtual_streaming_drive_path(r"G:\My Drive\Conciertos\track01.vob") is True
    assert is_virtual_streaming_drive_path(r"C:\Conciertos\track01.vob") is False

    red_plan = build_premaster_plan_from_layers(
        r"G:\My Drive\Conciertos\track01.vob",
        layer1=Layer1FfprobeSummary(width=720, height=480, total_frames=6000),
        layer2=Layer2IdetSummary(dominant_polarity="PROGRESSIVE", executed=True),
        is_staged_local=False,
    )
    assert red_plan.ai_readiness == "RED"
    assert red_plan.ai_traffic_light == "ROJO"
    assert "G:\\" in red_plan.ai_notes

    # 2. verify_premaster() passes on compliant 10-bit BT.709 progressive premaster
    l1 = Layer1FfprobeSummary(
        width=720,
        height=480,
        sar="8:9",
        dar="4:3",
        bit_rate_mbps=5.5,
        total_frames=600,
        audio_tracks=[{"codec_name": "ac3", "channels": 2}],
    )
    plan = build_premaster_plan_from_layers(
        tmp_path / "dvd_src.vob",
        layer1=l1,
        layer2=Layer2IdetSummary(dominant_polarity="TFF", executed=True),
        overscan_override=OverscanCrop(left=6, right=6, top=4, bottom=4),
    )
    # Also confirm AC-3 -drc_scale 0 appears strictly BEFORE -i in premaster ffmpeg cmd
    ff_cmd = build_premaster_ffmpeg_cmd(plan, tmp_path / "out.mkv")
    assert "-drc_scale" in ff_cmd
    assert ff_cmd.index("-drc_scale") < ff_cmd.index(str(tmp_path / "dvd_src.vob"))

    fake_pm_file = tmp_path / "dvd_src_premaster_10bit.mkv"
    fake_pm_file.write_bytes(b"FAKE_10BIT_MKV")

    def _fake_ffprobe(_cmd: list[str], _timeout: float) -> tuple[int, str, str]:
        payload = {
            "streams": [
                {
                    "width": plan.geometry.premaster_width,
                    "height": plan.geometry.premaster_height,
                    "pix_fmt": "yuv420p10le",
                    "color_primaries": "bt709",
                    "color_transfer": "bt709",
                    "color_space": "bt709",
                    "color_range": "tv",
                    "sample_aspect_ratio": plan.geometry.out_sar,
                    "r_frame_rate": plan.target_fps_str,
                    "nb_read_packets": "600",
                    "field_order": "progressive",
                }
            ]
        }
        return 0, json.dumps(payload), ""

    handoff = verify_premaster(fake_pm_file, plan, ffprobe_exec=_fake_ffprobe)
    assert handoff.verified is True
    assert handoff.post_seedvr2_unpad == plan.geometry.post_seedvr2_unpad
    assert handoff.out_sar == "8:9"
    assert handoff.vfi_policy == "rife_5994"

    # 3. Stage 3 Master NVENC command applies exact post_seedvr2_unpad crop before setsar + BT.709
    unpad_dict = handoff.post_seedvr2_unpad.model_dump()
    crop_expr = build_post_seedvr2_unpad_crop_filter(unpad_dict)
    assert crop_expr == f"crop=iw-{unpad_dict['left'] + unpad_dict['right']}:ih-{unpad_dict['top'] + unpad_dict['bottom']}:{unpad_dict['left']}:{unpad_dict['top']}"

    s3_cmd = build_stage3_master_nvenc_cmd(
        "concat.txt",
        "master.mp4",
        fps=NTSC_2997,
        sar="8:9",
        dar="4:3",
        post_seedvr2_unpad=unpad_dict,
    )
    vf_val = s3_cmd[s3_cmd.index("-vf") + 1]
    assert vf_val.startswith(crop_expr)
    assert "setsar=8/9:max=65535" in vf_val
    assert "color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv" in vf_val


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed in PATH",
)
def test_api_health_probe_cadence_and_premaster_endpoints(tmp_path: Path) -> None:
    """Verify /api/health tools, /probe-cadence, and /premaster registering a GREEN premaster."""
    src_mp4 = tmp_path / "concert_clip.mp4"
    gen = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=720x480:rate=30000/1001:duration=1.0",
            "-vf",
            "setsar=8/9",
            "-frames:v",
            "30",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src_mp4),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert gen.returncode == 0, gen.stderr

    def _fake_premaster_runner(
        src_path: Path,
        out_dir: Path,
        encode_cfg: PremasterEncodeConfig,
        cancel_ev: Any,
        progress_cb: Any,
    ) -> tuple[Any, SeedVR2HandoffManifest]:
        def _fake_pipe(_vs_cmd: list[str], _ff_cmd: list[str], tmp_out: Path) -> None:
            tmp_out.write_bytes(b"PREMASTER_10BIT_PAYLOAD")

        def _fake_verify_probe(_cmd: list[str], _timeout: float) -> tuple[int, str, str]:
            return (
                0,
                json.dumps(
                    {
                        "streams": [
                            {
                                "width": 736,
                                "height": 480,
                                "pix_fmt": "yuv420p10le",
                                "color_primaries": "bt709",
                                "color_transfer": "bt709",
                                "color_space": "bt709",
                                "color_range": "tv",
                                "sample_aspect_ratio": "8:9",
                                "r_frame_rate": "30000/1001",
                                "nb_read_packets": "30",
                                "field_order": "progressive",
                            }
                        ]
                    }
                ),
                "",
            )

        return run_premaster_pipeline(
            src_path,
            out_dir,
            encode_cfg=encode_cfg,
            cancel_event=cancel_ev,
            progress_cb=progress_cb,
            pipe_executor=_fake_pipe,
            ffprobe_exec=_fake_verify_probe,
        )

    settings = StudioSettings(
        app_data_dir=tmp_path / "appdata",
        session_token="adr04-m27-session",
        web_dist_dir=tmp_path / "missing_dist",
    )
    app = create_app(settings=settings, premaster_runner_cb=_fake_premaster_runner)
    client = TestClient(app)
    headers = {"X-Studio-Session": settings.session_token}

    # 1. GET /api/health reports ffmpeg, ffprobe, vspipe, vapoursynth, mpv
    health = client.get("/api/health", headers=headers)
    assert health.status_code == 200
    tools = health.json()["tools"]
    for name in ("ffmpeg", "ffprobe", "vspipe", "vapoursynth", "mpv"):
        assert name in tools
        assert isinstance(tools[name]["available"], bool)

    # 2. Scan anamorphic 720x480 DVD-like clip -> AMBER (AMARILLO)
    scan = client.post("/api/library/scan", headers=headers, json={"paths": [str(src_mp4)]})
    assert scan.status_code == 200
    assets = scan.json()
    assert len(assets) == 1
    asset = assets[0]
    assert asset["ai_readiness"] == "AMBER"
    assert asset["ai_traffic_light"] == "AMARILLO"

    # 3. POST /api/library/assets/{id}/probe-cadence returns full PremasterPlan
    probe_resp = client.post(
        f"/api/library/assets/{asset['id']}/probe-cadence",
        headers=headers,
        json={"hero_2x_mode": False},
    )
    assert probe_resp.status_code == 200
    plan_data = probe_resp.json()["plan"]
    assert plan_data["geometry"]["premaster_width"] == 736
    assert plan_data["geometry"]["seedvr2_target_width"] % 16 == 0
    assert Path(probe_resp.json()["plan_path"]).is_file()

    # 4. POST /api/library/assets/{id}/premaster runs runner and registers GREEN premaster
    pm_resp = client.post(
        f"/api/library/assets/{asset['id']}/premaster",
        headers=headers,
        json={"mode": "standard_2997p", "wait": True},
    )
    assert pm_resp.status_code == 200
    job = pm_resp.json()
    assert job["status"] == "done"
    assert job["premaster_asset_id"] is not None
    assert job["post_seedvr2_unpad"] is not None

    all_assets = client.get("/api/library/assets", headers=headers).json()
    pm_asset = next(a for a in all_assets if a["id"] == job["premaster_asset_id"])
    assert pm_asset["ai_readiness"] == "GREEN"
    assert pm_asset["ai_traffic_light"] == "VERDE"
    assert pm_asset["premaster_plan_path"] is not None


def test_premaster_pipe_drains_stderr_and_reaps_failed_child() -> None:
    _run_premaster_pipe(
        [sys.executable, "-c", "import sys; sys.stderr.write('x' * 200000); sys.stdout.write('video')"],
        [sys.executable, "-c", "import sys; assert sys.stdin.read() == 'video'; sys.stderr.write('y' * 200000)"],
        None,
    )
    with pytest.raises(RuntimeError, match="consumer failed"):
        _run_premaster_pipe(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            [sys.executable, "-c", "raise SystemExit('consumer failed')"],
            None,
        )


def test_premaster_pipe_cancellation_wakes_without_output() -> None:
    cancel = threading.Event()
    timer = threading.Timer(0.5, cancel.set)
    timer.start()
    try:
        with pytest.raises(RuntimeError, match="cancelado"):
            _run_premaster_pipe(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                [sys.executable, "-c", "import sys; sys.stdin.read()"],
                cancel,
            )
    finally:
        timer.cancel()
        timer.join()
