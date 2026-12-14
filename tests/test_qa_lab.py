"""End-to-end tests for Milestone 2.1 QA Lab, A/B Viewer, canary_start_sec & cost_ledger."""

from __future__ import annotations

import shutil
import subprocess
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from apps.api.config import StudioSettings
from apps.api.db.connection import StudioDatabase
from apps.api.main import create_app
from core.qa_lab.detectors import SeamAuditor, compute_checkerboard_hpr_db
from core.qa_lab.frame_extractor import FrameExtractor
from core.qa_lab.mp4_atoms import audit_mp4_atoms
from core.qa_lab.mpv_ipc import MpvIpcController
from core.qa_lab.runner import QALabRunner
from core.vsr_cloud.modal_app import NTSC_2997, decode_and_prescale_video
from core.vsr_cloud.rate_card import load_rate_card

FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _make_test_client(
    tmp_path: Path,
    *,
    session_token: str = "qa-lab-session-token-2026",
    orchestrator_kwargs: dict | None = None,
) -> tuple[TestClient, StudioSettings, dict[str, str]]:
    settings = StudioSettings(
        session_token=session_token,
        app_data_dir=tmp_path / "app_data",
    )
    app = create_app(settings, orchestrator_kwargs=orchestrator_kwargs)
    client = TestClient(app)
    headers = {"X-Studio-Session": session_token}
    return client, settings, headers


def _encode_bt709_10bit_mp4(
    dest: Path,
    *,
    width: int = 1800,
    height: int = 1200,
    frames: int = 6,
    source_filter: str | None = None,
) -> None:
    """Encode a real 10-bit BT.709 1-1-1 tv MP4 (+faststart) using libx265."""
    src = source_filter or f"testsrc2=size={width}x{height}:rate=30000/1001"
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
            src,
            "-frames:v",
            str(frames),
            "-vf",
            "setsar=1/1,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv,format=yuv420p10le",
            "-c:v",
            "libx265",
            "-preset",
            "ultrafast",
            "-crf",
            "26",
            "-pix_fmt",
            "yuv420p10le",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-color_range",
            "tv",
            "-x265-params",
            "log-level=error:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited",
            "-bsf:v",
            "hevc_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
            "-tag:v",
            "hvc1",
            "-movflags",
            "+write_colr+faststart",
            str(dest),
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")


def _webp_mean_rgb(webp_bytes: bytes) -> tuple[float, float, float]:
    """Decode lossless WebP bytes via FFmpeg into mean (R, G, B) in [0, 255]."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "webp_pipe",
            "-i",
            "pipe:0",
            "-vf",
            "scale=32:32,format=rgb24",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        input=webp_bytes,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    arr = np.frombuffer(proc.stdout, dtype=np.uint8).reshape(-1, 3)
    return float(arr[:, 0].mean()), float(arr[:, 1].mean()), float(arr[:, 2].mean())


@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="ffmpeg/ffprobe not installed")
def test_mp4_atoms_verifies_1800x1200_10bit_bt709_and_flags_mismatches(tmp_path: Path) -> None:
    """mp4_atoms validates 1800x1200 yuv420p10le BT.709 1-1-1 tv + faststart and catches errors."""
    master_mp4 = tmp_path / "sealed_master_10bit.mp4"
    _encode_bt709_10bit_mp4(master_mp4, width=1800, height=1200, frames=6)

    rep_ok = audit_mp4_atoms(
        master_mp4,
        expected_width=1800,
        expected_height=1200,
        expected_frames=6,
    )
    assert rep_ok.status == "PASS"
    assert rep_ok.width == 1800
    assert rep_ok.height == 1200
    assert rep_ok.pix_fmt == "yuv420p10le"
    assert rep_ok.color_primaries == "bt709"
    assert rep_ok.color_trc == "bt709"
    assert rep_ok.color_space == "bt709"
    assert rep_ok.color_range == "tv"
    assert rep_ok.nb_read_packets == 6
    assert rep_ok.corrupt_packets == 0
    assert rep_ok.zero_size_packets == 0
    assert rep_ok.iso_bmff.is_mp4 is True
    assert rep_ok.iso_bmff.moov_before_mdat is True

    # Wrong expected packet count must trigger FAIL
    rep_bad_count = audit_mp4_atoms(
        master_mp4,
        expected_width=1800,
        expected_height=1200,
        expected_frames=129,
    )
    assert rep_bad_count.status == "FAIL"
    assert any(c.name == "packet_count" and c.status == "FAIL" for c in rep_bad_count.checks)


@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="ffmpeg/ffprobe not installed")
def test_seam_auditor_detects_boundary_luma_chroma_jump(tmp_path: Path) -> None:
    """SeamAuditor flags abrupt luma/chroma step at boundary 9|10 and passes smooth clips."""
    seam_clip = tmp_path / "seam_jump.mkv"
    # Frames 0..9 dark navy, frames 10..19 bright ice-cyan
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
            "color=c=0x101830:s=160x120:r=30000/1001:d=0.333667",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x88e8ff:s=160x120:r=30000/1001:d=0.333667",
            "-filter_complex",
            "[0:v]trim=start_frame=0:end_frame=10,setpts=PTS-STARTPTS[a];"
            "[1:v]trim=start_frame=0:end_frame=10,setpts=PTS-STARTPTS[b];"
            "[a][b]concat=n=2:v=1:a=0",
            "-c:v",
            "ffv1",
            str(seam_clip),
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")

    auditor = SeamAuditor()
    report = auditor.audit(
        seam_clip,
        total_frames=20,
        fps=NTSC_2997,
        boundary_frames=[10],
    )
    assert report.seams_checked == 1
    assert report.status in ("WARN", "FAIL")
    assert len(report.alerts) == 1
    alert = report.alerts[0]
    assert alert.frame == 10
    assert alert.pair_label == "9|10"
    assert alert.delta_luma > 0.35
    assert alert.timestamp_sec == pytest.approx(10 / float(NTSC_2997), abs=0.01)

    # Smooth clip passes
    smooth_clip = tmp_path / "smooth.mkv"
    proc2 = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x2a4470:s=160x120:r=30000/1001",
            "-frames:v",
            "20",
            "-c:v",
            "ffv1",
            str(smooth_clip),
        ],
        capture_output=True,
        check=False,
    )
    assert proc2.returncode == 0
    rep_smooth = auditor.audit(smooth_clip, total_frames=20, fps=NTSC_2997, boundary_frames=[10])
    assert rep_smooth.status == "PASS"
    assert rep_smooth.max_delta_luma < 0.01


def test_fft_2d_anti_checkerboard_distinguishes_clean_from_checkerboard() -> None:
    """2D FFT detector scores smooth gradients low (<15 dB) and 2x2 checkerboard high."""
    y_grid, x_grid = np.mgrid[0:256, 0:256].astype(np.float32)
    smooth = 0.2 + 0.5 * (x_grid / 255.0) + 0.2 * np.sin(y_grid / 18.0)
    hpr_clean = compute_checkerboard_hpr_db(smooth)
    assert hpr_clean < 15.0

    checker = ((np.arange(256)[:, None] + np.arange(256)[None, :]) % 2).astype(np.float32)
    noisy_checker = np.clip(0.35 + 0.25 * checker + 0.05 * (x_grid / 255.0), 0.0, 1.0)
    hpr_checker = compute_checkerboard_hpr_db(noisy_checker)
    assert hpr_checker > 20.0


@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="ffmpeg/ffprobe not installed")
def test_frame_extractor_generates_lossless_webp_1800x1200_with_lru_cache(tmp_path: Path) -> None:
    """FrameExtractor converts BT.601 DVD premaster via zscale -> 1800x1200 Lossless WebP + LRU."""
    premaster = tmp_path / "dvd_premaster_bt601.mkv"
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
            "testsrc2=size=720x480:rate=30000/1001",
            "-frames:v",
            "8",
            "-vf",
            "format=yuv420p",
            "-color_primaries",
            "smpte170m",
            "-color_trc",
            "bt709",
            "-colorspace",
            "smpte170m",
            "-color_range",
            "tv",
            "-c:v",
            "ffv1",
            str(premaster),
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")

    extractor = FrameExtractor(max_cache_entries=64, prefetch_radius=2)
    try:
        webp_data = extractor.extract_frame(
            premaster,
            2,
            target_w=1800,
            target_h=1200,
            start_sec=0.0,
            fps=NTSC_2997,
            trigger_prefetch=False,
        )
        assert webp_data[:4] == b"RIFF"
        assert webp_data[8:12] == b"WEBP"
        assert b"VP8L" in webp_data[:24]  # Strictly WebP Lossless bitstream
        assert extractor.cache_size() == 1

        # Verify scaled geometry with ffprobe
        webp_file = tmp_path / "frame_0002.webp"
        webp_file.write_bytes(webp_data)
        probe = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "csv=p=0",
                str(webp_file),
            ],
            text=True,
        ).strip()
        assert probe == "1800,1200"

        # Cache hit returns identical bytes immediately
        cached = extractor.extract_frame(
            premaster,
            2,
            target_w=1800,
            target_h=1200,
            start_sec=0.0,
            fps=NTSC_2997,
            trigger_prefetch=False,
        )
        assert cached == webp_data
    finally:
        extractor.close()


@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="ffmpeg/ffprobe not installed")
def test_decode_and_prescale_start_sec_seeks_and_validates_duration(tmp_path: Path) -> None:
    """decode_and_prescale_video seeks accurately to start_sec and rejects start_sec >= duration."""
    clip = tmp_path / "two_color_4s.mkv"
    # First 2s solid blue (0x1020e0), next 2s solid cyan-green (0x20e090)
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
            "color=c=0x1020e0:s=64x64:r=30000/1001:d=2.0",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x20e090:s=64x64:r=30000/1001:d=2.0",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0",
            "-c:v",
            "ffv1",
            str(clip),
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0

    ref_t0, _, _ = decode_and_prescale_video(
        clip,
        target_h=32,
        target_w=32,
        start_sec=0.0,
        max_frames=5,
        force_cfr_fps=NTSC_2997,
        device="cpu",
    )
    ref_t2, _, _ = decode_and_prescale_video(
        clip,
        target_h=32,
        target_w=32,
        start_sec=2.2,
        max_frames=5,
        force_cfr_fps=NTSC_2997,
        device="cpu",
    )
    # At t=0 blue channel dominates; at t=2.2s green channel dominates
    assert float(ref_t0[0, :, :, 2].mean()) > float(ref_t0[0, :, :, 1].mean()) + 0.3
    assert float(ref_t2[0, :, :, 1].mean()) > float(ref_t2[0, :, :, 2].mean()) + 0.15

    # Exceeding duration must raise ValueError
    with pytest.raises(ValueError, match="exceeds video duration"):
        decode_and_prescale_video(
            clip,
            target_h=32,
            target_w=32,
            start_sec=9.0,
            max_frames=5,
            force_cfr_fps=NTSC_2997,
            device="cpu",
        )


@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="ffmpeg/ffprobe not installed")
def test_canary_start_sec_cost_ledger_qa_report_and_ab_viewer_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end: canary_start_sec + target_w=1800 + cost_ledger + QA report + aligned A/B WebP."""
    premaster = tmp_path / "concert_4s_premaster.mkv"
    master_mp4 = tmp_path / "concert_canary_129f.mp4"

    # Premaster: 0..2s blue (0x1020e0), 2..4s green-cyan (0x20e090)
    proc_pre = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x1020e0:s=320x240:r=30000/1001:d=2.0",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x20e090:s=320x240:r=30000/1001:d=2.0",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0",
            "-c:v",
            "ffv1",
            str(premaster),
        ],
        capture_output=True,
        check=False,
    )
    assert proc_pre.returncode == 0

    # Master: 6 frames of matching green-cyan (with slight variation so visual gate passes cleanly)
    _encode_bt709_10bit_mp4(
        master_mp4,
        width=1800,
        height=1200,
        frames=6,
        source_filter="color=c=0x20e090:s=1800x1200:rate=30000/1001,geq=r='r(X,Y)':g='min(255,g(X,Y)+mod(X,12))':b='b(X,Y)'",
    )
    master_bytes = master_mp4.read_bytes()

    spawn_payloads: list[dict] = []
    poll_calls = {"n": 0}

    def fake_spawn_canary(**kwargs) -> str:
        spawn_payloads.append(kwargs)
        return "fc-canary-start-sec-01"

    def fake_call_result(call_id: str) -> dict:
        poll_calls["n"] += 1
        if poll_calls["n"] == 1:
            raise TimeoutError("running on RTX-PRO-6000")
        return {
            "status": "PASS",
            "verified_frames": 6,
            "remote_output_relpath": "canary/concert_4s_premaster/concert_canary_129f.mp4",
            "peak_host_ram_gib": 3.85,
            "peak_vram_gb": 12.4,
            "elapsed_s": 42.0,
            "start_sec": 2.2,
        }

    client, settings, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "upload_file_cb": lambda _lp, _rp: None,
            "spawn_canary_cb": fake_spawn_canary,
            "call_result_cb": fake_call_result,
            "download_stream_cb": lambda _rel: [master_bytes],
            "verify_mp4_cb": lambda p: 6 if p.is_file() else 0,
            "watch_poll_interval_s": 0.02,
            "auto_watch": True,
        },
    )

    with client:
        # 1. Scan premaster into library
        scan = client.post("/api/library/scan", headers=headers, json={"paths": [str(premaster)]})
        assert scan.status_code == 200
        asset_id = scan.json()[0]["id"]

        # 2. Reject canary_start_sec exceeding duration
        too_late = client.post(
            "/api/batches",
            headers=headers,
            json={
                "name": "Canario Fuera de Rango",
                "asset_ids": [asset_id],
                "preset_id": "canary-129f",
                "max_usd_cap": 0.40,
                "canary_start_sec": 99.0,
                "dispatch_cloud": True,
            },
        )
        assert too_late.status_code == 400

        # 3. Launch Canary at 2.2s -> must propagate start_sec=2.2 and target_w=1800
        launched = client.post(
            "/api/batches",
            headers=headers,
            json={
                "name": "Canario desde 00:02.2",
                "asset_ids": [asset_id],
                "preset_id": "canary-129f",
                "max_usd_cap": 0.40,
                "canary_start_sec": 2.2,
                "dispatch_cloud": True,
            },
        )
        assert launched.status_code == 201
        batch = launched.json()
        batch_id = batch["id"]
        song_id = batch["songs"][0]["id"]
        assert spawn_payloads[0]["target_w"] == 1800
        assert spawn_payloads[0]["target_h"] == 1200
        assert spawn_payloads[0]["start_sec"] == pytest.approx(2.2)

        # Wait for background watcher to download and finalize
        deadline = time.monotonic() + 4.0
        detail = {}
        while time.monotonic() < deadline:
            detail = client.get(f"/api/batches/{batch_id}", headers=headers).json()
            if detail["status"] == "done":
                break
            time.sleep(0.03)
        assert detail["status"] == "done"

        # 4. Verify cost_ledger, batches.actual_usd, cloud/status spent_today_usd, and cost.tick
        expected_usd = round(42.0 * load_rate_card().worker_usd_per_sec(), 6)
        assert detail["actual_usd"] == pytest.approx(expected_usd, abs=1e-6)
        assert detail["songs"][0]["actual_usd"] == pytest.approx(expected_usd, abs=1e-6)

        db: StudioDatabase = client.app.state.db
        with db.read_conn() as conn:
            ledger_rows = conn.execute(
                "SELECT stage, usd_amount, duration_s FROM cost_ledger WHERE batch_id = ?",
                (batch_id,),
            ).fetchall()
        assert len(ledger_rows) == 1
        assert ledger_rows[0]["stage"] == "canary_129f"
        assert float(ledger_rows[0]["usd_amount"]) == pytest.approx(expected_usd, abs=1e-6)
        assert float(ledger_rows[0]["duration_s"]) == pytest.approx(42.0)

        cloud_status = client.get("/api/cloud/status", headers=headers).json()
        assert cloud_status["spent_today_usd"] == pytest.approx(expected_usd, abs=1e-6)

        events = db.fetch_events_since(0, limit=200)
        assert any(
            e["type"] == "cost.tick" and e["payload"].get("actual_usd") == pytest.approx(expected_usd, abs=1e-6)
            for e in events
        )

        # 5. Endpoints require X-Studio-Session
        assert client.get(f"/api/qa/{song_id}/report").status_code == 403
        assert client.get(f"/api/viewer/{song_id}/frame?track=master&frame=0").status_code == 403

        # 6. GET /api/qa/{song_id}/report executes QALabRunner and writes qa_report.json
        qa_resp = client.get(f"/api/qa/{song_id}/report", headers=headers)
        assert qa_resp.status_code == 200
        qa_data = qa_resp.json()
        assert qa_data["song_id"] == song_id
        assert qa_data["canary_start_sec"] == pytest.approx(2.2)
        assert qa_data["atoms"]["width"] == 1800
        assert qa_data["atoms"]["height"] == 1200
        assert qa_data["atoms"]["pix_fmt"] == "yuv420p10le"
        assert qa_data["atoms"]["color_primaries"] == "bt709"
        assert qa_data["atoms"]["nb_read_packets"] == 6
        assert qa_data["telemetry"]["peak_host_ram_gib"] == pytest.approx(3.85)
        assert qa_data["telemetry"]["peak_vram_gb"] == pytest.approx(12.4)
        assert Path(qa_data["report_path"]).is_file()
        assert (settings.resolved_outputs_dir / "canary" / "qa_report.json").is_file()

        # 7. GET /api/viewer/{song_id}/frame returns Lossless WebP with canary_start_sec alignment
        master_frame_resp = client.get(
            f"/api/viewer/{song_id}/frame?track=master&frame=0", headers=headers
        )
        assert master_frame_resp.status_code == 200
        assert master_frame_resp.headers["content-type"] == "image/webp"
        assert master_frame_resp.headers["cache-control"] == "max-age=3600"
        assert master_frame_resp.content[:4] == b"RIFF"
        assert b"VP8L" in master_frame_resp.content[:24]

        premaster_frame_resp = client.get(
            f"/api/viewer/{song_id}/frame?track=premaster&frame=0", headers=headers
        )
        assert premaster_frame_resp.status_code == 200
        assert premaster_frame_resp.headers["content-type"] == "image/webp"
        assert premaster_frame_resp.content[:4] == b"RIFF"
        assert b"VP8L" in premaster_frame_resp.content[:24]

        # Premaster frame 0 MUST be aligned to canary_start_sec=2.2s (green-cyan, NOT 0.0s blue!)
        pre_r, pre_g, pre_b = _webp_mean_rgb(premaster_frame_resp.content)
        mst_r, mst_g, mst_b = _webp_mean_rgb(master_frame_resp.content)
        assert pre_g > pre_b + 30.0, f"Premaster frame 0 was not aligned to 2.2s: RGB=({pre_r},{pre_g},{pre_b})"
        assert mst_g > mst_b + 30.0

        # 8. POST /api/viewer/{song_id}/mpv degrades gracefully when mpv.exe is absent
        monkeypatch.setattr(shutil, "which", lambda _name: None)
        mpv_resp = client.post(
            f"/api/viewer/{song_id}/mpv",
            headers=headers,
            json={"action": "open", "pts_s": 0.0},
        )
        assert mpv_resp.status_code == 200
        mpv_data = mpv_resp.json()
        assert mpv_data["mpv_available"] is False
        assert mpv_data["ok"] is False


@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="ffmpeg/ffprobe not installed")
def test_qa_lab_runner_writes_default_qa_report_json_beside_video(tmp_path: Path) -> None:
    """QALabRunner writes qa_report.json atomically next to output video with exit_code=0 on PASS."""
    master = tmp_path / "song_master.mp4"
    _encode_bt709_10bit_mp4(master, width=1800, height=1200, frames=6)

    runner = QALabRunner()
    report = runner.run(
        master,
        expected_width=1800,
        expected_height=1200,
        expected_frames=6,
    )
    expected_json = tmp_path / "qa_report.json"
    assert expected_json.is_file()
    assert report.verdict == "PASS"
    assert report.exit_code == 0
    assert not list(tmp_path.glob("*.tmp"))

    # Verify MpvIpcController status returns structured result without crashing
    mpv_status = MpvIpcController(configured_mpv_path=str(tmp_path / "missing_mpv.exe")).status()
    assert mpv_status.action == "status"
    assert isinstance(mpv_status.mpv_available, bool)
    assert isinstance(Fraction(30000, 1001), Fraction)


@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="ffmpeg/ffprobe not installed")
def test_mp4_atoms_passes_bt709_vui_nclc_and_sar_dar_8_9_with_3layers(tmp_path: Path) -> None:
    """A 10-bit 1800x1200 MP4 encoded with all 3 BT.709 layers + SAR 8:9 / DAR 4:3 must PASS."""
    from core.vsr_cloud.modal_app import build_stage3_master_nvenc_cmd

    sealed = tmp_path / "dvd_ntsc_sealed_8_9.mp4"
    production = build_stage3_master_nvenc_cmd(
        "unused.txt", str(sealed), sar="8:9", dar="4:3",
    )
    metadata = []
    for option in (
        "-color_primaries", "-color_trc", "-colorspace", "-color_range",
        "-bsf:v", "-aspect", "-tag:v", "-movflags",
    ):
        metadata.extend([option, production[production.index(option) + 1]])
    proc = subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=1800x1200:rate=30000/1001",
            "-frames:v", "6",
            "-vf", production[production.index("-vf") + 1],
            "-c:v", "libx265", "-preset", "ultrafast", "-crf", "26",
            "-pix_fmt", "yuv420p10le",
            *metadata, str(sealed),
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")

    rep = audit_mp4_atoms(
        sealed,
        expected_width=1800,
        expected_height=1200,
        expected_frames=6,
        expected_sar="8:9",
        expected_dar="4:3",
    )
    checks_by_name = {c.name: c for c in rep.checks}
    assert checks_by_name["bt709_vui_nclc"].status == "PASS"
    assert checks_by_name["sar_dar"].status == "PASS"
    assert checks_by_name["mp4_faststart_moov"].status == "PASS"
    assert rep.sar == "8:9"
    assert rep.dar == "4:3"
    assert rep.status == "PASS"
    from core.vsr_cloud.modal_app import probe_video_stream_metadata

    concat = tmp_path / "segment-list.txt"
    concat.write_text(f"file '{sealed.as_posix()}'\n", encoding="utf-8")
    metadata = probe_video_stream_metadata(concat, concat=True)
    assert (metadata["width"], metadata["height"], metadata["sar"], metadata["dar"]) == (
        1800, 1200, "8:9", "4:3",
    )



@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="ffmpeg/ffprobe not installed")
def test_sar_dar_pass_for_rescaled_canvas_and_undeclared_source_sar(tmp_path: Path) -> None:
    """resolve_output_sar_dar and audit_mp4_atoms must PASS coherent SAR/DAR and avoid false WARN."""
    from core.vsr_cloud.modal_app import build_hevc_bt709_metadata_bsf, resolve_output_sar_dar

    # 1. Coherent SAR/DAR resolution across DVD NTSC, square-pixel 4:3, and undeclared SAR
    assert resolve_output_sar_dar(1800, 1200, sar="1:1", dar="4:3", source_sar="8:9", source_dar="4:3") == ("8:9", "4:3")
    assert resolve_output_sar_dar(1800, 1200, sar="1:1", dar="4:3") == ("8:9", "4:3")
    assert resolve_output_sar_dar(1800, 1200, sar="0:1", dar="720:480") == ("1:1", "3:2")
    assert resolve_output_sar_dar(1800, 1200, sar="", dar="") == ("1:1", "3:2")

    assert resolve_output_sar_dar(1800, 1200, dar="3:2", source_sar="8:9") == ("1:1", "3:2")
    assert resolve_output_sar_dar(1800, 1200, sar="N/A", dar="4:3") == ("8:9", "4:3")
    assert resolve_output_sar_dar(1800, 1200, sar="89:100", dar="4:3") == ("8:9", "4:3")

    # 2. 1800x1200 sealed at 1:1 / 3:2 must PASS against unreduced "720:480" & undeclared "0:1"
    mp4_3_2 = tmp_path / "sealed_3_2.mp4"
    _encode_bt709_10bit_mp4(mp4_3_2, width=1800, height=1200, frames=4)
    rep_unreduced = audit_mp4_atoms(
        mp4_3_2,
        expected_width=1800,
        expected_height=1200,
        expected_frames=4,
        expected_sar="0:1",
        expected_dar="720:480",
    )
    checks_unreduced = {c.name: c for c in rep_unreduced.checks}
    assert checks_unreduced["sar_dar"].status == "PASS"
    assert rep_unreduced.status == "PASS"

    # 3. 1800x1200 sealed at 8:9 / 4:3 must PASS against square-pixel 640x480 (SAR=1:1, DAR=4:3)
    mp4_4_3 = tmp_path / "sealed_4_3.mp4"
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
            "testsrc2=size=1800x1200:rate=30000/1001",
            "-frames:v",
            "4",
            "-vf",
            "setsar=8/9,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv,format=yuv420p10le",
            "-c:v",
            "libx265",
            "-preset",
            "ultrafast",
            "-crf",
            "26",
            "-pix_fmt",
            "yuv420p10le",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-color_range",
            "tv",
            "-bsf:v",
            build_hevc_bt709_metadata_bsf("8:9"),
            "-aspect",
            "4:3",
            "-tag:v",
            "hvc1",
            "-movflags",
            "+write_colr+faststart",
            str(mp4_4_3),
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")

    rep_rescaled = audit_mp4_atoms(
        mp4_4_3,
        expected_width=1800,
        expected_height=1200,
        expected_frames=4,
        expected_sar="1:1",
        expected_dar="4:3",
    )
    assert {c.name: c for c in rep_rescaled.checks}["sar_dar"].status == "PASS"
    assert rep_rescaled.status == "PASS"

    # 4. Genuine DAR mismatch (3:2 output when expected_dar is 4:3) still triggers WARN
    rep_mismatch = audit_mp4_atoms(
        mp4_3_2,
        expected_width=1800,
        expected_height=1200,
        expected_frames=4,
        expected_sar="1:1",
        expected_dar="4:3",
    )
    assert {c.name: c for c in rep_mismatch.checks}["sar_dar"].status == "WARN"


def test_clear_cache_during_decode_does_not_restore_stale_webp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    path = tmp_path / "source.mp4"
    extractor = FrameExtractor(prefetch_radius=0)
    started = Event()
    release = Event()

    def decode(*args, **kwargs):
        started.set()
        assert release.wait(timeout=5)
        return b"old frame"

    monkeypatch.setattr(extractor, "get_source_meta", lambda _: SimpleNamespace(fps=NTSC_2997))
    monkeypatch.setattr(extractor, "_decode_single_webp", decode)
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(extractor.extract_frame, path, 0)
        try:
            assert started.wait(timeout=5)
            extractor.clear_cache([path])
        finally:
            release.set()
        assert pending.result(timeout=5) == b"old frame"
    assert extractor.cache_size() == 0
    extractor.close()


@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="ffmpeg/ffprobe not installed")
def test_qa_visual_black_frame_contrasted_against_premaster_avoids_false_fail(
    tmp_path: Path,
) -> None:
    """black_frame degrades to PASS when Premaster is also dark, and stays FAIL when Premaster is bright."""
    from core.qa_lab.detectors import VisualMetrics

    def _make_intro_blackout_clip(path: Path, intro_expr: str) -> None:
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
                intro_expr,
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=160x120:rate=30000/1001:d=0.5",
                "-filter_complex",
                "[0:v]trim=start_frame=0:end_frame=4,setpts=PTS-STARTPTS[a];"
                "[1:v]trim=start_frame=0:end_frame=8,setpts=PTS-STARTPTS[b];"
                "[a][b]concat=n=2:v=1:a=0",
                "-c:v",
                "ffv1",
                str(path),
            ],
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr.decode(errors="replace")

    master_black = tmp_path / "master_blackout.mkv"
    premaster_black = tmp_path / "premaster_blackout.mkv"
    premaster_bright = tmp_path / "premaster_bright.mkv"
    _make_intro_blackout_clip(master_black, "color=c=0x000000:s=160x120:r=30000/1001:d=0.25")
    _make_intro_blackout_clip(premaster_black, "color=c=0x020202:s=160x120:r=30000/1001:d=0.25")
    _make_intro_blackout_clip(premaster_bright, "testsrc2=size=160x120:rate=30000/1001:d=0.25")

    vm = VisualMetrics()

    # 1. Legitimate concert blackout (both Master and Premaster are dark) -> PASS
    rep_legit = vm.fast_gate(
        master_black,
        total_frames=12,
        fps=NTSC_2997,
        sample_count=4,
        premaster_path=premaster_black,
    )
    assert rep_legit.status == "PASS"
    assert rep_legit.black_frames_detected == 0
    assert any(
        a.category == "black_frame" and a.status == "PASS" and "Apagon legitimo" in a.message
        for a in rep_legit.alerts
    )

    # 2. Genuine AI black-screen regression (Master is black, Premaster is bright) -> FAIL
    rep_real_fail = vm.fast_gate(
        master_black,
        total_frames=12,
        fps=NTSC_2997,
        sample_count=4,
        premaster_path=premaster_bright,
    )
    assert rep_real_fail.status == "FAIL"
    assert rep_real_fail.black_frames_detected >= 1
    assert any(a.category == "black_frame" and a.status == "FAIL" for a in rep_real_fail.alerts)


@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="ffmpeg/ffprobe not installed")
def test_qa_seam_auditor_contrasts_against_premaster_camera_cut(tmp_path: Path) -> None:
    """SeamAuditor degrades FAIL -> PASS when Premaster has the same camera cut/flash, but fails synthetic seams."""
    cut_master = tmp_path / "master_cut.mkv"
    cut_premaster = tmp_path / "premaster_cut.mkv"
    smooth_premaster = tmp_path / "premaster_smooth.mkv"

    for out_p in (cut_master, cut_premaster):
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
                "color=c=0x101830:s=160x120:r=30000/1001:d=0.333667",
                "-f",
                "lavfi",
                "-i",
                "color=c=0x88e8ff:s=160x120:r=30000/1001:d=0.333667",
                "-filter_complex",
                "[0:v]trim=start_frame=0:end_frame=10,setpts=PTS-STARTPTS[a];"
                "[1:v]trim=start_frame=0:end_frame=10,setpts=PTS-STARTPTS[b];"
                "[a][b]concat=n=2:v=1:a=0",
                "-c:v",
                "ffv1",
                str(out_p),
            ],
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr.decode(errors="replace")

    proc_s = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x2a4470:s=160x120:r=30000/1001",
            "-frames:v",
            "20",
            "-c:v",
            "ffv1",
            str(smooth_premaster),
        ],
        capture_output=True,
        check=False,
    )
    assert proc_s.returncode == 0

    auditor = SeamAuditor()

    # 1. Cut present in Premaster at 9|10 -> degraded to PASS ("corte/flash presente en origen")
    rep_origin_cut = auditor.audit(
        cut_master,
        total_frames=20,
        fps=NTSC_2997,
        boundary_frames=[10],
        premaster_path=cut_premaster,
    )
    assert rep_origin_cut.status == "PASS"
    assert len(rep_origin_cut.alerts) == 1
    assert rep_origin_cut.alerts[0].status == "PASS"
    assert "corte/flash presente en origen" in rep_origin_cut.alerts[0].message
    assert rep_origin_cut.alerts[0].source_delta_luma is not None
    assert rep_origin_cut.alerts[0].source_delta_luma >= 0.65 * rep_origin_cut.alerts[0].delta_luma

    # 2. Synthetic seam defect absent in Premaster -> stays FAIL
    rep_real_seam = auditor.audit(
        cut_master,
        total_frames=20,
        fps=NTSC_2997,
        boundary_frames=[10],
        premaster_path=smooth_premaster,
    )
    assert rep_real_seam.status == "FAIL"
    assert rep_real_seam.alerts[0].status == "FAIL"
    assert rep_real_seam.alerts[0].source_delta_luma is not None
    assert rep_real_seam.alerts[0].source_delta_luma < 0.05

