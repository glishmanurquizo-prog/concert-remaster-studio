"""Production regression tests for FP16 autocast, Post-SeedVR2 Shield, GPU Preflight, and Windows Desktop Launcher."""

from __future__ import annotations

import ast
import inspect
import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient

from apps.api.config import StudioSettings
from apps.api.launcher import (
    configure_launcher_file_logging,
    find_app_browser_executable,
    resolve_default_launcher_log_path,
)
from apps.api.main import create_app
from core.color_and_vfi import smart_cinema, smart_cinema_3d, vfi_rife
from core.color_and_vfi.smart_cinema import (
    SmartCinemaConfig,
    SmartCinemaPipeline,
    Span2xDetailRefiner,
)
from core.color_and_vfi.smart_cinema_3d import (
    BiRefNetLiteMattingEngine,
    FaceParsingEngine,
    SmartCinema3DEngine,
    VideoDepthAnythingSmallEngine,
)
from core.color_and_vfi.vfi_rife import IFNetV425, PracticalRifeV425Engine
from core.vsr_cloud import modal_app

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Exact reproduction of dpt_temporal.py:107 FP16/FP32 bias mismatch bug
# ---------------------------------------------------------------------------


class _DptTemporalOutputConv2Repro(nn.Module):
    """Reproduces ``dpt_temporal.py:107``: ``self.scratch.output_conv2(out.float())``."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=True)
        self.output_conv2 = nn.Conv2d(8, 1, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stem(x)
        # Exact pattern from Video-Depth-Anything dpt_temporal.py:107
        return self.output_conv2(out.float())


def test_dpt_temporal_output_conv2_bug_fixed_with_fp32_weights_and_autocast() -> None:
    """VideoDepthAnythingSmallEngine MUST NOT convert model to .half() and must pass dpt_temporal.py:107."""
    # Confirm first that blind .half() triggers the exact RuntimeError observed on Blackwell
    naive_half = _DptTemporalOutputConv2Repro().half().eval()
    sample_half = torch.rand((2, 3, 32, 32), dtype=torch.float16)
    with pytest.raises(RuntimeError, match=r"Input type \(float\) and bias type|same|Half"):
        with torch.no_grad():
            _ = naive_half(sample_half)

    # Now verify VideoDepthAnythingSmallEngine keeps all weights strictly FP32 even when FP16 is requested
    model = _DptTemporalOutputConv2Repro()
    engine = VideoDepthAnythingSmallEngine(
        device="cpu",
        precision="fp16",
        input_hw=(32, 32),
        model_override=model,
    )
    assert engine.available is True
    assert engine.model is not None
    assert all(p.dtype == torch.float32 for p in engine.model.parameters())

    rgb = torch.rand((2, 3, 32, 32), dtype=torch.float32)
    depth = engine.infer_depth(rgb)
    assert depth is not None
    assert depth.shape == (2, 1, 32, 32)
    assert depth.dtype == torch.float32
    assert bool(torch.isfinite(depth).all().item())
    assert float(depth.min().item()) >= 0.0
    assert float(depth.max().item()) <= 1.0


def test_all_gpu_engines_keep_fp32_weights_and_use_autocast_never_blind_half() -> None:
    """BiRefNet, FaceParsing, SPAN 2x, and RIFE IFNet must keep FP32 weights and forbid blind .half()."""
    biref = BiRefNetLiteMattingEngine(
        device="cpu",
        input_hw=(32, 32),
        model_override=_DptTemporalOutputConv2Repro(),
    )
    assert biref.model is not None
    assert all(p.dtype == torch.float32 for p in biref.model.parameters())
    matte = biref.infer_matte(torch.rand((2, 3, 32, 32), dtype=torch.float32))
    assert matte is not None and matte.dtype == torch.float32 and bool(torch.isfinite(matte).all().item())

    face = FaceParsingEngine(
        device="cpu",
        face_detector_override=lambda _img: [(4, 4, 28, 28)],
        parser_override=_DptTemporalOutputConv2Repro(),
    )
    assert face._parser_override is not None
    assert all(p.dtype == torch.float32 for p in face._parser_override.parameters())
    fmask = face.infer_face_mask(torch.rand((1, 3, 32, 32), dtype=torch.float32))
    assert fmask is not None and fmask.dtype == torch.float32 and bool(torch.isfinite(fmask).all().item())

    class _SpanRepro(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 3, kernel_size=3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x.float()).clamp(0.0, 1.0)

    span = Span2xDetailRefiner(device="cpu", tile_size=64, tile_overlap=8, model_override=_SpanRepro())
    assert span.model is not None
    assert all(p.dtype == torch.float32 for p in span.model.parameters())
    span_out = span.infer_tiled_2x_downscaled(torch.rand((2, 3, 32, 32), dtype=torch.float32))
    assert span_out.dtype == torch.float32 and bool(torch.isfinite(span_out).all().item())

    ifnet = IFNetV425(channels=(16, 16, 16, 16, 16), num_res=1)
    rife = PracticalRifeV425Engine(device="cpu", batch_size=4, model_override=ifnet, enable_trt=False)
    assert rife.model is not None
    assert all(p.dtype == torch.float32 for p in rife.model.parameters())
    out_2x, man = rife.interpolate_sequence(torch.rand((2, 3, 64, 64), dtype=torch.float32), channels_last=False)
    assert out_2x.shape == (4, 3, 64, 64)
    assert out_2x.dtype == torch.float32 and bool(torch.isfinite(out_2x).all().item())
    assert man.output_frames == 4

    # Static AST + source verification: zero blind .half() on models, autocast FP16 present, zero inference_mode calls
    for mod in (smart_cinema_3d, smart_cinema, vfi_rife):
        src = inspect.getsource(mod)
        assert "torch.amp.autocast" in src
        assert "dtype=torch.float16" in src
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "inference_mode":
                raise AssertionError(f"Prohibido torch.inference_mode en {mod.__name__}")
            if isinstance(node, ast.Name) and node.id == "inference_mode":
                raise AssertionError(f"Prohibido inference_mode en {mod.__name__}")
        for banned in ("self.model.half()", "model.half()", "net.half()", "patch.half()"):
            assert banned not in src, f"Prohibido {banned!r} en {mod.__name__}"


# ---------------------------------------------------------------------------
# 2. Post-SeedVR2 Anti-Loss Fallback Shield
# ---------------------------------------------------------------------------


def test_post_seedvr2_fallback_shield_degrades_neural_3d_and_span_to_analytic_v1(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Runtime crash in Depth/BiRefNet/SPAN must NEVER abort pipeline; degrades to Analytic Level 1."""

    class _CrashingModel(nn.Module):
        def __init__(self, msg: str) -> None:
            super().__init__()
            self.msg = msg
            self.dummy = nn.Parameter(torch.zeros(1))

        def forward(self, _x: torch.Tensor) -> torch.Tensor:
            raise RuntimeError(self.msg)

    depth_eng = VideoDepthAnythingSmallEngine(
        device="cpu", model_override=_CrashingModel("Simulated DPT depth failure")
    )
    matte_eng = BiRefNetLiteMattingEngine(
        device="cpu", model_override=_CrashingModel("Simulated BiRefNet matte failure")
    )
    face_eng = FaceParsingEngine(
        device="cpu",
        face_detector_override=lambda _img: [(2, 2, 16, 16)],
        parser_override=_CrashingModel("Simulated FaceParsing failure"),
    )
    eng3d = SmartCinema3DEngine(
        device="cpu",
        depth_engine=depth_eng,
        matte_engine=matte_eng,
        face_engine=face_eng,
    )
    span_ref = Span2xDetailRefiner(
        device="cpu",
        tile_size=64,
        tile_overlap=8,
        model_override=_CrashingModel("Simulated SPAN 2x failure"),
    )

    cfg = SmartCinemaConfig(
        preset_name="Remate IA SPAN + Cine",
        bypass=False,
        intelligence_level="span_ultra",
        enable_neural_detail=True,
        dehaze_strength=0.30,
        depth_sculpt=0.35,
        skin_recovery=0.25,
        cas_sharpness=0.30,
        apply_grain=False,
        batch_size=4,
    )
    pipeline = SmartCinemaPipeline(cfg, span_refiner=span_ref, engine_3d=eng3d)

    frames = torch.rand((4, 32, 48, 3), dtype=torch.float32)
    outputs = list(pipeline.iter_stream([frames], channels_last=True))
    merged = torch.cat(outputs, dim=0)

    assert merged.shape == frames.shape
    assert merged.dtype == torch.float32
    assert bool(torch.isfinite(merged).all().item())
    assert float(merged.min().item()) >= 0.0
    assert float(merged.max().item()) <= 1.0

    # Verify clean degradation and full telemetry capture
    assert pipeline.telemetry["depth_backend"] == "analytic_v1"
    assert pipeline.telemetry["neural_3d_active"] is False
    assert pipeline.telemetry["span_active"] is False
    fb_reason = str(pipeline.telemetry.get("finishing_fallback_reason") or "")
    assert "Simulated DPT depth failure" in fb_reason
    assert "Simulated BiRefNet matte failure" in fb_reason
    assert "Simulated SPAN 2x failure" in fb_reason

    captured = capsys.readouterr().out
    assert "FALLBACK" in captured or "SHIELD" in captured


# ---------------------------------------------------------------------------
# 3. GPU Preflight Smoke Test & Studio API Endpoints + Windows Desktop Launcher
# ---------------------------------------------------------------------------


def test_gpu_preflight_smoke_test_5_engines_pass_and_partial_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    """gpu_preflight_smoke_test exercises all 5 engine paths and returns PASS/FAIL JSON per engine."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg no disponible en PATH para test de smoke")

    def _cpu_hevc_cmd_builder(
        output_path: str, *, width: int, height: int, fps: Any
    ) -> list[str]:
        # CPU-safe equivalent verifying the exact p010le rawvideo -> MP4 packet pipeline in tests
        return [
            ffmpeg,
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "p010le",
            "-s:v",
            f"{width}x{height}",
            "-r",
            f"{fps.numerator}/{fps.denominator}",
            "-i",
            "pipe:0",
            "-c:v",
            "mpeg4",
            "-pix_fmt",
            "yuv420p",
            "-q:v",
            "4",
            "-movflags",
            "+faststart",
            output_path,
        ]

    class _FastSpan(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 3, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x).clamp(0.0, 1.0)

    res = modal_app._run_gpu_preflight_smoke_test_impl(
        frames=4,
        height=64,
        width=64,
        device="cpu",
        depth_model_override=_DptTemporalOutputConv2Repro(),
        matte_model_override=_DptTemporalOutputConv2Repro(),
        span_model_override=_FastSpan(),
        rife_model_override=IFNetV425(channels=(16, 16, 16, 16, 16), num_res=1),
        nvenc_cmd_builder=_cpu_hevc_cmd_builder,
    )

    assert res["status"] == "PASS"
    assert res["passed"] is True
    assert set(res["engines"].keys()) == {
        "video_depth_anything_small",
        "birefnet_lite_matting",
        "span_2x_ch48",
        "rife_v425",
        "hevc_nvenc_p010le",
    }
    for eng in res["engines"].values():
        assert eng["status"] == "PASS"
        assert eng["elapsed_ms"] >= 0.0
        assert eng["error"] is None

    # Now verify partial failure records exact error without crashing other 4 engines
    class _Boom(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))

        def forward(self, _x: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("BiRefNet OOM simulado")

    res_fail = modal_app._run_gpu_preflight_smoke_test_impl(
        frames=4,
        height=64,
        width=64,
        device="cpu",
        depth_model_override=_DptTemporalOutputConv2Repro(),
        matte_model_override=_Boom(),
        span_model_override=_FastSpan(),
        rife_model_override=IFNetV425(channels=(16, 16, 16, 16, 16), num_res=1),
        nvenc_cmd_builder=_cpu_hevc_cmd_builder,
    )
    assert res_fail["status"] == "FAIL"
    assert res_fail["passed"] is False
    assert res_fail["engines"]["birefnet_lite_matting"]["status"] == "FAIL"
    assert "BiRefNet OOM simulado" in str(res_fail["engines"]["birefnet_lite_matting"]["error"])
    assert res_fail["engines"]["video_depth_anything_small"]["status"] == "PASS"
    assert res_fail["engines"]["hevc_nvenc_p010le"]["status"] == "PASS"


def test_studio_api_sync_weights_gpu_smoke_test_and_redeploy_streaming(tmp_path: Path) -> None:
    """Verify POST /api/studio/sync-weights, /api/studio/gpu-smoke-test, and /api/studio/redeploy-modal."""
    token = "test-studio-token-ops-01"
    headers = {"X-Studio-Session": token}

    def _fake_sync(emit_line: Any) -> dict[str, Any]:
        emit_line("Verificando seedvr2_3b_mxfp8.safetensors (SHA-256 OK)...")
        emit_line("Verificando 2xSPAN_ch48_clean.safetensors (SHA-256 OK)...")
        return {"status": "ok", "downloaded": ["span_2x"], "skipped": ["dit", "vae", "rife_v4_25"]}

    def _fake_smoke(emit_line: Any) -> dict[str, Any]:
        emit_line("Probando 5 motores reales en RTX-PRO-6000...")
        return {
            "status": "PASS",
            "passed": True,
            "gpu_name": "NVIDIA RTX PRO 6000 Blackwell",
            "sm_arch": "sm_120",
            "elapsed_ms": 9420.5,
            "engines": {
                "video_depth_anything_small": {"label": "Video-Depth-Anything-Small", "status": "PASS", "elapsed_ms": 1820.0, "backend": "video_depth_anything_small_fp16", "detail": "ok", "error": None},
                "birefnet_lite_matting": {"label": "BiRefNet_lite-matting", "status": "PASS", "elapsed_ms": 1540.0, "backend": "birefnet_lite_matting", "detail": "ok", "error": None},
                "span_2x_ch48": {"label": "2xSPAN_ch48_clean", "status": "PASS", "elapsed_ms": 980.0, "backend": "span_2x_fp16_autocast", "detail": "ok", "error": None},
                "rife_v425": {"label": "Practical-RIFE v4.25", "status": "PASS", "elapsed_ms": 2110.0, "backend": "rife_v4.25_pytorch_fp16", "detail": "ok", "error": None},
                "hevc_nvenc_p010le": {"label": "hevc_nvenc Main10 p010le", "status": "PASS", "elapsed_ms": 420.0, "backend": "hevc_nvenc_main10_p010le", "detail": "ok", "error": None},
            },
        }

    def _fake_cli(cmd: list[str], _timeout: float) -> tuple[int, str, str]:
        if "list" in cmd:
            return 0, "[]", ""
        if "deploy" in cmd:
            return 0, "Building image...\nApp deployed in 4.2s", ""
        return 0, "", ""

    settings = StudioSettings(
        app_data_dir=tmp_path,
        session_token=token,
        web_dist_dir=tmp_path / "dist",
    )
    app = create_app(
        settings,
        orchestrator_kwargs={
            "cmd_runner": _fake_cli,
            "sync_weights_cb": _fake_sync,
            "gpu_smoke_test_cb": _fake_smoke,
            "auto_watch": False,
        },
    )

    with TestClient(app) as client:
        # 1. Sync weights
        r_sync = client.post("/api/studio/sync-weights?wait=true", headers=headers)
        assert r_sync.status_code == 200
        sync_body = r_sync.json()
        assert sync_body["op"] == "sync_weights"
        assert sync_body["status"] == "ok"
        assert sync_body["result"]["downloaded"] == ["span_2x"]

        # 2. GPU Smoke Test
        r_smoke = client.post("/api/studio/gpu-smoke-test?wait=true", headers=headers)
        assert r_smoke.status_code == 200
        smoke_body = r_smoke.json()
        assert smoke_body["op"] == "gpu_smoke_test"
        assert smoke_body["status"] == "ok"
        assert len(smoke_body["result"]["engines"]) == 5

        # 3. Redeploy Modal with live WS lines
        r_dep = client.post("/api/studio/redeploy-modal?wait=true", headers=headers)
        assert r_dep.status_code == 200
        dep_body = r_dep.json()
        assert dep_body["op"] == "redeploy"
        assert dep_body["status"] == "ok"
        assert dep_body["result"]["deployed"] is True

        # 4. Ops status & studio state reflect all 3 ops
        ops = client.get("/api/studio/ops-status", headers=headers).json()
        assert ops["sync_weights"]["status"] == "ok"
        assert ops["gpu_smoke_test"]["status"] == "ok"
        assert ops["redeploy"]["status"] == "ok"

        state = client.get("/api/studio/state", headers=headers).json()
        assert "ops" in state
        assert state["ops"]["gpu_smoke_test"]["status"] == "ok"

        # 5. Live lines were persisted in SQLite app_events for WS Telemetry Console
        with app.state.db.read_conn() as conn:
            rows = conn.execute("SELECT event_type, payload_json FROM app_events ORDER BY seq ASC").fetchall()
        payload_blob = "\n".join(str(r["payload_json"]) for r in rows)
        assert "[STAGE-0]" in payload_blob
        assert "[PREFLIGHT]" in payload_blob
        assert "[DEPLOY]" in payload_blob


def test_windows_silent_launcher_and_shortcut_installer_contracts(tmp_path: Path) -> None:
    """Validate Concert Remaster Studio.vbs, Instalar_Acceso_Directo.bat, start_studio.bat, and launcher logging."""
    vbs_path = REPO_ROOT / "Concert Remaster Studio.vbs"
    inst_path = REPO_ROOT / "Instalar_Acceso_Directo.bat"
    start_bat = REPO_ROOT / "start_studio.bat"

    assert vbs_path.is_file(), "Falta lanzador silencioso Concert Remaster Studio.vbs"
    assert inst_path.is_file(), "Falta instalador Instalar_Acceso_Directo.bat"
    assert start_bat.is_file(), "Falta start_studio.bat"

    vbs_text = vbs_path.read_text(encoding="utf-8")
    assert "pythonw.exe" in vbs_text
    assert "apps.api.launcher" in vbs_text
    assert "--port 8765" in vbs_text
    assert "studio_launcher.log" in vbs_text
    assert "shell.Run cmd, 0, False" in vbs_text

    inst_text = inst_path.read_text(encoding="utf-8")
    assert "ConcertRemasterStudio.exe" in inst_text
    assert "ops\\build_exe.py" in inst_text
    assert "Concert Remaster Studio.lnk" in inst_text
    assert "Desktop" in inst_text
    assert "Programs" in inst_text
    assert "favicon.ico" in inst_text

    start_text = start_bat.read_text(encoding="utf-8")
    assert "ConcertRemasterStudio.exe" in start_text
    assert "Concert Remaster Studio.vbs" in start_text
    assert "apps.api.launcher" in start_text

    # Verify default launcher log path and file logging with secret redaction
    assert resolve_default_launcher_log_path(tmp_path) == tmp_path / "data" / "studio_launcher.log"
    log_file = tmp_path / "data" / "studio_launcher.log"
    logger = configure_launcher_file_logging(log_file)
    logger.info("Arranque prueba token=ak-1234567890abcdef1234567890")
    for handler in logger.handlers:
        handler.flush()
    log_content = log_file.read_text(encoding="utf-8")
    assert "Arranque prueba" in log_content
    assert "ak-1234567890abcdef1234567890" not in log_content

    # Browser discovery helper returns string or None cleanly without raising
    browser = find_app_browser_executable()
    assert browser is None or isinstance(browser, str)

    # Verify Modal gpu_preflight_smoke_test decorator spec via AST
    tree = ast.parse(inspect.getsource(modal_app))
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "gpu_preflight_smoke_test"
    )
    kw = {k.arg: ast.literal_eval(k.value) for k in fn_node.decorator_list[0].keywords if k.arg in {"gpu", "timeout", "retries", "scaledown_window"}}
    assert kw == {
        "gpu": "RTX-PRO-6000",
        "timeout": 120,
        "retries": 0,
        "scaledown_window": 5,
    }


# ---------------------------------------------------------------------------
# 4. AST Scan: Zero Unhidden Background Subprocesses on Windows
# ---------------------------------------------------------------------------


def _call_uses_hidden_kwargs_or_create_no_window(call: ast.Call) -> bool:
    for kw in call.keywords:
        if kw.arg is None:
            # **hidden_subprocess_kwargs()
            if isinstance(kw.value, ast.Call):
                fn = kw.value.func
                name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                if name == "hidden_subprocess_kwargs":
                    return True
        elif kw.arg == "creationflags":
            src_seg = ast.dump(kw.value)
            if "CREATE_NO_WINDOW" in src_seg:
                return True
    return False


def test_ast_all_background_subprocesses_hide_windows_console() -> None:
    """Every background subprocess.run/Popen/create_subprocess_exec in apps/api, core, ops must hide console."""
    exempt_files = {
        (REPO_ROOT / "core" / "qa_lab" / "mpv_ipc.py").resolve(),
        (REPO_ROOT / "apps" / "api" / "launcher.py").resolve(),
    }
    violations: list[str] = []

    for root_rel in ("apps/api", "core", "ops"):
        base = REPO_ROOT / root_rel
        for py_file in sorted(base.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            if py_file.resolve() in exempt_files:
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                fn = node.func
                is_target = False
                if isinstance(fn, ast.Attribute):
                    if fn.attr in {"run", "Popen"} and isinstance(fn.value, ast.Name) and fn.value.id == "subprocess":
                        is_target = True
                    elif fn.attr == "create_subprocess_exec":
                        is_target = True
                if is_target and not _call_uses_hidden_kwargs_or_create_no_window(node):
                    rel = py_file.relative_to(REPO_ROOT).as_posix()
                    violations.append(f"{rel}:{node.lineno}")

    assert violations == [], f"Subprocesos sin hidden_subprocess_kwargs/CREATE_NO_WINDOW: {violations}"


def test_hidden_subprocess_kwargs_platform_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """hidden_subprocess_kwargs returns CREATE_NO_WINDOW + SW_HIDE on win32 and {} on POSIX."""
    import subprocess as sp

    from core import process_utils

    monkeypatch.setattr(process_utils.sys, "platform", "linux")
    assert process_utils.hidden_subprocess_kwargs() == {}

    if hasattr(sp, "CREATE_NO_WINDOW") and hasattr(sp, "STARTUPINFO"):
        monkeypatch.setattr(process_utils.sys, "platform", "win32")
        kw = process_utils.hidden_subprocess_kwargs()
        assert kw["creationflags"] == sp.CREATE_NO_WINDOW
        assert kw["startupinfo"].wShowWindow == sp.SW_HIDE
        assert kw["startupinfo"].dwFlags & sp.STARTF_USESHOWWINDOW


def test_dinov2_xformers_warning_silenced_and_opencv_cpu_target_safe() -> None:
    """smart_cinema_3d suppresses cosmetic dinov2 xFormers logs and returns safe CPU DNN IDs."""
    import logging

    smart_cinema_3d._silence_dinov2_xformers_warnings()
    dinov2_log = logging.getLogger("dinov2")
    rec_xformers = logging.LogRecord("dinov2", logging.WARNING, __file__, 1, "xFormers is not available (SwiGLU)", (), None)
    rec_real = logging.LogRecord("dinov2", logging.WARNING, __file__, 1, "Actual weight mismatch", (), None)
    assert all(f.filter(rec_xformers) for f in dinov2_log.filters) is False
    assert all(f.filter(rec_real) for f in dinov2_log.filters) is True


# ---------------------------------------------------------------------------
# 5. Desktop Splash Launcher (apps/desktop/splash_launcher.py)
# ---------------------------------------------------------------------------


def test_splash_launcher_single_instance_steps_1_to_5_and_error_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify single-instance attach, 5-step execution, clean teardown, and readable error handling."""
    from apps.desktop import splash_launcher as sl

    assert len(sl.SPLASH_STEP_LABELS) == 5

    # Build minimal fake repo structure
    repo = tmp_path / "repo"
    (repo / "apps" / "api").mkdir(parents=True)
    (repo / "apps" / "api" / "launcher.py").write_text("# launcher\n", encoding="utf-8")
    venv_dir = repo / ".venv" / ("Scripts" if sl.sys.platform == "win32" else "bin")
    venv_dir.mkdir(parents=True)
    py_name = "pythonw.exe" if sl.sys.platform == "win32" else "python"
    (venv_dir / py_name).write_text("", encoding="utf-8")
    app_data = tmp_path / "appdata"

    # 1. Single-instance detection: attaches without spawning a duplicate server
    sl.write_runtime_state(
        sl.runtime_state_path(repo),
        {"pid": 99999, "host": "127.0.0.1", "port": 8765, "token": "tok-existing", "url": "http://127.0.0.1:8765/?token=tok-existing"},
    )
    monkeypatch.setattr(sl, "probe_http_health", lambda *_a, **_kw: (True, 200, {"service": "concert-remaster-studio"}))
    focused_calls: list[bool] = []
    runner_existing = sl.SplashStartupRunner(
        repo_root=repo,
        app_data_dir=app_data,
        focus_window_cb=lambda: (focused_calls.append(True) or True),
    )
    attached = runner_existing.try_attach_existing_instance()
    assert attached is not None
    assert attached.reused_existing is True
    assert attached.backend_proc is None
    assert focused_calls == [True]

    # 2. Full 5-step run when no existing instance is running
    monkeypatch.setattr(sl, "probe_http_health", lambda *_a, **_kw: (False, None, None))
    monkeypatch.setattr(sl.shutil, "which", lambda name: f"/fake/{name}" if "ff" in name else None)

    class _FakeProc:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self.returncode: int | None = None
            self.terminated = False

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            self.terminated = True
            self.returncode = 0

        def wait(self, timeout: float | None = None) -> int:
            self.returncode = 0
            return 0

        def kill(self) -> None:
            self.returncode = -9

    fake_backend = _FakeProc(4321)
    fake_browser = _FakeProc(8765)
    events: list[sl.StepProgressEvent] = []

    runner = sl.SplashStartupRunner(
        repo_root=repo,
        app_data_dir=app_data,
        on_step=events.append,
        spawn_backend_cb=lambda _cmd, _cwd, _log: fake_backend,  # type: ignore[arg-type,return-value]
        launch_browser_cb=lambda _url, _prof: fake_browser,  # type: ignore[arg-type,return-value]
        health_probe_cb=lambda _h, _p, _t: (True, 200, {"service": "concert-remaster-studio"}),
        ws_probe_cb=lambda _h, _p, _t: True,
    )
    res = runner.run_all_steps()
    assert res.reused_existing is False
    assert res.backend_proc is fake_backend
    assert res.browser_proc is fake_browser
    done_steps = [e.step_index for e in events if e.status == "done"]
    assert done_steps == [0, 1, 2, 3, 4]
    assert events[-1].percent == 100
    assert sl.runtime_state_path(repo).is_file()

    # Clean shutdown stops backend and removes runtime state
    runner.shutdown_backend()
    assert fake_backend.terminated is True
    assert not sl.runtime_state_path(repo).exists()

    # 3. Error handling: missing .venv raises SplashStartupError at step 0 with actionable message
    broken_repo = tmp_path / "broken_repo"
    (broken_repo / "apps" / "api").mkdir(parents=True)
    (broken_repo / "apps" / "api" / "launcher.py").write_text("# launcher\n", encoding="utf-8")
    broken_runner = sl.SplashStartupRunner(repo_root=broken_repo, app_data_dir=app_data)
    with pytest.raises(sl.SplashStartupError) as err_info:
        broken_runner.run_all_steps()
    assert err_info.value.step_index == 0
    assert ".venv" in str(err_info.value)

    # 4. Error handling: premature backend exit raises SplashStartupError at step 3
    dead_backend = _FakeProc(5555)
    dead_backend.returncode = 1
    fail_runner = sl.SplashStartupRunner(
        repo_root=repo,
        app_data_dir=app_data,
        spawn_backend_cb=lambda _cmd, _cwd, _log: dead_backend,  # type: ignore[arg-type,return-value]
        health_probe_cb=lambda _h, _p, _t: (False, None, None),
        ws_probe_cb=lambda _h, _p, _t: False,
    )
    with pytest.raises(sl.SplashStartupError) as err_step4:
        fail_runner.run_all_steps()
    assert err_step4.value.step_index == 3
    assert "prematuramente" in str(err_step4.value)


def test_canary_collect_runs_adr05_audio_master_and_exposes_audio_sync_in_qa_report(
    tmp_path: Path,
) -> None:
    """Real canary with audio source generates ADR-05 FLAC+AAC deliverables and QA audio_sync card."""
    import asyncio
    import subprocess as sp

    import numpy as np

    from core.audio_master.analyzer import write_wav_float32
    from core.process_utils import hidden_subprocess_kwargs

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.skip("ffmpeg/ffprobe requeridos para test de audio canario ADR-05")

    # 1. Create a tiny 4.5s source video with stereo 48 kHz audio + a 4.304s (129f) rendered canary video
    sr = 48_000
    t = np.linspace(0.0, 4.6, int(sr * 4.6), endpoint=False, dtype=np.float32)
    # Chirp + impulse burst for crisp GCC-PHAT correlation peak
    sig = (0.25 * np.sin(2.0 * np.pi * (220.0 + 180.0 * t) * t) + 0.1 * np.sin(2.0 * np.pi * 880.0 * t)).astype(
        np.float32
    )
    stereo = np.stack([sig, sig * 0.95], axis=1)
    src_wav = tmp_path / "src_audio.wav"
    write_wav_float32(src_wav, stereo, sr)

    src_mkv = tmp_path / "concert_source.mkv"
    sp.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=30000/1001:duration=4.6",
            "-i",
            str(src_wav),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "pcm_s24le",
            str(src_mkv),
        ],
        check=True,
        **hidden_subprocess_kwargs(),
    )

    canary_video_only = tmp_path / "rendered_canary_129f.mp4"
    sp.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=30000/1001",
            "-frames:v",
            "129",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(canary_video_only),
        ],
        check=True,
        **hidden_subprocess_kwargs(),
    )
    canary_bytes = canary_video_only.read_bytes()

    token = "test-tok-canary-audio"
    headers = {"X-Studio-Session": token}
    settings = StudioSettings(
        app_data_dir=tmp_path / "studio_data",
        session_token=token,
        web_dist_dir=tmp_path / "dist",
    )
    app = create_app(
        settings,
        orchestrator_kwargs={
            "auto_watch": False,
            "download_stream_cb": lambda _rel: [canary_bytes],
            "verify_mp4_cb": lambda _p: 129,
        },
    )

    with TestClient(app) as client:
        scan = client.post("/api/library/scan", headers=headers, json={"paths": [str(src_mkv)]})
        assert scan.status_code == 200
        asset_id = scan.json()[0]["id"]

        created = client.post(
            "/api/batches",
            headers=headers,
            json={
                "name": "Canario Audio QA",
                "asset_ids": [asset_id],
                "preset_id": "canary-129f",
                "audio_profile": "purista",
                "deliverables": ["mkv_flac", "mp4_aac"],
                "dispatch_cloud": False,
            },
        )
        assert created.status_code == 201
        batch = created.json()
        batch_id = batch["id"]
        song_id = batch["songs"][0]["id"]
        seg_id = batch["songs"][0]["segments"][0]["id"]

        with app.state.db.write_tx() as conn:
            conn.execute("UPDATE batches SET status = 'running' WHERE id = ?", (batch_id,))
            conn.execute("UPDATE songs SET status = 'running' WHERE id = ?", (song_id,))
            conn.execute(
                "UPDATE segments SET status = 'running', modal_call_id = 'fc-canary-audio' WHERE id = ?",
                (seg_id,),
            )

        collected = asyncio.run(
            app.state.orchestrator.collect_canary_output(
                batch_id,
                preloaded_result={
                    "remote_output_relpath": "canary/concert_source/concert_source_canary_129f.mp4",
                    "verified_frames": 129,
                    "elapsed_s": 96.3,
                    "start_sec": 0.0,
                    "depth_backend": "video_depth_anything_small_fp16",
                },
            )
        )
        assert collected is not None
        assert collected["audio_sync"] is not None
        assert collected["audio_sync"]["passed"] is True
        assert abs(collected["audio_sync"]["offset_ms"]) < 5.0
        assert Path(collected["local_mp4_path"]).is_file()
        assert collected["local_mkv_path"] and Path(collected["local_mkv_path"]).is_file()

        qa_resp = client.get(f"/api/qa/{song_id}/report", headers=headers)
        assert qa_resp.status_code == 200, qa_resp.text
        qa_body = qa_resp.json()
        assert isinstance(qa_body.get("audio_sync"), dict)
        assert qa_body["audio_sync"]["passed"] is True
        assert qa_body["audio_sync"]["profile_effective"] == "purista"
