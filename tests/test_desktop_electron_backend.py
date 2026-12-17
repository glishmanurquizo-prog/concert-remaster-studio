"""Unit tests for headless Electron desktop backend entrypoint and shell contracts."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from apps.api import desktop_backend

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_desktop_backend_token_resolution_and_bind_announcement_never_leaks_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Session token resolves CLI > env > CSPRNG and announcement JSON stays secret-free."""
    monkeypatch.delenv("STUDIO_SESSION_TOKEN", raising=False)
    generated = desktop_backend.resolve_session_token()
    assert len(generated) >= 32

    monkeypatch.setenv("STUDIO_SESSION_TOKEN", "env-ephemeral-secret-token-xyz")
    assert desktop_backend.resolve_session_token() == "env-ephemeral-secret-token-xyz"
    assert desktop_backend.resolve_session_token("cli-override-token") == "cli-override-token"

    line = desktop_backend.format_bind_announcement(host="127.0.0.1", port=8765, pid=12345)
    assert line.startswith(f"{desktop_backend.READY_MARKER} ")
    payload = json.loads(line.split(" ", 1)[1])
    assert payload == {"host": "127.0.0.1", "port": 8765, "pid": 12345}
    assert "token" not in line.lower()
    assert "env-ephemeral-secret-token-xyz" not in line


def test_desktop_backend_headless_main_starts_loopback_uvicorn_silently(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """desktop_backend.main attaches JobGuard, binds 127.0.0.1, prints bind marker, and never opens a browser."""
    secret_token = "ak-test-ephemeral-desktop-session-token-999"
    monkeypatch.setenv("STUDIO_SESSION_TOKEN", secret_token)

    recorded: dict[str, Any] = {}

    class _FakeJobGuard:
        def attach_current_process(self) -> bool:
            recorded["job_attached"] = True
            return True

    class _FakeServer:
        def __init__(self, config: Any) -> None:
            recorded["uv_config"] = config
            self.should_exit = False

        def run(self) -> None:
            recorded["server_ran"] = True

    def _fake_create_app(settings: Any) -> object:
        recorded["settings"] = settings
        return object()

    monkeypatch.setattr(desktop_backend, "WindowsJobGuard", _FakeJobGuard)
    monkeypatch.setattr(desktop_backend, "create_app", _fake_create_app)
    monkeypatch.setattr(desktop_backend, "pick_available_port", lambda **_kw: 18765)
    monkeypatch.setattr(desktop_backend.uvicorn, "Server", _FakeServer)

    log_file = tmp_path / "desktop_backend.log"
    rc = desktop_backend.main(["--port", "0", "--log-file", str(log_file)])
    assert rc == 0
    assert recorded["job_attached"] is True
    assert recorded["server_ran"] is True

    settings = recorded["settings"]
    assert settings.host == "127.0.0.1"
    assert settings.port == 18765
    assert settings.session_token == secret_token

    uv_cfg = recorded["uv_config"]
    assert uv_cfg.host == "127.0.0.1"
    assert uv_cfg.port == 18765
    assert uv_cfg.access_log is False
    assert uv_cfg.log_config is None
    assert uv_cfg.timeout_graceful_shutdown == 3

    out = capsys.readouterr().out.strip()
    assert out.startswith(f"{desktop_backend.READY_MARKER} ")
    assert secret_token not in out
    assert secret_token not in log_file.read_text(encoding="utf-8")


def test_desktop_backend_has_zero_unhidden_subprocesses() -> None:
    """Headless backend entrypoint must not launch subprocesses or browsers."""
    src_path = REPO_ROOT / "apps" / "api" / "desktop_backend.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "subprocess", "desktop_backend.py no debe importar subprocess"
        if isinstance(node, ast.ImportFrom):
            assert node.module != "subprocess", "desktop_backend.py no debe importar desde subprocess"
        if isinstance(node, ast.Attribute):
            if (
                node.attr in {"Popen", "run"}
                and isinstance(node.value, ast.Name)
                and node.value.id == "subprocess"
            ) or node.attr == "create_subprocess_exec":
                raise AssertionError(f"Subproceso inesperado en desktop_backend.py linea {node.lineno}")
            assert node.attr != "launch_edge_app", "desktop_backend.py no debe invocar Edge/Chrome"


def test_electron_shell_and_nsis_installer_contracts() -> None:
    """Verify Electron shell security, hidden backend spawn, HD icon, and NSIS config."""
    electron_dir = REPO_ROOT / "apps" / "desktop-electron"
    pkg_path = electron_dir / "package.json"
    main_path = electron_dir / "main.cjs"
    preload_path = electron_dir / "preload.cjs"
    splash_path = electron_dir / "splash.html"
    icon_path = electron_dir / "build" / "icon.ico"

    for required in (pkg_path, main_path, preload_path, splash_path, icon_path):
        assert required.is_file(), f"Archivo Electron requerido faltante: {required}"

    pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
    assert "build:desktop" in pkg["scripts"]
    nsis = pkg["build"]["nsis"]
    assert nsis["oneClick"] is False
    assert nsis["perMachine"] is False
    assert nsis["allowToChangeInstallationDirectory"] is True
    assert nsis["createDesktopShortcut"] is True
    assert nsis["createStartMenuShortcut"] is True
    assert nsis["shortcutName"] == "Concert Remaster Studio"

    main_src = main_path.read_text(encoding="utf-8")
    assert 'titleBarStyle: "hidden"' in main_src
    assert "titleBarOverlay" in main_src
    assert "requestSingleInstanceLock" in main_src
    assert "windowsHide: true" in main_src
    assert "STUDIO_SESSION_TOKEN" in main_src
    assert "taskkill" in main_src
    assert "contextIsolation: true" in main_src
    assert "nodeIntegration: false" in main_src

    from PIL import Image

    with Image.open(icon_path) as im:
        sizes = set(im.info.get("sizes", ()))
    assert (256, 256) in sizes
    assert (16, 16) in sizes
