"""Native Windows Desktop Splash Launcher for Concert Remaster Studio v2.0 (ADR-07).

Designed to run both as a frozen PyInstaller ``--noconsole --onefile`` executable
(``dist/ConcertRemasterStudio.exe``) and directly via ``python -m apps.desktop.splash_launcher``.

Key invariants:
- Uses only Python standard library (``tkinter``, ``ctypes``, ``socket``, ``urllib``,
  ``subprocess``, ``sqlite3``) so the frozen ``.exe`` starts in < 0.3 s with zero console windows.
- Enforces single-instance behavior on ``127.0.0.1:8765`` (focuses/opens the existing Studio
  window without spawning duplicate FastAPI servers).
- Displays a borderless dark Glassmorphism Splash Screen (``#0B1020`` / ``#3B82F6``) with
  real-time 5-step progress checklist and smooth progress bar.
- Surfaces any startup failure directly inside the Splash window with ``Ver Log`` and ``Cerrar``
  buttons (never fails silently).
- Attaches to a Windows Job Object (``KILL_ON_JOB_CLOSE``) and terminates the FastAPI backend
  cleanly when the Edge/Chrome ``--app`` window closes.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import ctypes
import json
import os
import secrets
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

APP_TITLE = "Concert Remaster Studio v2.0"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765

SPLASH_STEP_LABELS: tuple[tuple[str, str], ...] = (
    ("[1/5]", "Verificando proyecto, .venv y SQLite WAL"),
    ("[2/5]", "Comprobando herramientas locales (FFmpeg, ffprobe, mpv) y Boveda DPAPI"),
    ("[3/5]", "Iniciando motor local FastAPI en segundo plano (sin consola)"),
    ("[4/5]", "Esperando /api/health y WebSocket en vivo"),
    ("[5/5]", "Abriendo Cabina de Estudio"),
)

EDGE_CANDIDATE_PATHS: tuple[Path, ...] = (
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
)

CHROME_CANDIDATE_PATHS: tuple[Path, ...] = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
)


# ---------------------------------------------------------------------------
# Self-Contained Subprocess & Windows Job Object Helpers (Frozen-Safe)
# ---------------------------------------------------------------------------


def hidden_subprocess_kwargs() -> dict[str, Any]:
    """Suppress Windows CMD/PowerShell console windows on background subprocesses."""
    if sys.platform != "win32":
        return {}
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE
    return {
        "creationflags": subprocess.CREATE_NO_WINDOW,
        "startupinfo": startupinfo,
    }


def _attach_windows_job_kill_on_close() -> int | None:
    """Attach the current launcher process to a Windows Job Object (KILL_ON_JOB_CLOSE)."""
    if sys.platform != "win32":
        return None
    try:
        from ctypes import wintypes

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class _BASIC_LIMIT(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _EXTENDED_LIMIT(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BASIC_LIMIT),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _EXTENDED_LIMIT()
        info.BasicLimitInformation.LimitFlags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok_info = kernel32.SetInformationJobObject(
            job, 9, ctypes.byref(info), ctypes.sizeof(info)
        )
        if not ok_info:
            return None
        ok_assign = kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess())
        if not ok_assign:
            return None
        return int(job)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Path, Runtime Lock, Browser, Health & WebSocket Discovery
# ---------------------------------------------------------------------------


def get_app_data_dir() -> Path:
    """Return ``%LOCALAPPDATA%\\ConcertRemasterStudio`` (or home fallback)."""
    base = os.environ.get("LOCALAPPDATA")
    if base:
        return Path(base) / "ConcertRemasterStudio"
    return Path.home() / ".concert_remaster_studio"


def find_repo_root(explicit_root: str | Path | None = None) -> Path:
    """Locate the Concert Remaster Studio project root in both source and frozen modes."""
    candidates: list[Path] = []
    if explicit_root:
        candidates.append(Path(explicit_root).resolve())

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.extend([exe_dir, exe_dir.parent, exe_dir.parent.parent])
    else:
        here = Path(__file__).resolve()
        candidates.extend([here.parents[2], here.parents[1]])

    candidates.append(Path.cwd().resolve())

    for cand in candidates:
        if (cand / "apps" / "api" / "launcher.py").is_file():
            return cand
    return candidates[0] if candidates else Path.cwd().resolve()


def resolve_venv_python(repo_root: Path, *, prefer_windowless: bool = True) -> Path | None:
    """Locate ``.venv\\Scripts\\pythonw.exe`` (or ``python.exe`` / POSIX venv python)."""
    if sys.platform == "win32":
        ordered = (
            ("pythonw.exe", "python.exe") if prefer_windowless else ("python.exe", "pythonw.exe")
        )
        for name in ordered:
            cand = repo_root / ".venv" / "Scripts" / name
            if cand.is_file():
                return cand
    else:
        cand = repo_root / ".venv" / "bin" / "python"
        if cand.is_file():
            return cand
    return None


def find_app_browser_executable() -> str | None:
    """Locate Microsoft Edge (preferred) or Google Chrome for ``--app`` window mode."""
    for name in ("msedge", "msedge.exe"):
        found = shutil.which(name)
        if found:
            return found
    for cand in EDGE_CANDIDATE_PATHS:
        if cand.is_file():
            return str(cand)
    for name in ("chrome", "chrome.exe"):
        found = shutil.which(name)
        if found:
            return found
    for cand in CHROME_CANDIDATE_PATHS:
        if cand.is_file():
            return str(cand)
    return None


def runtime_state_path(repo_root: Path) -> Path:
    return repo_root / "data" / "studio_runtime.json"


def launcher_log_path(repo_root: Path) -> Path:
    return repo_root / "data" / "studio_launcher.log"


def append_launcher_log(log_path: Path, message: str, *, level: str = "INFO") -> None:
    """Append a timestamped UTF-8 line to ``data/studio_launcher.log``."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"[{ts}] [{level}] splash_launcher: {message}\n")


def read_runtime_state(state_file: Path) -> dict[str, Any] | None:
    if not state_file.is_file():
        return None
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def write_runtime_state(state_file: Path, payload: dict[str, Any]) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, state_file)


def remove_runtime_state(state_file: Path, *, expected_pid: int | None = None) -> None:
    try:
        if expected_pid is not None:
            current = read_runtime_state(state_file)
            if current and int(current.get("pid") or -1) != expected_pid:
                return
        state_file.unlink(missing_ok=True)
    except OSError:
        pass


def probe_http_health(
    host: str,
    port: int,
    *,
    session_token: str = "",
    timeout_s: float = 0.8,
) -> tuple[bool, int | None, dict[str, Any] | None]:
    """Probe ``GET /api/health``. Returns ``(studio_reachable, http_status, json_body)``."""
    url = f"http://{host}:{port}/api/health"
    headers = {"X-Studio-Session": session_token} if session_token else {}
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body_raw = resp.read().decode("utf-8", errors="replace")
            body = json.loads(body_raw) if body_raw else {}
            is_studio = isinstance(body, dict) and body.get("service") == "concert-remaster-studio"
            return is_studio or resp.status == 200, int(resp.status), body if isinstance(body, dict) else None
    except urllib.error.HTTPError as exc:
        body_raw = ""
        with contextlib.suppress(Exception):
            body_raw = exc.read().decode("utf-8", errors="replace")
        # 403 with X-Studio-Session detail proves an existing Concert Remaster Studio server is live.
        if exc.code == 403 and "X-Studio-Session" in body_raw:
            return True, 403, None
        return False, int(exc.code), None
    except Exception:
        return False, None, None


def verify_websocket_handshake(
    host: str,
    port: int,
    session_token: str,
    *,
    timeout_s: float = 2.0,
) -> bool:
    """Perform a lightweight RFC 6455 HTTP Upgrade check against ``/ws/studio`` using stdlib sockets."""
    ws_key = base64.b64encode(secrets.token_bytes(16)).decode("ascii")
    path = f"/ws/studio?last_seq=0&token={session_token}"
    request = (
        f"GET {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {ws_key}\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n"
    ).encode("ascii")
    try:
        with socket.create_connection((host, port), timeout=timeout_s) as sock:
            sock.settimeout(timeout_s)
            sock.sendall(request)
            response = sock.recv(1024).decode("latin-1", errors="replace")
            first_line = response.splitlines()[0] if response else ""
            return "101" in first_line
    except Exception:
        return False


def focus_existing_studio_window(title_substring: str = "Concert Remaster Studio") -> bool:
    """Bring an existing Studio Edge/Chrome window to the foreground on Windows."""
    if sys.platform != "win32":
        return False
    try:
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        matched_hwnd: list[int] = []

        enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            if title_substring.lower() in buf.value.lower():
                matched_hwnd.append(int(hwnd))
                return False
            return True

        user32.EnumWindows(enum_proc_type(_cb), 0)
        if not matched_hwnd:
            return False
        hwnd = matched_hwnd[0]
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        user32.SetForegroundWindow(hwnd)
        return True
    except Exception:
        return False


def check_existing_studio_instance(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    state_file: Path | None = None,
) -> dict[str, Any] | None:
    """Return runtime metadata if Concert Remaster Studio is already live on ``host:port``."""
    saved = read_runtime_state(state_file) if state_file else None
    saved_token = str(saved.get("token") or "") if saved else ""
    reachable, status_code, _ = probe_http_health(host, port, session_token=saved_token, timeout_s=0.6)
    if not reachable:
        return None
    url = (
        str(saved.get("url"))
        if saved and saved.get("url") and int(saved.get("port") or 0) == port
        else f"http://{host}:{port}/"
    )
    return {
        "host": host,
        "port": port,
        "status_code": status_code,
        "token": saved_token,
        "url": url,
        "pid": saved.get("pid") if saved else None,
    }


def launch_browser_app_window(
    url: str,
    *,
    profile_dir: Path,
    browser_exe: str | None = None,
) -> subprocess.Popen[bytes] | None:
    """Launch Microsoft Edge or Google Chrome in dedicated ``--app`` desktop window mode."""
    browser = browser_exe or find_app_browser_executable()
    if not browser:
        return None
    profile_dir.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(
        [
            browser,
            f"--app={url}",
            f"--user-data-dir={profile_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-mode",
            "--window-size=1440,920",
        ]
    )


# ---------------------------------------------------------------------------
# Headless 5-Step Startup Orchestrator (Directly Unit-Testable)
# ---------------------------------------------------------------------------


class SplashStartupError(RuntimeError):
    """Raised when one of the 5 Studio startup steps fails."""

    def __init__(self, step_index: int, message: str) -> None:
        self.step_index = step_index
        super().__init__(message)


@dataclass
class StepProgressEvent:
    """Progress callback payload emitted by ``SplashStartupRunner``."""

    step_index: int  # 0..4
    status: str  # running | done | error
    percent: int  # 0..100
    detail: str = ""


@dataclass
class StartupResult:
    """Artifacts produced after all 5 startup steps complete."""

    repo_root: Path
    host: str
    port: int
    token: str
    url: str
    log_path: Path
    state_file: Path
    backend_proc: subprocess.Popen[Any] | None = None
    browser_proc: subprocess.Popen[Any] | None = None
    profile_tempdir: tempfile.TemporaryDirectory[str] | None = None
    reused_existing: bool = False
    tools_summary: dict[str, bool] = field(default_factory=dict)


class SplashStartupRunner:
    """Executes the 5-step Windows Studio startup sequence with live callbacks."""

    def __init__(
        self,
        *,
        repo_root: Path,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        app_data_dir: Path | None = None,
        health_timeout_s: float = 25.0,
        on_step: Callable[[StepProgressEvent], None] | None = None,
        spawn_backend_cb: Callable[[list[str], Path, Path], subprocess.Popen[Any]] | None = None,
        launch_browser_cb: Callable[[str, Path], subprocess.Popen[Any] | None] | None = None,
        health_probe_cb: Callable[[str, int, str], tuple[bool, int | None, dict[str, Any] | None]] | None = None,
        ws_probe_cb: Callable[[str, int, str], bool] | None = None,
        focus_window_cb: Callable[[], bool] | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.host = host
        self.port = int(port)
        self.app_data_dir = Path(app_data_dir) if app_data_dir else get_app_data_dir()
        self.health_timeout_s = max(1.0, float(health_timeout_s))
        self.log_path = launcher_log_path(self.repo_root)
        self.state_file = runtime_state_path(self.repo_root)
        self._on_step = on_step or (lambda _ev: None)
        self._spawn_backend_cb = spawn_backend_cb
        self._launch_browser_cb = launch_browser_cb
        self._health_probe_cb = health_probe_cb or (
            lambda h, p, t: probe_http_health(h, p, session_token=t, timeout_s=1.0)
        )
        self._ws_probe_cb = ws_probe_cb or (
            lambda h, p, t: verify_websocket_handshake(h, p, t, timeout_s=2.0)
        )
        self._focus_window_cb = focus_window_cb or focus_existing_studio_window
        self.backend_proc: subprocess.Popen[Any] | None = None
        self.browser_proc: subprocess.Popen[Any] | None = None
        self.profile_tempdir: tempfile.TemporaryDirectory[str] | None = None

    def _emit(self, step_index: int, status: str, percent: int, detail: str = "") -> None:
        self._on_step(
            StepProgressEvent(
                step_index=step_index,
                status=status,
                percent=max(0, min(100, int(percent))),
                detail=detail,
            )
        )

    def try_attach_existing_instance(self) -> StartupResult | None:
        """If Studio is already running on ``host:port``, focus/open it without starting a duplicate."""
        existing = check_existing_studio_instance(
            host=self.host, port=self.port, state_file=self.state_file
        )
        if existing is None:
            return None

        append_launcher_log(
            self.log_path,
            f"Instancia previa detectada en http://{self.host}:{self.port}; reutilizando servidor.",
        )
        focused = self._focus_window_cb()
        browser_proc: subprocess.Popen[Any] | None = None
        if not focused:
            profile_root = self.app_data_dir / "edge_profile"
            profile_root.mkdir(parents=True, exist_ok=True)
            attach_dir = profile_root / "attach"
            if self._launch_browser_cb is not None:
                browser_proc = self._launch_browser_cb(existing["url"], attach_dir)
            else:
                browser_proc = launch_browser_app_window(existing["url"], profile_dir=attach_dir)
        return StartupResult(
            repo_root=self.repo_root,
            host=self.host,
            port=self.port,
            token=str(existing.get("token") or ""),
            url=str(existing["url"]),
            log_path=self.log_path,
            state_file=self.state_file,
            backend_proc=None,
            browser_proc=browser_proc,
            reused_existing=True,
        )

    def run_all_steps(self) -> StartupResult:
        """Execute steps 1..5 sequentially, raising ``SplashStartupError`` on any failure."""
        append_launcher_log(self.log_path, f"Arranque desktop iniciado (root={self.repo_root}).")

        # Step 1/5: Project, .venv, SQLite WAL
        self._emit(0, "running", 10, "Comprobando estructura y SQLite WAL...")
        venv_python = self._step1_verify_project_and_sqlite()
        self._emit(0, "done", 22, f".venv OK ({venv_python.name})")

        # Step 2/5: Local tools (FFmpeg, ffprobe, mpv) & DPAPI Vault
        self._emit(1, "running", 30, "Detectando FFmpeg, ffprobe, mpv y Boveda DPAPI...")
        tools_summary = self._step2_check_tools_and_vault()
        tool_tag = " · ".join(
            f"{name}:{'OK' if ok else 'N/A'}" for name, ok in tools_summary.items()
        )
        self._emit(1, "done", 44, tool_tag)

        # Step 3/5: Spawn FastAPI backend hidden (zero console window)
        self._emit(2, "running", 54, f"Lanzando motor local FastAPI en {self.host}:{self.port}...")
        token = secrets.token_urlsafe(32)
        self.backend_proc = self._step3_start_backend(venv_python, token)
        self._emit(2, "done", 66, f"FastAPI activo (PID {self.backend_proc.pid})")

        # Step 4/5: Wait for /api/health and live WebSocket
        self._emit(3, "running", 74, "Verificando /api/health y canal WebSocket...")
        self._step4_wait_health_and_ws(token)
        url = f"http://{self.host}:{self.port}/?token={token}"
        write_runtime_state(
            self.state_file,
            {
                "pid": self.backend_proc.pid,
                "host": self.host,
                "port": self.port,
                "token": token,
                "url": url,
                "started_at": datetime.now(UTC).isoformat(),
            },
        )
        self._emit(3, "done", 88, "API HTTP 200 + WebSocket 101 listos")

        # Step 5/5: Open Studio Cabin in Edge/Chrome --app
        self._emit(4, "running", 94, "Abriendo ventana nativa Edge/Chrome --app...")
        self.browser_proc, self.profile_tempdir = self._step5_open_studio_window(url)
        self._emit(4, "done", 100, "Cabina de Estudio iniciada")

        append_launcher_log(
            self.log_path,
            f"Cabina abierta en http://{self.host}:{self.port} (backend_pid={self.backend_proc.pid}).",
        )
        return StartupResult(
            repo_root=self.repo_root,
            host=self.host,
            port=self.port,
            token=token,
            url=url,
            log_path=self.log_path,
            state_file=self.state_file,
            backend_proc=self.backend_proc,
            browser_proc=self.browser_proc,
            profile_tempdir=self.profile_tempdir,
            reused_existing=False,
            tools_summary=tools_summary,
        )

    def _step1_verify_project_and_sqlite(self) -> Path:
        launcher_py = self.repo_root / "apps" / "api" / "launcher.py"
        if not launcher_py.is_file():
            raise SplashStartupError(
                0,
                f"No se encontro apps/api/launcher.py en {self.repo_root}. "
                "Verifique la ubicacion del ejecutable dentro del proyecto.",
            )
        venv_python = resolve_venv_python(self.repo_root, prefer_windowless=True)
        if venv_python is None:
            raise SplashStartupError(
                0,
                f"Entorno virtual .venv no encontrado en {self.repo_root}. "
                "Ejecute una vez: uv sync --python 3.12 --group dev",
            )
        try:
            self.app_data_dir.mkdir(parents=True, exist_ok=True)
            db_path = self.app_data_dir / "studio.db"
            conn = sqlite3.connect(str(db_path), timeout=5.0)
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                mode_row = conn.execute("PRAGMA journal_mode;").fetchone()
                mode = str(mode_row[0]).lower() if mode_row else ""
                if mode != "wal":
                    raise RuntimeError(f"journal_mode inesperado: {mode}")
            finally:
                conn.close()
        except Exception as exc:
            raise SplashStartupError(
                0, f"No se pudo inicializar SQLite WAL en {self.app_data_dir}: {exc}"
            ) from exc
        return venv_python

    def _step2_check_tools_and_vault(self) -> dict[str, bool]:
        ffmpeg_ok = bool(shutil.which("ffmpeg") or shutil.which("ffmpeg.exe"))
        ffprobe_ok = bool(shutil.which("ffprobe") or shutil.which("ffprobe.exe"))
        mpv_ok = bool(shutil.which("mpv") or shutil.which("mpv.exe"))
        vault_path = self.app_data_dir / "vault.enc"
        vault_ok = vault_path.is_file()
        append_launcher_log(
            self.log_path,
            f"Herramientas: ffmpeg={ffmpeg_ok}, ffprobe={ffprobe_ok}, mpv={mpv_ok}, vault_enc={vault_ok}",
        )
        if not ffmpeg_ok or not ffprobe_ok:
            missing = [n for n, ok in (("ffmpeg", ffmpeg_ok), ("ffprobe", ffprobe_ok)) if not ok]
            raise SplashStartupError(
                1,
                f"Herramientas obligatorias ausentes en PATH: {', '.join(missing)}. "
                "Instale FFmpeg 7+ y agreguelo al PATH de Windows.",
            )
        return {
            "FFmpeg": ffmpeg_ok,
            "ffprobe": ffprobe_ok,
            "mpv": mpv_ok,
            "DPAPI": vault_ok,
        }

    def _step3_start_backend(self, venv_python: Path, token: str) -> subprocess.Popen[Any]:
        cmd = [
            str(venv_python),
            "-m",
            "apps.api.launcher",
            "--no-browser",
            "--port",
            str(self.port),
            "--session-token",
            token,
            "--log-file",
            str(self.log_path),
        ]
        try:
            if self._spawn_backend_cb is not None:
                return self._spawn_backend_cb(cmd, self.repo_root, self.log_path)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            return subprocess.Popen(
                cmd,
                cwd=str(self.repo_root),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                **hidden_subprocess_kwargs(),
            )
        except OSError as exc:
            raise SplashStartupError(
                2, f"No se pudo iniciar el motor local FastAPI ({venv_python}): {exc}"
            ) from exc

    def _step4_wait_health_and_ws(self, token: str) -> None:
        deadline = time.monotonic() + self.health_timeout_s
        healthy = False
        while time.monotonic() < deadline:
            if self.backend_proc is not None and self.backend_proc.poll() is not None:
                rc = self.backend_proc.returncode
                raise SplashStartupError(
                    3,
                    f"El servidor FastAPI se detuvo prematuramente durante el arranque (codigo {rc}). "
                    "Revise data/studio_launcher.log para el detalle completo.",
                )
            ok, status_code, _ = self._health_probe_cb(self.host, self.port, token)
            if ok and status_code == 200:
                healthy = True
                break
            time.sleep(0.15)

        if not healthy:
            raise SplashStartupError(
                3,
                f"Tiempo de espera agotado ({self.health_timeout_s:.0f}s) esperando "
                f"http://{self.host}:{self.port}/api/health.",
            )

        ws_ok = False
        ws_deadline = time.monotonic() + 4.0
        while time.monotonic() < ws_deadline:
            if self._ws_probe_cb(self.host, self.port, token):
                ws_ok = True
                break
            time.sleep(0.15)
        if not ws_ok:
            raise SplashStartupError(
                3,
                f"El servidor responde en /api/health pero el canal WebSocket /ws/studio "
                f"no completo el handshake en {self.host}:{self.port}.",
            )

    def _step5_open_studio_window(
        self, url: str
    ) -> tuple[subprocess.Popen[Any], tempfile.TemporaryDirectory[str]]:
        profile_root = self.app_data_dir / "edge_profile"
        profile_root.mkdir(parents=True, exist_ok=True)
        temp_dir = tempfile.TemporaryDirectory(dir=profile_root, ignore_cleanup_errors=True)
        try:
            if self._launch_browser_cb is not None:
                proc = self._launch_browser_cb(url, Path(temp_dir.name))
            else:
                proc = launch_browser_app_window(url, profile_dir=Path(temp_dir.name))
            if proc is None:
                temp_dir.cleanup()
                raise SplashStartupError(
                    4,
                    "No se encontro Microsoft Edge ni Google Chrome instalado para abrir "
                    "la ventana nativa de Concert Remaster Studio.",
                )
            return proc, temp_dir
        except SplashStartupError:
            raise
        except OSError as exc:
            temp_dir.cleanup()
            raise SplashStartupError(
                4, f"Error abriendo Edge/Chrome en modo --app: {exc}"
            ) from exc

    def shutdown_backend(self) -> None:
        """Stop spawned FastAPI server cleanly without leaving orphan processes."""
        proc = self.backend_proc
        self.backend_proc = None
        if proc is not None:
            remove_runtime_state(self.state_file, expected_pid=proc.pid)
            if proc.poll() is None:
                with contextlib.suppress(OSError):
                    proc.terminate()
                try:
                    proc.wait(timeout=4.0)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(OSError):
                        proc.kill()
                    with contextlib.suppress(Exception):
                        proc.wait(timeout=2.0)
        if self.profile_tempdir is not None:
            with contextlib.suppress(Exception):
                self.profile_tempdir.cleanup()
            self.profile_tempdir = None


# ---------------------------------------------------------------------------
# Glassmorphism Borderless Tkinter Splash Screen
# ---------------------------------------------------------------------------


def open_log_file_in_os(log_path: Path) -> None:
    """Open ``data/studio_launcher.log`` with the OS default viewer (Notepad on Windows)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not log_path.exists():
        log_path.write_text("", encoding="utf-8")
    if sys.platform == "win32":
        with contextlib.suppress(OSError):
            os.startfile(str(log_path))  # type: ignore[attr-defined]


class StudioSplashApp:
    """Borderless dark Glassmorphism Splash window guiding steps 1..5."""

    BG_OUTER = "#0B1020"
    BG_CARD = "#111930"
    BORDER_ACCENT = "#3B82F6"
    ACCENT_CYAN = "#38BDF8"
    TEXT_STRONG = "#F1F5F9"
    TEXT_MUTED = "#94A3B8"
    ERROR_BG = "#1E1635"
    ERROR_BORDER = "#818CF8"
    ERROR_TEXT = "#E0E7FF"

    def __init__(self, runner: SplashStartupRunner) -> None:
        import tkinter as tk

        self._tk = tk
        self.runner = runner
        self.result: StartupResult | None = None
        self.failed_error: str | None = None
        self._target_pct: float = 0.0
        self._display_pct: float = 0.0
        self._closed = False

        self.root = tk.Tk()
        self.root.title(APP_TITLE)
        self.root.overrideredirect(True)
        self.root.configure(bg=self.BORDER_ACCENT)
        self.root.attributes("-topmost", True)

        width, height = 560, 410
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        x = max(0, (sw - width) // 2)
        y = max(0, (sh - height) // 2)
        self.root.geometry(f"{width}x{height}+{x}+{y}")

        # Outer 1px glowing border container
        outer = tk.Frame(self.root, bg=self.BG_OUTER, padx=24, pady=20)
        outer.pack(fill="both", expand=True, padx=1, pady=1)

        # Header
        header = tk.Frame(outer, bg=self.BG_OUTER)
        header.pack(fill="x")

        tk.Label(
            header,
            text="CONCERT REMASTER STUDIO",
            font=("Segoe UI", 15, "bold"),
            fg=self.TEXT_STRONG,
            bg=self.BG_OUTER,
            anchor="w",
        ).pack(side="left")

        tk.Label(
            header,
            text="v2.0 · BLACKWELL 10-BIT",
            font=("Consolas", 9, "bold"),
            fg=self.ACCENT_CYAN,
            bg="#152347",
            padx=8,
            pady=3,
        ).pack(side="right")

        self.subtitle_lbl = tk.Label(
            outer,
            text="Iniciando Cabina de Estudio local en 127.0.0.1 (cero ventanas de consola)",
            font=("Segoe UI", 9),
            fg=self.TEXT_MUTED,
            bg=self.BG_OUTER,
            anchor="w",
        )
        self.subtitle_lbl.pack(fill="x", pady=(4, 14))

        # Smooth Progress Bar Canvas
        bar_frame = tk.Frame(outer, bg=self.BG_OUTER)
        bar_frame.pack(fill="x", pady=(0, 14))

        self.bar_width = 510
        self.progress_canvas = tk.Canvas(
            bar_frame,
            width=self.bar_width,
            height=8,
            bg="#192544",
            highlightthickness=0,
            bd=0,
        )
        self.progress_canvas.pack(fill="x")
        self.progress_rect = self.progress_canvas.create_rectangle(
            0, 0, 4, 8, fill=self.BORDER_ACCENT, width=0
        )
        self.progress_glow = self.progress_canvas.create_rectangle(
            0, 0, 4, 8, fill=self.ACCENT_CYAN, width=0
        )

        # 5-Step Checklist Panel
        checklist_card = tk.Frame(
            outer,
            bg=self.BG_CARD,
            highlightbackground="#233560",
            highlightthickness=1,
            padx=14,
            pady=12,
        )
        checklist_card.pack(fill="x")

        self._step_badges: list[Any] = []
        self._step_texts: list[Any] = []
        self._step_details: list[Any] = []
        for idx, (tag, text) in enumerate(SPLASH_STEP_LABELS):
            row = tk.Frame(checklist_card, bg=self.BG_CARD)
            row.pack(fill="x", pady=4)

            badge = tk.Label(
                row,
                text="[  ]",
                font=("Consolas", 9, "bold"),
                fg=self.TEXT_MUTED,
                bg=self.BG_CARD,
                width=5,
                anchor="w",
            )
            badge.pack(side="left")

            lbl = tk.Label(
                row,
                text=f"{tag} {text}",
                font=("Segoe UI", 9),
                fg=self.TEXT_MUTED,
                bg=self.BG_CARD,
                anchor="w",
            )
            lbl.pack(side="left", fill="x", expand=True)

            detail_lbl = tk.Label(
                row,
                text="",
                font=("Consolas", 8),
                fg=self.ACCENT_CYAN,
                bg=self.BG_CARD,
                anchor="e",
            )
            detail_lbl.pack(side="right")

            self._step_badges.append(badge)
            self._step_texts.append(lbl)
            self._step_details.append(detail_lbl)
            _ = idx

        # Status / Error Footer (hidden error box revealed only on error)
        self.status_lbl = tk.Label(
            outer,
            text="Preparando entorno...",
            font=("Consolas", 8),
            fg=self.TEXT_MUTED,
            bg=self.BG_OUTER,
            anchor="w",
        )
        self.status_lbl.pack(fill="x", pady=(12, 0))

        self.error_frame = tk.Frame(
            outer,
            bg=self.ERROR_BG,
            highlightbackground=self.ERROR_BORDER,
            highlightthickness=1,
            padx=12,
            pady=10,
        )
        self.error_msg_lbl = tk.Label(
            self.error_frame,
            text="",
            font=("Segoe UI", 9),
            fg=self.ERROR_TEXT,
            bg=self.ERROR_BG,
            justify="left",
            wraplength=480,
            anchor="w",
        )
        self.error_msg_lbl.pack(fill="x")

        btn_row = tk.Frame(self.error_frame, bg=self.ERROR_BG)
        btn_row.pack(fill="x", pady=(8, 0))

        tk.Button(
            btn_row,
            text="Ver Log",
            command=lambda: open_log_file_in_os(self.runner.log_path),
            font=("Segoe UI", 9, "bold"),
            fg="#FFFFFF",
            bg=self.BORDER_ACCENT,
            activebackground="#2563EB",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=14,
            pady=4,
            cursor="hand2",
        ).pack(side="left")

        tk.Button(
            btn_row,
            text="Cerrar",
            command=self._handle_close_on_error,
            font=("Segoe UI", 9),
            fg=self.TEXT_STRONG,
            bg="#1E293B",
            activebackground="#334155",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=14,
            pady=4,
            cursor="hand2",
        ).pack(side="right")

        self.runner._on_step = self._schedule_step_update

    def _schedule_step_update(self, ev: StepProgressEvent) -> None:
        if not self._closed:
            with contextlib.suppress(Exception):
                self.root.after(0, self._apply_step_update, ev)

    def _apply_step_update(self, ev: StepProgressEvent) -> None:
        if self._closed:
            return
        self._target_pct = max(self._target_pct, float(ev.percent))
        if 0 <= ev.step_index < len(self._step_badges):
            badge = self._step_badges[ev.step_index]
            lbl = self._step_texts[ev.step_index]
            det = self._step_details[ev.step_index]
            if ev.status == "running":
                badge.configure(text="[..]", fg=self.BORDER_ACCENT)
                lbl.configure(fg=self.TEXT_STRONG)
            elif ev.status == "done":
                badge.configure(text="[OK]", fg=self.ACCENT_CYAN)
                lbl.configure(fg=self.TEXT_STRONG)
                if ev.detail:
                    det.configure(text=ev.detail[:32])
            elif ev.status == "error":
                badge.configure(text="[!!]", fg=self.ERROR_BORDER)
                lbl.configure(fg=self.ERROR_TEXT)
        if ev.detail:
            self.status_lbl.configure(text=ev.detail)

    def _animate_progress(self) -> None:
        if self._closed:
            return
        if self._display_pct < self._target_pct:
            step = max(0.8, (self._target_pct - self._display_pct) * 0.22)
            self._display_pct = min(self._target_pct, self._display_pct + step)
        fill_w = max(4, int((self._display_pct / 100.0) * self.bar_width))
        glow_start = max(0, fill_w - 48)
        self.progress_canvas.coords(self.progress_rect, 0, 0, fill_w, 8)
        self.progress_canvas.coords(self.progress_glow, glow_start, 0, fill_w, 8)
        self.root.after(25, self._animate_progress)

    def _show_error(self, step_index: int, message: str) -> None:
        if self._closed:
            return
        self.failed_error = message
        self._apply_step_update(
            StepProgressEvent(step_index=step_index, status="error", percent=int(self._display_pct))
        )
        self.progress_canvas.itemconfigure(self.progress_rect, fill=self.ERROR_BORDER)
        self.progress_canvas.itemconfigure(self.progress_glow, fill=self.ERROR_BORDER)
        self.status_lbl.configure(
            text=f"Fallo de arranque. Log: {self.runner.log_path}", fg=self.ERROR_BORDER
        )
        self.error_msg_lbl.configure(text=message)
        self.error_frame.pack(fill="x", pady=(10, 0))
        # Expand Splash slightly so error box & buttons are fully readable
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        width, height = 560, 520
        self.root.geometry(f"{width}x{height}+{max(0, (sw - width) // 2)}+{max(0, (sh - height) // 2)}")

    def _handle_close_on_error(self) -> None:
        self._closed = True
        self.runner.shutdown_backend()
        with contextlib.suppress(Exception):
            self.root.destroy()

    def _finish_success(self, res: StartupResult) -> None:
        self.result = res
        self._target_pct = 100.0
        self._display_pct = 100.0
        self.progress_canvas.coords(self.progress_rect, 0, 0, self.bar_width, 8)
        self.progress_canvas.coords(self.progress_glow, max(0, self.bar_width - 48), 0, self.bar_width, 8)
        # Brief smooth handoff before closing Splash
        self.root.after(450, self._close_splash_only)

    def _close_splash_only(self) -> None:
        self._closed = True
        with contextlib.suppress(Exception):
            self.root.destroy()

    def _worker_thread(self) -> None:
        try:
            res = self.runner.run_all_steps()
            self.root.after(0, self._finish_success, res)
        except SplashStartupError as exc:
            append_launcher_log(self.runner.log_path, f"ERROR paso {exc.step_index + 1}: {exc}", level="ERROR")
            self.runner.shutdown_backend()
            self.root.after(0, self._show_error, exc.step_index, str(exc))
        except Exception as exc:
            tb = traceback.format_exc()
            append_launcher_log(self.runner.log_path, f"ERROR inesperado: {exc}\n{tb}", level="ERROR")
            self.runner.shutdown_backend()
            self.root.after(0, self._show_error, 0, f"Error inesperado iniciando Studio: {exc}")

    def run(self) -> StartupResult | None:
        self._animate_progress()
        worker = threading.Thread(target=self._worker_thread, daemon=True)
        worker.start()
        self.root.mainloop()
        return self.result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Concert Remaster Studio v2.0 Desktop Splash Launcher")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Local FastAPI port (default 8765)")
    parser.add_argument("--project-root", default="", help="Explicit Concert Remaster Studio root path")
    parser.add_argument("--headless", action="store_true", help="Run without Tk splash UI (diagnostics/CI)")
    args = parser.parse_args(argv)

    repo_root = find_repo_root(args.project_root or None)
    _job_handle = _attach_windows_job_kill_on_close()
    _ = _job_handle  # Keep handle alive until launcher exits so KILL_ON_JOB_CLOSE fires on teardown.

    runner = SplashStartupRunner(repo_root=repo_root, host=DEFAULT_HOST, port=args.port)

    # 1. Single-instance check: focus/open existing Studio without spawning duplicate servers
    existing = runner.try_attach_existing_instance()
    if existing is not None:
        return 0

    # 2. Launch via Glassmorphism Splash Screen (or headless mode for CLI/tests)
    result: StartupResult | None = None
    if args.headless:
        try:
            result = runner.run_all_steps()
        except Exception as exc:
            append_launcher_log(runner.log_path, f"ERROR headless: {exc}", level="ERROR")
            runner.shutdown_backend()
            return 1
    else:
        splash = StudioSplashApp(runner)
        result = splash.run()

    if result is None:
        runner.shutdown_backend()
        return 1

    # 3. Monitor main Edge/Chrome --app window and stop FastAPI cleanly when closed
    try:
        if result.browser_proc is not None:
            result.browser_proc.wait()
            append_launcher_log(
                runner.log_path,
                "Ventana principal cerrada por el usuario; deteniendo motor local FastAPI limpiamente.",
            )
    finally:
        runner.shutdown_backend()
    return 0


__all__ = [
    "APP_TITLE",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "SPLASH_STEP_LABELS",
    "SplashStartupError",
    "SplashStartupRunner",
    "StartupResult",
    "StepProgressEvent",
    "StudioSplashApp",
    "check_existing_studio_instance",
    "find_app_browser_executable",
    "find_repo_root",
    "focus_existing_studio_window",
    "hidden_subprocess_kwargs",
    "launch_browser_app_window",
    "main",
    "probe_http_health",
    "resolve_venv_python",
    "verify_websocket_handshake",
]


if __name__ == "__main__":
    raise SystemExit(main())
