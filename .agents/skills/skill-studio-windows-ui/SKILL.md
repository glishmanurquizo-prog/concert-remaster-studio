---
name: skill-studio-windows-ui
description: Use when building or editing apps/api/ (FastAPI, SQLite WAL, DPAPI vault, Windows Job Object, WebSockets) or apps/web/ (React 19, Vite, Tailwind v4, shadcn/ui, split-wipe A/B viewer, Kill-Switch).
---
# Skill: Concert Remaster Studio — Windows Local App (`ADR-07`)

## Backend Architecture (`apps/api/`)
- Runtime: Python 3.12 via `uv`, launched by `start_studio.bat` -> `launcher.py` (`ProactorEventLoop` + Windows Job Object `KILL_ON_JOB_CLOSE` + `msedge.exe --app=http://127.0.0.1:<port>/?token=<ephemeral>`).
- Bind strictly to `127.0.0.1`; enforce ephemeral `X-Studio-Session` header on every REST/WS request.
- SQLite WAL (`%LOCALAPPDATA%\ConcertRemasterStudio\studio.db`): `PRAGMA journal_mode=WAL`, `synchronous=NORMAL`, `busy_timeout=5000`, `wal_autocheckpoint=1000`, writes under `BEGIN IMMEDIATE`.
- Native Windows file/folder picker runs in isolated STA micro-subprocess (`fs_picker_helper.py`); never upload 1–10 GB videos via HTTP.
- Vault: encrypt credentials in `vault.enc` via Windows DPAPI + Fernet; authenticate Modal via `modal.Client.from_credentials()` (always close client); redact `ak-`, `as-`, `hf_`, `rpa_`, `ya29.` in all loggers/WS.
- WebSocket `/ws/studio?last_seq=N&token=<session>` replays missed `app_events` and pushes `batch.progress`, `gpu.slots`, `log.line`, `cost.tick`, `killswitch.status`, `qa.ready`.

## Kill-Switch & A/B Viewer
- Kill-Switch (`Ctrl+Shift+K`, always visible): (1) freeze local queue in SQLite -> (2) `fc.cancel(terminate_containers=True)` -> (3) `app.stop()` (+ secondary providers) -> (4) poll `modal container list --json` + force `modal container stop -y` until `live_containers == 0`.
- A/B Viewer Dual Path (never use browser `<video>` for HEVC 10-bit QA):
  - Path 1: `GET /api/viewer/{song_id}/frame` decodes exact frame via FFmpeg/PyAV `zscale` (explicit BT.601/BT.709) -> WebP Lossless + `±15` LRU cache -> HTML5 `<canvas>` (`imageSmoothingEnabled=false`) with split-wipe, 200%–400% zoom, Diff mode, and 1-click seam jumps.
  - Path 2: `POST /api/viewer/{song_id}/mpv` controls external `mpv.exe` via Named Pipe `\\.\pipe\crs-mpv-studio` with `--external-files=`.