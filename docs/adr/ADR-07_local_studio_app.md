# ADR-07: Aplicación Local Windows "Concert Remaster Studio" (apps/api + apps/web)
- **Fecha:** Diciembre 2026
- **Estado:** Arbitrado y Sellado para Producción v2.0

## 1. Decisión Ganadora
- **Stack Local Windows:** Backend **FastAPI + SQLite WAL + WebSockets** (`uv` sobre `.venv` local) + Frontend **React 19 + Vite + Tailwind v4 + shadcn/ui** abierto en ventana dedicada **`msedge.exe --app=http://127.0.0.1:<puerto>/?token=<efimero>`** (arranque objetivo `< 3 s`, 0 empaquetado PyInstaller).
- **Blindaje de Sistema Windows:**
  - `ProactorEventLoop` + **Windows Job Object (`KILL_ON_JOB_CLOSE`)** para garantizar 0 subprocesos zombies (`ffmpeg`, `vspipe`, `mpv`, `rclone`).
  - Micro-subproceso STA dedicado (`fs_picker_helper.py`) para abrir el selector nativo de Windows sin subir archivos de 10 GB por HTTP.
  - Bóveda local cifrada **`DPAPI + Fernet`** (`vault.enc`), autenticación `modal.Client.from_credentials()`, inyección de secretos solo por `env=` y filtro regex en logs (`ak-`, `as-`, `hf_`, `rpa_`, `ya29.`).
  - Seguridad local: bind estricto a `127.0.0.1` + cabecera efímera `X-Studio-Session`.
- **Visor Forense A/B Doble Vía (Resuelve HEVC 10-bit 45–60 Mbps):**
  - **Vía 1 (`<canvas>` Web):** Backend decodifica fotogramas exactos con `FFmpeg/PyAV + zscale` (BT.601/BT.709 explícito) -> **WebP Lossless** + caché LRU `±15` cuadros -> `<canvas>` (`imageSmoothingEnabled=false`) con cortinilla *split-wipe*, lupa 200%–400%, modo Diff y salto en 1 clic a costuras `600f`/`1200f` o alertas QA.
  - **Vía 2 (Reproducción 10-bit fluida):** **`mpv.exe`** externo controlado por Named Pipe `\\.\pipe\crs-mpv-studio` sincronizado con pistas múltiples (`--external-files=`).
- **Orquestación Cloud Duradera y Seguridad Financiera:**
  - SQLite en modo `WAL` (`busy_timeout=5000`, `BEGIN IMMEDIATE`) persistiendo `batches`, `songs`, `segments` (`modal_call_id`), `cost_ledger` y `app_events` (replay WebSocket por `last_seq`).
  - **Pre-Calculadora + Doble Tope (`max_batch_usd` / `max_daily_usd`):** Usa `Workspace.billing.rates()` con **respaldo automático a `rate_card.py`** si el plan Starter restringe el método; devuelve `409 Conflict` si supera tope sin `budget_override_ack: true`.
  - **Kill-Switch Global (`Ctrl+Shift+K`, 4 etapas):** Congela cola -> `fc.cancel(terminate_containers=True)` -> `app.stop()` (+ RunPod/Colab si activos) -> sondeo `modal container list --json` + `modal container stop -y` hasta confirmar **`live_containers == 0`**.
  - **Paneles integrados con los 7 ADRs:** Panel 1 (Biblioteca + `cadence_probe` EXP-04), Panel 2 (Recetas incluyendo Perfil Audio A/B/C EXP-05, modo VSR 2.5x/2.0x y política temporal), Panel 3 (Monitor vivo 10 slots RTX-PRO-6000 / Hot Seal + logs + costo), Panel 4 (QA Semáforo EXP-06 + Visor A/B).

## 2. Opciones Descartadas (Prohibidas)
- Tauri v2 con sidecar PyInstaller (arranque de 13–37 s en Windows por descompresión/AV).
- PySide6 + `libmpv` embebido en `QWidget.winId()` (fricción High-DPI/overlay y riesgo de caída del proceso GUI).
- Reproducción directa de HEVC 10-bit en `<video>` del navegador para QA (57% soporte Edge + desvíos de color Chromium).
- Ejecutar Modal con `app.run()` / `starmap()` bloqueantes desde la app local (pierde estado ante cortes de luz).