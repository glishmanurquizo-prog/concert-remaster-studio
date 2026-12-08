@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Entorno .venv no encontrado. Ejecute: uv sync --python 3.12 --group dev
    pause
    exit /b 1
)

echo Iniciando Concert Remaster Studio v2.0 (127.0.0.1 + Edge --app)...
".venv\Scripts\python.exe" -m apps.api.launcher %*
endlocal & exit /b %ERRORLEVEL%
