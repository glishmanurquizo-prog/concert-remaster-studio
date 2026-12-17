@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Entorno .venv no encontrado. Ejecute: uv sync --python 3.12 --group dev
    pause
    exit /b 1
)

REM Sin argumentos: prioriza el ejecutable nativo con Splash Screen (cero ventana negra)
if "%~1"=="" (
    if exist "%~dp0dist\ConcertRemasterStudio.exe" (
        start "" "%~dp0dist\ConcertRemasterStudio.exe"
        endlocal & exit /b 0
    )
    if exist "%~dp0Concert Remaster Studio.vbs" (
        start "" wscript.exe //nologo "%~dp0Concert Remaster Studio.vbs"
        endlocal & exit /b 0
    )
)

echo Iniciando Concert Remaster Studio v2.0 (127.0.0.1 + Edge/Chrome --app)...
".venv\Scripts\python.exe" -m apps.api.launcher %*
endlocal & exit /b %ERRORLEVEL%
