@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
set "EXE_PATH=%ROOT_DIR%\dist\ConcertRemasterStudio.exe"
set "BUILD_SCRIPT=%ROOT_DIR%\ops\build_exe.py"
set "ICON_PATH=%ROOT_DIR%\apps\web\public\favicon.ico"
set "FALLBACK_ICON=%ROOT_DIR%\data\studio_icon.ico"
set "PYTHON_EXE=%ROOT_DIR%\.venv\Scripts\python.exe"
set "SILENT_MODE=0"
if /I "%~1"=="--silent" set "SILENT_MODE=1"
if /I "%~1"=="/S" set "SILENT_MODE=1"

echo ====================================================================
echo  Concert Remaster Studio v2.0 - Instalador de Acceso Directo Windows
echo ====================================================================

if not exist "%PYTHON_EXE%" (
    echo [ERROR] No se encontro el entorno virtual .venv en "%PYTHON_EXE%".
    echo Ejecute una vez: uv sync --python 3.12 --group dev
    if "%SILENT_MODE%"=="0" pause
    exit /b 1
)

if not exist "%ROOT_DIR%\data" mkdir "%ROOT_DIR%\data"

REM Compilar automaticamente dist\ConcertRemasterStudio.exe si aun no existe
if not exist "%EXE_PATH%" (
    echo [INFO] Ejecutable nativo no encontrado; compilando dist\ConcertRemasterStudio.exe...
    "%PYTHON_EXE%" "%BUILD_SCRIPT%"
    if errorlevel 1 (
        echo [ERROR] Fallo la compilacion de dist\ConcertRemasterStudio.exe.
        if "%SILENT_MODE%"=="0" pause
        exit /b 1
    )
)

if not exist "%EXE_PATH%" (
    echo [ERROR] No se encontro "%EXE_PATH%" tras la compilacion.
    if "%SILENT_MODE%"=="0" pause
    exit /b 1
)

if not exist "%ICON_PATH%" (
    if exist "%FALLBACK_ICON%" (
        set "ICON_PATH=%FALLBACK_ICON%"
    ) else (
        set "ICON_PATH=%EXE_PATH%"
    )
)

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "$root = $env:ROOT_DIR; " ^
    "$exe = $env:EXE_PATH; " ^
    "$ico = $env:ICON_PATH; " ^
    "$ws = New-Object -ComObject WScript.Shell; " ^
    "$targets = @(" ^
    "  (Join-Path ([Environment]::GetFolderPath('Desktop')) 'Concert Remaster Studio.lnk')," ^
    "  (Join-Path ([Environment]::GetFolderPath('Programs')) 'Concert Remaster Studio.lnk')" ^
    "); " ^
    "foreach ($lnkPath in $targets) { " ^
    "  $dir = Split-Path -Parent $lnkPath; " ^
    "  if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }; " ^
    "  $sc = $ws.CreateShortcut($lnkPath); " ^
    "  $sc.TargetPath = $exe; " ^
    "  $sc.Arguments = ''; " ^
    "  $sc.WorkingDirectory = $root; " ^
    "  $sc.Description = 'Concert Remaster Studio v2.0 - Masterizacion 10-bit Blackwell'; " ^
    "  if (Test-Path $ico) { $sc.IconLocation = $ico + ',0' } else { $sc.IconLocation = $exe + ',0' }; " ^
    "  $sc.WindowStyle = 1; " ^
    "  $sc.Save(); " ^
    "  Write-Host ('[OK] Acceso directo creado: ' + $lnkPath); " ^
    "}"

if errorlevel 1 (
    echo [ERROR] No se pudieron crear los accesos directos de Windows.
    if "%SILENT_MODE%"=="0" pause
    exit /b 1
)

echo.
echo [LISTO] Acceso directo apuntando a dist\ConcertRemasterStudio.exe (cero ventanas negras).
if "%SILENT_MODE%"=="0" pause
endlocal & exit /b 0
