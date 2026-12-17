"""Build native Windows executable ``dist/ConcertRemasterStudio.exe`` (ADR-07).

Usage (PowerShell):
    .\\.venv\\Scripts\\python.exe ops/build_exe.py

Responsibilities:
1. Ensure ``Pillow`` and ``PyInstaller`` are installed inside ``.venv`` (auto-installing if absent).
2. Generate a professional multi-resolution studio ``.ico`` with Pillow if missing.
3. Compile ``apps/desktop/splash_launcher.py`` with ``PyInstaller --noconsole --onefile``
   excluding heavy ML/backend packages so the native launcher stays small and opens in < 0.3 s.
"""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.process_utils import hidden_subprocess_kwargs  # noqa: E402

EXE_NAME = "ConcertRemasterStudio"
EXCLUDED_HEAVY_MODULES: tuple[str, ...] = (
    "torch",
    "torchvision",
    "torchaudio",
    "numpy",
    "scipy",
    "cv2",
    "modal",
    "fastapi",
    "uvicorn",
    "starlette",
    "pydantic",
    "onnxruntime",
    "matplotlib",
    "av",
    "pytest",
    "ruff",
    "PIL",
    "Pillow",
)


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def ensure_build_dependencies(python_exe: Path | None = None) -> None:
    """Install ``pillow`` and ``pyinstaller`` into ``.venv`` if not already available."""
    py = Path(python_exe) if python_exe else Path(sys.executable)
    missing: list[str] = []
    if not _has_module("PIL"):
        missing.append("pillow")
    if not _has_module("PyInstaller"):
        missing.append("pyinstaller")
    if not missing:
        return

    print(f"[BUILD] Instalando dependencias de empaquetado faltantes: {', '.join(missing)}...")
    uv_bin = shutil.which("uv") or shutil.which("uv.exe")
    if uv_bin:
        cmd = [uv_bin, "pip", "install", "--python", str(py), *missing]
    else:
        cmd = [str(py), "-m", "pip", "install", "--upgrade", *missing]

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        **hidden_subprocess_kwargs(),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"No se pudieron instalar {', '.join(missing)} en .venv:\n"
            f"{proc.stdout}\n{proc.stderr}"
        )


def generate_studio_icon(icon_path: Path, *, overwrite: bool = False) -> Path:
    """Generate a crisp multi-size Studio ``.ico`` (dark glass + cyan/blue orbital emblem)."""
    icon_path = Path(icon_path)
    if icon_path.is_file() and icon_path.stat().st_size > 1024 and not overwrite:
        return icon_path

    from PIL import Image, ImageDraw  # type: ignore[import-untyped]

    icon_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Deep studio dark slate rounded badge (#0B1020) with electric blue accent (#3B82F6)
    draw.rounded_rectangle(
        (10, 10, 246, 246),
        radius=54,
        fill=(11, 16, 32, 255),
        outline=(59, 130, 246, 255),
        width=10,
    )
    # Inner subtle glass rim
    draw.rounded_rectangle(
        (24, 24, 232, 232),
        radius=42,
        fill=(17, 25, 48, 255),
        outline=(56, 189, 248, 120),
        width=3,
    )
    # Concentric orbital rings evoking Blackwell 10-bit studio core
    draw.ellipse((52, 52, 204, 204), outline=(59, 130, 246, 230), width=10)
    draw.ellipse((74, 74, 182, 182), outline=(56, 189, 248, 255), width=8)
    draw.ellipse((104, 104, 152, 152), fill=(56, 189, 248, 255))
    draw.ellipse((118, 118, 138, 138), fill=(241, 245, 249, 255))

    img.save(
        icon_path,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    return icon_path


def build_studio_executable(
    *,
    repo_root: Path = REPO_ROOT,
    icon_path: Path | None = None,
    regenerate_icon: bool = False,
) -> Path:
    """Compile ``dist/ConcertRemasterStudio.exe`` via PyInstaller ``--noconsole --onefile``."""
    root = Path(repo_root).resolve()
    entry_script = root / "apps" / "desktop" / "splash_launcher.py"
    if not entry_script.is_file():
        raise FileNotFoundError(f"Script de arranque no encontrado: {entry_script}")

    ensure_build_dependencies(Path(sys.executable))

    default_ico = root / "apps" / "web" / "public" / "favicon.ico"
    fallback_ico = root / "data" / "studio_icon.ico"
    if icon_path is not None:
        resolved_ico = generate_studio_icon(icon_path, overwrite=regenerate_icon)
    elif default_ico.is_file() and default_ico.stat().st_size > 1024 and not regenerate_icon:
        resolved_ico = default_ico
    else:
        resolved_ico = generate_studio_icon(fallback_ico, overwrite=True)

    dist_dir = root / "dist"
    work_dir = root / "build" / "pyinstaller"
    dist_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    cmd: list[str] = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconsole",
        "--onefile",
        "--clean",
        "--noconfirm",
        "--name",
        EXE_NAME,
        "--icon",
        str(resolved_ico),
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(work_dir),
        "--specpath",
        str(work_dir),
    ]
    for mod in EXCLUDED_HEAVY_MODULES:
        cmd.extend(["--exclude-module", mod])
    cmd.append(str(entry_script))

    print(f"[BUILD] Compilando {EXE_NAME}.exe con PyInstaller (icono={resolved_ico.name})...")
    proc = subprocess.run(
        cmd,
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        **hidden_subprocess_kwargs(),
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-40:])
        raise RuntimeError(f"PyInstaller fallo (rc={proc.returncode}):\n{tail}")

    exe_suffix = ".exe" if sys.platform == "win32" else ""
    built_exe = dist_dir / f"{EXE_NAME}{exe_suffix}"
    if not built_exe.is_file() or built_exe.stat().st_size == 0:
        raise RuntimeError(f"PyInstaller termino sin generar el ejecutable esperado: {built_exe}")

    size_mb = built_exe.stat().st_size / (1024 * 1024)
    print(f"[BUILD] OK: {built_exe} ({size_mb:.2f} MB)")
    return built_exe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compilar dist/ConcertRemasterStudio.exe")
    parser.add_argument(
        "--regenerate-icon",
        action="store_true",
        help="Regenerar icono studio_icon.ico con Pillow antes de compilar",
    )
    args = parser.parse_args(argv)
    try:
        build_studio_executable(regenerate_icon=args.regenerate_icon)
    except Exception as exc:
        print(f"[BUILD] ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
