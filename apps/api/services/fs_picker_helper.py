"""Isolated STA micro-subprocess for native Windows file/folder selection (ADR-07).

Runs as ``python -m apps.api.services.fs_picker_helper --mode files|folder`` so COM STA
GUI dialogs never block or destabilize FastAPI's ProactorEventLoop and multi-GB media
files are never uploaded over HTTP.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Literal

from pydantic import BaseModel, Field

from core.process_utils import hidden_subprocess_kwargs

MEDIA_FILETYPES: list[tuple[str, str]] = [
    ("Video de Concierto", "*.vob *.mpg *.mpeg *.m2v *.mp4 *.mkv *.mov *.ts *.avi"),
    ("Todos los archivos", "*.*"),
]


class PickerResult(BaseModel):
    """Structured result returned by the native Windows file/folder dialog."""

    cancelled: bool = False
    paths: list[str] = Field(default_factory=list)
    mode: Literal["files", "folder"] = "files"


def _run_sta_dialog(mode: Literal["files", "folder"], title: str) -> PickerResult:
    """Open native Windows Explorer picker on an STA thread."""
    if sys.platform == "win32":
        import ctypes

        # Ensure Single-Threaded Apartment (COINIT_APARTMENTTHREADED = 0x2)
        ctypes.windll.ole32.CoInitializeEx(None, 0x2)

    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except Exception:
        pass

    try:
        if mode == "folder":
            selected = filedialog.askdirectory(
                parent=root,
                title=title or "Seleccionar carpeta de conciertos",
                mustexist=True,
            )
            if not selected:
                return PickerResult(cancelled=True, paths=[], mode="folder")
            return PickerResult(cancelled=False, paths=[str(selected)], mode="folder")

        selected_files = filedialog.askopenfilenames(
            parent=root,
            title=title or "Seleccionar videos de concierto",
            filetypes=MEDIA_FILETYPES,
        )
        if not selected_files:
            return PickerResult(cancelled=True, paths=[], mode="files")
        return PickerResult(cancelled=False, paths=[str(p) for p in selected_files], mode="files")
    finally:
        root.destroy()


async def pick_local_paths(
    mode: Literal["files", "folder"] = "files",
    title: str = "",
    timeout_s: float = 300.0,
) -> PickerResult:
    """Launch isolated STA micro-subprocess to select local paths safely."""
    cmd = [
        sys.executable,
        "-m",
        "apps.api.services.fs_picker_helper",
        "--mode",
        mode,
        "--title",
        title,
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        **hidden_subprocess_kwargs(),
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return PickerResult(cancelled=True, paths=[], mode=mode)

    if proc.returncode != 0:
        err = stderr_b.decode(errors="replace").strip()
        raise RuntimeError(f"Error en selector nativo Windows: {err}")

    raw = stdout_b.decode("utf-8", errors="replace").strip()
    if not raw:
        return PickerResult(cancelled=True, paths=[], mode=mode)
    return PickerResult.model_validate(json.loads(raw))


def main() -> None:
    parser = argparse.ArgumentParser(description="STA native Windows file/folder picker helper")
    parser.add_argument("--mode", choices=["files", "folder"], default="files")
    parser.add_argument("--title", default="")
    args = parser.parse_args()
    result = _run_sta_dialog(args.mode, args.title)
    sys.stdout.write(result.model_dump_json())
    sys.stdout.flush()


if __name__ == "__main__":
    main()
