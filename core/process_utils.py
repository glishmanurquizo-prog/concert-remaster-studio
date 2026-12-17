"""Cross-platform subprocess helpers suppressing Windows console popups (ADR-07)."""

from __future__ import annotations

import subprocess
import sys
from typing import Any


def hidden_subprocess_kwargs() -> dict[str, Any]:
    """Return subprocess kwargs that hide CMD/PowerShell windows on Windows.

    Safe to unpack (``**hidden_subprocess_kwargs()``) into ``subprocess.run``,
    ``subprocess.Popen``, and ``asyncio.create_subprocess_exec``. Returns ``{}``
    on non-Windows platforms.
    """
    if sys.platform != "win32":
        return {}
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE
    return {
        "creationflags": subprocess.CREATE_NO_WINDOW,
        "startupinfo": startupinfo,
    }


__all__ = ["hidden_subprocess_kwargs"]
