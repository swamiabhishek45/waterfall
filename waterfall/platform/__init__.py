"""The operating-system layer: `get_desktop()` returns the backend for this machine."""
from __future__ import annotations

import sys

from .base import Desktop


def get_desktop() -> Desktop:
    if sys.platform == "win32":
        from .windows.desktop import WindowsDesktop
        return WindowsDesktop()
    if sys.platform.startswith("linux"):
        from .linux.desktop import LinuxDesktop
        return LinuxDesktop()
    raise RuntimeError(f"{sys.platform} is not supported (Waterfall runs on Linux and Windows)")
