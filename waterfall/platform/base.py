"""The platform interface: everything Waterfall needs from the operating system, in global screen
coordinates (logical pixels, origin at the top-left of the primary display)."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..core.actions import KeyCombo, KeyModifier, Rect
from ..core.launch import AppEntry

log = logging.getLogger("waterfall.platform")


@dataclass
class WindowInfo:
    id: Any
    pid: int
    app_name: str
    app_id: Optional[str]
    title: str
    frame: Optional[Rect]  # outer frame in screen coordinates
    content_origin: Optional[Tuple[float, float]] = None  # where window-relative accessibility coordinates start
    is_self: bool = False
    maximized: bool = False
    fullscreen: bool = False
    toolkit_screen_coords: bool = True  # accessibility gives screen coordinates for this window


@dataclass
class RawElement:
    """One accessibility node, in screen coordinates, with the AX-vocabulary role."""
    ref: Any
    role: str
    name: str
    frame: Rect
    description: str = ""
    value: Optional[str] = None
    value_length: Optional[int] = None
    enabled: bool = True
    focused: bool = False
    selected: bool = False
    checked: Optional[bool] = None
    expanded: Optional[bool] = None
    editable: bool = False
    focusable: bool = False
    multiline: bool = False
    parent: Any = None
    depth: int = 0
    aux: bool = False  # in a menu/popup/dialog window of the app, not its main window
    subrole: Optional[str] = None
    children: List[Any] = field(default_factory=list)
    tier: int = 0  # 0 control, 1 structure (row, heading, cell, image), 2 text
    layer: Optional[str] = None  # menu / popover / sheet / dialog it is in
    dialog: Optional[str] = None  # what that sheet or dialog says
    menubar_item: bool = False
    in_menu: bool = False
    is_default: bool = False  # the default button of its window or dialog (Return presses it)


@dataclass
class AXSnapshot:
    found: bool
    app_name: str = ""
    pid: int = 0
    window_title: str = ""
    window_frame: Optional[Rect] = None
    elements: List[RawElement] = field(default_factory=list)
    truncated: bool = False
    running_apps: List[str] = field(default_factory=list)
    ms: int = 0
    notes: List[str] = field(default_factory=list)


@dataclass
class FocusInfo:
    role: Optional[str]
    ref: Any
    ancestors: List[Any]
    name: str = ""
    frame: Optional[Rect] = None
    editable: bool = False
    ancestor_roles: List[str] = field(default_factory=list)
    pid: int = 0


@dataclass
class OpenResult:
    ok: bool
    message: str = ""
    pid: Optional[int] = None
    app_name: Optional[str] = None


class Desktop:
    """Platform services. Blocking methods are called from a worker thread by the async layers."""

    name = "generic"
    own_pid = os.getpid()

    # Displays
    def primary_display(self) -> Rect: raise NotImplementedError

    # Windows
    def live_window(self) -> Optional[WindowInfo]:
        """Strict focus lookup without fallback to a previous window."""
        return None

    def frontmost(self) -> Optional[WindowInfo]: raise NotImplementedError
    def windows(self) -> List[WindowInfo]: return []
    def activate(self, window: WindowInfo) -> bool: return False
    def activate_own(self, title: str) -> bool: return False
    def running_apps(self) -> List[str]: return []

    # Pointer and keyboard
    def pointer(self) -> Tuple[float, float]: return (0.0, 0.0)
    def move(self, x: float, y: float) -> None: raise NotImplementedError
    def button(self, button: str, pressed: bool) -> None: raise NotImplementedError
    def scroll(self, dx: int, dy: int) -> None: raise NotImplementedError
    def key(self, key: str, pressed: bool) -> None: raise NotImplementedError
    def modifier(self, mod: KeyModifier, pressed: bool) -> None: raise NotImplementedError
    def type_char(self, ch: str) -> bool:
        """Types one character; False when the keyboard can't produce it (the caller pastes instead)."""
        raise NotImplementedError

    def press_combo(self, combo: KeyCombo) -> None:
        for _ in range(max(1, combo.repeat)):
            for m in combo.modifiers:
                self.modifier(m, True)
            self.key(combo.key, True)
            self.key(combo.key, False)
            for m in reversed(combo.modifiers):
                self.modifier(m, False)

    # Screen
    def capture_jpeg(self, display: Rect, width: int, height: int, quality: int = 70) -> Optional[bytes]: return None
    def can_capture(self) -> bool: return True

    # Accessibility
    def accessibility_available(self) -> bool: return False
    def snapshot(self, window: Optional[WindowInfo], budget_ms: int) -> AXSnapshot: return AXSnapshot(False)
    def press(self, ref: Any) -> bool: return False
    def focus_element(self, ref: Any) -> bool: return False
    def set_text(self, ref: Any, text: str) -> Optional[str]:
        """Sets an element's text; returns an error, or None on success."""
        return "not supported"
    def read_text(self, ref: Any) -> Optional[str]: return None
    def focused(self, window: Optional[WindowInfo]) -> Optional[FocusInfo]: return None
    def element_state(self, ref: Any) -> Optional[RawElement]: return None
    def ancestors(self, ref: Any) -> Optional[List[Any]]: return None
    def can_type(self, ch: str) -> bool: return True
    def pointer_reliable(self) -> bool:
        """True when pointer() reports where the user's pointer really is (for takeover detection)."""
        return False

    def ui_scale(self) -> float:
        """Screen pixels per Qt logical pixel (Windows display scaling); 1 elsewhere."""
        return 1.0

    # Apps, files, URLs
    def installed_apps(self) -> List[AppEntry]: return []
    def resolve_open(self, target: str) -> Any: raise NotImplementedError  # a core.launch.Resolution
    def open_resolved(self, resolution: Any, target: str) -> OpenResult: raise NotImplementedError
    def open(self, target: str) -> OpenResult: return self.open_resolved(self.resolve_open(target), target)
    def bring_forward(self, pid: Optional[int], app_name: Optional[str]) -> bool: return False

    # Clipboard
    def get_clipboard(self) -> Optional[str]: return None
    def set_clipboard(self, text: str) -> bool: return False

    # The user's own input, for pausing while they take over: seconds since their last input event, or None.
    def user_idle_seconds(self) -> Optional[float]: return None

    def close(self) -> None: pass


class WorkerClient:
    """A JSON-lines request/response child process (used for the accessibility readers), killed and restarted
    when a request times out, so a hung app can't hang Waterfall."""

    def __init__(self, module: str, env: Optional[Dict[str, str]] = None):
        self.module = module
        self.env = env
        self.proc: Optional[subprocess.Popen] = None
        self.lock = threading.Lock()
        self.next_id = 0

    def _start(self) -> None:
        kwargs: Dict[str, Any] = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = 0x08000000
        env = dict(os.environ)
        if self.env:
            env.update(self.env)
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        self.proc = subprocess.Popen([sys.executable, "-m", self.module], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, env=env, cwd=root, bufsize=1, text=True,
                                     encoding="utf-8", **kwargs)

    def request(self, cmd: str, timeout: float = 2.0, **args) -> Any:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            self.next_id += 1
            rid = self.next_id
            msg = json.dumps({"id": rid, "cmd": cmd, **args}) + "\n"
            try:
                self.proc.stdin.write(msg)
                self.proc.stdin.flush()
            except (OSError, ValueError):
                self._kill()
                raise RuntimeError("accessibility worker died")
            result: Dict[str, Any] = {}
            done = threading.Event()

            def read():
                try:
                    while True:
                        line = self.proc.stdout.readline()
                        if not line:
                            break
                        try:
                            obj = json.loads(line)
                        except Exception:  # noqa: BLE001
                            continue
                        if obj.get("id") == rid:
                            result.update(obj)
                            break
                finally:
                    done.set()

            t = threading.Thread(target=read, daemon=True)
            t.start()
            if not done.wait(timeout):
                log.warning("accessibility worker timed out on %s; restarting it", cmd)
                self._kill()
                raise TimeoutError(f"{cmd} timed out")
            if not result:
                self._kill()
                raise RuntimeError("accessibility worker died")
            if not result.get("ok"):
                raise RuntimeError(result.get("error") or "accessibility request failed")
            return result.get("result")

    def _kill(self) -> None:
        if self.proc is not None:
            try:
                self.proc.kill()
            except OSError:
                pass
        self.proc = None

    def close(self) -> None:
        with self.lock:
            self._kill()


async def in_thread(fn, *args):
    return await asyncio.get_running_loop().run_in_executor(None, fn, *args)


def now_ms() -> int:
    return int(time.monotonic() * 1000)
