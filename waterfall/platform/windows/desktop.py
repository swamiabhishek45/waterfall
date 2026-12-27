"""Windows desktop: Win32 for windows and the foreground, SendInput for the mouse and keyboard, mss for
screenshots, UI Automation (in a worker process) for the element tree. All coordinates are physical screen
pixels (the process is per-monitor DPI aware)."""
from __future__ import annotations

import ctypes
import glob
import io
import json
import logging
import os
import subprocess
import threading
import time
from ctypes import wintypes
from typing import Any, List, Optional, Tuple

from ...core.actions import KeyModifier, Rect
from ...core.launch import AppEntry, normalize, not_found_message, resolve
from ..base import AXSnapshot, Desktop, FocusInfo, OpenResult, RawElement, WindowInfo, WorkerClient

log = logging.getLogger("waterfall.windows")

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
dwmapi = ctypes.WinDLL("dwmapi")
try:
    user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except Exception:  # noqa: BLE001
    pass

# MARK: SendInput structures

INPUT_MOUSE, INPUT_KEYBOARD = 0, 1
MOUSEEVENTF_MOVE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP = 0x0001, 0x0002, 0x0004
MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP = 0x0008, 0x0010, 0x0020, 0x0040
MOUSEEVENTF_WHEEL, MOUSEEVENTF_HWHEEL = 0x0800, 0x1000
MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_VIRTUALDESK = 0x8000, 0x4000
KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE = 0x0001, 0x0002, 0x0004
WHEEL_DELTA = 120
ULONG_PTR = ctypes.c_size_t


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


class LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]


# Marks Waterfall's own events (also lets a low-level hook tell them apart).
EXTRA_INFO = 0x57465446  # "WFTF"

VK = {
    "return": 0x0D, "tab": 0x09, "space": 0x20, "delete": 0x08, "forwarddelete": 0x2E, "escape": 0x1B,
    "capslock": 0x14, "keypadenter": 0x0D, "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28, "insert": 0x2D, "printscreen": 0x2C, "menu": 0x5D,
    "help": 0x2F, "pause": 0x13, "scrolllock": 0x91, "numlock": 0x90, "volumeup": 0xAF, "volumedown": 0xAE,
    "mute": 0xAD,
}
for _n in range(1, 25):
    VK[f"f{_n}"] = 0x70 + _n - 1
EXTENDED = {"forwarddelete", "home", "end", "pageup", "pagedown", "left", "up", "right", "down", "insert",
            "keypadenter", "menu", "printscreen"}
MOD_VK = {KeyModifier.CTRL: 0xA2, KeyModifier.SHIFT: 0xA0, KeyModifier.ALT: 0xA4, KeyModifier.SUPER: 0x5B}

KNOWN_APP_NAMES = {
    "chrome": "Google Chrome", "msedge": "Microsoft Edge", "firefox": "Firefox", "explorer": "File Explorer",
    "code": "Visual Studio Code", "notepad": "Notepad", "winword": "Word", "excel": "Excel",
    "powerpnt": "PowerPoint", "outlook": "Outlook", "olk": "Outlook", "teams": "Microsoft Teams", "ms-teams": "Microsoft Teams",
    "windowsterminal": "Terminal", "cmd": "Command Prompt", "powershell": "Windows PowerShell", "pwsh": "PowerShell",
    "calc": "Calculator", "calculatorapp": "Calculator", "mspaint": "Paint", "spotify": "Spotify", "slack": "Slack",
    "discord": "Discord", "brave": "Brave", "opera": "Opera", "vivaldi": "Vivaldi", "applicationframehost": "",
    "systemsettings": "Settings", "obsidian": "Obsidian", "notion": "Notion", "whatsapp": "WhatsApp",
}


def _send(inputs: List[INPUT]) -> None:
    arr = (INPUT * len(inputs))(*inputs)
    n = user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))
    if n != len(inputs):
        raise RuntimeError(f"SendInput was blocked (error {ctypes.get_last_error()}); a higher-privilege window "
                           "may be in front")


def _key_input(vk: int = 0, scan: int = 0, flags: int = 0) -> INPUT:
    i = INPUT()
    i.type = INPUT_KEYBOARD
    i.u.ki = KEYBDINPUT(vk, scan, flags, 0, EXTRA_INFO)
    return i


def _mouse_input(dx: int = 0, dy: int = 0, data: int = 0, flags: int = 0) -> INPUT:
    i = INPUT()
    i.type = INPUT_MOUSE
    i.u.mi = MOUSEINPUT(dx, dy, ctypes.c_ulong(data & 0xFFFFFFFF).value, flags, 0, EXTRA_INFO)
    return i


# MARK: Windows

WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
GWL_EXSTYLE, GWL_STYLE = -20, -16
WS_EX_TOOLWINDOW, WS_EX_NOACTIVATE, WS_EX_APPWINDOW = 0x80, 0x08000000, 0x40000
WS_MAXIMIZE = 0x01000000
DWMWA_EXTENDED_FRAME_BOUNDS, DWMWA_CLOAKED = 9, 14
GW_OWNER = 4
SW_RESTORE = 9
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def _window_text(hwnd) -> str:
    n = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def _class_name(hwnd) -> str:
    buf = ctypes.create_unicode_buffer(256)
    user32.GetClassNameW(hwnd, buf, 256)
    return buf.value


def _pid(hwnd) -> int:
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return pid.value


def _exe_path(pid: int) -> str:
    h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return ""
    try:
        size = wintypes.DWORD(1024)
        buf = ctypes.create_unicode_buffer(1024)
        if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            return buf.value
        return ""
    finally:
        kernel32.CloseHandle(h)


def _frame(hwnd) -> Optional[Rect]:
    r = wintypes.RECT()
    if dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(r), ctypes.sizeof(r)) != 0:
        if not user32.GetWindowRect(hwnd, ctypes.byref(r)):
            return None
    return Rect(float(r.left), float(r.top), float(r.right - r.left), float(r.bottom - r.top))


def _cloaked(hwnd) -> bool:
    v = wintypes.DWORD()
    if dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, ctypes.byref(v), ctypes.sizeof(v)) == 0:
        return v.value != 0
    return False


def _is_app_window(hwnd) -> bool:
    if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd) or _cloaked(hwnd):
        return False
    ex = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
    if ex & WS_EX_TOOLWINDOW and not ex & WS_EX_APPWINDOW:
        return False
    if user32.GetWindow(hwnd, GW_OWNER) and not ex & WS_EX_APPWINDOW:
        return False
    if not _window_text(hwnd):
        return False
    return _class_name(hwnd) not in ("Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd")


class WindowsDesktop(Desktop):
    name = "windows"

    def __init__(self):
        self.own_pid = os.getpid()
        self.ax = WorkerClient("waterfall.platform.windows.uia_worker")
        self._apps_cache: Tuple[float, List[AppEntry]] = (0.0, [])
        self._last_front: Optional[WindowInfo] = None
        self._lock = threading.RLock()
        self._last_pointer = (0.0, 0.0)

    # MARK: Displays

    def primary_display(self) -> Rect:
        return Rect(0.0, 0.0, float(user32.GetSystemMetrics(0)), float(user32.GetSystemMetrics(1)))

    def ui_scale(self) -> float:
        try:
            return user32.GetDpiForSystem() / 96.0
        except Exception:  # noqa: BLE001
            return 1.0

    # MARK: Windows

    def _info(self, hwnd) -> Optional[WindowInfo]:
        if not hwnd:
            return None
        pid = _pid(hwnd)
        exe = _exe_path(pid)
        stem = os.path.splitext(os.path.basename(exe))[0].lower() if exe else ""
        title = _window_text(hwnd)
        name = KNOWN_APP_NAMES.get(stem)
        if name == "":  # UWP host: the title names the app
            name = title.split(" - ")[-1] if title else "App"
        if not name:
            name = stem.capitalize() if stem else title
        style = user32.GetWindowLongW(hwnd, GWL_STYLE)
        frame = _frame(hwnd)
        d = self.primary_display()
        full = frame is not None and frame.x <= d.x and frame.y <= d.y and frame.w >= d.w and frame.h >= d.h
        return WindowInfo(id=int(hwnd), pid=pid, app_name=name, app_id=stem or None, title=title, frame=frame,
                          content_origin=(frame.x, frame.y) if frame else None, is_self=pid == self.own_pid,
                          maximized=bool(style & WS_MAXIMIZE), fullscreen=full, toolkit_screen_coords=True)

    def windows(self) -> List[WindowInfo]:
        """Top-level app windows, front to back."""
        out: List[int] = []

        def cb(hwnd, _):
            if _is_app_window(hwnd):
                out.append(hwnd)
            return True

        user32.EnumWindows(WNDENUMPROC(cb), 0)
        return [w for w in (self._info(h) for h in out) if w is not None]

    def live_window(self) -> Optional[WindowInfo]:
        hwnd = user32.GetForegroundWindow()
        return self._info(hwnd) if hwnd else None

    def frontmost(self) -> Optional[WindowInfo]:
        hwnd = user32.GetForegroundWindow()
        if hwnd:
            root = user32.GetAncestor(hwnd, 3) or hwnd  # GA_ROOTOWNER
            win = self._info(root)
            if win is not None and not win.is_self and _class_name(root) not in ("Shell_TrayWnd", "Progman", "WorkerW"):
                self._last_front = win
                return win
        for w in self.windows():
            if not w.is_self:
                return w
        return self._last_front

    def activate(self, window: WindowInfo) -> bool:
        hwnd = window.id
        if not hwnd:
            return False
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, SW_RESTORE)
        # Windows lets a process take the foreground only right after input: tap Alt first.
        _send([_key_input(0x12), _key_input(0x12, 0, KEYEVENTF_KEYUP)])
        ok = bool(user32.SetForegroundWindow(hwnd))
        user32.BringWindowToTop(hwnd)
        return ok or user32.GetForegroundWindow() == hwnd

    def activate_own(self, title: str) -> bool:
        for w in self._all_own():
            if _window_text(w) == title:
                return self.activate(WindowInfo(id=w, pid=self.own_pid, app_name="", app_id=None, title=title,
                                                frame=None))
        return False

    def _all_own(self) -> List[int]:
        out: List[int] = []

        def cb(hwnd, _):
            if user32.IsWindowVisible(hwnd) and _pid(hwnd) == self.own_pid:
                out.append(hwnd)
            return True

        user32.EnumWindows(WNDENUMPROC(cb), 0)
        return out

    def running_apps(self) -> List[str]:
        names: List[str] = []
        for w in self.windows():
            if not w.is_self and w.app_name and w.app_name not in names:
                names.append(w.app_name)
        return names

    # MARK: Input

    def pointer_reliable(self) -> bool:
        return True

    def pointer(self) -> Tuple[float, float]:
        p = wintypes.POINT()
        if user32.GetCursorPos(ctypes.byref(p)):
            return float(p.x), float(p.y)
        return self._last_pointer

    def _absolute(self, x: float, y: float) -> Tuple[int, int]:
        vx, vy = user32.GetSystemMetrics(76), user32.GetSystemMetrics(77)
        vw, vh = user32.GetSystemMetrics(78), user32.GetSystemMetrics(79)
        ax = int(round((x - vx) * 65535 / max(1, vw - 1)))
        ay = int(round((y - vy) * 65535 / max(1, vh - 1)))
        return ax, ay

    def move(self, x: float, y: float) -> None:
        self._last_pointer = (x, y)
        ax, ay = self._absolute(x, y)
        _send([_mouse_input(ax, ay, 0, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK)])

    def button(self, button: str, pressed: bool) -> None:
        flags = {("left", True): MOUSEEVENTF_LEFTDOWN, ("left", False): MOUSEEVENTF_LEFTUP,
                 ("right", True): MOUSEEVENTF_RIGHTDOWN, ("right", False): MOUSEEVENTF_RIGHTUP,
                 ("middle", True): MOUSEEVENTF_MIDDLEDOWN, ("middle", False): MOUSEEVENTF_MIDDLEUP}[(button, pressed)]
        _send([_mouse_input(0, 0, 0, flags)])

    def scroll(self, dx: int, dy: int) -> None:
        inputs = []
        if dy:
            inputs.append(_mouse_input(0, 0, -dy * WHEEL_DELTA, MOUSEEVENTF_WHEEL))
        if dx:
            inputs.append(_mouse_input(0, 0, dx * WHEEL_DELTA, MOUSEEVENTF_HWHEEL))
        if inputs:
            _send(inputs)

    def _vk_for(self, key: str) -> Tuple[Optional[int], bool]:
        if key in VK:
            return VK[key], key in EXTENDED
        if len(key) == 1:
            r = user32.VkKeyScanW(ord(key))
            if r == -1 or r == 0xFFFF:
                return None, False
            return r & 0xFF, False
        return None, False

    def key(self, key: str, pressed: bool) -> None:
        vk, ext = self._vk_for(key)
        if vk is None:
            raise RuntimeError(f"no key on this keyboard for {key}")
        flags = (KEYEVENTF_EXTENDEDKEY if ext else 0) | (0 if pressed else KEYEVENTF_KEYUP)
        scan = user32.MapVirtualKeyW(vk, 0)
        _send([_key_input(vk, scan, flags)])

    def modifier(self, mod: KeyModifier, pressed: bool) -> None:
        vk = MOD_VK[mod]
        flags = (KEYEVENTF_EXTENDEDKEY if mod == KeyModifier.SUPER else 0) | (0 if pressed else KEYEVENTF_KEYUP)
        _send([_key_input(vk, user32.MapVirtualKeyW(vk, 0), flags)])

    def can_type(self, ch: str) -> bool:
        return True

    def type_char(self, ch: str) -> bool:
        if ch == "\n":
            self.key("return", True)
            self.key("return", False)
            return True
        if ch == "\t":
            self.key("tab", True)
            self.key("tab", False)
            return True
        units = ch.encode("utf-16-le")
        inputs = []
        for i in range(0, len(units), 2):
            code = units[i] | (units[i + 1] << 8)
            inputs.append(_key_input(0, code, KEYEVENTF_UNICODE))
            inputs.append(_key_input(0, code, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP))
        _send(inputs)
        return True

    # MARK: Screen

    def capture_jpeg(self, display: Rect, width: int, height: int, quality: int = 70) -> Optional[bytes]:
        try:
            import mss
            from PIL import Image
            with mss.mss() as sct:
                shot = sct.grab({"left": int(display.x), "top": int(display.y), "width": int(display.w),
                                 "height": int(display.h)})
                img = Image.frombytes("RGB", shot.size, shot.rgb).resize((width, height), Image.BILINEAR)
                out = io.BytesIO()
                img.save(out, "JPEG", quality=quality)
                return out.getvalue()
        except Exception as e:  # noqa: BLE001
            log.warning("capture failed: %s", e)
            return None

    # MARK: Accessibility

    def accessibility_available(self) -> bool:
        try:
            self.ax.request("ping", timeout=8.0)
            return True
        except Exception:  # noqa: BLE001
            return False

    def _aux_windows(self, window: WindowInfo) -> List[int]:
        """Open menus and dialogs of the same process (separate top-level windows on Windows)."""
        out: List[int] = []

        def cb(hwnd, _):
            if hwnd != window.id and user32.IsWindowVisible(hwnd) and _pid(hwnd) == window.pid:
                cls = _class_name(hwnd)
                if cls in ("#32768", "#32770") or user32.GetWindow(hwnd, GW_OWNER) == window.id:
                    out.append(int(hwnd))
            return True

        user32.EnumWindows(WNDENUMPROC(cb), 0)
        return out[:6]

    def snapshot(self, window: Optional[WindowInfo], budget_ms: int) -> AXSnapshot:
        if window is None or not window.id:
            return AXSnapshot(False, running_apps=self.running_apps())
        try:
            r = self.ax.request("snapshot", timeout=budget_ms / 1000 + 4.0, hwnd=int(window.id),
                                aux_hwnds=self._aux_windows(window), budget_ms=budget_ms)
        except Exception as e:  # noqa: BLE001
            log.info("snapshot failed: %s", e)
            return AXSnapshot(False, app_name=window.app_name, pid=window.pid, window_title=window.title,
                              window_frame=window.frame, notes=["UI Automation didn't answer in time"])
        elements = []
        for e in r.get("elements", []):
            x, y, w, h = e["extents"]
            if w <= 0 or h <= 0:
                continue
            st = e.get("state") or [0, 0]
            elements.append(RawElement(
                ref=e["ref"], role=e["ax"], name=e.get("name") or "", description=e.get("desc") or "",
                frame=Rect(float(x), float(y), float(w), float(h)), value=e.get("value"),
                value_length=e.get("value_length"), enabled=_has(st, 8), focused=_has(st, 12),
                selected=_has(st, 23), checked=_has(st, 4) if _has(st, 41) else None,
                expanded=_has(st, 10) if _has(st, 9) else None, editable=_has(st, 7), focusable=_has(st, 11),
                multiline=_has(st, 17), parent=e.get("parent"), depth=e.get("depth", 0), aux=bool(e.get("aux")),
                tier=int(e.get("tier") or 0), layer=e.get("layer"), dialog=e.get("dialog"),
                menubar_item=bool(e.get("menubar_item")), in_menu=bool(e.get("in_menu")), is_default=_has(st, 39)))
        return AXSnapshot(True, app_name=window.app_name, pid=window.pid, window_title=r.get("title") or window.title,
                          window_frame=window.frame, elements=elements, truncated=bool(r.get("truncated")),
                          running_apps=self.running_apps(), ms=int(r.get("ms") or 0))

    def press(self, ref: Any) -> bool:
        try:
            return bool((self.ax.request("press", timeout=2.5, ref=ref) or {}).get("done"))
        except Exception:  # noqa: BLE001
            return False

    def focus_element(self, ref: Any) -> bool:
        try:
            return bool(self.ax.request("grab_focus", timeout=1.5, ref=ref))
        except Exception:  # noqa: BLE001
            return False

    def set_text(self, ref: Any, text: str) -> Optional[str]:
        try:
            r = self.ax.request("set_text", timeout=2.5, ref=ref, text=text)
        except Exception as e:  # noqa: BLE001
            return str(e)
        return None if r and r.get("done") else ((r or {}).get("error") or "the field didn't accept the text")

    def read_text(self, ref: Any) -> Optional[str]:
        try:
            return (self.ax.request("get_text", timeout=1.5, ref=ref) or {}).get("text")
        except Exception:  # noqa: BLE001
            return None

    def focused(self, window: Optional[WindowInfo]) -> Optional[FocusInfo]:
        try:
            r = self.ax.request("focused", timeout=1.5)
        except Exception:  # noqa: BLE001
            return None
        f = (r or {}).get("focused")
        if not f:
            return None
        st = f.get("state") or [0, 0]
        return FocusInfo(role=f.get("ax"), ref=f["ref"], ancestors=list(f.get("ancestors") or []),
                         name=f.get("name") or "", editable=_has(st, 7),
                         ancestor_roles=list(f.get("ancestor_roles") or []), pid=int(r.get("pid") or 0))

    def element_state(self, ref: Any) -> Optional[RawElement]:
        r = self.ax.request("node", timeout=1.0, ref=ref)
        if not r:
            return None
        st = r.get("state") or [0, 0]
        e = r.get("extents") or [0, 0, 0, 0]
        return RawElement(ref=ref, role=r.get("ax") or "AXGroup", name=r.get("name") or "",
                          frame=Rect(float(e[0]), float(e[1]), float(e[2]), float(e[3])), enabled=_has(st, 8),
                          focused=_has(st, 12), selected=_has(st, 23), editable=_has(st, 7), is_default=_has(st, 39))

    def ancestors(self, ref: Any) -> Optional[List[Any]]:
        try:
            return [a[0] for a in self.ax.request("ancestors", timeout=1.0, ref=ref) or []]
        except Exception:  # noqa: BLE001
            return None

    # MARK: Apps

    def installed_apps(self) -> List[AppEntry]:
        t, apps = self._apps_cache
        if time.monotonic() - t < 120 and apps:
            return apps
        out: List[AppEntry] = []
        seen = set()
        roots = [os.path.join(os.environ.get("ProgramData", r"C:\ProgramData"), r"Microsoft\Windows\Start Menu\Programs"),
                 os.path.join(os.environ.get("APPDATA", ""), r"Microsoft\Windows\Start Menu\Programs")]
        for root in roots:
            for path in glob.glob(os.path.join(root, "**", "*.lnk"), recursive=True):
                name = os.path.splitext(os.path.basename(path))[0]
                low = name.lower()
                if any(w in low for w in ("uninstall", "readme", "help", "documentation", "release notes")):
                    continue
                if low in seen:
                    continue
                seen.add(low)
                out.append(AppEntry(name=name, keys=[normalize(name)], handle=("lnk", path)))
        try:
            r = subprocess.run(["powershell", "-NoProfile", "-Command",
                                "Get-StartApps | Select-Object Name, AppID | ConvertTo-Json -Compress"],
                               capture_output=True, text=True, timeout=8, creationflags=0x08000000)
            items = json.loads(r.stdout or "[]")
            if isinstance(items, dict):
                items = [items]
            for it in items:
                name, appid = it.get("Name"), it.get("AppID")
                if not name or not appid or name.lower() in seen:
                    continue
                seen.add(name.lower())
                out.append(AppEntry(name=name, keys=[normalize(name)], handle=("appid", appid)))
        except Exception as e:  # noqa: BLE001
            log.info("Get-StartApps failed: %s", e)
        self._apps_cache = (time.monotonic(), out)
        return out

    def _app_entries(self) -> List[AppEntry]:
        installed = self.installed_apps()
        running: List[AppEntry] = []
        by_key = {k: a for a in installed for k in a.keys}
        for w in self.windows():
            if w.is_self or any(r.name == w.app_name for r in running):
                continue
            base = by_key.get(normalize(w.app_name)) or by_key.get(normalize(w.app_id or ""))
            keys = {normalize(w.app_name), normalize(w.app_id or "")} | set(base.keys if base else [])
            running.append(AppEntry(name=base.name if base else w.app_name, keys=[k for k in keys if k],
                                    handle=base.handle if base else None, running=True, window=w))
        return running + installed

    def resolve_open(self, target: str):
        return resolve(target, self._app_entries())

    def open_resolved(self, res, target: str) -> OpenResult:
        if res.kind == "empty":
            return OpenResult(False, "nothing to open")
        if res.kind in ("url", "file"):
            shown = res.path or res.url
            try:
                os.startfile(res.path if res.kind == "file" else res.url)  # type: ignore[attr-defined]
            except Exception as e:  # noqa: BLE001
                return OpenResult(False, f"couldn't open {shown}: {e}")
            return OpenResult(True, f"opened {shown}")
        if res.kind == "notfound":
            return OpenResult(False, not_found_message(target.strip(), res.suggestions))
        app = res.app
        if app.running and app.window is not None and self.activate(app.window):
            return OpenResult(True, f"switched to {app.name}", pid=app.window.pid, app_name=app.name)
        if app.handle is None:
            return OpenResult(False, f"couldn't open {app.name}")
        kind, value = app.handle
        try:
            if kind == "lnk":
                os.startfile(value)  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["explorer.exe", f"shell:AppsFolder\\{value}"], creationflags=0x08000000)
        except Exception as e:  # noqa: BLE001
            return OpenResult(False, f"couldn't open {app.name}: {e}")
        return OpenResult(True, f"{'switched to' if app.running else 'opened'} {app.name}", app_name=app.name)

    def bring_forward(self, pid: Optional[int], app_name: Optional[str]) -> bool:
        want = normalize(app_name or "")
        for w in self.windows():
            if w.is_self:
                continue
            if (pid and w.pid == pid) or (want and want in (normalize(w.app_name), normalize(w.app_id or ""))):
                return self.activate(w)
        return False

    # MARK: Clipboard

    def get_clipboard(self) -> Optional[str]:
        CF_UNICODETEXT = 13
        with self._lock:
            for _ in range(5):
                if user32.OpenClipboard(None):
                    break
                time.sleep(0.02)
            else:
                return None
            try:
                user32.GetClipboardData.restype = wintypes.HANDLE
                h = user32.GetClipboardData(CF_UNICODETEXT)
                if not h:
                    return None
                kernel32.GlobalLock.restype = ctypes.c_void_p
                p = kernel32.GlobalLock(h)
                try:
                    return ctypes.wstring_at(p)
                finally:
                    kernel32.GlobalUnlock(h)
            finally:
                user32.CloseClipboard()

    def set_clipboard(self, text: str) -> bool:
        CF_UNICODETEXT, GMEM_MOVEABLE = 13, 0x0002
        data = text.encode("utf-16-le") + b"\x00\x00"
        with self._lock:
            for _ in range(5):
                if user32.OpenClipboard(None):
                    break
                time.sleep(0.02)
            else:
                return False
            try:
                user32.EmptyClipboard()
                kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
                h = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
                kernel32.GlobalLock.restype = ctypes.c_void_p
                p = kernel32.GlobalLock(h)
                ctypes.memmove(p, data, len(data))
                kernel32.GlobalUnlock(h)
                user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
                return bool(user32.SetClipboardData(CF_UNICODETEXT, h))
            finally:
                user32.CloseClipboard()

    # MARK: Idle

    def user_idle_seconds(self) -> Optional[float]:
        info = LASTINPUTINFO()
        info.cbSize = ctypes.sizeof(info)
        if not user32.GetLastInputInfo(ctypes.byref(info)):
            return None
        return max(0.0, (kernel32.GetTickCount() - info.dwTime) / 1000.0)

    def close(self) -> None:
        self.ax.close()


def _has(state, bit) -> bool:
    if not state:
        return False
    word = state[0] if bit < 32 else (state[1] if len(state) > 1 else 0)
    return bool(word & (1 << (bit % 32)))



