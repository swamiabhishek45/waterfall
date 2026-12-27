"""Linux desktop: GNOME (Wayland or X11) through Mutter's remote-desktop D-Bus API and the Waterfall Helper
shell extension, other X11 desktops through XTest, and AT-SPI for the element tree everywhere."""
from __future__ import annotations

import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from ...core.actions import KeyModifier, Rect
from ...core.launch import AppEntry, normalize, not_found_message, resolve
from ..base import AXSnapshot, Desktop, FocusInfo, OpenResult, RawElement, WindowInfo, WorkerClient

log = logging.getLogger("waterfall.linux")

S_ACTIVE, S_CHECKED, S_EDITABLE, S_ENABLED, S_EXPANDED = 1, 4, 7, 8, 10
S_FOCUSABLE, S_FOCUSED, S_MULTI_LINE, S_PRESSED, S_SELECTED = 11, 12, 17, 20, 23
S_SENSITIVE, S_SHOWING, S_CHECKABLE, S_EXPANDABLE, S_INDETERMINATE = 24, 25, 41, 9, 32
S_IS_DEFAULT = 39


def _has(state, bit) -> bool:
    if not state:
        return False
    word = state[0] if bit < 32 else (state[1] if len(state) > 1 else 0)
    return bool(word & (1 << (bit % 32)))


SESSION_TYPE = os.environ.get("XDG_SESSION_TYPE", "").lower() or ("wayland" if os.environ.get("WAYLAND_DISPLAY") else "x11")
CURRENT_DESKTOP = os.environ.get("XDG_CURRENT_DESKTOP", "").lower()
HELPER_NAME = "org.waterfall.Helper"
HELPER_PATH = "/org/waterfall/Helper"


class GnomeHelper:
    """Client for the Waterfall Helper GNOME Shell extension."""

    def __init__(self):
        from gi.repository import Gio
        self.Gio = Gio
        self.bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        self._ok_at = 0.0
        self._ok = False

    def _call(self, method, args=None, timeout=500):
        return self.bus.call_sync(HELPER_NAME, HELPER_PATH, HELPER_NAME, method, args, None, 0, timeout, None).unpack()

    @property
    def available(self) -> bool:
        now = time.monotonic()
        if now - self._ok_at < 5:
            return self._ok
        self._ok_at = now
        try:
            self._call("Version", timeout=300)
            self._ok = True
        except Exception:  # noqa: BLE001
            self._ok = False
        return self._ok

    def focused(self) -> Optional[dict]:
        return json.loads(self._call("GetFocusedWindow")[0])

    def windows(self) -> List[dict]:
        return json.loads(self._call("ListWindows")[0]) or []

    def activate(self, wid: int) -> bool:
        from gi.repository import GLib
        return bool(self._call("ActivateWindow", GLib.Variant("(t)", (int(wid),)))[0])

    def pointer(self) -> Tuple[int, int]:
        return tuple(self._call("GetPointer"))

    def workarea(self) -> Optional[dict]:
        return json.loads(self._call("GetWorkArea")[0])


class X11:
    """python-xlib helpers: EWMH window info, XTest input and idle time on an X server (also XWayland)."""

    def __init__(self, display: Optional[str] = None):
        from Xlib import X, XK, display as xdisplay
        self.X, self.XK = X, XK
        self.d = xdisplay.Display(display)
        self.root = self.d.screen().root
        self.lock = threading.RLock()
        self.atom = lambda n: self.d.intern_atom(n)

    def _prop(self, win, name):
        try:
            p = win.get_full_property(self.atom(name), self.X.AnyPropertyType)
            return p.value if p else None
        except Exception:  # noqa: BLE001
            return None

    def workarea(self) -> Optional[Rect]:
        with self.lock:
            v = self._prop(self.root, "_NET_WORKAREA")
        if v is not None and len(v) >= 4:
            return Rect(float(v[0]), float(v[1]), float(v[2]), float(v[3]))
        return None

    def window_info(self, wid) -> Optional[dict]:
        with self.lock:
            try:
                w = self.d.create_resource_object("window", wid)
                title = self._prop(w, "_NET_WM_NAME")
                title = title.decode("utf-8", "replace") if isinstance(title, bytes) else (title or "")
                pid = self._prop(w, "_NET_WM_PID")
                pid = int(pid[0]) if pid is not None and len(pid) else 0
                cls = w.get_wm_class() or ("", "")
                g = w.get_geometry()
                t = w.translate_coords(self.root, 0, 0)
                x, y = -t.x, -t.y
                state = self._prop(w, "_NET_WM_STATE") or []
                maxed = self.atom("_NET_WM_STATE_MAXIMIZED_VERT") in state
                full = self.atom("_NET_WM_STATE_FULLSCREEN") in state
                return {"id": wid, "pid": pid, "title": title, "wm_class": cls[1] if len(cls) > 1 else cls[0],
                        "wm_instance": cls[0], "frame": Rect(float(x), float(y), float(g.width), float(g.height)),
                        "maximized": maxed, "fullscreen": full}
            except Exception:  # noqa: BLE001
                return None

    def active(self) -> Optional[dict]:
        with self.lock:
            v = self._prop(self.root, "_NET_ACTIVE_WINDOW")
        if v is None or not len(v) or not v[0]:
            return None
        return self.window_info(int(v[0]))

    def client_list(self) -> List[dict]:
        with self.lock:
            v = self._prop(self.root, "_NET_CLIENT_LIST_STACKING") or self._prop(self.root, "_NET_CLIENT_LIST") or []
        out = []
        for wid in reversed(list(v)):
            info = self.window_info(int(wid))
            if info:
                out.append(info)
        return out

    def activate(self, wid) -> bool:
        from Xlib import protocol
        with self.lock:
            try:
                w = self.d.create_resource_object("window", wid)
                ev = protocol.event.ClientMessage(window=w, client_type=self.atom("_NET_ACTIVE_WINDOW"),
                                                  data=(32, [2, self.X.CurrentTime, 0, 0, 0]))
                self.root.send_event(ev, event_mask=self.X.SubstructureRedirectMask | self.X.SubstructureNotifyMask)
                self.d.flush()
                return True
            except Exception:  # noqa: BLE001
                return False

    def pids_with_windows(self) -> set:
        return {w["pid"] for w in self.client_list() if w.get("pid")}

    # XTest input
    def move(self, x, y):
        from Xlib.ext import xtest
        with self.lock:
            xtest.fake_input(self.d, self.X.MotionNotify, x=int(round(x)), y=int(round(y)))
            self.d.sync()

    def button(self, name, pressed):
        from Xlib.ext import xtest
        b = {"left": 1, "middle": 2, "right": 3}[name]
        with self.lock:
            xtest.fake_input(self.d, self.X.ButtonPress if pressed else self.X.ButtonRelease, b)
            self.d.sync()

    def scroll(self, dx, dy):
        from Xlib.ext import xtest
        with self.lock:
            for _ in range(abs(int(dy))):
                b = 5 if dy > 0 else 4
                xtest.fake_input(self.d, self.X.ButtonPress, b)
                xtest.fake_input(self.d, self.X.ButtonRelease, b)
            for _ in range(abs(int(dx))):
                b = 7 if dx > 0 else 6
                xtest.fake_input(self.d, self.X.ButtonPress, b)
                xtest.fake_input(self.d, self.X.ButtonRelease, b)
            self.d.sync()

    def keysym_code(self, sym) -> Tuple[Optional[int], int]:
        """(keycode, shift level index) for a keysym, or (None, 0)."""
        with self.lock:
            codes = list(self.d.keysym_to_keycodes(sym))
        if not codes:
            return None, 0
        code, index = codes[0]
        return code, index

    def keycode(self, code, pressed):
        from Xlib.ext import xtest
        with self.lock:
            xtest.fake_input(self.d, self.X.KeyPress if pressed else self.X.KeyRelease, code)
            self.d.sync()

    def idle_ms(self) -> Optional[int]:
        with self.lock:
            try:
                from Xlib.ext import screensaver
                return int(screensaver.query_info(self.d, self.root).idle)
            except Exception:  # noqa: BLE001
                return None


# Keysyms for the key names (X11 / Mutter).
KEYSYMS = {
    "return": 0xff0d, "tab": 0xff09, "space": 0x20, "delete": 0xff08, "forwarddelete": 0xffff, "escape": 0xff1b,
    "capslock": 0xffe5, "keypadenter": 0xff8d, "home": 0xff50, "end": 0xff57, "pageup": 0xff55, "pagedown": 0xff56,
    "left": 0xff51, "up": 0xff52, "right": 0xff53, "down": 0xff54, "insert": 0xff63, "printscreen": 0xff61,
    "menu": 0xff67, "help": 0xff6a, "pause": 0xff13, "scrolllock": 0xff14, "numlock": 0xff7f,
    "volumeup": 0x1008ff13, "volumedown": 0x1008ff11, "mute": 0x1008ff12,
}
for _n in range(1, 25):
    KEYSYMS[f"f{_n}"] = 0xffbe + _n - 1
MOD_KEYSYMS = {KeyModifier.CTRL: 0xffe3, KeyModifier.SHIFT: 0xffe1, KeyModifier.ALT: 0xffe9, KeyModifier.SUPER: 0xffeb}
MOD_EVDEV = {KeyModifier.CTRL: 29, KeyModifier.SHIFT: 42, KeyModifier.ALT: 56, KeyModifier.SUPER: 125}


def char_keysym(ch: str) -> int:
    cp = ord(ch)
    if 0x20 <= cp <= 0x7e or 0xa0 <= cp <= 0xff:
        return cp
    return 0x01000000 + cp


CHROMIUM_IDS = re.compile(r"(chrome|chromium|brave|edge|vivaldi|opera|code|codium|cursor|windsurf|discord|slack|spotify|"
                          r"obsidian|signal|teams|claude|notion|figma|1password|element|whatsapp|electron|postman|"
                          r"zoom|bitwarden|logseq|joplin|mattermost|skype|github-desktop|typora|beekeeper|insomnia)", re.I)


def is_chromium_family(binary: Optional[str], app_id: str = "") -> bool:
    if binary:
        real = os.path.realpath(binary)
        d = os.path.dirname(real)
        if any(os.path.exists(os.path.join(d, f)) for f in ("chrome-sandbox", "chrome_crashpad_handler", "chrome_100_percent.pak", "resources.pak")):
            return True
    return bool(CHROMIUM_IDS.search(app_id or "")) or bool(CHROMIUM_IDS.search(os.path.basename(binary or "")))


def _strip_field_codes(cmd: str) -> str:
    return re.sub(r"\s%[fFuUdDnNickvm]", "", cmd).strip()


def _open_uri_quietly(uri: str) -> None:
    """Opens a URL or file in its default app, with that app's output discarded (browsers print a lot)."""
    for cmd in (["gio", "open", uri], ["xdg-open", uri]):
        if shutil.which(cmd[0]):
            p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                 start_new_session=True)
            try:
                _, err = p.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                return  # still handing over: the app is starting
            if p.returncode == 0:
                return
            raise RuntimeError((err or b"").decode("utf-8", "replace").strip()[:200] or f"{cmd[0]} failed")
    from gi.repository import Gio
    Gio.AppInfo.launch_default_for_uri(uri, None)


# Accessibility apps that are parts of the desktop, not apps the user works in.
BACKGROUND_PROCESSES = {"gjs", "gnome-shell", "mutter-x11-frames", "xdg-desktop-portal-gnome", "evolution-alarm-notify",
                        "ibus-extension-gtk3", "ibus-x11", "gsd-media-keys", "at-spi2-registryd",
                        "xdg-desktop-portal-gtk", "tracker-miner-fs-3"}


class LinuxDesktop(Desktop):
    name = "linux"

    def __init__(self):
        self.own_pid = os.getpid()
        self.wayland = SESSION_TYPE == "wayland"
        self.gnome = "gnome" in CURRENT_DESKTOP or "unity" in CURRENT_DESKTOP or "ubuntu" in CURRENT_DESKTOP
        self.mutter = None
        self.x11: Optional[X11] = None
        self.helper: Optional[GnomeHelper] = None
        self.ax = WorkerClient("waterfall.platform.linux.atspi_worker")
        self._apps_cache: Tuple[float, List[AppEntry]] = (0.0, [])
        self._last_front: Optional[WindowInfo] = None
        self._overview_raised: Dict[str, float] = {}
        self._input_lock = threading.RLock()
        try:
            from . import mutter as m
            if m.available():
                self.mutter = m.MutterRemote()
        except Exception as e:  # noqa: BLE001
            log.info("Mutter remote desktop unavailable: %s", e)
        if os.environ.get("DISPLAY"):
            try:
                self.x11 = X11()
            except Exception as e:  # noqa: BLE001
                log.info("X11 unavailable: %s", e)
        try:
            self.helper = GnomeHelper()
        except Exception:  # noqa: BLE001
            self.helper = None
        self._display: Optional[Rect] = None

    # MARK: Capabilities

    def input_backend(self) -> str:
        if self.mutter is not None:
            return "mutter"
        if not self.wayland and self.x11 is not None:
            return "xtest"
        return "none"

    def helper_available(self) -> bool:
        return self.helper is not None and self.helper.available

    # MARK: Displays

    def primary_display(self) -> Rect:
        if self._display is not None:
            return self._display
        rect = None
        if self.helper_available():
            try:
                for m in self.helper.workarea()["monitors"]:
                    if m.get("primary"):
                        g = m["geometry"]
                        rect = Rect(g["x"], g["y"], g["width"], g["height"])
            except Exception:  # noqa: BLE001
                rect = None
        if rect is None:
            rect = self._display_from_mutter() or self._display_from_x11() or Rect(0, 0, 1920, 1080)
        self._display = rect
        return rect

    def _display_from_mutter(self) -> Optional[Rect]:
        try:
            from gi.repository import Gio
            bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
            r = bus.call_sync("org.gnome.Mutter.DisplayConfig", "/org/gnome/Mutter/DisplayConfig",
                              "org.gnome.Mutter.DisplayConfig", "GetCurrentState", None, None, 0, 1000, None).unpack()
            for lm in r[2]:
                x, y, scale, primary = lm[0], lm[1], lm[2], lm[4]
                if primary and lm[5]:
                    connector = lm[5][0][0]
                    for mon in r[1]:
                        if mon[0][0] == connector:
                            for mode in mon[1]:
                                if mode[6].get("is-current"):
                                    w, h = mode[1], mode[2]
                                    return Rect(x, y, w / scale, h / scale)
        except Exception:  # noqa: BLE001
            return None
        return None

    def _display_from_x11(self) -> Optional[Rect]:
        if self.x11 is None:
            return None
        try:
            s = self.x11.d.screen()
            return Rect(0, 0, s.width_in_pixels, s.height_in_pixels)
        except Exception:  # noqa: BLE001
            return None

    def workarea(self) -> Rect:
        if self.helper_available():
            try:
                for m in self.helper.workarea()["monitors"]:
                    if m.get("primary"):
                        g = m["workarea"]
                        return Rect(g["x"], g["y"], g["width"], g["height"])
            except Exception:  # noqa: BLE001
                pass
        if self.x11 is not None:
            wa = self.x11.workarea()
            if wa is not None:
                return wa
        return self.primary_display()

    # MARK: Windows

    def _from_helper(self, w: dict) -> WindowInfo:
        app_id = w.get("app_id") or w.get("gtk_app_id") or w.get("sandboxed_app_id") or w.get("wm_class") or ""
        app_id = re.sub(r"\.desktop$", "", app_id)
        fr = w.get("frame") or {}
        buf = w.get("buffer") or fr
        wayland_client = w.get("client_type", 0) == 0
        return WindowInfo(
            id=w.get("id"), pid=int(w.get("pid") or 0), app_name=w.get("app_name") or w.get("wm_class") or "",
            app_id=app_id.lower() or None, title=w.get("title") or "",
            frame=Rect(fr.get("x", 0), fr.get("y", 0), fr.get("width", 0), fr.get("height", 0)),
            content_origin=(buf.get("x", 0), buf.get("y", 0)), is_self=int(w.get("pid") or 0) == self.own_pid,
            maximized=bool(w.get("maximized")), fullscreen=bool(w.get("fullscreen")),
            toolkit_screen_coords=not wayland_client)

    def _from_x11(self, w: dict) -> WindowInfo:
        return WindowInfo(id=w["id"], pid=w["pid"], app_name=w.get("wm_class") or "",
                          app_id=(w.get("wm_class") or "").lower() or None, title=w["title"], frame=w["frame"],
                          content_origin=(w["frame"].x, w["frame"].y), is_self=w["pid"] == self.own_pid,
                          maximized=w["maximized"], fullscreen=w["fullscreen"], toolkit_screen_coords=True)

    def windows(self) -> List[WindowInfo]:
        if self.helper_available():
            try:
                return [self._from_helper(w) for w in self.helper.windows()
                        if w and not w.get("minimized") and not w.get("skip_taskbar") and w.get("window_type") in (0, 3, 4)]
            except Exception:  # noqa: BLE001
                pass
        if not self.wayland and self.x11 is not None:
            return [self._from_x11(w) for w in self.x11.client_list()]
        return []

    def live_window(self) -> Optional[WindowInfo]:
        if self.helper_available():
            focused = self.helper.focused()
            return self._from_helper(focused) if focused else None
        if not self.wayland and self.x11 is not None:
            active = self.x11.active()
            return self._from_x11(active) if active else None
        return None

    def frontmost(self) -> Optional[WindowInfo]:
        """The window the user is working in. Waterfall's own windows are skipped: the most recently used
        other window counts."""
        if self.helper_available():
            try:
                f = self.helper.focused()
                if f and int(f.get("pid") or 0) != self.own_pid and f.get("window_type") in (0, 3, 4, None):
                    win = self._from_helper(f)
                    self._last_front = win
                    return win
                for w in self.windows():
                    if not w.is_self:
                        self._last_front = w
                        return w
            except Exception as e:  # noqa: BLE001
                log.debug("helper failed: %s", e)
        if not self.wayland and self.x11 is not None:
            a = self.x11.active()
            if a and a["pid"] != self.own_pid:
                win = self._from_x11(a)
                self._last_front = win
                return win
            for w in self.x11.client_list():
                if w["pid"] != self.own_pid:
                    return self._from_x11(w)
        # Wayland without the helper: AT-SPI's active window (the worker finds it).
        try:
            r = self.ax.request("find_active", timeout=1.5)
        except Exception:  # noqa: BLE001
            r = None
        if r:
            win = WindowInfo(id=None, pid=int(r.get("pid") or 0), app_name=self._friendly(r.get("app") or ""),
                             app_id=(r.get("app") or "").lower(), title=r.get("title") or "", frame=None,
                             is_self=int(r.get("pid") or 0) == self.own_pid, toolkit_screen_coords=False)
            if win.is_self and self._last_front is not None:
                return self._last_front
            self._last_front = win
            return win
        return self._last_front

    def activate(self, window: WindowInfo) -> bool:
        if window.id is None:
            return False
        if self.helper_available():
            try:
                return self.helper.activate(int(window.id))
            except Exception:  # noqa: BLE001
                return False
        if self.x11 is not None and not self.wayland:
            return self.x11.activate(window.id)
        return False

    def activate_own(self, title: str) -> bool:
        """Brings one of Waterfall's own windows to the front (GNOME may refuse a background app's own request)."""
        if not self.helper_available():
            return False
        try:
            for w in self.helper.windows():
                if w and int(w.get("pid") or 0) == self.own_pid and w.get("title") == title:
                    return self.helper.activate(int(w["id"]))
        except Exception:  # noqa: BLE001
            pass
        return False

    def running_apps(self) -> List[str]:
        names = []
        for w in self.windows():
            if not w.is_self and w.app_name and w.app_name not in names:
                names.append(w.app_name)
        if names:
            return names
        try:
            r = self.ax.request("app_names", timeout=1.5)
        except Exception:  # noqa: BLE001
            return []
        return self._app_list(r or [])

    def _app_list(self, raw: List[str]) -> List[str]:
        out: List[str] = []
        for n in raw:
            if not n or n.lower() in BACKGROUND_PROCESSES:
                continue
            f = self._friendly(n)
            if f not in out:
                out.append(f)
        return out

    def _friendly(self, raw: str) -> str:
        """An accessibility app name ("gnome-calculator", "code") as the user knows it ("Calculator")."""
        if not raw:
            return raw
        try:
            key = normalize(raw)
            for a in self.installed_apps():
                if key in a.keys:
                    return a.name
        except Exception:  # noqa: BLE001
            pass
        return raw

    # MARK: Input

    def pointer_reliable(self) -> bool:
        # On Wayland only the helper knows; XWayland's pointer is stale outside X11 windows.
        return self.helper_available() or (self.x11 is not None and not self.wayland)

    def pointer(self) -> Tuple[float, float]:
        if self.helper_available():
            try:
                x, y = self.helper.pointer()
                return float(x), float(y)
            except Exception:  # noqa: BLE001
                pass
        if self.x11 is not None:
            try:
                p = self.x11.root.query_pointer()
                return float(p.root_x), float(p.root_y)
            except Exception:  # noqa: BLE001
                pass
        return getattr(self, "_last_pointer", (0.0, 0.0))

    def _need_input(self):
        if self.input_backend() == "none":
            raise RuntimeError("this desktop doesn't let Waterfall control the mouse and keyboard (GNOME, or an X11 "
                               "session, is needed)")

    def move(self, x: float, y: float) -> None:
        self._need_input()
        self._last_pointer = (x, y)
        if self.mutter is not None:
            d = self.primary_display()
            self.mutter.move(x - d.x, y - d.y)
        else:
            self.x11.move(x, y)

    def button(self, button: str, pressed: bool) -> None:
        self._need_input()
        if self.mutter is not None:
            self.mutter.button(button, pressed)
        else:
            self.x11.button(button, pressed)

    def scroll(self, dx: int, dy: int) -> None:
        self._need_input()
        if self.mutter is not None:
            self.mutter.scroll_discrete(dy, dx)
        else:
            self.x11.scroll(dx, dy)

    def key(self, key: str, pressed: bool) -> None:
        self._need_input()
        if self.mutter is not None:
            from .mutter import EVDEV
            code = EVDEV.get(key)
            if code is not None:
                self.mutter.keycode(code, pressed)
                return
            sym = KEYSYMS.get(key) or (ord(key) if len(key) == 1 else None)
            if sym is None:
                raise RuntimeError(f"unknown key {key}")
            self.mutter.keysym(sym, pressed)
            return
        sym = KEYSYMS.get(key) or (char_keysym(key) if len(key) == 1 else None)
        code, _ = self.x11.keysym_code(sym) if sym else (None, 0)
        if code is None:
            raise RuntimeError(f"no key on this keyboard for {key}")
        self.x11.keycode(code, pressed)

    def modifier(self, mod: KeyModifier, pressed: bool) -> None:
        self._need_input()
        if self.mutter is not None:
            self.mutter.keycode(MOD_EVDEV[mod], pressed)
            return
        code, _ = self.x11.keysym_code(MOD_KEYSYMS[mod])
        if code is not None:
            self.x11.keycode(code, pressed)

    def can_type(self, ch: str) -> bool:
        if ch in "\n\t":
            return True
        if self.mutter is not None:
            return 0x20 <= ord(ch) <= 0x7e
        if self.x11 is None:
            return False
        code, index = self.x11.keysym_code(char_keysym(ch))
        return code is not None and index <= 1

    def type_char(self, ch: str) -> bool:
        self._need_input()
        if ch == "\n":
            self.key("return", True)
            self.key("return", False)
            return True
        if ch == "\t":
            self.key("tab", True)
            self.key("tab", False)
            return True
        cp = ord(ch)
        if self.mutter is not None:
            # Mutter picks the key and level for a keysym from the active layout; characters outside it can't
            # be typed this way (the caller pastes them).
            if not (0x20 <= cp <= 0x7e):
                return False
            sym = char_keysym(ch)
            self.mutter.keysym(sym, True)
            self.mutter.keysym(sym, False)
            return True
        sym = char_keysym(ch)
        code, index = self.x11.keysym_code(sym)
        if code is None or index > 1:
            return False
        shift_code = None
        if index == 1:
            shift_code, _ = self.x11.keysym_code(MOD_KEYSYMS[KeyModifier.SHIFT])
            if shift_code:
                self.x11.keycode(shift_code, True)
        self.x11.keycode(code, True)
        self.x11.keycode(code, False)
        if shift_code:
            self.x11.keycode(shift_code, False)
        return True

    # MARK: Screen

    def can_capture(self) -> bool:
        return self.mutter is not None or (not self.wayland and self.x11 is not None)

    def capture_jpeg(self, display: Rect, width: int, height: int, quality: int = 70) -> Optional[bytes]:
        if self.mutter is not None:
            try:
                return self.mutter.capture_jpeg(width, height, quality)
            except Exception as e:  # noqa: BLE001
                log.warning("Mutter capture failed: %s", e)
        if not self.wayland:
            try:
                import io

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
                log.warning("X11 capture failed: %s", e)
        return None

    # MARK: Accessibility

    def accessibility_available(self) -> bool:
        try:
            self.ax.request("ping", timeout=2.0)
            return True
        except Exception:  # noqa: BLE001
            return False

    def _origin_for(self, window: Optional[WindowInfo], win_extents) -> Tuple[Optional[Tuple[float, float]], List[str]]:
        """Where window-relative coordinates start, for Wayland windows."""
        if window is not None and window.content_origin is not None and window.id is not None:
            return window.content_origin, []
        if not self.wayland:
            return (0.0, 0.0), []
        wa = self.workarea()
        if win_extents:
            w, h = win_extents[2], win_extents[3]
            if abs(w - wa.w) <= 4 and abs(h - wa.h) <= 4:
                return (wa.x, wa.y), []
            d = self.primary_display()
            if abs(w - d.w) <= 4 and abs(h - d.h) <= 4:
                return (d.x, d.y), []
            # GNOME centres new windows in the work area; the best guess without the helper extension.
            return (wa.x + max(0.0, (wa.w - w) / 2), wa.y + max(0.0, (wa.h - h) / 2)), [
                "window position is estimated (the Waterfall Helper GNOME extension isn't active): element "
                "positions may be off; maximizing the window (Super+Up) makes them exact"]
        return (wa.x, wa.y), []

    def snapshot(self, window: Optional[WindowInfo], budget_ms: int) -> AXSnapshot:
        if window is None:
            screen_coords = not self.wayland
        else:
            screen_coords = window.toolkit_screen_coords
        coord = 0 if screen_coords else 1
        req: Dict[str, Any] = {"coord": coord, "budget_ms": budget_ms}
        if window is not None:
            req["pid"] = window.pid or None
            req["title"] = window.title or None
        try:
            r = self.ax.request("snapshot", timeout=budget_ms / 1000 + 1.5, **req)
        except Exception as e:  # noqa: BLE001
            log.info("snapshot failed: %s", e)
            return AXSnapshot(False, notes=["the accessibility reader didn't answer in time"])
        if not r or not r.get("found"):
            return AXSnapshot(False, running_apps=self._app_list((r or {}).get("apps") or []))
        win = r["window"]
        notes: List[str] = []
        ox, oy = 0.0, 0.0
        if coord == 1:
            origin, notes = self._origin_for(window, win.get("extents"))
            ox, oy = origin if origin else (0.0, 0.0)
        wf = None
        if window is not None and window.frame is not None:
            wf = window.frame
        elif win.get("extents"):
            e = win["extents"]
            wf = Rect(e[0] + ox, e[1] + oy, e[2], e[3])
        self._frame_ctx = (coord, ox, oy)
        elements = []
        for e in r.get("elements", []):
            x, y, w, h = e["extents"]
            if w <= 0 or h <= 0:
                continue
            st = e.get("state") or [0, 0]
            role = e["ax"]
            elements.append(RawElement(
                ref=(e["bus"], e["path"]), role=role, name=e.get("name") or "", description=e.get("desc") or "",
                frame=Rect(x + ox, y + oy, w, h), value=e.get("value"), value_length=e.get("value_length"),
                enabled=_has(st, S_ENABLED) or _has(st, S_SENSITIVE), focused=_has(st, S_FOCUSED),
                selected=_has(st, S_SELECTED), checked=_has(st, S_CHECKED) if (_has(st, S_CHECKABLE) or role in (
                    "AXCheckBox", "AXRadioButton", "AXSwitch", "AXToggle")) else None,
                expanded=_has(st, S_EXPANDED) if _has(st, S_EXPANDABLE) else None, editable=_has(st, S_EDITABLE),
                focusable=_has(st, S_FOCUSABLE), multiline=_has(st, S_MULTI_LINE),
                parent=tuple(e["parent"]) if e.get("parent") else None, depth=e.get("depth", 0),
                aux=bool(e.get("aux")), tier=int(e.get("tier") or 0), layer=e.get("layer"), dialog=e.get("dialog"),
                menubar_item=bool(e.get("menubar_item")), in_menu=bool(e.get("in_menu")),
                is_default=_has(st, S_IS_DEFAULT)))
        return AXSnapshot(True, app_name=r.get("app") or "", pid=int(r.get("pid") or 0),
                          window_title=win.get("title") or "", window_frame=wf, elements=elements,
                          truncated=bool(r.get("truncated")), running_apps=self._app_list(r.get("apps") or []), ms=int(r.get("ms") or 0),
                          notes=notes)

    def press(self, ref: Any) -> bool:
        try:
            r = self.ax.request("do_action", timeout=2.5, bus=ref[0], path=ref[1])
            return bool(r and r.get("done"))
        except Exception:  # noqa: BLE001
            return False

    def focus_element(self, ref: Any) -> bool:
        try:
            return bool(self.ax.request("grab_focus", timeout=1.5, bus=ref[0], path=ref[1]))
        except Exception:  # noqa: BLE001
            return False

    def set_text(self, ref: Any, text: str) -> Optional[str]:
        try:
            r = self.ax.request("set_text", timeout=2.5, bus=ref[0], path=ref[1], text=text)
        except Exception as e:  # noqa: BLE001
            return str(e)
        if r and r.get("done"):
            return None
        return (r or {}).get("error") or "the field didn't accept the text"

    def read_text(self, ref: Any) -> Optional[str]:
        try:
            r = self.ax.request("get_text", timeout=1.5, bus=ref[0], path=ref[1])
            return (r or {}).get("text")
        except Exception:  # noqa: BLE001
            return None

    def focused(self, window: Optional[WindowInfo]) -> Optional[FocusInfo]:
        try:
            r = self.ax.request("focused", timeout=1.5, pid=window.pid if window else None,
                                title=window.title if window else None)
        except Exception:  # noqa: BLE001
            return None
        if not r or not r.get("focused"):
            return None
        f = r["focused"]
        st = f.get("state") or [0, 0]
        role = f.get("ax")
        if f.get("role") == 40:
            role = "AXSecureTextField"
        return FocusInfo(role=role, ref=(f["bus"], f["path"]), ancestors=[tuple(a) for a in f.get("ancestors") or []],
                         name=f.get("name") or "", editable=_has(st, S_EDITABLE),
                         ancestor_roles=list(f.get("ancestor_roles") or []), pid=int(r.get("pid") or 0))

    def element_state(self, ref: Any) -> Optional[RawElement]:
        """The element's live role, name, state and frame (in the coordinates of the last snapshot); None
        when it is gone. Raises when it couldn't be read."""
        coord, ox, oy = getattr(self, "_frame_ctx", (0, 0.0, 0.0))
        r = self.ax.request("node", timeout=1.0, bus=ref[0], path=ref[1], coord=coord)
        if not r:
            return None
        st = r.get("state") or [0, 0]
        e = r.get("extents") or [0, 0, 0, 0]
        return RawElement(ref=ref, role=r.get("ax") or "AXGroup", name=r.get("name") or "",
                          frame=Rect(e[0] + ox, e[1] + oy, e[2], e[3]),
                          enabled=_has(st, S_ENABLED) or _has(st, S_SENSITIVE), focused=_has(st, S_FOCUSED),
                          selected=_has(st, S_SELECTED), editable=_has(st, S_EDITABLE),
                          is_default=_has(st, S_IS_DEFAULT))

    def ancestors(self, ref: Any) -> Optional[List[Any]]:
        try:
            return [tuple(a) for a in self.ax.request("ancestors", timeout=1.0, bus=ref[0], path=ref[1]) or []]
        except Exception:  # noqa: BLE001
            return None

    # MARK: Apps

    def installed_apps(self) -> List[AppEntry]:
        t, apps = self._apps_cache
        if time.monotonic() - t < 60 and apps:
            return apps
        from gi.repository import Gio
        out = []
        for info in Gio.AppInfo.get_all():
            try:
                if not info.should_show():
                    continue
                app_id = (info.get_id() or "").removesuffix(".desktop")
                name = info.get_display_name() or info.get_name() or app_id
                keys = {normalize(name), normalize(info.get_name() or ""), normalize(app_id),
                        normalize(app_id.split(".")[-1])}
                exe = info.get_executable() or ""
                if exe:
                    keys.add(normalize(os.path.basename(exe)))
                generic = info.get_generic_name() if hasattr(info, "get_generic_name") else None
                entry = AppEntry(name=name, keys=[k for k in keys if k], handle=info)
                entry.generic = normalize(generic) if generic else None  # type: ignore[attr-defined]
                out.append(entry)
            except Exception:  # noqa: BLE001
                continue
        self._apps_cache = (time.monotonic(), out)
        return out

    def _app_entries(self) -> List[AppEntry]:
        installed = self.installed_apps()
        wins = [w for w in self.windows() if not w.is_self]
        running: List[AppEntry] = []
        by_id = {}
        for a in installed:
            info = a.handle
            by_id[normalize((info.get_id() or "").removesuffix(".desktop"))] = a
        for w in wins:
            key = normalize(w.app_id or "")
            base = by_id.get(key) or by_id.get(normalize((w.app_id or "").split(".")[-1]))
            name = base.name if base else w.app_name
            keys = set(base.keys if base else [])
            keys |= {normalize(w.app_name), key}
            if any(r.name == name for r in running):
                continue
            running.append(AppEntry(name=name, keys=[k for k in keys if k], handle=base.handle if base else None,
                                    running=True, window=w))
        return running + installed

    def resolve_open(self, target: str):
        return resolve(target, self._app_entries())

    def open_resolved(self, res, target: str) -> OpenResult:
        from gi.repository import Gio
        if res.kind == "empty":
            return OpenResult(False, "nothing to open")
        if res.kind in ("url", "file"):
            shown = res.path or res.url
            try:
                _open_uri_quietly(res.url)
            except Exception as e:  # noqa: BLE001
                return OpenResult(False, f"couldn't open {shown}: {e}")
            handler = None
            try:
                scheme = res.url.split(":", 1)[0]
                if res.kind == "file":
                    ctype, _ = Gio.content_type_guess(res.path, None)
                    app = Gio.AppInfo.get_default_for_type(ctype, False)
                else:
                    app = Gio.AppInfo.get_default_for_uri_scheme(scheme)
                handler = app.get_display_name() if app else None
            except Exception:  # noqa: BLE001
                handler = None
            return OpenResult(True, f"opened {shown}" + (f" in {handler}" if handler else ""), app_name=handler)
        if res.kind == "notfound":
            return OpenResult(False, not_found_message(target.strip(), res.suggestions))
        app = res.app
        if app.running and app.window is not None:
            if self.activate(app.window):
                return OpenResult(True, f"switched to {app.name}", pid=app.window.pid, app_name=app.name)
            if app.handle is None:
                return OpenResult(False, f"{app.name} is running but Waterfall can't bring it to the front here; "
                                         "click its window or use Super to switch")
        info = app.handle
        if info is None:
            return OpenResult(False, f"couldn't open {app.name}")
        result = self._launch(info, app.name)
        if result.ok and app.running:
            result.message = f"switched to {app.name}"
        return result

    def open(self, target: str) -> OpenResult:
        return self.open_resolved(self.resolve_open(target), target)

    def bring_forward(self, pid: Optional[int], app_name: Optional[str]) -> bool:
        """Activates a window of a just-opened app (GNOME doesn't raise windows launched without a startup
        token from the shell). True when one was found."""
        if not self.helper_available():
            return self._raise_via_overview(app_name)
        want = normalize(app_name or "")
        for w in self.windows():
            if w.is_self:
                continue
            if (pid and w.pid == pid) or (want and want in (normalize(w.app_name), normalize(w.app_id or ""))):
                return self.activate(w)
        return False

    def _launch(self, info, name: str) -> OpenResult:
        from gi.repository import Gio, GLib
        exe = info.get_executable() or ""
        binary = shutil.which(exe) if exe else None
        app_id = (info.get_id() or "")
        cmdline = info.get_commandline() or ""
        pid_box: Dict[str, int] = {}
        try:
            if cmdline and is_chromium_family(binary, app_id):
                # Chromium and Electron apps only expose their UI to accessibility when asked.
                cmd = _strip_field_codes(cmdline)
                if "--force-renderer-accessibility" not in cmd:
                    cmd += " --force-renderer-accessibility"
                args = shlex.split(cmd)
                env = dict(os.environ)
                env["ACCESSIBILITY_ENABLED"] = "1"
                p = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, start_new_session=True)
                pid_box["pid"] = p.pid
            elif isinstance(info, Gio.DesktopAppInfo):
                ctx = Gio.AppLaunchContext()

                def got_pid(_info, pid, _data=None):
                    pid_box["pid"] = pid

                # The app's output goes to /dev/null, not to the terminal Waterfall was started from.
                null = os.open(os.devnull, os.O_RDWR)
                try:
                    info.launch_uris_as_manager_with_fds([], ctx, GLib.SpawnFlags.SEARCH_PATH, None, None, got_pid,
                                                         None, null, null, null)
                finally:
                    os.close(null)
            else:
                info.launch([], None)
        except Exception as e:  # noqa: BLE001
            return OpenResult(False, f"couldn't open {name}: {e}")
        return OpenResult(True, f"opened {name}", pid=pid_box.get("pid"), app_name=name)

    # MARK: Clipboard

    OVERVIEW_COOLDOWN = 6.0

    def _raise_via_overview(self, app_name: Optional[str]) -> bool:
        """Without the helper, GNOME on Wayland gives apps no way to raise another app's window. The shell's
        own search can: tap Super, type the app's name, press Return (for a running app GNOME focuses its
        window). Done at most once per app per OVERVIEW_COOLDOWN, since callers retry."""
        if not (self.wayland and self.mutter is not None and app_name):
            return False
        name = self._friendly(app_name)
        if not name or not all(self.can_type(c) for c in name):
            return False
        now = time.monotonic()
        last = self._overview_raised.get(name.lower(), 0.0)
        if now - last < self.OVERVIEW_COOLDOWN:
            return False
        self._overview_raised[name.lower()] = now
        if self._overview_active() is None:
            return False  # can't tell whether the overview opened: typing could land in the current app
        log.info("raising %s through the GNOME overview search", name)
        from ...core.actions import KeyModifier
        if not self._overview_active():
            self.modifier(KeyModifier.SUPER, True)
            self.modifier(KeyModifier.SUPER, False)
            deadline = time.monotonic() + 1.0
            while not self._overview_active():
                if time.monotonic() > deadline:
                    return False  # it didn't open; type nothing
                time.sleep(0.05)
            time.sleep(0.25)  # the search entry takes focus as the overview animates in
        for ch in name:
            self.type_char(ch)
            time.sleep(0.012)
        time.sleep(0.7)  # search results
        self.key("return", True)
        self.key("return", False)
        deadline = time.monotonic() + 1.0
        while self._overview_active() and time.monotonic() < deadline:
            time.sleep(0.05)
        if self._overview_active():
            # Nothing matched, so the overview stayed open: close it.
            self.key("escape", True)
            self.key("escape", False)
            return False
        return True

    def _overview_active(self) -> Optional[bool]:
        """GNOME Shell's overview (Activities) state; None when it can't be read."""
        try:
            from gi.repository import Gio, GLib
            bus = Gio.bus_get_sync(Gio.BusType.SESSION)
            r = bus.call_sync("org.gnome.Shell", "/org/gnome/Shell", "org.freedesktop.DBus.Properties", "Get",
                              GLib.Variant("(ss)", ("org.gnome.Shell", "OverviewActive")), None, 0, 500, None)
            return bool(r.unpack()[0])
        except Exception:  # noqa: BLE001
            return None

    def get_clipboard(self) -> Optional[str]:
        cmds = [["wl-paste", "--no-newline"]] if self.wayland else []
        cmds += [["xclip", "-selection", "clipboard", "-o"], ["xsel", "-b", "-o"]]
        for c in cmds:
            if shutil.which(c[0]):
                try:
                    r = subprocess.run(c, capture_output=True, timeout=1.5)
                    if r.returncode == 0:
                        return r.stdout.decode("utf-8", "replace")
                except Exception:  # noqa: BLE001
                    continue
        return None

    def set_clipboard(self, text: str) -> bool:
        cmds = [["wl-copy"]] if self.wayland else []
        cmds += [["xclip", "-selection", "clipboard"], ["xsel", "-b", "-i"]]
        for c in cmds:
            if shutil.which(c[0]):
                try:
                    p = subprocess.Popen(c, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                         start_new_session=True)
                    p.stdin.write(text.encode("utf-8"))
                    p.stdin.close()
                    try:
                        p.wait(0.5)
                    except subprocess.TimeoutExpired:
                        pass  # wl-copy/xclip keep serving the selection in the background
                    return True
                except Exception:  # noqa: BLE001
                    continue
        return False

    # MARK: Idle

    def user_idle_seconds(self) -> Optional[float]:
        if self.gnome:
            try:
                from gi.repository import Gio
                bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
                ms = bus.call_sync("org.gnome.Mutter.IdleMonitor", "/org/gnome/Mutter/IdleMonitor/Core",
                                   "org.gnome.Mutter.IdleMonitor", "GetIdletime", None, None, 0, 300, None).unpack()[0]
                return ms / 1000.0
            except Exception:  # noqa: BLE001
                pass
        if self.x11 is not None:
            ms = self.x11.idle_ms()
            if ms is not None:
                return ms / 1000.0
        return None

    def close(self) -> None:
        self.ax.close()
        if self.mutter is not None:
            self.mutter.stop()
