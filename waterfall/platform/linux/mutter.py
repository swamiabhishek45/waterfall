"""Input and screen capture on GNOME (Wayland or X11) through Mutter's RemoteDesktop and ScreenCast
D-Bus APIs: the same interfaces GNOME's own remote desktop uses. No root, no uinput, no portal dialog.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gio, GLib, Gst  # noqa: E402

log = logging.getLogger("waterfall.mutter")

RD_NAME = "org.gnome.Mutter.RemoteDesktop"
SC_NAME = "org.gnome.Mutter.ScreenCast"

BTN = {"left": 0x110, "right": 0x111, "middle": 0x112}


class MutterUnavailable(Exception):
    pass


def available() -> bool:
    try:
        bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        r = bus.call_sync("org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "NameHasOwner",
                          GLib.Variant("(s)", (RD_NAME,)), None, 0, 1000, None)
        return bool(r.unpack()[0])
    except Exception:  # noqa: BLE001
        return False


class MutterRemote:
    """One RemoteDesktop session with a linked monitor ScreenCast stream. Thread-safe: every call is a
    synchronous D-Bus message on the shared session connection."""

    def __init__(self) -> None:
        self.bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        self.rd_path: Optional[str] = None
        self.sc_path: Optional[str] = None
        self.stream_path: Optional[str] = None
        self.node_id: Optional[int] = None
        self.lock = threading.RLock()
        self._closed_handler = None
        self.started = False
        Gst.init(None)

    def _call(self, dest, path, iface, method, args=None, timeout=3000):
        return self.bus.call_sync(dest, path, iface, method, args, None, 0, timeout, None).unpack()

    def start(self) -> None:
        with self.lock:
            if self.started:
                return
            try:
                self.rd_path = self._call(RD_NAME, "/org/gnome/Mutter/RemoteDesktop", RD_NAME, "CreateSession")[0]
                sid = self._call(RD_NAME, self.rd_path, "org.freedesktop.DBus.Properties", "Get",
                                 GLib.Variant("(ss)", ("org.gnome.Mutter.RemoteDesktop.Session", "SessionId")))[0]
                self.sc_path = self._call(SC_NAME, "/org/gnome/Mutter/ScreenCast", SC_NAME, "CreateSession",
                                          GLib.Variant("(a{sv})", ({"remote-desktop-session-id": GLib.Variant("s", sid)},)))[0]
                self.stream_path = self._call(
                    SC_NAME, self.sc_path, "org.gnome.Mutter.ScreenCast.Session", "RecordMonitor",
                    GLib.Variant("(sa{sv})", ("", {"cursor-mode": GLib.Variant("u", 0)})))[0]
            except GLib.Error as e:
                raise MutterUnavailable(str(e))
            ctx = GLib.MainContext.new()
            ctx.push_thread_default()
            got = {}
            try:
                sub = self.bus.signal_subscribe(None, "org.gnome.Mutter.ScreenCast.Stream", "PipeWireStreamAdded",
                                                self.stream_path, None, 0,
                                                lambda *a: got.__setitem__("node", a[5].unpack()[0]))
                closed = self.bus.signal_subscribe(None, "org.gnome.Mutter.RemoteDesktop.Session", "Closed",
                                                   self.rd_path, None, 0, lambda *a: self._on_closed())
                self._closed_handler = closed
                self._call(RD_NAME, self.rd_path, "org.gnome.Mutter.RemoteDesktop.Session", "Start")
                deadline = time.monotonic() + 3
                while "node" not in got and time.monotonic() < deadline:
                    ctx.iteration(False)
                    time.sleep(0.005)
                self.bus.signal_unsubscribe(sub)
            finally:
                ctx.pop_thread_default()
            self.node_id = got.get("node")
            self.started = True
            log.info("Mutter remote desktop session ready (node %s)", self.node_id)

    def _on_closed(self) -> None:
        self.started = False

    def stop(self) -> None:
        with self.lock:
            if self.rd_path and self.started:
                try:
                    self._call(RD_NAME, self.rd_path, "org.gnome.Mutter.RemoteDesktop.Session", "Stop", timeout=1000)
                except Exception:  # noqa: BLE001
                    pass
            self.started = False

    def ensure(self) -> None:
        if not self.started:
            self.start()

    def _rd(self, method: str, args) -> None:
        self.ensure()
        try:
            self._call(RD_NAME, self.rd_path, "org.gnome.Mutter.RemoteDesktop.Session", method, args, timeout=1000)
        except GLib.Error as e:
            if "not found" in str(e).lower() or "closed" in str(e).lower() or "unknown" in str(e).lower():
                self.started = False
                self.ensure()
                self._call(RD_NAME, self.rd_path, "org.gnome.Mutter.RemoteDesktop.Session", method, args, timeout=1000)
            else:
                raise

    # Input

    def move(self, x: float, y: float) -> None:
        self.ensure()
        self._rd("NotifyPointerMotionAbsolute", GLib.Variant("(sdd)", (self.stream_path, float(x), float(y))))

    def button(self, name: str, pressed: bool) -> None:
        self._rd("NotifyPointerButton", GLib.Variant("(ib)", (BTN[name], pressed)))

    def scroll_discrete(self, vertical_steps: int, horizontal_steps: int) -> None:
        if vertical_steps:
            self._rd("NotifyPointerAxisDiscrete", GLib.Variant("(ui)", (0, int(vertical_steps))))
        if horizontal_steps:
            self._rd("NotifyPointerAxisDiscrete", GLib.Variant("(ui)", (1, int(horizontal_steps))))

    def keycode(self, code: int, pressed: bool) -> None:
        self._rd("NotifyKeyboardKeycode", GLib.Variant("(ub)", (int(code), pressed)))

    def keysym(self, sym: int, pressed: bool) -> None:
        self._rd("NotifyKeyboardKeysym", GLib.Variant("(ub)", (int(sym), pressed)))

    # Capture

    def capture_jpeg(self, width: int, height: int, quality: int = 70, timeout: float = 1.5) -> Optional[bytes]:
        """One frame of the monitor, scaled to width×height, as JPEG."""
        self.ensure()
        if self.node_id is None:
            return None
        pipeline = Gst.parse_launch(
            f"pipewiresrc path={self.node_id} always-copy=true do-timestamp=true ! videoconvert ! videoscale ! "
            f"video/x-raw,width={int(width)},height={int(height)} ! jpegenc quality={int(quality)} ! "
            f"appsink name=sink max-buffers=1 drop=true sync=false emit-signals=false")
        sink = pipeline.get_by_name("sink")
        try:
            pipeline.set_state(Gst.State.PLAYING)
            sample = sink.emit("try-pull-sample", int(timeout * Gst.SECOND))
            if sample is None:
                return None
            buf = sample.get_buffer()
            ok, info = buf.map(Gst.MapFlags.READ)
            if not ok:
                return None
            try:
                return bytes(info.data)
            finally:
                buf.unmap(info)
        finally:
            pipeline.set_state(Gst.State.NULL)


# Linux evdev key codes for the keys the action language names.
EVDEV = {
    "escape": 1, "1": 2, "2": 3, "3": 4, "4": 5, "5": 6, "6": 7, "7": 8, "8": 9, "9": 10, "0": 11, "-": 12, "=": 13,
    "delete": 14, "tab": 15, "q": 16, "w": 17, "e": 18, "r": 19, "t": 20, "y": 21, "u": 22, "i": 23, "o": 24,
    "p": 25, "[": 26, "]": 27, "return": 28, "enter": 28, "ctrl": 29, "a": 30, "s": 31, "d": 32, "f": 33, "g": 34,
    "h": 35, "j": 36, "k": 37, "l": 38, ";": 39, "'": 40, "`": 41, "shift": 42, "\\": 43, "z": 44, "x": 45,
    "c": 46, "v": 47, "b": 48, "n": 49, "m": 50, ",": 51, ".": 52, "/": 53, "alt": 56, "space": 57,
    "capslock": 58, "f1": 59, "f2": 60, "f3": 61, "f4": 62, "f5": 63, "f6": 64, "f7": 65, "f8": 66, "f9": 67,
    "f10": 68, "f11": 87, "f12": 88, "keypadenter": 96, "home": 102, "up": 103, "pageup": 104, "left": 105,
    "right": 106, "end": 107, "down": 108, "pagedown": 109, "insert": 110, "forwarddelete": 111, "super": 125,
    "menu": 127, "printscreen": 99, "f13": 183, "f14": 184, "f15": 185, "f16": 186, "f17": 187, "f18": 188,
    "f19": 189, "f20": 190, "f21": 191, "f22": 192, "f23": 193, "f24": 194, "volumeup": 115, "volumedown": 114,
    "mute": 113, "help": 138, "pause": 119, "scrolllock": 70, "numlock": 69, "playpause": 164, "nexttrack": 163, "previoustrack": 165,
}
