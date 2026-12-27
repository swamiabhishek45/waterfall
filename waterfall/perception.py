"""Builds `<screen>` observations of the app the user is working in: the accessibility element list with
ids #1…N, optionally a JPEG of its display, plus cursor and app context; and resolves those ids for the
action executor. Never prompts for anything: what's unavailable just degrades the observation."""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from .core.actions import Rect
from .core.agent import Perceiving
from .core.observation import (Canvas, ElementLayer, ScreenObservation, SelectionEntry, Tier, UIElementInfo,
                               choose_elements, reading_order)
from .frames import Preview
from .platform.base import AXSnapshot, Desktop, RawElement, WindowInfo

log = logging.getLogger("waterfall.perception")

TRAVERSAL_BUDGET_MS = 180
MAX_ELEMENTS = 220
MAX_STATIC_TEXTS = 80
MAX_OPEN_MENU_ITEMS = 150
MAX_LAYER_ELEMENTS = 120
JPEG_QUALITY = 55


@dataclass
class ResolvedElement:
    info: UIElementInfo
    raw: RawElement
    pid: int


def _intersect(a: Rect, b: Rect) -> Optional[Rect]:
    x1, y1 = max(a.x, b.x), max(a.y, b.y)
    x2, y2 = min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return Rect(x1, y1, x2 - x1, y2 - y1)


class PerceptionEngine(Perceiving):
    def __init__(self, desktop: Desktop, screenshot_width: Callable[[], int] = lambda: 1280):
        self.desktop = desktop
        self.screenshot_width = screenshot_width
        self.current_canvas: Canvas = Canvas.fitting(Rect(0, 0, 1920, 1080), 1280)
        self.last_observation: Optional[ScreenObservation] = None
        self.last_window: Optional[WindowInfo] = None
        self._resolved: Dict[int, ResolvedElement] = {}
        self._issued = 0
        self._published = 0
        self.preview = Preview(self._preview)

    def _preview(self):
        c = self.current_canvas
        try:
            return self.desktop.capture_jpeg(c.display, c.width, c.height, JPEG_QUALITY)
        except Exception:
            return None

    def watch_frame(self, frame):
        self.preview.watch(frame)

    # MARK: Element resolving

    def resolve(self, element_id: int) -> Optional[ResolvedElement]:
        return self._resolved.get(element_id)

    # MARK: Perceiving

    async def observe(self, include_screenshot: bool) -> ScreenObservation:
        return await self._observe(lambda _obs: include_screenshot, up_front=include_screenshot)

    async def observe_if(self, needs: Callable[[ScreenObservation], bool]) -> ScreenObservation:
        return await self._observe(needs, up_front=False)

    def target_window(self) -> Optional[WindowInfo]:
        """The frontmost window unless it is Waterfall itself; then the last other window that was."""
        try:
            win = self.desktop.frontmost()
        except Exception as e:  # noqa: BLE001
            log.debug("frontmost failed: %s", e)
            win = None
        if win is not None and not win.is_self:
            self.last_window = win
            return win
        return self.last_window

    async def dump(self) -> str:
        from .core.observation import format_screen
        return format_screen(await self.observe(False))

    async def _observe(self, needs: Callable[[ScreenObservation], bool], up_front: bool) -> ScreenObservation:
        loop = asyncio.get_running_loop()
        started = time.monotonic()
        self.watch_frame(None)
        self._issued += 1
        seq = self._issued
        d = self.desktop
        win = await loop.run_in_executor(None, self.target_window)
        display = await loop.run_in_executor(None, d.primary_display)
        canvas = Canvas.fitting(display, self.screenshot_width())
        capture_ok = d.can_capture()

        def grab():
            try:
                return d.capture_jpeg(display, int(canvas.width), int(canvas.height), JPEG_QUALITY)
            except Exception as e:  # noqa: BLE001
                log.warning("capture failed: %s", e)
                return None

        shot_task = loop.run_in_executor(None, grab) if up_front and capture_ok else None
        try:
            snap: AXSnapshot = await loop.run_in_executor(None, d.snapshot, win, TRAVERSAL_BUDGET_MS)
        except Exception as e:  # noqa: BLE001
            log.warning("snapshot failed: %s", e)
            snap = AXSnapshot(False)
        try:
            cursor = await loop.run_in_executor(None, d.pointer)
        except Exception:  # noqa: BLE001
            cursor = (0.0, 0.0)
        a11y = snap.found or await loop.run_in_executor(None, d.accessibility_available)
        elements, resolved, truncated = self._build(snap, win, display)
        app_name = (win.app_name if win and win.app_name else None) or snap.app_name or "Unknown"
        running = [] if win is None else [app_name]
        try:
            apps = snap.running_apps or await loop.run_in_executor(None, d.running_apps)
        except Exception:  # noqa: BLE001
            apps = []
        for a in apps:
            if a and a not in running and a.lower() != "waterfall":
                running.append(a)
        obs = ScreenObservation(
            frame_id=seq, window_id=win.id if win else None, window_frame=win.frame if win else None,
            app_name=app_name, canvas=canvas, bundle_id=(win.app_id if win else None) or (snap.app_name or None),
            pid=(win.pid if win else 0) or snap.pid, window_title=(snap.window_title or (win.title if win else None)) or None,
            elements=elements, cursor=cursor, screenshot_jpeg=None, running_apps=running,
            truncated=truncated or snap.truncated, accessibility_available=a11y,
            screen_recording_available=capture_ok, notes=list(snap.notes))
        if shot_task is not None:
            obs.screenshot_jpeg = await shot_task
        elif capture_ok and needs(obs):
            obs.screenshot_jpeg = await loop.run_in_executor(None, grab)
        obs.capture_ms = int((time.monotonic() - started) * 1000)
        if seq > self._published:
            self._published = seq
            self.last_observation = obs.without_screenshot()
            self.current_canvas = canvas
            self._resolved = resolved
        return obs

    def _build(self, snap: AXSnapshot, win: Optional[WindowInfo], display: Rect):
        if not snap.found:
            return [], {}, False
        window_frame = snap.window_frame or (win.frame if win else None)
        main_clip = _intersect(window_frame, display) if window_frame else display
        main_clip = main_clip or display
        visible: List[tuple] = []
        for e in snap.elements:
            floating = e.aux or e.layer in ("menu", "popover") or e.menubar_item
            f = _intersect(e.frame, display if floating else main_clip)
            if f is None:
                continue
            visible.append((e, f))
        frame_of = lambda item: item[1]  # noqa: E731
        menu_bar = sorted([v for v in visible if v[0].menubar_item], key=lambda v: v[1].x)
        open_menu = reading_order([v for v in visible if v[0].in_menu and not v[0].menubar_item], frame_of)
        truncated = False
        if len(open_menu) > MAX_OPEN_MENU_ITEMS:
            open_menu = open_menu[:MAX_OPEN_MENU_ITEMS]
            truncated = True
        others = [v for v in visible if not v[0].in_menu and not v[0].menubar_item]
        rest = reading_order([v for v in others if v[0].layer], frame_of) + \
            reading_order([v for v in others if not v[0].layer], frame_of)
        entries = [SelectionEntry(layered=bool(e.layer), focused=e.focused, tier=Tier(min(2, max(0, e.tier))),
                                  label=e.name, frame=f) for e, f in rest]
        chosen, cut = choose_elements(entries, MAX_ELEMENTS - len(menu_bar) - len(open_menu), MAX_LAYER_ELEMENTS,
                                      MAX_STATIC_TEXTS)
        truncated = truncated or cut
        ordered = menu_bar + open_menu + [rest[i] for i in chosen]
        elements: List[UIElementInfo] = []
        resolved: Dict[int, ResolvedElement] = {}
        pid = snap.pid or (win.pid if win else 0)
        for i, (e, f) in enumerate(ordered, start=1):
            layer = None
            if e.layer:
                try:
                    layer = ElementLayer(e.layer)
                except ValueError:
                    layer = None
            role = "AXMenuBarItem" if e.menubar_item else e.role
            value = e.value if role not in ("AXSecureTextField",) else None
            subrole = e.subrole
            if role in ("AXCheckBox", "AXRadioButton", "AXSwitch", "AXToggle") and e.checked is not None:
                value = "1" if e.checked else "0"
            info = UIElementInfo(id=i, role=role, label=e.name, frame=f, subrole=subrole, value=value,
                                 enabled=e.enabled, focused=e.focused, selected=e.selected,
                                 is_menu_bar_item=e.menubar_item, layer=layer, dialog=e.dialog,
                                 value_length=e.value_length if value is not None else None, ref=e.ref)
            elements.append(info)
            resolved[i] = ResolvedElement(info, e, pid)
        return elements, resolved, truncated
