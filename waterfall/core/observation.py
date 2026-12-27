"""What the model is told about the screen: elements, the `<screen>` block, layers, selection, fingerprints.

Roles use the macOS AX vocabulary internally ("AXButton", "AXTextField", …) on every platform: the
perception backends (AT-SPI on Linux, UI Automation on Windows) translate their roles into it, so the
risk gate, the done check and the formatter work the same everywhere.
"""
from __future__ import annotations

import hashlib
import time
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .actions import Rect

# MARK: Geometry


@dataclass(frozen=True)
class Canvas:
    """Maps between screenshot pixels ("canvas") and global screen coordinates."""
    display: Rect
    width: int
    height: int

    @staticmethod
    def fitting(display: Rect, max_width: int) -> "Canvas":
        width = max(1, min(int(max_width), int(round(display.w))))
        scale = width / display.w if display.w > 0 else 1.0
        height = max(1, int(round(display.h * scale)))
        return Canvas(display, width, height)

    @property
    def scale(self) -> float:
        return self.width / self.display.w if self.display.w > 0 else 1.0

    def to_canvas(self, x: float, y: float) -> Tuple[float, float]:
        s = self.scale
        return ((x - self.display.x) * s, (y - self.display.y) * s)

    def to_screen(self, x: float, y: float) -> Tuple[float, float]:
        s = self.scale
        return (self.display.x + x / s, self.display.y + y / s)

    def rect_to_canvas(self, r: Rect) -> Rect:
        x, y = self.to_canvas(r.x, r.y)
        s = self.scale
        return Rect(x, y, r.w * s, r.h * s)

    def rect_to_screen(self, r: Rect) -> Rect:
        x, y = self.to_screen(r.x, r.y)
        s = self.scale
        return Rect(x, y, r.w / s, r.h / s)

    def contains_canvas_point(self, x: float, y: float) -> bool:
        return -1 <= x <= self.width + 1 and -1 <= y <= self.height + 1


UNKNOWN_CANVAS = Canvas(Rect(0, 0, 1920, 1080), 1280, 720)


# MARK: Elements

class ElementLayer(str, Enum):
    MENU = "menu"
    POPOVER = "popover"
    SHEET = "sheet"
    DIALOG = "dialog"


TEXT_INPUT_ROLES = {"AXTextField", "AXTextArea", "AXSecureTextField", "AXComboBox", "AXSearchField"}


@dataclass
class UIElementInfo:
    id: int
    role: str
    label: str
    frame: Rect
    subrole: Optional[str] = None
    value: Optional[str] = None
    enabled: bool = True
    focused: bool = False
    selected: bool = False
    is_menu_bar_item: bool = False
    layer: Optional[ElementLayer] = None
    dialog: Optional[str] = None
    value_length: Optional[int] = None
    # Backend handle for acting on the element (an AT-SPI object reference, a UIA runtime id…).
    ref: Optional[object] = field(default=None, compare=False, repr=False)
    actions: Tuple[str, ...] = field(default=(), compare=False, repr=False)

    @property
    def is_secure(self) -> bool:
        return self.role == "AXSecureTextField" or self.subrole == "AXSecureTextField"

    @property
    def is_text_input(self) -> bool:
        return self.role in TEXT_INPUT_ROLES or self.subrole == "AXSearchField"


@dataclass
class ScreenObservation:
    app_name: str
    canvas: Canvas
    bundle_id: Optional[str] = None  # a stable app identifier: desktop id / process name / exe name
    pid: int = 0
    window_title: Optional[str] = None
    elements: List[UIElementInfo] = field(default_factory=list)
    cursor: Tuple[float, float] = (0.0, 0.0)
    screenshot_jpeg: Optional[bytes] = None
    running_apps: List[str] = field(default_factory=list)
    truncated: bool = False
    accessibility_available: bool = True
    screen_recording_available: bool = True
    capture_ms: int = 0
    timestamp: float = field(default_factory=time.time)
    # Notes from the perception layer for the model (e.g. "window position estimated").
    notes: List[str] = field(default_factory=list)
    frame_id: int = 0
    window_id: object = None
    window_frame: Optional[Rect] = None

    @property
    def focused_element(self) -> Optional[UIElementInfo]:
        for e in self.elements:
            if e.focused:
                return e
        return None

    def without_screenshot(self) -> "ScreenObservation":
        from dataclasses import replace
        return replace(self, screenshot_jpeg=None)


# MARK: Formatting

_ROLE_NAMES = {
    "AXButton": "button", "AXTextField": "field", "AXTextArea": "textarea", "AXSecureTextField": "password",
    "AXCheckBox": "checkbox", "AXRadioButton": "radio", "AXPopUpButton": "popup", "AXComboBox": "combobox",
    "AXMenuButton": "menubutton", "AXLink": "link", "AXMenuItem": "menuitem", "AXMenuBarItem": "menu",
    "AXStaticText": "text", "AXHeading": "heading", "AXImage": "image", "AXSlider": "slider",
    "AXIncrementor": "stepper", "AXStepper": "stepper", "AXCell": "cell", "AXRow": "row", "AXOutlineRow": "row",
    "AXDisclosureTriangle": "disclosure", "AXTab": "tab", "AXTabGroup": "tabs", "AXColorWell": "color",
    "AXDateField": "date", "AXSwitch": "switch", "AXToolbar": "toolbar", "AXGroup": "group", "AXList": "list",
    "AXTable": "table", "AXScrollArea": "scroll", "AXWebArea": "webpage", "AXSheet": "sheet", "AXDialog": "dialog",
    "AXWindow": "window", "AXSpinButton": "spinner", "AXTreeItem": "treeitem", "AXListItem": "listitem",
    "AXProgressIndicator": "progress", "AXToggle": "toggle",
}

_SUBROLE_NAMES = {
    "AXSearchField": "search", "AXSecureTextField": "password", "AXTabButton": "tab",
    "AXCloseButton": "close-button", "AXMinimizeButton": "minimize-button", "AXFullScreenButton": "zoom-button",
    "AXZoomButton": "zoom-button",
}


def role_name(role: str, subrole: Optional[str] = None) -> str:
    if subrole in _SUBROLE_NAMES:
        return _SUBROLE_NAMES[subrole]  # type: ignore[index]
    if role in _ROLE_NAMES:
        return _ROLE_NAMES[role]
    trimmed = role[2:] if role.startswith("AX") else role
    return clean(trimmed.lower(), 40)


def _starts_tag(ch: Optional[str]) -> bool:
    return ch is not None and (ch in "/!?" or ch.isalpha())


def clean(s: str, limit: int) -> str:
    """Makes screen text safe to quote on one line: line breaks, control characters and runs of spaces
    become one space, `"` becomes `'`, and a `<` that could open a tag becomes `‹`, so on-screen text can
    never look like the end of the `<screen>` block or a `<user>` message. Invisible format characters
    (zero-width space, joiners, direction marks) are dropped. Truncated to `limit` characters."""
    out: List[str] = []
    pending_space = False
    n = len(s)
    for i, ch in enumerate(s):
        cat = unicodedata.category(ch)
        if cat in ("Cc", "Zl", "Zp", "Zs"):
            pending_space = bool(out)
            continue
        if cat == "Cf":
            continue
        if pending_space:
            out.append(" ")
            pending_space = False
        if ch == '"':
            out.append("'")
        elif ch == "<" and _starts_tag(s[i + 1] if i + 1 < n else None):
            out.append("‹")
        else:
            out.append(ch)
    t = "".join(out)
    if len(t) > limit:
        t = t[: limit - 1] + "…"
    return t


_TOGGLE_ROLES = {"AXCheckBox", "AXRadioButton", "AXSwitch", "AXToggle"}


def element_line(e: UIElementInfo, canvas: Canvas, show_layer: bool = True) -> str:
    """One element line, e.g. `#7 field "Search" ="cats" @640,52 520x28 (focused)`."""
    s = f"#{e.id} {role_name(e.role, e.subrole)}"
    label = clean(e.label, 70)
    if label:
        s += f' "{label}"'
    if e.value is not None and not e.is_secure:
        vv = clean(e.value, 90)
        if e.role in _TOGGLE_ROLES:
            if vv == "1":
                s += " (on)"
            elif vv == "0":
                s += " (off)"
        elif vv and vv != label:
            s += f' ="{vv}"'
    c = canvas.rect_to_canvas(e.frame)
    s += f" @{int(round(c.mid_x))},{int(round(c.mid_y))}"
    if e.is_text_input or c.w >= 160 or c.h >= 80:
        s += f" {int(round(c.w))}x{int(round(c.h))}"
    if e.focused:
        s += " (focused)"
    if e.selected:
        s += " (selected)"
    if not e.enabled:
        s += " (disabled)"
    if show_layer and e.layer is not None and not (e.layer == ElementLayer.MENU and e.role == "AXMenuItem"):
        s += f" (in {e.layer.value})"
    return s


LAYER_HEADER_LIMIT = 120


def layer_headers(elements: Sequence[UIElementInfo]) -> List[str]:
    lines: List[str] = []
    seen: Set[str] = set()
    for e in elements:
        if e.layer is None or e.layer == ElementLayer.MENU or not e.dialog or e.dialog in seen:
            continue
        seen.add(e.dialog)
        lines.append(f'open {e.layer.value}: "{clean(e.dialog, LAYER_HEADER_LIMIT)}"')
        if len(lines) == 2:
            break
    return lines


def format_screen(obs: ScreenObservation, feedback: Sequence[str] = (), app_note: Optional[str] = None) -> str:
    """The full `<screen>` block."""
    out: List[str] = []
    out.append(f'<screen time="{time.strftime("%H:%M:%S", time.localtime(obs.timestamp))}.{int(obs.timestamp * 1000) % 1000:03d}" frame="{obs.frame_id}">')
    header = f"app: {clean(obs.app_name, 60)}"
    if obs.window_title:
        header += f'  window: "{clean(obs.window_title, 80)}"'
    out.append(header)
    if app_note:
        out.append("app notes: " + clean(app_note, 300))
    cx, cy = obs.canvas.to_canvas(*obs.cursor)
    out.append(f"canvas: {obs.canvas.width}x{obs.canvas.height}  cursor: {int(round(cx))},{int(round(cy))}")
    if obs.screenshot_jpeg is not None:
        out.append("screenshot: attached (same coordinate space as the canvas)")
    for note in obs.notes[:3]:
        out.append("note: " + clean(note, 200))
    if not obs.accessibility_available:
        out.append("elements: unavailable (accessibility is off or the app exposes nothing) — use screenshot coordinates")
    else:
        menu = [e for e in obs.elements if e.is_menu_bar_item]
        if menu:
            out.append("menu: " + "  ".join(f"#{e.id} {clean(e.label, 24)}" for e in menu))
        rest = [e for e in obs.elements if not e.is_menu_bar_item]
        out.extend(layer_headers(rest))
        if not rest:
            out.append("elements: none found — use a screenshot (`look screenshot`) and click by coordinates")
        else:
            out.append("elements:")
            show_layer = any(e.layer is None for e in rest) or len({e.layer for e in rest}) > 1
            for e in rest:
                out.append(element_line(e, obs.canvas, show_layer))
            if obs.truncated:
                out.append("… (list truncated; scroll or take a screenshot to see more)")
    if obs.running_apps:
        out.append("running apps: " + ", ".join(clean(a, 60) for a in obs.running_apps[:30]))
    if feedback:
        out.append("results of your last commands:")
        for f in list(feedback)[-12:]:
            out.append("- " + clean(f, 200))
    out.append("</screen>")
    return "\n".join(out)


def fingerprint(obs: ScreenObservation) -> Optional[int]:
    """A hash of what an observation shows, to notice that commands changed nothing. None when the screen
    has too few elements and no image."""
    if not obs.accessibility_available or len(obs.elements) < 3:
        if obs.screenshot_jpeg:
            return int.from_bytes(hashlib.blake2b(obs.screenshot_jpeg, digest_size=8).digest(), "big")
        return None
    h = hashlib.blake2b(digest_size=8)

    def add(v: object) -> None:
        h.update(repr(v).encode("utf-8", "replace"))
        h.update(b"\x1f")

    add(obs.app_name)
    add(obs.window_title)
    for e in obs.elements:
        add(e.role)
        add(e.label)
        add(e.value)
        add(e.value_length)
        add(e.focused)
        add(e.selected)
        add(e.enabled)
        add(e.layer.value if e.layer else None)
        add(int(round(e.frame.x)))
        add(int(round(e.frame.y)))
        add(int(round(e.frame.w)))
        add(int(round(e.frame.h)))
    return int.from_bytes(h.digest(), "big", signed=True)


# MARK: Layers

def layer_for(role: str, subrole: Optional[str], is_focused_window: bool = True) -> Optional[ElementLayer]:
    layer: Optional[ElementLayer] = None
    if role == "AXMenu":
        layer = ElementLayer.MENU
    elif role == "AXPopover":
        layer = ElementLayer.POPOVER
    elif role == "AXSheet":
        layer = ElementLayer.SHEET
    elif role in ("AXDialog", "AXSystemDialog"):
        layer = ElementLayer.DIALOG
    elif subrole in ("AXDialog", "AXSystemDialog", "AXApplicationDialog", "AXApplicationAlertDialog"):
        layer = ElementLayer.DIALOG
    if layer == ElementLayer.DIALOG and role == "AXWindow" and not is_focused_window:
        return None
    return layer


DIALOG_TEXT_LIMIT = 200


def dialog_text(title: Optional[str], texts: Sequence[str], limit: int = DIALOG_TEXT_LIMIT) -> Optional[str]:
    parts: List[str] = []
    seen: Set[str] = set()
    length = 0
    for raw in [title or ""] + list(texts):
        text = " ".join(raw.split())
        if not text or text.lower() in seen:
            continue
        seen.add(text.lower())
        parts.append(text)
        length += len(text) + 1
        if length > limit:
            break
    if not parts:
        return None
    joined = " ".join(parts)
    if len(joined) > limit:
        joined = joined[: limit - 1] + "…"
    return joined


# MARK: Selection

class Tier(int, Enum):
    INTERACTIVE = 0
    STRUCTURE = 1
    TEXT = 2


@dataclass
class SelectionEntry:
    layered: bool
    focused: bool
    tier: Tier
    label: str
    frame: Rect


def choose_elements(entries: Sequence[SelectionEntry], budget: int, layer_budget: int,
                    max_texts: int) -> Tuple[List[int], bool]:
    """Picks which elements fit the element cap, in priority order: layer elements first, then the rest;
    within each, the focused element, then controls, then structure, then a limited number of texts.
    Returns (chosen indices in original order, truncated)."""
    chosen = [False] * len(entries)
    dedupe: Set[Tuple[str, int, int, int, int]] = set()
    state = {"texts": 0, "used": 0}
    passes = [
        lambda e: e.focused,
        lambda e: e.tier == Tier.INTERACTIVE,
        lambda e: e.tier == Tier.STRUCTURE,
        lambda e: e.tier == Tier.TEXT,
    ]

    def fill(limit: int, eligible) -> bool:
        for p in passes:
            for i, entry in enumerate(entries):
                if chosen[i] or not eligible(entry) or not p(entry):
                    continue
                if state["used"] >= limit:
                    return False
                if entry.tier == Tier.TEXT and not entry.focused and state["texts"] >= max_texts:
                    return False
                f = entry.frame
                key = (entry.label.lower(), int(round(f.x)), int(round(f.y)), int(round(f.w)), int(round(f.h)))
                if key in dedupe:
                    continue
                dedupe.add(key)
                chosen[i] = True
                state["used"] += 1
                if entry.tier == Tier.TEXT:
                    state["texts"] += 1
        return True

    budget = max(0, budget)
    fill(min(budget, max(0, layer_budget)), lambda e: e.layered)
    truncated = not fill(budget, lambda e: True)
    return [i for i in range(len(entries)) if chosen[i]], truncated


def reading_order(items: List, frame_of, tolerance: float = 8.0) -> List:
    """Top-to-bottom lines (centers within `tolerance` of the line's first element), left to right."""
    if len(items) <= 1:
        return list(items)
    by_y = sorted(items, key=lambda it: frame_of(it).mid_y)
    result: List = []
    line: List = []
    line_y = frame_of(by_y[0]).mid_y
    for it in by_y:
        if frame_of(it).mid_y - line_y > tolerance:
            result.extend(sorted(line, key=lambda x: frame_of(x).x))
            line = []
            line_y = frame_of(it).mid_y
        line.append(it)
    result.extend(sorted(line, key=lambda x: frame_of(x).x))
    return result


def needs_screenshot(policy: str, model_asked: bool, obs: ScreenObservation, sparse_threshold: int) -> bool:
    """Whether the message for `obs` should carry a screenshot. `auto`: when the model asked,
    accessibility is unavailable, or the element list (menu bar excluded) is sparser than the threshold."""
    if policy == "always":
        return True
    if policy == "never":
        return False
    if model_asked or not obs.accessibility_available:
        return True
    count = sum(0 if e.is_menu_bar_item else 1 for e in obs.elements)
    return count < sparse_threshold


def screenshot_up_front(policy: str, model_asked: bool) -> bool:
    if policy == "always":
        return True
    if policy == "never":
        return False
    return model_asked


__all__ = [n for n in dir() if not n.startswith("_")]
_ = Dict
