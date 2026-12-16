"""The action language's value types: targets, key combos, annotations and actions.

One line of the model's reply is exactly one `Action`. Everything here is immutable and hashable so
batches can be compared (to notice a batch that repeats without effect).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple, Union


# MARK: Targets

@dataclass(frozen=True)
class ElementTarget:
    """`#12`: element 12 from the most recent `<screen>` element list."""
    id: int

    @property
    def short(self) -> str:
        return f"#{self.id}"


@dataclass(frozen=True)
class PointTarget:
    """`640,412`: a point in canvas pixels."""
    x: float
    y: float

    @property
    def short(self) -> str:
        return f"{int(round(self.x))},{int(round(self.y))}"


Target = Union[ElementTarget, PointTarget]


class MouseButton(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    MIDDLE = "middle"


class KeyModifier(str, Enum):
    """Modifiers. `ctrl` is the primary shortcut modifier on Linux and Windows (the model's habitual
    `cmd` maps to it); `super` is the Windows / Super key."""
    CTRL = "ctrl"
    SHIFT = "shift"
    ALT = "alt"
    SUPER = "super"


_MOD_DISPLAY = {KeyModifier.CTRL: "Ctrl+", KeyModifier.SHIFT: "Shift+", KeyModifier.ALT: "Alt+",
                KeyModifier.SUPER: "Super+"}


@dataclass(frozen=True)
class KeyCombo:
    """One key press with modifiers, e.g. `ctrl+shift+t`, optionally repeated (`tab*3`)."""
    key: str
    modifiers: Tuple[KeyModifier, ...] = ()
    repeat: int = 1

    def __post_init__(self) -> None:
        if self.repeat < 1:
            object.__setattr__(self, "repeat", 1)

    @property
    def display_name(self) -> str:
        mods = "".join(_MOD_DISPLAY[m] for m in self.modifiers)
        key = self.key
        if key and len(key) > 1:
            key = key[:1].upper() + key[1:]
        elif key:
            key = key.upper() if key.isalpha() and self.modifiers else key
        base = mods + key if key else mods.rstrip("+")
        return f"{base}×{self.repeat}" if self.repeat > 1 else base


# MARK: Annotations

class AnnotationKind(str, Enum):
    CIRCLE = "circle"
    ARROW = "arrow"
    BOX = "box"
    HIGHLIGHT = "highlight"
    NOTE = "note"
    PATH = "path"


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    w: float
    h: float

    @property
    def min_x(self) -> float:
        return self.x

    @property
    def min_y(self) -> float:
        return self.y

    @property
    def max_x(self) -> float:
        return self.x + self.w

    @property
    def max_y(self) -> float:
        return self.y + self.h

    @property
    def mid_x(self) -> float:
        return self.x + self.w / 2

    @property
    def mid_y(self) -> float:
        return self.y + self.h / 2

    @property
    def center(self) -> Tuple[float, float]:
        return (self.mid_x, self.mid_y)

    def standardized(self) -> "Rect":
        x, w = (self.x + self.w, -self.w) if self.w < 0 else (self.x, self.w)
        y, h = (self.y + self.h, -self.h) if self.h < 0 else (self.y, self.h)
        return Rect(x, y, w, h)

    def contains(self, px: float, py: float) -> bool:
        return self.x <= px < self.x + self.w and self.y <= py < self.y + self.h

    def intersection(self, other: "Rect") -> Optional["Rect"]:
        x1 = max(self.x, other.x)
        y1 = max(self.y, other.y)
        x2 = min(self.max_x, other.max_x)
        y2 = min(self.max_y, other.max_y)
        if x2 <= x1 or y2 <= y1:
            return None
        return Rect(x1, y1, x2 - x1, y2 - y1)

    def offset(self, dx: float, dy: float) -> "Rect":
        return Rect(self.x + dx, self.y + dy, self.w, self.h)

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)


ZERO_RECT = Rect(0, 0, 0, 0)


@dataclass(frozen=True)
class Annotation:
    """An on-screen drawing the agent uses to point things out to the user."""
    kind: AnnotationKind
    target: Optional[Target] = None
    rect: Optional[Rect] = None
    points: Tuple[Tuple[float, float], ...] = ()
    label: Optional[str] = None
    color: Optional[str] = None


# MARK: Actions

def truncated_for_display(s: str, limit: int) -> str:
    flat = s.replace("\n", " ⏎ ")
    if len(flat) <= limit:
        return flat
    return flat[: limit - 1] + "…"


class Action:
    """Base class. Subclasses are frozen dataclasses."""

    @property
    def is_control(self) -> bool:
        return isinstance(self, (Look, Done))

    @property
    def touches_ui(self) -> bool:
        return isinstance(self, (Click, Move, Drag, Scroll, Type, Set, Key, Open))

    @property
    def short_description(self) -> str:  # pragma: no cover - overridden
        return type(self).__name__


@dataclass(frozen=True)
class Click(Action):
    target: Target
    button: MouseButton = MouseButton.LEFT
    count: int = 1
    modifiers: Tuple[KeyModifier, ...] = ()

    @property
    def short_description(self) -> str:
        verb = "Double-click" if self.count == 2 else "Triple-click" if self.count >= 3 else "Click"
        if self.button == MouseButton.RIGHT:
            verb = "Right-click"
        elif self.button == MouseButton.MIDDLE:
            verb = "Middle-click"
        m = "" if not self.modifiers else " with " + KeyCombo("", self.modifiers).display_name
        return f"{verb} {self.target.short}{m}"


@dataclass(frozen=True)
class Move(Action):
    target: Target

    @property
    def short_description(self) -> str:
        return f"Move to {self.target.short}"


@dataclass(frozen=True)
class Drag(Action):
    start: Target
    end: Target

    @property
    def short_description(self) -> str:
        return f"Drag {self.start.short} → {self.end.short}"


@dataclass(frozen=True)
class Scroll(Action):
    """Scroll by lines. `dy > 0` scrolls down (reveals content below), `dx > 0` scrolls right.
    With no target, scrolls wherever the pointer is."""
    target: Optional[Target]
    dx: int = 0
    dy: int = 0

    @property
    def short_description(self) -> str:
        direction = "down" if self.dy > 0 else "up" if self.dy < 0 else "right" if self.dx > 0 else "left"
        amount = max(abs(self.dx), abs(self.dy))
        at = f" at {self.target.short}" if self.target is not None else ""
        return f"Scroll {direction} {amount}{at}"


@dataclass(frozen=True)
class Type(Action):
    text: str

    @property
    def short_description(self) -> str:
        return f"Type “{truncated_for_display(self.text, 40)}”"


@dataclass(frozen=True)
class Set(Action):
    target: Target
    text: str

    @property
    def short_description(self) -> str:
        return f"Set {self.target.short} to “{truncated_for_display(self.text, 32)}”"


@dataclass(frozen=True)
class Key(Action):
    combos: Tuple[KeyCombo, ...]

    @property
    def short_description(self) -> str:
        return "Press " + " ".join(c.display_name for c in self.combos)


@dataclass(frozen=True)
class Open(Action):
    target: str

    @property
    def short_description(self) -> str:
        return f"Open {truncated_for_display(self.target, 48)}"


@dataclass(frozen=True)
class Wait(Action):
    milliseconds: int

    @property
    def short_description(self) -> str:
        return f"Wait {self.milliseconds} ms"


@dataclass(frozen=True)
class Look(Action):
    screenshot: bool = False

    @property
    def short_description(self) -> str:
        return "Take a screenshot" if self.screenshot else "Look at the screen"


@dataclass(frozen=True)
class Say(Action):
    text: str

    @property
    def short_description(self) -> str:
        return truncated_for_display(self.text, 60)


@dataclass(frozen=True)
class Annotate(Action):
    annotation: Annotation

    @property
    def short_description(self) -> str:
        label = self.annotation.label
        suffix = f" “{truncated_for_display(label, 30)}”" if label else ""
        return f"Draw {self.annotation.kind.value}{suffix}"


@dataclass(frozen=True)
class ClearAnnotations(Action):
    @property
    def short_description(self) -> str:
        return "Clear drawings"


@dataclass(frozen=True)
class Confirm(Action):
    message: str

    @property
    def short_description(self) -> str:
        return f"Confirm: {truncated_for_display(self.message, 60)}"


@dataclass(frozen=True)
class Done(Action):
    @property
    def short_description(self) -> str:
        return "Done"


# MARK: Parse results

@dataclass(frozen=True)
class ParsedAction:
    action: Action


@dataclass(frozen=True)
class Prose:
    """Not a command: natural language the model wrote anyway. Shown to the user as text."""
    text: str


@dataclass(frozen=True)
class Invalid:
    """Looked like a command but could not be parsed. Reported back to the model."""
    line: str
    reason: str


ParseResult = Union[ParsedAction, Prose, Invalid]


__all__ = [
    "ElementTarget", "PointTarget", "Target", "MouseButton", "KeyModifier", "KeyCombo", "AnnotationKind",
    "Rect", "ZERO_RECT", "Annotation", "Action", "Click", "Move", "Drag", "Scroll", "Type", "Set", "Key", "Open",
    "Wait", "Look", "Say", "Annotate", "ClearAnnotations", "Confirm", "Done", "ParsedAction", "Prose", "Invalid",
    "ParseResult", "truncated_for_display", "field",
]
