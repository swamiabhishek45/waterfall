"""Runs the model's actions strictly in order on one worker task (a port of Freefall's ActionExecutor and
InputController).

- `enqueue` returns at once; a worker starts when the queue was idle.
- `drain()` waits until the queue is empty and nothing is in flight.
- `cancel_all()` drops the queue, cancels the in-flight action (input stops at its next step, without
  leaving keys or buttons pressed) and wakes every drainer.
- While `is_paused`, the worker waits before starting the next action.

Failures are reported to the delegate and as feedback. A failure of a command that touches the UI, or a
declined confirmation (explicit `confirm`, typing into a password field, a guarded shortcut such as
Ctrl+Q, opening a file or a non-web URL), drops the rest of the queue, and later actions are dropped too
until the agent loop has read the feedback (see `BatchDrop`).

Approvals are scoped: an approved `confirm` covers password checks in the next action only, and only when
it mentions a password; a password approval covers that field only; guarded shortcuts and risky `open`s
always ask with their own prompt, unless that same prompt was the last one approved.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple

from .core import instant
from .core.actions import (Action, Annotate, Annotation, ClearAnnotations, Click, Confirm, Done, Drag, ElementTarget,
                           Key, KeyCombo, KeyModifier, Look, MouseButton, Move, Open, PointTarget, Rect, Say, Scroll,
                           Set, Target, Type, Wait, truncated_for_display)
from .core.agent import ActionExecuting
from .core.checks import (BatchDrop, FocusRelation, address_bar_accepts, failure_drops_rest, keyboard_refusal_message,
                          set_focus_decide, set_preflight)
from .core.launch import web_url
from .core.observation import ScreenObservation, UIElementInfo, role_name
from .core.risk import (LiveKeyTarget, disabled_refusal, is_guarded_key, label_change_matters, live_key_question,
                        password_confirm_covers)
from .perception import PerceptionEngine, ResolvedElement
from .platform.base import Desktop, FocusInfo

log = logging.getLogger("waterfall.executor")

APPROVAL_WINDOW = 15.0
MAX_FEEDBACK_ITEMS = 20
MAX_WAIT_MS = 15_000
PASSWORD_PROMPT = "Type into a password field?"
UNKNOWN_FIELD_PROMPT = "Type into a field that may be a password field?"
POINT_ANNOTATION_RADIUS = 22

CLICK_SETTLE = 0.035
KEY_SETTLE = 0.015
TYPE_SETTLE = 0.010
FOCUS_SETTLE = 0.040
PASS_THROUGH_SETTLE = 0.015
FOCUS_POLL = 0.015
FOCUS_MOVE_TIMEOUT = 0.25
FOCUS_LAND_POLL = 0.025
FOCUS_LAND_TIMEOUT = 0.25
KEYBOARD_TARGET_POLL = 0.025
KEYBOARD_TARGET_TIMEOUT = 0.5
FRONTMOST_TIMEOUT = 3.0
FRONTMOST_POLL = 0.025
ENABLED_WAIT = 0.3
ENABLED_POLL = 0.03

PASTE_THRESHOLD = 400
SCROLL_CHUNK_LINES = 3
SCROLL_CHUNK_GAP = 0.012
CLICK_PAIR_GAP = 0.025
KEY_PRESS_GAP = 0.012
TYPING_GAP = 0.004
PASTE_RESTORE_DELAY = 0.6

GLIDE_SECONDS = {"instant": 0.0, "fast": 0.07, "balanced": 0.18, "deliberate": 0.45}

KEY_HOLD_LIFETIME = 30.0


class ExecutorHost:
    """What the executor needs from the UI. Called on the agent loop; implementations hand work to the
    UI thread themselves."""

    def move_agent_cursor(self, point: Tuple[float, float], duration: float) -> None: ...
    def show_click_ripple(self, point: Tuple[float, float]) -> None: ...
    def show_annotation(self, annotation: "ResolvedAnnotation") -> None: ...
    def clear_annotations(self) -> None: ...

    def resign_keyboard(self) -> bool:
        """Gives keyboard focus back to the app being controlled when a Waterfall window has it. True when
        it did (the caller waits a moment)."""
        return False

    def let_mouse_through(self, points: Sequence[Tuple[float, float]]) -> Any:
        """Makes Waterfall's windows at `points` let mouse events through; returns a token for
        `restore_mouse`, or None when nothing was in the way."""
        return None

    def restore_mouse(self, token: Any) -> None: ...


@dataclass
class ResolvedAnnotation:
    kind: str
    rect: Optional[Rect]
    points: List[Tuple[float, float]]
    label: Optional[str]
    color: Optional[str]  # "#RRGGBB" or None for the default


_COLORS = {
    "red": "#ff3b30", "orange": "#ff9500", "yellow": "#ffcc00", "green": "#34c759", "blue": "#007aff",
    "purple": "#af52de", "pink": "#ff2d55", "white": "#ffffff", "black": "#000000", "gray": "#8e8e93",
    "grey": "#8e8e93", "cyan": "#32ade6", "teal": "#30b0c7", "indigo": "#5856d6", "brown": "#a2845e",
    "mint": "#00c7be",
}


def color_named(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    name = raw.strip().lower()
    if not name:
        return None
    if name in _COLORS:
        return _COLORS[name]
    if not name.startswith("#"):
        return None
    h = name[1:]
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6 or any(c not in "0123456789abcdef" for c in h):
        return None
    return "#" + h


class _Failed(Exception):
    """Reported to the delegate and fed back to the model."""


class _Declined(Exception):
    """The user said no: feed back and drop the rest of the queue."""


class _Disabled(Exception):
    pass


@dataclass
class _Resolved:
    point: Tuple[float, float]
    element: Optional[ResolvedElement]


@dataclass
class _Field:
    """The keyboard focus at one moment. security: secure / not_secure / unknown."""
    ref: Any
    role: Optional[str]
    security: str
    info: Optional[FocusInfo] = None

    def same_element(self, other: "_Field") -> bool:
        return self.ref is not None and other.ref is not None and self.ref == other.ref


@dataclass
class _KeyHold:
    pid: Optional[int]
    name: str
    observation_stamp: Optional[float]
    generation: int
    set_at: float
    refused: bool = False

    def is_stale(self, stamp: Optional[float], generation: int, now: float) -> bool:
        return stamp != self.observation_stamp or generation != self.generation or now - self.set_at >= KEY_HOLD_LIFETIME


@dataclass
class _Guarded:
    modifiers: frozenset
    key: str
    file_manager_only: bool
    prompt: str


C, S, A, W = KeyModifier.CTRL, KeyModifier.SHIFT, KeyModifier.ALT, KeyModifier.SUPER
GUARDED_SHORTCUTS = [
    _Guarded(frozenset({C}), "q", False, "Quit {app} (Ctrl+Q)?"),
    _Guarded(frozenset({C, S}), "q", False, "Quit {app} (Ctrl+Shift+Q)?"),
    _Guarded(frozenset({A}), "f4", False, "Close {app} (Alt+F4)?"),
    _Guarded(frozenset({W}), "l", False, "Lock the screen (Super+L)?"),
    _Guarded(frozenset({C, A}), "delete", False, "Open the log-out dialog (Ctrl+Alt+Delete)?"),
    _Guarded(frozenset({C, A}), "forwarddelete", False, "Open the log-out dialog (Ctrl+Alt+Delete)?"),
    _Guarded(frozenset({C, A}), "l", False, "Lock the screen (Ctrl+Alt+L)?"),
    _Guarded(frozenset(), "forwarddelete", True, "Move the selected items to the Trash (Delete)?"),
    _Guarded(frozenset({C}), "delete", True, "Move the selected items to the Trash (Ctrl+Backspace)?"),
    _Guarded(frozenset({S}), "forwarddelete", True, "Permanently delete the selected items (Shift+Delete)?"),
]


def click_verb(button: MouseButton, count: int) -> str:
    if button == MouseButton.RIGHT:
        return "Right-click"
    if button == MouseButton.MIDDLE:
        return "Middle-click"
    if count == 2:
        return "Double-click"
    if count >= 3:
        return "Triple-click"
    return "Click"


def scroll_description(dx: int, dy: int) -> str:
    if dy != 0:
        return f"Scroll {'down' if dy > 0 else 'up'} {abs(dy)}"
    return f"Scroll {'right' if dx > 0 else 'left'} {abs(dx)}"


def focus_parts(text: str) -> List[str]:
    """Splits text after each run of Tabs and Returns: "user\\tpass\\n" → ["user\\t", "pass\\n"]."""
    parts: List[str] = []
    current = ""
    ends_with_key = False
    for ch in text:
        is_key = ch in "\t\n\r"
        if not is_key and ends_with_key:
            parts.append(current)
            current = ""
        current += ch
        ends_with_key = is_key
    if current:
        parts.append(current)
    return parts


def first_part(text: str) -> str:
    parts = focus_parts(text)
    return parts[0] if parts else text


def type_description(text: str, field: _Field) -> str:
    if field.security == "secure":
        return "Type into a password field"
    if field.security == "unknown":
        return "Type into the focused field"
    return f"Type “{truncated_for_display(text, 40)}”"


def point_text(x: float, y: float) -> str:
    return f"{int(round(x))},{int(round(y))}"


class ActionExecutor(ActionExecuting):
    def __init__(self, desktop: Desktop, perception: PerceptionEngine, host: Optional[ExecutorHost] = None,
                 mouse_speed: Callable[[], str] = lambda: "balanced"):
        self.desktop = desktop
        self.perception = perception
        self.host = host or ExecutorHost()
        self.mouse_speed = mouse_speed
        self.delegate = None
        self._paused = False
        self._pause_event: Optional[asyncio.Event] = None
        self._queue: List[Tuple[Action, Optional[ScreenObservation]]] = []
        self._frame = None
        self._serial = asyncio.Lock()
        self._retiring = set()
        self._worker: Optional[asyncio.Task] = None
        self._generation = 0
        self._idle: Optional[asyncio.Event] = None
        self._feedback: List[str] = []
        self._confirm_approved_at: Optional[float] = None
        self._confirm_covers_password = False
        self._action_is_confirmed = False
        self._approved_confirm_text: Optional[str] = None
        self._preceding_confirm: Optional[str] = None
        self._approved_password_fields: List[Tuple[Any, float]] = []
        self._last_exact_approval: Optional[Tuple[str, float]] = None
        self._batch_drop = BatchDrop()
        self.opened_app_pid: Optional[int] = None
        self._keyboard_hold: Optional[_KeyHold] = None
        self._io_pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="waterfall-input")
        self._held_buttons: List[str] = []
        self._held_mods: List[KeyModifier] = []
        self._held_keys: List[str] = []
        self._pending_clipboard_restore: Optional[Tuple[Optional[str], asyncio.Task]] = None

    # MARK: Pause

    @property
    def is_paused(self) -> bool:
        return self._paused

    @is_paused.setter
    def is_paused(self, value: bool) -> None:
        self._paused = value
        if not value and self._pause_event is not None:
            self._pause_event.set()

    # MARK: ActionExecuting

    def enqueue(self, action: Action) -> None:
        if action.is_control:
            return
        if self._batch_drop.is_dropping:
            self._batch_drop.drop(action)
            log.info("Dropped %s after a failed or declined command", type(action).__name__.lower())
            return
        self._queue.append((action, self.source_frame))
        self._start_worker()

    async def drain(self) -> None:
        while self._busy:
            if self._idle is None:
                self._idle = asyncio.Event()
            await self._idle.wait()

    def cancel_all(self) -> None:
        self._generation += 1
        self._queue.clear()
        if self._worker is not None:
            self._retiring.add(self._worker)
            self._worker.add_done_callback(self._retiring.discard)
            self._worker.cancel()
        self._worker = None
        self._batch_drop = BatchDrop()
        self._confirm_approved_at = None
        self._confirm_covers_password = False
        self._action_is_confirmed = False
        self._approved_confirm_text = None
        self._preceding_confirm = None
        self._approved_password_fields.clear()
        self._last_exact_approval = None
        self.opened_app_pid = None
        if self._pause_event is not None:
            self._pause_event.set()
        self._wake_drainers()

    def take_feedback(self) -> List[str]:
        items = list(self._feedback)
        note = self._batch_drop.take_note()
        if note:
            items.append(note)
        self._feedback.clear()
        self._keyboard_hold = None
        self.opened_app_pid = None
        self._confirm_approved_at = None
        self._confirm_covers_password = False
        self._approved_confirm_text = None
        self._preceding_confirm = None
        return items

    # MARK: Queue

    @property
    def _busy(self) -> bool:
        return self._worker is not None or bool(self._queue)

    def _start_worker(self) -> None:
        if self._worker is not None:
            return
        gen = self._generation
        self._worker = asyncio.get_running_loop().create_task(self._run_queue(gen))

    async def shutdown(self):
        self.cancel_all()
        await asyncio.gather(*self._retiring, return_exceptions=True)
        self.close()

    async def _run_queue(self, gen: int) -> None:
        async with self._serial:
            await self._consume(gen)

    async def _consume(self, gen: int) -> None:
        try:
            while gen == self._generation:
                if self._paused:
                    self._pause_event = asyncio.Event()
                    await self._pause_event.wait()
                    continue
                if not self._queue:
                    break
                action, self._frame = self._queue.pop(0)
                await self._perform(action, gen)
        except asyncio.CancelledError:
            pass
        finally:
            self._frame = None
            await self._release_held()
            if gen == self._generation:
                self._worker = None
                self._wake_drainers()

    def _wake_drainers(self) -> None:
        if self._idle is not None:
            self._idle.set()
            self._idle = None

    def _add_feedback(self, text: str) -> None:
        self._feedback.append(text)
        if len(self._feedback) > MAX_FEEDBACK_ITEMS:
            del self._feedback[: len(self._feedback) - MAX_FEEDBACK_ITEMS]

    # MARK: Performing

    async def _perform(self, action: Action, gen: int) -> None:
        if action.touches_ui:
            fresh = self._confirm_approved_at is not None and time.monotonic() - self._confirm_approved_at < APPROVAL_WINDOW
            self._action_is_confirmed = self._confirm_covers_password and fresh
            self._preceding_confirm = self._approved_confirm_text if fresh else None
            self._confirm_approved_at = None
            self._confirm_covers_password = False
            self._approved_confirm_text = None
        started = time.monotonic()
        outcome = "done"
        try:
            await self._execute(action, gen)
        except _Failed as e:
            outcome = "failed"
            if gen == self._generation:
                message = str(e)
                self._add_feedback(message)
                if failure_drops_rest(action):
                    self._batch_drop.start_failed(action.short_description, [a for a, _ in self._queue])
                    self._queue.clear()
                if self.delegate is not None:
                    self.delegate.executor_did_fail(action, message)
        except _Declined as e:
            outcome = "declined"
            if gen == self._generation:
                self._add_feedback(f"User declined: {e}")
                self._batch_drop.start_declined([a for a, _ in self._queue])
                self._queue.clear()
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            outcome = "failed"
            log.exception("action failed")
            if gen == self._generation:
                message = f"{type(action).__name__.lower()} failed: {e}"
                self._add_feedback(message)
                if failure_drops_rest(action):
                    self._batch_drop.start_failed(action.short_description, [a for a, _ in self._queue])
                    self._queue.clear()
                if self.delegate is not None:
                    self.delegate.executor_did_fail(action, message)
        log.debug("%s %s in %.1f ms", type(action).__name__.lower(), outcome, (time.monotonic() - started) * 1000)

    def _announce(self, action: Action, description: str) -> None:
        if self.delegate is not None:
            self.delegate.executor_will_perform(action, description)

    async def _execute(self, action: Action, gen: int) -> None:
        if self.restrict_window and action.touches_ui:
            if isinstance(action, Open) or not self._frame:
                raise _Failed("Opening apps and links is disabled in restricted window mode.")
            await self._guard_frame()
        if isinstance(action, Click):
            mods = ""
            if action.modifiers:
                mods = " with " + KeyCombo("", tuple(action.modifiers)).display_name.rstrip("+")
            self._announce(action, f"{click_verb(action.button, action.count)} {self._phrase(action.target)}{mods}")
            await self._click(await self._resolve_enabled(action.target), action.button, action.count,
                              tuple(action.modifiers))
        elif isinstance(action, Move):
            self._announce(action, f"Move to {self._phrase(action.target)}")
            point = (await self._resolve(action.target)).point

            async def body():
                await self._glide(point)
            await self._with_pass_through([point], body)
        elif isinstance(action, Drag):
            self._announce(action, f"Drag {self._phrase(action.start)} to {self._phrase(action.end)}")
            start = await self._resolve(action.start)
            end = await self._resolve(action.end)

            async def body():
                await self._glide(start.point)
                await self._recheck_element(start)
                await self._recheck_element(end)
                await self._guard_frame(start.point, end.point)
                duration = max(0.2, self._glide_base() * 1.5)
                self.host.move_agent_cursor(end.point, duration)
                await self._drag(start.point, end.point, duration)
                await asyncio.sleep(CLICK_SETTLE)
            await self._with_pass_through([start.point, end.point], body)
        elif isinstance(action, Scroll):
            where = f" in {self._phrase(action.target)}" if action.target is not None else ""
            self._announce(action, scroll_description(action.dx, action.dy) + where)
            point = (await self._resolve(action.target)).point if action.target is not None else None
            here = point or await self._io(self.desktop.pointer)

            async def body():
                if point is not None:
                    await self._glide(point)
                await self._guard_frame(here)
                await self._scroll(point, action.dx, action.dy)
            await self._with_pass_through([here], body)
        elif isinstance(action, Type):
            await self._prepare_keyboard()
            await self._ensure_keyboard_target()
            field = await self._focused_field()
            self._announce(action, type_description(first_part(action.text), field))
            await self._check_password_field(field, gen)
            await self._type_guarded(action.text, field, action, gen)
        elif isinstance(action, Set):
            await self._set(action.target, action.text, action, gen)
        elif isinstance(action, Key):
            self._announce(action, "Press " + " ".join(c.display_name for c in action.combos))
            unknown = [c.key for c in action.combos if not self._known_key(c.key)]
            if unknown:
                raise _Failed("unknown key " + ", ".join(f'"{k}"' for k in unknown))
            prompt = await self._guarded_shortcut_prompt(action.combos)
            if prompt:
                await self._require_exact_approval(prompt, gen)
            await self._prepare_keyboard()
            await self._ensure_keyboard_target()
            await self._press_checking_live_targets(list(action.combos), gen)
            await asyncio.sleep(KEY_SETTLE)
        elif isinstance(action, Open):
            await self._open(action, gen)
        elif isinstance(action, Wait):
            self._announce(action, action.short_description)
            await asyncio.sleep(min(max(action.milliseconds, 0), MAX_WAIT_MS) / 1000)
        elif isinstance(action, Say):
            self._announce(action, truncated_for_display(action.text, 60))
            if self.delegate is not None:
                self.delegate.executor_did_say(action.text)
        elif isinstance(action, Annotate):
            self._announce(action, action.short_description)
            self.host.show_annotation(await self._resolve_annotation(action.annotation))
        elif isinstance(action, ClearAnnotations):
            self._announce(action, action.short_description)
            self.host.clear_annotations()
        elif isinstance(action, Confirm):
            self._announce(action, action.short_description)
            await self._ask_user(action.message, gen)
            self._confirm_approved_at = time.monotonic()
            self._confirm_covers_password = password_confirm_covers(action.message)
            self._approved_confirm_text = action.message
            self._last_exact_approval = None
        elif isinstance(action, (Look, Done)):
            return

    # MARK: Low-level input (on one input thread, in order)

    async def _io(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self._io_pool, fn, *args)

    def _glide_base(self) -> float:
        return GLIDE_SECONDS.get(self.mouse_speed(), 0.18)

    async def _glide(self, point: Tuple[float, float]) -> None:
        if self.restrict_window:
            await self._guard_frame(point)
        start = await self._io(self.desktop.pointer)
        base = self._glide_base()
        distance = math.hypot(point[0] - start[0], point[1] - start[1])
        duration = 0.0 if base <= 0 or distance < 1 else base * min(1.0, max(0.4, distance / 600))
        self.host.move_agent_cursor(point, duration)
        await self._move_path(start, point, duration)

    async def _move_path(self, start, end, duration: float) -> None:
        if duration <= 0:
            await self._io(self.desktop.move, end[0], end[1])
            return
        steps = max(2, int(duration * 120))
        t0 = time.monotonic()
        for i in range(1, steps + 1):
            t = i / steps
            e = 1 - (1 - t) ** 3  # ease-out
            x = start[0] + (end[0] - start[0]) * e
            y = start[1] + (end[1] - start[1]) * e
            await self._io(self.desktop.move, x, y)
            target = t0 + duration * t
            delay = target - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
        await self._io(self.desktop.move, end[0], end[1])

    async def _press_mods(self, mods: Sequence[KeyModifier]) -> None:
        for m in mods:
            self._held_mods.append(m)
            await self._io(self.desktop.modifier, m, True)

    async def _release_mods(self) -> None:
        while self._held_mods:
            await self._io(self.desktop.modifier, self._held_mods[-1], False)
            self._held_mods.pop()

    async def _release_held(self) -> None:
        """Never leaves a button or key pressed after a cancellation."""
        for held, method in ((self._held_buttons, "button"), (self._held_keys, "key"),
                             (self._held_mods, "modifier")):
            while held:
                try:
                    await self._io(getattr(self.desktop, method), held[-1], False)
                except Exception:
                    log.warning("Could not release %s", method)
                held.pop()

    async def _click_at(self, point, button: MouseButton, count: int, modifiers: Tuple[KeyModifier, ...]) -> None:
        await self._io(self.desktop.move, point[0], point[1])
        await self._press_mods(modifiers)
        try:
            for n in range(min(max(count, 1), 5)):
                if n > 0:
                    await asyncio.sleep(CLICK_PAIR_GAP)
                self._held_buttons.append(button.value)
                await self._io(self.desktop.button, button.value, True)
                await self._io(self.desktop.button, button.value, False)
                self._held_buttons.remove(button.value)
        finally:
            await self._release_mods()

    async def _drag(self, start, end, duration: float) -> None:
        await self._io(self.desktop.move, start[0], start[1])
        self._held_buttons.append("left")
        await self._io(self.desktop.button, "left", True)
        try:
            await asyncio.sleep(0.05)
            await self._move_path(start, end, max(duration, 0.15))
            await asyncio.sleep(0.05)
        finally:
            await self._io(self.desktop.button, "left", False)
            self._held_buttons.remove("left")

    async def _scroll(self, point, dx: int, dy: int) -> None:
        rx, ry = max(-1000, min(1000, dx)), max(-1000, min(1000, dy))
        if rx == 0 and ry == 0:
            return
        if point is not None:
            await self._io(self.desktop.move, point[0], point[1])
            await asyncio.sleep(SCROLL_CHUNK_GAP)
        first = True
        while rx != 0 or ry != 0:
            if not first:
                await asyncio.sleep(SCROLL_CHUNK_GAP)
            first = False
            sx = max(-SCROLL_CHUNK_LINES, min(SCROLL_CHUNK_LINES, rx))
            sy = max(-SCROLL_CHUNK_LINES, min(SCROLL_CHUNK_LINES, ry))
            rx -= sx
            ry -= sy
            await self._io(self.desktop.scroll, sx, sy)

    def _known_key(self, key: str) -> bool:
        from .core.keys import CANONICAL_KEYS
        return key in CANONICAL_KEYS or len(key) == 1

    async def _press(self, combos: Sequence[KeyCombo]) -> None:
        for i, combo in enumerate(combos):
            for r in range(max(1, combo.repeat)):
                if i > 0 or r > 0:
                    await asyncio.sleep(KEY_PRESS_GAP)
                if self.restrict_window:
                    await self._guard_frame()
                await self._press_mods(combo.modifiers)
                try:
                    self._held_keys.append(combo.key)
                    await self._io(self.desktop.key, combo.key, True)
                    await self._io(self.desktop.key, combo.key, False)
                    self._held_keys.remove(combo.key)
                finally:
                    await self._release_mods()

    def _will_paste(self, text: str) -> bool:
        if len(text) > PASTE_THRESHOLD:
            return True
        try:
            return not all(self.desktop.can_type(ch) for ch in text if ch != "\r")
        except Exception:  # noqa: BLE001
            return False

    async def _type(self, text: str) -> None:
        if not text:
            return
        if self._will_paste(text):
            await self._paste(text)
            return
        for i, ch in enumerate(text):
            if ch == "\r":
                continue
            if i > 0:
                await asyncio.sleep(KEY_PRESS_GAP if ch in "\n\t" else TYPING_GAP)
            if self.restrict_window:
                await self._guard_frame()
            ok = await self._io(self.desktop.type_char, ch)
            if not ok:
                await self._paste(text[i:])
                return

    async def _paste(self, text: str) -> None:
        """Puts `text` on the clipboard, pastes it, and restores the user's clipboard text afterwards (unless
        something else changed the clipboard in the meantime)."""
        if self._pending_clipboard_restore is not None:
            original, task = self._pending_clipboard_restore
            task.cancel()
        else:
            original = await self._io(self.desktop.get_clipboard)
        self._pending_clipboard_restore = None
        if not await self._io(self.desktop.set_clipboard, text):
            raise _Failed("couldn't put the text on the clipboard to paste it (install wl-clipboard or xclip)")
        await asyncio.sleep(0.05)
        front = self.perception.last_window
        terminal = front is not None and instant.is_terminal(front.app_id)
        mods = (KeyModifier.CTRL, KeyModifier.SHIFT) if terminal else (KeyModifier.CTRL,)
        await self._press([KeyCombo("v", mods)])

        async def restore():
            await asyncio.sleep(PASTE_RESTORE_DELAY)
            try:
                current = await self._io(self.desktop.get_clipboard)
                if current == text and original is not None:
                    await self._io(self.desktop.set_clipboard, original)
            finally:
                self._pending_clipboard_restore = None

        task = asyncio.get_running_loop().create_task(restore())
        self._pending_clipboard_restore = (original, task)

    # MARK: Pointer actions

    async def _guard_frame(self, *points):
        frame = self._frame
        if not frame:
            return
        stale = _Failed(f"Target changed since frame {frame.frame_id}. Look again before acting.")
        if self.restrict_window and any(not frame.window_frame or not frame.window_frame.contains(*p)
                                        for p in points):
            raise _Failed("Target outside the starting window.")
        if points and frame.screenshot_jpeg and await self.perception.preview.changed(frame, points):
            raise stale
        if frame.pid or frame.window_id is not None:
            lookup = self.desktop.live_window if self.restrict_window else self.desktop.frontmost
            win = await self._io(lookup)
            if (not win or win.is_self or (frame.pid and frame.pid != win.pid)
                    or (frame.window_id is not None and frame.window_id != win.id)
                    or (frame.window_frame and frame.window_frame != win.frame)
                    or (frame.window_id is None and frame.window_title and win.title
                        and frame.window_title != win.title)):
                raise stale
        latest = self.perception.last_observation
        if frame.frame_id and (not latest or latest.frame_id != frame.frame_id):
            raise stale

    async def _recheck_element(self, target: _Resolved):
        el = target.element
        if el is not None and el.info.ref is not None:
            frame = await self._current_frame(el)
            if not frame or not frame.contains(*target.point):
                raise _Failed(f"#{el.info.id} moved during input. Look again.")
            await self._verify(el, el.info.id, require_enabled=True)

    async def _click(self, target: _Resolved, button: MouseButton, count: int, modifiers) -> None:
        async def body():
            await self._glide(target.point)
            await self._recheck_element(target)
            await self._guard_frame(target.point)
            el = target.element
            if (button == MouseButton.LEFT and count == 1 and not modifiers and el is not None and el.info.ref is not None
                    and (el.info.is_menu_bar_item or el.info.role in ("AXMenuItem", "AXMenuBarItem"))):
                if await self._io(self.desktop.press, el.info.ref):
                    self.host.show_click_ripple(target.point)
                    await asyncio.sleep(CLICK_SETTLE)
                    return
            await self._click_at(target.point, button, count, modifiers)
            self.host.show_click_ripple(target.point)
            await asyncio.sleep(CLICK_SETTLE)
        await self._with_pass_through([target.point], body)

    async def _with_pass_through(self, points, body) -> None:
        token = self.host.let_mouse_through(points)
        if token is None:
            await body()
            return
        try:
            await asyncio.sleep(PASS_THROUGH_SETTLE)
            await body()
            await asyncio.sleep(PASS_THROUGH_SETTLE)
        finally:
            self.host.restore_mouse(token)

    # MARK: set

    async def _set(self, target: Target, text: str, action: Action, gen: int) -> None:
        info = self._element_info(target)
        if isinstance(target, ElementTarget):
            refusal = set_preflight(info.role if info else None, target.id)
            if refusal:
                raise _Failed(refusal)
        known_secure = bool(info and info.is_secure)
        self._announce(action, f"Fill password field {self._phrase(target)}" if known_secure else
                       f"Set {self._phrase(target)} to “{truncated_for_display(first_part(text), 32)}”")
        resolved = await self._resolve_enabled(target)
        if known_secure:
            await self._check_password_field(_Field(resolved.element.info.ref if resolved.element else None, None,
                                                    "secure"), gen)
        if self.restrict_window:
            await self._guard_frame(resolved.point)
        field = None if known_secure else await self._focus_without_clicking(resolved)
        if field is None:
            async def body():
                await self._glide(resolved.point)
                await self._recheck_element(resolved)
                await self._guard_frame(resolved.point)
                await self._click_at(resolved.point, MouseButton.LEFT, 1, ())
                self.host.show_click_ripple(resolved.point)
                await asyncio.sleep(CLICK_SETTLE)
            await self._with_pass_through([resolved.point], body)
            await self._prepare_keyboard()
            field = await self._focus_after_click(resolved, target)
        await self._ensure_keyboard_target()
        if not known_secure:
            await self._check_password_field(field, gen)
        await self._prepare_keyboard()
        await self._press([KeyCombo("a", (KeyModifier.CTRL,))])
        await asyncio.sleep(KEY_SETTLE)
        if not text:
            await self._press([KeyCombo("delete")])
            await asyncio.sleep(KEY_SETTLE)
        else:
            await self._type_guarded(text, field, action, gen)

    async def _focus_without_clicking(self, resolved: _Resolved) -> Optional[_Field]:
        el = resolved.element
        if el is None or el.info.ref is None:
            return None
        front = self.perception.last_window
        try:
            front_now = await self._io(self.desktop.frontmost)
        except Exception:  # noqa: BLE001
            front_now = None
        if front_now is None or front_now.is_self or (el.pid and front_now.pid and front_now.pid != el.pid):
            return None
        if front is not None and front.pid and el.pid and front.pid != el.pid:
            return None
        await self._prepare_keyboard()
        if not await self._io(self.desktop.focus_element, el.info.ref):
            return None
        field = await self._focused_field()
        relation = await self._relation(field, el.info.ref)
        from .core.checks import focus_landed
        return field if focus_landed(field.role, relation) else None

    async def _focus_after_click(self, resolved: _Resolved, target: Target) -> _Field:
        ref = resolved.element.info.ref if resolved.element else None
        name = f"#{target.id}" if isinstance(target, ElementTarget) else point_text(target.x, target.y)
        deadline = time.monotonic() + FOCUS_LAND_TIMEOUT
        while True:
            passed = time.monotonic() >= deadline
            field = await self._focused_field()
            relation = FocusRelation.UNKNOWN
            if ref is not None:
                relation = await self._relation(field, ref)
            verdict, message = set_focus_decide(ref is not None, field.role, relation, passed, name)
            if verdict == "proceed":
                return field
            if verdict == "wait":
                await asyncio.sleep(FOCUS_LAND_POLL)
                continue
            raise _Failed(message or f"{name} did not take keyboard focus")

    async def _relation(self, field: _Field, target_ref: Any) -> FocusRelation:
        if field.ref is None:
            return FocusRelation.UNKNOWN
        if field.ref == target_ref:
            return FocusRelation.SAME
        if field.info is not None and target_ref in (field.info.ancestors or []):
            return FocusRelation.INSIDE
        target_ancestors = await self._io(self.desktop.ancestors, target_ref)
        if target_ancestors is None:
            return FocusRelation.UNKNOWN
        if field.ref in target_ancestors:
            return FocusRelation.AROUND
        return FocusRelation.DIFFERENT

    # MARK: Keyboard

    async def _focused_field(self) -> _Field:
        """The keyboard focus and whether it is a password field. A focus that can't be read is
        `unknown`, never "not secure". Focus inside Waterfall counts as not secure."""
        win = self.perception.last_window
        try:
            front = await self._io(self.desktop.frontmost)
        except Exception:  # noqa: BLE001
            front = None
        if front is not None and front.is_self:
            return _Field(None, None, "not_secure")
        target = front or win
        for attempt in range(2):
            try:
                info: Optional[FocusInfo] = await self._io(self.desktop.focused, target)
            except Exception:  # noqa: BLE001
                info = None
                if attempt == 0:
                    continue
            if info is None:
                break
            secure = info.role == "AXSecureTextField"
            return _Field(info.ref, info.role, "secure" if secure else "not_secure", info)
        a11y = await self._io(self.desktop.accessibility_available)
        if not a11y:
            return _Field(None, None, "unknown")
        # Nothing focused in an app that answers: no field to type a password into.
        return _Field(None, None, "not_secure")

    async def _prepare_keyboard(self) -> None:
        if self.host.resign_keyboard():
            await asyncio.sleep(FOCUS_SETTLE)

    def _active_hold(self) -> Optional[_KeyHold]:
        hold = self._keyboard_hold
        if hold is None:
            return None
        stamp = self.perception.last_observation.timestamp if self.perception.last_observation else None
        if hold.is_stale(stamp, self._generation, time.monotonic()):
            self._keyboard_hold = None
            return None
        return hold

    async def _ensure_keyboard_target(self) -> None:
        hold = self._active_hold()
        if hold is None:
            return
        deadline = time.monotonic() + (0 if hold.refused else KEYBOARD_TARGET_TIMEOUT)
        while True:
            try:
                front = await self._io(self.desktop.frontmost)
            except Exception:  # noqa: BLE001
                front = None
            if front is not None and not front.is_self and self._matches(front, hold.pid, hold.name):
                self._keyboard_hold = None
                return
            if time.monotonic() >= deadline:
                hold.refused = True
                raise _Failed(keyboard_refusal_message(front.app_name if front else None, hold.name))
            await asyncio.sleep(KEYBOARD_TARGET_POLL)

    @staticmethod
    def _matches(win, pid: Optional[int], name: Optional[str]) -> bool:
        if pid and win.pid == pid:
            return True
        from .core.launch import normalize
        want = normalize(name or "")
        return bool(want) and want in (normalize(win.app_name or ""), normalize(win.app_id or ""))

    async def _type_guarded(self, text: str, first_field: _Field, action: Action, gen: int) -> None:
        pastes = self._will_paste(text)
        parts = [text] if pastes else focus_parts(text)
        field = first_field
        for index, part in enumerate(parts):
            if index > 0:
                field = await self._focused_field_after(parts[index - 1], field)
                self._announce(action, type_description(part, field))
                await self._check_password_field(field, gen)
            await self._prepare_keyboard()
            newline = next((i for i, ch in enumerate(part) if ch in "\n\r"), None) if not pastes else None
            if newline is not None:
                before = part[:newline]
                if before:
                    await self._type(before)
                    await asyncio.sleep(KEY_SETTLE)
                    await self._prepare_keyboard()
                await self._check_live_key_target("return", gen)
                await self._type(part[newline:])
            else:
                await self._type(part)
        await asyncio.sleep(TYPE_SETTLE)

    async def _focused_field_after(self, part: str, previous: _Field) -> _Field:
        role = previous.role
        may_move = role != "AXTextArea" and ("\t" in part or role in ("AXTextField", "AXComboBox", "AXSecureTextField"))
        if not may_move:
            return await self._focused_field()
        deadline = time.monotonic() + FOCUS_MOVE_TIMEOUT
        while True:
            await asyncio.sleep(FOCUS_POLL)
            field = await self._focused_field()
            if not field.same_element(previous) or time.monotonic() >= deadline:
                return field

    async def _press_checking_live_targets(self, combos: List[KeyCombo], gen: int) -> None:
        pending: List[KeyCombo] = []
        for combo in combos:
            if is_guarded_key(combo):
                if pending:
                    await self._press(pending)
                    pending = []
                    await asyncio.sleep(KEY_SETTLE)
                await self._check_live_key_target(combo.key, gen)
            pending.append(combo)
        await self._press(pending)

    async def _key_target(self) -> Optional[LiveKeyTarget]:
        field = await self._focused_field()
        if field.info is None:
            return None
        obs = self.perception.last_observation
        focused_info = None
        container_text = None
        default_button = None
        if obs is not None:
            for e in obs.elements:
                if e.ref is not None and e.ref == field.ref:
                    focused_info = e
                    container_text = e.dialog
                    break
        if focused_info is None:
            focused_info = UIElementInfo(0, field.role or "AXGroup", field.info.name or "", Rect(0, 0, 0, 0))
        # The default button the observation saw in the same window or dialog, read live for its label.
        for rid, res in list(self.perception._resolved.items()):  # noqa: SLF001
            raw = res.raw
            if not raw.is_default or raw.role != "AXButton":
                continue
            if container_text is not None and res.info.dialog != container_text:
                continue
            try:
                live = await self._io(self.desktop.element_state, raw.ref)
            except Exception:  # noqa: BLE001
                live = None
            if live is None:
                continue
            default_button = UIElementInfo(rid, "AXButton", live.name or res.info.label, res.info.frame,
                                           enabled=live.enabled, dialog=res.info.dialog)
            break
        return LiveKeyTarget(focused_info, default_button, container_text)

    async def _check_live_key_target(self, key: str, gen: int) -> None:
        target = await self._key_target()
        if target is None:
            return
        win = self.perception.last_window
        app_name = (win.app_name if win else None) or "the app"
        question = live_key_question(key, target, app_name)
        if question is None:
            return
        if self._preceding_confirm and question.is_covered_by(self._preceding_confirm):
            return
        last = self._last_exact_approval
        if last is not None and time.monotonic() - last[1] < APPROVAL_WINDOW and question.is_covered_by(last[0]):
            self._last_exact_approval = None
            return
        await self._ask_user(question.text, gen)
        self._last_exact_approval = None
        await self._prepare_keyboard()

    async def _guarded_shortcut_prompt(self, combos: Sequence[KeyCombo]) -> Optional[str]:
        try:
            front = await self._io(self.desktop.frontmost)
        except Exception:  # noqa: BLE001
            front = None
        if front is not None and front.is_self:
            front = self.perception.last_window
        in_file_manager = front is not None and instant.normalize_app_id(front.app_id) in instant.FILE_MANAGER_IDS
        app = (front.app_name if front else None) or "the app"
        for combo in combos:
            mods = frozenset(combo.modifiers)
            for g in GUARDED_SHORTCUTS:
                if g.key == combo.key and g.modifiers == mods and (not g.file_manager_only or in_file_manager):
                    return g.prompt.replace("{app}", app)
        return None

    # MARK: open

    async def _open(self, action: Open, gen: int) -> None:
        target = action.target
        self._announce(action, f"Open {truncated_for_display(target, 48)}")
        url = web_url(target)
        if url is not None and self._active_hold() is None:
            browser = await self._frontmost_browser()
            if browser is not None:
                if await self._open_in_current_tab(url, browser):
                    self._add_feedback(f"opened {truncated_for_display(url, 80)} in the current {browser.app_name} tab")
                    return
                res = await self._io(self.desktop.resolve_open, url)
                result = await self._io(self.desktop.open_resolved, res, url)
                if not result.ok:
                    raise _Failed(result.message)
                await self._adopt_open_result(result, "the address bar didn't take focus, so it opened in a new tab",
                                              gen)
                return
        try:
            res = await self._io(self.desktop.resolve_open, target)
        except Exception as e:  # noqa: BLE001
            raise _Failed(f"couldn't open {truncated_for_display(target, 60)}: {e}")
        if res.approval:
            await self._require_exact_approval(res.approval, gen)
        result = await self._io(self.desktop.open_resolved, res, target)
        if not result.ok:
            raise _Failed(result.message)
        await self._adopt_open_result(result, None, gen)

    async def _frontmost_browser(self):
        try:
            front = await self._io(self.desktop.frontmost)
        except Exception:  # noqa: BLE001
            return None
        if front is None or front.is_self:
            front = self.perception.last_window
        if front is None or not instant.is_browser(front.app_id or front.app_name):
            return None
        return front

    async def _open_in_current_tab(self, url: str, browser) -> bool:
        await self._prepare_keyboard()
        await self._press([KeyCombo("l", (KeyModifier.CTRL,))])
        await asyncio.sleep(KEY_SETTLE)
        deadline = time.monotonic() + FOCUS_LAND_TIMEOUT
        while True:
            if await self._is_address_bar_focused(browser.pid):
                break
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(FOCUS_LAND_POLL)
        await self._type(url)
        await self._press([KeyCombo("return")])
        await asyncio.sleep(KEY_SETTLE)
        return True

    async def _is_address_bar_focused(self, browser_pid: int) -> bool:
        field = await self._focused_field()
        if field.info is None or field.ref is None:
            return False
        pid_matches = not browser_pid or not field.info.pid or field.info.pid == browser_pid
        if field.role not in ("AXTextField", "AXComboBox"):
            return False
        roles = field.info.ancestor_roles
        in_web = None if roles is None else ("AXWebArea" in roles)
        return address_bar_accepts(field.role, in_web, pid_matches)

    async def _adopt_open_result(self, result, note: Optional[str], gen: int) -> None:
        message = result.message
        if note:
            message += f" ({note})"
        self.opened_app_pid = result.pid
        in_front = await self._wait_until_frontmost(result.pid, result.app_name)
        if not in_front and (result.pid or result.app_name):
            stamp = self.perception.last_observation.timestamp if self.perception.last_observation else None
            name = result.app_name or "the app that opened it"
            self._keyboard_hold = _KeyHold(result.pid, name, stamp, gen, time.monotonic())
            message += ", but it is not in front yet; keys wait for it and are refused if another app stays in front"
        else:
            self._keyboard_hold = None
        self._add_feedback(message)

    async def _wait_until_frontmost(self, pid: Optional[int], name: Optional[str]) -> bool:
        if not pid and not name:
            return True
        deadline = time.monotonic() + FRONTMOST_TIMEOUT
        nudged_at = time.monotonic() + 0.4
        while True:
            try:
                front = await self._io(self.desktop.frontmost)
            except Exception:  # noqa: BLE001
                front = None
            if front is not None and not front.is_self and self._matches(front, pid, name):
                return True
            now = time.monotonic()
            if now >= nudged_at:
                nudged_at = now + 0.8
                try:
                    await self._io(self.desktop.bring_forward, pid, name)
                except Exception:  # noqa: BLE001
                    pass
            if now >= deadline:
                return False
            await asyncio.sleep(FRONTMOST_POLL if now - deadline < -2.5 else 0.1)

    # MARK: Targets

    async def _resolve_enabled(self, target: Target) -> _Resolved:
        deadline = time.monotonic() + ENABLED_WAIT
        refusal = None
        while True:
            try:
                return await self._resolve(target, require_enabled=True)
            except _Disabled as d:
                refusal = str(d)
            if time.monotonic() >= deadline:
                raise _Failed(refusal or "the target is disabled; look again")
            await asyncio.sleep(ENABLED_POLL)

    async def _resolve(self, target: Target, require_enabled: bool = False) -> _Resolved:
        if isinstance(target, ElementTarget):
            el = self.perception.resolve(target.id)
            if el is None:
                raise _Failed(f"#{target.id} is no longer on screen; look again")
            frame = await self._current_frame(el)
            if frame is None:
                raise _Failed(f"#{target.id} is no longer on screen; look again")
            point = await self._on_screen_point(frame)
            if point is None:
                raise _Failed(f"#{target.id} is off screen; scroll it into view or look again")
            await self._verify(el, target.id, require_enabled)
            return _Resolved(point, el)
        canvas = self.perception.current_canvas
        x, y = canvas.to_screen(target.x, target.y)
        display = await self._io(self.desktop.primary_display)
        if not (display.x - 1 <= x <= display.x + display.w + 1 and display.y - 1 <= y <= display.y + display.h + 1):
            raise _Failed(f"{point_text(target.x, target.y)} is outside the screen")
        return _Resolved((x, y), None)

    async def _verify(self, el: ResolvedElement, element_id: int, require_enabled: bool) -> None:
        if el.info.ref is None:
            return
        live = getattr(el, "_live", None)
        if live is None:
            return
        if require_enabled:
            refusal = disabled_refusal(live.role or el.info.role, live.enabled, element_id, live.name or el.info.label)
            if refusal:
                raise _Disabled(refusal)
        live_role = live.role
        if live_role == "AXMenu" and el.info.role == "AXMenuBarItem":
            live_role = "AXMenuBarItem"
        if el.info.role == "AXSecureTextField" and live_role in ("AXTextField",):
            live_role = "AXSecureTextField"
        if live_role and el.info.role and live_role != el.info.role and live_role != el.raw.role:
            raise _Failed(f"#{element_id} changed since you looked (it is now a different kind of element); look again")
        if live.name and el.info.label and label_change_matters(el.info.role, el.info.label, live.name):
            raise _Failed(f"#{element_id} changed from “{truncated_for_display(el.info.label, 30)}” to "
                          f"“{truncated_for_display(live.name, 30)}”; look again")

    async def _current_frame(self, el: ResolvedElement) -> Optional[Rect]:
        frame = el.info.frame
        el._live = None  # type: ignore[attr-defined]
        if el.info.ref is not None:
            try:
                live = await self._io(self.desktop.element_state, el.info.ref)
            except Exception:  # noqa: BLE001
                live = "unavailable"
            if live is None:
                return None
            if live != "unavailable":
                el._live = live  # type: ignore[attr-defined]
                f = live.frame
                if f.w > 0 and f.h > 0:
                    # Keep the visible part when the observation clipped it to the window.
                    clipped = f.intersection(el.info.frame) if el.raw.frame != el.info.frame else None
                    frame = clipped or f
        return frame if frame.w > 0 and frame.h > 0 else None

    async def _on_screen_point(self, frame: Rect) -> Optional[Tuple[float, float]]:
        display = await self._io(self.desktop.primary_display)
        cx, cy = frame.mid_x, frame.mid_y
        if display.contains(cx, cy):
            return (cx, cy)
        visible = frame.intersection(display)
        if visible is None or visible.w < 1 or visible.h < 1:
            return None
        return (visible.mid_x, visible.mid_y)

    def _element_info(self, target: Target) -> Optional[UIElementInfo]:
        if not isinstance(target, ElementTarget):
            return None
        el = self.perception.resolve(target.id)
        return el.info if el else None

    def _phrase(self, target: Target) -> str:
        if isinstance(target, ElementTarget):
            el = self.perception.resolve(target.id)
            if el is None:
                return f"#{target.id}"
            label = el.info.label.strip()
            if label:
                return f"“{truncated_for_display(label, 32)}”"
            return f"{role_name(el.info.role, el.info.subrole)} #{target.id}"
        return point_text(target.x, target.y)

    # MARK: Annotations

    async def _resolve_annotation(self, a: Annotation) -> ResolvedAnnotation:
        canvas = self.perception.current_canvas
        rect = None
        if a.rect is not None:
            rect = canvas.rect_to_screen(a.rect.standardized())
        elif a.target is not None:
            if isinstance(a.target, ElementTarget):
                el = self.perception.resolve(a.target.id)
                frame = await self._current_frame(el) if el else None
                if frame is None:
                    raise _Failed(f"#{a.target.id} is no longer on screen; look again")
                rect = frame
            elif isinstance(a.target, PointTarget):
                x, y = canvas.to_screen(a.target.x, a.target.y)
                r = POINT_ANNOTATION_RADIUS
                rect = Rect(x - r, y - r, 2 * r, 2 * r)
        return ResolvedAnnotation(a.kind.value, rect, [canvas.to_screen(px, py) for px, py in a.points], a.label,
                                  color_named(a.color))

    # MARK: Confirmation

    async def _check_password_field(self, field: _Field, gen: int) -> None:
        if field.security == "not_secure":
            return
        if field.security == "secure":
            if self._action_is_confirmed or self._is_approved_password_field(field.ref):
                return
            prompt = PASSWORD_PROMPT
        else:
            if self._action_is_confirmed:
                return
            prompt = UNKNOWN_FIELD_PROMPT
        await self._ask_user(prompt, gen)
        self._last_exact_approval = None
        if field.security == "secure" and field.ref is not None:
            self._approved_password_fields.append((field.ref, time.monotonic()))

    def _is_approved_password_field(self, ref: Any) -> bool:
        now = time.monotonic()
        self._approved_password_fields = [(r, t) for r, t in self._approved_password_fields if now - t < APPROVAL_WINDOW]
        return ref is not None and any(r == ref for r, _ in self._approved_password_fields)

    async def _require_exact_approval(self, prompt: str, gen: int) -> None:
        last = self._last_exact_approval
        if last is not None and last[0] == prompt and time.monotonic() - last[1] < APPROVAL_WINDOW:
            return
        await self._ask_user(prompt, gen)
        self._last_exact_approval = (prompt, time.monotonic())

    async def _ask_user(self, message: str, gen: int) -> None:
        approved = False
        if self.delegate is not None:
            approved = await self.delegate.executor_needs_confirmation(message)
        if gen != self._generation:
            raise asyncio.CancelledError()
        if not approved:
            raise _Declined(message)

    def close(self) -> None:
        self._io_pool.shutdown(wait=False, cancel_futures=True)


__all__ = ["ActionExecutor", "ExecutorHost", "ResolvedAnnotation", "focus_parts", "color_named",
           "GUARDED_SHORTCUTS"]
