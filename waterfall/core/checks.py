"""The pure checks the agent loop and the executor use: done check, settle schedule, batch drop,
element-id check, keyboard target, set-focus decisions and the address-bar check."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Sequence, Tuple

from .actions import (
    Action, Click, Confirm, Drag, ElementTarget, Key, KeyModifier, Move, PointTarget, Scroll, Set,
)
from .observation import TEXT_INPUT_ROLES, ScreenObservation, UIElementInfo, fingerprint, role_name


# MARK: Done check

def _normalized_app(name: str) -> str:
    n = name.strip().strip("\"'“”‘’").lower()
    for suffix in (".app", ".exe", ".desktop"):
        if n.endswith(suffix):
            n = n[: -len(suffix)]
    return n


def is_committing(action: Optional[Action], focused: Optional[UIElementInfo] = None) -> bool:
    if isinstance(action, Click) and isinstance(action.target, ElementTarget):
        return True
    if isinstance(action, Key):
        in_text_area = focused is not None and focused.role == "AXTextArea"
        for combo in action.combos:
            if combo.key in ("return", "enter", "keypadenter"):
                if not (in_text_area and all(m == KeyModifier.SHIFT for m in combo.modifiers)):
                    return True
    return False


def is_app_name(target: str) -> bool:
    name = _normalized_app(target)
    if not name:
        return False
    return ":" not in name and "/" not in name and "\\" not in name and not name.startswith("~") and "." not in name


_FILE_MANAGERS = {"files", "nautilus", "file explorer", "explorer", "dolphin", "thunar", "nemo", "caja", "pcmanfm"}


def same_app(opened: str, front: str, bundle_id: Optional[str] = None) -> bool:
    a = _normalized_app(opened)
    b = _normalized_app(front)
    if not a or not b:
        return True
    if a in b or b in a or b in _FILE_MANAGERS:
        return True
    compact = "".join(a.split())
    if len(compact) < 3 or not bundle_id:
        return False
    last = bundle_id.replace("\\", "/").split("/")[-1].split(".")
    last_part = (last[-1] if last[-1] not in ("desktop", "exe") or len(last) == 1 else last[-2]).lower()
    return compact in last_part or compact in bundle_id.lower()


def done_needs_check(last_ui_action: Optional[Action], opened_app: Optional[str],
                     focused: Optional[UIElementInfo] = None) -> bool:
    return is_committing(last_ui_action, focused) or (opened_app is not None and is_app_name(opened_app))


def done_refusal(last_ui_action: Optional[Action], before: Optional[int], after: ScreenObservation,
                 opened_app: Optional[str], opened_pid: Optional[int] = None,
                 focused: Optional[UIElementInfo] = None, sparse_threshold: int = 12) -> Optional[str]:
    if opened_app is not None and is_app_name(opened_app) and after.app_name \
            and not (opened_pid and opened_pid == after.pid) \
            and not same_app(opened_app, after.app_name, after.bundle_id):
        return f"“{opened_app}” is not in front ({after.app_name} is)"
    if last_ui_action is None or not is_committing(last_ui_action, focused) or before is None or after.truncated:
        return None
    if sum(0 if e.is_menu_bar_item else 1 for e in after.elements) < sparse_threshold:
        return None
    fp = fingerprint(after)
    if fp is None or fp != before:
        return None
    return f"the screen didn't change after “{last_ui_action.short_description}”"


# MARK: Settle

@dataclass
class SettlePlan:
    recheck_waits: List[float]  # seconds
    quiet: Optional[float]
    cap: float


class SettleOutcome(str, Enum):
    CHANGED = "changed"
    UNCHANGED = "unchanged"
    UNKNOWN = "unknown"


@dataclass
class SettleStep:
    wait: Optional[float] = None  # seconds to sleep before the next read
    finish: Optional[SettleOutcome] = None


class SettleTracker:
    """When to read the screen again after a batch, until it shows the batch's effect. Pure: the caller
    does the reading and sleeping and passes what it saw and when (seconds since the batch ended)."""

    def __init__(self, baseline: Optional[int], plan: SettlePlan):
        self.baseline = baseline
        self.plan = plan
        self.reads = 0
        self._previous: Optional[int] = None
        self._saw_change = False

    def record(self, fp: Optional[int], elapsed: float, goal_met: Optional[bool] = None) -> SettleStep:
        self.reads += 1
        last = self._previous
        self._previous = fp
        plan = self.plan
        if self._saw_change:
            if fp == last or elapsed >= plan.cap:
                return SettleStep(finish=SettleOutcome.CHANGED)
            return SettleStep(wait=min(plan.quiet or 0.0, plan.cap - elapsed))
        if goal_met is not None:
            met = goal_met
        else:
            if fp is None or self.baseline is None:
                return SettleStep(finish=SettleOutcome.UNKNOWN)
            met = fp != self.baseline
        if met:
            if self.reads <= 1 or not plan.quiet or plan.quiet <= 0 or elapsed >= plan.cap:
                return SettleStep(finish=SettleOutcome.CHANGED)
            self._saw_change = True
            return SettleStep(wait=min(plan.quiet, plan.cap - elapsed))
        if elapsed >= plan.cap or not plan.recheck_waits:
            return SettleStep(finish=SettleOutcome.UNCHANGED)
        waits = plan.recheck_waits
        wait = waits[self.reads - 1] if self.reads <= len(waits) else waits[-1]
        return SettleStep(wait=min(wait, plan.cap - elapsed))


def tree_can_show_effect(batch: Sequence[Action], acted_on_sparse_screen: bool) -> bool:
    if acted_on_sparse_screen:
        return False
    last = None
    for a in reversed(batch):
        if a.touches_ui:
            last = a
            break
    if isinstance(last, Click) and isinstance(last.target, PointTarget):
        return False
    if isinstance(last, Drag):
        return False
    return True


def expects_visible_change(batch: Sequence[Action]) -> bool:
    for action in batch:
        if isinstance(action, Move):
            continue
        if isinstance(action, Key):
            if not all(c.key == "c" and c.modifiers == (KeyModifier.CTRL,) for c in action.combos):
                return True
            continue
        if action.touches_ui:
            return True
    return False


# MARK: Batch drop

def failure_drops_rest(action: Action) -> bool:
    return action.touches_ui


class BatchDrop:
    LISTED = 5

    def __init__(self) -> None:
        self.reason: Optional[Tuple[str, Optional[str]]] = None  # ("declined", None) or ("failed", what)
        self.dropped: List[str] = []

    @property
    def is_dropping(self) -> bool:
        return self.reason is not None

    def start_declined(self, queued: Sequence[Action]) -> None:
        if self.reason is None:
            self.reason = ("declined", None)
        for a in queued:
            self.drop(a)

    def start_failed(self, what: str, queued: Sequence[Action]) -> None:
        if self.reason is None:
            self.reason = ("failed", what)
        for a in queued:
            self.drop(a)

    def drop(self, action: Action) -> None:
        if action.is_control or isinstance(action, Confirm):
            return
        self.dropped.append(action.short_description)

    def take_note(self) -> Optional[str]:
        reason, dropped = self.reason, self.dropped
        self.reason, self.dropped = None, []
        if reason is None or not dropped:
            return None
        if reason[0] == "declined":
            return f"skipped {len(dropped)} later command(s) after the user declined"
        listed = "; ".join(dropped[: self.LISTED])
        if len(dropped) > self.LISTED:
            listed += "; …"
        return (f"skipped {len(dropped)} later command(s) because “{reason[1]}” failed; don't repeat a step that may "
                f"have worked. Skipped: {listed}")


# MARK: Element ids

def element_ids(action: Action) -> List[int]:
    targets = []
    if isinstance(action, (Click, Move)):
        targets = [action.target]
    elif isinstance(action, Set):
        targets = [action.target]
    elif isinstance(action, Drag):
        targets = [action.start, action.end]
    elif isinstance(action, Scroll):
        targets = [action.target]
    return [t.id for t in targets if isinstance(t, ElementTarget)]


def element_target_problem(action: Action, screen: Optional[ScreenObservation]) -> Optional[str]:
    if screen is None or not action.touches_ui:
        return None
    ids = {e.id for e in screen.elements}
    for i in element_ids(action):
        if i not in ids:
            return f"no #{i} in the latest screen; use only listed ids"
    return None


# MARK: Keyboard target

@dataclass
class KeyboardHold:
    pid: int
    name: str
    observation_stamp: Optional[float]
    generation: int
    set_at: float
    refused: bool = False
    LIFETIME = 30.0

    def is_stale(self, observation_stamp: Optional[float], generation: int, now: float) -> bool:
        return observation_stamp != self.observation_stamp or generation != self.generation \
            or now - self.set_at >= self.LIFETIME


def keyboard_verdict(pending: Optional[int], front: Optional[int], own_pid: int, deadline_passed: bool) -> str:
    if pending is None:
        return "proceed"
    if front is not None and front == pending and front != own_pid:
        return "proceed"
    return "refuse" if deadline_passed else "wait"


def keyboard_refusal_message(front: Optional[str], expected: str) -> str:
    return f"keys not sent: {front or 'another app'} is in front, not {expected}; look again"


# MARK: Set focus

class FocusRelation(str, Enum):
    SAME = "same"
    INSIDE = "inside"
    AROUND = "around"
    DIFFERENT = "different"
    UNKNOWN = "unknown"


NON_TEXT_ROLES = {
    "AXButton", "AXLink", "AXCheckBox", "AXRadioButton", "AXPopUpButton", "AXMenuButton",
    "AXMenuItem", "AXMenuBarItem", "AXTab", "AXSwitch", "AXToggle", "AXDisclosureTriangle",
    "AXSlider", "AXIncrementor", "AXStepper", "AXColorWell", "AXStaticText", "AXImage",
}
CONTAINER_ROLES = {"AXWebArea", "AXList", "AXOutline", "AXTable", "AXBrowser", "AXScrollArea"}


def _display_name(role: str) -> str:
    return "label" if role == "AXStaticText" else role_name(role)


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" and word else "a"


def set_preflight(target_role: Optional[str], element_id: int) -> Optional[str]:
    if target_role is None or target_role not in NON_TEXT_ROLES:
        return None
    name = _display_name(target_role)
    return f"#{element_id} is {_article(name)} {name}, not a text field; nothing was typed"


def focus_landed(focused_role: Optional[str], relation: FocusRelation) -> bool:
    if relation == FocusRelation.SAME:
        return True
    if relation == FocusRelation.INSIDE:
        return focused_role not in CONTAINER_ROLES and focused_role not in NON_TEXT_ROLES
    if relation == FocusRelation.AROUND:
        return focused_role in TEXT_INPUT_ROLES
    return False


def set_focus_decide(target_is_element: bool, focused_role: Optional[str], relation: FocusRelation,
                     deadline_passed: bool, target_name: str) -> Tuple[str, Optional[str]]:
    """Returns ("proceed"|"wait"|"refuse", message)."""
    if target_is_element:
        blocked = relation != FocusRelation.UNKNOWN and not focus_landed(focused_role, relation)
    else:
        blocked = focused_role in CONTAINER_ROLES or focused_role in NON_TEXT_ROLES
    if not blocked:
        return ("proceed", None)
    if not deadline_passed:
        return ("wait", None)
    place = f"{_article(_display_name(focused_role))} {_display_name(focused_role)}" if focused_role else "another element"
    return ("refuse", f"{target_name} did not take keyboard focus (focus is in {place}); nothing was typed. "
                      "Look again, or click it and use type")


ADDRESS_BAR_ROLES = {"AXTextField", "AXComboBox"}


def address_bar_accepts(role: Optional[str], in_web_area: Optional[bool], pid_matches: bool) -> bool:
    return role in ADDRESS_BAR_ROLES and pid_matches and in_web_area is False



