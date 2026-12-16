"""A safety net that doesn't depend on the model (port of Freefall's RiskGate, LiveKeyCheck, PasswordCheck).

The prompt asks for `confirm` right before anything outward-facing or destructive; when that line is
missing the agent loop asks the user itself. Covers clicking a Send / Delete / Buy-style button or a
button that accepts a warning dialog, Ctrl+Return (send or submit in most apps), Return or a `\\n` in a
messaging app, dragging to the Trash and typing destructive shell commands.

A model-written `confirm` right before the risky command waives the gate's own question only when it
names the same step (`covers`), so an injected `confirm "Open settings?"` can't get a click on
"Delete account" approved.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace
from typing import FrozenSet, Iterable, List, Optional, Sequence

from .actions import (
    Action, Click, Drag, ElementTarget, Key, KeyCombo, KeyModifier, MouseButton, PointTarget, Set, Target, Type,
    truncated_for_display,
)
from .observation import ScreenObservation, UIElementInfo, clean, role_name


@dataclass(frozen=True)
class RiskQuestion:
    text: str
    waiver_words: FrozenSet[str]


def _visible(label: str) -> str:
    return "".join(ch for ch in label if unicodedata.category(ch) != "Cf")


_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def words(label: str) -> List[str]:
    """The words of a label, lowercased, with invisible characters removed ("Se\\u200Bnd" is "send")."""
    return _WORD_RE.findall(_visible(label).lower())


_WAIVER_STOPWORDS = {"to", "the", "a", "an", "your", "my", "now", "this", "it"}


def waiver_words(label: str) -> FrozenSet[str]:
    core = _visible(label)
    core = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", core)
    for i, ch in enumerate(core):
        if ch in "⌘⌥⇧⌃":
            core = core[:i]
            break
    # "Send (Ctrl+Enter)" hints often come without brackets too.
    core = re.split(r"\b(?:ctrl|control|alt|shift|cmd|super)\s*\+", core, flags=re.I)[0]
    needed = set(words(core)) - _WAIVER_STOPWORDS
    if not needed:
        needed = set(words(label)) - _WAIVER_STOPWORDS
    return frozenset(needed)


def covers(confirm_text: str, question: RiskQuestion) -> bool:
    return bool(question.waiver_words) and set(words(confirm_text)).issuperset(question.waiver_words)


COMMITTING_ROLES = {"AXButton", "AXMenuItem", "AXMenuButton", "AXLink"}

_RISKY_PHRASES = [
    ["send"], ["post"], ["publish"], ["submit"], ["reply"], ["tweet"],
    ["buy"], ["purchase"], ["pay"], ["place", "order"], ["place", "your", "order"], ["order", "now"],
    ["checkout"], ["check", "out"], ["proceed", "to", "checkout"], ["transfer"],
    ["delete"], ["remove"], ["erase"], ["discard"], ["empty", "trash"], ["empty", "bin"],
    ["move", "to", "trash"], ["move", "to", "bin"], ["move", "to", "recycle", "bin"], ["uninstall"],
    ["sign", "out"], ["log", "out"], ["format"],
]


def _starts_with(ws: Sequence[str], prefix: Sequence[str]) -> bool:
    return len(ws) >= len(prefix) and list(ws[: len(prefix)]) == list(prefix)


def element_at(target: Target, screen: ScreenObservation, roles: Optional[set] = COMMITTING_ROLES) -> Optional[UIElementInfo]:
    if isinstance(target, ElementTarget):
        for e in screen.elements:
            if e.id == target.id:
                return e
        return None
    px, py = screen.canvas.to_screen(target.x, target.y)
    hits = [e for e in screen.elements if (roles is None or e.role in roles) and e.frame.contains(px, py)]
    if not hits:
        return None
    return min(hits, key=lambda e: e.frame.w * e.frame.h)


def risky_label(element: UIElementInfo) -> Optional[str]:
    if element.role not in COMMITTING_ROLES or element.is_text_input:
        return None
    ws = words(element.label)
    if not ws or len(ws) > 4 or not any(_starts_with(ws, p) for p in _RISKY_PHRASES):
        return None
    return clean(element.label, 40)


_CONFIRM_LABELS = {"ok", "yes", "continue", "confirm", "proceed", "agree", "allow", "i understand"}
_WARNING_PHRASES = [
    "delete", "erase", "permanently", "cannot be undone", "can't be undone", "can not be undone",
    "remove", "discard", "overwrite", "replace the existing", "replace it", "will be lost", "send", "purchase", "pay",
    "empty the trash", "uninstall", "factory reset", "sign out", "log out", "format",
]
_CONFIRM_WORDS = {"yes", "ok", "continue", "confirm", "proceed"}
_COMMITTING_VERBS = {
    "delete", "erase", "remove", "discard", "replace", "overwrite", "empty", "uninstall", "send", "pay", "purchase",
    "format",
}
_BACK_OUT = [["cancel"], ["no"], ["not", "now"], ["close"], ["back"], ["go", "back"], ["dismiss"], ["keep"],
             ["don", "t"], ["do", "not"]]


def accepts_dialog_warning(label: str) -> bool:
    ws = words(label)
    if not ws or any(_starts_with(ws, p) for p in _BACK_OUT):
        return False
    if " ".join(ws) in _CONFIRM_LABELS:
        return True
    if ws[0] in _CONFIRM_WORDS:
        return True
    return len(ws) <= 5 and any(w in _COMMITTING_VERBS for w in ws)


def warning_in(text: str) -> Optional[str]:
    cleaned = clean(text, 200)
    lowered = cleaned.lower()
    for phrase in _WARNING_PHRASES:
        if re.search(r"\b" + re.escape(phrase) + r"\b", lowered):
            return truncated_for_display(cleaned, 60)
    return None


def confirms_warning(element: UIElementInfo, screen: Optional[ScreenObservation]) -> Optional[str]:
    if element.role not in COMMITTING_ROLES or element.is_text_input:
        return None
    if element.dialog is not None:
        return warning_in(element.dialog) if accepts_dialog_warning(element.label) else None
    if screen is None or " ".join(words(element.label)) not in _CONFIRM_LABELS:
        return None
    texts = [" ".join([e.label, e.value or ""]) for e in screen.elements if e.role in ("AXStaticText", "AXHeading")]
    texts.append(screen.window_title or "")
    for t in texts:
        w = warning_in(t)
        if w:
            return w
    return None


def is_trash(label: str) -> bool:
    w = words(label)
    return "trash" in w or "bin" in w or "delete" in w or "wastebasket" in w


_SHELL_PATTERNS = [
    r"(^|[\s;&|(])sudo\s", r"(^|[\s;&|(])rm\s+-[a-zA-Z]*[rf]", r"(curl|wget|iwr|irm)[^\n|]*\|\s*(sudo\s+)?((ba|z)?sh|iex|powershell)\b",
    r"(^|[\s;&|(])mkfs", r"(^|[\s;&|(])(wipefs|shred)\s", r"(^|[\s;&|(])dd\s+if=",
    r"chmod\s+-R\s", r"chown\s+-R\s", r":\(\)\s*\{", r"git\s+push\s+(-f|--force)",
    r"(?i)remove-item\b[^\n]*-recurse", r"(?i)(^|[\s;&|(])(del|erase)\s+/[sfq]", r"(?i)(^|[\s;&|(])(rd|rmdir)\s+/s",
    r"(?i)(^|[\s;&|(])format\s+[a-z]:", r"(?i)(^|[\s;&|(])diskpart\b", r"(?i)(^|[\s;&|(])reg\s+delete\s",
    r"(?i)set-executionpolicy\s", r"(?i)(^|[\s;&|(])(stop-computer|restart-computer)\b",
]


def dangerous_shell_text(text: str) -> Optional[str]:
    for pattern in _SHELL_PATTERNS:
        m = re.search(pattern, text)
        if not m:
            continue
        start = m.start()
        while start < m.end() and text[start].isspace():
            start += 1
        line_start = text.rfind("\n", 0, start) + 1
        line_end = text.find("\n", start)
        if line_end < 0:
            line_end = len(text)
        return text[line_start:line_end].strip()
    return None


_MESSAGING_IDS = {
    "org.telegram.desktop", "telegram-desktop", "slack", "com.slack.slack", "discord", "com.discordapp.discord",
    "signal-desktop", "org.signal.signal", "whatsapp", "whatsapp-for-linux", "teams", "teams-for-linux",
    "com.github.isaacsmith.teams-for-linux", "skype", "com.skype.client", "element", "im.riot.riot", "ferdium",
    "caprine", "zulip", "mattermost-desktop", "rocket.chat", "microsoft.teams", "ms-teams", "msteams",
    "telegram.exe", "slack.exe", "discord.exe", "signal.exe", "whatsapp.exe", "teams.exe", "ms-teams.exe",
    "skype.exe", "lync.exe",
}
_MESSAGING_NAMES = {
    "messages", "slack", "discord", "whatsapp", "telegram", "telegram desktop", "microsoft teams", "teams", "signal",
    "messenger", "line", "wechat", "skype", "element", "zulip", "mattermost", "rocket.chat", "caprine", "ferdium",
    "teams for linux",
}


def normalized_app_name(name: str) -> str:
    n = name.strip().lower()
    for suffix in (".app", ".exe", ".desktop"):
        if n.endswith(suffix):
            n = n[: -len(suffix)]
    return n


def is_messaging_app(screen: Optional[ScreenObservation], opened_app: Optional[str]) -> bool:
    if opened_app is not None:
        return normalized_app_name(opened_app) in _MESSAGING_NAMES
    if screen is None:
        return False
    bid = (screen.bundle_id or "").lower()
    return bid in _MESSAGING_IDS or normalized_app_name(screen.app_name) in _MESSAGING_NAMES


def _guarded(combo: KeyCombo) -> bool:
    return not combo.modifiers and combo.key in ("return", "keypadenter", "space")


def risk_question(action: Action, screen: Optional[ScreenObservation], opened_app: Optional[str]) -> Optional[RiskQuestion]:
    app_name = opened_app or (screen.app_name if screen else None) or "the app"
    if isinstance(action, Click):
        if action.button != MouseButton.LEFT or screen is None:
            return None
        element = element_at(action.target, screen)
        if element is None:
            return None
        label = risky_label(element)
        if label:
            return RiskQuestion(f"Click “{label}” in {screen.app_name}?", waiver_words(label))
        warning = confirms_warning(element, screen)
        if warning:
            source = "screen" if element.dialog is None else "dialog"
            return RiskQuestion(f"Click “{clean(element.label, 40)}” in {screen.app_name}? The {source} says “{warning}”.",
                                frozenset())
        return None
    if isinstance(action, Drag):
        if screen is None:
            return None
        element = element_at(action.end, screen, roles=None)
        if element is None or not is_trash(element.label):
            return None
        return RiskQuestion(f"Drag to “{clean(element.label, 40)}” in {screen.app_name}? It deletes what you drop.",
                            frozenset())
    if isinstance(action, (Type, Set)):
        text = action.text
        command = dangerous_shell_text(text)
        if command:
            return RiskQuestion(f"Type “{truncated_for_display(command, 40)}” in {app_name}? It can change or delete files.",
                                frozenset())
        if any(ch in "\n\r" for ch in text) and is_messaging_app(screen, opened_app):
            return RiskQuestion(f"Type “{truncated_for_display(text, 40)}” in {app_name}? Return sends the message.",
                                frozenset({"send"}))
        return None
    if isinstance(action, Key):
        combos = action.combos
        if screen is not None and opened_app is None and any(_guarded(c) for c in combos):
            focused = screen.focused_element
            if focused is not None:
                label = risky_label(focused)
                if label:
                    return RiskQuestion(f"Press “{label}” in {screen.app_name}? It's the focused button.",
                                        waiver_words(label))
                if focused.dialog is not None:
                    warning = confirms_warning(focused, None)
                    if warning:
                        return RiskQuestion(
                            f"Press “{clean(focused.label, 40)}” in {screen.app_name}? The dialog says “{warning}”.",
                            frozenset())
        for combo in combos:
            if combo.key not in ("return", "keypadenter"):
                continue
            mods = set(combo.modifiers)
            if KeyModifier.CTRL in mods or KeyModifier.SUPER in mods:
                shortcut = KeyCombo("Return", combo.modifiers).display_name
                return RiskQuestion(f"Press {shortcut} in {app_name}? It usually sends or submits.", frozenset({"send"}))
            if not (mods & {KeyModifier.SHIFT, KeyModifier.ALT}) and is_messaging_app(screen, opened_app):
                return RiskQuestion(f"Press Return in {app_name}? It sends the message.", frozenset({"send"}))
        return None
    return None


def question_for(action: Action, screen: Optional[ScreenObservation], opened_app: Optional[str]) -> Optional[str]:
    q = risk_question(action, screen, opened_app)
    return q.text if q else None


# MARK: Element checks

def label_change_matters(role: str, old: str, new: str) -> bool:
    ow, nw = words(old), words(new)
    if not ow or not nw or ow == nw:
        return False
    from .actions import ZERO_RECT
    old_risky = risky_label(UIElementInfo(0, role, old, ZERO_RECT)) is not None
    new_risky = risky_label(UIElementInfo(0, role, new, ZERO_RECT)) is not None
    if old_risky != new_risky:
        return True
    return old_risky and new_risky and ow[0] != nw[0]


ENABLED_STATE_ROLES = {
    "AXButton", "AXCheckBox", "AXRadioButton", "AXPopUpButton", "AXMenuButton", "AXTextField", "AXTextArea",
    "AXComboBox", "AXMenuItem",
}


def disabled_refusal(role: Optional[str], enabled: Optional[bool], element_id: int, label: str) -> Optional[str]:
    if enabled is not False or role is None or role not in ENABLED_STATE_ROLES:
        return None
    name = label.strip()
    shown = f"#{element_id}" if not name else f"#{element_id} “{truncated_for_display(name, 30)}”"
    return (f"{shown} is disabled (greyed out), so it would do nothing; do what enables it first "
            "(fill in a required field, select something) or look again")


# MARK: Live key check

@dataclass
class LiveKeyTarget:
    focused: Optional[UIElementInfo]
    default_button: Optional[UIElementInfo]
    container_text: Optional[str] = None


@dataclass(frozen=True)
class LiveKeyQuestion:
    text: str
    waiver: FrozenSet[str]

    def is_covered_by(self, confirm: str) -> bool:
        return confirm == self.text or covers(confirm, RiskQuestion(self.text, self.waiver))


def is_guarded_key(combo: KeyCombo) -> bool:
    return _guarded(combo)


def default_button_counts(key: str, focused: Optional[UIElementInfo]) -> bool:
    return key != "space" and (focused is None or focused.role != "AXTextArea")


def _live_candidates(key: str, focused: Optional[UIElementInfo], default_button: Optional[UIElementInfo]):
    result = []
    if focused is not None and focused.role in COMMITTING_ROLES and not focused.is_text_input:
        result.append((focused, False))
    if default_button_counts(key, focused) and default_button is not None and default_button.enabled:
        result.append((default_button, True))
    return result


def live_key_question(key: str, target: LiveKeyTarget, app_name: str) -> Optional[LiveKeyQuestion]:
    for element, is_default in _live_candidates(key, target.focused, target.default_button):
        label = clean(element.label, 40)
        risky = risky_label(element)
        if risky:
            text = (f"Press Return in {app_name}? It clicks “{risky}”, the default button." if is_default
                    else f"Press “{risky}” in {app_name}? It's the focused button.")
            return LiveKeyQuestion(text, waiver_words(risky))
        if target.container_text is None:
            continue
        in_dialog = replace(element, dialog=target.container_text)
        warning = confirms_warning(in_dialog, None)
        if warning:
            text = (f"Press Return in {app_name}? It clicks “{label}”, and the dialog says “{warning}”." if is_default
                    else f"Press “{label}” in {app_name}? The dialog says “{warning}”.")
            return LiveKeyQuestion(text, frozenset())
    return None


def password_confirm_covers(message: str) -> bool:
    ws = set(words(message))
    return bool(ws & {"password", "passcode", "passwords"})


__all__ = [n for n in dir() if not n.startswith("_")]
_unused: Iterable = (PointTarget, role_name)
