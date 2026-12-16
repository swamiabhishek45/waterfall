"""Key names and combo parsing, independent of the platform.

Canonical key names ("a", "return", "left", "f5", "=") are mapped to keysyms (Linux) or virtual-key
codes (Windows) by the actuation layer. Models trained on macOS habits write `cmd+…`; on Linux and
Windows that means Ctrl, so `cmd`/`command`/`⌘` parse as the Ctrl modifier. `super`/`win`/`meta` is the
Super (Windows) key.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from .actions import KeyCombo, KeyModifier

_LETTERS = "abcdefghijklmnopqrstuvwxyz"
_DIGITS = "0123456789"
_PUNCT = "=-][';\\,./`"

NAMED_KEYS = {
    "return", "tab", "space", "delete", "forwarddelete", "escape", "capslock", "keypadenter",
    "home", "end", "pageup", "pagedown", "left", "right", "down", "up", "insert", "printscreen",
    "menu", "volumeup", "volumedown", "mute", "help", "pause", "scrolllock", "numlock",
}

CANONICAL_KEYS = set(_LETTERS) | set(_DIGITS) | set(_PUNCT) | NAMED_KEYS | {f"f{n}" for n in range(1, 25)}

ALIASES: Dict[str, str] = {
    "enter": "return", "ret": "return", "newline": "return", "⏎": "return", "↩": "return",
    "esc": "escape", "⎋": "escape",
    "backspace": "delete", "bksp": "delete", "⌫": "delete",
    "del": "forwarddelete", "fwddelete": "forwarddelete", "forward_delete": "forwarddelete", "⌦": "forwarddelete",
    "spacebar": "space", "␣": "space",
    "arrowup": "up", "uparrow": "up", "↑": "up",
    "arrowdown": "down", "downarrow": "down", "↓": "down",
    "arrowleft": "left", "leftarrow": "left", "←": "left",
    "arrowright": "right", "rightarrow": "right", "→": "right",
    "pgup": "pageup", "page_up": "pageup", "pgdn": "pagedown", "pgdown": "pagedown", "page_down": "pagedown",
    "equal": "=", "equals": "=", "plus": "=", "minus": "-", "dash": "-", "hyphen": "-",
    "comma": ",", "period": ".", "dot": ".", "slash": "/", "backslash": "\\",
    "semicolon": ";", "quote": "'", "apostrophe": "'", "grave": "`", "backtick": "`",
    "leftbracket": "[", "rightbracket": "]", "bracketleft": "[", "bracketright": "]",
    "caps": "capslock", "ins": "insert", "prtsc": "printscreen", "print": "printscreen", "prtscr": "printscreen",
    "contextmenu": "menu", "apps": "menu",
}

# Shifted characters → base key (with Shift). Lets the model write `key ctrl+?`.
SHIFTED: Dict[str, str] = {
    "!": "1", "@": "2", "#": "3", "$": "4", "%": "5", "^": "6", "&": "7", "(": "9", ")": "0",
    "_": "-", "+": "=", "{": "[", "}": "]", "|": "\\", ":": ";", "\"": "'", "<": ",", ">": ".",
    "?": "/", "~": "`", "*": "8",
}


def modifier_named(raw: str) -> Optional[KeyModifier]:
    w = raw.lower()
    if w in ("cmd", "command", "⌘", "ctrl", "control", "ctl", "⌃", "strg"):
        return KeyModifier.CTRL
    if w in ("shift", "⇧"):
        return KeyModifier.SHIFT
    if w in ("opt", "option", "alt", "⌥", "altgr"):
        return KeyModifier.ALT
    if w in ("super", "win", "windows", "meta", "logo", "◆", "❖"):
        return KeyModifier.SUPER
    return None


def canonical_key(raw: str) -> Optional[str]:
    lower = raw.lower()
    if lower in CANONICAL_KEYS:
        return lower
    a = ALIASES.get(lower)
    if a is not None and a in CANONICAL_KEYS:
        return a
    return None


def parse_combo(token: str) -> Optional[KeyCombo]:
    """Parses a single combo token like `ctrl+shift+t`, `ctrl+alt+delete`, `tab*3`, `ctrl++`, `ctrl+?`."""
    text = token.strip()
    if not text:
        return None
    repeat = 1
    star = text.rfind("*")
    if star > 0:
        count_part = text[star + 1:]
        if count_part.isdigit() and int(count_part) > 0:
            repeat = min(int(count_part), 100)
            text = text[:star]
    if text.endswith("++"):
        parts: List[str] = [p for p in text[:-2].split("+") if p] + ["+"]
    elif text == "+":
        parts = ["+"]
    else:
        parts = [p for p in text.split("+") if p]
    if not parts:
        return None
    key_raw = parts.pop()
    modifiers: List[KeyModifier] = []
    for p in parts:
        m = modifier_named(p)
        if m is None:
            # `fn` has no meaning off a Mac keyboard: ignore it rather than fail the line.
            if p.lower() in ("fn", "globe", "function"):
                continue
            return None
        if m not in modifiers:
            modifiers.append(m)
    # A modifier alone (e.g. "shift") is not a key press we support.
    if modifier_named(key_raw) is not None and canonical_key(key_raw) is None:
        return None
    # A lone uppercase letter means shift + letter (`key A`). With other modifiers the case is ignored:
    # models write `ctrl+A` meaning Ctrl+A, not Ctrl+Shift+A.
    if not modifiers and len(key_raw) == 1 and key_raw.isalpha() and key_raw.isupper():
        key = canonical_key(key_raw.lower())
        if key is not None:
            return KeyCombo(key, (KeyModifier.SHIFT,), repeat)
    key = canonical_key(key_raw)
    if key is not None:
        return KeyCombo(key, tuple(modifiers), repeat)
    base = SHIFTED.get(key_raw)
    if base is not None:
        if KeyModifier.SHIFT not in modifiers:
            modifiers.append(KeyModifier.SHIFT)
        return KeyCombo(base, tuple(modifiers), repeat)
    return None
