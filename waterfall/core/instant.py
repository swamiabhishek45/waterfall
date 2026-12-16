"""Requests simple enough to run without asking the model ("open Firefox", "scroll down", "new tab"),
known app ids, and per-app notes for the model.

App ids ("bundle ids") are lowercase: on Linux the desktop-file id without ".desktop" or the window's
WM_CLASS (e.g. "firefox", "google-chrome", "org.gnome.nautilus"), on Windows the executable's stem
(e.g. "chrome", "msedge", "explorer").
"""
from __future__ import annotations

import json
import re
import threading
from typing import Dict, List, Optional, Tuple

from .actions import Action, Key, KeyCombo, KeyModifier, Open, Scroll

C, S = KeyModifier.CTRL, KeyModifier.SHIFT
A = KeyModifier.ALT


def _k(key: str, *mods: KeyModifier) -> KeyCombo:
    return KeyCombo(key=key, modifiers=tuple(mods))


# MARK: Known apps

BROWSER_IDS = {
    "firefox", "org.mozilla.firefox", "firefox-esr", "firefox_firefox", "google-chrome", "google-chrome-stable",
    "google-chrome-beta", "google-chrome-unstable", "chrome", "chromium", "chromium-browser", "org.chromium.chromium",
    "brave-browser", "brave", "com.brave.browser", "microsoft-edge", "microsoft-edge-stable", "msedge",
    "opera", "vivaldi", "vivaldi-stable", "zen", "zen-browser", "app.zen_browser.zen", "librewolf", "io.gitlab.librewolf-community",
    "epiphany", "org.gnome.epiphany", "floorp", "waterfox", "arc",
}
FILE_MANAGER_IDS = {"org.gnome.nautilus", "nautilus", "explorer", "dolphin", "org.kde.dolphin", "thunar", "nemo", "caja", "pcmanfm"}
TERMINAL_IDS = {
    "org.gnome.terminal", "gnome-terminal", "gnome-terminal-server", "org.gnome.ptyxis", "ptyxis", "org.gnome.console",
    "kgx", "konsole", "org.kde.konsole", "xterm", "alacritty", "kitty", "wezterm", "org.wezfurlong.wezterm",
    "windowsterminal", "cmd", "powershell", "pwsh", "tilix", "com.gexperts.tilix", "terminator", "xfce4-terminal",
}
TABBED_IDS = BROWSER_IDS | FILE_MANAGER_IDS | TERMINAL_IDS


def normalize_app_id(app_id: Optional[str]) -> Optional[str]:
    if not app_id:
        return None
    s = app_id.strip().replace("\\", "/").split("/")[-1].lower()
    for suffix in (".desktop", ".exe"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    return s


def is_browser(app_id: Optional[str]) -> bool:
    return normalize_app_id(app_id) in BROWSER_IDS


def is_tabbed(app_id: Optional[str]) -> bool:
    return normalize_app_id(app_id) in TABBED_IDS


def is_terminal(app_id: Optional[str]) -> bool:
    return normalize_app_id(app_id) in TERMINAL_IDS


# MARK: Instant commands

GLOBAL_SHORTCUTS: Dict[str, KeyCombo] = {
    "new window": _k("n", C), "open a new window": _k("n", C),
    "undo": _k("z", C), "redo": _k("z", C, S),
    "copy": _k("c", C), "copy that": _k("c", C),
    "paste": _k("v", C), "paste it": _k("v", C),
    "select all": _k("a", C),
    "save": _k("s", C), "save it": _k("s", C),
    "find": _k("f", C),
    "zoom in": _k("=", C), "zoom out": _k("-", C),
}
TAB_SHORTCUTS: Dict[str, KeyCombo] = {
    "new tab": _k("t", C), "open a new tab": _k("t", C), "open new tab": _k("t", C),
    "close tab": _k("w", C), "close this tab": _k("w", C), "close the tab": _k("w", C),
    "reopen closed tab": _k("t", C, S),
    "next tab": _k("tab", C), "previous tab": _k("tab", C, S),
}
BROWSER_SHORTCUTS: Dict[str, KeyCombo] = {
    "reload": _k("r", C), "reload the page": _k("r", C), "refresh": _k("r", C), "refresh the page": _k("r", C),
    "go back": _k("left", A), "go forward": _k("right", A),
}

REPEAT_SCROLL_WINDOW = 15.0
PAGE_LINES = 25

_TERMINAL_OVERRIDES: Dict[str, KeyCombo] = {
    # In terminals Ctrl+C/V/T/W mean something else; the Ctrl+Shift forms are the clipboard/tab keys.
    "copy": _k("c", C, S), "copy that": _k("c", C, S), "paste": _k("v", C, S), "paste it": _k("v", C, S),
    "new tab": _k("t", C, S), "open a new tab": _k("t", C, S), "open new tab": _k("t", C, S),
    "close tab": _k("w", C, S), "close this tab": _k("w", C, S), "close the tab": _k("w", C, S),
    "new window": _k("n", C, S), "open a new window": _k("n", C, S), "find": _k("f", C, S),
}


def _strip_punct(s: str) -> str:
    while s and s[-1] in ".!?":
        s = s[:-1]
    return s


def normalized(instruction: str) -> str:
    t = _strip_punct(instruction.strip()).lower()
    for prefix in ("please ", "can you ", "could you ", "hey waterfall ", "waterfall "):
        if t.startswith(prefix):
            t = t[len(prefix):]
    for suffix in (" please", " for me"):
        if t.endswith(suffix):
            t = t[: -len(suffix)]
    return " ".join(t.split())


def _is_address(target: str) -> bool:
    if " " in target:
        return False
    if target.startswith("http://") or target.startswith("https://"):
        return True
    parts = target.split(".")
    if len(parts) < 2:
        return False
    tld = parts[-1]
    if not (2 <= len(tld) <= 6 and tld.isalpha()):
        return False
    return all(parts)


_BLOCKED = {"the", "my", "a", "an", "this", "that", "it", "new", "and", "then", "in", "on", "with", "for", "to", "from",
            "of", "all", "last", "latest", "first", "next", "previous", "settings", "preferences", "file", "folder",
            "tab", "window", "email", "message", "link", "page", "document"}


def _open(text: str, original: str) -> Optional[Action]:
    verbs = [v for v in ("open ", "launch ", "start ", "switch to ", "go to ", "open up ") if text.startswith(v)]
    if not verbs:
        return None
    verb = max(verbs, key=len)
    target = text[len(verb):].strip()
    words = target.split(" ")
    if not target or len(words) > 3:
        return None
    looks_like_address = _is_address(target)
    if verb == "go to " and not looks_like_address:
        return None
    if not looks_like_address:
        if any(w in _BLOCKED for w in words):
            return None
        if not all(ch.isalnum() or ch in " -." for ch in target):
            return None
    original_trimmed = _strip_punct(original.strip())
    original_target = original_trimmed[-len(target):] if len(original_trimmed) >= len(target) else target
    return Open(original_target if original_target.lower() == target else target)


def _scroll(text: str) -> Optional[Action]:
    amounts = {"": 5, " a bit": 2, " a little": 2, " a lot": 15, " more": 5, " a page": PAGE_LINES}
    for direction, sign in (("down", 1), ("up", -1)):
        if text == f"page {direction}":
            return Scroll(None, 0, sign * PAGE_LINES)
        for suffix, lines in amounts.items():
            if text == f"scroll {direction}{suffix}":
                return Scroll(None, 0, sign * lines)
    return None


def _repeat_scroll(text: str, last_scroll: Optional[Tuple[float, int]], now: float) -> Optional[Action]:
    if not last_scroll or last_scroll[1] == 0 or now - last_scroll[0] > REPEAT_SCROLL_WINDOW:
        return None
    dy = last_scroll[1]
    if text in ("again", "more"):
        return Scroll(None, 0, dy)
    if text in ("a little more", "a bit more"):
        half = int(dy / 2)
        return Scroll(None, 0, half if half != 0 else (1 if dy > 0 else -1))
    return None


def instant_actions(instruction: str, frontmost_id: Optional[str] = None, front_is_self: bool = False,
                    last_scroll: Optional[Tuple[float, int]] = None, now: float = 0.0) -> Optional[List[Action]]:
    text = normalized(instruction)
    if not text or len(text) > 60:
        return None
    if front_is_self and (text in GLOBAL_SHORTCUTS or text in TAB_SHORTCUTS or text in BROWSER_SHORTCUTS):
        return None
    terminal = is_terminal(frontmost_id)
    if text in GLOBAL_SHORTCUTS:
        if terminal and text in _TERMINAL_OVERRIDES:
            return [Key((_TERMINAL_OVERRIDES[text],))]
        if terminal and text in ("undo", "redo", "select all", "save", "save it", "zoom in", "zoom out"):
            return None
        return [Key((GLOBAL_SHORTCUTS[text],))]
    if text in TAB_SHORTCUTS:
        if not is_tabbed(frontmost_id):
            return None
        if terminal:
            combo = _TERMINAL_OVERRIDES.get(text)
            if combo is None:
                combo = TAB_SHORTCUTS[text]
                if combo.key == "tab":
                    combo = _k("pagedown" if combo.modifiers == (C,) else "pageup", C)
            return [Key((combo,))]
        if normalize_app_id(frontmost_id) in FILE_MANAGER_IDS and text.startswith("reopen"):
            return None
        return [Key((TAB_SHORTCUTS[text],))]
    if text in BROWSER_SHORTCUTS:
        return [Key((BROWSER_SHORTCUTS[text],))] if is_browser(frontmost_id) else None
    repeated = _repeat_scroll(text, last_scroll, now)
    if repeated is not None:
        return [repeated]
    s = _scroll(text)
    if s is not None:
        return [s]
    o = _open(text, instruction)
    if o is not None:
        return [o]
    return None


# MARK: App notes

_CHROMIUM = "Ctrl+L focuses the address bar; Ctrl+T opens a tab; type a URL then Return to load it"
BUILT_IN_NOTES: Dict[str, str] = {
    "firefox": "Ctrl+L focuses the address bar; Ctrl+T opens a tab",
    "org.mozilla.firefox": "Ctrl+L focuses the address bar; Ctrl+T opens a tab",
    "google-chrome": _CHROMIUM, "chrome": _CHROMIUM, "chromium": _CHROMIUM, "chromium-browser": _CHROMIUM,
    "brave-browser": _CHROMIUM, "microsoft-edge": _CHROMIUM, "msedge": _CHROMIUM, "vivaldi-stable": _CHROMIUM,
    "org.gnome.nautilus": "Ctrl+L types a path; Delete moves the selection to the Trash (destructive); F2 renames",
    "explorer": "Ctrl+L or Alt+D types a path; Delete moves the selection to the Recycle Bin (destructive); F2 renames",
    "dolphin": "Ctrl+L types a path; Delete moves the selection to the Trash (destructive); F2 renames",
    "thunderbird": "Ctrl+N starts a message; Ctrl+Return sends it (needs confirmation)",
    "org.mozilla.thunderbird": "Ctrl+N starts a message; Ctrl+Return sends it (needs confirmation)",
    "outlook": "Ctrl+N starts a message; Ctrl+Return or Alt+S sends it (needs confirmation)",
    "slack": "Ctrl+K jumps to a channel or person; Return sends a message; Shift+Return adds a line break",
    "discord": "Ctrl+K jumps to a channel or server; Return sends a message",
    "telegram-desktop": "Return sends a message; Ctrl+F searches chats",
    "org.telegram.desktop": "Return sends a message; Ctrl+F searches chats",
    "spotify": "Space plays or pauses; Ctrl+L focuses search",
    "gnome-control-center": "the search field at the top of the sidebar finds a setting by name",
    "org.gnome.settings": "the search field at the top of the sidebar finds a setting by name",
    "systemsettings": "the search field at the top of the sidebar finds a setting by name",
    "code": "Ctrl+Shift+P opens the command palette; Ctrl+P opens a file by name",
    "org.gnome.texteditor": "Ctrl+N makes a document; Ctrl+S saves",
    "gedit": "Ctrl+N makes a document; Ctrl+S saves",
    "notepad": "Ctrl+N makes a document; Ctrl+S saves",
    "libreoffice": "Ctrl+N makes a document; Ctrl+S saves",
    "org.gnome.calculator": "type the expression then Return; Escape clears",
    "calculatorapp": "type the expression then Return; Escape clears",
}
for _t in TERMINAL_IDS:
    BUILT_IN_NOTES.setdefault(_t, "Return runs the typed command: check commands before sending Return; "
                                  "copy and paste are Ctrl+Shift+C / Ctrl+Shift+V")

_lock = threading.Lock()
_custom: Dict[str, str] = {}


def set_custom_notes(notes: Dict[str, str]) -> None:
    global _custom
    with _lock:
        _custom = {normalize_app_id(k) or k: v for k, v in notes.items()}


def note_for(app_id: Optional[str]) -> Optional[str]:
    key = normalize_app_id(app_id)
    if not key:
        return None
    with _lock:
        note = _custom.get(key)
    if note is None:
        note = BUILT_IN_NOTES.get(key)
        if note is None:
            # "google-chrome-stable" → "google-chrome"; "org.gnome.Nautilus" variants.
            base = re.sub(r"-(stable|beta|dev|unstable|canary)$", "", key)
            note = BUILT_IN_NOTES.get(base)
    return note or None


def parse_notes(data: bytes) -> Dict[str, str]:
    try:
        obj = json.loads(data)
    except Exception:
        return {}
    if not isinstance(obj, dict):
        return {}
    return {str(k): v for k, v in obj.items() if isinstance(v, str)}
