"""Resolving an `open` target: a URL, a path, or an app name (exact, alias, then fuzzy), independent of the
platform. The platform supplies the installed and running apps and does the launching."""
from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple
from urllib.parse import quote, urlsplit

TRUSTED_SCHEMES = {"http", "https", "mailto"}
MAX_PROMPT_TARGET = 200

ALIASES = {
    "settings": "Settings", "system settings": "Settings", "preferences": "Settings", "control panel": "Settings",
    "system preferences": "Settings",
    "vscode": "Visual Studio Code", "vs code": "Visual Studio Code", "code": "Visual Studio Code",
    "chrome": "Google Chrome", "word": "Microsoft Word", "excel": "Microsoft Excel",
    "powerpoint": "Microsoft PowerPoint", "outlook": "Microsoft Outlook", "teams": "Microsoft Teams",
    "file explorer": "Files", "explorer": "Files", "finder": "Files", "file manager": "Files",
    "files": "Files", "nautilus": "Files", "terminal": "Terminal", "console": "Terminal",
    "command prompt": "Command Prompt", "cmd": "Command Prompt", "powershell": "Windows PowerShell",
    "task manager": "System Monitor", "activity monitor": "System Monitor", "edge": "Microsoft Edge",
    "notepad": "Notepad", "text editor": "Text Editor", "calculator": "Calculator", "mail": "Thunderbird",
    "calendar": "Calendar", "music": "Rhythmbox", "photos": "Image Viewer", "app store": "App Center",
    "software": "App Center", "store": "Microsoft Store",
}


@dataclass
class AppEntry:
    name: str  # display name
    keys: List[str]  # normalized names to match
    handle: object  # platform handle (desktop file id, exe path…)
    running: bool = False
    window: object = None  # a window to activate when running


@dataclass
class Resolution:
    kind: str  # url | file | app | notfound | empty
    url: Optional[str] = None
    path: Optional[str] = None
    app: Optional[AppEntry] = None
    approval: Optional[str] = None
    suggestions: List[str] = field(default_factory=list)


def normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower() or text.lower()
    for suffix in (".app", ".exe", ".desktop", ".lnk"):
        if folded.endswith(suffix):
            folded = folded[: -len(suffix)]
    spaced = "".join(" " if c in "-_." else c for c in folded)
    return " ".join(spaced.split())


def _make_url(s: str) -> Optional[str]:
    try:
        urlsplit(s)
        return s
    except ValueError:
        return quote(s, safe=":/?#[]@!$&'()*+,;=%")


def explicit_url(query: str) -> Optional[Tuple[str, Optional[str]]]:
    """(url, file path or None) for URLs with a scheme, host:port, and existing absolute or ~/ paths."""
    q = query
    if q.startswith("/") or q.startswith("~") or re.match(r"^[A-Za-z]:[\\/]", q) or q.startswith("\\\\"):
        path = os.path.expanduser(q)
        if os.path.exists(path):
            return ("file://" + os.path.abspath(path), os.path.abspath(path))
    if any(c.isspace() for c in q):
        return None
    if re.match(r"^[A-Za-z0-9.\-]+:[0-9]{1,5}(?:[/?#].*)?$", q):
        host = q.split(":", 1)[0].lower()
        local = host == "localhost" or all(c.isdigit() or c == "." for c in host)
        return ((("http://" if local else "https://") + q), None)
    if re.match(r"^[A-Za-z][A-Za-z0-9+.\-]*:", q) and not re.match(r"^[A-Za-z]:[\\/]", q):
        return (_make_url(q), None)
    return None


def bare_domain_url(query: str) -> Optional[str]:
    if any(c.isspace() for c in query) or "." not in query:
        return None
    if query.lower().endswith((".app", ".exe", ".desktop")):
        return None
    end = min([i for i in (query.find(c) for c in "/?#") if i >= 0] or [len(query)])
    host = query[:end]
    if "@" in host:
        host = host[host.rfind("@") + 1:]
    if ":" in host:
        host = host[: host.find(":")]
    labels = host.split(".")
    if len(labels) < 2 or not all(lb and all(c.isalnum() or c == "-" for c in lb) for lb in labels):
        return None
    tld = labels[-1]
    ipv4 = len(labels) == 4 and all(lb.isdigit() and 0 <= int(lb) <= 255 for lb in labels)
    if not ipv4 and not (2 <= len(tld) <= 24 and tld.isalpha()):
        return None
    return ("http://" if ipv4 else "https://") + query


def web_url(target: str) -> Optional[str]:
    q = target.strip().strip("\"'`“”‘’")
    if not q:
        return None
    e = explicit_url(q)
    if e is not None:
        scheme = (urlsplit(e[0]).scheme or "").lower()
        return e[0] if scheme in ("http", "https") else None
    return bare_domain_url(q)


_EXEC_EXT = {".sh", ".bash", ".zsh", ".py", ".pl", ".rb", ".run", ".bin", ".appimage", ".desktop", ".exe", ".bat",
             ".cmd", ".ps1", ".msi", ".com", ".scr", ".vbs", ".js", ".jar", ".lnk", ".deb", ".rpm", ".command"}


def file_needs_approval(path: str) -> bool:
    if not os.path.exists(path):
        return False
    if os.path.isdir(path):
        return False
    return True


def approval_prompt(url: str, path: Optional[str]) -> Optional[str]:
    if path is not None:
        if not file_needs_approval(path):
            return None
        home = os.path.expanduser("~")
        shown = "~" + path[len(home):] if path.startswith(home) else path
        return f"Open {_trunc(shown, MAX_PROMPT_TARGET)}?"
    scheme = (urlsplit(url).scheme or "").lower()
    if scheme in TRUSTED_SCHEMES:
        return None
    return f"Open {_trunc(url, MAX_PROMPT_TARGET)}?"


def _trunc(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def _rank(key: str, name: str, running: bool) -> Optional[Tuple[int, int, int, int]]:
    is_prefix = name.startswith(key)
    if is_prefix or (" " + key) in (" " + name):
        group = 0
    elif len(key) >= 3 and key in name:
        group = 1
    else:
        return None
    return (group, 0 if running else 1, len(name), 0 if is_prefix else 1)


def edit_distance(a: str, b: str) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[len(b)]


def suggestions(key: str, apps: Sequence[AppEntry]) -> List[str]:
    if len(key) < 2:
        return []
    threshold = max(1, min(3, (len(key) + 1) // 3))
    scored, seen = [], set()
    for a in apps:
        if a.name.lower() in seen:
            continue
        seen.add(a.name.lower())
        words = [w for k in a.keys for w in k.split(" ")]
        d = min((edit_distance(key, k) for k in a.keys + words), default=99)
        if d <= threshold:
            scored.append((d, len(a.name), a.name))
    return [s[2] for s in sorted(scored)[:3]]


def resolve(target: str, apps: Sequence[AppEntry]) -> Resolution:
    """apps: running apps first, then installed ones (an app may appear in both; running wins)."""
    q = target.strip().strip("\"'`“”‘’")
    if not q:
        return Resolution("empty")
    e = explicit_url(q)
    if e is not None:
        url, path = e
        return Resolution("file" if path else "url", url=url, path=path, approval=approval_prompt(url, path))
    key = normalize(q)
    alias = ALIASES.get(key)
    alias_key = normalize(alias) if alias else None
    running = [a for a in apps if a.running]
    installed = [a for a in apps if not a.running]
    for pool in (running, installed):
        for k in (key, alias_key):
            if not k:
                continue
            for a in pool:
                if k in a.keys:
                    return Resolution("app", app=a)
    url = bare_domain_url(q)
    if url:
        return Resolution("url", url=url)
    if len(key) >= 2:
        best = None
        for a in apps:
            r = min((x for x in (_rank(key, k, a.running) for k in a.keys) if x is not None), default=None)
            if r is not None and (best is None or r < best[0]):
                best = (r, a)
        if best is not None:
            return Resolution("app", app=best[1])
    return Resolution("notfound", suggestions=suggestions(key, apps))


def not_found_message(query: str, sugg: List[str]) -> str:
    if sugg:
        return f"no app named “{query}”; did you mean {', '.join('“' + s + '”' for s in sugg)}?"
    return f"no app named “{query}” is installed; for a website, give its address (e.g. example.com)"
