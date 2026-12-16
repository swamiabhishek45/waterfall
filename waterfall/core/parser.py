"""Parses the action language, one command per line (a faithful port of Freefall's `ActionParser`).

The parser is deliberately lenient: models sometimes add list markers, backticks, curly quotes or
unquoted strings, and those still parse.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from . import keys
from .actions import (
    Annotate, Annotation, AnnotationKind, ClearAnnotations, Click, Confirm, Done, Drag, ElementTarget, Invalid,
    Key, KeyCombo, KeyModifier, Look, MouseButton, Move, Open, ParsedAction, ParseResult, PointTarget, Prose,
    Rect, Say, Scroll, Set, Target, Type, Wait,
)

UNTERMINATED_QUOTE_REASON = (
    "unterminated quote: nothing was typed; close the quote and use \\n for line breaks"
)

_SENTENCE_STARTERS = {"the", "a", "an", "it", "this", "that", "your", "my", "up", "into"}
_LIST_MARKER = re.compile(r"^(?:[-*•]\s+|\d{1,2}[.)]\s+)")

COLOR_NAMES = {
    "red", "orange", "yellow", "green", "blue", "purple", "pink", "white", "black",
    "gray", "grey", "cyan", "teal", "indigo", "brown", "mint",
}


def tool_call_markup(line: str) -> Optional[str]:
    """DeepSeek models sometimes wrap commands in their own tool-call markup ("DSML") instead of plain
    lines. For such a line this returns the command inside `invoke name="…"`, or "" for the markup around
    it, which is skipped. None for any other line."""
    if "DSML" not in line or "<" not in line:
        return None
    marker = 'invoke name="'
    start = line.find(marker)
    if start < 0:
        return ""
    payload = line[start + len(marker):]
    close = payload.find("</")
    if close >= 0:
        payload = payload[:close]
    payload = payload.strip()
    while payload.endswith(">") or payload.endswith("/"):
        payload = payload[:-1]
    if payload.endswith('"') and payload.count('"') % 2 == 1:
        payload = payload[:-1]
    payload = payload.strip()
    return "" if "DSML" in payload else payload


@dataclass
class Token:
    text: str
    quoted: bool
    offset: int
    unterminated: bool = False


_OPEN_QUOTES = {'"': '"', "“": "”", "„": "“", "«": "»"}


def tokenize(line: str) -> List[Token]:
    tokens: List[Token] = []
    chars = line
    i = 0
    n = len(chars)
    while i < n:
        ch = chars[i]
        if ch.isspace():
            i += 1
            continue
        close = _OPEN_QUOTES.get(ch)
        if close is not None:
            start = i
            i += 1
            s: List[str] = []
            closed = False
            while i < n:
                c = chars[i]
                if c == "\\" and i + 1 < n:
                    nx = chars[i + 1]
                    if nx == "n":
                        s.append("\n")
                    elif nx == "t":
                        s.append("\t")
                    elif nx == "r":
                        s.append("\r")
                    elif nx == "\\":
                        s.append("\\")
                    elif nx == '"':
                        s.append('"')
                    elif nx in ("”", "“"):
                        s.append(nx)
                    else:
                        s.append("\\")
                        s.append(nx)
                    i += 2
                    continue
                if c == close or (close != '"' and c == '"') or (ch == '"' and c == '"'):
                    closed = True
                    i += 1
                    break
                s.append(c)
                i += 1
            tokens.append(Token("".join(s), True, start, unterminated=not closed))
            continue
        start = i
        s2: List[str] = []
        while i < n and not chars[i].isspace():
            s2.append(chars[i])
            i += 1
        tokens.append(Token("".join(s2), False, start))
    return tokens


def _numbers(s: str) -> List[float]:
    cleaned = s.strip("@()[]")
    out: List[float] = []
    for part in cleaned.split(","):
        if not part:
            continue
        p = part.strip(" ;)(")
        try:
            out.append(float(p))
        except ValueError:
            continue
    return out


def _is_hex_color(w: str) -> bool:
    if w.startswith("#") and len(w) == 7:
        hx = w[1:]
        return all(c in "0123456789abcdef" for c in hx) and any(c.isalpha() for c in hx)
    return False


def is_color(s: str) -> bool:
    w = s.lower()
    return w in COLOR_NAMES or _is_hex_color(w)


def _strip_enclosing_quotes(s: str) -> str:
    pairs = {"'": "'", "‘": "’", "`": "`"}
    if len(s) >= 2 and pairs.get(s[0]) == s[-1]:
        return s[1:-1]
    return s


def _unescape(s: str) -> str:
    if "\\" not in s:
        return s
    out: List[str] = []
    pending = False
    for ch in s:
        if pending:
            pending = False
            if ch == "n":
                out.append("\n")
            elif ch == "t":
                out.append("\t")
            elif ch == "r":
                out.append("\r")
            elif ch in ("\\", '"'):
                out.append(ch)
            else:
                out.append("\\")
                out.append(ch)
        elif ch == "\\":
            pending = True
        else:
            out.append(ch)
    if pending:
        out.append("\\")
    return "".join(out)


class ArgCursor:
    def __init__(self, line: str, tokens: List[Token]):
        self.line = line
        self.tokens = tokens
        self.index = 0

    @property
    def at_end(self) -> bool:
        return self.index >= len(self.tokens)

    def peek(self, offset: int = 0) -> Optional[Token]:
        i = self.index + offset
        return self.tokens[i] if 0 <= i < len(self.tokens) else None

    def next(self) -> Optional[Token]:
        if self.index >= len(self.tokens):
            return None
        t = self.tokens[self.index]
        self.index += 1
        return t

    def skip(self, words: set) -> None:
        while True:
            t = self.peek()
            if t is None or t.quoted or t.text.lower() not in words:
                return
            self.index += 1

    def target(self) -> Optional[Target]:
        t = self.peek()
        if t is None or t.quoted:
            return None
        text = t.text
        if text.startswith("#"):
            text = text[1:].strip(",;:.)]")
            if text.isdigit() and len(text) <= 5:
                self.index += 1
                return ElementTarget(int(text))
            return None
        if text.startswith("[") and text.endswith("]") and text[1:-1].isdigit():
            self.index += 1
            return ElementTarget(int(text[1:-1]))
        p = self.point_literal()
        if p is not None:
            return PointTarget(*p)
        return None

    def point_literal(self) -> Optional[Tuple[float, float]]:
        t = self.peek()
        if t is None or t.quoted:
            return None
        nums = _numbers(t.text)
        if len(nums) == 2 and "," in t.text:
            self.index += 1
            return (nums[0], nums[1])
        if len(nums) == 1 and t.text.endswith(","):
            n = self.peek(1)
            if n is not None and not n.quoted:
                more = _numbers(n.text)
                if len(more) == 1:
                    self.index += 2
                    return (nums[0], more[0])
        return None

    def rect_literal(self) -> Optional[Rect]:
        t = self.peek()
        if t is None or t.quoted:
            return None
        nums = _numbers(t.text)
        consumed = 1
        while len(nums) < 4:
            n = self.peek(consumed)
            prev = self.peek(consumed - 1)
            if n is None or n.quoted or prev is None or not prev.text.endswith(","):
                break
            more = _numbers(n.text)
            if not more:
                break
            nums += more
            consumed += 1
        if len(nums) != 4 or "," not in t.text:
            return None
        self.index += consumed
        return Rect(nums[0], nums[1], nums[2], nums[3])

    def duration(self) -> Optional[int]:
        t = self.peek()
        if t is None or t.quoted:
            return None
        w = t.text.lower()
        value: Optional[float] = None
        seconds = False
        try:
            if w.endswith("ms"):
                value = float(w[:-2])
            elif w.endswith("s") and _is_float(w[:-1]):
                value = float(w[:-1])
                seconds = True
            elif _is_float(w):
                value = float(w)
                u = self.peek(1)
                if u is not None and u.text.lower() in ("s", "sec", "secs", "second", "seconds"):
                    seconds = True
                    self.index += 1
                elif u is not None and u.text.lower() == "ms":
                    self.index += 1
        except ValueError:
            value = None
        if value is None:
            return None
        self.index += 1
        return int(round(value * 1000 if seconds else value))

    def rest_as_string(self) -> Optional[str]:
        t = self.peek()
        if t is None:
            return None
        if t.quoted:
            self.index += 1
            return t.text
        start = min(t.offset, len(self.line))
        self.index = len(self.tokens)
        rest = self.line[start:].strip()
        return _unescape(_strip_enclosing_quotes(rest)) if rest else None

    def rest_as_string_checked(self) -> Optional[Tuple[str, bool]]:
        p = self.peek()
        unterminated = bool(p and p.quoted and p.unterminated)
        s = self.rest_as_string()
        return None if s is None else (s, unterminated)

    def label_and_color(self) -> Tuple[Optional[str], Optional[str]]:
        label: Optional[str] = None
        words: List[str] = []
        color: Optional[str] = None
        while True:
            t = self.next()
            if t is None:
                break
            if t.quoted:
                if label is None:
                    label = t.text
                else:
                    words.append(t.text)
            elif color is None and is_color(t.text):
                color = t.text.lower()
            elif t.text.lower() not in ("in", "with", "color", "colour", "labeled", "labelled", "saying"):
                words.append(t.text)
        if label is None and words:
            label = " ".join(words)
        return label, color


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def _looks_like_sentence(verb: Token, rest: ArgCursor, line: str) -> bool:
    nxt = rest.peek()
    if not (verb.text[:1].isupper()) or nxt is None or nxt.quoted:
        return False
    remaining = len(rest.tokens) - rest.index
    return remaining >= 2 or (line[-1:] in (".", "!", "?", ":"))


def _parse_click(c: ArgCursor, line: str, count: int, button: MouseButton) -> ParseResult:
    t = c.target()
    if t is None:
        return Invalid(line, "click needs a target like #12 or 640,400")
    mods: List[KeyModifier] = []
    while True:
        tok = c.next()
        if tok is None:
            break
        w = tok.text.lower().strip(",;")
        if w in ("double", "twice", "x2", "2x", "dbl"):
            count = 2
        elif w in ("triple", "thrice", "x3", "3x"):
            count = 3
        elif w in ("right", "secondary", "context"):
            button = MouseButton.RIGHT
        elif w == "middle":
            button = MouseButton.MIDDLE
        elif w in ("left", "primary", "once", "with", "holding", "and"):
            pass
        else:
            parts = [p for p in w.split("+") if p]
            parsed = [keys.modifier_named(p) for p in parts]
            if parts and all(m is not None for m in parsed):
                for m in parsed:
                    if m not in mods:
                        mods.append(m)  # type: ignore[arg-type]
    return ParsedAction(Click(t, button, count, tuple(mods)))


def _parse_scroll(c: ArgCursor, line: str) -> ParseResult:
    target = c.target()
    dx = dy = 0
    direction: Optional[str] = None
    numbers: List[int] = []
    while not c.at_end:
        if target is None:
            t = c.target()
            if t is not None:
                target = t
                continue
        tok = c.next()
        if tok is None:
            break
        w = tok.text.lower().strip(",;")
        if w in ("up", "down", "left", "right"):
            direction = w
        elif w in ("by", "lines", "line", "ticks", "times", "at"):
            pass
        else:
            try:
                numbers.append(int(w))
            except ValueError:
                pass
    if direction is not None:
        amount = abs(numbers[0]) if numbers else 5
        a = min(amount, 100)
        if direction == "up":
            dy = -a
        elif direction == "down":
            dy = a
        elif direction == "left":
            dx = -a
        else:
            dx = a
    elif len(numbers) >= 2:
        dx = max(-100, min(100, numbers[0]))
        dy = max(-100, min(100, numbers[1]))
    elif len(numbers) == 1:
        dy = max(-100, min(100, numbers[0]))
    else:
        dy = 5
    return ParsedAction(Scroll(target, dx, dy))


def _parse_keys(c: ArgCursor, line: str) -> ParseResult:
    combos: List[KeyCombo] = []
    while True:
        tok = c.next()
        if tok is None:
            break
        t = tok.text
        if not tok.quoted:
            while t.startswith(","):
                t = t[1:]
            while t.endswith(",") and not t.endswith("+,"):
                t = t[:-1]
            if not t or t.lower() in ("then", "and"):
                continue
        combo = keys.parse_combo(t)
        if combo is None:
            return Invalid(line, f'unknown key "{tok.text}" (use names like ctrl+shift+t, enter, tab, esc, up, f5)')
        combos.append(combo)
    if not combos:
        return Invalid(line, "key needs at least one key, e.g. key ctrl+s")
    return ParsedAction(Key(tuple(combos)))


def _parse_annotation(kind: AnnotationKind, c: ArgCursor, line: str) -> ParseResult:
    rect: Optional[Rect] = None
    target: Optional[Target] = None
    if kind in (AnnotationKind.BOX, AnnotationKind.HIGHLIGHT, AnnotationKind.CIRCLE):
        rect = c.rect_literal()
    if rect is None:
        target = c.target()
    if target is None and rect is None:
        return Invalid(line, f"{kind.value} needs a target like #12, 640,400 or x,y,w,h")
    label, color = c.label_and_color()
    return ParsedAction(Annotate(Annotation(kind, target=target, rect=rect, label=label, color=color)))


def _parse_note(c: ArgCursor, line: str) -> ParseResult:
    target = c.target()
    label: Optional[str] = None
    color: Optional[str] = None
    nxt = c.peek()
    if target is None and nxt is not None and nxt.quoted:
        label = nxt.text
        c.next()
        target = c.target()
        _, color = c.label_and_color()
    else:
        label, color = c.label_and_color()
    if not label:
        return Invalid(line, 'note needs text: note "Click here" #12')
    return ParsedAction(Annotate(Annotation(AnnotationKind.NOTE, target=target, label=label, color=color)))


def _parse_draw(c: ArgCursor, line: str) -> ParseResult:
    points: List[Tuple[float, float]] = []
    while True:
        p = c.point_literal()
        if p is None:
            break
        points.append(p)
        c.skip({"->", "→", "to", "-"})
    if len(points) < 2:
        return Invalid(line, "draw needs at least two points: draw 100,100 200,150 300,100")
    label, color = c.label_and_color()
    return ParsedAction(Annotate(Annotation(AnnotationKind.PATH, points=tuple(points), label=label, color=color)))


def parse_line(raw: str) -> Optional[ParseResult]:
    """Parses one line. Returns None for blank lines, comments and code fences."""
    line = raw.strip()
    if not line or line.startswith("```") or line.startswith("//") or line == "#" or line.startswith("# "):
        return None
    m = _LIST_MARKER.match(line)
    if m:
        line = line[m.end():]
    if len(line) >= 2 and line.startswith("`") and line.endswith("`"):
        line = line[1:-1].strip()
    if not line:
        return None
    markup = tool_call_markup(line)
    if markup is not None:
        return None if not markup else parse_line(markup)

    tokens = tokenize(line)
    if not tokens:
        return None
    first = tokens[0]
    command = first.text.lower()
    while len(command) > 1 and command[-1] in ":.!":
        command = command[:-1]
    c = ArgCursor(line, tokens[1:])

    if command in ("click", "tap", "leftclick", "left-click", "left_click"):
        return _parse_click(c, line, 1, MouseButton.LEFT)
    if command in ("doubleclick", "double-click", "double_click", "dblclick"):
        return _parse_click(c, line, 2, MouseButton.LEFT)
    if command in ("tripleclick", "triple-click", "triple_click"):
        return _parse_click(c, line, 3, MouseButton.LEFT)
    if command in ("rightclick", "right-click", "right_click", "contextclick"):
        return _parse_click(c, line, 1, MouseButton.RIGHT)
    if command in ("middleclick", "middle-click"):
        return _parse_click(c, line, 1, MouseButton.MIDDLE)

    if command in ("move", "hover", "mouse", "moveto", "mouseto"):
        t = c.target()
        if t is None:
            return Invalid(line, "move needs a target like #12 or 640,400")
        return ParsedAction(Move(t))

    if command in ("drag", "dragto"):
        a = c.target()
        if a is None:
            return Invalid(line, "drag needs two targets: drag #3 #9")
        c.skip({"to", "->", "→"})
        b = c.target()
        if b is None:
            return Invalid(line, "drag needs two targets: drag #3 #9")
        return ParsedAction(Drag(a, b))

    if command in ("scroll", "swipe"):
        return _parse_scroll(c, line)

    if command in ("type", "write", "input", "enter_text", "typetext"):
        if _looks_like_sentence(first, c, line):
            return Prose(line)
        checked = c.rest_as_string_checked()
        if checked is None or not checked[0]:
            return Invalid(line, 'type needs text: type "hello"')
        text, unterminated = checked
        if unterminated:
            return Invalid(line, UNTERMINATED_QUOTE_REASON)
        return ParsedAction(Type(text))

    if command in ("set", "fill", "replace", "settext"):
        t = c.target()
        if t is None:
            return Invalid(line, 'set needs a target and text: set #7 "hello"')
        c.skip({"to", "="})
        checked = c.rest_as_string_checked() or ("", False)
        if checked[1]:
            return Invalid(line, UNTERMINATED_QUOTE_REASON)
        return ParsedAction(Set(t, checked[0]))

    if command in ("key", "keys", "press", "hotkey", "shortcut", "keypress", "keystroke"):
        return _parse_keys(c, line)

    if command in ("open", "launch", "goto", "go", "navigate", "visit", "activate"):
        c.skip({"to", "app"})
        nxt = c.peek()
        if first.text[:1].isupper() and nxt is not None and not nxt.quoted \
                and nxt.text.lower() in _SENTENCE_STARTERS:
            return Prose(line)
        target = c.rest_as_string()
        if not target:
            return Invalid(line, 'open needs an app name or URL: open "Firefox"')
        return ParsedAction(Open(target))

    if command in ("wait", "sleep", "pause", "delay"):
        ms = c.duration()
        if ms is None:
            ms = 500
        return ParsedAction(Wait(min(max(ms, 0), 15_000)))

    if command in ("look", "observe", "refresh", "inspect"):
        rest = (c.rest_as_string() or "").lower()
        shot = any(w in rest for w in ("screenshot", "image", "shot", "screen"))
        return ParsedAction(Look(shot))

    if command in ("screenshot", "snap", "capture"):
        return ParsedAction(Look(True))

    if command in ("say", "tell", "reply", "answer", "respond", "speak"):
        text = c.rest_as_string()
        if not text:
            return None
        return ParsedAction(Say(text))

    if command in ("circle", "ring", "mark"):
        return _parse_annotation(AnnotationKind.CIRCLE, c, line)
    if command in ("arrow", "point", "pointer", "pointto", "point-to", "point_to", "indicate"):
        return _parse_annotation(AnnotationKind.ARROW, c, line)
    if command in ("box", "rect", "rectangle", "outline", "frame"):
        return _parse_annotation(AnnotationKind.BOX, c, line)
    if command in ("highlight", "hl", "emphasize"):
        return _parse_annotation(AnnotationKind.HIGHLIGHT, c, line)
    if command in ("note", "label", "caption", "bubble", "annotate", "text"):
        return _parse_note(c, line)
    if command in ("draw", "path", "line", "scribble", "sketch", "polyline"):
        return _parse_draw(c, line)
    if command in ("clear", "erase", "cleanup", "clearall", "clear-annotations", "clear_annotations"):
        return ParsedAction(ClearAnnotations())

    if command in ("confirm", "ask", "approve", "askuser", "ask_user"):
        text = c.rest_as_string()
        return ParsedAction(Confirm(text if text else "Continue?"))

    if command in ("done", "finish", "finished", "complete", "completed", "end", "stop", "exit"):
        return ParsedAction(Done())

    # Natural language slipped in ("Sure! Opening Firefox."). Show it rather than fail.
    if first.text[:1].isalpha() and (" " in line or line[-1:] in (".", "!", "?")):
        return Prose(line)
    return Invalid(line, f'unknown command "{first.text}"')


class StreamingActionParser:
    """Splits a streaming reply into lines and parses each complete line as soon as it arrives, so
    actions can run while the model is still writing."""

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, chunk: str) -> List[ParseResult]:
        self._buffer += chunk
        results: List[ParseResult] = []
        while True:
            idx = _first_newline(self._buffer)
            if idx < 0:
                break
            line = self._buffer[:idx]
            self._buffer = self._buffer[idx + 1:]
            r = parse_line(line)
            if r is not None:
                results.append(r)
        return results

    def finish(self) -> List[ParseResult]:
        buf, self._buffer = self._buffer, ""
        r = parse_line(buf)
        return [] if r is None else [r]

    def reset(self) -> None:
        self._buffer = ""

    @property
    def pending(self) -> str:
        return self._buffer


def _first_newline(s: str) -> int:
    best = -1
    for ch in ("\n", "\r", " ", " ", "\x85", "\x0b", "\x0c"):
        i = s.find(ch)
        if i >= 0 and (best < 0 or i < best):
            best = i
    return best
