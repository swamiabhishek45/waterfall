"""The command bar: a small capsule at the top of the screen. Type (or speak) an instruction and press
Return; while a task runs it shows what Waterfall is doing, takes follow-up instructions (steering), asks
for your OK before risky steps, and stops on Stop or Escape twice."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from PySide6.QtCore import QRect, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QFontMetrics, QGuiApplication, QKeyEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QLabel, QLineEdit, QMenu, QPushButton, QSizePolicy,
                               QTextBrowser, QToolButton, QVBoxLayout, QWidget)

from .. import APP_NAME

RESTING_WIDTH = 260
EXPANDED_WIDTH = 560
TOP_INSET = 8
SIDE_INSET = 12
HEADLINE_MIN_INTERVAL = 0.25
DOUBLE_ESCAPE_WINDOW = 1.0

BUSY_PHASES = {"starting", "thinking", "acting", "confirming", "paused"}


def collapse_delay(words: int) -> float:
    return min(30.0, max(8.0, words / 3.5))


def word_count(text: Optional[str]) -> int:
    return len(text.split()) if text else 0


def elapsed_text(seconds: float) -> str:
    total = max(0, int(seconds))
    return f"{total // 60}:{total % 60:02d}"


def stripping_element_ids(text: str) -> str:
    return re.sub(r"#\d+\s*(?=“)", "", text)


@dataclass
class Message:
    role: str  # user | agent | error
    text: str
    is_steer: bool = False
    id: int = 0


@dataclass
class EscapeResult:
    decline_confirmation: bool = False
    stop_task: bool = False
    arm_stop: bool = False
    consumed_by_stop: bool = False
    clear_input: bool = False
    dismiss_error: bool = False
    hide: bool = False


class EscapeArming:
    """Two Escape presses within a second stop a busy task; the first one arms it."""

    def __init__(self):
        self.armed_at: Optional[float] = None

    def press(self, now: float) -> bool:
        if self.armed_at is not None and 0 <= now - self.armed_at < DOUBLE_ESCAPE_WINDOW:
            self.armed_at = None
            return True
        self.armed_at = now
        return False

    def is_armed(self, now: float) -> bool:
        return self.armed_at is not None and 0 <= now - self.armed_at < DOUBLE_ESCAPE_WINDOW

    def reset(self) -> None:
        self.armed_at = None

    def handle(self, now: float, confirming: bool, busy: bool, has_input: bool, shows_error: bool) -> EscapeResult:
        r = EscapeResult()
        if confirming:
            r.decline_confirmation = True
            return r
        if busy:
            if self.press(now):
                r.stop_task = True
                return r
            r.arm_stop = True
        elif self.is_armed(now):
            self.reset()
            r.consumed_by_stop = True
            return r
        if has_input:
            r.clear_input = True
        elif shows_error:
            r.dismiss_error = True
        elif not busy:
            r.hide = True
        return r


def resolve_surface(confirming: bool, listening: bool, settling: bool, busy: bool, panel_is_key: bool,
                    has_input: bool, newest_is_error: bool, error_dismissed: bool, message_count: int,
                    has_outcome: bool) -> str:
    if confirming:
        return "confirming"
    if listening:
        return "steering" if busy else "listening"
    if settling:
        return "transcribing"
    if busy:
        return "steering" if (panel_is_key or has_input) else "working"
    if newest_is_error and not error_dismissed:
        return "error"
    if panel_is_key:
        return "conversation" if message_count > 1 else "typing"
    if has_outcome:
        return "finished"
    if has_input:
        return "typing"
    return "resting"


BG = QColor(24, 24, 27, 238)
BORDER = QColor(255, 255, 255, 34)
TEXT = "#f4f4f5"
DIM = "#a1a1aa"
ACCENT = QColor("#38bdf8")
DANGER = "#f87171"


class _GlyphView(QWidget):
    """The status glyph at the left of the bar: a waterfall drop that breathes while working."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(22, 22)
        self.state = "resting"
        self._t = 0.0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(50)

    def _tick(self):
        self._t += 0.05
        if self.state in ("working", "steering", "transcribing", "listening", "confirming"):
            self.update()

    def set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            self.update()

    def paintEvent(self, _):
        import math
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c = QColor(ACCENT)
        if self.state == "error":
            c = QColor(DANGER)
        elif self.state == "confirming":
            c = QColor("#fbbf24")
        elif self.state in ("resting", "typing", "finished", "conversation"):
            c = QColor("#e4e4e7")
        busy = self.state in ("working", "steering", "transcribing", "listening", "confirming")
        scale = 1.0 + (0.12 * math.sin(self._t * 4) if busy else 0)
        w = 10 * scale
        cx, cy = 11, 12
        path = QPainterPath()
        path.moveTo(cx, cy - w)
        path.cubicTo(cx + w * 0.9, cy - w * 0.1, cx + w * 0.75, cy + w * 0.8, cx, cy + w * 0.8)
        path.cubicTo(cx - w * 0.75, cy + w * 0.8, cx - w * 0.9, cy - w * 0.1, cx, cy - w)
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        p.drawPath(path)
        if busy:
            p.setPen(QPen(QColor(c.red(), c.green(), c.blue(), 110), 2))
            p.setBrush(Qt.NoBrush)
            start = int((self._t * 360 * 0.8) % 360) * 16
            p.drawArc(QRect(1, 2, 20, 20), start, 100 * 16)


class _Field(QLineEdit):
    escape = Signal()
    up = Signal()

    def keyPressEvent(self, e: QKeyEvent):
        if e.key() == Qt.Key_Escape:
            self.escape.emit()
            return
        if e.key() == Qt.Key_Up and not self.text():
            self.up.emit()
            return
        super().keyPressEvent(e)


def _button(text: str, tooltip: str = "", primary: bool = False, danger: bool = False) -> QPushButton:
    b = QPushButton(text)
    b.setCursor(Qt.PointingHandCursor)
    b.setToolTip(tooltip)
    bg = "#0ea5e9" if primary else ("#7f1d1d" if danger else "rgba(255,255,255,0.10)")
    hover = "#38bdf8" if primary else ("#991b1b" if danger else "rgba(255,255,255,0.18)")
    b.setStyleSheet(f"""
        QPushButton {{ background: {bg}; color: {TEXT}; border: none; border-radius: 10px; padding: 4px 12px;
                       font-size: 12px; font-weight: 500; }}
        QPushButton:hover {{ background: {hover}; }}
        QPushButton:disabled {{ color: #71717a; }}
    """)
    return b


class CommandBar(QWidget):
    """Signals are emitted on the Qt thread; the app forwards them to the agent."""

    submitted = Signal(str)
    stop_requested = Signal()
    confirm_answered = Signal(bool)
    voice_toggled = Signal()
    new_conversation = Signal()
    settings_requested = Signal()
    model_selected = Signal(str)
    retry_requested = Signal(str)
    key_focus_changed = Signal(bool)

    def __init__(self, model_menu: Callable[[], List[Tuple[str, List[Tuple[str, str]]]]],
                 current_model: Callable[[], Tuple[str, str]], hotkey_name: str = "Ctrl+Alt+Space",
                 anchor: str = "center"):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating, False)
        self.setWindowTitle(f"{APP_NAME}")
        self.model_menu = model_menu
        self.current_model = current_model
        self.hotkey_name = hotkey_name
        self.anchor = anchor

        self.phase = "idle"
        self.messages: List[Message] = []
        self._next_id = 0
        self.activity: Optional[str] = None
        self.confirmation: Optional[str] = None
        self.listening = False
        self.settling_transcript: Optional[str] = None
        self.outcome: Optional[str] = None
        self.error_dismissed = False
        self.task_error_id: Optional[int] = None
        self.task_started_at: Optional[float] = None
        self.setup_hint: Optional[str] = None
        self.stop_requested_flag = False
        self.auto_shown = False
        self.panel_is_key = False
        self.escape = EscapeArming()
        self.history: List[str] = []
        self._history_index = -1
        self._last_headline_at = 0.0
        self._pending_headline: Optional[str] = None
        self.surface = "resting"
        self.metrics_text: Optional[str] = None

        self._build()
        self._collapse_timer = QTimer(self)
        self._collapse_timer.setSingleShot(True)
        self._collapse_timer.timeout.connect(self._collapse_finished)
        self._clock = QTimer(self)
        self._clock.timeout.connect(self._refresh_clock)
        self._clock.start(500)
        self._headline_timer = QTimer(self)
        self._headline_timer.setSingleShot(True)
        self._headline_timer.timeout.connect(self._flush_headline)
        QApplication.instance().focusChanged.connect(self._focus_changed)
        self._refresh()

    # MARK: Building

    def _build(self):
        self.setStyleSheet(f"QLabel {{ color: {TEXT}; }}")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 8, 10, 10)
        outer.setSpacing(6)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.glyph = _GlyphView()
        row.addWidget(self.glyph)

        self.field = _Field()
        self.field.setPlaceholderText(f"Ask {APP_NAME}")
        self.field.setFrame(False)
        self.field.setStyleSheet(f"QLineEdit {{ background: transparent; color: {TEXT}; font-size: 14px; border: none;"
                                 f" selection-background-color: #0369a1; }}")
        self.field.returnPressed.connect(self._on_return)
        self.field.escape.connect(self._on_escape)
        self.field.up.connect(self._recall_previous)
        self.field.textEdited.connect(self._text_edited)
        row.addWidget(self.field, 1)

        self.headline = QLabel()
        self.headline.setStyleSheet(f"color: {TEXT}; font-size: 13px;")
        self.headline.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.headline.setMinimumWidth(10)
        self.headline.mousePressEvent = lambda e: self.focus_field()
        row.addWidget(self.headline, 1)

        self.clock = QLabel()
        self.clock.setStyleSheet(f"color: {DIM}; font-size: 11px;")
        row.addWidget(self.clock)

        self.model_button = QToolButton()
        self.model_button.setCursor(Qt.PointingHandCursor)
        self.model_button.setPopupMode(QToolButton.InstantPopup)
        self.model_button.setStyleSheet(f"""
            QToolButton {{ color: {DIM}; background: rgba(255,255,255,0.07); border: none; border-radius: 9px;
                           padding: 2px 8px; font-size: 11px; }}
            QToolButton:hover {{ background: rgba(255,255,255,0.14); color: {TEXT}; }}
            QToolButton::menu-indicator {{ image: none; }}
        """)
        self.model_menu_widget = QMenu(self)
        self.model_menu_widget.aboutToShow.connect(self._fill_model_menu)
        self.model_button.setMenu(self.model_menu_widget)
        row.addWidget(self.model_button)

        self.mic_button = QToolButton()
        self.mic_button.setText("🎤")
        self.mic_button.setToolTip("Speak an instruction")
        self.mic_button.setCursor(Qt.PointingHandCursor)
        self.mic_button.setStyleSheet("QToolButton { background: transparent; border: none; font-size: 14px; color: #e4e4e7; }"
                                      "QToolButton:hover { background: rgba(255,255,255,0.12); border-radius: 9px; }")
        self.mic_button.clicked.connect(self.voice_toggled.emit)
        row.addWidget(self.mic_button)

        self.stop_button = _button("Stop", "Stop the task (Esc twice)", danger=True)
        self.stop_button.clicked.connect(self._stop_clicked)
        row.addWidget(self.stop_button)

        self.min_button = QToolButton()
        self.min_button.setText("✕")
        self.min_button.setToolTip(f"Hide ({self.hotkey_name} shows it again)")
        self.min_button.setCursor(Qt.PointingHandCursor)
        self.min_button.setStyleSheet(f"QToolButton {{ background: transparent; border: none; color: {DIM}; font-size: 12px; }}"
                                      f"QToolButton:hover {{ color: {TEXT}; }}")
        self.min_button.clicked.connect(self.hide_bar)
        row.addWidget(self.min_button)
        outer.addLayout(row)

        # The sheet below the row: reply, history, confirmation, error.
        self.sheet = QWidget()
        sheet = QVBoxLayout(self.sheet)
        sheet.setContentsMargins(4, 0, 4, 0)
        sheet.setSpacing(8)
        self.body = QTextBrowser()
        self.body.setOpenExternalLinks(True)
        self.body.setFrameShape(QTextBrowser.NoFrame)
        self.body.setStyleSheet(f"QTextBrowser {{ background: transparent; color: {TEXT}; font-size: 13px; }}")
        self.body.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.body.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sheet.addWidget(self.body)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.deny_button = _button("Deny  Esc")
        self.deny_button.clicked.connect(lambda: self._answer(False))
        self.allow_button = _button("Allow  ↵", primary=True)
        self.allow_button.clicked.connect(lambda: self._answer(True))
        self.retry_button = _button("Try Again", primary=True)
        self.retry_button.clicked.connect(self._retry)
        self.new_button = _button("New conversation")
        self.new_button.clicked.connect(self._new_conversation_clicked)
        self.settings_button = _button("Settings")
        self.settings_button.clicked.connect(self.settings_requested.emit)
        for b in (self.new_button, self.settings_button, self.retry_button, self.deny_button, self.allow_button):
            buttons.addWidget(b)
        sheet.addLayout(buttons)
        self.footer = QLabel()
        self.footer.setStyleSheet(f"color: {DIM}; font-size: 11px;")
        sheet.addWidget(self.footer)
        outer.addWidget(self.sheet)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.rect().adjusted(1, 1, -1, -1)
        radius = 22 if not self.sheet.isVisible() else 18
        path = QPainterPath()
        path.addRoundedRect(r, radius, radius)
        p.fillPath(path, BG)
        p.setPen(QPen(BORDER, 1))
        p.drawPath(path)

    # MARK: Public API (Qt thread)

    def show_bar(self, activate: bool = True) -> None:
        self._place()
        if activate:
            self.setAttribute(Qt.WA_ShowWithoutActivating, False)
            self.show()
            self.raise_()
            self.activateWindow()
            self.focus_field()
        else:
            self.setAttribute(Qt.WA_ShowWithoutActivating, True)
            self.show()
            self.raise_()

    def hide_bar(self) -> None:
        self.auto_shown = False
        self.hide()

    def toggle(self) -> None:
        if self.isVisible() and self.panel_is_key:
            if self.phase in BUSY_PHASES:
                self.focus_field()
                return
            self.hide_bar()
        else:
            self.show_bar(True)

    def focus_field(self) -> None:
        self.activateWindow()
        self.field.setFocus(Qt.OtherFocusReason)

    def set_phase(self, phase: str, error: Optional[str] = None) -> None:
        was_busy = self.phase in BUSY_PHASES
        self.phase = phase
        busy = phase in BUSY_PHASES
        if busy and not was_busy:
            self.outcome = None
            self.task_started_at = time.monotonic()
            self.stop_requested_flag = False
            self._collapse_timer.stop()
            if not self.isVisible():
                self.auto_shown = True
                self.show_bar(False)
        if not busy and was_busy:
            self.task_started_at = None
            self.escape_armed = False
            if phase == "error":
                if error:
                    self.append("error", error)
                    self.task_error_id = self.messages[-1].id if self.messages else None
            else:
                self.outcome = "stopped" if self.stop_requested_flag else "done"
                reply = self.latest_reply()
                self._collapse_timer.start(int(collapse_delay(word_count(reply.text if reply else "")) * 1000))
        if phase != "confirming":
            self.confirmation = None
        self._refresh()

    def set_activity(self, text: Optional[str]) -> None:
        text = stripping_element_ids(text.strip()) if text else None
        now = time.monotonic()
        if text and now - self._last_headline_at < HEADLINE_MIN_INTERVAL:
            self._pending_headline = text
            if not self._headline_timer.isActive():
                self._headline_timer.start(int((HEADLINE_MIN_INTERVAL - (now - self._last_headline_at)) * 1000) + 1)
            return
        self._last_headline_at = now
        self.activity = text
        self._refresh()

    def _flush_headline(self):
        if self._pending_headline is not None:
            self._last_headline_at = time.monotonic()
            self.activity = self._pending_headline
            self._pending_headline = None
            self._refresh()

    def append(self, role: str, text: str, is_steer: bool = False) -> None:
        t = text.strip()
        if not t:
            return
        self._next_id += 1
        self.messages.append(Message(role, t, is_steer, self._next_id))
        del self.messages[:-200]
        if role == "error":
            self.error_dismissed = False
            if not self.isVisible():
                self.auto_shown = True
                self.show_bar(False)
        self._refresh()

    def ask(self, question: str) -> None:
        self.confirmation = question
        if not self.isVisible():
            self.show_bar(False)
        self._refresh()

    def set_listening(self, on: bool) -> None:
        self.listening = on
        self._refresh()

    def set_live_transcript(self, text: Optional[str]) -> None:
        if text is not None:
            self.field.setText(text)
            self.field.end(False)

    def set_setup_hint(self, hint: Optional[str]) -> None:
        self.setup_hint = hint
        self._refresh()

    def set_metrics(self, text: Optional[str]) -> None:
        self.metrics_text = text
        self._refresh()

    MIC_STYLE = ("QToolButton {{ background: {bg}; border: none; border-radius: 9px; font-size: 14px; color: #e4e4e7;"
                 " padding: 0 3px; }} QToolButton:hover {{ background: rgba(255,255,255,0.12); }}")

    def set_voice_available(self, available: bool, why: str = "") -> None:
        self.mic_button.setEnabled(available)
        if not getattr(self, "handsfree", False):
            self.mic_button.setToolTip("Speak an instruction" if available else (why or "Voice input isn't set up"))

    def set_handsfree(self, on: bool, paused: bool = False) -> None:
        """Hands-free listening: the mic button shows it's on (click to pause)."""
        self.handsfree = on
        if on:
            self.mic_button.setStyleSheet(self.MIC_STYLE.format(bg="rgba(14,165,233,0.45)"))
            self.mic_button.setToolTip("Listening hands-free — just speak. Click to pause.")
        else:
            self.mic_button.setStyleSheet(self.MIC_STYLE.format(bg="transparent"))
            self.mic_button.setToolTip("Hands-free listening is paused — click to resume" if paused
                                       else "Speak an instruction")
        self._refresh()

    def latest_reply(self) -> Optional[Message]:
        for m in reversed(self.messages):
            if m.role == "agent":
                return m
        return None

    def newest_error(self) -> Optional[Message]:
        return self.messages[-1] if self.messages and self.messages[-1].role == "error" else None

    def reset_conversation(self, instruction: Optional[str]) -> None:
        self.messages.clear()
        if instruction:
            self.append("user", instruction)
        self._refresh()

    # MARK: Events

    def _on_return(self):
        if self.confirmation is not None:
            self._answer(True)
            return
        text = self.field.text().strip()
        if not text:
            return
        self.field.clear()
        self.history.append(text)
        del self.history[:-50]
        self._history_index = -1
        busy = self.phase in BUSY_PHASES
        if not busy:
            self.messages.clear()
            self.outcome = None
            self._collapse_timer.stop()
        self.append("user", text, is_steer=busy)
        self.error_dismissed = True
        self.submitted.emit(text)

    def _recall_previous(self):
        if not self.history:
            return
        self._history_index = len(self.history) - 1 if self._history_index < 0 else max(0, self._history_index - 1)
        self.field.setText(self.history[self._history_index])

    def _text_edited(self, _):
        if self.newest_error() is not None:
            self.error_dismissed = True
        self._refresh()

    def _on_escape(self):
        r = self.escape.handle(time.monotonic(), self.confirmation is not None, self.phase in BUSY_PHASES,
                               bool(self.field.text()), self.surface == "error")
        if r.decline_confirmation:
            self._answer(False)
            return
        if r.stop_task:
            self._stop_clicked()
            return
        if r.consumed_by_stop:
            return
        if r.arm_stop:
            self.footer.setText("Press Esc again to stop")
            QTimer.singleShot(int(DOUBLE_ESCAPE_WINDOW * 1000), self._refresh)
        if r.clear_input:
            self.field.clear()
        elif r.dismiss_error:
            self.error_dismissed = True
        elif r.hide:
            self.hide_bar()
        self._refresh()

    def keyPressEvent(self, e: QKeyEvent):
        if e.key() == Qt.Key_Escape:
            self._on_escape()
            return
        if e.key() in (Qt.Key_Return, Qt.Key_Enter) and self.confirmation is not None:
            self._answer(True)
            return
        super().keyPressEvent(e)

    def _answer(self, yes: bool):
        if self.confirmation is None:
            return
        self.confirmation = None
        self.confirm_answered.emit(yes)
        self._refresh()

    def _stop_clicked(self):
        self.stop_requested_flag = True
        self.escape.reset()
        self.stop_requested.emit()

    def _retry(self):
        instr = self.retry_instruction()
        if instr:
            self.messages.clear()
            self.append("user", instr)
            self.retry_requested.emit(instr)

    def _new_conversation_clicked(self):
        self.messages.clear()
        self.outcome = None
        self.new_conversation.emit()
        self._refresh()

    def retry_instruction(self) -> Optional[str]:
        if self.phase != "error" or not self.messages:
            return None
        last = self.messages[-1]
        if last.role != "error" or last.id != self.task_error_id:
            return None
        for m in reversed(self.messages):
            if m.role == "user" and not m.is_steer:
                return m.text
        return None

    def _focus_changed(self, _old, _new):
        key = self.isActiveWindow()
        if key != self.panel_is_key:
            self.panel_is_key = key
            self.key_focus_changed.emit(key)
            self._refresh()

    def _collapse_finished(self):
        self.outcome = None
        if self.auto_shown and not self.panel_is_key:
            self.hide_bar()
        self._refresh()

    def _refresh_clock(self):
        if self.task_started_at is not None and self.phase in BUSY_PHASES:
            self.clock.setText(elapsed_text(time.monotonic() - self.task_started_at))
            self.clock.show()
        else:
            self.clock.hide()

    def _fill_model_menu(self):
        m = self.model_menu_widget
        m.clear()
        current = self.current_model()[0]
        for title, items in self.model_menu():
            if not items:
                continue
            m.addSection(title)
            for mid, label in items:
                a = QAction(label, m)
                a.setCheckable(True)
                a.setChecked(mid == current)
                a.triggered.connect(lambda _=False, mid=mid: self.model_selected.emit(mid))
                m.addAction(a)
        m.addSeparator()
        a = QAction("New conversation", m)
        a.triggered.connect(self._new_conversation_clicked)
        m.addAction(a)
        a = QAction(f"{APP_NAME} Settings…", m)
        a.triggered.connect(self.settings_requested.emit)
        m.addAction(a)

    # MARK: Rendering

    def headline_text(self) -> Tuple[str, bool]:
        s = self.surface
        if s == "confirming":
            return ("Needs your OK", True)
        if s == "error":
            e = self.newest_error()
            return ("Couldn't finish" if e is not None and e.id == self.task_error_id else "Something needs attention", True)
        if s == "finished":
            return ("Stopped" if self.outcome == "stopped" else "Done", True)
        if self.phase == "paused":
            return ("Paused while you use the mouse", False)
        if self.activity:
            return (self.activity, True)
        return ("Starting…" if self.phase == "starting" else "Thinking…", False)

    def _refresh(self):
        busy = self.phase in BUSY_PHASES
        self.surface = resolve_surface(self.confirmation is not None, self.listening, self.settling_transcript is not None,
                                       busy, self.panel_is_key, bool(self.field.text()),
                                       bool(self.messages) and self.messages[-1].role == "error", self.error_dismissed,
                                       len(self.messages), self.outcome is not None)
        s = self.surface
        self.glyph.set_state(s)
        name, detail = self.current_model()
        self.model_button.setText(name + " ▾")
        self.model_button.setToolTip(detail)
        typing_mode = s in ("resting", "typing", "conversation", "listening", "steering", "transcribing")
        show_field = typing_mode and not (s == "steering" and not self.panel_is_key and not self.field.text())
        if s == "resting" and not self.panel_is_key:
            show_field = True
        self.field.setVisible(show_field)
        # While steering with an empty field, the field stays narrow so the headline keeps its room.
        compact = s == "steering" and not self.field.text()
        self.field.setMaximumWidth(170 if compact else 16777215)
        if busy:
            self.field.setPlaceholderText("Steer · Esc Esc stops" if compact else
                                          "Tell it something else, or Esc twice to stop")
        else:
            self.field.setPlaceholderText(f"Ask {APP_NAME}" + ("" if self.panel_is_key else f"  ·  {self.hotkey_name}"))
        text, emphasized = self.headline_text()
        show_headline = not show_field or (s == "steering")
        self.headline.setVisible(show_headline and s not in ("resting", "typing", "conversation"))
        if self.headline.isVisible():
            fm = QFontMetrics(self.headline.font())
            avail = max(80, EXPANDED_WIDTH - 200 - (0 if not show_field else 180))
            self.headline.setText(fm.elidedText(text, Qt.ElideRight, avail))
            self.headline.setToolTip(text)
            self.headline.setStyleSheet(f"color: {TEXT if emphasized else DIM}; font-size: 13px;"
                                        f" font-weight: {600 if emphasized else 400};")
        self.stop_button.setVisible(busy)
        self.model_button.setVisible(s in ("resting", "typing", "conversation", "finished", "error") or not busy)
        self.mic_button.setVisible(not busy or self.panel_is_key or getattr(self, "handsfree", False))
        self.min_button.setVisible(not busy)

        # Sheet
        html = ""
        show_sheet = False
        self.deny_button.hide()
        self.allow_button.hide()
        self.retry_button.hide()
        self.new_button.hide()
        self.settings_button.hide()
        footer = ""
        if s == "confirming":
            show_sheet = True
            html = f"<p style='font-size:14px'>{_esc(self.confirmation or '')}</p>"
            self.deny_button.show()
            self.allow_button.show()
        elif s == "error":
            e = self.newest_error()
            if e is not None:
                show_sheet = True
                html = f"<p style='color:{DANGER}'>{_rich(e.text)}</p>"
                if self.retry_instruction():
                    self.retry_button.show()
                if "Settings" in e.text:
                    self.settings_button.show()
        elif s in ("conversation",) or (s == "steering" and self.panel_is_key and len(self.messages) > 1):
            show_sheet = True
            parts = []
            for m in self.messages[-30:]:
                if m.role == "user":
                    parts.append(f"<p style='color:{DIM}'>{'↳ ' if m.is_steer else '› '}{_esc(m.text)}</p>")
                elif m.role == "agent":
                    parts.append(f"<p>{_rich(m.text)}</p>")
                else:
                    parts.append(f"<p style='color:{DANGER}'>{_rich(m.text)}</p>")
            html = "".join(parts)
            if not busy:
                self.new_button.show()
        elif s in ("working", "finished", "steering"):
            r = self.latest_reply()
            if r is not None:
                show_sheet = True
                html = f"<p>{_rich(r.text)}</p>"
        elif s == "typing" and self.setup_hint:
            show_sheet = True
            html = f"<p style='color:#fbbf24'>{_rich(self.setup_hint)}</p>"
            self.settings_button.show()
        if s in ("finished",) and self.metrics_text:
            footer = self.metrics_text
        if self.escape.is_armed(time.monotonic()) and busy:
            footer = "Press Esc again to stop"
        self.footer.setText(footer)
        self.footer.setVisible(bool(footer))
        self.body.setHtml(html)
        self.sheet.setVisible(show_sheet)
        width = RESTING_WIDTH if s == "resting" and not self.panel_is_key else EXPANDED_WIDTH
        screen = self._screen_rect()
        width = min(width, screen.width() - 2 * SIDE_INSET)
        if show_sheet:
            self.body.document().setTextWidth(width - 40)
            doc_h = int(self.body.document().size().height()) + 6
            self.body.setFixedHeight(max(24, min(doc_h, 320)))
        self.setFixedWidth(width)
        self.adjustSize()
        self._place()
        self._refresh_clock()
        self.update()

    def _screen_rect(self) -> QRect:
        screen = QGuiApplication.primaryScreen()
        return screen.availableGeometry() if screen else QRect(0, 0, 1920, 1080)

    def _place(self):
        r = self._screen_rect()
        w = self.width()
        if self.anchor == "leading":
            x = r.left() + SIDE_INSET
        elif self.anchor == "trailing":
            x = r.right() - SIDE_INSET - w
        else:
            x = r.left() + (r.width() - w) // 2
        self.move(x, r.top() + TOP_INSET)

    def frame_on_screen(self) -> QRect:
        return self.frameGeometry()


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")


_CMD = re.compile(r"\bclaude (?:auth (?:login|logout|status)|login|logout|update|doctor|setup-token)\b|"
                  r"\bnpm (?:install|i) -g @anthropic-ai/claude-code\b")


def _rich(text: str) -> str:
    """Backticked text and known commands in monospace."""
    out = []
    for i, part in enumerate(text.split("`")):
        if i % 2 == 1:
            out.append(f"<code style='background:rgba(255,255,255,0.08)'>{_esc(part)}</code>")
        else:
            e = _esc(part)
            e = _CMD.sub(lambda m: f"<code style='background:rgba(255,255,255,0.08)'>{m.group(0)}</code>", e)
            out.append(e)
    return "".join(out)

