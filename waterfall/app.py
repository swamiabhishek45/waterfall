"""The Waterfall app: wires perception, the executor, the model session and the agent loop (on an asyncio
thread) to the Qt UI (command bar, overlay, tray, settings) on the main thread."""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
import re
import sys
import threading
import time
from typing import Any, Callable, Optional, Sequence, Tuple

from . import APP_ID, APP_NAME
from .core.actions import Open, Rect
from .core.agent import AgentController, AgentUI, Phase, TurnMetrics
from .core.instant import instant_actions
from .core.launch import ALIASES, normalize
from .executor import ActionExecutor, ExecutorHost, ResolvedAnnotation
from .models.factory import backend_kind, make_session, setup_problem
from .perception import PerceptionEngine
from .platform import get_desktop
from .platform.base import Desktop
from .settings import AppSettings, KeyStore, model_menu, short_name

log = logging.getLogger("waterfall.app")

IPC_NAME = f"{APP_ID}-{os.getuid() if hasattr(os, 'getuid') else os.environ.get('USERNAME', 'user')}"


def prepare_qt_environment() -> None:
    """Overlays and an always-on-top bar need X11 window control: on a Wayland session use XWayland."""
    if sys.platform.startswith("linux") and os.environ.get("WAYLAND_DISPLAY") and os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
    os.environ.setdefault("QT_ACCESSIBILITY", "0")  # Waterfall's own windows stay out of the tree it reads
    # GNOME sets QT_ACCESSIBILITY=1; Qt then logs a harmless warning whenever a screen reader client asks it
    # for something it doesn't implement.
    rules = os.environ.get("QT_LOGGING_RULES", "")
    if "qt.accessibility.atspi" not in rules:
        os.environ["QT_LOGGING_RULES"] = ";".join(r for r in (rules, "qt.accessibility.atspi.warning=false") if r)


class AgentThread:
    """An asyncio loop on its own thread."""

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, name="waterfall-agent", daemon=True)
        self.ready = threading.Event()

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.ready.set()
        self.loop.run_forever()

    def start(self):
        self.thread.start()
        self.ready.wait()

    def call(self, fn: Callable, *args) -> None:
        self.loop.call_soon_threadsafe(fn, *args)

    def run(self, coro) -> "asyncio.Future":
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def stop(self):
        self.loop.call_soon_threadsafe(self.loop.stop)


class InputRecorder:
    """Wraps the desktop's input methods to remember when Waterfall last sent input, so the user's own input
    can be told apart from it (takeover detection) and the pointer position it left."""

    def __init__(self, desktop: Desktop):
        self.desktop = desktop
        self.last_injection = 0.0
        self.last_pointer: Optional[Tuple[float, float]] = None
        for name in ("move", "button", "scroll", "key", "modifier", "type_char", "press"):
            original = getattr(desktop, name, None)
            if original is None:
                continue
            setattr(desktop, name, self._wrap(name, original))

    def _wrap(self, name: str, fn: Callable) -> Callable:
        def wrapped(*args, **kwargs):
            self.last_injection = time.monotonic()
            try:
                return fn(*args, **kwargs)
            finally:
                self.last_injection = time.monotonic()
                if name == "move" and len(args) >= 2:
                    self.last_pointer = (float(args[0]), float(args[1]))
        return wrapped


class TakeoverMonitor:
    """Notices the user grabbing the mouse or keyboard while the agent works (input that isn't Waterfall's),
    and when they've been quiet again for a moment.

    Linux and Windows give no per-event view of other apps' input here, so this polls the session's idle
    time (any input resets it, Waterfall's own included: input within QUIET_AFTER_INJECTION of an injection
    is Waterfall's) and, where it is reliable, the pointer position. Like Freefall, a slight nudge of the
    mouse is not a takeover: movement must add up to MOVEMENT_THRESHOLD px within MOVEMENT_MEMORY s, while
    input without movement (a key, click or scroll) counts at once. Where the pointer can't be read (GNOME on
    Wayland without the helper extension), input must go on for SUSTAINED s instead, so one jiggle or
    touchpad brush doesn't stop the task."""

    POLL = 0.05
    QUIET_AFTER_INJECTION = 0.12
    MOVEMENT_THRESHOLD = 6.0
    MOVEMENT_MEMORY = 0.5
    IDLE_DELAY = 1.2
    RECENT_INPUT = 0.4  # idle time below this means the user touched the mouse or keyboard just now
    SUSTAINED = 0.25    # without a reliable pointer: inputs spread over this long count
    SUSTAINED_WINDOW = 0.8
    START_GRACE = 0.25   # input right after a task starts (letting go of the hotkey, leaving the mic button)

    def __init__(self, desktop: Desktop, recorder: InputRecorder, on_takeover: Callable[[], None],
                 on_idle: Callable[[], None]):
        self.desktop = desktop
        self.recorder = recorder
        self.on_takeover = on_takeover
        self.on_idle = on_idle
        self.agent_active = False
        self.taken_over = False
        self._last_real_input = 0.0
        self._task: Optional[asyncio.Task] = None
        self.enabled = True
        self._reset_tracking()

    def _reset_tracking(self) -> None:
        self._active_since = time.monotonic()
        self._last_input_at: Optional[float] = None  # when the latest user input happened (monotonic)
        self._input_times: list = []                 # distinct user input times, recent ones
        self._movement = 0.0
        self._last_movement_at = 0.0
        self._prev_pointer: Optional[Tuple[float, float]] = None

    def set_active(self, active: bool) -> None:
        if active == self.agent_active:
            return
        self.agent_active = active
        self.taken_over = False
        self._reset_tracking()
        if active and self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._run())

    async def _run(self):
        loop = asyncio.get_running_loop()
        try:
            while self.agent_active or self.taken_over:
                await asyncio.sleep(self.POLL)
                if not self.enabled:
                    continue
                fresh, takeover = await loop.run_in_executor(None, self.poll)
                now = time.monotonic()
                if self.taken_over:
                    if fresh:
                        self._last_real_input = now
                    elif now - self._last_real_input >= self.IDLE_DELAY:
                        self.taken_over = False
                        self._reset_tracking()
                        self._active_since = 0.0  # no start grace on resume
                        self.on_idle()
                elif takeover and self.agent_active:
                    self.taken_over = True
                    self._last_real_input = now
                    self.on_takeover()
        finally:
            self._task = None

    def poll(self) -> Tuple[bool, bool]:
        """(the user gave input since the last poll, that input amounts to a takeover)."""
        now = time.monotonic()
        last_injection = self.recorder.last_injection
        try:
            pointer = self.desktop.pointer() if self.desktop.pointer_reliable() else None
        except Exception:  # noqa: BLE001
            pointer = None
        prev, self._prev_pointer = self._prev_pointer, pointer
        if now - last_injection < self.QUIET_AFTER_INJECTION:
            self._input_times.clear()
            self._movement = 0.0
            self._prev_pointer = None  # the agent moved it
            return False, False
        try:
            idle = self.desktop.user_idle_seconds()
        except Exception:  # noqa: BLE001
            idle = None

        moved = 0.0
        if pointer is not None and prev is not None:
            moved = abs(pointer[0] - prev[0]) + abs(pointer[1] - prev[1])

        if idle is None:
            # No idle clock: only pointer movement can be seen.
            fresh = moved > 0
        else:
            at = now - idle
            fresh = idle < self.RECENT_INPUT and at > last_injection + 0.06 and (
                self._last_input_at is None or at - self._last_input_at > 0.02)
            if fresh:
                self._last_input_at = at
        if not fresh:
            return False, False
        if now - self._active_since < self.START_GRACE:
            return True, False

        if pointer is not None:
            if moved == 0 and idle is not None:
                return True, True  # input without movement: a key, click or scroll
            if now - self._last_movement_at > self.MOVEMENT_MEMORY:
                self._movement = 0.0
            self._last_movement_at = now
            self._movement += moved
            return True, self._movement > self.MOVEMENT_THRESHOLD

        # Pointer unknown: count input that goes on, not a single blip.
        at = self._last_input_at if self._last_input_at is not None else now
        self._input_times = [t for t in self._input_times if at - t <= self.SUSTAINED_WINDOW] + [at]
        return True, self._input_times[-1] - self._input_times[0] >= self.SUSTAINED


def make_bridge():
    from PySide6.QtCore import QObject, Signal

    class Bridge(QObject):
        phase = Signal(str, object)
        activity = Signal(object)
        said = Signal(str)
        error = Signal(str)
        ask = Signal(str)
        metrics = Signal(object)
        task_started = Signal(str)
        cursor = Signal(float, float, float)
        ripple = Signal(float, float)
        annotation = Signal(object)
        clear_annotations = Signal()
        resign_keyboard = Signal()
        mouse_through = Signal(bool)
        call = Signal(object)

    return Bridge()


class QtAgentUI(AgentUI):
    """AgentUI on the agent loop: forwards to the Qt thread through signals."""

    def __init__(self, app: "WaterfallApp"):
        self.app = app
        self._confirm: Optional[asyncio.Future] = None

    def phase_changed(self, phase: str, error: Optional[str] = None) -> None:
        self.app.bridge.phase.emit(phase, error)
        self.app.takeover.set_active(phase in Phase.BUSY and phase != Phase.CONFIRMING or phase == Phase.PAUSED)

    def activity(self, text: Optional[str]) -> None:
        self.app.bridge.activity.emit(text)

    def said(self, text: str) -> None:
        self.app.bridge.said.emit(text)

    def error(self, text: str) -> None:
        self.app.bridge.error.emit(text)

    async def confirm(self, question: str) -> bool:
        if self._confirm is not None and not self._confirm.done():
            self._confirm.set_result(False)
        fut = asyncio.get_running_loop().create_future()
        self._confirm = fut
        self.app.bridge.ask.emit(question)
        try:
            return await fut
        finally:
            if self._confirm is fut:
                self._confirm = None

    def answer(self, yes: bool) -> None:
        if self._confirm is not None and not self._confirm.done():
            self._confirm.set_result(yes)

    def metrics(self, m: TurnMetrics) -> None:
        self.app.bridge.metrics.emit(m)

    def task_started(self, instruction: str) -> None:
        self.app.bridge.task_started.emit(instruction)


class QtExecutorHost(ExecutorHost):
    def __init__(self, app: "WaterfallApp"):
        self.app = app
        self.bar_rect: Optional[Tuple[int, int, int, int]] = None  # updated from the Qt thread
        self.bar_visible = False
        self.bar_is_key = False
        self._done = threading.Event()

    # The executor works in screen pixels; Qt draws in logical pixels (they differ under Windows scaling).
    def _s(self) -> float:
        return self.app.ui_scale

    def move_agent_cursor(self, point, duration):
        s = self._s()
        self.app.bridge.cursor.emit(float(point[0]) / s, float(point[1]) / s, float(duration))

    def show_click_ripple(self, point):
        s = self._s()
        self.app.bridge.ripple.emit(float(point[0]) / s, float(point[1]) / s)

    def show_annotation(self, annotation: ResolvedAnnotation):
        s = self._s()
        if s != 1.0:
            rect = annotation.rect
            if rect is not None:
                rect = Rect(rect.x / s, rect.y / s, rect.w / s, rect.h / s)
            annotation = dataclasses.replace(annotation, rect=rect,
                                             points=[(px / s, py / s) for px, py in (annotation.points or [])])
        self.app.bridge.annotation.emit(annotation)

    def clear_annotations(self):
        self.app.bridge.clear_annotations.emit()

    def resign_keyboard(self) -> bool:
        if not (self.bar_visible and self.bar_is_key):
            return False
        self._done.clear()
        self.app.bridge.resign_keyboard.emit()
        self._done.wait(0.4)
        return True

    def let_mouse_through(self, points: Sequence[Tuple[float, float]]) -> Any:
        r = self.bar_rect
        if not self.bar_visible or r is None:
            return None
        s = self._s()
        x, y, w, h = (v * s for v in r)
        if not any(x - 8 <= px <= x + w + 8 and y - 8 <= py <= y + h + 8 for px, py in points):
            return None
        self._done.clear()
        self.app.bridge.mouse_through.emit(True)
        self._done.wait(0.3)
        return True

    def restore_mouse(self, token: Any) -> None:
        self.app.bridge.mouse_through.emit(False)

    def qt_done(self):
        self._done.set()


class WaterfallApp:
    def __init__(self, argv):
        prepare_qt_environment()
        from PySide6.QtCore import QCoreApplication
        from PySide6.QtWidgets import QApplication
        existing = QCoreApplication.instance()
        if existing is not None and not isinstance(existing, QApplication):
            existing.shutdown()  # a leftover non-GUI instance (e.g. from an IPC check) blocks the GUI one
        self.qapp = QApplication.instance() or QApplication(argv)
        self.qapp.setApplicationName(APP_NAME)
        self.qapp.setQuitOnLastWindowClosed(False)
        self.settings = AppSettings.load()
        self.keys = KeyStore()
        self.desktop = get_desktop()
        self.ui_scale = max(0.5, float(self.desktop.ui_scale() or 1.0))
        self.recorder = InputRecorder(self.desktop)
        self.agent_thread = AgentThread()
        self.agent_thread.start()
        self.bridge = make_bridge()
        self.ui = QtAgentUI(self)
        self.host = QtExecutorHost(self)
        self.perception = PerceptionEngine(self.desktop, lambda: self.settings.screenshot_width)
        self.executor = ActionExecutor(self.desktop, self.perception, self.host, lambda: self.settings.mouse_speed)
        self.takeover = TakeoverMonitor(self.desktop, self.recorder, self._on_takeover, self._on_user_idle)
        self.agent: Optional[AgentController] = None
        self._backend = backend_kind(self.settings.model)
        self.speaker = None
        self.listener = None
        self.handsfree = None
        self._handsfree_paused = False
        self._live_command = ""
        self._voice_task = False
        self._closing = False
        self._build_agent()
        self._build_ui()
        self._start_ipc()
        self.settings.on_change(self._settings_changed_threadsafe)

    # MARK: Agent

    def _build_agent(self):
        done = threading.Event()

        def build():
            session = make_session(self.settings, self.keys)
            self.agent = AgentController(session, self.perception, self.executor, self.ui,
                                         self.settings.agent_settings)
            self.agent.frontmost_id = self._frontmost_id
            self.agent.frontmost_is_self = self._frontmost_is_self
            done.set()

        self.agent_thread.call(build)
        done.wait(5)

    def _frontmost_id(self) -> Optional[str]:
        w = self.perception.target_window()
        return w.app_id if w else None

    def _frontmost_is_self(self) -> bool:
        try:
            w = self.desktop.frontmost()
        except Exception:  # noqa: BLE001
            return False
        return bool(w and w.is_self)

    def _on_takeover(self):
        if self.settings.pause_on_user_input and self.agent is not None:
            self.agent.user_took_over()

    def _on_user_idle(self):
        if self.agent is not None and self.agent._phase == Phase.PAUSED:  # noqa: SLF001
            self.agent.user_resumed()

    def _settings_changed_threadsafe(self):
        self.agent_thread.call(self._apply_settings)

    def _apply_settings(self):
        if self.agent is None:
            return
        self.takeover.enabled = self.settings.pause_on_user_input
        kind = backend_kind(self.settings.model)
        if kind != self._backend:
            self._backend = kind
            self.agent.replace_session(make_session(self.settings, self.keys))
        else:
            self.agent.settings_changed()
        self.bridge.call.emit(self._refresh_setup_hint)
        self.bridge.call.emit(self._refresh_voice)
        self.bridge.call.emit(self._apply_handsfree)

    # MARK: UI

    def _build_ui(self):
        from PySide6.QtGui import QAction, QIcon
        from PySide6.QtWidgets import QMenu, QSystemTrayIcon

        from .ui.command_bar import CommandBar
        from .ui.overlay import Overlay
        self.bar = CommandBar(lambda: model_menu(self.settings, lambda p: self.keys.has(p.id)),
                              self._current_model, hotkey_name=self._hotkey_display(), anchor=self.settings.bar_anchor)
        self.overlay = Overlay()
        self.settings_window = None

        b = self.bridge
        b.phase.connect(self._on_phase)
        b.activity.connect(self._on_activity)
        b.said.connect(self._on_said)
        b.error.connect(lambda t: self.bar.append("error", t))
        b.ask.connect(self._on_ask)
        b.metrics.connect(self._on_metrics)
        b.task_started.connect(lambda _t: None)
        b.cursor.connect(self.overlay.move_agent_cursor)
        b.ripple.connect(self.overlay.show_click_ripple)
        b.annotation.connect(self._on_annotation)
        b.clear_annotations.connect(self.overlay.clear_annotations)
        b.resign_keyboard.connect(self._resign_keyboard)
        b.mouse_through.connect(self._mouse_through)
        b.call.connect(lambda fn: fn())

        self.bar.close_requested.connect(self.quit)
        self.bar.submitted.connect(self._submit)
        self.bar.retry_requested.connect(self._submit)
        self.bar.stop_requested.connect(lambda: self.agent_thread.call(self.agent.stop))
        self.bar.confirm_answered.connect(lambda yes: self.agent_thread.call(self.ui.answer, yes))
        self.bar.new_conversation.connect(lambda: self.agent_thread.call(self.agent.new_conversation))
        self.bar.settings_requested.connect(self.show_settings)
        self.bar.model_selected.connect(lambda mid: self.settings.update(model=mid))
        self.bar.voice_toggled.connect(self._toggle_voice)
        self.bar.key_focus_changed.connect(self._bar_focus_changed)

        from PySide6.QtCore import QTimer
        self._geom_timer = QTimer()
        self._geom_timer.timeout.connect(self._sync_bar_geometry)
        self._geom_timer.start(150)

        # Tray
        self.tray = None
        if QSystemTrayIcon.isSystemTrayAvailable():
            icon = QIcon(os.path.join(os.path.dirname(__file__), "resources", "waterfall.svg"))
            self.tray = QSystemTrayIcon(icon)
            menu = QMenu()
            for title, fn in ((f"Show {APP_NAME}", lambda: self.bar.show_bar(True)),
                              ("Stop task", lambda: self.agent_thread.call(self.agent.stop)),
                              ("New conversation", lambda: self.agent_thread.call(self.agent.new_conversation)),
                              ("Hands-free listening on/off", self._toggle_handsfree_setting),
                              ("Settings…", self.show_settings),
                              (f"Quit {APP_NAME}", self.quit)):
                a = QAction(title, menu)
                a.triggered.connect(fn)
                menu.addAction(a)
            self.tray.setContextMenu(menu)
            self.tray.setToolTip(APP_NAME)
            self.tray.activated.connect(lambda reason: self.toggle() if reason == QSystemTrayIcon.Trigger else None)
            self.tray.show()
            self._tray_menu = menu

        self._refresh_voice()
        QTimer.singleShot(0, self._apply_handsfree)
        self._refresh_setup_hint()
        self.bar.show_bar(True)
        QTimer.singleShot(150, lambda: self.desktop.activate_own(APP_NAME))
        self.agent_thread.call(self._prewarm)

    def _prewarm(self):
        if setup_problem(self.settings, self.keys) is None:
            self.agent.prewarm()

    def _hotkey_display(self) -> str:
        h = self.settings.hotkey
        return (h.replace("<Control>", "Ctrl+").replace("<Alt>", "Alt+").replace("<Super>", "Super+")
                .replace("<Shift>", "Shift+").replace("space", "Space"))

    def _current_model(self) -> Tuple[str, str]:
        m = self.settings.model
        return short_name(m), m

    def _refresh_setup_hint(self):
        self.bar.set_setup_hint(setup_problem(self.settings, self.keys))
        self.bar._refresh()  # noqa: SLF001

    def _sync_bar_geometry(self):
        g = self.bar.frameGeometry()
        self.host.bar_rect = (g.x(), g.y(), g.width(), g.height())
        self.host.bar_visible = self.bar.isVisible()
        self.host.bar_is_key = self.bar.isActiveWindow()

    def _bar_focus_changed(self, key: bool):
        self.host.bar_is_key = key

    def _submit(self, text: str, *, voice: bool = False):
        problem = setup_problem(self.settings, self.keys)
        if problem:
            self.bar.append("error", problem)
            return
        self._voice_task = voice
        self.agent_thread.call(self.agent.submit, text)

    def _on_activity(self, text):
        # Action descriptions can include dictated text or the full app command.
        self.bar.set_activity("Working…" if self._voice_task and text else text)

    def _on_phase(self, phase: str, error):
        self.bar.set_phase(phase, error)
        busy = phase in Phase.BUSY
        self.overlay.agent_active = busy
        if not busy:
            self.overlay.task_ended(self.settings.keep_annotations)

    def _on_said(self, text: str):
        if self.settings.quiet:
            return
        self.bar.append("agent", text)
        if self.settings.speak_replies:
            self._speaker().speak(text)

    def _on_ask(self, question: str):
        self.bar.ask(question)
        if not self.bar.isVisible():
            self.bar.show_bar(False)

    def _on_metrics(self, m: TurnMetrics):
        log.info("Model timing (ms) screen=%s settle=%s first_token=%s first_command=%s stream_total=%s",
                 m.perception_ms, m.settle_ms, m.first_token_ms, m.first_action_ms, m.turn_ms)
        parts = []
        if m.first_action_ms is not None:
            parts.append(f"first action {m.first_action_ms / 1000:.1f} s")
        elif m.first_token_ms is not None:
            parts.append(f"first token {m.first_token_ms / 1000:.1f} s")
        self.bar.set_metrics(" · ".join(parts) or None)

    def _on_annotation(self, a: ResolvedAnnotation):
        rect = (a.rect.x, a.rect.y, a.rect.w, a.rect.h) if a.rect else None
        self.overlay.show_annotation(a.kind, rect, a.points, a.label, a.color)

    def _resign_keyboard(self):
        """Gives the keyboard back to the app being controlled."""
        win = self.perception.last_window
        done = False
        if win is not None and win.id is not None:
            try:
                done = self.desktop.activate(win)
            except Exception:  # noqa: BLE001
                done = False
        if not done:
            visible = self.bar.isVisible()
            self.bar.hide()
            if visible:
                self.bar.show_bar(False)
        self.host.bar_is_key = False
        self.host.qt_done()

    def _mouse_through(self, on: bool):
        if on:
            self._bar_was_visible = self.bar.isVisible()
            self.bar.hide()
            self.host.bar_visible = False
            self.host.qt_done()
        elif getattr(self, "_bar_was_visible", False):
            self.bar.show_bar(False)

    def toggle(self):
        self.quit()

    def show_settings(self):
        from .ui.settings_window import SettingsWindow
        if self.settings_window is None:
            self.settings_window = SettingsWindow(self.settings, self.keys, self._run_settings_task, self.status_text)
            self.settings_window.changed.connect(self._refresh_setup_hint)
        self.settings_window.show_window()
        from PySide6.QtCore import QTimer
        QTimer.singleShot(150, lambda: self.desktop.activate_own(f"{APP_NAME} Settings"))

    def _run_settings_task(self, what: str, on_done: Callable):
        async def job():
            from .core import prompt
            from .models import http
            from .models.config import BACKEND_OLLAMA, BACKEND_OPENCODE
            from .models.factory import claude_launch_config, http_config
            from .settings import api_preset
            if what == "test":
                p = api_preset(self.settings.model)
                if p is None:
                    from .models import claude_cli
                    st = await asyncio.get_running_loop().run_in_executor(None, claude_cli.status, self.settings.claude_path)
                    if st.cli_path is None or not st.logged_in:
                        return (False, st.detail or "Claude Code isn't ready")
                    if claude_launch_config(self.settings) is None:
                        return (False, "Claude Code wasn't found")
                    return (True, f"Claude Code {st.version or ''} is installed and signed in"
                            + (f" ({st.auth_method})" if st.auth_method else ""))
                c = http_config(self.settings, self.keys)
                if c is None:
                    return (False, "not configured")
                if p.backend == BACKEND_OPENCODE:
                    from .models import opencode
                    return await opencode.test_connection(c)
                r = await http.test_connection(c)
                timing = f" (first token {r.first_token_ms} ms)" if r.ok and r.first_token_ms else ""
                return (r.ok, r.message + timing)
            if what == "list_models":
                p = api_preset(self.settings.model)
                if p is None:
                    return []
                if p.backend == BACKEND_OPENCODE:
                    from .models import opencode
                    return await asyncio.get_running_loop().run_in_executor(None, opencode.list_models)
                if p.backend == BACKEND_OLLAMA:
                    return await http.ollama_models(self.settings.base_url(p))
                c = http_config(self.settings, self.keys) or p.make_config(prompt.build(""), api_key=self.keys.get(p.id))
                return await http.list_models(c, p.models_url)
            return None

        fut = self.agent_thread.run(job())

        def finished(f):
            try:
                result, error = f.result(), None
            except Exception as e:  # noqa: BLE001
                result, error = None, str(e)
            self.bridge.call.emit(lambda: on_done(result, error))

        fut.add_done_callback(finished)

    def status_text(self) -> str:
        from .models import claude_cli
        lines = []
        d = self.desktop
        name = getattr(d, "name", sys.platform)
        lines.append(f"Platform: {name}")
        try:
            lines.append("Accessibility: " + ("on" if d.accessibility_available() else
                                               "off — run `waterfall setup` (Linux) to turn it on"))
        except Exception as e:  # noqa: BLE001
            lines.append(f"Accessibility: error {e}")
        backend = getattr(d, "input_backend", lambda: "native")()
        lines.append("Mouse and keyboard control: " + {"mutter": "GNOME remote desktop (Wayland)", "xtest": "XTest (X11)",
                                                       "none": "unavailable on this desktop", "native": "SendInput"}
                     .get(backend, backend))
        helper = getattr(d, "helper_available", None)
        if helper is not None:
            lines.append("GNOME helper extension: " + ("active" if helper() else
                                                       "not active — run `waterfall setup`, then log out and back in"))
        lines.append("Screenshots: " + ("available" if d.can_capture() else "unavailable"))
        st = claude_cli.status(self.settings.claude_path)
        if st.cli_path:
            lines.append(f"Claude Code: {st.version or 'installed'} at {st.cli_path}"
                         + (", signed in" if st.logged_in else ", NOT signed in"))
        else:
            lines.append("Claude Code: not installed")
        problem = setup_problem(self.settings, self.keys)
        lines.append("Selected model: " + self.settings.model + (f" — {problem}" if problem else " — ready"))
        return "\n".join(lines)

    # MARK: Voice

    # MARK: Voice

    def _voice_engine(self) -> str:
        """openai or vosk, from the setting (auto: OpenAI when its key is set)."""
        e = self.settings.voice_engine
        if e == "auto":
            return "openai" if self.keys.has("openai") else "vosk"
        return e

    def _voice_availability(self) -> Tuple[bool, str]:
        if self._voice_engine() == "openai":
            from .openai_voice import availability
            return availability(self.keys.has("openai"))
        from .voice import availability
        return availability(self.settings.voice_model_path)

    def _refresh_voice(self):
        ok, why = self._voice_availability()
        self.bar.set_voice_available(ok, why)

    def _speaker(self):
        from .voice import ReplySpeaker
        want = "openai" if self._voice_engine() == "openai" and self.keys.has("openai") else "system"
        if self.speaker is None or getattr(self, "_speaker_kind", None) != want:
            if self.speaker is not None:
                self.speaker.stop()
            if want == "openai":
                from .openai_voice import OpenAISpeaker
                self.speaker = OpenAISpeaker(lambda: self.keys.get("openai"), fallback=ReplySpeaker())
            else:
                self.speaker = ReplySpeaker()
            self._speaker_kind = want
        return self.speaker

    def _voice_callback(self, callback):
        if not self._closing:
            self.bridge.call.emit(lambda: None if self._closing else callback())

    def _toggle_voice(self):
        if self.settings.voice_handsfree:
            # The mic button / Ctrl+Alt+V pause and resume hands-free listening.
            self._handsfree_paused = not self._handsfree_paused
            self._apply_handsfree()
            return
        if self.listener is not None and self.listener.is_listening:
            self.listener.stop()
            self.bar.set_listening(False)
            return
        ok, why = self._voice_availability()
        if not ok:
            self.bar.append("error", why)
            return
        if self.speaker is not None:
            self.speaker.stop()  # don't transcribe our own voice

        self._live_command = ""

        def commit(text):
            def apply():
                self.bar.set_listening(False)
                self._heard(text, handsfree=False)
            self._voice_callback(apply)

        callbacks = dict(
            on_partial=lambda t: self._voice_callback(lambda: self._voice_partial(t, handsfree=False)),
            on_commit=commit,
            on_level=lambda _lvl: None,
            on_error=lambda e: self._voice_callback(lambda: (self.bar.set_listening(False), self.bar.append("error", e))),
            commit_pause=self.settings.voice_commit_pause)
        if self._voice_engine() == "openai":
            from .openai_voice import RealtimeListener
            self.listener = RealtimeListener(lambda: self.keys.get("openai"), **callbacks)
        else:
            from .voice import SpeechListener, find_model
            self.listener = SpeechListener(find_model(self.settings.voice_model_path), **callbacks)
        self.listener.start()
        self.bar.set_listening(True)
        self.agent_thread.call(self._prewarm)

    # MARK: Hands-free

    def _local_app_names(self):
        from collections import Counter
        counts = Counter(key for app in self.desktop.installed_apps() for key in set(app.keys))
        names = {key for key, count in counts.items() if count == 1}
        names.update(alias for alias, name in ALIASES.items() if normalize(name) in names)
        return names

    def _apply_handsfree(self):
        """Starts or stops hands-free listening to match the setting (Qt thread)."""
        want = self.settings.voice_handsfree and not self._handsfree_paused
        ok, why = self._voice_availability()
        running = self.handsfree is not None and self.handsfree.is_listening
        if want and ok and not running:
            if self.listener is not None and self.listener.is_listening:
                self.listener.stop()
            from .handsfree import HandsFreeListener
            from .voice import find_model
            self.handsfree = HandsFreeListener(
                self._voice_engine(), lambda: self.keys.get("openai"), find_model(self.settings.voice_model_path),
                on_utterance=lambda t: self._voice_callback(lambda: self._heard(t)),
                on_partial=lambda t: self._voice_callback(lambda: self._voice_partial(t)),
                on_speaking=lambda on: self._voice_callback(lambda: self._user_speaking(on)),
                on_error=lambda e: self._voice_callback(lambda: self._handsfree_error(e)),
                muted=lambda: self.speaker is not None and getattr(self.speaker, "is_speaking", False),
                commit_pause=self.settings.voice_commit_pause,
                local_apps=self._local_app_names if self.settings.instant_commands and
                not self.settings.voice_wake_word and self.settings.voice_engine == "auto" else None)
            self.handsfree.start()
        elif not want and running:
            self.handsfree.stop()
        elif want and not ok:
            self.bar.append("error", why)
        self.bar.set_handsfree(want and ok, paused=self.settings.voice_handsfree and self._handsfree_paused)

    def _toggle_handsfree_setting(self):
        self._handsfree_paused = False
        self.settings.update(voice_handsfree=not self.settings.voice_handsfree)

    def _handsfree_error(self, e: str):
        self.bar.append("error", e)
        if self.handsfree is not None and not self.handsfree.is_listening:
            self.bar.set_handsfree(False, paused=False)

    def _user_speaking(self, on: bool):
        if on:
            self._live_command = ""
        if on and self.speaker is not None:
            self.speaker.stop()
        self.bar.set_listening(on)

    def _voice_partial(self, text: str, handsfree: bool = True):
        from .handsfree import strip_wake_word
        said = strip_wake_word(text, self.settings.voice_wake_word) if handsfree else text
        if not said or self._live_command or self.bar.confirmation is not None:
            return
        command = said.strip().lower().rstrip(".,!?")
        marked = re.match(r"^(.+?)[, ]+go now\b", said.strip(), re.I)
        if marked:
            self._live_command = marked.group().lower()
            self._dispatch_voice(marked.group(1))
            return
        if command == "stop" or (self.settings.instant_commands and not self.settings.restrict_window
                                 and self.bar.phase not in Phase.BUSY
                                 and self._can_dispatch_live(command)):
            self._live_command = command
            self._dispatch_voice(said.strip().rstrip(".,!?"))

    def _can_dispatch_live(self, command: str) -> bool:
        if command in ("scroll up", "scroll down", "page up", "page down", "zoom in", "zoom out",
                       "next tab", "previous tab", "new tab", "open a new tab", "open new tab"):
            return True
        actions = instant_actions(command)
        if not actions or not isinstance(actions[0], Open):
            return False
        target = actions[0].target
        key = normalize(target)
        alias = normalize(ALIASES.get(key, target))
        matches = [app for app in self.desktop.installed_apps() if key in app.keys or alias in app.keys]
        return len(matches) == 1

    def _heard(self, text: str, handsfree: bool = True):
        """A finished voice instruction (Qt thread)."""
        from .handsfree import strip_wake_word
        said = strip_wake_word(text, self.settings.voice_wake_word) if handsfree else text
        if said is None or not said.strip():
            return
        if self._live_command:
            words = re.findall(r"[\w']+", self._live_command)
            prefix = r"[^\w']+".join(re.escape(word) for word in words)
            match = re.match(prefix + r"\b", said, re.I)
            self._live_command = ""
            if match:
                said = said[match.end():].strip(" .,!?")
                said = re.sub(r"^(?:and then|then|and)\b[, ]*", "", said, flags=re.I)
                if said.lower() in ("", "please", "for me", "go now"):
                    return
        said = re.sub(r"[, ]+go now[.!?]*$", "", said, flags=re.I)
        self._dispatch_voice(said)

    def _dispatch_voice(self, said: str):
        from .handsfree import confirmation_reply, is_stop_command
        if self.bar.confirmation is not None:
            answer = confirmation_reply(said)
            if answer is not None:
                self.agent_thread.call(self.ui.answer, answer)
                return
        if is_stop_command(said):
            if self.bar.phase in Phase.BUSY:
                self.agent_thread.call(self.agent.stop)
            return
        self._submit(said, voice=True)

    # MARK: IPC (`waterfall toggle`, `waterfall stop`)

    def _start_ipc(self):
        from PySide6.QtNetwork import QLocalServer
        QLocalServer.removeServer(IPC_NAME)
        self.ipc = QLocalServer()
        self.ipc.setSocketOptions(QLocalServer.UserAccessOption)
        self.ipc.newConnection.connect(self._ipc_connection)
        if not self.ipc.listen(IPC_NAME):
            log.warning("IPC listen failed: %s", self.ipc.errorString())

    def _ipc_connection(self):
        sock = self.ipc.nextPendingConnection()
        if sock is None:
            return

        def read():
            data = bytes(sock.readAll()).decode("utf-8", "replace").strip()
            for line in data.splitlines():
                self._ipc_command(line.strip())
            sock.disconnectFromServer()

        sock.readyRead.connect(read)
        if sock.bytesAvailable():
            read()

    def _ipc_command(self, line: str):
        cmd, _, arg = line.partition(" ")
        if cmd == "toggle":
            self.toggle()
        elif cmd == "show":
            self.bar.show_bar(True)
            self.desktop.activate_own(APP_NAME)
        elif cmd == "stop":
            self.agent_thread.call(self.agent.stop)
        elif cmd == "settings":
            self.show_settings()
        elif cmd == "submit" and arg:
            self.bar.append("user", arg)
            self._submit(arg)
        elif cmd == "voice":
            if not self.bar.isVisible():
                self.bar.show_bar(False)
            self._toggle_voice()
        elif cmd == "quit":
            self.quit()

    def quit(self):
        if self._closing:
            return
        self._closing = True
        if self.listener is not None:
            self.listener.stop()
        if self.handsfree is not None:
            self.handsfree.stop()
        if self.speaker is not None:
            self.speaker.stop()

        async def shutdown():
            try:
                self.agent.stop()
                self.agent.session.shutdown()
            except Exception:  # noqa: BLE001
                pass
            await self.executor.shutdown()
        try:
            self.agent_thread.run(shutdown()).result(timeout=1.5)
        except Exception:
            log.warning("Input shutdown did not complete cleanly")
        try:
            self.desktop.close()
        except Exception:  # noqa: BLE001
            pass
        self.qapp.quit()

    def run(self) -> int:
        import signal
        signal.signal(signal.SIGINT, lambda *_: self.quit())
        from PySide6.QtCore import QTimer
        t = QTimer()
        t.timeout.connect(lambda: None)  # lets Python handle SIGINT
        t.start(250)
        rc = self.qapp.exec()
        self.agent_thread.stop()
        return rc


def send_ipc(command: str, timeout_ms: int = 800) -> bool:
    """Sends a command to the running app; False when none is running."""
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtNetwork import QLocalSocket
    created = None
    if QCoreApplication.instance() is None:
        created = QCoreApplication([])
    try:
        s = QLocalSocket()
        s.connectToServer(IPC_NAME)
        if not s.waitForConnected(timeout_ms):
            return False
        s.write((command + "\n").encode("utf-8"))
        s.flush()
        s.waitForBytesWritten(timeout_ms)
        s.disconnectFromServer()
        return True
    finally:
        # The app may be launched next, and Qt allows only one application object per process.
        if created is not None:
            s = None
            created.shutdown()
            del created
