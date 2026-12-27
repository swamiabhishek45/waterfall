"""The agent loop: observe the screen → send it to the model → run each streamed command the moment its
line arrives → observe again, until the model writes `done` (or answers, or the user stops it).

Everything runs on one asyncio event loop (the agent thread). Asynchronous steps (observing, draining the
executor, waiting for a confirmation, settling) are tagged with a task *generation*; `stop`, steering and
errors bump it, so work belonging to an older task can never act on a newer one.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Tuple

from . import checks, instant, prompt, risk
from .actions import (
    Action, Confirm, Done, Look, Open, Say, Scroll, truncated_for_display,
)
from .observation import ScreenObservation, fingerprint, format_screen, needs_screenshot, screenshot_up_front
from .parser import UNTERMINATED_QUOTE_REASON, Invalid, ParsedAction, Prose, StreamingActionParser
from ..models.events import (
    Assistant, MessageStart, MessageStop, ModelSession, Result, TextDelta, TurnResult,
)

log = logging.getLogger("waterfall.agent")


# MARK: Shared types

class Phase:
    IDLE = "idle"
    STARTING = "starting"
    THINKING = "thinking"
    ACTING = "acting"
    CONFIRMING = "confirming"
    PAUSED = "paused"
    ERROR = "error"

    BUSY = {STARTING, THINKING, ACTING, CONFIRMING, PAUSED}


@dataclass
class AgentSettings:
    model: str = ""
    effort: str = "low"
    max_steps_per_task: int = 40
    screenshot_policy: str = "auto"  # auto | always | never
    custom_instructions: str = ""
    backend_key: str = ""  # identifies the launch configuration (provider, model, endpoint…)
    settle_delay_ms: int = 120
    sparse_element_threshold: int = 12
    instant_commands: bool = True
    restrict_window: bool = False


@dataclass
class TurnMetrics:
    first_token_ms: Optional[int] = None
    first_action_ms: Optional[int] = None
    turn_ms: Optional[int] = None
    perception_ms: Optional[int] = None
    settle_ms: Optional[int] = None


class AgentUI:
    """What the agent reports to (the command bar). Called on the agent loop."""

    def phase_changed(self, phase: str, error: Optional[str] = None) -> None: ...
    def activity(self, text: Optional[str]) -> None: ...
    def said(self, text: str) -> None: ...
    def error(self, text: str) -> None: ...
    async def confirm(self, question: str) -> bool: return False
    def metrics(self, m: TurnMetrics) -> None: ...
    def task_started(self, instruction: str) -> None: ...


class Perceiving:
    def watch_frame(self, frame: Optional[ScreenObservation]) -> None:
        pass

    async def observe(self, include_screenshot: bool) -> ScreenObservation: raise NotImplementedError

    async def observe_if(self, needs: Callable[[ScreenObservation], bool]) -> ScreenObservation:
        first = await self.observe(False)
        if first.screenshot_jpeg is None and first.screen_recording_available and needs(first):
            return await self.observe(True)
        return first


class ActionExecuting:
    source_frame: Optional[ScreenObservation] = None
    restrict_window = False
    delegate: Any = None
    is_paused: bool = False
    opened_app_pid: Optional[int] = None

    def enqueue(self, action: Action) -> None: raise NotImplementedError
    async def drain(self) -> None: raise NotImplementedError
    def cancel_all(self) -> None: raise NotImplementedError
    def take_feedback(self) -> List[str]: raise NotImplementedError


def _ms(seconds: float) -> int:
    return int(seconds * 1000)


@dataclass
class _Turn:
    sent_at: Optional[float] = None
    perception_ms: Optional[int] = None
    settle_ms: Optional[int] = None
    first_token_ms: Optional[int] = None
    first_action_ms: Optional[int] = None
    deltas_in_message: bool = False
    saw_done: bool = False
    saw_look: bool = False
    want_screenshot: bool = False
    saw_ui_action: bool = False
    had_valid_output: bool = False
    invalid: List[str] = field(default_factory=list)
    synthetic_text: Optional[str] = None
    last_confirm: Optional[str] = None
    closed_by: Optional[str] = None
    ignored_after_end: int = 0
    halted: bool = False
    not_run: List[str] = field(default_factory=list)
    opened_app: Optional[str] = None
    open_is_last_ui: bool = False
    ui_actions: List[Action] = field(default_factory=list)

    @property
    def done_check_app(self) -> Optional[str]:
        return self.opened_app if self.open_is_last_ui else None


@dataclass
class _Outgoing:
    kind: str  # task | steer | continuation | format
    extra: List[str] = field(default_factory=list)


@dataclass
class _Settled:
    observation: ScreenObservation
    reads: int
    last_read_started: float


TAKEOVER_FEEDBACK = ("The user took over the mouse and keyboard: your commands that hadn't run yet were dropped, "
                     "and the screen may have changed. Check it before you continue.")


class AgentController:
    STALE_CONVERSATION = 15 * 60
    MAX_CONVERSATION_TURNS = 20
    MAX_CONVERSATION_TOKENS = 50_000
    HARD_CONVERSATION_TOKENS = 150_000
    MAX_FAILED_TURNS = 3

    def __init__(self, session: ModelSession, perception: Perceiving, executor: ActionExecuting, ui: AgentUI,
                 settings: Callable[[], AgentSettings]):
        self.session = session
        self.perception = perception
        self.executor = executor
        self.ui = ui
        self.settings = settings
        executor.delegate = self
        session.event_handler = self._handle
        session.termination_handler = self._session_terminated

        self.steer_result_timeout = 1.5
        self.done_check_timeout = 1.5
        self.done_check_interval = 0.15
        self.settle_rechecks = [0.15, 0.25, 0.5]
        self.settle_quiet = 0.1
        self.settle_cap = 1.0
        self.settle_cap_after_open = 1.5
        self.frontmost_id: Callable[[], Optional[str]] = lambda: None
        self.frontmost_is_self: Callable[[], bool] = lambda: False
        self.app_note: Callable[[Optional[str]], Optional[str]] = instant.note_for
        self.on_phase_change: Optional[Callable[[str], None]] = None

        self._phase = Phase.IDLE
        self.active_seconds = 0.0
        self._active_since = None
        self._window = None
        self.last_metrics: Optional[TurnMetrics] = None
        self._generation = 0
        self._step_count = 0
        self._format_retries = 0
        self._last_fp: Optional[int] = None
        self._last_batch: List[Action] = []
        self._pending_batch: List[Action] = []
        self._repeat_streak = 0
        self._unsent_task: Optional[str] = None
        self._pending_steer: Optional[str] = None
        self._steer_awaits_result = False
        self._steer_timeout: Optional[asyncio.Task] = None
        self._phase_before_confirm: Optional[str] = None
        self._screen_for_gate: Optional[ScreenObservation] = None
        self._batch_failure: Optional[Tuple[str, str]] = None
        self._consecutive_failed = 0
        self._last_failure: Optional[Tuple[str, str]] = None
        self._drained_failure: Optional[Tuple[str, str]] = None
        self._look_task: Optional[asyncio.Task] = None
        self._done_refusals = 0
        self._last_instant_scroll: Optional[Tuple[float, int]] = None
        self._instant_failed = False

        self._outstanding = 0
        self._ignored = 0
        self._parser = StreamingActionParser()
        self._turn = _Turn()

        self._conversation_turns = 0
        self._context_tokens = 0
        self._last_hit_step_limit = False
        self._last_activity: Optional[float] = None
        self._needs_restart = False
        self._launch_settings: Optional[AgentSettings] = None
        self._background: set = set()

    # MARK: Phase

    @property
    def phase(self) -> str:
        return self._phase

    def _set_phase(self, phase: str, error: Optional[str] = None) -> None:
        if phase == self._phase and phase != Phase.ERROR:
            return
        now = time.monotonic()
        if self._active_since is not None:
            self.active_seconds += now - self._active_since
        if self._phase not in Phase.BUSY:
            self.active_seconds = 0.0
        active = phase in (Phase.STARTING, Phase.THINKING, Phase.ACTING)
        self._active_since = now if active else None
        if not active:
            self.perception.watch_frame(None)
        if phase == Phase.PAUSED:
            self.executor.source_frame = None
        if phase not in Phase.BUSY:
            log.info("Task active time %d ms", _ms(self.active_seconds))
            self.executor.source_frame = None
        self._phase = phase
        self.ui.phase_changed(phase, error)
        if self.on_phase_change:
            self.on_phase_change(phase)

    @property
    def is_busy(self) -> bool:
        return self._phase in Phase.BUSY

    @property
    def _turn_in_flight(self) -> bool:
        return self._outstanding > self._ignored

    @property
    def _accepting_stream(self) -> bool:
        return self._outstanding > 0 and self._ignored == 0

    def _spawn(self, coro) -> asyncio.Task:
        t = asyncio.get_running_loop().create_task(coro)
        self._background.add(t)
        t.add_done_callback(self._task_done)
        return t

    def _task_done(self, t: asyncio.Task) -> None:
        self._background.discard(t)
        if not t.cancelled() and t.exception() is not None:
            log.error("agent task failed", exc_info=t.exception())

    # MARK: Public API

    def prewarm(self) -> None:
        if self.session.is_running:
            return
        try:
            self._start_prewarmed()
        except Exception as e:  # noqa: BLE001
            log.info("Prewarm failed: %s", e)

    def _start_prewarmed(self) -> None:
        self.session.start()
        self._reset_conversation()
        self._launch_settings = self.settings()
        self._needs_restart = False

    def submit(self, instruction: str) -> None:
        text = instruction.strip()
        if not text:
            return
        if self.is_busy:
            self._steer(text)
        else:
            self._start_task(text)

    def stop(self) -> None:
        self._generation += 1
        self._cancel_look()
        self.executor.cancel_all()
        self.executor.take_feedback()
        self.executor.is_paused = False
        self._batch_failure = None
        self._clear_steer()
        self._unsent_task = None
        self._phase_before_confirm = None
        if self._turn_in_flight:
            self._ignored += 1
            self.session.interrupt()
        self._set_phase(Phase.IDLE)
        self.ui.activity(None)

    def new_conversation(self) -> None:
        self.stop()
        try:
            self.session.restart()
            self._launch_settings = self.settings()
        except Exception as e:  # noqa: BLE001
            self.session.shutdown()
            self._launch_settings = None
            log.info("Restart failed: %s", e)
        self._reset_conversation()
        self._needs_restart = False

    def user_took_over(self) -> None:
        if not self.is_busy or self._phase in (Phase.PAUSED, Phase.CONFIRMING):
            return
        self._generation += 1
        self._cancel_look()
        self.executor.cancel_all()
        self.executor.is_paused = True
        self._batch_failure = None
        self._drained_failure = None
        if self._turn_in_flight:
            self._ignored += 1
            self.session.interrupt()
        self._steer_awaits_result = False
        if self._steer_timeout:
            self._steer_timeout.cancel()
        self._steer_timeout = None
        self._set_phase(Phase.PAUSED)

    def user_resumed(self) -> None:
        if self._phase != Phase.PAUSED:
            return
        self.executor.is_paused = False
        gen = self._generation
        if self._unsent_task is not None:
            outgoing = _Outgoing("task")
        elif self._pending_steer is not None:
            outgoing = _Outgoing("steer")
        else:
            outgoing = _Outgoing("continuation", [TAKEOVER_FEEDBACK])
        self._set_phase(Phase.THINKING if self.session.is_running else Phase.STARTING)
        self._look_task = self._spawn(self._observe_and_send(outgoing, False, gen))

    def settings_changed(self) -> None:
        current = self.settings()
        if self._launch_settings is not None and self._same_launch(self._launch_settings, current):
            self._needs_restart = False
            return
        if self.is_busy:
            self._needs_restart = True
            return
        self._needs_restart = False
        if not self.session.is_running:
            return
        try:
            self.session.restart()
            self._launch_settings = current
        except Exception as e:  # noqa: BLE001
            self.session.shutdown()
            self._launch_settings = None
            log.info("Restart after settings change failed: %s", e)
        self._reset_conversation()

    def replace_session(self, session: ModelSession) -> None:
        """Switch model backends (a different provider). Stops any task."""
        self.stop()
        old = self.session
        old.event_handler = None
        old.termination_handler = None
        old.shutdown()
        self.session = session
        session.event_handler = self._handle
        session.termination_handler = self._session_terminated
        self._reset_conversation()
        self._launch_settings = None

    # MARK: Executor delegate

    def executor_will_perform(self, action: Action, description: str) -> None:
        self.ui.activity(description)

    def executor_did_fail(self, action: Action, error: str) -> None:
        self._instant_failed = True
        if checks.failure_drops_rest(action) and self._batch_failure is None:
            self._batch_failure = (action.short_description, error)
        what = action.short_description
        self.ui.activity(f"Couldn't {what[:1].lower() + what[1:]}: {error}")

    async def executor_needs_confirmation(self, message: str) -> bool:
        gen = self._generation
        if self._phase != Phase.CONFIRMING:
            self._phase_before_confirm = self._phase
        self._set_phase(Phase.CONFIRMING)
        approved = await self.ui.confirm(message)
        if gen != self._generation:
            return False
        restored = self._phase_before_confirm or Phase.ACTING
        self._phase_before_confirm = None
        if not approved:
            self.stop()
            self.ui.said("Okay, I stopped there.")
            return False
        self._set_phase(restored)
        return True

    def executor_did_say(self, text: str) -> None:
        self.ui.said(text)

    # MARK: Starting and steering

    def _run_instant(self, actions: List[Action], instruction: str) -> None:
        self._generation += 1
        self._cancel_look()
        gen = self._generation
        self._reset_progress()
        self._clear_steer()
        self._phase_before_confirm = None
        self.executor.is_paused = False
        self._instant_failed = False
        self.executor.take_feedback()
        self.ui.task_started(instruction)
        self._set_phase(Phase.ACTING)
        for action in actions:
            q = risk.question_for(action, self._screen_for_gate, None)
            if q:
                self.executor.enqueue(Confirm(q))
            self.executor.enqueue(action)
        scroll_lines = None
        if actions and all(isinstance(a, Scroll) for a in actions):
            scroll_lines = actions[-1].dy

        async def finish():
            await self.executor.drain()
            if gen != self._generation:
                return
            if self._instant_failed:
                log.info("Instant command failed; asking the model")
                self._start_task(instruction, allow_instant=False)
            else:
                self.executor.take_feedback()
                self._last_instant_scroll = (time.monotonic(), scroll_lines) if scroll_lines is not None else None
                self._finish_task()

        self._spawn(finish())

    def _start_task(self, instruction: str, allow_instant: bool = True) -> None:
        current = self.settings()
        self.executor.source_frame = None
        self.executor.restrict_window = current.restrict_window
        self._window = None
        if allow_instant and current.instant_commands and not current.restrict_window:
            # Only keyboard shortcuts depend on the active application.
            text = instant.normalized(instruction)
            contextual = text in instant.GLOBAL_SHORTCUTS or text in instant.TAB_SHORTCUTS or text in instant.BROWSER_SHORTCUTS
            acts = instant.instant_actions(instruction, self.frontmost_id() if contextual else None,
                                           self.frontmost_is_self() if contextual else False,
                                           self._last_instant_scroll, time.monotonic())
            if acts:
                self._run_instant(acts, instruction)
                return
        self._last_instant_scroll = None
        self._generation += 1
        self._cancel_look()
        gen = self._generation
        self._step_count = 0
        self._format_retries = 0
        self._reset_progress()
        self._clear_steer()
        self._phase_before_confirm = None
        self.executor.is_paused = False
        self._unsent_task = instruction
        self.ui.task_started(instruction)
        self._set_phase(Phase.THINKING if self.session.is_running else Phase.STARTING)
        try:
            self._launch_for_task(current)
        except Exception as e:  # noqa: BLE001
            self._fail(e)
            return
        if self._turn_in_flight:
            self._ignored = self._outstanding
            self.session.interrupt()
        self._look_task = self._spawn(self._observe_and_send(_Outgoing("task"), False, gen))

    def _launch_for_task(self, current: AgentSettings) -> None:
        was_running = self.session.is_running
        stale = self._last_activity is not None and time.monotonic() - self._last_activity > self.STALE_CONVERSATION
        launched_differently = self._launch_settings is not None and not self._same_launch(self._launch_settings, current)
        if was_running and (self._needs_restart or stale or launched_differently or self._conversation_too_long
                            or (current.restrict_window and self._conversation_turns)):
            self.session.restart()
            self._reset_conversation()
        else:
            if not was_running:
                self._reset_conversation()
            self.session.start()
        self._needs_restart = False
        self._launch_settings = current
        self._last_hit_step_limit = False

    @property
    def _conversation_too_long(self) -> bool:
        if self._last_hit_step_limit:
            return self._context_tokens > self.HARD_CONVERSATION_TOKENS
        return (self._conversation_turns > self.MAX_CONVERSATION_TURNS
                or self._context_tokens > self.MAX_CONVERSATION_TOKENS)

    def _reset_progress(self) -> None:
        self._last_fp = None
        self._last_batch = []
        self._pending_batch = []
        self._repeat_streak = 0
        self._batch_failure = None
        self._consecutive_failed = 0
        self._last_failure = None
        self._drained_failure = None
        self._done_refusals = 0

    def progress_notes(self, obs: ScreenObservation, batch: List[Action]) -> Tuple[List[str], bool]:
        fp = fingerprint(obs)
        try:
            if fp is None or self._last_fp is None or not batch or fp != self._last_fp:
                self._repeat_streak = 0
                return [], False
            self._repeat_streak = self._repeat_streak + 1 if batch == self._last_batch else 0
            if self._repeat_streak >= 2:
                return [], True
            notes = ["the screen looks the same as before your last commands: they may not have worked"]
            if self._repeat_streak == 1:
                notes.append("you repeated the same commands and nothing changed: don't repeat them; try another way "
                             "or say what is blocking you")
            return notes, False
        finally:
            self._last_fp = fp
            if batch:
                self._last_batch = list(batch)

    def _failed_turns_exhausted(self, failure: Tuple[str, str], obs: ScreenObservation) -> bool:
        self._drained_failure = None
        repeated = self._last_failure == failure
        fp = fingerprint(obs)
        unchanged = True if fp is None else fp == self._last_fp
        self._last_failure = failure
        self._consecutive_failed = self._consecutive_failed + 1 if (repeated or unchanged) else 0
        return self._consecutive_failed >= self.MAX_FAILED_TURNS

    def _steer(self, instruction: str) -> None:
        self._cancel_look()
        self.executor.cancel_all()
        if self._phase == Phase.PAUSED:
            self.executor.is_paused = False
        self._phase_before_confirm = None
        self._generation += 1
        gen = self._generation
        self._step_count = 0
        self._format_retries = 0
        self._reset_progress()
        if self._unsent_task is not None:
            self._unsent_task = f"{self._unsent_task}; {instruction}"
            self._set_phase(Phase.THINKING)
            self._look_task = self._spawn(self._observe_and_send(_Outgoing("task"), False, gen))
            return
        self._set_phase(Phase.THINKING)
        self._pending_steer = f"{self._pending_steer}; {instruction}" if self._pending_steer else instruction
        if self._turn_in_flight:
            self._ignored += 1
            self.session.interrupt()
            self._steer_awaits_result = True
            self._schedule_steer_timeout()
        elif not self._steer_awaits_result:
            self._look_task = self._spawn(self._observe_and_send(_Outgoing("steer"), False, gen))

    def _schedule_steer_timeout(self) -> None:
        if self._steer_timeout is not None:
            return

        async def timeout():
            await asyncio.sleep(self.steer_result_timeout)
            self._steer_timeout = None
            if self._steer_awaits_result:
                log.info("No result after interrupt; sending the new instruction anyway")
                self._send_pending_steer()

        self._steer_timeout = self._spawn(timeout())

    def _send_pending_steer(self) -> None:
        self._steer_awaits_result = False
        if self._steer_timeout is not None and self._steer_timeout is not asyncio.current_task():
            self._steer_timeout.cancel()
        self._steer_timeout = None
        if self._pending_steer is None:
            return
        gen = self._generation
        self._look_task = self._spawn(self._observe_and_send(_Outgoing("steer"), False, gen))

    def _cancel_look(self) -> None:
        if self._look_task is not None and self._look_task is not asyncio.current_task():
            self._look_task.cancel()
        self._look_task = None

    def _clear_steer(self) -> None:
        self._pending_steer = None
        self._steer_awaits_result = False
        if self._steer_timeout is not None and self._steer_timeout is not asyncio.current_task():
            self._steer_timeout.cancel()
        self._steer_timeout = None

    # MARK: Observing and sending

    def _screenshot_predicate(self, policy: str, model_asked: bool, threshold: int):
        return lambda obs: needs_screenshot(policy, model_asked, obs, threshold)

    async def _observe_and_send(self, outgoing: _Outgoing, want_screenshot: bool, gen: int,
                                settle: Optional[Tuple[checks.SettlePlan, float]] = None) -> None:
        current = self.settings()
        if self.executor.restrict_window:
            from dataclasses import replace
            current = replace(current, screenshot_policy="never")
        started = time.monotonic()
        obs = await self._observe_once(current, want_screenshot, gen)
        if obs is None:
            return
        read_started = started
        settle_ms = None
        if settle is not None and outgoing.kind == "continuation" and self._pending_batch:
            pred = self._screenshot_predicate(current.screenshot_policy, want_screenshot,
                                              current.sparse_element_threshold)
            settled = await self._settle(settle[0], self._last_fp, settle[1], (obs, started), gen,
                                         screenshot_if=pred)
            if settled is None:
                return
            if settled.reads > 1:
                obs = settled.observation
                read_started = settled.last_read_started
                settle_ms = _ms(read_started - started)
        if current.screenshot_policy == "never":
            obs = obs.without_screenshot()
        self._send(outgoing, obs, _ms(time.monotonic() - read_started), settle_ms)

    async def _observe_once(self, current: AgentSettings, model_asked: bool, gen: int) -> Optional[ScreenObservation]:
        up_front = screenshot_up_front(current.screenshot_policy, model_asked)
        if up_front or current.screenshot_policy == "never":
            obs = await self.perception.observe(up_front)
        else:
            obs = await self.perception.observe_if(
                self._screenshot_predicate(current.screenshot_policy, False, current.sparse_element_threshold))
        if gen != self._generation:
            return None
        if current.screenshot_policy == "never":
            obs = obs.without_screenshot()
        return obs

    async def _settle(self, plan: checks.SettlePlan, baseline: Optional[int], batch_ended: float,
                      first: Optional[Tuple[ScreenObservation, float]], gen: int,
                      goal: Optional[Callable[[ScreenObservation], bool]] = None,
                      screenshot_if: Optional[Callable[[ScreenObservation], bool]] = None) -> Optional[_Settled]:
        tracker = checks.SettleTracker(baseline, plan)
        if first is not None:
            obs, started = first
        else:
            started = time.monotonic()
            obs = await self.perception.observe(False)
            if gen != self._generation:
                return None
        while True:
            step = tracker.record(fingerprint(obs), time.monotonic() - batch_ended,
                                  goal(obs) if goal is not None else None)
            if step.finish is not None:
                return _Settled(obs, tracker.reads, started)
            await asyncio.sleep(max(0.0, step.wait or 0.0))
            if gen != self._generation:
                return None
            started = time.monotonic()
            if screenshot_if is not None:
                obs = await self.perception.observe_if(screenshot_if)
            else:
                obs = await self.perception.observe(False)
            if gen != self._generation:
                return None

    def _continuation_plan(self, batch: List[Action]) -> checks.SettlePlan:
        opens = any(isinstance(a, Open) for a in batch)
        return checks.SettlePlan(list(self.settle_rechecks), self.settle_quiet,
                                 self.settle_cap_after_open if opens else self.settle_cap)

    def _format(self, obs: ScreenObservation, feedback: List[str]) -> str:
        return format_screen(obs, feedback, self.app_note(obs.bundle_id))

    def _send(self, outgoing: _Outgoing, obs: ScreenObservation, perception_ms: int,
              settle_ms: Optional[int] = None) -> None:
        if self.executor.restrict_window:
            identity = (obs.pid, obs.window_id)
            if not obs.pid or obs.window_id is None or (self._window and identity != self._window):
                self._end_with_error("Starting window changed or cannot be identified. Task stopped.")
                return
            self._window = identity
            obs = obs.without_screenshot()
            obs.running_apps = [obs.app_name]
        if outgoing.kind == "task":
            if self._unsent_task is None:
                return
            self._last_fp = fingerprint(obs)
            text = prompt.task(self._unsent_task, self._format(obs, self.executor.take_feedback()))
        elif outgoing.kind == "steer":
            if self._pending_steer is None:
                return
            self._last_fp = fingerprint(obs)
            text = prompt.steer(self._pending_steer, self._format(obs, self.executor.take_feedback()))
        elif outgoing.kind == "continuation":
            failure = self._drained_failure
            if failure is not None and self._failed_turns_exhausted(failure, obs):
                self._pending_batch = []
                self.ui.said(f"I stopped: commands kept failing. The last one, “{failure[0]}”, failed: {failure[1]}")
                self._finish_task()
                return
            notes, stop = self.progress_notes(obs, self._pending_batch)
            self._pending_batch = []
            if stop:
                self.ui.said("I stopped: the same steps kept repeating without changing anything.")
                self._finish_task()
                return
            text = prompt.continuation(self._format(obs, self.executor.take_feedback() + outgoing.extra + notes))
        else:
            self._last_fp = fingerprint(obs)
            text = prompt.format_reminder(self._format(obs, self.executor.take_feedback()), outgoing.extra)

        try:
            self.session.send(text, obs.screenshot_jpeg)
        except Exception as e:  # noqa: BLE001
            self._fail(e)
            return
        self._screen_for_gate = obs.without_screenshot()
        self.executor.source_frame = obs
        self.perception.watch_frame(obs)
        if outgoing.kind == "task":
            self._unsent_task = None
        elif outgoing.kind == "steer":
            self._pending_steer = None
        self._parser.reset()
        self._turn = _Turn(sent_at=time.monotonic(), perception_ms=perception_ms, settle_ms=settle_ms)
        self._batch_failure = None
        self._outstanding += 1
        self._conversation_turns += 1
        self._last_activity = time.monotonic()
        self._set_working_phase(Phase.THINKING)

    # MARK: Stream events

    def _handle(self, event: Any) -> None:
        if isinstance(event, MessageStart):
            if not self._accepting_stream:
                return
            self._parser.reset()
            self._turn.deltas_in_message = False
        elif isinstance(event, TextDelta):
            if not self._accepting_stream:
                return
            self._turn.deltas_in_message = True
            self._note_first_token()
            self._process(self._parser.feed(event.text))
        elif isinstance(event, MessageStop):
            if not self._accepting_stream:
                return
            self._process(self._parser.finish())
        elif isinstance(event, Assistant):
            if not self._accepting_stream:
                return
            if event.synthetic:
                self._turn.synthetic_text = event.text
            elif not self._turn.deltas_in_message and event.text:
                self._note_first_token()
                self._process(self._parser.feed(event.text))
                self._process(self._parser.finish())
        elif isinstance(event, Result):
            self._handle_result(event.result)

    def _elapsed_ms(self, since: Optional[float]) -> Optional[int]:
        return None if since is None else _ms(time.monotonic() - since)

    def _note_first_token(self) -> None:
        if self._turn.first_token_ms is None:
            self._turn.first_token_ms = self._elapsed_ms(self._turn.sent_at)

    def _process(self, results) -> None:
        for r in results:
            if not self._accepting_stream:
                return
            t = self._turn
            if t.closed_by is not None:
                t.ignored_after_end += 1
                log.info("Ignored a line after %s", t.closed_by)
                continue
            if isinstance(r, ParsedAction):
                a = r.action
                if isinstance(a, Done):
                    t.had_valid_output = True
                    t.saw_done = True
                    t.closed_by = "done"
                elif isinstance(a, Look):
                    t.had_valid_output = True
                    t.saw_look = True
                    t.want_screenshot = t.want_screenshot or a.screenshot
                    t.closed_by = "look"
                elif t.halted:
                    t.not_run.append(a.short_description)
                else:
                    problem = checks.element_target_problem(a, self._screen_for_gate) if self._batch_failure is None else None
                    if problem is not None:
                        t.had_valid_output = True
                        t.invalid.append(f"could not run '{a.short_description}': {problem}")
                        self._halt(a.short_description, problem)
                    else:
                        self._enqueue(a)
            elif isinstance(r, Prose):
                if t.halted:
                    t.not_run.append(truncated_for_display(r.text, 40))
                else:
                    self._enqueue(Say(r.text))
            elif isinstance(r, Invalid):
                t.invalid.append(f"could not run '{r.line}': {r.reason}")
                if not t.halted and (t.saw_ui_action or r.reason == UNTERMINATED_QUOTE_REASON):
                    self._halt(truncated_for_display(r.line, 40), r.reason)

    def _halt(self, command: str, error: str) -> None:
        self._turn.halted = True
        if self._batch_failure is None:
            self._batch_failure = (command, error)

    def _enqueue(self, action: Action) -> None:
        t = self._turn
        t.had_valid_output = True
        if self._batch_failure is not None:
            self.executor.enqueue(action)
            return
        if action.touches_ui:
            t.saw_ui_action = True
            t.ui_actions.append(action)
        if t.first_action_ms is None:
            t.first_action_ms = self._elapsed_ms(t.sent_at)
        q = risk.risk_question(action, self._screen_for_gate, t.opened_app)
        if q is not None and not (t.last_confirm is not None and risk.covers(t.last_confirm, q)):
            self.executor.enqueue(Confirm(q.text))
        if isinstance(action, Confirm):
            t.last_confirm = action.message
        elif isinstance(action, Open):
            t.opened_app = action.target
            t.open_is_last_ui = True
            t.last_confirm = None
        elif action.touches_ui:
            t.last_confirm = None
            t.open_is_last_ui = False
        self.executor.enqueue(action)
        self._set_working_phase(Phase.ACTING)

    def _handle_result(self, result: TurnResult) -> None:
        if self._outstanding <= 0:
            return
        self._last_activity = time.monotonic()
        tokens = result.conversation_tokens
        if tokens:
            self._context_tokens = tokens
        if self._ignored > 0:
            self._outstanding -= 1
            self._ignored -= 1
            if self._ignored == 0 and self._steer_awaits_result:
                self._send_pending_steer()
            return
        if result.terminal_reason == TurnResult.OUTPUT_LIMIT_REASON:
            cut = self._parser.pending.strip()
            self._parser.reset()
            if cut:
                self._turn.invalid.append(f"your reply was cut off at the output limit, so its last line '{cut}' was "
                                          "not run; keep replies short")
        elif result.is_error:
            self._parser.reset()
        else:
            self._process(self._parser.finish())
        self._outstanding -= 1
        finished = self._turn
        gen = self._generation
        only_notice = bool((finished.synthetic_text or "").strip()) and not finished.had_valid_output and not finished.invalid
        if result.is_error or only_notice:
            self._fail_turn(result, finished.synthetic_text)
            return
        m = TurnMetrics(finished.first_token_ms, finished.first_action_ms, self._elapsed_ms(finished.sent_at),
                        finished.perception_ms, finished.settle_ms)
        self.last_metrics = m
        self.ui.metrics(m)

        async def drained():
            await self.executor.drain()
            self._turn_drained(finished, gen)

        self._spawn(drained())

    def _turn_drained(self, finished: _Turn, gen: int) -> None:
        if gen != self._generation:
            return
        failure = self._batch_failure
        self._drained_failure = None
        if failure is None and finished.saw_ui_action:
            self._consecutive_failed = 0
            self._last_failure = None
        gate = self._screen_for_gate
        focused = gate.focused_element if gate else None
        if finished.saw_done and failure is None:
            if finished.saw_ui_action and checks.done_needs_check(
                    finished.ui_actions[-1] if finished.ui_actions else None, finished.done_check_app, focused):
                self._verify_done(finished, gen)
            else:
                self._finish_task()
            return
        problems = finished.invalid + self._skipped_notes(finished, failure)
        only_invalid = bool(finished.invalid) and not finished.had_valid_output
        if not ((failure is not None and not only_invalid) or finished.saw_ui_action or finished.saw_look
                or (only_invalid and self._format_retries < 1)):
            if only_invalid:
                self.ui.said("I couldn't turn the model's reply into commands, so I stopped.")
            self._finish_task()
            return
        current = self.settings()
        if self._step_count >= current.max_steps_per_task:
            self.ui.said(f'I paused after {self._step_count} steps. Say "keep going" to continue.')
            self._last_hit_step_limit = True
            self._finish_task(keep_feedback=True)
            return
        self._step_count += 1
        if only_invalid:
            self._format_retries += 1
            outgoing = _Outgoing("format", problems)
        else:
            outgoing = _Outgoing("continuation", problems)
            self._drained_failure = failure
        self._pending_batch = list(finished.ui_actions)
        batch_ended = time.monotonic()
        first_look = max(0, current.settle_delay_ms) / 1000 if finished.saw_ui_action else 0
        sparse = True if gate is None else needs_screenshot("auto", False, gate, current.sparse_element_threshold)
        settle = None
        if (not only_invalid and failure is None and checks.expects_visible_change(finished.ui_actions)
                and checks.tree_can_show_effect(finished.ui_actions, sparse)):
            settle = (self._continuation_plan(finished.ui_actions), batch_ended)

        async def look():
            if first_look > 0:
                await asyncio.sleep(first_look)
            if gen != self._generation:
                return
            await self._observe_and_send(outgoing, finished.want_screenshot, gen, settle)

        self._look_task = self._spawn(look())

    @staticmethod
    def _skipped_notes(finished: _Turn, failure: Optional[Tuple[str, str]]) -> List[str]:
        notes = []
        if finished.not_run:
            notes.append(f"{len(finished.not_run)} later line(s) were not run because an earlier one could not run: "
                         + "; ".join(finished.not_run[:5]))
        if finished.ignored_after_end > 0 and finished.closed_by:
            advice = ": write commands after you see the new screen" if finished.closed_by == "look" else ""
            notes.append(f"{finished.ignored_after_end} line(s) after {finished.closed_by} were not run{advice}")
        if finished.saw_done and failure is not None:
            notes.append(f"your done was not accepted because “{failure[0]}” did not run; check the screen: if the "
                         "earlier commands already did the task, reply with done alone; don't repeat a step that may "
                         "have worked")
        return notes

    # MARK: Done check

    def _verify_done(self, finished: _Turn, gen: int) -> None:
        current = self.settings()
        before = self._last_fp
        batch_ended = time.monotonic()
        first_look = max(0, current.settle_delay_ms) / 1000
        last_ui = finished.ui_actions[-1] if finished.ui_actions else None
        opened_app = finished.done_check_app
        opened_pid = None if opened_app is None else self.executor.opened_app_pid
        focused = self._screen_for_gate.focused_element if self._screen_for_gate else None
        threshold = current.sparse_element_threshold
        plan = checks.SettlePlan([self.done_check_interval], None, self.done_check_timeout)

        def refusal(obs: ScreenObservation) -> Optional[str]:
            return checks.done_refusal(last_ui, before, obs, opened_app, opened_pid, focused, threshold)

        async def check():
            if first_look > 0:
                await asyncio.sleep(first_look)
            if gen != self._generation:
                return
            settled = await self._settle(plan, before, batch_ended, None, gen, goal=lambda o: refusal(o) is None)
            if settled is None:
                return
            reason = refusal(settled.observation)
            if reason is None:
                self._finish_task()
                return
            if self._done_refusals > 0:
                self.ui.said("I'm not certain the last step worked.")
                self._finish_task()
                return
            self._done_refusals += 1
            self._step_count += 1
            self._pending_batch = []
            feedback = [f"You wrote done, but {reason}. Look at the screen: if the task already took effect, reply "
                        "with done alone; otherwise try another way. Don't repeat a send or submit that may have worked."]
            outgoing = _Outgoing("continuation", feedback + finished.invalid + self._skipped_notes(finished, None))
            if needs_screenshot(current.screenshot_policy, False, settled.observation, threshold):
                await self._observe_and_send(outgoing, False, gen)
            else:
                self._send(outgoing, settled.observation, _ms(time.monotonic() - settled.last_read_started))

        self._look_task = self._spawn(check())

    def _finish_task(self, keep_feedback: bool = False) -> None:
        if not keep_feedback:
            self.executor.take_feedback()
        self.executor.is_paused = False
        self._set_phase(Phase.IDLE)
        self.ui.activity(None)

    # MARK: Failures

    def _fail_turn(self, result: TurnResult, synthetic_text: Optional[str]) -> None:
        synthetic = (synthetic_text or "").strip()
        if result.terminal_reason == TurnResult.MODEL_API_ERROR_REASON:
            text = (result.text or "").strip()
            self._end_with_error(text or synthetic or "The model returned an error")
            return
        lowered = synthetic.lower()
        is_auth = result.looks_like_auth_error or "login" in lowered or "log in" in lowered or "auth" in lowered
        api_key_text = next((s for s in (result.text or "", synthetic) if "api key" in s.lower()), None)
        if is_auth and api_key_text:
            message = api_key_text.strip()
        elif is_auth:
            message = "Claude Code rejected its sign-in. Open a terminal, run claude, and sign in again."
        elif (result.text or "").strip():
            message = result.text.strip()
        elif synthetic:
            message = synthetic
        else:
            message = "The model returned an error"
        self._end_with_error(message)

    def _fail(self, error: Exception) -> None:
        self._end_with_error(str(error) or error.__class__.__name__)

    def _end_with_error(self, message: str) -> None:
        self._generation += 1
        self._cancel_look()
        self.executor.cancel_all()
        self.executor.take_feedback()
        self.executor.is_paused = False
        self._clear_steer()
        self._unsent_task = None
        self._phase_before_confirm = None
        self.ui.error(message)
        self._set_phase(Phase.ERROR, message)
        self.ui.activity(None)

    def _session_terminated(self, tail: Optional[str]) -> None:
        self._reset_conversation()
        self._launch_settings = None
        if not self.is_busy:
            return
        message = "The model backend stopped unexpectedly."
        if tail and tail.strip():
            message += " " + tail.strip()[-400:]
        self._end_with_error(message)

    # MARK: Helpers

    def _reset_conversation(self) -> None:
        self._conversation_turns = 0
        self._context_tokens = 0
        self._last_hit_step_limit = False
        self._last_activity = None
        self._outstanding = 0
        self._ignored = 0

    def _set_working_phase(self, phase: str) -> None:
        if self._phase == Phase.PAUSED:
            return
        if self._phase == Phase.CONFIRMING:
            self._phase_before_confirm = phase
            return
        self._set_phase(phase)

    @staticmethod
    def _same_launch(a: AgentSettings, b: AgentSettings) -> bool:
        return (a.model == b.model and a.effort == b.effort and a.custom_instructions == b.custom_instructions
                and a.backend_key == b.backend_key and a.restrict_window == b.restrict_window)



