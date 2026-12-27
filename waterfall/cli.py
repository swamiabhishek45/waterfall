"""Command line: `waterfall` starts the app (or shows it when running); subcommands control it and help
debug it."""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from typing import List, Optional

from . import APP_NAME, __version__


def _setup_logging(verbose: bool) -> None:
    from .settings import data_dir
    level = logging.DEBUG if verbose else logging.INFO
    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    try:
        handlers.append(logging.FileHandler(os.path.join(data_dir(), "waterfall.log"), encoding="utf-8"))
    except OSError:
        pass
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", handlers=handlers)
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


class _TerminalUI:
    """AgentUI for headless runs: prints progress, asks confirmations on the terminal."""

    def __init__(self, auto_approve: bool):
        self.auto_approve = auto_approve
        self.done = asyncio.Event()
        self.last_phase = "idle"
        self.error_text: Optional[str] = None

    def phase_changed(self, phase, error=None):
        if phase != self.last_phase:
            print(f"[{phase}]" + (f" {error}" if error else ""), flush=True)
        if error:
            self.error_text = error
        busy = phase in ("starting", "thinking", "acting", "confirming", "paused")
        if not busy and self.last_phase != "idle" or phase == "error":
            self.done.set()
        self.last_phase = phase

    def activity(self, text):
        if text:
            print(f"  → {text}", flush=True)

    def said(self, text):
        print(f"{APP_NAME}: {text}", flush=True)

    def error(self, text):
        print(f"error: {text}", file=sys.stderr, flush=True)

    async def confirm(self, question):
        if self.auto_approve:
            print(f"? {question} [auto-approved]", flush=True)
            return True
        loop = asyncio.get_running_loop()
        answer = await loop.run_in_executor(None, input, f"? {question} [y/N] ")
        return answer.strip().lower() in ("y", "yes")

    def metrics(self, m):
        pass

    def task_started(self, instruction):
        pass


class _DryExecutor:
    """Prints the actions instead of performing them."""

    def __init__(self):
        self.delegate = None
        self.is_paused = False
        self.opened_app_pid = None
        self._feedback: List[str] = []

    def enqueue(self, action):
        if action.is_control:
            return
        print(f"  (dry run) {action.short_description}", flush=True)
        from .core.actions import Say
        if isinstance(action, Say) and self.delegate is not None:
            self.delegate.executor_did_say(action.text)
        self._feedback.append(f"dry run: {action.short_description} was not performed")

    async def drain(self):
        return None

    def cancel_all(self):
        pass

    def take_feedback(self):
        items, self._feedback = self._feedback, []
        return items


async def _run_task(task: str, dry: bool, auto_approve: bool, model: Optional[str], timeout: float) -> int:
    from .core.agent import AgentController
    from .executor import ActionExecutor
    from .models.factory import make_session, setup_problem
    from .perception import PerceptionEngine
    from .platform import get_desktop
    from .settings import AppSettings, KeyStore
    settings = AppSettings.load()
    if model:
        settings.model = model
    keys = KeyStore()
    problem = setup_problem(settings, keys)
    if problem:
        print(problem, file=sys.stderr)
        return 2
    desktop = get_desktop()
    perception = PerceptionEngine(desktop, lambda: settings.screenshot_width)
    executor = _DryExecutor() if dry else ActionExecutor(desktop, perception, None, lambda: settings.mouse_speed)
    ui = _TerminalUI(auto_approve)
    agent = AgentController(make_session(settings, keys), perception, executor, ui, settings.agent_settings)
    agent.frontmost_id = lambda: (perception.target_window().app_id if perception.target_window() else None)
    agent.submit(task)
    try:
        await asyncio.wait_for(ui.done.wait(), timeout)
    except asyncio.TimeoutError:
        print("timed out", file=sys.stderr)
        agent.stop()
        return 1
    finally:
        agent.session.shutdown()
        if not dry:
            await executor.shutdown()
        desktop.close()
    return 1 if ui.error_text else 0


async def _dump_screen(screenshot: Optional[str]) -> int:
    from .core.observation import format_screen
    from .perception import PerceptionEngine
    from .platform import get_desktop
    desktop = get_desktop()
    p = PerceptionEngine(desktop)
    obs = await p.observe(bool(screenshot))
    print(format_screen(obs))
    print(f"(observed in {obs.capture_ms} ms)")
    if screenshot and obs.screenshot_jpeg:
        with open(screenshot, "wb") as f:
            f.write(obs.screenshot_jpeg)
        print(f"screenshot saved to {screenshot}")
    desktop.close()
    return 0


async def _list_models(model: Optional[str]) -> int:
    from .core import prompt
    from .models import http, opencode
    from .models.config import BACKEND_OLLAMA, BACKEND_OPENCODE
    from .settings import AppSettings, KeyStore, api_preset
    settings = AppSettings.load()
    p = api_preset(model or settings.model)
    if p is None:
        print("haiku\nsonnet\nopus")
        return 0
    try:
        if p.backend == BACKEND_OPENCODE:
            names = opencode.list_models()
        elif p.backend == BACKEND_OLLAMA:
            names = await http.ollama_models(settings.base_url(p))
        else:
            c = p.make_config(prompt.build(""), api_key=KeyStore().get(p.id), base_url=settings.custom_base_url(p))
            names = await http.list_models(c, p.models_url)
    except (opencode.OpenCodeError, http.ModelListingError) as error:
        print(error, file=sys.stderr)
        return 1
    print("\n".join(names))
    return 0


def _doctor() -> int:
    from .models import claude_cli
    from .models.factory import setup_problem
    from .openai_voice import availability
    from .platform import get_desktop
    from .settings import AppSettings, KeyStore
    d = get_desktop()
    print(f"{APP_NAME} {__version__} on {sys.platform}")
    print("accessibility:", "on" if d.accessibility_available() else "OFF")
    print("input:", getattr(d, "input_backend", lambda: "native")())
    if hasattr(d, "helper_available"):
        print("gnome helper extension:", "active" if d.helper_available() else "not active")
    print("screen capture:", "yes" if d.can_capture() else "no")
    w = d.frontmost()
    print("frontmost:", f"{w.app_name} — {w.title!r} (pid {w.pid})" if w else "unknown")
    st = claude_cli.status()
    print("claude code:", f"{st.version} at {st.cli_path}, signed in: {st.logged_in}" if st.cli_path else "not installed")
    d.close()
    settings, keys = AppSettings.load(), KeyStore()
    print("selected model:", settings.model)
    print("model setup:", setup_problem(settings, keys) or "ready")
    voice_ready, voice_problem = availability(keys.has("openai"))
    print("OpenAI voice setup:", "ready" if voice_ready else voice_problem)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="waterfall", description=f"{APP_NAME}: an AI that uses your computer.")
    parser.add_argument("--version", action="version", version=f"{APP_NAME} {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command")
    for name, help_text in (("toggle", "show or hide the command bar"), ("show", "show the command bar"),
                            ("stop", "stop the running task"), ("settings", "open Settings"),
                            ("quit", "quit the running app"),
                            ("voice", "start or stop listening (bind it to a key)")):
        sub.add_parser(name, help=help_text)
    p = sub.add_parser("submit", help="send an instruction to the running app")
    p.add_argument("text", nargs="+")
    p = sub.add_parser("run", help="run one task headless in this terminal (no command bar)")
    p.add_argument("task", nargs="+")
    p.add_argument("--yes", action="store_true", help="approve every confirmation (careful)")
    p.add_argument("--model")
    p.add_argument("--timeout", type=float, default=600)
    p = sub.add_parser("dry-run", help="plan a task without touching anything: actions are printed, not performed")
    p.add_argument("task", nargs="+")
    p.add_argument("--model")
    p.add_argument("--timeout", type=float, default=120)
    p = sub.add_parser("dump-screen", help="print the observation the model would get")
    p.add_argument("--screenshot", metavar="FILE.jpg")
    p = sub.add_parser("list-models", help="list the selected provider's models")
    p.add_argument("--model")
    sub.add_parser("doctor", help="check what works on this machine")
    p = sub.add_parser("setup", help="turn on accessibility, install the GNOME helper and the shortcut (Linux)")
    p.add_argument("--yes", action="store_true", help="make the changes without asking")
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)

    cmd = args.command
    if cmd in ("toggle", "show", "stop", "settings", "quit", "voice"):
        from .app import send_ipc
        if send_ipc(cmd):
            return 0
        if cmd in ("toggle", "show", "settings", "voice"):
            return _launch_app(start_voice=cmd == "voice")
        print(f"{APP_NAME} isn't running", file=sys.stderr)
        return 1
    if cmd == "submit":
        from .app import send_ipc
        return 0 if send_ipc("submit " + " ".join(args.text)) else 1
    if cmd == "run":
        return asyncio.run(_run_task(" ".join(args.task), False, args.yes, args.model, args.timeout))
    if cmd == "dry-run":
        return asyncio.run(_run_task(" ".join(args.task), True, True, args.model, args.timeout))
    if cmd == "dump-screen":
        return asyncio.run(_dump_screen(args.screenshot))
    if cmd == "list-models":
        return asyncio.run(_list_models(args.model))
    if cmd == "doctor":
        return _doctor()
    if cmd == "setup":
        from .setup import run_setup
        return run_setup(assume_yes=args.yes)
    from .app import send_ipc
    if send_ipc("show"):
        return 0
    return _launch_app()


def _launch_app(start_voice: bool = False) -> int:
    from .app import WaterfallApp
    app = WaterfallApp(sys.argv[:1])
    if start_voice:
        from PySide6.QtCore import QTimer
        QTimer.singleShot(400, app._toggle_voice)
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
