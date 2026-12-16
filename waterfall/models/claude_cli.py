"""The Claude Code CLI as a model backend: a long-lived `claude -p --input-format stream-json` process,
with a pre-warmed standby so a fresh conversation starts instantly."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .events import CLINotFound, ControlRequest, Initialized, ModelSession, SessionError, decode_line

log = logging.getLogger("waterfall.claude")
IS_WINDOWS = sys.platform == "win32"


# MARK: Locating the CLI

def _is_exe(path: str) -> bool:
    return os.path.isfile(path) and (IS_WINDOWS or os.access(path, os.X_OK))


def _version_key(name: str) -> List[int]:
    n = name[1:] if name.startswith("v") else name
    out = []
    for part in n.split("."):
        digits = ""
        for ch in part:
            if ch.isdigit():
                digits += ch
            else:
                break
        out.append(int(digits or 0))
    return out


def candidate_paths() -> List[str]:
    home = os.path.expanduser("~")
    if IS_WINDOWS:
        appdata = os.environ.get("APPDATA", os.path.join(home, "AppData", "Roaming"))
        local = os.environ.get("LOCALAPPDATA", os.path.join(home, "AppData", "Local"))
        return [os.path.join(home, ".local", "bin", "claude.exe"), os.path.join(home, ".claude", "local", "claude.exe"),
                os.path.join(local, "Programs", "claude", "claude.exe"), os.path.join(appdata, "npm", "claude.cmd"),
                os.path.join(home, ".bun", "bin", "claude.exe")]
    paths = [f"{home}/.local/bin/claude", f"{home}/.claude/local/claude", "/usr/local/bin/claude", "/usr/bin/claude",
             f"{home}/.npm-global/bin/claude", f"{home}/.bun/bin/claude", "/opt/homebrew/bin/claude"]
    root = f"{home}/.nvm/versions/node"
    try:
        versions = sorted((v for v in os.listdir(root) if not v.startswith(".")), key=_version_key, reverse=True)
        paths += [f"{root}/{v}/bin/claude" for v in versions]
    except OSError:
        pass
    return paths


_cache: Dict[str, Optional[str]] = {}


def locate(override: str = "") -> Optional[str]:
    o = os.path.expanduser(override.strip())
    if o and _is_exe(o):
        return o
    cached = _cache.get("path")
    if cached and _is_exe(cached):
        return cached
    found = shutil.which("claude")
    if not found:
        found = next((p for p in candidate_paths() if _is_exe(p)), None)
    if not found and not IS_WINDOWS:
        # A login shell may know a PATH the desktop session doesn't.
        try:
            shell = os.environ.get("SHELL") or "/bin/bash"
            r = subprocess.run([shell, "-lc", "command -v claude"], capture_output=True, text=True, timeout=3,
                               env=sanitized_environment(dict(os.environ)))
            lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip().startswith("/")]
            if r.returncode == 0 and lines and _is_exe(lines[-1]):
                found = lines[-1]
        except Exception:  # noqa: BLE001
            pass
    _cache["path"] = found
    return found


def command_prefix(path: str) -> List[str]:
    """How to run the CLI at `path`. An npm .cmd shim on Windows can't take arbitrary arguments safely, so
    its JavaScript entry point is run with node directly."""
    if IS_WINDOWS and path.lower().endswith((".cmd", ".bat")):
        d = os.path.dirname(path)
        cli = os.path.join(d, "node_modules", "@anthropic-ai", "claude-code", "cli.js")
        node = os.path.join(d, "node.exe")
        if not os.path.isfile(node):
            node = shutil.which("node") or "node"
        if os.path.isfile(cli):
            return [node, cli]
        return ["cmd.exe", "/d", "/c", path]
    return [path]


_USER_CONFIG = ("CLAUDE_CODE_USE_", "CLAUDE_CODE_SKIP_", "CLAUDE_CODE_CLIENT_")
_USER_CONFIG_KEYS = {"CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_API_KEY_HELPER_TTL_MS",
                     "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"}


def sanitized_environment(base: Dict[str, str]) -> Dict[str, str]:
    env = {}
    for k, v in base.items():
        if k.startswith("CLAUDE_CODE_"):
            if k.startswith(_USER_CONFIG) or k in _USER_CONFIG_KEYS:
                env[k] = v
            continue
        if k in ("CLAUDECODE", "CLAUDE_PID", "CLAUDE_EFFORT") or k.startswith("CLAUDE_AGENT_SDK"):
            continue
        env[k] = v
    home = os.path.expanduser("~")
    sep = os.pathsep
    extra = ([os.path.join(home, ".local", "bin"), os.path.join(home, ".claude", "local")]
             + ([] if IS_WINDOWS else ["/usr/local/bin"]))
    current = [p for p in env.get("PATH", "/usr/bin:/bin" if not IS_WINDOWS else "").split(sep) if p]
    env["PATH"] = sep.join([p for p in extra if p not in current] + current)
    return env


@dataclass
class LaunchConfig:
    executable: str
    model: str
    effort: str
    system_prompt_file: str
    working_directory: str
    extra_arguments: List[str] = field(default_factory=list)

    def arguments(self) -> List[str]:
        return ["-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
                "--include-partial-messages", "--model", self.model, "--effort", self.effort, "--tools", "",
                "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}', "--safe-mode",
                "--disable-slash-commands", "--no-session-persistence",
                "--system-prompt-file", self.system_prompt_file] + self.extra_arguments


def user_message(text: str, image_jpeg: Optional[bytes]) -> str:
    import base64
    content = []
    if image_jpeg:
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": base64.b64encode(image_jpeg).decode("ascii")}})
    content.append({"type": "text", "text": text})
    return json.dumps({"type": "user", "message": {"role": "user", "content": content},
                       "parent_tool_use_id": None}, ensure_ascii=False) + "\n"


def interrupt_line(request_id: str) -> str:
    return json.dumps({"type": "control_request", "request_id": request_id, "request": {"subtype": "interrupt"}}) + "\n"


def control_error(request_id: str, message: str) -> str:
    return json.dumps({"type": "control_response",
                       "response": {"subtype": "error", "request_id": request_id, "error": message}}) + "\n"


# MARK: Child process

class _Child:
    def __init__(self, cid: int, config: LaunchConfig, loop: asyncio.AbstractEventLoop,
                 on_events: Callable[[int, list], None], on_exit: Callable[[int, int, Optional[str]], None]):
        self.id = cid
        self.config = config
        self.init_info: Optional[Initialized] = None
        self._loop = loop
        self._lock = threading.Lock()
        self._stdin_closed = False
        self._stderr = deque(maxlen=40)
        if not _is_exe(config.executable):
            raise SessionError(f"Couldn't start Claude Code: {config.executable} is not an executable file")
        kwargs = {}
        if IS_WINDOWS:
            kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True
        try:
            self.proc = subprocess.Popen(
                command_prefix(config.executable) + config.arguments(), stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=config.working_directory,
                env=sanitized_environment(dict(os.environ)), bufsize=0, **kwargs)
        except OSError as e:
            raise SessionError(f"Couldn't start Claude Code: {e}")
        self._out_done = threading.Event()
        self._err_done = threading.Event()
        threading.Thread(target=self._read_stdout, args=(on_events,), daemon=True, name=f"claude-out-{cid}").start()
        threading.Thread(target=self._read_stderr, daemon=True, name=f"claude-err-{cid}").start()
        threading.Thread(target=self._wait, args=(on_exit,), daemon=True, name=f"claude-wait-{cid}").start()

    @property
    def pid(self) -> int:
        return self.proc.pid

    @property
    def is_running(self) -> bool:
        return self.proc.poll() is None

    def write(self, line: str) -> None:
        def do():
            with self._lock:
                if self._stdin_closed:
                    return
                try:
                    self.proc.stdin.write(line.encode("utf-8"))
                    self.proc.stdin.flush()
                except (OSError, ValueError) as e:
                    log.error("Writing to claude (pid %s) failed: %s", self.pid, e)
                    self._close_stdin()
        threading.Thread(target=do, daemon=True).start() if len(line) > 64 * 1024 else do()

    def _close_stdin(self) -> None:
        if not self._stdin_closed:
            self._stdin_closed = True
            try:
                self.proc.stdin.close()
            except OSError:
                pass

    def terminate(self) -> None:
        with self._lock:
            self._close_stdin()
        if not self.is_running:
            return
        try:
            self.proc.terminate()
        except OSError:
            pass

        def kill_later():
            time.sleep(1)
            if self.is_running:
                try:
                    self.proc.kill()
                except OSError:
                    pass
        threading.Thread(target=kill_later, daemon=True).start()

    def _read_stdout(self, on_events) -> None:
        buf = b""
        try:
            while True:
                chunk = self.proc.stdout.read1(65536) if hasattr(self.proc.stdout, "read1") else self.proc.stdout.read(65536)
                if not chunk:
                    break
                buf += chunk
                lines = buf.split(b"\n")
                buf = lines.pop()
                self._deliver(lines, on_events)
            if buf:
                self._deliver([buf], on_events)
        except (OSError, ValueError):
            pass
        finally:
            self._out_done.set()

    def _deliver(self, lines, on_events) -> None:
        events = []
        for raw in lines:
            ev = decode_line(raw.decode("utf-8", "replace"))
            if ev is None:
                continue
            if isinstance(ev, ControlRequest):
                self.write(control_error(ev.request_id, f"Waterfall doesn't support {ev.subtype or 'this request'}"))
            events.append(ev)
        if events:
            try:
                self._loop.call_soon_threadsafe(on_events, self.id, events)
            except RuntimeError:
                pass

    def _read_stderr(self) -> None:
        try:
            for line in iter(self.proc.stderr.readline, b""):
                t = line.decode("utf-8", "replace").rstrip()
                if t:
                    self._stderr.append(t)
        except (OSError, ValueError):
            pass
        finally:
            self._err_done.set()

    def _wait(self, on_exit) -> None:
        status = self.proc.wait()
        self._out_done.wait(2)
        self._err_done.wait(0.5)
        tail = "\n".join(self._stderr) or None
        try:
            self._loop.call_soon_threadsafe(on_exit, self.id, status, tail)
        except RuntimeError:
            pass


class ClaudeSession(ModelSession):
    def __init__(self, config_provider: Callable[[], Optional[LaunchConfig]], prewarm_standby: bool = True):
        self.config_provider = config_provider
        self.prewarm_standby = prewarm_standby
        self.event_handler = None
        self.termination_handler = None
        self._active: Optional[_Child] = None
        self._standby: Optional[_Child] = None
        self._standby_task: Optional[asyncio.TimerHandle] = None
        self._next_id = 0
        self._unreported: set = set()
        self.standby_delay_after_init = 2.0
        self.standby_delay_after_promotion = 1.5

    @property
    def is_running(self) -> bool:
        return self._active is not None and self._active.is_running

    def start(self) -> None:
        if self._active is not None:
            if self._active.is_running:
                return
            self._unreported.add(self._active.id)
            self._active = None
        config = self.config_provider()
        if config is None:
            raise CLINotFound("Claude Code CLI not found. Install Claude Code, then run claude auth login in a terminal.")
        self._activate(config)

    def send(self, text: str, image_jpeg: Optional[bytes] = None) -> None:
        self.start()
        if self._active is None:
            raise SessionError("Claude Code isn't running.")
        self._active.write(user_message(text, image_jpeg))

    def interrupt(self) -> None:
        if self._active is not None and self._active.is_running:
            self._active.write(interrupt_line(f"waterfall-interrupt-{uuid.uuid4()}"))

    def restart(self) -> None:
        config = self.config_provider()
        if config is None:
            raise CLINotFound("Claude Code CLI not found. Install Claude Code, then run claude auth login in a terminal.")
        old, self._active = self._active, None
        try:
            self._activate(config)
        finally:
            if old is not None:
                old.terminate()

    def shutdown(self) -> None:
        if self._standby_task:
            self._standby_task.cancel()
        self._standby_task = None
        self._unreported.clear()
        for p in (self._active, self._standby):
            if p is not None:
                p.terminate()
        self._active = self._standby = None

    def _activate(self, config: LaunchConfig) -> None:
        if self._standby_task:
            self._standby_task.cancel()
        self._standby_task = None
        spare = self._standby
        if spare is not None and spare.is_running and spare.config == config:
            self._standby = None
            self._active = spare
            log.info("Promoted standby claude (pid %s)", spare.pid)
            if spare.init_info is not None:
                info, sid = spare.init_info, spare.id
                asyncio.get_running_loop().call_soon(
                    lambda: self._emit(info) if self._active is not None and self._active.id == sid else None)
            self._schedule_standby(self.standby_delay_after_promotion)
        else:
            if self._standby is not None:
                self._standby.terminate()
            self._standby = None
            self._active = self._launch(config)

    def _launch(self, config: LaunchConfig) -> _Child:
        self._next_id += 1
        child = _Child(self._next_id, config, asyncio.get_running_loop(), self._receive, self._exited)
        log.info("Launched claude (pid %s, model %s)", child.pid, config.model)
        return child

    def _schedule_standby(self, delay: float) -> None:
        if not self.prewarm_standby:
            return
        if self._standby_task:
            self._standby_task.cancel()
        self._standby_task = asyncio.get_running_loop().call_later(delay, self._launch_standby)

    def _launch_standby(self) -> None:
        self._standby_task = None
        if not self.prewarm_standby or self._standby is not None or self._active is None or not self._active.is_running:
            return
        try:
            self._standby = self._launch(self._active.config)
        except SessionError as e:
            log.error("Couldn't launch a standby claude: %s", e)

    def _receive(self, cid: int, events: list) -> None:
        for ev in events:
            if self._active is not None and self._active.id == cid:
                if isinstance(ev, Initialized):
                    self._active.init_info = ev
                    if self._standby is None and self._standby_task is None:
                        self._schedule_standby(self.standby_delay_after_init)
                self._emit(ev)
            elif self._standby is not None and self._standby.id == cid:
                if isinstance(ev, Initialized):
                    self._standby.init_info = ev
            else:
                return

    def _exited(self, cid: int, status: int, tail: Optional[str]) -> None:
        if self._active is not None and self._active.id == cid:
            self._active = None
            log.error("claude exited unexpectedly, status %s", status)
            self._terminated(tail)
        elif cid in self._unreported:
            self._unreported.discard(cid)
            self._terminated(tail)
        elif self._standby is not None and self._standby.id == cid:
            self._standby = None
            log.error("Standby claude exited, status %s", status)


# MARK: Status

@dataclass
class ClaudeStatus:
    cli_path: Optional[str] = None
    version: Optional[str] = None
    logged_in: bool = False
    auth_method: Optional[str] = None
    detail: Optional[str] = None


def status(override: str = "") -> ClaudeStatus:
    path = locate(override)
    if not path:
        return ClaudeStatus(detail="Claude Code isn't installed. Install it, then run claude auth login in a terminal.")
    env = sanitized_environment(dict(os.environ))
    st = ClaudeStatus(cli_path=path)
    try:
        r = subprocess.run(command_prefix(path) + ["--version"], capture_output=True, text=True, timeout=5, env=env)
        if r.returncode == 0:
            st.version = r.stdout.strip().split()[0] if r.stdout.strip() else None
    except Exception:  # noqa: BLE001
        pass
    try:
        r = subprocess.run(command_prefix(path) + ["auth", "status"], capture_output=True, text=True, timeout=5, env=env)
        out = (r.stdout or "") + (r.stderr or "")
        try:
            obj = json.loads(r.stdout)
            st.logged_in = bool(obj.get("loggedIn"))
            st.auth_method = obj.get("authMethod")
        except Exception:  # noqa: BLE001
            low = out.lower()
            st.logged_in = r.returncode == 0 and "not logged in" not in low
    except Exception:  # noqa: BLE001
        pass
    if not st.logged_in:
        home = os.path.expanduser("~")
        cfg = os.environ.get("CLAUDE_CONFIG_DIR") or os.path.join(home, ".claude")
        if os.path.exists(os.path.join(cfg, ".credentials.json")) or os.environ.get("ANTHROPIC_API_KEY"):
            st.logged_in = True
    if not st.logged_in:
        st.detail = "Claude Code isn't signed in. Run claude in a terminal and sign in."
    return st


