"""OpenCode as a model backend: `opencode serve` in the background (its free models need no account),
driven over its HTTP API, with a dedicated agent that has no tools."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from .. import APP_ID, APP_NAME
from .claude_cli import _is_exe, _version_key, sanitized_environment
from .config import HTTPModelConfig, err_missing_model, err_not_configured
from .events import (
    Assistant, Initialized, MessageStart, MessageStop, ModelSession, Result, TextDelta, TurnResult,
)

log = logging.getLogger("waterfall.opencode")
IS_WINDOWS = sys.platform == "win32"
AGENT_NAME = APP_ID
DEFAULT_PROVIDER = "opencode"
TOOL_REJECTION = f"No tools are available. Reply only with {APP_NAME} commands, one per line, as plain text."


class OpenCodeError(Exception):
    pass


NOT_INSTALLED = ("OpenCode isn't installed. Install it from opencode.ai (curl -fsSL https://opencode.ai/install | bash, "
                 "or npm i -g opencode-ai), then try again.")


def candidate_paths() -> List[str]:
    home = os.path.expanduser("~")
    if IS_WINDOWS:
        appdata = os.environ.get("APPDATA", os.path.join(home, "AppData", "Roaming"))
        return [os.path.join(home, ".opencode", "bin", "opencode.exe"), os.path.join(appdata, "npm", "opencode.cmd")]
    paths = [f"{home}/.opencode/bin/opencode", "/usr/local/bin/opencode", "/usr/bin/opencode",
             f"{home}/.local/bin/opencode", f"{home}/.npm-global/bin/opencode", f"{home}/.bun/bin/opencode"]
    root = f"{home}/.nvm/versions/node"
    try:
        for v in sorted((v for v in os.listdir(root) if not v.startswith(".")), key=_version_key, reverse=True):
            paths.append(f"{root}/{v}/bin/opencode")
    except OSError:
        pass
    return paths


def locate() -> Optional[str]:
    found = shutil.which("opencode") or next((p for p in candidate_paths() if _is_exe(p)), None)
    if found or IS_WINDOWS:
        return found
    try:
        shell = os.environ.get("SHELL") or "/bin/bash"
        r = subprocess.run([shell, "-lc", "command -v opencode"], capture_output=True, text=True, timeout=3)
        lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip().startswith("/")]
        if r.returncode == 0 and lines and _is_exe(lines[-1]):
            return lines[-1]
    except Exception:  # noqa: BLE001
        pass
    return None


def _command(path: str) -> List[str]:
    if IS_WINDOWS and path.lower().endswith((".cmd", ".bat")):
        return ["cmd.exe", "/d", "/c", path]
    return [path]


def split_model(model: str) -> Tuple[str, str]:
    m = model.strip()
    if "/" not in m:
        return DEFAULT_PROVIDER, m
    p, rest = m.split("/", 1)
    return p, rest


def support_directory() -> str:
    from platformdirs import user_data_dir
    return os.path.join(user_data_dir(APP_NAME, False), "OpenCode")


def agent_prompt(system_prompt: str, example_user: str, example_reply: str) -> str:
    no_tools = ("\n\nYou have no tools here, and any working directory or environment details you are shown are not "
                "part of the task: never read files or call a tool. Write every command as a plain line of text.")
    if not example_user or not example_reply:
        return system_prompt + no_tools
    return system_prompt + no_tools + f"\n\n# Example\nThis message:\n{example_user}\n\nis answered with exactly:\n{example_reply}"


def config_content(prompt: str) -> str:
    cfg = {"$schema": "https://opencode.ai/config.json", "autoupdate": False, "share": "disabled",
           "agent": {AGENT_NAME: {"mode": "primary", "description": f"{APP_NAME}: controls the computer with line commands",
                                  "prompt": prompt, "permission": {"*": "deny", "read": "ask"}}}}
    return json.dumps(cfg, sort_keys=True)


def environment(config_home: str, password: str, content: str) -> Dict[str, str]:
    env = sanitized_environment(dict(os.environ))
    for k in list(env):
        if k.startswith("OPENCODE_"):
            del env[k]
    env["XDG_CONFIG_HOME"] = config_home
    env["OPENCODE_CONFIG_CONTENT"] = content
    env["OPENCODE_SERVER_PASSWORD"] = password
    for flag in ("OPENCODE_DISABLE_CLAUDE_CODE", "OPENCODE_DISABLE_EXTERNAL_SKILLS", "OPENCODE_DISABLE_DEFAULT_PLUGINS",
                 "OPENCODE_DISABLE_PROJECT_CONFIG", "OPENCODE_DISABLE_LSP_DOWNLOAD", "OPENCODE_DISABLE_AUTOUPDATE",
                 "OPENCODE_DISABLE_SHARE"):
        env[flag] = "1"
    return env


def listening_url(line: str) -> Optional[str]:
    i = line.find("http://")
    if i < 0:
        return None
    cand = line[i:].split()[0] if line[i:].split() else ""
    try:
        from urllib.parse import urlsplit
        p = urlsplit(cand)
        if p.hostname in ("127.0.0.1", "localhost") and p.port:
            return f"http://{p.hostname}:{p.port}"
    except ValueError:
        return None
    return None


def parse_model_list(text: str) -> List[str]:
    ids = [ln.strip() for ln in text.splitlines() if "/" in ln.strip() and " " not in ln.strip()]
    own = [i[len(DEFAULT_PROVIDER) + 1:] for i in ids if i.startswith(DEFAULT_PROVIDER + "/")]
    free = [i for i in own if i.endswith("-free")]
    paid = [i for i in own if not i.endswith("-free")]
    others = [i for i in ids if not i.startswith(DEFAULT_PROVIDER + "/")]
    return free + paid + others


def list_models() -> List[str]:
    exe = locate()
    if not exe:
        raise OpenCodeError(NOT_INSTALLED)
    support = support_directory()
    cfg_home = os.path.join(support, "config")
    os.makedirs(cfg_home, exist_ok=True)
    env = environment(cfg_home, secrets.token_hex(24), config_content(""))
    try:
        r = subprocess.run(_command(exe) + ["models"], capture_output=True, text=True, timeout=30, env=env,
                           cwd=os.path.expanduser("~"))
    except Exception:  # noqa: BLE001
        raise OpenCodeError("Couldn't list OpenCode's models. Run `opencode models` in a terminal to check OpenCode.")
    if r.returncode != 0:
        raise OpenCodeError("Couldn't list OpenCode's models. Run `opencode models` in a terminal to check OpenCode.")
    return parse_model_list(r.stdout)


class _Server:
    def __init__(self, proc: subprocess.Popen, url: str, password: str, prompt: str, pid_file: str):
        self.proc, self.url, self.password, self.agent_prompt, self.pid_file = proc, url, password, prompt, pid_file

    @property
    def is_running(self) -> bool:
        return self.proc.poll() is None

    @property
    def authorization(self) -> str:
        return "Basic " + base64.b64encode(f"opencode:{self.password}".encode()).decode()

    def stop(self) -> None:
        try:
            os.remove(self.pid_file)
        except OSError:
            pass
        if not self.is_running:
            return
        try:
            self.proc.terminate()
        except OSError:
            pass

        def later():
            time.sleep(2)
            if self.is_running:
                try:
                    self.proc.kill()
                except OSError:
                    pass
        threading.Thread(target=later, daemon=True).start()


def _stop_leftover(pid_file: str) -> None:
    try:
        with open(pid_file) as f:
            pid = int(f.read().strip())
        os.remove(pid_file)
    except (OSError, ValueError):
        return
    if pid <= 1:
        return
    try:
        if IS_WINDOWS:
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True,
                                 text=True, timeout=3).stdout.lower()
            if "opencode" in out:
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=3)
        else:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode("utf-8", "replace")
            if "opencode" in cmd and "serve" in cmd:
                os.kill(pid, 15)
    except Exception:  # noqa: BLE001
        pass


def launch_server(executable: str, prompt: str, on_exit: Callable[[str], None]) -> _Server:
    """Blocking: starts `opencode serve` and waits (up to 20 s) for its address."""
    support = support_directory()
    work = os.path.join(support, "workdir")
    cfg_home = os.path.join(support, "config")
    for d in (work, cfg_home):
        os.makedirs(d, exist_ok=True)
    pid_file = os.path.join(support, "server.pid")
    _stop_leftover(pid_file)
    password = secrets.token_hex(24)
    kwargs: Dict[str, Any] = {}
    if IS_WINDOWS:
        kwargs["creationflags"] = 0x08000000
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(_command(executable) + ["serve", "--hostname", "127.0.0.1", "--port", "0", "--pure"],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=work,
                                env=environment(cfg_home, password, config_content(prompt)), **kwargs)
    except OSError as e:
        raise OpenCodeError(f"OpenCode didn't start: {e}. Run `opencode serve` in a terminal to see why.")
    try:
        with open(pid_file, "w") as f:
            f.write(str(proc.pid))
    except OSError:
        pass
    found: Dict[str, Optional[str]] = {"url": None}
    ready = threading.Event()
    tail: deque = deque(maxlen=40)

    def read_out():
        for raw in iter(proc.stdout.readline, b""):
            line = raw.decode("utf-8", "replace")
            u = listening_url(line)
            if u and not found["url"]:
                found["url"] = u
                ready.set()

    def read_err():
        for raw in iter(proc.stderr.readline, b""):
            t = raw.decode("utf-8", "replace").rstrip()
            if t:
                tail.append(t)

    def wait():
        proc.wait()
        ready.set()
        on_exit("\n".join(tail))

    for fn in (read_out, read_err, wait):
        threading.Thread(target=fn, daemon=True).start()
    ready.wait(20)
    if not found["url"]:
        detail = (tail[-1][:200] if tail else "") if proc.poll() is not None else "it didn't report a port within 20 seconds"
        try:
            proc.kill()
        except OSError:
            pass
        raise OpenCodeError(f"OpenCode didn't start{': ' + detail if detail else ''}. Run `opencode serve` in a "
                            "terminal to see why.")
    return _Server(proc, found["url"], password, prompt, pid_file)


# MARK: Event reading

class TurnReader:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.assistant: set = set()
        self.user: set = set()
        self.part_types: Dict[str, str] = {}
        self.part_messages: Dict[str, str] = {}
        self.emitted: Dict[str, int] = {}
        self.pending: Dict[str, List[Tuple[str, str]]] = {}
        self.reported: set = set()

    def read_line(self, line: str) -> List[Tuple]:
        t = line.strip()
        if not t.startswith("data:"):
            return []
        try:
            ev = json.loads(t[5:].strip())
        except Exception:
            return []
        return self.read(ev) if isinstance(ev, dict) else []

    def _is_assistant(self, mid: str) -> bool:
        return mid in self.assistant or mid not in self.user

    def read(self, ev: Dict[str, Any]) -> List[Tuple]:
        typ = ev.get("type")
        props = ev.get("properties")
        if not isinstance(typ, str) or not isinstance(props, dict):
            return []
        session = props.get("sessionID")
        if session is None and isinstance(props.get("info"), dict):
            session = props["info"].get("sessionID")
        if session is None and isinstance(props.get("part"), dict):
            session = props["part"].get("sessionID")
        if session != self.session_id:
            return []
        if typ == "message.updated":
            return self._message_updated(props.get("info") or {})
        if typ == "message.part.updated":
            return self._part_updated(props.get("part") or {})
        if typ == "message.part.delta":
            if (props.get("field") or "text") != "text":
                return []
            pid, mid, delta = props.get("partID"), props.get("messageID"), props.get("delta")
            if not isinstance(pid, str) or not isinstance(mid, str) or not isinstance(delta, str) or not delta:
                return []
            ptype = self.part_types.get(pid)
            if ptype is None:
                self.pending.setdefault(pid, []).append((mid, delta))
                return []
            if ptype != "text" or not self._is_assistant(mid):
                return []
            self.emitted[pid] = self.emitted.get(pid, 0) + len(delta)
            return [("text", delta)]
        if typ == "session.status":
            st = props.get("status") or {}
            if st.get("type") == "idle":
                return [("idle",)]
            if st.get("type") == "retry":
                m = st.get("message") or ""
                return [("retrying", m or "OpenCode is retrying a failed request.")]
            return []
        if typ == "session.idle":
            return [("idle",)]
        if typ in ("permission.asked", "permission.v2.asked"):
            rid = props.get("id")
            if not isinstance(rid, str) or not rid:
                return []
            return [("permission", rid, props.get("permission") or props.get("action") or "a tool")]
        if typ == "session.error":
            err = props.get("error") or {}
            if err.get("name") == "MessageAbortedError":
                return []
            return [("failed", self.message_of(err))]
        return []

    def _message_updated(self, info: Dict[str, Any]) -> List[Tuple]:
        mid = info.get("id")
        if not isinstance(mid, str):
            return []
        if info.get("role") == "user":
            self.user.add(mid)
            return []
        if info.get("role") != "assistant":
            return []
        self.assistant.add(mid)
        out: List[Tuple] = []
        err = info.get("error")
        if isinstance(err, dict) and err.get("name") != "MessageAbortedError":
            out.append(("failed", self.message_of(err)))
        if isinstance(info.get("time"), dict) and info["time"].get("completed") is not None and mid not in self.reported:
            self.reported.add(mid)
            tokens = info.get("tokens") or {}
            cache = tokens.get("cache") or {}
            out.append(("usage", tokens.get("input"), tokens.get("output"), cache.get("read"), info.get("finish")))
        return out

    def _part_updated(self, part: Dict[str, Any]) -> List[Tuple]:
        pid, ptype = part.get("id"), part.get("type")
        if not isinstance(pid, str) or not isinstance(ptype, str):
            return []
        mid = part.get("messageID") or self.part_messages.get(pid) or ""
        self.part_types[pid] = ptype
        self.part_messages[pid] = mid
        waiting = self.pending.pop(pid, [])
        if ptype != "text" or not self._is_assistant(mid):
            return []
        out: List[Tuple] = []
        for _, text in waiting:
            self.emitted[pid] = self.emitted.get(pid, 0) + len(text)
            out.append(("text", text))
        full = part.get("text")
        if isinstance(full, str) and len(full) > self.emitted.get(pid, 0):
            rest = full[self.emitted.get(pid, 0):]
            self.emitted[pid] = len(full)
            out.append(("text", rest))
        return out

    @staticmethod
    def message_of(err: Dict[str, Any]) -> str:
        data = err.get("data") if isinstance(err.get("data"), dict) else {}
        m = (data.get("message") or "").strip() if isinstance(data.get("message"), str) else ""
        if m:
            return m
        if isinstance(err.get("name"), str) and err["name"]:
            return err["name"]
        return "OpenCode reported an error."


def user_message(message: str) -> str:
    t = message.strip()
    low = t.lower()
    if "free usage" in low or "free limit" in low or "free tier" in low:
        return (f"OpenCode's free usage limit is reached for now. Try again later, pick another provider in "
                f"{APP_NAME} Settings, or subscribe to OpenCode Go.")
    if "opencode" in low:
        return t
    return f"OpenCode: {t or 'the request failed.'}"


def tool_call_placeholder(tool: str) -> str:
    return f"#tool-call {tool}: no tools exist here; write {APP_NAME} commands as plain lines\n"


class _Turn:
    def __init__(self, tid: int, config: HTTPModelConfig, session_id: str):
        self.id = tid
        self.config = config
        self.reader = TurnReader(session_id)
        self.started_at = time.monotonic()
        self.prompt_task: Optional[asyncio.Task] = None
        self.saw_busy = False
        self.message_started = False
        self.text = ""
        self.input = self.output = self.cache_read = None
        self.finish: Optional[str] = None
        self.rejected_tools: List[str] = []

    @property
    def duration_ms(self) -> int:
        return int((time.monotonic() - self.started_at) * 1000)


class OpenCodeSession(ModelSession):
    def __init__(self, config_provider: Callable[[], Optional[HTTPModelConfig]]):
        self.config_provider = config_provider
        self.event_handler = None
        self.termination_handler = None
        self._running = False
        self._server: Optional[_Server] = None
        self._launch_task: Optional[asyncio.Task] = None
        self._event_task: Optional[asyncio.Task] = None
        self._session_id: Optional[str] = None
        self._generation = 0
        self._queue: List[Tuple[int, str, Optional[bytes]]] = []
        self._active: Optional[_Turn] = None
        self._next_id = 0
        self._client: Optional[httpx.AsyncClient] = None

    @property
    def is_running(self) -> bool:
        return self._running

    def _loop(self):
        return asyncio.get_running_loop()

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(30.0), trust_env=False)
        return self._client

    def _valid_config(self) -> HTTPModelConfig:
        c = self.config_provider()
        if c is None:
            raise err_not_configured()
        if not c.model.strip():
            raise err_missing_model("OpenCode")
        return c

    def _current_prompt(self) -> str:
        c = self.config_provider()
        if c is None:
            return ""
        return agent_prompt(c.system_prompt, c.example_user, c.example_reply)

    def start(self) -> None:
        if self._running:
            return
        self._valid_config()
        self._running = True
        self._launch_if_needed()

    def send(self, text: str, image_jpeg: Optional[bytes] = None) -> None:
        self.start()
        self._next_id += 1
        self._queue.append((self._next_id, text, image_jpeg))
        self._start_next()

    def interrupt(self) -> None:
        turn = self._active
        if turn is None:
            return
        self._active = None
        if turn.prompt_task:
            turn.prompt_task.cancel()
        self._abort()
        events: List[Any] = []
        if turn.message_started:
            events.append(MessageStop())
        events.append(Result(TurnResult(False, "interrupted", turn.text or None, turn.duration_ms,
                                        input_tokens=turn.input, output_tokens=turn.output,
                                        cache_read_tokens=turn.cache_read, terminal_reason="interrupted")))
        self._deliver_later(events)
        self._start_next()

    def restart(self) -> None:
        self._drop_turns()
        try:
            self._valid_config()
        except Exception:
            self._running = False
            raise
        self._running = True
        self._session_id = None
        s = self._server
        if s is not None and s.is_running and s.agent_prompt == self._current_prompt():
            self._create_session(self._generation, s)
        else:
            self._stop_server()
            self._launch_if_needed()

    def shutdown(self) -> None:
        self._drop_turns()
        self._stop_server()
        self._running = False

    # Server

    def _launch_if_needed(self) -> None:
        if self._launch_task is not None or (self._server is not None and self._server.is_running):
            return
        self._generation += 1
        gen = self._generation
        prompt = self._current_prompt()
        loop = self._loop()

        def exited(detail: str):
            try:
                loop.call_soon_threadsafe(self._server_exited, gen, detail)
            except RuntimeError:
                pass

        async def go():
            try:
                exe = await asyncio.to_thread(locate)
                if not exe:
                    raise OpenCodeError(NOT_INSTALLED)
                server = await asyncio.to_thread(launch_server, exe, prompt, exited)
                if self._generation != gen:
                    server.stop()
                    return
                self._launch_task = None
                self._server = server
                self._start_events(server, gen)
                self._create_session(gen, server)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                if self._generation != gen:
                    return
                self._launch_task = None
                self._fail_queued(str(e) or "OpenCode didn't start.")

        self._launch_task = loop.create_task(go())

    def _create_session(self, gen: int, server: _Server) -> None:
        async def go():
            try:
                created = await self._post(server, "/session", {"title": APP_NAME})
                if self._generation != gen:
                    return
                sid = created.get("id") if isinstance(created, dict) else None
                if not isinstance(sid, str):
                    raise OpenCodeError("OpenCode didn't create a session.")
                self._session_id = sid
                try:
                    model = self._valid_config().model
                except Exception:  # noqa: BLE001
                    model = ""
                self._deliver_later([Initialized(sid, model)])
                self._start_next()
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                if self._generation != gen:
                    return
                self._fail_queued(f"OpenCode: {e}")
        self._loop().create_task(go())

    def _stop_server(self) -> None:
        self._generation += 1
        if self._launch_task:
            self._launch_task.cancel()
        self._launch_task = None
        if self._event_task:
            self._event_task.cancel()
        self._event_task = None
        if self._server:
            self._server.stop()
        self._server = None
        self._session_id = None

    def _server_exited(self, gen: int, detail: str) -> None:
        if self._generation != gen:
            return
        last = detail.splitlines()[-1] if detail.strip() else ""
        self._stop_server()
        if self._active is not None:
            self._fail(self._active, f"OpenCode stopped unexpectedly{': ' + last if last else ''}.")

    def _start_events(self, server: _Server, gen: int) -> None:
        if self._event_task:
            self._event_task.cancel()

        async def go():
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, read=60.0), trust_env=False) as client:
                    async with client.stream("GET", server.url + "/event",
                                             headers={"Authorization": server.authorization,
                                                      "Accept": "text/event-stream"}) as resp:
                        async for line in resp.aiter_lines():
                            if self._generation != gen:
                                return
                            self._receive(line)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                pass
            if self._generation != gen:
                return
            if self._active is not None:
                self._abort(server, self._active.reader.session_id)
                self._fail(self._active, "Lost the connection to OpenCode.")
            if server.is_running:
                await asyncio.sleep(0.5)
                if self._generation == gen:
                    self._start_events(server, gen)

        self._event_task = self._loop().create_task(go())

    def _receive(self, line: str) -> None:
        turn = self._active
        if turn is None:
            if self._session_id and "permission" in line:
                for sig in TurnReader(self._session_id).read_line(line):
                    if sig[0] == "permission":
                        self._reject(sig[1], self._session_id, False)
            return
        if '"session.status"' in line and '"busy"' in line and turn.reader.session_id in line:
            turn.saw_busy = True
        for sig in turn.reader.read_line(line):
            if self._active is not turn:
                break
            kind = sig[0]
            if kind == "text":
                if not turn.message_started:
                    turn.message_started = True
                    self._emit(MessageStart())
                turn.text += sig[1]
                self._emit(TextDelta(sig[1]))
            elif kind == "usage":
                _, i, o, cr, fin = sig
                turn.input = i if isinstance(i, int) else turn.input
                turn.output = o if isinstance(o, int) else turn.output
                turn.cache_read = cr if isinstance(cr, int) else turn.cache_read
                turn.finish = fin if isinstance(fin, str) else turn.finish
            elif kind == "idle":
                if turn.saw_busy:
                    self._complete(turn)
            elif kind == "permission":
                turn.rejected_tools.append(str(sig[2]))
                self._reject(sig[1], turn.reader.session_id, len(turn.rejected_tools) == 1)
            elif kind in ("failed", "retrying"):
                self._abort()
                self._fail(turn, user_message(sig[1]))

    # Turns

    def _start_next(self) -> None:
        while (self._active is None and self._running and self._server is not None and self._server.is_running
               and self._session_id and self._queue):
            nxt = self._queue.pop(0)
            try:
                c = self._valid_config()
            except Exception as e:  # noqa: BLE001
                self._deliver_later(self._failure_events(str(e), 0))
                continue
            if self._server.agent_prompt != self._current_prompt():
                self._queue.insert(0, nxt)
                self._stop_server()
                self._launch_if_needed()
                return
            self._begin(nxt, c, self._server, self._session_id)

    def _begin(self, nxt, c: HTTPModelConfig, server: _Server, sid: str) -> None:
        tid, text, image = nxt
        turn = _Turn(tid, c, sid)
        self._active = turn
        parts: List[Dict[str, Any]] = []
        if image and c.sends_images:
            parts.append({"type": "file", "mime": "image/jpeg", "filename": "screen.jpg",
                          "url": "data:image/jpeg;base64," + base64.b64encode(image).decode()})
        parts.append({"type": "text", "text": text})
        pid, mid = split_model(c.model)
        body = {"agent": AGENT_NAME, "model": {"providerID": pid, "modelID": mid}, "parts": parts}

        async def go():
            try:
                await self._post(server, f"/session/{sid}/prompt_async", body)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                if self._active is turn:
                    self._fail(turn, f"OpenCode didn't accept the message: {e}")
        turn.prompt_task = self._loop().create_task(go())

    def _complete(self, turn: _Turn) -> None:
        if not turn.text and turn.rejected_tools:
            turn.text = tool_call_placeholder(turn.rejected_tools[0])
        if not turn.text:
            self._fail(turn, f"OpenCode returned an empty reply from {turn.config.model}. Try again, or pick another "
                             f"model in {APP_NAME} Settings.")
            return
        self._active = None
        cut = turn.finish == "length" and not turn.text.endswith("\n")
        if turn.message_started and not cut:
            self._emit(MessageStop())
        self._emit(Assistant(turn.text, False))
        self._emit(Result(TurnResult(False, "success", turn.text, turn.duration_ms, input_tokens=turn.input,
                                     output_tokens=turn.output, cache_read_tokens=turn.cache_read,
                                     terminal_reason=TurnResult.OUTPUT_LIMIT_REASON if cut else "completed")))
        self._start_next()

    def _fail(self, turn: _Turn, message: str) -> None:
        if self._active is not turn:
            return
        self._active = None
        if turn.prompt_task:
            turn.prompt_task.cancel()
        log.error("Turn failed (%s): %s", turn.config.model, message)
        for e in self._failure_events(message, turn.duration_ms):
            self._emit(e)
        self._start_next()

    def _fail_queued(self, message: str) -> None:
        failed = list(self._queue)
        self._queue.clear()
        if self._active is not None:
            self._fail(self._active, message)
        events = []
        for _ in failed:
            events += self._failure_events(message, 0)
        self._deliver_later(events)

    def _failure_events(self, message: str, duration_ms: int) -> List[Any]:
        return [Assistant(message, True),
                Result(TurnResult(True, "error", message, duration_ms, terminal_reason=TurnResult.MODEL_API_ERROR_REASON))]

    def _reject(self, request_id: str, sid: str, with_message: bool) -> None:
        server = self._server
        if server is None:
            return
        body: Dict[str, Any] = {"reply": "reject"}
        if with_message:
            body["message"] = TOOL_REJECTION

        async def go():
            try:
                await self._post(server, f"/permission/{request_id}/reply", body)
            except OpenCodeError as e:
                if str(e).startswith("HTTP 404"):
                    return
                try:
                    await self._post(server, f"/session/{sid}/permissions/{request_id}", {"response": "reject"})
                except OpenCodeError as e2:
                    if str(e2).startswith("HTTP 404"):
                        return
                    self._abort(server, sid)
            except Exception:  # noqa: BLE001
                self._abort(server, sid)
        self._loop().create_task(go())

    def _abort(self, server: Optional[_Server] = None, sid: Optional[str] = None) -> None:
        server = server or self._server
        sid = sid or self._session_id
        if server is None or not sid:
            return

        async def go():
            try:
                await self._post(server, f"/session/{sid}/abort", {})
            except Exception:  # noqa: BLE001
                pass
        try:
            self._loop().create_task(go())
        except RuntimeError:
            pass

    def _drop_turns(self) -> None:
        if self._active is not None:
            self._abort()
            if self._active.prompt_task:
                self._active.prompt_task.cancel()
        self._active = None
        self._queue.clear()

    async def _post(self, server: _Server, path: str, body: Dict[str, Any]) -> Any:
        r = await self._http().post(server.url + path, json=body,
                                    headers={"Authorization": server.authorization, "Content-Type": "application/json"})
        if not (200 <= r.status_code < 300):
            text = r.text[:300]
            raise OpenCodeError(f"HTTP {r.status_code}{': ' + text if text else ''}")
        if not r.content:
            return None
        try:
            return r.json()
        except Exception:  # noqa: BLE001
            return None

    def _deliver_later(self, events: List[Any]) -> None:
        def flush():
            for e in events:
                self._emit(e)
        try:
            self._loop().call_soon(flush)
        except RuntimeError:
            flush()


async def test_connection(config: HTTPModelConfig) -> Tuple[bool, str]:
    probe = config.copy(system_prompt="Reply with exactly the word: done", example_user="", example_reply="")
    session = OpenCodeSession(lambda: probe)
    started = time.monotonic()
    first: List[Optional[int]] = [None]
    done: asyncio.Future = asyncio.get_running_loop().create_future()

    def handler(ev):
        if isinstance(ev, TextDelta) and first[0] is None:
            first[0] = int((time.monotonic() - started) * 1000)
        if isinstance(ev, Result) and not done.done():
            done.set_result(ev.result)

    session.event_handler = handler
    try:
        session.send("Say done.")
        result = await asyncio.wait_for(done, 60)
    except asyncio.TimeoutError:
        result = TurnResult(True, "error", "OpenCode didn't answer within 60 seconds.")
    except Exception as e:  # noqa: BLE001
        result = TurnResult(True, "error", str(e))
    finally:
        session.shutdown()
    total = int((time.monotonic() - started) * 1000)
    if result.is_error:
        return False, result.text or "OpenCode didn't answer."
    return True, f"Works: first reply after {(first[0] or total) / 1000:.1f} s (includes starting OpenCode)."
