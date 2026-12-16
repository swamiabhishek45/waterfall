"""Model-backend events (the Claude CLI stream-json vocabulary every backend speaks) and the session
interface the agent loop drives."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Optional


@dataclass
class TurnResult:
    is_error: bool
    subtype: str = ""
    text: Optional[str] = None
    duration_ms: Optional[int] = None
    api_duration_ms: Optional[int] = None
    cost_usd: Optional[float] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cache_read_tokens: Optional[int] = None
    cache_creation_tokens: Optional[int] = None
    terminal_reason: Optional[str] = None

    MODEL_API_ERROR_REASON = "model_api_error"
    OUTPUT_LIMIT_REASON = "max_tokens"

    @property
    def conversation_tokens(self) -> Optional[int]:
        parts = [p for p in (self.input_tokens, self.cache_read_tokens, self.cache_creation_tokens, self.output_tokens)
                 if p is not None]
        return sum(parts) if parts else None

    @property
    def looks_like_auth_error(self) -> bool:
        t = (self.text or "").lower()
        return ("not logged in" in t or "please run /login" in t or "/login" in t or "invalid api key" in t
                or "authentication" in t or "unauthorized" in t or "oauth" in t or "credit balance" in t
                or re.search(r"(?<![0-9])401(?![0-9])", t) is not None)


# Events. Plain tuples-like dataclasses so the agent can pattern-match with isinstance.

@dataclass
class Initialized:
    session_id: str = ""
    model: str = ""


@dataclass
class MessageStart:
    pass


@dataclass
class BlockStart:
    type: str = ""


@dataclass
class TextDelta:
    text: str


@dataclass
class MessageStop:
    pass


@dataclass
class Assistant:
    text: str
    synthetic: bool = False


@dataclass
class Result:
    result: TurnResult


@dataclass
class ControlResponse:
    request_id: Optional[str]
    success: bool
    error: Optional[str] = None


@dataclass
class ControlRequest:
    request_id: str
    subtype: str


@dataclass
class Other:
    type: str


def _int(v: Any) -> Optional[int]:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v)
    return None


def decode_line(line: str):
    """Decodes one stdout line of `claude -p --output-format stream-json`. None for blank or non-JSON lines."""
    t = line.strip()
    if not t:
        return None
    try:
        obj = json.loads(t)
    except Exception:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("type"), str):
        return None
    typ = obj["type"]
    if typ == "system":
        if obj.get("subtype") == "init":
            return Initialized(str(obj.get("session_id") or ""), str(obj.get("model") or ""))
        return Other("system/" + str(obj.get("subtype") or ""))
    if typ == "stream_event":
        ev = obj.get("event")
        if not isinstance(ev, dict) or not isinstance(ev.get("type"), str):
            return Other("stream_event")
        et = ev["type"]
        if et == "message_start":
            return MessageStart()
        if et == "content_block_start":
            block = ev.get("content_block") or {}
            return BlockStart(str(block.get("type") or "unknown"))
        if et == "content_block_delta":
            d = ev.get("delta") or {}
            if d.get("type") == "text_delta" and isinstance(d.get("text"), str):
                return TextDelta(d["text"])
            return Other("stream_event/content_block_delta")
        if et == "message_stop":
            return MessageStop()
        return Other("stream_event/" + et)
    if typ == "assistant":
        msg = obj.get("message")
        if not isinstance(msg, dict):
            return Other("assistant")
        content = msg.get("content") or []
        text = "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
                       and isinstance(b.get("text"), str))
        return Assistant(text, msg.get("model") == "<synthetic>")
    if typ == "result":
        usage = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
        subtype = str(obj.get("subtype") or "")
        text = obj.get("result") if isinstance(obj.get("result"), str) else None
        if text is None and isinstance(obj.get("errors"), list) and obj["errors"]:
            text = "; ".join(str(e) for e in obj["errors"])
        is_error = obj.get("is_error")
        return Result(TurnResult(
            is_error=is_error if isinstance(is_error, bool) else subtype.startswith("error"),
            subtype=subtype, text=text,
            duration_ms=_int(obj.get("duration_ms")), api_duration_ms=_int(obj.get("duration_api_ms")),
            cost_usd=obj.get("total_cost_usd") if isinstance(obj.get("total_cost_usd"), (int, float)) else None,
            input_tokens=_int(usage.get("input_tokens")), output_tokens=_int(usage.get("output_tokens")),
            cache_read_tokens=_int(usage.get("cache_read_input_tokens")),
            cache_creation_tokens=_int(usage.get("cache_creation_input_tokens")),
            terminal_reason=obj.get("terminal_reason") if isinstance(obj.get("terminal_reason"), str) else None,
        ))
    if typ == "control_response":
        r = obj.get("response") if isinstance(obj.get("response"), dict) else {}
        return ControlResponse(r.get("request_id"), r.get("subtype") == "success", r.get("error"))
    if typ == "control_request":
        r = obj.get("request") if isinstance(obj.get("request"), dict) else {}
        return ControlRequest(str(obj.get("request_id") or ""), str(r.get("subtype") or ""))
    return Other(typ)


class SessionError(Exception):
    """A model backend could not start or take a message. str() is a complete message for the user."""


class CLINotFound(SessionError):
    pass


class ModelSession:
    """The interface the agent loop drives. All methods are called on the agent's asyncio loop; the
    handlers are called there too."""

    event_handler: Optional[Callable[[Any], None]] = None
    termination_handler: Optional[Callable[[Optional[str]], None]] = None

    @property
    def is_running(self) -> bool:
        raise NotImplementedError

    def start(self) -> None:
        raise NotImplementedError

    def send(self, text: str, image_jpeg: Optional[bytes] = None) -> None:
        raise NotImplementedError

    def interrupt(self) -> None:
        raise NotImplementedError

    def restart(self) -> None:
        raise NotImplementedError

    def shutdown(self) -> None:
        raise NotImplementedError

    def _emit(self, event) -> None:
        h = self.event_handler
        if h is not None:
            h(event)

    def _terminated(self, tail: Optional[str]) -> None:
        h = self.termination_handler
        if h is not None:
            h(tail)



