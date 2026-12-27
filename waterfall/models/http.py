"""Streamed HTTP backends for Anthropic, OpenAI, OpenAI-compatible APIs and Ollama.

The session keeps the conversation itself and reports what it receives in the same event vocabulary as
the Claude CLI, so the agent loop drives every backend the same way."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import random
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Set, Tuple, Union
from urllib.parse import urljoin, urlsplit

import httpx

from .config import (
    BACKEND_ANTHROPIC, BACKEND_OLLAMA, BACKEND_OPENAI, KEY_BEARER, KEY_BOTH, KEY_X_API_KEY, SETTINGS_NAME,
    ConfigError, HTTPModelConfig, effort_next, effort_resolved, err_missing_key, err_not_configured,
    estimated_tokens, is_anthropic_host, normalized_host,
)
from .events import (
    Assistant, Initialized, MessageStart, MessageStop, ModelSession, Result, TextDelta, TurnResult,
)

log = logging.getLogger("waterfall.model-http")


# MARK: Conversation

@dataclass
class Jpeg:
    data: bytes


Block = Union[str, Jpeg]


@dataclass
class ChatMessage:
    role: str  # user | assistant
    blocks: List[Block]

    @property
    def joined_text(self) -> str:
        return "\n\n".join(b for b in self.blocks if isinstance(b, str))

    @property
    def images(self) -> List[bytes]:
        return [b.data for b in self.blocks if isinstance(b, Jpeg)]


OMITTED_SCREENSHOT = "[earlier screenshot omitted]"
OMITTED_ELEMENTS = "elements: (omitted from this earlier screen)"
IMAGE_UNSUPPORTED = "(A screenshot was taken but this model can't see images; use the element list.)"


def without_images_blocks(blocks: List[Block]) -> List[Block]:
    return [IMAGE_UNSUPPORTED if isinstance(b, Jpeg) else b for b in blocks]


def without_images(history: List[ChatMessage]) -> List[ChatMessage]:
    return [ChatMessage(m.role, without_images_blocks(m.blocks)) for m in history]


def compact_screens(text: str) -> str:
    if "<screen" not in text:
        return text
    out: List[str] = []
    in_screen = in_feedback = omitted = False
    for line in text.split("\n"):
        if not in_screen:
            if line.startswith("<screen"):
                in_screen, in_feedback, omitted = True, False, False
            out.append(line)
            continue
        if line.startswith("</screen>"):
            in_screen = False
            out.append(line)
            continue
        if in_feedback:
            out.append(line)
            continue
        if line.startswith("results of your last commands:"):
            in_feedback = True
            out.append(line)
            continue
        is_element = (line.startswith("#") or line == "elements:" or line.startswith("menu: ")
                      or line.startswith("running apps: ") or line.startswith("… (list truncated"))
        if is_element:
            if not omitted and not line.startswith("running apps: "):
                out.append(OMITTED_ELEMENTS)
                omitted = True
            continue
        out.append(line)
    return "\n".join(out)


def appending_user(blocks: List[Block], history: List[ChatMessage], compact: bool) -> List[ChatMessage]:
    result: List[ChatMessage] = []
    for m in history:
        if m.role == "user":
            nb: List[Block] = []
            for b in m.blocks:
                if isinstance(b, Jpeg):
                    nb.append(OMITTED_SCREENSHOT)
                else:
                    nb.append(compact_screens(b) if compact else b)
            result.append(ChatMessage("user", nb))
        else:
            result.append(ChatMessage(m.role, list(m.blocks)))
    if result and result[-1].role == "user":
        result[-1].blocks.extend(blocks)
    else:
        result.append(ChatMessage("user", list(blocks)))
    return result


def trimmed(history: List[ChatMessage], max_turns: int, target_turns: int) -> List[ChatMessage]:
    users = sum(1 for m in history if m.role == "user")
    if users <= max_turns:
        return history
    to_drop = users - max(1, min(target_turns, max_turns))
    i = 0
    while to_drop > 0 and i < len(history):
        i += 1
        while i < len(history) and history[i].role == "assistant":
            i += 1
        to_drop -= 1
    return history[i:]


def estimated_message_tokens(messages: List[ChatMessage]) -> int:
    total = 0
    for m in messages:
        s = 4
        for b in m.blocks:
            s += 1500 if isinstance(b, Jpeg) else estimated_tokens(b)
        total += s
    return total


def fitted(history: List[ChatMessage], budget: int) -> List[ChatMessage]:
    if budget <= 0 or estimated_message_tokens(history) <= budget:
        return history
    target = budget * 3 // 4
    i = 0
    while estimated_message_tokens(history[i:]) > target and len(history) - i > 1:
        i += 1
        while i < len(history) and history[i].role == "assistant":
            i += 1
    return history[i:]


def budgeted(history: List[ChatMessage], budget: int) -> List[ChatMessage]:
    if estimated_message_tokens(history) <= budget:
        return history
    newest_user = max((i for i, m in enumerate(history) if m.role == "user"), default=None)
    compacted = []
    for i, m in enumerate(history):
        if newest_user is not None and i < newest_user and m.role == "user":
            compacted.append(ChatMessage("user", [compact_screens(b) if isinstance(b, str) else b for b in m.blocks]))
        else:
            compacted.append(m)
    return fitted(compacted, budget)


# MARK: Requests

FEATURE_THINKING = "thinkingSetting"
FEATURE_REASONING = "reasoningEffort"
FEATURE_IMAGES = "images"
FEATURE_MAX_TOKENS = "maxTokensField"
REASONING_OUTPUT_TOKENS = 8192


def is_openai_host(url: str) -> bool:
    return normalized_host(url) == "api.openai.com"


def no_thinking_settings(model: str) -> Tuple[Optional[str], Optional[str]]:
    mid = model.lower().replace(".", "-")
    if "opus-5-5" in mid or "fable" in mid or "mythos" in mid:
        return None, "low"
    if "sonnet-5-5" in mid:
        return "between_tools", None
    return "disabled", None


@dataclass
class RequestPlan:
    config: HTTPModelConfig
    messages: List[ChatMessage]
    disabled: Set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.disabled = set(self.disabled)
        if not self.config.sends_images:
            self.disabled.add(FEATURE_IMAGES)

    @property
    def sends_thinking_field(self) -> bool:
        return self.config.disable_thinking and self.config.backend != BACKEND_OPENAI and FEATURE_THINKING not in self.disabled

    @property
    def sends_reasoning_field(self) -> bool:
        return (self.config.backend == BACKEND_OPENAI and bool(self.config.reasoning_effort)
                and FEATURE_REASONING not in self.disabled)

    @property
    def sends_images(self) -> bool:
        return FEATURE_IMAGES not in self.disabled

    @property
    def sends_max_tokens_field(self) -> bool:
        return (self.config.backend == BACKEND_OPENAI and not is_openai_host(self.config.base_url)
                and FEATURE_MAX_TOKENS not in self.disabled)

    @property
    def may_reason(self) -> bool:
        b = self.config.backend
        if b == BACKEND_OPENAI:
            e = (self.config.reasoning_effort or "").lower()
            if not e:
                return False
            return e != "none" or FEATURE_REASONING in self.disabled
        if b == BACKEND_ANTHROPIC:
            if not self.sends_thinking_field:
                return True
            return no_thinking_settings(self.config.model)[0] is None
        return False

    @property
    def output_token_limit(self) -> int:
        base = max(1, self.config.max_tokens)
        return max(base, REASONING_OUTPUT_TOKENS) if self.may_reason else base


def _strip_slashes(s: str) -> str:
    while s.endswith("/"):
        s = s[:-1]
    return s


def anthropic_messages_url(base: str) -> str:
    s = _strip_slashes(base)
    if s.endswith("/v1/messages"):
        return s
    if s.endswith("/v1"):
        return s + "/messages"
    return s + "/v1/messages"


def ollama_url(base: str, path: str) -> str:
    s = _strip_slashes(base)
    for suffix in ("/api", "/v1"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    return s + path


def _openai_root(base: str) -> str:
    s = _strip_slashes(base)
    for suffix in ("/chat/completions", "/responses", "/models"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    s = _strip_slashes(s)
    try:
        path = urlsplit(s).path
    except ValueError:
        path = "x"
    if path in ("", "/"):
        s += "/v1"
    return s


def openai_chat_url(base: str) -> str:
    return _openai_root(base) + "/chat/completions"


def openai_generation_url(c: HTTPModelConfig) -> str:
    return _openai_root(c.base_url) + "/responses" if c.use_responses else openai_chat_url(c.base_url)


def openai_models_url(base: str) -> str:
    return _openai_root(base) + "/models"


def anthropic_models_url(base: str) -> str:
    return anthropic_messages_url(base)[: -len("/messages")] + "/models"


ANTHROPIC_VERSION = "2023-06-01"
_RESERVED = {"authorization", "x-api-key", "anthropic-version", "content-type", "accept", "content-length", "host"}


@dataclass
class Request:
    method: str
    url: str
    headers: Dict[str, str]
    body: Optional[bytes] = None
    timeout: float = 60.0


def _apply_extra(config: HTTPModelConfig, headers: Dict[str, str]) -> None:
    for name in sorted(config.extra_headers):
        if name and name.lower() not in _RESERVED:
            headers[name] = config.extra_headers[name]


def _apply_key(config: HTTPModelConfig, style: str, url: str, headers: Dict[str, str]) -> None:
    key = config.trimmed_api_key
    if not key:
        return
    if is_anthropic_host(url):
        style = KEY_X_API_KEY
    if style in (KEY_X_API_KEY, KEY_BOTH):
        headers["x-api-key"] = key
    if style in (KEY_BEARER, KEY_BOTH):
        headers["Authorization"] = f"Bearer {key}"


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _encode(obj: Dict[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


def anthropic_body(plan: RequestPlan) -> Dict[str, Any]:
    c = plan.config
    body: Dict[str, Any] = {"model": c.model, "max_tokens": plan.output_token_limit, "stream": True}
    if c.system_prompt:
        if c.prompt_caching:
            body["system"] = [{"type": "text", "text": c.system_prompt, "cache_control": {"type": "ephemeral"}}]
        else:
            body["system"] = c.system_prompt
    last_user = max((i for i, m in enumerate(plan.messages) if m.role == "user"), default=None)
    msgs = []
    for i, m in enumerate(plan.messages):
        content: List[Dict[str, Any]] = []
        for b in m.blocks:
            if isinstance(b, Jpeg):
                content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                            "data": _b64(b.data)}})
            elif b:
                content.append({"type": "text", "text": b})
        if not content:
            content = [{"type": "text", "text": "…"}]
        if c.prompt_caching and i == last_user:
            content[-1]["cache_control"] = {"type": "ephemeral"}
        msgs.append({"role": m.role, "content": content})
    body["messages"] = msgs
    if plan.sends_thinking_field:
        thinking, effort = no_thinking_settings(c.model)
        if thinking is not None:
            body["thinking"] = {"type": thinking}
        if effort is not None:
            body["output_config"] = {"effort": effort}
    if c.temperature is not None:
        body["temperature"] = c.temperature
    return body


def _openai_user_content(blocks: List[Block]) -> Any:
    if not any(isinstance(b, Jpeg) for b in blocks):
        text = ChatMessage("user", blocks).joined_text
        return text or "…"
    images = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _b64(b.data)}}
              for b in blocks if isinstance(b, Jpeg)]
    texts = [{"type": "text", "text": b} for b in blocks if isinstance(b, str) and b]
    return images + (texts or [{"type": "text", "text": "…"}])


def openai_body(plan: RequestPlan) -> Dict[str, Any]:
    c = plan.config
    host = normalized_host(c.base_url)
    msgs: List[Dict[str, Any]] = []
    if c.system_prompt:
        msgs.append({"role": "system", "content": c.system_prompt})
    for m in plan.messages:
        if m.role == "assistant":
            msgs.append({"role": "assistant", "content": m.joined_text or "…"})
        else:
            msgs.append({"role": "user", "content": _openai_user_content(m.blocks)})
    body: Dict[str, Any] = {"model": c.model, "stream": True, "messages": msgs}
    body["max_tokens" if plan.sends_max_tokens_field else "max_completion_tokens"] = plan.output_token_limit
    if is_openai_host(c.base_url) or host == "openrouter.ai" or host.endswith(".openrouter.ai"):
        body["stream_options"] = {"include_usage": True}
    if plan.sends_reasoning_field and c.reasoning_effort:
        body["reasoning_effort"] = c.reasoning_effort
    if c.temperature is not None:
        body["temperature"] = c.temperature
    return body


def openai_responses_body(plan: RequestPlan) -> Dict[str, Any]:
    c = plan.config
    messages: List[Dict[str, Any]] = []
    for message in plan.messages:
        content: Any = message.joined_text or "…"
        if message.role == "user" and message.images:
            content = [
                {"type": "input_image", "image_url": "data:image/jpeg;base64," + _b64(block.data),
                 "detail": "auto"} if isinstance(block, Jpeg) else {"type": "input_text", "text": block}
                for block in message.blocks if block
            ]
        messages.append({"role": message.role, "content": content})
    body = {"model": c.model, "input": messages, "stream": True, "store": False,
            "max_output_tokens": plan.output_token_limit}
    if c.system_prompt:
        body["instructions"] = c.system_prompt
    if plan.sends_reasoning_field:
        body["reasoning"] = {"effort": c.reasoning_effort}
    if c.temperature is not None:
        body["temperature"] = c.temperature
    return body


def ollama_body(plan: RequestPlan) -> Dict[str, Any]:
    c = plan.config
    msgs: List[Dict[str, Any]] = []
    if c.system_prompt:
        msgs.append({"role": "system", "content": c.system_prompt})
    for m in plan.messages:
        entry: Dict[str, Any] = {"role": m.role, "content": m.joined_text}
        if m.images:
            entry["images"] = [_b64(i) for i in m.images]
        msgs.append(entry)
    options: Dict[str, Any] = {"num_ctx": c.ollama_context_length, "num_predict": plan.output_token_limit}
    if c.temperature is not None:
        options["temperature"] = c.temperature
    body: Dict[str, Any] = {"model": c.model, "messages": msgs, "stream": True, "keep_alive": c.ollama_keep_alive,
                            "options": options}
    if plan.sends_thinking_field:
        body["think"] = False
    return body


def chat_request(plan: RequestPlan) -> Request:
    c = plan.config
    messages = list(plan.messages)
    if c.example_user and c.example_reply:
        messages = [ChatMessage("user", [c.example_user]), ChatMessage("assistant", [c.example_reply])] + messages
    if not plan.sends_images:
        messages = without_images(messages)
    p = RequestPlan(c, messages, plan.disabled)
    headers: Dict[str, str] = {}
    _apply_extra(c, headers)
    if c.backend == BACKEND_OLLAMA:
        headers["content-type"] = "application/json"
        headers["accept"] = "application/x-ndjson"
        return Request("POST", ollama_url(c.base_url, "/api/chat"), headers, _encode(ollama_body(p)), c.request_timeout)
    if c.backend == BACKEND_OPENAI:
        url = openai_generation_url(c)
        _apply_key(c, KEY_BEARER, url, headers)
        headers["content-type"] = "application/json"
        headers["accept"] = "text/event-stream"
        body = openai_responses_body(p) if c.use_responses else openai_body(p)
        return Request("POST", url, headers, _encode(body), c.request_timeout)
    url = anthropic_messages_url(c.base_url)
    _apply_key(c, c.api_key_header or KEY_BOTH, url, headers)
    headers["anthropic-version"] = ANTHROPIC_VERSION
    headers["content-type"] = "application/json"
    headers["accept"] = "text/event-stream"
    return Request("POST", url, headers, _encode(anthropic_body(p)), c.request_timeout)


def warm_up_request(c: HTTPModelConfig) -> Optional[Request]:
    if c.backend in (BACKEND_ANTHROPIC, BACKEND_OPENAI):
        url = openai_generation_url(c) if c.backend == BACKEND_OPENAI else anthropic_messages_url(c.base_url)
        return Request("HEAD", url, {}, None, 10)
    if c.backend == BACKEND_OLLAMA:
        return Request("POST", ollama_url(c.base_url, "/api/generate"), {"content-type": "application/json"},
                       _encode({"model": c.model, "keep_alive": c.ollama_keep_alive}), 300)
    return None


def models_request(c: HTTPModelConfig, models_url: Optional[str]) -> Request:
    if models_url:
        url, style = models_url, KEY_BEARER
    elif c.backend == BACKEND_OPENAI:
        url, style = openai_models_url(c.base_url), KEY_BEARER
    elif c.backend == BACKEND_OLLAMA:
        url, style = ollama_url(c.base_url, "/api/tags"), KEY_BEARER
    else:
        url, style = anthropic_models_url(c.base_url), c.api_key_header or KEY_BOTH
    headers: Dict[str, str] = {}
    _apply_extra(c, headers)
    if c.backend != BACKEND_OLLAMA or models_url:
        _apply_key(c, style, url, headers)
    if not models_url and c.backend == BACKEND_ANTHROPIC:
        headers["anthropic-version"] = ANTHROPIC_VERSION
    headers["accept"] = "application/json"
    return Request("GET", url, headers, None, 15)


def model_names(body: bytes) -> Optional[List[str]]:
    try:
        obj = json.loads(body)
    except Exception:
        return None
    if isinstance(obj, dict):
        entries = obj.get("data") if isinstance(obj.get("data"), list) else obj.get("models")
        if not isinstance(entries, list):
            return None
    elif isinstance(obj, list):
        entries = obj
    else:
        return None
    names = []
    for e in entries:
        raw = None
        if isinstance(e, str):
            raw = e
        elif isinstance(e, dict):
            for k in ("id", "name", "model"):
                if isinstance(e.get(k), str):
                    raw = e[k]
                    break
        if raw:
            n = raw.strip()
            if n.startswith("models/"):
                n = n[len("models/"):]
            if n:
                names.append(n)
    return names


# MARK: Failures

class ModelFailure(Exception):
    def __init__(self, kind: str, status: Optional[int] = None, type: Optional[str] = None,
                 message: Optional[str] = None, code: Optional[int] = None, transport: Optional[str] = None,
                 stop_reason: Optional[str] = None, host: Optional[str] = None):
        super().__init__(kind)
        self.kind = kind  # api | transport | truncated | empty | invalid_response | invalid_request | redirected
        self.status = status
        self.type = type
        self.message = message
        self.code = code
        self.transport = transport  # cannot_connect | timed_out | connection_lost | dns | tls | offline | other
        self.stop_reason = stop_reason
        self.host = host

    def rejected_feature(self, plan: RequestPlan) -> Optional[str]:
        if self.kind != "api" or self.status is None:
            return None
        lowered = (self.message or "").lower()
        status = self.status
        is_request_error = status in (400, 422)
        if is_request_error and plan.sends_max_tokens_field and "max_completion_tokens" in lowered:
            return FEATURE_MAX_TOKENS
        if plan.sends_reasoning_field and is_request_error and (
                any(w in lowered for w in ("reasoning", "think", "budget"))
                or _quotes_effort(plan.config.reasoning_effort, lowered)):
            return FEATURE_REASONING
        if plan.sends_thinking_field and status == 400 and any(w in lowered for w in ("think", "output_config", "effort")):
            return FEATURE_THINKING
        if plan.sends_images and any(m.images for m in plan.messages):
            mentions = any(w in lowered for w in ("image", "vision", "multimodal", "multi-modal", "content type"))
            if mentions and status in (400, 415, 422):
                return FEATURE_IMAGES
            if status == 404 and "image input" in lowered:
                return FEATURE_IMAGES
            users = [m for m in plan.messages if m.role == "user"]
            newest_has_image = bool(users and users[-1].images)
            wants_string = "must be a string" in lowered or ("content" in lowered and "string" in lowered)
            if newest_has_image and is_request_error and wants_string:
                return FEATURE_IMAGES
        return None

    @property
    def rejects_parameter_itself(self) -> bool:
        if self.kind != "api" or not self.message:
            return False
        lowered = self.message.lower()
        return any(w in lowered for w in ("unrecognized", "unsupported parameter", "unknown parameter", "unknown field",
                                          "unknown name", "extra inputs are not permitted"))


def _quotes_effort(effort: Optional[str], message: str) -> bool:
    if not effort or effort.lower() not in ("none", "minimal"):
        return False
    e = effort.lower()
    return f"'{e}'" in message or f'"{e}"' in message


def _json_obj(text: str) -> Optional[Dict[str, Any]]:
    try:
        o = json.loads(text)
    except Exception:
        return None
    return o if isinstance(o, dict) else None


def _first_obj_in_array(text: str) -> Optional[Dict[str, Any]]:
    try:
        o = json.loads(text)
    except Exception:
        return None
    if isinstance(o, list) and o and isinstance(o[0], dict):
        return o[0]
    return None


def _jint(v: Any) -> Optional[int]:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v == v and v not in (float("inf"), float("-inf")):
        return int(v)
    return None


_SPECIFIC_CODES = {"invalid_api_key", "model_not_found", "insufficient_quota", "rate_limit_exceeded",
                   "context_length_exceeded"}


def _error_type(error: Dict[str, Any]) -> Optional[str]:
    t = error.get("type") if isinstance(error.get("type"), str) and error.get("type") else None
    c = error.get("code") if isinstance(error.get("code"), str) and error.get("code") else None
    if c and (t is None or t in ("invalid_request_error", "error")):
        if c in _SPECIFIC_CODES or t is None:
            return c
    return t or (error.get("status") if isinstance(error.get("status"), str) else None)


def failure_from_json(obj: Dict[str, Any], status: Optional[int]) -> Optional[ModelFailure]:
    err = obj.get("error")
    if isinstance(err, dict):
        msg = err.get("message") if isinstance(err.get("message"), str) else (
            obj.get("message") if isinstance(obj.get("message"), str) else None)
        return ModelFailure("api", status, _error_type(err), msg, _jint(err.get("code")))
    if isinstance(err, str):
        t = obj.get("type") if isinstance(obj.get("type"), str) and obj.get("type") != "error" else None
        return ModelFailure("api", status, t, err)
    base = obj.get("base_resp")
    if isinstance(base, dict):
        code = _jint(base.get("status_code"))
        if code is not None and code != 0:
            return ModelFailure("api", status, None, base.get("status_msg") if isinstance(base.get("status_msg"), str) else None, code)
    if obj.get("type") == "error":
        return ModelFailure("api", status, None, obj.get("message") if isinstance(obj.get("message"), str) else None)
    if status is not None and status >= 400:
        m = obj.get("message") if isinstance(obj.get("message"), str) else (
            obj.get("detail") if isinstance(obj.get("detail"), str) else None)
        return ModelFailure("api", status, None, m)
    return None


def failure_from_body(status: int, body: str) -> ModelFailure:
    obj = _json_obj(body) or _first_obj_in_array(body)
    if obj is not None:
        f = failure_from_json(obj, status)
        if f is not None:
            return f
    t = body.strip()
    return ModelFailure("api", status, None, t or None)


def effective_status(status: Optional[int], type: Optional[str], code: Optional[int]) -> Optional[int]:
    if type == "overloaded_error":
        return 529
    if status in (401, 403):
        return status
    table = {
        "authentication_error": 401, "permission_error": 403, "billing_error": 402, "not_found_error": 404,
        "request_too_large": 413, "rate_limit_error": 429, "timeout_error": 504,
        "invalid_api_key": 401, "UNAUTHENTICATED": 401, "PERMISSION_DENIED": 403, "insufficient_quota": 402,
        "rate_limit_exceeded": 429, "RESOURCE_EXHAUSTED": 429,
    }
    if type in table:
        return table[type]
    with_status = {"api_error": 500, "invalid_request_error": 400, "model_not_found": 404, "NOT_FOUND": 404,
                   "UNAVAILABLE": 503, "DEADLINE_EXCEEDED": 504, "INTERNAL": 500, "INVALID_ARGUMENT": 400,
                   "FAILED_PRECONDITION": 400, "context_length_exceeded": 400}
    if type in with_status:
        return status if status is not None else with_status[type]
    if code in (1004, 2049):
        return 401
    if code == 1008:
        return 402
    if code in (1002, 1039):
        return 429
    if code in (1000, 1001, 1013):
        return status if status is not None else 500
    if code == 2013:
        return status if status is not None else 400
    if code is not None and status is None and 400 <= code <= 599:
        return code
    return status


def message_says_key_invalid(message: Optional[str]) -> bool:
    lowered = (message or "").lower()
    if not ("api key" in lowered or "api_key" in lowered or "apikey" in lowered):
        return False
    return any(w in lowered for w in ("invalid", "not valid", "incorrect", "expired", "missing", "no auth", "revoked",
                                      "pass a valid", "provide a valid", "requires a valid"))


def redacted(text: str, secret: str) -> Optional[str]:
    key = secret.strip()
    if not key:
        return text
    out = text.replace(key, "[redacted]")
    window = 10
    if len(key) >= window:
        for start in range(0, len(key) - window + 1):
            if key[start:start + window] in out:
                return None
    return out


def sanitized_detail(message: Optional[str], secret: str, limit: int = 240) -> Optional[str]:
    raw = (message or "").strip()
    if not raw:
        return None
    lowered = raw.lower()
    if lowered.startswith("<!doctype") or "<html" in lowered:
        return None
    collapsed = " ".join(raw.split())
    safe = redacted(collapsed, secret)
    if safe is None:
        return None
    if len(safe) > limit:
        safe = safe[: limit - 1] + "…"
    return safe


def transport_message(kind: Optional[str], c: HTTPModelConfig) -> str:
    provider, host = c.provider_name, c.host_description
    seconds = int(round(c.request_timeout))
    ollama = c.backend == BACKEND_OLLAMA
    if kind == "cannot_connect" and ollama and c.is_loopback_host:
        return "Ollama isn't running. Start the Ollama app or run: ollama serve"
    if kind == "cannot_connect" and c.backend == BACKEND_OPENAI and c.is_loopback_host:
        return (f"Couldn't connect to {provider} at {host}. Start its local server (in LM Studio: Developer tab, "
                f"Start Server) and check the base URL in {SETTINGS_NAME}.")
    if kind == "cannot_connect":
        if ollama:
            return f"Couldn't connect to Ollama at {host}. Check that it's running and the URL in {SETTINGS_NAME}."
        return f"Couldn't connect to {host}. Check your internet connection and the base URL in {SETTINGS_NAME}."
    if kind == "timed_out":
        if ollama:
            return f"Ollama didn't respond within {seconds} s. The model may still be loading; try again in a moment."
        return f"{provider} didn't respond within {seconds} s. Check your internet connection and try again."
    if kind == "offline":
        return "You're offline. Check your internet connection and try again."
    if kind == "dns":
        return f"Couldn't find {host}. Check your internet connection and the base URL in {SETTINGS_NAME}."
    if kind == "connection_lost":
        return f"The connection to {provider} was lost. Try again."
    if kind == "tls":
        return f"Couldn't make a secure connection to {host}. Check the base URL in {SETTINGS_NAME}."
    if kind == "bad_url":
        return f"The {provider} base URL isn't valid. Check it in {SETTINGS_NAME}."
    return f"Couldn't reach {provider}."


def failure_message(error: BaseException, c: HTTPModelConfig) -> str:
    if isinstance(error, ConfigError):
        return str(error)
    if not isinstance(error, ModelFailure):
        return f"{c.provider_name} failed."
    f = error
    provider = c.provider_name
    if f.kind == "api":
        return _api_message(f, c)
    if f.kind == "transport":
        return transport_message(f.transport, c)
    if f.kind == "truncated":
        return f"{provider} closed the connection before the reply finished. Try again."
    if f.kind == "empty":
        if f.stop_reason in ("max_tokens", "length"):
            return f"{c.model} used up its {c.max_tokens} output tokens without replying. Try again."
        if f.stop_reason == "refusal":
            return f"{provider} declined to answer this request."
        return f"{c.model} returned an empty reply. Try again."
    if f.kind == "invalid_response":
        return f"{provider} sent a reply Waterfall couldn't read. Check the base URL in {SETTINGS_NAME}."
    if f.kind == "invalid_request":
        return f"Waterfall couldn't build the request for {provider}. Check the model settings in {SETTINGS_NAME}."
    if f.kind == "redirected":
        target = f" ({f.host})" if f.host else ""
        return (f"{provider} redirected the request to another server{target}. Waterfall doesn't follow that, so your "
                f"API key and screen stay private. Check the base URL in {SETTINGS_NAME}.")
    return f"{provider} failed."


def _api_message(f: ModelFailure, c: HTTPModelConfig) -> str:
    provider, model = c.provider_name, c.model
    detail = sanitized_detail(f.message, c.api_key)
    details = f" Details: {detail}" if detail else ""
    if c.backend == BACKEND_OLLAMA:
        lowered = (f.message or "").lower()
        if "page not found" in lowered:
            return (f"The server at {c.host_description} doesn't look like Ollama (no /api/chat). Check the Ollama URL "
                    f"in {SETTINGS_NAME}.")
        if f.status == 404 or ("not found" in lowered and "model" in lowered):
            return f"Ollama doesn't have {model}. Run: ollama pull {model}"
        if f.status in (401, 403):
            return f"Ollama needs you to sign in to use {model}. Run: ollama signin"
        if "does not support" in lowered and "image" in lowered:
            return f"{model} can't read screenshots. Pick a vision model, or set screenshots to Never in {SETTINGS_NAME}."
        return f"Ollama couldn't run {model}." + details
    eff = effective_status(f.status, f.type, f.code)
    if eff in (400, None) and message_says_key_invalid(f.message):
        eff = 401
    if eff == 401:
        return f"{provider} rejected the API key (invalid api key). Check it in {SETTINGS_NAME}."
    if eff == 403:
        return (f"{provider} rejected the API key (invalid api key), or it isn't allowed to use {model}. "
                f"Check it in {SETTINGS_NAME}.")
    if eff == 402:
        return f"{provider} says the account can't pay for {model} (402). Top up or check your plan, then try again." + details
    if eff == 404:
        return (f"{provider} couldn't find the model \"{model}\" (404). Check the model name and base URL in "
                f"{SETTINGS_NAME}." + details)
    if eff == 413:
        return f"The request was too large for {provider} (413). Start a new conversation, or use fewer screenshots." + details
    if eff == 429:
        return f"{provider} is rate limiting requests (429). Wait a moment, then try again." + details
    if eff == 529:
        return f"{provider} is overloaded right now. Try again in a moment."
    if eff == 503:
        return f"{provider} is temporarily unavailable (503). Try again in a moment."
    if eff == 504:
        return f"{provider} took too long to answer (504). Try again."
    if eff is not None and 500 <= eff <= 599:
        return f"{provider} had a server error (HTTP {eff}). Try again in a moment." + details
    if eff == 400:
        return f"{provider} rejected the request (400)." + details
    if eff is not None:
        return f"{provider} returned an error (HTTP {eff})." + details
    return f"{provider} reported an error." + details


def listing_message(status: int, body: str, url: str, c: HTTPModelConfig) -> str:
    provider = c.provider_name
    if status == 404:
        try:
            path = urlsplit(url).path
        except ValueError:
            path = ""
        return f"{provider} doesn't offer a model list at {path or c.host_description} (404). Type the model name instead."
    if status in (401, 403) and not c.trimmed_api_key:
        return str(err_missing_key(provider))
    if c.backend == BACKEND_OLLAMA:
        return f"Ollama couldn't list its models (HTTP {status}). Check the Ollama URL in {SETTINGS_NAME}."
    return failure_message(failure_from_body(status, body), c)


# MARK: Retry policy

@dataclass
class RetryPolicy:
    max_retries: int = 2
    budget: float = 6.0
    backoff: Tuple[float, ...] = (0.4, 1.2)
    max_retry_after: float = 3.0
    jitter: Callable[[], float] = lambda: random.uniform(0.8, 1.2)

    def decision(self, f: ModelFailure, retry_after: Optional[float], attempt: int, elapsed: float,
                 server_is_local: bool = False) -> Optional[float]:
        """Seconds to wait before retrying, or None to fail."""
        if attempt >= self.max_retries:
            return None
        if f.kind == "transport":
            if f.transport == "connection_lost":
                delay = 0.0
            elif f.transport == "cannot_connect" and server_is_local:
                return None
            elif f.transport in ("cannot_connect", "tls", "dns"):
                delay = self._backoff(attempt)
            else:
                return None
        elif f.kind == "truncated":
            delay = self._backoff(attempt)
        elif f.kind == "api":
            eff = effective_status(f.status, f.type, f.code)
            if eff in (500, 502, 503, 504, 529):
                delay = self._backoff(attempt)
            elif eff == 429:
                if retry_after is None or retry_after > self.max_retry_after:
                    return None
                delay = max(retry_after, 0.0)
            else:
                return None
        else:
            return None
        return None if elapsed + delay > self.budget else delay

    def _backoff(self, attempt: int) -> float:
        if not self.backoff:
            return 0.0
        return self.backoff[min(attempt, len(self.backoff) - 1)] * max(0.0, self.jitter())

    @staticmethod
    def retry_after(header: Optional[str]) -> Optional[float]:
        try:
            s = float((header or "").strip())
        except ValueError:
            return None
        if s != s or s < 0 or s == float("inf"):
            return None
        return min(s, 86400.0)


NO_RETRY = RetryPolicy(max_retries=0)


# MARK: Streaming

@dataclass
class StreamEvent:
    kind: str  # started | text | usage | stop | finished | feature_rejected | effort_lowered
    value: Any = None


@dataclass
class Usage:
    input: Optional[int] = None
    output: Optional[int] = None
    cache_read: Optional[int] = None

    def merge(self, o: "Usage") -> None:
        if o.input is not None:
            self.input = o.input
        if o.output is not None:
            self.output = o.output
        if o.cache_read is not None:
            self.cache_read = o.cache_read

    @staticmethod
    def anthropic(u: Dict[str, Any]) -> "Usage":
        return Usage(_jint(u.get("input_tokens")), _jint(u.get("output_tokens")), _jint(u.get("cache_read_input_tokens")))

    @staticmethod
    def openai(u: Dict[str, Any]) -> "Usage":
        details = u.get("prompt_tokens_details") if isinstance(u.get("prompt_tokens_details"), dict) else {}
        cached = _jint(details.get("cached_tokens"))
        if cached is None:
            cached = _jint(u.get("prompt_cache_hit_tokens"))
        return Usage(_jint(u.get("prompt_tokens")), _jint(u.get("completion_tokens")), cached)


class SSEParser:
    def __init__(self) -> None:
        self.event: Optional[str] = None
        self.data: List[str] = []
        self.has_data = False

    def feed(self, line: str) -> Optional[Tuple[Optional[str], str]]:
        if line == "":
            return self._dispatch()
        if line.startswith(":"):
            return None
        if ":" in line:
            fname, value = line.split(":", 1)
            if value.startswith(" "):
                value = value[1:]
        else:
            fname, value = line, ""
        if fname == "event":
            pending = self._dispatch() if self.has_data else None
            self.event = value
            return pending
        if fname == "data":
            self.data.append(value)
            self.has_data = True
        return None

    def finish(self) -> Optional[Tuple[Optional[str], str]]:
        return self._dispatch()

    def _dispatch(self):
        try:
            if not self.has_data:
                return None
            return (self.event, "\n".join(self.data))
        finally:
            self.event = None
            self.data = []
            self.has_data = False


def decode_anthropic(message: Tuple[Optional[str], str]) -> List[StreamEvent]:
    obj = _json_obj(message[1])
    if obj is None:
        return []
    t = obj.get("type") if isinstance(obj.get("type"), str) else (message[0] or "")
    if t == "message_start":
        ev = [StreamEvent("started")]
        msg = obj.get("message")
        if isinstance(msg, dict) and isinstance(msg.get("usage"), dict):
            ev.append(StreamEvent("usage", Usage.anthropic(msg["usage"])))
        return ev
    if t == "content_block_start":
        b = obj.get("content_block")
        if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str) and b["text"]:
            return [StreamEvent("text", b["text"])]
        return []
    if t == "content_block_delta":
        d = obj.get("delta")
        if isinstance(d, dict) and d.get("type") == "text_delta" and isinstance(d.get("text"), str) and d["text"]:
            return [StreamEvent("text", d["text"])]
        return []
    if t == "message_delta":
        ev = []
        d = obj.get("delta")
        if isinstance(d, dict) and isinstance(d.get("stop_reason"), str):
            ev.append(StreamEvent("stop", d["stop_reason"]))
        if isinstance(obj.get("usage"), dict):
            ev.append(StreamEvent("usage", Usage.anthropic(obj["usage"])))
        return ev
    if t == "message_stop":
        return [StreamEvent("finished")]
    if t == "error":
        raise failure_from_json(obj, None) or ModelFailure("api")
    return []


def decode_ollama(line: str) -> List[StreamEvent]:
    t = line.strip()
    obj = _json_obj(t) if t else None
    if obj is None:
        return []
    if obj.get("error") is not None:
        raise failure_from_json(obj, None) or ModelFailure("api")
    ev = []
    msg = obj.get("message")
    if isinstance(msg, dict) and isinstance(msg.get("content"), str) and msg["content"]:
        ev.append(StreamEvent("text", msg["content"]))
    if obj.get("done") is True:
        ev.append(StreamEvent("usage", Usage(_jint(obj.get("prompt_eval_count")), _jint(obj.get("eval_count")))))
        if isinstance(obj.get("done_reason"), str):
            ev.append(StreamEvent("stop", obj["done_reason"]))
        ev.append(StreamEvent("finished"))
    return ev


def _content_text(content: Any) -> Optional[str]:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return None
    text = "".join(p.get("text", "") for p in content if isinstance(p, dict)
                   and (p.get("type") or "text") == "text" and isinstance(p.get("text"), str))
    return text or None


def _norm_stop(reason: str) -> str:
    return {"length": "max_tokens", "content_filter": "refusal", "stop": "end_turn"}.get(reason, reason)


def decode_openai_chunk(obj: Dict[str, Any]) -> List[StreamEvent]:
    if isinstance(obj.get("error"), (dict, str)):
        raise failure_from_json(obj, None) or ModelFailure("api")
    ev = []
    choices = obj.get("choices") if isinstance(obj.get("choices"), list) else []
    if obj.get("choices") is not None or obj.get("object") == "chat.completion.chunk":
        ev.append(StreamEvent("started"))
    choice = next((c for c in choices if isinstance(c, dict) and _jint(c.get("index")) == 0), None)
    if choice is None and choices and isinstance(choices[0], dict):
        choice = choices[0]
    if choice is not None:
        delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else (
            choice.get("message") if isinstance(choice.get("message"), dict) else {})
        text = _content_text(delta.get("content"))
        if text:
            ev.append(StreamEvent("text", text))
        if isinstance(choice.get("finish_reason"), str):
            ev.append(StreamEvent("stop", _norm_stop(choice["finish_reason"])))
    if isinstance(obj.get("usage"), dict):
        ev.append(StreamEvent("usage", Usage.openai(obj["usage"])))
    return ev


def decode_openai(message: Tuple[Optional[str], str]) -> List[StreamEvent]:
    data = message[1].strip()
    if data == "[DONE]":
        return [StreamEvent("finished")]
    obj = _json_obj(data)
    if obj is None:
        return []
    return decode_openai_chunk(obj)


class ThinkTagFilter:
    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self, holds_untagged_start: bool = False):
        self.holds = holds_untagged_start
        self.state = "start"
        self.pending = ""
        self.drop_ws = False

    def feed(self, text: str) -> str:
        self.pending += text
        out = ""
        while True:
            if self.state == "start":
                t = self.pending.lstrip()
                if not t or (self.OPEN.startswith(t) and len(t) < len(self.OPEN)):
                    return out
                if t.startswith(self.OPEN):
                    self.pending = t[len(self.OPEN):]
                    self.state = "thinking"
                else:
                    self.state = "undecided" if self.holds else "visible"
            elif self.state == "thinking":
                i = self.pending.find(self.CLOSE)
                if i < 0:
                    self.pending = self.pending[-(len(self.CLOSE) - 1):]
                    return out
                self.pending = self.pending[i + len(self.CLOSE):]
                self.drop_ws = True
                self.state = "visible"
            elif self.state == "undecided":
                i = self.pending.find(self.CLOSE)
                if i < 0:
                    return out
                self.pending = self.pending[i + len(self.CLOSE):]
                self.drop_ws = True
                self.state = "visible"
            else:
                if self.drop_ws:
                    self.pending = self.pending.lstrip()
                    if not self.pending:
                        return out
                    self.drop_ws = False
                i = self.pending.find(self.OPEN)
                if i >= 0:
                    out += self.pending[:i]
                    self.pending = self.pending[i + len(self.OPEN):]
                    self.state = "thinking"
                    continue
                self.pending = self.pending.replace(self.CLOSE, "")
                held = self._partial_suffix(self.pending)
                out += self.pending[: len(self.pending) - held]
                self.pending = self.pending[len(self.pending) - held:]
                return out

    def finish(self) -> str:
        p, self.pending = self.pending, ""
        return "" if self.state == "thinking" else p

    def _partial_suffix(self, text: str) -> int:
        m = min(len(text), len(self.CLOSE) - 1)
        for n in range(m, 0, -1):
            s = text[-n:]
            if self.OPEN.startswith(s) or self.CLOSE.startswith(s):
                return n
        return 0

    @staticmethod
    def may_open_untagged(model: str) -> bool:
        mid = model.lower()
        if "think" in mid or "reasoner" in mid or "qwq" in mid:
            return True
        return "r1" in re.split(r"[^a-z0-9]+", mid)


# MARK: Transport

def _transport_kind(e: BaseException) -> str:
    if isinstance(e, (httpx.ConnectTimeout, httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout)):
        return "timed_out"
    if isinstance(e, httpx.ConnectError):
        s = str(e).lower()
        if "name or service not known" in s or "nodename nor servname" in s or "getaddrinfo" in s or "name resolution" in s:
            return "dns"
        if "ssl" in s or "certificate" in s or "tls" in s:
            return "tls"
        if "network is unreachable" in s:
            return "offline"
        return "cannot_connect"
    if isinstance(e, (httpx.RemoteProtocolError, httpx.ReadError)):
        return "connection_lost"
    if isinstance(e, httpx.UnsupportedProtocol) or isinstance(e, httpx.InvalidURL):
        return "bad_url"
    return "other"


def _origin(url: str) -> Tuple[str, str, Optional[int]]:
    p = urlsplit(url)
    scheme = (p.scheme or "").lower()
    port = p.port or (443 if scheme == "https" else 80 if scheme == "http" else None)
    return scheme, normalized_host(url), port


def make_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(follow_redirects=False, timeout=httpx.Timeout(60.0, connect=10.0),
                             limits=httpx.Limits(max_connections=8, max_keepalive_connections=4), trust_env=True,
                             headers={"user-agent": "Waterfall/1.0"})


async def _open(client: httpx.AsyncClient, req: Request) -> httpx.Response:
    """Sends a request, following only same-origin redirects (the key and screen never go elsewhere)."""
    url = req.url
    for _ in range(4):
        r = client.build_request(req.method, url, headers=req.headers, content=req.body,
                                 timeout=httpx.Timeout(req.timeout, connect=min(10.0, req.timeout)))
        resp = await client.send(r, stream=True)
        if 300 <= resp.status_code < 400 and resp.status_code != 304:
            loc = resp.headers.get("location")
            await resp.aclose()
            target = urljoin(url, loc) if loc else None
            if target and _origin(target) == _origin(url) and resp.status_code in (307, 308):
                url = target
                continue
            raise ModelFailure("redirected", host=normalized_host(target) if target else None)
        return resp
    raise ModelFailure("redirected")


async def _read_limited(resp: httpx.Response, limit: int) -> bytes:
    data = bytearray()
    async for chunk in resp.aiter_bytes():
        data.extend(chunk)
        if len(data) >= limit:
            break
    return bytes(data)


async def _lines(resp: httpx.Response) -> AsyncIterator[str]:
    buf = bytearray()
    async for chunk in resp.aiter_bytes():
        buf.extend(chunk)
        while True:
            i = buf.find(b"\n")
            if i < 0:
                break
            line = bytes(buf[:i])
            del buf[: i + 1]
            if line.endswith(b"\r"):
                line = line[:-1]
            yield line.decode("utf-8", "replace")
    if buf:
        line = bytes(buf)
        if line.endswith(b"\r"):
            line = line[:-1]
        yield line.decode("utf-8", "replace")


async def _send(client, req: Request, plan: RequestPlan, emit, retry_after_box: list) -> None:
    resp = await _open(client, req)
    try:
        if not (200 <= resp.status_code < 300):
            retry_after_box[0] = RetryPolicy.retry_after(resp.headers.get("retry-after"))
            body = (await _read_limited(resp, 64 * 1024)).decode("utf-8", "replace")
            raise failure_from_body(resp.status_code, body)
        is_json = "json" in resp.headers.get("content-type", "").lower()
        b = plan.config.backend
        if b == BACKEND_OLLAMA:
            await _read_ollama(resp, emit)
        elif b == BACKEND_OPENAI:
            if plan.config.use_responses:
                if is_json:
                    body = await _read_limited(resp, 64 * 1024)
                    raise failure_from_json(_json_obj(body.decode("utf-8", "replace")) or {}, None) or ModelFailure("truncated")
                await _read_openai_responses_sse(resp, emit)
            elif is_json:
                await _read_openai_json(resp, emit)
            else:
                await _read_openai_sse(resp, ThinkTagFilter(ThinkTagFilter.may_open_untagged(plan.config.model)), emit)
        elif is_json:
            await _read_anthropic_json(resp, emit)
        else:
            await _read_anthropic_sse(resp, emit)
    finally:
        await resp.aclose()


async def _read_anthropic_sse(resp, emit) -> None:
    parser = SSEParser()
    finished = False
    stray = ""
    async for line in _lines(resp):
        m = parser.feed(line)
        if m is not None:
            for e in decode_anthropic(m):
                if e.kind == "finished":
                    finished = True
                emit(e)
        elif line.startswith("{") and len(stray) < 64 * 1024:
            stray += line
    m = parser.finish()
    if m is not None:
        for e in decode_anthropic(m):
            if e.kind == "finished":
                finished = True
            emit(e)
    if not finished:
        obj = _json_obj(stray)
        if obj is not None:
            f = failure_from_json(obj, None)
            if f is not None:
                raise f
        raise ModelFailure("truncated")


async def _read_anthropic_json(resp, emit) -> None:
    body = (await _read_limited(resp, 8 * 1024 * 1024)).decode("utf-8", "replace")
    obj = _json_obj(body)
    if obj is None:
        raise ModelFailure("invalid_response")
    f = failure_from_json(obj, None)
    if f is not None:
        raise f
    content = obj.get("content")
    if not isinstance(content, list):
        raise ModelFailure("invalid_response")
    emit(StreamEvent("started"))
    if isinstance(obj.get("usage"), dict):
        emit(StreamEvent("usage", Usage.anthropic(obj["usage"])))
    text = "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
                   and isinstance(b.get("text"), str))
    if text:
        emit(StreamEvent("text", text))
    if isinstance(obj.get("stop_reason"), str):
        emit(StreamEvent("stop", obj["stop_reason"]))
    emit(StreamEvent("finished"))


async def _sse_messages(resp):
    parser = SSEParser()
    async for line in _lines(resp):
        message = parser.feed(line)
        if message is not None:
            yield message
    message = parser.finish()
    if message is not None:
        yield message


async def _read_openai_responses_sse(resp, emit) -> None:
    async for _, data in _sse_messages(resp):
        obj = _json_obj(data)
        if obj is None:
            continue
        kind = obj.get("type")
        if kind == "response.created":
            emit(StreamEvent("started"))
        elif kind == "response.output_text.delta" and isinstance(obj.get("delta"), str):
            emit(StreamEvent("text", obj["delta"]))
        elif kind == "error":
            raise failure_from_json({"error": obj}, None) or ModelFailure("api")
        elif kind in ("response.completed", "response.incomplete", "response.failed"):
            response = obj.get("response")
            if not isinstance(response, dict):
                raise ModelFailure("truncated")
            usage = response.get("usage")
            if isinstance(usage, dict):
                details = usage.get("input_tokens_details")
                cached = _jint(details.get("cached_tokens")) if isinstance(details, dict) else None
                emit(StreamEvent("usage", Usage(_jint(usage.get("input_tokens")),
                                                _jint(usage.get("output_tokens")), cached)))
            if kind == "response.failed":
                raise failure_from_json(response, None) or ModelFailure("api")
            reason = "end_turn"
            if kind == "response.incomplete":
                details = response.get("incomplete_details") or {}
                reason = {"max_output_tokens": "max_tokens", "content_filter": "refusal"}.get(details.get("reason"))
                if reason != "max_tokens":
                    raise ModelFailure("empty" if reason == "refusal" else "truncated", stop_reason=reason)
            elif any(part.get("type") == "refusal" for item in response.get("output", [])
                     if item.get("type") == "message" for part in item.get("content", [])):
                raise ModelFailure("empty", stop_reason="refusal")
            emit(StreamEvent("stop", reason))
            emit(StreamEvent("finished"))
            return
    raise ModelFailure("truncated")


async def _read_openai_sse(resp, filt: ThinkTagFilter, emit) -> None:
    parser = SSEParser()
    state = {"finished": False, "stop": False}
    stray = ""

    def flush():
        rest = filt.finish()
        if rest:
            emit(StreamEvent("text", rest))

    def deliver(m):
        if state["finished"]:
            return
        for e in decode_openai(m):
            if e.kind == "text":
                v = filt.feed(e.value)
                if v:
                    emit(StreamEvent("text", v))
                continue
            if e.kind == "finished":
                state["finished"] = True
                flush()
            elif e.kind == "stop":
                state["stop"] = True
            emit(e)

    async for line in _lines(resp):
        m = parser.feed(line)
        if m is not None:
            deliver(m)
        elif (line.startswith("{") or line.startswith("[")) and len(stray) < 64 * 1024:
            stray += line
    m = parser.finish()
    if m is not None:
        deliver(m)
    if state["finished"]:
        return
    obj = _json_obj(stray) or _first_obj_in_array(stray)
    if obj is not None:
        f = failure_from_json(obj, None)
        if f is not None:
            raise f
    if not state["stop"]:
        raise ModelFailure("truncated")
    flush()
    emit(StreamEvent("finished"))


async def _read_openai_json(resp, emit) -> None:
    body = (await _read_limited(resp, 8 * 1024 * 1024)).decode("utf-8", "replace")
    obj = _json_obj(body) or _first_obj_in_array(body)
    if obj is None:
        raise ModelFailure("invalid_response")
    f = failure_from_json(obj, None)
    if f is not None:
        raise f
    if not isinstance(obj.get("choices"), list):
        raise ModelFailure("invalid_response")
    events = decode_openai_chunk(obj)
    if not any(e.kind == "started" for e in events):
        emit(StreamEvent("started"))
    filt = ThinkTagFilter(True)
    for e in events:
        if e.kind != "text":
            emit(e)
            continue
        v = filt.feed(e.value) + filt.finish()
        if v:
            emit(StreamEvent("text", v))
    emit(StreamEvent("finished"))


async def _read_ollama(resp, emit) -> None:
    started = finished = False
    async for line in _lines(resp):
        events = decode_ollama(line)
        if not events and '"message"' not in line:
            continue
        if not started:
            started = True
            emit(StreamEvent("started"))
        for e in events:
            if e.kind == "finished":
                finished = True
            emit(e)
    if not finished:
        raise ModelFailure("truncated")


async def run_transport(initial: RequestPlan, client: httpx.AsyncClient, emit: Callable[[StreamEvent], None],
                        retry: RetryPolicy = RetryPolicy(), sleep=asyncio.sleep) -> None:
    plan = RequestPlan(initial.config.copy(), list(initial.messages), set(initial.disabled))
    committed = [False]
    retries = 0
    started = time.monotonic()

    def forward(e: StreamEvent) -> None:
        if e.kind in ("text", "finished"):
            committed[0] = True
        emit(e)

    while True:
        try:
            req = chat_request(plan)
        except (ValueError, TypeError):
            raise ModelFailure("invalid_request")
        box = [None]
        try:
            try:
                await _send(client, req, plan, forward, box)
                return
            except httpx.HTTPError as e:
                raise ModelFailure("transport", transport=_transport_kind(e))
        except ModelFailure as f:
            if not committed[0]:
                feature = f.rejected_feature(plan)
                if feature is not None:
                    nxt = effort_next(plan.config.reasoning_effort) if feature == FEATURE_REASONING else None
                    if feature == FEATURE_REASONING and not f.rejects_parameter_itself and nxt is not None:
                        plan.config = plan.config.copy(reasoning_effort=nxt)
                        emit(StreamEvent("effort_lowered", nxt))
                    else:
                        plan.disabled.add(feature)
                        emit(StreamEvent("feature_rejected", feature))
                    continue
            if committed[0]:
                raise
            delay = retry.decision(f, box[0], retries, time.monotonic() - started, plan.config.is_loopback_host)
            if delay is None:
                raise
            retries += 1
            log.info("Retrying %s after a transient failure (attempt %d)", plan.config.provider_name, retries + 1)
            if delay > 0:
                await sleep(delay)


# MARK: Session

@dataclass
class _ActiveTurn:
    id: int
    config: HTTPModelConfig
    disabled: Set[str]
    started_at: float = field(default_factory=time.monotonic)
    task: Optional[asyncio.Task] = None
    message_started: bool = False
    finished: bool = False
    text: str = ""
    usage: Usage = field(default_factory=Usage)
    stop_reason: Optional[str] = None

    @property
    def duration_ms(self) -> int:
        return int((time.monotonic() - self.started_at) * 1000)

    @property
    def effective_config(self) -> HTTPModelConfig:
        return self.config.copy(max_tokens=RequestPlan(self.config, [], self.disabled).output_token_limit)


class HTTPModelSession(ModelSession):
    def __init__(self, config_provider: Callable[[], Optional[HTTPModelConfig]],
                 effort_store: Optional[Dict[str, str]] = None):
        self.config_provider = config_provider
        self.event_handler = None
        self.termination_handler = None
        self._running = False
        self._client: Optional[httpx.AsyncClient] = None
        self._history: List[ChatMessage] = []
        self._queue: List[Tuple[int, List[Block]]] = []
        self._active: Optional[_ActiveTurn] = None
        self._next_id = 0
        self._rejected: Dict[str, Set[str]] = {}
        self._lowered: Dict[str, str] = {}
        self._effort_store = effort_store if effort_store is not None else {}
        self._last_warm: Optional[Tuple[str, float]] = None
        self.warm_up_interval = 20.0
        self.history_turn_limit = 60
        self.history_trim_target = 50
        self.retry_policy = RetryPolicy()

    @property
    def is_running(self) -> bool:
        return self._running

    def _loop(self) -> asyncio.AbstractEventLoop:
        return asyncio.get_running_loop()

    def _client_(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = make_client()
        return self._client

    def _valid_config(self) -> HTTPModelConfig:
        c = self.config_provider()
        if c is None:
            raise err_not_configured()
        e = c.validation_error()
        if e is not None:
            raise e
        return c

    def start(self) -> None:
        if self._running:
            return
        c = self._valid_config()
        self._running = True
        self._deliver_later([Initialized(uuid.uuid4().hex, c.model)])
        self.warm_up()

    def send(self, text: str, image_jpeg: Optional[bytes] = None) -> None:
        self.start()
        self._next_id += 1
        blocks: List[Block] = []
        if image_jpeg:
            blocks.append(Jpeg(image_jpeg))
        blocks.append(text)
        self._queue.append((self._next_id, blocks))
        self._start_next()

    def _forget_image(self) -> None:
        # Only the latest user message can carry pixels. Drop them even if no next turn arrives.
        if self._history and self._history[-1].role == "user":
            blocks = self._history[-1].blocks
            self._history[-1] = ChatMessage("user", [OMITTED_SCREENSHOT if isinstance(b, Jpeg) else b
                                                     for b in blocks])

    def interrupt(self) -> None:
        turn = self._active
        if turn is None:
            return
        self._active = None
        turn.finished = True
        self._forget_image()
        if turn.task:
            turn.task.cancel()
        if turn.text:
            self._history.append(ChatMessage("assistant", [turn.text]))
        events: List[Any] = []
        if turn.message_started:
            events.append(MessageStop())
        events.append(Result(TurnResult(False, "interrupted", turn.text or None, turn.duration_ms,
                                        input_tokens=turn.usage.input, output_tokens=turn.usage.output,
                                        cache_read_tokens=turn.usage.cache_read, terminal_reason="interrupted")))
        self._deliver_later(events)
        self._start_next()

    def restart(self) -> None:
        self._drop_everything()
        try:
            c = self._valid_config()
        except ConfigError:
            self._running = False
            raise
        self._running = True
        self._deliver_later([Initialized(uuid.uuid4().hex, c.model)])
        self.warm_up()

    def shutdown(self) -> None:
        self._drop_everything()
        self._running = False
        client, self._client = self._client, None
        if client is not None:
            try:
                self._loop().create_task(client.aclose())
            except RuntimeError:
                pass

    def warm_up(self) -> None:
        c = self.config_provider()
        if c is None or c.validation_error() is not None:
            return
        req = warm_up_request(c)
        if req is None:
            return
        key = f"{c.backend}|{c.base_url}|{c.model}"
        now = time.monotonic()
        if self._last_warm and self._last_warm[0] == key and now - self._last_warm[1] < self.warm_up_interval:
            return
        self._last_warm = (key, now)
        client = self._client_()

        async def go():
            try:
                r = await _open(client, req)
                await r.aclose()
            except Exception:  # noqa: BLE001
                pass

        try:
            self._loop().create_task(go())
        except RuntimeError:
            pass

    # Turns

    def _model_key(self, c: HTTPModelConfig) -> str:
        return f"{c.backend}|{normalized_host(c.base_url)}|{c.model}"

    def _disabled_for(self, c: HTTPModelConfig) -> Set[str]:
        key = self._model_key(c)
        d = {f for f, keys in self._rejected.items() if key in keys}
        if not c.sends_images:
            d.add(FEATURE_IMAGES)
        return d

    def _start_next(self) -> None:
        while self._active is None and self._running and self._queue:
            tid, blocks = self._queue.pop(0)
            try:
                c = self._valid_config()
            except ConfigError as e:
                self._history = appending_user(blocks, self._history, False)
                self._forget_image()
                self._deliver_later(self._failure_events(str(e), 0, Usage()))
                continue
            self._begin(tid, blocks, c)

    def _begin(self, tid: int, blocks: List[Block], original: HTTPModelConfig) -> None:
        key = self._model_key(original)
        remembered = self._lowered.get(key) or self._effort_store.get(key)
        c = original.copy(reasoning_effort=effort_resolved(original.reasoning_effort, remembered))
        disabled = self._disabled_for(c)
        if FEATURE_IMAGES in disabled:
            blocks = without_images_blocks(blocks)
        h = appending_user(blocks, self._history, bool(c.compact_older_screens))
        h = trimmed(h, self.history_turn_limit, self.history_trim_target)
        h = budgeted(h, c.effective_history_token_budget)
        self._history = h
        turn = _ActiveTurn(tid, c, set(disabled))
        self._active = turn
        plan = RequestPlan(c, list(h), set(disabled))
        client = self._client_()

        async def run():
            try:
                await run_transport(plan, client, lambda e: self._receive(e, turn), self.retry_policy)
                self._stream_ended(turn, None)
            except asyncio.CancelledError:
                raise
            except BaseException as e:  # noqa: BLE001
                self._stream_ended(turn, e)

        turn.task = self._loop().create_task(run())

    def _live(self, turn: _ActiveTurn) -> bool:
        return self._active is turn and not turn.finished

    def _receive(self, e: StreamEvent, turn: _ActiveTurn) -> None:
        if not self._live(turn):
            return
        if e.kind == "started":
            if not turn.message_started:
                turn.message_started = True
                self._emit(MessageStart())
        elif e.kind == "text":
            if not turn.message_started:
                turn.message_started = True
                self._emit(MessageStart())
            turn.text += e.value
            self._emit(TextDelta(e.value))
        elif e.kind == "usage":
            turn.usage.merge(e.value)
        elif e.kind == "stop":
            turn.stop_reason = e.value
        elif e.kind == "feature_rejected":
            key = self._model_key(turn.config)
            self._rejected.setdefault(e.value, set()).add(key)
            turn.disabled.add(e.value)
            if e.value == FEATURE_IMAGES:
                self._history = without_images(self._history)
            if e.value == FEATURE_REASONING:
                self._lowered.pop(key, None)
                self._effort_store.pop(key, None)
            log.info("%s rejected %s for %s; sending without it", turn.config.provider_name, e.value, turn.config.model)
        elif e.kind == "effort_lowered":
            key = self._model_key(turn.config)
            self._lowered[key] = e.value
            self._effort_store[key] = e.value
            turn.config = turn.config.copy(reasoning_effort=e.value)
        elif e.kind == "finished":
            self._complete(turn)

    def _stream_ended(self, turn: _ActiveTurn, error: Optional[BaseException]) -> None:
        if not self._live(turn):
            return
        self._fail(turn, error or ModelFailure("truncated"))

    def _complete(self, turn: _ActiveTurn) -> None:
        if not turn.text:
            self._fail(turn, ModelFailure("empty", stop_reason=turn.stop_reason))
            return
        turn.finished = True
        self._forget_image()
        self._active = None
        self._history.append(ChatMessage("assistant", [turn.text]))
        hit_limit = turn.stop_reason in ("max_tokens", "length")
        cut = hit_limit and not turn.text.endswith("\n")
        if turn.message_started and not cut:
            self._emit(MessageStop())
        self._emit(Assistant(turn.text, False))
        self._emit(Result(TurnResult(False, "success", turn.text, turn.duration_ms,
                                     input_tokens=turn.usage.input, output_tokens=turn.usage.output,
                                     cache_read_tokens=turn.usage.cache_read,
                                     terminal_reason=TurnResult.OUTPUT_LIMIT_REASON if cut else "completed")))
        self._start_next()

    def _fail(self, turn: _ActiveTurn, error: BaseException) -> None:
        turn.finished = True
        self._forget_image()
        self._active = None
        msg = failure_message(error, turn.effective_config)
        if isinstance(error, ModelFailure):
            log.error("Turn failed (%s, %s): %s status=%s type=%s", turn.config.provider_name, turn.config.model,
                      error.kind, error.status, error.type)
        else:
            log.error("Turn failed (%s): %s", turn.config.provider_name, type(error).__name__)
        if turn.text:
            self._history.append(ChatMessage("assistant", [turn.text]))
        for ev in self._failure_events(msg, turn.duration_ms, turn.usage):
            self._emit(ev)
        self._start_next()

    def _failure_events(self, message: str, duration_ms: int, usage: Usage) -> List[Any]:
        return [Assistant(message, True),
                Result(TurnResult(True, "error", message, duration_ms, input_tokens=usage.input,
                                  output_tokens=usage.output, cache_read_tokens=usage.cache_read,
                                  terminal_reason=TurnResult.MODEL_API_ERROR_REASON))]

    def _drop_everything(self) -> None:
        if self._active is not None:
            self._active.finished = True
            if self._active.task:
                self._active.task.cancel()
        self._active = None
        self._queue.clear()
        self._history.clear()

    def _deliver_later(self, events: List[Any]) -> None:
        def flush():
            for e in events:
                self._emit(e)
        try:
            self._loop().call_soon(flush)
        except RuntimeError:
            flush()


# MARK: Settings helpers

@dataclass
class ConnectionTest:
    ok: bool
    first_token_ms: Optional[int]
    total_ms: Optional[int]
    message: str


async def test_connection(c: HTTPModelConfig) -> ConnectionTest:
    problem = c.validation_error()
    if problem is not None:
        return ConnectionTest(False, None, None, str(problem))
    probe = c.copy(system_prompt="You are a connection test. Reply with exactly one word.",
                   max_tokens=512 if c.backend == BACKEND_OPENAI else 64, disable_thinking=True,
                   prompt_caching=False, compact_older_screens=False, example_user="", example_reply="")
    plan = RequestPlan(probe, [ChatMessage("user", ["Reply with the word: ready"])])
    started = time.monotonic()
    first = [None]
    reply = []

    def on(e: StreamEvent):
        if e.kind == "text":
            if first[0] is None:
                first[0] = int((time.monotonic() - started) * 1000)
            reply.append(e.value)

    async with make_client() as client:
        try:
            await run_transport(plan, client, on, NO_RETRY)
        except Exception as e:  # noqa: BLE001
            return ConnectionTest(False, first[0], int((time.monotonic() - started) * 1000), failure_message(e, c))
    total = int((time.monotonic() - started) * 1000)
    msg = f"Connected to {c.provider_name} ({c.model})"
    msg += f". First token in {first[0]} ms." if first[0] is not None else ", but the reply was empty."
    return ConnectionTest(True, first[0], total, msg)


class ModelListingError(Exception):
    pass


async def list_models(c: HTTPModelConfig, models_url: Optional[str] = None) -> List[str]:
    problem = c.endpoint_validation_error()
    if problem is not None and (models_url is None or str(problem) != str(err_missing_key(c.provider_name))):
        raise ModelListingError(str(problem))
    req = models_request(c, models_url)
    async with make_client() as client:
        try:
            resp = await _open(client, req)
        except ModelFailure as f:
            raise ModelListingError(failure_message(f, c))
        except httpx.HTTPError as e:
            raise ModelListingError(transport_message(_transport_kind(e), c))
        try:
            data = await _read_limited(resp, 16 * 1024 * 1024)
        finally:
            await resp.aclose()
    body = data.decode("utf-8", "replace")
    if not (200 <= resp.status_code < 300):
        raise ModelListingError(listing_message(resp.status_code, body, req.url, c))
    names = model_names(data)
    if names is None:
        raise ModelListingError(f"{c.provider_name} sent a model list Waterfall couldn't read. Type the model name instead.")
    return sorted(set(names), key=lambda s: s.lower())


async def ollama_models(base_url: str) -> List[str]:
    async with make_client() as client:
        try:
            r = await client.get(ollama_url(base_url, "/api/tags"), timeout=5)
        except httpx.HTTPError:
            return []
    if r.status_code != 200:
        return []
    try:
        obj = r.json()
    except Exception:
        return []
    models = obj.get("models") if isinstance(obj, dict) else None
    if not isinstance(models, list):
        return []
    return [m.get("name") or m.get("model") for m in models if isinstance(m, dict) and (m.get("name") or m.get("model"))]
