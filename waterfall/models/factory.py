"""Builds the model session for the selected model: the Claude Code CLI, OpenCode, or an HTTP API."""
from __future__ import annotations

import os
from typing import Optional

from ..core import prompt
from ..settings import AppSettings, KeyStore, api_model, api_preset, runtime_dir
from .claude_cli import ClaudeSession, LaunchConfig, locate
from .config import BACKEND_OPENCODE, HTTPModelConfig
from .events import ModelSession
from .http import HTTPModelSession
from .opencode import OpenCodeSession


def backend_kind(model_id: str) -> str:
    p = api_preset(model_id)
    if p is None:
        return "claude"
    return "opencode" if p.backend == BACKEND_OPENCODE else "http"


def system_prompt_file(custom: str) -> str:
    path = os.path.join(runtime_dir(), "system-prompt.md")
    text = prompt.build(custom)
    try:
        with open(path, encoding="utf-8") as f:
            if f.read() == text:
                return path
    except OSError:
        pass
    fd = os.open(path + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(path + ".tmp", path)
    return path


def claude_launch_config(settings: AppSettings) -> Optional[LaunchConfig]:
    exe = locate(settings.claude_path)
    if exe is None:
        return None
    model = settings.model if api_preset(settings.model) is None else "haiku"
    work = os.path.join(runtime_dir(), "claude")
    os.makedirs(work, exist_ok=True)
    return LaunchConfig(executable=exe, model=model, effort=settings.effort or "low",
                        system_prompt_file=system_prompt_file(settings.custom_instructions), working_directory=work)


def http_config(settings: AppSettings, keys: KeyStore) -> Optional[HTTPModelConfig]:
    p = api_preset(settings.model)
    if p is None:
        return None
    return settings.api_config(settings.model, keys.get(p.id), prompt.build(settings.custom_instructions))


def make_session(settings: AppSettings, keys: KeyStore) -> ModelSession:
    kind = backend_kind(settings.model)
    if kind == "claude":
        return ClaudeSession(lambda: claude_launch_config(settings))
    if kind == "opencode":
        return OpenCodeSession(lambda: http_config(settings, keys))
    return HTTPModelSession(lambda: http_config(settings, keys))


def setup_problem(settings: AppSettings, keys: KeyStore) -> Optional[str]:
    """What keeps the selected model from working, or None."""
    p = api_preset(settings.model)
    if p is None:
        if locate(settings.claude_path) is None:
            return ("Claude Code isn't installed. Install it (npm install -g @anthropic-ai/claude-code), run `claude` "
                    "once to sign in, or pick another provider in Settings.")
        return None
    if p.backend == BACKEND_OPENCODE:
        from .opencode import locate as oc_locate
        if oc_locate() is None:
            return "OpenCode isn't installed. Install it from opencode.ai, or pick another provider in Settings."
        return None
    return settings.provider_setup_problem(p, api_model(settings.model), keys.has(p.id))
