"""User settings (a JSON file in the platform's config folder) and API keys (the system keyring, never
the settings file)."""
from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import asdict, dataclass, field, fields
from typing import Callable, Dict, List, Optional

import platformdirs

from . import APP_ID, APP_NAME
from .core.agent import AgentSettings
from .models.config import (ALL_PRESETS, BACKEND_CLAUDE_CODE, BACKEND_OPENCODE, CLAUDE_CODE, HTTPModelConfig,
                            ModelPreset, is_local_network, preset_by_id)

log = logging.getLogger("waterfall.settings")

CLAUDE_PROVIDER_ID = "claude"
MOUSE_SPEEDS = ["instant", "fast", "balanced", "deliberate"]
SCREENSHOT_POLICIES = {"auto": "Automatic", "always": "On", "never": "Off"}
SCREENSHOT_WIDTHS = [1024, 1280, 1568]
QUIET_INSTRUCTIONS = (
    "Work silently. Reply with action commands only, one per line, then `done`: no `say`, no explanations, no "
    "narration of what you're doing, no confirmation that you did it. Use `say` only when you are blocked and "
    "need something from the user (one short sentence), or when the user explicitly asked a question that needs "
    "a spoken answer.")
VOICE_ENGINES = {"auto": "Automatic (local shortcuts with Vosk, OpenAI for other speech when available)", "openai": "OpenAI realtime",
                 "vosk": "Offline (Vosk)"}
IMAGE_MODES = {"automatic": "Automatic (if the model reads images)", "always": "Always send", "never": "Never (text only)"}
CLAUDE_MODELS = [("haiku", "Fastest", "Claude Haiku 5.5 — lowest latency"),
                 ("sonnet", "Balanced", "Claude Sonnet 5.5 — smarter, still quick"),
                 ("opus", "Smartest", "Claude Opus 5.5 — best for hard tasks")]


def config_dir() -> str:
    d = platformdirs.user_config_dir(APP_ID, appauthor=False)
    os.makedirs(d, exist_ok=True)
    return d


def data_dir() -> str:
    d = platformdirs.user_data_dir(APP_ID, appauthor=False)
    os.makedirs(d, exist_ok=True)
    return d


def runtime_dir() -> str:
    try:
        d = platformdirs.user_runtime_dir(APP_ID, appauthor=False)
    except Exception:  # noqa: BLE001
        d = os.path.join(data_dir(), "run")
    os.makedirs(d, mode=0o700, exist_ok=True)
    return d


# MARK: Model ids

def api_preset(model_id: str) -> Optional[ModelPreset]:
    """The API provider of a model id "<preset>/<model>"; None for Claude Code models."""
    if "/" not in model_id:
        return None
    p = preset_by_id(model_id.split("/", 1)[0])
    if p is None or p.backend == BACKEND_CLAUDE_CODE:
        return None
    return p


def api_model(model_id: str) -> str:
    return model_id.split("/", 1)[1] if "/" in model_id else model_id


def short_name(model_id: str) -> str:
    p = api_preset(model_id)
    if p is None:
        for mid, name, _ in CLAUDE_MODELS:
            if mid == model_id:
                return name
        return model_id
    m = api_model(model_id).strip()
    if not m:
        return p.title
    last = m.split("/")[-1]
    return last if len(last) <= 24 else last[:23] + "…"


def parse_base_url(text: str) -> Optional[str]:
    t = text.strip()
    if not t:
        return None
    if "://" not in t:
        host = t.split("/", 1)[0].split(":", 1)[0]
        plain = is_local_network("http://" + t) or (host and "." not in host)
        t = ("http://" if plain else "https://") + t
    scheme, _, rest = t.partition("://")
    if scheme.lower() not in ("http", "https") or not rest.split("/", 1)[0]:
        return None
    return t


# MARK: Settings

@dataclass
class AppSettings:
    model: str = "haiku"
    effort: str = "low"
    provider_base_urls: Dict[str, str] = field(default_factory=dict)
    provider_image_modes: Dict[str, str] = field(default_factory=dict)
    provider_models: Dict[str, str] = field(default_factory=dict)
    mouse_speed: str = "fast"
    screenshot_policy: str = "auto"
    screenshot_width: int = 1280
    max_steps_per_task: int = 40
    custom_instructions: str = ""
    claude_path: str = ""
    voice_model_path: str = ""
    quiet: bool = False  # just act: no spoken or written replies (errors and safety questions still show)
    voice_handsfree: bool = False  # the mic stays on; every sentence is an instruction
    voice_wake_word: str = ""  # when set, only sentences starting with it are acted on
    voice_engine: str = "auto"  # auto (OpenAI when its key is set, else offline Vosk) | openai | vosk
    voice_commit_pause: float = 0.7
    speak_replies: bool = False
    hotkey: str = "<Control><Alt>space"
    keep_annotations: bool = True
    pause_on_user_input: bool = True
    restrict_window: bool = False
    instant_commands: bool = True
    has_completed_onboarding: bool = False
    bar_anchor: str = "center"

    def __post_init__(self):
        self._lock = threading.RLock()
        self._listeners: List[Callable[[], None]] = []

    # Persistence

    @staticmethod
    def path() -> str:
        return os.path.join(config_dir(), "settings.json")

    @classmethod
    def load(cls) -> "AppSettings":
        s = cls()
        try:
            with open(cls.path(), encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            return s
        except Exception as e:  # noqa: BLE001
            log.warning("settings unreadable, using defaults: %s", e)
            return s
        names = {f.name for f in fields(cls)}
        for k, v in data.items():
            if k in names:
                setattr(s, k, v)
        s._sanitize()
        return s

    def _sanitize(self) -> None:
        if self.mouse_speed not in MOUSE_SPEEDS:
            self.mouse_speed = "fast"
        if self.screenshot_policy not in SCREENSHOT_POLICIES:
            self.screenshot_policy = "auto"
        if self.screenshot_width not in SCREENSHOT_WIDTHS:
            self.screenshot_width = 1280
        if not isinstance(self.max_steps_per_task, int) or self.max_steps_per_task <= 0:
            self.max_steps_per_task = 40
        if self.voice_engine not in VOICE_ENGINES:
            self.voice_engine = "auto"
        if not isinstance(self.voice_commit_pause, (int, float)) or self.voice_commit_pause <= 0:
            self.voice_commit_pause = 0.7
        if not self.model:
            self.model = "haiku"

    def save(self) -> None:
        with self._lock:
            data = {f.name: getattr(self, f.name) for f in fields(self)}
            tmp = self.path() + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(tmp, self.path())
        for cb in list(self._listeners):
            try:
                cb()
            except Exception:  # noqa: BLE001
                log.exception("settings listener failed")

    def update(self, **changes) -> None:
        with self._lock:
            for k, v in changes.items():
                setattr(self, k, v)
            if "model" in changes:
                self._remember_model(changes["model"])
            self._sanitize()
        self.save()

    def on_change(self, cb: Callable[[], None]) -> None:
        self._listeners.append(cb)

    def as_dict(self) -> dict:
        return asdict(self)

    # Providers

    @property
    def preset(self) -> Optional[ModelPreset]:
        return api_preset(self.model)

    @property
    def provider_id(self) -> str:
        p = self.preset
        return p.id if p else CLAUDE_PROVIDER_ID

    def _remember_model(self, model_id: str) -> None:
        p = api_preset(model_id)
        key = p.id if p else CLAUDE_PROVIDER_ID
        self.provider_models[key] = model_id if p is None else api_model(model_id)

    def select_provider(self, pid: str) -> None:
        if pid == self.provider_id:
            return
        if pid == CLAUDE_PROVIDER_ID:
            last = self.provider_models.get(CLAUDE_PROVIDER_ID, "")
            self.update(model=last if last in [m for m, _, _ in CLAUDE_MODELS] else "haiku")
            return
        p = preset_by_id(pid)
        if p is None or p.backend == BACKEND_CLAUDE_CODE:
            return
        self.update(model=f"{p.id}/{self.provider_models.get(pid, p.default_model)}")

    def custom_base_url(self, p: ModelPreset) -> Optional[str]:
        if not p.allows_custom_base_url:
            return None
        return parse_base_url(self.provider_base_urls.get(p.id, ""))

    def base_url(self, p: ModelPreset) -> str:
        return self.custom_base_url(p) or p.base_url

    def needs_base_url(self, p: ModelPreset) -> bool:
        return p.id in ("custom", "custom-openai") and self.custom_base_url(p) is None

    def image_mode(self, p: ModelPreset) -> str:
        m = self.provider_image_modes.get(p.id, "automatic")
        return m if m in IMAGE_MODES else "automatic"

    def requires_api_key(self, p: ModelPreset) -> bool:
        return p.make_config("", "m", base_url=self.base_url(p)).requires_api_key

    def api_config(self, model_id: str, api_key: str, system_prompt: str) -> Optional[HTTPModelConfig]:
        p = api_preset(model_id)
        if p is None:
            return None
        c = p.make_config(system_prompt, api_model(model_id), api_key, self.custom_base_url(p))
        mode = self.image_mode(p)
        if mode == "always":
            c.sends_images = True
        elif mode == "never":
            c.sends_images = False
        return c

    def provider_setup_problem(self, p: ModelPreset, model: str, has_key: bool) -> Optional[str]:
        if self.needs_base_url(p):
            return f"Enter the base URL for {p.title} in {APP_NAME} Settings."
        name = p.make_config("", model, base_url=self.base_url(p)).provider_name
        if p.backend != BACKEND_OPENCODE and self.requires_api_key(p) and not has_key:
            return f"Add your {name} API key in {APP_NAME} Settings."
        if not model.strip():
            return f"Choose a model for {name} in {APP_NAME} Settings."
        return None

    def backend_key(self) -> str:
        p = self.preset
        base = self.base_url(p) if p else ""
        img = self.image_mode(p) if p else ""
        return "|".join([self.model, self.effort, base, img, self.custom_instructions, self.claude_path])

    def agent_settings(self) -> AgentSettings:
        custom = self.custom_instructions
        if self.quiet:
            custom = (custom + "\n\n" if custom.strip() else "") + QUIET_INSTRUCTIONS
        return AgentSettings(model=self.model, effort=self.effort, max_steps_per_task=self.max_steps_per_task,
                             screenshot_policy=self.screenshot_policy, custom_instructions=custom,
                             backend_key=self.backend_key(), instant_commands=self.instant_commands,
                             restrict_window=self.restrict_window)


def provider_choices() -> List[ModelPreset]:
    return [p for p in ALL_PRESETS if p.backend != BACKEND_CLAUDE_CODE]


def model_menu(settings: AppSettings, has_key: Callable[[ModelPreset], bool]) -> List[tuple]:
    """Sections for the command bar's model menu: (title, [(model id, title)])."""
    sections = [(CLAUDE_CODE.title, [(m, f"{name} — {detail.split(' — ')[0]}") for m, name, detail in CLAUDE_MODELS])]
    for p in provider_choices():
        usable = settings.provider_setup_problem(p, settings.provider_models.get(p.id, p.default_model), has_key(p)) is None
        if not usable and settings.provider_id != p.id:
            continue
        ids = [f"{p.id}/{m}" for m in p.models[:5]]
        last = settings.provider_models.get(p.id)
        if last and f"{p.id}/{last}" not in ids:
            ids.append(f"{p.id}/{last}")
        if settings.model.startswith(p.id + "/") and settings.model not in ids:
            ids.append(settings.model)
        sections.append((p.title, [(i, api_model(i)) for i in ids if api_model(i)]))
    return sections


# MARK: Keys

class KeyStore:
    """API keys in the system keyring (Secret Service / Windows Credential Manager). Falls back to a
    user-only file when no keyring is available. Keys are never logged."""

    SERVICE = f"{APP_ID}-api-keys"

    def __init__(self):
        self._cache: Dict[str, str] = {}
        self._keyring = None
        try:
            import keyring
            from keyring.backends import fail
            kr = keyring.get_keyring()
            if not isinstance(kr, fail.Keyring):
                self._keyring = keyring
        except Exception as e:  # noqa: BLE001
            log.info("no keyring: %s", e)

    def _file(self) -> str:
        return os.path.join(config_dir(), "keys.json")

    def _read_file(self) -> Dict[str, str]:
        try:
            with open(self._file(), encoding="utf-8") as f:
                return json.load(f)
        except Exception:  # noqa: BLE001
            return {}

    def get(self, provider: str) -> str:
        env = os.environ.get(f"WATERFALL_{provider.upper().replace('-', '_')}_API_KEY")
        if provider == "openai" and env and env.strip():
            return env.strip()
        if provider in self._cache:
            return self._cache[provider]
        if not env and provider == "openai":
            env = os.environ.get("OPENAI_API_KEY")
        value = ""
        if self._keyring is not None:
            try:
                value = self._keyring.get_password(self.SERVICE, provider) or ""
            except Exception as e:  # noqa: BLE001
                log.info("keyring read failed: %s", type(e).__name__)
        if not value:
            value = self._read_file().get(provider, "")
        if not value and env:
            value = env
        self._cache[provider] = value.strip()
        return self._cache[provider]

    def set(self, provider: str, key: str) -> None:
        key = key.strip()
        self._cache[provider] = key
        if self._keyring is not None:
            try:
                if key:
                    self._keyring.set_password(self.SERVICE, provider, key)
                else:
                    try:
                        self._keyring.delete_password(self.SERVICE, provider)
                    except Exception:  # noqa: BLE001
                        pass
                return
            except Exception as e:  # noqa: BLE001
                log.info("keyring write failed, using the key file: %s", type(e).__name__)
        data = self._read_file()
        if key:
            data[provider] = key
        else:
            data.pop(provider, None)
        path = self._file()
        fd = os.open(path + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(path + ".tmp", path)

    def has(self, provider: str) -> bool:
        return bool(self.get(provider))
