"""HTTP model configuration, provider presets and the reasoning-effort ladder."""
from __future__ import annotations

import ipaddress
from dataclasses import dataclass, field, replace
from typing import Dict, FrozenSet, List, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit

from .. import APP_NAME

BACKEND_CLAUDE_CODE = "claude_code"
BACKEND_ANTHROPIC = "anthropic"
BACKEND_OLLAMA = "ollama"
BACKEND_OPENAI = "openai"
BACKEND_OPENCODE = "opencode"

KEY_X_API_KEY = "x-api-key"
KEY_BEARER = "bearer"
KEY_BOTH = "both"

SETTINGS_NAME = f"{APP_NAME} Settings"


def normalized_host(url: str) -> str:
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""
    return host.rstrip(".")


def url_port(url: str) -> Optional[int]:
    try:
        return urlsplit(url).port
    except ValueError:
        return None


def is_anthropic_host(url: str) -> bool:
    h = normalized_host(url)
    return h == "anthropic.com" or h.endswith(".anthropic.com")


def default_key_header(base_url: str) -> str:
    return KEY_X_API_KEY if is_anthropic_host(base_url) else KEY_BOTH


def _ipv4(host: str) -> Optional[ipaddress.IPv4Address]:
    try:
        a = ipaddress.ip_address(host)
    except ValueError:
        return None
    return a if isinstance(a, ipaddress.IPv4Address) else None


def is_loopback(url: str) -> bool:
    h = normalized_host(url)
    if h in ("localhost", "::1", "[::1]") or h.endswith(".localhost"):
        return True
    a = _ipv4(h)
    return a is not None and a.packed[0] == 127


def is_local_network(url: str) -> bool:
    if is_loopback(url):
        return True
    h = normalized_host(url)
    if h.endswith(".local") or h.endswith(".lan") or h.endswith(".home.arpa"):
        return True
    if ":" in h:
        addr = h.strip("[]")
        return addr.startswith(("fc", "fd", "fe8", "fe9", "fea", "feb"))
    a = _ipv4(h)
    if a is None:
        return False
    o = a.packed
    return o[0] == 10 or (o[0] == 192 and o[1] == 168) or (o[0] == 169 and o[1] == 254) or (o[0] == 172 and 16 <= o[1] <= 31)


def redacted_url(url: str) -> str:
    try:
        p = urlsplit(url)
    except ValueError:
        return "<invalid URL>"
    had = bool(p.username or p.password or p.query or p.fragment)
    host = p.hostname or ""
    if p.port:
        host += f":{p.port}"
    s = urlunsplit((p.scheme, host, p.path, "", ""))
    return s + " (credentials removed)" if had else s


class ConfigError(Exception):
    pass


def err_not_configured() -> ConfigError:
    return ConfigError(f"Choose a model provider and add its API key in {SETTINGS_NAME}.")


def err_missing_key(provider: str) -> ConfigError:
    return ConfigError(f"Add your {provider} API key in {SETTINGS_NAME}.")


def err_missing_model(provider: str) -> ConfigError:
    return ConfigError(f"Choose a {provider} model in {SETTINGS_NAME}.")


def err_invalid_url(provider: str) -> ConfigError:
    return ConfigError(f"The {provider} base URL isn't valid. Check it in {SETTINGS_NAME}.")


def err_insecure_url(provider: str) -> ConfigError:
    return ConfigError(f"The {provider} base URL uses http://, which would send your API key unencrypted. Use https:// "
                       f"(or remove the key for a server that doesn't need one) in {SETTINGS_NAME}.")


def estimated_tokens(text: str) -> int:
    return len(text.encode("utf-8")) // 3 + 1


@dataclass
class HTTPModelConfig:
    backend: str
    base_url: str
    model: str
    system_prompt: str
    api_key: str = ""
    api_key_header: Optional[str] = None
    disable_thinking: bool = True
    reasoning_effort: Optional[str] = None
    sends_images: bool = True
    extra_headers: Dict[str, str] = field(default_factory=dict)
    max_tokens: int = 1024
    temperature: Optional[float] = None
    prompt_caching: Optional[bool] = None
    ollama_keep_alive: str = "30m"
    ollama_context_length: int = 16384
    request_timeout: float = 60.0
    compact_older_screens: Optional[bool] = None
    history_token_budget: Optional[int] = None
    example_user: str = ""
    example_reply: str = ""
    use_responses: bool = False

    def __post_init__(self) -> None:
        if self.api_key_header is None:
            self.api_key_header = default_key_header(self.base_url)
        if self.prompt_caching is None:
            self.prompt_caching = self.backend == BACKEND_ANTHROPIC and is_anthropic_host(self.base_url)
        if self.compact_older_screens is None:
            self.compact_older_screens = self.use_responses or self.backend == BACKEND_OLLAMA or (
                self.backend == BACKEND_OPENAI and is_local_network(self.base_url))

    def __repr__(self) -> str:  # never print the key
        return (f"HTTPModelConfig({self.backend}, {redacted_url(self.base_url)}, model: {self.model}, "
                f"apiKey: {'none' if not self.api_key else '<redacted>'})")

    __str__ = __repr__

    def copy(self, **changes) -> "HTTPModelConfig":
        return replace(self, **changes)

    @property
    def has_small_context_window(self) -> bool:
        return self.backend == BACKEND_OLLAMA or (self.backend == BACKEND_OPENAI and is_local_network(self.base_url))

    @property
    def effective_history_token_budget(self) -> int:
        if self.history_token_budget is not None:
            return max(1, self.history_token_budget)
        if not self.has_small_context_window:
            return 120_000
        return max(1, self.ollama_context_length - max(1, self.max_tokens) - estimated_tokens(self.system_prompt) - 256)

    @property
    def provider_name(self) -> str:
        if self.backend == BACKEND_OLLAMA:
            return "Ollama"
        if self.backend == BACKEND_OPENCODE:
            return "OpenCode"
        host = normalized_host(self.base_url)

        def matches(*domains: str) -> bool:
            return any(host == d or host.endswith("." + d) for d in domains)

        if matches("minimax.io", "minimaxi.com", "minimax.chat"):
            return "MiniMax"
        if matches("anthropic.com"):
            return "Anthropic"
        if matches("deepseek.com"):
            return "DeepSeek"
        if matches("moonshot.ai", "moonshot.cn"):
            return "Kimi"
        if matches("openrouter.ai"):
            return "OpenRouter"
        if matches("openai.com"):
            return "OpenAI"
        if host == "generativelanguage.googleapis.com":
            return "Google Gemini"
        if matches("groq.com"):
            return "Groq"
        if is_loopback(self.base_url):
            port = url_port(self.base_url)
            if port == 1234:
                return "LM Studio"
            if port == 11434:
                return "Ollama"
        return host or "The model server"

    @property
    def host_description(self) -> str:
        host = normalized_host(self.base_url) or self.base_url
        port = url_port(self.base_url)
        return f"{host}:{port}" if port else host

    @property
    def is_loopback_host(self) -> bool:
        return is_loopback(self.base_url)

    @property
    def trimmed_api_key(self) -> str:
        return self.api_key.strip()

    @property
    def requires_api_key(self) -> bool:
        if self.backend == BACKEND_ANTHROPIC:
            return True
        if self.backend == BACKEND_OPENAI:
            return not is_local_network(self.base_url)
        return False

    def endpoint_validation_error(self) -> Optional[ConfigError]:
        if self.backend == BACKEND_CLAUDE_CODE:
            return ConfigError("This provider can't be used over HTTP.")
        try:
            p = urlsplit(self.base_url)
            scheme = (p.scheme or "").lower()
            host = p.hostname
        except ValueError:
            return err_invalid_url(self.provider_name)
        if scheme not in ("http", "https") or not host:
            return err_invalid_url(self.provider_name)
        if self.requires_api_key and not self.trimmed_api_key:
            return err_missing_key(self.provider_name)
        if scheme == "http" and self.trimmed_api_key and not is_local_network(self.base_url):
            return err_insecure_url(self.provider_name)
        return None

    def validation_error(self) -> Optional[ConfigError]:
        e = self.endpoint_validation_error()
        if e is not None:
            return e
        if not self.model.strip():
            return err_missing_model(self.provider_name)
        return None


# MARK: Reasoning effort ladder

EFFORT_STEPS = ["none", "minimal", "low"]


def _effort_pos(e: Optional[str]) -> Optional[int]:
    if e is None:
        return None
    e = e.lower()
    return EFFORT_STEPS.index(e) if e in EFFORT_STEPS else None


def effort_next(after: Optional[str]) -> Optional[str]:
    i = _effort_pos(after)
    if i is None or i + 1 >= len(EFFORT_STEPS):
        return None
    return EFFORT_STEPS[i + 1]


def _gemini_version(model: str) -> Optional[Tuple[int, int]]:
    mid = model.lower()
    i = mid.find("gemini-")
    if i < 0:
        return None
    rest = mid[i + len("gemini-"):]
    num = ""
    for ch in rest:
        if ch.isdigit() or ch == ".":
            num += ch
        else:
            break
    parts = num.split(".")
    try:
        major = int(parts[0])
    except (ValueError, IndexError):
        return None
    try:
        minor = int(parts[1]) if len(parts) > 1 else 0
    except ValueError:
        minor = 0
    return major, minor


def effort_start(model: str, configured: Optional[str], base_url: str) -> Optional[str]:
    if (configured or "").lower() != "none" or normalized_host(base_url) != "generativelanguage.googleapis.com":
        return configured
    v = _gemini_version(model)
    if v is None:
        return configured
    major, minor = v
    flash = "flash" in model.lower()
    if major >= 4:
        return "low"
    if major == 3 and flash:
        return "low" if minor >= 8 else "minimal"
    return configured


def effort_resolved(configured: Optional[str], remembered: Optional[str]) -> Optional[str]:
    a, b = _effort_pos(configured), _effort_pos(remembered)
    if a is None or b is None or b <= a:
        return configured
    return EFFORT_STEPS[b]


# MARK: Presets

@dataclass(frozen=True)
class ModelPreset:
    id: str
    title: str
    backend: str
    base_url: str
    default_model: str
    models: Tuple[str, ...]
    needs_api_key: bool
    key_help_url: Optional[str]
    api_key_header: Optional[str] = None
    reasoning_effort: Optional[str] = None
    text_only_models: FrozenSet[str] = frozenset()
    models_url: Optional[str] = None
    allows_custom_base_url: bool = False
    is_local: bool = False
    extra_headers: Tuple[Tuple[str, str], ...] = ()
    setup_note: str = ""
    use_responses: bool = False

    @property
    def key_header(self) -> str:
        return self.api_key_header or default_key_header(self.base_url)

    def is_text_only(self, model: str) -> bool:
        m = model.strip().lower()
        return any(t.lower() == m for t in self.text_only_models)

    def make_config(self, system_prompt: str, model: Optional[str] = None, api_key: str = "",
                    base_url: Optional[str] = None) -> HTTPModelConfig:
        model = model if model is not None else self.default_model
        base = base_url or self.base_url
        effort = effort_start(model, self.reasoning_effort, base)
        if self.id == "openai" and model == "gpt-6.1-terra":
            effort = "none"
        return HTTPModelConfig(
            backend=self.backend, base_url=base, model=model,
            api_key="" if self.backend == BACKEND_OLLAMA else api_key, system_prompt=system_prompt,
            api_key_header=self.key_header,
            reasoning_effort=effort,
            sends_images=not self.is_text_only(model), extra_headers=dict(self.extra_headers),
            use_responses=self.use_responses)


CLAUDE_CODE = ModelPreset(
    id="claude-code", title="Claude Code (your Claude subscription)", backend=BACKEND_CLAUDE_CODE,
    base_url="http://127.0.0.1", default_model="haiku", models=("haiku", "sonnet", "opus"),
    needs_api_key=False, key_help_url="https://claude.com/claude-code",
    setup_note="Install Claude Code and sign in once by running `claude` in a terminal; Waterfall runs it in the "
               "background with your subscription.")

OPENCODE = ModelPreset(
    id="opencode", title="OpenCode (free models)", backend=BACKEND_OPENCODE, base_url="http://127.0.0.1",
    default_model="deepseek-v4.1-flash-free",
    models=("deepseek-v4.1-flash-free", "mimo-v2.6-flash-free", "nemotron-3.5-super-vl-free", "hy4-flash-free"),
    needs_api_key=False, key_help_url="https://opencode.ai/download",
    text_only_models=frozenset({"deepseek-v4.1-flash-free", "hy4-flash-free"}),
    setup_note="Install OpenCode from opencode.ai; its free models need no account or key. Waterfall runs it in the "
               "background. Any model OpenCode can use works too, like github-copilot/<model>.")

MINIMAX = ModelPreset(
    id="minimax", title="MiniMax", backend=BACKEND_ANTHROPIC, base_url="https://api.minimax.io/anthropic",
    default_model="DeepSeek-Flash", models=("DeepSeek-Flash", "MiniMax-M3.1-Flash", "MiniMax-M3"),
    needs_api_key=True, key_help_url="https://platform.minimax.io", api_key_header=KEY_X_API_KEY,
    setup_note="Create an API key on the MiniMax platform and paste it here.")

DEEPSEEK = ModelPreset(
    id="deepseek", title="DeepSeek", backend=BACKEND_ANTHROPIC, base_url="https://api.deepseek.com/anthropic",
    default_model="deepseek-flash", models=("deepseek-flash", "deepseek-v4-pro"),
    needs_api_key=True, key_help_url="https://platform.deepseek.com/api_keys", api_key_header=KEY_X_API_KEY,
    text_only_models=frozenset({"deepseek-flash", "deepseek-v4-pro"}), models_url="https://api.deepseek.com/models",
    setup_note="Create an API key on the DeepSeek platform; DeepSeek models read the element list instead of screenshots.")

KIMI = ModelPreset(
    id="kimi", title="Kimi (Moonshot)", backend=BACKEND_ANTHROPIC, base_url="https://api.moonshot.ai/anthropic",
    default_model="kimi-k2.7-code-highspeed", models=("kimi-k2.7-code-highspeed", "kimi-k3", "kimi-k2.6"),
    needs_api_key=True, key_help_url="https://platform.moonshot.ai/console/api-keys", api_key_header=KEY_BEARER,
    models_url="https://api.moonshot.ai/v1/models",
    setup_note="Create a key at platform.moonshot.ai (for a platform.moonshot.cn key, use Other Anthropic-compatible "
               "API with https://api.moonshot.cn/anthropic).")

OPENROUTER = ModelPreset(
    id="openrouter", title="OpenRouter", backend=BACKEND_ANTHROPIC, base_url="https://openrouter.ai/api",
    default_model="deepseek/deepseek-v4.1-flash",
    models=("deepseek/deepseek-v4.1-flash", "moonshotai/kimi-k3", "openai/gpt-5.4-mini", "anthropic/claude-haiku-5.5"),
    needs_api_key=True, key_help_url="https://openrouter.ai/settings/keys", api_key_header=KEY_BEARER,
    text_only_models=frozenset({"deepseek/deepseek-v4.1-flash"}), models_url="https://openrouter.ai/api/v1/models",
    extra_headers=(("X-Title", APP_NAME),),
    setup_note="One OpenRouter key reaches hundreds of models; type any model id from openrouter.ai/models.")

OPENAI = ModelPreset(
    id="openai", title="OpenAI", backend=BACKEND_OPENAI, base_url="https://api.openai.com/v1",
    default_model="gpt-5.4-mini", models=("gpt-5.4-mini", "gpt-6.1-terra", "gpt-6.3-astra", "gpt-5.4-nano"),
    needs_api_key=True, key_help_url="https://platform.openai.com/api-keys", reasoning_effort="low",
    use_responses=True,
    setup_note="Create an API key on the OpenAI platform; your account needs billing set up.")

GEMINI = ModelPreset(
    id="gemini", title="Google Gemini", backend=BACKEND_OPENAI,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai",
    default_model="gemini-3.8-flash", models=("gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-4-hydrogen"),
    needs_api_key=True, key_help_url="https://aistudio.google.com/apikey", reasoning_effort="none",
    setup_note="Create a free API key in Google AI Studio and paste it here.")

GROQ = ModelPreset(
    id="groq", title="Groq", backend=BACKEND_OPENAI, base_url="https://api.groq.com/openai/v1",
    default_model="openai/gpt-oss-120b", models=("openai/gpt-oss-120b", "openai/gpt-oss-20b", "meta-models/muse-spark-open"),
    needs_api_key=True, key_help_url="https://console.groq.com/keys", reasoning_effort="low",
    text_only_models=frozenset({"openai/gpt-oss-120b", "openai/gpt-oss-20b"}),
    setup_note="Create a free API key in the Groq console; gpt-oss models read the element list instead of screenshots.")

ANTHROPIC = ModelPreset(
    id="anthropic", title="Anthropic API", backend=BACKEND_ANTHROPIC, base_url="https://api.anthropic.com",
    default_model="claude-haiku-5-5", models=("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"),
    needs_api_key=True, key_help_url="https://platform.claude.com/settings/keys", api_key_header=KEY_X_API_KEY,
    setup_note="Create an API key in the Claude Console (billed per token, separate from a Claude subscription).")

OLLAMA = ModelPreset(
    id="ollama", title="Ollama (local)", backend=BACKEND_OLLAMA, base_url="http://localhost:11434",
    default_model="qwen3.6:27b-q4_K_M", models=(), needs_api_key=False, key_help_url=None,
    allows_custom_base_url=True, is_local=True,
    setup_note="Install Ollama from ollama.com, then pull a model, e.g. ollama pull qwen3.6:27b-q4_K_M.")

LMSTUDIO = ModelPreset(
    id="lmstudio", title="LM Studio (local)", backend=BACKEND_OPENAI, base_url="http://localhost:1234/v1",
    default_model="", models=(), needs_api_key=False, key_help_url=None, allows_custom_base_url=True, is_local=True,
    setup_note="In LM Studio, load a model and start the local server (Developer tab); no key needed.")

CUSTOM = ModelPreset(
    id="custom", title="Other Anthropic-compatible API", backend=BACKEND_ANTHROPIC,
    base_url="https://api.example.com/anthropic", default_model="", models=(), needs_api_key=True, key_help_url=None,
    api_key_header=KEY_BOTH, allows_custom_base_url=True,
    setup_note="Enter the base URL (Waterfall adds /v1/messages), the model name and the key.")

CUSTOM_OPENAI = ModelPreset(
    id="custom-openai", title="Other OpenAI-compatible API", backend=BACKEND_OPENAI,
    base_url="https://api.example.com/v1", default_model="", models=(), needs_api_key=False, key_help_url=None,
    allows_custom_base_url=True,
    setup_note="Enter the base URL (Waterfall adds /chat/completions), the model name and, if the server needs one, the key.")

ALL_PRESETS: List[ModelPreset] = [CLAUDE_CODE, OPENCODE, MINIMAX, DEEPSEEK, KIMI, OPENROUTER, OPENAI, GEMINI, GROQ,
                                  ANTHROPIC, OLLAMA, LMSTUDIO, CUSTOM, CUSTOM_OPENAI]


def preset_by_id(pid: str) -> Optional[ModelPreset]:
    for p in ALL_PRESETS:
        if p.id == pid:
            return p
    return None
