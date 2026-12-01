"""Model capability presets and inference, independent of configuration storage."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ReasoningCapability:
    key: str
    label: str
    levels: tuple[str, ...]
    profile: str = "openai"
    default: str = "auto"


@dataclass(frozen=True)
class TokenCapability:
    """Fallback capabilities; a provider's declared limits take precedence."""

    context_window: int = 0
    max_output_tokens: int = 0
    default_output_tokens: int = 0


# Verified 2026-10-22 (additions: 2026-11-11) against the vendor references in agent-output-budget.md.
# Keep model versions explicit: a new family must not inherit a guessed limit.
_TOKEN_CAPABILITY_GROUPS: tuple[tuple[tuple[str, ...], TokenCapability], ...] = (
    (("gpt-6-astra", "gpt-6.1-sol", "gpt-6.1-terra", "gpt-6-sol", "gpt-6-luna",
      "gpt-5.6", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-5.5", "gpt-5.4"),
     TokenCapability(1_050_000, 128_000)),
    (("claude-fable-5", "claude-fable-5-1", "claude-fable-5-2", "claude-opus-5", "claude-opus-5-5",
      "claude-sonnet-5", "claude-sonnet-5-5", "claude-haiku-5-5",
      "claude-opus-4-8", "claude-opus-4-7", "claude-opus-4-6", "claude-sonnet-4-6"),
     TokenCapability(1_000_000, 128_000)),
    (("claude-haiku-4-5",), TokenCapability(200_000, 64_000)),
    (("gemini-4-argon", "gemini-4-carbon"), TokenCapability(1_048_576, 65_536)),
    # These Gemini models publish separate input/output budgets, not a shared window.
    (("gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite",
      "gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.5-flash-lite"),
     TokenCapability(max_output_tokens=65_536)),
    (("deepseek-flash", "deepseek-v4-flash", "deepseek-v4.1-flash", "deepseek-v4-pro",
      "deepseek-v4.1-flash-1017", "deepseek-v4-pro-0813"),
     TokenCapability(1_000_000, 393_216, 256_000)),
    (("qwen3.8-max", "qwen3.8-max-0902", "qwen3.8-flash", "qwen3.7-plus", "qwen3.7-flash"),
     TokenCapability(1_000_000, 131_072)),
    (("glm-5.2", "glm-5.3"), TokenCapability(1_000_000, 131_072)),
    (("kimi-k3",), TokenCapability(1_000_000, 1_048_576, 131_072)),
    (("minimax-m3", "minimax-m3.1-flash"), TokenCapability(1_000_000, 524_288, 131_072)),
    # The official Grok page declares context, but no numeric output ceiling.
    (("grok-4.7",), TokenCapability(context_window=500_000)),
)
_TOKEN_CAPABILITIES = {
    model_id: capability
    for model_ids, capability in _TOKEN_CAPABILITY_GROUPS
    for model_id in model_ids
}


def infer_token_capability(model_id: str) -> TokenCapability:
    """Use verified model limits when a compatible catalog only supplies IDs.

    Namespaces, route suffixes and dated snapshots retain the base capability.
    Unknown versions and specialized variants stay unknown.
    """
    slug = _reasoning_model_slug(model_id)
    slug = re.sub(r"-(?:\d{4}-\d{2}-\d{2}|\d{8})$", "", slug)
    slug = re.sub(r"^(claude-(?:fable|opus|sonnet|haiku)-\d+)\.(\d+)", r"\1-\2", slug)
    return _TOKEN_CAPABILITIES.get(slug, TokenCapability())


# Recovery multiples of a service's own default (×4, then ×8): 8192 becomes 32768 and
# 65536, limits current reasoning models accept. See agent-output-budget.md.
_SERVICE_DEFAULT_GROWTH = (4, 8)


def resolve_output_token_limit(
    model_id: str, *, max_output_tokens: int, configured_tokens: int,
    context_window: int, input_tokens: int = 0,
    recovery_attempt: int = 0, service_default_tokens: int = 0,
) -> int | None:
    """Bound one generation by model capability and remaining context space.

    An explicit request limit is a user ceiling, including during recovery.
    Reserving context space does not enlarge the model's context window.
    ``service_default_tokens`` is where the service stopped an earlier attempt of
    the round that was sent without a limit; with no known capability, recovery
    asks for a multiple of that default instead of resending the same request.
    """
    capability = infer_token_capability(model_id)
    ceiling = max_output_tokens or capability.max_output_tokens
    target = configured_tokens or capability.default_output_tokens or ceiling
    if target <= 0:
        if recovery_attempt <= 0 or service_default_tokens <= 0:
            return None  # Let the provider choose; context estimates are not output capabilities.
        growth = _SERVICE_DEFAULT_GROWTH[min(recovery_attempt, len(_SERVICE_DEFAULT_GROWTH)) - 1]
        target = service_default_tokens * growth
    elif not configured_tokens and ceiling > target and recovery_attempt > 0:
        target = min(ceiling, target * (2 ** min(recovery_attempt, 2)))
    if ceiling > 0:
        target = min(target, ceiling)
    if context_window > 0:
        headroom = min(4_096, max(1, context_window // 16))
        target = min(target, max(1, context_window - input_tokens - headroom))
    return max(1, target)


_REASONING_CAPABILITIES = {
    "none": ReasoningCapability("none", "Disabled", ()),
    # GPT-6 (Astra) 不接受 "none"(官方文档: 返回 HTTP 400), 档位从 low 起。
    "openai_gpt_6": ReasoningCapability(
        "openai_gpt_6",
        "OpenAI GPT-6",
        ("low", "medium", "high", "xhigh", "max"),
    ),
    # 未收录的后续主线模型沿用最新旗舰(GPT-6)的通用档位, 避免新模型
    # 发布后思考控制直接不可用; 也可在模型编辑器中手动选择此预设。
    "openai_default": ReasoningCapability(
        "openai_default",
        "OpenAI Default",
        ("low", "medium", "high", "xhigh", "max"),
    ),
    "openai_gpt_5_6": ReasoningCapability(
        "openai_gpt_5_6",
        "OpenAI GPT-5.6",
        ("none", "low", "medium", "high", "xhigh", "max"),
    ),
    "openai_standard": ReasoningCapability(
        "openai_standard",
        "OpenAI Standard",
        ("none", "low", "medium", "high", "xhigh"),
    ),
    "openai_pro": ReasoningCapability(
        "openai_pro",
        "OpenAI Pro",
        ("medium", "high", "xhigh"),
    ),
    "openai_codex": ReasoningCapability(
        "openai_codex",
        "OpenAI Codex",
        ("low", "medium", "high", "xhigh"),
    ),
    "openai_gpt_5_1": ReasoningCapability(
        "openai_gpt_5_1",
        "OpenAI GPT-5.1",
        ("none", "low", "medium", "high"),
    ),
    "openai_gpt_5": ReasoningCapability(
        "openai_gpt_5",
        "OpenAI GPT-5",
        ("minimal", "low", "medium", "high"),
    ),
    "openai_high_only": ReasoningCapability(
        "openai_high_only",
        "OpenAI High Only",
        ("high",),
    ),
    "deepseek_v4": ReasoningCapability(
        "deepseek_v4",
        "DeepSeek V4",
        ("none", "low", "high", "max"),
        profile="deepseek",
    ),
    "openai_o": ReasoningCapability("openai_o", "OpenAI o-series", ("low", "medium", "high")),
    "gemini": ReasoningCapability("gemini", "Gemini Thinking", ("minimal", "low", "medium", "high")),
    "gemini_flash": ReasoningCapability(
        "gemini_flash", "Gemini 2.5 Flash", ("none", "minimal", "low", "medium", "high"),
    ),
    # Gemini 4 rejects "minimal" and cannot disable thinking; only Hydrogen accepts "xhigh".
    "gemini_4": ReasoningCapability("gemini_4", "Gemini 4", ("low", "medium", "high")),
    "gemini_4_hydrogen": ReasoningCapability(
        "gemini_4_hydrogen", "Gemini 4 Hydrogen", ("low", "medium", "high", "xhigh"),
    ),
    "qwen": ReasoningCapability("qwen", "Qwen Thinking Toggle", ("none", "enabled"), profile="qwen"),
    "thinking_toggle": ReasoningCapability(
        "thinking_toggle", "Thinking Toggle", ("none", "enabled"), profile="thinking_toggle",
    ),
    "deepseek_toggle": ReasoningCapability(
        "deepseek_toggle", "DeepSeek V3 Thinking Toggle", ("none", "enabled"), profile="deepseek_toggle",
    ),
    "kimi": ReasoningCapability("kimi", "Kimi Thinking Toggle", ("none", "enabled"), profile="kimi"),
    "kimi_effort": ReasoningCapability(
        "kimi_effort", "Kimi K3", ("low", "high", "max"), profile="kimi_effort",
    ),
    "kimi_fixed": ReasoningCapability("kimi_fixed", "Kimi Always On", (), profile="kimi_fixed"),
    "always_on": ReasoningCapability("always_on", "Always On (No Effort Control)", (), profile="fixed"),
    "glm_5_2": ReasoningCapability(
        "glm_5_2", "GLM-5.2", ("none", "high", "max"), profile="thinking_effort",
    ),
    "glm_5_3": ReasoningCapability(
        "glm_5_3", "GLM-5.3", ("low", "high", "max"), profile="thinking_effort",
    ),
    "grok_mini": ReasoningCapability("grok_mini", "Grok 3 Mini", ("low", "high")),
    "grok": ReasoningCapability("grok", "Grok 4.5", ("low", "medium", "high")),
    "grok_extended": ReasoningCapability(
        "grok_extended", "Grok 4.6 / 4.7", ("low", "medium", "high", "xhigh"),
    ),
    "claude_legacy": ReasoningCapability(
        "claude_legacy", "Claude Extended Thinking", ("none", "enabled"), profile="claude_legacy",
    ),
    "claude_adaptive": ReasoningCapability(
        "claude_adaptive", "Claude Adaptive Thinking", ("none", "low", "medium", "high"),
        profile="claude_adaptive",
    ),
    "claude_opus": ReasoningCapability(
        "claude_opus", "Claude Opus Adaptive Thinking", ("none", "low", "medium", "high", "max"),
        profile="claude_adaptive",
    ),
    "claude_extended": ReasoningCapability(
        "claude_extended", "Claude Extended Effort", ("none", "low", "medium", "high", "xhigh", "max"),
        profile="claude_adaptive",
    ),
}
_NO_REASONING = _REASONING_CAPABILITIES["none"]
_MODEL_DATE_SUFFIX = r"(?:-\d{4}-\d{2}-\d{2})?"


def _reasoning_model_slug(model_id: str) -> str:
    value = str(model_id or "").strip().lower()
    # Namespace and route/quantization suffixes are not part of the model family.
    value = value.rsplit("/", 1)[-1]
    return re.split(r"[@:]", value, maxsplit=1)[0]


def _gpt_version(slug: str) -> tuple[int, int] | None:
    """解析 GPT 主线版本号, 如 gpt-6-astra -> (6, 0), gpt-5.6-sol -> (5, 6)。"""

    match = re.match(r"gpt-(\d+)(?:\.(\d+))?(?:-|$)", slug)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2) or 0)


def _fallback_reasoning_capability(slug: str) -> ReasoningCapability:
    """比已收录家族更新的模型沿用通用档位, 而不是禁用思考控制。"""

    if "-chat" in slug:
        return _NO_REASONING
    version = _gpt_version(slug)
    if version is not None and version > (5, 6):
        return _REASONING_CAPABILITIES["openai_default"]
    match = re.match(r"deepseek-v(\d+)(?:\.(\d+))?(?:-|$)", slug)
    if match is not None:
        version = (int(match.group(1)), int(match.group(2) or 0))
        if version > (4, 0):
            return _REASONING_CAPABILITIES["deepseek_v4"]
    return _NO_REASONING


def infer_reasoning_capability(model_id: str) -> ReasoningCapability:
    """Return the built-in capability for one known provider model ID."""

    slug = _reasoning_model_slug(model_id)
    capability = _common_reasoning_capability(slug)
    if capability is not None:
        return capability
    if re.fullmatch(rf"gpt-6(?:-astra)?{_MODEL_DATE_SUFFIX}", slug):
        return _REASONING_CAPABILITIES["openai_gpt_6"]
    if re.fullmatch(
        rf"gpt-5\.6(?:-(?:sol|terra|luna))?{_MODEL_DATE_SUFFIX}",
        slug,
    ):
        return _REASONING_CAPABILITIES["openai_gpt_5_6"]
    if re.fullmatch(rf"gpt-5\.[245]-pro{_MODEL_DATE_SUFFIX}", slug):
        return _REASONING_CAPABILITIES["openai_pro"]
    if re.fullmatch(
        rf"gpt-5\.[45](?:-(?:mini|nano))?{_MODEL_DATE_SUFFIX}",
        slug,
    ) or re.fullmatch(rf"gpt-5\.2{_MODEL_DATE_SUFFIX}", slug):
        return _REASONING_CAPABILITIES["openai_standard"]
    if re.fullmatch(rf"gpt-5\.[23]-codex{_MODEL_DATE_SUFFIX}", slug):
        return _REASONING_CAPABILITIES["openai_codex"]
    if re.fullmatch(rf"gpt-5\.1{_MODEL_DATE_SUFFIX}", slug):
        return _REASONING_CAPABILITIES["openai_gpt_5_1"]
    if re.fullmatch(rf"gpt-5-pro{_MODEL_DATE_SUFFIX}", slug):
        return _REASONING_CAPABILITIES["openai_high_only"]
    if re.fullmatch(
        rf"gpt-5(?:-(?:mini|nano))?{_MODEL_DATE_SUFFIX}",
        slug,
    ):
        return _REASONING_CAPABILITIES["openai_gpt_5"]
    # deepseek-flash 是 DeepSeek 官方 V4.1-Flash 的正式 id, 沿用 V4 思考档位。
    if re.fullmatch(r"deepseek-(?:v4(?:\.1)?-)?(?:flash|pro)(?:-\d{4}-\d{2}-\d{2}|-\d{4})?", slug):
        return _REASONING_CAPABILITIES["deepseek_v4"]
    return _fallback_reasoning_capability(slug)


def _common_reasoning_capability(slug: str) -> ReasoningCapability | None:
    """Known compatible API controls; fixed-thinking models expose no fake levels."""

    rules = (
        (rf"(?:o1|o3(?:-mini)?|o4-mini){_MODEL_DATE_SUFFIX}", "openai_o"),
        (rf"o1-mini{_MODEL_DATE_SUFFIX}", "always_on"),
        (rf"(?:o1-pro|o3-pro){_MODEL_DATE_SUFFIX}", "always_on"),
        (rf"gpt-5\.1-codex(?:-(?:mini|max))?{_MODEL_DATE_SUFFIX}", "openai_codex"),
        (rf"gpt-5\.3-codex-spark{_MODEL_DATE_SUFFIX}", "openai_codex"),
        (r"gemini-2\.5-flash(?:-lite)?(?:-.*)?", "gemini_flash"),
        (r"gemini-(?:2\.5-pro|3(?:\.[0-9]+)?-(?:pro|flash)(?:-lite)?)(?:-.*)?", "gemini"),
        (r"gemini-4(?:\.\d+)?-hydrogen(?:-.*)?", "gemini_4_hydrogen"),
        (r"gemini-4(?:\.\d+)?-[a-z]+(?:-.*)?", "gemini_4"),
        (r"deepseek-(?:r1|reasoner)(?:-.*)?", "always_on"),
        (r"deepseek-v3\.[12](?:-.*)?", "deepseek_toggle"),
        (r"kimi-k3(?:-.*)?", "kimi_effort"),
        (r"kimi-k2\.[56](?:-.*)?", "kimi"),
        (r"kimi-k2(?:\.7-code|-thinking)(?:-.*)?", "kimi_fixed"),
        (r"glm-5\.3(?:-.*)?", "glm_5_3"),
        (r"glm-5\.2(?:-.*)?", "glm_5_2"),
        (r"glm-(?:4\.[567](?:v)?|5(?:\.1|v)?)(?:-.*)?", "thinking_toggle"),
        (r"grok-3-mini(?:-.*)?", "grok_mini"),
        (r"grok-4\.5(?:-.*)?", "grok"),
        (r"grok-4\.[67](?:-.*)?", "grok_extended"),
        (r"grok-4(?:-.*)?", "always_on"),
        (r"claude-(?:(?:opus|sonnet|fable|mythos)-5(?:[.-]\d+)?|opus-4[.-][78])(?:-.*)?", "claude_extended"),
        (r"claude-(?:(?:opus|sonnet)-4[.-]6|mythos-preview)(?:-.*)?", "claude_opus"),
        (r"claude-(?:3[.-]7-sonnet|(?:opus|sonnet|haiku)-4(?:[.-][15])?)(?:-.*)?", "claude_legacy"),
        (r"(?:qwq|qvq)(?:-.*)?|minimax-m[12](?:\.\d+)?(?:-.*)?|magistral-(?:small|medium)(?:-.*)?", "always_on"),
    )
    for pattern, key in rules:
        if re.fullmatch(pattern, slug):
            return _REASONING_CAPABILITIES[key]
    if re.match(r"qwen3(?:[.-]|$)", slug):
        if re.search(r"(?:^|-)(?:thinking|instruct|coder|embedding|reranker)(?:-|$)", slug):
            return _REASONING_CAPABILITIES["always_on"] if "-thinking" in slug else _NO_REASONING
        return _REASONING_CAPABILITIES["qwen"]
    if slug in {"qwen-plus", "qwen-plus-latest", "qwen-turbo", "qwen-turbo-latest"}:
        return _REASONING_CAPABILITIES["qwen"]
    return None


def resolve_reasoning_capability(
    model_id: str,
    preset: str = "auto",
    *,
    strict: bool = False,
) -> ReasoningCapability:
    """Resolve an automatic model-ID match or one controlled override preset."""

    key = str(preset or "auto").strip().lower()
    if key in {"", "auto"}:
        return infer_reasoning_capability(model_id)
    capability = _REASONING_CAPABILITIES.get(key)
    if capability is not None:
        return capability
    if strict:
        raise ValueError(f"Unsupported reasoning preset: {preset}")
    return infer_reasoning_capability(model_id)


def list_reasoning_presets() -> tuple[ReasoningCapability, ...]:
    """Controlled override choices exposed by the model editor."""

    return tuple(_REASONING_CAPABILITIES.values())


def infer_supports_vision(model_id: str) -> bool:
    """Infer image input only for known multimodal families, never all vendor models."""

    slug = _reasoning_model_slug(model_id)
    if re.search(r"(?:^|-)(?:embedding|reranker|tts|transcribe|audio|realtime)(?:-|$)", slug):
        return False
    # DeepSeek 只有 Flash 线支持图像输入; 发布快照既有 -YYYY-MM-DD 也有 -MMDD 后缀。
    if re.fullmatch(rf"deepseek-(?:v4(?:\.1)?-)?flash(?:{_MODEL_DATE_SUFFIX}|-\d{{4}})", slug):
        return True
    version = _gpt_version(slug)
    if version is not None and version >= (5, 0) and not slug.startswith("gpt-5.3-codex-spark"):
        return True
    patterns = (
        r"(?:chatgpt-4o|gpt-4o|gpt-4\.1|gpt-4-turbo)(?:-.*)?",
        r"gpt-4-(?:vision-preview|1106-vision-preview)",
        rf"(?:o1|o1-pro|o3|o3-pro|o4-mini){_MODEL_DATE_SUFFIX}",
        r"claude-(?:3(?:[.-][57])?-(?:opus|sonnet|haiku)|(?:opus|sonnet|haiku|fable|mythos)-[345](?:[.-]\d+)?|mythos-preview)(?:-.*)?",
        r"gemini-(?:1\.5|2(?:\.\d+)?|3(?:\.\d+)?)-(?:pro|flash)(?:-.*)?",
        r"gemini-4(?:\.\d+)?-[a-z]+(?:-.*)?",
        r"qwen(?:2(?:\.5)?|3)?-vl(?:-.*)?|qwen-vl(?:-.*)?",
        r"qwen3\.[5678](?:-.*)?|qvq(?:-.*)?",
        r"glm-(?:4(?:\.[156])?v|5v)(?:-.*)?",
        r"kimi-k2\.[567](?:-.*)?|kimi-k3(?:-.*)?|kimi-latest|moonshot-v1-\d+k-vision-preview",
        r"grok-(?:2-vision|4(?:\.\d+)?)(?:-.*)?",
        r"pixtral-(?:12b|large)(?:-.*)?|mistral-(?:small-3(?:\.[12])?(?:-.*)?|small-250[36]|medium-3(?:\.[15])?(?:-.*)?|medium-250[58])",
        r"llama-3[.-]2-(?:11b|90b)-vision(?:-.*)?|llama-4-(?:scout|maverick)(?:-.*)?",
        r"gemma-3-(?:4b|12b|27b)(?:-.*)?|paligemma(?:2)?(?:-.*)?",
        r"internvl\d*(?:[.-].*)?|internlm-xcomposer(?:\d+(?:\.\d+)?)?(?:-.*)?",
        r"step-(?:1v|3|3\.5)(?:-.*)?|step-1o(?:-.*)?",
        r"doubao-(?:1[.-]5-vision|seed-1[.-][68])(?:-.*)?",
        r"hunyuan-vision(?:-.*)?|yi-vl(?:-.*)?",
    )
    return any(re.fullmatch(pattern, slug) for pattern in patterns)


def infer_supports_verbosity(model_id: str) -> bool:
    """OpenAI GPT-5 and later accept a native ``verbosity``; chat and codex variants are left out."""

    slug = _reasoning_model_slug(model_id)
    version = _gpt_version(slug)
    return version is not None and version >= (5, 0) and "codex" not in slug and "-chat" not in slug


def normalize_api_mode(value: str, model_id: str) -> str:
    """规范化模型 API 模式；未配置的 GPT-5.6 及更新主线默认走官方推荐的 Responses。"""
    mode = str(value or "").strip().lower().replace("-", "_")
    if mode in {"responses", "response"}:
        return "responses"
    if mode in {"chat", "chat_completion", "chat_completions"}:
        return "chat_completions"
    version = _gpt_version(_reasoning_model_slug(model_id))
    if version is not None and version >= (5, 6):
        return "responses"
    return "chat_completions"
