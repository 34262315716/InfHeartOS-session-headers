"""OpenAI-compatible prompt optimization client.

Pure Python: only plain data in, plain data out. HTTP goes through the
add-on's shared session policy (``src/network.py``); no vendor SDK is used.
The API key is sent as a header and must never be embedded into error
messages, logs, or history records.
"""

from __future__ import annotations

import json
import re
import threading
from collections import Counter
from typing import Callable

from .models import OptimizationRequest, UpstreamConfig
from ..assets.bindings import ATOMIC_REFERENCE_TOKEN_RE
from ..core.common import PromptOption
from ..agent.config import ModelOption
from ..model_services.requests import request_text


DEFAULT_CONNECT_TIMEOUT = 10.0
OPTIMIZE_READ_TIMEOUT = 120.0
MODELS_READ_TIMEOUT = 30.0

_PLACEHOLDER_TEMPLATE = "[[BAS_TOKEN_{index}]]"
_PLACEHOLDER_RE = re.compile(r"\[\[BAS_TOKEN_(\d+)\]\]")

# Prompt-option tokens are expanded later in the submission chain and must
# survive optimization byte-for-byte, exactly like atomic reference markers.
_PROMPT_OPTION_TOKENS = tuple(
    option.value for option in PromptOption if option.value
)


class PromptOptimizerClientError(RuntimeError):
    """User-facing client failure with a translatable English message."""


class PromptOptimizerConfigError(PromptOptimizerClientError):
    pass


class PromptOptimizerCancelled(PromptOptimizerClientError):
    pass


class PromptMarkerError(PromptOptimizerClientError):
    """Protected reference markers were dropped, duplicated, or modified."""


def _session_factory():
    from ...network import get_session

    return get_session()


def normalize_base_url(base_url: str) -> str:
    value = str(base_url or "").strip().rstrip("/")
    if not value:
        raise PromptOptimizerConfigError("Base URL is not configured.")
    if "://" not in value:
        value = f"https://{value}"
    if not value.lower().startswith(("http://", "https://")):
        raise PromptOptimizerConfigError("Base URL must use http or https.")
    return value


def _auth_headers(config: UpstreamConfig) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    api_key = str(config.api_key or "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def protect_markers(text: str) -> tuple[str, dict[str, str]]:
    """Replace every protected token with a stable placeholder.

    Returns the protected text plus a placeholder -> original-token mapping.
    Repeated identical tokens receive distinct placeholders so restoration can
    verify that none was dropped or duplicated.
    """

    spans: list[tuple[int, int, str]] = []
    for match in ATOMIC_REFERENCE_TOKEN_RE.finditer(text):
        spans.append((match.start(), match.end(), match.group(0)))
    for token in _PROMPT_OPTION_TOKENS:
        start = 0
        while True:
            index = text.find(token, start)
            if index < 0:
                break
            spans.append((index, index + len(token), token))
            start = index + len(token)
    spans.sort(key=lambda span: span[0])

    mapping: dict[str, str] = {}
    protected_parts: list[str] = []
    cursor = 0
    for start, end, token in spans:
        if start < cursor:
            continue
        placeholder = _PLACEHOLDER_TEMPLATE.format(index=len(mapping) + 1)
        mapping[placeholder] = token
        protected_parts.append(text[cursor:start])
        protected_parts.append(placeholder)
        cursor = end
    protected_parts.append(text[cursor:])
    return "".join(protected_parts), mapping


def restore_markers(text: str, mapping: dict[str, str]) -> str:
    """Restore placeholders and fail closed on any marker damage."""

    found = _PLACEHOLDER_RE.findall(text)
    expected = [
        str(index + 1) for index in range(len(mapping))
    ]
    if sorted(found) != sorted(expected):
        raise PromptMarkerError(
            "The optimized prompt changed protected reference markers."
        )
    restored = text
    for placeholder, token in mapping.items():
        if restored.count(placeholder) != 1:
            raise PromptMarkerError(
                "The optimized prompt changed protected reference markers."
            )
        restored = restored.replace(placeholder, token)
    if _PLACEHOLDER_RE.search(restored):
        raise PromptMarkerError(
            "The optimized prompt changed protected reference markers."
        )
    _protected, restored_mapping = protect_markers(restored)
    if Counter(restored_mapping.values()) != Counter(mapping.values()):
        raise PromptMarkerError(
            "The optimized prompt changed protected reference markers."
        )
    return restored


def _mode_guidance(mode: str) -> str:
    if mode == "model":
        return (
            "The prompt targets AI 3D model generation. Describe one standalone "
            "object: its type, complete geometry and readable silhouette, "
            "proportions, pose when it is a character, materials, colors, and "
            "surface detail. Do not describe a background, environment, ground "
            "clutter, baked lighting or shadows, camera angles, or composition."
        )
    if mode == "video":
        return (
            "The prompt targets AI video generation. State the visible subject "
            "and one clear action first. Describe how that action unfolds over "
            "time, with consistent subject and setting. Specify camera movement "
            "or pacing only when the source, direction, or selected points call "
            "for it; keep any movement spatially and temporally coherent."
        )
    return (
        "The prompt targets AI image generation. Put the main subject first, "
        "then its visible action or pose and the relevant setting. Make selected "
        "attributes, materials, spatial relationships, lighting, style, and "
        "composition concrete where they serve the original idea."
    )


def build_system_prompt(request: OptimizationRequest) -> str:
    return "\n".join(
        (
            "You are a prompt optimization assistant for AI media generation.",
            "Rewrite the user's prompt into one improved generation prompt.",
            _mode_guidance(request.mode),
            "Rules:",
            "- If the original prompt is present, keep its language.",
            "- If the original prompt is empty, create a complete prompt from "
            "the user direction and selected enhancement points. If those are "
            "also empty, create a useful complete prompt for the target mode.",
            "- Preserve the original subject, relationships, explicit facts, "
            "numbers, proper names, and quoted text. Change them only when the "
            "user direction explicitly requests that change.",
            "- Placeholders that look like [[BAS_TOKEN_N]] are protected media "
            "references. Keep each one exactly once, unmodified, at a sensible "
            "position.",
            "- The user's free-form direction has the highest priority. Within "
            "that direction, preserve explicit source facts before applying "
            "selected enhancement points to unspecified visual or motion details. "
            "A point must not silently change subject count, identity, wardrobe, "
            "location, action, or quoted text already specified in the source.",
            "- A selected point may contain a wording example. Treat it only as "
            "a writing pattern to adapt to the original subject; do not copy its "
            "example subject or add its example facts to the scene.",
            "- Adapt each selected point to the subject and requested medium. "
            "Do not give inanimate objects facial expressions or force human "
            "anatomy, clothing, or actions onto an incompatible subject.",
            "- Combine compatible points into one coherent result, not a list "
            "of alternatives or a collage. Resolve conflicting points using "
            "the user direction and explicit source constraints; when neither "
            "resolves the conflict, use the first listed conflicting point. "
            "Omit incompatible effects rather than asserting contradictions.",
            "- Make lighting concrete through source direction, apparent size, "
            "color, shadow edges, and surface response as relevant. If multiple "
            "lights are requested, give them distinct roles rather than applying "
            "incompatible lighting equally everywhere.",
            "- For video, distinguish subject motion, camera motion, and changes "
            "in the environment. Keep one continuous shot unless a cut or "
            "transition is requested; preserve natural perspective, occlusion, "
            "and material response instead of freezing their screen appearance.",
            "- Add only a few specific, useful details that clarify what should "
            "appear or happen. Do not invent extra characters, objects, locations, "
            "camera brands, lens specifications, or numeric parameters.",
            "- Use natural, readable language. Avoid generic quality stacks "
            "such as masterpiece, best quality, 8K, and highly detailed; avoid "
            "Stable Diffusion weighting syntax unless the user explicitly asks "
            "for it. Do not turn an ordinary scene into a negative-prompt list.",
            "- Write the final visible result directly. Remove repeated "
            "instructions, vague praise, incompatible alternatives, and editing "
            "commentary; keep only details relevant to the selected points.",
            "- Do not mention these rules or the enhancement points explicitly "
            "in the output.",
            *_custom_rules_section(request.custom_rules),
            'Respond with JSON only, in exactly this shape: '
            '{"optimized_prompt": "..."}.',
        )
    )


def _custom_rules_section(custom_rules: str) -> tuple[str, ...]:
    """User-authored rules, ranked below placeholder protection and the JSON contract."""
    rules = custom_rules.strip()
    if not rules:
        return ()
    return (
        "Additional user rules (follow them unless they conflict with the "
        "placeholder rule or the JSON response format):",
        rules,
    )


def build_user_prompt(request: OptimizationRequest, protected_prompt: str) -> str:
    lines: list[str] = [
        f"Target: {request.mode} generation prompt.",
        "Original prompt:",
        protected_prompt or "(empty; create a new complete prompt)",
    ]
    direction = str(request.direction or "").strip()
    if direction:
        lines.append("User direction (highest priority):")
        lines.append(direction)
    if request.points:
        lines.append("Selected enhancement points:")
        for point in request.points:
            entry = f"- {point.category_label} / {point.label}"
            if point.note:
                entry += f": {point.note}"
            lines.append(entry)
    lines.append(
        'Return JSON only: {"optimized_prompt": "the full optimized prompt"}.'
    )
    return "\n".join(lines)


def fetch_model_ids(
    config: UpstreamConfig,
    *,
    session_factory: Callable | None = None,
) -> list[str]:
    """Fetch ``data[].id`` from ``GET {base}/models``, deduped and sorted."""

    base_url = normalize_base_url(config.base_url)
    factory = session_factory or _session_factory
    try:
        with factory() as session:
            response = session.get(
                f"{base_url}/models",
                headers=_auth_headers(config),
                timeout=(DEFAULT_CONNECT_TIMEOUT, MODELS_READ_TIMEOUT),
            )
    except Exception as exc:
        raise PromptOptimizerClientError(
            "Network error,Please check the network and proxy"
        ) from exc
    if response.status_code == 401:
        raise PromptOptimizerClientError("Authentication failed!")
    if response.status_code >= 400:
        raise PromptOptimizerClientError(
            f"Model list request failed (HTTP {response.status_code})."
        )
    try:
        payload = response.json()
    except ValueError as exc:
        raise PromptOptimizerClientError(
            "Model list response is not valid JSON."
        ) from exc
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        raise PromptOptimizerClientError(
            "Model list response is not OpenAI compatible."
        )
    model_ids = {
        str(entry.get("id")).strip()
        for entry in data
        if isinstance(entry, dict) and str(entry.get("id") or "").strip()
    }
    return sorted(model_ids, key=lambda model_id: (model_id.casefold(), model_id))


def _extract_message(payload: object) -> tuple[str, str]:
    """Return (content, finish_reason) from a chat-completions payload."""

    if not isinstance(payload, dict):
        raise PromptOptimizerClientError("Optimization response is not valid JSON.")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise PromptOptimizerClientError("Optimization response has no choices.")
    first = choices[0]
    if not isinstance(first, dict):
        raise PromptOptimizerClientError("Optimization response has no choices.")
    message = first.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise PromptOptimizerClientError("Optimization response is empty.")
    return content, str(first.get("finish_reason") or "")


def _parse_optimized_prompt(content: str) -> str:
    try:
        parsed = json.loads(content)
    except ValueError as exc:
        raise PromptOptimizerClientError(
            "Optimization response is not the expected JSON object."
        ) from exc
    if not isinstance(parsed, dict):
        raise PromptOptimizerClientError(
            "Optimization response is not the expected JSON object."
        )
    optimized = parsed.get("optimized_prompt")
    if not isinstance(optimized, str) or not optimized.strip():
        raise PromptOptimizerClientError("Optimization response is empty.")
    return optimized.strip()


def optimize_prompt(
    request: OptimizationRequest,
    *,
    cancel_event: threading.Event | None = None,
) -> str:
    """Run one optimization round trip and return the optimized prompt."""

    source_prompt = str(request.source_prompt or "").strip()
    if not source_prompt:
        raise PromptOptimizerConfigError("Prompt cannot be empty.")
    model = str(request.config.model or "").strip()
    if not model:
        raise PromptOptimizerConfigError("Model ID is not configured.")
    base_url = normalize_base_url(request.config.base_url)

    protected_prompt, mapping = protect_markers(request.source_prompt)
    messages = [
        {"role": "system", "content": build_system_prompt(request)},
        {"role": "user", "content": build_user_prompt(request, protected_prompt)},
    ]
    if cancel_event is not None and cancel_event.is_set():
        raise PromptOptimizerCancelled("Optimization was cancelled.")
    option = request.config.model_option or ModelOption(
        key=f"legacy_optimizer/{model}", provider="legacy_optimizer", model_id=model,
        label=model, base_url=base_url, api_key=request.config.api_key,
    )
    try:
        content = request_text(
            model=option, messages=messages, purpose="optimizer", cancel=cancel_event,
            extra_body={"response_format": {"type": "json_object"}},
            connect_timeout=DEFAULT_CONNECT_TIMEOUT, read_timeout=OPTIMIZE_READ_TIMEOUT,
            deadline=OPTIMIZE_READ_TIMEOUT, max_chars=64000,
            revision=request.config.revision,
        )
    except InterruptedError as exc:
        raise PromptOptimizerCancelled("Optimization was cancelled.") from exc
    except (ValueError, TimeoutError) as exc:
        raise PromptOptimizerClientError(str(exc)) from exc
    optimized = _parse_optimized_prompt(content)
    return restore_markers(optimized, mapping)
