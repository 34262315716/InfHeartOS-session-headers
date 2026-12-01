"""Small, local completeness checks for problem feedback.

The check deliberately looks for user-stated facts instead of trying to infer
a cause.  It is safe to run before the AI writer or while the composer is
being edited: no network request, Blender state, or environment data is
needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from re import IGNORECASE, MULTILINE, Pattern, compile
from typing import Literal


FeedbackKind = Literal["ISSUE", "SUGGESTION", "OTHER"]
FeedbackField = Literal["observed", "expected", "reproduction", "frequency"]

_FIELD_ORDER: tuple[FeedbackField, ...] = (
    "observed",
    "expected",
    "reproduction",
    "frequency",
)

# The first two groups cover explicit labels and ordinary descriptions.  They
# are intentionally short and concrete; a missing detail should be surfaced
# to the user, but a generic issue sentence should still count as an observed
# result rather than produce a noisy warning.
_FIELD_PATTERNS: dict[FeedbackField, tuple[Pattern[str], ...]] = {
    "observed": (
        compile(
            r"\b(?:actual(?:ly)?|observ(?:ed|ation)?|happens?|fails?|failure|"
            r"crash(?:es|ed|ing)?|error|bug|issue|problem|cannot|can't|"
            r"doesn't|does not|won't|will not|unable|unexpected|shows?|"
            r"display(?:s|ed)?|not working|no (?:visible )?(?:change|effect|response))\b",
            IGNORECASE,
        ),
        compile(
            r"(?:实际(?:情况|结果|表现)?|现象|发生|报错|错误|崩溃|闪退|失败|"
            r"异常|无法|不能|没(?:有)?(?:任何)?(?:反应|变化|效果)|无响应|卡住|"
            r"出现|显示|问题)",
        ),
    ),
    "expected": (
        compile(
            r"\b(?:expected?|should|would like|want(?:s)?|desired|goal|"
            r"wish|need(?:s)?|ideally|supposed to)\b",
            IGNORECASE,
        ),
        compile(
            r"(?:期望(?:结果)?|预期(?:结果)?|应该|应当|希望|想要|目标|"
            r"需求|理想|需要|想让|最好|本来)",
        ),
    ),
    "reproduction": (
        compile(
            r"\b(?:steps?|repro(?:duce|duction)?|recreate|re-run|click|"
            r"open|select|choose|run|go to|then|after|before|first|next)\b",
            IGNORECASE,
        ),
        compile(
            r"(?:复现|重现|复(?:现|制)|步骤|操作(?:步骤|流程|顺序|后|时)|"
            r"点击|打开|选择|进入|运行|执行|然后|接着|之后|之前|"
            r"第一步|第二步|先(?:是|点击|打开|选择)?|再(?:点击|打开|选择)?)",
        ),
        compile(r"(?:^|\n)\s*(?:\d+[.)]|[-*])\s+\S", MULTILINE),
    ),
    "frequency": (
        compile(
            r"\b(?:every time|each time|always|often|sometimes|"
            r"occasionally|once|twice|never|random(?:ly)?|"
            r"intermittent(?:ly)?|reproducible|consistently|frequency)\b",
            IGNORECASE,
        ),
        compile(r"\b\d+\s*(?:/|of)\s*\d+\b|\b\d+\s*(?:times?|attempts?)\b", IGNORECASE),
        compile(
            r"(?:每次|总是|经常|偶尔|有时|一次|两次|一直|始终|随机|"
            r"频繁|发生频率|发生率|概率|可复现|稳定复现|不定期|偶发|"
            r"每次都|\d+\s*次)",
        ),
    ),
}

_PROMPTS: dict[FeedbackField, tuple[str, str]] = {
    "observed": (
        "Describe what actually happened (or the error/result).",
        "请补充实际发生的现象或错误结果。",
    ),
    "expected": (
        "Describe the result you expected.",
        "请说明原本期望的结果。",
    ),
    "reproduction": (
        "Add the steps that reproduce the issue.",
        "请提供可以复现问题的操作步骤。",
    ),
    "frequency": (
        "Tell us how often the issue happens.",
        "请说明问题发生的频率（例如每次、偶尔或仅一次）。",
    ),
}


@dataclass(frozen=True)
class FeedbackPreflightResult:
    """Facts found in one draft and the details still useful to developers."""

    kind: FeedbackKind
    source: str
    missing_fields: tuple[FeedbackField, ...]
    prompts: tuple[str, ...]

    @property
    def is_complete(self) -> bool:
        """Whether the draft contains the four useful issue facts."""
        return not self.missing_fields

    @property
    def has_missing_fields(self) -> bool:
        """Readable alias for UI code that only needs a status flag."""
        return bool(self.missing_fields)


def _normalise_kind(kind: str) -> FeedbackKind:
    value = str(kind).strip().upper()
    if value == "ISSUE":
        return "ISSUE"
    if value == "SUGGESTION":
        return "SUGGESTION"
    return "OTHER"


def _has_field(field: FeedbackField, text: str) -> bool:
    return any(pattern.search(text) is not None for pattern in _FIELD_PATTERNS[field])


def preflight_feedback(kind: str, source: str) -> FeedbackPreflightResult:
    """Check whether an issue draft states the facts a developer needs.

    Suggestions and workflow shares intentionally return no missing fields:
    they do not need an incident-style reproduction checklist.  Unknown
    kinds are treated as ``OTHER`` so a future category is never blocked by
    this local helper.
    """
    normalised_kind = _normalise_kind(kind)
    text = str(source or "").strip()
    if normalised_kind != "ISSUE":
        return FeedbackPreflightResult(normalised_kind, text, (), ())

    missing = tuple(field for field in _FIELD_ORDER if not _has_field(field, text))
    language_index = 1 if any("\u3400" <= char <= "\u9fff" for char in text) else 0
    prompts = tuple(_PROMPTS[field][language_index] for field in missing)
    return FeedbackPreflightResult(normalised_kind, text, missing, prompts)


def check_feedback_completeness(kind: str, source: str) -> FeedbackPreflightResult:
    """Compatibility name for callers that prefer an explicit check verb."""
    return preflight_feedback(kind, source)


__all__ = [
    "FeedbackField",
    "FeedbackKind",
    "FeedbackPreflightResult",
    "check_feedback_completeness",
    "preflight_feedback",
]
