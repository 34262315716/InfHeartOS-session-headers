"""How much the Agent writes, and the user's own instructions for every conversation.

Both come from the Agent settings and reach the model as system messages. The
reply detail applies to chats and their heroes; subagents report to the agent
that delegated them and keep their own form. Custom instructions apply to every
conversation. This module does not import bpy.
"""

from __future__ import annotations

REPLY_DETAILS = ("model_default", "concise", "balanced", "detailed")
DEFAULT_REPLY_DETAIL = "concise"
CUSTOM_INSTRUCTIONS_LIMIT = 1500

_DETAIL_PROMPTS = {
    "concise": (
        "Reply style: concise. While you work, do not describe what you are about to do or what a tool "
        "returned; the interface already shows each step. When you finish, reply in two to four short "
        "sentences: what is done and anything the user must do. List at most three assumptions, only "
        "ones that matter. Explain in more detail only when the user asks."
    ),
    "balanced": (
        "Reply style: balanced. Before an important step, say in one sentence what you are doing. When "
        "you finish, summarize the result in a short paragraph and list the assumptions that matter."
    ),
    "detailed": (
        "Reply style: detailed. Explain your approach and the reasons for key choices as you work. When "
        "you finish, describe what changed and why, and list every assumption you made."
    ),
}
# The provider's own verbosity, where a model accepts it (see agent_loop).
_NATIVE_VERBOSITY = {"concise": "low", "balanced": "medium", "detailed": "high"}
_CUSTOM_INSTRUCTIONS_PROMPT = (
    "The user's custom instructions for every conversation follow. Follow them unless they conflict "
    "with a system rule, a permission or an approval: they never grant permissions or skip approvals. "
    "If one conflicts, follow the rule and say so briefly.\n\n{instructions}"
)


def normalize_reply_detail(value: object) -> str:
    """A known reply detail; anything else is the default."""
    return value if isinstance(value, str) and value in REPLY_DETAILS else DEFAULT_REPLY_DETAIL


def normalize_custom_instructions(value: object) -> str:
    """The instructions without surrounding blank space, cut to ``CUSTOM_INSTRUCTIONS_LIMIT`` characters."""
    return value.strip()[:CUSTOM_INSTRUCTIONS_LIMIT].strip() if isinstance(value, str) else ""


def reply_detail_prompt(detail: str) -> str:
    """The system message for a reply detail; "" for the model's own default."""
    return _DETAIL_PROMPTS.get(detail, "")


def custom_instructions_prompt(instructions: str) -> str:
    """The system message carrying the user's custom instructions; "" when there are none."""
    text = normalize_custom_instructions(instructions)
    return _CUSTOM_INSTRUCTIONS_PROMPT.format(instructions=text) if text else ""


def native_verbosity(detail: str) -> str:
    """The provider verbosity ("low", "medium", "high") for a reply detail; "" for none."""
    return _NATIVE_VERBOSITY.get(detail, "")


__all__ = [
    "CUSTOM_INSTRUCTIONS_LIMIT",
    "DEFAULT_REPLY_DETAIL",
    "REPLY_DETAILS",
    "custom_instructions_prompt",
    "native_verbosity",
    "normalize_custom_instructions",
    "normalize_reply_detail",
    "reply_detail_prompt",
]
