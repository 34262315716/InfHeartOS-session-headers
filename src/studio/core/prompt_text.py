from __future__ import annotations

import re


_TOKEN_SEPARATOR_PUNCTUATION = ".,!?;:，。！？；：)]}>"
_TOKEN_PREFIX_PUNCTUATION = "([{<“‘「『（【《〈〔"


def prompt_token_needs_separator(suffix: str) -> bool:
    if not suffix:
        return False
    first = suffix[0]
    return not first.isspace() and first not in _TOKEN_SEPARATOR_PUNCTUATION


def prompt_token_needs_leading_separator(prefix: str) -> bool:
    if not prefix:
        return False
    last = prefix[-1]
    return not last.isspace() and last not in _TOKEN_PREFIX_PUNCTUATION


def token_removal_span(prompt: str, start: int, end: int) -> tuple[int, int]:
    """Include only redundant authored separator whitespace around a token."""
    start = max(0, min(start, len(prompt)))
    end = max(start, min(end, len(prompt)))
    left_space = start > 0 and prompt[start - 1] == " "
    right_space = end < len(prompt) and prompt[end] == " "
    if right_space and (start == 0 or left_space):
        end += 1
    elif left_space and end == len(prompt):
        start -= 1
    return start, end


def token_removal_edit(
    prompt: str,
    start: int,
    end: int,
) -> tuple[int, int, str]:
    """Return a token removal span plus a separator needed by surviving prose."""
    start, end = token_removal_span(prompt, start, end)
    prefix = prompt[:start]
    suffix = prompt[end:]
    replacement = ""
    if (
        prompt_token_needs_leading_separator(prefix)
        and prompt_token_needs_separator(suffix)
    ):
        replacement = " "
    return start, end, replacement


def remove_atomic_token(prompt: str, token: str) -> str:
    if not token:
        return prompt
    for match in reversed(tuple(re.finditer(re.escape(token), prompt))):
        start, end, replacement = token_removal_edit(
            prompt,
            match.start(),
            match.end(),
        )
        prompt = prompt[:start] + replacement + prompt[end:]
    return prompt
