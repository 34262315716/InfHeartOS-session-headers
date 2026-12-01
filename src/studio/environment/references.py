"""@ references from the panorama prompt to the panel's reference images.

The prompt stores the description field's stable ``[[attachment:<id>]]``
tokens, keyed by each reference path. Submission turns them into ``Image N``
in upload order; the prompt optimizer sees its own protected ``[#ImgN#]``
markers instead, so optimization can neither rewrite nor drop a mention.
"""
from __future__ import annotations

import re
from re import Match

from ..agent.attachment_references import ATTACHMENT_REFERENCE_PATTERN, remove_attachment_references
from ..image_edit.reference_mentions import expand_reference_mentions, reference_mention_id, reference_mention_items

# "Img" belongs to the closed label set the optimizer protects (``assets.bindings``).
_OPTIMIZER_MARKER_RE = re.compile(r"\[#Img(\d+)#\]")


def unknown_mentions(prompt: str, paths: tuple[str, ...]) -> tuple[str, ...]:
    """Mention ids in ``prompt`` that name no current reference (pasted from elsewhere)."""
    known = {reference_mention_id(path) for path in paths}
    return tuple(dict.fromkeys(
        match.group(1) for match in ATTACHMENT_REFERENCE_PATTERN.finditer(prompt) if match.group(1) not in known))


def drop_mentions(prompt: str, removed_paths: tuple[str, ...]) -> str:
    """Remove every mention of the removed references, with the editor's spacing rules."""
    if not removed_paths:
        return prompt
    return remove_attachment_references(prompt, reference_mention_items(removed_paths))


def expand_mentions(prompt: str, paths: tuple[str, ...]) -> str:
    """Model text: each mention becomes ``Image N``, numbered in upload order from 1."""
    return expand_reference_mentions(prompt, paths, 1)


def to_optimizer_markers(prompt: str, paths: tuple[str, ...]) -> str:
    indices = {reference_mention_id(path): index for index, path in enumerate(paths, start=1)}

    def replace(match: Match[str]) -> str:
        index = indices.get(match.group(1))
        return f"[#Img{index}#]" if index is not None else match.group(0)

    return ATTACHMENT_REFERENCE_PATTERN.sub(replace, prompt)


def from_optimizer_markers(text: str, paths: tuple[str, ...]) -> str:
    """Inverse of ``to_optimizer_markers``; markers past the reference count stay literal."""

    def replace(match: Match[str]) -> str:
        index = int(match.group(1))
        if 1 <= index <= len(paths):
            return f"[[attachment:{reference_mention_id(paths[index - 1])}]]"
        return match.group(0)

    return _OPTIMIZER_MARKER_RE.sub(replace, text)
