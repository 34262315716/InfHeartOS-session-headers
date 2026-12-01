"""Stable @ references for image-edit description fields."""
from __future__ import annotations

import hashlib
from pathlib import Path
from re import Match

from ..agent.attachment_inputs import PendingAttachment
from ..agent.attachment_references import ATTACHMENT_REFERENCE_PATTERN


def reference_mention_id(path: str) -> str:
    normalized = str(Path(path).expanduser()).replace("\\", "/").casefold()
    return hashlib.blake2s(normalized.encode("utf-8"), digest_size=16).hexdigest()


def reference_mention_items(paths: tuple[str, ...]) -> tuple[PendingAttachment, ...]:
    return tuple(
        PendingAttachment(
            path=path,
            preview_path=path,
            name=Path(path).name,
            id=reference_mention_id(path),
        )
        for path in paths
    )


def expand_reference_mentions(
    text: str,
    paths: tuple[str, ...],
    first_image_index: int,
) -> str:
    indices = {
        reference_mention_id(path): first_image_index + offset
        for offset, path in enumerate(paths)
    }

    def replace(match: Match[str]) -> str:
        index = indices.get(match.group(1))
        return f"Image {index}" if index is not None else "(missing reference image)"

    return ATTACHMENT_REFERENCE_PATTERN.sub(replace, text)
