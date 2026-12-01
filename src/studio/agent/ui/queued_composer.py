"""Queued composer previews and lossless draft restoration."""
from __future__ import annotations

from pathlib import Path

from ..attachment_inputs import PendingAttachment
from ..attachment_references import missing_attachment_reference_ids
from ..composer_references import prepare_transcript_references
from ..queued_messages import restore_queued_message
from ..transcript import FileBlock, ImageBlock, TextBlock


def queued_message_preview(entry: dict) -> str:
    """Read snapshot labels without resolving files in the per-frame draw path."""
    text = " ".join(str(entry.get("text", "")).split())
    message = entry.get("message", {})
    blocks = message.get("blocks", ()) if isinstance(message, dict) else ()
    roots = entry.get("attachment_roots")
    names = [str(block.get("name") or Path(str(block.get("path", ""))).name)
             for block in blocks if isinstance(block, dict) and block.get("kind") in {"image", "file"}
             and (not isinstance(roots, list) or block.get("attachment_id") in roots)]
    return " · ".join(value for value in (text, ", ".join(names)) if value)


def prepare_queued_draft(entry: dict, pending: tuple[PendingAttachment, ...]) -> tuple[str, tuple[PendingAttachment, ...]]:
    """Prepare before dequeueing so missing files never erase the queued intent."""
    message = restore_queued_message(entry)
    text = "\n".join(block.reference_text if block.reference_text is not None else block.text
                     for block in message.blocks if isinstance(block, TextBlock))
    roots = entry.get("attachment_roots")
    media = [block for block in message.blocks if isinstance(block, (ImageBlock, FileBlock))
             and (not isinstance(roots, list) or block.attachment_id in roots)]
    combined, _references = prepare_transcript_references(pending, media)
    if missing_attachment_reference_ids(text, combined):
        raise ValueError("Remove or replace missing attachment references before sending")
    return text, combined
