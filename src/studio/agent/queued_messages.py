"""Durable mixed-media queue entries, compatible with historical text queues."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from .transcript import FileBlock, ImageBlock, Message, TextBlock


def queued_message_has_content(entry: dict) -> bool:
    """An attachment-only entry is a complete user message, including on reload."""
    if not isinstance(entry, dict):
        return False
    if str(entry.get("text", "")).strip():
        return True
    message = entry.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("blocks"), list):
        return False
    return any(isinstance(block, dict) and (
        block.get("kind") in {"image", "file"} and isinstance(block.get("path"), str) and block["path"]
        or block.get("kind") == "text" and str(block.get("text", "")).strip()
    ) for block in message["blocks"])


def is_pending_steer(entry: dict) -> bool:
    """A user message the running turn takes at its next tool boundary."""
    return entry.get("mode") == "steer" and not entry.get("card_action_id") and queued_message_has_content(entry)


def restore_queued_message(entry: dict) -> Message:
    """Return an independent user message; rendering/delivery cannot edit its queue."""
    raw = entry.get("message")
    if isinstance(raw, dict) and isinstance(raw.get("blocks"), list):
        data = deepcopy(raw)
        data["role"] = "user"
        data["blocks"] = [block for block in data["blocks"]
                          if isinstance(block, dict) and block.get("kind") in {"text", "image", "file"}]
        data["speaker"] = deepcopy(entry.get("speaker") or raw.get("speaker") or {})
        data["host_only"] = False
        return Message.from_dict(data)
    text = str(entry.get("text", "")).strip()
    return Message(role="user", blocks=[TextBlock(text=text)] if text else [], speaker=entry.get("speaker"))


def queued_message_model_text(entry: dict) -> str:
    model_text = entry.get("model_text")
    if isinstance(model_text, str):
        return model_text
    message = restore_queued_message(entry)
    return "\n".join(block.model_text if block.model_text is not None else block.text
                     for block in message.blocks if block.kind == "text").strip()


def queued_message_sources_available(message: Message) -> bool:
    """Check deferred media again before consuming a queue entry.

    Queueing registers a source immediately, but the user may remove or replace
    that file while the active turn is running. A missing source must leave the
    entry editable instead of creating a transcript message with a dead path.
    """
    paths = []
    for block in message.blocks:
        if not isinstance(block, (ImageBlock, FileBlock)):
            continue
        paths.append(block.path)
        if isinstance(block, FileBlock) and block.preview_path:
            paths.append(block.preview_path)
        evidence = block.local_reference.get("evidence_path")
        if evidence:
            paths.append(evidence)
    return all(Path(path).is_file() or Path(path).is_dir() for path in paths if path)
