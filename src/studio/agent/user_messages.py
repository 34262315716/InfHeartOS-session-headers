"""Prepare one user message consistently for immediate and queued delivery."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .attachment_inputs import PendingAttachment, expanded_attachment_inputs
from .attachment_references import prepare_attachment_references
from .messages import attachment_source_context, build_user_message, classify_reference_attachment
from .transcript import FileBlock, ImageBlock, Message, TextBlock
from ..core.source_locations import merge_source_locations

if TYPE_CHECKING:
    from .sessions import Session, SessionStore


@dataclass
class PreparedUserMessage:
    message: Message
    model_text: str
    source_locations: list[dict]
    attachment_roots: list[str]


def prepare_user_message(
    session: Session,
    text: str,
    items: tuple[PendingAttachment, ...],
    *,
    speaker: dict,
    store: SessionStore | None = None,
    attachment_labels: dict[str, str] | None = None,
) -> PreparedUserMessage:
    """Bind validated references without starting a run or changing its context.

    The caller must normalize and budget-check inputs before this registration
    boundary. Group/local evidence gets the same session-owned storage in both
    send paths; registration itself commits only after every file is readable.
    """
    stored = None
    try:
        if any(item.group_members or item.local_reference for item in items):
            if store is None:
                raise ValueError("Attachment storage is unavailable")
            stored = store.prepare_group_attachments(session.id, items)
            items = stored.items
        expanded = expanded_attachment_inputs(items)
        ordered = tuple(item for item in expanded if item.media_kind == "image") + tuple(
            item for item in expanded if item.media_kind != "image"
        )
        records = session.register_attachments(
            (item.path, "image" if item.media_kind == "image" else classify_reference_attachment(item.path))
            for item in ordered
        )
    except (OSError, ValueError):
        if stored is not None:
            stored.discard()
        raise
    record_ids = {}
    for item, record in zip(ordered, records):
        record_ids[item.path] = record.id
        record_ids[record.path] = record.id
    references = prepare_attachment_references(text, items, record_ids, display_labels=attachment_labels)
    model_text = references.model_text
    for group in items:
        if group.group_members:
            members = "; ".join(
                f"{member.name or Path(member.path).name} ({member.media_kind}): attachment://{record_ids[member.path]}"
                for member in expanded_attachment_inputs(group.group_members)
            )
            model_text += f"\nResource group attachment://{record_ids[group.path]} contains: {members}"
    message = Message(role="user", speaker=speaker)
    if references.display_text or model_text:
        message.blocks.append(TextBlock(
            text=references.display_text,
            model_text=model_text if model_text != references.display_text else None,
            reference_text=references.reference_text,
        ))
    for item, record in zip(ordered, records):
        session.set_attachment_sources(record.id, item.source_locations)
        session.set_attachment_local_reference(record.id, item.local_reference)
        common = dict(path=record.path, name=item.name or record.name, attachment_id=record.id,
                      source_locations=item.source_locations, local_reference=item.local_reference)
        if record.kind == "image":
            message.blocks.append(ImageBlock(**common))
        else:
            message.blocks.append(FileBlock(
                **common, display_classification=(record.path, record.kind), preview_path=item.preview_path,
                source_object=item.source_object, source_asset_id=item.source_asset_id,
                video_frame=item.video_frame, video_time=item.video_time, model_structure=item.model_structure,
            ))
    return PreparedUserMessage(message, model_text,
                               merge_source_locations(*(item.source_locations for item in items)),
                               [record_ids[item.path] for item in items])


def set_user_message_model_text(message: Message, model_text: str) -> None:
    """Keep host prefixes durable even when a user submits only attachments."""
    text_blocks = [block for block in message.blocks if block.kind == "text"]
    if text_blocks:
        first = text_blocks[0]
        first.model_text = model_text if model_text != first.text else None
        for block in text_blocks[1:]:
            block.model_text = ""
    elif model_text:
        message.blocks.insert(0, TextBlock(text="", model_text=model_text, reference_text=""))


def user_message_api(message: Message, model_text: str) -> dict:
    """Project saved user blocks to canonical local attachment parts, without IO."""
    images = [block for block in message.blocks if block.kind == "image" and block.path]
    files = [block for block in message.blocks if block.kind == "file" and block.path]
    media = images + files
    kinds = {block.path: "image" for block in images}
    for block in files:
        hint = block.display_classification
        # Prepared messages always contain this path-bound classification. The
        # fallback is only for older persisted queues, never a UI draw path.
        kinds[block.path] = (hint[1] if len(hint) == 2 and hint[0] == block.path and hint[1]
                             else classify_reference_attachment(block.path))
    return build_user_message(
        model_text, ((block.path, block.detail) for block in images), (block.path for block in files),
        attachment_ids={block.path: block.attachment_id for block in media if block.attachment_id},
        attachment_kinds=kinds,
        file_previews={block.path: block.preview_path for block in files if block.preview_path},
        file_sources={block.path: attachment_source_context(block.source_object, block.source_asset_id)
                      for block in files if block.source_object or block.source_asset_id},
        file_video_positions={block.path: {"video_frame": block.video_frame, "video_time": block.video_time}
                              for block in files if block.video_frame >= 0 or block.video_time >= 0.0},
        local_references={block.path: block.local_reference for block in media if block.local_reference},
    )
