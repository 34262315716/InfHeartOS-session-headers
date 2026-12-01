"""Prepare transcript references atomically without changing historical assets."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import os
import re
from pathlib import Path
from uuid import uuid4

from .sessions.attachment_storage import StoredGroupAttachments, prepare_group_attachments

from .attachment_inputs import (
    PendingAttachment, attachment_input, load_group_attachment,
    normalize_attachment_inputs,
)


def prepare_transcript_references(pending, blocks, *, detach_scene: bool = False):
    """Validate a whole batch and return a new draft plus its referenced items.

    Existing draft identities win when the same file is referenced again. The
    normalizer merges aliases and provenance, leaving historical blocks intact.
    No caller-owned list is changed until every input has passed validation.
    """
    current = tuple(attachment_input(item) for item in pending)
    incoming = []
    for block in blocks:
        if isinstance(block, PendingAttachment):
            item = block
        else:
            identity = str(getattr(block, "attachment_id", "") or "")
            values = dict(
                path=str(block.path), name=str(getattr(block, "name", "") or ""),
                preview_path=str(getattr(block, "preview_path", "") or ""),
                source_object=str(getattr(block, "source_object", "") or ""),
                source_asset_id=str(getattr(block, "source_asset_id", "") or ""),
                video_frame=getattr(block, "video_frame", -1),
                video_time=getattr(block, "video_time", -1.0),
                model_structure=str(getattr(block, "model_structure", "") or ""),
                source_locations=list(getattr(block, "source_locations", ()) or ()),
                local_reference=dict(getattr(block, "local_reference", {}) or {}),
            )
            if re.fullmatch(r"(?:[0-9a-f]{32}|att_[0-9a-f]{24})", identity):
                values["id"] = identity
            item = PendingAttachment(**values)
        incoming.append(load_group_attachment(item))
    if detach_scene:
        incoming = [detach_scene_reference(item) for item in incoming]
    combined = normalize_attachment_inputs((*current, *incoming))
    if detach_scene:
        incoming_paths = {str(Path(item.path).expanduser().resolve()) for item in incoming}
        combined = tuple(detach_scene_reference(item) if item.path in incoming_paths else item for item in combined)
    wanted = {str(Path(item.path).expanduser().resolve()) for item in incoming}
    references = tuple(item for item in combined if item.path in wanted)
    return combined, references


def preserve_foreign_references(directory: Path, blocks) -> StoredGroupAttachments:
    """Prepare independently owned portable media before changing a draft."""
    _combined, references = prepare_transcript_references((), blocks, detach_scene=True)
    references = tuple(independent_reference(item) for item in references)
    return prepare_group_attachments(directory / uuid4().hex, references, force_copy=True)


def independent_reference(item: PendingAttachment) -> PendingAttachment:
    return replace(item, id=uuid4().hex, reference_aliases=(),
                   group_members=tuple(independent_reference(child) for child in item.group_members))


def detach_scene_reference(item: PendingAttachment) -> PendingAttachment:
    """Keep portable media while removing source-file object/focus bindings."""
    return replace(item, source_object="", source_locations=[], local_reference={}, model_structure="",
                   group_members=tuple(detach_scene_reference(child) for child in item.group_members))


def preserve_frame_image(directory: Path, source: str, *, created_paths=None) -> str:
    """Adopt a decoded PNG into the session lifetime before its preview closes."""
    path = Path(source)
    if path.suffix.lower() != ".png" or not path.is_file():
        raise ValueError("Video frame image is unavailable")
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / f".{uuid4().hex}.partial"
    digest = hashlib.sha256()
    try:
        with path.open("rb") as reader, temporary.open("xb") as writer:
            while chunk := reader.read(1024 * 1024):
                digest.update(chunk)
                writer.write(chunk)
            writer.flush()
            os.fsync(writer.fileno())
        target = directory / f"{digest.hexdigest()}.png"
        if target.exists():
            if hashlib.sha256(target.read_bytes()).digest() != digest.digest():
                raise ValueError("Stored attachment content has changed")
        else:
            temporary.replace(target)
            if created_paths is not None:
                created_paths.append(target)
        return str(target)
    finally:
        temporary.unlink(missing_ok=True)
