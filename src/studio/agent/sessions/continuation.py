"""Portable conversation continuations without executable source-scene state."""
from __future__ import annotations

import copy
import re
import shutil
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote

from .session import Session
from .index import indexed_flag, is_loaded
from .attachment_storage import prepare_group_attachments
from ..attachment_inputs import PendingAttachment
from ..messages import classify_reference_attachment
from ..attachments import AttachmentRecord
from ..transcript import FileBlock, ImageBlock, Message, TextBlock, ToolCallBlock

_ATTACHMENT_URI = re.compile(r"attachment://(att_[0-9a-f]{24})")
_ATTACHMENT_TOKEN = re.compile(r"\[\[attachment:[^\]\r\n]*\]\]")
_CONTEXT_NOTE = (
    "Historical context continued from another conversation. References to scene objects, "
    "selections and locations describe the source file only. Inspect the current file and "
    "ask the user to select any required objects again; do not reuse old scene identifiers. "
    "Previous tool calls, approvals and pending actions have not been carried over."
)


def can_continue(session: Session) -> bool:
    """Read continuation eligibility from the index until a body is needed."""
    if not is_loaded(session):
        return indexed_flag(session, "continuation_allowed", default=False)
    return session.kind == "chat" and not session.training_scope_required and not session.tool_scope


def find_continuation(source: Session, sessions: tuple[Session, ...], project_id: str) -> Session | None:
    """Find an owned continuation using indexed provenance, preferring direct copies.

    A continuation of a continuation may share an older origin. Direct copies
    of the selected source always win; otherwise the most recent compatible
    continuation in its source chain wins. No transcript is hydrated here.
    """
    by_id = {session.id: session for session in sessions}
    lineage: set[str] = set()
    ancestor_id = source.id
    while ancestor_id and ancestor_id not in lineage:
        lineage.add(ancestor_id)
        ancestor = by_id.get(ancestor_id)
        ancestor_id = ancestor.continuation_source_session_id if ancestor is not None else ""
    candidates = [session for session in sessions
                  if session.project_id == project_id and not session.archived and can_continue(session)
                  and session.continuation_source_session_id in lineage]
    return max(candidates, default=None, key=lambda session: (
        session.continuation_source_session_id == source.id, session.updated_at, session.created_at, session.id))


def build_continuation(source: Session, directory: Path, *, project_id: str, project_path: str,
                       notice: str = "") -> Session:
    """Build a detached snapshot; caller persists/registers only after completion."""
    with source.transcript.lock:
        messages = copy.deepcopy(source.transcript.messages)
        records = dict(source.attachments)
        target = Session(title=source.title, model_key=source.model_key, role_id=source.role_id,
                         interaction_mode=source.interaction_mode, permission_mode="ask")
        target.reasoning_by_model = dict(source.reasoning_by_model)
        target.reply_language = source.reply_language
        target.team_mode = source.team_mode
        target.demo_mode = source.demo_mode
        target.demo_speed = source.demo_speed
        target.demo_step = source.demo_step
    target.project_id, target.project_path = project_id, project_path
    target.continuation_source_session_id = source.id
    target.continuation_source_project_id = source.project_id
    target.continuation_source_project_path = source.project_path
    asset_dir = directory / f"{target.id}.assets" / "continuation"
    copied: dict[str, AttachmentRecord] = {}
    warnings: list[str] = []

    def preserve_file(block: ImageBlock | FileBlock, kind: str) -> AttachmentRecord | None:
        original = records.get(block.attachment_id)
        old_path = Path(original.path if original else block.path).expanduser()
        key = str(old_path)
        if key not in copied:
            if not old_path.is_file():
                warnings.append(block.name or old_path.name or "Image")
                return None
            stored = prepare_group_attachments(asset_dir, (PendingAttachment(
                path=str(old_path), display_classification=(str(old_path), kind)),), force_copy=True)
            record = target.register_attachment(stored.items[0].path, kind)
            record = replace(record, name=block.name or (original.name if original is not None else old_path.name))
            target.attachments[record.id] = record
            copied[key] = record
        record = copied[key]
        # Distinct historical handles can refer to the same physical resource.
        # Every alias must map to the one copied resource, including later uses.
        if original is not None:
            copied[original.id] = record
        if block.attachment_id:
            copied[block.attachment_id] = record
        return record

    try:
        target.transcript.messages.append(Message(role="user", blocks=[TextBlock(
            text=notice or "Continued conversation: " + source.display_title, model_text=_CONTEXT_NOTE)]))
        for message in messages:
            if message.role not in {"user", "assistant", "companion"}:
                continue
            blocks = []
            for block in message.blocks:
                if isinstance(block, ImageBlock):
                    record = preserve_file(block, "image")
                    if record is not None:
                        blocks.append(ImageBlock(path=record.path, name=block.name or Path(block.path).name,
                                                 detail=block.detail, attachment_id=record.id))
                elif isinstance(block, TextBlock) and block.text:
                    # Display text is authoritative for carryover. model_text
                    # can contain activated skills or frozen object metadata.
                    blocks.append(TextBlock(text=block.text))
                elif isinstance(block, FileBlock):
                    name = block.name or Path(block.path).name or "File"
                    original = records.get(block.attachment_id)
                    kind = original.kind if original is not None else classify_reference_attachment(block.path)
                    record = preserve_file(block, kind)
                    if record is not None:
                        preview = preserve_file(ImageBlock(path=block.preview_path), "image") if block.preview_path else None
                        blocks.append(FileBlock(path=record.path, name=name, attachment_id=record.id,
                                                preview_path=preview.path if preview is not None else "",
                                                video_frame=block.video_frame, video_time=block.video_time,
                                                display_classification=(record.path, record.kind)))
                elif isinstance(block, ToolCallBlock):
                    # Completed visual results can be read as historical image
                    # evidence, without replaying the tool or its scene handles.
                    for asset in block.output_assets:
                        if asset.get("status") != "available" or not asset.get("path"):
                            continue
                        kind = str(asset.get("type") or classify_reference_attachment(asset["path"]))
                        item = FileBlock(path=asset["path"], name=str(asset.get("name") or ""),
                                         attachment_id=str(asset.get("attachment_id") or ""))
                        record = preserve_file(item, kind)
                        if record is not None:
                            if kind == "image":
                                blocks.append(ImageBlock(path=record.path, name=item.name, attachment_id=record.id))
                            else:
                                blocks.append(FileBlock(path=record.path, name=item.name, attachment_id=record.id,
                                                        display_classification=(record.path, kind)))
                    for path in dict.fromkeys(block.image_paths):
                        record = preserve_file(ImageBlock(path=path), "image")
                        if record is not None:
                            blocks.append(ImageBlock(path=record.path, name=Path(path).name, attachment_id=record.id))
            if blocks:
                # Assistant media becomes explicit historical evidence in the
                # model context; no old tool result or call is replayed.
                media = [block for block in blocks if isinstance(block, (ImageBlock, FileBlock))]
                if message.role == "assistant" and media and not message.host_only:
                    text_blocks = [block for block in blocks if isinstance(block, TextBlock)]
                    if text_blocks:
                        target.transcript.messages.append(Message(role="assistant", blocks=text_blocks, speaker=message.speaker))
                    target.transcript.messages.append(Message(role="user", blocks=[
                        TextBlock(text="Saved result attachments from the source conversation."), *media]))
                else:
                    target.transcript.messages.append(Message(role=message.role, blocks=blocks, speaker=message.speaker, host_only=message.host_only))
        path_aliases: dict[str, str] = {}
        for old_path, record in copied.items():
            if old_path.startswith("att_"):
                continue
            old = Path(old_path)
            path_aliases[old_path] = record.path
            path_aliases[quote(old_path, safe="/")] = quote(record.path, safe="/")
            if old.is_absolute():
                path_aliases[old.as_uri()] = Path(record.path).as_uri()
        paths_pattern = (re.compile("|".join(re.escape(value) for value in sorted(path_aliases, key=len, reverse=True)))
                         if path_aliases else None)
        for message in target.transcript.messages:
            for block in message.blocks:
                if not isinstance(block, TextBlock):
                    continue
                def remap(match: re.Match[str]) -> str:
                    old_id = match.group(1)
                    record = copied.get(old_id)
                    if record is not None:
                        return record.uri
                    original = records.get(old_id)
                    name = original.name if original is not None else "Source attachment"
                    return f"[{name}: select again]"
                block.text = _ATTACHMENT_URI.sub(remap, block.text)
                block.text = _ATTACHMENT_TOKEN.sub("[Source reference: select again]", block.text)
                # Markdown media links may use a local path instead of an
                # attachment handle. Retarget copied resources so deleting the
                # source chat cannot break the continuation's saved links.
                if paths_pattern is not None:
                    block.text = paths_pattern.sub(lambda match: path_aliases[match.group()], block.text)
        target.continuation_warnings = list(dict.fromkeys(warnings))
        if warnings:
            target.transcript.messages.append(Message(role="user", blocks=[TextBlock(
                text="Unavailable source attachments were not copied: " + ", ".join(target.continuation_warnings))]))
        target.rebuild_api_messages()
        target.mark_updated()
        target.transcript.touch()
        return target
    except Exception:
        shutil.rmtree(asset_dir.parent, ignore_errors=True)
        raise
