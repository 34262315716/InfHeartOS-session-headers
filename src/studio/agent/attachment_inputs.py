"""Logical composer attachments and deferred asset materialization."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from pathlib import Path
from uuid import uuid4

from .messages import classify_reference_attachment, display_reference_kind, is_reference_image
from ..core.source_locations import merge_source_locations, payload_source_locations
from ..local_references.models import normalize_local_reference


@dataclass(frozen=True)
class PendingAttachment:
    path: str
    preview_path: str = ""
    source_object: str = ""
    source_asset_id: str = ""
    name: str = ""
    video_frame: int = -1
    id: str = field(default_factory=lambda: uuid4().hex)
    reference_aliases: tuple[str, ...] = ()
    preview_error: str = ""
    video_time: float = -1.0
    model_structure: str = ""
    group_members: tuple[PendingAttachment, ...] = ()
    source_locations: list[dict] = field(default_factory=list)
    local_reference: dict = field(default_factory=dict)
    # Path-bound display metadata only. It is never accepted as source validation.
    # Serializing this hint also retains folder icons after reopening a draft.
    display_classification: tuple[str, str] = field(default=("", ""), repr=False, compare=False)

    def __fspath__(self):
        return self.path

    @cached_property
    def media_kind(self):
        if (isinstance(self.display_classification, (tuple, list)) and len(self.display_classification) == 2
                and self.display_classification[0] == self.path and isinstance(self.display_classification[1], str)
                and self.display_classification[1]):
            return self.display_classification[1]
        return display_reference_kind(self.path)


@dataclass(frozen=True)
class CapturePlaceholder:
    """A composer reference awaiting evidence, deliberately without a file path."""

    id: str
    local_reference: dict
    state: str = "preparing"
    reason: str = ""
    name: str = ""
    reference_aliases: tuple[str, ...] = ()
    source_object: str = ""
    source_asset_id: str = ""

    @property
    def media_kind(self) -> str:
        return "image"


def attachment_input(value) -> PendingAttachment | CapturePlaceholder:
    return value if isinstance(value, (PendingAttachment, CapturePlaceholder)) else PendingAttachment(str(value))


def attachment_removal_set(values: list[PendingAttachment], removed: PendingAttachment) -> tuple[PendingAttachment, ...]:
    """A draft parent owns its local children; historical messages remain independent."""
    identities = {removed.id, *removed.reference_aliases}
    result = [removed]
    while True:
        children = [item for item in values if item not in result
                    and item.local_reference.get("parent_attachment_id") in identities]
        if not children:
            return tuple(result)
        result.extend(children)
        identities.update(identity for item in children for identity in (item.id, *item.reference_aliases))


def load_group_attachment(value, *, refresh=False, _depth=0):
    """Resolve group metadata once on insertion, outside the UI draw path."""
    item = attachment_input(value)
    if isinstance(item, CapturePlaceholder):
        raise ValueError("Local reference evidence is still being prepared")
    kind = classify_reference_attachment(item.path)
    if item.display_classification != (item.path, kind):
        item = replace(item, display_classification=(item.path, kind))
    if kind != "group" or (item.group_members and not refresh):
        return item
    if _depth >= 8:
        raise ValueError("Resource group nesting is too deep")
    from ...utils.asset_group import asset_group_members, group_preview_path

    members = tuple(load_group_attachment(PendingAttachment(
        path=member["path"], name=member.get("label", ""),
        preview_path=member.get("preview_path", ""),
        video_frame=member.get("video_frame", -1), video_time=member.get("video_time", -1.0),
        model_structure=member.get("model_structure", ""),
        source_locations=merge_source_locations(member.get("source_locations", ())) or merge_source_locations(item.source_locations),
    ), refresh=refresh, _depth=_depth + 1) for member in asset_group_members(item.path))
    if not members:
        raise ValueError("Resource group contains no assets")
    return replace(item, group_members=members, preview_path=item.preview_path or group_preview_path(item.path))


def attachment_resource_count(values):
    return sum(attachment_resource_count(item.group_members) if isinstance(item, PendingAttachment) and item.group_members else 1
               for item in map(attachment_input, values))


def expanded_attachment_inputs(values):
    """Register originals and group handles together, preserving group membership."""
    result = {}
    for item in map(attachment_input, values):
        result.setdefault(item.path, item)
        for member in expanded_attachment_inputs(item.group_members):
            result.setdefault(member.path, member)
    return tuple(result.values())


def drag_attachment_resource_count(payload):
    from ..gui.asset_drag_payload import iter_asset_payloads

    count = 0
    for item in iter_asset_payloads(payload):
        if item.group_items:
            count += sum(drag_attachment_resource_count(member) for member in item.group_items)
        elif item.media_kind == "group" and item.path:
            stat = Path(item.path).stat()
            count += _saved_group_count(item.path, stat.st_mtime_ns, stat.st_size)
        else:
            count += 1
    return count


@lru_cache(maxsize=128)
def _saved_group_count(path, modified, size):
    from ...utils.asset_group import asset_group_resource_count

    return asset_group_resource_count(path)


def normalize_attachment_inputs(values) -> tuple[PendingAttachment, ...]:
    result, seen, identities = [], {}, {}
    for value in values:
        # Revalidate at use boundaries; drawing consumes only display metadata.
        item = load_group_attachment(value, refresh=True)
        item = replace(item, local_reference=normalize_local_reference(item.local_reference),
                       source_locations=merge_source_locations(item.source_locations))
        path = Path(item.path).expanduser().resolve(strict=True)
        if not (path.is_file() or path.is_dir()):
            raise ValueError("Attachment is not a file or directory")
        for identity in (item.id, *item.reference_aliases):
            previous_path = identities.setdefault(identity, path)
            if previous_path != path:
                raise ValueError("Attachment reference identity is ambiguous")
        if item.preview_path:
            try:
                preview = Path(item.preview_path).expanduser().resolve(strict=True)
                if not preview.is_file() or not is_reference_image(preview):
                    raise ValueError("Attachment preview is unavailable")
                item = replace(item, preview_path=str(preview), preview_error="")
            except (OSError, ValueError) as exc:
                # The original file is the attachment. An optional visual becoming
                # unavailable must never turn a valid model into a rejected image.
                item = replace(item, preview_path="", preview_error=str(exc))
        if path in seen:
            index = seen[path]
            first = result[index]
            display_fields = {"label", "label_origin", "label_base", "label_index", "semantic", "parent_attachment_id"}
            first_scope = {key: value for key, value in first.local_reference.items() if key not in display_fields}
            item_scope = {key: value for key, value in item.local_reference.items() if key not in display_fields}
            if first_scope and item_scope and first_scope != item_scope:
                raise ValueError("Different local references require separate snapshots")
            aliases = tuple(dict.fromkeys((*first.reference_aliases, item.id, *item.reference_aliases)))
            result[index] = replace(
                first, reference_aliases=tuple(value for value in aliases if value != first.id),
                preview_path=first.preview_path or item.preview_path,
                source_object=first.source_object or item.source_object,
                source_asset_id=first.source_asset_id or item.source_asset_id,
                model_structure=first.model_structure or item.model_structure,
                group_members=first.group_members or item.group_members,
                source_locations=merge_source_locations(first.source_locations, item.source_locations),
                local_reference=first.local_reference or item.local_reference,
            )
            continue
        seen[path] = len(result)
        result.append(replace(item, path=str(path), display_classification=(str(path), item.media_kind)))
    for item in expanded_attachment_inputs(result):
        if not Path(item.path).exists():
            raise ValueError("Asset source is unavailable")
    return tuple(result)


def pending_attachment_payload(value, source_list_id=""):
    from ..gui.asset_drag_payload import AssetDragPayload

    item = attachment_input(value)
    if isinstance(item, CapturePlaceholder):
        return None
    kind = item.media_kind
    if kind not in {"image", "video", "model", "audio", "group"}:
        return None
    structure = item.model_structure if kind == "model" and item.model_structure in {"group", "empty"} else ""
    return AssetDragPayload(
        media_kind=kind, path=item.path, label=item.name or Path(item.path).name,
        source="agent_attachment", asset_id=item.id, source_list_id=source_list_id,
        preview_path=item.preview_path, video_frame=item.video_frame,
        video_time=item.video_time, model_structure=structure,
        source_locations=merge_source_locations(item.source_locations),
        local_reference=normalize_local_reference(item.local_reference),
    )


def transcript_attachment_payload(block):
    """Restore a sent file's frozen media state when it is dragged again."""
    from ..gui.asset_drag_payload import AssetDragPayload

    hint = getattr(block, "display_classification", ())
    kind = (hint[1] if isinstance(hint, (tuple, list)) and len(hint) == 2
            and hint[0] == block.path and hint[1] else display_reference_kind(block.path))
    if kind not in {"image", "video", "model", "audio", "group"}:
        return None
    return AssetDragPayload(
        media_kind=kind, path=block.path, label=block.name or Path(block.path).name,
        source="agent_attachment", asset_id=block.attachment_id or f"transcript:{block.uid}",
        preview_path=getattr(block, "preview_path", ""), video_frame=getattr(block, "video_frame", -1),
        video_time=getattr(block, "video_time", -1.0), model_structure=getattr(block, "model_structure", "") if kind == "model" else "",
        source_locations=merge_source_locations(getattr(block, "source_locations", ())),
        local_reference=normalize_local_reference(block.local_reference),
    )


@dataclass
class PreparedAttachmentDrop:
    items: list[PendingAttachment] = field(default_factory=list)
    generated: list[tuple] = field(default_factory=list)

    def discard(self):
        from ...utils.asset_transfer import discard_materialized_payload

        for original, resolved in reversed(self.generated):
            discard_materialized_payload(original, resolved)
        self.generated.clear()


def prepare_attachment_drop(context, payload) -> PreparedAttachmentDrop:
    from ..gui.asset_drag_payload import iter_asset_payloads
    from ...utils.asset_transfer import (
        materialize_drag_payload, materialize_reference_payload, materialize_video_reference_payload,
    )

    prepared = PreparedAttachmentDrop()
    try:
        for original in iter_asset_payloads(payload):
            resolved = materialize_drag_payload(context, original)
            prepared.generated.append((original, resolved))
            if original.media_kind == "group":
                prepared.items.append(load_group_attachment(PendingAttachment(path=resolved.path, name=original.label,
                    source_locations=payload_source_locations(resolved))))
                continue
            preview_path = ""
            preview_error = ""
            model_structure = ""
            if original.media_kind == "model":
                if getattr(original, "model_structure", "") in {"group", "empty"}:
                    model_structure = original.model_structure
                elif original.scene_objects:
                    model_structure = "group"
                elif original.source == "scene_empty":
                    model_structure = "empty"
                try:
                    preview = materialize_reference_payload(context, original)
                    prepared.generated.append((original, preview))
                    preview_path = preview.path
                except Exception as exc:
                    preview_error = str(exc)
            elif original.media_kind == "splat" and original.scene_object:
                # The original point cloud file travels with a picture of it the model can read.
                try:
                    preview = materialize_reference_payload(context, original)
                    prepared.generated.append((original, preview))
                    preview_path = preview.path
                except Exception as exc:
                    preview_error = str(exc)
            elif original.media_kind == "video":
                preview = materialize_video_reference_payload(context, original)
                prepared.generated.append((original, preview))
                preview_path = preview.path
            prepared.items.append(PendingAttachment(
                path=resolved.path, preview_path=preview_path,
                source_object=original.scene_object, source_asset_id=original.asset_id,
                name=original.label or original.scene_object or Path(resolved.path).name,
                video_frame=original.video_frame,
                video_time=original.video_time,
                preview_error=preview_error,
                model_structure=model_structure,
                source_locations=payload_source_locations(resolved),
                local_reference=normalize_local_reference(original.local_reference),
            ))
        return prepared
    except Exception:
        prepared.discard()
        raise
