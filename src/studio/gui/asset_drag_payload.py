"""Stable asset identity shared by reference, scene, and library drag sources."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
import math
import os
from typing import TYPE_CHECKING

from ..core.source_locations import normalize_source_locations, merge_source_locations, payload_source_locations, result_source_locations
from ..local_references.models import normalize_local_reference


ASSET_DRAG_PAYLOAD_TYPE = "BAS_ASSET_DRAG"
ASSET_MEDIA_KINDS = frozenset({"image", "video", "model", "audio", "group", "material", "splat"})


class TooManyDragAssets(ValueError):
    """More assets than one drag carries: a state of the selection, not a failure."""

    def __init__(self) -> None:
        super().__init__("At most 256 assets can be dragged together")


if TYPE_CHECKING:
    from ..clients.history.history import StudioHistoryItem


# Source of an open image-editor document's composite; the scene places it as a view-facing board.
IMAGE_EDIT_DOCUMENT_SOURCE = "image_edit_document"


@dataclass(frozen=True)
class AssetDragPayload:
    media_kind: str
    path: str = ""
    label: str = ""
    source: str = "reference"
    asset_id: str = ""
    source_list_id: str = ""
    source_index: int = -1
    source_seq: int = 0
    token: str = ""
    scene_object: str = ""
    preview_path: str = ""
    video_frame: int = -1
    items: tuple[AssetDragPayload, ...] = ()
    video_time: float = -1.0
    scene_objects: tuple[tuple[str, str], ...] = ()
    model_structure: str = ""
    group_items: tuple[AssetDragPayload, ...] = ()
    source_locations: list[dict] = field(default_factory=list)
    task_id: str = ""
    local_reference: dict = field(default_factory=dict)
    task_identity: str = ""
    origin_json: str = ""

    def to_bytes(self) -> bytes:
        return json.dumps({"type": ASSET_DRAG_PAYLOAD_TYPE, **asdict(self)}).encode("utf-8")

    @classmethod
    def from_bytes(cls, raw: bytes | bytearray | str | None) -> AssetDragPayload | None:
        try:
            if raw is None or len(raw) > 8 * 1024 * 1024:
                return None
            data = json.loads(raw)
            if not isinstance(data, dict) or data.get("type") != ASSET_DRAG_PAYLOAD_TYPE:
                return None
            return cls._from_data(data, depth=0, budget=[256])
        except (ValueError, TypeError, UnicodeError, RecursionError):
            return None

    @classmethod
    def _from_data(cls, data, *, depth, budget):
        if depth > 8 or not isinstance(data, dict):
            return None
        children = data.get("items", [])
        if not isinstance(children, list) or len(children) > 256:
            return None
        if children:
            parsed = []
            for child in children:
                if not isinstance(child, dict) or child.get("items"):
                    return None
                item = cls._from_data(child, depth=depth + 1, budget=budget)
                if item is None:
                    return None
                parsed.append(item)
            return bundle_asset_payloads(parsed)
        kind = data.get("media_kind")
        if not isinstance(kind, str) or kind not in ASSET_MEDIA_KINDS:
            return None
        group_data = data.get("group_items", [])
        if not isinstance(group_data, list) or len(group_data) > 256:
            return None
        if group_data and kind != "group":
            return None
        group_items = []
        for child in group_data:
            if not isinstance(child, dict) or child.get("items"):
                return None
            item = cls._from_data(child, depth=depth + 1, budget=budget)
            if item is None:
                return None
            group_items.append(item)
        if not group_items:
            budget[0] -= 1
            if budget[0] < 0:
                return None
        strings = ("path", "label", "source", "asset_id", "source_list_id", "token", "scene_object", "preview_path",
                   "task_identity", "origin_json")
        if any(not isinstance(data.get(key, ""), str) for key in strings):
            return None
        if kind == "material" and (data.get("source") != "history" or not data.get("task_identity")
                                   or not isinstance(data.get("task_id"), str) or not data["task_id"]):
            return None
        virtual_reference = (
            data.get("source") == "reference_virtual"
            and data.get("source_list_id") and data.get("asset_id")
        )
        remote_reference = (data.get("source") == "online_history"
                            and data.get("source_list_id") and data.get("asset_id"))
        if not virtual_reference and not remote_reference and not group_items and not data.get("path", "").strip() and not data.get("scene_object", "").strip():
            return None
        if any(type(data.get(key, default)) is not int for key, default in (("source_index", -1), ("source_seq", 0), ("video_frame", -1))):
            return None
        if data.get("video_frame", -1) < -1:
            return None
        video_time = data.get("video_time", -1.0)
        if (type(video_time) not in (int, float) or not math.isfinite(video_time)
                or (video_time < 0.0 and video_time != -1.0)):
            return None
        members = data.get("scene_objects", [])
        model_structure = data.get("model_structure", "")
        if not isinstance(model_structure, str) or model_structure not in {"", "group", "empty"}:
            return None
        if model_structure and kind != "model":
            return None
        if not isinstance(members, list) or len(members) > 256:
            return None
        if members:
            if kind != "model" or data.get("source") != "scene_model_group":
                return None
            if any(not isinstance(member, list) or len(member) != 2
                   or any(not isinstance(value, str) or not value.strip() for value in member)
                   or not member[1].startswith("scene:") for member in members):
                return None
            if len({member[1] for member in members}) != len(members):
                return None
            if members[0] != [data.get("scene_object"), data.get("asset_id")]:
                return None
        elif data.get("source") == "scene_model_group":
            return None
        return cls(
            media_kind=kind,
            **{key: data.get(key, "reference" if key == "source" else "") for key in strings},
            source_index=data.get("source_index", -1),
            source_seq=data.get("source_seq", 0),
            video_frame=data.get("video_frame", -1),
            video_time=float(video_time),
            scene_objects=tuple(tuple(member) for member in members),
            model_structure=model_structure,
            group_items=tuple(group_items),
            source_locations=normalize_source_locations(data.get("source_locations")),
            task_id=str(data.get("task_id", ""))[:256],
            local_reference=normalize_local_reference(data.get("local_reference")),
        )


def material_version_payload(item: StudioHistoryItem) -> AssetDragPayload | None:
    path = next((path for _, path in item.outputs if path.lower().endswith(".glb")), "")
    if item.status != item.STATUS_SUCCESS or not path or item.scope is None:
        return None
    return AssetDragPayload("material", path, item.spec.get_prompt() or item.spec.params.get("target_label", ""),
                            source="history", asset_id=item.task_id, task_id=item.task_id, task_identity=item.query.identity,
                            preview_path=item.material_cover(),
                            source_locations=result_source_locations(item.spec.source_locations, item.task_id))


def material_model_payload(payload: AssetDragPayload) -> AssetDragPayload:
    """The textured model file a texture task returned, dragged as a model so the scene can place or swap it in."""
    return replace(payload, media_kind="model")


def material_cover_payload(payload: AssetDragPayload) -> AssetDragPayload:
    """Model-material results (also inside a batch) as their cover images: the form reference slots take."""
    if payload.items:
        return replace(payload, items=tuple(material_cover_payload(item) for item in payload.items))
    if payload.media_kind == "material" and payload.preview_path:
        return replace(payload, media_kind="image", path=payload.preview_path, preview_path="")
    return payload


def iter_asset_payloads(payload):
    """Expose both legacy single assets and frozen batches as a tuple."""
    if payload is None:
        return ()
    return payload.items or (payload,)


def history_result_slot(asset_id: str, path: str) -> str:
    """Image-editor slot of one history result.

    The results of a multi-image task share its task ID; their payload IDs are
    ``task:index`` and each keeps its own draft, keyed by the result's file name.
    """
    return os.path.basename(path) if ":" in asset_id else ""


def asset_payload_key(payload):
    if payload.group_items:
        return ("resource_group", tuple(asset_payload_key(item) for item in payload.group_items))
    if payload.scene_objects:
        return ("scene_group", tuple(identity for _name, identity in payload.scene_objects))
    if payload.scene_object:
        return ("scene", payload.asset_id or payload.scene_object)
    if payload.asset_id:
        return (payload.source, payload.source_list_id, payload.asset_id)
    return (payload.media_kind, os.path.normcase(os.path.normpath(payload.path)))


def bundle_asset_payloads(items):
    """Freeze an ordered, duplicate-free selection without nesting batches."""
    unique = {}
    for payload in items:
        for item in iter_asset_payloads(payload):
            unique.setdefault(asset_payload_key(item), replace(item, items=()) if item.items else item)
    values = tuple(unique.values())
    if len(values) > 256:
        raise TooManyDragAssets()
    if not values:
        return None
    return values[0] if len(values) == 1 else replace(values[0], items=values)


def group_scene_model_payloads(items):
    """One logical model for the selected roots; independent media keep their order."""
    values = iter_asset_payloads(bundle_asset_payloads(items))
    models = tuple(item for item in values if item.media_kind == "model" and item.scene_object)
    if len(models) < 2:
        return bundle_asset_payloads(values)
    members = tuple(dict.fromkeys(
        member for item in models
        for member in (item.scene_objects or ((item.scene_object, item.asset_id),))
    ))
    if len(members) > 256:
        raise TooManyDragAssets()
    group = replace(models[0], source="scene_model_group", scene_objects=members, items=(), model_structure="group",
                    source_locations=merge_source_locations(*(payload_source_locations(item) for item in models)))
    return bundle_asset_payloads(
        group if item is models[0] else item
        for item in values if item is models[0] or item not in models
    )


def group_asset_payloads(items, label=""):
    """Preserve every selected media type in one logical resource group."""
    values = iter_asset_payloads(bundle_asset_payloads(items))
    if len(values) < 2:
        return values[0] if values else None
    group = AssetDragPayload("group", source="asset_group", label=label, group_items=values,
                             source_locations=merge_source_locations(*(payload_source_locations(value) for value in values)))
    if sum(1 for _ in iter_asset_leaves(group)) > 256:
        raise TooManyDragAssets()
    return group


def iter_asset_leaves(payload):
    for item in iter_asset_payloads(payload):
        if item.group_items:
            for member in item.group_items:
                yield from iter_asset_leaves(member)
        else:
            yield item


def scene_placeable(payload: AssetDragPayload) -> bool:
    """Whether every asset inside ``payload`` can land in the scene on its own."""
    return all(scene_drop_compatible(leaf.media_kind, None) and leaf.source != "reference_virtual"
               for leaf in iter_asset_leaves(payload))


def scene_drop_batch(payload: AssetDragPayload) -> tuple[AssetDragPayload | None, int]:
    """The part of a selection the scene can place, and how many selected assets it leaves out.

    A batch drops wherever its assets would drop alone: audio and other kinds the
    scene cannot show are skipped instead of blocking the whole selection.
    """
    items = iter_asset_payloads(payload)
    kept = tuple(item for item in items if scene_placeable(item))
    skipped = len(items) - len(kept)
    if not skipped:
        return payload, 0
    return bundle_asset_payloads(kept), skipped


def model_structure_from_tags(tags):
    """Restore a saved model's structure without opening its file in draw code."""
    for structure in ("group", "empty"):
        if f"model_structure:{structure}" in tags:
            return structure
    if "source:scene_model_group" in tags:
        return "group"
    if "source:scene_empty" in tags:
        return "empty"
    return ""


_BOARD_KINDS = frozenset({"image", "video"})
_REPLACEABLE_KINDS = frozenset({"image", "video", "model", "splat"})


def scene_drop_replaceable(source_kind: str, target_kind: str | None) -> bool:
    """Alt+drop replaces any image board, video board, model or point cloud with any of them."""
    return source_kind in _REPLACEABLE_KINDS and target_kind in _REPLACEABLE_KINDS


def scene_drop_compatible(source_kind: str, target_kind: str | None) -> bool:
    """Whether ``source_kind`` can land in the scene (``None``) or replace a ``target_kind``.

    Image and video boards replace each other: both are boards showing a picture.
    """
    if source_kind == "splat":
        return target_kind is None
    return source_kind in {"image", "video", "model", "group"} and (
        target_kind is None or source_kind == target_kind
        or (source_kind in _BOARD_KINDS and target_kind in _BOARD_KINDS)
    )
