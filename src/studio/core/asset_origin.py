"""Durable source of newly dropped assets, separate from scene drag identity."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import bpy

    from ..gui.asset_drag_payload import AssetDragPayload


ASSET_ORIGIN_PROP = "bas_asset_origin"


@dataclass(frozen=True)
class AssetOrigin:
    source: Literal["history", "library"]
    asset_id: str
    task_id: str
    task_identity: str
    path: str
    media_kind: str
    result_index: int = 0

    def to_json(self) -> str:
        return json.dumps({"version": 1, **asdict(self)}, ensure_ascii=True, separators=(",", ":"))


@lru_cache(maxsize=512)
def decode_asset_origin(raw: str) -> AssetOrigin | None:
    """The rail reads this every frame; cache by the actual saved value."""
    if not raw or len(raw) > 32768:
        return None
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or value.get("version") != 1:
        return None
    source = value.get("source")
    if not isinstance(source, str) or source not in {"history", "library"}:
        return None
    fields = ("asset_id", "task_id", "task_identity", "path", "media_kind")
    if any(not isinstance(value.get(key), str) for key in fields):
        return None
    if value["media_kind"] not in {"image", "video", "model", "splat", "group"}:
        return None
    result_index = value.get("result_index", 0)
    if type(result_index) is not int or not 0 <= result_index < 256:
        return None
    if (source == "library" and not value["asset_id"]) or (source == "history" and not value["task_identity"]):
        return None
    return AssetOrigin(source, **{key: value[key] for key in fields}, result_index=result_index)


def read_asset_origin(obj: bpy.types.Object) -> AssetOrigin | None:
    raw = obj.get(ASSET_ORIGIN_PROP, "")
    return decode_asset_origin(raw) if isinstance(raw, str) else None


def payload_asset_origin(payload: AssetDragPayload) -> AssetOrigin | None:
    if payload.source == "history" and payload.task_id:
        return AssetOrigin("history", payload.asset_id, payload.task_id,
                           payload.task_identity or payload.task_id, payload.path, payload.media_kind,
                           max(0, payload.source_index))
    if payload.source == "library" and payload.asset_id:
        return AssetOrigin("library", payload.asset_id, "", "", payload.path, payload.media_kind)
    return decode_asset_origin(payload.origin_json)


def write_asset_origin(obj: bpy.types.Object, origin: AssetOrigin | None, *, recursive: bool = True) -> None:
    """Write inside the drop's transaction so content and provenance undo together."""
    raw = origin.to_json() if origin is not None else ""
    nodes = (obj, *obj.children_recursive) if recursive else (obj,)
    for node in nodes:
        if raw:
            node[ASSET_ORIGIN_PROP] = raw
        elif ASSET_ORIGIN_PROP in node:
            del node[ASSET_ORIGIN_PROP]
