"""Switch frozen scene inputs between separate assets and one resource group."""

from dataclasses import replace

from ..gui.asset_drag_payload import bundle_asset_payloads, group_asset_payloads


def selection_parts(payload):
    if payload.items:
        return tuple(payload.items)
    if payload.group_items:
        return tuple(payload.group_items)
    if payload.scene_objects:
        return tuple(replace(payload, scene_object=name, asset_id=identity, label=name, source="scene",
                             scene_objects=(), model_structure="", items=(), preview_path="")
                     for name, identity in payload.scene_objects)
    return (payload,)


def compose_snapshot(snapshot, mode):
    """Keep source identity, view, frame and retained previews unchanged."""
    if mode not in {"separate", "group"}:
        raise ValueError("Unknown selection composition mode")
    parts = selection_parts(snapshot.payload)
    payload = (group_asset_payloads(parts, label=snapshot.payload.label) if mode == "group"
               else bundle_asset_payloads(parts))
    return replace(snapshot, payload=payload or snapshot.payload)
