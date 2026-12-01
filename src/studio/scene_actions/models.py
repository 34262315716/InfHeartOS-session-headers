"""Plain immutable contracts for object actions and their UI."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..gui.asset_drag_payload import AssetDragPayload


@dataclass(frozen=True)
class FrozenViewport:
    rotation: tuple = ()
    location: tuple = ()
    distance: float = 0.0
    perspective: str = ""
    lens: float = 50.0
    camera_zoom: float = 0.0
    camera_offset: tuple = ()


@dataclass(frozen=True)
class FrozenSource:
    identity: str
    name: str
    media_kind: str
    path: str = ""
    image_identity: int = 0
    source_kind: str = ""


@dataclass(frozen=True)
class SelectionSnapshot:
    id: str
    payload: AssetDragPayload
    scene_identity: int
    view_layer: str
    sources: tuple[FrozenSource, ...] = ()
    viewport: FrozenViewport = FrozenViewport()
    issue: str = ""
    source_locations: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class ActionOption:
    id: str
    label: str
    enabled: bool = True
    reason: str = ""


@dataclass(frozen=True)
class ActionResult:
    action_id: str
    status: str
    paths: tuple[str, ...] = ()
    message: str = ""
    target_session_id: str = ""


def snapshot_options(snapshot: SelectionSnapshot) -> tuple[ActionOption, ...]:
    """No RNA, disk access, model discovery, or network on this draw-time path."""
    from ..gui.asset_drag_payload import iter_asset_payloads, iter_asset_leaves

    items = iter_asset_payloads(snapshot.payload)
    leaves = tuple(iter_asset_leaves(snapshot.payload))
    issue = snapshot.issue
    if not issue and any(item.source == "scene_empty" or item.model_structure == "empty"
                         for item in items):
        issue = "Empty objects have no image to capture"
    if not issue and leaves and all(item.source == "scene_empty" or item.model_structure == "empty"
                                   for item in leaves):
        issue = "Resource group contains no visible content for an image reference"
    # A point cloud in the scene is captured like a model; a splat file elsewhere has no view to capture.
    if not issue and any(item.media_kind not in {"image", "video", "model", "group"}
                         and not (item.media_kind == "splat" and item.scene_object) for item in leaves):
        issue = "This asset type cannot be captured as an image"
    capture = any(item.media_kind in {"video", "model", "group"} or item.source == "camera"
                  or (item.media_kind == "splat" and item.scene_object) for item in items)
    options = []
    if capture:
        only_video = all(item.media_kind == "video" for item in items)
        options.append(ActionOption("capture_image", "Save current frame" if only_video else "Capture current view",
                                    not issue, issue))
    options.extend((
        ActionOption("copy_image", "Copy image", not issue, issue),
        ActionOption("export_image", "Export image", not issue, issue),
        ActionOption("send_reference", "Send to image references", not issue, issue),
        ActionOption("send_genesis", "Attach to Agent Mode", not snapshot.issue, snapshot.issue),
    ))
    return tuple(options)
