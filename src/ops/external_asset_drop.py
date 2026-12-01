"""Route native file drops through the active Studio's ordinary asset targets."""

from pathlib import Path
from time import monotonic
from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..studio.panels.app import AIStudio

import bpy

from ..i18n import OPS_TCTX, _T, PROP_TCTX
from ..logger import logger
from ..studio.gui.asset_drag_payload import AssetDragPayload, bundle_asset_payloads, group_asset_payloads, iter_asset_payloads


_FILE_KINDS = {
    **dict.fromkeys((".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".exr", ".hdr"), "image"),
    **dict.fromkeys((".mp4", ".mov", ".webm", ".mkv", ".avi"), "video"),
    **dict.fromkeys((".mp3", ".wav", ".flac", ".ogg"), "audio"),
    **dict.fromkeys((".glb", ".gltf", ".fbx", ".obj", ".stl", ".ply", ".usd", ".usda", ".usdc", ".usdz", ".abc", ".dae", ".3ds"), "model"),
    ".blend": "model",
    ".basgroup": "group",
}
_DROP_ANCHOR_TTL = 60.0


def _rna_pointer(value):
    try:
        return int(value.as_pointer())
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        return 0


def _anchor_matches(anchor, context) -> bool:
    """Whether a recorded OS drop belongs to this window and area and is still fresh."""
    try:
        window_key, area_key, _position, created_at = anchor[:4]
        return bool(
            window_key and area_key
            and window_key == _rna_pointer(getattr(context, "window", None))
            and area_key == _rna_pointer(getattr(context, "area", None))
            and 0.0 <= monotonic() - created_at <= _DROP_ANCHOR_TTL
        )
    except (IndexError, TypeError, ValueError):
        return False


def drop_alt(app, context, event) -> bool:
    """Whether Alt was held at the original OS drop (replace the object under the pointer)."""
    anchor = getattr(app, "_native_asset_drop_anchor", None)
    if anchor is not None and len(anchor) > 5 and _anchor_matches(anchor, context):
        return bool(anchor[5])
    return bool(getattr(event, "alt", False))


def _take_drop_position(app, context, event, *, with_shift=False):
    """Consume the original OS drop point before a native chooser moved it."""
    anchor = getattr(app, "_native_asset_drop_anchor", None)
    if app is not None:
        app._native_asset_drop_anchor = None
    if anchor is not None:
        try:
            position = anchor[2]
            if _anchor_matches(anchor, context):
                point = (int(position[0]), int(position[1]))
                shift = bool(anchor[4]) if len(anchor) > 4 else bool(getattr(event, "shift", False))
                return (point, shift) if with_shift else point
        except (IndexError, TypeError, ValueError):
            # A pending event can outlive an add-on reload or a replaced host.
            pass
    point = (int(event.mouse_x), int(event.mouse_y))
    return (point, bool(getattr(event, "shift", False))) if with_shift else point


def external_file_payload(paths):
    """Preflight the entire OS selection before queuing any mutation."""
    items = []
    for value in paths:
        path = Path(value).expanduser().resolve(strict=True)
        kind = _FILE_KINDS.get(path.suffix.lower())
        if kind is None or not path.is_file():
            raise ValueError(_T("Unsupported files: {names}").format(names=path.name))
        items.append(AssetDragPayload(
            media_kind=kind, path=str(path), label=path.name, source="external_file",
        ))
    payload = bundle_asset_payloads(items)
    if payload is None:
        raise ValueError("No files were dropped")
    return payload


def _drop_app(context):
    from ..studio.panels.app import AIStudio

    if (
        context.area is None or context.area.type != "VIEW_3D"
        or context.region is None or context.region.type != "WINDOW"
    ):
        return None
    app = AIStudio.resolve_for_context(context)
    return app if (app is not None and app.interface_visible
                   and not app.should_exit() and not app.is_closed()) else None


def _library_at(app: "AIStudio", point: tuple[int, int]) -> bool:
    region = app.context.region
    scale = max(float(app.screen_scale), 1e-6)
    x = (point[0] - region.x) / scale
    y = app.screen_height - (point[1] - region.y) / scale
    windows = (app.settings_panel._history_window, app.__dict__.get("_reference_library_window"))
    return any(window is not None and window.visible and window.rect is not None
               and window.rect[0] <= x < window.rect[0] + window.rect[2]
               and window.rect[1] <= y < window.rect[1] + window.rect[3] for window in windows)


class BAS_OT_drop_external_assets(bpy.types.Operator):
    bl_idname = "bas.drop_external_assets"
    bl_label = "Import into InfHeartOS"
    bl_description = "Drop files into the asset library, scene, references, or Agent Mode attachments"
    bl_translation_context = OPS_TCTX
    bl_options = {"INTERNAL"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH", options={"HIDDEN", "SKIP_SAVE"})
    directory: bpy.props.StringProperty(subtype="DIR_PATH", options={"HIDDEN", "SKIP_SAVE"})
    files: bpy.props.CollectionProperty(type=bpy.types.OperatorFileListElement, options={"HIDDEN", "SKIP_SAVE"})
    mouse_position: bpy.props.IntVectorProperty(size=2, options={"HIDDEN", "SKIP_SAVE"})
    as_group: bpy.props.BoolProperty(name="As resource group", default=False, options={"SKIP_SAVE"}, translation_context=PROP_TCTX)
    replace: bpy.props.BoolProperty(name="Replace", default=False, options={"HIDDEN", "SKIP_SAVE"}, translation_context=PROP_TCTX)

    @classmethod
    def poll(cls, context):
        return _drop_app(context) is not None

    def invoke(self, context, event):
        app = _drop_app(context)
        self.replace = drop_alt(app, context, event)
        self.mouse_position, self.as_group = _take_drop_position(app, context, event, with_shift=True)
        return self.execute(context)

    def execute(self, context):
        from ..studio.gui.asset_drag import get_asset_drag

        app = _drop_app(context)
        if app is None:
            return {"CANCELLED"}
        try:
            paths = [str(Path(self.directory) / item.name) for item in self.files]
            if not paths and self.filepath:
                paths = [self.filepath]
            library = _library_at(app, tuple(self.mouse_position))
            if library:
                supported = [path for path in paths if Path(path).suffix.lower() in _FILE_KINDS]
                skipped = [Path(path).name for path in paths if path not in supported and Path(path).suffix.lower() not in {".bin", ".mtl"}]
                if skipped:
                    app.push_error_message(_T("Skipped unsupported files: {names}").format(names=", ".join(skipped)))
                paths = supported
            payload = external_file_payload(paths)
            if library:
                items = [replace(item, source_list_id="asset-library:external-drop") for item in iter_asset_payloads(payload)]
                payload = bundle_asset_payloads(items)
            if self.as_group and not library:
                payload = group_asset_payloads(iter_asset_payloads(payload)) or payload
            if not get_asset_drag(app).commit_at_window_position(payload, tuple(self.mouse_position),
                                                                 replace=self.replace):
                raise ValueError("Another asset drag is in progress")
        except Exception as error:
            logger.exception("External asset drop failed")
            self.report({"ERROR"}, _T("External asset drop failed") + ": " + _T(str(error)))
            return {"CANCELLED"}
        return {"FINISHED"}


class BAS_FH_external_assets(bpy.types.FileHandler):
    bl_idname = "BAS_FH_external_assets"
    bl_label = "Import into InfHeartOS"
    bl_import_operator = BAS_OT_drop_external_assets.bl_idname
    # Blend files retain Blender's native Open / Append / Link behavior.
    bl_file_extensions = ";".join(_FILE_KINDS)

    @classmethod
    def poll_drop(cls, context):
        return _drop_app(context) is not None


classes = (BAS_OT_drop_external_assets, BAS_FH_external_assets)
