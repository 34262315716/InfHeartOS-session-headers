"""Send a finished image onward: a board facing the 3D view, or a generation panel's references."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import bpy

from ...i18n import _T
from ...utils.image_plane import face_board_to_view, import_image_as_plane
from ..core.asset_list import MediaType
from ..descriptors.base import PropertyType
from ..panels.types import AIStudioPanelType

if TYPE_CHECKING:
    from ..descriptors.base import WidgetDescriptor
    from ..panels.app import AIStudio

# (action key, panel, label, icon, tooltip) in the order the Send To menu lists them.
GENERATION_DESTINATIONS: tuple[tuple[str, AIStudioPanelType, str, str, str], ...] = (
    ("image_generation", AIStudioPanelType.IMAGE_GENERATION, "Image Reference", "material_symbols/image",
     "Add the image to the Image Generation references"),
    ("video_generation", AIStudioPanelType.VIDEO_GENERATION, "Video Reference", "material_symbols/movie",
     "Add the image to the Video Generation references"),
    ("model_generation", AIStudioPanelType.MODEL_GENERATION, "3D Reference", "material_symbols/deployed_code",
     "Add the image to the 3D Generation references"),
)
SCENE_DESTINATION_LABEL = "Scene Board"
SCENE_DESTINATION_ICON = "material_symbols/view_in_ar"
# Owner of drags from the open-images strip; the editor steps aside so the scene behind it takes the drop.
IMAGE_EDIT_DRAG_OWNER = "image-edit:open-images"


def _view3d(window: bpy.types.Window) -> tuple[bpy.types.Area, bpy.types.Region, bpy.types.RegionView3D] | None:
    """The largest 3D View of the Studio's window; that is the view the user is looking through."""
    best = None
    for area in window.screen.areas:
        if area.type != "VIEW_3D":
            continue
        region = next((item for item in area.regions if item.type == "WINDOW"), None)
        if region is None or area.spaces.active.region_3d is None:
            continue
        if best is None or area.width * area.height > best[0].width * best[0].height:
            best = (area, region, area.spaces.active.region_3d)
    return best


def add_image_board_to_view(window: bpy.types.Window, path: Path, name: str) -> bpy.types.Object:
    """Import the image as a board centred in the current view, facing the viewer."""
    view = _view3d(window)
    if view is None:
        raise RuntimeError("No 3D View is available")
    area, region, region_3d = view
    with bpy.context.temp_override(window=window, area=area, region=region):
        obj = import_image_as_plane(bpy.context, str(path), display_name=name)
    if obj is None:
        raise RuntimeError("Failed to import asset")
    face_board_to_view(obj, region_3d.view_rotation, region_3d.view_distance, region_3d.view_location)
    return obj


def _image_reference_widget(app: AIStudio) -> WidgetDescriptor | None:
    candidates = [
        widget for widget in app.client_wrapper._iter_current_widgets()
        if widget.ptype == PropertyType.IMAGE_LIST
        or (widget.ptype == PropertyType.MEDIA_LIST and MediaType.IMAGE in widget.accepted_media_types)
    ]
    return next((widget for widget in candidates if widget.is_visible()), candidates[0] if candidates else None)


def send_image_to_generation(app: AIStudio, path: Path, panel: AIStudioPanelType) -> bool:
    """Open the panel on a usable model and add the image to its references; nothing is submitted.

    Returns whether the image is now among the references.
    """
    available = app.get_available_models(panel.value)
    if not available:
        app.push_error_message(_T("No generation model available"))
        return False
    app.select_active_panel(panel)
    model = app.client.current_model_name or app.session.active_client
    app.clear_active_category()
    app.select_active_client(model if model in available else available[0])
    widget = _image_reference_widget(app)
    references = widget.value if widget is not None else None
    if references is None:
        app.push_error_message(_T("Current model has no image reference list"))
        return False
    if not widget.is_visible():
        # A reference list hidden behind a mode switch becomes reachable by selecting that mode.
        for key, expected in (widget.visible_when or {}).items():
            app.client.set_value(key, expected[0] if isinstance(expected, list) else expected)
    image_path = str(path)
    if image_path in references:
        app.push_warning_message(_T("Image already in generation references"))
        return True
    if not references.can_add(MediaType.IMAGE, limit=widget.widget_def.get("limit"),
                              type_limits=widget.widget_def.get("type_limits")):
        app.push_error_message(_T("Image reference limit reached"))
        return False
    if widget.ptype == PropertyType.MEDIA_LIST:
        references.add(image_path, media_type=MediaType.IMAGE)
    else:
        references.add(image_path)
    app.client.persist_state()
    app.push_success_message(_T("Image added to generation references"))
    return True
