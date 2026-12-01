"""One image workspace: stable actions, object tree, canvas and context properties."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal

from slimgui import imgui

from ...i18n import _T
from ..gui.app.style_scopes import popup_surface
from ..gui.asset_drag import asset_drag_source
from ..gui.asset_drag_payload import IMAGE_EDIT_DOCUMENT_SOURCE, AssetDragPayload
from ..gui.app.themes import get_theme
from ..gui.controls import Box, Button, IconButton, decorated_control_metrics
from ..gui.material_symbols import material_icon
from ..gui.paint import BoxStyle, draw_centered_icon, draw_ellipsized_text, stroke_layers
from ..gui.panel_resize import splitter_grip
from ..gui.tooltip import draw_item_tooltip
from .destinations import (
    GENERATION_DESTINATIONS, IMAGE_EDIT_DRAG_OWNER, SCENE_DESTINATION_ICON, SCENE_DESTINATION_LABEL,
)
from .document_elements import ElementInfo
from .editor_surface import image_editor_rail_height
from .target_writeback import APPLY_TARGET_KINDS, BLENDER_TARGET_KINDS
from .tool_options_bar import draw_tool_options_bar
from .workspace_layout import pack_action_rows, resolve_workspace_layout

# Undo/redo sit beside always-enabled actions; ImGui's default 0.6 disabled
# alpha made an unavailable step read as available.
_HISTORY_DISABLED_ALPHA = 0.28
# Menu rows with a leading icon: glyph and trailing gap as fractions of the row height.
_ROW_ICON = 0.5
_ROW_TRAILING = 0.4
# (action key, label, canvas transform) rows of the Image menu below its size actions.
_IMAGE_TRANSFORMS: tuple[tuple[str, str, dict[str, int | bool]], ...] = (
    ("rotate_left", "Rotate left 90°", {"rotation": -90}),
    ("rotate_right", "Rotate right 90°", {"rotation": 90}),
    ("flip_horizontal", "Mirror horizontal", {"flip_horizontal": True}),
    ("flip_vertical", "Mirror vertical", {"flip_vertical": True}),
)
# Targets the in-place "Apply to this object" review supports.
_PIXEL_TOOLS = ("pixel_brush", "adjust", "fill", "gradient", "shape")
_FILL_VARIANTS: dict[str, FillVariant] = {"gradient": "gradient", "shape": "shape"}
# Expanded open-images bar height, in UI units.
OPEN_IMAGES_MIN_HEIGHT = 96.0
OPEN_IMAGES_MAX_HEIGHT = 360.0

if TYPE_CHECKING:
    from .document import ImageCandidate, ImageDocument
    from .editor_ui import ImageEditModeUI
    from .pixel_tools_ui import FillVariant


def _button(editor: ImageEditModeUI, label: str, identifier: str, width: float,
            height: float, *, selected: bool = False) -> bool:
    return Button(editor._secondary_button_style(selected=selected), identifier).size(
        width, height,
    ).render(_T(label))


def _icon_row(editor: ImageEditModeUI, icon: str, label: str, identifier: str, width: float,
              height: float) -> bool:
    """A left-aligned menu row whose leading icon sits in a square of the row's height."""
    style = editor._secondary_button_style()
    clicked = Button(style, identifier).size(width, height).padding(
        height, 0.0, _ROW_TRAILING * height, 0.0).align(0.0).render(_T(label))
    lo = imgui.get_item_rect_min()
    tint = (style.label.pressed if imgui.is_item_active()
            else style.label.hovered if imgui.is_item_hovered() else style.label.normal)
    glyph = _ROW_ICON * height
    draw_centered_icon(imgui.get_window_draw_list(), lo, (lo[0] + height, lo[1] + height), icon,
                       (glyph, glyph), tint)
    return clicked


def _fitted_menu_width(labels: tuple[str, ...], margin: float) -> float:
    """Just wide enough for the longest translated label plus ``margin`` of row chrome."""
    text = max(imgui.calc_text_size(_T(label))[0] for label in labels)
    return text + margin + 2.0 * imgui.get_style().window_padding[0]


def _send_menu_width(height: float) -> float:
    """The Send To rows carry a leading icon square and a trailing gap."""
    labels = (SCENE_DESTINATION_LABEL, *(item[2] for item in GENERATION_DESTINATIONS))
    return _fitted_menu_width(labels, (1.0 + _ROW_TRAILING) * height)


def _image_menu_width(height: float) -> float:
    """Centred text rows keep a gap of ``_ROW_TRAILING`` row heights on each side."""
    labels = ("Image Size", "Canvas Size", *(item[1] for item in _IMAGE_TRANSFORMS))
    return _fitted_menu_width(labels, 2.0 * _ROW_TRAILING * height)


def _begin_menu(editor: ImageEditModeUI, identifier: str, width: float, anchor: str) -> bool:
    """A menu dropped below the action ``anchor`` names, aligned to its left edge."""
    button = editor.layout_rects.get("action:" + anchor)
    if button is not None:
        imgui.set_next_window_pos((button[0], button[1] + button[3] + imgui.get_style().item_spacing[1] * .5),
                                  imgui.Cond.ALWAYS)
    # Rounding and border are consumed by Begin, so the surface scope ends before the items draw.
    imgui.set_next_window_size((width, 0.0), imgui.Cond.ALWAYS)
    with popup_surface():
        return imgui.begin_popup(identifier)


def _commit_blocked(editor: ImageEditModeUI) -> bool:
    """A stroke, a pending pixel commit or an open preview must settle before the image leaves the editor."""
    return (editor._pixel_tools.gesture_active or editor._elements_panel.canvas_gesture_active
            or editor._pixel_tools.commit_pending or editor._preview_session is not None)


def _apply_available(document: ImageDocument | None) -> bool:
    return document is not None and document.target.kind in APPLY_TARGET_KINDS


def _draw_panel_toggle(editor: ImageEditModeUI, panel: Literal["layers", "properties"],
                       x: float, y: float, height: float) -> None:
    """Icon toggle of a side panel; selected while the user can see that panel."""
    visible = editor._layers_visible if panel == "layers" else editor._properties_visible
    imgui.set_cursor_screen_pos((x, y))
    clicked = IconButton(editor._selected_icon_style() if visible else editor._secondary_icon_style(),
                         "##WorkspaceAction" + panel).size(
        height, height,
    ).render(material_icon("image_edit_" + panel))
    editor._remember_item_rect("action:" + panel)
    draw_item_tooltip(editor.app, _T("Layers" if panel == "layers" else "Properties"),
                      hover_key="image-edit:toggle-" + panel)
    if not clicked:
        return
    # Toggle what the user actually sees. A narrow window hides one panel by
    # priority; clicking a hidden panel shows it (taking priority), clicking a
    # visible one hides it. One click, always.
    if panel == "layers":
        editor._show_layers = not visible
    else:
        editor._show_properties = not visible
    if not visible:
        editor._panel_priority = panel
    editor._save_workspace_preferences()


def draw_workspace_actions(editor: ImageEditModeUI, unit: float) -> None:
    origin = tuple(imgui.get_cursor_screen_pos())
    available = max(1.0, imgui.get_content_region_avail()[0])
    gap = imgui.get_style().item_spacing[0]
    height = max(30.0 * unit, decorated_control_metrics()[0])
    # The panel toggles, undo/redo and the view controls form one right-aligned
    # block on row 0. When it cannot share a row with an action, it takes its own rows above.
    view_width = editor.view_controls_width(unit, gap)
    right_block = height * 4.0 + gap * 4.0 + view_width
    first_row_available = available - right_block - gap
    block_inline = first_row_available >= 120.0 * unit
    block_rows = 0 if block_inline else editor.view_control_rows(unit, gap, available, height, leading_icons=4)
    actions_y = origin[1] + block_rows * (height + gap)
    document = editor.document
    actions = (("File", "file"), ("Image", "image"), ("Send To", "send"), ("Apply", "apply"))
    widths = tuple(min(available, imgui.calc_text_size(_T(label))[0] + 24.0 * unit)
                   for label, _ in actions)
    positions = pack_action_rows(widths, available, gap,
                                 first_row_available=first_row_available if block_inline else None)
    blocked = document is None or _commit_blocked(editor)
    for (label, action), width, (row, x) in zip(actions, widths, positions):
        imgui.set_cursor_screen_pos((origin[0] + x, actions_y + row * (height + gap)))
        disabled = action != "file" and blocked
        disabled = disabled or (action == "apply" and not _apply_available(document))
        imgui.begin_disabled(disabled)
        clicked = _button(editor, label, "##WorkspaceAction" + action, width, height)
        imgui.end_disabled()
        editor._remember_item_rect("action:" + action)
        if action == "apply":
            draw_item_tooltip(
                editor.app,
                _T("Replace the source image with this edit and close the editor")
                if _apply_available(document) else
                _T("Only images opened from a generated result, a reference or a Blender object can be applied"),
                hover_key="image-edit:apply",
            )
        if not clicked:
            continue
        if action == "file":
            imgui.open_popup("##WorkspaceFile")
        elif action == "image":
            imgui.open_popup("##WorkspaceImageMenu")
        elif action == "send":
            imgui.open_popup("##WorkspaceSendTo")
        elif action == "apply":
            editor._request_apply()

    right_x = origin[0] + (available - right_block if block_inline else 0.0)
    _draw_panel_toggle(editor, "layers", right_x, origin[1], height)
    _draw_panel_toggle(editor, "properties", right_x + height + gap, origin[1], height)
    undo_x = right_x + (height + gap) * 2.0
    redo_x = undo_x + height + gap
    icon_style = editor._secondary_icon_style()

    can_undo = (
        document.can_undo or editor._session_signature() != editor._saved_session_signature
        if document is not None else editor.session.can_undo
    )
    can_redo = (
        document.can_redo if document is not None else editor.session.can_redo
    )
    if editor._workspace_tool == "pen":
        work = editor._work_path_session()
        can_undo, can_redo = can_undo or work.can_undo, can_redo or work.can_redo
    can_undo = can_undo and editor._preview_session is None and not editor.canvas.wand_history_pending
    can_redo = can_redo and editor._preview_session is None and not editor.canvas.wand_history_pending

    imgui.push_style_var(imgui.StyleVar.DISABLED_ALPHA, _HISTORY_DISABLED_ALPHA)
    imgui.set_cursor_screen_pos((undo_x, origin[1]))
    imgui.begin_disabled(not can_undo)
    undo_clicked = IconButton(icon_style, "##WorkspaceUndo").size(
        height, height,
    ).render("material_symbols/undo")
    imgui.end_disabled()
    if undo_clicked:
        editor._request_history(redo=False)
    editor._remember_item_rect("toolbar:undo")
    draw_item_tooltip(editor.app, _T("Undo the last edit (Ctrl+Z)"), hover_key="image-edit:undo")

    imgui.set_cursor_screen_pos((redo_x, origin[1]))
    imgui.begin_disabled(not can_redo)
    redo_clicked = IconButton(icon_style, "##WorkspaceRedo").size(
        height, height,
    ).render("material_symbols/redo")
    imgui.end_disabled()
    imgui.pop_style_var()
    if redo_clicked:
        editor._request_history(redo=True)
    editor._remember_item_rect("toolbar:redo")
    draw_item_tooltip(editor.app, _T("Redo"), hover_key="image-edit:redo")
    editor.draw_view_controls(redo_x + height + gap, origin[1], height, gap, unit,
                              wrap_x=origin[0], right=origin[0] + available)
    _draw_file_menu(editor, unit, height)
    if _begin_menu(editor, "##WorkspaceImageMenu", _image_menu_width(height), "image"):
        imgui.begin_disabled(blocked)
        try:
            if _button(editor, "Image Size", "##WorkspaceImageSizeAction", -1.0, height):
                editor._open_image_size_dialog()
                imgui.close_current_popup()
            editor._remember_item_rect("action:image_size")
            if _button(editor, "Canvas Size", "##WorkspaceCanvasSizeAction", -1.0, height):
                editor._open_canvas_size_dialog()
                imgui.close_current_popup()
            editor._remember_item_rect("action:canvas_size")
            imgui.separator()
            for key, label, transform in _IMAGE_TRANSFORMS:
                if _button(editor, label, "##WorkspaceImage_" + key, -1.0, height):
                    editor._request_canvas_transform(**transform)
                    imgui.close_current_popup()
                editor._remember_item_rect("action:" + key)
        finally:
            imgui.end_disabled()
            imgui.end_popup()
    if _begin_menu(editor, "##WorkspaceSendTo", _send_menu_width(height), "send"):
        try:
            if document is not None:
                _draw_destination_actions(editor, document, height)
        finally:
            imgui.end_popup()
    if editor._show_target_review:
        imgui.open_popup("##WorkspaceTargetReview")
        editor._show_target_review = False
    if _begin_menu(editor, "##WorkspaceTargetReview", 280.0 * unit, "apply"):
        try:
            review = editor._target_review
            if document is not None and document.target.kind in BLENDER_TARGET_KINDS and review is not None:
                imgui.text_wrapped(_T("Target: {object} / {image}").format(
                    object=review.object_name, image=review.image_name))
                shared = set(review.shared_material_objects) | set(review.shared_image_objects) | set(review.shared_mesh_objects)
                if shared:
                    imgui.text_wrapped(_T("Also shared by: {objects}").format(objects=", ".join(sorted(shared))))
                imgui.text_wrapped(_T("Only the selected object's material slot will change."))
                if _button(editor, "Apply to this object", "##WorkspaceConfirmApply", -1.0, height):
                    editor._schedule_action("apply-image-target", editor._apply_target)
                    imgui.close_current_popup()
                editor._remember_item_rect("action:apply_target")
            elif document is not None and document.target.kind in BLENDER_TARGET_KINDS:
                imgui.text_wrapped(_T("Preparing target preview"))
        finally:
            imgui.end_popup()
    rows = block_rows + positions[-1][0] + 1
    imgui.set_cursor_screen_pos((origin[0], origin[1] + rows * (height + gap)))
    imgui.dummy((available, 0.0))


def _draw_file_menu(editor: ImageEditModeUI, unit: float, height: float) -> None:
    """Projects, a separate copy of the edit, and exports of the composite or its elements."""
    if not _begin_menu(editor, "##WorkspaceFile", 280.0 * unit, "file"):
        return
    try:
        imgui.begin_disabled(editor.training_offline)
        if _button(editor, "Open Project", "##WorkspaceActionopen", -1.0, height):
            editor._schedule_action("open-image-project", editor._open_project_picker)
            imgui.close_current_popup()
        imgui.end_disabled()
        editor._remember_item_rect("action:open")
        imgui.begin_disabled(editor.document is None or _commit_blocked(editor))
        try:
            if _button(editor, "Save Project", "##WorkspaceActionsave", -1.0, height):
                editor._schedule_action("save-image-project", lambda: editor._open_export_picker("project"))
                imgui.close_current_popup()
            editor._remember_item_rect("action:save")
            if _button(editor, "Save As", "##WorkspaceActionsave_as", -1.0, height):
                editor._schedule_action("save-image-as", editor._save_as)
                imgui.close_current_popup()
            editor._remember_item_rect("action:save_as")
            draw_item_tooltip(editor.app, _T("Keep this edit as a separate new image"),
                              hover_key="image-edit:save-as")
            imgui.separator()
            if _button(editor, "Composite PNG", "##WorkspaceExportComposite", -1.0, height):
                editor._schedule_action("export-composite", lambda: editor._open_export_picker("png"))
                imgui.close_current_popup()
            editor._remember_item_rect("action:export_png")
            if _button(editor, "Layered PSD", "##WorkspaceExportPsd", -1.0, height):
                editor._schedule_action("export-psd", lambda: editor._open_export_picker("psd"))
                imgui.close_current_popup()
            editor._remember_item_rect("action:export_psd")
            editor._elements_panel.draw_export_menu(editor.session, unit)
        finally:
            imgui.end_disabled()
        if editor._last_export_path:
            imgui.separator()
            if _button(editor, "Open Output Folder", "##WorkspaceOpenOutput", -1.0, height):
                editor._schedule_action("open-image-output", editor._open_output_folder)
                imgui.close_current_popup()
    finally:
        imgui.end_popup()


def _draw_destination_actions(editor: ImageEditModeUI, document: ImageDocument, height: float) -> None:
    """Send the composite onward: a board in the current view, or a generation panel's references."""
    if _icon_row(editor, SCENE_DESTINATION_ICON, SCENE_DESTINATION_LABEL, "##WorkspaceAddToScene", -1.0, height):
        editor._schedule_action("add-image-to-scene", lambda: editor._add_to_scene(document))
        imgui.close_current_popup()
    editor._remember_item_rect("action:add_to_scene")
    draw_item_tooltip(editor.app, _T("Place the image as a board in the current view"),
                      hover_key="image-edit:add-to-scene")
    for key, panel, label, icon, tip in GENERATION_DESTINATIONS:
        if _icon_row(editor, icon, label, "##WorkspaceSendTo_" + key, -1.0, height):
            editor._schedule_action("send-image-" + key,
                                    lambda target=panel: editor._send_to_generation(document, target))
            imgui.close_current_popup()
        editor._remember_item_rect("action:send_" + key)
        draw_item_tooltip(editor.app, _T(tip), hover_key="image-edit:send-" + key)


def _splitter(editor: ImageEditModeUI, rect: tuple[float, float, float, float],
              unit: float, *, left: bool) -> None:
    if rect[2] <= 0:
        return
    # No resting handle: the gap stays clear, and the accent hugs the panel's edge while dragging.
    active, released = splitter_grip("##WorkspaceLeftResize" if left else "##WorkspaceRightResize",
                                     rect, vertical=True, unit=unit, handle=False, edge=0.0 if left else 1.0)
    if active:
        delta = imgui.get_io().mouse_delta[0] / unit
        if left:
            editor._layers_width = min(400.0, max(180.0, editor._layers_width + delta))
        else:
            editor._properties_width = min(520.0, max(240.0, editor._properties_width - delta))
    if released:
        editor._save_workspace_preferences()


def _document_name(editor: ImageEditModeUI, document: ImageDocument) -> str:
    """A saved project shows its project file; otherwise the image it was opened from.

    A trailing ``*`` marks changes not yet saved to a project file.
    """
    name = Path(editor._project_paths.get(document.id) or document.source_path).name
    return name + "*" if document.id in editor._unsaved_document_ids() else name


def _open_images_height(editor: ImageEditModeUI, unit: float, available: float) -> float:
    """Height the open-images bar takes from the canvas column, splitter grip included."""
    padding = imgui.get_style().item_spacing[1]
    strip = decorated_control_metrics()[0] + 8.0 * unit + 2.0
    if editor._open_images_collapsed:
        return strip + padding
    grip = 8.0 * unit
    height = min(editor._open_images_height * unit, max(strip, available * 0.6))
    return grip + max(strip, height) + padding


def _draw_open_images(editor: ImageEditModeUI, unit: float, origin: tuple[float, float],
                      width: float, height: float) -> None:
    """Every open image, collapsible to file names and resizable from its top grip."""
    grip = 0.0 if editor._open_images_collapsed else 8.0 * unit
    if grip:
        # Same edge variant as the side columns: no resting pill, the accent hugs the bar's top border.
        active, released = splitter_grip("##WorkspaceOpenImagesResize", (*origin, width, grip),
                                         vertical=False, unit=unit, handle=False, edge=1.0)
        if active:
            delta = -imgui.get_io().mouse_delta[1] / unit
            editor._open_images_height = min(OPEN_IMAGES_MAX_HEIGHT,
                                             max(OPEN_IMAGES_MIN_HEIGHT, editor._open_images_height + delta))
        if released:
            editor._save_workspace_preferences()
        editor.layout_rects["open_images_grip"] = (*origin, width, grip)
    bar = (origin[0], origin[1] + grip, width, max(1.0, height - grip - imgui.get_style().item_spacing[1]))
    editor.layout_rects["open_images"] = bar
    theme = get_theme()
    imgui.set_cursor_screen_pos(bar[:2])
    imgui.push_style_color(imgui.Col.CHILD_BG, theme.palette.surface)
    imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, theme.radius.panel)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (4.0 * unit, 4.0 * unit))
    try:
        if imgui.begin_child("##WorkspaceOpenImages", bar[2:],
                             imgui.ChildFlags.BORDERS | imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING,
                             imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE):
            _draw_open_images_body(editor, unit)
        imgui.end_child()
    finally:
        imgui.pop_style_var(2)
        imgui.pop_style_color()


def _draw_open_images_body(editor: ImageEditModeUI, unit: float) -> None:
    control = decorated_control_metrics()[0]
    origin = tuple(imgui.get_cursor_screen_pos())
    available = tuple(imgui.get_content_region_avail())
    gap = imgui.get_style().item_spacing[0]
    collapsed = editor._open_images_collapsed
    imgui.set_cursor_screen_pos((origin[0] + available[0] - control, origin[1]))
    if IconButton(editor._secondary_icon_style(), "##OpenImagesCollapse").size(control, control).render(
            "material_symbols/expand_less" if collapsed else "material_symbols/expand_more"):
        editor._open_images_collapsed = not collapsed
        editor._save_workspace_preferences()
    editor._remember_item_rect("open_images:collapse")
    draw_item_tooltip(editor.app, _T("Expand" if collapsed else "Collapse"),
                      hover_key="image-edit:open-images-collapse")
    imgui.set_cursor_screen_pos(origin)
    strip = (max(1.0, available[0] - control - gap), available[1] if not collapsed else control)
    scrollbar = imgui.WindowFlags.NO_SCROLLBAR if collapsed else imgui.WindowFlags.HORIZONTAL_SCROLLBAR
    if imgui.begin_child("##OpenImagesStrip", strip, imgui.ChildFlags.NONE,
                         scrollbar | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE):
        # A vertical wheel scrolls the row of images sideways.
        wheel = imgui.get_io().mouse_wheel
        if wheel and imgui.is_window_hovered():
            imgui.set_scroll_x(imgui.get_scroll_x() - wheel * 48.0 * unit)
        if collapsed:
            _draw_open_image_names(editor, unit, control)
        else:
            _draw_open_image_tiles(editor, unit)
    imgui.end_child()


def _draw_open_image_names(editor: ImageEditModeUI, unit: float, height: float) -> None:
    """Collapsed: one file-name chip per image; the active image is selected."""
    gap = imgui.get_style().item_spacing[0]
    inset = 3.0 * unit
    close = max(1.0, height - 2.0 * inset)
    pad = 10.0 * unit
    # The font box carries CJK ascent above Latin caps, so file names centred by
    # their box sit low; trimming the bottom lifts their caps to the chip centre.
    lift = 0.25 * imgui.get_font_size()
    x, y = imgui.get_cursor_screen_pos()
    for document in editor.open_documents():
        name = _document_name(editor, document)
        selected = document is editor.document
        # The close mark sits inside the chip's right end; the label stops short of it.
        width = min(240.0 * unit, imgui.calc_text_size(name)[0] + pad + close + 2.0 * inset)
        imgui.set_cursor_screen_pos((x, y))
        imgui.set_next_item_allow_overlap()
        if Button(editor._secondary_button_style(selected=selected), "##OpenImageName" + document.id).size(
                width, height).padding(pad, 0.0, close + 2.0 * inset, lift).align(0.0, 0.5).render(name):
            _activate_document(editor, document)
        editor._remember_item_rect("open_image:" + document.id)
        imgui.set_cursor_screen_pos((x + width - inset - close, y + inset))
        if IconButton(editor._chip_close_icon_style(selected=selected), "##OpenImageNameClose" + document.id).size(
                close, close).render("material_symbols/close"):
            editor._close_document(document)
        draw_item_tooltip(editor.app, _T("Close"), hover_key="image-edit:open-image-close")
        editor._remember_item_rect("open_image_close:" + document.id)
        x += width + gap
    imgui.set_cursor_screen_pos((x, y))
    imgui.dummy((0.0, height))


def _draw_open_image_tiles(editor: ImageEditModeUI, unit: float) -> None:
    """Expanded: image previews with their names, then results still arriving or to review."""
    gap = imgui.get_style().item_spacing[0]
    line = imgui.get_text_line_height() + 4.0 * unit
    x, y = imgui.get_cursor_screen_pos()
    scrollbar = imgui.get_style().scrollbar_size
    thumb = max(24.0 * unit, imgui.get_content_region_avail()[1] - line - scrollbar - 2.0 * unit)
    current = editor.document
    for document in editor.open_documents():
        frame = document.state.frame
        width = _tile_width(frame.width, frame.height, thumb)
        imgui.set_cursor_screen_pos((x, y))
        selected = document is current and editor._preview_session is None
        if editor._draw_candidate_thumbnail(document.current_path, frame, width, thumb,
                                            "open" + document.id, selected=selected):
            _activate_document(editor, document)
        name = _document_name(editor, document)
        # The composite is written on press, so dropping into the scene or a reference list gets the edited image.
        asset_drag_source(
            editor.app, None,
            editor._thumbnail_tex_id("open" + document.id, document.current_path.as_posix()),
            payload_factory=lambda item=document, label=name: AssetDragPayload(
                "image", str(editor._composite_output(item)), label=label.rstrip(" *"),
                source=IMAGE_EDIT_DOCUMENT_SOURCE),
            source_owner=IMAGE_EDIT_DRAG_OWNER, source_key="image-edit:" + document.id,
        )
        editor._remember_item_rect("open_image:" + document.id)
        _draw_tile_caption(editor, (x, y + thumb), width, line, name,
                           "##OpenImageClose" + document.id, lambda item=document: editor._close_document(item))
        x += width + gap
    for document in editor.open_documents():
        for submission in document.submissions:
            # Other images only show work in flight; finished outcomes belong to the active image.
            if submission.status != "pending" and (document is not current or submission.status == "ready"):
                continue
            width = _tile_width(document.state.frame.width, document.state.frame.height, thumb)
            imgui.set_cursor_screen_pos((x, y))
            editor._draw_pending_tile(submission, width, thumb, unit)
            caption = (x + 2.0 * unit, y + thumb, x + width, y + thumb + line)
            draw_ellipsized_text(imgui.get_window_draw_list(), caption[:2], caption[2:],
                                 _document_name(editor, document), get_theme().palette.text_disabled)
            x += width + gap
    if current is not None:
        for candidate in reversed(current.candidates):
            if candidate.status in ("ready", "stale"):
                width = _tile_width(candidate.frame.width, candidate.frame.height, thumb)
                _draw_candidate_tile(editor, candidate, (x, y), width, thumb, line)
                x += width + gap
    imgui.set_cursor_screen_pos((x, y))
    imgui.dummy((0.0, thumb + line))


def _draw_candidate_tile(editor: ImageEditModeUI, candidate: ImageCandidate, pos: tuple[float, float],
                         width: float, height: float, line: float) -> None:
    """A result waiting for review: click opens a generated result as its own image.

    A background repair has no image of its own, so its click shows it on the canvas,
    where Properties accepts it. Outdated repairs stay viewable; only accepting them is refused.
    """
    document = editor.document
    if document is None:
        return
    previewing = editor._preview_candidate_id == candidate.id
    imgui.set_cursor_screen_pos(pos)
    clicked = editor._draw_candidate_thumbnail(document.candidate_path(candidate.id), candidate.frame,
                                               width, height, candidate.id, selected=previewing)
    editor._remember_item_rect("candidate:" + candidate.id)
    opens_project = candidate.kind != "background_repair"
    if clicked and opens_project:
        editor._open_candidate_project(candidate.id)
    elif clicked:
        editor._schedule_action("preview-image-result",
                                lambda ident=candidate.id: editor._toggle_candidate_preview(ident))
    if opens_project:
        tooltip = _T("Open result as its own image")
    else:
        tooltip = _T("Return to current" if previewing else "View result on canvas")
    if not opens_project and not document.candidate_is_current(candidate):
        tooltip += "\n" + _T("Outdated result; the document changed after submission")
    draw_item_tooltip(editor.app, tooltip, hover_key="image-edit:candidate-tile")
    _draw_tile_caption(editor, (pos[0], pos[1] + height), width, line, _T(candidate.label),
                       "##CandidateTileDiscard" + candidate.id,
                       lambda: editor._schedule_action(
                           "discard-image-result", lambda ident=candidate.id: editor._reject_candidate(ident)))


def _tile_width(image_width: int, image_height: int, height: float) -> float:
    aspect = max(image_width, 1) / max(image_height, 1)
    return min(height * 1.8, max(height * 0.6, height * aspect))


def _draw_tile_caption(editor: ImageEditModeUI, pos: tuple[float, float], width: float, height: float,
                       text: str, close_id: str, on_close: Callable[[], None]) -> None:
    lo = (pos[0] + 2.0, pos[1])
    hi = (pos[0] + width - height, pos[1] + height)
    if draw_ellipsized_text(imgui.get_window_draw_list(), lo, hi, text, get_theme().palette.text):
        imgui.set_cursor_screen_pos(lo)
        imgui.invisible_button(close_id + "Name", (max(1.0, hi[0] - lo[0]), height))
        draw_item_tooltip(editor.app, text, hover_key="image-edit:open-image-name")
    imgui.set_cursor_screen_pos((pos[0] + width - height, pos[1]))
    _draw_close_button(editor, close_id, height, on_close)


def _draw_close_button(editor: ImageEditModeUI, identifier: str, size: float,
                       on_close: Callable[[], None]) -> None:
    if IconButton(editor._secondary_icon_style(), identifier).size(size, size).render("material_symbols/close"):
        on_close()
    draw_item_tooltip(editor.app, _T("Close"), hover_key="image-edit:open-image-close")


def _activate_document(editor: ImageEditModeUI, document: ImageDocument) -> None:
    """Clicking the active image while a result is previewed returns the canvas to it."""
    if document is not editor.document:
        editor._switch_document(document)
    elif editor._preview_session is not None:
        editor._schedule_action("leave-image-preview", editor._leave_candidate_preview)


def _panel(editor: ImageEditModeUI, ident: str, rect: tuple[float, float, float, float],
           draw: Callable[[], None], window_flags: imgui.WindowFlags = imgui.WindowFlags.NONE) -> None:
    if rect[2] <= 0:
        return
    imgui.set_cursor_screen_pos(rect[:2])
    theme = get_theme()
    imgui.push_style_color(imgui.Col.CHILD_BG, theme.palette.surface)
    imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, theme.radius.panel)
    try:
        visible = imgui.begin_child(ident, rect[2:], imgui.ChildFlags.BORDERS | imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING,
                                    window_flags)
        try:
            if visible:
                draw()
        finally:
            # A failing inspector must still close its child; otherwise ImGui
            # reports "Must call EndChild() and not End()" for the whole window.
            imgui.end_child()
    finally:
        imgui.pop_style_var()
        imgui.pop_style_color()


def _draw_tree(editor: ImageEditModeUI, unit: float) -> None:
    imgui.begin_disabled(editor._preview_session is not None)
    imgui.text(_T("Layers"))
    panel = editor._elements_panel
    before = (panel.selected_element_id, panel.edit_target)
    panel.draw_layer_tree(editor.session, unit)
    if before != (panel.selected_element_id, panel.edit_target):
        tool = ("pixel_brush" if panel.edit_target == "mask" else
                editor._workspace_tool if editor._workspace_tool in (*_PIXEL_TOOLS, "text")
                else "transform")
        editor._select_workspace_tool(tool)
    imgui.separator()
    imgui.text(_T("AI Modification List"))
    height = decorated_control_metrics()[0]
    width = max(1.0, imgui.get_content_region_avail()[0])
    gap = imgui.get_style().item_spacing[1]
    editor._expand_active_ai_region(editor.session.active_layer if editor._workspace_tool == "ai" else None)
    for layer in tuple(editor.session.layers):
        start = tuple(imgui.get_cursor_screen_pos())
        active = editor.session.active_layer is layer and editor._workspace_tool == "ai"
        editor._draw_layer_header(layer, active, height, unit, width)
        editor.layout_rects[f"layer_row:{layer.id}"] = (*start, width, height)
        imgui.set_cursor_screen_pos((start[0], start[1] + height + gap))
        if layer.id in editor._expanded_ai_regions:
            editor._draw_ai_region_details(layer, width, unit)
    imgui.begin_disabled(len(editor.session.layers) >= 128)
    if _button(editor, "New Region", "##ImageEditNewLayer", width, height):
        created = editor._request_new_layer()
        if created is not None:
            editor._expanded_ai_regions.add(created.id)
        editor._select_workspace_tool("ai")
    editor._remember_item_rect("new_layer")
    imgui.end_disabled()
    imgui.end_disabled()


def _selected_element(editor: ImageEditModeUI) -> ElementInfo | None:
    identifier = editor._elements_panel.selected_element_id
    elements = editor._elements_panel.document_elements() if identifier else None
    if elements is None:
        return None
    return next((info for info in elements.elements() if info.id == identifier), None)


def _draw_layer_inspector(editor: ImageEditModeUI, info: ElementInfo | None, unit: float) -> bool:
    """Edit the selected text or shape layer in place, whatever the tool; False for other layers."""
    if info is None:
        return False
    if info.text_spec:
        editor.draw_text_layer_inspector(info, unit)
        return True
    elements = editor._elements_panel.document_elements() if info.shape_spec else None
    if elements is None:
        return False
    editor._pixel_tools.draw_shape_inspector(info, elements, unit)
    return True


def _draw_properties(editor: ImageEditModeUI, unit: float) -> None:
    imgui.text(_T("Properties"))
    if editor._preview_session is not None:
        imgui.text_wrapped(_T("Previewing a result"))
        if _button(editor, "Return to current", "##WorkspaceReturn", -1.0, decorated_control_metrics()[0]):
            editor._schedule_action("leave-image-preview", editor._leave_candidate_preview)
        editor._draw_candidate_review(unit)
        return
    tool = editor._workspace_tool
    if tool in ("transform", "slices"):
        if tool == "transform" and _draw_layer_inspector(editor, _selected_element(editor), unit):
            imgui.separator()
        editor._elements_panel.draw_properties(editor.session, unit)
        if tool == "transform":
            editor._draw_path_mask_actions(unit)
    elif tool == "pen":
        if editor.pen_edits_vector_layer():
            imgui.text_wrapped(_T("Edit the selected vector layer's path; each change re-renders the layer."))
        else:
            imgui.text_wrapped(_T("Draw a path, then make a selection from it or rasterize it into a new layer."))
        imgui.begin_disabled(not editor._work_path_drawable() or editor._pixel_tools.commit_pending
                             or editor.pen_edits_vector_layer())
        try:
            if _button(editor, "Add Vector Layer", "##WorkspaceAddVectorLayer", -1.0,
                       decorated_control_metrics()[0]):
                editor._schedule_action("add-vector-layer", editor._add_work_path_vector_layer)
        finally:
            imgui.end_disabled()
        draw_item_tooltip(editor.app, _T("Save the path as an editable vector layer with fill and stroke"),
                          hover_key="image-edit:add-vector-layer")
        selected = _selected_element(editor)
        if selected is not None and selected.shape_spec:
            imgui.separator()
            _draw_layer_inspector(editor, selected, unit)
    elif tool == "wand":
        imgui.text_wrapped(_T("Click the image to select similar colors."))
    elif tool == "ai":
        if editor.ai_scope == "whole":
            editor._draw_whole_image_options(unit)
        else:
            imgui.text_wrapped(_T("The AI edit is limited to the included regions in the AI modification list."))
            editor.draw_feather_properties()
        editor._draw_global_description(unit)
        editor._draw_reference_section(unit)
        editor._draw_model_selector()
        editor._draw_footer(unit)
    elif tool in _PIXEL_TOOLS:
        if not _draw_layer_inspector(editor, _selected_element(editor), unit):
            editor._elements_panel.draw_properties(editor.session, unit)
        imgui.separator()
        editor._draw_pixel_properties(unit)
    elif tool == "crop":
        editor._draw_crop_properties(unit)
    elif tool == "text":
        editor._draw_text_properties(unit)
    if editor.canvas.wand_history_pending:
        editor._draw_wand_recovery_status(unit)
    if editor.document is not None:
        imgui.spacing()
        imgui.text_disabled(f"{editor.document.state.frame.width} × {editor.document.state.frame.height}")
        # Every tool offers the AI actions, right under the document size.
        imgui.separator()
        _draw_ai_edit_section(editor, unit)


def _draw_ai_edit_section(editor: ImageEditModeUI, unit: float) -> None:
    """One titled box for the cloud and on-device actions; details live in their tooltips."""
    if editor.training_offline:
        return
    imgui.text(_T("AI Editing"))
    theme = get_theme()
    box = Box(BoxStyle(theme.radius.card, fill=theme.palette.surface_raised,
                       strokes=stroke_layers(theme.controls.window.stroke)),
              "##ImageEditAIEditBox").size(-1.0, 0.0).push()
    try:
        editor._draw_matting_action(unit)
        editor._local_ai.draw(unit)
    finally:
        box.pop()


def _draw_inspector(editor: ImageEditModeUI, unit: float) -> None:
    """Properties scroll in a body child; the local AI progress card is pinned below it.

    The body child is always submitted so its ID and scroll position stay stable
    when the footer appears or disappears.
    """
    footer = editor._local_ai.footer_height(unit)
    spacing = imgui.get_style().item_spacing[1]
    body = max(1.0, imgui.get_content_region_avail()[1] - (footer + spacing if footer > 0.0 else 0.0))
    if imgui.begin_child("##ImageEditPanelBody", (0.0, body), imgui.ChildFlags.NONE):
        _draw_properties(editor, unit)
    imgui.end_child()
    if footer > 0.0:
        editor._local_ai.draw_footer(unit)


def draw_workspace(editor: ImageEditModeUI, unit: float) -> None:
    editor.edit_tool = {"pen": "pen", "ai": "brush"}.get(editor._workspace_tool, "view")
    origin = tuple(imgui.get_cursor_screen_pos())
    size = tuple(imgui.get_content_region_avail())
    bar_height = draw_tool_options_bar(editor, origin, size[0], unit) + imgui.get_style().item_spacing[1]
    origin = (origin[0], origin[1] + bar_height)
    size = (size[0], max(1.0, size[1] - bar_height))
    layout = resolve_workspace_layout(origin, size, unit,
        layers_width=editor._layers_width, inspector_width=editor._properties_width,
        show_layers=editor._show_layers, show_properties=editor._show_properties,
        priority=editor._panel_priority)
    # Remember what was actually shown; the action row reads it next frame.
    editor._layers_visible = layout.layers[2] > 0
    editor._properties_visible = layout.inspector[2] > 0
    editor.layout_rects.update(layers=layout.layers, canvas=layout.canvas, sidebar=layout.inspector,
                              inspector=layout.inspector, inspector_splitter=layout.right_splitter)
    _splitter(editor, layout.left_splitter, unit, left=True)
    _splitter(editor, layout.right_splitter, unit, left=False)
    imgui.set_cursor_screen_pos(layout.canvas[:2])
    if imgui.begin_child("##ImageEditCanvasColumn", layout.canvas[2:], imgui.ChildFlags.NONE,
                         imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE):
        # The rail aligns to the canvas column's leading edge.
        editor.layout_rects["toolbar_top"] = (*layout.canvas[:2], layout.canvas[2], 0.0)
        tool_y = imgui.get_cursor_screen_pos()[1]
        column = tuple(imgui.get_content_region_avail())
        reserve = _open_images_height(editor, unit, column[1])
        canvas_height = max(1.0, column[1] - reserve)
        if imgui.begin_child("##ImageEditCanvasHost", (0.0, canvas_height), imgui.ChildFlags.NONE,
                             imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE):
            display = editor.session if editor._compare_current else editor._preview_session or editor.session
            panel = editor._elements_panel
            editor.canvas.tool = editor.edit_tool if editor._preview_session is None else "view"
            # The pen edits a work path that never reaches the AI regions or their checkpoints.
            editor.sync_vector_link()
            work_path = editor._work_path_session() if editor._workspace_tool == "pen" else None
            editor.canvas.draw(editor.app, display,
                brush_radius=editor.brush.normalized_radius((editor.session.image_width, editor.session.image_height)),
                brush_strength=editor.brush.strength,
                brush_hardness=editor.brush.hardness, brush_smoothing=editor.brush,
                request_new_layer=editor._request_gesture_layer if work_path is None else editor._work_path_layer,
                set_brush_radius=editor._set_brush_radius, set_brush_hardness=editor._set_brush_hardness,
                undo=lambda: editor._request_history(redo=False), redo=lambda: editor._request_history(redo=True),
                before_gesture=(lambda: editor._checkpoint_session(force=True)) if work_path is None else None,
                after_gesture=(lambda: editor._checkpoint_session(force=True)) if work_path is None else None,
                path_session=work_path,
                workspace=panel if editor._preview_session is None else None)
            rulers = editor._rulers
            if editor.document is not None:
                rulers.sync_document(editor.document.id)
            snap = rulers.snapper((editor.session.image_width, editor.session.image_height), editor.canvas.zoom)
            if editor._preview_session is None and editor._workspace_tool in _PIXEL_TOOLS:
                editor._pixel_tools.draw_canvas(editor.app, editor.canvas, editor.session,
                    mode=editor._pixel_mode(), variant=_FILL_VARIANTS.get(editor._workspace_tool, "bucket"),
                    snap=snap)
            elif editor._preview_session is None and editor._workspace_tool == "crop":
                editor._draw_crop_canvas(editor.canvas, editor.session, snap)
            elif editor._preview_session is None and editor._workspace_tool == "text":
                editor._draw_text_canvas(editor.canvas, editor.session)
            frame = editor.selection_frame()
            if frame is not None and editor.document is not None:
                editor._selection_tool.sync_document(editor.document.id)
                if editor._preview_session is None and editor._workspace_tool in ("marquee", "lasso"):
                    editor._selection_tool.draw_canvas(editor.canvas, editor.session, frame,
                                                       "marquee" if editor._workspace_tool == "marquee" else "lasso",
                                                       snap, editor._request_object_selection)
                elif editor._preview_session is None and editor._workspace_tool == "wand":
                    editor._selection_tool.draw_wand_canvas(editor.canvas, editor.session, frame,
                                                            editor._request_wand_selection)
                editor._selection_tool.draw_ants(editor.canvas, editor.session, frame)
            editor.take_text_edit_request()
            viewport = editor.canvas._viewport
            if viewport is not None:
                rulers.draw(viewport, editor.canvas.pan, editor.canvas.zoom, unit)
            editor.draw_canvas_context_menu()
        imgui.end_child()
        _draw_open_images(editor, unit, tuple(imgui.get_cursor_screen_pos()), column[0], reserve)
        # The rail sits inside the rulers so it never covers their ticks.
        ruler = editor._rulers.ruler_size(unit)
        imgui.set_cursor_screen_pos((layout.canvas[0] + ruler + 6.0 * unit, tool_y + ruler + 6.0 * unit))
        rail_width = 44.0 * unit
        # The rail surface ends one inset below its last tool instead of running down the canvas.
        rail_height = min(image_editor_rail_height(unit, rail_width, len(editor.rail_tools())),
                          canvas_height - ruler - 12.0 * unit)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, get_theme().radius.panel)
        try:
            if imgui.begin_child("##WorkspaceTools", (rail_width, max(1.0, rail_height)),
                                 imgui.ChildFlags.NONE, imgui.WindowFlags.NO_SCROLLBAR):
                editor._draw_toolbar_rail(unit)
            imgui.end_child()
        finally:
            imgui.pop_style_var(2)
    imgui.end_child()
    _panel(editor, "##WorkspaceLayers", layout.layers, lambda: _draw_tree(editor, unit))
    _panel(editor, "##ImageEditPanel", layout.inspector, lambda: _draw_inspector(editor, unit),
           imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
