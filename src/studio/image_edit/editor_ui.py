"""Exclusive, themed AI image-edit viewport window.

The editor uses the same themed controls as the generation panel. Canvas
painting and edit-request construction remain in their own modules; this
module owns only lifecycle and immediate-mode layout.
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
import os
from pathlib import Path
from shutil import copytree, rmtree
from tempfile import TemporaryDirectory
from time import monotonic
from typing import TYPE_CHECKING, Callable, Literal
from uuid import uuid4

import bpy
import numpy as np
from slimgui import imgui

from ...i18n import _T
from ...logger import logger
from ...utils import get_pref, get_temp_folder
from ...utils.clipboard import read_clipboard, save_clipboard_image
from ...utils.image_processor import ImageProcessor
from ..account import Account
from ..account.task_query import TaskQuery
from ..inbox.milestones import capture_owner, record_milestone
from ..assets.paths import app_data_dir
from ..config.model_registry import ModelRegistry
from ..core.common import GenerationType
from ..core.exception import TranslatableExceptionMixin
from ..component.asset_picker import AssetPicker
from ..component.reference_image_strip import draw_reference_box, draw_reference_tools
from ..descriptors.asset_list import _calc_asset_grid, hover_preview_allowed, reference_cell_label
from ..descriptors.images import AppHelperDraw
from ..descriptors.media_tool_ui import IconToolCell
from ..descriptors.reference_cell import (
    draw_reference_close_icon,
    reference_close_button,
    render_reference_add_cell,
    render_reference_image_cell,
)
from ..gui.asset_drag import current_asset_payload
from ..gui.components.loading_spinner import draw_loading_spinner
from ..gui.asset_drag_payload import AssetDragPayload, iter_asset_leaves
from ..gui.app.style_scopes import popup_surface, push_shell_window
from ..gui.header_close import HEADER_CLOSE_DISMISS_ICON
from ..gui.material_symbols import material_icon
from ..gui.panel_header import PanelHeaderAction, PanelHeaderState, draw_panel_header
from ..gui.app.themes import Theme, get_theme, state
from ..gui.controls import (
    Button,
    Drag,
    Dropdown,
    Frame,
    IconButton,
    IconButtonStyle,
    ImageCell,
    TextButtonStyle,
    decorated_control_metrics,
    drag_style,
    dropdown_style,
    icon_button_style,
    text_button_style,
)
from ..gui.dialog import DialogAction, ModalDialog
from ..gui.display_scale import ui_unit
from ..gui.generation_controls import GenerationSubmitButton, ModelPinOrder, draw_generation_model_dropdown
from ..gui.generation_controls import generation_submit_label
from ..gui.paint import BoxStyle, draw_centered_icon, draw_ellipsized_text, draw_visibility_eye, stroke_layers
from ..gui.os_header_layout import HEADER_CONTROL_PADDING, HEADER_HEIGHT, HEADER_ROUNDING
from ..gui.scene_surfaces import (control_tile_text_color, draw_control_tile, draw_framed_surface,
                                  draw_scene_icon, scene_label, surface_visuals)
from ..gui.texture import TexturePool
from ..gui.tooltip import HoverRect, draw_item_tooltip, request_item_tooltip
from ..gui.widgets import CustomWidgets, mouse_hovering_rect
from ..gui.window_bounds import get_scene_content_rect, get_viewport_safe_rect
from ..ops import FileCallbackRegistry
from ..local_references.imaging import source_file_revision
from ..gui.overlay_manager import OverlayLevel
from .canvas import EditCanvas
from .assisted_selection import box_color_mask
from .background_repair import accept_repair_result, preview_repair_candidate
from .description_input import description_input_height, description_input_rect, draw_description_input, reset_description_inputs
from .document import (ImageCandidate, ImageDocument, ImageDocumentRegistry, ImageFrame, ImageRecipe,
                       ImageSubmission, ImageTarget, SourceKind)
from .document_elements import DocumentElements, ElementInfo, StagedCommit, _write_png
from .working_png import write_working_png
from .blender_target import preview_target
from .target_writeback import (
    APPLY_TARGET_KINDS, BLENDER_TARGET_KINDS, OWNER_TARGET_KINDS, apply_to_owner, save_copy_beside_owner,
)
from .elements_panel import ElementsPanel
from .slice_outputs import SliceOutputs
from .editor_surface import (
    IMAGE_EDITOR_HEADER_ICON,
    ImageEditorRailItem,
    begin_image_editor_inspector,
    draw_image_editor_rail,
    draw_image_editor_splitter,
    draw_image_editor_toolbar_viewport,
    resolve_image_editor_layout,
)
from .workspace_tools import CUT_TOOLS, WORKSPACE_TOOLS, WorkspaceTool, shortcut_tool
from .workspace_ui import draw_workspace, draw_workspace_actions
from .pixel_tools_ui import WorkspacePixelTools
from .local_ai_ui import LocalAITools
from .pixel_tool_state import PixelToolMode
from .options_row import OptionsRow, color_bar4
from .brush_settings import (MAX_BRUSH_RADIUS_PIXELS, MIN_BRUSH_RADIUS_PIXELS, SYMMETRY_MODES, BrushSettings,
                             clamp_brush_radius)
from .pixel_selection import PixelSelection, SelectionOperation
from .layer_clipboard import LayerClipboard
from .selection_tool import PixelSelectionTool
from .rulers import CanvasRulers
from .snapping import SnapPoint
from .matting import BACKGROUND, submit_matting, accept_matting_candidate, preview_matting_candidate
from .model_matting import (RESULT_PROCESSOR, matting_in_flight, matting_preparing, matting_price_display,
                             publish_matting_candidates, start_model_matting)
from .view_state import ImageEditorViewState
from .fullscreen import ImageEditFullscreen
from .handoff import hand_off_to_generator
from .layers import EditSession, MaskLayer
from .mask_preview import RGBAImageTexture
from .magic_wand import WandSettings, select_color_region
from .vector_path import BezierPath, rasterize_path
from .publishing import export_png
from .destinations import IMAGE_EDIT_DRAG_OWNER, add_image_board_to_view, send_image_to_generation
from .psd import read_psd, write_psd
from .psd_bridge import psd_to_layers, state_to_psd
from .result_binding import sync_image_submissions
from .geometry_transform import crop_edit_session, resize_canvas_edit_session, transform_edit_session
from .crop_math import (
    CropAspect,
    CropBounds,
    apply_aspect_to_bounds,
    crop_cursor,
    crop_handles,
    crop_hit_test,
    draw_crop_box,
    get_aspect_ratio_value,
    update_crop_drag,
)
from .text_layer import TextLayout, TextSpec, render_text_layout
from .text_replacement_ui import TextReplacementPanel
from ..gui.asset_browser_chrome import draw_browser_button
from .shape_layer import bezier_from_path, map_path, path_from_bezier, shape_spec_from_json
from .text_spec import (MAX_LETTER_SPACING, MAX_TEXT_SIZE, MIN_LETTER_SPACING, TEXT_WEIGHTS,
                        TextPlacement, text_spec_from_json)
from .session_codec import load_session, save_session
from .training_observation import EditorTrainingObservation, EditorTrainingSnapshot
from .submit import (
    PartialWholeImageSubmissionError,
    estimate_whole_image_price,
    prepare_whole_image,
    request_fingerprint,
    reference_limit,
    submit_session,
    submit_whole_image,
)

if TYPE_CHECKING:
    import numpy as np

    from ..panels.app import AIStudio
    from ..panels.types import AIStudioPanelType


_EDITOR_WINDOW_ID = "##ImageEditMode"
_TOOL_SHORTCUT_KEYS = (
    ("V", imgui.Key.KEY_V), ("M", imgui.Key.KEY_M), ("T", imgui.Key.KEY_T), ("B", imgui.Key.KEY_B),
    ("E", imgui.Key.KEY_E), ("P", imgui.Key.KEY_P), ("W", imgui.Key.KEY_W),
    ("C", imgui.Key.KEY_C), ("L", imgui.Key.KEY_L), ("G", imgui.Key.KEY_G), ("U", imgui.Key.KEY_U),
)
_TEXT_TYPE_INPUT = "##CanvasTextType"
_TEXT_TYPE_FLAGS = imgui.InputTextFlags.NO_UNDO_REDO | imgui.InputTextFlags.CALLBACK_ALWAYS
_TEXT_TYPE_ALPHA = 0.001
_EXCLUDED_REGION_ALPHA = 0.45
# Screen-pixel band (at UI unit 1) around the typed text box that drags it.
_TEXT_MOVE_BAND = 12.0
_CANVAS_CONTEXT_POPUP = "##ImageCanvasContext"
_CLOSE_CONFIRM_POPUP_ID = "##ImageEditCloseConfirm"
_UNSAVED_MARK_SECONDS = 0.25
_MINIMIZED_WINDOW_ID = "##ImageEditMinimized"
_MINIMIZED_OWNER = "image:edit-minimized"


def workspace_preferences_path() -> Path:
    """Where the image workspace keeps its panel widths and tool choices between sessions."""
    return app_data_dir() / "image_workspace_ui.json"


def _char_index(text: str, byte: int) -> int:
    return len(text.encode("utf-8")[:max(0, byte)].decode("utf-8", errors="ignore"))


def _byte_index(text: str, index: int) -> int:
    return len(text[:max(0, index)].encode("utf-8"))


def _candidate_thumbnail_height(frame: ImageFrame, width: float) -> float:
    """Height that shows a frame at its own ratio, bounded so extreme ratios stay legible."""
    aspect = max(frame.width, 1) / max(frame.height, 1)
    return max(width * 0.35, min(width * 1.5, width / aspect))


_HANDOFF_ICON = IMAGE_EDITOR_HEADER_ICON
_REFERENCE_PASTE_TOOL = IconToolCell("image-edit-reference-paste", "media/paste")
_REFERENCE_HISTORY_TOOL = IconToolCell("image-edit-reference-history", "media/history_import")
_REFERENCE_TOOLS = (_REFERENCE_PASTE_TOOL, _REFERENCE_HISTORY_TOOL)
# Untranslated msgid: the picker footer translates it when drawn.
_REFERENCE_PICKER_CONFIRM = "Import references"
_IMAGE_FILTER_GLOB = "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff;*.tga;*.exr;*.hdr;"
_OPEN_IMAGE_FILTER_GLOB = "*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.tga"
_WINDOW_FLAGS = (
    imgui.WindowFlags.NO_TITLE_BAR
    | imgui.WindowFlags.NO_COLLAPSE
    | imgui.WindowFlags.NO_SAVED_SETTINGS
    | imgui.WindowFlags.NO_SCROLLBAR
    | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
    | imgui.WindowFlags.NO_MOVE
    | imgui.WindowFlags.NO_RESIZE
)
_MINIMIZED_FLAGS = _WINDOW_FLAGS | imgui.WindowFlags.NO_BACKGROUND
# Gap to the mode bar, matching the spacing between the top-row slots.
_MINIMIZED_GAP = 8.0
_MINIMIZED_BADGE_LABEL_SIZE = 12.0


# A vector layer as the pen loaded it: id, record, then placement (x, y, scales, rotation, flips).
_VectorLinkKey = tuple[str, str, float, float, float, float, float, bool, bool]


def _vector_link_key(info: ElementInfo) -> _VectorLinkKey:
    return (info.id, info.shape_spec, info.x, info.y, info.scale, info.vertical_scale, info.rotation_degrees,
            info.flip_x, info.flip_y)


class ImageEditModeUI:
    """Host window for the mask layer editor; one instance per Studio."""

    # Failures surface as bottom-centre toasts so they never reflow the editor.
    _error_message = ""
    _error_toast = ""

    @property
    def _error(self) -> str:
        return self._error_message

    @_error.setter
    def _error(self, message: str) -> None:
        self._error_message = message
        self._error_toast = message

    def __init__(self, app: "AIStudio") -> None:
        self.app = app
        self._header_state = PanelHeaderState()
        self._close_dialog = ModalDialog(_CLOSE_CONFIRM_POPUP_ID, "##ImageEditCloseHeader")
        self.training_offline = False
        self.visible = False
        # Minimized keeps the whole editor state; only a small restore bar is drawn.
        self.minimized = False
        self.minimized_rect: tuple[float, float, float, float] | None = None
        # The mode bar drew the minimized tile this frame, so the standalone tile stays hidden.
        self._minimized_in_bar = False
        self.rect: tuple[float, float, float, float] | None = None
        self.layout_rects: dict[str, tuple[float, float, float, float]] = {}
        self.session = EditSession()
        self.document_registry = ImageDocumentRegistry(app_data_dir() / "image_documents")
        self.document: ImageDocument | None = None
        self._published_matting_candidates: set[str] = set()
        self._observed_session_signature: tuple | None = None
        self._saved_session_signature: tuple | None = None
        self._failed_session_signature: tuple | None = None
        self._session_changed_at = 0.0
        self.canvas = EditCanvas()
        self.brush = BrushSettings()
        self.selection = PixelSelection()
        self._redraw_timer_pending = False
        self._selection_tool = PixelSelectionTool(self.selection, app._tag_host_redraw, self._redraw_after)
        self._rulers = CanvasRulers()
        self._layer_clipboard = LayerClipboard()
        self.edit_tool = "brush"
        # Expanded rows of the AI modification list, by mask-layer id.
        self._expanded_ai_regions: set[str] = set()
        self._auto_expanded_ai_region: str | None = None
        # The pen draws a work path whose result becomes a selection or a filled layer.
        self._work_path = EditSession()
        self._work_path_key: tuple[str, int, int] = ("", 0, 0)
        # The vector layer the pen edits through the work path: the layer state it loaded
        # (id, record and placement), the work-path (layer id, revision) last written back,
        # and the record that write-back staged, so its landing is not reloaded.
        self._vector_link: _VectorLinkKey | None = None
        self._vector_link_revision: tuple[str, int] = ("", -1)
        self._vector_link_staged = ""
        self._resolution = ""
        self._aspect_ratio = ""
        self._batch_count = 1
        self._last_whole_submission: tuple | None = None
        self._next_result_sync_at = 0.0
        self._result_sync_queued = False
        self._preview_candidate_id = ""
        self._preview_session: EditSession | None = None
        self._preview_hole_dir: TemporaryDirectory | None = None
        self._view_before_preview: ImageEditorViewState | None = None
        self._target_review_revision = -1
        self._target_review = None
        self._slice_outputs = SliceOutputs(app)
        self._elements_panel = ElementsPanel(
            app,
            current_document=lambda: self.document,
            before_change=lambda: self._checkpoint_session(force=True),
            after_change=self._sync_document_frame,
            schedule_action=self._schedule_action,
            on_export=self._record_export,
            publish_slices=self._slice_outputs.publish,
            slice_targets=self._slice_outputs.targets,
            on_layer_added=self._on_layer_added,
            stage_update=lambda elements, state, label: self._pixel_tools.stage_state(elements, state, label),
            commit_pending=lambda: self._pixel_tools.commit_pending,
            request_redraw=app._tag_host_redraw,
        )
        self._pixel_tools = WorkspacePixelTools(
            current_document=lambda: self.document,
            current_element=lambda: self._elements_panel.selected_element_id,
            before_change=lambda: self._checkpoint_session(force=True),
            after_change=self._sync_document_frame,
            on_commit=self._record_training_pixel_edit,
            retain_preview=self.canvas.retain_committed_preview,
            request_redraw=app._tag_host_redraw,
            current_elements=self._elements_panel.document_elements,
            brush=self.brush,
            selection=self.selection,
            select_element=lambda identifier: self._elements_panel.select_pixel_element(
                identifier, activate_transform=False),
        )
        self._local_ai = LocalAITools(self)
        self._text_replacement = TextReplacementPanel(self)
        self.canvas.native_pixels = self._canvas_native_pixels
        self.canvas.ring_on_light = self._pixel_tools.ring_is_on_light
        self._pixel_target_mode = "paint"
        self._resolution_dropdown = Dropdown(dropdown_style(), "##ImageEditResolution")
        self._aspect_dropdown = Dropdown(dropdown_style(), "##ImageEditAspectRatio")
        self._count_control = Drag(drag_style(), "##ImageEditCount")
        self.magic_tolerance = 24
        self.wand_sample_size = 1
        self.wand_contiguous = True
        self.wand_anti_alias = True
        self._fullscreen = ImageEditFullscreen(self.canvas.invalidate_fit, app.host_area)
        self._training_suspended = False
        self._training_draw_document = ""
        self._training_draw_region = 0
        self._close_pending = False
        self._error = ""
        self._models: list[str] = []
        self._models_loaded = False
        self._model_dropdown = Dropdown(dropdown_style(rounding=100.0), "##ImageEditModel")
        self._model_pins = ModelPinOrder(app)
        self._model_pins.bind(self._model_dropdown)
        self._submit_button = GenerationSubmitButton()
        self._reference_cell = ImageCell("##ImageEditReference")
        # Its own cell: the shared reference look sets a fit mode the candidates must not inherit.
        self._reference_grid_cell = ImageCell("##ImageEditReferenceGrid")
        self._reference_picker: AssetPicker | None = None
        self._channel_filter_panel = app.generation_panel.channel_filter_panel
        self._style_theme: Theme | None = None
        self._radius_control = Drag(drag_style(), "##ImageEditBrushRadius")
        self._strength_control = Drag(drag_style(), "##ImageEditBrushStrength")
        self._hardness_control = Drag(drag_style(), "##ImageEditBrushHardness")
        self._flow_control = Drag(drag_style(), "##ImageEditBrushFlow")
        self._smoothing_control = Drag(drag_style(), "##ImageEditBrushSmoothing")
        self._symmetry_dropdown = Dropdown(dropdown_style(), "##ImageEditBrushSymmetry")
        self._tolerance_control = Drag(drag_style(), "##ImageEditMagicTolerance")
        self._path_feather_control = Drag(drag_style(), "##ImageEditPathFeather")
        self._pending_path_feather: dict[str, float] = {}
        # The tool options bar drew the active region's feather slider this frame; the
        # bar draws before the properties panel, which otherwise shows the slider itself.
        self.feather_in_bar = False
        self._secondary_style: TextButtonStyle | None = None
        self._selected_style: TextButtonStyle | None = None
        self._toolbar_style: TextButtonStyle | None = None
        self._toolbar_selected_style: TextButtonStyle | None = None
        self._secondary_icon_style_cache: IconButtonStyle | None = None
        self._selected_icon_style_cache: IconButtonStyle | None = None
        self._chip_close_styles: tuple[IconButtonStyle, IconButtonStyle] | None = None
        # Thumbnail ident -> last file key whose texture was shown, bridging revision reloads.
        self._thumbnail_keys: dict[str, str] = {}
        self._layer_title_style: TextButtonStyle | None = None
        self._layer_title_active_style: TextButtonStyle | None = None
        self._pending_action = ""
        self._workspace_tool = "transform"
        self._running_action = False
        self._chained_action: tuple[str, Callable[[], None]] | None = None
        self._last_cut_tool = "crop"
        self._compare_current = False
        self._last_export_path = ""
        # Per open document id: content signature at the last project save, and on
        # the first frame it was shown this visit, so closing untouched images needs
        # no save prompt.
        self._saved_project_identities: dict[str, tuple] = {}
        self._opened_project_identities: dict[str, tuple] = {}
        # Last live mask-session content per document; inactive tabs keep theirs.
        self._session_contents: dict[str, tuple] = {}
        self._project_paths: dict[str, str] = {}
        self._show_close_confirm = False
        # "document" closes only the active tab after the prompt; "editor" leaves.
        self._close_confirm_scope: Literal["editor", "document"] = "editor"
        # Open images with unsaved changes when the editor-wide prompt opened.
        self._close_confirm_count = 1
        # Tab-bar unsaved marks: (time computed, document ids), rebuilt at most every
        # _UNSAVED_MARK_SECONDS; None rebuilds them on the next frame.
        self._unsaved_marks: tuple[float, frozenset[str]] | None = None
        self._show_layers = True
        self._show_properties = True
        self._layers_visible = True
        self._properties_visible = True
        self._open_images_collapsed = False
        self._open_images_height = 150.0
        self._show_target_review = False
        self._panel_priority = "properties"
        self._layers_width = 240.0
        self._properties_width = 320.0
        # Rail tool last picked, restored whenever the editor is entered again, across restarts too.
        # AI Edit until the user picks another; offline training hides it, keeping the current tool.
        self._remembered_tool = "ai"
        self._workspace_preferences_path = workspace_preferences_path()
        self._load_workspace_preferences()
        self._elements_panel.set_canvas_tool("transform")

        # Crop tool state
        self._crop_bounds: tuple[float, float, float, float] | None = None
        self._crop_aspect: CropAspect = "free"
        self._crop_aspect_dropdown = Dropdown(dropdown_style(), "##WorkspaceCropAspect")
        self._crop_drag_grip: str | None = None
        self._crop_drag_start_bounds: tuple[float, float, float, float] | None = None
        self._crop_drag_start_point: tuple[float, float] | None = None
        self._crop_x_control = Drag(drag_style(), "##WorkspaceCropX")
        self._crop_y_control = Drag(drag_style(), "##WorkspaceCropY")
        self._crop_w_control = Drag(drag_style(), "##WorkspaceCropW")
        self._crop_h_control = Drag(drag_style(), "##WorkspaceCropH")

        # Text tool state
        self._text_content: str = ""
        self._text_point: tuple[float, float] | None = None
        self._text_size: float = 64.0
        self._text_weight: str = "Bold"
        self._text_weight_dropdown = Dropdown(dropdown_style(), "##WorkspaceTextWeight")
        self._text_align: str = "left"
        self._text_align_dropdown = Dropdown(dropdown_style(), "##WorkspaceTextAlign")
        self._text_line_spacing: float = 1.2
        self._text_letter_spacing: float = 0.0
        self._text_anti_alias = True
        self._text_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
        self._text_preview = RGBAImageTexture()
        self._text_rendered_spec: TextSpec | None = None
        self._text_preview_revision = 0
        self._text_rendered_rgba: np.ndarray | None = None
        self._text_size_control = Drag(drag_style(), "##WorkspaceTextSize")
        self._text_spacing_control = Drag(drag_style(), "##WorkspaceTextSpacing")
        self._text_tracking_control = Drag(drag_style(), "##WorkspaceTextTracking")
        self._text_editing_element_id: str | None = None
        self._text_loaded_element_id: str | None = None
        # The side-panel text inspector: (layer id, spec JSON) it loaded, its
        # unapplied draft, and the last draft staged so a failure is not retried.
        self._inspector_text_key: tuple[str, str] | None = None
        self._inspector_text_draft: TextSpec | None = None
        self._inspector_text_attempt: TextSpec | None = None
        # The parsed layer spec, so a legacy-format record is not rewritten unedited.
        self._inspector_text_base: TextSpec | None = None
        self._inspector_text_controls = {name: Drag(drag_style(), "##InspectorText" + name)
                                         for name in ("Size", "LineSpacing", "LetterSpacing")}
        self._inspector_text_weight = Dropdown(dropdown_style(), "##InspectorTextWeight")
        self._inspector_text_align = Dropdown(dropdown_style(), "##InspectorTextAlign")
        self._text_dragging: bool = False
        self._text_drag_offset: tuple[float, float] = (0.0, 0.0)
        # A press outside the typed box: a drag moves the box, a click commits.
        self._text_press = False
        # Placement kept from the edited layer so its preview lines up with it.
        self._text_placement: TextPlacement = TextPlacement()
        # (document revision, layer id) whose hidden-layer canvas preview is held.
        self._text_hidden_key: tuple[int, str] | None = None
        # Photoshop-style typing on the canvas through a hidden native input.
        self._text_typing = False
        self._text_typing_origin: tuple[TextSpec | None, tuple[float, float] | None] = (None, None)
        self._text_caret = 0
        self._text_pending_caret: int | None = None
        self._text_caret_click: tuple[float, float] | None = None
        self._text_focus_request = False
        # Mouse range selection: anchor and live (anchor, caret) in character indices.
        self._text_selecting = False
        self._text_select_anchor: int | None = None
        self._text_selection: tuple[int, int] = (0, 0)
        self._text_pending_selection: tuple[int, int] | None = None
        self._text_preedit = ""
        self._text_input_id = 0
        # Tight raster's (left, top) inside the layout box; (0, 0) while blank.
        self._text_crop: tuple[int, int] = (0, 0)
        # Size the preview occupies on the canvas: the raster, else the blank box.
        self._text_raster_size: tuple[int, int] = (0, 0)
        self._text_layout: TextLayout | None = None
        # Canvas action waiting for the text layer commit to finish staging.
        self._text_followup: Callable[[], None] | None = None

        # Image Size & Canvas Size dialog states
        self._show_image_size_dialog: bool = False
        self._image_size_unit: str = "pixels"  # "pixels" or "percent"
        self._image_size_w: float = 100.0
        self._image_size_h: float = 100.0
        self._image_size_constrain: bool = True
        self._image_size_method: str = "bicubic"
        self._image_size_w_control = Drag(drag_style(), "##WorkspaceImageSizeW")
        self._image_size_h_control = Drag(drag_style(), "##WorkspaceImageSizeH")
        self._image_size_unit_dropdown = Dropdown(dropdown_style(), "##WorkspaceImageSizeUnit")
        self._image_size_method_dropdown = Dropdown(dropdown_style(), "##WorkspaceImageSizeMethod")

        self._show_canvas_size_dialog: bool = False
        self._canvas_size_relative: bool = False
        self._canvas_size_w: float = 100.0
        self._canvas_size_h: float = 100.0
        self._canvas_size_anchor: str = "center"
        self._canvas_size_color_kind: str = "transparent"  # "transparent", "white", "black", "custom"
        self._canvas_size_custom_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
        self._canvas_size_w_control = Drag(drag_style(), "##WorkspaceCanvasSizeW")
        self._canvas_size_h_control = Drag(drag_style(), "##WorkspaceCanvasSizeH")
        self._canvas_size_color_dropdown = Dropdown(dropdown_style(), "##WorkspaceCanvasSizeColor")

    # ------------------------------------------------------------------
    # lifecycle

    def open(
        self,
        image_path: str,
        *,
        view_state: ImageEditorViewState | None = None,
        preserve_session: bool = False,
        document: ImageDocument | None = None,
        source_kind: SourceKind = "file",
        source_owner_id: str = "",
        source_slot_id: str = "",
        target: ImageTarget | None = None,
        color_space: str = "sRGB",
    ) -> bool:
        size = ImageProcessor.get_image_size(image_path)
        if size is None or size[0] <= 0 or size[1] <= 0:
            raise ValueError(_T("Source image is unavailable"))
        minimized = self.__dict__.get("minimized", False)
        if ((self.visible or minimized or self.__dict__.get("_training_suspended", False))
                and getattr(self, "document", None) is not None
                and not self._checkpoint_session(force=True)):
            return False
        self._text_replacement.close()
        self.layout_rects = {}
        # Switching tabs keeps the open images; entering the editor starts a new visit.
        # Opening an image while minimized adds it beside the images already open.
        switching = self.visible or minimized
        registry = getattr(self, "document_registry", None)
        if document is not None:
            self.document = document
            if registry is not None:
                registry.current = document
        elif registry is not None:
            if not preserve_session or self.document is None:
                self.document = registry.open(
                    Path(image_path), int(size[0]), int(size[1]),
                    source_kind=source_kind,
                    source_owner_id=source_owner_id,
                    source_slot_id=source_slot_id,
                    target=target if target is not None else ImageTarget(),
                    color_space=color_space,
                )
        if getattr(self, "document", None) is not None:
            image_path = self.document.current_path.as_posix()
            size = (self.document.state.frame.width, self.document.state.frame.height)
        document = getattr(self, "document", None)
        history = getattr(getattr(self.app, "client", None), "history", None)
        rearm = getattr(history, "rearm_task_ids", None)
        if document is not None and callable(rearm):
            rearm([item.task_id for item in document.submissions
                   if item.status in ("pending", "unknown")])
        saved_session = document.resource_path("mask_layers") if document is not None else None
        if saved_session is not None:
            self.session = load_session(
                saved_session,
                image_path=image_path,
                image_width=int(size[0]),
                image_height=int(size[1]),
            )
            self.session.completed = False
        elif preserve_session:
            if not self.session.image_path:
                raise ValueError("There is no online image-edit session to resume")
            self.session.replace_image(
                image_path,
                int(size[0]),
                int(size[1]),
                record_undo=False,
            )
            self.session.completed = False
        else:
            self.session.reset()
            self.session.image_path = image_path
            self.session.image_width = int(size[0])
            self.session.image_height = int(size[1])
            self.session.model_name = self.app.client.current_model_name
        self._leave_candidate_preview()
        self.canvas.reset()
        self._preview_candidate_id = ""
        self._preview_session = None
        self._view_before_preview = None
        self._target_review = None
        self._next_result_sync_at = 0.0
        if view_state is not None:
            self.canvas.restore_view_state(view_state)
        reset_description_inputs()
        self.edit_tool = "brush"
        self.magic_tolerance = 24
        self._pending_path_feather = {}
        self._error = ""
        self._models = []
        self._models_loaded = False
        if not preserve_session and saved_session is None:
            self.session.add_layer(record_undo=False)
        self._close_pending = False
        self._training_suspended = False
        self._training_draw_document = ""
        self._training_draw_region = 0
        self.minimized = False
        self.visible = True
        self._refresh_models()
        if document is not None:
            self._mark_session_checkpointed()
        if not switching:
            self._opened_project_identities.clear()
            if registry is not None and document is not None:
                registry.release_others(document)
            self._restore_remembered_tool()
        self._show_close_confirm = False
        self._fullscreen.request_enter(self.app.context.window)
        return True

    def open_session(self, session: EditSession) -> None:
        """Adopt a prepared draft without resetting an existing user's edits."""
        if (self.visible or self.__dict__.get("minimized", False) or self._pending_action
                or self._close_pending or self.session.has_edits):
            raise ValueError("Finish or discard the existing image-edit draft before opening a local reference")
        if (not session.image_path or not Path(session.image_path).is_file()
                or session.image_width <= 0 or session.image_height <= 0):
            raise ValueError("The full image snapshot is unavailable; pick the region again")
        if session.source_image_revision and source_file_revision(session.image_path) != session.source_image_revision:
            raise ValueError("The full image snapshot changed; pick the region again")
        if not session.model_name:
            session.model_name = self.app.client.current_model_name
        previous = self.session
        previous_document = getattr(self, "document", None)
        try:
            registry = getattr(self, "document_registry", None)
            if registry is not None:
                reference_id = session.local_reference.get("id") or session.local_reference.get("focus_id")
                self.document = registry.open(
                    Path(session.image_path), session.image_width, session.image_height,
                    source_kind="local_reference",
                    source_owner_id=str(reference_id or Path(session.image_path).resolve()),
                )
                history = getattr(getattr(self.app, "client", None), "history", None)
                rearm = getattr(history, "rearm_task_ids", None)
                if callable(rearm):
                    rearm([item.task_id for item in self.document.submissions
                           if item.status in ("pending", "unknown")])
                session.replace_image(
                    self.document.current_path.as_posix(),
                    self.document.state.frame.width,
                    self.document.state.frame.height,
                    record_undo=False,
                )
            self._text_replacement.close()
            self.session = session
            self._models, self._models_loaded = [], False
            self._refresh_models()
            self._leave_candidate_preview()
            self.canvas.reset()
            self._preview_candidate_id = ""
            self._preview_session = None
            self._view_before_preview = None
            self._next_result_sync_at = 0.0
            reset_description_inputs()
            self.brush.reset()
            self.edit_tool = "brush"
            self.magic_tolerance = 24
            self._error = ""
            self._close_pending = False
            self.visible = True
            if getattr(self, "document", None) is not None:
                self._saved_session_signature = None
                if not self._checkpoint_session(force=True):
                    raise RuntimeError("The local-reference draft could not be saved")
            self._opened_project_identities.clear()
            if registry is not None and self.document is not None:
                registry.release_others(self.document)
            self._show_close_confirm = False
            self._fullscreen.request_enter(self.app.context.window)
        except Exception:
            self.session = previous
            self.document = previous_document
            self.visible = False
            self._fullscreen.request_exit()
            raise

    def resume(self) -> bool:
        """Reveal a retained draft after a handoff refused to replace it."""
        if self.visible:
            return True
        if self.__dict__.get("minimized", False):
            self.restore()
            return True
        if self._close_pending or self._pending_action or not self.session.image_path:
            return False
        self.session.completed = False
        self._training_suspended = False
        self._training_draw_document = ""
        self.visible = True
        self._fullscreen.request_enter(self.app.context.window)
        return True

    def close(self, *, immediate: bool = False) -> None:
        """Leave edit mode and restore the window that entered fullscreen."""
        suspended = self.__dict__.get("_training_suspended", False)
        minimized = self.__dict__.get("minimized", False)
        if (not self.visible and not minimized and not self._fullscreen.owns_fullscreen
                and not self._close_pending and not suspended):
            return
        if self.__dict__.get("training_offline", False):
            if self._pending_action or not self._require_applied_pixel_preview():
                self._error = _T("Finish or cancel the current image action before leaving practice.")
                return
        self._cancel_feather_preview()
        self._pixel_tools.cancel()
        self._elements_panel.cancel_canvas_gesture()
        if (self.visible or minimized or suspended) and getattr(self, "document", None) is not None:
            if not self._checkpoint_session(force=True):
                return
        self._training_suspended = False
        self.minimized = False
        self._training_draw_document = ""
        self._text_replacement.close()
        self._close_reference_picker()
        self.visible = False
        if immediate:
            self._finish_close()
        elif not self._close_pending:
            # Current ImGui draw data can still reference mask textures. Release
            # them only after this draw has rendered, on the next modal tick.
            self._close_pending = True
            self.app.schedule_action(self._finish_close)

    def minimize(self) -> bool:
        """Hide the editor behind a tile beside the mode bar; documents, tools and the canvas view stay as they are."""
        if not self.visible or self._pending_action or self._close_pending:
            return False
        if not self._require_applied_pixel_preview():
            return False
        if self.document is not None and not self._checkpoint_session(force=True):
            return False
        self._text_replacement.close()
        self._close_reference_picker()
        self.minimized = True
        self.visible = False
        self.rect = None
        self.layout_rects = {}
        self._fullscreen.request_exit()
        return True

    def restore(self) -> None:
        """Bring a minimized editor back exactly as it was left."""
        if not self.minimized:
            return
        self.minimized = False
        self.minimized_rect = None
        self.visible = True
        self._fullscreen.request_enter(self.app.context.window)

    def _close_minimized(self) -> None:
        """The minimized tile's X: images with unsaved changes reopen the editor to ask first."""
        if any(self._has_unsaved_project_changes(item) for item in self.open_documents()):
            self.restore()
            self._request_close()
            return
        self.close()

    def shutdown_local_ai(self) -> None:
        """Studio teardown: cancel and join a running local AI component download."""
        self._text_replacement.close()
        self._local_ai.shutdown()

    def _finish_close(self, _context: bpy.types.Context | None = None) -> None:
        if self.visible:
            self._close_pending = False
            return
        self._close_pending = False
        self._local_ai.cancel_pending()
        self._pixel_tools.close()
        self._elements_panel.close()
        self.canvas.reset()
        self._leave_candidate_preview()
        self._fullscreen.request_exit()

    @property
    def ai_scope(self) -> Literal["whole", "region"]:
        """An AI edit is limited to its regions exactly when an included region has a mask."""
        return "region" if self.session.uploadable_layers else "whole"

    @property
    def _owns_fullscreen(self) -> bool:
        return self._fullscreen.focus_active

    @property
    def drag_hidden(self) -> bool:
        """An open image is being dragged out, so the editor is hidden to reveal the scene."""
        return self.visible and self.app.asset_drag.history_source_hidden(IMAGE_EDIT_DRAG_OWNER)

    def hit_test(self, position: tuple[float, float] | None) -> bool:
        """The editor is exclusive: it swallows the whole viewport."""
        return self.visible and not self.drag_hidden

    def draw_minimized_in_bar(self, dl: imgui.DrawList, lo: tuple[float, float], extent: float,
                              top: float, unit: float) -> None:
        """The minimized tile as the mode bar's leading slot; the bar draws the frame and divider."""
        self._minimized_in_bar = True
        self.minimized_rect = (lo[0], lo[1], extent, extent)
        self._draw_minimized_tile(dl, lo, extent, (lo[0] + extent, top), unit)

    def draw_minimized(self) -> None:
        """A minimized editor's restore tile: a click restores the editor.

        It lives inside the studio mode bar; this standalone tile only stands in
        on frames without a bar. Its top-right badge counts the open images and
        turns into a close X while the tile is hovered; clicking that X closes the editor.
        """
        in_bar = self._minimized_in_bar
        self._minimized_in_bar = False
        if in_bar and self.minimized:
            return
        self.minimized_rect = None
        if not self.minimized:
            return
        app = self.app
        unit = ui_unit(app.screen_scale)
        safe = get_scene_content_rect(app)
        size = min(HEADER_HEIGHT * unit, safe.width, safe.height)
        x, y = safe.x_max - size - _MINIMIZED_GAP * unit, safe.y_min + _MINIMIZED_GAP * unit
        if size < 1.0:
            return
        padding = HEADER_CONTROL_PADDING * unit
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((size, size), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (padding, padding))
        try:
            shown = imgui.begin(_MINIMIZED_WINDOW_ID, False, _MINIMIZED_FLAGS | imgui.WindowFlags.NO_MOVE)[0]
            try:
                self.minimized_rect = (x, y, size, size)
                dl = imgui.get_window_draw_list()
                draw_framed_surface(dl, (x, y), (x + size, y + size), unit=unit, rounding=HEADER_ROUNDING * unit)
                app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner=_MINIMIZED_OWNER)
                if shown:
                    self._draw_minimized_tile(dl, (x + padding, y + padding), size - padding * 2,
                                              (x + size, y), unit)
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var()

    def _draw_minimized_tile(self, dl: imgui.DrawList, lo: tuple[float, float], extent: float,
                             corner: tuple[float, float], unit: float) -> None:
        hi = (lo[0] + extent, lo[1] + extent)
        imgui.set_cursor_screen_pos(lo)
        clicked = imgui.invisible_button("##ImageEditMinimizedTile", (extent, extent))
        hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
        # The badge sits in the window's own top-right corner so the window never clips it.
        radius = max(8.0 * unit, extent * .24)
        center = (corner[0] - radius - unit, corner[1] + radius + unit)
        mouse = imgui.get_mouse_pos()
        on_badge = hovered and math.hypot(mouse[0] - center[0], mouse[1] - center[1]) <= radius + 2.0 * unit
        tile_hovered = hovered and not on_badge
        draw_control_tile(dl, lo, hi, unit=unit, hovered=tile_hovered, active=active and not on_badge)
        draw_scene_icon(dl, lo, hi, IMAGE_EDITOR_HEADER_ICON, (24.0 * unit, 24.0 * unit),
                        control_tile_text_color(hovered=tile_hovered, active=active and not on_badge))
        visuals = surface_visuals()
        if hovered:
            fill = visuals["danger"] if on_badge else visuals["raised"]
            dl.add_circle_filled(center, radius, imgui.get_color_u32(fill), 0)
            dl.add_circle(center, radius, imgui.get_color_u32(visuals["border"]), 0, max(1.0, unit))
            glyph = radius * 1.3
            draw_centered_icon(dl, (center[0] - radius, center[1] - radius), (center[0] + radius, center[1] + radius),
                               HEADER_CLOSE_DISMISS_ICON, (glyph, glyph), visuals["text"])
        else:
            count = len(self.open_documents())
            dl.add_circle_filled(center, radius, imgui.get_color_u32(visuals["accent"]), 0)
            scene_label(dl, (center[0] - radius, center[1] - radius), (center[0] + radius, center[1] + radius),
                        str(count) if count < 100 else "99+", unit=unit, size=_MINIMIZED_BADGE_LABEL_SIZE,
                        color=visuals["primary_label"].normal, align=(.5, .5))
        draw_item_tooltip(self.app,
                          _T("Close image editor") if on_badge else _T("Restore image editor"),
                          hover_key="image-edit:minimized-close" if on_badge else "image-edit:minimized-restore")
        if not clicked:
            return
        if on_badge:
            self._close_minimized()
        else:
            self.restore()

    def suspend_training(self) -> None:
        """Release an unusable surface while retaining its document and gestures."""
        self._training_suspended = True
        self._training_draw_document = ""
        self.visible = False
        self.rect = None
        self.layout_rects = {}
        self._fullscreen.request_exit()

    def training_ready(self, document_id: str) -> bool:
        """Confirm a complete frame in the current live host for this document."""
        if (not self.visible or self.document is None or self.document.id != document_id
                or self._training_draw_document != document_id or not self._fullscreen.ready):
            return False
        try:
            region = self.app.context.region
            return region is not None and int(region.as_pointer()) == self._training_draw_region
        except (AttributeError, ReferenceError, RuntimeError):
            return False

    def begin_training_observation(self, document_id: str) -> None:
        """Watch successes for one lesson document; repeated calls are harmless."""
        observer = self.__dict__.get("_training_observer")
        if observer is None or observer.document_id != document_id:
            self._training_observer = EditorTrainingObservation(document_id)

    def end_training_observation(self) -> None:
        """Release the lesson's in-memory observations without touching edits."""
        self.__dict__.pop("_training_observer", None)

    def training_snapshot(self, document_id: str) -> EditorTrainingSnapshot | None:
        observer = self.__dict__.get("_training_observer")
        if observer is None or observer.document_id != document_id:
            return None
        document = self.document
        current = document is not None and document.id == document_id
        return observer.snapshot(visible=self.visible and current,
                                 revision=document.revision if current else None)

    def training_target_rect(self, document_id: str, key: str) -> tuple[float, float, float, float] | None:
        """Return a drawn control's live screen rectangle for the watched source."""
        if not self.visible or self.document is None or self.document.id != document_id:
            return None
        return self.layout_rects.get(key)

    def _record_training_pixel_edit(self, document: ImageDocument, label: str) -> None:
        observer = self.__dict__.get("_training_observer")
        if observer is not None:
            observer.record(document.id, "edit", document.revision, label=label)

    # ------------------------------------------------------------------
    # drawing

    def draw(self) -> None:
        self.rect = None
        self.layout_rects = {}
        self._training_draw_document = ""
        if not self.visible:
            return
        # Rotations and released strokes finish on a worker; adopt them even
        # while another tool is active.
        self._pixel_tools.poll()
        self._elements_panel.poll()
        if self._preview_session is None:
            self._pixel_tools.sync_canvas_display(self.canvas)
        if self.document is not None and self.document.id not in self._opened_project_identities:
            self._opened_project_identities[self.document.id] = self._project_save_signature()
        if (not self.training_offline
                and any(item.status in ("pending", "unknown")
                        for document in self.open_documents() for item in document.submissions)
                and monotonic() >= self._next_result_sync_at):
            self._next_result_sync_at = monotonic() + 1.0
            self._schedule_result_sync()
        if self.drag_hidden:
            return
        app = self.app
        unit = ui_unit(app.screen_scale)
        safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
        if safe.width <= 1.0 or safe.height <= 1.0:
            return
        theme = get_theme()
        margin = max(8.0 * unit, min(theme.spacing.window_padding))
        imgui.set_next_window_pos((safe.x_min + margin, safe.y_min + margin), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((max(1.0, safe.width - 2.0 * margin), max(1.0, safe.height - 2.0 * margin)), imgui.Cond.ALWAYS)
        scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, theme.spacing.panel_padding)
        try:
            flags = _WINDOW_FLAGS
            if self.training_offline:
                flags |= imgui.WindowFlags.NO_BRING_TO_FRONT_ON_FOCUS
            opened = imgui.begin(_EDITOR_WINDOW_ID, False, flags)[0]
            if not opened:
                imgui.end()
                return
            try:
                x, y = imgui.get_window_pos()
                w, h = imgui.get_window_size()
                self.rect = (x, y, w, h)
                app.overlay_manager.register_current_window(
                    level=OverlayLevel.FLOATING,
                    owner="image:edit-mode",
                )
                self._draw_header(unit)
                draw_workspace_actions(self, unit)
                if self.visible:
                    self._flush_error_toast()
                    self._draw_body(unit)
                    if self.document is not None:
                        self._observe_session()
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var()
            scope.pop()
        if self.visible and self.document is not None and self.rect is not None:
            region = app.context.region
            if region is not None:
                self._training_draw_region = int(region.as_pointer())
                self._training_draw_document = self.document.id

    def open_documents(self) -> list[ImageDocument]:
        """Images open in the editor, in tab order; the active one is always included."""
        registry = self.__dict__.get("document_registry")
        documents = list(registry.documents) if registry is not None else []
        if self.document is not None and all(item is not self.document for item in documents):
            documents.insert(0, self.document)
        return documents

    def _session_content(self) -> tuple:
        """What a project saves from the mask session; tools, models and runtime ids are not edits.

        Layer ids are left out: an untouched image never checkpoints its
        session, so reopening its tab recreates the default layer with a new id.
        """
        return (
            self.session.global_prompt,
            tuple(self.session.reference_paths),
            tuple(
                (
                    layer.visible, layer.enabled, layer.description,
                    layer.path_feather_pixels, repr(layer.vector_path.to_record()),
                    tuple(
                        (len(stroke.points), stroke.radius, stroke.erase, stroke.strength, stroke.hardness)
                        for stroke in layer.strokes
                    ),
                )
                for layer in self.session.layers
            ),
        )

    def _project_save_signature(self, document: ImageDocument | None = None) -> tuple:
        """Content a project file records: pixels, resources and the mask session.

        Revisions and result statuses are left out, so autosaves and finished
        tasks never make an untouched image ask to be saved.
        """
        active = self.document
        document = active if document is None else document
        if document is None:
            return ()
        if document is active:
            content = self._session_content()
            self._session_contents[document.id] = content
        else:
            content = self._session_contents.get(document.id, ())
        resources = tuple(item for item in document.state.resources if item[0] != "mask_layers")
        return (document.id, document.state.frame.asset, resources, content)

    def _has_unsaved_project_changes(self, document: ImageDocument | None = None) -> bool:
        """Edits since the last project save, or since the image was first shown this visit."""
        document = self.document if document is None else document
        if document is None:
            return False
        opened = self._opened_project_identities.get(document.id)
        if opened is None:
            return False
        signature = self._project_save_signature(document)
        return signature != opened and signature != self._saved_project_identities.get(document.id)

    def _unsaved_documents(self) -> list[ImageDocument]:
        return [item for item in self.open_documents() if self._has_unsaved_project_changes(item)]

    def _unsaved_document_ids(self) -> frozenset[str]:
        """Tab-bar marks; signatures walk every mask stroke, so they are not rebuilt every frame."""
        now = monotonic()
        marks = self._unsaved_marks
        if marks is None or now - marks[0] >= _UNSAVED_MARK_SECONDS:
            marks = (now, frozenset(item.id for item in self._unsaved_documents()))
            self._unsaved_marks = marks
        return marks[1]

    def _request_close(self) -> None:
        """The header X: one prompt for every open image changed but not saved as a project."""
        unsaved = len(self._unsaved_documents())
        if not unsaved:
            self.close()
            return
        self._close_confirm_scope = "editor"
        self._close_confirm_count = unsaved
        self._show_close_confirm = True

    def _after_close_confirm(self) -> None:
        """Saving from the close prompt continues closing the tab or the editor."""
        if self._close_confirm_scope == "document" and self.document is not None:
            self._release_document(self.document)
        else:
            self._save_project_then_close()

    def _discard_from_close_confirm(self) -> None:
        document = self.document
        if document is not None and self._close_confirm_scope == "document":
            self._release_document(document, discard=True)
        else:
            # The editor-wide prompt lets every unsaved image go at once.
            self.close()

    def _save_project_then_close(self) -> None:
        """Save the tab, or when leaving the editor each unsaved image in turn, then close."""
        document = self.document
        if self._close_confirm_scope == "editor":
            unsaved = self._unsaved_documents()
            if not unsaved:
                self.close()
                return
            if document is None or document not in unsaved:
                self._switch_document(unsaved[0], then=self._save_project_then_close)
                return
        if document is not None and document.id in self._project_paths:
            self._save_project_shortcut()
            if not self._has_unsaved_project_changes():
                self._after_close_confirm()
            return
        # The picker is asynchronous; a cancelled picker never saves, so the editor stays open.
        self._open_export_picker("project", on_saved=self._after_close_confirm)

    def _switch_document(self, document: ImageDocument,
                         *, confirm_close: Literal["", "document"] = "",
                         then: Callable[[], None] | None = None) -> None:
        """Make an open image the active tab, then optionally ask to save it or continue a flow."""
        if document is self.document:
            if confirm_close:
                self._close_confirm_scope = confirm_close
                self._show_close_confirm = True
            if then is not None:
                then()
            return
        if not self._require_applied_pixel_preview():
            return
        # Keep the leaving tab's mask content for its unsaved-changes check.
        self._project_save_signature()

        def switch() -> None:
            if not self._open_document(document):
                if not self._error:
                    logger.info("Image document switch was refused without an error")
                return
            if confirm_close:
                self._close_confirm_scope = confirm_close
                self._show_close_confirm = True
            if then is not None:
                then()

        if not self._schedule_action("switch-image-document", switch):
            logger.info("Image document switch dropped behind %s", self._pending_action)
            self._error = _T("Wait for the current action to finish")

    def _open_document(self, document: ImageDocument) -> bool:
        try:
            return self.open(document.current_path.as_posix(), document=document)
        except (OSError, RuntimeError, ValueError) as error:
            logger.warning("Cannot switch image document: %s", error)
            self._error = _T("The image could not be opened.")
            return False

    def _close_document(self, document: ImageDocument) -> None:
        """A tab's close button: ask first when the image has unsaved changes."""
        if self._has_unsaved_project_changes(document):
            self._switch_document(document, confirm_close="document")
            return
        self._release_document(document)

    def _release_document(self, document: ImageDocument, *, discard: bool = False) -> None:
        """Close one tab; closing the last one leaves the editor. Drafts stay on disk."""
        documents = self.open_documents()
        index = next((i for i, item in enumerate(documents) if item is document), -1)
        if index < 0:
            return
        if len(documents) == 1:
            self.close()
            return
        if document is not self.document:
            self._forget_document(document)
            return
        if not discard and not self._require_applied_pixel_preview():
            return
        neighbour = documents[index + 1] if index + 1 < len(documents) else documents[index - 1]

        def switch() -> None:
            if self._open_document(neighbour):
                self._forget_document(document)

        self._schedule_action("close-image-document", switch)

    def _forget_document(self, document: ImageDocument) -> None:
        registry = self.__dict__.get("document_registry")
        if registry is not None:
            registry.release(document)
        self._opened_project_identities.pop(document.id, None)
        self._session_contents.pop(document.id, None)

    def _open_output_folder(self) -> None:
        if self._last_export_path:
            bpy.ops.wm.path_open(filepath=str(Path(self._last_export_path).parent))

    def _draw_header(self, unit: float) -> None:
        origin = tuple(imgui.get_cursor_screen_pos())
        available = imgui.get_content_region_avail()[0]
        source_path = self.document.source_path if self.document is not None else self.session.image_path
        file_name = source_path.replace("\\", "/").rsplit("/", 1)[-1]
        saved = (self.document is not None
                 and self._saved_project_identities.get(self.document.id) == self._project_save_signature())
        title = f"{_T('Image Editor')}  ·  {file_name}  ·  {_T('Project saved' if saved else 'Working draft')}"
        if self._pixel_tools.gesture_active:
            title += " · " + _T("Preview: Apply or Cancel")
        elif self._pixel_tools.commit_pending:
            # Every brush release saves; the header keeps the inspector layout still.
            title += " · " + _T("Saving edit…")
        # Practice owns the editor's lifetime, so a lesson cannot tuck it away.
        actions = () if self.training_offline else (
            PanelHeaderAction("minimize", material_icon("minimize"), "Minimize image editor"),)
        header = draw_panel_header(
            self.app.font_manager, self._header_state, "##ImageEditHeader",
            title, IMAGE_EDITOR_HEADER_ICON, unit=unit, compact=True, actions=actions,
            close_icon=HEADER_CLOSE_DISMISS_ICON,
        )
        if header.action == "minimize":
            self.minimize()
        elif header.closed:
            self._request_close()
        self.layout_rects["header"] = (origin[0], origin[1], available, header.title_rect[3])
        self.layout_rects["close"] = header.close_rect
        minimize_rect = header.action_rects.get("minimize")
        if minimize_rect is not None:
            self.layout_rects["minimize"] = minimize_rect

    def _require_applied_pixel_preview(self) -> bool:
        if (self._pixel_tools.gesture_active or self._elements_panel.canvas_gesture_active
                or getattr(self._pixel_tools, "commit_pending", False)):
            self._error = _T("Apply or cancel the current preview before saving, exporting or leaving this tool.")
            return False
        return True

    def _session_signature(self) -> tuple:
        session = self.session
        return (
            session.image_path,
            session.image_width,
            session.image_height,
            session.model_name,
            session.global_prompt,
            tuple(session.reference_paths),
            session._active_id,
            tuple(
                (
                    layer.id, layer.visible, layer.enabled, layer.description, layer.history_version,
                    tuple(
                        (stroke.cache_id, len(stroke.points), stroke.radius,
                         stroke.erase, stroke.strength, stroke.hardness)
                        for stroke in layer.strokes
                    ),
                )
                for layer in session.layers
            ),
        )

    @staticmethod
    def _recovery_session_signature(session: EditSession) -> tuple:
        """Describe persisted session data without depending on its source path."""
        return (
            session.image_width,
            session.image_height,
            session.model_name,
            session.global_prompt,
            repr(session.local_reference),
            repr(session.source_locations),
            session.source_image_revision,
            tuple(session.reference_paths),
            session._active_id,
            session.completed,
            tuple(
                (
                    layer.id,
                    layer.description,
                    layer.visible,
                    layer.color,
                    repr(layer.vector_path.to_record()),
                    layer.path_feather_pixels,
                    tuple(
                        (
                            stroke.cache_id,
                            tuple(stroke.points),
                            stroke.radius,
                            stroke.erase,
                            stroke.strength,
                            stroke.hardness,
                            stroke.undo_group,
                            None if stroke.selection is None else (
                                stroke.selection.shape,
                                str(stroke.selection.dtype),
                                stroke.selection.tobytes(),
                            ),
                        )
                        for stroke in layer.strokes
                    ),
                )
                for layer in session.layers
            ),
        )

    def _mark_session_checkpointed(self) -> None:
        signature = self._session_signature()
        self._observed_session_signature = signature
        self._saved_session_signature = signature
        self._failed_session_signature = None
        self._session_changed_at = monotonic()

    def _observe_session(self) -> None:
        if self.canvas.wand_history_pending or self._pending_path_feather:
            return
        signature = self._session_signature()
        if signature != self._observed_session_signature:
            self._observed_session_signature = signature
            self._session_changed_at = monotonic()
            return
        if signature == self._saved_session_signature or signature == self._failed_session_signature:
            return
        if monotonic() - self._session_changed_at >= 0.45:
            self._checkpoint_session(force=False)

    def _checkpoint_session(self, *, force: bool) -> bool:
        document = self.document
        if document is None:
            return True
        if self._pending_path_feather:
            if not force:
                return False
            # A feather drag whose control stopped drawing never commits; drop
            # its live preview instead of blocking every later checkpoint.
            self._cancel_feather_preview()
        if self.canvas.wand_history_pending:
            if force:
                self._error = _T("Wait for the current selection to finish")
            return False
        signature = self._session_signature()
        if signature == self._saved_session_signature:
            return True
        if self.canvas._stroke is not None or getattr(self.canvas, "path_gesture_active", False):
            if force:
                self._error = _T("Finish the current brush stroke before switching tools")
            return False
        if not force and signature == self._failed_session_signature:
            return False
        temporary = document.workspace / f"session-{uuid4().hex}.ihomask"
        try:
            save_session(self.session, temporary)
            document.commit_resource("mask_layers", temporary, label="Edit mask layers")
        except (OSError, RuntimeError, ValueError) as error:
            logger.warning("Cannot save image-edit mask draft: %s", error)
            self._error = _T("The image-edit draft could not be saved.")
            self._failed_session_signature = signature
            return False
        finally:
            temporary.unlink(missing_ok=True)
        self._saved_session_signature = signature
        self._observed_session_signature = signature
        self._failed_session_signature = None
        self._error = ""
        return True

    def _request_history(self, *, redo: bool) -> bool:
        if getattr(self._pixel_tools, "commit_pending", False):
            return False
        self._cancel_feather_preview()
        self._pixel_tools.cancel()
        self._elements_panel.cancel_canvas_gesture()
        if self._preview_session is not None:
            return False
        if self.canvas.wand_history_pending:
            self._error = _T("Wait for the current selection to finish")
            return False
        if self._workspace_tool == "pen":
            # The pen's work path keeps its own history, like Photoshop's path edits before Make Selection.
            work = self._work_path_session()
            if work.can_redo if redo else work.can_undo:
                return self.canvas.redo(work) if redo else self.canvas.undo(work)
        if self.document is None:
            return self.canvas.redo(self.session) if redo else self.canvas.undo(self.session)
        if self._pending_action:
            return False
        self._schedule_action(
            "redo-image-document" if redo else "undo-image-document",
            lambda: self._move_document_history(redo=redo),
        )
        return True

    def _move_document_history(self, *, redo: bool) -> None:
        self._pixel_tools.cancel()
        self._elements_panel.cancel_canvas_gesture()
        document = self.document
        if document is None or not self._checkpoint_session(force=True):
            return
        try:
            moved = document.redo() if redo else document.undo()
            if not moved:
                return
            self._sync_document_frame()
            observer = self.__dict__.get("_training_observer")
            if observer is not None:
                observer.record(document.id, "redo" if redo else "undo", document.revision)
        except (OSError, RuntimeError, ValueError) as error:
            logger.warning("Cannot restore image-document history: %s", error)
            self._error = _T("The image-edit draft could not be restored.")

    def _redraw_after(self, delay: float) -> None:
        """Coalesce timed host redraws so idle animations stay at a low frame rate."""
        if self._redraw_timer_pending:
            return
        self._redraw_timer_pending = True

        def fire() -> None:
            self._redraw_timer_pending = False
            self.app._tag_host_redraw()

        try:
            bpy.app.timers.register(fire, first_interval=delay)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            self._redraw_timer_pending = False

    def _sync_document_frame(self) -> None:
        document = self.document
        if document is None:
            return
        view_state = self._view_before_preview or self.canvas.capture_view_state(self.session)
        self._leave_candidate_preview()
        saved_session = document.resource_path("mask_layers")
        if saved_session is None:
            restored = EditSession(
                document.current_path.as_posix(),
                document.state.frame.width,
                document.state.frame.height,
                self.app.client.current_model_name,
            )
            restored.add_layer(record_undo=False)
        else:
            restored = load_session(
                saved_session,
                image_path=document.current_path.as_posix(),
                image_width=document.state.frame.width,
                image_height=document.state.frame.height,
            )
        restored.completed = False
        self.session = restored
        self._pending_path_feather = {}
        # Commits, undo and redo keep the last frame until the new one is
        # resident; a full reset flashed the smooth proxy or a blank texture.
        self.canvas.reset(keep_display=True)
        self.canvas.restore_view_state(view_state)
        self._mark_session_checkpointed()
        self._target_review = None
        reset_description_inputs()

    def _schedule_result_sync(self) -> None:
        """Poll results outside ``_pending_action``: the periodic poll must not blink the action buttons."""
        if self._result_sync_queued:
            return
        self._result_sync_queued = True

        def run(_context: bpy.types.Context | None = None) -> None:
            try:
                if self.visible:
                    self._sync_image_results()
            finally:
                self._result_sync_queued = False

        self.app.schedule_action(run)

    def _sync_image_results(self) -> None:
        """Import finished tasks of every open image; generated images open as their own tabs."""
        if self.__dict__.get("training_offline", False):
            return
        history = self.app.client.history
        for document in self.open_documents():
            if not any(item.status in ("pending", "unknown") for item in document.submissions):
                continue
            try:
                imported = sync_image_submissions(
                    document, history, ImageProcessor.get_image_size,
                    matting_result=lambda owner, submission, path: RESULT_PROCESSOR.sync(
                        owner, submission, path, self._report_matting_error),
                )
                opened = self._open_generated_results(document, imported)
                if opened:
                    self.app.push_success_message(_T("Result opened as a new image"))
                elif imported:
                    self.app.push_success_message(_T("Image edit result available for review"))
                publish_matting_candidates(document, history, self._published_matting_candidates)
            except (OSError, RuntimeError, ValueError) as error:
                logger.warning("Cannot import image-edit result: %s", error)
                self._error = _T("The image-edit result could not be imported.")

    def _open_generated_results(self, document: ImageDocument, candidate_ids: tuple[str, ...]) -> int:
        """Open generated images as new tabs; matting results stay candidates of their source."""
        registry = self.__dict__.get("document_registry")
        if registry is None:
            return 0
        opened = 0
        for candidate_id in candidate_ids:
            submission = next((item for item in document.submissions if item.candidate_id == candidate_id), None)
            candidate = next((item for item in document.candidates if item.id == candidate_id), None)
            if submission is None or candidate is None or candidate.kind != "image":
                continue
            self._open_result_document(registry, document, candidate, submission)
            document.reject_candidate(candidate_id)
            opened += 1
        return opened

    def _open_result_document(self, registry: ImageDocumentRegistry, document: ImageDocument,
                              candidate: ImageCandidate, submission: ImageSubmission) -> ImageDocument:
        """Open a result as its own image tab without activating it."""
        path = document.candidate_path(candidate.id)
        if candidate.kind == "image":
            # The durable history output is the same source a history card's Edit opens.
            history = self.app.client.history
            item = history.find_by_task_identity(submission.processing_identity or submission.task_id)
            output = item.get_output_file_image() if item is not None else ""
            if output and Path(output).is_file():
                path = Path(output)
        return registry.open(
            path, candidate.frame.width, candidate.frame.height,
            source_kind="history_result",
            source_owner_id=submission.task_id,
            target=ImageTarget("history_result", submission.task_id),
            activate=False,
        )

    def _open_candidate_project(self, candidate_id: str) -> None:
        """A result tile: open the result as its own image and make it the active tab."""
        document = self.document
        registry = self.__dict__.get("document_registry")
        if document is None or registry is None or not self._require_applied_pixel_preview():
            return
        candidate = next((item for item in document.candidates if item.id == candidate_id), None)
        submission = next((item for item in document.submissions if item.candidate_id == candidate_id), None)
        if candidate is None or submission is None:
            return
        # Keep the leaving tab's mask content for its unsaved-changes check.
        self._project_save_signature()

        def open_result() -> None:
            try:
                opened = self._open_result_document(registry, document, candidate, submission)
                document.reject_candidate(candidate_id)
            except (OSError, RuntimeError, ValueError) as error:
                logger.warning("Cannot open image-edit result: %s", error)
                self._error = _T("The image-edit result could not be opened.")
                return
            self._open_document(opened)

        if not self._schedule_action("open-image-result", open_result):
            logger.info("Opening an image result dropped behind %s", self._pending_action)
            self._error = _T("Wait for the current action to finish")

    def _canvas_native_pixels(self) -> tuple[str, np.ndarray] | None:
        """Document pixels for the zoomed-in canvas; a result preview shows its own file instead."""
        if self._preview_session is not None and not self._compare_current:
            return None
        return self._pixel_tools.native_pixels()

    def _leave_candidate_preview(self) -> None:
        if not hasattr(self, "_preview_session") or self._preview_session is None:
            return
        view_state = self._view_before_preview
        self._preview_candidate_id = ""
        self._preview_session = None
        self._view_before_preview = None
        self.canvas.reset()
        if self._preview_hole_dir is not None:
            self._preview_hole_dir.cleanup()
            self._preview_hole_dir = None
        if view_state is not None:
            self.canvas.restore_view_state(view_state)

    def _toggle_candidate_preview(self, candidate_id: str) -> None:
        if not self._require_applied_pixel_preview():
            return
        document = self.document
        if document is None or self.canvas._stroke is not None or self.canvas.path_gesture_active:
            return
        if self._preview_candidate_id == candidate_id:
            self._leave_candidate_preview()
            return
        if not self._checkpoint_session(force=True):
            return
        self._leave_candidate_preview()
        candidate = next((item for item in document.candidates if item.id == candidate_id), None)
        if candidate is None:
            return
        temporary = None
        # An outdated repair or matte can no longer be composited onto the image,
        # so it shows as the returned picture; Properties keeps Accept disabled.
        composited = candidate.kind != "image" and document.candidate_is_current(candidate)
        try:
            preview_path = document.candidate_path(candidate_id)
            if composited:
                preview = preview_matting_candidate if candidate.kind == "matting" else preview_repair_candidate
                pixels = preview(document, self._shared_elements(document), candidate_id)
                temporary = TemporaryDirectory(prefix="image-repair-preview-")
                preview_path = Path(temporary.name) / "repair-preview.png"
                _write_png(preview_path, pixels)
                if not preview_path.is_file() or not preview_path.stat().st_size:
                    raise OSError("Unable to write background-repair preview")
            replacement = EditSession(
                preview_path.as_posix(),
                document.state.frame.width if composited else candidate.frame.width,
                document.state.frame.height if composited else candidate.frame.height,
                self.session.model_name,
            )
            self._view_before_preview = self.canvas.capture_view_state(self.session)
            self._preview_candidate_id = candidate_id
            self._preview_hole_dir = temporary
            self._preview_session = replacement
            self.canvas.reset()
        except (KeyError, OSError, RuntimeError, ValueError) as error:
            if temporary is not None:
                temporary.cleanup()
            logger.warning("Cannot preview image-edit candidate: %s", error)
            self._error = _T("The image-edit result could not be previewed.")

    def _accept_candidate(self, candidate_id: str) -> None:
        document = self.document
        if document is None or not self._checkpoint_session(force=True):
            return
        try:
            candidate = next((item for item in document.candidates if item.id == candidate_id), None)
            if candidate is None:
                raise KeyError(candidate_id)
            if candidate.kind == "background_repair":
                accept_repair_result(document, self._shared_elements(document), candidate_id)
            elif candidate.kind == "matting":
                accept_matting_candidate(document, self._shared_elements(document), candidate_id)
            else:
                document.accept_candidate(candidate_id)
            self._sync_document_frame()
            self._error = ""
        except (KeyError, OSError, RuntimeError, ValueError) as error:
            logger.warning("Cannot accept image-edit candidate: %s", error)
            self._error = _T("The result is no longer based on the current image.")

    def _reject_candidate(self, candidate_id: str) -> None:
        document = self.document
        if document is None:
            return
        try:
            if self._preview_candidate_id == candidate_id:
                self._leave_candidate_preview()
            document.reject_candidate(candidate_id)
        except (OSError, RuntimeError, ValueError) as error:
            logger.warning("Cannot reject image-edit candidate: %s", error)
            self._error = _T("The image-edit result could not be discarded.")

    def _flush_error_toast(self) -> None:
        message = self._error_toast
        if message:
            self._error_toast = ""
            self.app.bubble_logger.push_error_message(message)

    def _canvas_toolbar_height(self, unit: float) -> float:
        theme = get_theme()
        control_height = decorated_control_metrics()[0]
        padding = max(6.0 * unit, theme.spacing.card_padding[1])
        border = max(1.0, theme.spacing.divider_thickness)
        return control_height + 2.0 * (padding + border)

    def _draw_body(self, unit: float) -> None:
        draw_workspace(self, unit)
        self._draw_image_size_dialog(unit)
        self._draw_canvas_size_dialog(unit)
        self._local_ai.draw_dialog(unit)
        self._draw_reference_picker()
        self._draw_close_confirm()

    def _draw_close_confirm(self) -> None:
        if self._show_close_confirm:
            imgui.open_popup(_CLOSE_CONFIRM_POPUP_ID)
            self._show_close_confirm = False
        dialog = self._close_dialog
        opened, closed = dialog.begin(self.app, "Save changes before closing?", "material_symbols/save")
        try:
            if not opened:
                return
            choice = ""
            if closed or imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, False):
                choice = "cancel"
            else:
                count = self._close_confirm_count if self._close_confirm_scope == "editor" else 1
                imgui.text_wrapped(
                    _T("This image has changes that are not saved to a project file.") if count <= 1
                    else _T("{count} images have changes that are not saved to project files.").format(count=count))
                dialog.gap(12.0)
                # Save stays first, where it has always been, so a habitual click never discards work.
                choice = dialog.actions((
                    DialogAction("save", _T("Save Project") if count <= 1 else _T("Save All"),
                                 "##ImageEditCloseSave", tone="primary"),
                    DialogAction("discard", _T("Close Without Saving"), "##ImageEditCloseDiscard"),
                    DialogAction("cancel", _T("Cancel"), "##ImageEditCloseCancel"),
                ))
            if choice:
                imgui.close_current_popup()
            if choice == "save":
                self._schedule_action("save-image-project-close", self._save_project_then_close)
            elif choice == "discard":
                self._schedule_action("discard-image-project-close", self._discard_from_close_confirm)
        finally:
            dialog.end()

    def _draw_image_size_dialog(self, unit: float) -> None:
        if self._show_image_size_dialog:
            imgui.open_popup("##WorkspaceImageSize")
            self._show_image_size_dialog = False

        imgui.set_next_window_size((320.0 * unit, 0.0), imgui.Cond.ALWAYS)
        with popup_surface():
            image_size_open = imgui.begin_popup("##WorkspaceImageSize")
        if image_size_open:
            try:
                frame = self.document.state.frame if self.document is not None else None
                cur_w = frame.width if frame is not None else self.session.image_width
                cur_h = frame.height if frame is not None else self.session.image_height

                imgui.text(_T("Image Size"))
                imgui.separator()
                imgui.text_disabled(f"{_T('Current Size:')} {cur_w} × {cur_h} px")
                imgui.spacing()

                # Unit selection: Pixels vs Percent
                avail_w = max(1.0, imgui.get_content_region_avail()[0])
                control_height = decorated_control_metrics()[0]
                units = [("pixels", _T("Pixels")), ("percent", _T("Percent"))]
                cur_unit_label = _T("Pixels") if self._image_size_unit == "pixels" else _T("Percent")
                imgui.text(_T("Dimensions"))
                changed_unit, sel_unit = self._image_size_unit_dropdown.size(avail_w, control_height).render(
                    cur_unit_label, units, self._image_size_unit)
                if changed_unit:
                    new_u = str(sel_unit)
                    if new_u != self._image_size_unit:
                        if new_u == "percent":
                            self._image_size_w = (self._image_size_w / cur_w) * 100.0
                            self._image_size_h = (self._image_size_h / cur_h) * 100.0
                        else:
                            self._image_size_w = (self._image_size_w / 100.0) * cur_w
                            self._image_size_h = (self._image_size_h / 100.0) * cur_h
                        self._image_size_unit = new_u

                # Width drag
                imgui.text(_T("Width"))
                fmt = "%.0f px" if self._image_size_unit == "pixels" else "%.1f %%"
                max_val = 8192.0 if self._image_size_unit == "pixels" else 8192.0 / cur_w * 100.0
                min_val = 1.0 if self._image_size_unit == "pixels" else 1.0 / cur_w * 100.0
                changed_w, nw = self._image_size_w_control.size(avail_w, control_height).range(
                    min_val, max_val).speed(1.0).fmt(fmt).render(self._image_size_w)
                if changed_w:
                    self._image_size_w = nw
                    if self._image_size_constrain:
                        if self._image_size_unit == "percent":
                            self._image_size_h = nw
                        else:
                            self._image_size_h = nw * cur_h / cur_w

                # Height drag
                imgui.text(_T("Height"))
                max_val_h = 8192.0 if self._image_size_unit == "pixels" else 8192.0 / cur_h * 100.0
                min_val_h = 1.0 if self._image_size_unit == "pixels" else 1.0 / cur_h * 100.0
                changed_h, nh = self._image_size_h_control.size(avail_w, control_height).range(
                    min_val_h, max_val_h).speed(1.0).fmt(fmt).render(self._image_size_h)
                if changed_h:
                    self._image_size_h = nh
                    if self._image_size_constrain:
                        if self._image_size_unit == "percent":
                            self._image_size_w = nh
                        else:
                            self._image_size_w = nh * cur_w / cur_h

                # Constrain proportions checkbox
                changed_constrain, nconstrain = imgui.checkbox(_T("Constrain proportions"), self._image_size_constrain)
                if changed_constrain:
                    self._image_size_constrain = nconstrain
                    if nconstrain:
                        if self._image_size_unit == "percent":
                            self._image_size_h = self._image_size_w
                        else:
                            self._image_size_h = self._image_size_w * cur_h / cur_w

                # Resampling method dropdown
                methods = [
                    ("bicubic", _T("Bicubic (smooth gradients)")),
                    ("nearest", _T("Nearest Neighbor (hard edges)")),
                    ("bilinear", _T("Bilinear")),
                ]
                cur_method_label = next((lbl for k, lbl in methods if k == self._image_size_method), _T("Bicubic (smooth gradients)"))
                imgui.text(_T("Resample"))
                changed_m, sel_m = self._image_size_method_dropdown.size(avail_w, control_height).render(
                    cur_method_label, methods, self._image_size_method)
                if changed_m:
                    self._image_size_method = str(sel_m)

                # Resulting size calculation
                if self._image_size_unit == "percent":
                    res_w = int(round(cur_w * self._image_size_w / 100.0))
                    res_h = int(round(cur_h * self._image_size_h / 100.0))
                else:
                    res_w = int(round(self._image_size_w))
                    res_h = int(round(self._image_size_h))

                imgui.spacing()
                exceeds = res_w > 8192 or res_h > 8192 or res_w < 1 or res_h < 1
                if exceeds:
                    theme = get_theme()
                    imgui.push_style_color(imgui.Col.TEXT, theme.palette.danger)
                    imgui.text_wrapped(_T("Resulting size exceeds 8192 px limit"))
                    imgui.pop_style_color()
                else:
                    imgui.text_disabled(f"{_T('Resulting Size:')} {res_w} × {res_h} px")

                imgui.spacing()
                gap = imgui.get_style().item_spacing[0]
                btn_w = (avail_w - gap) * 0.5
                imgui.begin_disabled(exceeds or self._pixel_tools.commit_pending)
                try:
                    if Button(self._secondary_button_style(), "##ImageSizeOK").size(btn_w, control_height).render(_T("OK")):
                        self._apply_image_size()
                        imgui.close_current_popup()
                finally:
                    imgui.end_disabled()
                imgui.same_line()
                if Button(self._secondary_button_style(), "##ImageSizeCancel").size(btn_w, control_height).render(_T("Cancel")):
                    imgui.close_current_popup()
            finally:
                imgui.end_popup()

    def _draw_canvas_size_dialog(self, unit: float) -> None:
        if self._show_canvas_size_dialog:
            imgui.open_popup("##WorkspaceCanvasSize")
            self._show_canvas_size_dialog = False

        imgui.set_next_window_size((320.0 * unit, 0.0), imgui.Cond.ALWAYS)
        with popup_surface():
            canvas_size_open = imgui.begin_popup("##WorkspaceCanvasSize")
        if canvas_size_open:
            try:
                frame = self.document.state.frame if self.document is not None else None
                cur_w = frame.width if frame is not None else self.session.image_width
                cur_h = frame.height if frame is not None else self.session.image_height

                imgui.text(_T("Canvas Size"))
                imgui.separator()
                imgui.text_disabled(f"{_T('Current Size:')} {cur_w} × {cur_h} px")
                imgui.spacing()

                avail_w = max(1.0, imgui.get_content_region_avail()[0])
                control_height = decorated_control_metrics()[0]

                # Relative checkbox
                changed_rel, nrel = imgui.checkbox(_T("Relative"), self._canvas_size_relative)
                if changed_rel:
                    self._canvas_size_relative = nrel
                    if nrel:
                        self._canvas_size_w = 0.0
                        self._canvas_size_h = 0.0
                    else:
                        self._canvas_size_w = float(cur_w)
                        self._canvas_size_h = float(cur_h)

                # Width drag
                imgui.text(_T("Width"))
                min_w = -float(cur_w - 1) if self._canvas_size_relative else 1.0
                max_w = float(8192 - cur_w) if self._canvas_size_relative else 8192.0
                changed_w, nw = self._canvas_size_w_control.size(avail_w, control_height).range(
                    min_w, max_w).speed(1.0).fmt("%.0f px").render(self._canvas_size_w)
                if changed_w:
                    self._canvas_size_w = nw

                # Height drag
                imgui.text(_T("Height"))
                min_h = -float(cur_h - 1) if self._canvas_size_relative else 1.0
                max_h = float(8192 - cur_h) if self._canvas_size_relative else 8192.0
                changed_h, nh = self._canvas_size_h_control.size(avail_w, control_height).range(
                    min_h, max_h).speed(1.0).fmt("%.0f px").render(self._canvas_size_h)
                if changed_h:
                    self._canvas_size_h = nh

                # Anchor 3x3 grid
                imgui.text(_T("Anchor"))
                grid_size = 28.0 * unit
                gap = 4.0 * unit
                anchors_grid = [
                    ("top_left", "nw", "↖"), ("top", "n", "↑"), ("top_right", "ne", "↗"),
                    ("left", "w", "←"), ("center", "c", "•"), ("right", "e", "→"),
                    ("bottom_left", "sw", "↙"), ("bottom", "s", "↓"), ("bottom_right", "se", "↘"),
                ]
                start_pos = imgui.get_cursor_screen_pos()
                for row in range(3):
                    for col in range(3):
                        idx = row * 3 + col
                        ank_key, _short, arrow = anchors_grid[idx]
                        btn_x = start_pos[0] + col * (grid_size + gap)
                        btn_y = start_pos[1] + row * (grid_size + gap)
                        imgui.set_cursor_screen_pos((btn_x, btn_y))
                        selected = self._canvas_size_anchor == ank_key
                        if Button(self._secondary_button_style(selected=selected), f"##CanvasAnchor{ank_key}").size(grid_size, grid_size).render(arrow):
                            self._canvas_size_anchor = ank_key
                imgui.set_cursor_screen_pos((start_pos[0], start_pos[1] + 3 * (grid_size + gap)))
                imgui.spacing()

                # Canvas extension color dropdown
                color_options = [
                    ("transparent", _T("Transparent")),
                    ("white", _T("White")),
                    ("black", _T("Black")),
                    ("custom", _T("Custom…")),
                ]
                cur_color_label = next((lbl for k, lbl in color_options if k == self._canvas_size_color_kind), _T("Transparent"))
                imgui.text(_T("Canvas extension color"))
                changed_col, sel_col = self._canvas_size_color_dropdown.size(avail_w, control_height).render(
                    cur_color_label, color_options, self._canvas_size_color_kind)
                if changed_col:
                    self._canvas_size_color_kind = str(sel_col)

                if self._canvas_size_color_kind == "custom":
                    changed_cust, cust = color_bar4("##CanvasCustomColor", _T("Custom Color"),
                                                    self._canvas_size_custom_color)
                    if changed_cust:
                        self._canvas_size_custom_color = cust

                # Resulting size calculation
                if self._canvas_size_relative:
                    res_w = int(round(cur_w + self._canvas_size_w))
                    res_h = int(round(cur_h + self._canvas_size_h))
                else:
                    res_w = int(round(self._canvas_size_w))
                    res_h = int(round(self._canvas_size_h))

                imgui.spacing()
                exceeds = res_w > 8192 or res_h > 8192 or res_w < 1 or res_h < 1
                if exceeds:
                    theme = get_theme()
                    imgui.push_style_color(imgui.Col.TEXT, theme.palette.danger)
                    imgui.text_wrapped(_T("Resulting size exceeds 8192 px limit"))
                    imgui.pop_style_color()
                else:
                    imgui.text_disabled(f"{_T('Resulting Size:')} {res_w} × {res_h} px")

                imgui.spacing()
                btn_gap = imgui.get_style().item_spacing[0]
                btn_w = (avail_w - btn_gap) * 0.5
                imgui.begin_disabled(exceeds or self._pixel_tools.commit_pending)
                try:
                    if Button(self._secondary_button_style(), "##CanvasSizeOK").size(btn_w, control_height).render(_T("OK")):
                        self._apply_canvas_size()
                        imgui.close_current_popup()
                finally:
                    imgui.end_disabled()
                imgui.same_line()
                if Button(self._secondary_button_style(), "##CanvasSizeCancel").size(btn_w, control_height).render(_T("Cancel")):
                    imgui.close_current_popup()
            finally:
                imgui.end_popup()


    def _draw_toolbar_rail(self, unit: float) -> None:
        self._handle_tool_shortcuts()
        self._handle_layer_shortcuts()
        draw_image_editor_rail(
            self.app, unit=unit, button_style=self._secondary_icon_style(),
            selected_style=self._selected_icon_style(), identifier_prefix="##ImageEditRail",
            tooltip_prefix="image-edit", rect_prefix="toolbar_rail",
            item_tooltip_prefix="image-edit:rail-", layout_rects=self.layout_rects,
            items=tuple(ImageEditorRailItem(tool.key, tool.icon, _T(tool.label),
                lambda value=tool.key: self._select_workspace_tool(value),
                self._selected_rail_tool() == tool.key, tool.shortcut,
                _T(tool.description) if tool.description else "") for tool in self.rail_tools()),
        )

    def rail_tools(self) -> tuple[WorkspaceTool, ...]:
        """Tools on the rail; the AI tool needs the backend, so offline training hides it."""
        return tuple(tool for tool in WORKSPACE_TOOLS if tool.key != "ai" or not self.training_offline)

    def _handle_tool_shortcuts(self) -> None:
        """Photoshop-style single-letter tool keys while the editor owns focus."""
        io = imgui.get_io()
        if (io.want_text_input or io.key_ctrl or io.key_alt or io.key_super or io.key_shift
                or not imgui.is_window_focused(imgui.FocusedFlags.ROOT_AND_CHILD_WINDOWS)
                or imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP)
                or self._pending_action or self._pixel_tools.gesture_active
                or self._elements_panel.canvas_gesture_active or self._crop_drag_grip is not None
                or self._text_dragging or self._text_typing or self._selection_tool.gesture_active):
            return
        for letter, key in _TOOL_SHORTCUT_KEYS:
            if imgui.is_key_pressed(key, False):
                tool = shortcut_tool(letter, self._selected_rail_tool(), self._last_cut_tool)
                if tool and tool != self._selected_rail_tool():
                    self._select_workspace_tool(tool)
                return

    def _handle_layer_shortcuts(self) -> None:
        """Photoshop layer keys: Ctrl+J/Shift+J, Ctrl+E/Shift+E, Ctrl+C/Shift+C/X/V, Ctrl+T, Delete clears the selection."""
        io = imgui.get_io()
        if (io.want_text_input or io.key_alt
                or not imgui.is_window_focused(imgui.FocusedFlags.ROOT_AND_CHILD_WINDOWS)
                or imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP)
                or self._pending_action or self._pixel_tools.gesture_active
                or self._elements_panel.canvas_gesture_active or self._crop_drag_grip is not None
                or self._text_dragging or self._text_typing):
            return
        command = io.key_ctrl or io.key_super
        if command and imgui.is_key_pressed(imgui.Key.KEY_O, False) and not io.key_shift:
            self._schedule_action("open-image-project", self._open_project_picker)
            return
        if self.document is None:
            return
        if command and imgui.is_key_pressed(imgui.Key.KEY_S, False) and not io.key_shift:
            self._apply_shortcut()
            return
        if not command:
            # AI-region and text tools own Delete for their own anchors/characters.
            if self._workspace_tool in ("pen", "ai", "text"):
                return
            if (imgui.is_key_pressed(imgui.Key.KEY_DELETE, False) or imgui.is_key_pressed(imgui.Key.KEY_BACKSPACE, False)):
                mask = self._selection_mask()
                if mask is not None:
                    self._elements_panel.queue_clear_selection(self.document, mask)
            return
        if imgui.is_key_pressed(imgui.Key.KEY_J, False):
            mask = self._selection_mask()
            if mask is not None:
                self._elements_panel.queue_layer_via_selection(self.document, mask, cut=io.key_shift)
            elif not io.key_shift:
                self._elements_panel.queue_layer_operation(self.document, "duplicate")
        elif imgui.is_key_pressed(imgui.Key.KEY_E, False):
            self._elements_panel.queue_layer_operation(self.document, "merge_visible" if io.key_shift else "merge_down")
        elif imgui.is_key_pressed(imgui.Key.KEY_C, False):
            self._elements_panel.queue_copy(self.document, self._layer_clipboard, self._selection_mask(),
                                            merged=io.key_shift)
        elif imgui.is_key_pressed(imgui.Key.KEY_X, False) and not io.key_shift:
            self._elements_panel.queue_copy(self.document, self._layer_clipboard, self._selection_mask(), cut=True)
        elif imgui.is_key_pressed(imgui.Key.KEY_V, False) and not io.key_shift:
            self._elements_panel.queue_paste(self.document, self._layer_clipboard)
        elif imgui.is_key_pressed(imgui.Key.KEY_T, False) and not io.key_shift:
            self._free_transform(self.document)
        elif self._preview_session is None:
            self._handle_selection_shortcuts(io.key_shift)

    def _free_transform(self, document: ImageDocument) -> None:
        # A selection floats onto its own layer first.
        mask = self._selection_mask()
        if mask is not None:
            self._elements_panel.queue_layer_via_selection(document, mask, cut=True)
        self._select_workspace_tool("transform")

    def draw_canvas_context_menu(self) -> None:
        """Right-click on the canvas: Photoshop-style edit, selection, layer and view commands."""
        io = imgui.get_io()
        if (imgui.is_mouse_clicked(imgui.MouseButton.RIGHT) and not io.key_alt and imgui.is_window_hovered()
                and self.document is not None and self._preview_session is None and not self._pending_action
                and not self._text_typing and not self._text_dragging and self._crop_drag_grip is None
                and not self._pixel_tools.gesture_active and not self._selection_tool.gesture_active
                and not self._elements_panel.canvas_gesture_active and not self.canvas.path_gesture_active):
            imgui.open_popup(_CANVAS_CONTEXT_POPUP)
        with popup_surface():
            opened = imgui.begin_popup(_CANVAS_CONTEXT_POPUP)
        if not opened:
            return
        try:
            document = self.document
            frame = self.selection_frame()
            if document is None or frame is None:
                imgui.close_current_popup()
                return
            self._canvas_context_items(document, frame)
        finally:
            imgui.end_popup()

    def _canvas_context_items(self, document: ImageDocument, frame: tuple[int, int]) -> None:
        panel = self._elements_panel
        layer = bool(panel.selected_element_id)
        selected = self.selection.active
        if imgui.menu_item(_T("Undo"), "Ctrl+Z", enabled=document.can_undo)[0]:
            self._request_history(redo=False)
        if imgui.menu_item(_T("Redo"), "Ctrl+Shift+Z", enabled=document.can_redo)[0]:
            self._request_history(redo=True)
        imgui.separator()
        if imgui.menu_item(_T("Cut"), "Ctrl+X", enabled=layer)[0]:
            panel.queue_copy(document, self._layer_clipboard, self._selection_mask(), cut=True)
        if imgui.menu_item(_T("Copy"), "Ctrl+C")[0]:
            panel.queue_copy(document, self._layer_clipboard, self._selection_mask())
        if imgui.menu_item(_T("Copy Merged"), "Ctrl+Shift+C")[0]:
            panel.queue_copy(document, self._layer_clipboard, self._selection_mask(), merged=True)
        if imgui.menu_item(_T("Paste"), "Ctrl+V")[0]:
            panel.queue_paste(document, self._layer_clipboard)
        if imgui.menu_item(_T("Clear"), "Delete", enabled=selected)[0]:
            mask = self._selection_mask()
            if mask is not None:
                panel.queue_clear_selection(document, mask)
        imgui.separator()
        if imgui.menu_item(_T("Select All"), "Ctrl+A")[0]:
            self._selection_tool.select_all(frame)
        if imgui.menu_item(_T("Deselect"), "Ctrl+D", enabled=selected)[0]:
            self._selection_tool.deselect()
        if imgui.menu_item(_T("Inverse"), "Ctrl+Shift+I", enabled=selected)[0]:
            self._selection_tool.invert(frame)
        imgui.separator()
        if imgui.menu_item(_T("New Layer"))[0]:
            panel.queue_new_layer(document)
        if imgui.menu_item(_T("Layer via Copy"), "Ctrl+J", enabled=selected or layer)[0]:
            mask = self._selection_mask()
            if mask is not None:
                panel.queue_layer_via_selection(document, mask, cut=False)
            else:
                panel.queue_layer_operation(document, "duplicate")
        if imgui.menu_item(_T("Layer via Cut"), "Ctrl+Shift+J", enabled=selected)[0]:
            mask = self._selection_mask()
            if mask is not None:
                panel.queue_layer_via_selection(document, mask, cut=True)
        if imgui.menu_item(_T("Delete Layer"), enabled=layer)[0]:
            panel.queue_layer_operation(document, "delete")
        if imgui.menu_item(_T("Merge Down"), "Ctrl+E", enabled=layer)[0]:
            panel.queue_layer_operation(document, "merge_down")
        if imgui.menu_item(_T("Free Transform"), "Ctrl+T", enabled=selected or layer)[0]:
            self._free_transform(document)
        imgui.separator()
        if imgui.menu_item(_T("Fit on Screen"))[0]:
            self.canvas.invalidate_fit()
        if imgui.menu_item(_T("Open"), "Ctrl+O")[0]:
            self._schedule_action("open-image-project", self._open_project_picker)
        if imgui.menu_item(_T("Apply"), "Ctrl+S", enabled=document.target.kind in APPLY_TARGET_KINDS)[0]:
            self._request_apply()
        if imgui.menu_item(_T("Save Project"))[0]:
            self._schedule_action("save-image-project", self._save_project_shortcut)

    def _selection_mask(self) -> np.ndarray | None:
        frame = self.selection_frame()
        return None if frame is None else self.selection.mask_for(*frame)

    def _handle_selection_shortcuts(self, shift: bool) -> None:
        """Ctrl+A all, Ctrl+D deselect, Ctrl+Shift+D reselect, Ctrl+Shift+I inverse."""
        frame = self.selection_frame()
        if frame is None or self._selection_tool.gesture_active:
            return
        if imgui.is_key_pressed(imgui.Key.KEY_A, False) and not shift:
            self._selection_tool.select_all(frame)
        elif imgui.is_key_pressed(imgui.Key.KEY_D, False):
            if shift:
                self._selection_tool.reselect(frame)
            else:
                self._selection_tool.deselect()
        elif imgui.is_key_pressed(imgui.Key.KEY_I, False) and shift:
            self._selection_tool.invert(frame)

    def selection_frame(self) -> tuple[int, int] | None:
        """Document frame size the pixel selection covers."""
        if self.document is None:
            return None
        frame = self.document.state.frame
        return int(frame.width), int(frame.height)

    def _request_wand_selection(self, point: tuple[float, float], operation: SelectionOperation) -> None:
        """Select the color region under ``point`` (document pixels) of the visible composite."""
        document = self.document
        frame = self.selection_frame()
        elements = self._elements_panel.document_elements() if document is not None else None
        if document is None or frame is None or elements is None:
            return
        settings = WandSettings(tolerance=self.magic_tolerance, sample_size=self.wand_sample_size,
                                contiguous=self.wand_contiguous, anti_alias=self.wand_anti_alias)
        uv = (point[0] / max(frame[0], 1), point[1] / max(frame[1], 1))

        def work() -> np.ndarray:
            return select_color_region(elements.composite_now()[1], uv, settings)

        def on_done(mask: np.ndarray) -> None:
            # The document or its frame may change while the worker runs.
            if self.document is document and self.selection_frame() == frame and mask.shape == (frame[1], frame[0]):
                self._selection_tool.apply_shape(mask, operation)

        def on_error(error: Exception) -> None:
            logger.warning("Magic wand selection failed: %s", error)
            self._error = _T(str(error))

        self._pixel_tools.run_background(work, on_done, on_error)

    def _request_object_selection(self, bounds: tuple[float, float, float, float], operation: SelectionOperation,
                                  tolerance: float) -> None:
        """Select the object inside ``bounds`` (document pixels) by matting off its surrounding color."""
        document = self.document
        frame = self.selection_frame()
        elements = self._elements_panel.document_elements() if document is not None else None
        if document is None or frame is None or elements is None:
            return
        box = (math.floor(bounds[0]), math.floor(bounds[1]), math.ceil(bounds[2]), math.ceil(bounds[3]))

        def work() -> np.ndarray:
            return box_color_mask(elements.composite_now()[1], box, tolerance=tolerance)[0]

        def on_done(mask: np.ndarray) -> None:
            if (self.document is document and self.selection_frame() == frame
                    and mask.shape == (frame[1], frame[0]) and mask.any()):
                self._selection_tool.apply_shape(mask, operation)

        def on_error(error: Exception) -> None:
            logger.warning("Object selection failed: %s", error)
            self._error = _T(str(error))

        self._pixel_tools.run_background(work, on_done, on_error)

    def _selection_to_ai_mask(self) -> None:
        """Turn the pixel selection into a new AI region the next AI edit repaints."""
        mask = self._selection_mask()
        if mask is None or not self._checkpoint_session(force=True):
            return
        session = self.session
        if (session.image_width, session.image_height) != (mask.shape[1], mask.shape[0]):
            return
        rows, columns = np.nonzero(mask)
        if not len(rows):
            return
        # The region label sits on the selection's centroid, in normalized image coordinates.
        anchor = (float(columns.mean() + 0.5) / mask.shape[1], float(rows.mean() + 0.5) / mask.shape[0])
        layer = session.add_layer(group_first_stroke=True)
        layer.add_selection(mask, anchor)
        self._checkpoint_session(force=True)
        self._select_workspace_tool("ai")

    def _work_path_session(self) -> EditSession:
        """The pen's work path, sized like the image; a new document or frame starts it over."""
        work = self._work_path
        session = self.session
        key = (self.document.id if self.document is not None else "", session.image_width, session.image_height)
        if key != self._work_path_key:
            self._work_path_key = key
            work.reset()
        work.image_path = session.image_path
        work.image_width = session.image_width
        work.image_height = session.image_height
        return work

    def _work_path_layer(self, _undo_group: str) -> MaskLayer:
        work = self._work_path_session()
        return work.active_layer or work.add_layer(record_undo=False)

    def _work_path_region(self) -> BezierPath | None:
        """The work path as a fillable region, or None while it encloses nothing."""
        layer = self._work_path_session().active_layer
        region = layer.vector_path.fill_region() if layer is not None else None
        return region if region is not None and region.subpaths else None

    def _rasterize_work_path_async(self, build: Callable[[np.ndarray], np.ndarray],
                                   adopt: Callable[[ImageDocument, np.ndarray], None]) -> None:
        """Rasterize the work path at the frame size on the pixel worker, then ``adopt`` the result."""
        document = self.document
        frame = self.selection_frame()
        region = self._work_path_region()
        if document is None or frame is None or region is None:
            return

        def work() -> np.ndarray:
            return build(rasterize_path(region, frame[0], frame[1]))

        def on_done(result: np.ndarray) -> None:
            # The document or its frame may change while the worker runs.
            if self.document is document and self.selection_frame() == frame:
                adopt(document, result)

        def on_error(error: Exception) -> None:
            logger.warning("Cannot rasterize the work path: %s", error)
            self._error = _T(str(error))

        self._pixel_tools.run_background(work, on_done, on_error)

    def _work_path_to_selection(self) -> None:
        """Load the work path as a pixel selection, combined by the selection operation."""
        operation = self._selection_tool.operation
        self._rasterize_work_path_async(
            lambda mask: mask, lambda _document, mask: self._selection_tool.apply_shape(mask, operation))

    def _fill_work_path(self) -> None:
        """Rasterize the work path into a new pixel layer filled with the foreground color."""
        color = self._pixel_tools.color
        rgb = np.rint(np.clip(np.asarray(color[:3], dtype=np.float32), 0.0, 1.0) * 255.0).astype(np.uint8)
        alpha = max(0.0, min(1.0, float(color[3])))

        def build(mask: np.ndarray) -> np.ndarray:
            rgba = np.empty((*mask.shape, 4), dtype=np.uint8)
            rgba[..., :3] = rgb
            rgba[..., 3] = np.rint(mask.astype(np.float32) * alpha).astype(np.uint8)
            return rgba

        def adopt(document: ImageDocument, rgba: np.ndarray) -> None:
            self._elements_panel.queue_raster_layer(document, rgba, name=_T("Path Fill"), label="Rasterize path")

        self._rasterize_work_path_async(build, adopt)

    def _work_path_drawable(self) -> bool:
        """The work path has a subpath with a segment to save as a vector layer."""
        layer = self._work_path_session().active_layer
        return layer is not None and any(len(subpath.anchors) >= 2 for subpath in layer.vector_path.subpaths)

    def _add_work_path_vector_layer(self) -> None:
        """Save the work path as a new editable vector layer filled or stroked with the foreground color."""
        layer = self._work_path_session().active_layer
        frame = self.selection_frame()
        if layer is None or frame is None or self.canvas.path_gesture_active:
            return
        path = path_from_bezier(layer.vector_path, frame[0], frame[1])
        if path:
            self._pixel_tools.add_vector_layer(path)

    def pen_edits_vector_layer(self) -> bool:
        """The pen's work path is the selected vector layer's path, so edits apply to that layer."""
        return self._vector_link is not None

    def sync_vector_link(self) -> None:
        """Bind the pen's work path to the selected vector layer, like Photoshop's shape-layer paths.

        Selecting a vector layer loads its path into the work path; each finished pen gesture
        (or path undo) re-renders the layer along the edited path.
        """
        if self._preview_session is not None:
            return
        if self._workspace_tool != "pen":
            # The loaded path belongs to the layer, not to a free work path; the pen reloads it on return.
            if self._vector_link is not None:
                self._vector_link = None
                self._clear_work_path()
            return
        elements = self._elements_panel.document_elements()
        identifier = self._elements_panel.selected_element_id
        info = (next((item for item in elements.elements() if item.id == identifier), None)
                if elements is not None and identifier else None)
        frame = self.selection_frame()
        if (elements is None or info is None or frame is None or info.locked
                or '"kind":"path"' not in info.shape_spec):
            if self._vector_link is not None:
                self._vector_link = None
                self._clear_work_path()
            return
        key = _vector_link_key(info)
        if key != self._vector_link:
            own = (self._vector_link is not None and self._vector_link[0] == info.id
                   and info.shape_spec == self._vector_link_staged)
            self._vector_link = key
            self._vector_link_staged = ""
            if not own and not self._load_vector_link(info, elements, frame):
                return
        work = self._work_path_session().active_layer
        if work is None or self.canvas.path_gesture_active or self._pixel_tools.commit_pending:
            return
        revision = (work.id, work.path_revision)
        if revision == self._vector_link_revision:
            return
        self._vector_link_revision = revision
        staged = self._pixel_tools.replace_vector_path(info, elements,
                                                       path_from_bezier(work.vector_path, frame[0], frame[1]))
        if staged is not None:
            self._vector_link_staged = staged

    def _load_vector_link(self, info: ElementInfo, elements: DocumentElements, frame: tuple[int, int]) -> bool:
        """Replace the work path with ``info``'s path; False (and the work path cleared) when it cannot load."""
        work = self._work_path_session()
        work.reset()
        self._vector_link_revision = ("", -1)
        try:
            spec = shape_spec_from_json(info.shape_spec)
            document = map_path(spec.path, lambda x, y: elements.element_to_document(info.id, x, y))
            path = bezier_from_path(document, frame[0], frame[1])
        except ValueError as error:
            self._error = _T(str(error))
            return False
        layer = work.add_layer(record_undo=False)
        layer.vector_path = path
        layer.path_changed()
        self._vector_link_revision = (layer.id, layer.path_revision)
        return True

    def _clear_work_path(self) -> None:
        if not self.canvas.path_gesture_active:
            self._work_path_session().reset()

    def _selected_rail_tool(self) -> str:
        if self._workspace_tool == "pixel_brush" and self._pixel_tools.erase and self._pixel_target_mode == "paint":
            return "eraser"
        return self._workspace_tool

    def _request_canvas_transform(self, *, rotation: int = 0, flip_horizontal: bool = False,
                                  flip_vertical: bool = False) -> None:
        """Rotate or mirror the whole document: pixels, layers and AI regions."""
        if self.document is None or self._preview_session is not None or self._pending_action:
            return
        if not self._require_applied_pixel_preview() or not self._checkpoint_session(force=True):
            return
        document = self.document
        try:
            elements = self._elements_panel.document_elements()
            if elements is None:
                return
            frame = document.state.frame
            turned = (rotation // 90) % 2 == 1
            width, height = (frame.height, frame.width) if turned else (frame.width, frame.height)
            session = transform_edit_session(
                self.session, document.current_path.as_posix(), rotation=rotation,
                flip_horizontal=flip_horizontal, flip_vertical=flip_vertical, output_size=(width, height))
            checkpoint = document.workspace / f"session-{uuid4().hex}.ihomask"
            save_session(session, checkpoint)
        except (OSError, RuntimeError, ValueError) as error:
            logger.warning("Cannot transform the image canvas: %s", error)
            self._error = _T(str(error))
            return

        def adopt_view() -> None:
            checkpoint.unlink(missing_ok=True)
            self.canvas.invalidate_fit()

        try:
            self._pixel_tools.stage_transform(
                elements, "Transform image", rotation=rotation, flip_horizontal=flip_horizontal,
                flip_vertical=flip_vertical, extra_resources={"mask_layers": checkpoint}, on_success=adopt_view)
        except (OSError, RuntimeError, ValueError) as error:
            checkpoint.unlink(missing_ok=True)
            self._error = _T(str(error))

    def _apply_crop(self) -> None:
        """Apply current crop bounds to document and AI region session."""
        if self.document is None or self._crop_bounds is None or self._pixel_tools.commit_pending:
            return
        if not self._require_applied_pixel_preview() or not self._checkpoint_session(force=True):
            return
        elements = self._elements_panel.document_elements()
        if elements is None:
            return
        frame = self.document.state.frame
        x0, y0, x1, y1 = self._crop_bounds
        left = max(0, min(frame.width - 1, int(round(x0))))
        top = max(0, min(frame.height - 1, int(round(y0))))
        right = max(left + 1, min(frame.width, int(round(x1))))
        bottom = max(top + 1, min(frame.height, int(round(y1))))
        if right <= left or bottom <= top:
            return

        try:
            cropped_session = crop_edit_session(
                self.session, self.document.current_path.as_posix(),
                left=left, top=top, right=right, bottom=bottom,
            )
            checkpoint = self.document.workspace / f"session-{uuid4().hex}.ihomask"
            save_session(cropped_session, checkpoint)
        except (OSError, RuntimeError, ValueError) as error:
            logger.warning("Cannot crop AI region session: %s", error)
            self._error = _T(str(error))
            return

        def adopt_view() -> None:
            checkpoint.unlink(missing_ok=True)
            self._crop_bounds = None
            self._crop_drag_grip = None
            self.canvas.invalidate_fit()

        snapshot = elements.current_state()

        def work() -> StagedCommit:
            state, w, h = DocumentElements.crop_state(snapshot, left, top, right, bottom)
            return elements.stage_commit(state, width=w, height=h, extra_resources={"mask_layers": checkpoint})

        try:
            self._pixel_tools.stage_work(work, "Crop image", on_success=adopt_view)
        except (OSError, RuntimeError, ValueError) as error:
            checkpoint.unlink(missing_ok=True)
            self._error = _T(str(error))

    def _cancel_crop(self) -> None:
        self._crop_bounds = None
        self._crop_drag_grip = None
        self._select_workspace_tool("transform")

    def _sync_selected_text_layer(self) -> None:
        """When in Text tool and a text layer is selected, load its spec and position."""
        if self._workspace_tool != "text" or self.document is None:
            return
        selected_id = self._elements_panel.selected_element_id
        if not selected_id:
            if self._text_loaded_element_id is not None:
                self._text_loaded_element_id = None
                self._text_editing_element_id = None
            return
        if selected_id == self._text_loaded_element_id:
            return
        elements = self._elements_panel.document_elements()
        if elements is None:
            return
        info = next((item for item in elements.elements() if item.id == selected_id), None)
        if info is None or not info.text_spec:
            self._text_loaded_element_id = selected_id
            self._text_editing_element_id = None
            return
        try:
            spec = text_spec_from_json(info.text_spec)
        except ValueError:
            self._text_loaded_element_id = selected_id
            self._text_editing_element_id = None
            return
        self._end_text_typing()
        self._text_content = spec.text
        self._text_size = spec.size
        self._text_color = spec.color
        self._text_weight = spec.weight
        self._text_align = spec.align
        self._text_line_spacing = spec.line_spacing
        self._text_letter_spacing = spec.letter_spacing
        self._text_anti_alias = spec.anti_alias
        self._text_point = (info.x, info.y)
        self._text_placement = TextPlacement(info.scale, info.rotation_degrees, info.flip_x, info.flip_y,
                                             info.vertical_scale)
        self._text_rendered_spec = None
        self._text_layout = None
        self._text_editing_element_id = selected_id
        self._text_loaded_element_id = selected_id

    def _sync_text_edit_preview(self) -> None:
        """Hide the text layer being re-edited so only its live preview shows."""
        editing = self._text_editing_element_id if self._workspace_tool == "text" else None
        document = self.document
        elements = self._elements_panel.document_elements() if document is not None else None
        if not editing or document is None or elements is None:
            if self._text_hidden_key is not None:
                self._text_hidden_key = None
                self._elements_panel.hold_canvas_preview(None)
            return
        key = (document.revision, editing)
        if key == self._text_hidden_key and self._elements_panel.canvas_preview_rgba is not None:
            return
        try:
            state = elements.element_update_state(editing, visible=False)
        except (KeyError, ValueError):
            self._text_hidden_key = None
            self._elements_panel.hold_canvas_preview(None)
            return
        self._text_hidden_key = key
        self._elements_panel.hold_canvas_preview(state)

    def _sync_text_edit_preview_release(self) -> None:
        if self._text_hidden_key is not None:
            self._text_hidden_key = None
            self._elements_panel.hold_canvas_preview(None)

    def take_text_edit_request(self) -> None:
        """Double-clicking a text layer with Select and Transform edits its text."""
        identifier = self._elements_panel.text_edit_request
        if identifier:
            self._elements_panel.text_edit_request = ""
            self.edit_text_layer_at(identifier)

    def edit_text_layer_at(self, identifier: str) -> bool:
        """Switch to the Text tool editing ``identifier`` when it is a text layer."""
        elements = self._elements_panel.document_elements()
        if elements is None:
            return False
        info = next((item for item in elements.elements() if item.id == identifier), None)
        if info is None or not info.text_spec or info.locked:
            return False
        if self._workspace_tool != "text":
            self._select_workspace_tool("text")
            if self._workspace_tool != "text":
                return False
        self._elements_panel.select_pixel_element(identifier, activate_transform=False)
        self._sync_selected_text_layer()
        return self._text_editing_element_id == identifier

    def _apply_add_text_layer(self) -> None:
        """Render text on main thread and stage as new pixel layer or update existing."""
        if self.document is None or self._pixel_tools.commit_pending or not self._text_content.strip():
            return
        elements = self._elements_panel.document_elements()
        if elements is None:
            return
        spec = self._text_spec(self._text_content)
        try:
            spec.validate()
            rgba = render_text_layout(spec)[0]
        except Exception as error:
            logger.warning("Failed to render text layer: %s", error)
            self._error = _T(str(error))
            return

        point = self._text_point or (0.0, 0.0)
        layer_name = self._text_content.strip()[:24]

        editing_id = self._text_editing_element_id
        is_updating = False
        if editing_id and any(item.id == editing_id and item.text_spec for item in elements.elements()):
            is_updating = True

        if is_updating and editing_id is not None:
            try:
                new_state = elements.replace_text_element_state(
                    editing_id, rgba, text_spec=spec.to_json(),
                    x=point[0], y=point[1], name=layer_name,
                )
            except ValueError as error:
                self._error = _T(str(error))
                return

            def on_success() -> None:
                # Reload the committed spec and placement; keep editing it,
                # hidden behind the live preview from this same frame.
                self._elements_panel.select_pixel_element(editing_id, activate_transform=False)
                self._text_loaded_element_id = None
                self._sync_selected_text_layer()
                self._sync_text_edit_preview()

            try:
                self._pixel_tools.stage_state(elements, new_state, "Edit text layer", on_success=on_success)
            except Exception as error:
                self._error = _T(str(error))
        else:
            try:
                new_state, new_id = elements.insert_element_state(
                    rgba, point[0], point[1], name=layer_name, text_spec=spec.to_json(),
                )
            except ValueError as error:
                self._error = _T(str(error))
                return

            def on_success() -> None:
                # Stay in the Text tool with the new layer as the edit target.
                self._elements_panel.select_pixel_element(new_id, activate_transform=False)
                self._text_loaded_element_id = None
                self._sync_selected_text_layer()
                self._sync_text_edit_preview()

            try:
                self._pixel_tools.stage_state(elements, new_state, "Add text layer", on_success=on_success)
            except Exception as error:
                self._error = _T(str(error))

    def _detach_text_from_layer(self) -> None:
        """Further edits create a new text layer; the current style is kept."""
        self._text_editing_element_id = None
        self._text_loaded_element_id = None
        self._text_placement = TextPlacement()
        if self._elements_panel.selected_element_id:
            self._elements_panel.select_pixel_element("", activate_transform=False)

    def _text_spec(self, text: str) -> TextSpec:
        return TextSpec(text=text, size=self._text_size, color=self._text_color, weight=self._text_weight,
                        line_spacing=self._text_line_spacing, align=self._text_align,
                        letter_spacing=self._text_letter_spacing, anti_alias=self._text_anti_alias)

    def _text_box_doc(self, local: tuple[float, float]) -> tuple[float, float]:
        """Document position of a layout-box point under the current placement."""
        crop = self._text_crop
        return self._text_placement.to_document(self._text_point or (0.0, 0.0), self._text_raster_size,
                                                (local[0] - crop[0], local[1] - crop[1]))

    def _draw_text_selection(self, draw_list: imgui.DrawList, layout: TextLayout,
                             to_screen: Callable[[tuple[float, float]], tuple[float, float]]) -> None:
        """Highlight the selected characters line by line under the text placement."""
        low, high = sorted(self._text_selection)
        high = min(high, len(layout.text))
        if low >= high:
            return
        color = imgui.get_color_u32((0.26, 0.52, 0.96, 0.45))
        start = 0
        for line in layout.lines:
            end = start + len(line)
            if start > high:
                break
            if end >= low:
                left = layout.caret(max(low, start))
                right_x = layout.caret(min(high, end))[0]
                if high > end:
                    # The selected line break shows as a short trailing block.
                    right_x += layout.font_size * 0.3
                if right_x > left[0]:
                    corners = [to_screen(self._text_box_doc(corner)) for corner in (
                        (left[0], left[1]), (right_x, left[1]),
                        (right_x, left[1] + left[2]), (left[0], left[1] + left[2]))]
                    draw_list.add_quad_filled(*corners, color)
            start = end + 1

    def _refresh_text_preview(self) -> None:
        """Re-rasterize the live text when its spec changes, keeping the box anchored."""
        text = self._text_content
        if self._text_typing and self._text_preedit:
            caret = min(max(self._text_caret, 0), len(text))
            text = text[:caret] + self._text_preedit + text[caret:]
        spec = self._text_spec(text)
        if spec == self._text_rendered_spec:
            return
        # Remember failed specs too, so invalid input is not re-rasterized every frame.
        self._text_rendered_spec = spec
        self._text_preview_revision += 1
        layout = TextLayout(spec)
        rgba: np.ndarray | None = None
        crop = (0, 0)
        if text.strip():
            try:
                spec.validate()
                rgba, crop = render_text_layout(spec)
            except (RuntimeError, ValueError) as error:
                logger.debug("Live text render skipped: %s", error)
                rgba, crop = None, (0, 0)
        size = (int(rgba.shape[1]), int(rgba.shape[0])) if rgba is not None else (layout.width, layout.height)
        if self._text_point is not None and self._text_layout is not None:
            # Keep the layout box's top-left where it was while the raster's crop changes.
            old_crop = self._text_crop
            anchor = self._text_placement.to_document(self._text_point, self._text_raster_size,
                                                      (-old_crop[0], -old_crop[1]))
            shift = self._text_placement.to_document((0.0, 0.0), size, (-crop[0], -crop[1]))
            self._text_point = (anchor[0] - shift[0], anchor[1] - shift[1])
        self._text_layout = layout
        self._text_crop = crop
        self._text_raster_size = size
        self._text_rendered_rgba = rgba
        if rgba is not None:
            self._text_preview.texture_rgba(rgba, self._text_preview_revision)
        else:
            self._text_preview.close()

    def _begin_text_typing(self) -> None:
        self._text_typing = True
        self._text_typing_origin = (self._text_spec(self._text_content), self._text_point)
        self._text_caret = len(self._text_content)
        self._text_pending_caret = self._text_caret
        self._text_focus_request = True
        self._text_preedit = ""

    def _start_text_at(self, point: tuple[float, float]) -> None:
        """Create an empty text whose first baseline starts at ``point`` and type into it."""
        self._end_text_typing()
        self._detach_text_from_layer()
        self._text_content = ""
        layout = TextLayout(self._text_spec(""))
        self._text_point = (point[0] - layout.padding, point[1] - layout.padding - layout.font_size)
        self._text_layout = None
        self._text_rendered_spec = None
        self._begin_text_typing()

    def _edit_text_typing(self, identifier: str, point: tuple[float, float]) -> None:
        if self.edit_text_layer_at(identifier):
            self._begin_text_typing()
            self._text_caret_click = point

    def _end_text_typing(self) -> None:
        if self._text_typing and self._text_input_id and int(imgui.get_active_id()) == self._text_input_id:
            imgui.clear_active_id()
        if self._text_preedit:
            self._text_rendered_spec = None
        self._text_typing = False
        self._text_pending_caret = None
        self._text_caret_click = None
        self._text_focus_request = False
        self._text_selecting = False
        self._text_select_anchor = None
        self._text_selection = (0, 0)
        self._text_pending_selection = None
        self._text_preedit = ""

    def _commit_text_typing(self) -> bool:
        """Leave typing, staging the text as a layer when it changed; True when staged."""
        staged = False
        if self._text_typing and self._text_content.strip() and not self._pixel_tools.commit_pending:
            spec, point = self._text_typing_origin
            if (self._text_editing_element_id is None or spec != self._text_spec(self._text_content)
                    or point != self._text_point):
                self._apply_add_text_layer()
                staged = self._pixel_tools.commit_pending
        self._end_text_typing()
        return staged

    def _text_type_callback(self, data: imgui.InputTextCallbackData) -> int:
        if self._text_pending_selection is not None:
            anchor, caret = self._text_pending_selection
            data.selection_start = _byte_index(data.buf, anchor)
            data.cursor_pos = data.selection_end = _byte_index(data.buf, caret)
            self._text_pending_selection = None
            self._text_pending_caret = None
        elif self._text_pending_caret is not None:
            data.cursor_pos = data.selection_start = data.selection_end = _byte_index(
                data.buf, self._text_pending_caret)
            self._text_pending_caret = None
        self._text_caret = _char_index(data.buf, data.cursor_pos)
        self._text_selection = (_char_index(data.buf, data.selection_start), _char_index(data.buf, data.selection_end))
        return 0

    def _reset_to_new_text(self) -> None:
        """Reset text editor to start creating a new layer."""
        self._end_text_typing()
        self._detach_text_from_layer()
        self._text_content = ""
        self._text_size = 64.0
        self._text_weight = "Bold"
        self._text_align = "left"
        self._text_line_spacing = 1.2
        self._text_letter_spacing = 0.0
        self._text_anti_alias = True
        self._text_color = (1.0, 1.0, 1.0, 1.0)
        self._text_rendered_spec = None
        self._text_layout = None
        if self.document is not None:
            frame = self.document.state.frame
            self._text_point = (float(frame.width) * 0.1, float(frame.height) * 0.1)
        else:
            self._text_point = (float(self.session.image_width) * 0.1, float(self.session.image_height) * 0.1)

    def _crop_frame_size(self) -> tuple[float, float]:
        if self.document is not None:
            frame = self.document.state.frame
            return float(frame.width), float(frame.height)
        return float(self.session.image_width), float(self.session.image_height)

    def _ensure_crop_bounds(self) -> tuple[float, float, float, float]:
        if self._crop_bounds is None:
            max_w, max_h = self._crop_frame_size()
            self._crop_bounds = (0.0, 0.0, max_w, max_h)
        return self._crop_bounds

    def _draw_crop_properties(self, unit: float) -> None:
        self._ensure_crop_bounds()
        imgui.text_wrapped(_T("Crop image"))
        imgui.text_wrapped(_T("Drag the crop frame on the canvas, then apply it from the options bar."))

    def draw_crop_options(self, row: OptionsRow) -> None:
        x0, y0, x1, y1 = self._ensure_crop_bounds()
        max_w, max_h = self._crop_frame_size()
        aspect_presets = [
            ("free", _T("Free")),
            ("1:1", "1:1"),
            ("4:3", "4:3"),
            ("3:2", "3:2"),
            ("16:9", "16:9"),
            ("original", _T("Original")),
        ]
        row.group()
        changed, selected = row.dropdown(self._crop_aspect_dropdown, aspect_presets, self._crop_aspect,
                                         width=96.0 * row.unit, key="crop:aspect")
        if changed:
            self._crop_aspect = selected
            ratio = get_aspect_ratio_value(self._crop_aspect, int(max_w), int(max_h))
            if ratio is not None:
                self._crop_bounds = apply_aspect_to_bounds((x0, y0, x1, y1), ratio, int(max_w), int(max_h))
                x0, y0, x1, y1 = self._crop_bounds
        w = max(1.0, x1 - x0)
        h = max(1.0, y1 - y0)
        reserve = (row.button_width(_T("Apply Crop")) + row.button_width(_T("Cancel")) + 3.0 * row.spacing())
        width = row.fit_width(4, reserve, low=70.0, high=110.0)
        row.group()
        changed, nx = row.drag(self._crop_x_control, x0, 0.0, max(0.0, max_w - w), fmt="%.0f", label="X",
                               speed=1.0, width=width, key="crop:x")
        if changed:
            self._crop_bounds = (nx, y0, nx + w, y1)
            x0, x1 = nx, nx + w
        changed, ny = row.drag(self._crop_y_control, y0, 0.0, max(0.0, max_h - h), fmt="%.0f", label="Y",
                               speed=1.0, width=width, key="crop:y")
        if changed:
            self._crop_bounds = (x0, ny, x1, ny + h)
            y0, y1 = ny, ny + h
        ratio = get_aspect_ratio_value(self._crop_aspect, int(max_w), int(max_h))
        changed, nw = row.drag(self._crop_w_control, w, 1.0, max(1.0, max_w - x0), fmt="%.0f", label="W",
                               speed=1.0, width=width, key="crop:w")
        if changed:
            nh = min(max_h - y0, nw / ratio if ratio is not None else h)
            if ratio is not None:
                nw = nh * ratio
            self._crop_bounds = (x0, y0, x0 + nw, y0 + nh)
            w, h = nw, nh
        changed, nh = row.drag(self._crop_h_control, h, 1.0, max(1.0, max_h - y0), fmt="%.0f", label="H",
                               speed=1.0, width=width, key="crop:h")
        if changed:
            nw = min(max_w - x0, nh * ratio if ratio is not None else w)
            if ratio is not None:
                nh = nw / ratio
            self._crop_bounds = (x0, y0, x0 + nw, y0 + nh)
        row.group()
        imgui.begin_disabled(self._pixel_tools.commit_pending)
        try:
            apply = row.button("##ApplyCrop", _T("Apply Crop"), key="crop:apply")
            cancel = row.button("##CancelCrop", _T("Cancel"), key="crop:cancel")
        finally:
            imgui.end_disabled()
        if apply:
            self._apply_crop()
        elif cancel:
            self._cancel_crop()

    def draw_text_options(self, row: OptionsRow) -> None:
        width = row.fit_width(4, 2.0 * 96.0 * row.unit + 3.0 * row.height, low=80.0, high=120.0)
        row.group()
        changed, size = row.drag(self._text_size_control, self._text_size, 4.0, 500.0, fmt="%.0f px",
                                 label=_T("Size"), speed=1.0, width=width, key="text:size")
        if changed:
            self._text_size = size
        changed, selected = row.dropdown(self._text_weight_dropdown, [(weight, _T(weight)) for weight in TEXT_WEIGHTS],
                                         self._text_weight, width=96.0 * row.unit, key="text:weight")
        if changed:
            self._text_weight = selected
        aligns = [("left", _T("Left")), ("center", _T("Center")), ("right", _T("Right"))]
        changed, selected = row.dropdown(self._text_align_dropdown, aligns, self._text_align,
                                         width=96.0 * row.unit, key="text:align")
        if changed:
            self._text_align = selected
        changed, spacing = row.drag(self._text_spacing_control, self._text_line_spacing, 0.8, 3.0, fmt="%.2f",
                                    label=_T("Line Spacing"), speed=0.05, width=width, key="text:line_spacing")
        if changed:
            self._text_line_spacing = spacing
        changed, tracking = row.drag(self._text_tracking_control, self._text_letter_spacing,
                                     MIN_LETTER_SPACING, MAX_LETTER_SPACING, fmt="%.0f", label=_T("Letter Spacing"),
                                     speed=1.0, width=width, key="text:letter_spacing")
        if changed:
            self._text_letter_spacing = tracking
        _changed, self._text_anti_alias = row.checkbox(_T("Anti-alias"), self._text_anti_alias,
                                                       key="text:anti_alias")
        row.group()
        changed, color = row.color4("##WorkspaceTextColor", self._text_color, key="text:color")
        if changed:
            self._text_color = color

    def activate_text_replacement(self) -> None:
        self._select_workspace_tool("text")
        self._text_replacement.active = True
        self._text_replacement.sync()

    def request_upscale(self) -> None:
        self._local_ai.request_upscale()

    def draw_text_layer_inspector(self, info: ElementInfo, unit: float) -> None:
        """Edit a selected text layer in place; a change applies once no control is being edited."""
        key = (info.id, info.text_spec)
        if self._inspector_text_key != key:
            try:
                spec = text_spec_from_json(info.text_spec)
            except ValueError:
                return
            pending = self._inspector_text_key is not None and self._inspector_text_key[0] == info.id
            # A commit of our own draft lands while the user keeps editing: keep the newer draft.
            if not (pending and self._inspector_text_attempt == spec and self._inspector_text_draft is not None):
                self._inspector_text_draft = spec
            self._inspector_text_key = key
            self._inspector_text_base = spec
            self._inspector_text_attempt = None
        draft = self._inspector_text_draft
        assert draft is not None
        imgui.text(_T("Text Layer"))
        height = decorated_control_metrics()[0]
        width = max(1.0, imgui.get_content_region_avail()[0])
        gap = imgui.get_style().item_spacing[0]
        controls = self._inspector_text_controls
        imgui.begin_disabled(info.locked)
        try:
            changed, text = self._styled_multiline("##InspectorTextInput", draft.text, (width, 72.0 * unit),
                                                   _T("Enter text here…"))
            if changed:
                draft = replace(draft, text=text)
            changed, size = controls["Size"].size(-1.0, height).range(4.0, MAX_TEXT_SIZE).speed(1.0).fmt(
                "%.0f px").text(_T("Size")).render(draft.size)
            if changed:
                draft = replace(draft, size=size)
            half = max(1.0, (width - gap) / 2)
            changed, weight = self._inspector_text_weight.size(half, height).render(
                _T(draft.weight), [(value, _T(value)) for value in TEXT_WEIGHTS], draft.weight)
            if changed:
                draft = replace(draft, weight=str(weight))
            imgui.same_line()
            aligns = [("left", _T("Left")), ("center", _T("Center")), ("right", _T("Right"))]
            changed, align = self._inspector_text_align.size(half, height).render(
                dict(aligns).get(draft.align, draft.align), aligns, draft.align)
            if changed:
                draft = replace(draft, align=str(align))
            changed, spacing = controls["LineSpacing"].size(-1.0, height).range(0.8, 3.0).speed(0.05).fmt(
                "%.2f").text(_T("Line Spacing")).render(draft.line_spacing)
            if changed:
                draft = replace(draft, line_spacing=spacing)
            changed, tracking = controls["LetterSpacing"].size(-1.0, height).range(
                MIN_LETTER_SPACING, MAX_LETTER_SPACING).speed(1.0).fmt("%.0f").text(_T("Letter Spacing")).render(
                draft.letter_spacing)
            if changed:
                draft = replace(draft, letter_spacing=tracking)
            changed, anti_alias = imgui.checkbox(_T("Anti-alias") + "##InspectorTextAntiAlias", draft.anti_alias)
            if changed:
                draft = replace(draft, anti_alias=anti_alias)
            changed, color = color_bar4("##InspectorTextColor", _T("Color"), draft.color)
            if changed:
                draft = replace(draft, color=color)
            self._inspector_text_draft = draft
            if draw_browser_button("##InspectorEditText", _T("Edit on Canvas"), width, unit=unit):
                identifier = info.id

                def edit() -> None:
                    self.edit_text_layer_at(identifier)

                self._schedule_action("edit-text-layer", edit)
            draw_item_tooltip(self.app, _T("Switch to the Text tool to edit this layer (T)"),
                              hover_key="image-edit:inspector-edit-text")
        finally:
            imgui.end_disabled()
        if (not info.locked and draft != self._inspector_text_attempt and draft != self._inspector_text_base
                and not imgui.is_any_item_active() and not self._pixel_tools.commit_pending):
            self._apply_text_inspector(info, draft)

    def _apply_text_inspector(self, info: ElementInfo, spec: TextSpec) -> None:
        self._inspector_text_attempt = spec
        elements = self._elements_panel.document_elements()
        if elements is None:
            return
        try:
            spec.validate()
            rgba = render_text_layout(spec)[0]
            state = elements.replace_text_element_state(info.id, rgba, text_spec=spec.to_json(), x=info.x,
                                                        y=info.y, name=spec.text.strip()[:24])
            self._pixel_tools.stage_state(elements, state, "Edit text layer")
        except Exception as error:
            logger.warning("Failed to update text layer: %s", error)
            self._error = _T(str(error))

    def _draw_text_properties(self, unit: float) -> None:
        width = imgui.get_content_region_avail()[0]
        gap = imgui.get_style().item_spacing[0]
        for index, (active, label) in enumerate(((False, "Text Layer"), (True, "Replace image text"))):
            if index:
                imgui.same_line()
            if draw_browser_button("##TextMode:" + str(active), _T(label), (width - gap) / 2,
                                   unit=unit, active=self._text_replacement.active == active):
                self._text_replacement.active = active
        if self._text_replacement.active:
            self._text_replacement.draw(unit, width, decorated_control_metrics()[0])
            return
        control_height = decorated_control_metrics()[0]
        avail_w = max(1.0, imgui.get_content_region_avail()[0])

        changed, text = self._styled_multiline(
            "##WorkspaceTextInput", self._text_content,
            (avail_w, 80.0 * unit), _T("Enter text here…"),
        )
        if changed:
            self._text_content = text

        imgui.spacing()
        disabled = self._pixel_tools.commit_pending or not self._text_content.strip()
        imgui.begin_disabled(disabled)
        try:
            editing_id = self._text_editing_element_id
            is_updating = False
            if editing_id and self.document is not None:
                elements = self._elements_panel.document_elements()
                if elements is not None and any(item.id == editing_id and item.text_spec for item in elements.elements()):
                    is_updating = True

            action_label = "Update Text Layer" if is_updating else "Add Text Layer"
            if Button(self._secondary_button_style(), "##AddTextLayerBtn").size(avail_w, control_height).render(_T(action_label)):
                self._apply_add_text_layer()
            if is_updating:
                if Button(self._secondary_button_style(), "##NewTextBtn").size(avail_w, control_height).render(_T("New Text")):
                    self._reset_to_new_text()
        finally:
            imgui.end_disabled()

    def _open_image_size_dialog(self) -> None:
        if self.document is None or self._pixel_tools.commit_pending:
            return
        frame = self.document.state.frame
        self._image_size_w = float(frame.width)
        self._image_size_h = float(frame.height)
        self._image_size_unit = "pixels"
        self._image_size_constrain = True
        self._image_size_method = "bicubic"
        self._show_image_size_dialog = True

    def _open_canvas_size_dialog(self) -> None:
        if self.document is None or self._pixel_tools.commit_pending:
            return
        frame = self.document.state.frame
        self._canvas_size_w = float(frame.width)
        self._canvas_size_h = float(frame.height)
        self._canvas_size_relative = False
        self._canvas_size_anchor = "center"
        self._canvas_size_color_kind = "transparent"
        self._canvas_size_custom_color = (1.0, 1.0, 1.0, 1.0)
        self._show_canvas_size_dialog = True

    def _apply_image_size(self) -> None:
        if self.document is None or self._pixel_tools.commit_pending:
            return
        if not self._require_applied_pixel_preview() or not self._checkpoint_session(force=True):
            return
        elements = self._elements_panel.document_elements()
        if elements is None:
            return
        frame = self.document.state.frame
        cur_w, cur_h = frame.width, frame.height

        if self._image_size_unit == "percent":
            target_w = max(1, min(8192, int(round(cur_w * self._image_size_w / 100.0))))
            target_h = max(1, min(8192, int(round(cur_h * self._image_size_h / 100.0))))
        else:
            target_w = max(1, min(8192, int(round(self._image_size_w))))
            target_h = max(1, min(8192, int(round(self._image_size_h))))

        if target_w == cur_w and target_h == cur_h:
            return

        method = self._image_size_method
        scale = target_w / cur_w

        try:
            transformed_session = transform_edit_session(
                self.session,
                self.document.current_path.as_posix(),
                scale=scale,
                output_size=(target_w, target_h),
            )
            checkpoint = self.document.workspace / f"session-{uuid4().hex}.ihomask"
            save_session(transformed_session, checkpoint)
        except (OSError, RuntimeError, ValueError) as error:
            logger.warning("Cannot transform AI region session: %s", error)
            self._error = _T(str(error))
            return

        def adopt_view() -> None:
            checkpoint.unlink(missing_ok=True)
            self.canvas.invalidate_fit()

        snapshot = elements.current_state()

        def work() -> StagedCommit:
            state, w, h = DocumentElements.image_size_state(snapshot, target_w, target_h, method=method)
            return elements.stage_commit(state, width=w, height=h, extra_resources={"mask_layers": checkpoint})

        try:
            self._pixel_tools.stage_work(work, "Image Size", on_success=adopt_view)
        except (OSError, RuntimeError, ValueError) as error:
            checkpoint.unlink(missing_ok=True)
            self._error = _T(str(error))

    def _apply_canvas_size(self) -> None:
        if self.document is None or self._pixel_tools.commit_pending:
            return
        if not self._require_applied_pixel_preview() or not self._checkpoint_session(force=True):
            return
        elements = self._elements_panel.document_elements()
        if elements is None:
            return
        frame = self.document.state.frame
        cur_w, cur_h = frame.width, frame.height

        if self._canvas_size_relative:
            target_w = max(1, min(8192, int(round(cur_w + self._canvas_size_w))))
            target_h = max(1, min(8192, int(round(cur_h + self._canvas_size_h))))
        else:
            target_w = max(1, min(8192, int(round(self._canvas_size_w))))
            target_h = max(1, min(8192, int(round(self._canvas_size_h))))

        if target_w == cur_w and target_h == cur_h:
            return

        anchor = self._canvas_size_anchor
        color_kind = self._canvas_size_color_kind
        if color_kind == "transparent":
            fill_rgba = (0, 0, 0, 0)
        elif color_kind == "white":
            fill_rgba = (255, 255, 255, 255)
        elif color_kind == "black":
            fill_rgba = (0, 0, 0, 255)
        else:
            r, g, b, a = self._canvas_size_custom_color
            fill_rgba = (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)), int(round(a * 255)))

        ox, oy = DocumentElements._anchor_offsets(anchor, cur_w, cur_h, target_w, target_h)

        try:
            resized_session = resize_canvas_edit_session(
                self.session,
                self.document.current_path.as_posix(),
                offset_x=ox,
                offset_y=oy,
                new_width=target_w,
                new_height=target_h,
            )
            checkpoint = self.document.workspace / f"session-{uuid4().hex}.ihomask"
            save_session(resized_session, checkpoint)
        except (OSError, RuntimeError, ValueError) as error:
            logger.warning("Cannot resize AI region session: %s", error)
            self._error = _T(str(error))
            return

        def adopt_view() -> None:
            checkpoint.unlink(missing_ok=True)
            self.canvas.invalidate_fit()

        snapshot = elements.current_state()

        def work() -> StagedCommit:
            state, w, h = DocumentElements.canvas_size_state(snapshot, target_w, target_h, anchor=anchor, fill_rgba=fill_rgba)
            return elements.stage_commit(state, width=w, height=h, extra_resources={"mask_layers": checkpoint})

        try:
            self._pixel_tools.stage_work(work, "Canvas Size", on_success=adopt_view)
        except (OSError, RuntimeError, ValueError) as error:
            checkpoint.unlink(missing_ok=True)
            self._error = _T(str(error))

    def _draw_crop_canvas(self, canvas: EditCanvas, session: EditSession, snap: SnapPoint | None = None) -> None:
        if self._crop_bounds is None or canvas._viewport is None:
            return
        io = imgui.get_io()
        if not io.want_text_input and not self._pixel_tools.commit_pending:
            if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, False):
                self._cancel_crop()
                return
            if imgui.is_key_pressed(imgui.Key.KEY_ENTER, False):
                self._apply_crop()
                return

        viewport = canvas._viewport
        display = canvas._display_size(session)
        origin = canvas.pan
        img_w = float(self.document.state.frame.width if self.document is not None else session.image_width)
        img_h = float(self.document.state.frame.height if self.document is not None else session.image_height)

        # Map document pixel bounds to screen coords
        x0, y0, x1, y1 = self._crop_bounds
        sx0 = origin[0] + x0 / img_w * display[0]
        sy0 = origin[1] + y0 / img_h * display[1]
        sx1 = origin[0] + x1 / img_w * display[0]
        sy1 = origin[1] + y1 / img_h * display[1]

        mouse = (float(io.mouse_pos[0]), float(io.mouse_pos[1]))
        doc_x = (mouse[0] - origin[0]) / max(display[0], 1e-6) * img_w
        doc_y = (mouse[1] - origin[1]) / max(display[1], 1e-6) * img_h
        if snap is not None:
            doc_x, doc_y = snap((doc_x, doc_y))

        inside_viewport = (viewport[0] <= mouse[0] < viewport[0] + viewport[2]
                           and viewport[1] <= mouse[1] < viewport[1] + viewport[3])
        inside_image = (origin[0] <= mouse[0] < origin[0] + display[0]
                        and origin[1] <= mouse[1] < origin[1] + display[1])
        hovered = inside_viewport and imgui.is_window_hovered(imgui.HoveredFlags.ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM)

        handle_radius_screen = 8.0
        handle_radius_doc = handle_radius_screen / max(display[0], 1e-6) * img_w

        cursor_map = {
            "nwse": imgui.MouseCursor.RESIZE_NWSE,
            "nesw": imgui.MouseCursor.RESIZE_NESW,
            "ew": imgui.MouseCursor.RESIZE_EW,
            "ns": imgui.MouseCursor.RESIZE_NS,
            "all": imgui.MouseCursor.RESIZE_ALL,
        }

        # Cursor logic: if dragging, keep grip's cursor; else if hovered, set cursor based on hit test
        active_grip = self._crop_drag_grip
        if active_grip is not None:
            c = crop_cursor(active_grip)
            if c is not None and c in cursor_map:
                imgui.set_mouse_cursor(cursor_map[c])
        elif hovered:
            h_grip = crop_hit_test(self._crop_bounds, (doc_x, doc_y), handle_radius_doc)
            c = crop_cursor(h_grip)
            if c is not None and c in cursor_map:
                imgui.set_mouse_cursor(cursor_map[c])

        # Double-click inside the box applies crop
        if (hovered and not self._pixel_tools.commit_pending
                and imgui.is_mouse_double_clicked(imgui.MouseButton.LEFT)):
            h_grip = crop_hit_test(self._crop_bounds, (doc_x, doc_y), handle_radius_doc)
            if h_grip == "move":
                self._apply_crop()
                return

        if hovered and imgui.is_mouse_clicked(imgui.MouseButton.LEFT) and not io.key_alt and not self._pixel_tools.commit_pending:
            grip = crop_hit_test(self._crop_bounds, (doc_x, doc_y), handle_radius_doc)
            if grip is not None:
                self._crop_drag_grip = grip
                self._crop_drag_start_bounds = self._crop_bounds
                self._crop_drag_start_point = (doc_x, doc_y)
            elif inside_image:
                self._crop_drag_grip = "new"
                self._crop_drag_start_bounds = self._crop_bounds
                self._crop_drag_start_point = (doc_x, doc_y)

        if self._crop_drag_grip is not None and self._crop_drag_start_bounds is not None and self._crop_drag_start_point is not None:
            if imgui.is_mouse_down(imgui.MouseButton.LEFT):
                ratio = get_aspect_ratio_value(self._crop_aspect, int(img_w), int(img_h))
                if self._crop_drag_grip == "new":
                    dx = abs(doc_x - self._crop_drag_start_point[0])
                    dy = abs(doc_y - self._crop_drag_start_point[1])
                    if dx > 4.0 or dy > 4.0:
                        self._crop_bounds = draw_crop_box(
                            self._crop_drag_start_point,
                            (doc_x, doc_y),
                            int(img_w),
                            int(img_h),
                            aspect_ratio=ratio,
                            shift=bool(io.key_shift),
                        )
                else:
                    self._crop_bounds = update_crop_drag(
                        self._crop_drag_start_bounds,
                        self._crop_drag_start_point,
                        (doc_x, doc_y),
                        self._crop_drag_grip,
                        int(img_w),
                        int(img_h),
                        aspect_ratio=ratio,
                        shift=bool(io.key_shift),
                    )
            else:
                if self._crop_drag_grip == "new":
                    dx = abs(doc_x - self._crop_drag_start_point[0])
                    dy = abs(doc_y - self._crop_drag_start_point[1])
                    if dx <= 4.0 and dy <= 4.0:
                        self._crop_bounds = self._crop_drag_start_bounds
                self._crop_drag_grip = None
                self._crop_drag_start_bounds = None
                self._crop_drag_start_point = None

        # Draw overlays
        draw_list = imgui.get_window_draw_list()
        draw_list.push_clip_rect((viewport[0], viewport[1]),
                                 (viewport[0] + viewport[2], viewport[1] + viewport[3]), True)
        try:
            dark = 0xAA000000
            # 4 dark outer rectangles
            # Top
            draw_list.add_rect_filled(origin, (origin[0] + display[0], sy0), dark)
            # Bottom
            draw_list.add_rect_filled((origin[0], sy1), (origin[0] + display[0], origin[1] + display[1]), dark)
            # Left
            draw_list.add_rect_filled((origin[0], sy0), (sx0, sy1), dark)
            # Right
            draw_list.add_rect_filled((sx1, sy0), (origin[0] + display[0], sy1), dark)

            # Crop border line
            border_col = 0xFFFFFFFF
            draw_list.add_rect((sx0, sy0), (sx1, sy1), border_col, 0.0, 0, 1.5)

            # Rule of thirds lines
            grid_col = 0x88FFFFFF
            cw = sx1 - sx0
            ch = sy1 - sy0
            draw_list.add_line((sx0 + cw / 3.0, sy0), (sx0 + cw / 3.0, sy1), grid_col, 1.0)
            draw_list.add_line((sx0 + cw * 2.0 / 3.0, sy0), (sx0 + cw * 2.0 / 3.0, sy1), grid_col, 1.0)
            draw_list.add_line((sx0, sy0 + ch / 3.0), (sx1, sy0 + ch / 3.0), grid_col, 1.0)
            draw_list.add_line((sx0, sy0 + ch * 2.0 / 3.0), (sx1, sy0 + ch * 2.0 / 3.0), grid_col, 1.0)

            # 8 handles
            h_size = 6.0
            for _name, (hx, hy) in crop_handles((sx0, sy0, sx1, sy1)):
                draw_list.add_rect_filled((hx - h_size, hy - h_size), (hx + h_size, hy + h_size), 0xFFFFFFFF)
                draw_list.add_rect((hx - h_size, hy - h_size), (hx + h_size, hy + h_size), 0xFF000000, 0.0, 0, 1.0)
        finally:
            draw_list.pop_clip_rect()

    def _cancel_text_typing(self) -> None:
        """Esc: restore the text, style and position from when typing began."""
        spec, point = self._text_typing_origin
        if spec is not None:
            self._text_content = spec.text
            self._text_size = spec.size
            self._text_color = spec.color
            self._text_weight = spec.weight
            self._text_line_spacing = spec.line_spacing
            self._text_letter_spacing = spec.letter_spacing
            self._text_anti_alias = spec.anti_alias
            self._text_align = spec.align
        self._text_point = point
        # The origin point already matches the origin raster; do not re-anchor.
        self._text_layout = None
        self._text_rendered_spec = None
        self._end_text_typing()

    def _draw_text_canvas(self, canvas: EditCanvas, session: EditSession) -> None:
        followup = self._text_followup
        if followup is not None and not self._pixel_tools.commit_pending:
            self._text_followup = None
            followup()
        self._sync_selected_text_layer()
        self._sync_text_edit_preview()
        io = imgui.get_io()
        viewport = canvas._viewport
        if viewport is None:
            return
        display = canvas._display_size(session)
        origin = canvas.pan
        img_w = float(self.document.state.frame.width if self.document is not None else session.image_width)
        img_h = float(self.document.state.frame.height if self.document is not None else session.image_height)

        mouse = (float(io.mouse_pos[0]), float(io.mouse_pos[1]))
        doc = ((mouse[0] - origin[0]) / max(display[0], 1e-6) * img_w,
               (mouse[1] - origin[1]) / max(display[1], 1e-6) * img_h)
        inside_viewport = (viewport[0] <= mouse[0] < viewport[0] + viewport[2]
                           and viewport[1] <= mouse[1] < viewport[1] + viewport[3])
        inside_image = origin[0] <= mouse[0] < origin[0] + display[0] and origin[1] <= mouse[1] < origin[1] + display[1]
        in_canvas = inside_viewport and imgui.is_window_hovered(imgui.HoveredFlags.ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM)
        hovered = in_canvas and inside_image

        def to_screen(point: tuple[float, float]) -> tuple[float, float]:
            return origin[0] + point[0] / img_w * display[0], origin[1] + point[1] / img_h * display[1]

        input_id = int(imgui.get_id(_TEXT_TYPE_INPUT))
        self._text_preedit = self.app.ime_preedit_text(input_id) if self._text_typing else ""
        if self._text_typing and int(imgui.get_active_id()) == input_id and not self._text_preedit:
            if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, False):
                self._cancel_text_typing()
            elif io.key_ctrl and (imgui.is_key_pressed(imgui.Key.KEY_ENTER, False)
                                  or imgui.is_key_pressed(imgui.Key.KEY_KEYPAD_ENTER, False)):
                self._commit_text_typing()

        self._refresh_text_preview()
        layout = self._text_layout
        point = self._text_point
        box_active = (layout is not None and point is not None
                      and (self._text_typing or bool(self._text_content.strip())))
        over_box = False
        near_box = False
        if box_active and in_canvas and layout is not None and point is not None:
            local = self._text_placement.to_local(point, self._text_raster_size, doc)
            box_x, box_y = local[0] + self._text_crop[0], local[1] + self._text_crop[1]
            over_box = 0.0 <= box_x <= layout.width and 0.0 <= box_y <= layout.height
            # A thin band around the box being typed moves it, as in Photoshop.
            band = (_TEXT_MOVE_BAND * ui_unit(self.app.screen_scale) * img_w / max(display[0], 1e-6)
                    / max(min(self._text_placement.scale, self._text_placement.vertical_scale), 1e-6))
            near_box = (self._text_typing and not over_box
                        and -band <= box_x <= layout.width + band and -band <= box_y <= layout.height + band)
        other_text = ""
        if hovered and not over_box and not self._text_dragging and self.document is not None:
            elements = self._elements_panel.document_elements()
            hit = elements.hit_test(doc[0], doc[1]) if elements is not None else None
            if hit and hit != self._text_editing_element_id and elements is not None and any(
                    item.id == hit and item.text_spec for item in elements.elements()):
                other_text = hit

        if self._text_dragging or near_box or (over_box and io.key_ctrl) or (
                self._text_typing and hovered and not over_box and not other_text):
            imgui.set_mouse_cursor(imgui.MouseCursor.RESIZE_ALL)
        elif over_box or other_text or self._text_selecting:
            imgui.set_mouse_cursor(imgui.MouseCursor.TEXT_INPUT)

        # Where this frame's live raster belongs, before a click can retarget the text.
        shown = (point, self._text_placement, self._text_raster_size) if point is not None else None
        if in_canvas and imgui.is_mouse_clicked(imgui.MouseButton.LEFT) and not io.key_alt:
            double = imgui.is_mouse_double_clicked(imgui.MouseButton.LEFT)
            if self._pixel_tools.commit_pending:
                # The first click of a double-click staged the typed text; the
                # second one starts a new text once that commit lands.
                if double and hovered and not over_box:
                    self._text_followup = lambda: self._start_text_at(doc)
            elif (near_box or (over_box and io.key_ctrl)) and point is not None:
                self._text_dragging = True
                self._text_drag_offset = (doc[0] - point[0], doc[1] - point[1])
                self._text_focus_request = self._text_typing
            elif over_box:
                if not self._text_typing:
                    self._begin_text_typing()
                self._text_caret_click = doc
                self._text_focus_request = True
                self._text_selecting = not self._text_preedit
                self._text_select_anchor = self._text_caret if io.key_shift and self._text_selecting else None
            elif other_text:
                # As in Photoshop, clicking existing text with the Type tool edits it.
                if self._commit_text_typing():
                    self._text_followup = lambda: self._edit_text_typing(other_text, doc)
                else:
                    self._edit_text_typing(other_text, doc)
            elif self._text_typing and not double and point is not None:
                # Dragging from outside the box moves it; releasing in place leaves typing mode.
                self._text_press = True
                self._text_drag_offset = (doc[0] - point[0], doc[1] - point[1])
            elif self._text_typing and not double:
                self._commit_text_typing()
            elif hovered:
                if self._commit_text_typing():
                    self._text_followup = lambda: self._start_text_at(doc)
                else:
                    self._start_text_at(doc)

        if self._text_press:
            if not self._text_typing:
                self._text_press = False
            elif imgui.is_mouse_down(imgui.MouseButton.LEFT):
                if imgui.is_mouse_dragging(imgui.MouseButton.LEFT):
                    self._text_press = False
                    self._text_dragging = True
                    self._text_focus_request = True
            else:
                self._text_press = False
                self._commit_text_typing()

        if self._text_dragging:
            if imgui.is_mouse_down(imgui.MouseButton.LEFT):
                self._text_point = (doc[0] - self._text_drag_offset[0], doc[1] - self._text_drag_offset[1])
            else:
                self._text_dragging = False

        # A click that started or switched a text invalidated the raster after it
        # was refreshed; draw it where it was until next frame's refresh, and
        # update the hidden layer now so next frame's canvas matches the new target.
        retargeted = self._text_rendered_spec is None
        if retargeted:
            self._sync_text_edit_preview()
        layout = self._text_layout
        point = self._text_point
        click = self._text_caret_click
        if click is not None and self._text_typing and layout is not None and point is not None:
            local = self._text_placement.to_local(point, self._text_raster_size, click)
            index = layout.index_at((local[0] + self._text_crop[0], local[1] + self._text_crop[1]))
            composing = len(self._text_preedit)
            if composing and index > self._text_caret + composing:
                index -= composing
            elif composing and index > self._text_caret:
                index = self._text_caret
            self._text_caret_click = None
            index = min(max(index, 0), len(self._text_content))
            if self._text_selecting and not composing:
                anchor = index if self._text_select_anchor is None else self._text_select_anchor
                self._text_select_anchor = anchor
                self._text_caret = index
                self._text_selection = (anchor, index)
                self._text_pending_selection = (anchor, index)
                self._text_pending_caret = None
            else:
                self._text_selecting = False
                self._text_caret = self._text_pending_caret = index
        elif self._text_selecting:
            anchor = self._text_select_anchor
            if (not imgui.is_mouse_down(imgui.MouseButton.LEFT) or not self._text_typing or anchor is None
                    or layout is None or point is None or self._text_preedit):
                self._text_selecting = False
            else:
                local = self._text_placement.to_local(point, self._text_raster_size, doc)
                index = min(max(layout.index_at((local[0] + self._text_crop[0], local[1] + self._text_crop[1])), 0),
                            len(self._text_content))
                if (anchor, index) != self._text_selection:
                    self._text_caret = index
                    self._text_selection = (anchor, index)
                    self._text_pending_selection = (anchor, index)
                    self._text_pending_caret = None

        caret_screen = (viewport[0], viewport[1])
        draw_list = imgui.get_window_draw_list()
        draw_list.push_clip_rect((viewport[0], viewport[1]),
                                 (viewport[0] + viewport[2], viewport[1] + viewport[3]), True)
        try:
            # Draw the live text with the edited layer's scale, rotation and flips.
            raster_at = shown if retargeted else (
                (point, self._text_placement, self._text_raster_size) if point is not None else None)
            if raster_at is not None and self._text_rendered_rgba is not None and self._text_preview.texture_id:
                corners = tuple(to_screen(corner) for corner in raster_at[1].corners(raster_at[0], raster_at[2]))
                draw_list.add_image_quad(self._text_preview.texture_id, *corners,
                                         (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), col=0xFFFFFFFF)
            box_active = (layout is not None and point is not None
                          and (self._text_typing or bool(self._text_content.strip())))
            if box_active and layout is not None:
                box = [to_screen(self._text_box_doc(corner)) for corner in (
                    (0.0, 0.0), (float(layout.width), 0.0),
                    (float(layout.width), float(layout.height)), (0.0, float(layout.height)))]
                draw_list.add_polyline(box, 0x8844AAFF, imgui.DrawFlags.CLOSED, 1.0)
            if self._text_typing and layout is not None and point is not None and not self._text_preedit:
                self._draw_text_selection(draw_list, layout, to_screen)
            if self._text_typing and layout is not None and point is not None:
                caret_x, caret_top, caret_height = layout.caret(self._text_caret + len(self._text_preedit))
                top = to_screen(self._text_box_doc((caret_x, caret_top)))
                bottom = to_screen(self._text_box_doc((caret_x, caret_top + caret_height)))
                caret_screen = top
                if int(imgui.get_time() * 2.0) % 2 == 0:
                    draw_list.add_line(top, bottom, 0xFF000000, 3.0)
                    draw_list.add_line(top, bottom, 0xFFFFFFFF, 1.0)
        finally:
            draw_list.pop_clip_rect()

        if not self._text_typing:
            return
        # A transparent native input owns the keyboard and IME; the canvas draws its text.
        imgui.set_cursor_screen_pos((min(max(caret_screen[0], viewport[0]), viewport[0] + viewport[2] - 2.0),
                                     min(max(caret_screen[1], viewport[1]), viewport[1] + viewport[3] - 2.0)))
        # The canvas button owns the mouse while it is down; focus the input
        # once it lets go, unless another control took the click.
        if self._text_focus_request and not imgui.is_mouse_down(imgui.MouseButton.LEFT):
            if int(imgui.get_active_id()) in (0, input_id):
                self.app.request_keyboard_focus()
                imgui.set_keyboard_focus_here()
            else:
                self._text_focus_request = False
        self._text_input_id = input_id
        # Begin() skips a child window started at alpha 0, which would disable
        # the multiline input; this alpha still rounds every color to transparent.
        imgui.push_style_var(imgui.StyleVar.ALPHA, _TEXT_TYPE_ALPHA)
        try:
            changed, text = imgui.input_text_multiline(_TEXT_TYPE_INPUT, self._text_content, (1.0, 1.0),
                                                       _TEXT_TYPE_FLAGS, self._text_type_callback)
        finally:
            imgui.pop_style_var()
        if changed and text != self._text_content:
            self._text_content = text
        # Losing activation (Alt+Tab) keeps typing mode; the next canvas click refocuses.
        if not imgui.is_item_active():
            return
        self._text_focus_request = False
        self.app.note_ime_caret(input_id, self._text_caret, self._text_preedit)
        self.app.publish_text_keyboard()
        if self._text_preedit and layout is not None and point is not None:
            start_x, line_top, line_height = layout.caret(self._text_caret)
            end_x = layout.caret(self._text_caret + len(self._text_preedit))[0]
            corners = [to_screen(self._text_box_doc(corner)) for corner in (
                (start_x, line_top), (end_x, line_top), (end_x, line_top + line_height),
                (start_x, line_top + line_height))]
            xs, ys = [corner[0] for corner in corners], [corner[1] for corner in corners]
            self.app.publish_ime_preedit_rects([((min(xs), min(ys)), (max(xs), max(ys)))])

    def _shared_elements(self, document: ImageDocument) -> DocumentElements:
        """The layer panel's instance for the open document, else a private one."""
        if document is self.document:
            elements = self._elements_panel.document_elements()
            if elements is not None:
                return elements
        return DocumentElements(document)

    def activate_slicing(self) -> None:
        """Enter the shared slicing workspace from a source-image shortcut."""
        self._select_workspace_tool("slices")
        self._elements_panel.prepare_slices()

    def _on_layer_added(self, identifier: str, blank: bool) -> None:
        # Photoshop: a new empty layer is ready to paint, a placed image is ready to transform.
        self._elements_panel.edit_target = "pixels"
        self._select_workspace_tool("pixel_brush" if blank else "transform")

    def _select_workspace_tool(self, tool: str) -> None:
        if tool == "eraser":
            # The eraser is the pixel brush removing alpha; one gesture path.
            self._elements_panel.edit_target = "pixels"
            self._select_workspace_tool("pixel_brush")
            self._pixel_tools.erase = True
            self._remember_tool()
            return
        if tool in ("fill", "gradient", "shape"):
            self._elements_panel.edit_target = "pixels"
        if tool == "pixel_brush":
            self._pixel_tools.erase = False
        if tool == "ai" and self.__dict__.get("training_offline", False):
            self._error = _T("AI actions are unavailable during this local practice.")
            return
        if (self._preview_session is not None or self.canvas._stroke is not None
                or self.canvas.path_gesture_active or self.canvas.wand_history_pending):
            return
        self._cancel_feather_preview()
        # Leaving the Type tool commits the typed text like Photoshop; keep that commit pending.
        staged = self._workspace_tool == "text" and tool != "text" and self._commit_text_typing()
        if not staged:
            self._pixel_tools.cancel()
        self._selection_tool.cancel()
        if tool == "crop":
            if self.document is not None:
                frame = self.document.state.frame
                self._crop_bounds = (0.0, 0.0, float(frame.width), float(frame.height))
            else:
                self._crop_bounds = (0.0, 0.0, float(self.session.image_width), float(self.session.image_height))
            self._crop_drag_grip = None
        elif self._workspace_tool == "crop":
            self._crop_bounds = None
            self._crop_drag_grip = None
        if tool == "text":
            self._text_loaded_element_id = None
            if self._text_point is None:
                if self.document is not None:
                    frame = self.document.state.frame
                    self._text_point = (float(frame.width) * 0.1, float(frame.height) * 0.1)
                else:
                    self._text_point = (float(self.session.image_width) * 0.1, float(self.session.image_height) * 0.1)
        elif self._workspace_tool == "text":
            self._text_editing_element_id = None
            self._text_loaded_element_id = None
            self._text_content = ""
            self._text_rendered_spec = None
            self._text_layout = None
            self._sync_text_edit_preview_release()
        self._workspace_tool = tool
        if tool == "text":
            # Load the selected text layer only once the tool is active; the
            # sync is a no-op for any other tool.
            self._sync_selected_text_layer()
        if tool in CUT_TOOLS:
            self._last_cut_tool = tool
        if tool == "ai" and self.session.active_layer is None:
            self._request_new_layer()
        self._show_properties = True
        self._panel_priority = "properties"
        self.edit_tool = {"pen": "pen", "ai": "brush"}.get(tool, "view")
        self._elements_panel.set_canvas_tool(tool if tool in ("transform", "slices") else None)
        self._sync_wand_settings()
        self._remember_tool()

    def _remember_tool(self) -> None:
        tool = self._selected_rail_tool()
        if tool != self._remembered_tool:
            self._remembered_tool = tool
            self._save_workspace_preferences()

    def _restore_remembered_tool(self) -> None:
        """Entering the editor resumes the tool the user last worked with."""
        tool = self._remembered_tool
        if tool == self._selected_rail_tool() or tool not in {item.key for item in self.rail_tools()}:
            return
        self._select_workspace_tool(tool)

    def _load_workspace_preferences(self) -> None:
        try:
            data = json.loads(self._workspace_preferences_path.read_text(encoding="utf-8"))
            if type(data) is not dict:
                return
            for name, low, high in (("layers_width", 180.0, 400.0), ("properties_width", 240.0, 520.0),
                                    ("open_images_height", 96.0, 360.0)):
                value = data.get(name)
                if type(value) in (int, float) and low <= value <= high:
                    if name == "layers_width":
                        self._layers_width = float(value)
                    elif name == "properties_width":
                        self._properties_width = float(value)
                    else:
                        self._open_images_height = float(value)
            if type(data.get("show_layers")) is bool:
                self._show_layers = data["show_layers"]
            if type(data.get("show_properties")) is bool:
                self._show_properties = data["show_properties"]
            if type(data.get("open_images_collapsed")) is bool:
                self._open_images_collapsed = data["open_images_collapsed"]
            if data.get("tool") in {tool.key for tool in WORKSPACE_TOOLS}:
                self._remembered_tool = data["tool"]
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError):
            logger.warning("Cannot restore image workspace layout preferences")

    def _save_workspace_preferences(self) -> None:
        data = dict(layers_width=self._layers_width, properties_width=self._properties_width,
                    show_layers=self._show_layers, show_properties=self._show_properties,
                    open_images_height=self._open_images_height,
                    open_images_collapsed=self._open_images_collapsed, tool=self._remembered_tool)
        path = self._workspace_preferences_path
        temporary = path.with_suffix(".tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps(data), encoding="utf-8")
            os.replace(temporary, path)
        except OSError:
            logger.warning("Cannot save image workspace layout preferences")
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def _view_control_widths(self, unit: float) -> tuple[float, ...]:
        """Widths of the zoom/background/pixel controls, in drawing order."""
        widths = [max(32.0 * unit, imgui.calc_text_size(_T(label))[0] + 20.0 * unit)
                  for label in ("Fit", "−", "+")]
        widths.append(imgui.calc_text_size("6400%")[0] + 20.0 * unit)
        widths += [130.0 * unit, 110.0 * unit]
        widths += [max(32.0 * unit, imgui.calc_text_size(_T(label))[0] + 20.0 * unit)
                   for label in ("Rulers", "Snap", "Clear Guides")]
        if self._preview_session is not None:
            widths.append(130.0 * unit)
        return tuple(widths)

    def view_controls_width(self, unit: float, gap: float) -> float:
        widths = self._view_control_widths(unit)
        return sum(widths) + gap * (len(widths) - 1)

    def view_control_rows(self, unit: float, gap: float, available: float, height: float,
                          *, leading_icons: int = 2) -> int:
        """Rows used by ``leading_icons`` square buttons plus the view controls wrapped in ``available``."""
        rows, x = 1, (height + gap) * leading_icons
        for width in self._view_control_widths(unit):
            if x > 0.0 and x + width > available:
                rows, x = rows + 1, 0.0
            x += width + gap
        return rows

    def draw_view_controls(self, x: float, y: float, height: float, gap: float, unit: float,
                           *, wrap_x: float, right: float) -> int:
        """Zoom, background and pixel-mode controls from ``(x, y)``.

        A control that would cross ``right`` starts a new row at ``wrap_x``.
        Returns the number of rows used.
        """
        widths = iter(self._view_control_widths(unit))
        rows = 1

        def place(width: float) -> tuple[float, float]:
            nonlocal x, y, rows
            if x > wrap_x and x + width > right:
                x, y = wrap_x, y + height + gap
                rows += 1
            position = (x, y)
            x += width + gap
            return position

        for label, action in (("Fit", "fit"), ("−", "out"), ("+", "in")):
            width = next(widths)
            imgui.set_cursor_screen_pos(place(width))
            clicked = Button(self._secondary_button_style(), "##WorkspaceNav" + action).size(width, height).render(_T(label))
            if clicked:
                if action == "fit":
                    self.canvas.invalidate_fit()
                else:
                    self.canvas.zoom_at_center(self._preview_session or self.session, 1.15 if action == "in" else 1.0 / 1.15)
            self._remember_item_rect("toolbar:" + action)
        width = next(widths)
        imgui.set_cursor_screen_pos(place(width))
        zoom = f"{self.canvas.zoom * 100:.0f}%"
        if Button(self._secondary_button_style(), "##WorkspaceNavactual").size(width, height).render(zoom):
            self.canvas.zoom_at_center(self._preview_session or self.session, 1.0 / max(self.canvas.zoom, 1e-6))
        self._remember_item_rect("toolbar:actual")
        draw_item_tooltip(self.app, _T("Reset to 100% view"), hover_key="image-edit:zoom-actual")
        backgrounds = ("checker", "dark", "light")
        label = {"checker": "Checkerboard", "dark": "Dark Background", "light": "Light Background"}[self.canvas.background_mode]
        width = next(widths)
        imgui.set_cursor_screen_pos(place(width))
        if Button(self._secondary_button_style(), "##WorkspaceBackgroundMode").size(width, height).render(_T(label)):
            self.canvas.background_mode = backgrounds[(backgrounds.index(self.canvas.background_mode) + 1) % 3]
        self._remember_item_rect("background_mode")
        pixel_label = "Show Pixels" if self.canvas.pixel_mode == "pixels" else "Smooth Preview"
        width = next(widths)
        imgui.set_cursor_screen_pos(place(width))
        if Button(self._secondary_button_style(selected=self.canvas.pixel_mode == "pixels"),
                  "##WorkspacePixelMode").size(width, height).render(_T(pixel_label)):
            self.canvas.pixel_mode = "smooth" if self.canvas.pixel_mode == "pixels" else "pixels"
        self._remember_item_rect("pixel_mode")
        draw_item_tooltip(self.app, _T("At 100% zoom and above, show exact pixels with a pixel grid"),
                          hover_key="image-edit:pixel-mode")
        rulers = self._rulers
        for label, ident, selected in (("Rulers", "rulers", rulers.show_rulers), ("Snap", "snap", rulers.snap_enabled),
                                       ("Clear Guides", "clear_guides", False)):
            width = next(widths)
            imgui.set_cursor_screen_pos(place(width))
            if Button(self._secondary_button_style(selected=selected),
                      "##Workspace" + ident).size(width, height).render(_T(label)):
                if ident == "rulers":
                    rulers.show_rulers = not rulers.show_rulers
                elif ident == "snap":
                    rulers.snap_enabled = not rulers.snap_enabled
                else:
                    rulers.clear()
            self._remember_item_rect(ident)
            if ident == "rulers":
                draw_item_tooltip(self.app, _T("Drag from a ruler to add a guide; Ctrl+drag a guide to move it, "
                                               "drop it on a ruler to delete it"), hover_key="image-edit:rulers")
        self._compare_current = False
        if self._preview_session is not None:
            width = next(widths)
            imgui.set_cursor_screen_pos(place(width))
            Button(self._secondary_button_style(), "##WorkspaceCompare").size(width, height).render(_T("Hold to compare"))
            self._compare_current = imgui.is_item_active()
            self._remember_item_rect("compare")
        return rows

    def _draw_pixel_properties(self, unit: float) -> None:
        self._pixel_tools.draw_properties(unit, mode=self._pixel_mode(),
                                          variant="shape" if self._workspace_tool == "shape" else "bucket")

    def _draw_matting_action(self, unit: float) -> None:
        if self.training_offline:
            return
        document = self.document
        if document is None:
            return
        target = self._elements_panel.selected_element_id or BACKGROUND
        # Same rule as submit_matting: only a request still running blocks a
        # retry; finished, failed or history-deleted tasks never lock the button.
        history = self.app.client.history
        pending = any(item.kind == "matting" and item.target_element_id == target
                      and item.base_revision == document.revision
                      and item.status in ("pending", "unknown") and matting_in_flight(item, history)
                      for item in document.submissions)
        submitting = self._pending_action == "remove-background" or any(
            item.kind == "matting" and item.target_element_id == target and matting_preparing(item)
            for item in document.submissions)
        imgui.begin_disabled(bool(self._pending_action) or pending or self._preview_session is not None)
        if Button(self._secondary_button_style(), "##WorkspaceRemoveBackground").size(
            -1.0, decorated_control_metrics()[0],
        ).render(_T("Remove Background ({cost} credits)").format(cost=matting_price_display())):
            self._schedule_action("remove-background", lambda: self._submit_matting(target))
        self._remember_item_rect("remove_background")
        imgui.end_disabled()
        if submitting:
            # Drawn outside the disabled scope so the arc keeps full contrast.
            bmin, bmax = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            side = bmax[1] - bmin[1]
            draw_loading_spinner(imgui.get_window_draw_list(), (bmax[0] - side, bmin[1]), (bmax[0], bmax[1]),
                                 unit=unit)
        tips = [_T("Remove background from current layer" if target != BACKGROUND
                   else "Remove background from document background"),
                _T("Review the original-size transparent result before applying it.")]
        if pending:
            tips.append(_T("Already submitted for this version. Review the result tray."))
        draw_item_tooltip(self.app, _T("Cloud model: Sunburst · 2K output"), tips,
                          hover_key="image-edit:remove-background")

    def _apply_path_to_pixel_mask(self, source_layer_id: str, *, kind: str = "path") -> None:
        document = self.document
        target = self._elements_panel.selected_element_id
        layer = next((item for item in self.session.layers if item.id == source_layer_id), None)
        if document is None or not target or layer is None or not self._checkpoint_session(force=True):
            return
        try:
            elements = self._shared_elements(document)
            if kind == "selection":
                elements.apply_selection_mask(target,
                    layer.mask(document.state.frame.width, document.state.frame.height), source_layer_id=layer.id)
            else:
                elements.apply_path_mask(target, layer.vector_path,
                    feather_pixels=layer.path_feather_pixels, source_layer_id=layer.id)
            self._sync_document_frame()
            self._elements_panel.edit_target = "mask"
            self._select_workspace_tool("pixel_brush")
        except (KeyError, OSError, RuntimeError, ValueError) as error:
            logger.warning("Cannot update linked layer mask: %s", error)
            self._error = _T(str(error))

    def _draw_path_mask_actions(self, unit: float) -> None:
        document = self.document
        target = self._elements_panel.selected_element_id
        if document is None or not target:
            return
        elements = self._elements_panel.document_elements()
        if elements is None:
            return
        info = next((item for item in elements.elements() if item.id == target), None)
        if info is None:
            return
        active = self.session.active_layer
        has_path = active is not None and any(path.closed for path in active.vector_path.subpaths)
        height = decorated_control_metrics()[0]
        imgui.begin_disabled(not has_path or info.locked)
        if Button(self._secondary_button_style(), "##UseActivePathMask").size(-1.0, height).render(_T("Use Active Path as Layer Mask")):
            identifier = active.id
            self._schedule_action("apply-path-mask", lambda: self._apply_path_to_pixel_mask(identifier))
        imgui.end_disabled()
        if info.mask_source_layer_id:
            linked = (info.mask_source_kind in ("path", "selection")
                      and any(item.id == info.mask_source_layer_id for item in self.session.layers))
            imgui.begin_disabled(not linked or info.locked)
            if Button(self._secondary_button_style(), "##RefreshPathMask").size(-1.0, height).render(_T("Refresh Linked Mask")):
                identifier = info.mask_source_layer_id
                kind = info.mask_source_kind
                self._schedule_action("refresh-path-mask", lambda: self._apply_path_to_pixel_mask(identifier, kind=kind))
            imgui.end_disabled()
            imgui.text_wrapped(_T("Edit the source path or selection, then refresh this mask. Source pixels remain editable."))

    def request_background_removal(self) -> ImageSubmission | None:
        """Return the submitted matte identity; opening a document is not success."""
        return self._submit_matting(BACKGROUND)

    def _report_matting_error(self, message: str) -> None:
        if not self.app.is_closed():
            self._error = _T(message)

    def _submit_matting(self, target: str) -> ImageSubmission | None:
        if self.__dict__.get("training_offline", False):
            self._error = _T("AI actions are unavailable during this local practice.")
            return
        if self.document is None or not self._checkpoint_session(force=True):
            return
        account = self.app.state
        document = self.document
        client = self.app.client

        def is_current() -> bool:
            return (not self.app.is_closed() and self.document is document
                    and self.app.state is account)

        def dispatch(path: str, task_id: str) -> str | None:
            return start_model_matting(document, Path(path), task_id, client=client,
                account=account, report_error=self._report_matting_error, is_current=is_current)

        try:
            self._error = ""
            return submit_matting(document, self._shared_elements(document), target, dispatch, grayscale=True,
                in_flight=lambda submission: matting_in_flight(submission, client.history))
        except (KeyError, OSError, RuntimeError, ValueError) as error:
            logger.warning("Cannot submit background removal: %s", error)
            self._error = _T(str(error))

    def draw_brush_options(self, row: OptionsRow, prefix: str, *, dynamics: bool = False,
                           symmetry: bool = False, trailing: float = 0.0) -> None:
        """The one brush every painting tool shares, laid out like Photoshop's brush options bar.

        ``dynamics`` adds flow, airbrush and pen pressure for tools that lay
        dabs; ``symmetry`` adds the mirror axes for paint and mask strokes;
        ``trailing`` is the width the caller draws after the brush controls.
        """
        brush = self.brush
        toggle = row.height * 1.4
        pressure, airbrush = _T("Pressure"), _T("Airbrush")
        # Each divider group widens its gap from 6 to 7 + 1 + 7 units; toggles bring their own gaps.
        reserve = toggle + trailing + 3.0 * (8.0 * row.unit + 1.0) + 6.0 * row.unit
        if dynamics:
            reserve += 2.0 * row.button_width(pressure) + row.button_width(airbrush) + 18.0 * row.unit
        width = row.fit_width(5 if dynamics else 4, reserve, low=80.0, high=120.0)
        row.group()
        changed, value = row.drag(self._radius_control, brush.radius_pixels, MIN_BRUSH_RADIUS_PIXELS,
                                  MAX_BRUSH_RADIUS_PIXELS, fmt="%.0f px", label=_T("Size"), speed=1.0,
                                  width=width, key=prefix + "size")
        if changed:
            brush.radius_pixels = clamp_brush_radius(value)
        if dynamics and self._brush_toggle(row, "##BrushPressureSize", pressure, brush.pressure_size,
                                           "Pen pressure controls size", prefix + "pressure_size"):
            brush.pressure_size = not brush.pressure_size
        changed, value = row.drag(self._hardness_control, brush.hardness * 100.0, 0, 100, fmt="%.0f%%",
                                  label=_T("Hardness"), speed=1.0, width=width, key=prefix + "hardness")
        if changed:
            brush.hardness = min(1.0, max(0.0, value / 100.0))
        row.group()
        changed, value = row.drag(self._strength_control, brush.strength * 100.0, 0, 100, fmt="%.0f%%",
                                  label=_T("Opacity" if dynamics else "Strength"), speed=1.0, width=width,
                                  key=prefix + "strength")
        if changed:
            brush.strength = min(1.0, max(0.0, value / 100.0))
        if dynamics:
            if self._brush_toggle(row, "##BrushPressureOpacity", pressure, brush.pressure_opacity,
                                  "Pen pressure controls opacity", prefix + "pressure_opacity"):
                brush.pressure_opacity = not brush.pressure_opacity
            changed, value = row.drag(self._flow_control, brush.flow * 100.0, 1, 100, fmt="%.0f%%",
                                      label=_T("Brush Flow"), speed=1.0, width=width, key=prefix + "flow")
            if changed:
                brush.flow = min(1.0, max(0.01, value / 100.0))
            if self._brush_toggle(row, "##BrushAirbrush", airbrush, brush.airbrush,
                                  "Airbrush: paint keeps building up while the button is held",
                                  prefix + "airbrush"):
                brush.airbrush = not brush.airbrush
        row.group()
        changed, value = row.drag(self._smoothing_control, brush.smoothing * 100.0, 0, 100, fmt="%.0f%%",
                                  label=_T("Smoothing"), speed=1.0, width=width, key=prefix + "smoothing")
        if changed:
            brush.smoothing = min(1.0, max(0.0, value / 100.0))
        if row.button("##BrushSmoothingOptions", "…", width=toggle, key=prefix + "smoothing_options"):
            imgui.open_popup("##BrushSmoothingOptionsPopup")
            imgui.set_next_window_pos((imgui.get_item_rect_min()[0], imgui.get_item_rect_max()[1] + 2.0 * row.unit))
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Smoothing Options"))
        self._draw_smoothing_options(brush)
        if symmetry:
            row.group()
            modes = {"off": "Symmetry Off", "vertical": "Vertical", "horizontal": "Horizontal", "both": "Both Axes"}
            items = [(mode, _T(modes[mode])) for mode in SYMMETRY_MODES]
            changed, selected = row.dropdown(self._symmetry_dropdown, items, brush.symmetry,
                                             width=112.0 * row.unit, key=prefix + "symmetry")
            if changed and selected in SYMMETRY_MODES:
                brush.symmetry = SYMMETRY_MODES[SYMMETRY_MODES.index(selected)]
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Paint Symmetry"))

    @staticmethod
    def _brush_toggle(row: OptionsRow, ident: str, text: str, enabled: bool, tooltip: str, key: str) -> bool:
        clicked = row.button(ident, text, selected=enabled, key=key)
        if imgui.is_item_hovered():
            request_item_tooltip(_T(tooltip))
        return clicked

    @staticmethod
    def _draw_smoothing_options(brush: BrushSettings) -> None:
        with popup_surface():
            opened = imgui.begin_popup("##BrushSmoothingOptionsPopup")
        if not opened:
            return
        try:
            imgui.text_disabled(_T("Smoothing Options"))
            imgui.separator()
            changed, value = imgui.checkbox(_T("Pulled String Mode"), brush.smoothing_pulled_string)
            if changed:
                brush.smoothing_pulled_string = value
            changed, value = imgui.checkbox(_T("Stroke Catch-Up"), brush.smoothing_catch_up)
            if changed:
                brush.smoothing_catch_up = value
            changed, value = imgui.checkbox(_T("Catch-Up on Stroke End"), brush.smoothing_catch_up_on_end)
            if changed:
                brush.smoothing_catch_up_on_end = value
            changed, value = imgui.checkbox(_T("Adjust for Zoom"), brush.smoothing_adjust_for_zoom)
            if changed:
                brush.smoothing_adjust_for_zoom = value
        finally:
            imgui.end_popup()

    def draw_wand_options(self, row: OptionsRow) -> None:
        row.group()
        changed, value = row.drag(self._tolerance_control, float(self.magic_tolerance), 0, 255, fmt="%d",
                                  label=_T("Tolerance"), speed=1.0, width=120.0 * row.unit, key="wand:tolerance")
        if changed:
            self.magic_tolerance = int(value)
        row.group()
        row.label(_T("Sample Size"))
        for size, label in ((1, "Point"), (3, "3×3"), (5, "5×5")):
            if row.button(f"##ImageEditWandSample{size}", _T(label), selected=self.wand_sample_size == size):
                self.wand_sample_size = size
        row.group()
        changed, contiguous = row.checkbox(_T("Contiguous"), self.wand_contiguous, key="wand:contiguous")
        if changed:
            self.wand_contiguous = contiguous
        changed, anti_alias = row.checkbox(_T("Anti-alias"), self.wand_anti_alias, key="wand:anti_alias")
        if changed:
            self.wand_anti_alias = anti_alias
        self._sync_wand_settings()

    def _pixel_mode(self) -> PixelToolMode:
        tool = self._workspace_tool
        if tool in ("fill", "gradient", "shape"):
            return "fill"
        self._pixel_target_mode = "mask" if self._elements_panel.edit_target == "mask" else "paint"
        return "adjust" if tool == "adjust" else self._pixel_target_mode

    def draw_pixel_target_options(self, row: OptionsRow) -> PixelToolMode:
        """Paint pixels or the layer mask; returns the mode the rest of the bar edits."""
        mode = self._pixel_mode()
        if self._workspace_tool != "pixel_brush" or not self._elements_panel.selected_element_id:
            return mode
        row.group()
        for value, label in (("paint", "Paint pixels"), ("mask", "Layer Mask")):
            if row.button("##PixelTarget" + value, _T(label), selected=mode == value, key="pixel:target_" + value):
                self._pixel_tools.cancel()
                self._pixel_target_mode = mode = "mask" if value == "mask" else "paint"
                self._elements_panel.edit_target = "mask" if value == "mask" else "pixels"
        return mode

    def _sync_wand_settings(self) -> None:
        settings = WandSettings(tolerance=self.magic_tolerance, sample_size=self.wand_sample_size,
                                contiguous=self.wand_contiguous, anti_alias=self.wand_anti_alias)
        if self.canvas.wand_settings != settings:
            self.canvas.wand_settings = settings

    def _select_edit_tool(self, tool: Literal["brush", "magic_wand", "pen"]) -> None:
        if (self._preview_session is None and self.canvas._stroke is None
                and not self.canvas.path_gesture_active):
            self.edit_tool = tool

    def _draw_footer(self, unit: float) -> None:
        if self.training_offline:
            imgui.text_wrapped(_T("AI actions are unavailable during this local practice."))
            return
        theme = get_theme()
        limit = reference_limit(self.session.model_name)
        used = self._used_reference_slots()
        # Same row height as the inspector's other actions; the shared token
        # already grows with the text scale.
        height = decorated_control_metrics()[0]
        full_width = imgui.get_content_region_avail()[0]
        handoff_size = height
        gap = imgui.get_style().item_spacing[0]
        generate_width = max(80.0, full_width - handoff_size - gap)
        if self.ai_scope == "whole":
            blocked = not self._models or limit <= 0 or used > limit or not self.session.global_prompt.strip()
            try:
                price = estimate_whole_image_price(
                    self.session,
                    resolution=self._resolution or None,
                    aspect_ratio=self._aspect_ratio or None,
                    batch_count=self._batch_count,
                )
            except (KeyError, RuntimeError, ValueError):
                price = None
        else:
            blocked = not self._models or limit <= 0 or used > limit or not self.session.uploadable_layers
            price = self.app.client.calc_edit_price(self.session.model_name) if self.session.model_name else None
        row_origin = imgui.get_cursor_screen_pos()
        clicked, generate_min, generate_max = self._submit_button.render(
            self.app,
            "##ImageEditGenerate",
            (generate_width, height),
            generation_submit_label(price),
            disabled=blocked,
        )
        if clicked:
            self._schedule_action("submit", self._submit)
        handoff_origin = (row_origin[0] + generate_width + gap, row_origin[1])
        imgui.set_cursor_screen_pos(handoff_origin)
        imgui.begin_disabled(not self._models or limit <= 0 or used > limit)
        try:
            handoff_clicked, handoff_hovered, handoff_min, handoff_max = (
                self._channel_filter_panel.draw_icon_button(
                    "##ImageEditHandoff",
                    _HANDOFF_ICON,
                    (handoff_size, handoff_size),
                    sound_key="model_select",
                )
            )
            if handoff_clicked:
                self._schedule_action("handoff", self._hand_off)
        finally:
            imgui.end_disabled()
        if handoff_hovered:
            request_item_tooltip(_T("Send prompt and references to the Image Generator panel"))
        self.layout_rects["generate"] = (
            generate_min[0],
            generate_min[1],
            generate_max[0] - generate_min[0],
            generate_max[1] - generate_min[1],
        )
        self.layout_rects["handoff"] = (
            handoff_min[0],
            handoff_min[1],
            handoff_max[0] - handoff_min[0],
            handoff_max[1] - handoff_min[1],
        )
        imgui.set_cursor_screen_pos((row_origin[0], row_origin[1] + height))
        imgui.dummy((full_width, 0.0))

    def _draw_wand_recovery_status(self, unit: float) -> None:
        """Keep asynchronous selection recovery visible outside the scroll area."""
        if not self.canvas.wand_history_pending:
            return
        origin = imgui.get_cursor_screen_pos()
        width = max(1.0, imgui.get_content_region_avail()[0])
        control_height = max(30.0 * unit, decorated_control_metrics()[0])
        if self.canvas.wand_checkpoint_failed:
            message = _T("The image-edit draft could not be saved.")
            label_height = imgui.calc_text_size(message, wrap_width=width)[1]
            gap = imgui.get_style().item_spacing[1]
            imgui.text_wrapped(message)
            imgui.set_cursor_screen_pos((origin[0], origin[1] + label_height + gap))
            if Button(self._secondary_button_style(), "##RetryWandCheckpoint").size(
                width, control_height,
            ).render(_T("Retry")):
                self.canvas.retry_wand_checkpoint()
            imgui.set_cursor_screen_pos((origin[0], origin[1] + label_height + control_height + 2.0 * gap))
            if Button(self._secondary_button_style(), "##SaveWandRecoveryProject").size(
                width, control_height,
            ).render(_T("Save Recovery Project")):
                self._open_wand_recovery_picker()
        else:
            imgui.text_disabled(_T("Processing"))

    def _draw_side_panel(self, unit: float) -> None:
        if self._preview_session is not None:
            imgui.text_wrapped(_T("Previewing AI result. Return to current image to edit."))
            imgui.spacing()
            self._draw_candidate_review(unit)
            return
        self._draw_document_actions(unit)
        if self.document is not None:
            imgui.spacing()
            self._elements_panel.draw(self.session, unit)
        imgui.spacing()
        if self.ai_scope == "whole":
            self._draw_whole_image_options(unit)
            imgui.spacing()
        self._draw_reference_section(unit)
        if self.ai_scope == "region":
            imgui.spacing()
            self._draw_layer_section(unit)
        imgui.spacing()
        self._draw_global_description(unit)

    def _whole_model_options(self, name: str) -> tuple[str, ...]:
        try:
            model = ModelRegistry.get_instance().get_model(self.session.model_name)
        except (KeyError, ValueError):
            return ()
        definition = model.get_parameter(name) or {}
        values = definition.get("options") or ()
        return tuple(value for value in values if type(value) is str and value)

    def _draw_whole_image_options(self, unit: float) -> None:
        available = max(1.0, imgui.get_content_region_avail()[0])
        control_height = max(30.0 * unit, decorated_control_metrics()[0])
        for name, label, dropdown, attribute in (
            ("resolution", "Resolution", self._resolution_dropdown, "_resolution"),
            ("aspect_ratio", "Aspect Ratio", self._aspect_dropdown, "_aspect_ratio"),
        ):
            options = self._whole_model_options(name)
            if not options:
                continue
            current = getattr(self, attribute)
            if current not in options:
                current = options[0]
                setattr(self, attribute, current)
            imgui.text(_T(label))
            changed, selected = dropdown.size(available, control_height).render(
                current, [(value, value) for value in options], current,
            )
            if changed:
                setattr(self, attribute, str(selected))
        imgui.text(_T("Count"))
        changed, count = (
            self._count_control.size(available, control_height)
            .range(1.0, 16.0).speed(1.0).fmt("%.0f")
            .reset_to(1.0).render(float(self._batch_count))
        )
        if changed:
            self._batch_count = max(1, min(16, int(round(count))))

    def _used_reference_slots(self) -> int:
        if self.ai_scope == "whole":
            return 1 + len(self.session.reference_paths)
        return self.session.used_slots()

    def _draw_document_actions(self, unit: float) -> None:
        available = max(1.0, imgui.get_content_region_avail()[0])
        gap = imgui.get_style().item_spacing[0]
        width = max(1.0, (available - gap) * 0.5)
        height = max(34.0 * unit, decorated_control_metrics()[0])
        start = imgui.get_cursor_screen_pos()
        if Button(self._secondary_button_style(), "##OpenImageProject").size(
            available, height,
        ).render(_T("Open Project")):
            self._schedule_action("open-image-project", self._open_project_picker)
        imgui.set_cursor_screen_pos((start[0], start[1] + height + gap))
        start = imgui.get_cursor_screen_pos()
        imgui.begin_disabled(self.document is None)
        try:
            if Button(self._secondary_button_style(), "##SaveImageProject").size(width, height).render(_T("Save Project")):
                self._open_export_picker("project")
            imgui.set_cursor_screen_pos((start[0] + width + gap, start[1]))
            if Button(self._secondary_button_style(), "##ExportImagePNG").size(width, height).render(_T("Export PNG")):
                self._open_export_picker("png")
        finally:
            imgui.end_disabled()
        imgui.set_cursor_screen_pos((start[0], start[1] + height))
        imgui.dummy((available, 0.0))
        document = self.document
        if document is None:
            return
        imgui.text_wrapped(_T("Source: {path}").format(path=document.source_path))
        if document.target.kind not in ("material_slot", "image_plane"):
            return
        if Button(self._secondary_button_style(), "##ReviewImageTarget").size(
            available, height,
        ).render(_T("Review Blender target")):
            self._schedule_action("review-image-target", self._review_target)
        review = self._target_review if self._target_review_revision == document.revision else None
        if review is None:
            return
        imgui.text_wrapped(_T("Target: {object} / {image}").format(
            object=review.object_name, image=review.image_name,
        ))
        shared = set(review.shared_material_objects) | set(review.shared_image_objects) | set(review.shared_mesh_objects)
        if shared:
            imgui.text_wrapped(_T("Also shared by: {objects}").format(objects=", ".join(sorted(shared))))
        imgui.text_disabled(_T("Only the selected object's material slot will change."))
        if Button(self._secondary_button_style(), "##ApplyImageTarget").size(
            available, height,
        ).render(_T("Apply to this object")):
            self._schedule_action("apply-image-target", self._apply_target)

    def _review_target(self) -> None:
        if not self._require_applied_pixel_preview():
            return
        document = self.document
        if document is None or not self._checkpoint_session(force=True):
            return
        try:
            self._target_review = preview_target(document)
            self._target_review_revision = document.revision
            self._error = ""
        except (OSError, RuntimeError, ValueError) as error:
            self._target_review = None
            self._error = _T(str(error))

    def _apply_target(self) -> None:
        if not self._require_applied_pixel_preview():
            return
        document = self.document
        if document is None or self._target_review_revision != document.revision:
            return
        if not self._checkpoint_session(force=True):
            return
        try:
            preview_target(document)
            output_directory = (
                Path(bpy.data.filepath).resolve().parent / "InfHeartOS Images"
                if bpy.data.filepath else app_data_dir() / "image_document_outputs"
            )
            result = bpy.ops.bas.apply_image_document(
                "EXEC_DEFAULT",
                workspace=document.workspace.as_posix(),
                document_id=document.id,
                revision=document.revision,
                output_directory=output_directory.as_posix(),
            )
            if "FINISHED" not in result:
                raise RuntimeError("The image target could not be updated")
            observer = self.__dict__.get("_training_observer")
            if observer is not None:
                observer.record(document.id, "apply_target", document.revision)
            self._target_review = None
            self.app.push_success_message(_T("Image applied to Blender target"))
            self._finish_delivery(document)
        except (OSError, RuntimeError, ValueError) as error:
            logger.warning("Cannot apply image document to Blender: %s", error)
            self._error = _T(str(error))

    def _composite_output(self, document: ImageDocument) -> Path:
        """The document flattened to a PNG, written once per revision; raises ValueError when unavailable."""
        if document is self.document and not (
                self._require_applied_pixel_preview() and self._checkpoint_session(force=True)):
            raise ValueError(self._error or "Apply or cancel the current preview before saving, exporting or leaving this tool.")
        output = app_data_dir() / "image_document_outputs" / f"image-{document.id[:12]}-r{document.revision}.png"
        if not output.is_file():
            try:
                output.parent.mkdir(parents=True, exist_ok=True)
                export_png(document, output, convert_format=ImageProcessor.convert_format)
            except (OSError, RuntimeError) as error:
                logger.warning("Cannot export image document %s: %s", document.id, error)
                raise ValueError("Failed to export image") from error
        return output

    def _add_to_scene(self, document: ImageDocument) -> None:
        try:
            output = self._composite_output(document)
            add_image_board_to_view(self.app.context.window, output, document.current_path.stem)
            self.app.push_success_message(_T("Image added to scene"))
            self._finish_delivery(document)
        except (OSError, RuntimeError, ValueError) as error:
            logger.warning("Cannot add image document to the scene: %s", error)
            self.app.push_error_message(_T(str(error)))

    def _send_to_generation(self, document: ImageDocument, panel: AIStudioPanelType) -> None:
        try:
            output = self._composite_output(document)
        except ValueError as error:
            self.app.push_error_message(_T(str(error)))
            return
        if send_image_to_generation(self.app, output, panel):
            self._finish_delivery(document)

    def _request_apply(self) -> None:
        """Apply: Blender objects first review what shares their material; other sources are replaced at once."""
        document = self.document
        if document is None or document.target.kind not in APPLY_TARGET_KINDS:
            return
        if document.target.kind in BLENDER_TARGET_KINDS:
            self._schedule_action("review-image-target", self._review_target)
            self._show_target_review = True
        else:
            self._schedule_action("apply-image-source", self._apply_to_owner)

    def _apply_shortcut(self) -> None:
        """Ctrl+S applies the edit to its source; an image without one is saved as a project."""
        document = self.document
        if document is not None and document.target.kind in APPLY_TARGET_KINDS:
            self._request_apply()
        else:
            self._schedule_action("save-image-project", self._save_project_shortcut)

    def _apply_to_owner(self) -> None:
        """Replace the generated result or reference this image was opened from, then leave the editor."""
        document = self.document
        if document is None:
            return
        try:
            output = self._composite_output(document)
            apply_to_owner(self.app, document.target, output)
        except (OSError, RuntimeError, ValueError) as error:
            logger.warning("Cannot apply image document %s to its source: %s", document.id, error)
            self.app.push_error_message(_T(str(error)))
            return
        self.app.push_success_message(_T("Image applied"))
        self._finish_delivery(document)

    def _save_as(self) -> None:
        """Keep the edit as a separate image beside its source; images without one are exported as a PNG."""
        document = self.document
        if document is None:
            return
        if document.target.kind not in OWNER_TARGET_KINDS:
            self._open_export_picker("png")
            return
        try:
            output = self._composite_output(document)
            save_copy_beside_owner(self.app, document.target, output)
        except (OSError, RuntimeError, ValueError) as error:
            logger.warning("Cannot save image document %s as a new image: %s", document.id, error)
            self.app.push_error_message(_T(str(error)))
            return
        self._saved_project_identities[document.id] = self._project_save_signature(document)
        self._unsaved_marks = None
        self.app.push_success_message(_T("Image saved as a new image"))

    def _finish_delivery(self, document: ImageDocument) -> None:
        """The image went where it belongs: its tab closes without asking, the last one closes the editor.

        Only the close buttons ask about unsaved changes; a delivered image has none to lose.
        """
        self._saved_project_identities[document.id] = self._project_save_signature(document)
        self._unsaved_marks = None
        # A training visit owns its editor and walks on to the next lesson step itself.
        if "_training_observer" not in self.__dict__:
            self._release_document(document)

    def previewed_candidate(self) -> ImageCandidate | None:
        """The result currently shown on the canvas instead of the image, if any."""
        document = self.document
        if document is None or not self._preview_candidate_id:
            return None
        return next((item for item in document.candidates if item.id == self._preview_candidate_id), None)

    def _draw_candidate_review(self, unit: float) -> None:
        """Properties of the previewed result: provenance, recipe, accept and discard."""
        document = self.document
        candidate = self.previewed_candidate()
        if document is None or candidate is None:
            return
        available = max(1.0, imgui.get_content_region_avail()[0])
        gap = imgui.get_style().item_spacing[0]
        height = decorated_control_metrics()[0]
        current = document.candidate_is_current(candidate)
        imgui.text_wrapped(_T(
            "Current / imported repair input (mask-clipped on acceptance)"
            if candidate.kind == "background_repair" else
            "Current / background removal" if candidate.kind == "matting" else "Current / AI result"
        ))
        if not current:
            imgui.text_disabled(_T("Outdated result; the document changed after submission"))
        imgui.text_disabled(f"{_T(candidate.label)} · r{candidate.base_revision} → r{document.revision}")
        if imgui.collapsing_header(_T("Generation Recipe") + f"##CandidateRecipe{candidate.id}")[0]:
            submission = next((item for item in document.submissions
                               if item.candidate_id == candidate.id), None)
            if submission is not None and submission.recipe.model:
                recipe = submission.recipe
                imgui.text_wrapped(_T("Model: {model}").format(model=recipe.model))
                if recipe.scope:
                    imgui.text_wrapped(_T("Whole Image" if recipe.scope == "whole" else "Selected Regions"))
                imgui.text_wrapped(_T("Resolution: {value}").format(value=recipe.resolution or "—"))
                imgui.text_wrapped(_T("Aspect ratio: {value}").format(value=recipe.aspect_ratio or "—"))
                imgui.text_wrapped(_T("Additional references: {count}").format(count=recipe.reference_count))
                imgui.text_wrapped(recipe.prompt)
            elif candidate.kind == "matting":
                imgui.text_wrapped(_T("Background removal uses the frozen image input and its transparency result."))
            else:
                imgui.text_wrapped(_T("No generation recipe was saved with this result."))
        if candidate.kind == "image" and document.resource_path("pixel_layers") is not None:
            imgui.text_wrapped(_T("Accepting this full-image result creates a flattened version; Undo restores the layers."))
        width = max(1.0, (available - gap) * 0.5)
        imgui.begin_disabled(not current)
        try:
            if Button(self._secondary_button_style(), f"##CandidateAccept{candidate.id}").size(
                width, height,
            ).render(_T("Accept inferred repair" if candidate.kind == "background_repair"
                        else "Accept result")):
                self._schedule_action("accept-image-result", lambda ident=candidate.id: self._accept_candidate(ident))
        finally:
            imgui.end_disabled()
        self._remember_item_rect("candidate:accept")
        imgui.same_line()
        if Button(self._secondary_button_style(), f"##CandidateDiscard{candidate.id}").size(
            width, height,
        ).render(_T("Discard result")):
            self._schedule_action("discard-image-result", lambda ident=candidate.id: self._reject_candidate(ident))
        self._remember_item_rect("candidate:discard")

    def _draw_candidate_thumbnail(self, path: Path, frame: ImageFrame, width: float, height: float,
                                  ident: str, *, selected: bool) -> bool:
        theme = get_theme()
        self._reference_cell.id(f"##CandidateImage{ident}").size(width, height).bar(
            "", 0, theme.palette.text,
        ).tex_aspect(max(frame.width, 1), max(frame.height, 1)).image_rounding(
            theme.radius.card,
        ).show_border(True).selected(selected)
        return self._reference_cell.render(self.app, self._thumbnail_tex_id(ident, path.as_posix())).clicked

    def _thumbnail_tex_id(self, ident: str, key: str) -> int:
        """Each edit writes a new revision file; keep the previous texture until the new one loads."""
        tex_id = TexturePool.get_tex_id(key)
        if not TexturePool.is_placeholder_tex_id(tex_id):
            self._thumbnail_keys[ident] = key
            return tex_id
        previous = self._thumbnail_keys.get(ident)
        if previous is not None and previous != key:
            cached = TexturePool.get_cached_tex_id(previous)
            if cached is not None:
                return cached
        return tex_id

    @staticmethod
    def _draw_pending_tile(submission: ImageSubmission, width: float, height: float, unit: float) -> None:
        """Bordered image-sized placeholder with the status centered, standing in for a missing result."""
        theme = get_theme()
        status = {
            "unknown": "Result unavailable; check generation history",
            "failed": "Generation failed",
            "cancelled": "Generation cancelled",
        }.get(submission.status, "Generating")
        imgui.dummy((width, height))
        pmin = imgui.get_item_rect_min()
        pmax = imgui.get_item_rect_max()
        dl = imgui.get_window_draw_list()
        rounding = theme.radius.card
        dl.add_rect_filled(pmin, pmax, imgui.get_color_u32(theme.palette.surface_raised), rounding)
        CustomWidgets.draw_cell_border(dl, pmin, pmax, False, rounding)
        line = imgui.get_text_line_height()
        middle = (pmin[1] + pmax[1]) * 0.5
        inset = 6.0 * unit
        draw_ellipsized_text(dl, (pmin[0] + inset, middle - line), (pmax[0] - inset, middle),
                             _T(status), theme.palette.text, align=(0.5, 0.5))
        draw_ellipsized_text(dl, (pmin[0] + inset, middle), (pmax[0] - inset, middle + line),
                             submission.task_id[:8], theme.palette.text_disabled, align=(0.5, 0.5))

    def _record_export(self, path: Path) -> None:
        self._last_export_path = str(path)

    def _write_project(self, document: ImageDocument, output: Path, owner_key: str, event_id: str) -> None:
        document.save_project(output)
        self._saved_project_identities[document.id] = self._project_save_signature(document)
        self._unsaved_marks = None
        self._project_paths[document.id] = str(output)
        if output.is_file() and output.stat().st_size > 0:
            record_milestone(owner_key, "work_exported", event_id)
        self._last_export_path = str(output)
        observer = self.__dict__.get("_training_observer")
        if observer is not None:
            observer.record(document.id, "save_project", document.revision, output_path=str(output))
        self.app.push_success_message(_T("Image export completed"))

    def _save_project_shortcut(self) -> None:
        """Ctrl+S saves in place once the document has a project path, otherwise asks for one."""
        document = self.document
        path = self._project_paths.get(document.id) if document is not None else None
        if document is None or path is None:
            self._open_export_picker("project")
            return
        if not self._require_applied_pixel_preview() or self._preview_session is not None:
            return
        if not self._checkpoint_session(force=True):
            return
        try:
            self._write_project(document, Path(path), capture_owner(self.app.state), uuid4().hex)
        except (OSError, RuntimeError, ValueError) as error:
            logger.warning("Cannot save image project: %s", error)
            self.app.push_error_message(_T("Image export failed"))

    def _open_export_picker(self, kind: Literal["project", "png", "psd"], *,
                            on_saved: Callable[[], None] | None = None) -> None:
        if not self._require_applied_pixel_preview():
            return
        if self._preview_session is not None:
            return
        document = self.document
        if document is None or not self._checkpoint_session(force=True):
            return
        revision = document.revision
        owner_key = capture_owner(self.app.state)
        export_event_id = uuid4().hex
        if kind == "project":
            suffix = ".ihoedit"
            stem_suffix = "-edit.ihoedit"
        elif kind == "png":
            suffix = ".png"
            stem_suffix = "-edit.png"
        else:
            suffix = ".psd"
            stem_suffix = "-edit.psd"
        name = Path(document.source_path).stem + stem_suffix

        def receive(path: str) -> None:
            if self.document is not document or document.revision != revision:
                self.app.push_error_message(_T("Image changed while choosing an export path. Try again."))
                return
            try:
                output = Path(path)
                if output.suffix.lower() != suffix:
                    output = output.with_suffix(suffix)
                if kind == "project":
                    self._write_project(document, output, owner_key, export_event_id)
                    if on_saved is not None:
                        on_saved()
                elif kind == "png":
                    export_png(document, output, convert_format=ImageProcessor.convert_format)
                    if output.is_file() and output.stat().st_size > 0:
                        record_milestone(owner_key, "work_exported", export_event_id)
                    self._last_export_path = str(output)
                    observer = self.__dict__.get("_training_observer")
                    if observer is not None:
                        observer.record(document.id, "export_png", document.revision, output_path=str(output))
                    self.app.push_success_message(_T("Image export completed"))
                else:
                    elements = self._shared_elements(document)
                    state_snapshot = elements.current_state()
                    width = document.state.frame.width
                    height = document.state.frame.height

                    def export_psd_work() -> tuple[tuple[str, ...], Path]:
                        psd_doc = state_to_psd(state_snapshot, width, height)
                        write_psd(output, psd_doc)
                        return psd_doc.warnings, output

                    def on_psd_done(result: tuple[tuple[str, ...], Path]) -> None:
                        warnings, out_file = result
                        if out_file.is_file() and out_file.stat().st_size > 0:
                            record_milestone(owner_key, "work_exported", export_event_id)
                        self._last_export_path = str(out_file)
                        observer = self.__dict__.get("_training_observer")
                        if observer is not None:
                            observer.record(document.id, "export_psd", document.revision, output_path=str(out_file))
                        self.app.push_success_message(_T("Image export completed"))
                        if "groups" in warnings:
                            self.app.push_warning_message(_T("Layer groups were flattened for PSD export."))
                        if "blend" in warnings:
                            self.app.push_warning_message(_T("Non-standard blend modes were exported as normal."))

                    def on_psd_error(error: Exception) -> None:
                        logger.warning("Cannot export PSD document: %s", error)
                        self.app.push_error_message(_T("Image export failed"))

                    self._pixel_tools.run_background(export_psd_work, on_psd_done, on_psd_error)
            except (OSError, RuntimeError, ValueError) as error:
                logger.warning("Cannot export image document: %s", error)
                self.app.push_error_message(_T("Image export failed"))

        callback_id = FileCallbackRegistry.register_callback(receive)
        if not callback_id:
            self._error = _T("The file picker is busy. Close it and try again.")
            return
        try:
            bpy.ops.bas.file_exporter(
                "INVOKE_DEFAULT", callback_id=callback_id,
                filename_ext=suffix, filter_glob=f"*{suffix}",
                filepath=str(Path(document.source_path).with_name(name)),
            )
        except (RuntimeError, TypeError, ValueError) as error:
            FileCallbackRegistry.unregister_callback(callback_id)
            logger.warning("Cannot open image-document export picker: %s", error)
            self._error = _T("Image export failed")

    def _open_wand_recovery_picker(self) -> None:
        """Offer a verified project export when the live draft cannot be committed."""
        if not self.canvas.wand_checkpoint_failed:
            return
        document = self.document
        if document is None:
            return

        def receive(path: str) -> None:
            if self.document is not document or not self.canvas.wand_history_pending:
                self._error = _T("The image changed while choosing a recovery path. Try again.")
                return
            output = Path(path)
            if output.suffix.lower() != ".ihoedit":
                output = output.with_suffix(".ihoedit")
            try:
                self._save_wand_recovery_project(document, output)
                self._error = ""
                self.app.push_success_message(_T("Recovery project saved and verified"))
            except (OSError, RuntimeError, ValueError) as error:
                logger.warning("Cannot save image-edit recovery project: %s", error)
                self._error = _T("Recovery project could not be saved")

        callback_id = FileCallbackRegistry.register_callback(receive)
        if not callback_id:
            self._error = _T("The file picker is busy. Close it and try again.")
            return
        try:
            bpy.ops.bas.file_exporter(
                "INVOKE_DEFAULT",
                callback_id=callback_id,
                filename_ext=".ihoedit",
                filter_glob="*.ihoedit",
                filepath=str(Path(document.source_path).with_name(
                    Path(document.source_path).stem + "-recovery.ihoedit",
                )),
            )
        except (RuntimeError, TypeError, ValueError) as error:
            FileCallbackRegistry.unregister_callback(callback_id)
            logger.warning("Cannot open image-edit recovery picker: %s", error)
            self._error = _T("Recovery project could not be saved")

    def _save_wand_recovery_project(self, document: ImageDocument, output: Path) -> Path:
        """Write and re-open a recovery project from a disposable document copy."""
        destination = Path(output).resolve(strict=False)
        if destination.is_relative_to(document.workspace.resolve()):
            raise ValueError("Recovery project output must be outside the working draft")
        expected = self._recovery_session_signature(self.session)
        with TemporaryDirectory(prefix="image-edit-recovery-") as temporary:
            root = Path(temporary)
            draft_root = root / "draft"
            copytree(document.workspace, draft_root)
            draft = ImageDocument.recover(draft_root)
            checkpoint = root / "mask_layers.ihomask"
            save_session(self.session, checkpoint)
            draft.commit_resource("mask_layers", checkpoint, label="Edit mask layers")
            draft.save_project(destination)

            verified_root = root / "verified"
            verified = ImageDocument.open_project(destination, verified_root)
            saved = verified.resource_path("mask_layers")
            if saved is None:
                raise RuntimeError("Recovery project omitted the editable mask draft")
            restored = load_session(
                saved,
                image_path=verified.current_path.as_posix(),
                image_width=verified.state.frame.width,
                image_height=verified.state.frame.height,
            )
            if self._recovery_session_signature(restored) != expected:
                raise RuntimeError("Recovery project verification did not match the current draft")
        return destination

    def _open_project_picker(self) -> None:
        if self.__dict__.get("training_offline", False):
            self._error = _T("Finish or pause this local practice before using other tools.")
            return
        callback_id = FileCallbackRegistry.register_callback(self._receive_project_selection)
        if not callback_id:
            self._error = _T("The file picker is busy. Close it and try again.")
            return
        try:
            bpy.ops.bas.file_importer(
                "INVOKE_DEFAULT", callback_id=callback_id,
                filter_glob=f"*.ihoedit;*.psd;{_OPEN_IMAGE_FILTER_GLOB}",
            )
        except (RuntimeError, TypeError, ValueError) as error:
            FileCallbackRegistry.unregister_callback(callback_id)
            logger.warning("Cannot open image-project picker: %s", error)
            self._error = _T("Image project import failed")

    def _receive_project_selection(self, paths: list[str]) -> None:
        if not self.visible:
            return
        if len(paths) != 1:
            self._error = _T("Select one file (.ihoedit, .psd or image).")
            return
        chosen = Path(paths[0])
        suffix = chosen.suffix.lower()
        if suffix == ".psd":
            self._import_psd(chosen)
        elif suffix == ".ihoedit":
            self._import_project(chosen)
        else:
            self._open_image_file(chosen)

    def _open_image_file(self, path: Path) -> None:
        if self.__dict__.get("training_offline", False):
            self._error = _T("Finish or pause this local practice before using other tools.")
            return
        if self._preview_session is not None:
            return
        if f"*{path.suffix.lower()}" not in _OPEN_IMAGE_FILTER_GLOB.split(";") or not path.is_file():
            self._error = _T("Select one file (.ihoedit, .psd or image).")
            return
        try:
            self.open(path.as_posix())
        except (OSError, ValueError) as error:
            logger.warning("Cannot open image file %s: %s", path, error)
            self._error = _T("Cannot open image file")

    def _import_psd(self, path: Path) -> None:
        if self.__dict__.get("training_offline", False):
            self._error = _T("Finish or pause this local practice before using other tools.")
            return
        if self._preview_session is not None or not self._checkpoint_session(force=True):
            return
        if path.suffix.lower() != ".psd" or not path.is_file():
            self._error = _T("Select one PSD file (.psd).")
            return
        registry = self.document_registry
        sources_dir = registry.root / "psd-sources"
        sources_dir.mkdir(parents=True, exist_ok=True)
        png_path = sources_dir / f"{uuid4().hex}.png"

        def read_psd_work() -> tuple[np.ndarray, list[tuple[str, PixelElement]], tuple[str, ...], int, int]:
            doc = read_psd(path)
            base, layers, warnings = psd_to_layers(doc)
            write_working_png(png_path, base)
            return base, layers, warnings, doc.width, doc.height

        def on_psd_loaded(result: tuple[np.ndarray, list[tuple[str, PixelElement]], tuple[str, ...], int, int]) -> None:
            base, layers, warnings, w, h = result
            workspace_dir = registry.root / uuid4().hex
            try:
                doc = ImageDocument(workspace_dir, png_path, w, h)
                self.open(png_path.as_posix(), document=doc)
                registry.current = doc
                if layers:
                    elements = self._shared_elements(doc)
                    state = DocumentElements.layered_state(base, layers)
                    self._pixel_tools.stage_work(lambda: elements.stage_commit(state), "Import PSD")
                self.app.push_success_message(_T("PSD import completed"))
                if "groups" in warnings:
                    self.app.push_warning_message(_T("Layer groups were flattened on import."))
                if "blend" in warnings:
                    self.app.push_warning_message(_T("Non-standard blend modes were imported as normal."))
                if "too_many_layers" in warnings:
                    self.app.push_warning_message(_T("Layers exceeding the limit were truncated."))
            except Exception as error:
                logger.warning("Cannot adopt imported PSD: %s", error)
                rmtree(workspace_dir, ignore_errors=True)
                png_path.unlink(missing_ok=True)
                self._error = _T("PSD import failed")

        def on_psd_error(error: Exception) -> None:
            logger.warning("Cannot read PSD file %s: %s", path, error)
            png_path.unlink(missing_ok=True)
            self._error = _T("PSD import failed")

        self._pixel_tools.run_background(read_psd_work, on_psd_loaded, on_psd_error)

    def _import_project(self, archive: Path) -> None:
        if self.__dict__.get("training_offline", False):
            self._error = _T("Finish or pause this local practice before using other tools.")
            return
        if self._preview_session is not None or not self._checkpoint_session(force=True):
            return
        if archive.suffix.lower() != ".ihoedit" or not archive.is_file():
            self._error = _T("Select one image project (.ihoedit).")
            return
        registry = self.document_registry
        previous_document, previous_session = self.document, self.session
        previous_current = registry.current
        previous_documents = list(registry.documents)
        previous_checkpoint = (
            self._observed_session_signature, self._saved_session_signature,
            self._failed_session_signature, self._session_changed_at,
        )
        workspace: Path | None = None
        previous_view: ImageEditorViewState | None = None
        adoption_started = False
        try:
            registry.root.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".project-import-", dir=registry.root) as temporary:
                staged = Path(temporary) / "document"
                imported = ImageDocument.open_project(archive, staged)
                saved_session = imported.resource_path("mask_layers")
                if saved_session is not None:
                    load_session(
                        saved_session,
                        image_path=imported.current_path.as_posix(),
                        image_width=imported.state.frame.width,
                        image_height=imported.state.frame.height,
                    )
                destination = registry.root / uuid4().hex
                staged.rename(destination)
                workspace = destination
            imported = ImageDocument.recover(workspace)
            previous_view = self.canvas.capture_view_state(self.session)
            adoption_started = True
            self.open(imported.current_path.as_posix(), document=imported)
            if self.document is not imported:
                raise RuntimeError("The image project did not become the active document")
            registry.current = imported
            self._project_paths[imported.id] = str(archive)
            self._saved_project_identities[imported.id] = self._project_save_signature(imported)
            self.app.push_success_message(_T("Image project opened"))
        except Exception as error:
            logger.exception("Cannot import image project %s: %s", archive, error)
            registry.current = previous_current
            registry.documents = previous_documents
            if adoption_started:
                self.document, self.session = previous_document, previous_session
                self._observed_session_signature, self._saved_session_signature, \
                    self._failed_session_signature, self._session_changed_at = previous_checkpoint
                self.canvas.reset()
                self.canvas.restore_view_state(previous_view)
            if workspace is not None:
                rmtree(workspace, ignore_errors=True)
            self._error = _T("Image project import failed")

    def _draw_layer_section(self, unit: float) -> None:
        limit = reference_limit(self.session.model_name)
        used = self._used_reference_slots()
        imgui.text(_T("Edit Layers"))
        imgui.same_line()
        # ``used`` is the complete model input budget (base image, painted
        # masks and extra references), not the number of rows in this
        # section.  Showing it as the layer count made a long list of empty
        # layers look inconsistent with the header and made the New Layer
        # limit hard to understand.  Keep both values visible and explicit.
        if limit > 0:
            imgui.text_disabled(
                f"{len(self.session.layers)} {_T('Layers')} · {_T('Inputs')} {used} / {limit}"
            )
        else:
            imgui.text_disabled(_T("Unavailable"))
        control_height = decorated_control_metrics()[0]
        for layer in tuple(self.session.layers):
            self._draw_layer_card(layer, unit)
            imgui.spacing()
        imgui.begin_disabled(limit <= 0 or not self.session.can_add_layer(limit))
        try:
            if Button(self._secondary_button_style(), "##ImageEditNewLayer").size(-1.0, control_height).render(_T("New Layer")):
                self._request_new_layer()
            self._remember_item_rect("new_layer")
        finally:
            imgui.end_disabled()

    def _draw_layer_card(self, layer: MaskLayer, unit: float) -> None:
        theme = get_theme()
        active = self.session.active_layer is layer
        show_feather = active and (self.edit_tool == "pen" or bool(layer.vector_path.subpaths))
        control_height = decorated_control_metrics()[0]
        description_ident = f"##ImageEditLayerDesc{layer.id}"
        description_height = (
            description_input_height(description_ident, max(72.0 * unit, control_height * 1.9))
            if active else 0.0
        )
        summary_height = (
            imgui.get_text_line_height() + 6.0 * unit
            if not active and layer.description
            else 0.0
        )
        padding = max(8.0 * unit, theme.spacing.card_padding[0])
        border = sum(width for _color, width in stroke_layers(theme.controls.window.stroke))
        gap = imgui.get_style().item_spacing[1]
        feather_height = (imgui.get_text_line_height() + control_height + 2.0 * gap) if show_feather else 0.0
        card_height = (
            control_height + description_height + summary_height + feather_height
            + 2.0 * (padding + border) + gap
        )
        fill = theme.palette.surface_raised if active else theme.palette.surface
        card = Frame(
            BoxStyle(
                theme.radius.card,
                fill=fill,
                strokes=stroke_layers(theme.controls.window.stroke),
            ),
            f"##ImageEditLayerCard{layer.id}",
        ).size(-1.0, card_height).padding(padding).push()
        self.layout_rects[f"layer_card:{layer.id}"] = (*card.outer_min, *card.outer_size)
        try:
            self._draw_layer_header(layer, active, control_height, unit, card.content_size[0])
            imgui.set_cursor_screen_pos((card.content_min[0], card.content_min[1] + control_height + gap))
            if active:
                changed, description = self._styled_multiline(
                    description_ident,
                    layer.description,
                    (card.content_size[0], description_height),
                    _T("Describe the change for this region"),
                )
                self.layout_rects[f"layer_description:{layer.id}"] = description_input_rect(description_ident)
                if changed:
                    layer.description = description
                if show_feather:
                    imgui.set_cursor_screen_pos((
                        card.content_min[0],
                        card.content_min[1] + control_height + gap + description_height + gap,
                    ))
                    self._draw_path_feather(layer, card.content_size[0], control_height)
            elif layer.description:
                summary_start = imgui.get_cursor_screen_pos()
                summary_end = (card.content_max[0], summary_start[1] + summary_height)
                draw_ellipsized_text(
                    imgui.get_window_draw_list(),
                    summary_start,
                    summary_end,
                    layer.description,
                    theme.palette.text_muted,
                    align=(0.0, 0.5),
                )
        finally:
            card.pop()

    def feather_options_width(self, row: OptionsRow) -> float:
        """Row space ``draw_feather_options`` needs at least; 0 when it draws nothing."""
        layer = self.session.active_layer
        if layer is None or not layer.vector_path.subpaths:
            return 0.0
        return 72.0 * row.unit + 14.0 * row.unit + 1.0

    def draw_feather_options(self, row: OptionsRow) -> None:
        layer = self.session.active_layer
        if layer is None or not layer.vector_path.subpaths:
            return
        # A bar too narrow for the slider leaves it to the AI tool's properties panel.
        right = imgui.get_cursor_screen_pos()[0] + imgui.get_content_region_avail()[0]
        if right - imgui.get_item_rect_max()[0] < self.feather_options_width(row):
            return
        row.group()
        row.place()
        # Brush controls reserved the minimum; grow into whatever the row has left.
        width = max(72.0 * row.unit, min(130.0 * row.unit, imgui.get_content_region_avail()[0]))
        self._draw_path_feather(layer, width, row.height, inline=True)
        self.feather_in_bar = True

    def draw_feather_properties(self) -> None:
        """The active region's feather slider in the properties panel when the options bar had no room."""
        layer = self.session.active_layer
        if self.feather_in_bar or layer is None or not layer.vector_path.subpaths:
            return
        self._draw_path_feather(layer, max(1.0, imgui.get_content_region_avail()[0]), decorated_control_metrics()[0])

    def _draw_path_feather(self, layer: MaskLayer, width: float, height: float, *, inline: bool = False) -> None:
        control = self._path_feather_control.id(f"##ImageEditPathFeather{layer.id}")
        if inline:
            control.text(_T("Feather"))
        else:
            origin = tuple(imgui.get_cursor_screen_pos())
            imgui.text(_T("Path Feather (px)"))
            imgui.set_cursor_screen_pos((origin[0], imgui.get_cursor_screen_pos()[1]))
        changed, next_value = (
            control.size(width, height).range(0.0, 128.0).speed(0.5).fmt("%.1f px" if inline else "%.1f")
            .reset_to(0.0).render(layer.path_feather_pixels)
        )
        self._remember_item_rect(f"path_feather:{layer.id}")
        pending = self._pending_path_feather
        if changed:
            if layer.id not in pending:
                if not self._checkpoint_session(force=True):
                    return
                pending[layer.id] = layer.path_feather_pixels
            layer.path_feather_pixels = next_value
            layer.path_changed()
        if layer.id in pending and imgui.is_key_pressed(imgui.Key.KEY_ESCAPE):
            self._cancel_feather_preview()
        elif layer.id in pending and not imgui.is_item_active():
            before = pending.pop(layer.id)
            value = layer.path_feather_pixels
            layer.path_feather_pixels = before
            layer.path_changed()
            # Live preview invalidates mask caches, not durable content. The
            # restored session is the checkpoint frozen before the drag;
            # serializing it again could add a ZIP timestamp-only undo step.
            self._mark_session_checkpointed()
            self._commit_path_feather(layer.id, value)

    def _cancel_feather_preview(self) -> None:
        had_preview = bool(self._pending_path_feather)
        for layer in self.session.layers:
            if layer.id in self._pending_path_feather:
                layer.path_feather_pixels = self._pending_path_feather[layer.id]
                layer.path_changed()
        self._pending_path_feather.clear()
        if had_preview:
            self._mark_session_checkpointed()


    def _commit_path_feather(self, layer_id: str, pixels: float) -> bool:
        if self._preview_session is not None:
            return False
        layer = next((item for item in self.session.layers if item.id == layer_id), None)
        if layer is None or pixels == layer.path_feather_pixels:
            return False
        if not self._checkpoint_session(force=True):
            return False
        if not self.session.set_path_feather(layer_id, pixels):
            return False
        return self._checkpoint_session(force=True)

    def _draw_layer_header(
        self,
        layer: MaskLayer,
        active: bool,
        height: float,
        unit: float,
        width: float,
    ) -> None:
        origin = imgui.get_cursor_screen_pos()
        spacing = imgui.get_style().item_spacing[0]
        icon_width = min(height * 0.72, width * 0.1)
        row_y = origin[1] + (height - icon_width) * 0.5
        # The eye leads the row, matching the Layers list.
        imgui.set_cursor_screen_pos((origin[0], row_y))
        if self._draw_visibility_button(layer, icon_width):
            layer.visible = not layer.visible
        dot_radius = min(height * 0.18, 8.0 * unit)
        dot_center = (origin[0] + icon_width + spacing + dot_radius, origin[1] + height * 0.5)
        # An excluded region stays listed but reads as inactive: its dot and title fade.
        dim = 1.0 if layer.enabled else _EXCLUDED_REGION_ALPHA
        red, green, blue, alpha = layer.color
        imgui.get_window_draw_list().add_circle_filled(
            dot_center, dot_radius, _pack_color((red, green, blue, alpha * dim)), 20)
        x = dot_center[0] + dot_radius + 8.0 * unit + spacing
        title_width = max(1.0, origin[0] + width - x - icon_width * 3.0 - 3.0 * spacing)
        title_style = self._layer_title_button_style(active=active)
        # Every control is placed explicitly: same_line after a full-height item keeps that item's line top.
        imgui.set_cursor_screen_pos((x, row_y))
        imgui.push_style_var(imgui.StyleVar.ALPHA, imgui.get_style().alpha * dim)
        try:
            selected = Button(title_style, f"##ImageEditLayerSelect{layer.id}").size(
                title_width, icon_width,
            ).align(0.0).render(self._ai_region_title(layer))
        finally:
            imgui.pop_style_var()
        if selected:
            self._cancel_feather_preview()
            self.session.select_layer(layer.id)
            self._select_workspace_tool("ai")
        x += title_width + spacing
        imgui.set_cursor_screen_pos((x, row_y))
        if self._draw_include_button(layer, icon_width):
            layer.enabled = not layer.enabled
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Include in AI edit"))
        x += icon_width + spacing
        imgui.set_cursor_screen_pos((x, row_y))
        expanded = layer.id in self._expanded_ai_regions
        if IconButton(self._secondary_icon_style(), f"##ImageEditLayerExpand{layer.id}").size(icon_width, icon_width).render(
            "material_symbols/expand_less" if expanded else "material_symbols/expand_more",
        ):
            if expanded:
                self._expanded_ai_regions.discard(layer.id)
            else:
                self._expanded_ai_regions.add(layer.id)
        x += icon_width + spacing
        imgui.set_cursor_screen_pos((x, row_y))
        if IconButton(self._secondary_icon_style(), f"##ImageEditLayerDelete{layer.id}").size(icon_width, icon_width).render("common/actions/delete"):
            self._expanded_ai_regions.discard(layer.id)
            self.session.remove_layer(layer.id)

    def _ai_region_title(self, layer: MaskLayer) -> str:
        """The first line of a region's description names it; an undescribed region keeps its number."""
        description = layer.description.strip()
        if description:
            return description.split("\n", 1)[0]
        return _T("AI Region {number}").format(number=self.session.region_number(layer))

    def _expand_active_ai_region(self, active: MaskLayer | None) -> None:
        """Open the description of a region once as it becomes active; the user may still collapse it."""
        active_id = active.id if active is not None else None
        if active_id == self._auto_expanded_ai_region:
            return
        if active_id is not None:
            self._expanded_ai_regions.add(active_id)
        self._auto_expanded_ai_region = active_id

    def _draw_ai_region_details(self, layer: MaskLayer, width: float, unit: float) -> None:
        """The expanded AI-list row: the region's change description."""
        ident = f"##ImageEditLayerDesc{layer.id}"
        height = description_input_height(ident, max(72.0 * unit, decorated_control_metrics()[0] * 1.9))
        changed, description = self._styled_multiline(
            ident, layer.description, (width, height), _T("Describe the change for this region"))
        if changed:
            layer.description = description
        self.layout_rects[f"layer_description:{layer.id}"] = description_input_rect(ident)

    def _draw_include_button(self, layer: MaskLayer, size: float) -> bool:
        """Tick the region into the AI edit; the unticked box is the second state of the toggle."""
        theme = get_theme()
        clicked = imgui.invisible_button(f"##ImageEditLayerInclude{layer.id}", (size, size))
        pmin = imgui.get_item_rect_min()
        pmax = imgui.get_item_rect_max()
        hovered = imgui.is_item_hovered(imgui.HoveredFlags.NONE)
        side = max(4.0, min(pmax[0] - pmin[0], pmax[1] - pmin[1]) * 0.56)
        left = (pmin[0] + pmax[0]) * 0.5 - side * 0.5
        top = (pmin[1] + pmax[1]) * 0.5 - side * 0.5
        lo = (left, top)
        hi = (left + side, top + side)
        rounding = max(1.0, side * 0.24)
        draw_list = imgui.get_window_draw_list()
        if layer.enabled:
            accent = theme.palette.accent_hovered if hovered else theme.palette.accent
            if theme.name == "neon":
                draw_list.add_rect_filled(lo, hi, imgui.get_color_u32(accent), rounding)
                mark_color = imgui.get_color_u32((1., 1., 1., 1.))
            else:
                draw_list.add_rect_filled(lo, hi, imgui.get_color_u32((*accent[:3], 0.38 if hovered else 0.28)),
                                          rounding)
                draw_list.add_rect(lo, hi, imgui.get_color_u32((*accent[:3], 0.7)), rounding,
                                   thickness=max(1.0, side * 0.08))
                mark_color = imgui.get_color_u32((*theme.palette.text[:3], 0.8))
            thickness = max(1.2, side * 0.14)
            draw_list.add_line(
                (left + side * 0.22, top + side * 0.52),
                (left + side * 0.42, top + side * 0.72),
                mark_color,
                thickness,
            )
            draw_list.add_line(
                (left + side * 0.42, top + side * 0.72),
                (left + side * 0.78, top + side * 0.30),
                mark_color,
                thickness,
            )
        else:
            stroke = theme.palette.accent_hovered if hovered else theme.palette.icon_inactive
            draw_list.add_rect(
                lo, hi, imgui.get_color_u32(stroke), rounding, thickness=max(1.2, side * 0.1),
            )
        return clicked

    def _draw_visibility_button(self, layer: MaskLayer, size: float) -> bool:
        theme = get_theme()
        clicked = imgui.invisible_button(f"##ImageEditLayerVisible{layer.id}", (size, size))
        pmin = imgui.get_item_rect_min()
        pmax = imgui.get_item_rect_max()
        hovered = imgui.is_item_hovered(imgui.HoveredFlags.NONE)
        color = theme.palette.text if layer.visible else theme.palette.icon_inactive
        if hovered:
            color = theme.palette.accent_hovered
        draw_visibility_eye(imgui.get_window_draw_list(), pmin, pmax, layer.visible, color)
        return clicked

    def _draw_global_description(self, unit: float) -> None:
        ident = "##ImageEditGlobal"
        height = description_input_height(
            ident,
            max(84.0 * unit, decorated_control_metrics()[0] * 1.9),
        )
        changed, prompt = self._styled_multiline(
            ident,
            self.session.global_prompt,
            (-1.0, height),
            _T("Overall description: changes that apply to the whole image"),
        )
        if changed:
            self.session.global_prompt = prompt
        self.layout_rects["global_description"] = description_input_rect(ident)

    def _draw_reference_section(self, unit: float) -> None:
        imgui.text(_T("Extra References"))
        has_add = self._used_reference_slots() < reference_limit(self.session.model_name)
        # Image generation's reference list box: grid, then the paste/history tool tiles.
        rects = draw_reference_box(
            "##ImageEditReferencesBox",
            lambda width: self._draw_reference_grid(unit, width),
            self._draw_reference_tools,
        )
        lo, hi = rects.images_min, rects.area_max
        # The whole reference area (images box plus tool tiles) and the images box alone.
        self.layout_rects["reference_frame"] = (lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1])
        self.layout_rects["reference_images"] = (
            lo[0], lo[1], rects.images_max[0] - lo[0], rects.images_max[1] - lo[1])
        payload = current_asset_payload(self.app)
        if payload is not None:
            # Dragging images from the history (or its picker) lands them as extra references.
            accepts = has_add and not self._pending_action and any(
                item.media_kind == "image" and item.video_frame < 0 for item in iter_asset_leaves(payload))
            self.app.asset_drag.register_target(
                "image-edit:references", lo, hi, _T("Extra References"), self._drop_reference_payload,
                accepts=accepts, priority=35, freeze=lambda: (lambda: self.visible),
            )

    def _draw_reference_tools(self) -> None:
        """Image generation's tool tiles under the references: paste and history import."""
        full = self._used_reference_slots() >= reference_limit(self.session.model_name)
        imgui.begin_disabled(full or bool(self._pending_action))
        imgui.begin_group()
        try:
            draw_reference_tools(
                _REFERENCE_TOOLS,
                "ImageEditReferenceTools",
                lambda index: self._run_reference_tool(_REFERENCE_TOOLS[index]),
                lambda index: self._draw_reference_tool_tip(_REFERENCE_TOOLS[index]),
            )
        finally:
            imgui.end_group()
            imgui.end_disabled()
        self.layout_rects["reference_tools"] = (*imgui.get_item_rect_min(), *imgui.get_item_rect_size())

    def _draw_reference_tool_tip(self, tool: IconToolCell) -> None:
        if tool is _REFERENCE_PASTE_TOOL:
            title, tip = _T("Paste Image"), _T("Paste the clipboard image as an extra reference")
        else:
            title, tip = _T("Import from History"), _T("Pick images from the history and asset library")
        draw_item_tooltip(self.app, title, (tip,), hover_key=f"image-edit:{tool.key}")

    def _run_reference_tool(self, tool: IconToolCell) -> None:
        if tool is _REFERENCE_PASTE_TOOL:
            self._schedule_action("reference-paste", self._paste_reference)
        elif self._reference_picker is None:
            picker = AssetPicker(self.app, confirm_label=_REFERENCE_PICKER_CONFIRM, draggable=True,
                                 focus=True)
            picker.accepted = ("image",)
            self._reference_picker = picker

    def _paste_reference(self) -> None:
        content = read_clipboard()
        paths = list(content.image_file_paths) if content.kind == "image" else []
        if content.kind == "image" and not paths and content.image_bytes:
            folder = get_temp_folder(prefix="image_edit_reference")
            saved = save_clipboard_image(content, folder, prefix="image_edit_reference")
            paths = [saved] if saved else []
        if not paths:
            self._error = _T("Clipboard has no image")
            return
        self._receive_reference_selection(paths)

    def _draw_reference_picker(self) -> None:
        picker = self._reference_picker
        if picker is None:
            return
        payload = picker.draw()
        if payload is None and not picker.cancelled:
            return
        self._close_reference_picker()
        if payload is not None:
            self.app.asset_drag.resolve_for_drop(payload, self._receive_reference_payload,
                                                 label=_T("Extra References"), valid=lambda: self.visible)

    def _close_reference_picker(self) -> None:
        picker, self._reference_picker = self._reference_picker, None
        if picker is not None:
            picker.close()
            self.app.asset_library_ui.end_quick_library_session()

    def _drop_reference_payload(self, payload: AssetDragPayload) -> bool:
        accepted = self._receive_reference_payload(payload)
        if accepted:
            self._close_reference_picker()
        return accepted

    def _receive_reference_payload(self, payload: AssetDragPayload) -> bool:
        paths = [item.path for item in iter_asset_leaves(payload)
                 if item.media_kind == "image" and item.path and item.video_frame < 0]
        if not paths:
            self._error = _T("No image in the selection")
            return False
        self._receive_reference_selection(paths)
        return True

    def _reference_grid_layout(self, width: float, has_add: bool) -> tuple[int, float, float, float]:
        """The generators' reference grid geometry: ``(columns, cell, column gap, height)``."""
        gap = get_theme().spacing.item_spacing[0]
        count = len(self.session.reference_paths) + int(has_add)
        preferred = min(float(get_pref().reference_asset_cell_size), width)
        columns, cell_size, column_gap = _calc_asset_grid(width, count, gap, preferred)
        rows = (count + columns - 1) // columns if columns else 0
        return columns, cell_size, column_gap, rows * cell_size + max(0, rows - 1) * gap

    def _draw_reference_grid(self, unit: float, available_width: float) -> None:
        limit = reference_limit(self.session.model_name)
        paths = tuple(self.session.reference_paths)
        has_add = self._used_reference_slots() < limit
        columns, cell_size, column_gap, content_height = self._reference_grid_layout(available_width, has_add)
        gap = get_theme().spacing.item_spacing[0]
        origin = imgui.get_cursor_screen_pos()
        # The descriptors' grid spacing: the close button sits flush on the cell's top-right.
        imgui.push_style_var(imgui.StyleVar.CELL_PADDING, (gap, gap))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (0.0, 0.0))
        try:
            for index in range(len(paths) + int(has_add)):
                imgui.set_cursor_screen_pos((origin[0] + (index % columns) * (cell_size + column_gap),
                                             origin[1] + (index // columns) * (cell_size + gap)))
                cell_rect = (*imgui.get_cursor_screen_pos(), cell_size, cell_size)
                imgui.push_id(f"##ImageEditReference{index}")
                try:
                    if index < len(paths):
                        self.layout_rects[f"reference_cell:{index}"] = cell_rect
                        self._draw_reference_thumbnail(paths[index], index, cell_size)
                    else:
                        self.layout_rects["reference_add"] = cell_rect
                        self._draw_reference_add_cell(cell_size)
                finally:
                    imgui.pop_id()
        finally:
            imgui.pop_style_var(2)
        if not has_add:
            imgui.set_cursor_screen_pos((origin[0], origin[1] + content_height + imgui.get_style().item_spacing[1]))
            self._draw_compact_hint(
                _T("Reference limit reached") if limit > 0 else _T("No compatible editing model"), available_width)
        else:
            imgui.set_cursor_screen_pos((origin[0], origin[1] + content_height))
            imgui.dummy((0.0, 0.0))

    @staticmethod
    def _draw_compact_hint(text: str, width: float) -> None:
        """One muted hint line that never outgrows narrow panels: it elides and hovers the full text."""
        start = imgui.get_cursor_screen_pos()
        height = imgui.get_text_line_height()
        imgui.dummy((max(1.0, width), height))
        truncated = draw_ellipsized_text(
            imgui.get_window_draw_list(), start, (start[0] + width, start[1] + height),
            text, get_theme().palette.text_disabled, align=(0.0, 0.5))
        if truncated and imgui.is_item_hovered():
            request_item_tooltip(text)

    def _draw_reference_thumbnail(self, path: str, index: int, size: float) -> None:
        """One extra reference in the generators' look: thumbnail, top-right close and hover preview."""
        theme = get_theme()
        pref = get_pref()
        texture_id = TexturePool.get_tex_id(path)
        label = reference_cell_label(Path(path).stem, size, show_names=pref.show_reference_asset_names,
                                     shortcut_active=False)
        imgui.begin_group()
        result = render_reference_image_cell(self.app, self._reference_grid_cell, texture_id, size, label, theme,
                                             fit_mode=pref.reference_thumbnail_display_mode)
        is_hovered = not result.active and mouse_hovering_rect(result.pmin, result.pmax)
        dragging = current_asset_payload(self.app) is not None
        close = reference_close_button("##ImageEditReferenceRemove", enabled=not dragging)
        if close.clicked:
            self.session.remove_reference(path)
        close_hovered = close.pmin is not None and mouse_hovering_rect(close.pmin, close.pmax)
        if not dragging and is_hovered and hover_preview_allowed():
            texture = TexturePool.get_tex(texture_id)
            AppHelperDraw.draw_image_preview_tooltip(
                self.app,
                texture_id,
                Path(path).name,
                details=f"{texture.width}x{texture.height}" if texture is not None else "",
                button_id=f"##ImageEditReferencePreview{index}",
                anchor=HoverRect(result.pmin, result.pmax),
                preferred="BELOW",
                hover_key=f"image-edit:reference:{path}",
                hover_delay_ms=0.0,
            )
        if is_hovered or close_hovered:
            draw_reference_close_icon(close, theme)
        imgui.end_group()

    def _draw_reference_add_cell(self, size: float) -> None:
        label = reference_cell_label(_T("Add"), size, show_names=get_pref().show_reference_asset_names,
                                     shortcut_active=False)
        if render_reference_add_cell(self.app, self._reference_grid_cell, size, label, get_theme()).clicked:
            self._schedule_action("reference-picker", self._open_reference_picker)

    def _draw_model_selector(self) -> None:
        if not self._models:
            self._draw_compact_hint(_T("No compatible editing model"), imgui.get_content_region_avail()[0])
            return
        if self.session.model_name not in self._models and not self.canvas.wand_history_pending:
            self.session.model_name = self._models[0]
        available_width = imgui.get_content_region_avail()[0]
        spacing = imgui.get_style().item_spacing[0]
        channels = self.app.model_registry.get_image_channels(self.session.model_name)
        show_filter = bool(channels)
        trigger_height = decorated_control_metrics()[0]
        selector_width = available_width - trigger_height - spacing if show_filter else available_width
        changed, model_name = draw_generation_model_dropdown(
            self._model_dropdown,
            self.session.model_name,
            [(name, name) for name in self._model_pins.order(self._models)],
            selector_width,
        )
        if changed:
            self.session.model_name = str(model_name)
        self._remember_item_rect("model_selector")
        if show_filter:
            imgui.same_line()
            self._channel_filter_panel.draw_trigger_button(
                self.session.model_name,
                (trigger_height, trigger_height),
                anchor_to_trigger=True,
            )
            self._remember_item_rect("channel_filter")

    def _styled_multiline(
        self,
        ident: str,
        value: str,
        size: tuple[float, float],
        hint: str,
    ) -> tuple[bool, str]:
        return draw_description_input(
            self.app,
            ident,
            value,
            size,
            hint,
            tuple(self.session.reference_paths),
        )

    def _set_brush_radius(self, value: float) -> None:
        self.brush.set_normalized_radius(value, (self.session.image_width, self.session.image_height))

    def _set_brush_hardness(self, value: float) -> None:
        self.brush.hardness = value

    def _remember_item_rect(self, key: str) -> None:
        lower = imgui.get_item_rect_min()
        upper = imgui.get_item_rect_max()
        self.layout_rects[key] = (lower[0], lower[1], upper[0] - lower[0], upper[1] - lower[1])

    # ------------------------------------------------------------------
    # actions

    def _refresh_models(self) -> None:
        if self.__dict__.get("training_offline", False):
            self._models, self._models_loaded = [], True
            return
        if self.canvas.wand_history_pending:
            return
        if self._models_loaded:
            return
        self._models_loaded = True
        try:
            registry = ModelRegistry.get_instance()
            self._models = [
                model.model_name
                for model in registry.get_all_models()
                if model.category == GenerationType.IMAGE.value and model.supports_action("edit")
            ]
        except (RuntimeError, TypeError, ValueError) as error:
            logger.warning("Cannot list editing models: %s", error)
            self._models = []
        if self.session.model_name not in self._models and self._models:
            self.session.model_name = self._models[0]

    def _request_gesture_layer(self, selection_group: str = "") -> MaskLayer | None:
        return self._request_new_layer(
            group_first_stroke=not selection_group,
            selection_group=selection_group,
        )

    def _request_new_layer(
        self,
        *,
        group_first_stroke: bool = False,
        selection_group: str = "",
    ) -> MaskLayer | None:
        if self._preview_session is not None or self.canvas.wand_history_pending:
            return None
        if len(self.session.layers) >= 128:
            self._error = _T("Local region limit reached (128)")
            return None
        self._error = ""
        return self.session.add_layer(
            group_first_stroke=group_first_stroke,
            selection_group=selection_group,
        )

    def _schedule_action(self, name: str, action: Callable[[], None]) -> bool:
        """Move Blender operators and task creation out of the draw callback.

        Returns False when another action is still queued and this one is dropped.
        A running action may queue one follow-up (closing a tab switches to its
        neighbour); it runs next, and the editor stays busy in between.
        """
        if self._pending_action:
            if self._running_action and self._chained_action is None:
                self._chained_action = (name, action)
                return True
            return False
        self._pending_action = name

        def run(_context: bpy.types.Context | None = None) -> None:
            self._running_action = True
            self._chained_action = None
            try:
                if self.visible:
                    action()
            finally:
                self._running_action = False
                chained = self._chained_action
                self._chained_action = None
                self._pending_action = ""
                if chained is not None:
                    self._schedule_action(*chained)

        self.app.schedule_action(run)
        return True

    def _open_reference_picker(self) -> None:
        limit = reference_limit(self.session.model_name)
        if limit <= 0 or self._used_reference_slots() >= limit:
            self._error = _T("Reference limit reached")
            return
        callback_id = FileCallbackRegistry.register_callback(self._receive_reference_selection)
        if not callback_id:
            self._error = _T("The file picker is busy. Close it and try again.")
            return
        try:
            bpy.ops.bas.file_importer(
                "INVOKE_DEFAULT",
                callback_id=callback_id,
                filter_glob=_IMAGE_FILTER_GLOB,
            )
        except (RuntimeError, TypeError, ValueError) as error:
            FileCallbackRegistry.unregister_callback(callback_id)
            logger.warning("Cannot open image-edit reference picker: %s", error)
            self._error = _T(str(error))

    def _receive_reference_selection(self, paths: list[str]) -> None:
        if not self.visible:
            return
        if self.canvas.wand_history_pending:
            self._error = _T("Wait for the current selection to finish")
            return
        limit = reference_limit(self.session.model_name)
        if limit <= 0:
            self._error = _T("Reference limit reached")
            return
        additions: list[str] = []
        known_paths = set(self.session.reference_paths)
        for path in paths:
            if path and path not in known_paths:
                additions.append(path)
                known_paths.add(path)
        if self._used_reference_slots() + len(additions) > limit:
            self._error = _T("Reference limit reached")
            return
        for path in additions:
            self.session.add_reference(path)
        if additions:
            self._error = ""

    def _submit(self) -> None:
        if self.__dict__.get("training_offline", False):
            self._error = _T("AI actions are unavailable during this local practice.")
            return
        if self._preview_session is not None:
            return
        try:
            document = self.document
            if document is not None and not self._checkpoint_session(force=True):
                return
            account = Account.get_instance()
            base_revision = document.revision if document is not None else None
            request_signature = ""
            submitted_count = 0

            def submit_to_history(model_name: str, params: dict[str, str | bool | list[str]]) -> str:
                nonlocal request_signature, submitted_count
                source_locations = self.session.source_locations if self.session.local_reference else None
                if document is None or base_revision is None:
                    return self.app.client.add_edit_task(
                        model_name, params, account, source_locations=source_locations,
                    )
                if document.revision != base_revision:
                    raise ValueError("The image document changed after the request was prepared")
                if not request_signature:
                    request_signature = request_fingerprint(
                        document.id, base_revision, self.ai_scope, model_name, params,
                        self._batch_count if self.ai_scope == "whole" else 1,
                    )
                if submitted_count == 0 and document.has_submission_signature(request_signature):
                    raise ValueError("This image edit was already submitted. Change the request before submitting again.")
                task_id = str(uuid4())
                document.queue_submission(
                    task_id, base_revision=base_revision, signature=request_signature,
                    label="AI whole-image edit" if self.ai_scope == "whole" else "AI region edit",
                    recipe=ImageRecipe(model=model_name, prompt=str(params.get("prompt", "")),
                                       scope=self.ai_scope, resolution=str(params.get("resolution", "")),
                                       aspect_ratio=str(params.get("aspect_ratio", "")),
                                       reference_count=len(self.session.reference_paths)),
                )
                document.bind_submission_processing_identity(
                    task_id, TaskQuery(task_id, scope=account.session_scope).identity,
                )
                try:
                    actual_id = self.app.client.add_edit_task(
                        model_name, params, account,
                        source_locations=source_locations, task_id=task_id,
                    )
                except Exception:
                    document.set_submission_status(task_id, "unknown")
                    raise
                if actual_id != task_id:
                    document.set_submission_status(task_id, "unknown")
                    raise RuntimeError("The generated task ID did not match the saved document request")
                submitted_count += 1
                return task_id
            if self.ai_scope == "whole":
                prepared = prepare_whole_image(
                    self.session,
                    resolution=self._resolution or None,
                    aspect_ratio=self._aspect_ratio or None,
                    batch_count=self._batch_count,
                    document_id=document.id if document is not None else "",
                    base_revision=document.revision if document is not None else None,
                )
                signature = (
                    prepared.document_id, prepared.base_revision, prepared.model_name,
                    prepared.prompt, prepared.input_hashes, prepared.resolution,
                    prepared.aspect_ratio, prepared.batch_count,
                )
                if document is None and signature == self._last_whole_submission:
                    self._error = _T("This image edit was already submitted. Change the request before submitting again.")
                    return
                try:
                    task_ids = submit_whole_image(
                        prepared,
                        history_submitter=submit_to_history,
                        revision_getter=(lambda: document.revision) if document is not None else None,
                    )
                except PartialWholeImageSubmissionError as error:
                    self._last_whole_submission = signature
                    self._error = _T("Some image edits were submitted: {ids}").format(
                        ids=", ".join(error.submitted_task_ids),
                    )
                    return
                self._last_whole_submission = signature
                self._error = ""
                self._next_result_sync_at = 0.0
                self.app.push_success_message(_T("Image edit submitted: {count}").format(count=len(task_ids)))
                return
            task_id = submit_session(
                self.session,
                replace_original=self.app.image_edit_modify_original if document is None else False,
                history_submitter=submit_to_history,
            )
            if document is None:
                self.session.completed = True
                self.close()
            else:
                self._next_result_sync_at = 0.0
                self.app.push_success_message(_T("Image edit submitted: {count}").format(count=1))
        except Exception as error:
            logger.exception("Image edit submission failed")
            self._error = error.format_message(_T) if isinstance(error, TranslatableExceptionMixin) else _T(str(error))

    def _hand_off(self) -> None:
        if self.__dict__.get("training_offline", False):
            self._error = _T("Finish or pause this local practice before using other tools.")
            return
        if self._preview_session is not None:
            return
        try:
            hand_off_to_generator(self.app, self.session)
            self.session.completed = True
            self.close()
        except Exception as error:
            logger.exception("Image edit hand-off failed")
            self._error = error.format_message(_T) if isinstance(error, TranslatableExceptionMixin) else _T(str(error))

    def _secondary_button_style(self, *, selected: bool = False) -> TextButtonStyle:
        theme = get_theme()
        if self._style_theme is not theme:
            secondary = theme.controls.buttons.secondary
            selected_role = theme.controls.buttons.selected
            self._secondary_style = text_button_style(
                secondary.fill,
                secondary.label,
                strokes=stroke_layers(secondary.stroke),
            )
            self._selected_style = text_button_style(
                selected_role.fill,
                selected_role.label,
                strokes=stroke_layers(selected_role.stroke),
            )
            hover_ring = (state(
                (0.0, 0.0, 0.0, 0.0),
                (*theme.palette.text[:3], 0.45),
                (*theme.palette.text[:3], 0.7),
            ), 2.0)
            self._toolbar_style = replace(
                self._secondary_style,
                box=replace(self._secondary_style.box, strokes=(*self._secondary_style.box.strokes, hover_ring)),
            )
            self._toolbar_selected_style = replace(
                self._selected_style,
                box=replace(self._selected_style.box, strokes=(*self._selected_style.box.strokes, hover_ring)),
            )
            self._secondary_icon_style_cache = icon_button_style(
                secondary.fill,
                secondary.label,
                strokes=stroke_layers(secondary.stroke),
            )
            self._selected_icon_style_cache = icon_button_style(
                selected_role.fill,
                selected_role.label,
                strokes=stroke_layers(selected_role.stroke),
            )
            # The AI-region name reads as text, not a filled control; only the
            # label colour marks the active region.
            transparent = state((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0))
            # A close mark inside a chip: no box of its own, a faint label-tinted wash on hover.
            self._chip_close_styles = tuple(
                icon_button_style(
                    state((0.0, 0.0, 0.0, 0.0), (*role.label.normal[:3], 0.16), (*role.label.normal[:3], 0.28)),
                    role.label,
                )
                for role in (secondary, selected_role)
            )
            self._layer_title_style = text_button_style(
                transparent,
                state(theme.palette.text_muted, theme.palette.text),
                text_align=(0.0, 0.5),
            )
            self._layer_title_active_style = text_button_style(
                transparent,
                state(theme.palette.text, theme.palette.accent_hovered),
                text_align=(0.0, 0.5),
            )
            self._style_theme = theme
        style = self._selected_style if selected else self._secondary_style
        if style is None:
            raise RuntimeError("Image editor theme styles are unavailable")
        return style

    def _toolbar_button_style(self, *, selected: bool = False) -> TextButtonStyle:
        self._secondary_button_style()
        style = self._toolbar_selected_style if selected else self._toolbar_style
        if style is None:
            raise RuntimeError("Image editor theme styles are unavailable")
        return style

    def _secondary_icon_style(self) -> IconButtonStyle:
        self._secondary_button_style()
        style = self._secondary_icon_style_cache
        if style is None:
            raise RuntimeError("Image editor icon style is unavailable")
        return style

    def _selected_icon_style(self) -> IconButtonStyle:
        self._secondary_button_style()
        style = self._selected_icon_style_cache
        if style is None:
            raise RuntimeError("Image editor selected icon style is unavailable")
        return style

    def _chip_close_icon_style(self, *, selected: bool) -> IconButtonStyle:
        self._secondary_button_style()
        styles = self._chip_close_styles
        if styles is None:
            raise RuntimeError("Image editor chip close style is unavailable")
        return styles[1] if selected else styles[0]

    def _layer_title_button_style(self, *, active: bool) -> TextButtonStyle:
        self._secondary_button_style()
        style = self._layer_title_active_style if active else self._layer_title_style
        if style is None:
            raise RuntimeError("Image editor layer title style is unavailable")
        return style


def _pack_color(color: tuple[float, float, float, float]) -> int:
    red, green, blue, alpha = color
    return (
        (max(0, min(255, int(alpha * 255.0))) << 24)
        | (max(0, min(255, int(blue * 255.0))) << 16)
        | (max(0, min(255, int(green * 255.0))) << 8)
        | max(0, min(255, int(red * 255.0)))
    )
