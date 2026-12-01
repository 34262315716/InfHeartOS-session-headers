"""Element and atlas controls for a document-backed image editor inspector."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, replace
import math
from pathlib import Path
import re
from typing import Callable, TYPE_CHECKING, cast
from zipfile import BadZipFile

import bpy
import numpy as np
from slimgui import imgui

from ...i18n import _T
from ...logger import logger
from ...utils.image_processor import ImageProcessor
from ..gui.app.style_scopes import popup_surface, push_checkbox, push_text_input
from ..gui.app.themes import get_theme
from ..gui.controls import (
    Button, Drag, Dropdown, decorated_control_metrics, drag_style,
    dropdown_style, text_button_style,
)
from ..gui.paint import stroke_layers
from ..gui.components.layer_list import LayerAction, LayerEvent, LayerList, LayerRow
from ..gui.components.slice_grid import SliceGridControls, SliceGridValues
from ..gui.material_symbols import material_icon
from ..gui.tooltip import request_item_tooltip
from ..ops import FileCallbackRegistry
from .document_elements import (
    CandidateState, DocumentElements, ElementGroup, ElementInfo, LayerLift, SliceMode, SliceSpec,
)
from .layer_clipboard import ClipboardImage, LayerClipboard, selection_pixels
from .lifted_layers import LiftTexels, lift_texels
from .mask_preview import RGBAImageTexture
from .options_row import OptionsRow
from .pixel_layers import BLEND_MODES, BlendMode, PixelElement
from .pixel_tool_state import PixelToolTransaction
from .slicing import Bounds, MAX_SLICES, cell_bounds
from .workspace_canvas import ElementGesture, ElementTransform, RectangleGesture, rectangle_handles, rectangle_hit

if TYPE_CHECKING:
    from ..gui.app.themes import Theme
    from ..gui.controls import TextButtonStyle
    from .document import ImageDocument
    from .layers import EditSession, MaskLayer


SLICE_MAX_ROWS: int = 64
SLICE_MAX_COLUMNS: int = 64
SLICE_MIN_CELL_SIZE: int = 8
SLICE_MAX_CELL_SLICES: int = 4096
SLICE_LABEL_MIN_SCREEN_SIZE: float = 18.0
# Texel edge lifted drag layers are prepared at before the canvas asks for one.
LIFT_TEXEL_EDGE: int = 2048
_LIFT_TEXEL_CACHE_SIZE = 8

_SLICE_MODES = (
    ("grid", "Grid"), ("cells", "Cell Size"),
    ("guides", "Guides"), ("alpha", "Transparency"), ("manual", "Manual Rectangles"),
)


def parse_guides(value: str) -> tuple[int, ...]:
    """Accept comma, semicolon or whitespace separated pixel boundaries."""
    if not value.strip():
        return ()
    try:
        return tuple(int(part) for part in re.split(r"[,;\s]+", value.strip()))
    except ValueError as error:
        raise ValueError("Guides must be whole pixel coordinates") from error


_BLEND_LABELS: dict[BlendMode, str] = {
    "normal": "Normal", "multiply": "Multiply", "screen": "Screen", "overlay": "Overlay",
    "darken": "Darken", "lighten": "Lighten", "color_dodge": "Color Dodge", "color_burn": "Color Burn",
    "soft_light": "Soft Light", "hard_light": "Hard Light", "difference": "Difference",
    "exclusion": "Exclusion", "linear_dodge": "Linear Dodge (Add)", "linear_burn": "Linear Burn",
}

_BACKGROUND_ROW = "__background__"
_GROUP_ROW = "group:"
_LAYER_CONTEXT_POPUP = "##ImageLayerContext"


@dataclass(frozen=True)
class SlicePreview:
    document: "ImageDocument"
    revision: int
    spec: SliceSpec
    count: int
    examples: tuple[tuple[int, int, int], ...]
    bounds: tuple[tuple[int, tuple[int, int, int, int]], ...] = ()


class ElementsPanel:
    """Draw and schedule element operations without owning the host canvas."""

    def __init__(
        self,
        app,
        *,
        current_document: Callable[[], ImageDocument | None],
        before_change: Callable[[], bool],
        after_change: Callable[[], None],
        schedule_action: Callable[[str, Callable[[], None]], bool | None],
        on_export: Callable[[Path], None] | None = None,
        publish_slices: Callable[[ImageDocument, int, SliceSpec, tuple[int, ...], str, str], None] | None = None,
        slice_targets: Callable[[], tuple[tuple[str, str], ...]] | None = None,
        on_layer_added: Callable[[str, bool], None] | None = None,
        stage_update: Callable[[DocumentElements, CandidateState, str], None] | None = None,
        commit_pending: Callable[[], bool] | None = None,
        request_redraw: Callable[[], None] | None = None,
    ) -> None:
        """``stage_update`` writes a released transform on a worker (``commit_pending``
        reports it); without it the commit runs as a scheduled action. With
        ``request_redraw`` drag previews composite on a background thread."""
        self.app = app
        self._current_document = current_document
        self._before_change = before_change
        self._after_change = after_change
        self._schedule_action = schedule_action
        self._on_export = on_export
        self._publish_slices = publish_slices
        self._slice_targets = slice_targets
        self._on_layer_added = on_layer_added
        self._stage_update = stage_update
        self._commit_pending = commit_pending
        self._request_redraw = request_redraw
        self._slice_destination = "library"
        self._document: ImageDocument | None = None
        self._editor: DocumentElements | None = None
        self._revision = -1
        self._last_read_error = ""
        self._view = "elements"
        self._selected_id = ""
        self._name_draft: tuple[str, str] | None = None
        self._blend_dropdown = Dropdown(dropdown_style(), "##ImageElementBlend")
        self._opacity_drag = Drag(drag_style(), "##ImageLayerOpacity")
        self._layer_list = LayerList("ImageLayers")
        self._collapsed_groups: set[str] = set()
        self._opacity_draft: tuple[str, float] | None = None
        self._bar_drags = {field: Drag(drag_style(), f"##TransformBar{field}")
                           for field in ("x", "y", "scale_x", "scale_y", "rotation")}
        self._bar_transform: tuple[str, ElementTransform] | None = None
        # The bar's width and height fields keep the layer's aspect ratio while linked.
        self._bar_link_scale = True
        self._slice_mode: SliceMode = "grid"
        self._slice_grid_controls = SliceGridControls("ImageSlice")
        self._slice_grid = SliceGridValues(rows=2, columns=2)
        self._slice_region: Bounds | None = None
        self._slice_rectangles: list[Bounds] = []
        self._slice_action = "pick"
        self._slice_gesture: RectangleGesture | None = None
        self._slice_gesture_index: int | None = None
        self._slice_selected_rect: int | None = None
        self._slice_box: tuple[float, float, float, float] | None = None
        self._slice_shift = False
        self._slice_selection_before: set[int] = set()
        self._slice_topology: tuple[str, int, int] | None = None
        self._slice_preview_key: tuple[ImageDocument, int, SliceSpec] | None = None
        self._slice_frame_size: tuple[int, int] | None = None
        self._slice_notice = ""
        self._slice_error = ""
        self._button_theme: Theme | None = None
        self._button_styles: dict[tuple[bool, bool], TextButtonStyle] = {}
        self._rows = 2
        self._columns = 2
        self._cell_width = 256
        self._cell_height = 256
        self._include_partial = True
        self._vertical_guides = ""
        self._horizontal_guides = ""
        self._alpha_threshold = 1
        self._min_area = 1
        self._connectivity = 8
        self._prefix = "slice"
        self._preview: SlicePreview | None = None
        self._canvas_tool: str | None = None
        self._source_scope = "background"
        self._extract_mode = "copy"
        self._element_gesture: ElementGesture | None = None
        self._transform_preview: ElementTransform | None = None
        self._canvas_preview: np.ndarray | None = None
        # Full-resolution candidate behind the preview, for exact pixel-mode regions.
        self._canvas_preview_state: CandidateState | None = None
        self._canvas_preview_serial = 0
        # Revision a released transform is committing against; its placement
        # stays held on canvas and in the bar until that commit lands or fails.
        self._transform_commit: int | None = None
        # Latest-wins background drag previews: one composite in flight for the
        # newest requested state; results requested before a cancel are dropped.
        # A job renders either the proxy or, while the canvas shows exact
        # pixels, only the visible region at full resolution.
        self._preview_pool: ThreadPoolExecutor | None = None
        self._preview_future: Future[np.ndarray] | None = None
        self._preview_job: tuple[int, CandidateState, tuple[int, int, int, int] | None] | None = None
        self._preview_request: tuple[int, DocumentElements, CandidateState] | None = None
        self._preview_requests = 0
        self._preview_floor = 0
        self._proxy_done = 0
        self._region_done: tuple[int, tuple[int, int, int, int]] | None = None
        # Exact region the canvas currently shows in pixel mode, and the latest
        # finished one: (rect, pixels, state). It may trail the drag by a job.
        self._region_wanted: tuple[int, int, int, int] | None = None
        self._canvas_region: tuple[tuple[int, int, int, int], np.ndarray, CandidateState] | None = None
        self._canvas_region_serial = 0
        # A transform drag's GPU-drawn layers: the preview then shows only the
        # backdrop beneath the moving layer, and the canvas blends the lifted
        # layers over it at the live placement once their texels are ready.
        self._lift: LayerLift | None = None
        self._lift_texels: tuple[LiftTexels, ...] | None = None
        self._lift_edge = 0
        self._lift_wanted_edge = LIFT_TEXEL_EDGE
        self._lift_job: tuple[LayerLift, int, Future[tuple[LiftTexels, ...]]] | None = None
        # A layer whose texels failed to prepare drags on the CPU path until the gesture ends.
        self._lift_blocked = ""
        self._texel_cache: dict[tuple[int, int, bool, int], tuple[PixelElement, LiftTexels]] = {}
        # A text layer double-clicked with the transform tool; the editor
        # takes it and switches to the Text tool.
        self.text_edit_request = ""
        self._excluded_slices: set[int] = set()
        self._guide_gesture: tuple[str, int, tuple[int, ...]] | None = None
        self._selected_guide: tuple[str, int] | None = None
        self._add_guide: str | None = None
        self._multiple_ids: set[str] = set()
        self._selected_group = ""
        self._group_name_draft: tuple[str, str] | None = None
        self._edit_target = "pixels"
        self._thumbnails: dict[str, RGBAImageTexture] = {}

    def _bind(self, document: ImageDocument) -> DocumentElements:
        if self._document is not document:
            self._clear_thumbnails()
            self.cancel_canvas_gesture()
            self._reset_slices()
            self._excluded_slices.clear()
            self._document = document
            self._editor = DocumentElements(document)
            self._revision = -1
            self._selected_id = ""
            self._multiple_ids.clear()
            self._selected_group = ""
            self._name_draft = None
            self._preview = None
            self._last_read_error = ""
        if self._revision != document.revision:
            self._clear_thumbnails()
            self.cancel_canvas_gesture()
            self._revision = document.revision
            self._name_draft = None
            self._opacity_draft = None
            self._preview = None
            self._last_read_error = ""
        size = (document.state.frame.width, document.state.frame.height)
        if self._slice_frame_size is not None and self._slice_frame_size != size:
            self._reset_slices()
            self._slice_notice = "Image dimensions changed; slice layout reset."
        self._slice_frame_size = size
        assert self._editor is not None
        return self._editor

    def _reset_slices(self) -> None:
        self._rows, self._columns = 2, 2
        self._slice_mode = "grid"
        self._slice_region = None
        self._slice_rectangles.clear()
        self._slice_grid = SliceGridValues(rows=2, columns=2)
        self._slice_action = "pick"
        self._slice_error = ""
        self._slice_notice = ""
        self._slice_selected_rect = None
        self._slice_topology = None
        self._slice_preview_key = None
        self._excluded_slices.clear()
        self._preview = None

    def prepare_slices(self) -> None:
        document = self._current_document()
        if document is not None:
            self._bind(document)
            self._make_preview(document, document.revision)

    def _clear_thumbnails(self) -> None:
        for texture in self._thumbnails.values():
            texture.close()
        self._thumbnails.clear()

    def close(self) -> None:
        self.cancel_canvas_gesture()
        self._clear_thumbnails()
        if self._preview_pool is not None:
            self._preview_pool.shutdown(wait=False, cancel_futures=True)
            self._preview_pool = None
        self._preview_future = None

    def poll(self) -> None:
        """Adopt background drag previews and settle a held transform; call once per frame
        after the staging host adopted its finished commits."""
        self._poll_preview()
        self._poll_lift()
        if (self._transform_commit is None or self._commit_pending is None
                or self._commit_pending()):
            return
        document = self._current_document()
        if document is not None and document is self._document:
            self._bind(document)  # adopted: the new revision replaces the held placement
        # Adopted, rejected or failed, the committed placement is current again.
        self.cancel_canvas_gesture()

    def _thumbnail(self, identifier: str, rgba: np.ndarray, revision: int) -> int:
        texture = self._thumbnails.get(identifier)
        if texture is None:
            texture = RGBAImageTexture()
            self._thumbnails[identifier] = texture
        step = max(1, math.ceil(max(rgba.shape[:2]) / 64))
        return texture.texture_rgba(rgba[::step, ::step], revision)

    @property
    def selected_element_id(self) -> str:
        return self._selected_id

    def queue_layer_operation(self, document: ImageDocument, operation: str) -> None:
        """Keyboard entry for layer-tree actions (duplicate, merge_down, merge_visible)."""
        if operation == "merge_visible" or self._selected_id:
            self._queue_tree_action(document, self._selected_id, operation)

    @property
    def source_scope(self) -> str:
        return self._source_scope

    @property
    def selection_scope(self) -> str:
        return self._source_scope

    @property
    def edit_target(self) -> str:
        return self._edit_target

    @edit_target.setter
    def edit_target(self, value: str) -> None:
        if value not in ("pixels", "mask"):
            raise ValueError("Unknown pixel editing target")
        if value != self._edit_target:
            self.cancel_canvas_gesture()
            self._edit_target = value

    def document_elements(self) -> DocumentElements | None:
        document = self._current_document()
        return self._bind(document) if document is not None else None

    def set_source_scope(self, scope: str) -> None:
        if scope not in {"background", "current_layer", "composite"}:
            raise ValueError("Invalid image sampling source")
        if scope != self._source_scope:
            self.cancel_canvas_gesture()
            self._source_scope = scope
        if scope == "composite":
            self._extract_mode = "copy"

    @property
    def canvas_mode(self) -> str | None:
        return self._canvas_tool

    def set_canvas_tool(self, tool: str | None) -> None:
        if tool not in {None, "transform", "slices"}:
            raise ValueError("Unknown image workspace canvas tool")
        if tool != self._canvas_tool:
            self.cancel_canvas_gesture()
        self._canvas_tool = tool
        self._view = "slices" if tool == "slices" else "elements"

    def select_pixel_element(self, identifier: str, *, activate_transform: bool = True) -> None:
        document = self._current_document()
        if document is None:
            return
        editor = self._bind(document)
        if identifier and identifier not in {item.id for item in editor.elements()}:
            return
        if identifier != self._selected_id:
            self.cancel_canvas_gesture()
        self._selected_id = identifier
        self._selected_group = ""
        self._edit_target = "pixels"
        self._name_draft = None
        self.set_source_scope("current_layer" if identifier else "background")
        if activate_transform:
            self.set_canvas_tool("transform")

    def cancel_canvas_gesture(self) -> None:
        if self._slice_gesture is not None:
            gesture = self._slice_gesture
            if self._slice_action == "range":
                self._slice_region = self._integer_bounds(gesture.before) if gesture.before else None
            elif self._slice_action == "edit" and self._slice_gesture_index is not None and gesture.before:
                self._slice_rectangles[self._slice_gesture_index] = self._integer_bounds(gesture.before)
            elif self._slice_action == "box":
                self._excluded_slices = self._slice_selection_before.copy()
            self._preview = None
            self._slice_preview_key = None
        self._slice_gesture = None
        self._slice_gesture_index = None
        self._slice_box = None
        if self._guide_gesture is not None:
            axis, _index, original = self._guide_gesture
            self._set_guides(axis, original)
        self._element_gesture = None
        self._guide_gesture = None
        self._transform_preview = None
        self._transform_commit = None
        self._bar_transform = None
        self._canvas_preview = None
        self._canvas_preview_state = None
        self._canvas_region = None
        self._region_wanted = None
        self._lift_blocked = ""
        self._clear_lift()
        self._drop_pending_previews()

    def _clear_lift(self) -> None:
        self._lift = None
        self._lift_texels = None
        self._lift_edge = 0
        self._lift_job = None

    def _drop_pending_previews(self) -> None:
        self._preview_request = None
        self._preview_floor = self._preview_requests

    @property
    def canvas_gesture_active(self) -> bool:
        return any(item is not None for item in (
            self._element_gesture, self._guide_gesture, self._slice_gesture))

    @property
    def canvas_preview_rgba(self) -> np.ndarray | None:
        # A lifted backdrop lacks the moving layer: show it only once the layer can be drawn over it.
        if self._lift is not None and self._lift_texels is None:
            return None
        return self._canvas_preview

    def canvas_lifted_layers(self, edge: int) -> tuple[tuple[PixelElement, LiftTexels], ...] | None:
        """Layers the canvas blends over the preview backdrop, bottom to top; call every frame.

        ``edge`` is the texel edge the canvas wants, e.g. native-resolution
        texels while it shows exact pixels. ``None`` while nothing is lifted
        or the texels are not ready; the preview is then a full composite.
        """
        self._lift_wanted_edge = edge
        self._poll_lift()
        lift, texels, preview = self._lift, self._lift_texels, self._transform_preview
        if lift is None or texels is None or preview is None:
            return None
        if (edge > self._lift_edge and self._lift_job is None
                and any(max(pixel.native_size) > self._lift_edge for pixel in (lift.layer, *lift.above))):
            self._submit_lift_texels(lift, edge)  # sharper texels; the current ones stay meanwhile
        moving = copy(lift.layer)
        moving.x, moving.y = preview.x, preview.y
        moving.scale, moving.scale_y = preview.scale, preview.vertical_scale
        moving.rotation_degrees = preview.rotation_degrees
        return ((moving, texels[0]), *zip(lift.above, texels[1:]))

    @property
    def canvas_preview_revision(self) -> int:
        return self._canvas_preview_serial

    def hold_canvas_preview(self, state: CandidateState | None) -> None:
        """Show an owner's candidate state, e.g. a text layer hidden while it is re-edited.

        A new document revision or any canvas gesture replaces it.
        """
        editor = self._editor
        if self._element_gesture is not None or self._transform_commit is not None:
            return
        self._drop_pending_previews()
        self._canvas_region = None
        if state is None or editor is None:
            self._canvas_preview = None
            self._canvas_preview_state = None
            return
        self._canvas_preview_state = state
        self._canvas_preview = editor.preview_state(state, 1024)
        self._canvas_preview_serial += 1

    def canvas_preview_region(
        self, rect: tuple[int, int, int, int] | None,
    ) -> tuple[tuple[int, int, int, int], np.ndarray, int] | None:
        """Exact pixels of the previewed state for the canvas's pixel-mode window; call every frame.

        ``rect`` (left, top, right, bottom) is what the canvas shows now, or
        ``None`` once it stops showing exact pixels. Returns the latest
        finished (rect, pixels, revision). During a drag the region renders on
        the preview worker, so it may trail the pointer by a job and cover an
        older rect; the canvas keeps showing it instead of blocking the frame.
        """
        self._region_wanted = rect
        state = self._canvas_preview_state
        editor = self._editor
        if rect is None or state is None or editor is None or (self._lift is not None and self._lift_texels is None):
            return None
        if self._request_redraw is None or self._preview_request is None:
            # Held and synchronous previews have no worker job to wait for.
            current = self._canvas_region
            if current is None or current[0] != rect or current[2] is not state:
                self._canvas_region = (rect, editor.preview_region(state, rect), state)
                self._canvas_region_serial += 1
        else:
            self._poll_preview()
        region = self._canvas_region
        return None if region is None else (region[0], region[1], self._canvas_region_serial)

    @staticmethod
    def _transform(info: ElementInfo) -> ElementTransform:
        return ElementTransform(info.x, info.y, info.scale, info.rotation_degrees, info.native_size,
                                info.vertical_scale)

    def handle_canvas_input(
        self, session: EditSession, point: tuple[float, float], *,
        hovered: bool, pressed: bool, down: bool, escape: bool,
        shift: bool, radius: float, nudge: tuple[int, int] = (0, 0),
        delete: bool = False, double: bool = False,
    ) -> None:
        document = self._current_document()
        if document is None or self._canvas_tool is None:
            self.cancel_canvas_gesture()
            return
        editor = self._bind(document)
        if escape:
            self.cancel_canvas_gesture()
            self._add_guide = None
            return
        try:
            if self._canvas_tool == "transform":
                if hovered and double and self._element_gesture is None:
                    hit = editor.hit_test(*point)
                    if hit and any(item.id == hit and item.text_spec for item in editor.elements()):
                        self.text_edit_request = hit
                        return
                self._handle_transform(document, editor, point, hovered=hovered, pressed=pressed,
                                       down=down, shift=shift, radius=radius, nudge=nudge)
            elif self._canvas_tool == "slices":
                self._handle_slices(document, point, hovered=hovered, pressed=pressed,
                                    down=down, radius=radius, delete=delete, shift=shift)
        except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error:
            self.cancel_canvas_gesture()
            self._error("Unable to edit canvas", error)

    def _handle_transform(
        self, document: ImageDocument, editor: DocumentElements,
        point: tuple[float, float], *, hovered: bool, pressed: bool,
        down: bool, shift: bool, radius: float, nudge: tuple[int, int],
    ) -> None:
        current = next((item for item in editor.elements() if item.id == self._selected_id), None)
        if self._transform_commit is not None:
            return  # a new gesture would start from the placement still being saved
        if self._element_gesture is None:
            if nudge != (0, 0) and current is not None and not current.locked:
                distance = 10 if shift else 1
                nudged = replace(self._transform(current), x=current.x + nudge[0] * distance,
                                 y=current.y + nudge[1] * distance)
                self._show_transform_preview(editor, current.id, nudged)
                self._commit_transform(document, editor, current.id, nudged)
                return
            if not hovered or not pressed:
                return
            grip = None
            if current is not None and not current.locked and current.visible:
                grip = self._transform(current).hit_handle(point, radius)
            if grip is None:
                hit = editor.hit_test(*point)
                self.select_pixel_element(hit or "")
                current = next((item for item in editor.elements() if item.id == hit), None)
                grip = "move"
            if current is None or current.locked:
                return
            self._element_gesture = ElementGesture(
                current.id, document.revision, self._transform(current), point, grip)
        gesture = self._element_gesture
        if gesture.revision != document.revision or gesture.identifier != self._selected_id:
            self.cancel_canvas_gesture()
            return
        preview = gesture.preview(point, shift=shift)
        if preview != self._transform_preview and (
                preview != gesture.before or self._canvas_preview is not None or self._lift is not None):
            self._show_transform_preview(editor, gesture.identifier, preview)
        if down:
            return
        moved = preview != gesture.before
        if not moved:
            self.cancel_canvas_gesture()
            return
        self._commit_transform(document, editor, gesture.identifier, preview)

    def _commit_transform(self, document: ImageDocument, editor: DocumentElements, identifier: str,
                          final: ElementTransform) -> None:
        """Commit a released placement and hold it on canvas, outline and bar until it lands.

        Dropping it first snapped the outline back to the old placement and
        flashed the old image while the commit was written.
        """
        self._element_gesture = None
        self._bar_transform = None
        self._transform_preview = final
        self._transform_commit = document.revision
        changes = {"x": final.x, "y": final.y, "scale": final.scale, "scale_y": final.vertical_scale,
                   "rotation_degrees": final.rotation_degrees}
        if self._stage_update is None or self._commit_pending is None:
            self._queue_element_update(document, identifier, keep_preview=True, **changes)
            return
        try:
            if self._commit_pending() or not self._before_change():
                self.cancel_canvas_gesture()
                return
            state = editor.element_update_state(identifier, **changes)
            self._stage_update(editor, state, "Transform element")
        except (KeyError, OSError, RuntimeError, ValueError) as error:
            self.cancel_canvas_gesture()
            self._error("Unable to update element", error)

    def _show_transform_preview(self, editor: DocumentElements, identifier: str, preview: ElementTransform) -> None:
        self._transform_preview = preview
        if self._request_redraw is not None and self._lifted(editor, identifier):
            return  # the canvas draws the lifted layer at ``preview``; the backdrop is unchanged
        state = editor.element_update_state(
            identifier, x=preview.x, y=preview.y, scale=preview.scale, scale_y=preview.vertical_scale,
            rotation_degrees=preview.rotation_degrees)
        self._canvas_preview_state = state
        if self._request_redraw is None:
            self._canvas_preview = editor.preview_state(state, 1024)
            self._canvas_preview_serial += 1
            return
        # The outline follows the pointer every frame; the composite catches up
        # on the worker instead of stalling each drag frame.
        self._preview_requests += 1
        self._preview_request = (self._preview_requests, editor, state)
        self._poll_preview()

    def _lifted(self, editor: DocumentElements, identifier: str) -> bool:
        """Keep or start a GPU lift of ``identifier``; False when it must recomposite on the CPU."""
        lift = self._lift
        if lift is not None and lift.identifier == identifier and editor.lift_current(lift):
            return True
        self._clear_lift()
        lift = None if self._lift_blocked == identifier else editor.layer_lift(identifier)
        if lift is None:
            return False
        self._lift = lift
        # Older composites still contain the layer; only the backdrop may show from now on.
        self._drop_pending_previews()
        self._canvas_preview = None
        self._canvas_region = None
        self._canvas_preview_state = lift.backdrop
        self._preview_requests += 1
        self._preview_request = (self._preview_requests, editor, lift.backdrop)
        self._submit_lift_texels(lift, self._lift_wanted_edge)
        self._poll_preview()
        return True

    def _cached_texels(self, pixel: PixelElement, edge: int) -> LiftTexels | None:
        entry = self._texel_cache.get((id(pixel.pixels), id(pixel.visibility_mask), pixel.mask_enabled, edge))
        if (entry is None or entry[0].pixels is not pixel.pixels
                or entry[0].visibility_mask is not pixel.visibility_mask):
            return None
        return entry[1]

    def _submit_lift_texels(self, lift: LayerLift, edge: int) -> None:
        pixels = (lift.layer, *lift.above)
        cached = tuple(self._cached_texels(pixel, edge) for pixel in pixels)
        if all(item is not None for item in cached):
            self._lift_texels = cast(tuple[LiftTexels, ...], cached)
            self._lift_edge = edge
            return
        if self._preview_pool is None:
            self._preview_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="image-layer-preview")
        future = self._preview_pool.submit(
            lambda: tuple(item or lift_texels(pixel, edge) for item, pixel in zip(cached, pixels)))
        redraw = self._request_redraw
        if redraw is not None:
            future.add_done_callback(lambda _future: redraw())
        self._lift_job = (lift, edge, future)

    def _poll_lift(self) -> None:
        job = self._lift_job
        if job is None or not job[2].done():
            return
        self._lift_job = None
        lift, edge, future = job
        if lift is not self._lift:
            return
        try:
            texels = future.result()
        except Exception as exc:
            logger.warning("Image layer drag texels failed: %s", exc)
            # Back to CPU previews; the backdrop composited so far lacks the layer.
            self._lift_blocked = lift.identifier
            self._clear_lift()
            self._drop_pending_previews()
            self._canvas_preview = None
            self._canvas_region = None
            return
        for pixel, item in zip((lift.layer, *lift.above), texels):
            key = (id(pixel.pixels), id(pixel.visibility_mask), pixel.mask_enabled, edge)
            self._texel_cache.pop(key, None)
            self._texel_cache[key] = (pixel, item)
        while len(self._texel_cache) > _LIFT_TEXEL_CACHE_SIZE:
            del self._texel_cache[next(iter(self._texel_cache))]
        self._lift_texels = texels
        self._lift_edge = edge

    def _poll_preview(self) -> None:
        future = self._preview_future
        job = self._preview_job
        if future is not None and job is not None:
            if not future.done():
                return
            self._preview_future = None
            identifier, state, rect = job
            # Mark the job done even when it failed, so a failing state is not retried every frame.
            if rect is None:
                self._proxy_done = identifier
            else:
                self._region_done = (identifier, rect)
            try:
                rgba = future.result()
            except Exception as exc:
                logger.warning("Image layer preview failed: %s", exc)
            else:
                if identifier > self._preview_floor:
                    if rect is None:
                        self._canvas_preview = rgba
                        self._canvas_preview_serial += 1
                    else:
                        self._canvas_region = (rect, rgba, state)
                        self._canvas_region_serial += 1
        request = self._preview_request
        redraw = self._request_redraw
        if request is None or redraw is None:
            return
        identifier, editor, state = request
        rect = self._region_wanted
        # While exact pixels cover the view the proxy beneath them is hidden,
        # so the worker spends each job on the visible region alone.
        if rect is not None and self._canvas_preview is not None:
            if self._region_done == (identifier, rect):
                return
        elif self._proxy_done == identifier:
            return
        else:
            rect = None
        if self._preview_pool is None:
            self._preview_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="image-layer-preview")
        self._preview_job = (identifier, state, rect)
        if rect is None:
            self._preview_future = self._preview_pool.submit(editor.preview_state, state, 1024)
        else:
            self._preview_future = self._preview_pool.submit(editor.preview_region, state, rect)
        self._preview_future.add_done_callback(lambda _future: redraw())

    def _set_guides(self, axis: str, values: tuple[int, ...]) -> None:
        text = ", ".join(str(value) for value in values)
        if axis == "x":
            self._vertical_guides = text
        else:
            self._horizontal_guides = text

    def _valid_slice_preview(self, document: ImageDocument) -> SlicePreview | None:
        preview = self._preview
        try:
            spec = self._slice_spec()
        except ValueError:
            return None
        return preview if (preview is not None and preview.document is document
                           and preview.revision == document.revision and preview.spec == spec) else None

    def _handle_slices(
        self, document: ImageDocument, point: tuple[float, float], *,
        hovered: bool, pressed: bool, down: bool, radius: float, delete: bool,
        shift: bool = False,
    ) -> None:
        if self._slice_mode == "manual" and delete and self._slice_selected_rect is not None:
            index = self._slice_selected_rect
            self.cancel_canvas_gesture()
            self._slice_rectangles.pop(index)
            self._excluded_slices = {value - int(value > index + 1) for value in self._excluded_slices
                                     if value != index + 1}
            self._slice_selected_rect = None
            self._slice_topology = None
            self._make_preview(document, document.revision)
            return
        if self._slice_action in {"range", "draw", "edit", "box"}:
            self._handle_slice_rectangle(document, point, hovered=hovered, pressed=pressed,
                                         down=down, radius=radius, shift=shift)
            return
        if delete and self._selected_guide is not None and self._slice_mode == "guides":
            axis, index = self._selected_guide
            values = list(parse_guides(self._vertical_guides if axis == "x" else self._horizontal_guides))
            if index < len(values):
                values.pop(index)
                self._set_guides(axis, tuple(values))
                self._make_preview(document, document.revision)
            self._selected_guide = None
            return
        if self._guide_gesture is None and pressed and hovered:
            if self._add_guide is not None:
                self._slice_mode = "guides"
                axis = self._add_guide
                values = parse_guides(self._vertical_guides if axis == "x" else self._horizontal_guides)
                size = document.state.frame.width if axis == "x" else document.state.frame.height
                position = max(1, min(size - 1, round(point[0 if axis == "x" else 1])))
                self._set_guides(axis, tuple(sorted(set((*values, position)))))
                self._add_guide = None
                self._make_preview(document, document.revision)
                return
            if self._slice_mode == "guides":
                for axis, coordinate, text in (("x", point[0], self._vertical_guides),
                                                ("y", point[1], self._horizontal_guides)):
                    values = parse_guides(text)
                    index = next((i for i, value in enumerate(values) if abs(value - coordinate) <= radius), None)
                    if index is not None:
                        self._guide_gesture = (axis, index, values)
                        self._selected_guide = (axis, index)
                        break
            if self._guide_gesture is None:
                preview = self._valid_slice_preview(document)
                if preview is not None:
                    selected = next((index for index, (x0, y0, x1, y1) in preview.bounds
                                     if x0 <= point[0] < x1 and y0 <= point[1] < y1), None)
                    if selected is not None:
                        if selected in self._excluded_slices:
                            self._excluded_slices.remove(selected)
                        else:
                            self._excluded_slices.add(selected)
                        self._slice_notice = ""
                return
        if self._guide_gesture is not None:
            axis, index, original = self._guide_gesture
            size = document.state.frame.width if axis == "x" else document.state.frame.height
            values = list(original)
            position = max(1, min(size - 1, round(point[0 if axis == "x" else 1])))
            neighbors = [value for i, value in enumerate(original) if i != index]
            if position not in neighbors:
                values[index] = position
            self._set_guides(axis, tuple(values))
            if not down:
                self._guide_gesture = None
                self._make_preview(document, document.revision)

    @staticmethod
    def _integer_bounds(bounds: tuple[float, float, float, float]) -> Bounds:
        return round(bounds[0]), round(bounds[1]), round(bounds[2]), round(bounds[3])

    def _handle_slice_rectangle(self, document: ImageDocument, point: tuple[float, float], *,
                                hovered: bool, pressed: bool, down: bool, radius: float,
                                shift: bool) -> None:
        frame = document.state.frame
        point = max(0.0, min(frame.width, point[0])), max(0.0, min(frame.height, point[1]))
        action = self._slice_action
        if self._slice_gesture is None:
            if not hovered or not pressed:
                return
            before = None
            grip = "new"
            index = None
            if action == "range":
                before = self._slice_region
                grip = rectangle_hit(before, point, radius) if before else "new"
            elif action == "edit":
                index = self._slice_selected_rect
                if index is not None and index < len(self._slice_rectangles):
                    before = self._slice_rectangles[index]
                    grip = rectangle_hit(before, point, radius)
                if not grip or before is None:
                    index = next((i for i in reversed(range(len(self._slice_rectangles)))
                                  if rectangle_hit(self._slice_rectangles[i], point, 0)), None)
                    if index is None:
                        self._slice_selected_rect = None
                        return
                    before, grip = self._slice_rectangles[index], "move"
                self._slice_selected_rect = index
            elif action == "draw" and len(self._slice_rectangles) >= MAX_SLICES:
                raise ValueError("Too many atlas slices")
            self._slice_gesture = RectangleGesture(before, point, grip or "new", (frame.width, frame.height))
            self._slice_gesture_index = index
            self._slice_shift = shift
            self._slice_selection_before = self._excluded_slices.copy()
        gesture = self._slice_gesture
        bounds = self._integer_bounds(gesture.preview(point, shift=shift if action != "box" else False))
        self._slice_box = bounds
        valid = bounds[2] > bounds[0] and bounds[3] > bounds[1]
        if valid:
            if action == "range":
                self._slice_region = bounds
                self._make_preview(document, document.revision)
            elif action == "edit" and self._slice_gesture_index is not None:
                self._slice_rectangles[self._slice_gesture_index] = bounds
                self._make_preview(document, document.revision)
            elif action == "box":
                preview = self._valid_slice_preview(document)
                if preview is not None:
                    hits = {index for index, rect in preview.bounds
                            if rect[0] < bounds[2] and rect[2] > bounds[0]
                            and rect[1] < bounds[3] and rect[3] > bounds[1]}
                    self._excluded_slices = (self._slice_selection_before | hits if self._slice_shift
                                             else self._slice_selection_before - hits)
                    self._slice_notice = ""
        if down:
            return
        if action == "draw" and valid:
            self._slice_rectangles.append(bounds)
            self._slice_selected_rect = len(self._slice_rectangles) - 1
            self._make_preview(document, document.revision)
        elif action == "range" and not valid:
            self._slice_region = self._integer_bounds(gesture.before) if gesture.before else None
        self._slice_gesture = None
        self._slice_gesture_index = None
        self._slice_box = None

    def _convert_slices_to_rectangles(self, document: ImageDocument) -> None:
        preview = self._valid_slice_preview(document)
        if preview is None:
            return
        self.cancel_canvas_gesture()
        self._slice_rectangles = [bounds for _index, bounds in preview.bounds]
        self._slice_mode = "manual"
        self._slice_action = "edit"
        self._slice_selected_rect = 0 if self._slice_rectangles else None
        self._slice_topology = ("manual", 0, 0)
        self._make_preview(document, document.revision)

    def draw_canvas_overlay(self, draw_list: imgui.DrawList, origin: tuple[float, float],
                            display: tuple[float, float], unit: float) -> None:
        document = self._current_document()
        if document is None:
            return
        frame = document.state.frame
        color = imgui.get_color_u32((0.24, 0.82, 0.78, 1.0))
        muted = imgui.get_color_u32((0.7, 0.7, 0.7, 0.55))

        def screen(point: tuple[float, float]) -> tuple[float, float]:
            return origin[0] + point[0] / frame.width * display[0], origin[1] + point[1] / frame.height * display[1]

        def handle(point: tuple[float, float]) -> None:
            x, y = screen(point)
            half = 4.0 * unit
            draw_list.add_rect_filled((x - half, y - half), (x + half, y + half), color)

        if self._canvas_tool == "transform":
            current = next((item for item in self._bind(document).elements() if item.id == self._selected_id), None)
            if current is None or not current.visible:
                return
            transform = self._transform_preview or self._transform(current)
            corners = [transform.project(point) for point in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            for index, point in enumerate(corners):
                draw_list.add_line(screen(point), screen(corners[(index + 1) % 4]), color, 1.5 * unit)
            if not current.locked:
                radius = 7.0 * unit * frame.width / max(display[0], 1.0)
                handles = transform.handles(radius * 4)
                for _name, point in handles:
                    handle(point)
                draw_list.add_line(screen(transform.project((0, -1))), screen(handles[-1][1]), color, unit)
        elif self._canvas_tool == "slices":
            preview = self._valid_slice_preview(document)
            if preview is not None:
                for index, (x0, y0, x1, y1) in preview.bounds:
                    excluded = index in self._excluded_slices
                    shade = muted if excluded else color
                    lo, hi = screen((x0, y0)), screen((x1, y1))
                    draw_list.add_rect(lo, hi, shade, 0, 0, unit)
                    if min(hi[0] - lo[0], hi[1] - lo[1]) >= SLICE_LABEL_MIN_SCREEN_SIZE:
                        draw_list.add_text((lo[0] + 5 * unit, lo[1] + 5 * unit), shade,
                                           f"{index}" + (" ×" if excluded else ""))
                    if excluded:
                        draw_list.add_line(lo, hi, shade, unit)
            if self._slice_mode in {"grid", "cells"} and self._slice_region is not None:
                rect = self._slice_region
                draw_list.add_rect(screen((rect[0], rect[1])), screen((rect[2], rect[3])), color, 0, 0, 2 * unit)
                if self._slice_action == "range":
                    for _name, point in rectangle_handles(rect):
                        handle(point)
            if self._slice_box is not None and self._slice_action in {"box", "draw"}:
                rect = self._slice_box
                draw_list.add_rect(screen((rect[0], rect[1])), screen((rect[2], rect[3])), color, 0, 0, 2 * unit)
            if (self._slice_mode == "manual" and self._slice_action == "edit"
                    and self._slice_selected_rect is not None):
                for _name, point in rectangle_handles(self._slice_rectangles[self._slice_selected_rect]):
                    handle(point)
            if self._slice_mode == "guides":
                try:
                    vertical = parse_guides(self._vertical_guides)
                    horizontal = parse_guides(self._horizontal_guides)
                except ValueError:
                    return
                for value in vertical:
                    draw_list.add_line(screen((value, 0)), screen((value, frame.height)), color, 2 * unit)
                for value in horizontal:
                    draw_list.add_line(screen((0, value)), screen((frame.width, value)), color, 2 * unit)

    def _current(self, document: ImageDocument, revision: int) -> bool:
        if self._current_document() is document and document.revision == revision:
            return True
        self.app.push_error_message(_T("Image changed before the action ran. Try again."))
        return False

    def _error(self, label: str, error: Exception) -> None:
        logger.warning("Image element %s failed: %s", label, error)
        self.app.push_error_message(f"{_T(label)}: {_T(str(error))}")

    def _button(self, label: str, ident: str, unit: float, *, selected: bool = False, width: float = -1.0) -> bool:
        theme = get_theme()
        if theme is not self._button_theme:
            self._button_theme = theme
            self._button_styles.clear()
        slicing = self._canvas_tool == "slices"
        key = selected, slicing
        style = self._button_styles.get(key)
        if style is None:
            role = (theme.controls.buttons.selected if selected else
                    theme.controls.buttons.default if slicing else theme.controls.buttons.secondary)
            style = text_button_style(role.fill, role.label, strokes=stroke_layers(role.stroke))
            self._button_styles[key] = style
        return Button(style, ident).size(width, max(32.0 * unit, decorated_control_metrics()[0])).render(_T(label))

    def _paired(self, left: tuple[str, str], right: tuple[str, str], unit: float) -> tuple[bool, bool]:
        width = max(1.0, imgui.get_content_region_avail()[0])
        gap = imgui.get_style().item_spacing[0]
        half = max(1.0, (width - gap) * 0.5)
        first = self._button(*left, unit, width=half)
        imgui.same_line()
        second = self._button(*right, unit, width=half)
        return first, second

    def _number(self, label: str, ident: str, value: float, low: float, high: float,
                step: float, fmt: str, unit: float,
                soft_range: tuple[float, float] | None = None) -> float:
        imgui.text(_T(label))
        control = (Drag(drag_style(), ident)
                   .size(-1.0, max(32.0 * unit, decorated_control_metrics()[0]))
                   .range(low, high).speed(step).fmt(fmt))
        if soft_range is not None:
            control.soft_range(*soft_range)
        changed, result = control.render(float(value))
        return float(result) if changed else value

    def _text_input(self, label: str, ident: str, value: str) -> str:
        imgui.text(_T(label))
        imgui.set_next_item_width(-1.0)
        scope = push_text_input()
        try:
            changed, result = imgui.input_text(ident, value)
        finally:
            scope.pop()
        return result if changed else value

    def draw(self, session: EditSession, unit: float) -> None:
        """Compatibility layout for hosts that have not split their inspector."""
        self.draw_layer_tree(session, unit)
        self.draw_properties(session, unit)

    def draw_layer_tree(self, session: EditSession, unit: float) -> None:
        document = self._current_document()
        if document is None:
            return
        editor = self._bind(document)
        elements = tuple(reversed(editor.elements()))
        self._multiple_ids.intersection_update(item.id for item in elements)
        groups = {group.id: group for group in editor.groups()}
        self._collapsed_groups.intersection_update(groups)
        current = next((info for info in elements if info.id == self._selected_id), None)
        self._draw_layer_header(document, current, unit)
        rows = self._layer_rows(document, editor, elements, groups)
        height = max(3, min(len(rows), 8)) * 40.0 * unit + 2.0 * unit
        event = self._layer_list.render(rows, unit, height)
        if event is not None:
            self._handle_layer_event(document, elements, event)
        self._draw_layer_context(document, elements, groups, current, editor.has_background())
        self._draw_layer_actions(document, current, unit)

    def _cached_thumbnail(self, key: str, revision: int, rgba: Callable[[], np.ndarray]) -> int:
        texture = self._thumbnails.get(key)
        if texture is not None:
            return texture.texture_id
        return self._thumbnail(key, rgba(), revision)

    @staticmethod
    def _mask_rgba(mask: np.ndarray) -> np.ndarray:
        rgba = np.empty((*mask.shape, 4), dtype=np.uint8)
        rgba[..., :3] = mask[..., None]
        rgba[..., 3] = 255
        return rgba

    def _element_row(self, document: ImageDocument, editor: DocumentElements, info: ElementInfo,
                     depth: int) -> LayerRow:
        revision = document.revision
        identifier = info.id
        thumbnail = self._cached_thumbnail("element:" + identifier, revision,
                                           lambda: editor.native_element_rgba(identifier))
        mask = None
        if info.has_mask:
            mask = self._cached_thumbnail("mask:" + identifier, revision,
                                          lambda: self._mask_rgba(editor.element_mask(identifier)))
        selected = identifier == self._selected_id or identifier in self._multiple_ids
        return LayerRow(
            identifier, info.name, thumbnail=thumbnail, thumbnail_size=info.native_size,
            mask_thumbnail=mask, mask_enabled=info.mask_enabled, visible=info.visible, locked=info.locked, selected=selected,
            mask_target=identifier == self._selected_id and self._edit_target == "mask", depth=depth,
            draggable=not info.locked,
        )

    def _layer_rows(self, document: ImageDocument, editor: DocumentElements,
                    elements: tuple[ElementInfo, ...], groups: dict[str, ElementGroup]) -> list[LayerRow]:
        """Top-most first; a group row sits at its top-most member with every member under it."""
        rows: list[LayerRow] = []
        seen: set[str] = set()
        for info in elements:
            group_id = info.group_id if info.group_id in groups else ""
            if not group_id:
                rows.append(self._element_row(document, editor, info, 0))
                continue
            if group_id in seen:
                continue
            seen.add(group_id)
            expanded = group_id not in self._collapsed_groups
            rows.append(LayerRow(_GROUP_ROW + group_id, groups[group_id].name, visible=None,
                                 selected=self._selected_group == group_id, group=True, expanded=expanded,
                                 lockable=False, draggable=False))
            if expanded:
                rows.extend(self._element_row(document, editor, member, 1)
                            for member in elements if member.group_id == group_id)
        if editor.has_background():
            frame = document.state.frame
            background = self._cached_thumbnail("base", document.revision, editor.base_rgba)
            # Opened images start unlocked so they can be painted at once; "Layer from Background" promotes it.
            rows.append(LayerRow(_BACKGROUND_ROW, _T("Background"), thumbnail=background,
                                 thumbnail_size=(frame.width, frame.height),
                                 visible=editor.background_visible(), locked=editor.background_locked(),
                                 selected=not self._selected_id and not self._selected_group,
                                 renamable=False, draggable=False))
        return rows

    def _select_group(self, elements: tuple[ElementInfo, ...], group_id: str) -> None:
        members = [item.id for item in elements if item.group_id == group_id]
        if not members:
            return
        self.cancel_canvas_gesture()
        self._multiple_ids = set(members)
        self._selected_group = group_id
        self._selected_id = members[0]
        self._edit_target = "pixels"
        self._name_draft = None

    def _handle_layer_event(self, document: ImageDocument, elements: tuple[ElementInfo, ...],
                            event: LayerEvent) -> None:
        key, kind = event.key, event.kind
        if kind == "context":
            if key.startswith(_GROUP_ROW):
                if self._selected_group != key[len(_GROUP_ROW):]:
                    self._select_group(elements, key[len(_GROUP_ROW):])
            elif key == _BACKGROUND_ROW:
                self._multiple_ids.clear()
                self.select_pixel_element("")
            elif key != self._selected_id and key not in self._multiple_ids:
                self._multiple_ids.clear()
                self.select_pixel_element(key)
            imgui.open_popup(_LAYER_CONTEXT_POPUP)
            return
        if kind == "reorder":
            placement = self._drop_placement(elements, event)
            if placement is not None:
                self._queue_reorder(document, key, *placement)
            return
        if key == _BACKGROUND_ROW:
            if kind == "select":
                self._multiple_ids.clear()
                self.select_pixel_element("")
            elif kind == "toggle_visible":
                visible = self._bind(document).background_visible()
                self._queue_tree_action(document, "", "show_background" if not visible else "hide_background")
            elif kind == "toggle_locked":
                locked = self._bind(document).background_locked()
                self._queue_tree_action(document, "", "unlock_background" if locked else "lock_background")
            return
        if key.startswith(_GROUP_ROW):
            group_id = key[len(_GROUP_ROW):]
            if kind == "toggle_expanded":
                self._collapsed_groups.symmetric_difference_update((group_id,))
            elif kind == "select":
                self._select_group(elements, group_id)
            elif kind == "rename":
                revision, name = document.revision, event.text
                self._schedule_action("rename-layer-group", lambda: self._rename_group(
                    document, revision, group_id, name))
            return
        info = next((item for item in elements if item.id == key), None)
        if info is None:
            return
        if kind == "toggle_visible":
            self._queue_element_update(document, key, visible=not info.visible)
        elif kind == "toggle_locked":
            self._queue_element_update(document, key, locked=not info.locked)
        elif kind == "select":
            if event.shift:
                if key in self._multiple_ids:
                    self._multiple_ids.remove(key)
                else:
                    self._multiple_ids.add(key)
                if self._selected_id:
                    self._multiple_ids.add(self._selected_id)
            else:
                self._multiple_ids.clear()
            self.select_pixel_element(key)
        elif kind == "select_mask":
            self._multiple_ids.clear()
            self.select_pixel_element(key)
            self._edit_target = "mask"
        elif kind == "rename":
            self._queue_element_update(document, key, name=event.text)

    def _drop_placement(self, elements: tuple[ElementInfo, ...], event: LayerEvent) -> tuple[int, str] | None:
        """Bottom-up index (of the stack without the dragged layer) and group for a row drop."""
        rest = [item for item in reversed(elements) if item.id != event.key]
        target = event.target
        if target == _BACKGROUND_ROW:
            return 0, ""
        if target.startswith(_GROUP_ROW):
            group_id = target[len(_GROUP_ROW):]
            members = [index for index, item in enumerate(rest) if item.group_id == group_id]
            if not members:
                return None
            if not event.below:
                return members[-1] + 1, ""
            if group_id in self._collapsed_groups:
                return members[0], ""
            return members[-1] + 1, group_id
        position = next((index for index, item in enumerate(rest) if item.id == target), None)
        if position is None:
            return None
        return (position if event.below else position + 1), rest[position].group_id

    def _queue_reorder(self, document: ImageDocument, identifier: str, index: int, group_id: str) -> None:
        revision = document.revision

        def apply() -> None:
            if not self._current(document, revision) or not self._before_change():
                return
            try:
                self.cancel_canvas_gesture()
                if self._bind(document).reorder_element(identifier, index, group_id=group_id):
                    self._after_change()
            except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error:
                self._error("Unable to update element", error)

        self._schedule_action("reorder-layer", apply)

    def _draw_layer_header(self, document: ImageDocument, current: ElementInfo | None, unit: float) -> None:
        """Blend mode and opacity for the selected layer, above the list as in Photoshop."""
        height = decorated_control_metrics()[0]
        gap = imgui.get_style().item_spacing[0]
        width = max(1.0, imgui.get_content_region_avail()[0])
        drag_width = max(56.0 * unit, width * 0.28)
        blend_width = max(1.0, width - drag_width - gap)
        imgui.begin_disabled(current is None)
        try:
            mode: BlendMode = "normal" if current is None else current.blend_mode
            modes = [(item, _T(_BLEND_LABELS[item])) for item in BLEND_MODES]
            changed, blend = self._blend_dropdown.size(blend_width, height).render(
                _T(_BLEND_LABELS[mode]), modes, mode)
            if changed and current is not None and blend != current.blend_mode:
                self._queue_element_update(document, current.id, blend_mode=str(blend))
            if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
                request_item_tooltip(_T("Blend Mode"))
            imgui.same_line(0.0, gap)
            value = 100.0 if current is None else current.opacity * 100.0
            if current is not None and self._opacity_draft is not None and self._opacity_draft[0] == current.id:
                value = self._opacity_draft[1]
            changed, value = self._opacity_drag.size(drag_width, height).range(0.0, 100.0).speed(0.5).fmt(
                "%.0f%%").render(value)
            done = imgui.is_item_deactivated() or (changed and not imgui.is_item_active())
            if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
                request_item_tooltip(_T("Opacity"))
            if current is not None:
                if changed:
                    self._opacity_draft = (current.id, value)
                if done and self._opacity_draft is not None and self._opacity_draft[0] == current.id:
                    opacity = min(1.0, max(0.0, self._opacity_draft[1] / 100.0))
                    if abs(opacity - current.opacity) > 1e-6:
                        # The draft holds the value until the committed revision rebinds.
                        self._queue_element_update(document, current.id, opacity=opacity)
                    else:
                        self._opacity_draft = None
        finally:
            imgui.end_disabled()

    def _draw_layer_context(self, document: ImageDocument, elements: tuple[ElementInfo, ...],
                            groups: dict[str, ElementGroup], current: ElementInfo | None,
                            has_background: bool) -> None:
        with popup_surface():
            opened = imgui.begin_popup(_LAYER_CONTEXT_POPUP)
        if not opened:
            return
        try:
            group = groups.get(self._selected_group)
            if group is not None:
                if imgui.menu_item(_T("Rename Group"))[0]:
                    self._layer_list.begin_rename(_GROUP_ROW + group.id, group.name)
                if imgui.menu_item(_T("Ungroup"))[0]:
                    self._queue_group_action(document, "ungroup")
                return
            if current is None:
                if imgui.menu_item(_T("New Layer"))[0]:
                    self.queue_new_layer(document)
                if has_background and imgui.menu_item(_T("Layer from Background"))[0]:
                    self._queue_tree_action(document, "", "promote")
                if imgui.menu_item(_T("Merge Visible"), enabled=bool(elements))[0]:
                    self._queue_tree_action(document, "", "merge_visible")
                return
            index = next(i for i, item in enumerate(elements) if item.id == current.id)
            if imgui.menu_item(_T("Rename Layer"))[0]:
                self._layer_list.begin_rename(current.id, current.name)
            if imgui.menu_item(_T("Duplicate Layer"))[0]:
                self._queue_tree_action(document, current.id, "duplicate")
            if imgui.menu_item(_T("Delete Layer"))[0]:
                self._queue_tree_action(document, current.id, "delete")
            if ((current.text_spec or current.shape_spec)
                    and imgui.menu_item(_T("Rasterize Layer"), enabled=not current.locked)[0]):
                self._queue_tree_action(document, current.id, "rasterize")
            imgui.separator()
            if imgui.menu_item(_T("Move Up"), enabled=index > 0)[0]:
                self._queue_tree_action(document, current.id, "up")
            if imgui.menu_item(_T("Move Down"), enabled=index < len(elements) - 1)[0]:
                self._queue_tree_action(document, current.id, "down")
            imgui.separator()
            if not current.has_mask:
                if imgui.menu_item(_T("Add Layer Mask"), enabled=not current.locked)[0]:
                    self._queue_add_mask(document, current.id)
            else:
                editable = not current.locked
                editing_mask = current.id == self._selected_id and self._edit_target == "mask"
                if imgui.menu_item(_T("Edit Layer Pixels") if editing_mask else _T("Edit Layer Mask"))[0]:
                    self.select_pixel_element(current.id, activate_transform=False)
                    self._edit_target = "pixels" if editing_mask else "mask"
                if imgui.menu_item(_T("Disable Layer Mask") if current.mask_enabled else _T("Enable Layer Mask"),
                                   enabled=editable)[0]:
                    self._queue_mask_action(document, current.id, "toggle")
                if imgui.menu_item(_T("Invert Layer Mask"), enabled=editable)[0]:
                    self._queue_mask_action(document, current.id, "invert")
                if imgui.menu_item(_T("Apply Layer Mask"), enabled=editable)[0]:
                    self._queue_mask_action(document, current.id, "apply")
                if imgui.menu_item(_T("Delete Layer Mask"), enabled=editable)[0]:
                    self._queue_mask_action(document, current.id, "delete")
            if imgui.menu_item(_T("Group Selected"), enabled=len(self._multiple_ids) > 1)[0]:
                self._queue_group_action(document, "group")
            imgui.separator()
            if imgui.menu_item(_T("Merge Down"), enabled=index < len(elements) - 1 or has_background)[0]:
                self._queue_tree_action(document, current.id, "merge_down")
            if imgui.menu_item(_T("Merge Visible"))[0]:
                self._queue_tree_action(document, current.id, "merge_visible")
        finally:
            imgui.end_popup()

    def _draw_layer_actions(self, document: ImageDocument, current: ElementInfo | None, unit: float) -> None:
        action = self._layer_list.render_actions((
            LayerAction("mask", material_icon("image_edit_layer_mask"), "Add Layer Mask",
                        current is not None and not current.has_mask),
            LayerAction("group", material_icon("image_edit_layer_group"), "Group Selected",
                        len(self._multiple_ids) > 1),
            LayerAction("place", material_icon("image_edit_layer_place"), "Place Image"),
            LayerAction("new", material_icon("image_edit_layer_new"), "New Layer"),
            LayerAction("duplicate", material_icon("copy"), "Duplicate Layer", current is not None),
            LayerAction("delete", material_icon("delete"), "Delete Layer", current is not None),
        ), unit)
        if action == "new":
            self.queue_new_layer(document)
        elif action == "place":
            self._open_place_image_picker(document, document.revision)
        elif action == "group":
            self._queue_group_action(document, "group")
        elif current is not None and action == "mask":
            self._queue_add_mask(document, current.id)
        elif current is not None and action in ("duplicate", "delete"):
            self._queue_tree_action(document, current.id, action)

    def _queue_add_mask(self, document: ImageDocument, identifier: str) -> None:
        revision = document.revision

        def apply() -> None:
            if not self._current(document, revision) or not self._before_change():
                return
            try:
                editor = self._bind(document)
                height, width = editor.native_element_rgba(identifier).shape[:2]
                if not editor.update_element_mask(identifier, np.full((height, width), 255, dtype=np.uint8),
                                                  label="Add layer mask", enabled=True):
                    return
                self._after_change()
            except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error:
                self._error("Unable to update element", error)
                return
            self.select_pixel_element(identifier, activate_transform=False)
            self._edit_target = "mask"

        self._schedule_action("add-layer-mask", apply)

    def _queue_mask_action(self, document: ImageDocument, identifier: str, operation: str) -> None:
        revision = document.revision

        def apply() -> None:
            if not self._current(document, revision) or not self._before_change():
                return
            try:
                editor = self._bind(document)
                if operation == "toggle":
                    enabled = next(info.mask_enabled for info in editor.elements() if info.id == identifier)
                    changed = editor.update_element(identifier, mask_enabled=not enabled,
                                                    label="Toggle layer mask")
                elif operation == "invert":
                    changed = editor.invert_element_mask(identifier)
                elif operation == "apply":
                    changed = editor.apply_element_mask(identifier)
                elif operation == "delete":
                    changed = editor.update_element_mask(identifier, None, label="Delete layer mask")
                else:
                    raise ValueError("Unknown layer-mask operation")
                if not changed:
                    return
                self._after_change()
            except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error:
                self._error("Unable to update element", error)
                return
            if operation in ("apply", "delete") and identifier == self._selected_id:
                self._edit_target = "pixels"

        self._schedule_action(f"layer-mask-{operation}", apply)

    def _queue_group_action(self, document: ImageDocument, operation: str) -> None:
        revision = document.revision
        selected = tuple(self._multiple_ids)
        group_id = self._selected_group

        def apply() -> None:
            if not self._current(document, revision) or not self._before_change():
                return
            try:
                editor = self._bind(document)
                if operation == "group":
                    self._selected_group = editor.group_elements(selected, name=_T("Group"))
                elif operation == "ungroup":
                    editor.ungroup(group_id)
                    self._selected_group = ""
                self._after_change()
            except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error:
                self._error("Unable to update element", error)

        self._schedule_action("group-image-layers", apply)

    def draw_properties(self, session: EditSession, unit: float) -> None:
        """Draw the selected layer's properties."""
        document = self._current_document()
        if document is None:
            return
        editor = self._bind(document)
        try:
            if self._canvas_tool == "slices":
                self._draw_slices(document, editor, unit)
                return
            current = next((info for info in editor.elements() if info.id == self._selected_id), None)
            if self._selected_group:
                group = next((item for item in editor.groups() if item.id == self._selected_group), None)
                if group is not None:
                    if self._group_name_draft is None or self._group_name_draft[0] != group.id:
                        self._group_name_draft = (group.id, group.name)
                    name = self._text_input("Group Name", "##WorkspaceGroupName", self._group_name_draft[1])
                    self._group_name_draft = (group.id, name)
                    if name != group.name and self._button("Rename Group", "##RenameLayerGroup", unit):
                        revision = document.revision
                        identifier = group.id
                        self._schedule_action("rename-layer-group", lambda: self._rename_group(
                            document, revision, identifier, name))
            if current is not None:
                self._draw_element_detail(document, current, unit)
            elif self._canvas_tool == "transform":
                imgui.text(_T("Document"))
                imgui.text(f"{document.state.frame.width} × {document.state.frame.height} px")
                imgui.text_wrapped(_T("Select a pixel layer on the canvas or in the layer list."))
        except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error:
            message = str(error)
            if message != self._last_read_error:
                self._last_read_error = message
                self._error("Unable to read image elements", error)

    def _rename_group(self, document: ImageDocument, revision: int, identifier: str, name: str) -> None:
        if not self._current(document, revision) or not self._before_change():
            return
        try:
            if self._bind(document).rename_group(identifier, name):
                self._after_change()
        except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error:
            self._error("Unable to update element", error)

    def draw_export_menu(self, session: EditSession, unit: float) -> None:
        """Render inside the host's single top-level export popup."""
        document = self._current_document()
        if document is None:
            return
        editor = self._bind(document)
        current = next((info for info in editor.elements() if info.id == self._selected_id), None)
        imgui.begin_disabled(current is None)
        try:
            if self._button("Export Element PNG", "##ExportImageElement", unit) and current is not None:
                revision, identifier = document.revision, current.id
                self._schedule_action("export-image-element", lambda: self._open_element_picker(
                    document, revision, identifier))
            if self._button("Layer Mask PNG (Native Size)", "##ExportPixelLayerMask", unit) and current is not None:
                self._schedule_mask_export(document, document.revision, editor.element_mask(current.id),
                                           f"layer-mask-{current.id[:8]}")
            if current is not None:
                imgui.text_disabled(f"{current.native_size[0]} × {current.native_size[1]} px")
        finally:
            imgui.end_disabled()
        layer = session.active_layer
        imgui.begin_disabled(layer is None)
        try:
            if self._button("Region Mask PNG (Image Size)", "##ExportRegionMask", unit) and layer is not None:
                frame = document.state.frame
                self._schedule_mask_export(document, document.revision, layer.mask(frame.width, frame.height),
                                           f"region-mask-{layer.id[:8]}")
            if layer is not None:
                imgui.text_disabled(f"{document.state.frame.width} × {document.state.frame.height} px")
        finally:
            imgui.end_disabled()
        imgui.text_wrapped(_T("Layer masks use native layer coordinates; region masks use image coordinates."))
        imgui.text_wrapped(_T("White reveals layer pixels or marks the region to edit; black excludes them."))
        preview = self._valid_slice_preview(document)
        enabled = bool(preview is not None and preview.count > len(self._excluded_slices)
                       and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", self._prefix) is not None)
        imgui.begin_disabled(not enabled)
        try:
            if self._button("Export Slices", "##ImageSliceExport", unit) and preview is not None:
                revision, spec, prefix = document.revision, preview.spec, self._prefix
                excluded = tuple(sorted(self._excluded_slices))
                self._schedule_action("export-image-slices", lambda: self._open_slices_picker(
                    document, revision, spec, prefix, excluded_indices=excluded))
        finally:
            imgui.end_disabled()

    def _queue_element_update(self, document: ImageDocument, identifier: str, *, keep_preview: bool = False,
                               **changes: str | float | bool) -> None:
        revision = document.revision

        def apply() -> None:
            applied = False
            try:
                if not self._current(document, revision) or not self._before_change():
                    return
                applied = self._bind(document).update_element(identifier, **changes)
                if applied:
                    self._after_change()
            except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error:
                self._error("Unable to update element", error)
            finally:
                # A committed revision clears the held preview when it rebinds;
                # anything else must not leave the released placement on screen.
                if keep_preview and not applied:
                    self.cancel_canvas_gesture()

        if self._schedule_action("update-image-layer", apply) is False and keep_preview:
            self.cancel_canvas_gesture()  # another action is queued: this one never runs

    def _bar_drag(self, row: OptionsRow, field: str, label: str, value: float, low: float, high: float,
                  fmt: str, speed: float, width: float) -> tuple[bool, float, bool]:
        changed, value = row.drag(self._bar_drags[field], value, low, high, fmt=fmt, label=_T(label),
                                  speed=speed, width=width, key="transform:" + field)
        done = imgui.is_item_deactivated() or (changed and not imgui.is_item_active())
        return changed, value, done

    def _bar_scaled(self, transform: ElementTransform, scale_x: float, scale_y: float, *,
                    horizontal: bool) -> ElementTransform:
        """Apply a typed axis scale; while linked the other axis keeps the ratio within range."""
        if self._bar_link_scale:
            ratio = transform.vertical_scale / transform.scale
            if horizontal:
                scale_y = scale_x * ratio
            else:
                scale_x = scale_y / ratio
            # Both axes share one factor, so clamp it by whichever leaves the range first.
            factor = min(1.0, 64.0 / max(scale_x, scale_y)) * max(1.0, 0.01 / min(scale_x, scale_y))
            scale_x, scale_y = scale_x * factor, scale_y * factor
        return replace(transform, scale=scale_x, scale_y=scale_y)

    def draw_transform_options(self, document: ImageDocument, row: OptionsRow) -> None:
        """Numeric placement of the selected layer for the tool-options bar; commits on release."""
        editor = self._bind(document) if self._document is document else None
        info = None if editor is None else next(
            (item for item in editor.elements() if item.id == self._selected_id), None)
        if editor is None or info is None:
            self._bar_transform = None
            row.group()
            row.disabled_label(_T("Select a layer to transform"))
            return
        committed = self._transform(info)
        if self._bar_transform is not None and self._bar_transform[0] != info.id:
            self._bar_transform = None
        pending = self._bar_transform
        # A canvas drag, or a released placement still saving, owns the values.
        busy = self._element_gesture is not None or self._transform_commit is not None
        if busy and self._transform_preview is not None:
            current = self._transform_preview
        elif pending is not None:
            current = pending[1]
        else:
            current = committed
        frame = document.state.frame
        width = row.fit_width(5, low=64.0, high=96.0)
        edited = current
        done = False
        imgui.begin_disabled(info.locked or busy)
        try:
            row.group()
            changed, value, finished = self._bar_drag(row, "x", "X", current.x, -4.0 * frame.width,
                                                      4.0 * frame.width, "%.0f", 1.0, width)
            if changed:
                edited = replace(edited, x=value)
            done |= finished
            changed, value, finished = self._bar_drag(row, "y", "Y", current.y, -4.0 * frame.height,
                                                      4.0 * frame.height, "%.0f", 1.0, width)
            if changed:
                edited = replace(edited, y=value)
            done |= finished
            changed, value, finished = self._bar_drag(row, "scale_x", "Width", current.scale * 100.0,
                                                      1.0, 6400.0, "%.0f%%", 1.0, width)
            if changed:
                edited = self._bar_scaled(edited, value / 100.0, edited.vertical_scale, horizontal=True)
            done |= finished
            changed, value, finished = self._bar_drag(row, "scale_y", "Height", current.vertical_scale * 100.0,
                                                      1.0, 6400.0, "%.0f%%", 1.0, width)
            if changed:
                edited = self._bar_scaled(edited, edited.scale, value / 100.0, horizontal=False)
            done |= finished
            if row.button("##TransformBarLinkScale", _T("Aspect Ratio"), selected=self._bar_link_scale,
                          key="transform:link_scale"):
                self._bar_link_scale = not self._bar_link_scale
            changed, value, finished = self._bar_drag(row, "rotation", "Rotation", current.rotation_degrees,
                                                      -360.0, 360.0, "%.1f°", 0.5, width)
            if changed:
                edited = replace(edited, rotation_degrees=value)
            done |= finished
            row.group()
            if row.button("##TransformBarFlipX", _T("Flip Horizontal"), selected=info.flip_x,
                          key="transform:flip_x"):
                self._queue_element_update(document, info.id, flip_x=not info.flip_x)
            if row.button("##TransformBarFlipY", _T("Flip Vertical"), selected=info.flip_y,
                          key="transform:flip_y"):
                self._queue_element_update(document, info.id, flip_y=not info.flip_y)
        finally:
            imgui.end_disabled()
        if edited != current:
            self._bar_transform = (info.id, edited)
            self._show_transform_preview(editor, info.id, edited)
        if not done or self._bar_transform is None:
            return
        final = self._bar_transform[1]
        if final == committed:
            self.cancel_canvas_gesture()
            return
        self._commit_transform(document, editor, info.id, final)

    def _draw_element_detail(self, document: ImageDocument, info: ElementInfo, unit: float) -> None:
        if self._name_draft is None or self._name_draft[0] != info.id:
            self._name_draft = (info.id, info.name)
        name = self._text_input("Name", "##ImageElementName", self._name_draft[1])
        self._name_draft = (info.id, name)
        imgui.text_wrapped(_T("Drag the layer to move, use handles to scale or rotate. Arrow keys nudge; Shift moves 10 pixels."))
        if name != info.name and self._button("Rename Layer", "##RenameImageElement", unit):
            revision = document.revision
            submitted = name
            self._schedule_action("rename-image-element", lambda: self._rename_element(
                document, revision, info.id, submitted))
        if info.locked:
            imgui.text_disabled(_T("Layer is locked"))

    def _queue_tree_action(self, document: ImageDocument, identifier: str, operation: str) -> None:
        revision = document.revision

        def apply() -> None:
            if not self._current(document, revision) or not self._before_change():
                return
            try:
                self.cancel_canvas_gesture()
                editor = self._bind(document)
                if operation == "duplicate":
                    self._selected_id = editor.duplicate_element(identifier)
                elif operation == "delete":
                    editor.remove_element(identifier)
                    self._selected_id = ""
                elif operation in {"up", "down"}:
                    editor.move_element(identifier, 1 if operation == "up" else -1)
                elif operation == "merge_down":
                    self._selected_id = editor.merge_down(identifier)
                elif operation == "merge_visible":
                    if editor.merge_visible():
                        self._selected_id = ""
                elif operation == "promote":
                    self._selected_id = editor.promote_background(name=_T("Layer 0"))
                    self._multiple_ids.clear()
                elif operation in {"hide_background", "show_background"}:
                    editor.set_background_visible(operation == "show_background")
                elif operation in {"lock_background", "unlock_background"}:
                    editor.set_background_locked(operation == "lock_background")
                elif operation == "rasterize":
                    editor.rasterize_element(identifier)
                self._after_change()
            except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error:
                self._error("Unable to update element", error)

        self._schedule_action("edit-layer-tree", apply)

    def _next_layer_name(self, editor: DocumentElements) -> str:
        return f"{_T('Layer')} {len(editor.elements()) + 1}"

    def queue_new_layer(self, document: ImageDocument) -> None:
        revision = document.revision

        def apply() -> None:
            if not self._current(document, revision) or not self._before_change():
                return
            try:
                self.cancel_canvas_gesture()
                editor = self._bind(document)
                frame = document.state.frame
                blank = np.zeros((frame.height, frame.width, 4), dtype=np.uint8)
                identifier = editor.add_element(blank, 0.0, 0.0, name=self._next_layer_name(editor),
                                                above=self._selected_id, label="New layer")
                self._after_change()
            except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error:
                self._error("Unable to add layer", error)
                return
            self.select_pixel_element(identifier, activate_transform=False)
            if self._on_layer_added is not None:
                self._on_layer_added(identifier, True)

        self._schedule_action("new-pixel-layer", apply)

    def queue_raster_layer(self, document: ImageDocument, rgba: np.ndarray, *, name: str, label: str) -> None:
        """Add a frame-sized straight-RGBA layer above the selected one, keeping the current tool."""
        revision = document.revision

        def apply() -> None:
            if not self._current(document, revision) or not self._before_change():
                return
            try:
                self.cancel_canvas_gesture()
                editor = self._bind(document)
                identifier = editor.add_element(rgba, 0.0, 0.0, name=name or self._next_layer_name(editor),
                                                above=self._selected_id, label=label)
                self._after_change()
            except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error:
                self._error("Unable to add layer", error)
                return
            self.select_pixel_element(identifier, activate_transform=False)

        self._schedule_action("add-raster-layer", apply)

    def _place_image(self, document: ImageDocument, revision: int, path: Path) -> None:
        if not self._current(document, revision) or not self._before_change():
            return
        try:
            self.cancel_canvas_gesture()
            rgba = ImageProcessor._load_straight_rgba_array(str(path))
            if rgba is None:
                raise ValueError("Unable to decode the image")
            editor = self._bind(document)
            frame = document.state.frame
            height, width = rgba.shape[:2]
            # Photoshop's Place fits oversized images inside the canvas without resampling pixels.
            scale = min(1.0, frame.width / width, frame.height / height)
            x = (frame.width - width * scale) / 2
            y = (frame.height - height * scale) / 2
            identifier = editor.add_element(rgba, x, y, name=path.stem or self._next_layer_name(editor),
                                            scale=scale, above=self._selected_id, label="Place image")
            self._after_change()
        except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error:
            self._error("Unable to place image", error)
            return
        self.select_pixel_element(identifier)
        if self._on_layer_added is not None:
            self._on_layer_added(identifier, False)

    def _selection_source(self, editor: DocumentElements, mask: np.ndarray | None, *, merged: bool) -> ClipboardImage:
        if merged:
            rgba = editor.preview_rgba()
        elif self._selected_id:
            if not next(item for item in editor.elements() if item.id == self._selected_id).visible:
                raise ValueError("Selected layer is hidden")
            rgba = editor.element_rgba(self._selected_id)
        else:
            rgba = editor.base_rgba()
        image = selection_pixels(rgba, mask)
        if image is None:
            raise ValueError("Selected area is empty")
        return image

    def _clear_pixels(self, editor: DocumentElements, mask: np.ndarray | None) -> PixelToolTransaction:
        """A transaction erasing the selected pixels; raises before any change for locked layers."""
        transaction = PixelToolTransaction(editor, self._selected_id, mode="adjust", selection=mask)
        cleared = transaction.source.copy()
        cleared[..., 3] = 0
        transaction.adopt_result(cleared)
        return transaction

    def queue_copy(self, document: ImageDocument, clipboard: LayerClipboard, mask: np.ndarray | None,
                   *, merged: bool = False, cut: bool = False) -> None:
        """Ctrl+C / Ctrl+Shift+C copy, Ctrl+X cut the selection (or the whole layer)."""
        revision = document.revision

        def apply() -> None:
            if not self._current(document, revision) or (cut and not self._before_change()):
                return
            label = "Cut" if cut else "Copy"
            try:
                self.cancel_canvas_gesture()
                editor = self._bind(document)
                image = self._selection_source(editor, mask, merged=merged)
                transaction = self._clear_pixels(editor, mask) if cut else None
                error = clipboard.copy(image)
                if transaction is not None:
                    transaction.commit(label="Cut")
                    self._after_change()
            except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error_value:
                self._error(f"Unable to {label.lower()}", error_value)
                return
            if error:
                self.app.push_error_message(_T("Copied inside the editor only: {error}").format(error=error))

        self._schedule_action("cut-pixels" if cut else "copy-pixels", apply)

    def queue_paste(self, document: ImageDocument, clipboard: LayerClipboard) -> None:
        """Ctrl+V: the clipboard image becomes a new layer above the active one."""
        revision = document.revision

        def apply() -> None:
            if not self._current(document, revision) or not self._before_change():
                return
            try:
                self.cancel_canvas_gesture()
                frame = document.state.frame
                image = clipboard.take((frame.width, frame.height))
                if image is None:
                    self.app.push_error_message(_T("The clipboard has no image"))
                    return
                editor = self._bind(document)
                identifier = editor.add_element(image.rgba, image.x, image.y, name=self._next_layer_name(editor),
                                                above=self._selected_id, label="Paste")
                self._after_change()
            except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error:
                self._error("Unable to paste", error)
                return
            self.select_pixel_element(identifier)
            if self._on_layer_added is not None:
                self._on_layer_added(identifier, False)

        self._schedule_action("paste-pixels", apply)

    def queue_clear_selection(self, document: ImageDocument, mask: np.ndarray) -> None:
        """Delete: erase the selected pixels of the active layer."""
        revision = document.revision

        def apply() -> None:
            if not self._current(document, revision) or not self._before_change():
                return
            try:
                self.cancel_canvas_gesture()
                self._clear_pixels(self._bind(document), mask).commit(label="Clear")
                self._after_change()
            except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error:
                self._error("Unable to clear pixels", error)

        self._schedule_action("clear-pixels", apply)

    def queue_layer_via_selection(self, document: ImageDocument, mask: np.ndarray, *, cut: bool) -> None:
        """Ctrl+J / Ctrl+Shift+J with a selection: layer via copy or cut."""
        revision = document.revision

        def apply() -> None:
            if not self._current(document, revision) or not self._before_change():
                return
            try:
                self.cancel_canvas_gesture()
                editor = self._bind(document)
                identifier = editor.extract_mask(
                    mask, name=self._next_layer_name(editor),
                    label="Layer via cut" if cut else "Layer via copy",
                    source="current_layer" if self._selected_id else "background",
                    element_id=self._selected_id, mode="cut" if cut else "copy")
                self._after_change()
            except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error:
                self._error("Unable to create layer from selection", error)
                return
            self.select_pixel_element(identifier, activate_transform=False)

        self._schedule_action("layer-via-selection", apply)

    def _open_place_image_picker(self, document: ImageDocument, revision: int) -> None:
        def receive(paths: list[str]) -> None:
            if not paths:
                return
            if len(paths) != 1:
                self.app.push_error_message(_T("Choose one image to place"))
                return
            path = Path(paths[0])
            self._schedule_action("place-image-layer", lambda: self._place_image(document, revision, path))

        callback_id = FileCallbackRegistry.register_callback(receive)
        if not callback_id:
            self.app.push_error_message(_T("The file picker is busy. Close it and try again."))
            return
        try:
            bpy.ops.bas.file_importer(
                "INVOKE_DEFAULT", callback_id=callback_id,
                filter_glob="*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.tga",
            )
        except (RuntimeError, TypeError, ValueError) as error:
            FileCallbackRegistry.unregister_callback(callback_id)
            self._error("Unable to open image picker", error)

    def _extract(self, document: ImageDocument, revision: int, session: EditSession,
                 layer: MaskLayer, *, path_only: bool,
                 frozen_source: tuple[str, str, str] | None = None) -> None:
        if not self._current(document, revision) or session.active_layer is not layer:
            return
        if frozen_source is not None and frozen_source != (self._source_scope, self._selected_id, self._extract_mode):
            self.app.push_error_message(_T("Sampling source changed before extraction. Try again."))
            return
        if not self._before_change():
            return
        try:
            editor = self._bind(document)
            if path_only:
                identifier = editor.extract_path(
                    layer.vector_path, feather_pixels=layer.path_feather_pixels,
                    name=f"{_T('Path')} {len(editor.elements()) + 1}",
                    source=self._source_scope, element_id=self._selected_id, mode=self._extract_mode,
                    source_layer_id=layer.id,
                )
            else:
                identifier = editor.extract_layer(layer, name=f"{_T('Element')} {len(editor.elements()) + 1}",
                    source=self._source_scope, element_id=self._selected_id, mode=self._extract_mode)
            self._after_change()
            self.select_pixel_element(identifier)
            self.app.push_success_message(_T("Element extracted"))
        except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error:
            self._error("Unable to extract element", error)

    def _rename_element(self, document: ImageDocument, revision: int, identifier: str, name: str) -> None:
        if not self._current(document, revision) or not self._before_change():
            return
        try:
            if self._bind(document).update_element(identifier, name=name, label="Rename layer"):
                self._after_change()
        except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error:
            self._error("Unable to update element", error)

    def _open_element_picker(self, document: ImageDocument, revision: int, identifier: str) -> None:
        if not self._current(document, revision):
            return

        def receive(path: str) -> None:
            if not self._current(document, revision):
                return
            try:
                output = Path(path)
                if output.suffix.lower() != ".png":
                    output = output.with_suffix(".png")
                output = self._bind(document).export_element(identifier, output)
                if self._on_export is not None:
                    self._on_export(output)
                self.app.push_success_message(_T("Element PNG exported"))
            except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error:
                self._error("Unable to export element", error)

        callback_id = FileCallbackRegistry.register_callback(receive)
        if not callback_id:
            self.app.push_error_message(_T("The file picker is busy. Close it and try again."))
            return
        try:
            source = Path(document.source_path)
            bpy.ops.bas.file_exporter(
                "INVOKE_DEFAULT", callback_id=callback_id,
                filename_ext=".png", filter_glob="*.png",
                filepath=str(source.with_name(f"{source.stem}-element-{identifier[:8]}.png")),
            )
        except (RuntimeError, TypeError, ValueError) as error:
            FileCallbackRegistry.unregister_callback(callback_id)
            self._error("Unable to open element export", error)

    def _schedule_mask_export(self, document: ImageDocument, revision: int,
                              mask: np.ndarray, suffix: str) -> None:
        # Freeze before leaving the popup: a region may have uncheckpointed edits.
        frozen = mask.copy()
        self._schedule_action("export-image-mask", lambda: self._open_mask_picker(
            document, revision, frozen, suffix))

    def _open_mask_picker(self, document: ImageDocument, revision: int,
                          mask: np.ndarray, suffix: str) -> None:
        if not self._current(document, revision):
            return
        frozen = mask.copy()

        def receive(path: str) -> None:
            if not self._current(document, revision):
                return
            try:
                output = Path(path)
                if output.suffix.lower() != ".png":
                    output = output.with_suffix(".png")
                output = self._bind(document).export_mask_png(frozen, output)
                if self._on_export is not None:
                    self._on_export(output)
                self.app.push_success_message(_T("Mask PNG exported"))
            except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error:
                self._error("Unable to export mask", error)

        callback_id = FileCallbackRegistry.register_callback(receive)
        if not callback_id:
            self.app.push_error_message(_T("The file picker is busy. Close it and try again."))
            return
        try:
            source = Path(document.source_path)
            bpy.ops.bas.file_exporter(
                "INVOKE_DEFAULT", callback_id=callback_id,
                filename_ext=".png", filter_glob="*.png",
                filepath=str(source.with_name(f"{source.stem}-{suffix}.png")),
            )
        except (RuntimeError, TypeError, ValueError) as error:
            FileCallbackRegistry.unregister_callback(callback_id)
            self._error("Unable to open mask export", error)

    def _slice_spec(self) -> SliceSpec:
        if self._slice_mode == "grid":
            if not 1 <= self._rows <= SLICE_MAX_ROWS:
                raise ValueError("Rows must be between 1 and 64")
            if not 1 <= self._columns <= SLICE_MAX_COLUMNS:
                raise ValueError("Columns must be between 1 and 64")
        elif self._slice_mode == "cells":
            if self._cell_width < SLICE_MIN_CELL_SIZE or self._cell_height < SLICE_MIN_CELL_SIZE:
                raise ValueError("Cell size must be at least 8 pixels")
            document = self._current_document()
            if document is not None:
                frame = document.state.frame
                try:
                    cell_bounds(frame.width, frame.height, cell_width=self._cell_width,
                        cell_height=self._cell_height, include_partial=self._include_partial,
                        region=self._slice_region, offset_x=self._slice_grid.offset_x,
                        offset_y=self._slice_grid.offset_y, gap_x=self._slice_grid.gap_x,
                        gap_y=self._slice_grid.gap_y)
                except ValueError as error:
                    if str(error) == "Too many atlas slices":
                        raise ValueError("Cell size produces too many slices (max 4096)") from error
                    raise
        return SliceSpec(
            self._slice_mode,
            rows=self._rows, columns=self._columns,
            cell_width=self._cell_width, cell_height=self._cell_height,
            include_partial=self._include_partial,
            vertical=parse_guides(self._vertical_guides) if self._slice_mode == "guides" else (),
            horizontal=parse_guides(self._horizontal_guides) if self._slice_mode == "guides" else (),
            alpha_threshold=self._alpha_threshold, min_area=self._min_area,
            connectivity=self._connectivity,
            region=self._slice_region,
            offset_x=self._slice_grid.offset_x, offset_y=self._slice_grid.offset_y,
            gap_x=self._slice_grid.gap_x, gap_y=self._slice_grid.gap_y,
            rectangles=tuple(self._slice_rectangles) if self._slice_mode == "manual" else (),
        )

    def _draw_slices(self, document: ImageDocument, editor: DocumentElements, unit: float) -> None:
        labels = [(mode, _T(label)) for mode, label in _SLICE_MODES]
        label = next(text for mode, text in labels if mode == self._slice_mode)
        imgui.text(_T("Slice Mode"))
        changed, selected = Dropdown(dropdown_style(), "##ImageSliceMode").size(
            -1.0, max(32.0 * unit, decorated_control_metrics()[0])).render(
                label, labels, self._slice_mode)
        if changed:
            self.cancel_canvas_gesture()
            self._slice_mode = cast(SliceMode, str(selected))
            self._slice_action = "draw" if selected == "manual" else "pick"
        frame = document.state.frame
        if self._slice_mode in {"grid", "cells"}:
            if self._slice_mode == "grid":
                presets = [("custom", _T("Custom Grid")), ("1x3", _T("Three Columns")),
                           ("3x1", _T("Three Rows")), ("3x3", "3 × 3"), ("5x5", "5 × 5")]
                current = f"{self._rows}x{self._columns}"
                label = next((text for key, text in presets if key == current), _T("Custom Grid"))
                changed, preset = Dropdown(dropdown_style(), "##ImageSlicePreset").size(-1.0,
                    max(32.0 * unit, decorated_control_metrics()[0])).render(label, presets, current)
                if changed and preset != "custom":
                    self.cancel_canvas_gesture()
                    self._rows, self._columns = (int(value) for value in str(preset).split("x"))
            self._slice_grid = self._slice_grid_controls.render(
                replace(self._slice_grid, rows=self._rows, columns=self._columns),
                (frame.width, frame.height), unit, counts=self._slice_mode == "grid")
            self._rows, self._columns = self._slice_grid.rows, self._slice_grid.columns
            imgui.text_wrapped(_T("Offsets and gaps use image pixels."))
            self._draw_slice_range(document, unit)
        if self._slice_mode == "cells":
            self._cell_width = max(SLICE_MIN_CELL_SIZE, min(8192, self._cell_width))
            self._cell_height = max(SLICE_MIN_CELL_SIZE, min(8192, self._cell_height))
            self._cell_width = int(self._number("Cell Width", "##ImageSliceCellWidth",
                                                self._cell_width, SLICE_MIN_CELL_SIZE, 8192, 1, "%d", unit))
            self._cell_height = int(self._number("Cell Height", "##ImageSliceCellHeight",
                                                 self._cell_height, SLICE_MIN_CELL_SIZE, 8192, 1, "%d", unit))
            scope = push_checkbox(self._include_partial)
            try:
                changed, value = imgui.checkbox(
                    _T("Include Partial Cells") + "##ImageSlicePartial", self._include_partial)
            finally:
                scope.pop()
            if changed:
                self._include_partial = bool(value)
        elif self._slice_mode == "guides":
            vertical, horizontal = self._paired(("Add Vertical Guide", "##AddSliceVertical"),
                                                ("Add Horizontal Guide", "##AddSliceHorizontal"), unit)
            if vertical or horizontal:
                self._add_guide = "x" if vertical else "y"
            imgui.text_wrapped(_T("Click to add a guide, drag to move it; Delete removes the selected guide."))
            if self._selected_guide is not None and self._button("Delete Guide", "##DeleteSliceGuide", unit):
                self._handle_slices(document, (0, 0), hovered=False, pressed=False,
                                    down=False, radius=0, delete=True)
            if imgui.collapsing_header(_T("Precise Guides") + "##PreciseSliceGuides")[0]:
                self._vertical_guides = self._text_input("Vertical Guides (X pixels)",
                                                         "##ImageSliceVertical", self._vertical_guides)
                self._horizontal_guides = self._text_input("Horizontal Guides (Y pixels)",
                                                           "##ImageSliceHorizontal", self._horizontal_guides)
        elif self._slice_mode == "alpha":
            self._alpha_threshold = int(self._number("Alpha Threshold", "##ImageSliceAlpha",
                                                     self._alpha_threshold, 1, 255, 1, "%d", unit))
            max_area = min(frame.width * frame.height, 1_000_000)
            self._min_area = max(1, min(max_area, self._min_area))
            self._min_area = int(self._number("Minimum Area", "##ImageSliceArea",
                                              self._min_area, 1, max_area, 1, "%d", unit))
            connectivity = str(self._connectivity)
            imgui.text(_T("Connectivity"))
            changed, selected = Dropdown(dropdown_style(), "##ImageSliceConnectivity").size(
                -1.0, max(32.0 * unit, decorated_control_metrics()[0])).render(
                    connectivity, [("4", "4"), ("8", "8")], connectivity)
            if changed:
                self._connectivity = int(selected)
        self._draw_slice_selection(document, unit)
        self._prefix = self._text_input("File Prefix", "##ImageSlicePrefix", self._prefix)
        if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", self._prefix) is None:
            imgui.text_wrapped(_T("Use 1-64 letters, digits, underscores or hyphens for the prefix."))
        if self._slice_mode != "alpha":
            self._make_preview(document, document.revision)
        elif self._button("Preview Slices", "##ImageSlicePreview", unit):
            revision = document.revision
            self._schedule_action("preview-image-slices", lambda: self._make_preview(document, revision))
        preview = self._valid_slice_preview(document)
        if self._slice_error:
            imgui.text_wrapped(_T(self._slice_error))
        if self._slice_notice:
            imgui.text_wrapped(_T(self._slice_notice))
        if preview is not None:
            imgui.text(_T("Selected slices: {selected} / {total}").format(
                selected=preview.count - len(self._excluded_slices), total=preview.count))
            for index, width, height in preview.examples:
                if index not in self._excluded_slices:
                    imgui.text_wrapped(f"{self._prefix}_{index:04d}.png  {width} × {height} px")
            imgui.text_wrapped(_T("Use Export in the top toolbar to save the selected slices."))
            enabled = (preview.count > len(self._excluded_slices)
                       and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", self._prefix) is not None)
            imgui.begin_disabled(not enabled)
            if self._button("Export Slices", "##SliceQuickExport", unit):
                revision, spec, prefix = document.revision, preview.spec, self._prefix
                excluded = tuple(sorted(self._excluded_slices))
                self._schedule_action("export-image-slices", lambda: self._open_slices_picker(
                    document, revision, spec, prefix, excluded_indices=excluded))
            if self._publish_slices is not None and self._slice_targets is not None:
                targets = self._slice_targets()
                if self._slice_destination not in {key for key, _label in targets}:
                    self._slice_destination = "library"
                label = next(text for key, text in targets if key == self._slice_destination)
                changed, destination = Dropdown(dropdown_style(), "##SliceOutputTarget").size(-1.0,
                    max(32.0 * unit, decorated_control_metrics()[0])).render(label, targets, self._slice_destination)
                if changed:
                    self._slice_destination = str(destination)
                if self._button("Use Selected Slices", "##SlicePublish", unit):
                    self._publish_slices(document, document.revision, preview.spec,
                                         tuple(sorted(self._excluded_slices)), self._slice_destination, self._prefix)
            imgui.end_disabled()
        else:
            imgui.text_disabled(_T("Preview required"))

    def _draw_slice_range(self, document: ImageDocument, unit: float) -> None:
        draw, reset = self._paired(("Set Slice Range", "##SliceRangeDraw"),
                                   ("Whole Image", "##SliceRangeReset"), unit)
        if draw:
            self.cancel_canvas_gesture()
            self._slice_action = "range"
        if reset:
            self.cancel_canvas_gesture()
            self._slice_region = None
            self._slice_action = "pick"
        if self._slice_region is not None:
            x0, y0, x1, y1 = self._slice_region
            imgui.text_wrapped(_T("Slice range: {x}, {y} · {width} × {height} px").format(
                x=x0, y=y0, width=x1-x0, height=y1-y0))
        if self._slice_action == "range":
            imgui.text_wrapped(_T("Draw, move or resize the slice range on the canvas. Escape cancels the drag."))

    def _draw_slice_selection(self, document: ImageDocument, unit: float) -> None:
        if self._slice_mode != "alpha":
            self._make_preview(document, document.revision)
        preview = self._valid_slice_preview(document)
        actions = [("pick", _T("Pick Slices")), ("box", _T("Box Select Slices"))]
        if self._slice_mode == "manual":
            actions.extend((("draw", _T("Draw Rectangles")), ("edit", _T("Edit Rectangles"))))
        if self._slice_mode in {"grid", "cells"}:
            actions.append(("range", _T("Set Slice Range")))
        label = next((text for key, text in actions if key == self._slice_action), actions[0][1])
        changed, action = Dropdown(dropdown_style(), "##SliceCanvasAction").size(-1.0,
            max(32.0 * unit, decorated_control_metrics()[0])).render(label, actions, self._slice_action)
        if changed:
            self.cancel_canvas_gesture()
            self._slice_action = str(action)
        all_selected, none_selected = self._paired(("Select All Slices", "##SlicesAll"),
                                                   ("Clear Slice Selection", "##SlicesNone"), unit)
        if all_selected:
            self._excluded_slices.clear()
            self._slice_notice = ""
        if none_selected:
            self._excluded_slices = {index for index, _bounds in preview.bounds} if preview else set()
            self._slice_notice = ""
        if self._button("Invert Slice Selection", "##SlicesInvert", unit):
            indices = {index for index, _bounds in preview.bounds} if preview else set()
            self._excluded_slices = indices - self._excluded_slices
            self._slice_notice = ""
        if self._slice_mode == "manual":
            imgui.begin_disabled(self._slice_selected_rect is None)
            if self._button("Delete Rectangle", "##DeleteSliceRectangle", unit):
                self._handle_slices(document, (0, 0), hovered=False, pressed=False,
                                    down=False, radius=0, delete=True)
            imgui.end_disabled()
            imgui.text_wrapped(_T("Draw rectangles or select one to move and resize it. Delete removes the selected rectangle."))
        else:
            imgui.begin_disabled(preview is None or preview.count == 0)
            if self._button("Convert to Editable Rectangles", "##SlicesToRectangles", unit):
                self._convert_slices_to_rectangles(document)
            imgui.end_disabled()
        imgui.text_wrapped(_T("Click toggles a slice. Box selection includes slices; Shift + box excludes them."))

    def _make_preview(self, document: ImageDocument, revision: int) -> None:
        if not self._current(document, revision):
            return
        try:
            spec = self._slice_spec()
            key = (document, revision, spec)
            if key == self._slice_preview_key and self._preview is not None:
                return
            editor = self._bind(document)
            bounds = (tuple(tile.bounds for tile in editor.slice_preview(spec)) if spec.mode == "alpha"
                      else editor.slice_bounds(spec))
            topology = (spec.mode, spec.rows, spec.columns) if spec.mode == "grid" else (
                spec.mode, len({rect[0] for rect in bounds}), len({rect[1] for rect in bounds}))
            if spec.mode == "manual":
                topology = ("manual", 0, 0)
            if self._slice_topology is not None and topology != self._slice_topology:
                self._excluded_slices.clear()
                self._slice_notice = "Grid layout changed; all slices selected."
            self._slice_topology = topology
            self._excluded_slices.intersection_update(range(1, len(bounds) + 1))
            self._preview = SlicePreview(document, revision, spec, len(bounds),
                tuple((index, rect[2]-rect[0], rect[3]-rect[1]) for index, rect in enumerate(bounds[:5], 1)),
                tuple(enumerate(bounds, 1)))
            self._slice_preview_key = key
            self._slice_error = ""
        except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error:
            self._preview = None
            self._slice_error = str(error)

    def _open_slices_picker(self, document: ImageDocument, revision: int,
                            spec: SliceSpec, prefix: str, *,
                            excluded_indices: tuple[int, ...] | None = None) -> None:
        if not self._current(document, revision):
            return
        excluded = tuple(sorted(self._excluded_slices)) if excluded_indices is None else excluded_indices

        def receive(path: str) -> None:
            if not self._current(document, revision):
                return
            try:
                parent = Path(path)
                if not parent.is_dir():
                    raise ValueError("Choose an existing parent directory")
                stem = f"{Path(document.source_path).stem}-slices"
                output = parent / stem
                number = 2
                while output.exists():
                    output = parent / f"{stem}-{number}"
                    number += 1
                paths = self._bind(document).export_slices(
                    output, spec, prefix=prefix, excluded_indices=excluded)
                if self._on_export is not None:
                    self._on_export(paths[0])
                self.app.push_success_message(_T("Exported {count} slices").format(count=len(paths)))
            except (KeyError, BadZipFile, OSError, RuntimeError, ValueError) as error:
                self._error("Unable to export slices", error)

        callback_id = FileCallbackRegistry.register_callback(receive)
        if not callback_id:
            self.app.push_error_message(_T("The file picker is busy. Close it and try again."))
            return
        try:
            bpy.ops.bas.directory_selector(
                "INVOKE_DEFAULT", callback_id=callback_id,
                directory=str(Path(document.source_path).parent),
            )
        except (RuntimeError, TypeError, ValueError) as error:
            FileCallbackRegistry.unregister_callback(callback_id)
            self._error("Unable to open slice export", error)
