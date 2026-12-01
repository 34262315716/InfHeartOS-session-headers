"""Editable mask layers for the AI image edit mode.

Stroke coordinates are normalized to ``0..1`` against the source image so
zoom and pan never affect what is uploaded; rasterization resolves them
against the real pixel size at submission time.
"""
from __future__ import annotations

import colorsys
from dataclasses import dataclass, field
import math
from typing import Callable
from uuid import uuid4
import numpy as np

from .rasterize import apply_stroke
from .stroke_rasterizer import DEFAULT_BRUSH_HARDNESS, stroke_region_bounds
from .vector_path import BezierPath, PathRecord, composite_path_mask

# Display-only colours. They never reach the provider: every layer is
# uploaded as a greyscale mask, so the palette only has to stay legible
# against an arbitrary source image and distinguishable between layers.
# Hues sit at least 27 degrees apart so no two regions read alike.
LAYER_COLORS: tuple[tuple[float, float, float, float], ...] = (
    (0.902, 0.251, 0.251, 1.0),  # red
    (0.200, 0.502, 0.949, 1.0),  # blue
    (0.302, 0.749, 0.200, 1.0),  # green
    (0.980, 0.520, 0.100, 1.0),  # orange
    (0.620, 0.353, 0.949, 1.0),  # purple
    (0.102, 0.800, 0.851, 1.0),  # cyan
    (0.922, 0.302, 0.749, 1.0),  # magenta
    (0.949, 0.902, 0.149, 1.0),  # yellow
)
_HUE_CANDIDATES = 360
# Palette hues closer than this to a live region read as the same region.
_MIN_HUE_SEPARATION = 25.0 / 360.0

DEFAULT_BRUSH_RADIUS = 0.045


@dataclass
class Stroke:
    """One continuous brush or eraser drag.

    ``radius`` is normalized against the shorter image edge, matching the
    normalized point space.
    """

    points: list[tuple[float, float]] = field(default_factory=list)
    radius: float = DEFAULT_BRUSH_RADIUS
    erase: bool = False
    strength: float = 1.0
    hardness: float = DEFAULT_BRUSH_HARDNESS
    selection: np.ndarray | None = field(default=None, repr=False, compare=False)
    undo_group: str = field(default="", repr=False, compare=False)
    cache_id: str = field(default_factory=lambda: uuid4().hex, init=False, repr=False, compare=False)
    _on_change: Callable[[], None] | None = field(default=None, repr=False, compare=False)
    # Nonzero (x0, y0, x1, y1) of the immutable ``selection`` it was measured on.
    _selection_bounds: tuple[np.ndarray, tuple[int, int, int, int]] | None = field(
        default=None, init=False, repr=False, compare=False)

    def add_point(self, x: float, y: float) -> None:
        self.points.append((float(x), float(y)))
        if self._on_change is not None:
            self._on_change()

    def selection_bounds(self, width: int, height: int) -> tuple[int, int, int, int]:
        """Native ``width``x``height`` rect that resampling ``selection`` can touch."""
        selection = self.selection
        if selection is None:
            return 0, 0, 0, 0
        cached = self._selection_bounds
        if cached is None or cached[0] is not selection:
            columns = np.flatnonzero(selection.any(axis=0))
            rows = np.flatnonzero(selection.any(axis=1))
            bounds = ((int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1)
                      if len(columns) else (0, 0, 0, 0))
            cached = self._selection_bounds = (selection, bounds)
        x0, y0, x1, y1 = cached[1]
        source_height, source_width = selection.shape
        # Native x samples source column x * sw // width; invert per edge.
        return (-(-x0 * width // source_width), -(-y0 * height // source_height),
                -(-x1 * width // source_width), -(-y1 * height // source_height))

    @property
    def empty(self) -> bool:
        return not self.points


@dataclass
class MaskLayer:
    """One editable region plus the instruction describing its target state."""

    description: str = ""
    visible: bool = True
    strokes: list[Stroke] = field(default_factory=list)
    vector_path: BezierPath = field(default_factory=BezierPath)
    path_feather_pixels: float = 0.0
    color: tuple[float, float, float, float] = LAYER_COLORS[0]
    id: str = field(default_factory=lambda: uuid4().hex[:8])
    enabled: bool = True
    _mask: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)
    _mask_key: tuple[tuple[str, int, float, bool, float, float], ...] = field(default=(), init=False, repr=False, compare=False)
    _path_mask_key: tuple[int, float] = field(default=(-1, -1.0), init=False, repr=False, compare=False)
    path_revision: int = field(default=0, init=False)
    mask_revision: int = field(default=0, init=False)
    history_version: int = field(default=0, init=False)
    lifecycle_version: int = field(default=0, init=False)
    brush_version: int = field(default=0, init=False)
    _has_coverage: bool = field(default=False, init=False, repr=False)
    # Native mask change since the live canvas preview last uploaded it.
    _mask_rebuilt: bool = field(default=True, init=False, repr=False, compare=False)
    _mask_dirty: tuple[int, int, int, int] | None = field(default=None, init=False, repr=False, compare=False)
    _on_stroke_added: Callable[[MaskLayer, Stroke], None] | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )
    _selection_group_live: Callable[[MaskLayer, str], bool] | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )

    def mask(self, width: int, height: int) -> np.ndarray:
        """Cache one native-resolution mask; idle frames never replay strokes."""
        key = tuple(
            (s.cache_id, len(s.points), s.radius, s.erase, s.strength, s.hardness)
            for s in self.strokes
        )
        shape = (max(1, height), max(1, width))
        path_key = (self.path_revision, self.path_feather_pixels)
        if (self._mask is not None and self._mask.shape == shape
                and key == self._mask_key and path_key == self._path_mask_key):
            return self._mask
        old = self._mask_key
        append = (self._mask is not None and self._mask.shape == shape
                  and path_key == self._path_mask_key and len(key) >= len(old))
        if any(subpath.closed and subpath.operation == "subtract"
               for subpath in self.vector_path.subpaths):
            append = False
        if append and old:
            last = key[len(old) - 1]
            append = (
                key[:len(old) - 1] == old[:-1]
                and last[0] == old[-1][0]
                and last[2:] == old[-1][2:]
                and last[1] >= old[-1][1]
            )
        if not append:
            self._mask = np.zeros(shape, dtype=np.uint8)
            old = ()
            self._mask_rebuilt = True
        had_coverage = self._has_coverage and bool(old)
        appended_erase = False
        if old:
            self._mark_mask_dirty(self.strokes[len(old) - 1], old[-1][1], width, height)
            appended_erase = self.strokes[len(old) - 1].erase
            apply_stroke(self._mask, self.strokes[len(old)-1], start=old[-1][1])
        for stroke in self.strokes[len(old):]:
            self._mark_mask_dirty(stroke, 0, width, height)
            appended_erase = appended_erase or stroke.erase
            apply_stroke(self._mask, stroke)
        if any(subpath.closed for subpath in self.vector_path.subpaths):
            composite_path_mask(
                self._mask, self.vector_path, feather_pixels=self.path_feather_pixels,
            )
        self._mask_key = key
        self._path_mask_key = path_key
        self.mask_revision += 1
        # A live stroke appends every frame; scanning a large mask each time
        # dominated the frame. Paint only adds coverage, and coverage that was
        # absent can only appear inside the new samples' bounds.
        if old and had_coverage and not appended_erase:
            self._has_coverage = True
        elif old and not had_coverage and self._mask_dirty is not None and not self._mask_rebuilt:
            left, top, right, bottom = self._mask_dirty
            self._has_coverage = bool(np.any(self._mask[top:bottom, left:right]))
        else:
            self._has_coverage = bool(np.any(self._mask))
        return self._mask

    def _mark_mask_dirty(self, stroke: Stroke, start: int, width: int, height: int) -> None:
        if stroke.selection is not None:
            if start:
                # A selection is applied whole on its first pass.
                return
            # A wand drag appends one selection per sample; re-uploading the
            # whole preview for each stalled large images.
            bounds = stroke.selection_bounds(width, height)
        else:
            bounds = stroke_region_bounds(stroke.points[max(0, start - 1):], stroke.radius, width, height)
        if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
            return
        previous = self._mask_dirty
        self._mask_dirty = bounds if previous is None else (
            min(previous[0], bounds[0]), min(previous[1], bounds[1]),
            max(previous[2], bounds[2]), max(previous[3], bounds[3]))

    def take_mask_changes(self) -> tuple[bool, tuple[int, int, int, int] | None]:
        """(rebuilt, dirty native rect) since the last call; one live preview consumes it."""
        changes = (self._mask_rebuilt, self._mask_dirty)
        self._mask_rebuilt = False
        self._mask_dirty = None
        return changes

    def has_coverage(self, width: int, height: int) -> bool:
        if not self.painted:
            return False
        self.mask(width, height)
        return self._has_coverage

    @property
    def painted(self) -> bool:
        """Whether the layer has paint history; coverage may have been erased.

        Layers holding only eraser strokes, or nothing at all, stay out of
        the reference image budget.
        """
        return (any(not stroke.erase and not stroke.empty for stroke in self.strokes)
                or any(subpath.closed and subpath.operation == "add"
                       for subpath in self.vector_path.subpaths))

    def path_changed(self) -> None:
        """Invalidate coverage after a path edit; gesture history is committed separately."""
        self.path_revision += 1
        self.brush_version += 1
        self._advance_history()

    def restore_path(self, record: PathRecord, feather_pixels: float) -> None:
        self.vector_path = BezierPath.from_record(record)
        self.path_feather_pixels = _validate_path_feather(feather_pixels)
        self.path_changed()

    def begin_stroke(
        self,
        x: float,
        y: float,
        radius: float,
        erase: bool,
        *,
        strength: float = 1.0,
        hardness: float = DEFAULT_BRUSH_HARDNESS,
    ) -> Stroke:
        # A newer manual gesture supersedes older queued wand intentions on
        # this layer. Wand results themselves must not invalidate their queue.
        self.brush_version += 1
        stroke = Stroke(
            points=[(float(x), float(y))],
            radius=float(radius),
            erase=erase,
            strength=max(0.0, min(1.0, float(strength))),
            hardness=max(0.0, min(1.0, float(hardness))),
            _on_change=self._advance_history,
        )
        self.strokes.append(stroke)
        self._advance_history()
        self._notify_stroke_added(stroke)
        return stroke

    def undo_stroke(self) -> bool:
        if not self.strokes:
            return False
        self.strokes.pop()
        self._advance_lifecycle()
        return True

    def add_selection(
        self,
        mask: np.ndarray,
        anchor: tuple[float, float],
        *,
        erase: bool = False,
        undo_group: str = "",
    ) -> bool:
        """Keep one immutable wand result, grouped by its pointer gesture."""
        if (
            undo_group
            and self._selection_group_live is not None
            and not self._selection_group_live(self, undo_group)
        ):
            return False
        selection = np.array(mask, dtype=np.uint8, copy=True)
        selection.setflags(write=False)
        stroke = Stroke(
            points=[anchor],
            radius=0.0,
            erase=erase,
            selection=selection,
            undo_group=undo_group,
            _on_change=self._advance_history,
        )
        self.strokes.append(stroke)
        self._advance_history()
        self._notify_stroke_added(stroke)
        return True

    def clear(self) -> None:
        if not self.strokes and not self.vector_path.subpaths:
            return
        self.strokes = []
        self.vector_path = BezierPath()
        self.path_revision += 1
        self._advance_lifecycle()

    def _bind_stroke_recorder(
        self,
        callback: Callable[[MaskLayer, Stroke], None] | None,
        selection_group_live: Callable[[MaskLayer, str], bool] | None = None,
    ) -> None:
        self._on_stroke_added = callback
        self._selection_group_live = selection_group_live
        for stroke in self.strokes:
            stroke._on_change = self._advance_history

    def _notify_stroke_added(self, stroke: Stroke) -> None:
        if self._on_stroke_added is not None:
            self._on_stroke_added(self, stroke)

    def _advance_history(self) -> None:
        self.history_version += 1

    def _advance_lifecycle(self) -> None:
        self.lifecycle_version += 1
        self._advance_history()

    def _discard_mask_cache(self) -> None:
        """Release native-resolution coverage while this layer is detached."""
        self._mask = None
        self._mask_key = ()
        self._path_mask_key = (-1, -1.0)
        self._has_coverage = False
        self._mask_rebuilt = True
        self._mask_dirty = None


def _validate_path_feather(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 128:
        raise ValueError("Path feather must be between 0 and 128 pixels")
    return float(value)


@dataclass(frozen=True)
class _StrokeAdded:
    layer_id: str
    stroke_id: str


@dataclass(frozen=True)
class _LayerAdded:
    layer_id: str
    group_first_stroke: bool
    previous_active_id: str
    selection_group: str = ""


@dataclass(frozen=True)
class _SelectionGesture:
    layer_id: str
    undo_group: str
    stroke_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class _LayerRemoved:
    layer: MaskLayer
    index: int
    active_id: str


@dataclass(frozen=True)
class _LayerMoved:
    layer_id: str
    previous_index: int
    current_index: int
    active_id: str


@dataclass(frozen=True)
class _ImageReplaced:
    previous_path: str
    previous_width: int
    previous_height: int
    previous_revision: str


@dataclass(frozen=True)
class _PathChanged:
    layer_id: str
    before: PathRecord
    after: PathRecord
    before_feather: float
    after_feather: float


_UndoAction = _StrokeAdded | _LayerAdded | _SelectionGesture | _LayerRemoved | _LayerMoved | _ImageReplaced | _PathChanged


@dataclass(frozen=True)
class _RedoImageReplaced:
    action: _ImageReplaced
    path: str
    width: int
    height: int
    revision: str


@dataclass(frozen=True)
class _RedoStrokeAdded:
    action: _StrokeAdded
    stroke: Stroke
    index: int


@dataclass(frozen=True)
class _RedoSelectionGesture:
    action: _SelectionGesture
    strokes: tuple[tuple[int, Stroke], ...]


@dataclass(frozen=True)
class _RedoLayerAdded:
    action: _LayerAdded
    layer: MaskLayer
    index: int


@dataclass(frozen=True)
class _RedoLayerRemoved:
    action: _LayerRemoved


@dataclass(frozen=True)
class _RedoLayerMoved:
    action: _LayerMoved


@dataclass(frozen=True)
class _RedoPathChanged:
    action: _PathChanged


_RedoAction = (
    _RedoImageReplaced
    | _RedoStrokeAdded
    | _RedoSelectionGesture
    | _RedoLayerAdded
    | _RedoLayerRemoved
    | _RedoLayerMoved
    | _RedoPathChanged
)


class EditSession:
    """The editable state of one image being edited."""

    def __init__(
        self,
        image_path: str = "",
        image_width: int = 0,
        image_height: int = 0,
        model_name: str = "",
    ) -> None:
        self.image_path = image_path
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.model_name = model_name
        self.global_prompt = ""
        self.local_reference: dict = {}
        self.source_locations: list[dict] = []
        self.source_image_revision = ""
        self.completed = False
        self.layers: list[MaskLayer] = []
        self.reference_paths: list[str] = []
        self._active_id = ""
        self._undo_actions: list[_UndoAction] = []
        self._redo_actions: list[_RedoAction] = []
        self._undoing = False

    def replace_image(
        self,
        path: str,
        width: int,
        height: int,
        *,
        source_revision: str = "",
        record_undo: bool = True,
    ) -> bool:
        """Adopt a local transformed copy without mutating the source file."""
        if not path or width <= 0 or height <= 0:
            return False
        if (path, int(width), int(height)) == (self.image_path, self.image_width, self.image_height):
            if not record_undo:
                self._redo_actions.clear()
            return False
        if record_undo and not self._undoing:
            self._push_undo_action(
                _ImageReplaced(self.image_path, self.image_width, self.image_height, self.source_image_revision)
            )
        elif not record_undo:
            # A mode hand-off can replace the base image without adding a
            # visible layer action.  Any redo entry belongs to the old pixel
            # snapshot and must not resurrect a stale layer after the hand-off.
            self._redo_actions.clear()
        self.image_path = path
        self.image_width = int(width)
        self.image_height = int(height)
        self.source_image_revision = source_revision
        return True

    @property
    def active_layer(self) -> MaskLayer | None:
        for layer in self.layers:
            if layer.id == self._active_id:
                return layer
        return None

    @property
    def has_edits(self) -> bool:
        """Retained drafts must not be reset by an unrelated source handoff."""
        image_changed = any(isinstance(action, _ImageReplaced) for action in self._undo_actions)
        return not self.completed and bool(
            self.global_prompt.strip()
            or self.reference_paths
            or image_changed
            or any(layer.strokes or layer.vector_path.subpaths or layer.description.strip() for layer in self.layers)
        )

    @property
    def uploadable_layers(self) -> list[MaskLayer]:
        return [layer for layer in self.layers if layer.enabled and layer.has_coverage(self.image_width, self.image_height)]

    def region_number(self, layer: MaskLayer) -> int:
        """Visible region identity also appears in the generated instruction."""
        return next(index for index, item in enumerate(self.layers, 1) if item is layer)

    def used_slots(self) -> int:
        """Reference images this session would consume right now.

        The request contains the source, one combined spatial guide when
        regions participate, and the explicit additional references.
        """
        return 1 + int(bool(self.uploadable_layers)) + len(self.reference_paths)

    def can_add_layer(self, limit: int) -> bool:
        return self.used_slots() < limit

    def next_color(self) -> tuple[float, float, float, float]:
        """A colour whose hue no live region is close to, so look-alike regions never appear.

        Hue distance (not equality) also keeps colours from older sessions or
        deleted-and-re-added regions apart.
        """
        hues = [colorsys.rgb_to_hsv(*layer.color[:3])[0] for layer in self.layers]

        def separation(hue: float) -> float:
            return min((min(abs(hue - other), 1.0 - abs(hue - other)) for other in hues), default=1.0)

        for color in LAYER_COLORS:
            if separation(colorsys.rgb_to_hsv(*color[:3])[0]) >= _MIN_HUE_SEPARATION:
                return color
        hue = max((index / _HUE_CANDIDATES for index in range(_HUE_CANDIDATES)), key=separation)
        red, green, blue = colorsys.hsv_to_rgb(hue, 0.75, 0.92)
        return (round(red, 3), round(green, 3), round(blue, 3), 1.0)

    @property
    def can_undo(self) -> bool:
        return bool(self._undo_actions)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo_actions)

    def add_layer(
        self,
        description: str = "",
        *,
        record_undo: bool = True,
        group_first_stroke: bool = False,
        selection_group: str = "",
    ) -> MaskLayer:
        previous_active_id = self._active_id
        layer = MaskLayer(description=description, color=self.next_color())
        layer._bind_stroke_recorder(
            self._record_stroke_added,
            self._selection_group_is_live_for_layer,
        )
        self.layers.append(layer)
        self._active_id = layer.id
        if record_undo and not self._undoing:
            self._push_undo_action(
                _LayerAdded(
                    layer.id,
                    group_first_stroke and not selection_group,
                    previous_active_id,
                    selection_group,
                )
            )
        return layer

    def commit_path_edit(self, layer_id: str, before: PathRecord, before_feather: float) -> bool:
        """Record one finished pointer gesture, regardless of drag samples."""
        layer = self._layer_by_id(layer_id)
        if layer is None:
            return False
        after = layer.vector_path.to_record()
        if before == after and before_feather == layer.path_feather_pixels:
            return False
        action = _PathChanged(
            layer_id, before, after, before_feather, layer.path_feather_pixels,
        )
        if not self._undoing:
            if not before["subpaths"] and not layer.strokes:
                for index in range(len(self._undo_actions) - 1, -1, -1):
                    previous = self._undo_actions[index]
                    if (isinstance(previous, _LayerAdded) and previous.layer_id == layer_id
                            and previous.group_first_stroke):
                        self._undo_actions[index] = _LayerAdded(
                            previous.layer_id, False, previous.previous_active_id,
                            previous.selection_group,
                        )
                        self._redo_actions.clear()
                        return True
            self._push_undo_action(action)
        return True

    def set_path_feather(self, layer_id: str, pixels: float) -> bool:
        layer = self._layer_by_id(layer_id)
        if layer is None:
            return False
        value = _validate_path_feather(pixels)
        if value == layer.path_feather_pixels:
            return False
        before = layer.vector_path.to_record()
        old_feather = layer.path_feather_pixels
        layer.path_feather_pixels = value
        layer.path_changed()
        return self.commit_path_edit(layer_id, before, old_feather)

    def begin_selection_gesture(self, layer_id: str, undo_group: str) -> bool:
        """Reserve history order before asynchronous wand work starts."""
        if not undo_group or self._layer_by_id(layer_id) is None:
            return False
        existing = self._selection_action(undo_group)
        if existing is not None:
            return self._selection_action_layer(existing) == layer_id
        if self._undoing:
            return False
        self._push_undo_action(_SelectionGesture(layer_id, undo_group))
        return True

    def is_selection_gesture_live(self, undo_group: str) -> bool:
        return bool(undo_group and self._selection_action(undo_group) is not None)

    def remove_layer(self, layer_id: str) -> bool:
        for index, layer in enumerate(self.layers):
            if layer.id != layer_id:
                continue
            if not self._undoing:
                self._push_undo_action(_LayerRemoved(layer, index, self._active_id))
            self.layers.pop(index)
            layer._bind_stroke_recorder(None)
            layer._advance_lifecycle()
            layer._discard_mask_cache()
            if self._active_id == layer_id:
                neighbour = self.layers[min(index, len(self.layers) - 1)] if self.layers else None
                self._active_id = neighbour.id if neighbour is not None else ""
            return True
        return False

    def select_layer(self, layer_id: str) -> None:
        self._active_id = layer_id

    def move_layer(self, layer_id: str, delta: int) -> bool:
        """Reorder a layer; order decides the region numbering in the prompt."""
        index = next((i for i, layer in enumerate(self.layers) if layer.id == layer_id), -1)
        target = index + delta
        if index < 0 or target < 0 or target >= len(self.layers):
            return False
        self.layers[index], self.layers[target] = self.layers[target], self.layers[index]
        if not self._undoing:
            self._push_undo_action(_LayerMoved(layer_id, index, target, self._active_id))
        return True

    def undo(self) -> bool:
        """Undo the newest edit across every layer in session order."""
        undone, _undo_group = self.undo_with_group()
        return undone

    def undo_with_group(self) -> tuple[bool, str]:
        """Undo once and return the cancelled asynchronous gesture, if any."""
        while self._undo_actions:
            action = self._undo_actions.pop()
            undo_group = self._selection_action_group(action)
            redo_action = self._make_redo_action(action)
            self._undoing = True
            try:
                if self._apply_undo(action):
                    if redo_action is not None:
                        self._redo_actions.append(redo_action)
                    return True, undo_group
            finally:
                self._undoing = False
        return False, ""

    def redo(self) -> bool:
        """Reapply the newest undone edit without storing image pixel copies."""
        while self._redo_actions:
            action = self._redo_actions.pop()
            self._undoing = True
            try:
                if self._apply_redo(action):
                    return True
            finally:
                self._undoing = False
        return False

    def add_reference(self, path: str) -> bool:
        if path in self.reference_paths:
            return False
        self.reference_paths.append(path)
        return True

    def remove_reference(self, path: str) -> bool:
        if path not in self.reference_paths:
            return False
        self.reference_paths.remove(path)
        return True

    def reset(self) -> None:
        for layer in self.layers:
            layer._bind_stroke_recorder(None)
            layer._advance_lifecycle()
        self.layers = []
        self.reference_paths = []
        self.global_prompt = ""
        self.local_reference = {}
        self.source_locations = []
        self.source_image_revision = ""
        self.completed = False
        self._active_id = ""
        self._undo_actions = []
        self._redo_actions = []

    def _record_stroke_added(self, layer: MaskLayer, stroke: Stroke) -> None:
        if self._undoing:
            return
        if stroke.undo_group:
            for index in range(len(self._undo_actions) - 1, -1, -1):
                previous = self._undo_actions[index]
                if self._selection_action_group(previous) != stroke.undo_group:
                    continue
                if self._selection_action_layer(previous) != layer.id:
                    return
                if isinstance(previous, _SelectionGesture):
                    self._undo_actions[index] = _SelectionGesture(
                        previous.layer_id,
                        previous.undo_group,
                        (*previous.stroke_ids, stroke.cache_id),
                    )
                self._redo_actions.clear()
                # A grouped layer creation already removes all of its strokes.
                return
            return
        if len(layer.strokes) == 1:
            for index in range(len(self._undo_actions) - 1, -1, -1):
                previous = self._undo_actions[index]
                if (
                    isinstance(previous, _LayerAdded)
                    and previous.layer_id == layer.id
                    and previous.group_first_stroke
                ):
                    # Creating a layer and making its first mark is one user action.
                    # A wand result can arrive after another layer's edit. Keep
                    # the group at its original position in the gesture history.
                    self._undo_actions[index] = _LayerAdded(
                        previous.layer_id,
                        False,
                        previous.previous_active_id,
                        previous.selection_group,
                    )
                    self._redo_actions.clear()
                    return
        self._push_undo_action(_StrokeAdded(layer.id, stroke.cache_id))

    def _push_undo_action(self, action: _UndoAction) -> None:
        self._undo_actions.append(action)
        self._redo_actions.clear()

    def _make_redo_action(self, action: _UndoAction) -> _RedoAction | None:
        if isinstance(action, _PathChanged):
            return _RedoPathChanged(action) if self._layer_by_id(action.layer_id) is not None else None
        if isinstance(action, _ImageReplaced):
            return _RedoImageReplaced(
                action,
                self.image_path,
                self.image_width,
                self.image_height,
                self.source_image_revision,
            )
        if isinstance(action, _StrokeAdded):
            layer = self._layer_by_id(action.layer_id)
            if layer is None:
                return None
            index = next(
                (i for i, stroke in enumerate(layer.strokes) if stroke.cache_id == action.stroke_id),
                -1,
            )
            return None if index < 0 else _RedoStrokeAdded(action, layer.strokes[index], index)
        if isinstance(action, _SelectionGesture):
            layer = self._layer_by_id(action.layer_id)
            if layer is None:
                return None
            stroke_ids = set(action.stroke_ids)
            selected = tuple(
                (index, stroke)
                for index, stroke in enumerate(layer.strokes)
                if stroke.cache_id in stroke_ids
            )
            return _RedoSelectionGesture(action, selected)
        if isinstance(action, _LayerAdded):
            index = self._layer_index(action.layer_id)
            if index < 0:
                return None
            return _RedoLayerAdded(action, self.layers[index], index)
        if isinstance(action, _LayerRemoved):
            return _RedoLayerRemoved(action)
        if isinstance(action, _LayerMoved):
            return _RedoLayerMoved(action)
        return None

    def _apply_redo(self, action: _RedoAction) -> bool:
        if isinstance(action, _RedoPathChanged):
            layer = self._layer_by_id(action.action.layer_id)
            if layer is None:
                return False
            layer.restore_path(action.action.after, action.action.after_feather)
            self._active_id = layer.id
            self._undo_actions.append(action.action)
            return True
        if isinstance(action, _RedoImageReplaced):
            self._undo_actions.append(
                _ImageReplaced(
                    self.image_path,
                    self.image_width,
                    self.image_height,
                    self.source_image_revision,
                )
            )
            self.image_path = action.path
            self.image_width = action.width
            self.image_height = action.height
            self.source_image_revision = action.revision
            return True
        if isinstance(action, _RedoStrokeAdded):
            layer = self._layer_by_id(action.action.layer_id)
            if layer is None or any(stroke.cache_id == action.action.stroke_id for stroke in layer.strokes):
                return False
            index = min(max(action.index, 0), len(layer.strokes))
            layer.strokes.insert(index, action.stroke)
            layer._advance_lifecycle()
            self._active_id = layer.id
            self._undo_actions.append(action.action)
            return True
        if isinstance(action, _RedoSelectionGesture):
            layer = self._layer_by_id(action.action.layer_id)
            if layer is None:
                return False
            for index, stroke in action.strokes:
                if any(existing.cache_id == stroke.cache_id for existing in layer.strokes):
                    continue
                layer.strokes.insert(min(max(index, 0), len(layer.strokes)), stroke)
            layer._advance_lifecycle()
            self._active_id = layer.id
            self._undo_actions.append(action.action)
            return True
        if isinstance(action, _RedoLayerAdded):
            if self._layer_by_id(action.action.layer_id) is not None:
                return False
            index = min(max(action.index, 0), len(self.layers))
            self.layers.insert(index, action.layer)
            action.layer._bind_stroke_recorder(
                self._record_stroke_added,
                self._selection_group_is_live_for_layer,
            )
            action.layer._advance_lifecycle()
            self._active_id = action.layer.id
            self._undo_actions.append(action.action)
            return True
        if isinstance(action, _RedoLayerRemoved):
            index = self._layer_index(action.action.layer.id)
            if index < 0:
                return False
            layer = self.layers.pop(index)
            layer._bind_stroke_recorder(None)
            layer._advance_lifecycle()
            layer._discard_mask_cache()
            if self._active_id == layer.id:
                neighbour = self.layers[min(index, len(self.layers) - 1)] if self.layers else None
                self._active_id = neighbour.id if neighbour is not None else ""
            self._undo_actions.append(action.action)
            return True
        if isinstance(action, _RedoLayerMoved):
            index = self._layer_index(action.action.layer_id)
            if index < 0:
                return False
            layer = self.layers.pop(index)
            target = min(max(action.action.current_index, 0), len(self.layers))
            self.layers.insert(target, layer)
            self._active_id = action.action.active_id
            self._undo_actions.append(action.action)
            return True
        return False

    def _apply_undo(self, action: _UndoAction) -> bool:
        if isinstance(action, _PathChanged):
            layer = self._layer_by_id(action.layer_id)
            if layer is None:
                return False
            layer.restore_path(action.before, action.before_feather)
            self._active_id = layer.id
            return True
        if isinstance(action, _ImageReplaced):
            self.image_path = action.previous_path
            self.image_width = action.previous_width
            self.image_height = action.previous_height
            self.source_image_revision = action.previous_revision
            return True
        if isinstance(action, _StrokeAdded):
            layer = self._layer_by_id(action.layer_id)
            if layer is None:
                return False
            index = next(
                (i for i, stroke in enumerate(layer.strokes) if stroke.cache_id == action.stroke_id),
                -1,
            )
            if index < 0:
                return False
            layer.strokes.pop(index)
            layer._advance_lifecycle()
            self._active_id = layer.id
            return True
        if isinstance(action, _SelectionGesture):
            layer = self._layer_by_id(action.layer_id)
            if layer is None:
                return False
            if not action.stroke_ids:
                return True
            stroke_ids = set(action.stroke_ids)
            remaining = [
                stroke for stroke in layer.strokes
                if stroke.cache_id not in stroke_ids
            ]
            if len(remaining) == len(layer.strokes):
                return False
            layer.strokes = remaining
            layer._advance_lifecycle()
            self._active_id = layer.id
            return True
        if isinstance(action, _LayerAdded):
            index = self._layer_index(action.layer_id)
            if index < 0:
                return False
            layer = self.layers.pop(index)
            layer._bind_stroke_recorder(None)
            layer._advance_lifecycle()
            layer._discard_mask_cache()
            if self._layer_by_id(action.previous_active_id) is not None:
                self._active_id = action.previous_active_id
            elif self._active_id == layer.id:
                neighbour = self.layers[min(index, len(self.layers) - 1)] if self.layers else None
                self._active_id = neighbour.id if neighbour is not None else ""
            return True
        if isinstance(action, _LayerRemoved):
            if self._layer_by_id(action.layer.id) is not None:
                return False
            index = min(max(action.index, 0), len(self.layers))
            self.layers.insert(index, action.layer)
            action.layer._bind_stroke_recorder(
                self._record_stroke_added,
                self._selection_group_is_live_for_layer,
            )
            action.layer._advance_lifecycle()
            self._active_id = action.active_id
            return True
        if isinstance(action, _LayerMoved):
            index = self._layer_index(action.layer_id)
            if index < 0:
                return False
            layer = self.layers.pop(index)
            target = min(max(action.previous_index, 0), len(self.layers))
            self.layers.insert(target, layer)
            self._active_id = action.active_id
            return True
        return False

    def _selection_group_is_live_for_layer(
        self,
        layer: MaskLayer,
        undo_group: str,
    ) -> bool:
        action = self._selection_action(undo_group)
        return action is not None and self._selection_action_layer(action) == layer.id

    def _selection_action(self, undo_group: str) -> _UndoAction | None:
        return next(
            (
                action
                for action in reversed(self._undo_actions)
                if self._selection_action_group(action) == undo_group
            ),
            None,
        )

    @staticmethod
    def _selection_action_group(action: _UndoAction) -> str:
        if isinstance(action, _SelectionGesture):
            return action.undo_group
        if isinstance(action, _LayerAdded):
            return action.selection_group
        return ""

    @staticmethod
    def _selection_action_layer(action: _UndoAction) -> str:
        if isinstance(action, (_SelectionGesture, _LayerAdded)):
            return action.layer_id
        return ""

    def _layer_by_id(self, layer_id: str) -> MaskLayer | None:
        return next((layer for layer in self.layers if layer.id == layer_id), None)

    def _layer_index(self, layer_id: str) -> int:
        return next((index for index, layer in enumerate(self.layers) if layer.id == layer_id), -1)
