"""Drag, resize and nudge boards in board mode with snapping, guides and a pointer caption.

Board mode looks along +Y at upright boards, so the layout plane is world X/Z.
BAS Transform drags snap boards to other boards' edges, centre lines, corners
and gaps (``board_snap.py``); the corner handle resizes them keeping their ratio
and snaps to other boards' sizes and edges; arrow keys nudge them by a screen
pixel (ten with Shift). Ctrl holds snapping off while dragging; Esc and
right-click cancel. Guides draw in the viewport; words go to the shared HUD.

The resize corner and the stretch handles work on a frame around whatever the
selection holds with a box, models and point clouds as well as boards
(``frame_objects``): a stretch moves width and height and keeps a model's
depth, keeping the ratio scales its depth too.
"""
from __future__ import annotations

from collections.abc import Sequence

import bpy
import gpu
from bpy.props import BoolProperty, EnumProperty, IntVectorProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d, region_2d_to_location_3d
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from ..i18n import _T, OPS_TCTX, PROP_TCTX, DEFAULT_TCTX
from ..utils import scene_hud, stretch_state
from ..utils.handle_layout import keeps_ratio
from ..utils.board_mode import is_board_view
from ..utils.canvas_type import is_layer_object
from ..utils.corner_handle import world_per_pixel
from ..utils.ime_event import is_ime_event
from ..utils.scene_tools import TRANSFORM_TOOL
from ..utils.transform_drag import object_alive
from . import board_snap
from .board_snap import EDGE, GAP, Guide, MoveSnap, Rect, SizeSnap, Snap, SnapField, StretchSnap

# Snapping reaches this many screen pixels (at UI scale 1), whatever the zoom.
SNAP_PIXELS = 8.0
_GUIDE_COLOR = (1.0, .30, .62, 1.0)
_HUD_OWNER = "board-snap"
_MODIFIER_KEYS = frozenset({"LEFT_CTRL", "RIGHT_CTRL", "LEFT_SHIFT", "RIGHT_SHIFT", "LEFT_ALT", "RIGHT_ALT"})
_LINE_NAMES = {
    "left": ("Left edge", "left edge"), "right": ("Right edge", "right edge"),
    "center": ("Vertical centre", "vertical centre"), "top": ("Top edge", "top edge"),
    "bottom": ("Bottom edge", "bottom edge"), "middle": ("Horizontal centre", "horizontal centre"),
}
_NAVIGATION_EVENTS = {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "WHEELINMOUSE", "WHEELOUTMOUSE",
                      "TRACKPADPAN", "TRACKPADZOOM", "MOUSEROTATE", "MOUSESMARTZOOM", "NDOF_MOTION"}
# What the board-mode frame carries: objects with a box (``place_tool/utils/obj_bbox.C_OBJECT_TYPE_HAS_BBOX``
# without lights), so boards, models, point clouds and Grease Pencil drawings alike.
FRAME_TYPES = frozenset({"MESH", "CURVE", "FONT", "LATTICE", "POINTCLOUD", "GREASEPENCIL"})
# The frame sits this far (world units) in front of the nearest box, toward the viewer.
_FRAME_LIFT = 1e-3


def upright_board(obj: bpy.types.Object) -> bool:
    """A board standing in the board plane: its picture faces along ±Y (boards face -Y in local space)."""
    if not is_layer_object(obj):
        return False
    front = obj.matrix_world.to_quaternion() @ Vector((0.0, -1.0, 0.0))
    return abs(front.y) > .9


def board_rect(obj: bpy.types.Object) -> Rect:
    corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    return Rect(obj.name, min(c.x for c in corners), min(c.z for c in corners),
                max(c.x for c in corners), max(c.z for c in corners))


def board_drag_applies(context: bpy.types.Context) -> bool:
    """Board mode with only upright boards selected."""
    selected = context.selected_objects
    return (context.mode == "OBJECT" and context.region_data is not None and is_board_view(context.region_data)
            and bool(selected) and all(upright_board(obj) for obj in selected))


def _ancestors(obj: bpy.types.Object):
    parent = obj.parent
    while parent is not None:
        yield parent
        parent = parent.parent


def frame_objects(objects: Sequence[bpy.types.Object]) -> tuple[bpy.types.Object, ...]:
    """The objects the board-mode frame carries, without those a carried parent already moves."""
    chosen = tuple(obj for obj in objects if obj.type in FRAME_TYPES)
    members = set(chosen)
    return tuple(obj for obj in chosen if not any(parent in members for parent in _ancestors(obj)))


def board_frame_applies(context: bpy.types.Context) -> bool:
    """Board mode with something the frame can resize or stretch: boards, models or point clouds."""
    return (context.mode == "OBJECT" and context.region_data is not None and is_board_view(context.region_data)
            and bool(frame_objects(context.selected_objects)))


def frame_depth(objects: Sequence[bpy.types.Object]) -> float:
    """Where the frame and its handles sit along Y: just in front of the nearest box (board mode looks along +Y)."""
    return min((obj.matrix_world @ Vector(corner)).y for obj in objects for corner in obj.bound_box) - _FRAME_LIFT


def frame_back(objects: Sequence[bpy.types.Object]) -> float:
    """The far side of the boxes along Y: a resize keeps it, so a model in front of a board grows toward the view."""
    return max((obj.matrix_world @ Vector(corner)).y for obj in objects for corner in obj.bound_box)


def frame_holds_solids(objects: Sequence[bpy.types.Object]) -> bool:
    """Whether the frame carries anything but boards: then its words say what happens to the depth."""
    return any(not upright_board(obj) for obj in objects)


def still_frames(context: bpy.types.Context, moving: Sequence[bpy.types.Object]) -> tuple[Rect, ...]:
    """What a frame resize or stretch snaps to: every other visible object with a box, moved ones' parts excluded."""
    carried = set(moving) | {child for obj in moving for child in obj.children_recursive}
    return tuple(board_rect(obj) for obj in context.view_layer.objects
                 if obj not in carried and obj.type in FRAME_TYPES and obj.visible_get())


def _roots(objects: Sequence[bpy.types.Object]) -> tuple[bpy.types.Object, ...]:
    chosen = set(objects)
    return tuple(obj for obj in objects if obj.parent not in chosen)


def still_boards(context: bpy.types.Context, moving: set[bpy.types.Object]) -> tuple[Rect, ...]:
    return tuple(board_rect(obj) for obj in context.view_layer.objects
                 if obj not in moving and obj.visible_get() and upright_board(obj))


def _region_point(event: bpy.types.Event) -> tuple[float, float]:
    return float(event.mouse_region_x), float(event.mouse_region_y)


def _world_at(context: bpy.types.Context, point: tuple[float, float], depth: Vector) -> Vector:
    return region_2d_to_location_3d(context.region, context.region_data, point, depth)


def snap_threshold(context: bpy.types.Context, depth: Vector) -> float:
    return SNAP_PIXELS * context.preferences.system.ui_scale * world_per_pixel(context, depth)


def snap_label(snap: Snap) -> str:
    if snap.kind == GAP:
        return _T("Same gap as “{first}” and “{second}”").format(first=snap.gap.first.name, second=snap.gap.second.name)
    line = _T(_LINE_NAMES[snap.mover_line][0])
    if snap.mover_line == snap.target_line:
        return _T("{line} aligned with “{name}”").format(line=line, name=snap.target.name)
    return _T("{line} against the {target} of “{name}”").format(
        line=line, target=_T(_LINE_NAMES[snap.target_line][1]), name=snap.target.name)


def size_label(result: SizeSnap) -> str:
    name = result.target.name if result.target is not None else ""
    if result.kind == "height":
        return _T("Same height as “{name}”").format(name=name)
    if result.kind == "width":
        return _T("Same width as “{name}”").format(name=name)
    line = _T(_LINE_NAMES["right" if result.kind == "right" else "bottom"][0])
    return _T("{line} aligned with “{name}”").format(line=line, name=name)


def move_caption(result: MoveSnap, *, free: bool, count: int) -> scene_hud.HudCaption:
    if free:
        return scene_hud.HudCaption(_T("Move freely"), _T("Ctrl: no snapping"), "neutral")
    labels = [snap_label(snap) for snap in result.snaps]
    if not labels:
        title = _T("Move board") if count == 1 else _T("Move {count} boards").format(count=count)
        return scene_hud.HudCaption(title)
    return scene_hud.HudCaption(labels[0], _T("Snap"), "accent", " · ".join(labels[1:]))


def _keys(*, free: bool, duplicate: bool) -> tuple[scene_hud.HudKey, ...]:
    keys = [scene_hud.HudKey(("Ctrl",), _T("Hold for no snapping"), active=free)]
    if duplicate:
        keys.append(scene_hud.HudKey(("Shift", _T("Drag")), _T("Duplicate")))
    keys.append(scene_hud.HudKey(("Esc",), _T("Cancel")))
    return tuple(keys)


def _draw_guides(owner: _BoardDrag) -> None:
    """POST_PIXEL: the operator's guides projected at its depth; never touches the operator's RNA."""
    guides, depth = owner.guides, owner.guide_depth
    context = bpy.context
    region, rv3d = context.region, context.region_data
    if not guides or region is None or rv3d is None:
        return

    def project(point: tuple[float, float]) -> Vector | None:
        return location_3d_to_region_2d(region, rv3d, Vector((point[0], depth, point[1])))

    lines: list[tuple[float, float, float]] = []
    tris: list[tuple[float, float]] = []
    tick = 5.0 * context.preferences.system.ui_scale
    for guide in guides:
        a, b = project(guide.start), project(guide.end)
        if a is None or b is None:
            continue
        if guide.kind == "corner":
            tris += [(a.x - tick, a.y), (a.x, a.y + tick), (a.x + tick, a.y),
                     (a.x - tick, a.y), (a.x + tick, a.y), (a.x, a.y - tick)]
            continue
        lines += [(a.x, a.y, 0.0), (b.x, b.y, 0.0)]
        direction = (b - a).normalized() if (b - a).length > 1e-6 else Vector((1.0, 0.0))
        normal = Vector((-direction.y, direction.x))
        for end in (a, b):
            if guide.kind == "measure":
                lines += [(*(end + normal * tick), 0.0), (*(end - normal * tick), 0.0)]
            else:
                for corner in (Vector((1.0, 1.0)), Vector((1.0, -1.0))):
                    lines += [(*(end + corner * tick * .6), 0.0), (*(end - corner * tick * .6), 0.0)]
    gpu.state.blend_set("ALPHA")
    try:
        if lines:
            shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
            shader.bind()
            shader.uniform_float("viewportSize", (region.width, region.height))
            shader.uniform_float("lineWidth", 1.5 * context.preferences.system.ui_scale)
            shader.uniform_float("color", _GUIDE_COLOR)
            batch_for_shader(shader, "LINES", {"pos": lines}).draw(shader)
        if tris:
            shader = gpu.shader.from_builtin("UNIFORM_COLOR")
            shader.bind()
            shader.uniform_float("color", _GUIDE_COLOR)
            batch_for_shader(shader, "TRIS", {"pos": tris}).draw(shader)
    finally:
        gpu.state.blend_set("NONE")


class _BoardDrag:
    """Shared drag lifecycle: start state, guides, HUD, cancel and finish."""

    guides: tuple[Guide, ...] = ()
    guide_depth = 0.0

    def _begin(self, context: bpy.types.Context, event: bpy.types.Event, start: tuple[float, float], *,
               frame: bool = False) -> None:
        """``start`` is the region point the drag began at; ``frame`` takes the frame's objects (any with a box)."""
        selected = frame_objects(context.selected_objects) if frame else tuple(context.selected_objects)
        self._movers = selected if frame else _roots(selected)
        self._start = {obj: obj.matrix_world.copy() for obj in self._movers}
        self._rect = board_snap.union("selection", [board_rect(obj) for obj in selected])
        self._field = SnapField.of(still_frames(context, selected) if frame else still_boards(context, set(selected)))
        depth_y = frame_depth(selected) if frame else sum(obj.matrix_world.translation.y for obj in selected) / len(selected)
        self._depth = Vector((self._rect.center_x, depth_y, self._rect.center_z))
        self.guide_depth = depth_y
        self._pointer = _world_at(context, start, self._depth)
        self._threshold = snap_threshold(context, self._depth)
        self._area = context.area
        self.guides = ()
        self._handle = bpy.types.SpaceView3D.draw_handler_add(_draw_guides, (self,), "WINDOW", "POST_PIXEL")
        context.window_manager.modal_handler_add(self)

    def _publish(self, context: bpy.types.Context, event: bpy.types.Event, caption: scene_hud.HudCaption,
                 keys: tuple[scene_hud.HudKey, ...]) -> None:
        scene_hud.publish(context, scene_hud.SceneHud(_HUD_OWNER, self._area.as_pointer(), keys, caption,
                                                      (event.mouse_x, event.mouse_y), tool=TRANSFORM_TOOL))
        self._area.tag_redraw()

    def _end(self, context: bpy.types.Context) -> None:
        if self._handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self._handle, "WINDOW")
            self._handle = None
        self.guides = ()
        scene_hud.clear(context, _HUD_OWNER)
        try:
            self._area.tag_redraw()
        except ReferenceError:
            pass

    def _restore(self) -> None:
        for obj, matrix in self._start.items():
            if object_alive(obj):
                obj.matrix_world = matrix

    def _lost_objects(self) -> bool:
        """Whether an object this drag moves was removed under it, by a timer for instance."""
        return not all(object_alive(obj) for obj in self._start)

    def _delta(self, context: bpy.types.Context, event: bpy.types.Event) -> Vector:
        return _world_at(context, _region_point(event), self._depth) - self._pointer

    def cancel(self, context: bpy.types.Context) -> None:
        self._restore()
        self._end(context)


class BAS_OT_board_snap_move(_BoardDrag, bpy.types.Operator):
    """Move boards in board mode, snapping to other boards; Ctrl holds snapping off"""
    bl_idname = "bas.board_snap_move"
    bl_label = "Move Boards"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    duplicate: BoolProperty(name="Duplicate", default=False, options={"HIDDEN", "SKIP_SAVE"}, translation_context=PROP_TCTX)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return board_drag_applies(context)

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        self._sources: tuple[bpy.types.Object, ...] = ()
        if self.duplicate:
            self._sources = tuple(context.selected_objects)
            linked = context.scene.bas_transform_pro_tool.duplicate == "INSTANCE"
            bpy.ops.object.duplicate(linked=linked)
        # Start where the button went down: a click-drag fires only after the drag threshold.
        press = (float(event.mouse_prev_press_x - context.region.x), float(event.mouse_prev_press_y - context.region.y))
        self._begin(context, event, press)
        # Catch up with the pointer at once; the drag began a few pixels before this call.
        self._update(context, event)
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if is_ime_event(event):
            return {"PASS_THROUGH"}
        if self._lost_objects():
            # The others stay where they were dragged to.
            self._end(context)
            return {"FINISHED"}
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self.cancel(context)
            if self._sources:
                for obj in tuple(self._movers):
                    bpy.data.objects.remove(obj, do_unlink=True)
                for obj in self._sources:
                    obj.select_set(True)
                context.view_layer.objects.active = self._sources[0]
            return {"CANCELLED"}
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            self._end(context)
            return {"FINISHED"}
        if event.type in _NAVIGATION_EVENTS:
            return {"PASS_THROUGH"}
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE", "LEFT_CTRL", "RIGHT_CTRL"}:
            self._update(context, event)
        return {"RUNNING_MODAL"}

    def _update(self, context: bpy.types.Context, event: bpy.types.Event) -> None:
        delta = self._delta(context, event)
        moved = self._rect.moved(delta.x, delta.z)
        result = MoveSnap(moved, None, None) if event.ctrl else board_snap.snap_move(moved, self._field,
                                                                                     self._threshold)
        offset = Matrix.Translation((result.rect.left - self._rect.left, 0.0, result.rect.bottom - self._rect.bottom))
        for obj, matrix in self._start.items():
            obj.matrix_world = offset @ matrix
        self.guides = board_snap.move_guides(result, self._threshold * 1.5)
        self._publish(context, event, move_caption(result, free=event.ctrl, count=len(self._movers)),
                      _keys(free=event.ctrl, duplicate=True))


def stretch_caption(start: Rect, result: StretchSnap, sides: tuple[int, int], *, free: bool,
                    keep_ratio: bool, solids: bool = False, centred: bool = False) -> scene_hud.HudCaption:
    """The pointer caption of a board stretch: the stretched sides' percentages and why it stopped there.

    ``solids`` names a frame holding models or point clouds: a stretch keeps their depth, keeping the ratio
    scales it too. ``centred`` (Alt) keeps the centre instead of the opposite side.
    """
    rect = result.rect
    width, height = round(rect.width / start.width * 100), round(rect.height / start.height * 100)
    if keep_ratio:
        title = _T("Scale evenly") if solids else _T("Resize board")
        detail = f"{width}% · " + (_T("Depth scales too") if solids else _T("Keeps its ratio"))
    else:
        parts = []
        if sides[0]:
            parts.append(_T("{axis} {percent}%").format(axis=_T("width"), percent=width))
        if sides[1]:
            parts.append(_T("{axis} {percent}%").format(axis=_T("height"), percent=height))
        title = _T("Stretch · {parts}").format(parts=" · ".join(parts))
        detail = (_T("The centre stays put") if centred
                  else _T("Opposite side and depth stay") if solids else _T("The opposite side stays put"))
    if keep_ratio and centred:
        detail += " · " + _T("The centre stays put")
    if free:
        return scene_hud.HudCaption(title, _T("Ctrl: no snapping"), "neutral", detail)
    if result.targets and keep_ratio:
        axis, still, _kind = result.targets[0]
        snapped = SizeSnap(rect, still, "width" if axis == "x" else "height")
        return scene_hud.HudCaption(size_label(snapped), _T("Snap"), "accent", detail)
    if result.targets:
        return scene_hud.HudCaption(title, _T("Snap"), "accent", detail)
    return scene_hud.HudCaption(title, detail=detail, tone="neutral")


class BAS_OT_board_snap_stretch(_BoardDrag, bpy.types.Operator):
    """Stretch boards from a corner or an edge in board mode; the opposite side stays, edges snap to other boards"""
    bl_idname = "bas.board_snap_stretch"
    bl_label = "Stretch Boards"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    # -1 left / bottom, +1 right / top, 0 for the axis this handle does not stretch.
    sides: IntVectorProperty(size=2, default=(1, 0), min=-1, max=1, options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return board_frame_applies(context)

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        # The handle invokes on the press itself, whose "previous press" is an earlier click.
        self._begin(context, event, _region_point(event), frame=True)
        self._sides = (int(self.sides[0]), int(self.sides[1]))
        self._solids = frame_holds_solids(self._movers)
        self._back = frame_back(self._movers)
        stretch_state.set_dragging(True)
        self._update(context, event)
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if is_ime_event(event):
            return {"PASS_THROUGH"}
        if self._lost_objects():
            self._end(context)
            return {"FINISHED"}
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self.cancel(context)
            return {"CANCELLED"}
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            self._end(context)
            return {"FINISHED"}
        if event.type in _NAVIGATION_EVENTS:
            return {"PASS_THROUGH"}
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"} or event.type in _MODIFIER_KEYS:
            self._update(context, event)
        return {"RUNNING_MODAL"}

    def _end(self, context: bpy.types.Context) -> None:
        stretch_state.set_dragging(False)
        super()._end(context)

    def _update(self, context: bpy.types.Context, event: bpy.types.Event) -> None:
        delta = self._delta(context, event)
        start, sides = self._rect, self._sides
        # A corner scales evenly unless Shift frees it ("Free" swaps them); Shift keeps an edge's ratio.
        keep_ratio = keeps_ratio(sides, bool(event.shift), corners_even=stretch_state.corners_even())
        centred = bool(event.alt)
        minimum = self._threshold * 2.0
        rect = board_snap.stretched(start, sides, delta.x, delta.z, minimum, keep_ratio=keep_ratio, centred=centred)
        if event.ctrl:
            result = board_snap.StretchSnap(rect)
        elif keep_ratio:
            result = board_snap.snap_even(rect, start, sides, self._field.statics, self._threshold, minimum,
                                          centred=centred)
        elif centred:
            result = board_snap.StretchSnap(rect)
        else:
            result = board_snap.snap_stretch(rect, sides, self._field.statics, self._threshold, minimum)
        rect = result.rect
        # Map the selection's box onto the stretched one: every object keeps its place in the group. Along the
        # view a stretch keeps the depth; keeping the ratio scales it too, about the boxes' far side.
        fx, fz = rect.width / start.width, rect.height / start.height
        fy = fx if keep_ratio else 1.0
        frame = (Matrix.Translation((rect.left, self._back, rect.bottom)) @ Matrix.Diagonal((fx, fy, fz, 1.0))
                 @ Matrix.Translation((-start.left, -self._back, -start.bottom)))
        for obj, matrix in self._start.items():
            location, rotation, scale = matrix.decompose()
            # Each object stretches along its own axes by how much the frame lengthens them, so a turned model
            # never shears; upright boards' own X and Z run along the board plane's X and Z.
            linear = frame.to_3x3()
            axes = rotation.to_matrix()
            new_scale = Vector(tuple(scale[axis] * (linear @ axes.col[axis]).length for axis in range(3)))
            obj.matrix_world = Matrix.LocRotScale(frame @ location, rotation, new_scale)
        self.guides = (board_snap.size_guides(board_snap.SizeSnap(rect, result.targets[0][1],
                                                                  "width" if result.targets[0][0] == "x" else "height"),
                                              self._threshold * 1.5)
                       if keep_ratio and result.targets else
                       board_snap.stretch_guides(result, sides, self._threshold * 1.5))
        self._publish(context, event, stretch_caption(start, result, sides, free=event.ctrl, keep_ratio=keep_ratio,
                                                      solids=self._solids, centred=centred),
                      _stretch_keys(sides, shift=bool(event.shift), alt=centred, free=event.ctrl))


def _stretch_keys(sides: tuple[int, int], *, shift: bool, alt: bool, free: bool) -> tuple[scene_hud.HudKey, ...]:
    corner = all(sides)
    shift_label = _T("Stretch freely") if corner and stretch_state.corners_even() else _T("Keep ratio")
    return (scene_hud.HudKey(("Shift",), shift_label, active=shift),
            scene_hud.HudKey(("Alt",), _T("From the centre"), active=alt),
            scene_hud.HudKey(("Ctrl",), _T("Hold for no snapping"), active=free),
            scene_hud.HudKey(("Esc",), _T("Cancel")))


class BAS_OT_board_nudge(bpy.types.Operator):
    """Nudge boards in board mode by one screen pixel, ten with Shift"""
    bl_idname = "bas.board_nudge"
    bl_label = "Nudge Boards"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    direction: EnumProperty(items=(("LEFT", "Left", ""), ("RIGHT", "Right", ""), ("UP", "Up", ""),
                                   ("DOWN", "Down", "")), options={"HIDDEN", "SKIP_SAVE"}, translation_context=DEFAULT_TCTX)
    large: BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.area is not None and context.area.type == "VIEW_3D" and board_drag_applies(context)

    def execute(self, context: bpy.types.Context) -> set[str]:
        selected = tuple(context.selected_objects)
        rect = board_snap.union("selection", [board_rect(obj) for obj in selected])
        depth = Vector((rect.center_x, selected[0].matrix_world.translation.y, rect.center_z))
        step = world_per_pixel(context, depth) * context.preferences.system.ui_scale * (10.0 if self.large else 1.0)
        dx, dz = {"LEFT": (-step, 0.0), "RIGHT": (step, 0.0), "UP": (0.0, step), "DOWN": (0.0, -step)}[self.direction]
        for obj in _roots(selected):
            obj.matrix_world = Matrix.Translation((dx, 0.0, dz)) @ obj.matrix_world
        return {"FINISHED"}


classes = (BAS_OT_board_snap_move, BAS_OT_board_snap_stretch, BAS_OT_board_nudge)

register, unregister = bpy.utils.register_classes_factory(classes)
