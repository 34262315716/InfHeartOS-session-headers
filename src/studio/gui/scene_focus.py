"""Queued, reversible viewport framing. Scene objects are never transformed."""
from __future__ import annotations

from dataclasses import dataclass, replace
from contextlib import contextmanager
from math import isfinite
import threading
from time import monotonic
from typing import TYPE_CHECKING

from .scene_focus_geometry import (add, sub, scale, dot, rotate, slerp,
                                  board_frame, common_board_frame, fit_points)
from .scene_focus_navigation import explicit_projection_event, interrupts_focus

if TYPE_CHECKING:
    from bpy.types import Context, Event, RegionView3D, SpaceView3D
    from ..panels.app import AIStudio


@dataclass(frozen=True)
class ViewState:
    rotation: tuple
    location: tuple
    distance: float
    perspective: str
    camera_zoom: float = 0.0
    camera_offset: tuple = (0.0, 0.0)
    lens: float = 50.0
    lock_rotation: bool = False
    axis_aligned: bool = False

    @classmethod
    def read(cls, view: RegionView3D, space: SpaceView3D | None = None) -> ViewState:
        return cls(tuple(view.view_rotation), tuple(view.view_location), float(view.view_distance),
                   str(view.view_perspective), float(view.view_camera_zoom),
                   tuple(view.view_camera_offset), float(space.lens) if space is not None else 50.0,
                   bool(view.lock_rotation), bool(view.is_orthographic_side_view))


def _pointer(value):
    return int(value.as_pointer()) if value is not None else 0


def _identity(context):
    space = context.space_data
    view = getattr(context, "region_data", None) or space.region_3d
    return (str(getattr(getattr(context, "blend_data", None), "filepath", "")),
            *(_pointer(getattr(context, name, None)) for name in ("window", "scene", "view_layer", "area", "region")),
            _pointer(space), _pointer(view), _pointer(getattr(space, "camera", None)))


def _view(context):
    return getattr(context, "region_data", None) or context.space_data.region_3d


@contextmanager
def _host_context(context):
    """TIMER may originate in another editor; geometry needs the source host."""
    import bpy
    with bpy.context.temp_override(window=context.window, area=context.area, region=context.region):
        yield bpy.context


def _same_view(a: ViewState, b: ViewState) -> bool:
    return (a.perspective == b.perspective and abs(abs(dot(a.rotation, b.rotation))-1) < 1e-5
            and all(abs(x-y) <= max(1e-5, abs(x)*1e-6) for x,y in zip(a.location,b.location))
            and abs(a.distance-b.distance) <= max(1e-5, abs(a.distance)*1e-6)
            and abs(a.camera_zoom-b.camera_zoom) < 1e-4
            and all(abs(x-y) < 1e-5 for x,y in zip(a.camera_offset,b.camera_offset))
            and abs(a.lens-b.lens) < 1e-5 and a.lock_rotation == b.lock_rotation
            and a.axis_aligned == b.axis_aligned)


def _read_view(context: Context) -> ViewState:
    return ViewState.read(_view(context), context.space_data)


@dataclass(frozen=True)
class FocusBookmark:
    identity: tuple
    view: ViewState
    temporary_orthographic: bool = False


@dataclass
class TemporaryOrthographic:
    identity: tuple
    expected: ViewState


@dataclass(frozen=True)
class FocusRequest:
    identity: tuple
    before: ViewState
    objects: tuple = ()
    active_pointer: int = 0
    keep_direction: bool = False
    restore: ViewState | None = None
    record_history: bool = True
    bookmark: FocusBookmark | None = None

    @property
    def key(self) -> tuple:
        return (self.identity, tuple(sorted(pointer for _obj, pointer in self.objects)),
                self.active_pointer, self.keep_direction)


@dataclass
class FocusAnimation:
    identity: tuple
    start: ViewState
    target: ViewState
    expected: ViewState
    started: float
    viewport_size: tuple
    restoring: bool = False
    key: tuple = ()
    source: FocusBookmark | None = None


def _safe_area(app, context):
    from .window_bounds import get_scene_content_rect
    from .os_header_layout import os_header_layout
    safe = get_scene_content_rect(app)
    header = getattr(app, "_os_header_rect", None) or os_header_layout(safe, app.screen_scale)["row"]
    x1, y1, x2, y2 = safe.x_min, max(safe.y_min, header[1]+header[3]), safe.x_max, safe.y_max
    # Published panel bounds can be more conservative than the prediction
    # during entrance animation. Never frame underneath either representation.
    if not getattr(app, "scene_mode", False):
        for owner, attribute, left in (("studio_shell", "win_rect", True),
                                       ("history_panel", "window_rect", False),
                                       ("sidebar_panel", "win_rect", False)):
            panel = getattr(app, owner, None)
            bounds = getattr(panel, attribute, None)
            if bounds and getattr(panel, "visible", True) and bounds[2] > 0 and bounds[3] > 0:
                if left:
                    x1 = max(x1, bounds[0] + bounds[2])
                else:
                    x2 = min(x2, bounds[0])
    screen_w, screen_h = float(app.screen_width), float(app.screen_height)
    width, height = context.region.width, context.region.height
    if min(screen_w, screen_h, width, height, x2-x1, y2-y1) <= 0:
        raise ValueError("No visible focus area")
    # ImGui coordinates and Blender pixels may use different UI scaling.
    return (x1*width/screen_w, y1*height/screen_h, x2*width/screen_w, y2*height/screen_h)


def _world_point(matrix, point):
    values = tuple(float(v) for v in point)
    return tuple(sum(float(matrix[row][col])*values[col] for col in range(3)) + float(matrix[row][3])
                 for row in range(3))


def _visible(obj, context):
    return bool(obj.visible_get(view_layer=context.view_layer))


def _is_board(obj):
    from ...utils.canvas_type import CANVAS_TYPE_NONE, get_canvas_type
    return get_canvas_type(obj) != CANVAS_TYPE_NONE


def _object_points(obj, depsgraph):
    evaluated = obj.evaluated_get(depsgraph)
    bbox = tuple(tuple(point) for point in getattr(evaluated, "bound_box", ()))
    if not bbox or all(point == (-1.0, -1.0, -1.0) for point in bbox):
        return (_world_point(evaluated.matrix_world, (0,0,0)),)
    return tuple(_world_point(evaluated.matrix_world, point) for point in bbox)


def _board_geometry(obj, depsgraph):
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.data
    if getattr(evaluated, "type", "") != "MESH":
        return None
    points = tuple(_world_point(evaluated.matrix_world, vertex.co) for vertex in mesh.vertices)
    layer = mesh.uv_layers.get("UVMap") or mesh.uv_layers.active
    if layer is None:
        return None
    mesh.calc_loop_triangles()
    triangles = tuple(tuple((points[mesh.loops[index].vertex_index], tuple(layer.data[index].uv))
                            for index in triangle.loops) for triangle in mesh.loop_triangles)
    return board_frame(points, triangles)


def _collect_geometry(context, request):
    depsgraph = context.evaluated_depsgraph_get()
    chosen = []
    for obj, pointer in request.objects:
        if _pointer(obj) != pointer or obj.name not in context.scene.objects:
            raise ValueError("The focus selection is no longer available")
        chosen.append(obj)
    points, seen, instances = [], set(), set()
    frames, board_only = [], bool(chosen)
    active_index = 0
    for index, root in enumerate(chosen):
        if _pointer(root) == request.active_pointer:
            active_index = index
        is_board = _is_board(root)
        board_only = board_only and is_board
        frames.append(_board_geometry(root, depsgraph) if is_board else None)
        hierarchy = not is_board and root.type in {"EMPTY", "ARMATURE", "MESH", "CURVE", "SURFACE", "META", "FONT"}
        members = (root, *tuple(getattr(root, "children_recursive", ()))) if hierarchy else (root,)
        if not any(_visible(obj, context) for obj in members):
            raise ValueError("The focus selection is no longer visible")
        root_points = []
        for obj in members:
            ptr = _pointer(obj)
            if ptr in seen or not _visible(obj, context):
                continue
            seen.add(ptr)
            if getattr(obj, "instance_collection", None) is not None:
                instances.add(ptr)
            if obj.type != "EMPTY":
                root_points.extend(_object_points(obj, depsgraph))
        if not root_points and root.type == "EMPTY" and not getattr(root, "instance_collection", None):
            root_points.append(_world_point(root.matrix_world, (0,0,0)))
        points.extend(root_points)
    if instances:
        for instance in depsgraph.object_instances:
            parent = getattr(instance, "parent", None)
            parent = getattr(parent, "original", parent)
            if not instance.is_instance or _pointer(parent) not in instances:
                continue
            if not getattr(instance, "show_self", True):
                continue
            bbox = tuple(getattr(instance.object, "bound_box", ()))
            if bbox:
                points.extend(_world_point(instance.matrix_world, corner) for corner in bbox)
    if not points:
        points = [_world_point(obj.matrix_world, (0,0,0)) for obj in chosen]
    return points, common_board_frame(frames, active_index) if board_only else None


def _apply(view: RegionView3D, state: ViewState, *, camera: bool = False,
           space: SpaceView3D | None = None) -> None:
    # Leaving CAMERA before assigning a user-view pose prevents lock-camera-to-
    # view from steering the render camera. We never invoke a navigation op.
    view.view_perspective = state.perspective if state.perspective != "CAMERA" else "PERSP"
    # True snaps to the nearest axis. Apply metadata first, then the exact
    # snapshot quaternion, including old RNA states with a stale axis flag.
    view.is_orthographic_side_view = state.axis_aligned if camera else False
    view.view_rotation = state.rotation
    view.view_location = state.location
    view.view_distance = state.distance
    view.lock_rotation = state.lock_rotation
    if space is not None:
        space.lens = state.lens
    if camera:
        view.view_camera_zoom = state.camera_zoom
        view.view_camera_offset = state.camera_offset
        view.view_perspective = state.perspective
    view.update()


def _projection(context, perspective):
    view = _view(context)
    matrix = view.window_matrix
    x, y = abs(float(matrix[0][0])), abs(float(matrix[1][1]))
    if min(x, y) < 1e-12:
        raise ValueError("Cannot calculate the viewport projection")
    if perspective == "ORTHO":
        distance = max(float(view.view_distance), 1e-6)
        return (2.0 / x / distance, 2.0 / y / distance)
    return x, y


class SceneFocusController:
    DURATION = .2
    HISTORY_LIMIT = 12

    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self._pending = None
        self._animation = None
        self._history: list[FocusBookmark] = []
        self._temporary: TemporaryOrthographic | None = None
        self._closed = False

    @property
    def is_animating(self) -> bool:
        return self._pending is not None or self._animation is not None

    @property
    def can_restore(self) -> bool:
        if self._closed or not self._history:
            return False
        try:
            return self.app.context.mode == "OBJECT" and _identity(self.app.context) == self._history[-1].identity
        except (AttributeError, ReferenceError, RuntimeError):
            return False

    @property
    def history_depth(self) -> int:
        return len(self._history) if self.can_restore else 0

    @property
    def temporary_orthographic(self) -> bool:
        return self._temporary is not None

    def _report(self, message):
        from ...i18n import _T
        notify = getattr(self.app, "push_error_message", None)
        if callable(notify):
            notify(_T(message))

    def request_focus(self, *, keep_direction: bool = False) -> bool:
        if self._closed:
            return False
        try:
            context = self.app.context
            if context.mode != "OBJECT":
                self._report("Return to Object Mode before focusing")
                return False
            objects = tuple(context.selected_objects)
            if not objects:
                self._report("Select an object to focus")
                return False
            request = FocusRequest(_identity(context), _read_view(context),
                tuple((obj, _pointer(obj)) for obj in objects), _pointer(getattr(context, "object", None)),
                bool(keep_direction))
            pending = self._pending
            if pending is not None and pending.restore is None and _same_view(pending.before, request.before):
                if pending.key == request.key:
                    return True
                request = replace(request, record_history=pending.record_history, bookmark=pending.bookmark)
            animation = self._animation
            if animation is not None and _same_view(request.before, animation.expected):
                if animation.restoring:
                    request = replace(request, bookmark=animation.source)
                else:
                    if animation.key == request.key:
                        return True
                    # Changing the target during one transition keeps its original
                    # return point, instead of recording an unseen intermediate pose.
                    request = replace(request, record_history=False)
            self._pending = request
            self._animation = None
            return True
        except (AttributeError, ReferenceError, RuntimeError, ValueError):
            self._report("The focus selection is no longer available")
            return False

    def request_restore(self) -> bool:
        if not self.can_restore:
            return False
        if (self._pending is not None and self._pending.restore is not None
                or self._animation is not None and self._animation.restoring):
            return True
        context = self.app.context
        self._pending = FocusRequest(_identity(context), _read_view(context), restore=self._history[-1].view)
        self._animation = None
        return True

    def cancel(self) -> None:
        self._pending = self._animation = None

    def close(self) -> None:
        self.cancel()
        self._history.clear()
        self._temporary = None
        self._closed = True
        self.app = None

    def observe_event(self, context: Context, event: Event, *, ui_blocked: bool = False) -> None:
        """Yield to native input; only an observed rotation exits temporary ortho."""
        if self._closed or ui_blocked:
            return
        explicit = self._temporary is not None and explicit_projection_event(context, event)
        if explicit:
            self._temporary = None
        if explicit or interrupts_focus(event):
            self.cancel()

    def _observe_navigation(self, context: Context) -> None:
        temporary = self._temporary
        if temporary is None:
            return
        current = _read_view(context)
        if (_identity(context) != temporary.identity or current.perspective != "ORTHO"
                or current.axis_aligned or current.lock_rotation != temporary.expected.lock_rotation):
            # Explicit projection / native axis-gizmo choices own their mode.
            self._temporary = None
            return
        # RNA stores float32 quaternions: dot(q, q) can differ from one even
        # while stationary. Compare components and accept q/-q equivalence.
        delta = min(sum((a - b) ** 2 for a, b in zip(current.rotation, temporary.expected.rotation)),
                    sum((a + b) ** 2 for a, b in zip(current.rotation, temporary.expected.rotation)))
        if delta <= 1e-12:
            # Keep the orientation baseline so tiny orbit increments accumulate;
            # a pan or zoom updates the remaining state without changing it.
            temporary.expected = replace(current, rotation=temporary.expected.rotation)
            return
        self._temporary = None
        view = _view(context)
        old_y = abs(float(view.window_matrix[1][1]))
        if not isfinite(old_y) or old_y < 1e-12:
            return
        try:
            view.view_perspective = "PERSP"
            view.update()
            # Match the ortho plane's visible height at the existing orbit
            # center, preserving pan/zoom and avoiding a scale jump.
            distance = abs(float(view.window_matrix[1][1])) / old_y
            if not isfinite(distance) or distance <= 0:
                raise ValueError("Invalid perspective distance")
            view.view_distance = max(1e-6, distance)
            view.update()
            context.area.tag_redraw()
        except (AttributeError, ReferenceError, RuntimeError, ValueError, TypeError):
            _apply(view, current, camera=True, space=context.space_data)

    def _start(self, context: Context, request: FocusRequest) -> None:
        view, before = _view(context), request.before
        source = FocusBookmark(request.identity, before,
                               self._temporary is not None and self._temporary.identity == request.identity)
        if request.restore is not None:
            target = request.restore
            start = before
            self._temporary = None
            _apply(view, replace(start, perspective=target.perspective if target.perspective != "CAMERA" else "PERSP",
                                 lens=target.lens), space=context.space_data)
        else:
            was_temporary = self._temporary is not None and self._temporary.identity == request.identity
            points, board = _collect_geometry(context, request)
            perspective = "ORTHO" if board is not None and not request.keep_direction else before.perspective
            if perspective == "CAMERA":
                perspective = "PERSP"
            start = before
            if before.perspective == "CAMERA":
                inverse = view.view_matrix.inverted()
                rotation = tuple(inverse.to_quaternion())
                position = tuple(inverse.translation)
                start = replace(before, rotation=rotation,
                                location=sub(position, scale(rotate(rotation, (0,0,1)), before.distance)))
            rotation = board.rotation if board is not None and not request.keep_direction else start.rotation
            _apply(view, replace(start, perspective=perspective), space=context.space_data)
            fit = fit_points(points, rotation, perspective, (context.region.width, context.region.height),
                             _safe_area(self.app, context), _projection(context, perspective),
                             near=float(context.space_data.clip_start))
            if perspective == "PERSP":
                back = rotate(rotation, (0,0,1))
                farthest = max(fit.distance-dot(sub(point, fit.location), back) for point in points)
                if farthest >= float(context.space_data.clip_end) * .99:
                    raise ValueError("Selection exceeds the viewport clipping range")
            target = replace(start, rotation=rotation, location=fit.location, distance=fit.distance,
                             perspective=perspective, axis_aligned=False)
            if _same_view(before, target):
                _apply(view, before, camera=True, space=context.space_data)
                return
            if request.record_history:
                self._history.append(request.bookmark or source)
                del self._history[:-self.HISTORY_LIMIT]
            temporary = perspective == "ORTHO" and (was_temporary or before.perspective in {"PERSP", "CAMERA"})
            self._temporary = TemporaryOrthographic(request.identity, _read_view(context)) if temporary else None
        self._animation = FocusAnimation(request.identity, _read_view(context), target, _read_view(context),
                                          monotonic(), (context.region.width, context.region.height),
                                          request.restore is not None, request.key, source)

    def _start_in_host(self, context: Context, request: FocusRequest) -> bool:
        with _host_context(context) as live:
            # FakeContext's cached Scene may outlive a scene switch. Recheck
            # the actual host before projection setup or a rollback can write.
            if _identity(live) != request.identity or live.mode != "OBJECT":
                return False
            self._start(live, request)
        return True

    def tick(self, context: Context) -> None:
        if self._closed:
            return
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Viewport focus must run on Blender's main thread")
        try:
            identity = _identity(context)
            if self._history and identity != self._history[-1].identity:
                self._history.clear()
                self._temporary = None
            if context.mode != "OBJECT":
                self.cancel()
                self._temporary = None
                return
            request, self._pending = self._pending, None
            if request is not None:
                if identity != request.identity or context.mode != "OBJECT" or not _same_view(_read_view(context), request.before):
                    self.cancel()
                    self._observe_navigation(context)
                    return
                try:
                    if not self._start_in_host(context, request):
                        self.cancel()
                        self._history.clear()
                        self._temporary = None
                        return
                except (AttributeError, ReferenceError, RuntimeError, ValueError, TypeError) as exc:
                    # Projection setup may have left CAMERA or ORTHO. Roll back
                    # only the view in this same host; no object state was touched.
                    _apply(_view(context), request.before, camera=True, space=context.space_data)
                    self.cancel()
                    allowed = {"The focus selection is no longer available", "The focus selection is no longer visible",
                               "No visible focus area", "Selection exceeds the viewport clipping range"}
                    self._report(str(exc) if str(exc) in allowed else "Could not focus this selection")
                    return
            animation = self._animation
            if animation is None:
                self._observe_navigation(context)
                return
            if (identity != animation.identity or context.mode != "OBJECT"
                    or (context.region.width, context.region.height) != animation.viewport_size
                    or not _same_view(_read_view(context), animation.expected)):
                self.cancel()
                self._observe_navigation(context)
                return
            t = max(0.0, min(1.0, (monotonic()-animation.started) / self.DURATION))
            eased = t*t*(3-2*t)
            state = replace(animation.target,
                            rotation=slerp(animation.start.rotation, animation.target.rotation, eased),
                            location=add(scale(animation.start.location, 1-eased), scale(animation.target.location, eased)),
                            distance=animation.start.distance*(1-eased) + animation.target.distance*eased)
            _apply(_view(context), state, camera=t >= 1.0, space=context.space_data)
            animation.expected = _read_view(context)
            if self._temporary is not None:
                self._temporary.expected = animation.expected
            context.area.tag_redraw()
            if t >= 1.0:
                self._animation = None
                if animation.restoring:
                    bookmark = self._history.pop()
                    self._temporary = (TemporaryOrthographic(identity, animation.expected)
                                       if bookmark.temporary_orthographic else None)
        except (AttributeError, ReferenceError, RuntimeError, ValueError, TypeError):
            self.cancel()
            self._history.clear()
            self._temporary = None
            self._report("The focus viewport is no longer available")
