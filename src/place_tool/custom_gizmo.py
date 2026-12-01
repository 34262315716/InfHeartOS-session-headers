from collections.abc import Sequence
from contextlib import contextmanager

import bpy
import gpu
import numpy as np
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Matrix, Vector

from .gizmo_shapes import SHAPES
from ..utils.corner_handle import (draw_box_outline, draw_corner_square, draw_edge_bar, draw_face_dot,
                                   draw_raise_arrow, raise_arrow_hit, world_per_pixel)
from ..utils.handle_layout import stretch_hit

# Hover slack around the projected shape, in unscaled pixels (Blender's GPU
# select picks within a few pixels of the cursor as well).
_HIT_SLACK_PX = 3.0
_MIN_W = 1e-6
_MIN_AREA = 1e-9


@contextmanager
def wrap_gpu_state():
    try:
        gpu.state.blend_set("ALPHA")
        yield
    finally:
        gpu.state.blend_set("NONE")


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


class ShapeHitTest:
    """CPU hover test for a TRIS custom shape.

    Blender hover-tests a gizmo that defines ``draw_select`` with GPU select on
    every mouse move; each ``gpu.select.load_id`` reads the depth buffer back,
    stalling until all queued GPU work (the Studio UI included) finishes. A
    gizmo with ``test_select`` and no ``draw_select`` is tested on the CPU.
    """

    def __init__(self, verts: Sequence[Sequence[float]]) -> None:
        points = np.asarray(verts, dtype=np.float64)
        self._points = np.hstack((points, np.ones((len(points), 1))))

    def hit(self, matrix: Matrix, width: int, height: int, location: Sequence[int], slack: float) -> bool:
        clip = self._points @ np.array(matrix, dtype=np.float64).T
        w = clip[:, 3]
        front = w > _MIN_W
        xy = clip[:, :2] / np.where(front, w, 1.0)[:, None]
        xy = (xy * 0.5 + 0.5) * (width, height)
        tris = xy.reshape(-1, 3, 2)[front.reshape(-1, 3).all(axis=1)]
        if not len(tris):
            return False
        point = np.array((float(location[0]), float(location[1])))
        low = tris.min(axis=(0, 1)) - slack
        high = tris.max(axis=(0, 1)) + slack
        if (point < low).any() or (point > high).any():
            return False

        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        solid = np.abs(_cross(b - a, c - a)) > _MIN_AREA
        d1 = _cross(b - a, point - a)
        d2 = _cross(c - b, point - b)
        d3 = _cross(a - c, point - c)
        inside = ((d1 >= 0) & (d2 >= 0) & (d3 >= 0)) | ((d1 <= 0) & (d2 <= 0) & (d3 <= 0))
        if (inside & solid).any():
            return True

        # Edge-on or thin parts: accept the cursor within ``slack`` of an edge.
        starts = tris.reshape(-1, 2)
        ends = np.roll(tris, -1, axis=1).reshape(-1, 2)
        edges = ends - starts
        t = ((point - starts) * edges).sum(axis=1) / np.maximum((edges * edges).sum(axis=1), _MIN_AREA)
        nearest = starts + edges * np.clip(t, 0.0, 1.0)[:, None]
        return bool((((point - nearest) ** 2).sum(axis=1) <= slack * slack).any())


_HIT_TESTS = {name: ShapeHitTest(verts) for name, verts in SHAPES.items()}


def _shape_part_at(gizmo: bpy.types.Gizmo, context: bpy.types.Context, shape: str, location: Sequence[int]) -> int:
    region = context.region
    rv3d = context.region_data
    if region is None or rv3d is None:
        return -1
    matrix = rv3d.perspective_matrix @ gizmo.matrix_world
    slack = _HIT_SLACK_PX * context.preferences.system.ui_scale
    return 0 if _HIT_TESTS[shape].hit(matrix, region.width, region.height, location, slack) else -1


class BAS_GT_raise_arrow(bpy.types.Gizmo):
    """The raise handle: a filled arrow facing the view, from ``matrix_basis``'s translation along its Z axis.

    The gizmo group turns Z onto the selection's up axis, so after Alt+click
    picks another axis the arrow stands on that face. It is as thick as the
    rotate ring's band and as wide at its head as the scale square
    (``utils/handle_layout.py``), in the same colour and alpha.
    """
    bl_idname = "BAS_GT_raise_arrow"

    def _up(self) -> Vector:
        return self.matrix_basis.to_3x3() @ Vector((0.0, 0.0, 1.0))

    def draw(self, context):
        draw_raise_arrow(context, self.matrix_basis.translation, up=self._up(), highlight=self.is_highlight,
                         alpha=self.alpha)

    def test_select(self, context: bpy.types.Context, location: Sequence[int]) -> int:
        return 0 if raise_arrow_hit(context, self.matrix_basis.translation, location, self._up()) else -1


class BAS_GT_stretch_handle(bpy.types.Gizmo):
    """A stretch handle on the selection's box: a corner square, an edge bar or a face dot, facing the view.

    The gizmo group sets ``kind`` ("corner", "edge", "face"), ``sides`` (the
    box sides it sits on) and ``along`` (an edge's world direction); the
    target operator reads ``sides`` when the drag starts.
    """
    bl_idname = "BAS_GT_stretch_handle"
    kind = "corner"
    along = None

    def draw(self, context):
        center = self.matrix_basis.translation
        unit = world_per_pixel(context, center) * context.preferences.system.ui_scale
        if unit <= 0.0 or context.region_data is None:
            return
        rotation = context.region_data.view_rotation
        right, up = rotation @ Vector((1.0, 0.0, 0.0)), rotation @ Vector((0.0, 1.0, 0.0))
        if self.kind == "edge" and self.along is not None:
            draw_edge_bar(context, center, self.along, highlight=self.is_highlight)
        elif self.kind == "face":
            draw_face_dot(center, right, up, unit, highlight=self.is_highlight)
        else:
            draw_corner_square(center, right, up, unit * 7.0 / 8.0, highlight=self.is_highlight)

    def test_select(self, context: bpy.types.Context, location: Sequence[int]) -> int:
        region, rv3d = context.region, context.region_data
        center = location_3d_to_region_2d(region, rv3d, self.matrix_basis.translation) if rv3d is not None else None
        if center is None:
            return -1
        direction = (1.0, 0.0)
        if self.kind == "edge" and self.along is not None:
            ahead = location_3d_to_region_2d(region, rv3d, self.matrix_basis.translation + self.along.normalized()
                                             * world_per_pixel(context, self.matrix_basis.translation) * 10.0)
            if ahead is not None:
                direction = (ahead.x - center.x, ahead.y - center.y)
        hit = stretch_hit(self.kind, (center.x, center.y), direction, (float(location[0]), float(location[1])),
                          context.preferences.system.ui_scale)
        return 0 if hit else -1


class BAS_GT_box_outline(bpy.types.Gizmo):
    """The selection's box: the gizmo group sets ``corners`` and ``faces_seen`` each redraw; never selectable."""
    bl_idname = "BAS_GT_box_outline"
    corners = ()
    faces_seen = {}
    strong = False

    def draw(self, context):
        draw_box_outline(context, self.corners, self.faces_seen, strong=self.strong)

    def test_select(self, context: bpy.types.Context, location: Sequence[int]) -> int:
        return -1


class BAS_GT_custom_rotate_z_3d(bpy.types.Gizmo):
    bl_idname = "BAS_GT_custom_rotate_z_3d"

    def ensure_gizmo(self):
        if not hasattr(self, "custom_shape"):
            self.custom_shape = self.new_custom_shape("TRIS", SHAPES["gz_shape_ROTATE"])

    def draw(self, context):
        with wrap_gpu_state():
            self.ensure_gizmo()
            self.draw_custom_shape(self.custom_shape)

    def test_select(self, context: bpy.types.Context, location: Sequence[int]) -> int:
        return _shape_part_at(self, context, "gz_shape_ROTATE", location)

    def setup(self):
        self.ensure_gizmo()


classes = (
    BAS_GT_raise_arrow,
    BAS_GT_stretch_handle,
    BAS_GT_box_outline,
    BAS_GT_custom_rotate_z_3d,
)

register, unregister = bpy.utils.register_classes_factory(classes)
