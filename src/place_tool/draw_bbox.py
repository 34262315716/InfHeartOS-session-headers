"""Draw the place tool's overlay in the 3D view while a move, rotate or scale drag runs.

The dragged selection shows a faint box. A move also shows a contact ring where
the selection rests, a dashed guide along the surface normal while it follows
the surface, and the pointer's real hit on a board it stands in front of. Words
belong to the Studio (``utils/scene_hud.py``); only the opt-in pivot
coordinates still use ``blf``.
"""
from contextlib import contextmanager
from math import cos, pi, sin

import bpy
import blf
import gpu
from bpy_extras.view3d_utils import location_3d_to_region_2d as loc3d_2_r2d
from gpu_extras.batch import batch_for_shader
from gpu_extras.presets import draw_circle_2d
from mathutils import Vector

from ._runtime import ALIGN_OBJ, OVERLAP_OBJ, ALIGN_OBJS, SCENE_OBJS
from ..utils import get_pref
from .utils.obj_bbox import AlignObject

C_OBJECT_TYPE = {'MESH', 'CURVE', 'FONT', 'LATTICE', 'POINTCLOUD', 'GREASEPENCIL'}
_RING_SEGMENTS = 48
# Contact ring radius as a share of the footprint's longer side.
_RING_SHARE = 0.35
_BOX_ALPHA = 0.35
_FILL_ALPHA = 0.18
_DASH_PX = 5.0


def get_shader(type="3d"):
    shader_3d = gpu.shader.from_builtin('UNIFORM_COLOR')
    shader_2d = gpu.shader.from_builtin('UNIFORM_COLOR')
    shader_debug = gpu.shader.from_builtin('UNIFORM_COLOR')
    shader_tex = gpu.shader.from_builtin('IMAGE')

    if type == '3d':
        return shader_3d
    elif type == '2d':
        return shader_2d
    elif type == 'debug':
        return shader_debug
    elif type == 'tex':
        return shader_tex
    return None


def box_edges(points: list[Vector]) -> list[tuple[Vector, Vector]]:
    """The edges of a box from its 8 corners in its own axes, in any order."""
    edges = []
    for index, a in enumerate(points):
        for b in points[index + 1:]:
            if sum(1 for axis in range(3) if abs(a[axis] - b[axis]) > 1e-9) == 1:
                edges.append((a, b))
    return edges


def ring_points(center: Vector, normal: Vector, radius: float, segments: int = _RING_SEGMENTS) -> list[Vector]:
    """A circle of ``radius`` around ``center`` in the plane facing ``normal``."""
    normal = normal.normalized() if normal.length_squared > 1e-12 else Vector((0.0, 0.0, 1.0))
    tangent = normal.orthogonal().normalized()
    bitangent = normal.cross(tangent)
    step = 2.0 * pi / segments
    return [center + (tangent * cos(i * step) + bitangent * sin(i * step)) * radius for i in range(segments)]


def footprint_radius(points: list[Vector], normal: Vector) -> float:
    """The contact ring's radius for a selection whose world corners are ``points``."""
    normal = normal.normalized() if normal.length_squared > 1e-12 else Vector((0.0, 0.0, 1.0))
    tangent = normal.orthogonal().normalized()
    bitangent = normal.cross(tangent)
    extents = [max(p.dot(axis) for p in points) - min(p.dot(axis) for p in points) for axis in (tangent, bitangent)]
    return max(max(extents) * _RING_SHARE, 1e-3)


def dash_segments(a: Vector, b: Vector, dash: float = _DASH_PX) -> list[Vector]:
    """Screen-space dashes from ``a`` to ``b`` in LINES order."""
    delta = b - a
    length = delta.length
    if length < 1e-6:
        return []
    step = delta / length
    points = []
    position = 0.0
    while position < length:
        points.extend((a + step * position, a + step * min(length, position + dash)))
        position += dash * 2.0
    return points


def _projected(region, r3d, points):
    projected = [loc3d_2_r2d(region, r3d, point) for point in points]
    return None if any(point is None for point in projected) else projected


class _Pen:
    """Anti-aliased screen-space lines and flat fills for one draw call."""

    def __init__(self, region):
        self.lines = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
        self.lines.bind()
        self.lines.uniform_float("viewportSize", (region.width, region.height))
        self.fill = gpu.shader.from_builtin('UNIFORM_COLOR')

    def segments(self, points, color, width):
        if len(points) < 2:
            return
        self.lines.bind()
        self.lines.uniform_float("color", color)
        self.lines.uniform_float("lineWidth", width)
        batch_for_shader(self.lines, 'LINES', {"pos": [(p.x, p.y, 0.0) for p in points]}).draw(self.lines)

    def loop(self, points, color, width):
        self.segments([p for i, a in enumerate(points) for p in (a, points[(i + 1) % len(points)])], color, width)

    def disc(self, center, points, color):
        if len(points) < 3:
            return
        self.fill.bind()
        self.fill.uniform_float("color", color)
        tris = [p for i, a in enumerate(points) for p in (center, a, points[(i + 1) % len(points)])]
        batch_for_shader(self.fill, 'TRIS', {"pos": [(p.x, p.y) for p in tris]}).draw(self.fill)


def _selection_box(context):
    """World-space box edges and corners of what is being dragged, or None."""
    if len(context.selected_objects) == 1:
        active_name = ALIGN_OBJ.get('active_name')
        obj_A = SCENE_OBJS.get(active_name) if active_name else None
        if obj_A is None or context.object.type not in C_OBJECT_TYPE:
            return None
        local = obj_A.get_bbox_pts(is_local=True)
        edges = [(obj_A.mx @ a, obj_A.mx @ b) for a, b in box_edges(local)]
        return edges, [obj_A.mx @ p for p in local], obj_A
    points = ALIGN_OBJS.get('bbox_pts')
    if not points:
        return None
    return box_edges(list(points)), list(points), None


def draw_bbox_callback(op_self):
    """draw bbox on 3d view. 仅接收操作符实例；勿缓存 bpy.context(会悬空导致原生崩溃)。"""
    try:
        _draw_bbox(op_self)
    except ReferenceError:
        # An object the box measures was removed mid-drag; the drag ends on its next event.
        pass


def _draw_bbox(op_self):
    context = bpy.context
    if not context or not context.object:
        return
    region = getattr(context, 'region', None)
    sd = getattr(context, 'space_data', None)
    if region is None or sd is None:
        return
    r3d = getattr(sd, 'region_3d', None)
    if r3d is None:
        return

    overlap_name = OVERLAP_OBJ.get('obj_name')
    overlap_obj_a = SCENE_OBJS.get(overlap_name) if overlap_name else None

    pref_bbox = get_pref().bas_place_tool_prefs.bbox
    width = pref_bbox.width
    alert = bool(overlap_obj_a and pref_bbox.coll_alert)
    color = tuple(pref_bbox.color)

    if not context.selected_objects:
        return
    with wrap_bgl_restore(width):
        if len(context.selected_objects) == 1 and context.object.type not in C_OBJECT_TYPE:
            pt = context.object.matrix_world.translation
            point = loc3d_2_r2d(region, r3d, pt)
            if point is not None:
                draw_circle_2d(point, color, radius=20)
            return
        box = _selection_box(context)
        if box is None:
            return
        edges, corners, obj_A = box
        if overlap_obj_a is not None and alert:
            local = overlap_obj_a.get_bbox_pts(is_local=True)
            edges = edges + [(overlap_obj_a.mx @ a, overlap_obj_a.mx @ b) for a, b in box_edges(local)]
        pen = _Pen(region)
        flat = _projected(region, r3d, [p for edge in edges for p in edge])
        if flat is not None:
            box_color = tuple(pref_bbox.color_alert) if alert else (*color[:3], color[3] * _BOX_ALPHA)
            pen.segments(flat, box_color, max(1.0, width * .6))
        contact = op_self.contact
        if contact is not None:
            _draw_contact(pen, region, r3d, op_self, contact, corners, color, width)
        if obj_A is not None:
            draw_debug(obj_A, context)


def _draw_contact(pen, region, r3d, op_self, contact, corners, color, width):
    """The ring where the selection rests and the guides that explain its pose.

    While a plain drag slides, the ring is a neutral shadow on the first surface
    below, joined to the selection by a dashed drop line when it floats.
    """
    normal = op_self.contact_normal
    ring = _projected(region, r3d, ring_points(contact, normal, footprint_radius(corners, normal)))
    center = loc3d_2_r2d(region, r3d, contact)
    if ring is None or center is None:
        return
    if op_self.contact_shadow:
        pen.disc(center, ring, (1.0, 1.0, 1.0, _FILL_ALPHA * .5))
        pen.loop(ring, (1.0, 1.0, 1.0, .6), max(1.0, width * .75))
        if op_self.drop_from is not None:
            top = loc3d_2_r2d(region, r3d, op_self.drop_from)
            if top is not None:
                pen.segments(dash_segments(top, center), (1.0, 1.0, 1.0, .7), 1.2)
        return
    pen.disc(center, ring, (*color[:3], _FILL_ALPHA))
    pen.loop(ring, (*color[:3], .95), width)
    if op_self.follows:
        tip = loc3d_2_r2d(region, r3d, contact + normal.normalized() * footprint_radius(corners, normal) * 1.6)
        if tip is not None:
            pen.segments(dash_segments(center, tip), (*color[:3], .9), 1.5)
    hit = op_self.pointer_hit
    if hit is not None:
        # Standing in front of a board: show where the pointer really is on it.
        point = loc3d_2_r2d(region, r3d, hit)
        if point is not None:
            pen.loop(ring_points(Vector((point.x, point.y, 0.0)), Vector((0.0, 0.0, 1.0)), 4.0, 16),
                     (*color[:3], .95), 1.5)
            pen.segments(dash_segments(point, center), (*color[:3], .8), 1.2)


@contextmanager
def wrap_bgl_restore(width):
    ori_blend = gpu.state.blend_get()
    try:
        gpu.state.blend_set('ALPHA')
        gpu.state.line_width_set(width)
        gpu.state.point_size_set(8)

        yield  # do the work
    finally:
        gpu.state.blend_set(ori_blend)
        gpu.state.line_width_set(1)
        gpu.state.point_size_set(5)


def draw_debug(obj_A: AlignObject, context):
    # Pivot coordinates are a developer aid with their own switch, never part of development mode.
    if not get_pref().bas_place_tool_debug_overlay:
        return

    region = context.region
    r3d = context.space_data.region_3d

    shader_debug = get_shader('debug')

    shader_debug.bind()
    shader_debug.uniform_float("color", (0, 1, 0, 1))

    pt_3d = obj_A.get_neg_z_center(is_local=False)
    pt1_3d = obj_A.get_bbox_center(is_local=False)

    pt = loc3d_2_r2d(region, r3d, pt_3d)
    pt1 = loc3d_2_r2d(region, r3d, pt1_3d)
    if pt is None or pt1 is None:
        return

    batch = batch_for_shader(shader_debug, 'POINTS', {"pos": [pt, pt1]})
    batch.draw(shader_debug)

    font_id = 0
    if bpy.app.version >= (3, 4, 0):
        blf.size(font_id, 20)
    else:
        blf.size(font_id, 20, 72)
    blf.color(font_id, 1, 1, 1, 1)
    blf.position(font_id, pt.x + 20, pt.y, 0)
    blf.draw(font_id, f'bottom:{pt_3d.x:.2f}, {pt_3d.y:.2f}, {pt_3d.z:.2f}')
    blf.position(font_id, pt1.x + 20, pt1.y, 0)
    blf.draw(font_id, f'center:{pt1_3d.x:.2f}, {pt1_3d.y:.2f}, {pt1_3d.z:.2f}')

    shader_debug.bind()
    shader_debug.uniform_float("color", (0, 1, 0, 1))

    if ALIGN_OBJS['bbox_pts']:
        pts = [loc3d_2_r2d(region, r3d, pt) for pt in ALIGN_OBJS['bbox_pts']]

        batch = batch_for_shader(shader_debug, 'POINTS', {"pos": pts})
        batch.draw(shader_debug)
