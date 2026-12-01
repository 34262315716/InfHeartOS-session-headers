"""视口拾取：深度 + 射线。

A pick lets locked (unselectable) objects through to what lies behind them, as
Blender's own click selection does: a press on a locked plane reaches the model
behind it, or empty space.
"""
from __future__ import annotations

import bpy
from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d

from ..utils.move_event import _resolve_view3d_at_event, _view3d_window_region_mouse, ray_cast
from ..utils.point_pick import nearer_than_ray, pick_point, point_objects
from .utils.depth_hit import mouse_hits_geometry_depth

# Locked objects a pick may pass through before it gives up.
_PASSES = 16
# How far past a skipped hit the next ray starts, so it does not hit the same face again.
_STEP = 1e-4


def selectable(obj: bpy.types.Object) -> bool:
    """Whether a click may select ``obj``: visible, and neither it nor any of its collections disables selection."""
    return (not obj.hide_select and obj.visible_get()
            and not any(collection.hide_select for collection in obj.users_collection))


def pick_object_under_cursor(context: bpy.types.Context, event: bpy.types.Event):
    """The first selectable object under the pointer, or None."""
    return sweep_under_cursor(context, event)[1]


def sweep_under_cursor(context: bpy.types.Context, event: bpy.types.Event):
    """The first object the pointer's ray hits and the first selectable one along it (either may be None).

    The first hit names a locked object in front (the lock hint and the right-click unlock);
    the selectable one is what a press picks.
    """
    region, mouse_pos, rv3d = _resolve_view3d_at_event(context, event)
    if region is None or rv3d is None:
        return None, None
    origin = region_2d_to_origin_3d(region, rv3d, mouse_pos)
    direction = region_2d_to_vector_3d(region, rv3d, mouse_pos)
    depsgraph = context.view_layer.depsgraph
    start = origin.copy()
    # The scene ray never hits point clouds or Grease Pencil strokes: the nearest point of any of them (for
    # ``first``) and of a selectable one join the ray's hits by distance.
    visible = point_objects(context)
    any_point = pick_point(context, region, rv3d, tuple(mouse_pos), visible)
    point = (any_point if any_point is None or selectable(any_point.obj)
             else pick_point(context, region, rv3d, tuple(mouse_pos), [obj for obj in visible if selectable(obj)]))
    first = None

    def nearer(hit, location) -> bool:
        return nearer_than_ray(hit, location is not None, location, start, direction)

    for _attempt in range(_PASSES):
        hit, location, _normal, _index, obj, _matrix = context.scene.ray_cast(depsgraph, origin, direction)
        ray_location = location if hit and obj is not None else None
        if first is None and nearer(any_point, ray_location):
            first = any_point.obj
        if nearer(point, ray_location):
            return first or point.obj, point.obj
        if ray_location is None:
            return first, None
        candidate = context.view_layer.objects.get(obj.name)
        if first is None:
            first = candidate
        if candidate is not None and selectable(candidate):
            return first, candidate
        origin = location + direction * _STEP
    return first, None


def hit_geometry_at_cursor(context: bpy.types.Context, event: bpy.types.Event) -> bool:
    region, (mx, my) = _view3d_window_region_mouse(context, event)
    if region is None or region.type != "WINDOW":
        return False
    try:
        if mouse_hits_geometry_depth(context, window_x=mx, window_y=my):
            return True
    except Exception:
        pass
    return bool(ray_cast(context, event)[0])
