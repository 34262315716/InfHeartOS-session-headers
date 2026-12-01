"""Selection projection and placement for the existing object toolbar."""

from __future__ import annotations

from math import isfinite

from .window_bounds import clamp_pos


def selection_toolbar_target(app):
    """Return a stable selection identity and its visible combined screen bounds.

    Only object bounding boxes/origins are projected; no mesh evaluation,
    attachment preparation or filesystem work belongs in this draw-time path.
    An unselected active object must never keep the toolbar visible.
    """
    from .asset_drag import scene_object_screen_rect

    context = app.context
    if context is None or getattr(context, "mode", "OBJECT") != "OBJECT":
        return None
    if getattr(context, "region", None) is None or getattr(context, "region_data", None) is None:
        return None
    selected = tuple(context.selected_objects)
    if not selected:
        return None
    rectangles, identities = [], []
    width, height = float(app.screen_width), float(app.screen_height)
    for obj in selected:
        try:
            if not obj.visible_get(view_layer=context.view_layer):
                continue
            identities.append(obj.as_pointer())
            origin = obj.type in {"EMPTY", "ARMATURE", "CAMERA", "LIGHT", "SPEAKER", "LIGHT_PROBE"}
            rect = scene_object_screen_rect(app, obj, origin_anchor=origin)
            if rect is None:
                continue
            (x1, y1), (x2, y2) = rect
            if not all(isfinite(value) for value in (x1, y1, x2, y2)):
                continue
            if x2 < 0 or y2 < 0 or x1 > width or y1 > height:
                continue
            rectangles.append((max(0.0, x1), max(0.0, y1), min(width, x2), min(height, y2)))
        except (ReferenceError, RuntimeError):
            continue
    if not rectangles:
        return None
    key = (context.scene.as_pointer(), context.view_layer.name, tuple(sorted(identities)))
    bounds = (min(rect[0] for rect in rectangles), min(rect[1] for rect in rectangles),
              max(rect[2] for rect in rectangles), max(rect[3] for rect in rectangles))
    return key, bounds


def selection_toolbar_position(bounds, size, safe, gap=12.0, avoid=()):
    """Center above the visible selection; use its bottom edge near the top.

    ``avoid`` holds (x, y, width, height) rectangles the bar must not cover, the
    transform tool's handles: above, it rises clear of them; when that would
    leave the safe area, it goes below the selection instead.
    """
    x1, y1, x2, y2 = bounds
    width, height = size
    x = (x1 + x2 - width) * 0.5
    y = y1 - height - gap
    for _ in range(len(avoid)):
        hit = [oy for ox, oy, ow, oh in avoid if x < ox + ow and x + width > ox and y < oy + oh and y + height > oy]
        if not hit:
            break
        y = min(hit) - height - gap
    if y < safe.y_min and y2 + gap + height <= safe.y_max:
        y = y2 + gap
        lowest = max((oy + oh for ox, oy, ow, oh in avoid
                      if x < ox + ow and x + width > ox and oy + oh > y and oy < y + height), default=None)
        if lowest is not None and lowest + gap + height <= safe.y_max:
            y = lowest + gap
    return clamp_pos((x, y), size, safe)
