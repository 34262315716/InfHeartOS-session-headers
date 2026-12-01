"""Pure geometry and aspect ratio math for the crop tool."""
from __future__ import annotations

import math
from typing import Literal

CropAspect = Literal["free", "1:1", "4:3", "3:2", "16:9", "original"]
CropBounds = tuple[float, float, float, float]  # (left, top, right, bottom) in image pixel coords

_ASPECT_RATIOS: dict[CropAspect, tuple[float, float] | None] = {
    "free": None,
    "1:1": (1.0, 1.0),
    "4:3": (4.0, 3.0),
    "3:2": (3.0, 2.0),
    "16:9": (16.0, 9.0),
    "original": None,
}

_HANDLES = (
    ("nw", -1, -1),
    ("n", 0, -1),
    ("ne", 1, -1),
    ("e", 1, 0),
    ("se", 1, 1),
    ("s", 0, 1),
    ("sw", -1, 1),
    ("w", -1, 0),
)


def get_aspect_ratio_value(
    aspect: CropAspect,
    image_width: int,
    image_height: int,
) -> float | None:
    """Return numeric width/height ratio or None if free."""
    if aspect == "free":
        return None
    if aspect == "original":
        return float(image_width) / max(1.0, float(image_height))
    spec = _ASPECT_RATIOS.get(aspect)
    if spec is None:
        return None
    return spec[0] / spec[1]


def crop_handles(bounds: CropBounds) -> tuple[tuple[str, tuple[float, float]], ...]:
    """Return positions of the 8 handles for a crop box."""
    left, top, right, bottom = bounds
    cx, cy = (left + right) / 2.0, (top + bottom) / 2.0
    return tuple(
        (name, (cx + (right - left) * hx / 2.0, cy + (bottom - top) * hy / 2.0))
        for name, hx, hy in _HANDLES
    )


def crop_hit_test(
    bounds: CropBounds,
    point: tuple[float, float],
    handle_radius: float,
) -> str | None:
    """Hit-test crop rectangle: returns handle name ('nw', 'se', ...), 'move' or None."""
    for name, pos in crop_handles(bounds):
        if math.hypot(point[0] - pos[0], point[1] - pos[1]) <= handle_radius:
            return name
    left, top, right, bottom = bounds
    px, py = point
    within_x = left - handle_radius <= px <= right + handle_radius
    within_y = top - handle_radius <= py <= bottom + handle_radius
    # Edges between the handles resize too, like every common crop tool.
    if within_x and abs(py - top) <= handle_radius:
        return "n"
    if within_x and abs(py - bottom) <= handle_radius:
        return "s"
    if within_y and abs(px - left) <= handle_radius:
        return "w"
    if within_y and abs(px - right) <= handle_radius:
        return "e"
    if left <= px <= right and top <= py <= bottom:
        return "move"
    return None


CropCursor = Literal["nwse", "nesw", "ew", "ns", "all"]


def crop_cursor(grip: str | None) -> CropCursor | None:
    """Resize-cursor family for a grip from ``crop_hit_test`` ('new' draws a box)."""
    if grip in ("nw", "se"):
        return "nwse"
    if grip in ("ne", "sw"):
        return "nesw"
    if grip in ("e", "w"):
        return "ew"
    if grip in ("n", "s"):
        return "ns"
    if grip == "move":
        return "all"
    return None


def draw_crop_box(
    start_point: tuple[float, float],
    current_point: tuple[float, float],
    image_width: int,
    image_height: int,
    *,
    aspect_ratio: float | None = None,
    shift: bool = False,
) -> CropBounds:
    """Bounds of a box dragged from ``start_point``; clamped to the image.

    The press point stays anchored. A fixed ``aspect_ratio`` (width / height)
    or Shift (square) grows the box along the larger drag axis and shrinks it
    to fit when the image edge interrupts it.
    """
    w_img = float(image_width)
    h_img = float(image_height)
    ax = max(0.0, min(w_img, start_point[0]))
    ay = max(0.0, min(h_img, start_point[1]))
    px = max(0.0, min(w_img, current_point[0]))
    py = max(0.0, min(h_img, current_point[1]))
    sign_x = -1.0 if px < ax else 1.0
    sign_y = -1.0 if py < ay else 1.0
    width = abs(px - ax)
    height = abs(py - ay)
    ratio = aspect_ratio if aspect_ratio is not None else (1.0 if shift else None)
    if ratio is not None and ratio > 0.0:
        width = max(width, height * ratio)
        room_x = ax if sign_x < 0 else w_img - ax
        room_y = ay if sign_y < 0 else h_img - ay
        width = min(width, room_x, room_y * ratio)
        height = width / ratio
    x0, x1 = sorted((ax, ax + sign_x * width))
    y0, y1 = sorted((ay, ay + sign_y * height))
    return (x0, y0, x1, y1)


def apply_aspect_to_bounds(
    bounds: CropBounds,
    aspect_ratio: float,
    image_width: int,
    image_height: int,
    anchor_grip: str = "se",
) -> CropBounds:
    """Adjust bounds to match desired aspect ratio (width / height) while staying within image."""
    left, top, right, bottom = bounds
    cur_w = max(1.0, right - left)
    cur_h = max(1.0, bottom - top)

    # Calculate target dimensions
    # Attempt to preserve larger or keep within bounds
    target_w = cur_w
    target_h = target_w / aspect_ratio
    if target_h > image_height:
        target_h = float(image_height)
        target_w = target_h * aspect_ratio
    if target_w > image_width:
        target_w = float(image_width)
        target_h = target_w / aspect_ratio

    # Anchor corner / center
    if anchor_grip == "center" or anchor_grip == "move":
        cx, cy = (left + right) / 2.0, (top + bottom) / 2.0
        nl = max(0.0, min(float(image_width) - target_w, cx - target_w / 2.0))
        nt = max(0.0, min(float(image_height) - target_h, cy - target_h / 2.0))
        return (nl, nt, nl + target_w, nt + target_h)

    # Corner anchor: the opposite corner stays fixed
    ax = left if "e" in anchor_grip else right if "w" in anchor_grip else left
    ay = top if "s" in anchor_grip else bottom if "n" in anchor_grip else top

    nl = ax if "e" in anchor_grip else max(0.0, ax - target_w)
    nr = nl + target_w
    if nr > image_width:
        nr = float(image_width)
        nl = max(0.0, nr - target_w)

    nt = ay if "s" in anchor_grip else max(0.0, ay - target_h)
    nb = nt + target_h
    if nb > image_height:
        nb = float(image_height)
        nt = max(0.0, nb - target_h)

    return (nl, nt, nr, nb)


def update_crop_drag(
    start_bounds: CropBounds,
    start_point: tuple[float, float],
    current_point: tuple[float, float],
    grip: str,
    image_width: int,
    image_height: int,
    *,
    aspect_ratio: float | None = None,
    shift: bool = False,
) -> CropBounds:
    """Compute new crop bounds during dragging of a handle or interior."""
    w_img = float(image_width)
    h_img = float(image_height)
    dx = current_point[0] - start_point[0]
    dy = current_point[1] - start_point[1]

    x0, y0, x1, y1 = start_bounds

    if grip == "move":
        # Clamped shift
        if shift:
            if abs(dx) >= abs(dy):
                dy = 0.0
            else:
                dx = 0.0
        dx = max(-x0, min(w_img - x1, dx))
        dy = max(-y0, min(h_img - y1, dy))
        return (x0 + dx, y0 + dy, x1 + dx, y1 + dy)

    # Dragging a handle
    px = max(0.0, min(w_img, current_point[0]))
    py = max(0.0, min(h_img, current_point[1]))

    horizontal = -1 if "w" in grip else 1 if "e" in grip else 0
    vertical = -1 if "n" in grip else 1 if "s" in grip else 0

    ax = x1 if horizontal < 0 else x0
    ay = y1 if vertical < 0 else y0

    new_w = max(1.0, abs(px - ax)) if horizontal else (x1 - x0)
    new_h = max(1.0, abs(py - ay)) if vertical else (y1 - y0)

    effective_aspect = aspect_ratio
    if effective_aspect is None and shift and horizontal != 0 and vertical != 0:
        # Shift on corner keeps start aspect ratio
        effective_aspect = (x1 - x0) / max(1.0, y1 - y0)

    if effective_aspect is not None and horizontal != 0 and vertical != 0:
        # Corner drag with aspect constraint
        target_w = max(new_w, new_h * effective_aspect)
        max_allowed_w = ax if horizontal < 0 else (w_img - ax)
        max_allowed_h = ay if vertical < 0 else (h_img - ay)
        target_w = min(target_w, max_allowed_w, max_allowed_h * effective_aspect)
        target_h = target_w / effective_aspect
        new_w, new_h = target_w, target_h
    elif effective_aspect is not None:
        # Edge drag with aspect constraint: adjust the other dimension symmetrically or clamped
        if horizontal != 0:
            new_h = min(h_img, new_w / effective_aspect)
            new_w = new_h * effective_aspect
        elif vertical != 0:
            new_w = min(w_img, new_h * effective_aspect)
            new_h = new_w / effective_aspect

    nx0 = max(0.0, ax - new_w) if horizontal < 0 else x0
    nx1 = min(w_img, ax + new_w) if horizontal > 0 else (x0 + new_w if horizontal == 0 and effective_aspect is not None else x1)
    ny0 = max(0.0, ay - new_h) if vertical < 0 else y0
    ny1 = min(h_img, ay + new_h) if vertical > 0 else (y0 + new_h if vertical == 0 and effective_aspect is not None else y1)

    # Final clamp check
    return (
        max(0.0, min(w_img - 1.0, nx0)),
        max(0.0, min(h_img - 1.0, ny0)),
        max(1.0, min(w_img, nx1)),
        max(1.0, min(h_img, ny1)),
    )
