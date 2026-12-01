"""Describe where a mask region sits so prompts can anchor it in words.

Reference-only edit models do not align a separate colour mask with the
base image pixel-for-pixel; they localise far more reliably when the
prompt also states each region's position.  Boxes are fractions of the
image, measured on the exact mask but grouped on a coarse grid so nearby
strokes read as one spot.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

_GRID_CELLS = 64
_MAX_LISTED_SPOTS = 4
_NEIGHBOURS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)


@dataclass(frozen=True)
class RegionBox:
    """Bounding box as fractions of the image width and height."""

    left: float
    top: float
    right: float
    bottom: float


def mask_spots(mask: np.ndarray) -> tuple[RegionBox, ...]:
    """Separate marked spots, ordered top-to-bottom then left-to-right."""
    covered = np.asarray(mask) > 0
    height, width = covered.shape
    if not covered.any():
        return ()
    cell = max(1, -(-max(height, width) // _GRID_CELLS))
    rows, cols = -(-height // cell), -(-width // cell)
    padded = np.zeros((rows * cell, cols * cell), dtype=bool)
    padded[:height, :width] = covered
    occupied = padded.reshape(rows, cell, cols, cell).any(axis=(1, 3))
    labels = _label_cells(occupied)
    full_labels = np.repeat(np.repeat(labels, cell, axis=0), cell, axis=1)[:height, :width]
    spots: list[RegionBox] = []
    for label in range(1, int(labels.max()) + 1):
        ys, xs = np.nonzero(covered & (full_labels == label))
        spots.append(RegionBox(
            float(xs.min()) / width, float(ys.min()) / height,
            float(xs.max() + 1) / width, float(ys.max() + 1) / height,
        ))
    # Tenth-of-image bands keep side-by-side spots in left-to-right order.
    return tuple(sorted(spots, key=lambda box: (round(box.top, 1), box.left)))


def describe_location(spots: tuple[RegionBox, ...]) -> str:
    """Human-readable position, e.g. ``bottom-left of Image 1, x 8%-16%, y 80%-90%``."""
    if not spots:
        return ""
    union = RegionBox(
        min(box.left for box in spots), min(box.top for box in spots),
        max(box.right for box in spots), max(box.bottom for box in spots),
    )
    place = _place_name((union.left + union.right) / 2.0, (union.top + union.bottom) / 2.0)
    listed = "; ".join(_box_text(box) for box in spots[:_MAX_LISTED_SPOTS])
    if len(spots) == 1:
        return f"{place} of Image 1, {listed}"
    extra = len(spots) - _MAX_LISTED_SPOTS
    more = f"; plus {extra} more spots within {_box_text(union)}" if extra > 0 else ""
    return f"{len(spots)} separate spots around the {place} of Image 1: {listed}{more}"


def _label_cells(occupied: np.ndarray) -> np.ndarray:
    labels = np.zeros(occupied.shape, dtype=np.int32)
    rows, cols = occupied.shape
    current = 0
    for start_y, start_x in zip(*np.nonzero(occupied)):
        if labels[start_y, start_x]:
            continue
        current += 1
        labels[start_y, start_x] = current
        stack = [(int(start_y), int(start_x))]
        while stack:
            y, x = stack.pop()
            for dy, dx in _NEIGHBOURS:
                ny, nx = y + dy, x + dx
                if 0 <= ny < rows and 0 <= nx < cols and occupied[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = current
                    stack.append((ny, nx))
    return labels


def _place_name(center_x: float, center_y: float) -> str:
    vertical = "top" if center_y < 1.0 / 3.0 else "bottom" if center_y > 2.0 / 3.0 else "middle"
    horizontal = "left" if center_x < 1.0 / 3.0 else "right" if center_x > 2.0 / 3.0 else "centre"
    if vertical == "middle":
        return "centre" if horizontal == "centre" else f"middle-{horizontal}"
    return vertical if horizontal == "centre" else f"{vertical}-{horizontal}"


def _box_text(box: RegionBox) -> str:
    return f"x {_span(box.left, box.right)}, y {_span(box.top, box.bottom)}"


def _span(start: float, end: float) -> str:
    # Round first so exact edges such as 0.55 do not drift up a percent.
    low = math.floor(round(start * 100.0, 6))
    high = max(low + 1, min(100, math.ceil(round(end * 100.0, 6))))
    return f"{low}%-{high}%"
