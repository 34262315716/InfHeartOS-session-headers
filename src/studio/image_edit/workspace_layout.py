"""Bounded three-column geometry with explicit drawers for narrow viewports."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


Rect = tuple[float, float, float, float]


@dataclass(frozen=True)
class WorkspaceLayout:
    layers: Rect
    canvas: Rect
    inspector: Rect
    left_splitter: Rect
    right_splitter: Rect
    drawer: Literal["", "layers", "properties"] = ""


def resolve_workspace_layout(
    origin: tuple[float, float], size: tuple[float, float], unit: float,
    *, layers_width: float = 240.0, inspector_width: float = 320.0,
    show_layers: bool = True, show_properties: bool = True,
    priority: Literal["layers", "properties"] = "properties",
) -> WorkspaceLayout:
    """Return screen rects; drawers overlay the canvas only below useful widths."""
    x, y = origin
    width, height = max(1.0, size[0]), max(1.0, size[1])
    unit = max(0.25, unit)
    gap = 8.0 * unit
    canvas_min = 280.0 * unit
    left = min(400.0, max(180.0, layers_width)) * unit if show_layers else 0.0
    right = min(520.0, max(240.0, inspector_width)) * unit if show_properties else 0.0
    empty = (x, y, 0.0, height)
    if left and right and width < left + right + canvas_min + 2.0 * gap:
        if priority == "layers":
            right = 0.0
        else:
            left = 0.0
    selected = left or right
    if selected and width < selected + canvas_min + gap:
        if left:
            return WorkspaceLayout((x, y, min(width, left), height), (x, y, width, height),
                                   empty, empty, empty, "layers")
        return WorkspaceLayout(empty, (x, y, width, height),
                               (x + max(0.0, width - right), y, min(width, right), height),
                               empty, empty, "properties")
    left_gap = gap if left else 0.0
    right_gap = gap if right else 0.0
    canvas_x = x + left + left_gap
    canvas_width = max(1.0, width - left - right - left_gap - right_gap)
    return WorkspaceLayout(
        (x, y, left, height), (canvas_x, y, canvas_width, height),
        (canvas_x + canvas_width + right_gap, y, right, height),
        (x + left, y, left_gap, height),
        (canvas_x + canvas_width, y, right_gap, height),
    )


def pack_action_rows(widths: tuple[float, ...], available: float, gap: float,
                     first_row_available: float | None = None) -> tuple[tuple[int, float], ...]:
    """Wrap fixed readable buttons; never squeeze their labels to fit one row."""
    row, x = 0, 0.0
    positions = []
    for width in widths:
        limit = first_row_available if (row == 0 and first_row_available is not None) else available
        if (x and x + width > limit) or (row == 0 and first_row_available is not None and width > first_row_available):
            row += 1
            x = 0.0
            limit = available
        positions.append((row, x))
        x += min(width, max(1.0, limit)) + gap
    return tuple(positions)
