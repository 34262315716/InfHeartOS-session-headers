"""Point budgets, sizes and display colours for the point cloud preview (numpy only, no Blender).

The preview follows the model preview's quality tiers with point counts: Low
shows the cover alone, Medium draws at most 120 000 points, High 500 000,
Ultra every point. Its display modes are the model dock's that mean something
for points (``ModelViewState.mode``): the cloud's own colours ("material"),
clay ("white"), depth and the four tints, plus a height ramp; points have no
normals or edges, so normals and the wireframe are left out.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

_BUDGETS = {"low": 0, "medium": 120_000, "high": 500_000}
# Point sizes in screen pixels at UI scale 1, by ``ModelViewState.point_size``.
POINT_SIZES = {"small": 1.4, "medium": 2.0, "large": 3.2}
TINTS = {"white": (.84, .84, .84), "graphite": (.23, .28, .32), "gold": (.83, .66, .3),
         "silver": (.65, .73, .78), "teal": (.12, .8, .79)}
# Modes whose colours change with the view: each point is shaded by its depth.
VIEW_MODES = frozenset({"depth", *TINTS})
_HEIGHT_RAMP = np.array(((.15, .3, .85), (.1, .8, .85), (.95, .85, .2), (.95, .35, .2)), dtype=np.float32)
# Screen pixels (UI scale 1) within which a press lands on the cloud, so holding it drags the cloud out.
PICK_REACH = 8.0


def point_budget(quality: str, total: int) -> int:
    """The points the preview draws at ``quality`` for a file of ``total``; 0 means it shows the cover."""
    total = max(0, total)
    if quality == "ultra":
        return total
    return min(total, _BUDGETS.get(quality, _BUDGETS["medium"]))


def point_size(name: str) -> float:
    return POINT_SIZES.get(name, POINT_SIZES["medium"])


def height_colors(heights: NDArray[np.float32], low: float, high: float) -> NDArray[np.float32]:
    """Opaque colours from blue at ``low`` through cyan and yellow to red at ``high``."""
    share = np.clip((heights - low) / max(high - low, 1e-6), 0.0, 1.0) * 3.0
    index = np.minimum(share.astype(np.int64), 2)
    fraction = (share - index)[:, None]
    rgb = _HEIGHT_RAMP[index] + (_HEIGHT_RAMP[index + 1] - _HEIGHT_RAMP[index]) * fraction
    return np.column_stack((rgb, np.ones(len(heights)))).astype(np.float32)


def depth_shares(positions: NDArray[np.float32], view: NDArray[np.float64]) -> NDArray[np.float32]:
    """Each point's depth along the view, 0 for the nearest to 1 for the furthest (``view``: 4x4 view matrix)."""
    depth = -(positions @ view[2, :3] + view[2, 3])
    low, high = float(depth.min()), float(depth.max())
    return ((depth - low) / max(high - low, 1e-6)).astype(np.float32)


def point_colors(mode: str, base: NDArray[np.float32], positions: NDArray[np.float32], *,
                 view: NDArray[np.float64] | None = None, low: float = -1.0, high: float = 1.0) -> NDArray[np.float32]:
    """The RGBA each point draws with in ``mode``; ``base`` holds the cloud's own colours."""
    if mode == "height":
        return height_colors(positions[:, 2], low, high)
    if mode not in VIEW_MODES or view is None:
        return base
    share = depth_shares(positions, view)[:, None]
    if mode == "depth":
        rgb = np.repeat(.92 - .78 * share, 3, axis=1)
    else:
        rgb = np.asarray(TINTS[mode], dtype=np.float32) * (1.0 - .45 * share)
    return np.column_stack((rgb, np.ones(len(positions)))).astype(np.float32)


def on_cloud(projected: NDArray[np.float64], point: tuple[float, float], reach: float) -> bool:
    """Whether any projected point (N x 2, canvas pixels) lies within ``reach`` of ``point``."""
    if not len(projected):
        return False
    offsets = projected - np.asarray(point, dtype=np.float64)
    return bool((np.einsum("ij,ij->i", offsets, offsets) <= reach * reach).any())
