"""GPU 深度缓冲占比判断光标下是否命中几何（对齐 Bbrush/utils/gpu.py 思路）。"""
from __future__ import annotations

import bpy
import gpu
import numpy as np

DEPTH_CONTENT_RATIO_THRESHOLD = 0.08
DEFAULT_DEPTH_PATCH_SIZE = 8


def _depth_content_ratio(numpy_buffer, *, near_eps=1e-5, far_eps=1e-4) -> float:
    d = np.asarray(numpy_buffer, dtype=np.float32).ravel()
    if d.size == 0:
        return 0.0
    valid = (d > near_eps) & (d < (1.0 - far_eps))
    return float(np.mean(valid))


def _get_gpu_buffer(xy, wh=(1, 1), *, centered=False):
    if isinstance(wh, (int, float)):
        wh = (wh, wh)
    elif len(wh) < 2:
        wh = (wh[0], wh[0])
    x, y, w, h = int(xy[0]), int(xy[1]), int(wh[0]), int(wh[1])
    if centered:
        x -= w // 2
        y -= h // 2
    return gpu.state.active_framebuffer_get().read_depth(x, y, w, h)


def _depth_buffer_indicates_model(numpy_buffer) -> bool:
    return _depth_content_ratio(numpy_buffer) >= DEPTH_CONTENT_RATIO_THRESHOLD


def _gpu_depth_ray_cast(window_x: int, window_y: int, data: dict) -> None:
    _buffer = _get_gpu_buffer(
        (window_x, window_y),
        wh=(DEFAULT_DEPTH_PATCH_SIZE, DEFAULT_DEPTH_PATCH_SIZE),
        centered=True,
    )
    numpy_buffer = np.asarray(_buffer, dtype=np.float32).ravel()
    data["is_in_model"] = _depth_buffer_indicates_model(numpy_buffer)


def mouse_hits_geometry_depth(
    context: bpy.types.Context,
    *,
    window_x: int,
    window_y: int,
) -> bool:
    view3d = context.space_data
    show_xray = view3d.shading.show_xray
    view3d.shading.show_xray = False
    data: dict = {}
    space = bpy.types.SpaceView3D
    handler = space.draw_handler_add(
        _gpu_depth_ray_cast,
        (window_x, window_y, data),
        "WINDOW",
        "POST_PIXEL",
    )
    bpy.ops.wm.redraw_timer(type="DRAW", iterations=1)
    space.draw_handler_remove(handler, "WINDOW")
    view3d.shading.show_xray = show_xray
    return bool(data.get("is_in_model", False))
