from __future__ import annotations

import numpy as np

from slimgui import anim, imgui

from .example import showcase, gallery
from ...texture import TexturePool
from .....logger import logger

_state: dict = {"inited": False, "tex_id": 0, "error": None}


def _make_checker_tex_id(size: int = 96) -> int:
    """gallery._create_checker_texture 的 GPUTexture 版本(同配色)。"""
    import gpu

    y, x = np.mgrid[0:size, 0:size]
    tile = (((x // 12) + (y // 12)) % 2).astype(np.float32)
    px = np.empty((size, size, 4), dtype=np.float32)
    px[..., 0] = np.where(tile > 0.5, 210.0, 92.0) / 255.0
    px[..., 1] = (120.0 + tile * 80.0) / 255.0
    px[..., 2] = (255.0 - tile * 50.0) / 255.0
    px[..., 3] = 1.0
    buf = gpu.types.Buffer("FLOAT", (size, size, 4), px)
    tex = gpu.types.GPUTexture((size, size), data=buf)
    return TexturePool.push_tex(tex)


def _init() -> None:
    _state["inited"] = True
    try:
        _state["tex_id"] = _make_checker_tex_id()
        showcase.set_demo_texture(_state["tex_id"])
    except Exception as e:
        logger.exception("vfx gallery init failed")
        _state["error"] = str(e)


def draw_vfx_gallery() -> bool:
    """画 gallery 窗口;返回 False 表示用户点了关闭按钮。"""
    if not _state["inited"]:
        _init()

    imgui.set_next_window_size((1500, 860), imgui.Cond.FIRST_USE_EVER)
    visible, opened = imgui.begin("VFX Gallery (dev)", True, 0)
    if visible:
        if _state["error"] is not None:
            imgui.text_wrapped(f"init failed: {_state['error']}")
        else:
            anim.update_begin_frame()
            gallery.draw_gallery(_state["tex_id"])
    imgui.end()
    return opened
