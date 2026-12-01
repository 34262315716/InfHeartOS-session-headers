from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING

from slimgui import imgui

from ..gui.app.themes import get_theme
from ..gui.texture import TexturePool
from ..gui.tooltip import request_custom_hover, tooltip_window

if TYPE_CHECKING:
    from .app import AIStudio


def _webp_test_directory() -> Path:
    configured = os.environ.get("BLENDER_AI_STUDIO_WEBP_TEST_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path(tempfile.gettempdir()) / "BlenderAIStudio" / "webp"


def test_webp_animation(app: "AIStudio") -> None:
    for i, image in enumerate(_webp_test_directory().glob("*.webp")):
        icon = TexturePool.get_animated_tex_id(image.as_posix(), time.time() + i)
        imgui.image(icon, (387, 217))
        if imgui.is_item_hovered():
            request_custom_hover(
                lambda image=image, icon=icon: _draw_webp_hover(app, image, icon)
            )


def _draw_webp_hover(app: "AIStudio", image: Path, icon: int) -> None:
    imgui.push_style_var(imgui.StyleVar.WINDOW_ROUNDING, get_theme().radius.card)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (12, 12))
    with tooltip_window():
        tex = TexturePool.get_tex(icon)
        file_name = image.stem
        imgui.text(f"{file_name} [{tex.width}x{tex.height}]")
        imgui.dummy((0, 0))
        canvas_tex_width = app.screen_scale * tex.width
        canvas_tex_height = app.screen_scale * tex.height
        canvas_width = app.screen_width * 0.7
        canvas_height = app.screen_height * 0.7
        if canvas_tex_width > canvas_width:
            canvas_tex_scale = canvas_width / canvas_tex_width
            canvas_tex_height *= canvas_tex_scale
            canvas_tex_width *= canvas_tex_scale
        if canvas_tex_height > canvas_height:
            canvas_tex_scale = canvas_height / canvas_tex_height
            canvas_tex_height *= canvas_tex_scale
            canvas_tex_width *= canvas_tex_scale
        aw = imgui.get_content_region_avail()[0]
        if canvas_tex_width < aw:
            canvas_tex_scale = aw / canvas_tex_width
            canvas_tex_height *= canvas_tex_scale
            canvas_tex_width *= canvas_tex_scale
        imgui.invisible_button("FakeButton", (canvas_tex_width, canvas_tex_height))
        pmin = imgui.get_item_rect_min()
        pmax = imgui.get_item_rect_max()
        dl = imgui.get_window_draw_list()
        dl.add_image_rounded(
            icon,
            pmin,
            pmax,
            (0, 0),
            (1, 1),
            0xFFFFFFFF,
            get_theme().radius.card * 0.8,
        )
    imgui.pop_style_var(2)
