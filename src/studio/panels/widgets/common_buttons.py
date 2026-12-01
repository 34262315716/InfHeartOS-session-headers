from __future__ import annotations

import webbrowser
from typing import TYPE_CHECKING

from slimgui import imgui

from ..utils import _T
from ...gui.app.style_scopes import push_button_close, push_button_help, push_button_selected
from ...gui.app.themes import get_theme
from ...gui.texture import TexturePool
from ...gui.tooltip import draw_item_tooltip
from ...gui.widgets import CustomWidgets

if TYPE_CHECKING:
    from ..app import AIStudio


def draw_help_button(app: "AIStudio") -> None:
    help_url = app.state.help_url
    if not help_url:
        return
    scope = push_button_help()
    app.font_manager.push_h1_font(24)
    label = " " + _T("Help")
    label_size = imgui.calc_text_size(label)
    if CustomWidgets.button(f"##{label}", (112, 44)):
        webbrowser.open(help_url)

    pmin = imgui.get_item_rect_min()
    pmax = imgui.get_item_rect_max()
    icon_size = imgui.get_text_line_height()
    inner_width = icon_size + label_size[0]
    inner_height = label_size[1]
    offset_x = (pmax[0] - pmin[0] - inner_width) * 0.5
    offset_y = (pmax[1] - pmin[1] - inner_height) * 0.5
    pmin = pmin[0] + offset_x, pmin[1] + offset_y
    pmax = pmax[0] - offset_x, pmax[1] - offset_y
    icon = TexturePool.get_tex_id("common/status/info")
    dl = imgui.get_window_draw_list()
    dl.add_image(icon, pmin, (pmin[0] + icon_size, pmax[1]))
    col = imgui.get_color_u32(get_theme().controls.buttons.help.label.normal)
    dl.add_text((pmin[0] + icon_size, pmin[1]), col, label)

    app.font_manager.pop_font()
    scope.pop()


def draw_panel_close_button(app: "AIStudio") -> None:
    style = imgui.get_style()
    h = imgui.get_frame_height_with_spacing()
    aw = imgui.get_content_region_avail()[0]
    imgui.dummy((aw - style.item_spacing[0] - h, 0))
    imgui.same_line()
    scope = push_button_close()
    if CustomWidgets.colored_image_button("##CloseBtn", "common/chrome/close", (h, h)):
        app.close_panel()
    draw_item_tooltip(app, _T("Close InfHeartOS"),
                      (_T("Keep your drafts and running tasks"),),
                      hover_key="studio:close")
    scope.pop()


def draw_popup_close_button(h: float) -> bool:
    """弹窗右上角关闭按钮:右对齐占位 + button_close 配色的 close 图标按钮,返回是否被点击。

    调用方负责点击后的行为(close_current_popup / 清理状态等)。
    """
    style = imgui.get_style()
    aw = imgui.get_content_region_avail()[0]
    imgui.dummy((aw - style.item_spacing[0] - h, 0))
    imgui.same_line()
    scope = push_button_close()
    clicked = CustomWidgets.colored_image_button("##CloseBtn", "common/chrome/close", (h, h))
    scope.pop()
    return clicked


def draw_icon_button(
    btn_id: str,
    icon_name: str,
    size: tuple[float, float],
    selected: bool = False,
    sound_key: str | None = None,
) -> bool:
    """绘制正方形图标按钮，图标居中。返回是否被点击。"""
    scope = push_button_selected() if selected else None
    screen_pos = imgui.get_cursor_screen_pos()
    clicked = CustomWidgets.button(btn_id, size, sound_key=sound_key or icon_name)
    if scope:
        scope.pop()

    icon = TexturePool.get_tex_id(icon_name)
    tex = TexturePool.get_tex(icon)
    btn_h = size[1]
    scale = btn_h / max(tex.height, 1)
    icon_draw_w = tex.width * scale
    icon_draw_h = tex.height * scale
    ix = screen_pos[0] + (size[0] - icon_draw_w) * 0.5
    iy = screen_pos[1] + (btn_h - icon_draw_h) * 0.5
    dl = imgui.get_window_draw_list()
    dl.add_image(icon, (ix, iy), (ix + icon_draw_w, iy + icon_draw_h))

    return clicked
