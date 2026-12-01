"""@ 引用候选弹窗的共享绘制: 图片/视频提示词与 AGENT模式共用同一套窗口样式和界面块。

两种布局只是块的顺序和弹出方向不同:
- 提示词输入框在上方: "当前参考" 在上, "资产库" 在下, 弹窗在光标下方展开;
- AGENT模式输入框在底部: "资产库" 在上, "当前参考" 在下, 弹窗在光标上方展开。
"""
from __future__ import annotations

from .header_close import draw_header_close_button

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from slimgui import imgui

from .app.style_scopes import push_panel_body, push_shell_window
from .app.themes import get_theme
from .panel_resize import (
    draw_gradient_bar_h, draw_window_drag_handle, draw_window_resize_handles, resize_accent_gradient,
)
from .texture import TexturePool
from .widgets import CustomWidgets
from ...i18n import _T

THUMB_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tga", ".tif", ".tiff"}
# 与图片/视频提示词弹窗默认尺寸一致 (prompt_token._PROMPT_PICKER_DEFAULT_* × GLOBAL_SCALE)
PICKER_WIDTH = 480.0
PICKER_HEIGHT = 540.0
LIBRARY_BLOCK_HEIGHT = 380.0
_ROW_MIN_HEIGHT = 36.0
_MAX_VISIBLE_ROWS = 4
_CARET_GAP = 4.0


@dataclass(frozen=True)
class ReferenceRow:
    """当前参考块中的一行。"""

    label: str
    subtitle: str = ""
    thumb_path: str = ""
    kind_label: str = ""
    # 悬停预览用的媒体; None 时不显示大图
    hover: object | None = None


def row_height() -> float:
    return max(_ROW_MIN_HEIGHT, imgui.get_text_line_height() * 2 + 6.0)


def reference_block_height(count: int) -> float:
    """当前参考块的高度 (标题 + 最多 _MAX_VISIBLE_ROWS 行, 超出部分在块内滚动)。"""
    style = imgui.get_style()
    rows = max(1, min(count, _MAX_VISIBLE_ROWS))
    return imgui.get_text_line_height() + style.item_spacing[1] * 2 + rows * (row_height() + style.item_spacing[1])


def default_picker_size() -> tuple[float, float]:
    from .app.scale import GLOBAL_SCALE

    io = imgui.get_io()
    return (min(PICKER_WIDTH * GLOBAL_SCALE, io.display_size[0] - 8.0),
            min(PICKER_HEIGHT * GLOBAL_SCALE, io.display_size[1] * 0.8))


def picker_height(row_count: int, with_library: bool) -> float:
    pad = get_theme().spacing.window_padding[1] * 2
    height = reference_block_height(row_count) + pad
    if with_library:
        height += LIBRARY_BLOCK_HEIGHT + imgui.get_style().item_spacing[1] * 2
    return height


def caret_popup_pos(
    caret: tuple[float, float, float],
    size: tuple[float, float],
    bounds: tuple[float, float, float, float],
    *,
    prefer_above: bool,
) -> tuple[float, float]:
    """以光标 (x, 行顶, 行底) 为锚点放置弹窗; 首选方向放不下时翻到另一侧, 最后夹紧到 bounds。"""
    x, top, bottom = caret
    width, height = size
    x_min, y_min, x_max, y_max = bounds
    above = top - height - _CARET_GAP
    below = bottom + _CARET_GAP
    if prefer_above:
        y = above if above >= y_min else below
    else:
        y = below if below + height <= y_max else above
    x = min(max(x, x_min), max(x_min, x_max - width))
    y = min(max(y, y_min), max(y_min, y_max - height))
    return x, y


def push_picker_window_style():
    """与图片/视频提示词弹窗一致的窗口外观 (圆角、底色、内边距)。"""
    theme = get_theme()
    scope = push_shell_window(window_bg=theme.palette.bg_base, include_table_layout=False)
    imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.window)
    imgui.push_style_color(imgui.Col.POPUP_BG, theme.palette.bg_base)

    def pop():
        imgui.pop_style_color(1)
        imgui.pop_style_var(1)
        scope.pop()

    return pop


def draw_section_title(text: str) -> None:
    imgui.text_disabled(text)


def draw_reference_block(
    rows: Sequence[ReferenceRow],
    *,
    selected_index: int = -1,
    empty_text: str = "",
    id_prefix: str = "ref",
    on_hover: Callable[[int], None] | None = None,
    height: float | None = None,
    app=None,
) -> int | None:
    """绘制"当前参考"块, 返回被点击的行号。``height`` 为块内容高度, 超出时块内滚动。"""
    draw_section_title(_T("Current references"))
    if not rows:
        imgui.text_disabled("  " + (empty_text or _T("No references yet")))
        if height is not None:
            imgui.dummy((1.0, max(0.0, height - imgui.get_text_line_height() - imgui.get_style().item_spacing[1])))
        return None
    style = imgui.get_style()
    clicked_index = None
    if height is None:
        visible = min(len(rows), _MAX_VISIBLE_ROWS)
        child_height = visible * (row_height() + style.item_spacing[1])
    else:
        child_height = max(row_height(), height)
    total = len(rows) * (row_height() + style.item_spacing[1])
    imgui.begin_child(f"##{id_prefix}Rows", (0.0, child_height), 0,
                      imgui.WindowFlags.NO_SCROLLBAR if total <= child_height else 0)
    try:
        width = max(1.0, imgui.get_content_region_avail()[0])
        line_height = imgui.get_text_line_height()
        height = row_height()
        thumb = height - 6.0
        for index, row in enumerate(rows):
            imgui.push_id(f"{id_prefix}-{index}")
            start = imgui.get_cursor_screen_pos()
            if imgui.selectable("##Row", index == selected_index, size=(width, height))[0]:
                clicked_index = index
            hovered = imgui.is_item_hovered()
            dl = imgui.get_window_draw_list()
            tmin = (start[0] + 3, start[1] + 3)
            tmax = (tmin[0] + thumb, tmin[1] + thumb)
            path = row.thumb_path
            tex_id = TexturePool.get_tex_id(path) if path and Path(path).suffix.lower() in THUMB_SUFFIXES else 0
            tex = TexturePool.get_tex(tex_id) if tex_id else None
            if tex and tex.width and tex.height:
                big = max(tex.width, tex.height)
                CustomWidgets.draw_fitted_image(dl, tex_id, tmin, tmax, tex.width / big, tex.height / big, 4)
            else:
                dl.add_rect_filled(tmin, tmax, imgui.get_color_u32((1, 1, 1, 0.08)), 4)
                if row.kind_label:
                    dl.add_text((tmin[0] + 4, tmin[1] + 4), imgui.get_color_u32((0.75, 0.8, 0.9, 1)), row.kind_label)
            text_x = tmax[0] + 8
            text_width = max(1.0, start[0] + width - text_x - 6)
            dl.add_text((text_x, start[1] + 3), imgui.get_color_u32((1, 1, 1, 1)), _ellipsize(row.label, text_width))
            if row.subtitle:
                dl.add_text((text_x, start[1] + 3 + line_height), imgui.get_color_u32((0.65, 0.7, 0.75, 1)),
                            _ellipsize(row.subtitle, text_width))
            if hovered and on_hover is not None:
                on_hover(index)
            elif hovered and row.hover is not None and app is not None:
                from .hover_media import draw_media_hover
                from .tooltip import HoverRect

                draw_media_hover(app, row.hover, anchor=HoverRect(start, (start[0] + width, start[1] + height)))
            imgui.pop_id()
    finally:
        imgui.end_child()
    return clicked_index


@dataclass
class PickerFrame:
    """可拖动/缩放/固定的弹窗几何状态 (AGENT模式与提示词弹窗同一套交互)。"""

    pos: tuple[float, float] | None = None
    size: tuple[float, float] | None = None
    pinned: bool = False
    # 两个界面块之间分隔条的位置: 上块占内容高度的比例
    split: float = 0.55

    def reset_transient(self) -> None:
        if not self.pinned:
            self.pos = None


def draw_header(frame: PickerFrame, title: str, ident: str) -> bool:
    """标题行: 左侧拖动区域, 右侧固定按钮。"""
    size = max(20.0, imgui.get_text_line_height() + 4.0)
    avail = max(1.0, imgui.get_content_region_avail()[0])
    start = imgui.get_cursor_pos()
    screen = imgui.get_cursor_screen_pos()
    title_w = max(1.0, avail - size - imgui.get_style().item_spacing[0])
    _hovered, delta = draw_window_drag_handle(f"##{ident}Drag", (title_w, size))
    if delta != (0.0, 0.0) and frame.pos is not None:
        frame.pos = (frame.pos[0] + delta[0], frame.pos[1] + delta[1])
    dl = imgui.get_window_draw_list()
    dl.add_text((screen[0], screen[1] + (size - imgui.get_text_line_height()) * 0.5),
                imgui.get_color_u32(get_theme().palette.text), title)
    imgui.set_cursor_pos((start[0] + avail - size, start[1]))
    closed = draw_header_close_button(f"##{ident}Close", size)
    imgui.set_cursor_pos((start[0], start[1] + size + imgui.get_style().item_spacing[1]))
    return closed


def draw_resize_handles(frame: PickerFrame, ident: str, min_size=(320.0, 260.0)) -> None:
    """窗口边缘/角落的标准缩放手柄。"""
    def on_drag(delta, edges):
        if frame.pos is None or frame.size is None:
            return
        x, y = frame.pos
        w, h = frame.size
        if "left" in edges:
            new_w = max(min_size[0], w - delta[0])
            x += w - new_w
            w = new_w
        if "right" in edges:
            w = max(min_size[0], w + delta[0])
        if "top" in edges:
            new_h = max(min_size[1], h - delta[1])
            y += h - new_h
            h = new_h
        if "bottom" in edges:
            h = max(min_size[1], h + delta[1])
        frame.pos, frame.size = (x, y), (w, h)

    draw_window_resize_handles(f"##{ident}", on_drag)


def draw_split_handle(frame: PickerFrame, ident: str, total_height: float) -> None:
    """两个界面块之间可上下拖动的分隔条; hover 样式与通用拖动边框一致。"""
    width = max(1.0, imgui.get_content_region_avail()[0])
    height = 8.0
    start = imgui.get_cursor_screen_pos()
    imgui.invisible_button(f"##{ident}Split", (width, height))
    hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
    dl = imgui.get_window_draw_list()
    mid = start[1] + height * 0.5
    if hovered or active:
        imgui.set_mouse_cursor(imgui.MouseCursor.RESIZE_NS)
        transparent, strong = resize_accent_gradient(active=active)
        draw_gradient_bar_h(dl, start[0], mid - 3.0, start[0] + width, mid + 3.0, transparent, strong)
    else:
        dl.add_line((start[0], mid), (start[0] + width, mid), imgui.get_color_u32(imgui.Col.SEPARATOR), 1.0)
    if active and imgui.is_mouse_dragging(imgui.MouseButton.LEFT) and total_height > 1.0:
        delta = imgui.get_io().mouse_delta[1]
        frame.split = min(0.85, max(0.15, frame.split + delta / total_height))


def split_heights(frame: PickerFrame, available: float) -> tuple[float, float]:
    """按分隔比例拆分剩余高度; 扣除分隔条与两个块标题后各自得到内容高度。"""
    style = imgui.get_style()
    chrome = 8.0 + 2 * (imgui.get_text_line_height() + style.item_spacing[1]) + style.item_spacing[1] * 3
    usable = max(80.0, available - chrome)
    top = max(40.0, usable * frame.split)
    return top, max(40.0, usable - top)


def draw_library_block(app, *, height: float = LIBRARY_BLOCK_HEIGHT, on_manage=None) -> tuple[str, str] | None:
    """绘制"资产库"块 (快速资产库), 返回选中的 (source_kind, source_id)。"""
    library = getattr(app, "asset_library_ui", None)
    if library is None:
        return None
    draw_section_title(_T("Asset library"))
    begin = getattr(library, "begin_quick_library_session", None)
    if callable(begin):
        begin()
    imgui.begin_child("##MentionLibraryBlock", (0.0, height), 0,
                      imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
    try:
        return library.draw_quick_library(app, results_height=height, on_manage=on_manage)
    finally:
        imgui.end_child()


def library_payload(app, picked):
    """把资产库选中项转成拖拽 payload (与拖入输入框同一格式)。"""
    library = getattr(app, "asset_library_ui", None)
    if library is None or picked is None:
        return None
    kind, source_id = picked
    if kind != "asset":
        return None
    asset = library.service.snapshot().assets.get(source_id)
    return library._asset_drag_payload(asset) if asset is not None else None


def end_library_session(app) -> None:
    library = getattr(app, "asset_library_ui", None)
    end = getattr(library, "end_quick_library_session", None)
    if callable(end):
        end()


def body_scope():
    return push_panel_body()


def _ellipsize(text: str, width: float) -> str:
    if imgui.calc_text_size(text)[0] <= width:
        return text
    while len(text) > 1 and imgui.calc_text_size(text + "...")[0] > width:
        text = text[:-1]
    return text + "..."
