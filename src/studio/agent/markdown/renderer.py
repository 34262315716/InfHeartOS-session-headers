"""MarkdownView: 布局缓存 + 每帧图元回放 + 链接/复制交互。

性能约定:
  - parse + layout 只在 (文本, 宽度, 字号, 主题) 变化时执行;
  - 每帧对整块先用 dummy 占位, 完全不可见则直接跳过;
  - 部分可见时, 图元已按 y 排序, 用 bisect 直接定位可见区间;
  - 图元提交绕过 slimgui 的 Python 包装层, 直接调用原生 DrawList。
"""

from __future__ import annotations

import os
import platform
import subprocess
import time
import webbrowser
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from pathlib import Path
from urllib.parse import unquote, urlsplit

import bpy
from slimgui import imgui

from ...gui.tooltip import request_item_tooltip

from .layout import LayoutBuilder, MarkdownLayout, TextPrim
from .parser import parse_markdown
from .theme import MarkdownStyle, get_style

_CACHE_CAP = 192
_COPIED_FLASH = 1.5  # "已复制" 提示停留秒数


def _is_web_url(url: str) -> bool:
    try:
        return urlsplit(url).scheme.lower() in {"http", "https"}
    except ValueError:
        return False


def _local_link_path(url: str) -> Path | None:
    """Resolve an existing local-file Markdown target without shell parsing.

    Agent responses commonly link generated files with a raw Windows path
    (``C:/...``) rather than a ``file://`` URL.  ``urlsplit`` treats the drive
    letter as a URI scheme, so local paths must be checked separately.  Only
    existing regular files are returned; directories and non-existent targets
    remain inert links.
    """
    raw = str(url or "").strip()
    if not raw:
        return None
    try:
        parsed = urlsplit(raw)
        if parsed.scheme.lower() == "file":
            value = unquote(parsed.path)
            if parsed.netloc and parsed.netloc.lower() != "localhost":
                value = "//" + parsed.netloc + value
            # file:///C:/... is represented with a leading slash on Windows.
            if len(value) >= 3 and value[0] == "/" and value[2] == ":":
                value = value[1:]
            candidate = Path(value)
        elif parsed.scheme and len(parsed.scheme) == 1 and len(raw) >= 3 and raw[1] == ":":
            candidate = Path(raw)
        elif not parsed.scheme and Path(raw).is_absolute():
            candidate = Path(raw)
        else:
            return None
        return candidate if candidate.is_file() else None
    except (OSError, ValueError):
        return None


def _open_link(url: str) -> bool:
    """Open a web or existing local-file link using the platform handlers."""
    if _is_web_url(url):
        try:
            return bool(webbrowser.open(url))
        except Exception:
            return False
    path = _local_link_path(url)
    if path is None:
        return False
    try:
        system = platform.system()
        if system == "Windows":
            os.startfile(str(path))
        elif system == "Darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
        return True
    except (OSError, subprocess.SubprocessError):
        return False

# 热路径常量: 避免每图元的 enum 描述符开销
_MOUSE_LEFT = imgui.MouseButton.LEFT
_CURSOR_HAND = imgui.MouseCursor.HAND
_DRAW_FLAGS_NONE = imgui.DrawFlags.NONE


class MarkdownView:
    """一个视图一份布局缓存(不同面板换行宽度不同, 互不干扰)。"""

    def __init__(self) -> None:
        self._layouts: "OrderedDict[tuple, MarkdownLayout]" = OrderedDict()
        self._copied_key: tuple | None = None
        self._copied_until = 0.0
        self._link_press: tuple | None = None
        self._link_dragged = False

    def clear(self) -> None:
        self._layouts.clear()
        self._link_press = None
        self._link_dragged = False

    # ------------------------------------------------------------------
    def _get_layout(self, app, text: str, wrap_w: float, style: MarkdownStyle) -> tuple[MarkdownLayout, tuple]:
        # 用主题颜色值(而非 id)区分主题, 避免样式对象回收后地址复用造成串色
        key = (
            hash(text),
            len(text),
            int(wrap_w),
            int(style.base_size * 2),
            style.text_col,
            style.strong_col,
            style.link_col,
            style.syntax_cols,
        )
        layout = self._layouts.get(key)
        if layout is None:
            layout = LayoutBuilder(style, wrap_w).build(parse_markdown(text))
            self._layouts[key] = layout
            if len(self._layouts) > _CACHE_CAP:
                self._layouts.popitem(last=False)
        else:
            self._layouts.move_to_end(key)
        return layout, key

    def measure(self, app, text: str, wrap_w: float) -> float:
        """返回给定宽度下的内容高度(命中缓存时零开销)。"""
        if not text:
            return 0.0
        style = get_style(app.font_manager)
        return self._get_layout(app, text, max(60.0, wrap_w), style)[0].height

    # ------------------------------------------------------------------
    def draw(self, app, text: str, wrap_width: float | None = None, *,
             selection_controller=None, selection_key=None) -> None:
        """Draw at the cursor; with a selection controller the text can be selected and copied."""
        if not text:
            return
        wrap = wrap_width if wrap_width is not None else imgui.get_content_region_avail()[0]
        wrap = max(60.0, wrap)
        style = get_style(app.font_manager)
        layout, key = self._get_layout(app, text, wrap, style)
        origin = imgui.get_cursor_screen_pos()
        imgui.dummy((layout.width, layout.height))
        if not imgui.is_item_visible():
            return
        if selection_controller is not None:
            exclusions = tuple(((origin[0] + area.x, origin[1] + area.y),
                                (origin[0] + area.x + area.w, origin[1] + area.y + area.h))
                               for area in layout.copies)
            selection_controller.interact(selection_key, layout.selection, origin, layout.width, layout.height,
                                          exclusions=exclusions)
        self._emit(style, layout, key, origin,
                   suppress_links=selection_controller.suppress_links if selection_controller else False)
        if selection_controller is not None:
            selection_controller.paint(selection_key, layout.selection, origin)

    # ------------------------------------------------------------------
    def _emit(self, style: MarkdownStyle, layout: MarkdownLayout, key: tuple,
              origin: tuple[float, float], *, suppress_links: bool = False) -> None:
        ox, oy = origin
        # 原生 DrawList: 跳过 slimgui 包装层的参数分发
        dl = imgui.get_window_draw_list()._dl
        win_pos = imgui.get_window_pos()
        clip_y0 = win_pos[1]
        clip_y1 = clip_y0 + imgui.get_window_size()[1]
        window_hovered = imgui.is_window_hovered()

        hovered_gid = self._handle_links(layout, ox, oy, window_hovered, suppress_links=suppress_links)
        link_hover_col = style.link_hover_col

        if layout.native is not None:
            # C++ 单次回放: 裁剪 + 提交全部在 native 侧完成
            layout.native.render(dl, ox, oy, clip_y0, clip_y1, hovered_gid, link_hover_col)
        else:
            prims = layout.prims
            lo = bisect_left(layout.ys, clip_y0 - oy - layout.max_h)
            hi = bisect_right(layout.ys, clip_y1 - oy)
            add_text = dl.add_text
            add_rect_filled = dl.add_rect_filled
            add_rect = dl.add_rect
            for i in range(lo, hi):
                prim = prims[i]
                py = oy + prim.y
                if py + prim.h < clip_y0:
                    continue
                px = ox + prim.x
                if type(prim) is TextPrim:
                    gid = prim.link_gid
                    col = link_hover_col if (gid >= 0 and gid == hovered_gid) else prim.col
                    add_text(prim.font, prim.size, (px, py), col, prim.text, prim.wrap_w)
                elif prim.filled:
                    add_rect_filled((px, py), (px + prim.w, py + prim.h), prim.col, prim.rounding)
                else:
                    add_rect((px, py), (px + prim.w, py + prim.h), prim.col, prim.rounding, _DRAW_FLAGS_NONE, prim.thickness)

        if hovered_gid >= 0:
            for area in layout.links:
                if area.gid == hovered_gid:
                    uy = oy + area.y + area.h * 0.86
                    dl.add_line((ox + area.x, uy), (ox + area.x + area.w, uy), link_hover_col, 1.0)

        self._draw_copies(style, dl, layout, key, ox, oy, clip_y0, clip_y1, window_hovered)

    # ------------------------------------------------------------------
    def _handle_links(self, layout: MarkdownLayout, ox: float, oy: float, window_hovered: bool,
                      *, suppress_links: bool = False) -> int:
        mx, my = imgui.get_mouse_pos()
        pending = self._link_press
        released = imgui.is_mouse_released(_MOUSE_LEFT)
        # Identical messages share the same cached layout. Its screen origin
        # distinguishes their live instances so an earlier copy cannot consume
        # another message's release before that message is rendered.
        active = (pending is not None and pending[0] is layout
                  and pending[4:] == (ox, oy))
        if active:
            self._link_dragged = (self._link_dragged or suppress_links
                                  or (mx - pending[2]) ** 2 + (my - pending[3]) ** 2 > 16.0)
            if released or not imgui.is_mouse_down(_MOUSE_LEFT):
                self._link_press = None
        if not window_hovered or not layout.links:
            return -1
        # 鼠标不在本块范围内直接放弃, 避免逐链接扫描
        if not (ox <= mx <= ox + layout.width and oy <= my <= oy + layout.height):
            return -1
        for area in layout.links:
            ax = ox + area.x
            ay = oy + area.y
            if ax <= mx <= ax + area.w and ay <= my <= ay + area.h:
                if not suppress_links:
                    imgui.set_mouse_cursor(_CURSOR_HAND)
                    request_item_tooltip(area.url)
                if imgui.is_mouse_clicked(_MOUSE_LEFT) and not suppress_links:
                    self._link_press = (layout, area.gid, mx, my, ox, oy)
                    self._link_dragged = False
                if (released and active and not self._link_dragged and not suppress_links
                        and pending[1] == area.gid):
                    _open_link(area.url)
                return area.gid
        return -1

    # ------------------------------------------------------------------
    def _draw_copies(
        self,
        style: MarkdownStyle,
        dl,
        layout: MarkdownLayout,
        key: tuple,
        ox: float,
        oy: float,
        clip_y0: float,
        clip_y1: float,
        window_hovered: bool,
    ) -> None:
        if not layout.copies:
            return
        now = time.monotonic()
        mx, my = imgui.get_mouse_pos() if window_hovered else (-1e9, -1e9)
        for index, cp in enumerate(layout.copies):
            by = oy + cp.y
            if by > clip_y1 or by + cp.h < clip_y0:
                continue
            bx = ox + cp.x
            hovered = bx <= mx <= bx + cp.w and by <= my <= by + cp.h
            copied = self._copied_key == (key, index) and now < self._copied_until
            if hovered:
                dl.add_rect_filled((bx, by), (bx + cp.w, by + cp.h), style.inline_code_bg, 5.0)
                if imgui.is_mouse_clicked(_MOUSE_LEFT):
                    bpy.context.window_manager.clipboard = cp.code
                    self._copied_key = (key, index)
                    self._copied_until = now + _COPIED_FLASH
                    copied = True
            label = cp.label_done if copied else cp.label_normal
            label_w = cp.label_done_w if copied else cp.label_normal_w
            alpha = 0.9 if (hovered or copied) else 0.45
            dl.add_text(
                style.body_font,
                cp.label_size,
                (bx + (cp.w - label_w) * 0.5, by + (cp.h - cp.label_size) * 0.5),
                imgui.get_color_u32((1.0, 1.0, 1.0, alpha)),
                label,
            )
