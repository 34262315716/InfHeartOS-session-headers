"""上下文菜单核心层：MenuItem 数据类和统一渲染器。

合并了历史项菜单和参考图菜单的绘制逻辑，提供统一的渲染接口。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from ..gui.app.renderer import imgui
from ..gui.app.scale import GLOBAL_SCALE
from ..gui.app.themes import get_theme
from ..gui.app.themes.const import _TRANSPARENT
from ..gui.app.themes.presentation import is_palette_theme, workspace_colors
from ..gui.texture import TexturePool
from ..gui.tooltip import draw_text_tooltip
from ..gui.paint import draw_ellipsized_text
from ..gui.widgets import CustomWidgets
from ...i18n import _T

if TYPE_CHECKING:
    from ..studio import AIStudio


@dataclass
class MenuItem:
    """单个菜单项的描述。"""

    name: str
    display_name: str
    icon: Optional[str] = None
    category: str = ""
    category_color: tuple = (1.0, 1.0, 1.0, 1.0)
    enabled: bool = True
    execute: Callable[[Any, "AIStudio"], None] = lambda context, app: None
    tooltips: list[str] = field(default_factory=list)
    cost_display: Optional[Callable[[Dict[str, Any]], str]] = None
    is_running: bool = False  # 是否正在运行(显示旋转动画)
    title: str = ""  # tooltip 标题，默认使用 display_name


_PER_USE_PRICE = re.compile(r"\d+(?:\.\d+)?(?:-\d+(?:\.\d+)?)?")


def menu_item_label(item: MenuItem, pricing_ctx: Optional[Dict[str, Any]]) -> str:
    """Localized label with the cost folded in: ``Regenerate (2/use)``, ``Prompt Reverse (Usage)``.

    Free items and unresolved prices (``""``, ``"0"``, ``"?"``) keep the bare name.
    """
    name = _T(item.display_name)
    cost = item.cost_display(pricing_ctx) if item.cost_display and pricing_ctx is not None else ""
    if not cost or cost in {"0", "?"}:
        return name
    if _PER_USE_PRICE.fullmatch(cost):
        return _T("{name} ({cost}/use)").format(name=name, cost=cost)
    return _T("{name} ({cost})").format(name=name, cost=cost)


class ContextMenuRenderer:
    """统一的上下文菜单渲染器。

    合并了历史项菜单和参考图菜单的绘制逻辑，支持：
    - 分类显示
    - 图标、色条、禁用状态
    - 费用并入名称(如 ``再次生成(2/次)``)
    - 运行状态动画
    - tooltip 提示
    """

    POPUP_WIDTH = 220.0
    WINDOW_PADDING = 8.0
    ITEM_SPACING_Y = 6.0
    ROW_HEIGHT = 44.0
    CATEGORY_FONT_SIZE = 18.0

    @classmethod
    def estimate_popup_size(cls, items: List[MenuItem],
                            pricing_ctx: Optional[Dict[str, Any]] = None) -> tuple[float, float]:
        """Return a conservative auto-fit size for pre-begin safe placement."""
        scale = GLOBAL_SCALE
        item_count = len(items)
        category_count = 0
        current_category: str | None = None
        for item in items:
            if item.category != current_category:
                current_category = item.category
                if current_category:
                    category_count += 1

        pad = cls.WINDOW_PADDING * scale
        spacing = cls.ITEM_SPACING_Y * scale
        height = pad * 2.0
        if item_count:
            height += item_count * cls.ROW_HEIGHT * scale
            height += max(0, item_count - 1) * spacing
        if category_count:
            height += category_count * (cls.CATEGORY_FONT_SIZE * scale + spacing)
            height += max(0, category_count - 1) * spacing

        # Cover popup borders and binding-specific spacing without letting the
        # first visible frame escape the viewport safe rect.
        height += spacing * 2.0 + 2.0 * scale
        # Localized labels can be much wider than their English source. Keep
        # icon/label padding outside the measured text; the manager still
        # clamps this preferred width to the viewport's safe rectangle.
        widest = max((imgui.calc_text_size(menu_item_label(item, pricing_ctx))[0] for item in items), default=0.0)
        preferred_width = max(cls.POPUP_WIDTH * scale, pad * 2 + 59 * scale + widest)
        return preferred_width, height

    @staticmethod
    def begin_popup_style():
        """推入上下文菜单的统一样式。"""
        scale = GLOBAL_SCALE
        pad = ContextMenuRenderer.WINDOW_PADDING * scale
        theme = get_theme()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (pad, pad))
        imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (0, 0))
        imgui.push_style_var(
            imgui.StyleVar.ITEM_SPACING,
            (0, ContextMenuRenderer.ITEM_SPACING_Y * scale),
        )
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.card)
        rounding = (theme.radius.control_inner if theme.radius.corner_style != "THEME"
                    else 12 * scale)
        imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, rounding)
        colors = theme.palette
        imgui.push_style_color(imgui.Col.POPUP_BG, colors.bg_base)
        imgui.push_style_color(imgui.Col.BUTTON, _TRANSPARENT)
        imgui.push_style_color(imgui.Col.BUTTON_ACTIVE,
                               colors.surface_hovered if is_palette_theme(theme) else colors.accent)
        imgui.push_style_color(imgui.Col.BUTTON_HOVERED, colors.surface_hovered)

    @staticmethod
    def end_popup_style():
        """弹出样式栈。"""
        imgui.pop_style_color(4)
        imgui.pop_style_var(5)

    @staticmethod
    def draw_items(
        items: List[MenuItem],
        app: "AIStudio",
        pricing_ctx: Optional[Dict[str, Any]] = None,
        *,
        item_rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] | None = None,
    ) -> Optional[MenuItem]:
        """绘制菜单项列表，返回被点击的项。

        Args:
            items: 菜单项列表
            app: AIStudio 实例
            pricing_ctx: 可选的定价上下文(用于显示费用)
            item_rects: 可选的行位置输出，供宿主输入定位和交互验收使用

        Returns:
            被点击的 MenuItem，如果没有点击则返回 None
        """
        scale = GLOBAL_SCALE
        row_h = ContextMenuRenderer.ROW_HEIGHT * scale
        icon_s = 22 * scale
        bar_w = 3 * scale

        clicked_item: Optional[MenuItem] = None
        current_cat: Optional[str] = None
        theme = get_theme()
        colors = theme.palette
        workspace = workspace_colors(theme)

        for mi in items:
            # 分类标题
            if mi.category != current_cat:
                if current_cat is not None:
                    imgui.spacing()
                current_cat = mi.category
                if current_cat:
                    imgui.push_style_color(imgui.Col.TEXT, colors.text_muted)
                    app.font_manager.push_h3_font(18)
                    imgui.text(_T(current_cat))
                    app.font_manager.pop_font()
                    imgui.pop_style_color()

            clickable = mi.enabled and not mi.is_running

            imgui.push_id(f"##ctx_{mi.name}")
            imgui.set_next_item_allow_overlap()

            if not clickable:
                imgui.push_style_color(imgui.Col.BUTTON, _TRANSPARENT)
                imgui.push_style_color(imgui.Col.BUTTON_ACTIVE, _TRANSPARENT)
                imgui.push_style_color(imgui.Col.BUTTON_HOVERED, _TRANSPARENT)
                imgui.push_style_color(imgui.Col.TEXT, colors.text_disabled)

            clicked = CustomWidgets.button(
                f"##{mi.name}",
                (max(1.0, imgui.get_content_region_avail()[0]), row_h),
                sound_key=mi.name,
            )

            if not clickable:
                imgui.pop_style_color(4)

            pmin = imgui.get_item_rect_min()
            pmax = imgui.get_item_rect_max()
            if item_rects is not None:
                item_rects[mi.name] = (tuple(pmin), tuple(pmax))
            dl = imgui.get_window_draw_list()

            # 分类色条
            bar_color = imgui.get_color_u32(mi.category_color)
            bar_x = pmin[0] + 8 * scale
            bar_top = pmin[1] + 12 * scale
            bar_bot = pmax[1] - 12 * scale
            dl.add_rect_filled(
                (bar_x, bar_top),
                (bar_x + bar_w, bar_bot),
                bar_color,
                rounding=bar_w * 0.5,
            )

            # 图标
            icon_name = mi.icon or "common/status/none"
            icon_id = TexturePool.get_tex_id(icon_name)
            tex = TexturePool.get_tex(icon_id)
            icon_x = bar_x + bar_w + 8 * scale
            icon_cy = (pmin[1] + pmax[1]) * 0.5
            if tex and tex.width > 0 and tex.height > 0:
                tint = imgui.get_color_u32(workspace["menu_icon" if clickable else "menu_disabled_icon"])
                dl.add_image(
                    icon_id,
                    (icon_x, icon_cy - icon_s * 0.5),
                    (icon_x + icon_s, icon_cy + icon_s * 0.5),
                    col=tint,
                )

            # 文字
            text_x = icon_x + icon_s + 8 * scale
            text_color = workspace["menu_text"] if clickable else colors.text_disabled
            label_end = max(text_x, pmax[0] - 10 * scale)
            truncated = draw_ellipsized_text(dl, (text_x, pmin[1]), (label_end, pmax[1]),
                                            menu_item_label(mi, pricing_ctx), text_color)

            # 运行状态动画(旋转圈)
            if mi.is_running:
                icon_cx = icon_x + icon_s * 0.5
                spin_radius = icon_s * 0.55
                t = imgui.get_time()
                start_angle = t * 4.0
                end_angle = start_angle + math.pi * 1.5
                spin_col = imgui.get_color_u32((*workspace["menu_icon"][:3], .9))
                dl.path_clear()
                dl.path_arc_to((icon_cx, icon_cy), spin_radius, start_angle, end_angle, 24)
                dl.path_stroke(spin_col, 0, 2.0)

            # Tooltip 提示
            if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
                if mi.tooltips or truncated:
                    imgui.set_next_window_size((400, 0))
                    title = _T(mi.title or mi.display_name)
                    ContextMenuRenderer._draw_tooltip(app, mi.tooltips, title)

            if clicked and clickable:
                clicked_item = mi

            imgui.pop_id()

        return clicked_item

    @staticmethod
    def _draw_tooltip(app: "AIStudio", tips: list[str], title: str):
        """绘制 tooltip 提示框。"""
        draw_text_tooltip(app, title, tips)
