from __future__ import annotations

import hashlib
from enum import Enum
from typing import TYPE_CHECKING

from slimgui import imgui

from .utils import _T
from ..gui.app.scale import GLOBAL_SCALE
from ..gui.app.style_scopes import push_button_primary
from ..gui.app.themes import get_theme
from ..gui.app.themes.const import _WHITE_OVERLAY
from ..gui.controls import EnumTile, EnumTileStyle, Frame, enum_tile_style, replace
from ..gui.paint import (
    BoxStyle,
    draw_aligned_text,
    draw_capsule_fill,
    draw_circle_filled,
    paint_box,
    stroke_layers,
)
from ..gui.texture import TexturePool
from ..gui.tooltip import BLENDER_TOOLTIP_DELAY_MS, draw_item_tooltip, request_item_tooltip
from ..gui.widgets import CustomWidgets

if TYPE_CHECKING:
    from .app import AIStudio
    from ..config.model_registry import BackendModelChannel, ModelConfig


class ChannelFilterPreset(str, Enum):
    """渠道筛选快速设置预设。"""

    CHEAPEST = "cheapest"
    FASTEST = "fastest"
    STABLEST = "stablest"

    def label(self) -> str:
        return _T(_PRESET_LABEL_KEYS[self])


_PRESET_LABEL_KEYS: dict[ChannelFilterPreset, str] = {
    ChannelFilterPreset.CHEAPEST: "Cheapest",
    ChannelFilterPreset.FASTEST: "Fastest",
    ChannelFilterPreset.STABLEST: "Most Stable",
}


class ChannelFilterPanel:
    """渠道(供应商)筛选面板。

    - 由 GenerationPanel 持有，紧随触发按钮在同一上下文中绘制。
    - 采用 imgui 原生弹窗(open_popup / begin_popup)：打开时锚在 GenerationPanel
      (StudioShell) 右侧，点击外部自动关闭；仅 APPEARING 时设位置，之后仍可拖动。
    - 供应商按钮按后端返回的字典顺序原样展示，不做白名单过滤；路由不可用的渠道
      (没有 Tripo 映射的官渠道)置灰排在同一行末尾, 悬停显示原因, 不可选。
    """

    POPUP_ID = "##ChannelFilterPopup"
    WIDTH = 500
    _PANEL_GAP = 8.0
    # 成功率 / 平均用时为占位数据(后端暂未提供)，可视化满刻度。
    AVG_TIME_FULL_SCALE = 240.0
    _SUCCESS_COLOR = (0.12, 0.78, 0.68, 1.0)
    _TIME_COLOR = (0.26, 0.52, 0.92, 1.0)

    def __init__(
        self,
        app: "AIStudio",
        *,
        ident_suffix: str = "",
        anchor_to_trigger: bool = False,
    ) -> None:
        self.app = app
        self._popup_id = f"{self.POPUP_ID}{ident_suffix}"
        self._button_id = f"##ChannelFilterBtn{ident_suffix}"
        self._anchor_to_trigger = anchor_to_trigger
        self._trigger_min = (0.0, 0.0)
        self._model_name = ""
        self._preset_tile = EnumTile(enum_tile_style(), f"##channel_filter_presets{ident_suffix}").sound("model_select")
        self._provider_tile = EnumTile(enum_tile_style(), f"##channel_filter_providers{ident_suffix}").sound("model_select")
        self._unavailable_tile = EnumTile(enum_tile_style(), f"##channel_filter_unavailable{ident_suffix}")
        # 路由结论缓存: 弹窗每帧绘制, 只有模型 / 渠道对象 / 已注册配置换了才重新问 registry
        self._route_model_name = ""
        self._route_channels: tuple["BackendModelChannel", ...] = ()
        self._route_config: "ModelConfig | None" = None
        self._route_reasons: dict[str, str] = {}

    # ── 触发按钮 + 弹窗(均在模型列表旁、同一上下文中绘制) ────────────

    def draw_trigger_button(
        self,
        model_name: str,
        size: tuple[float, float],
        *,
        anchor_to_trigger: bool | None = None,
    ) -> None:
        if anchor_to_trigger is not None:
            self._anchor_to_trigger = anchor_to_trigger
        is_open = imgui.is_popup_open(self._popup_id) and self._model_name == model_name
        w, h = size
        clicked = CustomWidgets.invisible_button(self._button_id, (w, h), sound_key="model_select")
        hovered = imgui.is_item_hovered()
        active = imgui.is_item_active()
        pmin = imgui.get_item_rect_min()
        pmax = imgui.get_item_rect_max()
        self._trigger_min = pmin

        self._draw_trigger_skin(
            pmin, pmax, hovered=hovered, active=active, is_open=is_open,
            icon_path="panels/channel_filter/model_popup",
        )

        if hovered:
            registry = self.app.model_registry
            selected_channel = registry.get_selected_channel(model_name)
            success_rate, avg_time = self._channel_metrics(model_name, selected_channel)
            channel = registry.get_channel(model_name, selected_channel)
            price_text = self._format_price_config(channel.price_config if channel else {})
            tips = [
                f"{_T('Provider')}: {selected_channel or '-'}",
                f"{_T('Success Rate (12h)')}: {success_rate * 100:.1f}%",
                f"{_T('Avg Time (12h)')}: {avg_time:.1f}s",
                f"{_T('Price (Current)')}: {price_text}",
            ]
            reason = self._route_unavailable_reasons(model_name, registry.get_image_channels(model_name)).get(selected_channel, "")
            if reason:
                tips.append(f"{_T('Unavailable')}: {_T(reason)}")
            draw_item_tooltip(
                self.app,
                _T("Provider Filter"),
                tuple(tips),
                hover_key="channel_filter:trigger",
                hover_delay_ms=BLENDER_TOOLTIP_DELAY_MS,
                preferred="BELOW",
                align="CENTER",
            )
        if clicked:
            self._model_name = model_name
            imgui.open_popup(self._popup_id)

        self._draw_popup()

    def draw_icon_button(
        self,
        ident: str,
        icon_path: str,
        size: tuple[float, float],
        *,
        sound_key: str = "",
    ) -> tuple[bool, bool, tuple[float, float], tuple[float, float]]:
        clicked = CustomWidgets.invisible_button(ident, size, sound_key=sound_key)
        hovered = imgui.is_item_hovered()
        pmin = tuple(imgui.get_item_rect_min())
        pmax = tuple(imgui.get_item_rect_max())
        self._draw_trigger_skin(
            pmin,
            pmax,
            hovered=hovered,
            active=imgui.is_item_active(),
            is_open=False,
            icon_path=icon_path,
        )
        return clicked, hovered, pmin, pmax

    def _draw_trigger_skin(
        self,
        pmin: tuple[float, float],
        pmax: tuple[float, float],
        *,
        hovered: bool,
        active: bool,
        is_open: bool,
        icon_path: str,
    ) -> None:
        """同心圆入口按钮：描边颜色与线宽全部来自主题 token。"""
        theme = get_theme()
        dl = imgui.get_window_draw_list()
        w = pmax[0] - pmin[0]
        h = pmax[1] - pmin[1]
        side = min(w, h)
        cx = pmin[0] + w * 0.5
        cy = pmin[1] + h * 0.5
        radius = side * 0.5

        stroke = theme.controls.dropdown.popup_stroke
        outer = theme.palette.bg_base
        outer_w = stroke.thickness
        ring = theme.palette.border
        ring_w = stroke.thickness
        inner_gap_w = ring_w * 2
        inner_gap = theme.palette.bg_base
        inner = theme.controls.buttons.selected.fill.normal if is_open else theme.palette.input_area_bg
        if active:
            inner = theme.controls.buttons.selected.fill.pressed if is_open else theme.palette.surface
        elif hovered:
            inner = theme.controls.buttons.selected.fill.hovered if is_open else theme.palette.surface_hovered

        center = (cx, cy)
        draw_circle_filled(dl, center, radius, outer)
        radius = max(0.0, radius - outer_w)
        draw_circle_filled(dl, center, radius, ring)
        radius = max(0.0, radius - ring_w)
        draw_circle_filled(dl, center, radius, inner_gap)
        radius = max(0.0, radius - inner_gap_w)
        draw_circle_filled(dl, center, radius, inner)

        icon_id = TexturePool.get_tex_id(icon_path)
        tex = TexturePool.get_tex(icon_id)
        icon_h = side * 0.38
        icon_w = icon_h * (tex.width / max(tex.height, 1)) if tex else icon_h
        icon_min = (cx - icon_w * 0.5, cy - icon_h * 0.5)
        icon_max = (cx + icon_w * 0.5, cy + icon_h * 0.5)
        alpha = 1.0 if (hovered or active or is_open) else 0.9
        dl.add_image(icon_id, icon_min, icon_max, col=imgui.get_color_u32((1, 1, 1, alpha)))

    def _draw_popup(self) -> None:
        channels = self.app.model_registry.get_image_channels(self._model_name)
        if not channels:
            return

        width = self.WIDTH * GLOBAL_SCALE
        # 打开时锚到 GenerationPanel 右侧；不每帧锁定，弹出后仍可拖动。
        gap = self._PANEL_GAP * GLOBAL_SCALE
        if self._anchor_to_trigger:
            popup_x = max(0.0, self._trigger_min[0] - width - gap)
            popup_y = self._trigger_min[1]
        else:
            win_rect = self.app.studio_shell.win_rect
            popup_x = win_rect[0] + win_rect[2] + gap
            popup_y = win_rect[1]
        imgui.set_next_window_pos((popup_x, popup_y), imgui.Cond.APPEARING)
        imgui.set_next_window_size((width, 0), imgui.Cond.ALWAYS)

        theme = get_theme()
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.card)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (14 * GLOBAL_SCALE, 14 * GLOBAL_SCALE))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (8 * GLOBAL_SCALE, 8 * GLOBAL_SCALE))
        imgui.push_style_color(imgui.Col.POPUP_BG, theme.palette.bg_base)

        opened = imgui.begin_popup(self._popup_id)
        if opened:
            imgui.push_style_var(imgui.StyleVar.BUTTON_TEXT_ALIGN, (0.5, 0.5))
            imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, 8 * GLOBAL_SCALE)
            imgui.push_style_var_y(imgui.StyleVar.FRAME_PADDING, 8 * GLOBAL_SCALE)
            self._draw_content(self._model_name, channels)
            imgui.pop_style_var(3)
            imgui.end_popup()

        imgui.pop_style_color(1)
        imgui.pop_style_var(3)

    # ── 内容 ────────────────────────────────────────────────────────

    def _draw_content(self, model_name: str, channels: list["BackendModelChannel"]) -> None:
        registry = self.app.model_registry
        selected = registry.get_selected_channel(model_name)
        theme = get_theme()

        # 面板内所有文字统一使用 h2 字体。
        self.app.font_manager.push_h2_font()
        line_h = imgui.get_text_line_height()
        avail_w = imgui.get_content_region_avail()[0]
        section_gap = 4 * GLOBAL_SCALE
        tile_pad = 8 * GLOBAL_SCALE
        tile_spacing = 8 * GLOBAL_SCALE
        item_h = line_h + 16 * GLOBAL_SCALE

        # 路由不可用的渠道不参与快速设置, 也不可点选
        reasons = self._route_unavailable_reasons(model_name, channels)
        routable = [channel for channel in channels if channel.channel not in reasons]
        unavailable = [channel for channel in channels if channel.channel in reasons]

        # 快速设置:块容器 + 平铺描边按钮(无常驻选中态,current=None 使每次点击都触发)
        self._section_title(_T("Quick Settings"), "panels/channel_filter/quick")
        preset_style = replace(enum_tile_style(), item_height=item_h, padding=tile_pad, spacing=tile_spacing)
        presets = [(preset, preset.label()) for preset in ChannelFilterPreset]
        clicked, preset = self._preset_tile.style(preset_style).render(presets, None)
        if clicked:
            target = self._pick_preset_channel(model_name, routable, preset)
            if target:
                self._apply_channel(model_name, target)

        # 供应商:按后端字典顺序原样展示所有渠道,选中项以主题 warning 高亮;
        # 不可用的渠道置灰排在同一行末尾, 悬停给出原因
        imgui.dummy((0, section_gap))
        self._section_title(_T("Provider"), "panels/channel_filter/provider")
        provider_style = replace(
            enum_tile_style(active=theme.palette.warning, text_active=theme.palette.bg_base),
            item_height=item_h,
            padding=tile_pad,
            spacing=tile_spacing,
        )
        unavailable_w = 0.0
        if routable:
            items = [(channel.channel, channel.channel) for channel in routable]
            tile = self._provider_tile.style(provider_style)
            if unavailable:
                shared_w = avail_w - tile_spacing
                unavailable_w = shared_w * len(unavailable) / len(channels)
                tile = tile.size(shared_w - unavailable_w, 0)
            changed, new_channel = tile.render(items, selected)
            if changed:
                self._apply_channel(model_name, new_channel)
        if unavailable:
            if routable:
                imgui.same_line(0, tile_spacing)
            self._draw_unavailable_channels(unavailable, provider_style, unavailable_w)

        selected = registry.get_selected_channel(model_name)
        success_rate, avg_time = self._channel_metrics(model_name, selected)

        # 成功率
        imgui.dummy((0, section_gap))
        self._section_title(_T("Success Rate (12h)"), "panels/channel_filter/success")
        success_color = theme.palette.success if theme.name == "neon" else self._SUCCESS_COLOR
        self._draw_metric_bar(success_rate, success_color, f"{success_rate * 100:.1f}%", line_h)

        # 平均用时
        imgui.dummy((0, section_gap))
        self._section_title(_T("Avg Time (12h)"), "panels/channel_filter/time")
        self._draw_metric_bar(min(avg_time / self.AVG_TIME_FULL_SCALE, 1.0), self._TIME_COLOR, f"{avg_time:.1f}s", line_h)

        # 价格
        imgui.dummy((0, section_gap))
        self._section_title(_T("Price (Current)"), "panels/channel_filter/price")
        channel = registry.get_channel(model_name, selected)
        self._draw_price_box(self._format_price_config(channel.price_config if channel else {}), line_h)

        # 确认
        imgui.dummy((0, section_gap))
        if self._draw_confirm_button(avail_w, line_h + 28 * GLOBAL_SCALE):
            imgui.close_current_popup()

        self.app.font_manager.pop_font()

    def _draw_confirm_button(self, width: float, height: float) -> bool:
        """确认按钮：胶囊 Frame + 半透明覆盖环，内部主色按钮，图标 + 文字整体居中。"""
        theme = get_theme()
        label = _T("Confirm")
        ring_w = 4 * GLOBAL_SCALE
        fr = (
            Frame(BoxStyle(height * 0.5, strokes=stroke_layers(theme.controls.window.stroke)))
            .size(width, height)
            .overlay((_WHITE_OVERLAY, ring_w))
            .push()
        )
        confirm_scope = push_button_primary()
        clicked = CustomWidgets.button("##ChannelFilterConfirm", fr.content_size, sound_key="generate")
        confirm_scope.pop()

        pmin = imgui.get_item_rect_min()
        pmax = imgui.get_item_rect_max()
        text_size = imgui.calc_text_size(label)

        icon_id = TexturePool.get_tex_id("panels/channel_filter/confirm")
        tex = TexturePool.get_tex(icon_id)
        icon_h = text_size[1]
        icon_w = tex.width * (icon_h / max(tex.height, 1))
        gap = 8 * GLOBAL_SCALE

        content_w = icon_w + gap + text_size[0]
        cx = (pmin[0] + pmax[0]) * 0.5
        cy = (pmin[1] + pmax[1]) * 0.5
        start_x = cx - content_w * 0.5
        icon_y = cy - icon_h * 0.5
        text_y = cy - text_size[1] * 0.5

        dl = imgui.get_window_draw_list()
        dl.add_image(icon_id, (start_x, icon_y), (start_x + icon_w, icon_y + icon_h), col=imgui.get_color_u32((1, 1, 1, 1)))
        text_col = imgui.get_color_u32(theme.controls.buttons.primary.label.normal)
        dl.add_text((start_x + icon_w + gap, text_y), text_col, label)
        fr.pop()
        return clicked

    # ── 绘制辅助 ────────────────────────────────────────────────────

    def _section_title(self, text: str, icon: str) -> None:
        """小节标题：左侧图标 + h2 文字(沿用当前字体)。

        图标的视觉高度对齐文字高度：行高包含行间距，字形实际高度更小，
        因此图标按行高的 0.8 缩放并垂直居中，避免显得比文字高。
        """
        icon_id = TexturePool.get_tex_id(icon)
        tex = TexturePool.get_tex(icon_id)
        line_h = imgui.get_text_line_height()
        icon_h = line_h * 0.8
        iw = tex.width * (icon_h / max(tex.height, 1))
        pos = imgui.get_cursor_screen_pos()
        iy = pos[1] + (line_h - icon_h) * 0.5
        imgui.get_window_draw_list().add_image(
            icon_id, (pos[0], iy), (pos[0] + iw, iy + icon_h), col=imgui.get_color_u32((1, 1, 1, 0.95))
        )
        imgui.dummy((iw, line_h))
        imgui.same_line(0, 8 * GLOBAL_SCALE)
        imgui.text(text)

    # 容器/轨道描边线宽(与 EnumTile 容器描边一致)。
    _RING_WIDTH = 3.0
    _TRACK_RING_WIDTH = 2.0

    def _draw_metric_bar(self, fraction: float, color: tuple, value_text: str, line_h: float) -> None:
        """指标行：描边容器内左侧细胶囊进度条 + 右侧数值文字。"""
        aw = imgui.get_content_region_avail()[0]
        h = line_h + 22 * GLOBAL_SCALE
        pad_x = 14 * GLOBAL_SCALE
        gap = 12 * GLOBAL_SCALE
        fr = Frame(BoxStyle(h * 0.5)).size(aw, h).overlay((_WHITE_OVERLAY, self._RING_WIDTH)).push()
        cmin, cmax = fr.content_min, fr.content_max
        dl = imgui.get_window_draw_list()

        ts = imgui.calc_text_size(value_text)
        cy = (cmin[1] + cmax[1]) * 0.5
        bar_h = max(6.0, line_h * 0.6)
        bmin = (cmin[0] + pad_x, cy - bar_h * 0.5)
        bmax = (cmax[0] - pad_x - ts[0] - gap, cy + bar_h * 0.5)
        if bmax[0] > bmin[0]:
            track = BoxStyle(
                bar_h * 0.5,
                fill=(1, 1, 1, 0.08),
                strokes=((_WHITE_OVERLAY, self._TRACK_RING_WIDTH),),
            )
            tmin, tmax = paint_box(dl, bmin, bmax, track)
            frac = max(0.0, min(1.0, fraction))
            draw_capsule_fill(dl, tmin, tmax, frac, color, bar_h * 0.5 - self._TRACK_RING_WIDTH)

        tx = cmax[0] - pad_x - ts[0]
        dl.add_text((tx, cy - ts[1] * 0.5), imgui.get_color_u32((1, 1, 1, 0.95)), value_text)
        fr.pop()

    def _draw_price_box(self, price_text: str, line_h: float) -> None:
        """价格行：描边容器内再嵌一个描边胶囊，文字居中。"""
        aw = imgui.get_content_region_avail()[0]
        h = line_h + 26 * GLOBAL_SCALE
        inset = 6 * GLOBAL_SCALE
        fr = Frame(BoxStyle(h * 0.5)).size(aw, h).overlay((_WHITE_OVERLAY, self._RING_WIDTH)).push()
        cmin, cmax = fr.content_min, fr.content_max
        dl = imgui.get_window_draw_list()

        pmin = (cmin[0] + inset, cmin[1] + inset)
        pmax = (cmax[0] - inset, cmax[1] - inset)
        inner_h = pmax[1] - pmin[1]
        inner = BoxStyle(
            inner_h * 0.5,
            fill=(1, 1, 1, 0.06),
            strokes=((_WHITE_OVERLAY, self._RING_WIDTH),),
        )
        paint_box(dl, pmin, pmax, inner)
        draw_aligned_text(dl, pmin, pmax, price_text, (1, 1, 1, 0.92))
        fr.pop()

    def _draw_unavailable_channels(
        self,
        channels: list["BackendModelChannel"],
        style: EnumTileStyle,
        width: float,
    ) -> None:
        """置灰的不可用渠道组: 禁用态平铺(不响应点击), 悬停时给出原因; ``width`` 为 0 时占满剩余宽度。"""
        items = [(channel.channel, channel.channel) for channel in channels]
        tile = self._unavailable_tile.style(style)
        if width > 0:
            tile = tile.size(width, 0)
        imgui.begin_disabled()
        tile.render(items, None)
        imgui.end_disabled()
        if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
            reasons = {self._route_reasons.get(channel.channel, "") for channel in channels}
            request_item_tooltip("\n".join(_T(reason) for reason in sorted(reasons) if reason))

    # ── 数据辅助 ────────────────────────────────────────────────────

    def _route_unavailable_reasons(
        self,
        model_name: str,
        channels: list["BackendModelChannel"],
    ) -> dict[str, str]:
        """渠道名 → 不可用原因 msgid(可用的渠道不在其中)。

        registry 每次判定都要重建一份配置, 因此按模型名、渠道对象与当前已注册配置的
        同一性缓存; 三者都没换(``is`` 判同)时直接复用上一帧的结论。
        """
        registry = self.app.model_registry
        config = registry.models.get(model_name)
        current = tuple(channels)
        unchanged = (
            model_name == self._route_model_name
            and config is self._route_config
            and len(current) == len(self._route_channels)
            and all(new is old for new, old in zip(current, self._route_channels))
        )
        if not unchanged:
            self._route_model_name = model_name
            self._route_config = config
            self._route_channels = current
            self._route_reasons = {}
            for channel in current:
                reason = registry.route_unavailable_reason(model_name, channel.channel)
                if reason:
                    self._route_reasons[channel.channel] = reason
        return self._route_reasons

    def _apply_channel(self, model_name: str, channel_name: str) -> None:
        """切换渠道并刷新当前 Client 配置，使价格 / 参数选项即时生效。"""
        if not self.app.model_registry.select_channel(model_name, channel_name):
            return
        if self.app.active_client == model_name:
            self.app.select_active_client(model_name)

    def _pick_preset_channel(
        self,
        model_name: str,
        channels: list["BackendModelChannel"],
        preset: ChannelFilterPreset,
    ) -> str:
        if not channels:
            return ""
        match preset:
            case ChannelFilterPreset.CHEAPEST:
                return min(channels, key=lambda c: self._representative_price(c.price_config)).channel
            case ChannelFilterPreset.FASTEST:
                return min(channels, key=lambda c: self._channel_metrics(model_name, c.channel)[1]).channel
            case ChannelFilterPreset.STABLEST:
                return max(channels, key=lambda c: self._channel_metrics(model_name, c.channel)[0]).channel
        return channels[0].channel

    def _channel_metrics(self, model_name: str, channel: str) -> tuple[float, float]:
        """渠道成功率 / 平均用时的占位数据(按模型+渠道确定，保证稳定)。"""
        if not channel:
            return 0.0, 0.0
        seed = self._seed(model_name, channel)
        success_rate = 0.70 + (seed % 300) / 1000.0  # 0.700 ~ 0.999
        avg_time = 60.0 + (seed % 1500) / 10.0  # 60.0s ~ 209.9s
        return success_rate, avg_time

    @staticmethod
    def _seed(*parts: str) -> int:
        digest = hashlib.md5(":".join(parts).encode("utf-8")).hexdigest()
        return int(digest[:8], 16)

    @staticmethod
    def _representative_price(price_config: dict) -> float:
        if not price_config:
            return float("inf")
        for key in ("1K", "0.5K", "2K", "4K"):
            value = price_config.get(key)
            if isinstance(value, (int, float)):
                return float(value)
        numeric = [float(v) for v in price_config.values() if isinstance(v, (int, float))]
        return min(numeric) if numeric else float("inf")

    @staticmethod
    def _format_price_config(price_config: dict) -> str:
        if not price_config:
            return "-"
        order = ["0.5K", "1K", "2K", "4K"]
        keys = [k for k in order if k in price_config]
        keys += [k for k in price_config if k not in order]
        return "  ".join(f"{k}\u2192{price_config[k]}" for k in keys)
