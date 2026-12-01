from __future__ import annotations

import colorsys

import bpy
from .app.renderer import imgui
from .app.themes import get_theme
from .paint import (
    draw_smooth_gradient_rect_filled,
    draw_smooth_rect,
    draw_smooth_rect_filled,
)
from .texture import TexturePool
from .tooltip import request_item_tooltip
from ..audio.sound_manager import SoundManager
from ...i18n import _T

_PICKER_WIDTH = 400.0
_WHEEL_PANEL_PAD = 10.0
_WHEEL_PANEL_ROUNDING = 14.0
_SLIDER_ROW_H = 36.0
_SLIDER_HANDLE_R = 13.0
_SLIDER_HANDLE_STROKE = 3.0
_SLIDER_HANDLE_INNER_R = 8.0
_SLIDER_LABEL_W = 20.0
_SLIDER_LABEL_GAP = 12.0
_SLIDER_ROW_GAP = 10.0
_FOOTER_ROW_H = 40.0
_FOOTER_EYEDROP_BTN = _FOOTER_ROW_H
_FOOTER_SWATCH_D = 36.0
_FOOTER_GAP = 12.0
_FOOTER_EYEDROP_ICON_SCALE = 0.9
_FOOTER_EYEDROP_ROUNDING = 10.0
_SECTION_GAP = 16.0
_POPUP_PAD = 18.0
_POPUP_ROUNDING = 14.0
_CHECKER_CELL = 5.0
# S 低于此阈值时 RGB 不含色相信息，单独记忆 H 避免调 H 滑条回弹
_HUE_MEMORY_EPS = 1e-4
_EYEDROPPER_ICON = "common/actions/eyedropper"


def _linear_to_srgb_channel(c: float) -> float:
    """与 Blender BKE 一致的 IEC 61966-2-1 转换。"""
    c = max(0.0, float(c))
    if c <= 0.0031308:
        return 12.92 * c
    return min(1.0, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def _srgb_to_linear_channel(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def _linear_rgba_to_picker(rgba: list[float] | tuple[float, ...]) -> list[float]:
    """Blender socket 线性 RGB → ImGui/Hex 使用的 sRGB。"""
    r = _linear_to_srgb_channel(rgba[0])
    g = _linear_to_srgb_channel(rgba[1])
    b = _linear_to_srgb_channel(rgba[2])
    if len(rgba) >= 4:
        return [r, g, b, float(rgba[3])]
    return [r, g, b]


def _picker_rgba_to_linear(rgba: list[float] | tuple[float, ...]) -> tuple[float, ...]:
    """ImGui/Hex sRGB → Blender socket 线性 RGB。"""
    r = _srgb_to_linear_channel(rgba[0])
    g = _srgb_to_linear_channel(rgba[1])
    b = _srgb_to_linear_channel(rgba[2])
    if len(rgba) >= 4:
        return (r, g, b, float(rgba[3]))
    return (r, g, b)


def _play_hover_sound() -> None:
    sm = SoundManager.get_instance()
    item_id = imgui.get_item_id()
    if imgui.is_item_hovered():
        sm.play_ui_sound(widget_type="button", interaction="hover", item_id=item_id)
    else:
        sm.clear_hover(item_id)


def _color_components_changed(
    old: tuple[float, ...] | list[float],
    new: tuple[float, ...] | list[float],
    *,
    eps: float = 1e-5,
) -> bool:
    if len(old) != len(new):
        return True
    return any(abs(float(a) - float(b)) > eps for a, b in zip(old, new))


def _play_wheel_change_sound(old: tuple[float, ...] | None, new: list[float]) -> None:
    """色盘拖拽/点击改色时播放与滑条一致的音效。"""
    if old is None or not _color_components_changed(old, new):
        return
    sm = SoundManager.get_instance()
    if imgui.is_item_activated():
        sm.play_ui_sound(widget_type="button", interaction="click")
        return
    if imgui.is_item_active():
        io = imgui.get_io()
        if abs(io.mouse_delta[0]) + abs(io.mouse_delta[1]) > 0.0:
            sm.play_slider_drag()


class ColorPickerPopup:
    """弹出式拾色器：色环 + 自定义 HSVA 条 + 预览/Hex 底栏。"""

    _color_bufs: dict[str, list[float]] = {}
    _hex_bufs: dict[str, str] = {}
    _hue_bufs: dict[str, float] = {}

    @classmethod
    def draw_swatch(
        cls,
        label: str,
        color: tuple[float, ...] | list[float],
        *,
        width: float | None = None,
        height: float | None = None,
        show_alpha: bool = True,
        popup_id: str | None = None,
        context: bpy.types.Context | None = None,
        linear_color: bool = True,
    ) -> tuple[bool, tuple[float, ...]]:
        width = max(
            1.0,
            float(width)
            if width is not None
            else float(imgui.get_content_region_avail()[0]),
        )
        row_h = max(imgui.get_text_line_height() * 1.6, 26.0) if height is None else max(1.0, float(height))
        popup_id = popup_id or label

        if len(color) >= 4:
            rgba = [float(color[0]), float(color[1]), float(color[2]), float(color[3])]
        else:
            rgba = [float(color[0]), float(color[1]), float(color[2]), 1.0]
        if not show_alpha:
            rgba = rgba[:3]

        picker_rgba = _linear_rgba_to_picker(rgba) if linear_color else list(rgba)
        dr = max(0.0, min(1.0, float(picker_rgba[0])))
        dg = max(0.0, min(1.0, float(picker_rgba[1])))
        db = max(0.0, min(1.0, float(picker_rgba[2])))
        da = max(0.0, min(1.0, float(picker_rgba[3]))) if len(picker_rgba) >= 4 else 1.0
        rounding = min(6.0, row_h * 0.25)

        flags = imgui.ColorEditFlags.NO_TOOLTIP | imgui.ColorEditFlags.NO_DRAG_DROP
        if show_alpha:
            flags |= imgui.ColorEditFlags.ALPHA_PREVIEW_HALF
        else:
            flags |= imgui.ColorEditFlags.NO_ALPHA
        imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, rounding)
        imgui.color_button(f"##{label}_swatch", (dr, dg, db, da), flags, (width, row_h))
        imgui.pop_style_var()
        clicked = imgui.is_item_clicked()
        hovered = imgui.is_item_hovered()
        _play_hover_sound()
        p_min = imgui.get_item_rect_min()
        p_max = imgui.get_item_rect_max()
        dl = imgui.get_window_draw_list()
        if hovered:
            draw_smooth_rect(
                dl,
                p_min,
                p_max,
                imgui.get_color_u32((1.0, 1.0, 1.0, 0.35)),
                rounding,
                1.5,
                target="controls",
            )

        changed = False
        new_col = tuple(rgba)

        if clicked:
            SoundManager.get_instance().play_ui_sound(widget_type="button", interaction="click")
            imgui.set_next_window_size((_PICKER_WIDTH + _POPUP_PAD * 2, 0.0))
            imgui.open_popup(popup_id)

        # Window style is read when the popup begins, so the picker owns it here instead of
        # inheriting whatever the host panel scope pushed (HDR panel vs image editor).
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (_POPUP_PAD, _POPUP_PAD))
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, _POPUP_ROUNDING)
        imgui.push_style_color(imgui.Col.POPUP_BG, get_theme().controls.dropdown.popup_bg)
        opened = imgui.begin_popup(popup_id)
        imgui.pop_style_color()
        imgui.pop_style_var(2)
        if opened:
            changed, picker_out = cls._draw_popup(
                popup_id,
                label,
                picker_rgba,
                show_alpha=show_alpha,
                context=context,
                linear_color=linear_color,
            )
            imgui.end_popup()
            if changed:
                new_col = _picker_rgba_to_linear(picker_out) if linear_color else picker_out
        elif popup_id in cls._color_bufs:
            cls._drop_popup_state(popup_id)

        return changed, new_col

    @classmethod
    def _draw_popup(
        cls,
        popup_id: str,
        label: str,
        rgba: list[float],
        *,
        show_alpha: bool,
        context: bpy.types.Context | None,
        linear_color: bool = True,
    ) -> tuple[bool, tuple[float, ...]]:
        from .color_eyedropper import poll_scratch_for_popup, tick_eyedropper_release

        tick_eyedropper_release(imgui.get_io().mouse_down[0])

        if imgui.is_window_appearing() or popup_id not in cls._color_bufs:
            cls._color_bufs[popup_id] = list(rgba)
            h0, s0, _ = cls._hsv_from_buf(cls._color_bufs[popup_id])
            if s0 >= _HUE_MEMORY_EPS or popup_id not in cls._hue_bufs:
                cls._remember_hue(popup_id, h0)
        buf = cls._color_bufs[popup_id]

        imgui.dummy((_PICKER_WIDTH, 0.0))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (0.0, 0.0))

        theme = get_theme()
        c_changed = cls._draw_wheel_panel(
            popup_id, label, buf, theme=theme, show_alpha=show_alpha
        )

        imgui.dummy((0.0, _SECTION_GAP))
        hsva_changed = cls._draw_hsva_sliders(popup_id, buf, show_alpha=show_alpha)

        linear_cur = _picker_rgba_to_linear(buf) if linear_color else tuple(float(c) for c in buf)
        e_changed, e_col = poll_scratch_for_popup(popup_id, linear_cur, show_alpha=show_alpha)
        footer_changed = cls._draw_footer(
            popup_id,
            buf,
            theme=theme,
            show_alpha=show_alpha,
            context=context,
            linear_color=linear_color,
        )

        imgui.pop_style_var()

        changed = False
        new_col = tuple(float(c) for c in buf)
        if e_changed:
            if linear_color:
                buf[:] = list(_linear_rgba_to_picker(e_col))[: len(buf)]
            else:
                buf[:] = list(e_col)[: len(buf)]
            changed = True
            new_col = tuple(float(c) for c in buf)
        elif hsva_changed or footer_changed:
            changed = True
            new_col = tuple(float(c) for c in buf)
        elif c_changed:
            changed = True
            new_col = tuple(float(c) for c in buf)

        return changed, new_col

    @classmethod
    def _inside_circle(cls, px: float, py: float, cx: float, cy: float, radius: float) -> bool:
        dx = px - cx
        dy = py - cy
        return dx * dx + dy * dy <= radius * radius

    @classmethod
    def _draw_checkerboard_circle(cls, dl, cx: float, cy: float, radius: float) -> None:
        """仅在圆内绘制透明底棋盘格，避免方形棋盘在圆角外露出。"""
        cell = _CHECKER_CELL
        light = imgui.get_color_u32((0.58, 0.58, 0.58, 1.0))
        dark = imgui.get_color_u32((0.38, 0.38, 0.38, 1.0))
        x0, y0 = cx - radius, cy - radius
        x1, y1 = cx + radius, cy + radius
        row = 0
        y = y0
        while y < y1:
            y_end = min(y + cell, y1)
            cy_cell = (y + y_end) * 0.5
            col = 0
            x = x0
            while x < x1:
                x_end = min(x + cell, x1)
                cx_cell = (x + x_end) * 0.5
                if cls._inside_circle(cx_cell, cy_cell, cx, cy, radius):
                    dl.add_rect_filled((x, y), (x_end, y_end), light if (row + col) % 2 == 0 else dark)
                x += cell
                col += 1
            y += cell
            row += 1

    @classmethod
    def _draw_checkerboard(cls, dl, x0: float, y0: float, x1: float, y1: float) -> None:
        cell = _CHECKER_CELL
        light = imgui.get_color_u32((0.58, 0.58, 0.58, 1.0))
        dark = imgui.get_color_u32((0.38, 0.38, 0.38, 1.0))
        row = 0
        y = y0
        while y < y1:
            y_end = min(y + cell, y1)
            col = 0
            x = x0
            while x < x1:
                x_end = min(x + cell, x1)
                dl.add_rect_filled((x, y), (x_end, y_end), light if (row + col) % 2 == 0 else dark)
                x += cell
                col += 1
            y += cell
            row += 1

    @classmethod
    def _inside_right_rounded_rect(
        cls,
        px: float,
        py: float,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        rounding: float,
    ) -> bool:
        if px < x0 or py < y0 or px > x1 or py > y1:
            return False
        r = min(rounding, (x1 - x0) * 0.5, (y1 - y0) * 0.5)
        if r <= 0.0:
            return True
        if px >= x1 - r and py <= y0 + r:
            dx = px - (x1 - r)
            dy = py - (y0 + r)
            return dx * dx + dy * dy <= r * r
        if px >= x1 - r and py >= y1 - r:
            dx = px - (x1 - r)
            dy = py - (y1 - r)
            return dx * dx + dy * dy <= r * r
        return True

    @classmethod
    def _draw_checkerboard_right_rounded(
        cls,
        dl,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        rounding: float,
    ) -> None:
        cell = _CHECKER_CELL
        light = imgui.get_color_u32((0.58, 0.58, 0.58, 1.0))
        dark = imgui.get_color_u32((0.38, 0.38, 0.38, 1.0))
        row = 0
        y = y0
        while y < y1:
            y_end = min(y + cell, y1)
            cy = (y + y_end) * 0.5
            col = 0
            x = x0
            while x < x1:
                x_end = min(x + cell, x1)
                cx = (x + x_end) * 0.5
                if cls._inside_right_rounded_rect(cx, cy, x0, y0, x1, y1, rounding):
                    dl.add_rect_filled((x, y), (x_end, y_end), light if (row + col) % 2 == 0 else dark)
                x += cell
                col += 1
            y += cell
            row += 1

    @classmethod
    def _draw_color_swatch_bar(
        cls,
        dl,
        p_min: tuple[float, float],
        p_max: tuple[float, float],
        r: float,
        g: float,
        b: float,
        a: float,
        *,
        show_alpha: bool,
        rounding: float,
    ) -> None:
        x0, y0 = p_min
        x1, y1 = p_max
        opaque = cls._u32((r, g, b, 1.0))
        flags = imgui.DrawFlags

        if show_alpha:
            mid_x = (x0 + x1) * 0.5
            dl.add_rect_filled(
                (x0, y0),
                (mid_x, y1),
                opaque,
                rounding,
                flags.ROUND_CORNERS_LEFT,
            )
            cls._draw_checkerboard_right_rounded(dl, mid_x, y0, x1, y1, rounding)
            dl.add_rect_filled(
                (mid_x, y0),
                (x1, y1),
                cls._u32((r, g, b, a)),
                rounding,
                flags.ROUND_CORNERS_RIGHT,
            )
        else:
            dl.add_rect_filled(p_min, p_max, opaque, rounding)

        border = imgui.get_color_u32((0.0, 0.0, 0.0, 0.35))
        draw_smooth_rect(dl, p_min, p_max, border, rounding, 1.0, target="controls")

    @classmethod
    def _wheel_flags(cls) -> int:
        return (
            imgui.ColorEditFlags.PICKER_HUE_WHEEL
            | imgui.ColorEditFlags.NO_SIDE_PREVIEW
            | imgui.ColorEditFlags.NO_SMALL_PREVIEW
            | imgui.ColorEditFlags.NO_INPUTS
            | imgui.ColorEditFlags.NO_LABEL
            | imgui.ColorEditFlags.NO_ALPHA
        )

    @classmethod
    def _draw_wheel_panel(
        cls,
        popup_id: str,
        label: str,
        buf: list[float],
        *,
        theme,
        show_alpha: bool,
    ) -> bool:
        pad = _WHEEL_PANEL_PAD
        square = _PICKER_WIDTH
        card_size = square - pad * 2
        wheel_size = card_size - pad * 2

        row_start = imgui.get_cursor_screen_pos()
        dl = imgui.get_window_draw_list()

        card_start = (row_start[0] + pad, row_start[1] + pad)
        card_end = (card_start[0] + card_size, card_start[1] + card_size)
        card_bg = imgui.get_color_u32(theme.palette.surface_raised)
        draw_smooth_rect_filled(
            dl,
            card_start,
            card_end,
            card_bg,
            _WHEEL_PANEL_ROUNDING,
            target="surfaces",
        )
        draw_smooth_rect(
            dl,
            card_start,
            card_end,
            imgui.get_color_u32((1.0, 1.0, 1.0, 0.08)),
            _WHEEL_PANEL_ROUNDING,
            1.0,
            target="surfaces",
        )

        wheel_pos = (card_start[0] + pad, card_start[1] + pad)
        imgui.set_cursor_screen_pos(wheel_pos)
        imgui.set_next_item_width(wheel_size)
        flags = cls._wheel_flags()
        old_buf = tuple(buf)
        if show_alpha and len(buf) >= 4 and hasattr(imgui, "color_picker4"):
            changed, new_col = imgui.color_picker4(f"##{popup_id}_{label}_wheel", buf, flags)
        elif show_alpha and len(buf) >= 4:
            changed, new_col = imgui.color_edit4(f"##{popup_id}_{label}_wheel", buf, flags)
        else:
            # color_edit3 with NO_INPUTS draws nothing here; the picker draws the same wheel as the alpha path.
            changed, new_col = imgui.color_picker3(f"##{popup_id}_{label}_wheel", tuple(buf[:3]), flags)
            new_col = (*new_col[:3], 1.0)
        _play_hover_sound()

        if changed:
            _play_wheel_change_sound(old_buf, list(new_col)[: len(buf)])
            buf[:] = list(new_col)[: len(buf)]
            wh, ws, _ = cls._hsv_from_buf(buf)
            if ws >= _HUE_MEMORY_EPS:
                cls._remember_hue(popup_id, wh)

        imgui.set_cursor_screen_pos((row_start[0], row_start[1] + square))
        return changed

    @classmethod
    def _draw_hsva_sliders(cls, popup_id: str, buf: list[float], *, show_alpha: bool) -> bool:
        h, s, v = cls._hsv_from_buf(buf)
        h = cls._resolve_hue(popup_id, h, s)
        alpha = float(buf[3]) if show_alpha and len(buf) >= 4 else 1.0
        changed = False

        h_changed, h_new = cls._draw_slider_row(
            f"##{popup_id}_h",
            "H",
            h,
            0.0,
            1.0,
            left=(1.0, 0.0, 0.0, 1.0),
            right=(1.0, 0.0, 0.0, 1.0),
            rainbow=True,
            handle_fill_hue=h,
        )
        if h_changed:
            cls._remember_hue(popup_id, h_new)
            if s >= _HUE_MEMORY_EPS:
                cls._set_rgb_from_hsv(buf, h_new, s, v)
            h = h_new
            changed = True

        sat_left = (*colorsys.hsv_to_rgb(h, 0.0, v), 1.0)
        sat_right = (*colorsys.hsv_to_rgb(h, 1.0, v), 1.0)
        s_changed, s_new = cls._draw_slider_row(
            f"##{popup_id}_s",
            "S",
            s,
            0.0,
            1.0,
            left=sat_left,
            right=sat_right,
        )
        if s_changed:
            cls._set_rgb_from_hsv(buf, h, s_new, v)
            if s_new >= _HUE_MEMORY_EPS:
                cls._remember_hue(popup_id, h)
            s = s_new
            changed = True

        val_left = (0.0, 0.0, 0.0, 1.0)
        val_right = (*colorsys.hsv_to_rgb(h, s, 1.0), 1.0)
        v_changed, v_new = cls._draw_slider_row(
            f"##{popup_id}_v",
            "V",
            v,
            0.0,
            1.0,
            left=val_left,
            right=val_right,
        )
        if v_changed:
            cls._set_rgb_from_hsv(buf, h, s, v_new)
            changed = True

        if show_alpha and len(buf) >= 4:
            a_changed, a_new = cls._draw_slider_row(
                f"##{popup_id}_a",
                "A",
                alpha,
                0.0,
                1.0,
                left=(0.12, 0.12, 0.12, 1.0),
                right=(0.82, 0.82, 0.82, 1.0),
            )
            if a_changed:
                buf[3] = a_new
                changed = True

        return changed

    @classmethod
    def _draw_slider_row(
        cls,
        slider_id: str,
        label: str,
        value: float,
        v_min: float,
        v_max: float,
        *,
        left: tuple[float, float, float, float],
        right: tuple[float, float, float, float],
        rainbow: bool = False,
        handle_fill_hue: float | None = None,
    ) -> tuple[bool, float]:
        avail_w = imgui.get_content_region_avail()[0]
        bar_w = max(40.0, min(avail_w, _PICKER_WIDTH) - _SLIDER_LABEL_W - _SLIDER_LABEL_GAP)
        row_h = _SLIDER_ROW_H
        row_start = imgui.get_cursor_screen_pos()
        dl = imgui.get_window_draw_list()

        label_ts = imgui.calc_text_size(label)
        label_col = imgui.get_color_u32(imgui.get_style_color_vec4(imgui.Col.TEXT))
        dl.add_text(
            (row_start[0], row_start[1] + (row_h - label_ts[1]) * 0.5),
            label_col,
            label,
        )

        bar_x0 = row_start[0] + _SLIDER_LABEL_W + _SLIDER_LABEL_GAP
        bar_y0 = row_start[1]
        bar_x1 = bar_x0 + bar_w
        bar_y1 = row_start[1] + row_h

        cls._draw_gradient_bar(dl, bar_x0, bar_y0, bar_x1, bar_y1, left=left, right=right, rainbow=rainbow)

        changed, val = cls._drag_value_on_track(
            slider_id,
            value,
            v_min,
            v_max,
            (bar_x0, bar_y0),
            (bar_w, row_h),
        )

        ratio = (val - v_min) / (v_max - v_min) if v_max > v_min else 0.0
        ratio = max(0.0, min(1.0, ratio))
        handle_x = bar_x0 + bar_w * ratio
        handle_y = row_start[1] + row_h * 0.5
        fill = None
        if handle_fill_hue is not None:
            hr, hg, hb = colorsys.hsv_to_rgb(handle_fill_hue % 1.0, 1.0, 1.0)
            fill = (hr, hg, hb, 1.0)
        cls._draw_handle(dl, handle_x, handle_y, fill_rgba=fill)

        imgui.set_cursor_screen_pos((row_start[0], row_start[1] + row_h + _SLIDER_ROW_GAP))
        return changed, val

    @classmethod
    def _drag_value_on_track(
        cls,
        widget_id: str,
        value: float,
        v_min: float,
        v_max: float,
        screen_pos: tuple[float, float],
        size: tuple[float, float],
    ) -> tuple[bool, float]:
        imgui.set_cursor_screen_pos(screen_pos)
        imgui.invisible_button(widget_id, size)
        _play_hover_sound()
        changed = False
        track_x0, _ = screen_pos
        track_w, _ = size

        if imgui.is_item_active() and (imgui.is_mouse_dragging(imgui.MouseButton.LEFT) or imgui.is_item_clicked()):
            mx = imgui.get_io().mouse_pos[0]
            ratio = (mx - track_x0) / track_w if track_w > 0 else 0.0
            ratio = max(0.0, min(1.0, ratio))
            new_val = v_min + ratio * (v_max - v_min)
            if abs(new_val - value) > 1e-6:
                value = new_val
                changed = True
                sm = SoundManager.get_instance()
                if imgui.is_item_activated():
                    sm.play_ui_sound(widget_type="button", interaction="click")
                else:
                    io = imgui.get_io()
                    if abs(io.mouse_delta[0]) + abs(io.mouse_delta[1]) > 0.0:
                        sm.play_slider_drag()

        return changed, value

    @classmethod
    def _draw_handle(
        cls,
        dl,
        x: float,
        y: float,
        *,
        fill_rgba: tuple[float, float, float, float] | None = None,
    ) -> None:
        if fill_rgba is not None:
            dl.add_circle_filled((x, y), _SLIDER_HANDLE_INNER_R, cls._u32(fill_rgba))
        dl.add_circle(
            (x, y),
            _SLIDER_HANDLE_R,
            imgui.get_color_u32((1.0, 1.0, 1.0, 1.0)),
            32,
            _SLIDER_HANDLE_STROKE,
        )

    @classmethod
    def _draw_gradient_bar(
        cls,
        dl,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        *,
        left: tuple[float, float, float, float],
        right: tuple[float, float, float, float],
        rainbow: bool = False,
    ) -> None:
        """全高圆角渐变条作为滑块背景，仅手柄可见。"""
        bar_h = y1 - y0
        rounding = bar_h * 0.5
        cy = (y0 + y1) * 0.5
        inner_x0 = x0 + rounding
        inner_x1 = x1 - rounding

        if rainbow:
            segments = 32
            if inner_x1 > inner_x0:
                seg_w = (inner_x1 - inner_x0) / segments
                for i in range(segments):
                    seg_x0 = inner_x0 + seg_w * i
                    seg_x1 = inner_x0 + seg_w * (i + 1)
                    h0 = i / segments
                    h1 = (i + 1) / segments
                    r0, g0, b0 = colorsys.hsv_to_rgb(h0, 1.0, 1.0)
                    r1, g1, b1 = colorsys.hsv_to_rgb(h1, 1.0, 1.0)
                    c0 = cls._u32((r0, g0, b0, 1.0))
                    c1 = cls._u32((r1, g1, b1, 1.0))
                    dl.add_rect_filled_multi_color((seg_x0, y0), (seg_x1, y1), c0, c1, c1, c0)
            cap_r, cap_g, cap_b = colorsys.hsv_to_rgb(0.0, 1.0, 1.0)
            cap_col = cls._u32((cap_r, cap_g, cap_b, 1.0))
            dl.add_circle_filled((x0 + rounding, cy), rounding, cap_col)
            dl.add_circle_filled((x1 - rounding, cy), rounding, cap_col)
        else:
            # Use the shared gradient path so the slider silhouette follows
            # the configured corner smoothing instead of native rounded quads.
            draw_smooth_gradient_rect_filled(
                dl,
                (x0, y0),
                (x1, y1),
                left,
                right,
                rounding,
                target="controls",
            )

        border = imgui.get_color_u32((1.0, 1.0, 1.0, 0.06))
        draw_smooth_rect(
            dl,
            (x0, y0),
            (x1, y1),
            border,
            rounding,
            1.0,
            target="controls",
        )

    @classmethod
    def _draw_footer(
        cls,
        popup_id: str,
        buf: list[float],
        *,
        theme,
        show_alpha: bool,
        context: bpy.types.Context | None,
        linear_color: bool = True,
    ) -> bool:
        avail_w = imgui.get_content_region_avail()[0]
        content_w = min(avail_w, _PICKER_WIDTH)
        imgui.dummy((0.0, _SECTION_GAP))

        row_start = imgui.get_cursor_screen_pos()
        sep_y = row_start[1]
        sep_x0 = row_start[0]
        sep_x1 = row_start[0] + content_w
        dl = imgui.get_window_draw_list()
        dl.add_line(
            (sep_x0, sep_y),
            (sep_x1, sep_y),
            imgui.get_color_u32((1.0, 1.0, 1.0, 0.08)),
            1.0,
        )

        imgui.dummy((0.0, 14.0))
        footer_used = _FOOTER_EYEDROP_BTN + _FOOTER_GAP + _FOOTER_SWATCH_D + _FOOTER_GAP
        cls._draw_eyedropper_button(
            popup_id,
            buf,
            theme=theme,
            context=context,
            linear_color=linear_color,
        )
        imgui.same_line(0.0, _FOOTER_GAP)
        cls._draw_preview_swatch(popup_id, buf, show_alpha=show_alpha)
        imgui.same_line(0.0, _FOOTER_GAP)
        return cls._draw_hex_field(
            popup_id,
            buf,
            max(80.0, content_w - footer_used),
            show_alpha=show_alpha,
        )

    @classmethod
    def _draw_eyedropper_button(
        cls,
        popup_id: str,
        buf: list[float],
        *,
        theme,
        context: bpy.types.Context | None,
        linear_color: bool = True,
    ) -> None:
        from .color_eyedropper import arm_eyedropper, is_eyedropper_active

        active = is_eyedropper_active(popup_id)
        btn_w = _FOOTER_EYEDROP_BTN
        btn_h = _FOOTER_EYEDROP_BTN
        imgui.invisible_button(f"##{popup_id}_eyedropper", (btn_w, btn_h))
        hovered = imgui.is_item_hovered()
        _play_hover_sound()
        if imgui.is_item_clicked():
            if linear_color:
                pick_rgb = _picker_rgba_to_linear(buf)[:3]
            else:
                pick_rgb = tuple(float(c) for c in buf[:3])
            arm_eyedropper(popup_id=popup_id, rgb=pick_rgb, context=context)
            SoundManager.get_instance().play_ui_sound(widget_type="button", interaction="click")
        if hovered and not active:
            request_item_tooltip(_T("Pick Color"))

        pmin = imgui.get_item_rect_min()
        pmax = imgui.get_item_rect_max()
        cx = (pmin[0] + pmax[0]) * 0.5
        cy = (pmin[1] + pmax[1]) * 0.5
        dl = imgui.get_window_draw_list()
        rounding = _FOOTER_EYEDROP_ROUNDING
        if active:
            accent = imgui.get_color_u32(theme.palette.accent_hovered)
            draw_smooth_rect_filled(
                dl,
                pmin,
                pmax,
                imgui.get_color_u32((1.0, 1.0, 1.0, 0.12)),
                rounding,
                target="controls",
            )
            draw_smooth_rect(
                dl, pmin, pmax, accent, rounding, 1.5, target="controls"
            )
        elif hovered or imgui.is_item_active():
            bg = imgui.get_color_u32((1.0, 1.0, 1.0, 0.08 if hovered else 0.12))
            draw_smooth_rect_filled(
                dl, pmin, pmax, bg, rounding, target="controls"
            )
        if hovered and not active:
            draw_smooth_rect(
                dl,
                pmin,
                pmax,
                imgui.get_color_u32((1.0, 1.0, 1.0, 0.35)),
                rounding,
                1.5,
                target="controls",
            )
        icon_col = imgui.get_color_u32(imgui.get_style_color_vec4(imgui.Col.TEXT))
        cls._draw_eyedropper_icon(dl, cx, cy, btn_w * _FOOTER_EYEDROP_ICON_SCALE, icon_col)

    @classmethod
    def _draw_eyedropper_icon(cls, dl, cx: float, cy: float, target_size: float, color: int) -> None:
        tex_id = TexturePool.get_tex_id(_EYEDROPPER_ICON)
        tex = TexturePool.get_tex(tex_id)
        if tex is None:
            return
        scale = target_size / max(tex.width, tex.height, 1)
        icon_w = tex.width * scale
        icon_h = tex.height * scale
        ix0 = cx - icon_w * 0.5
        iy0 = cy - icon_h * 0.5
        dl.add_image(tex_id, (ix0, iy0), (ix0 + icon_w, iy0 + icon_h), col=color)

    @classmethod
    def _draw_preview_swatch(
        cls,
        popup_id: str,
        buf: list[float],
        *,
        show_alpha: bool,
    ) -> None:
        diameter = _FOOTER_SWATCH_D
        imgui.dummy((diameter, _FOOTER_ROW_H))
        pmin = imgui.get_item_rect_min()
        pmax = imgui.get_item_rect_max()
        cx = (pmin[0] + pmax[0]) * 0.5
        cy = (pmin[1] + pmax[1]) * 0.5
        radius = diameter * 0.5
        dr = max(0.0, min(1.0, float(buf[0])))
        dg = max(0.0, min(1.0, float(buf[1])))
        db = max(0.0, min(1.0, float(buf[2])))
        alpha = max(0.0, min(1.0, float(buf[3]))) if show_alpha and len(buf) >= 4 else 1.0
        dl = imgui.get_window_draw_list()
        if show_alpha and alpha < 1.0 - 1e-6:
            cls._draw_checkerboard_circle(dl, cx, cy, radius - 1.0)
        dl.add_circle_filled((cx, cy), radius - 1.0, imgui.get_color_u32((dr, dg, db, alpha)))
        border = imgui.get_color_u32((1.0, 1.0, 1.0, 0.12))
        dl.add_circle((cx, cy), radius - 0.5, border, 0, 1.0)

    @classmethod
    def _draw_hex_field(
        cls,
        popup_id: str,
        buf: list[float],
        width: float,
        *,
        show_alpha: bool,
    ) -> bool:
        hex_key = f"{popup_id}_hex"
        if hex_key not in cls._hex_bufs:
            cls._hex_bufs[hex_key] = cls._rgba_to_hex(buf, show_alpha)

        row_p0 = imgui.get_cursor_screen_pos()
        row_p1 = (row_p0[0] + width, row_p0[1] + _FOOTER_ROW_H)
        rounding = 12.0
        dl = imgui.get_window_draw_list()
        bg = imgui.get_color_u32(imgui.get_style_color_vec4(imgui.Col.FRAME_BG))
        draw_smooth_rect_filled(
            dl, row_p0, row_p1, bg, rounding, target="controls"
        )

        prefix = "#"
        prefix_size = imgui.calc_text_size(prefix)
        sep_x = row_p0[0] + prefix_size[0] + 14.0
        text_y = row_p0[1] + (_FOOTER_ROW_H - prefix_size[1]) * 0.5
        text_col = imgui.get_color_u32(imgui.get_style_color_vec4(imgui.Col.TEXT))
        dl.add_text((row_p0[0] + 12.0, text_y), text_col, prefix)
        sep_col = imgui.get_color_u32((1.0, 1.0, 1.0, 0.12))
        dl.add_line((sep_x, row_p0[1] + 10.0), (sep_x, row_p1[1] - 10.0), sep_col, 1.0)

        input_x = sep_x + 10.0
        input_w = max(48.0, row_p1[0] - input_x - 10.0)
        imgui.set_cursor_screen_pos((input_x, row_p0[1] + (_FOOTER_ROW_H - imgui.get_frame_height()) * 0.5))
        imgui.push_style_color(imgui.Col.FRAME_BG, (0.0, 0.0, 0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar.FRAME_BORDER_SIZE, 0.0)
        imgui.set_next_item_width(input_w)
        hex_changed, new_hex = imgui.input_text(
            f"##{hex_key}",
            cls._hex_bufs[hex_key],
            imgui.InputTextFlags.CHARS_HEXADECIMAL,
        )
        hex_active = imgui.is_item_active()
        committed = imgui.is_item_deactivated_after_edit()
        imgui.pop_style_var()
        imgui.pop_style_color()

        cls._hex_bufs[hex_key] = new_hex.upper()
        if not hex_active:
            cls._hex_bufs[hex_key] = cls._rgba_to_hex(buf, show_alpha)

        imgui.set_cursor_screen_pos((row_p0[0], row_p1[1]))

        if not (hex_changed and committed):
            return False
        parsed = cls._parse_hex(new_hex, show_alpha)
        if parsed is None:
            return False
        buf[:] = list(parsed)[: len(buf)]
        cls._hex_bufs[hex_key] = cls._rgba_to_hex(buf, show_alpha)
        return True

    @classmethod
    def _drop_popup_state(cls, popup_id: str) -> None:
        from .color_eyedropper import clear_eyedropper_session, is_eyedropper_active

        if is_eyedropper_active(popup_id):
            clear_eyedropper_session()
        cls._color_bufs.pop(popup_id, None)
        cls._hex_bufs.pop(f"{popup_id}_hex", None)
        cls._hue_bufs.pop(popup_id, None)

    @classmethod
    def _remember_hue(cls, popup_id: str, h: float) -> None:
        cls._hue_bufs[popup_id] = max(0.0, min(1.0, float(h)))

    @classmethod
    def _resolve_hue(cls, popup_id: str, h: float, s: float) -> float:
        stored = cls._hue_bufs.get(popup_id, h)
        if s < _HUE_MEMORY_EPS:
            return stored
        # H=1 与 H=0 的 RGB 相同；保留滑条在最右端的位置
        if stored >= 1.0 - 1e-6 and h < _HUE_MEMORY_EPS:
            return 1.0
        cls._remember_hue(popup_id, h)
        return h

    @staticmethod
    def _u32(rgba: tuple[float, float, float, float]) -> int:
        return imgui.get_color_u32(rgba)

    @staticmethod
    def _hsv_from_buf(buf: list[float]) -> tuple[float, float, float]:
        r = max(0.0, min(1.0, float(buf[0])))
        g = max(0.0, min(1.0, float(buf[1])))
        b = max(0.0, min(1.0, float(buf[2])))
        return colorsys.rgb_to_hsv(r, g, b)

    @staticmethod
    def _set_rgb_from_hsv(buf: list[float], h: float, s: float, v: float) -> None:
        r, g, b = colorsys.hsv_to_rgb(h % 1.0, max(0.0, min(1.0, s)), max(0.0, min(1.0, v)))
        buf[0], buf[1], buf[2] = r, g, b

    @staticmethod
    def _color_byte(value: float) -> int:
        return max(0, min(255, int(round(float(value) * 255))))

    @classmethod
    def _rgba_to_hex(cls, rgba: list[float] | tuple[float, ...], show_alpha: bool) -> str:
        r = cls._color_byte(rgba[0])
        g = cls._color_byte(rgba[1])
        b = cls._color_byte(rgba[2])
        if show_alpha and len(rgba) >= 4:
            a = cls._color_byte(rgba[3])
            return f"{r:02X}{g:02X}{b:02X}{a:02X}"
        return f"{r:02X}{g:02X}{b:02X}"

    @classmethod
    def _parse_hex(cls, text: str, show_alpha: bool) -> tuple[float, ...] | None:
        s = text.strip().upper().lstrip("#")
        need = 8 if show_alpha else 6
        if len(s) != need:
            return None
        try:
            r = int(s[0:2], 16) / 255.0
            g = int(s[2:4], 16) / 255.0
            b = int(s[4:6], 16) / 255.0
        except ValueError:
            return None
        if show_alpha:
            try:
                a = int(s[6:8], 16) / 255.0
            except ValueError:
                return None
            return (r, g, b, a)
        return (r, g, b, 1.0)
