import math as _math
from dataclasses import dataclass

import bpy
import gpu
import numpy as np
from typing import Optional, TYPE_CHECKING
from .app.renderer import imgui
from .app.style_scopes import push_button_style, push_checkbox
from .app.themes.const import _TRANSPARENT, _WHITE_OVERLAY
from .app.themes.scheme import Stroke
from .app.themes import get_theme
from .color_picker import ColorPickerPopup
from .numeric_format import safe_numeric_format
from .paint import (
    draw_ellipsized_text,
    draw_smooth_rect_filled,
)
from .texture import TexturePool
from ..audio.sound_manager import SoundManager

# 预缓存 enum 值到模块级变量，避免每次函数调用时触发 enum.__get__
_CHILD_FLAGS_NONE = imgui.ChildFlags.NONE
_WINDOW_FLAGS_NONE = imgui.WindowFlags.NONE

DEFAULT_CHILD_FLAGS = imgui.ChildFlags.FRAME_STYLE | imgui.ChildFlags.AUTO_RESIZE_Y | imgui.ChildFlags.ALWAYS_AUTO_RESIZE


# The theme token is fixed until a theme edit, while control_height() runs per
# control per frame.  Cache it on the theme's identity; the strong reference
# keeps the ``is`` comparison sound.
_control_token_height_cache: tuple[object, float] | None = None


def _control_token_height() -> float:
    """Theme-token portion of control_height(), cached on theme identity."""
    global _control_token_height_cache
    theme = get_theme()
    cached = _control_token_height_cache
    if cached is not None and cached[0] is theme:
        return cached[1]
    spacing = getattr(theme, "spacing", None)
    try:
        token_height = float(getattr(spacing, "control_height", 40.0))
    except (TypeError, ValueError):
        token_height = 40.0
    _control_token_height_cache = (theme, token_height)
    return token_height


def _current_text_height() -> float:
    """Live ImGui font height; changes with the font stack mid-frame."""
    font_size_getter = getattr(imgui, "get_font_size", None)
    if callable(font_size_getter):
        return float(font_size_getter())
    line_height_getter = getattr(imgui, "get_text_line_height", None)
    if callable(line_height_getter):
        return float(line_height_getter())
    return 16.0


def control_height() -> float:
    """Return the shared outer height for one-line interactive controls.

    The theme token is authoritative.  The font-size fallback only prevents a
    compact theme from clipping unusually large text; current frame padding is
    deliberately ignored so nested style scopes cannot produce different row
    heights for the same control.
    """
    # Native DragScalar/Button frame geometry is based on the current ImGui
    # font size.  ``get_text_line_height`` is usually equal, but can diverge
    # for custom font stacks and would make native drags taller than the
    # invisible-button controls that use the explicit token height.
    return max(1.0, _control_token_height(), _current_text_height() + 4.0)


def _control_frame_padding_y(height: float | None = None) -> float:
    """Frame padding that makes a native one-line item honor the shared height."""
    row_height = control_height() if height is None else max(1.0, float(height))
    return max(0.0, (row_height - _current_text_height()) * 0.5)


if TYPE_CHECKING:
    from ..panels.app import AIStudio

Color = tuple[float, float, float, float]

# 图片单元格的固定描边宽度。
_IMAGE_CELL_STROKE = 3.0
# 直角纹理的角点需落在 12px 圆角描边的内弧以内。
_IMAGE_CELL_CONTENT_INSET = 5.0


def draw_decoration(
    dl: imgui.DrawList,
    pmin: tuple[float, float],
    pmax: tuple[float, float],
    stroke: Stroke,
    rounding: float,
) -> None:
    """最多两环相邻描边:outer 最外、inner 紧贴其内侧,每环宽 stroke.thickness。

    第 i 环(0=outer)中心线内缩 = i*t + t*0.5,圆角随内缩同步收小以保持同心。
    """
    thickness = max(0.0, float(stroke.thickness))
    if thickness <= 0.0:
        return
    rings = [color for color in (stroke.outer, stroke.inner) if color is not None]
    for index, color in enumerate(rings):
        center = index * thickness + thickness * 0.5
        bmin = (pmin[0] + center, pmin[1] + center)
        bmax = (pmax[0] - center, pmax[1] - center)
        if bmax[0] <= bmin[0] or bmax[1] <= bmin[1]:
            break
        dl.add_rect(
            bmin,
            bmax,
            imgui.get_color_u32(color),
            rounding=max(0.0, float(rounding) - center),
            thickness=thickness,
        )


def try_backspace_reset(
    reset_value: float | int | None,
    *,
    allow_active: bool = False,
) -> float | int | None:
    """悬停/激活控件时按退格还原默认值（Blender 属性面板行为）。"""
    if reset_value is None:
        return None
    if not (imgui.is_item_hovered() or imgui.is_item_active() or allow_active):
        return None
    if not imgui.is_key_pressed(imgui.Key.KEY_BACKSPACE):
        return None
    return reset_value


def draw_item_hover_border(*, rounding: float = 8.0, thickness: float = 1.5) -> None:
    """在 imgui group / 控件外绘制悬停描边（需紧跟在对应控件之后调用）。"""
    if not imgui.is_item_hovered():
        return
    pmin = imgui.get_item_rect_min()
    pmax = imgui.get_item_rect_max()
    dl = imgui.get_window_draw_list()
    dl.add_rect(pmin, pmax, imgui.get_color_u32((1.0, 1.0, 1.0, 0.35)), rounding, 0, thickness)


_pointer_suppression_depth = 0


def push_pointer_suppression() -> None:
    """Suspend painted pointer controls within an owned native draw scope."""
    global _pointer_suppression_depth
    _pointer_suppression_depth += 1


def pop_pointer_suppression() -> None:
    """Release only the matching draw scope, preserving any outer owner."""
    global _pointer_suppression_depth
    if _pointer_suppression_depth <= 0:
        raise RuntimeError("Unbalanced pointer suppression scope")
    _pointer_suppression_depth -= 1


def mouse_hovering_rect(
    pmin: tuple[float, float],
    pmax: tuple[float, float],
    *,
    clip: bool = True,
    allow_when_blocked_by_active_item: bool = False,
) -> bool:
    """``is_mouse_hovering_rect`` 的模态安全版本。

    纯几何测试会穿过位于上层的 popup/modal：设置弹窗打开时，被遮罩区域的
    背景卡片在几何上仍"被 hover"，导致预览图/悬停态穿透到上层界面。
    ImGui 的窗口级 hover 已处理模态遮挡，先要求当前窗口可 hover 再做矩形测试。
    """
    if _pointer_suppression_depth:
        return False
    # Drag targets may ignore the source's active ID, but never popup blocking.
    window_hovered = (
        imgui.is_window_hovered(imgui.HoveredFlags.ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM)
        if allow_when_blocked_by_active_item else imgui.is_window_hovered()
    )
    return window_hovered and imgui.is_mouse_hovering_rect(
        pmin, pmax, clip=clip
    )


# 通用子窗口包装 — 使用原生上下文管理器避免 contextmanager 的生成器开销
class with_child:
    __slots__ = ()

    def __init__(self, str_id: str, size: tuple[float, float] = (0.0, 0.0), child_flags=_CHILD_FLAGS_NONE, window_flags=_WINDOW_FLAGS_NONE):
        imgui.begin_child(str_id, size, child_flags, window_flags)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        imgui.end_child()
        return False


@dataclass
class _NumberDragSession:
    window: bpy.types.Window | None
    press_x: int
    press_y: int
    item_id: int = 0
    dragf: float = 0.0
    start_x: float = 0.0
    last_x: float = 0.0
    locked: bool = True
    cursor_hidden: bool = False
    return_to: tuple[int, int] | None = None
    return_timer_registered: bool = False


class CustomWidgets:
    sm = SoundManager.get_instance()

    @staticmethod
    def _push_control_frame_padding(
        height: float | None = None,
        *,
        padding_x: float | None = None,
    ) -> None:
        frame_padding = imgui.get_style().frame_padding
        imgui.push_style_var(
            imgui.StyleVar.FRAME_PADDING,
            (
                frame_padding[0] if padding_x is None else float(padding_x),
                _control_frame_padding_y(height),
            ),
        )

    @classmethod
    def _normalize_sound_key(cls, sound_key: str | None) -> str | None:
        if sound_key is None:
            return None
        sound_key = str(sound_key).strip().lower()
        return sound_key or None

    @classmethod
    def _play_widget_sound(
        cls,
        widget_type: str,
        interaction: str,
        sound_key: str | None = None,
        item_id: int = -1,
    ) -> None:
        cls.sm.play_ui_sound(
            widget_type=widget_type,
            interaction=interaction,
            sound_key=cls._normalize_sound_key(sound_key),
            item_id=item_id,
        )

    @classmethod
    def button(
        cls,
        label: str,
        size: tuple[float, float] = (0.0, 0.0),
        sound_key: str | None = None,
    ) -> bool:
        widget_type: str = "button"
        resolved_size = (
            size[0],
            size[1] if size[1] > 0.0 else control_height(),
        )
        # Native ImGui buttons only expose circular FRAME_ROUNDING. Draw the
        # themed fill through the shared paint layer first, then let the native
        # button remain transparent so its text and interaction semantics stay
        # unchanged. Width estimation mirrors ImGui's auto-width behavior for
        # the common zero/full-width call forms used by Studio panels.
        cursor_min = imgui.get_cursor_screen_pos()
        frame_padding = imgui.get_style().frame_padding
        if size[0] < 0.0:
            draw_width = max(1.0, imgui.get_content_region_avail()[0])
        elif size[0] == 0.0:
            draw_width = max(
                1.0,
                imgui.calc_text_size(label, hide_text_after_double_hash=True)[0] + frame_padding[0] * 2.0,
            )
        else:
            draw_width = max(1.0, float(size[0]))
        draw_height = max(1.0, float(resolved_size[1]))
        button_max = (
            cursor_min[0] + draw_width,
            cursor_min[1] + draw_height,
        )
        hovered_before = mouse_hovering_rect(cursor_min, button_max)
        active_before = hovered_before and imgui.is_mouse_down(imgui.MouseButton.LEFT)
        button_color = imgui.get_style_color_vec4(
            imgui.Col.BUTTON_ACTIVE
            if active_before
            else imgui.Col.BUTTON_HOVERED
            if hovered_before
            else imgui.Col.BUTTON
        )
        packed_color = imgui.get_color_u32(button_color)
        # Transparent overlay buttons still need the native item below, but
        # their zero-alpha surface cannot contribute any geometry or pixels.
        if packed_color & 0xFF000000:
            # Legacy scopes may suppress FRAME_ROUNDING while keeping a fill.
            button_rounding = max(
                0.0,
                float(getattr(imgui.get_style(), "frame_rounding", 0.0)),
            )
            if button_rounding <= 0.0:
                button_rounding = float(get_theme().radius.control_inner)
            draw_smooth_rect_filled(
                imgui.get_window_draw_list(),
                cursor_min,
                button_max,
                packed_color,
                button_rounding,
                target="controls",
            )
        # ImGui's native button clamps a requested height to
        # ``font_height + FRAME_PADDING.y * 2``.  Push the matching padding
        # for every one-line button, including explicit sizes, so an outer
        # panel style cannot silently make one call site taller than another.
        cls._push_control_frame_padding(resolved_size[1])
        imgui.push_style_color(imgui.Col.BUTTON, _TRANSPARENT)
        imgui.push_style_color(imgui.Col.BUTTON_HOVERED, _TRANSPARENT)
        imgui.push_style_color(imgui.Col.BUTTON_ACTIVE, _TRANSPARENT)
        try:
            clicked = imgui.button(label, resolved_size)
        finally:
            imgui.pop_style_color(3)
            imgui.pop_style_var()
        if imgui.is_item_hovered():
            cls._play_widget_sound(widget_type, "hover", sound_key=sound_key, item_id=imgui.get_item_id())
        else:
            cls.sm.clear_hover(imgui.get_item_id())
        if clicked:
            cls._play_widget_sound(widget_type, "click", sound_key=sound_key)
        return clicked

    @classmethod
    def small_button(
        cls,
        label: str,
        sound_key: str | None = None,
    ) -> bool:
        """Compact button with the same scope-aware rounded surface."""
        style = imgui.get_style()
        text_height = imgui.get_text_line_height()
        height = max(1.0, text_height + style.frame_padding[1] * 2.0)
        return cls.button(label, (0.0, height), sound_key=sound_key)

    @classmethod
    def invisible_button(
        cls,
        label: str,
        size: tuple[float, float] = (0.0, 0.0),
        sound_key: str | None = None,
        *,
        play_sound: bool = True,
        hover_sound: bool = True,
        flags: int = 0,
    ) -> bool:
        widget_type: str = "button"
        resolved_size = (
            size[0],
            size[1] if size[1] > 0.0 else control_height(),
        )
        # Integer NONE keeps native defaults without repeated Enum.value conversion.
        clicked = imgui.invisible_button(label, resolved_size, flags)
        if hover_sound and imgui.is_item_hovered(0):
            cls._play_widget_sound(widget_type, "hover", sound_key=sound_key, item_id=imgui.get_item_id())
        else:
            cls.sm.clear_hover(imgui.get_item_id())
        if clicked and play_sound:
            cls._play_widget_sound(widget_type, "click", sound_key=sound_key)
        return clicked

    @classmethod
    def begin_combo(
        cls,
        label: str,
        preview_value: str,
        flags: imgui.ComboFlags = imgui.ComboFlags.NONE,
        sound_key: str | None = None,
    ) -> bool:
        cls._push_control_frame_padding()
        try:
            opened = imgui.begin_combo(label, preview_value, flags)
        finally:
            imgui.pop_style_var()
        widget_type = "dropdown"
        item_id = imgui.get_item_id()

        if imgui.is_item_activated():
            cls._play_widget_sound(widget_type, "click", sound_key=sound_key, item_id=item_id)
        if imgui.is_item_hovered():
            cls._play_widget_sound(widget_type, "hover", sound_key=sound_key, item_id=item_id)
        else:
            cls.sm.clear_hover(item_id)
        return opened

    @classmethod
    def _play_item_hover(
        cls,
        widget_type: str = "button",
        sound_key: str | None = None,
    ) -> None:
        item_id = imgui.get_item_id()
        if imgui.is_item_hovered():
            cls._play_widget_sound(widget_type, "hover", sound_key=sound_key, item_id=item_id)
        else:
            cls.sm.clear_hover(item_id)

    @staticmethod
    def _resolved_item_size(size: tuple[float, float]) -> tuple[float, float]:
        width = size[0] if size[0] > 0 else imgui.get_content_region_avail()[0]
        height = size[1] if size[1] > 0 else control_height()
        return width, height

    @classmethod
    def _slider_value_changed(
        cls,
        old: float,
        new: float,
        v_min: float,
        v_max: float,
    ) -> bool:
        span = max(abs(v_max - v_min), 1.0)
        eps = max(1e-6, span * 1e-7)
        return abs(new - old) > eps

    @classmethod
    def _play_slider_sound(
        cls,
        old: float,
        new: float,
        v_min: float,
        v_max: float,
    ) -> None:
        """点击跳转播放 click；按住拖动且鼠标移动时播放 drag。"""
        if not cls._slider_value_changed(old, new, v_min, v_max):
            return
        if imgui.is_item_activated():
            cls._play_widget_sound("button", "click")
            return
        if not imgui.is_item_active():
            return
        io = imgui.get_io()
        if abs(io.mouse_delta[0]) + abs(io.mouse_delta[1]) > 0.0:
            cls.sm.play_slider_drag()

    @classmethod
    def slider_int(
        cls,
        label: str,
        value: int,
        v_min: int,
        v_max: int,
        fmt: str = "%d",
    ) -> tuple[bool, int]:
        """带拖拽音效的 slider_int 封装。"""
        cls._push_control_frame_padding()
        try:
            changed, val = imgui.slider_int(
                label, value, v_min, v_max, safe_numeric_format(fmt, "%d")
            )
        finally:
            imgui.pop_style_var()
        cls._play_item_hover()
        if changed:
            cls._play_slider_sound(float(value), float(val), float(v_min), float(v_max))
        return changed, val

    @classmethod
    def slider_float(
        cls,
        label: str,
        value: float,
        v_min: float,
        v_max: float,
        fmt: str = "%.2f",
    ) -> tuple[bool, float]:
        """带拖拽音效的 slider_float 封装。"""
        cls._push_control_frame_padding()
        try:
            changed, val = imgui.slider_float(
                label, value, v_min, v_max, safe_numeric_format(fmt, "%.2f")
            )
        finally:
            imgui.pop_style_var()
        cls._play_item_hover()
        if changed:
            cls._play_slider_sound(value, val, v_min, v_max)
        return changed, val

    @classmethod
    def make_texture_bpy(cls):
        size = 128
        x = np.linspace(-1, 1, size)
        y = np.linspace(-1, 1, size)
        x, y = np.meshgrid(x, y)
        radius = np.sqrt(x**2 + y**2)
        image = np.sin(radius * 5 * np.pi)
        image = (image * 0.5 + 0.5) * 255
        image = np.stack((image, image, image, image), axis=-1)
        image[:, :, 3] = 255
        image = image.astype(np.uint8)
        image = np.clip(image, 0, 255)
        image = np.array(image, dtype=np.uint8) / np.float32(255)
        texture = bpy.data.images.new("Test Texture", size, size, alpha=True, float_buffer=True)
        texture.pixels.foreach_set(image.ravel())
        gpu_tex = gpu.texture.from_image(texture)
        gpu_tex_id = TexturePool.push_tex(gpu_tex)
        return {"id": gpu_tex_id}

    @classmethod
    def render_shapes(cls, tex_id: int):
        px, py = imgui.get_cursor_screen_pos()
        dl = imgui.get_window_draw_list()
        color = imgui.color_convert_float4_to_u32((0.5, 0.1, 0.5, 1.0))
        color2 = imgui.color_convert_float4_to_u32((0.5, 0.6, 0.5, 1.0))
        color3 = imgui.color_convert_float4_to_u32((0.2, 0.4, 0.8, 1))
        dl.add_line((px + 10, py + 10), (px + 50, py + 50), color, 1)
        dl.add_rect((px + 60, py + 10), (px + 100, py + 50), color, rounding=5)
        dl.add_quad_filled((px + 110, py + 10), (px + 150, py + 10), (px + 150, py + 50), (px + 110, py + 50), color2)
        dl.add_ellipse_filled((px + 180, py + 30), (20, 10), color2, num_segments=9, rot=imgui.get_time() * 0.5)
        dl.add_triangle_filled((px + 200, py + 10), (px + 240, py + 10), (px + 220, py + 50), color)
        dl.add_text((px + 250, py + 17), color, "hello")
        dl.add_bezier_quadratic((px + 300, py + 15), (px + 340, py + 15), (px + 340, py + 40), color3, thickness=2)
        dl.add_polyline([(px + 350, py + 10), (px + 370, py + 10), (px + 370, py + 50), (px + 350, py + 50)], color3, flags=imgui.DrawFlags.CLOSED, thickness=2)
        arr = np.array([(px + 350, py + 10), (px + 370, py + 10), (px + 370, py + 50), (px + 350, py + 50)], dtype=np.float32)
        dl.add_polyline(arr + np.array([25, 0], dtype=np.float32), color3, flags=imgui.DrawFlags.CLOSED, thickness=2)

        vertices = np.array([[1, 1], [4, 1], [5, 4], [2, 5], [1, 3]], dtype=np.float32)
        vertices = vertices * 10
        vertices[:, 0] += px
        vertices[:, 1] += py + 50
        dl.add_convex_poly_filled(list(vertices), color2)

        vertices = np.array([[3, 3], [4, 1], [5, 4], [2, 5], [1, 3]], dtype=np.float32)
        vertices = vertices * 10
        vertices[:, 0] += px + 50
        vertices[:, 1] += py + 50
        dl.add_concave_poly_filled(vertices.astype(np.int32), color2)  # cast to int, that should work too
        vertices[:, 0] += 50
        dl.add_concave_poly_filled(list(vertices), color)

        xx = px + 10
        yy = py + 100
        dl.add_image(tex_id, (xx, yy), (xx + 128, yy + 128), col=0xFF70FF30)

        xx += 130
        dl.add_image_rounded(tex_id, (xx, yy), (xx + 128, yy + 128), (0, 0), (1, 1), 0xFFFFFFFF, rounding=10)

    @classmethod
    def icon_button(
        cls,
        label: str,
        size: tuple[float, float] = (0.0, 0.0),
        icon="common/status/none",
        icon_size: tuple[float, float] = (0, 0),
        off: tuple[float, float] = (0, 0),
        sound_key: str | None = None,
    ):
        """图标按钮"""
        imgui.begin_group()
        clicked = cls.button(label, size, sound_key=sound_key)
        imgui.same_line()
        pos = imgui.get_cursor_pos()
        imgui.set_cursor_pos((pos[0] + off[0], pos[1] + off[1]))
        tex_id = TexturePool.get_tex_id(icon)
        imgui.image(tex_id, icon_size)
        imgui.end_group()
        return clicked

    @classmethod
    def clip_image(
        cls,
        icon1,
        icon2,
        icon_size=(32, 32),
    ):
        """裁剪图标"""
        imgui.begin_group()
        pos = imgui.get_cursor_pos()

        imgui.image(TexturePool.get_tex_id(icon1), icon_size)
        imgui.same_line()
        imgui.set_cursor_pos((pos[0], pos[1]))

        # 判断鼠标在否在图标上才开启裁剪
        enable_clip = imgui.is_item_hovered()
        if enable_clip:
            mouse_pos = imgui.get_mouse_pos()
            imgui.push_clip_rect((mouse_pos[0], pos[1]), (mouse_pos[0] + icon_size[1] * 2, mouse_pos[1] + icon_size[1] * 2), True)

        imgui.image(TexturePool.get_tex_id(icon2), icon_size)

        if enable_clip:
            imgui.pop_clip_rect()

        imgui.end_group()

    @classmethod
    def colored_image_button(
        cls,
        label: str,
        icon: str,
        size: tuple[float, float],
        sound_key: str | None = None,
        tint: Color | None = None,
        icon_size: float | None = None,
        *,
        transparent: bool = False,
    ) -> bool:
        """Tint an icon independently of its standard visible button surface."""
        theme = get_theme()
        scope = push_button_style(theme.controls.buttons.ghost if transparent else theme.controls.buttons.default)
        try:
            clicked = cls.button(label, size, sound_key=sound_key)
        finally:
            scope.pop()
        if tint is not None:
            col = imgui.get_color_u32(tint)
        else:
            col = imgui.get_color_u32(theme.palette.text)
        icon = TexturePool.get_tex_id(icon)
        dl = imgui.get_window_draw_list()
        item_min = imgui.get_item_rect_min()
        item_max = imgui.get_item_rect_max()
        if icon_size is None:
            side = min(item_max[0] - item_min[0], item_max[1] - item_min[1]) * .6
            center = ((item_min[0] + item_max[0]) * .5, (item_min[1] + item_max[1]) * .5)
            pmin = (center[0] - side * .5, center[1] - side * .5)
            pmax = (center[0] + side * .5, center[1] + side * .5)
        else:
            icon_size = max(
                1.0,
                min(
                    float(icon_size),
                    item_max[0] - item_min[0],
                    item_max[1] - item_min[1],
                ),
            )
            center = (
                (item_min[0] + item_max[0]) * 0.5,
                (item_min[1] + item_max[1]) * 0.5,
            )
            half = icon_size * 0.5
            pmin = (center[0] - half, center[1] - half)
            pmax = (center[0] + half, center[1] + half)
        dl.add_image(icon, pmin, pmax, col=col)
        return clicked

    @classmethod
    def icon_label_button(
        cls,
        icon: str,
        label: str,
        align: str = "LEFT",
        size: tuple[float, float] = (0, 40),
        isize: Optional[float] = None,
        padding: Optional[float] = None,
        col: Color = (1, 1, 1, 1),
        sound_key: str | None = None,
    ) -> bool:
        """
        自定义图标+文字按钮
        :param icon: 图标名称 (从 TexturePool 获取)
        :param label: 按钮文字
        :param align: 对齐方式 "LEFT", "CENTER", "RIGHT", "BETWEEN"
        :param size: 按钮尺寸 (宽, 高)，宽为 0 时自动拉伸
        :return: 是否被点击
        """
        # 1. 基础尺寸与位置计算
        width = size[0] if size[0] > 0 else imgui.get_content_region_avail()[0]
        height = size[1]
        screen_pos = imgui.get_cursor_screen_pos()

        clicked = cls.button(f"##btn_{icon}_{label}", (width, height), sound_key=sound_key)

        dl = imgui.get_window_draw_list()
        tex_id = TexturePool.get_tex_id(icon)

        padding = padding or imgui.get_style().frame_padding[0]
        icon_w = isize or imgui.get_text_line_height()
        gap = icon_w * 0.25 if label else 0  # 图标与文字间距

        text_size = imgui.calc_text_size(label)

        if align == "CENTER":
            # 整体居中: ..[Icon + Text]..
            content_w = icon_w + gap + text_size[0]
            start_x = screen_pos[0] + (width - content_w) / 2
            icon_x = start_x
            text_x = start_x + icon_w + gap
        elif align == "RIGHT":
            # 整体靠右: ....[Icon + Text]
            content_w = icon_w + gap + text_size[0]
            start_x = screen_pos[0] + width - padding - content_w
            icon_x = start_x
            text_x = start_x + icon_w + gap
        elif align == "LEFT":  # LEFT
            # 靠左排列: [Icon][Text]....
            icon_x = screen_pos[0] + padding
            text_x = icon_x + icon_w + gap
        else:
            # 两端分布: [Icon] .... [Text] (图标最左, 文字最右)
            icon_x = screen_pos[0] + padding
            text_x = screen_pos[0] + width - padding - text_size[0]

        height = imgui.get_item_rect_size()[1]
        icon_y = screen_pos[1] + (height - icon_w) / 2
        col = imgui.get_color_u32(col)
        dl.add_image(tex_id, (icon_x, icon_y), (icon_x + icon_w, icon_y + icon_w), col=col)

        if label:
            text_y = screen_pos[1] + (height - text_size[1]) / 2
            tex_col = imgui.get_style_color_vec4(imgui.Col.TEXT)
            col = imgui.get_color_u32(tex_col)
            dl.add_text((text_x, text_y), col, label)
        return clicked

    @classmethod
    def filled_slider_float(
        cls,
        label: str,
        value: float,
        v_min: float,
        v_max: float,
        text: str = "",
        fill_col: Color = (0.92, 0.26, 0.42, 1.0),
        bg_col: Color | None = None,
        rounding: float = 12,
    ) -> tuple[bool, float]:
        """带填充条的自定义滑动条: 左侧标签 + 彩色填充 + 右侧数值。"""
        _bg = bg_col or get_theme().palette.surface
        width = imgui.get_content_region_avail()[0]

        # 透明 slider 承载交互
        imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, rounding)
        imgui.push_style_color(imgui.Col.FRAME_BG, _TRANSPARENT)
        imgui.push_style_color(imgui.Col.FRAME_BG_ACTIVE, _TRANSPARENT)
        imgui.push_style_color(imgui.Col.FRAME_BG_HOVERED, _TRANSPARENT)
        imgui.push_style_color(imgui.Col.SLIDER_GRAB, _TRANSPARENT)
        imgui.push_style_color(imgui.Col.SLIDER_GRAB_ACTIVE, _TRANSPARENT)
        imgui.set_next_item_width(width)
        changed, val = cls.slider_float(label, value, v_min, v_max, "")
        imgui.pop_style_color(5)
        imgui.pop_style_var()

        # 自定义绘制
        dl = imgui.get_window_draw_list()
        p_min = imgui.get_item_rect_min()
        p_max = imgui.get_item_rect_max()
        item_w = p_max[0] - p_min[0]
        item_h = p_max[1] - p_min[1]

        # 背景
        draw_smooth_rect_filled(
            dl, p_min, p_max, imgui.get_color_u32(_bg), rounding, target="controls"
        )
        # 填充条
        ratio = (val - v_min) / (v_max - v_min) if v_max > v_min else 0
        fill_w = item_w * ratio
        if fill_w > 0:
            draw_smooth_rect_filled(
                dl,
                p_min,
                (p_min[0] + fill_w, p_max[1]),
                imgui.get_color_u32(fill_col),
                rounding,
                target="controls",
            )
        # 左侧标签
        white = imgui.get_color_u32((1, 1, 1, 1))
        if text:
            ts = imgui.calc_text_size(text)
            dl.add_text((p_min[0] + 14, p_min[1] + (item_h - ts[1]) * 0.5), white, text)
        # 右侧数值
        val_str = f"{int(val)}"
        vs = imgui.calc_text_size(val_str)
        dl.add_text((p_max[0] - vs[0] - 14, p_min[1] + (item_h - vs[1]) * 0.5), white, val_str)

        return changed, val

    # ---- 图片单元格(image cell) 复用片段 -------------------------------
    # upload / image_with_close 等共享的纯绘制逻辑;常态描边与工具格同为 10% 白,高亮取主题 accent。

    @staticmethod
    def draw_fitted_image(
        dl: imgui.DrawList,
        icon,
        pmin,
        pmax,
        fbw,
        fbh,
        rounding,
        *,
        inset: float = 0.0,
        mode: str = "FIT",
        offset_y: float = 0.0,
    ):
        """在 pmin~pmax 内按比例居中绘制；fbw/fbh 只表示比例，可为归一化值或宽高比。"""
        outer_x0, outer_y0 = float(pmin[0]), float(pmin[1])
        outer_x1 = max(outer_x0, float(pmax[0]))
        outer_y1 = max(outer_y0, float(pmax[1]))
        safe_inset = max(
            0.0,
            min(float(inset), (outer_x1 - outer_x0) * 0.5, (outer_y1 - outer_y0) * 0.5),
        )
        x0, y0 = outer_x0 + safe_inset, outer_y0 + safe_inset
        x1, y1 = outer_x1 - safe_inset, outer_y1 - safe_inset
        w, h = x1 - x0, y1 - y0
        safe_fbw = float(fbw) if _math.isfinite(float(fbw)) else 0.0
        safe_fbh = float(fbh) if _math.isfinite(float(fbh)) else 0.0
        # Only the ratio matters: callers pass normalized sizes or (aspect, 1),
        # so clamping either side to 1 would square every wide texture.
        safe_fbw = max(0.0, safe_fbw)
        safe_fbh = max(0.0, safe_fbh)
        source_aspect = safe_fbw / safe_fbh if safe_fbh > 0.0 else 1.0
        target_aspect = w / h if h > 0.0 else 1.0
        normalized_mode = str(mode).upper()
        if normalized_mode == "STRETCH":
            iw, ih = w, h
            uv0, uv1 = (0.0, 0.0), (1.0, 1.0)
        elif normalized_mode == "FILL":
            if source_aspect > target_aspect:
                visible = target_aspect / source_aspect
                uv0, uv1 = ((1.0 - visible) * 0.5, 0.0), ((1.0 + visible) * 0.5, 1.0)
            else:
                visible = source_aspect / target_aspect if target_aspect > 0.0 else 1.0
                uv0, uv1 = (0.0, (1.0 - visible) * 0.5), (1.0, (1.0 + visible) * 0.5)
            iw, ih = w, h
        else:
            if source_aspect > target_aspect:
                iw, ih = w, w / source_aspect
            else:
                iw, ih = h * source_aspect, h
            uv0, uv1 = (0.0, 0.0), (1.0, 1.0)
        pmini = (
            max(x0, min(x1, x0 + (w - iw) / 2)),
            max(y0, min(y1, y0 + (h - ih) / 2)),
        )
        pmaxi = (
            max(x0, min(x1, x1 - (w - iw) / 2)),
            max(y0, min(y1, y1 - (h - ih) / 2)),
        )
        if offset_y:
            pmini = (pmini[0], pmini[1] + float(offset_y))
            pmaxi = (pmaxi[0], pmaxi[1] + float(offset_y))
        if pmaxi[0] <= pmini[0] or pmaxi[1] <= pmini[1]:
            return
        if rounding > 0.0:
            # Round the cell, then scissor to the fitted image. Rounding the
            # smaller FIT rectangle removes valid pixels near its ends; drawing
            # it unrounded instead leaks through large cell corners.
            clip_min = (max(x0, pmini[0]), max(y0, pmini[1]))
            clip_max = (min(x1, pmaxi[0]), min(y1, pmaxi[1]))
            if clip_max[0] <= clip_min[0] or clip_max[1] <= clip_min[1]:
                return
            # Extend the same linear UV mapping to the cell boundary. Pixels
            # outside the source rectangle are discarded by the scissor. This
            # keeps one native draw and avoids per-frame Python polygon work.
            du = (uv1[0] - uv0[0]) / (pmaxi[0] - pmini[0])
            dv = (uv1[1] - uv0[1]) / (pmaxi[1] - pmini[1])
            cell_uv0 = (uv0[0] + (x0 - pmini[0]) * du,
                        uv0[1] + (y0 - pmini[1]) * dv)
            cell_uv1 = (uv0[0] + (x1 - pmini[0]) * du,
                        uv0[1] + (y1 - pmini[1]) * dv)
            imgui.push_clip_rect(clip_min, clip_max, True)
            dl.add_image_rounded(
                icon, (x0, y0), (x1, y1), cell_uv0, cell_uv1,
                0xFFFFFFFF, rounding,
            )
        else:
            imgui.push_clip_rect((x0, y0), (x1, y1), True)
            dl.add_image(icon, pmini, pmaxi, uv0, uv1, 0xFFFFFFFF)
        imgui.pop_clip_rect()

    @classmethod
    def draw_fitted_cell_image(
        cls,
        dl: imgui.DrawList,
        icon,
        pmin,
        pmax,
        fbw,
        fbh,
        rounding,
        mode="FIT",
        inset=_IMAGE_CELL_CONTENT_INSET,
        offset_y=0.0,
    ):
        cls.draw_fitted_image(
            dl,
            icon,
            pmin,
            pmax,
            fbw,
            fbh,
            rounding,
            inset=inset,
            mode=mode,
            offset_y=offset_y,
        )

    @classmethod
    def draw_cell_border(cls, dl: imgui.DrawList, pmin, pmax, highlight: bool, rounding: float = 12.0):
        """绘制单元格描边：高亮(激活/悬停)时用 accent，否则与工具格相同的 10% 白。

        缩略图由 ImGui 的 ``add_image_rounded`` 裁剪。描边必须走同一套原生
        圆角几何；若改用连续圆角路径，大半径时两种轮廓会明显分离，在图片与
        描边之间露出背景。原生描边也避免了每个缩略图额外构建自定义路径。
        """
        theme = get_theme()
        col = theme.palette.accent if highlight else _WHITE_OVERLAY
        dl.add_rect(
            pmin,
            pmax,
            imgui.get_color_u32(col),
            rounding,
            thickness=_IMAGE_CELL_STROKE,
        )

    @staticmethod
    def draw_cell_bottom_bar(
        dl: imgui.DrawList,
        app: "AIStudio",
        pmin,
        pmax,
        label: str,
        bar_col_u32: int,
        text_color: Color | None = None,
        rounding: float = 9.0,
    ):
        """在单元格底部绘制一条带文字的横条(用于 Add 标签 / seq 序号 / 来源名)。"""
        app.font_manager.push_content_font()
        font_size = imgui.get_font_size()
        padding = 5
        bar_h = font_size + 2
        bar_x0 = pmin[0] + padding
        bar_y1 = pmax[1] - padding
        bar_y0 = bar_y1 - bar_h
        bar_x1 = pmax[0] - padding
        try:
            smooth_fill = draw_smooth_rect_filled
        except NameError:
            smooth_fill = None
        if smooth_fill is not None:
            smooth_fill(
                dl,
                (bar_x0, bar_y0),
                (bar_x1, bar_y1),
                bar_col_u32,
                rounding,
                target="controls",
            )
        else:
            # The standalone layout tests intentionally load this method
            # without the complete paint module.
            dl.add_rect_filled(
                (bar_x0, bar_y0),
                (bar_x1, bar_y1),
                bar_col_u32,
                rounding,
            )
        draw_ellipsized_text(
            dl,
            (bar_x0 + 4.0, bar_y0),
            (bar_x1 - 4.0, bar_y1),
            label,
            text_color if text_color is not None else (1, 1, 1, 1),
            align=(0.5, 0.5),
        )
        app.font_manager.pop_font()

    _num_drag_session: _NumberDragSession | None = None
    _num_temp_input_id = 0

    @classmethod
    def cancel_number_temp_input(cls) -> None:
        """Synchronously release the numeric TempInput owner, if any."""
        temp_input_id = cls._num_temp_input_id
        cls._num_temp_input_id = 0
        if temp_input_id == 0:
            return
        try:
            if imgui.get_active_id() == temp_input_id:
                imgui.clear_active_id()
        except (AttributeError, RuntimeError, TypeError):
            pass

    @classmethod
    def set_number_drag_cursor_origin(
        cls,
        window: bpy.types.Window | None,
        mouse_x: int,
        mouse_y: int,
    ) -> None:
        """Remember Blender's native window coordinates for the next scrub."""
        session = cls._num_drag_session
        if (session is not None and session.cursor_hidden) or window is None:
            return
        try:
            origin_x = int(mouse_x)
            origin_y = int(mouse_y)
        except (TypeError, ValueError):
            return
        cls._num_drag_session = _NumberDragSession(
            window=window,
            press_x=origin_x,
            press_y=origin_y,
        )

    @classmethod
    def release_number_drag_cursor(
        cls,
        window: bpy.types.Window | None,
        mouse_prev_press_x: int,
        mouse_prev_press_y: int,
    ) -> None:
        """Schedule cursor return after the native release event finishes."""
        session = cls._num_drag_session
        if session is None or not session.cursor_hidden or window is None:
            return
        try:
            same_window = session.window.as_pointer() == window.as_pointer()
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            same_window = session.window == window
        if not same_window:
            return
        try:
            return_x = int(mouse_prev_press_x)
            return_y = int(mouse_prev_press_y)
        except (TypeError, ValueError):
            return_x, return_y = session.press_x, session.press_y
        session.item_id = 0
        session.return_to = (return_x, return_y)
        if session.return_timer_registered:
            return
        session.return_timer_registered = True
        try:
            bpy.app.timers.register(
                lambda: cls._flush_number_drag_cursor_return_timer(session),
                first_interval=0.001,
            )
        except (AttributeError, RuntimeError, TypeError, ValueError):
            session.return_timer_registered = False
            cls._finish_number_drag(warp_to=(return_x, return_y))

    @classmethod
    def _flush_number_drag_cursor_return_timer(
        cls,
        session: _NumberDragSession,
    ) -> None:
        """Warp outside Blender's pointer-event dispatch."""
        session.return_timer_registered = False
        if cls._num_drag_session is not session or session.return_to is None:
            return None
        cls._finish_number_drag(warp_to=session.return_to)
        return None

    @classmethod
    def _begin_number_drag_cursor(cls) -> None:
        session = cls._num_drag_session
        if session is None or session.cursor_hidden:
            return
        try:
            session.window.cursor_modal_set("NONE")
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            return
        session.cursor_hidden = True

    @classmethod
    def _finish_number_drag(
        cls,
        *,
        warp_to: tuple[int, int] | None = None,
    ) -> None:
        session = cls._num_drag_session
        cls._num_drag_session = None
        if session is None or not session.cursor_hidden:
            return
        try:
            if warp_to is not None:
                session.window.cursor_warp(warp_to[0], warp_to[1])
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            pass
        finally:
            try:
                session.window.cursor_modal_restore()
            except (AttributeError, ReferenceError, RuntimeError, TypeError):
                pass

    @classmethod
    def cancel_number_drag(cls) -> None:
        cls._finish_number_drag()

    @classmethod
    def _blender_number_drag(
        cls,
        item_id: int,
        value: float,
        safe_val: float,
        safe_min: float,
        safe_max: float,
        *,
        is_int: bool,
        soft_range: tuple[float, float] | None = None,
    ) -> tuple[bool, float]:
        """Port of Blender's bounded number-button drag model.

        Mirrors ``numedit_but_NUM`` (interface_handlers.cc): the drag position
        is a normalized ``dragf`` over the soft range, horizontal motion within
        the drag threshold is locked (so a plain click stays a click), Shift
        slows the mapping ten times, and motion far from the press point gains
        a non-linear speed-up so large ranges stay reachable while nearby
        pixels give fine control.

        An explicit soft range controls sensitivity only. The session stays
        normalized to the hard bounds so a typed value above that soft range
        continues smoothly from its exact value instead of jumping down.
        """
        if not imgui.is_item_active():
            session = cls._num_drag_session
            if session is not None and session.item_id == item_id:
                cls.cancel_number_drag()
            return False, value

        softrange = safe_max - safe_min
        motion_range = softrange
        if soft_range is not None:
            candidate_range = abs(soft_range[1] - soft_range[0])
            if _math.isfinite(candidate_range) and candidate_range > 0.0:
                motion_range = candidate_range
        mouse_x = float(imgui.get_mouse_pos()[0])
        session = cls._num_drag_session
        if imgui.is_item_activated() or session is None or session.item_id != item_id:
            if session is not None and session.item_id not in {0, item_id}:
                cls.cancel_number_drag()
                session = None
            if session is None:
                session = _NumberDragSession(None, 0, 0)
                cls._num_drag_session = session
            dragf = (safe_val - safe_min) / softrange if softrange > 0.0 else 0.0
            session.item_id = item_id
            session.dragf = dragf
            session.start_x = mouse_x
            session.last_x = mouse_x
            session.locked = True
            return False, value

        dragf = session.dragf
        start_x = session.start_x
        last_x = session.last_x
        locked = session.locked
        io = imgui.get_io()
        if locked:
            # but_dragedit_update_mval: ignore motion within the drag lock and
            # restart the mapping from the unlock position.
            threshold = max(1.0, float(getattr(io, "mouse_drag_threshold", 6.0)) * 0.5)
            if abs(mouse_x - start_x) < threshold:
                return False, value
            start_x = last_x = mouse_x
            locked = False
            cls._begin_number_drag_cursor()

        dx = mouse_x - last_x
        session.start_x = start_x
        session.last_x = mouse_x
        session.locked = locked
        if dx == 0.0 or softrange <= 0.0:
            return False, value

        fac = 1.0
        if bool(getattr(io, "key_shift", False)):
            fac /= 10.0
        if is_int:
            deler = 500.0
            if motion_range > 600.0:
                deler = motion_range**0.75
            elif motion_range < 25.0:
                deler = 50.0
            elif motion_range < 100.0:
                deler = 100.0
            non_linear_pixel_map = 250.0
            non_linear_range_limit = 129.0
        else:
            deler = 500.0
            non_linear_pixel_map = 500.0
            non_linear_range_limit = 11.0
        deler /= fac

        if motion_range > non_linear_range_limit:
            non_linear_scale = abs(mouse_x - start_x) / non_linear_pixel_map
        else:
            non_linear_scale = 1.0
        if is_int:
            non_linear_scale = max(non_linear_scale, 0.5)

        increment = (dx / deler) * non_linear_scale
        if soft_range is not None:
            increment *= motion_range / softrange
        unclamped_dragf = dragf + increment
        dragf = min(1.0, max(0.0, unclamped_dragf))
        if dragf != unclamped_dragf:
            # Discard overshoot at a limit so reversing starts immediately from
            # the boundary instead of inheriting the accelerated drag origin.
            start_x = mouse_x
        session.dragf = dragf
        session.start_x = start_x
        session.last_x = mouse_x
        session.locked = locked
        new_val = safe_min + dragf * softrange
        if is_int:
            new_val = float(round(new_val))
        if new_val == float(value):
            return False, value
        return True, new_val

    @classmethod
    def labeled_slider_float(
        cls,
        label: str,
        value: float,
        v_min: float,
        v_max: float,
        text: str = "",
        fmt: str = "%.3f",
        fill_col: Color | None = None,
        bg_col: Color | None = None,
        rounding: float = 8,
        height: float | None = None,
        step: float | None = None,
        is_int: bool = False,
        hover_border: bool = False,
        reset_value: float | None = None,
    ) -> tuple[bool, float]:
        """Labelled relative numeric drag with temporary text input support."""
        theme = get_theme()
        palette = theme.palette
        _bg = bg_col or palette.surface
        _fill = fill_col or theme.controls.slider.grab.normal
        width = imgui.get_content_region_avail()[0]
        # Treat a non-positive height like the other shared controls' "auto"
        # value.  A caller that supplies a positive height still gets an
        # explicit per-instance override.
        # Keep the shared helper authoritative in the normal class, while
        # retaining a small fallback for isolated consumers that extract this
        # method without the surrounding module globals.
        # Resolve the text metric once.  Keep this local fallback self-contained
        # because a few lightweight consumers extract this method without the
        # rest of the module-level helpers.
        font_size_getter = getattr(imgui, "get_font_size", None)
        line_height_getter = getattr(imgui, "get_text_line_height", None)
        if callable(font_size_getter):
            text_metric = float(font_size_getter())
        elif callable(line_height_getter):
            text_metric = float(line_height_getter())
        else:
            text_metric = 16.0

        shared_height = globals().get("control_height")
        if callable(shared_height):
            default_height = float(shared_height())
        else:
            spacing = getattr(theme, "spacing", None)
            token_height = getattr(spacing, "control_height", 40.0)
            try:
                default_height = max(1.0, float(token_height), text_metric + 4.0)
            except (TypeError, ValueError):
                default_height = max(1.0, text_metric + 4.0)
        row_h = (
            default_height
            if height is None or float(height) <= 0.0
            else max(1.0, float(height))
        )
        row_h = max(row_h, text_metric + 4.0)

        imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, rounding)
        padding_helper = getattr(cls, "_push_control_frame_padding", None)
        if callable(padding_helper):
            padding_helper(row_h, padding_x=0.0)
        else:
            imgui.push_style_var(
                imgui.StyleVar.FRAME_PADDING,
                (0.0, max(0.0, (row_h - text_metric) * 0.5)),
            )
        imgui.set_next_item_width(width)
        safe_min = min(v_min, v_max)
        safe_max = max(v_min, v_max)
        if not all(_math.isfinite(x) for x in (safe_min, safe_max, value)):
            safe_min, safe_max = -10.0, 10.0
        safe_val = max(safe_min, min(safe_max, value))
        speed = float(step) if step is not None else (1.0 if is_int else 0.1)
        if not _math.isfinite(speed) or speed <= 0.0:
            speed = 1.0 if is_int else 0.1

        # DragScalar enters its native temporary input on a plain release-click
        # (io.config_drag_click_to_input_text), Ctrl+click, or double-click;
        # dragging past the threshold adjusts the value instead. The native
        # drag output is ignored: drag math follows Blender's number-button
        # model (_blender_number_drag). The custom row overdraws the frame,
        # while text-input mode stays native.
        expected_item_id = imgui.get_id(label)
        previous_temp_input_id = getattr(cls, "_num_temp_input_id", 0)
        temp_input_was_active = (
            previous_temp_input_id != 0
            and previous_temp_input_id == expected_item_id
            and imgui.temp_input_is_active(previous_temp_input_id)
        )
        _ = speed  # native drag speed is unused; Blender's model drives drags
        flags = imgui.SliderFlags.ALWAYS_CLAMP
        if is_int:
            int_min = int(_math.ceil(safe_min))
            int_max = int(_math.floor(safe_max))
            if int_min > int_max:
                int_min = int_max = int(round(safe_val))
            native_changed, raw_val = imgui.drag_int(
                label,
                int(round(safe_val)),
                0.0,
                int_min,
                int_max,
                "%d",
                flags,
            )
            native_val = float(raw_val)
        else:
            native_changed, native_val = imgui.drag_float(
                label,
                safe_val,
                0.0,
                safe_min,
                safe_max,
                safe_numeric_format(fmt, "%.3f"),
                flags,
            )
        item_id = imgui.get_item_id()
        cls._play_item_hover()
        imgui.pop_style_var(2)

        temp_input_active = imgui.temp_input_is_active(item_id)
        if temp_input_active:
            # Text editing applies ImGui's exact parsed value.
            cls._num_temp_input_id = item_id
            cancel_drag = getattr(cls, "cancel_number_drag", None)
            if cancel_drag is not None:
                cancel_drag()
            if native_changed:
                cls._play_slider_sound(safe_val, float(native_val), safe_min, safe_max)
            return native_changed, float(native_val)

        if temp_input_was_active and previous_temp_input_id == item_id:
            # Enter, keypad Enter, focus loss, and Escape all finish TempInput
            # inside DragScalar. Keep its parsed result on that transition
            # frame instead of falling through to the custom scrub path.
            cls._num_temp_input_id = 0
            cancel_drag = getattr(cls, "cancel_number_drag", None)
            if cancel_drag is not None:
                cancel_drag()
            if native_changed:
                cls._play_slider_sound(safe_val, float(native_val), safe_min, safe_max)
            return native_changed, float(native_val)

        changed, val = cls._blender_number_drag(
            item_id,
            value,
            safe_val,
            safe_min,
            safe_max,
            is_int=is_int,
        )
        if changed:
            cls._play_slider_sound(safe_val, float(val), safe_min, safe_max)
        display_val = val if changed else value

        dl = imgui.get_window_draw_list()
        p_min = imgui.get_item_rect_min()
        p_max = imgui.get_item_rect_max()
        item_w = p_max[0] - p_min[0]
        item_h = max(p_max[1] - p_min[1], row_h)

        draw_smooth_rect_filled(
            dl, p_min, p_max, imgui.get_color_u32(_bg), rounding, target="controls"
        )
        bar_val = max(safe_min, min(safe_max, display_val))
        ratio = (bar_val - safe_min) / (safe_max - safe_min) if safe_max > safe_min else 0.0
        ratio = max(0.0, min(1.0, ratio))
        fill_w = item_w * ratio
        if fill_w > 0:
            draw_smooth_rect_filled(
                dl,
                p_min,
                (p_min[0] + fill_w, p_max[1]),
                imgui.get_color_u32(_fill),
                rounding,
                target="controls",
            )

        white = imgui.get_color_u32((1, 1, 1, 1))
        pad_x = 12.0
        if text:
            ts = imgui.calc_text_size(text)
            dl.add_text((p_min[0] + pad_x, p_min[1] + (item_h - ts[1]) * 0.5), white, text)
        try:
            val_str = fmt % display_val
        except (TypeError, ValueError):
            val_str = f"{display_val:.3f}"
        vs = imgui.calc_text_size(val_str)
        dl.add_text((p_max[0] - vs[0] - pad_x, p_min[1] + (item_h - vs[1]) * 0.5), white, val_str)

        if hover_border:
            draw_item_hover_border(rounding=rounding)

        reset = try_backspace_reset(reset_value)
        if reset is not None:
            cls._play_widget_sound("button", "click")
            return True, float(reset)

        return changed, val

    @classmethod
    def bool_toggle(
        cls,
        label: str,
        value: bool,
        text: str = "",
        sound_key: str | None = None,
        hover_border: bool = False,
        reset_value: bool | None = None,
    ) -> tuple[bool, bool]:
        """布尔开关，可选左侧说明文字。"""
        if hover_border:
            imgui.begin_group()
        if text:
            imgui.text(text)
            imgui.same_line()
        cb_scope = push_checkbox(bool(value))
        changed, val = imgui.checkbox(label, value)
        cb_scope.pop()
        cls._play_item_hover(sound_key=sound_key)
        if changed:
            cls._play_widget_sound("button", "click", sound_key=sound_key)
        if hover_border:
            imgui.end_group()
            draw_item_hover_border(rounding=8.0)

        reset = try_backspace_reset(reset_value)
        if reset is not None:
            cls._play_widget_sound("button", "click", sound_key=sound_key)
            return True, bool(reset)

        return changed, val

    @classmethod
    def color_edit_wheel(
        cls,
        label: str,
        color: tuple[float, ...] | list[float],
        *,
        show_alpha: bool = True,
    ) -> tuple[bool, tuple[float, ...]]:
        """内联色相环拾色器。"""
        if len(color) >= 4:
            rgba = [float(color[0]), float(color[1]), float(color[2]), float(color[3])]
        else:
            rgba = [float(color[0]), float(color[1]), float(color[2]), 1.0]

        flags = imgui.ColorEditFlags.PICKER_HUE_WHEEL
        flags |= imgui.ColorEditFlags.NO_SIDE_PREVIEW
        flags |= imgui.ColorEditFlags.NO_INPUTS
        if show_alpha:
            flags |= imgui.ColorEditFlags.ALPHA_BAR

        imgui.set_next_item_width(-1)
        if show_alpha and hasattr(imgui, "color_picker4"):
            changed, new_col = imgui.color_picker4(f"##{label}_wheel", rgba, flags)
            return changed, tuple(new_col)
        if show_alpha and len(rgba) >= 4:
            changed, new_col = imgui.color_edit4(f"##{label}_wheel", rgba, flags)
            return changed, tuple(new_col)
        changed, new_col = imgui.color_edit3(f"##{label}_wheel", rgba[:3], flags)
        return changed, (*new_col[:3], 1.0)

    @classmethod
    def color_edit_swatch(
        cls,
        label: str,
        color: tuple[float, ...] | list[float],
        *,
        width: float | None = None,
        show_alpha: bool = True,
        popup_id: str | None = None,
        context: bpy.types.Context | None = None,
        linear_color: bool = True,
    ) -> tuple[bool, tuple[float, ...]]:
        """全宽颜色条 + 点击弹出拾色器。"""
        return ColorPickerPopup.draw_swatch(
            label,
            color,
            width=width,
            show_alpha=show_alpha,
            popup_id=popup_id,
            context=context,
            linear_color=linear_color,
        )

    @classmethod
    def progress_bar_with_overlay(
        cls,
        progress: float,
        size: tuple[float, float],
        overlay: str = "",
    ):
        imgui.progress_bar(progress, size, "")
        pmin = imgui.get_item_rect_min()
        dl = imgui.get_window_draw_list()
        font = imgui.get_font()
        font_size = imgui.get_font_size()
        text_size = imgui.calc_text_size(overlay)
        x = pmin[0] + (size[0] - text_size[0]) / 2
        y = pmin[1] + (size[1] - text_size[1]) / 2
        # 绘制文字
        dl.add_text(font, font_size, (x, y), 0xFFFFFFFF, overlay)
