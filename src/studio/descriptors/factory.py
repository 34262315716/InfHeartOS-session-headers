from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Dict, Tuple, TYPE_CHECKING

from slimgui import imgui

from .base import PropertyType, WidgetDescriptor
from .prompt_token import PromptTokenOverlay
from ..assets.prompt_projection import PromptProjection, copy_raw_selection, with_ime_preedit, wrap_atomic_projection
from ..cards.text_menu import Rect, draw_prompt_menu_selection
from ..config.model_config import resolve_dynamic_bounds, resolve_dynamic_options
from ..gui.app.app import App
from ..gui.overlay_manager import OverlayLevel
from ..gui.app.style_scopes import style_scopes
from ..gui.app.themes import get_theme
from ..gui.controls import (
    Box,
    BoxStyle,
    Drag,
    Dropdown,
    EnumTile,
    Toggle,
    configure_expanded_enum_tile,
    drag_style,
    dropdown_style,
    enum_tile_style,
)
from ..core.common import WidgetName
from ...i18n import _T


def _option_label(label: str | None, ctxt: str) -> str:
    """Translate an enum option, leaving letterless values such as "16:9" as they are.

    Blender's own catalogs translate some of them ("16:9" reads "16:9 해상도" in
    Korean), which mislabels an aspect ratio.
    """
    if isinstance(label, str) and not any(char.isalpha() for char in label):
        return label
    return _T(label, ctxt)


if TYPE_CHECKING:
    from ..clients.wrapper import StudioWrapper
    from ..panels.app import AIStudio

# resize 柄：等腰直角三角；r 为圆角半径，≈ 设计稿 2/19.65 * size
_GRIP_DESIGN_W = 19.6522216796875


def _corner_bezier_k(interior_deg: float) -> float:
    sweep = math.radians(180.0 - interior_deg)
    return (4.0 / 3.0) * math.tan(sweep / 4.0) / (2.0 * math.sin(sweep * 0.5))


def _grip_corner_handles(
    p0: Tuple[float, float],
    p3: Tuple[float, float],
    t0: Tuple[float, float],
    t3: Tuple[float, float],
    interior_deg: float,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    chord = math.hypot(p3[0] - p0[0], p3[1] - p0[1])
    h = chord * _corner_bezier_k(interior_deg)
    n0 = math.hypot(t0[0], t0[1]) or 1.0
    n3 = math.hypot(t3[0], t3[1]) or 1.0
    c1 = (p0[0] + t0[0] / n0 * h, p0[1] + t0[1] / n0 * h)
    c2 = (p3[0] - t3[0] / n3 * h, p3[1] - t3[1] / n3 * h)
    return c1, c2


def _drag_style(descriptor: WidgetDescriptor):
    """从 ui_style / 主题构建拖拽样式(每帧刷新,实例长期持有)。"""
    descriptor._apply_ui_style_colors()
    style = drag_style(rounding=descriptor.frame_rounding())
    strokes = descriptor.decoration_layers()
    if strokes:
        style = replace(style, box=replace(style.box, strokes=strokes))
    return style


class DescriptorFactory:
    """type→类 注册表 + 按 widget 名覆盖。

    用作类装饰器:
      - ``@DescriptorFactory.register``              按 ``cls.ptype.name`` 注册(通用类型)
      - ``@DescriptorFactory.register_for_name(n)``  按 widget 名注册(覆盖优先级更高)
    """

    _registry: Dict[str, type] = {}
    # 按 widget_name 派生（优先级高于按 PropertyType 注册），用于 prompt 这种需要"特殊 widget" 的命名情形
    _name_overrides: Dict[str, type] = {}

    @classmethod
    def register(cls, descriptor_class: type) -> type:
        cls._registry[descriptor_class.ptype.name] = descriptor_class
        return descriptor_class

    @classmethod
    def register_for_name(cls, wname: str):
        def deco(descriptor_class: type) -> type:
            cls._name_overrides[wname] = descriptor_class
            return descriptor_class

        return deco

    @classmethod
    def create(cls, wname: str, wtype: str, owner: Any) -> WidgetDescriptor:
        desctype = cls._name_overrides.get(wname) or cls._registry.get(wtype, WidgetDescriptor)
        return desctype(wname, owner)


@DescriptorFactory.register
class IntDescriptor(WidgetDescriptor):
    ptype: PropertyType = PropertyType.INT

    def __init__(self, widget_name: str, owner: Any) -> None:
        super().__init__(widget_name, owner)
        self._drag = Drag(drag_style(), f"##{widget_name}")

    def _calc_window_title(self) -> str:
        return "##Int"

    def display_content(self, wrapper, app: App):
        cfg = {
            "default": 0,
            "min": -65535,
            "max": +65535,
            "step": 1,
        }
        cfg.update(self.widget_def)
        display_name = self.display_name
        if not self.hide_title:
            imgui.text(display_name)
        # 边界可随其他参数联动(如 Tripo 面数上限随 quad/精细几何变化);
        # Drag 会把越界的当前值钳回范围并在写回时收敛。
        minimum, maximum = resolve_dynamic_bounds(cfg, self.adapter.get_value)
        vmin = max(-(2**30), int(minimum if minimum is not None else -65535))
        vmax = min(2**30 - 1, int(maximum if maximum is not None else +65535))
        self._drag.range(vmin, vmax).speed(float(cfg.get("step", 1))).fmt("%d").text(display_name)
        self._drag.style(_drag_style(self)).reset_to(float(cfg.get("default", 0)))
        _, val = self._drag.size(0).render(float(int(self.value)))
        self.value = int(round(val))


@DescriptorFactory.register
class FloatDescriptor(WidgetDescriptor):
    ptype: PropertyType = PropertyType.FLOAT

    def __init__(self, widget_name: str, owner: Any) -> None:
        super().__init__(widget_name, owner)
        self._drag = Drag(drag_style(), f"##{widget_name}")

    def _calc_window_title(self) -> str:
        return "##Float"

    def display_content(self, wrapper, app: App):
        cfg = {
            "min": 0.0,
            "max": 1.0,
            "step": 0.01,
            "default": 0.0,
        }
        cfg.update(self.widget_def)
        display_name = self.display_name

        if not self.hide_title:
            imgui.text(display_name)
        vmin = max(float(cfg.get("min", 0.0)), -imgui.FLT_MIN * 0.5)
        vmax = min(float(cfg.get("max", 1.0)), imgui.FLT_MAX * 0.5)
        self._drag.range(vmin, vmax).speed(float(cfg.get("step", 0.01))).fmt("%.2f").text(display_name)
        self._drag.style(_drag_style(self)).reset_to(float(cfg.get("default", 0.0)))
        _, val = self._drag.size(0).render(float(self.value))
        self.value = val


@DescriptorFactory.register
class BoolDescriptor(WidgetDescriptor):
    ptype: PropertyType = PropertyType.BOOLEAN

    def __init__(self, widget_name: str, owner: Any) -> None:
        super().__init__(widget_name, owner)
        self._toggle = Toggle(f"##{widget_name}")

    def display_content(self, wrapper, app: App):
        _, val = self._toggle.render(bool(self.value), self.display_name)
        self.value = val


@DescriptorFactory.register
class EnumDescriptor(WidgetDescriptor):
    ptype: PropertyType = PropertyType.ENUM

    def __init__(self, widget_name: str, owner: Any) -> None:
        super().__init__(widget_name, owner)
        self._dropdown = Dropdown(dropdown_style(), f"##{widget_name}")
        self._enum_tile = EnumTile(enum_tile_style(), f"##{widget_name}")

    @property
    def enum_style(self) -> str:
        return self.ui_style.get("enum_style", "dropdown")

    def _calc_window_title(self) -> str:
        return "##Enum"

    def _dropdown_style(self):
        """从 ui_style / 主题构建下拉样式(每帧刷新,实例长期持有)。"""
        self._apply_ui_style_colors()
        return dropdown_style(rounding=self.frame_rounding())

    def display_content(self, wrapper, app: App):
        """公共前奏(标题 + options + 翻译)在此处理,两种表现各自只负责建控件 + render。"""
        if not self.hide_title:
            imgui.text(self.display_name)
        options = self.widget_def.get("options", [])
        if self.widget_def.get("dynamic_options"):
            options = resolve_dynamic_options(self.widget_def, self.adapter.get_value)
            if options and self.value not in options:
                default = self.widget_def.get("default")
                self.value = default if default in options else options[0]
        if not options:
            return
        # Keep all dynamic enum labels behind the shared translation helper.
        # Metadata/value fields may be missing (``None``), while Blender's
        # translation API requires a string msgid.  ``_T`` normalizes those
        # values and provides the common translation cache/fallback behavior.
        ctxt = self.adapter.get_ctxt() or ""
        labels = self.ui_style.get("option_labels")
        items = [(opt, _option_label(labels.get(opt, opt) if labels else opt, ctxt)) for opt in options]
        if self.enum_style == "expand":
            self._render_expand(items)
        else:
            value = self.value
            label = labels.get(value, value) if labels and isinstance(value, str) else value
            self._render_dropdown(items, _option_label(label, ctxt))

    def _render_dropdown(self, items: list, preview: str) -> None:
        """自绘下拉框(controls.Dropdown):外/内描边 + 状态色文本 + 三角箭头指示。"""
        layers = self.decoration_layers()
        padding = get_theme().spacing.card_padding[0] * 2
        self._dropdown.style(self._dropdown_style()).stroke(*layers).size(0).padding(padding)
        changed, new_value = self._dropdown.render(preview, items, self.value)
        if changed:
            self.value = new_value

    def _render_expand(self, items: list) -> None:
        """平铺枚举(controls.EnumTile):块容器(单描边) + 单描边纯文字按钮。"""
        self._apply_ui_style_colors()
        layers = self.decoration_layers()
        changed, new_value = configure_expanded_enum_tile(
            self._enum_tile,
            rounding=self.frame_rounding(),
            strokes=layers,
            fit_labels=tuple(label for _value, label in items) if self.ui_style.get("fit_labels") else (),
        ).render(items, self.value)
        if changed:
            self.value = new_value


@DescriptorFactory.register
class ComboDescriptor(EnumDescriptor):
    ptype: PropertyType = PropertyType.COMBO


@DescriptorFactory.register
class StringDescriptor(WidgetDescriptor):
    ptype: PropertyType = PropertyType.STRING
    # 存储拖拽状态，key 为 widget_name(临时状态，不需要持久化)
    _drag_states: Dict[int, bool] = {}
    _drag_start_y: Dict[int, float] = {}
    _drag_start_height: Dict[int, float] = {}
    # 存储高度值，key 为 height_key(内存存储，不持久化)
    _heights: Dict[int, float] = {}

    @property
    def value(self):
        return self.adapter.get_value(self.widget_name)

    @value.setter
    def value(self, value):
        old_key = id(self.value)
        new_key = id(value)
        self._set_height(new_key, self._get_height(old_key))
        self._pop_height(old_key)
        self.adapter.set_value(self.widget_name, value)

    def _calc_default_lh(self) -> float:
        line_h = imgui.get_text_line_height()
        pad_y = imgui.get_style().frame_padding[1]
        return line_h * 5 + pad_y * 2

    def _get_height(self, height_key: int) -> float:
        return self._heights.get(height_key, self._calc_default_lh())

    def _set_height(self, height_key: int, height: float) -> None:
        """设置指定 widget 的高度值"""
        self._heights[height_key] = height

    def _pop_height(self, height_key: int) -> None:
        """删除指定 widget 的高度值"""
        self._heights.pop(height_key, None)

    def _calc_window_title(self) -> str:
        return "##String"

    def display_content(self, wrapper, app: App):
        multiline = self.ui_style.get("multiline", False)
        resizable = self.ui_style.get("resizable", False) if multiline else False

        if not self.hide_title:
            imgui.text(self.display_name)
        sb_scope = style_scopes().push_text_input()
        app.font_manager.push_content_font()

        # 获取或初始化高度值
        height_key = id(self.value)
        child_height = self._get_height(height_key) if multiline else 0
        if multiline:
            mlt_flags = imgui.InputTextFlags.WORD_WRAP
            changed, val = imgui.input_text_multiline(f"##{self.widget_name}", str(self.value), (-1, child_height), mlt_flags)
        else:
            imgui.push_item_width(imgui.get_content_region_avail()[0])
            changed, val = imgui.input_text(f"##{self.widget_name}", str(self.value))
            imgui.pop_item_width()
        if changed:
            self.value = val
        app.font_manager.pop_font()
        sb_scope.pop()

        # 如果 resizable=True，绘制并处理控制柄
        if resizable and multiline:
            self._draw_resize_grip(height_key, child_height)

    def _draw_resize_grip(
        self,
        height_key: int,
        child_height: float,
        *,
        grip_clip: Tuple[Tuple[float, float], Tuple[float, float]] | None = None,
    ):
        """绘制并处理调整大小的控制柄(圆角三角，右下角锚定)。"""
        GRIP_SIZE = 24.0
        GRIP_MARGIN = 6.0
        min_height = 100.0
        size = GRIP_SIZE
        grip_h = size
        margin = GRIP_MARGIN

        if grip_clip is not None:
            clip_min, clip_max = grip_clip
        else:
            clip_min = imgui.get_item_rect_min()
            clip_max = imgui.get_item_rect_max()

        # 三角形锚点：裁剪区域右下角，留 margin
        right = clip_max[0] - margin
        bottom = clip_max[1] - margin

        # 确保三角形完整在裁剪区域内
        right = max(clip_min[0] + size, min(right, clip_max[0]))
        bottom = max(clip_min[1] + grip_h, min(bottom, clip_max[1]))

        right = round(right)
        bottom = round(bottom)

        grip_min_x = right - size
        grip_min_y = bottom - grip_h

        mouse_pos = imgui.get_mouse_pos()
        mouse_x, mouse_y = mouse_pos[0], mouse_pos[1]

        is_hovered = grip_min_x <= mouse_x <= right and grip_min_y <= mouse_y <= bottom

        is_dragging = height_key in self._drag_states and self._drag_states[height_key]

        if imgui.is_mouse_clicked(imgui.MouseButton.LEFT) and is_hovered:
            self._drag_states[height_key] = True
            self._drag_start_y[height_key] = mouse_y
            self._drag_start_height[height_key] = child_height

        if is_dragging:
            if imgui.is_mouse_down(imgui.MouseButton.LEFT):
                delta_y = mouse_y - self._drag_start_y[height_key]
                new_height = self._drag_start_height[height_key] + delta_y
                new_height = max(min_height, new_height)
                self._set_height(height_key, new_height)
            else:
                self._drag_states[height_key] = False

        # 按钮配色：正常 / 悬停 / 激活(拖拽中)
        grip = get_theme().controls.text_input.resize_grip
        if is_dragging:
            grip_color = imgui.get_color_u32(grip.pressed)
        elif is_hovered:
            grip_color = imgui.get_color_u32(grip.hovered)
        else:
            grip_color = imgui.get_color_u32(grip.normal)

        r = size * (2.0 / _GRIP_DESIGN_W)
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        l45 = r * (math.sqrt(2.0) + 1.0)
        segs = 16

        p_tr_r = (right, bottom - size + l45)
        p_tr_h = (right - l45 * inv_sqrt2, bottom - size + l45 * inv_sqrt2)
        p_br_r = (right, bottom - r)
        p_br_b = (right - r, bottom)
        p_bl_b = (right - size + l45, bottom)
        p_bl_h = (right - size + l45 * inv_sqrt2, bottom - l45 * inv_sqrt2)

        c_tr = _grip_corner_handles(p_tr_h, p_tr_r, (1.0, -1.0), (0.0, 1.0), 45.0)
        c_br = _grip_corner_handles(p_br_r, p_br_b, (0.0, 1.0), (-1.0, 0.0), 90.0)
        c_bl = _grip_corner_handles(p_bl_b, p_bl_h, (-1.0, 0.0), (1.0, -1.0), 45.0)

        dl = imgui.get_window_draw_list()
        dl.path_clear()
        dl.path_line_to(p_tr_h)
        dl.path_bezier_cubic_curve_to(c_tr[0], c_tr[1], p_tr_r, segs)
        dl.path_line_to(p_br_r)
        dl.path_bezier_cubic_curve_to(c_br[0], c_br[1], p_br_b, segs)
        dl.path_line_to(p_bl_b)
        dl.path_bezier_cubic_curve_to(c_bl[0], c_bl[1], p_bl_h, segs)
        dl.path_line_to(p_tr_h)
        dl.path_fill_convex(grip_color)


@DescriptorFactory.register_for_name(WidgetName.PROMPT)
class PromptDescriptor(StringDescriptor):
    """Multiline prompt editor with projected, atomic image tokens.

    PromptTokenOverlay owns projection, highlighting, @ insertion, dragging, and dropping;
    this descriptor only coordinates it around ``input_text_multiline``.
    """

    def __init__(self, widget_name: str, owner: Any) -> None:
        super().__init__(widget_name, owner)
        self._overlay = PromptTokenOverlay(self)

    def is_input_active(self) -> bool:
        return self._overlay.input_is_active()

    def cancel_input_session(self, *, keep_pinned: bool = True) -> None:
        self._overlay.cancel_input_session(keep_pinned=keep_pinned)

    def input_session_hit_test(self, position: tuple[float, float]) -> bool:
        return self._overlay.input_session_hit_test(position)

    @StringDescriptor.value.setter
    def value(self, value):
        # 高度绑定 descriptor 而非 id(value)：adapter 每帧可能返回新 str，按 value-id 跟踪会丢高度
        self.adapter.set_value(self.widget_name, value)

    def replace_text(self, text: str) -> None:
        # A programmatic edit keeps the prompt's Ctrl+Z history and caret.
        self.value = text
        self._overlay._finish_programmatic_input_edit(len(text))

    def _register_card_prompt(self, app: AIStudio, wrapper: StudioWrapper, overlay: PromptTokenOverlay,
                              projection: PromptProjection, rect: Rect, focused: bool) -> None:
        workspace = getattr(app, "card_workspace", None)
        if workspace is None:
            return
        client = app.client
        model_name = client.current_model_name
        panel = app.active_panel
        # UniversalClient and descriptors are reused across model changes.
        # Identical inherited text is not proof that this is the same draft.
        key = ("generation", id(self), model_name, panel)

        def valid():
            return (not getattr(app, "scene_mode", False) and app.client is client and client.current_model_name == model_name
                    and app.client_wrapper is wrapper and app.active_panel == panel)

        def write(text, cursor):
            if not valid():
                raise ValueError("The prompt target changed; choose the input again")
            self.value = text
            overlay._finish_programmatic_input_edit(cursor)

        def selection():
            selected = overlay._input_selection_chars
            if not selected:
                return ""
            start, end = sorted(selected)
            return str(self.value)[projection.display_to_raw(start, "left"):
                                   projection.display_to_raw(end, "right")]

        def selection_range():
            selected = overlay._input_selection_chars
            if not selected:
                return None
            start, end = sorted(selected)
            return (projection.display_to_raw(start, "left"), projection.display_to_raw(end, "right"))

        from ..core.generation_state import model_identity
        config = client.model_config
        category = str(getattr(config.category, "value", config.category))

        target = workspace.register_prompt(key, _T("Generation prompt"), rect,
            read=lambda: str(self.value), write=write,
            cursor=lambda: overlay._input_cursor_raw, selection=selection,
            valid=valid, focused=focused, selection_range=selection_range,
            origin={"kind": "generation", "panel": str(getattr(panel, "value", panel)),
                    "generation_type": category, "model_name": model_name,
                    "model_identity": model_identity(config), "field": str(self.widget_name)},
            token_spans=lambda: tuple((token.raw_start, token.raw_end) for token in projection.tokens),
            references=lambda: tuple({"span": [token.raw_start, token.raw_end], "label": token.label,
                "token": token.raw_text, "binding_id": token.binding_id, "source_kind": token.source_kind}
                for token in projection.tokens))
        self._card_prompt_target = target
        snapshot = workspace.draw_prompt_menu(key, select=lambda start, end: overlay.select_raw_range(start, end)
                                              if valid() else None)
        if not focused and snapshot is not None and overlay.scroll_geometry_interactive():
            draw_prompt_menu_selection(f"##{self.widget_name}", projection, rect, snapshot)

    def display_content(self, wrapper, app: App):
        if not self.ui_style.get("multiline"):
            super().display_content(wrapper, app)
            return
        overlay = self._overlay
        if overlay.input_session_cancelled_this_frame():
            return
        resizable = self.ui_style.get("resizable", False)

        if not self.hide_title:
            imgui.text(self.display_name)
        sb_scope = style_scopes().push_text_input()
        app.font_manager.push_content_font()

        height_key = id(self)
        child_height = self._get_height(height_key)
        preedit_text = getattr(app, "ime_preedit_text", lambda _id: "")(imgui.get_id(f"##{self.widget_name}"))
        overlay.prepare_text_edit((id(wrapper), wrapper.model_name), composing=bool(preedit_text))
        prompt_before = str(self.value)
        bindings_before = wrapper.get_asset_bindings()
        overlay.refresh_reference_display_labels(wrapper.get_prompt_asset_list())
        inp_guess = overlay.resolve_input_rect(child_height)
        projection_before = overlay.project_prompt(
            prompt_before,
            bindings_before,
            overlay.resolve_wrap_w(inp_guess[0], inp_guess[1]),
        )
        if preedit_text:
            projection_before = with_ime_preedit(projection_before, overlay._input_cursor_raw, preedit_text)
            projection_before = wrap_atomic_projection(
                projection_before, overlay.resolve_wrap_w(*inp_guess),
                lambda text: imgui.calc_text_size(text)[0],
            )
        copy_selection = overlay._input_selection_chars
        previous_projection = overlay.begin_input_frame(projection_before)
        estimated_layout = overlay.build_frame_layout(
            projection_before,
            inp_guess[0],
            inp_guess[1],
        )
        overlay.steal_click_before_input(estimated_layout)
        overlay.clear_active_while_drag()
        disable_tok = overlay.should_disable_input_for_token_mouse()
        # The transient picker stays focusless so the prompt keeps its native
        # editing session. Only its navigation-key frames become read-only.
        overlay.sync_prompt_popup_state()
        popup_navigation_key = overlay.prompt_popup_owns_navigation_key()

        mlt_flags = (
            imgui.InputTextFlags.NO_HORIZONTAL_SCROLL
            | imgui.InputTextFlags.NO_UNDO_REDO
            | imgui.InputTextFlags.CALLBACK_CHAR_FILTER
            | imgui.InputTextFlags.CALLBACK_ALWAYS
            | imgui.InputTextFlags.CALLBACK_EDIT
        )
        input_label = f"##{self.widget_name}"
        input_item_id = imgui.get_id(input_label)
        clipboard_image = overlay.take_clipboard_image_paste(input_item_id)
        if popup_navigation_key or clipboard_image is not None:
            # 剪贴板是图片时本帧只读, 防止 ImGui 再把同一剪贴板的文本粘进去
            mlt_flags |= imgui.InputTextFlags.READ_ONLY
        imgui.set_next_item_allow_overlap()
        positional_focus_requested = overlay.take_pending_prompt_focus()
        if positional_focus_requested:
            imgui.set_keyboard_focus_here()
        if disable_tok:
            imgui.push_style_var(imgui.StyleVar.DISABLED_ALPHA, 1.0)
            imgui.begin_disabled(True)
        # Native multiline input still owns text selection and IME handling,
        # but its silhouette follows the same semantic radius as Studio controls.
        imgui.push_style_var(
            imgui.StyleVar.FRAME_ROUNDING,
            max(self.frame_rounding(), get_theme().radius.control_inner),
        )
        changed, val = imgui.input_text_multiline(
            input_label,
            projection_before.display_text,
            (-1, child_height),
            mlt_flags,
            overlay.make_input_callback(projection_before, bindings_before, previous_projection),
        )
        prompt_input_active = imgui.is_item_active()
        if prompt_input_active and previous_projection is not None:
            # Ctrl+C/X 复制 raw 文本, 让 @ 引用随文本一起复制, 粘贴后仍是引用
            copy_raw_selection(previous_projection, copy_selection)
        focus_activation_consumed = overlay.remember_input_state(
            prompt_input_active,
            input_item_id,
        )
        imgui.pop_style_var(1)
        if disable_tok:
            imgui.end_disabled()
            imgui.pop_style_var(1)
        inp_rmin = imgui.get_item_rect_min()
        inp_rmax = imgui.get_item_rect_max()
        overlay.remember_layout(inp_rmin, inp_rmax)
        # 必须紧贴 input_text_multiline：begin_drag_drop_target 绑定 LastItem。
        drop_hovering, drop_token = overlay.probe_drop()
        # 之后追加进 InputText 内部子窗口读取本帧最终滚动（会替换 LastItem）。
        scroll_y = overlay.sample_child_scroll(
            input_label,
            inp_rmin,
            inp_rmax,
            preserve_input_focus=(
                positional_focus_requested or focus_activation_consumed
            ),
        )
        raw_value = overlay.raw_value_after_edit(projection_before, val, changed, bindings_before)
        if raw_value is not None:
            self.value = raw_value
            wrapper.prune_asset_bindings(str(self.value))
        projection_rendered_by_input = overlay.take_rendered_projection(projection_before)
        actual_layout = overlay.build_frame_layout(
            projection_rendered_by_input,
            inp_rmin,
            inp_rmax,
            scroll_y,
        )
        overlay.reset_input_after_atomic_edit()
        if prompt_input_active and hasattr(app, "note_ime_caret"):
            app.note_ime_caret(input_item_id, overlay._input_cursor_raw or 0, preedit_text)
        preedit_token = getattr(projection_rendered_by_input, "preedit", None)
        if preedit_text and preedit_token is not None and hasattr(app, "publish_ime_preedit_rects"):
            from .prompt_token import _screen_rects_for_span

            app.publish_ime_preedit_rects(_screen_rects_for_span(
                actual_layout.projection.display_text, actual_layout.line_ranges,
                preedit_token.display_start, preedit_token.display_end,
                actual_layout.text_min, actual_layout.line_height,
            ))
        if clipboard_image is not None:
            overlay.paste_clipboard_image(wrapper, app, clipboard_image)
        prompt_after_input = str(self.value)
        overlay.remember_trigger_anchor(actual_layout)
        overlay.finish_drop(actual_layout, drop_hovering, drop_token)
        overlay.request_popup_if_pending(prompt_after_input)
        overlay.handle_number_shortcuts(
            wrapper,
            app,
            input_active=overlay.input_is_active(),
        )
        overlay_manager = getattr(app, "overlay_manager", None)
        if overlay_manager is None:
            overlay.draw_pick_popup(wrapper, app)
        else:
            overlay_manager.defer_window(
                f"prompt_picker:{id(overlay):x}",
                lambda: overlay.draw_pick_popup(wrapper, app),
                level=OverlayLevel.PICKER,
            )
        # Post-input callback/layout changes are not in ImGui's rendered buffer
        # until the next frame. Keep drawing, hit testing, and drag geometry on
        # the exact projection submitted to InputText this frame.
        overlay.draw_overlay(
            wrapper,
            app,
            actual_layout,
        )
        overlay.remember_text_edit()

        self._register_card_prompt(app, wrapper, overlay, projection_rendered_by_input,
                                   (tuple(inp_rmin), tuple(inp_rmax)), prompt_input_active)

        app.font_manager.pop_font()
        sb_scope.pop()

        if resizable:
            self._draw_resize_grip(height_key, child_height, grip_clip=(inp_rmin, inp_rmax))

        target = getattr(self, "_card_prompt_target", None)
        workspace = getattr(app, "card_workspace", None)
        if workspace is not None and target is not None:
            from ..component.card_text_actions import draw_text_actions
            from ..component.card_result_inline import draw_origin_result_notice
            draw_text_actions(app, workspace, target)
            draw_origin_result_notice(app, workspace, target.origin)


@DescriptorFactory.register
class ColorDescriptor(WidgetDescriptor):
    ptype: PropertyType = PropertyType.COLOR

    def is_visible(self) -> bool:
        color = self.value
        if not hasattr(color, "__iter__"):
            return False
        return super().is_visible()

    def _calc_window_title(self) -> str:
        return f"##{self.title}_{self.widget_name}"

    def display_content(self, wrapper, app: App):
        display_name = self.display_name
        if not self.hide_title:
            imgui.text(display_name)
        self._apply_ui_style_colors()
        imgui.push_item_width(120)
        style = BoxStyle(fill=self.col_widget, rounding=self.frame_rounding())
        with Box(style, "##Color").flags(child_flags=self.flags):
            imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (0, 0))
            flags = imgui.ColorEditFlags.ALPHA_BAR
            flags |= imgui.ColorEditFlags.PICKER_HUE_WHEEL
            flags |= imgui.ColorEditFlags.NO_INPUTS
            label = f"  {display_name}"
            color = self.value
            if len(color) == 3:
                changed, new_col = imgui.color_edit3(label, color, flags)
            else:
                changed, new_col = imgui.color_edit4(label, color, flags)
            if changed:
                self.value = new_col
            imgui.pop_style_var(1)
        imgui.pop_item_width()
