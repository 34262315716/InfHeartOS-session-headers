from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from slimgui import imgui

from ...gui.app.themes import get_theme
from ...gui.app.themes.base import Color, ControlColors, Size, StateColor
from ...gui.app.themes.const import _TRANSPARENT

# 角色文字对齐为角色固有常量(各主题一致),不随主题变化。
_PRIMARY_TEXT_ALIGN = (0.6, 0.5)
_HELP_TEXT_ALIGN = (0.75, 0.5)
_DEFAULT_TEXT_ALIGN = (0.5, 0.5)


@dataclass
class StyleScope:
    _push: Callable[[], None]
    _pop: Callable[[], None]
    _active: bool = False

    def push(self) -> "StyleScope":
        if self._active:
            raise RuntimeError("StyleScope is already active")
        self._push()
        self._active = True
        return self

    def pop(self) -> None:
        if not self._active:
            return
        self._pop()
        self._active = False

    close = pop

    def __enter__(self) -> "StyleScope":
        return self.push()

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.pop()
        return False


class StyleScopes:
    _instance: "StyleScopes | None" = None

    @classmethod
    def get_instance(cls) -> "StyleScopes":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def control_button(
        self,
        ctrl: ControlColors,
        *,
        rounding: float | None = None,
        text_align: Size | None = None,
        push_text: bool = True,
        push_rounding: bool = True,
        push_text_align: bool = True,
    ) -> StyleScope:
        """通用按钮配色 scope:fill 的 normal/hover/press 三态 + 可选文字/圆角/对齐。"""
        color_count = 3
        var_count = 0

        def push() -> None:
            nonlocal color_count, var_count
            color_count = 3
            var_count = 0
            imgui.push_style_color(imgui.Col.BUTTON, ctrl.fill.normal)
            imgui.push_style_color(imgui.Col.BUTTON_HOVERED, ctrl.fill.hovered)
            imgui.push_style_color(imgui.Col.BUTTON_ACTIVE, ctrl.fill.pressed)
            if push_text:
                imgui.push_style_color(imgui.Col.TEXT, ctrl.label.normal)
                color_count += 1
            if push_rounding:
                r = rounding if rounding is not None else get_theme().radius.panel
                imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, r)
                var_count += 1
            if push_text_align:
                imgui.push_style_var(
                    imgui.StyleVar.BUTTON_TEXT_ALIGN,
                    text_align if text_align is not None else _DEFAULT_TEXT_ALIGN,
                )
                var_count += 1

        def pop() -> None:
            if var_count:
                imgui.pop_style_var(var_count)
            imgui.pop_style_color(color_count)

        return StyleScope(push, pop)

    def push_button_style(
        self,
        ctrl: ControlColors,
        *,
        rounding: float | None = None,
        text_align: Size | None = None,
        push_text: bool = True,
        push_rounding: bool = True,
        push_text_align: bool = True,
    ) -> StyleScope:
        return self.control_button(
            ctrl,
            rounding=rounding,
            text_align=text_align,
            push_text=push_text,
            push_rounding=push_rounding,
            push_text_align=push_text_align,
        ).push()

    def button_transparent(self) -> StyleScope:
        return self.control_button(
            get_theme().controls.buttons.ghost,
            push_text=False,
            push_rounding=False,
            push_text_align=False,
        )

    def push_button_transparent(self) -> StyleScope:
        return self.button_transparent().push()

    def button_selected(self) -> StyleScope:
        return self.control_button(
            get_theme().controls.buttons.selected,
            push_text=False,
            push_rounding=False,
            push_text_align=False,
        )

    def push_button_selected(self) -> StyleScope:
        return self.button_selected().push()

    def button_surface(self) -> StyleScope:
        return self.control_button(
            get_theme().controls.buttons.secondary,
            push_text=False,
            push_rounding=False,
            push_text_align=False,
        )

    def push_button_surface(self) -> StyleScope:
        return self.button_surface().push()

    def button_help(self) -> StyleScope:
        theme = get_theme()
        return self.control_button(
            theme.controls.buttons.help,
            rounding=theme.radius.panel,
            text_align=_HELP_TEXT_ALIGN,
        )

    def push_button_help(self) -> StyleScope:
        return self.button_help().push()

    def button_primary(self) -> StyleScope:
        theme = get_theme()
        return self.control_button(
            theme.controls.buttons.primary,
            rounding=theme.radius.pill,
            text_align=_PRIMARY_TEXT_ALIGN,
        )

    def push_button_primary(self) -> StyleScope:
        return self.button_primary().push()

    def button_close(self) -> StyleScope:
        return self.control_button(
            get_theme().controls.buttons.close,
            push_text=False,
            push_rounding=False,
            push_text_align=False,
        )

    def push_button_close(self) -> StyleScope:
        return self.button_close().push()

    def single_button_color(self, color: Color) -> StyleScope:
        def push() -> None:
            imgui.push_style_color(imgui.Col.BUTTON, color)

        def pop() -> None:
            imgui.pop_style_color()

        return StyleScope(push, pop)

    def push_single_button_color(self, color: Color) -> StyleScope:
        return self.single_button_color(color).push()

    def frame_bg(self, color: Color) -> StyleScope:
        def push() -> None:
            imgui.push_style_color(imgui.Col.FRAME_BG, color)

        def pop() -> None:
            imgui.pop_style_color()

        return StyleScope(push, pop)

    def push_frame_bg(self, color: Color) -> StyleScope:
        return self.frame_bg(color).push()

    def slider(self) -> StyleScope:
        """slider_int/float 的统一样式:grab 圆角 + 数值文字 + 主题滑块色。"""
        theme = get_theme()
        sld = theme.controls.slider
        grab_rounding = theme.radius.grab

        def push() -> None:
            imgui.push_style_var(imgui.StyleVar.GRAB_ROUNDING, grab_rounding)
            imgui.push_style_color(imgui.Col.TEXT, sld.label.normal)
            imgui.push_style_color(imgui.Col.SLIDER_GRAB, sld.grab.normal)
            imgui.push_style_color(imgui.Col.SLIDER_GRAB_ACTIVE, sld.grab.pressed)

        def pop() -> None:
            imgui.pop_style_color(3)
            imgui.pop_style_var(1)

        return StyleScope(push, pop)

    def push_slider(self) -> StyleScope:
        return self.slider().push()

    def scrollbar(self, frame_bg: Color) -> StyleScope:
        """多行输入框/可滚动子窗口的滚动条样式,叠加调用方传入的 FRAME_BG。"""
        theme = get_theme()
        palette = theme.palette
        radius = theme.radius
        spacing = theme.spacing

        def push() -> None:
            imgui.push_style_var(imgui.StyleVar.SCROLLBAR_ROUNDING, radius.scrollbar)
            imgui.push_style_var(imgui.StyleVar.SCROLLBAR_SIZE, spacing.scrollbar_size)
            imgui.push_style_var(imgui.StyleVar.SCROLLBAR_PADDING, spacing.scrollbar_padding)
            imgui.push_style_color(imgui.Col.FRAME_BG, frame_bg)
            imgui.push_style_color(imgui.Col.SCROLLBAR_BG, _TRANSPARENT)
            imgui.push_style_color(imgui.Col.SCROLLBAR_GRAB, palette.surface_hovered)
            imgui.push_style_color(imgui.Col.SCROLLBAR_GRAB_ACTIVE, palette.surface_hovered)
            imgui.push_style_color(imgui.Col.SCROLLBAR_GRAB_HOVERED, palette.surface_hovered)

        def pop() -> None:
            imgui.pop_style_color(5)
            imgui.pop_style_var(3)

        return StyleScope(push, pop)

    def push_scrollbar(self, frame_bg: Color) -> StyleScope:
        return self.scrollbar(frame_bg).push()

    def cell_button(self) -> StyleScope:
        """图片单元格按钮的三色背景(normal/active/hovered)，跟随主题。"""
        palette = get_theme().palette

        def push() -> None:
            imgui.push_style_color(imgui.Col.BUTTON, palette.surface)
            imgui.push_style_color(imgui.Col.BUTTON_ACTIVE, palette.accent)
            imgui.push_style_color(imgui.Col.BUTTON_HOVERED, palette.surface_hovered)

        def pop() -> None:
            imgui.pop_style_color(3)

        return StyleScope(push, pop)

    def push_cell_button(self) -> StyleScope:
        return self.cell_button().push()

    def cell_button_transparent(self) -> StyleScope:
        """图片单元格上的透明按钮(仅承载点击，背景全透明)，三色均为 transparent。"""

        def push() -> None:
            imgui.push_style_color(imgui.Col.BUTTON, _TRANSPARENT)
            imgui.push_style_color(imgui.Col.BUTTON_ACTIVE, _TRANSPARENT)
            imgui.push_style_color(imgui.Col.BUTTON_HOVERED, _TRANSPARENT)

        def pop() -> None:
            imgui.pop_style_color(3)

        return StyleScope(push, pop)

    def push_cell_button_transparent(self) -> StyleScope:
        return self.cell_button_transparent().push()

    def shell_window(
        self,
        *,
        window_bg: Color | None = None,
        include_table_layout: bool = True,
    ) -> StyleScope:
        theme = get_theme()
        radius = theme.radius
        spacing = theme.spacing
        palette = theme.palette
        nav_active = theme.controls.buttons.selected.fill.normal
        bg = window_bg if window_bg is not None else palette.bg_base

        def push() -> None:
            imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, spacing.window_padding)
            imgui.push_style_var(imgui.StyleVar.WINDOW_ROUNDING, radius.window)
            imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, spacing.window_padding)
            imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, radius.panel)
            if include_table_layout:
                imgui.push_style_var(imgui.StyleVar.CELL_PADDING, spacing.cell_padding)
                imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, spacing.item_spacing)
            imgui.push_style_color(imgui.Col.WINDOW_BG, bg)
            imgui.push_style_color(imgui.Col.BUTTON, palette.surface)
            imgui.push_style_color(imgui.Col.BUTTON_ACTIVE, nav_active)
            imgui.push_style_color(imgui.Col.BUTTON_HOVERED, palette.surface_hovered)

        var_count = 6 if include_table_layout else 4

        def pop() -> None:
            imgui.pop_style_color(4)
            imgui.pop_style_var(var_count)

        return StyleScope(push, pop)

    def push_shell_window(
        self,
        *,
        window_bg: Color | None = None,
        include_table_layout: bool = True,
    ) -> StyleScope:
        return self.shell_window(
            window_bg=window_bg,
            include_table_layout=include_table_layout,
        ).push()

    def panel_body(self, *, item_spacing: Size | None = None) -> StyleScope:
        theme = get_theme()
        radius = theme.radius
        spacing = theme.spacing
        palette = theme.palette
        popup_bg = theme.controls.dropdown.popup_bg
        header_active = theme.controls.buttons.selected.fill.normal
        sp = item_spacing if item_spacing is not None else spacing.panel_body_item_spacing

        def push() -> None:
            imgui.push_style_var_y(imgui.StyleVar.WINDOW_PADDING, spacing.panel_body_padding_y)
            imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, radius.card)
            imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, spacing.card_padding)
            imgui.push_style_var(imgui.StyleVar.FRAME_BORDER_SIZE, 0.0)  # 面板正文子帧无描边
            imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, radius.popup)
            imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, sp)
            imgui.push_style_color(imgui.Col.FRAME_BG, palette.bg_base)
            imgui.push_style_color(imgui.Col.POPUP_BG, popup_bg)
            imgui.push_style_color(imgui.Col.HEADER, palette.surface)
            imgui.push_style_color(imgui.Col.HEADER_ACTIVE, header_active)
            imgui.push_style_color(imgui.Col.HEADER_HOVERED, palette.surface_hovered)

        def pop() -> None:
            imgui.pop_style_color(5)
            imgui.pop_style_var(6)

        return StyleScope(push, pop)

    def push_panel_body(self, *, item_spacing: Size | None = None) -> StyleScope:
        return self.panel_body(item_spacing=item_spacing).push()

    def icon_tab_bar(self) -> StyleScope:
        theme = get_theme()
        radius = theme.radius
        spacing = theme.spacing

        def push() -> None:
            imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, radius.tab)
            imgui.push_style_var(imgui.StyleVar.CELL_PADDING, spacing.tab_cell_padding)

        def pop() -> None:
            imgui.pop_style_var(2)

        return StyleScope(push, pop)

    def push_icon_tab_bar(self) -> StyleScope:
        return self.icon_tab_bar().push()

    def panel_header_row(self) -> StyleScope:
        spacing = get_theme().spacing

        def push() -> None:
            imgui.push_style_var_x(imgui.StyleVar.CELL_PADDING, spacing.panel_header_cell_padding[0])
            imgui.push_style_var_y(imgui.StyleVar.ITEM_SPACING, 0)

        def pop() -> None:
            imgui.pop_style_var(2)

        return StyleScope(push, pop)

    def push_panel_header_row(self) -> StyleScope:
        return self.panel_header_row().push()

    def combo_child_frame(self) -> StyleScope:
        def push() -> None:
            imgui.push_style_color(imgui.Col.FRAME_BG, get_theme().palette.bg_base)

        def pop() -> None:
            imgui.pop_style_color()

        return StyleScope(push, pop)

    def push_combo_child_frame(self) -> StyleScope:
        return self.combo_child_frame().push()

    def combo_child_content(self, *, text_align_x: float | None = None) -> StyleScope:
        """下拉框本体(闭合框)样式 + 弹窗窗口 chrome(背景/外描边)。

        必须在 begin_combo 之前 push(POPUP_BG / 边框在 begin_combo 内被读取)。
        弹窗项的配色由 combo_popup_items 在 begin_combo 返回后单独负责,
        避免项文字色顶掉本体预览文字色。
        """
        theme = get_theme()
        dropdown = theme.controls.dropdown
        radius = theme.radius
        spacing = theme.spacing
        stroke = dropdown.popup_stroke
        border = stroke.outer
        if isinstance(border, StateColor):
            border = border.normal

        def push() -> None:
            imgui.push_style_var_x(imgui.StyleVar.FRAME_PADDING, spacing.window_padding[0])
            imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, radius.control_inner)
            imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, spacing.child_item_spacing)
            imgui.push_style_var_x(
                imgui.StyleVar.BUTTON_TEXT_ALIGN,
                0.0 if text_align_x is None else text_align_x,
            )
            imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, stroke.thickness if border else 0.0)
            # 注意:imgui 的 combo 闭合框只读 FRAME_BG / FRAME_BG_HOVERED,没有 active/press 帧态
            # (点击即展开弹窗),故 box.fill.pressed 对原生 combo 无效,这里不 push。
            imgui.push_style_color(imgui.Col.FRAME_BG, dropdown.box.fill.normal)
            imgui.push_style_color(imgui.Col.FRAME_BG_HOVERED, dropdown.box.fill.hovered)
            # BeginCombo's arrow is rendered as a button; keep its states aligned with the input frame.
            imgui.push_style_color(imgui.Col.BUTTON, dropdown.box.fill.normal)
            imgui.push_style_color(imgui.Col.BUTTON_HOVERED, dropdown.box.fill.hovered)
            imgui.push_style_color(imgui.Col.BUTTON_ACTIVE, dropdown.box.fill.pressed)
            imgui.push_style_color(imgui.Col.TEXT, dropdown.box.label.normal)
            imgui.push_style_color(imgui.Col.POPUP_BG, dropdown.popup_bg)
            imgui.push_style_color(imgui.Col.BORDER, border if border else _TRANSPARENT)

        def pop() -> None:
            imgui.pop_style_color(8)
            imgui.pop_style_var(5)

        return StyleScope(push, pop)

    def push_combo_child_content(self, *, text_align_x: float | None = None) -> StyleScope:
        return self.combo_child_content(text_align_x=text_align_x).push()

    def combo_popup_items(self) -> StyleScope:
        """下拉弹窗项配色:在 begin_combo 返回 True 后、绘制项之前 push。"""
        item = get_theme().controls.dropdown.popup_item

        def push() -> None:
            imgui.push_style_color(imgui.Col.BUTTON, item.fill.normal)
            imgui.push_style_color(imgui.Col.BUTTON_HOVERED, item.fill.hovered)
            imgui.push_style_color(imgui.Col.BUTTON_ACTIVE, item.fill.pressed)
            imgui.push_style_color(imgui.Col.TEXT, item.label.normal)

        def pop() -> None:
            imgui.pop_style_color(4)

        return StyleScope(push, pop)

    def push_combo_popup_items(self) -> StyleScope:
        return self.combo_popup_items().push()

    def text_input(self, *, focused: bool = False) -> StyleScope:
        """文本输入框:背景三态 + 文字 + 选区高亮 + 外描边 + 滚动条。"""
        theme = get_theme()
        ti = theme.controls.text_input
        palette = theme.palette
        radius = theme.radius
        spacing = theme.spacing
        stroke = ti.stroke
        border = stroke.outer
        if isinstance(border, StateColor):
            border = border.pressed if focused else border.normal

        def push() -> None:
            imgui.push_style_var(imgui.StyleVar.SCROLLBAR_ROUNDING, radius.scrollbar)
            imgui.push_style_var(imgui.StyleVar.SCROLLBAR_SIZE, spacing.scrollbar_size)
            imgui.push_style_var(imgui.StyleVar.SCROLLBAR_PADDING, spacing.scrollbar_padding)
            imgui.push_style_var(imgui.StyleVar.FRAME_BORDER_SIZE, stroke.thickness if border else 0.0)
            imgui.push_style_color(imgui.Col.FRAME_BG, ti.bg.normal)
            imgui.push_style_color(imgui.Col.FRAME_BG_HOVERED, ti.bg.hovered)
            imgui.push_style_color(imgui.Col.FRAME_BG_ACTIVE, ti.bg.pressed)
            imgui.push_style_color(imgui.Col.TEXT, ti.text.normal)
            imgui.push_style_color(imgui.Col.TEXT_SELECTED_BG, ti.selection)
            imgui.push_style_color(imgui.Col.BORDER, border if border else _TRANSPARENT)
            imgui.push_style_color(imgui.Col.SCROLLBAR_BG, _TRANSPARENT)
            imgui.push_style_color(imgui.Col.SCROLLBAR_GRAB, palette.surface_hovered)
            imgui.push_style_color(imgui.Col.SCROLLBAR_GRAB_ACTIVE, palette.surface_hovered)
            imgui.push_style_color(imgui.Col.SCROLLBAR_GRAB_HOVERED, palette.surface_hovered)

        def pop() -> None:
            imgui.pop_style_color(10)
            imgui.pop_style_var(4)

        return StyleScope(push, pop)

    def push_text_input(self, *, focused: bool = False) -> StyleScope:
        return self.text_input(focused=focused).push()

    def checkbox(self, checked: bool) -> StyleScope:
        """复选框:选中/未选中盒子背景 + 勾选色 + 外描边。"""
        theme = get_theme()
        cb = theme.controls.checkbox
        palette = theme.palette
        stroke = cb.stroke
        border = stroke.outer
        if isinstance(border, StateColor):
            border = border.normal
        box = cb.checked if checked else cb.unchecked

        def push() -> None:
            imgui.push_style_var(imgui.StyleVar.FRAME_BORDER_SIZE, stroke.thickness if border else 0.0)
            imgui.push_style_color(imgui.Col.FRAME_BG, box)
            imgui.push_style_color(imgui.Col.FRAME_BG_HOVERED, palette.surface_hovered)
            imgui.push_style_color(imgui.Col.FRAME_BG_ACTIVE, palette.surface_hovered)
            imgui.push_style_color(imgui.Col.CHECK_MARK, cb.mark)
            imgui.push_style_color(imgui.Col.TEXT, cb.label.normal)
            imgui.push_style_color(imgui.Col.BORDER, border if border else _TRANSPARENT)

        def pop() -> None:
            imgui.pop_style_color(6)
            imgui.pop_style_var(1)

        return StyleScope(push, pop)

    def push_checkbox(self, checked: bool) -> StyleScope:
        return self.checkbox(checked).push()

    def popup_surface(self) -> StyleScope:
        """弹出菜单外壳:主题圆角 + 下拉弹窗背景与外描边,在 begin_popup 之前 push。"""
        theme = get_theme()
        dropdown = theme.controls.dropdown
        stroke = dropdown.popup_stroke
        border = stroke.outer
        if isinstance(border, StateColor):
            border = border.normal
        border = border or theme.palette.border

        def push() -> None:
            imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.popup)
            imgui.push_style_var(imgui.StyleVar.POPUP_BORDER_SIZE, stroke.thickness)
            imgui.push_style_color(imgui.Col.POPUP_BG, dropdown.popup_bg)
            imgui.push_style_color(imgui.Col.BORDER, border)

        def pop() -> None:
            imgui.pop_style_color(2)
            imgui.pop_style_var(2)

        return StyleScope(push, pop)

    def push_popup_surface(self) -> StyleScope:
        return self.popup_surface().push()


def style_scopes() -> StyleScopes:
    return StyleScopes.get_instance()


def push_button_style(
    ctrl: ControlColors,
    *,
    rounding: float | None = None,
    text_align: Size | None = None,
    push_text: bool = True,
    push_rounding: bool = True,
    push_text_align: bool = True,
) -> StyleScope:
    return style_scopes().push_button_style(
        ctrl,
        rounding=rounding,
        text_align=text_align,
        push_text=push_text,
        push_rounding=push_rounding,
        push_text_align=push_text_align,
    )


def push_button_transparent() -> StyleScope:
    return style_scopes().push_button_transparent()


def push_button_selected() -> StyleScope:
    return style_scopes().push_button_selected()


def push_button_surface() -> StyleScope:
    return style_scopes().push_button_surface()


def push_button_help() -> StyleScope:
    return style_scopes().push_button_help()


def push_button_primary() -> StyleScope:
    return style_scopes().push_button_primary()


def push_button_close() -> StyleScope:
    return style_scopes().push_button_close()


def push_single_button_color(color: Color) -> StyleScope:
    return style_scopes().push_single_button_color(color)


def push_frame_bg(color: Color) -> StyleScope:
    return style_scopes().push_frame_bg(color)


def push_slider() -> StyleScope:
    return style_scopes().push_slider()


def push_scrollbar(frame_bg: Color) -> StyleScope:
    return style_scopes().push_scrollbar(frame_bg)


def push_cell_button() -> StyleScope:
    return style_scopes().push_cell_button()


def push_cell_button_transparent() -> StyleScope:
    return style_scopes().push_cell_button_transparent()


def push_shell_window(
    *,
    window_bg: Color | None = None,
    include_table_layout: bool = True,
) -> StyleScope:
    return style_scopes().push_shell_window(
        window_bg=window_bg,
        include_table_layout=include_table_layout,
    )


def push_panel_body(*, item_spacing: Size | None = None) -> StyleScope:
    return style_scopes().push_panel_body(item_spacing=item_spacing)


def push_icon_tab_bar() -> StyleScope:
    return style_scopes().push_icon_tab_bar()


def push_panel_header_row() -> StyleScope:
    return style_scopes().push_panel_header_row()


def push_combo_child_frame() -> StyleScope:
    return style_scopes().push_combo_child_frame()


def push_combo_child_content(*, text_align_x: float | None = None) -> StyleScope:
    return style_scopes().push_combo_child_content(text_align_x=text_align_x)


def push_combo_popup_items() -> StyleScope:
    return style_scopes().push_combo_popup_items()


def push_text_input(*, focused: bool = False) -> StyleScope:
    return style_scopes().push_text_input(focused=focused)


def push_checkbox(checked: bool) -> StyleScope:
    return style_scopes().push_checkbox(checked)


def popup_surface() -> StyleScope:
    return style_scopes().popup_surface()
