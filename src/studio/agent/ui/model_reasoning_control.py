"""Native composer popup for a model and its actual reasoning capabilities."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from slimgui import imgui

from ....i18n import _T
from ....i18n.translations.model_reasoning import CONTEXT as MODEL_REASONING_TCTX
from ....utils import get_pref
from ...gui import effects_policy
from ...gui.app.style_scopes import push_text_input
from ...gui.app.themes import Theme, get_theme
from ...gui.app.themes.const import _TRANSPARENT
from ...gui.app.themes.scheme import StateColor, state
from ...gui.controls import (
    Button, DropdownItemContext, IconButton, IconButtonStyle, TextButtonStyle,
    icon_button_style, text_button_style,
)
from ...gui.material_symbols import material_icon
from ...gui.panel_resize import draw_resize_edge_highlights
from ...gui.refresh_icon_button import draw_refresh_icon_visual
from ...gui.paint import Vec2, draw_dropdown_arrow, draw_ellipsized_text, draw_smooth_rect_filled
from ...gui.tooltip import request_item_tooltip
from ...gui.widgets import CustomWidgets, mouse_hovering_rect
from .reasoning_gauge import ReasoningGauge, layout
from .reasoning_led import LedLayout, draw_led_cell, led_layout

if TYPE_CHECKING:
    from ...gui.generation_controls import ModelPinOrder
    from ..config import AgentConfig, ModelOption
    from ..sessions.session import Session

Rect = tuple[Vec2, Vec2]
Color = tuple[float, float, float, float]
# Popup motion: the card fades in while rising a few pixels, the two panes
# slide sideways, and the card height eases between them.
_OPEN_SECONDS = .16
_OPEN_RISE = 6.0
_PANE_SECONDS = .14
_PANE_SHIFT = 12.0
_HEIGHT_RATE = 18.0
_MODEL_ROWS_VISIBLE = 7
_MODEL_ROW_SPACING = 2.0
_MIN_MODEL_ROWS = 2
_FIXED_PRESETS = frozenset({"always_on", "kimi_fixed"})
_LEVEL_LABELS = {
    "auto": "Auto", "none": "Direct", "minimal": "Minimal", "low": "Low",
    "medium": "Medium", "high": "High", "xhigh": "Extra high",
    "max": "Maximum", "enabled": "On",
}
_HINTS = (
    "Changes are available after this turn finishes.", "Select a model to configure reasoning.",
    "This model always thinks; its level is fixed.", "This model does not expose adjustable reasoning.",
    "This model exposes one reasoning level.",
    "Uses the saved default for this model; choose a level to override.",
    "Uses automatic reasoning for this conversation.", "Remembered for this model in this conversation.",
    "Direct response without extra reasoning; tools remain available.",
)


def reasoning_label(value: str) -> str:
    """Translate presentation only; stored provider enum values stay intact."""
    return _T(_LEVEL_LABELS.get(value, value), MODEL_REASONING_TCTX)


@dataclass(frozen=True)
class _Visuals:
    theme: Theme
    trigger: TextButtonStyle
    ghost: IconButtonStyle
    row_hover: Color
    row_selected: Color
    separator: Color


def _ease_out(value: float) -> float:
    t = max(0.0, min(1.0, value))
    return 1.0 - (1.0 - t) ** 3


def _draw_chevron(dl: imgui.DrawList, center: Vec2, size: float, color: Color, *, left: bool = False) -> None:
    cx, cy = center
    dx = size * (-.25 if left else .25)
    dl.add_polyline(((cx - dx, cy - size * .5), (cx + dx, cy), (cx - dx, cy + size * .5)),
                    imgui.get_color_u32(color), imgui.DrawFlags.NONE, max(1.2, size * .16))


def _draw_check(dl: imgui.DrawList, center: Vec2, size: float, color: Color) -> None:
    cx, cy = center
    dl.add_polyline(((cx - size * .5, cy), (cx - size * .15, cy + size * .35), (cx + size * .5, cy - size * .35)),
                    imgui.get_color_u32(color), imgui.DrawFlags.NONE, max(1.4, size * .18))


class ModelReasoningControl:
    """One compact popup: the reasoning pane, and a model list that slides in over it."""

    def __init__(
        self,
        model_overlay: Callable[[DropdownItemContext], None] | None = None,
        model_pins: ModelPinOrder | None = None,
    ) -> None:
        self.trigger_rect: Rect | None = None
        self.rects: dict[str, Rect] = {}
        self._visuals: _Visuals | None = None
        self._metric_font: imgui.Font | None = None
        self._metric_key: tuple = ()
        self._hint_height = 0.0
        self._title_width = 0.0
        self._preview_font: imgui.Font | None = None
        # (preview, suffix, font size, then the widths of the preview, the suffix, "Default" and
        # "Default · ") of the trigger label.
        self._preview_metric: tuple[str, str, float, float, float, float, float] = ("", "", 0.0, 0.0, 0.0, 0.0, 0.0)
        self._level_font: imgui.Font | None = None
        self._level_metric: tuple = ()
        self._level_widths: tuple[float, ...] = ()
        self._display_style = "ENERGY"
        self._led_focus: int | None = None
        self._led_context: tuple[str, tuple[str, ...]] | None = None
        # Popup state; reset whenever the popup is closed.
        self._pane = "effort"
        self._pane_at = -1.0
        self._pane_dir = 1.0
        self._opened_at: float | None = None
        self._popup_above: bool | None = None
        self._height = 0.0
        self._last_time = 0.0
        self._scroll_to_selected = False
        self._model_overlay = model_overlay
        self._gauge = ReasoningGauge()
        self._model_pins = model_pins
        self._pinned_items: tuple[list[tuple[str, str]], tuple[str, ...], list[tuple[str, str]]] | None = None
        # Model search; cleared whenever the model list is left.
        self._search_open = False
        self._search_text = ""
        self._search_focus = False
        self._scroll_top = False
        self._filtered: tuple[list[tuple[str, str]], str, list[tuple[str, str]]] | None = None
        # A size the user dragged the card to; kept across openings.
        self._user_width: float | None = None
        self._user_list_h: float | None = None
        self._layout_size = (0.0, 0.0)
        self._resize_anchor: tuple[Vec2, float, float] | None = None

    def _ordered_items(self, items: list[tuple[str, str]]) -> list[tuple[str, str]]:
        pins = self._model_pins
        if pins is None:
            return items
        pinned = pins.pinned()
        cached = self._pinned_items
        if cached is not None and cached[0] is items and cached[1] == pinned:
            return cached[2]
        ordered = pins.order_items(items)
        self._pinned_items = (items, pinned, ordered)
        return ordered

    def _filtered_items(self, items: list[tuple[str, str]]) -> list[tuple[str, str]]:
        query = self._search_text.strip().casefold() if self._search_open else ""
        if not query:
            return items
        cached = self._filtered
        if cached is not None and cached[0] is items and cached[1] == query:
            return cached[2]
        tokens = query.split()
        matched = [(key, label) for key, label in items
                   if all(token in (label + " " + key).casefold() for token in tokens)]
        self._filtered = (items, query, matched)
        return matched

    def _close_search(self) -> None:
        self._search_open = self._search_focus = self._scroll_top = False
        self._search_text = ""
        self._filtered = None

    def _styles(self) -> _Visuals:
        theme = get_theme()
        if self._visuals is not None and self._visuals.theme is theme:
            return self._visuals
        palette = theme.palette
        def blend(first: tuple[float, ...], second: tuple[float, ...], amount: float) -> tuple[float, float, float, float]:
            return (first[0] * (1 - amount) + second[0] * amount,
                    first[1] * (1 - amount) + second[1] * amount,
                    first[2] * (1 - amount) + second[2] * amount, 1.0)
        self._visuals = _Visuals(
            theme,
            text_button_style(theme.skins.segment.default.fill, state(theme.palette.text),
                              rounding=theme.radius.control_inner),
            icon_button_style(state(_TRANSPARENT, blend(palette.surface, palette.text, .08),
                                    blend(palette.surface, palette.text, .12)),
                              state(palette.text_muted, palette.text, palette.text, palette.text_muted),
                              rounding=theme.radius.control_inner),
            blend(palette.surface, palette.text, .08),
            blend(palette.surface, palette.text, .12),
            blend(palette.surface, palette.text, .14),
        )
        return self._visuals

    def _set_display_style(self, style: str) -> None:
        resolved = "LED" if style == "LED" else "ENERGY"
        if resolved != self._display_style:
            self._display_style = resolved
            self._gauge.reset()
            self._led_focus = None
            self._led_context = None

    def _level_labels(self, levels: tuple[str, ...]) -> tuple[str, ...]:
        labels = tuple(reasoning_label(level) for level in levels)
        font, fs = imgui.get_font(), imgui.get_font_size()
        metric = (fs, labels)
        if self._level_font is not font or self._level_metric != metric:
            self._level_font, self._level_metric = font, metric
            self._level_widths = tuple(imgui.calc_text_size(label)[0] for label in labels)
        return labels

    def _led_geometry(self, start: Vec2, width: float, levels: tuple[str, ...]) -> LedLayout:
        self._level_labels(levels)
        fs = imgui.get_font_size()
        return led_layout(start, width, fs, len(levels),
                          max(self._level_widths, default=0.0) + fs * 1.5)

    def _measure(self, width: float) -> None:
        font, size = imgui.get_font(), imgui.get_font_size()
        title = _T("Reasoning level", MODEL_REASONING_TCTX)
        hints = tuple(_T(message, MODEL_REASONING_TCTX) for message in _HINTS)
        key = (size, width, title, hints)
        if self._metric_font is font and self._metric_key == key:
            return
        self._metric_font, self._metric_key = font, key
        self._hint_height = max(imgui.calc_text_size(message, wrap_width=width)[1] for message in hints)
        self._title_width = imgui.calc_text_size(title)[0]

    def _draw_model_overlay(self, item: DropdownItemContext) -> None:
        x, y = item.position
        w, h = item.size
        self.rects["model:" + (str(item.value) or "default")] = ((x, y), (x + w, y + h))
        if self._model_overlay is not None:
            self._model_overlay(item)

    @staticmethod
    def _selection(session: Session, model: ModelOption | None, config: AgentConfig) -> str:
        if model is None:
            return ""
        if model.reasoning_levels:
            return config.genesis_reasoning_level(session, model)
        return "enabled" if model.reasoning_preset in _FIXED_PRESETS else ""

    @staticmethod
    def _hint(model: ModelOption | None, selected: str, running: bool, *, inherited: bool = False) -> str:
        if running:
            return _T("Changes are available after this turn finishes.", MODEL_REASONING_TCTX)
        if model is None:
            return _T("Select a model to configure reasoning.", MODEL_REASONING_TCTX)
        if not model.reasoning_levels:
            return _T("This model always thinks; its level is fixed." if model.reasoning_preset in _FIXED_PRESETS
                      else "This model does not expose adjustable reasoning.", MODEL_REASONING_TCTX)
        if len(model.reasoning_levels) == 1:
            return _T("This model exposes one reasoning level.", MODEL_REASONING_TCTX)
        if inherited:
            return _T("Uses the saved default for this model; choose a level to override.", MODEL_REASONING_TCTX)
        if selected == "none":
            return _T("Direct response without extra reasoning; tools remain available.", MODEL_REASONING_TCTX)
        return _T("Uses automatic reasoning for this conversation." if selected == "auto"
                  else "Remembered for this model in this conversation.", MODEL_REASONING_TCTX)

    def minimum_width(self, session: Session, config: AgentConfig, height: float) -> float:
        """The narrowest trigger that shows "Default" (or two glyphs of the name) and the level whole.

        The composer wraps its footer below this, instead of cutting the level to "…".
        """
        model = config.resolve_model(session.model_key or config.default_model_key)
        selected = self._selection(session, model, config)
        suffix = " · " + reasoning_label(selected) if selected else ""
        lead = (_T("Default") if not session.model_key
                else "".join((model.label if model is not None else "")[:2]) or _T("Default"))
        text = imgui.calc_text_size(lead)[0] + imgui.calc_text_size(suffix)[0]
        # The label starts a quarter of the height in and the arrow takes the last 0.8 of it.
        return text + height * 1.05 + 2.0

    def render(self, session: Session, config: AgentConfig, items: list[tuple[str, str]],
               labels: dict[str, str], width: float, height: float, *, running: bool = False) -> bool:
        self.rects.clear()
        visuals = self._styles()
        model = config.resolve_model(session.model_key or config.default_model_key)
        selected = self._selection(session, model, config)
        key = session.model_key or config.default_model_key
        full_name = labels.get(key, key or _T("No model configured"))
        preview = model.label if model is not None else full_name
        if not session.model_key:
            preview = _T("Default") + " · " + preview
        suffix = " · " + reasoning_label(selected) if selected else ""
        font, font_size = imgui.get_font(), imgui.get_font_size()
        if self._preview_font is not font or self._preview_metric[:3] != (preview, suffix, font_size):
            self._preview_font = font
            self._preview_metric = (preview, suffix, font_size, imgui.calc_text_size(preview)[0],
                                    imgui.calc_text_size(suffix)[0], imgui.calc_text_size(_T("Default"))[0],
                                    imgui.calc_text_size(_T("Default") + " · ")[0])
        preview_w, suffix_full, default_w, prefix_w = self._preview_metric[3:]
        imgui.push_id(session.id)
        try:
            popup_id = "##AgentModelControl"
            opened = imgui.is_popup_open(popup_id)
            clicked = (Button(visuals.trigger, "##AgentModelControlTrigger")
                       .size(width, height).sound("model_select").render(""))
            self.trigger_rect = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            lo, hi = self.trigger_rect
            dl = imgui.get_window_draw_list()
            text_lo, text_hi = (lo[0] + height * .25, lo[1]), (hi[0] - height * .8, hi[1])
            text_w = max(0.0, text_hi[0] - text_lo[0])
            # The reasoning level is interface text and stays whole while the
            # model's name keeps two glyphs; the name ellipsizes first.
            suffix_w = min(suffix_full, max(text_w * .48, text_w - font_size * 2.0))
            if not session.model_key and preview_w + suffix_full > text_w:
                # A narrow trigger keeps "Default" and the reasoning level whole. The model's name
                # gets what is left and leaves when that is under two glyphs; the tooltip and the
                # popup still name it.
                suffix_w = min(suffix_full, max(0.0, text_w - default_w))
                if text_w - suffix_w - prefix_w < font_size * 2.0:
                    preview = _T("Default")
            name_hi = (text_hi[0] - suffix_w, hi[1])
            truncated = draw_ellipsized_text(dl, text_lo, name_hi, preview, visuals.theme.palette.text)
            if suffix:
                truncated = draw_ellipsized_text(dl, (name_hi[0], lo[1]), text_hi, suffix,
                                                visuals.theme.palette.text_muted, align=(1.0, .5)) or truncated
            if imgui.is_item_hovered():
                shortened = truncated or preview == _T("Default")
                request_item_tooltip(full_name + suffix if shortened else _T("Model and reasoning", MODEL_REASONING_TCTX))
            draw_dropdown_arrow(dl, (hi[0] - height * .65, lo[1]),
                                (hi[0] - height * .2, hi[1]), visuals.theme.palette.text_muted,
                                expanded=opened or clicked)
            if clicked:
                imgui.open_popup(popup_id)
            if not opened:
                self._reset_popup()
            if not opened and not clicked:
                self._gauge.reset()
                return False
            return self._draw_popup(popup_id, session, config, items, labels, height, running)
        finally:
            imgui.pop_id()

    def _reset_popup(self) -> None:
        self._pane, self._pane_at, self._pane_dir = "effort", -1.0, 1.0
        self._opened_at = self._popup_above = None
        self._height = 0.0
        self._scroll_to_selected = False
        self._resize_anchor = None
        self._close_search()

    def _show_pane(self, pane: str, now: float) -> None:
        if pane == self._pane:
            return
        self._pane, self._pane_at = pane, now
        self._pane_dir = 1.0 if pane == "models" else -1.0
        self._scroll_to_selected = pane == "models"
        self._close_search()

    def _gauge_height(self, width: float, levels: tuple[str, ...]) -> float:
        if self._display_style == "LED" and len(levels) > 1:
            return self._led_geometry((0.0, 0.0), width, levels).height
        return layout((0.0, 0.0), width, imgui.get_font_size()).height

    def _draw_popup(self, popup_id: str, session: Session, config: AgentConfig,
                    items: list[tuple[str, str]], labels: dict[str, str],
                    control_height: float, running: bool) -> bool:
        visuals = self._styles()
        self._set_display_style(get_pref().genesis_reasoning_display_style)
        theme = visuals.theme
        fs = imgui.get_font_size()
        pad, gap = max(8.0, fs * .6), max(5.0, fs * .4)
        vp = imgui.get_main_viewport()
        width = max(264.0, fs * 19.5) if self._user_width is None else max(fs * 13.0, self._user_width)
        width = min(width, max(1.0, vp.work_size[0] - pad * 2))
        inner_w = max(1.0, width - pad * 2)
        row_h = max(fs * 1.7, min(control_height, fs * 2.1))
        self._measure(inner_w)
        model = config.resolve_model(session.model_key or config.default_model_key)
        levels = model.reasoning_levels if model is not None else ()
        ordered = self._ordered_items(items)
        effort_h = row_h * 2 + gap * 5 + 1.0 + self._gauge_height(inner_w, levels) + self._hint_height
        visible_rows = max(1, min(len(ordered), _MODEL_ROWS_VISIBLE))
        list_h = visible_rows * row_h + (visible_rows - 1) * _MODEL_ROW_SPACING
        max_h = max(1.0, vp.work_size[1] - pad * 2)
        if self._user_list_h is not None:
            list_cap = max(row_h, max_h - pad * 2 - row_h - gap)
            list_min = _MIN_MODEL_ROWS * row_h + (_MIN_MODEL_ROWS - 1) * _MODEL_ROW_SPACING
            list_h = max(min(list_min, list_cap), min(self._user_list_h, list_cap))
        self._layout_size = (width, list_h)
        models_h = row_h + gap + list_h
        content_h = effort_h if self._pane == "effort" else models_h
        target = min(content_h + pad * 2, max_h)

        now = effects_policy.animation_time(imgui.get_time())
        reduced = effects_policy.reduced_motion()
        if self._opened_at is None:
            self._opened_at = now
        dt = max(0.0, min(.1, now - self._last_time))
        self._last_time = now
        if reduced or self._height <= 0.0 or self._resize_anchor is not None:
            self._height = target
        else:
            self._height += (target - self._height) * (1.0 - math.exp(-dt * _HEIGHT_RATE))
            if abs(target - self._height) < .5:
                self._height = target
        height = self._height
        opening = 1.0 if reduced else _ease_out((now - self._opened_at) / _OPEN_SECONDS)
        sliding = 1.0 if reduced else _ease_out((now - self._pane_at) / _PANE_SECONDS)

        lo, hi = self.trigger_rect
        wx, wy = vp.work_pos
        if self._popup_above is None:
            # Decided once per opening so the card never jumps sides while its height eases.
            self._popup_above = lo[1] - gap - max(effort_h, models_h) - pad * 2 >= wy + pad
        x = max(wx + pad, min(lo[0], wx + vp.work_size[0] - width - pad))
        y = lo[1] - gap - height if self._popup_above else hi[1] + gap
        y = max(wy + pad, min(y, wy + vp.work_size[1] - height - pad))
        y += (1.0 - opening) * _OPEN_RISE * (1.0 if self._popup_above else -1.0)
        imgui.set_next_window_pos((x, y))
        imgui.set_next_window_size((width, height))
        stroke = theme.controls.dropdown.popup_stroke
        border = stroke.outer
        if isinstance(border, StateColor):
            border = border.normal
        base_alpha = imgui.get_style().alpha
        imgui.push_style_var(imgui.StyleVar.ALPHA, base_alpha * (.15 + .85 * opening))
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.popup)
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, stroke.thickness if border else 0.0)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (pad, pad))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (gap, 0.0))
        imgui.push_style_color(imgui.Col.POPUP_BG, theme.controls.dropdown.popup_bg)
        imgui.push_style_color(imgui.Col.BORDER, border or _TRANSPARENT)
        try:
            if not imgui.begin_popup(popup_id, imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE):
                self._gauge.reset()
                return False
            try:
                # Blender leaves keyboard navigation disabled globally. An
                # open settings popup still owns arrows/Escape after a mouse
                # release; otherwise they leak into timeline/viewport tools.
                imgui.set_next_frame_want_capture_keyboard(True)
                if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                    if self._pane == "models" and self._search_open:
                        self._close_search()
                    elif self._pane == "models":
                        self._show_pane("effort", now)
                    else:
                        imgui.close_current_popup()
                        self._gauge.reset()
                        return False
                pos, size = imgui.get_window_pos(), imgui.get_window_size()
                self.rects["popup"] = (tuple(pos), (pos[0] + size[0], pos[1] + size[1]))
                # Submitted before the panes so the edges win the hover over rows near them.
                self._draw_resize_handles(tuple(pos), tuple(size), pad, vertical=self._pane == "models")
                content_h = effort_h if self._pane == "effort" else models_h
                top = pos[1] + pad
                if self._popup_above and content_h + pad * 2 <= max_h:
                    # Bottom-aligned above the trigger: the model row stays put while the height eases.
                    top = pos[1] + size[1] - pad - content_h
                shift = (1.0 - sliding) * _PANE_SHIFT * self._pane_dir
                imgui.push_style_var(imgui.StyleVar.ALPHA, base_alpha * (.15 + .85 * opening) * (.25 + .75 * sliding))
                try:
                    origin = (pos[0] + pad + shift, top)
                    if self._pane == "models":
                        return self._draw_models_pane(session, ordered, origin, inner_w, row_h, gap, list_h,
                                                      now=now, running=running)
                    return self._draw_effort_pane(session, config, model, labels, origin, inner_w, row_h, gap,
                                                  now=now, running=running)
                finally:
                    imgui.pop_style_var()
            finally:
                imgui.end_popup()
        finally:
            imgui.pop_style_color(2)
            imgui.pop_style_var(5)

    def _draw_effort_pane(self, session: Session, config: AgentConfig, model: ModelOption | None,
                          labels: dict[str, str], origin: Vec2, width: float, row_h: float, gap: float,
                          *, now: float, running: bool) -> bool:
        visuals = self._styles()
        palette = visuals.theme.palette
        fs = imgui.get_font_size()
        x, top = origin
        imgui.set_cursor_screen_pos(origin)
        imgui.begin_disabled(running)
        try:
            changed = self._draw_reasoning(session, model, row_h, gap, config=config, running=running, width=width)
        finally:
            imgui.end_disabled()
        model = config.resolve_model(session.model_key or config.default_model_key)
        levels = model.reasoning_levels if model is not None else ()
        hint_top = top + row_h + gap + self._gauge_height(width, levels) + gap
        # Resolve again after a level choice so the explanation updates at once.
        selected = self._selection(session, model, config)
        inherited = model is not None and not session.has_reasoning_override(model.key)
        imgui.set_cursor_screen_pos((x, hint_top))
        window_x = imgui.get_window_pos()[0]
        imgui.push_text_wrap_pos(x - window_x + width)
        imgui.push_style_color(imgui.Col.TEXT, palette.text_muted)
        try:
            imgui.text(self._hint(model, selected, running, inherited=inherited))
        finally:
            imgui.pop_style_color()
            imgui.pop_text_wrap_pos()
        line_y = hint_top + self._hint_height + gap * 1.5
        dl = imgui.get_window_draw_list()
        dl.add_line((x, line_y), (x + width, line_y), imgui.get_color_u32(visuals.separator), 1.0)

        row_lo = (x, line_y + 1.0 + gap * 1.5)
        row_hi = (x + width, row_lo[1] + row_h)
        imgui.set_cursor_screen_pos(row_lo)
        imgui.begin_disabled(running)
        try:
            open_models = CustomWidgets.invisible_button("##AgentModelRow", (width, row_h), "model_select",
                                                         hover_sound=False)
        finally:
            imgui.end_disabled()
        hovered = imgui.is_item_hovered()
        self.rects["model_trigger"] = row_lo, row_hi
        if hovered and not running:
            draw_smooth_rect_filled(dl, row_lo, row_hi, imgui.get_color_u32(visuals.row_hover),
                                    visuals.theme.radius.control_inner, target="controls")
        inset = fs * .5
        caption = _T("Model", MODEL_REASONING_TCTX)
        caption_w = min(imgui.calc_text_size(caption)[0], width * .4)
        draw_ellipsized_text(dl, (row_lo[0] + inset, row_lo[1]), (row_lo[0] + inset + caption_w, row_hi[1]),
                             caption, palette.text_muted)
        key = session.model_key
        name = labels.get(key, key or _T("Follow default text model"))
        chevron_x = row_hi[0] - inset - fs * .2
        truncated = draw_ellipsized_text(dl, (row_lo[0] + inset * 2 + caption_w, row_lo[1]),
                                         (chevron_x - fs * .5, row_hi[1]), name,
                                         palette.text_muted if running else palette.text, align=(1.0, .5))
        nudge = fs * .12 if hovered and not running else 0.0
        _draw_chevron(dl, (chevron_x + nudge, (row_lo[1] + row_hi[1]) * .5), fs * .5, palette.text_muted)
        if hovered and truncated:
            request_item_tooltip(name)
        if open_models and not running:
            self._show_pane("models", now)
        return changed

    def _draw_models_pane(self, session: Session, items: list[tuple[str, str]], origin: Vec2, width: float,
                          row_h: float, gap: float, list_h: float, *, now: float, running: bool) -> bool:
        visuals = self._styles()
        palette = visuals.theme.palette
        rounding = visuals.theme.radius.control_inner
        fs = imgui.get_font_size()
        x, top = origin
        dl = imgui.get_window_draw_list()
        toggle_side = row_h
        back_w = fs * 1.2 if self._search_open else max(1.0, width - toggle_side - gap)
        imgui.set_cursor_screen_pos(origin)
        back = CustomWidgets.invisible_button("##AgentModelBack", (back_w, row_h), "button", hover_sound=False)
        back_hovered = imgui.is_item_hovered()
        self.rects["model_back"] = (x, top), (x + back_w, top + row_h)
        if back_hovered:
            request_item_tooltip(_T("Back", MODEL_REASONING_TCTX))
        nudge = -fs * .12 if back_hovered else 0.0
        _draw_chevron(dl, (x + fs * .55 + nudge, top + row_h * .5), fs * .5,
                      palette.text if back_hovered else palette.text_muted, left=True)
        if self._search_open:
            # The field takes every pixel between the back chevron and the close button.
            field_lo = (x + back_w + gap * .5, top)
            field_w = max(1.0, x + width - toggle_side - gap - field_lo[0])
            self._draw_search_field(field_lo, field_w, row_h)
        else:
            draw_ellipsized_text(dl, (x + fs * 1.2, top), (x + back_w, top + row_h),
                                 _T("Choose model", MODEL_REASONING_TCTX), palette.text)
        imgui.set_cursor_screen_pos((x + width - toggle_side, top))
        toggle = (IconButton(visuals.ghost, "##AgentModelSearch").size(toggle_side, toggle_side)
                  .icon_size(toggle_side * .55).sound("switch")
                  .render(material_icon("close" if self._search_open else "search")))
        self.rects["model_search_toggle"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Close search" if self._search_open else "Search models", MODEL_REASONING_TCTX))
        if toggle:
            if self._search_open:
                self._close_search()
                self._scroll_to_selected = True
            else:
                self._search_open = self._search_focus = True
        if back:
            self._show_pane("effort", now)
        items = self._filtered_items(items)

        list_lo = (x, top + row_h + gap)
        self.rects["model_menu"] = list_lo, (x + width, list_lo[1] + list_h)
        imgui.set_cursor_screen_pos(list_lo)
        pins = self._model_pins
        tail = pins.tail_width if pins is not None else 0.0
        changed = False
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (0.0, _MODEL_ROW_SPACING))
        imgui.push_style_var(imgui.StyleVar.SCROLLBAR_SIZE, max(4.0, fs * .35))
        try:
            if imgui.begin_child("##AgentModelList", (width, list_h)):
                row_dl = imgui.get_window_draw_list()
                if self._scroll_top:
                    imgui.set_scroll_y(0.0)
                    self._scroll_top = False
                if not items:
                    lo = tuple(imgui.get_cursor_screen_pos())
                    draw_ellipsized_text(row_dl, (lo[0] + fs * 1.3, lo[1]), (lo[0] + width, lo[1] + row_h),
                                         _T("No matching models", MODEL_REASONING_TCTX), palette.text_muted)
                    imgui.dummy((1.0, row_h))
                for index, (key, label) in enumerate(items):
                    imgui.push_id(index)
                    try:
                        row_w = imgui.get_content_region_avail()[0]
                        clicked = CustomWidgets.invisible_button("##model", (max(1.0, row_w - tail), row_h),
                                                                 "model_select", hover_sound=False)
                        lo = tuple(imgui.get_item_rect_min())
                        hi = (lo[0] + row_w, lo[1] + row_h)
                        hovered = mouse_hovering_rect(lo, hi)
                        selected = key == session.model_key
                        if hovered or selected:
                            fill = visuals.row_selected if selected else visuals.row_hover
                            draw_smooth_rect_filled(row_dl, lo, hi, imgui.get_color_u32(fill), rounding,
                                                    target="controls")
                        if selected:
                            _draw_check(row_dl, (lo[0] + fs * .65, lo[1] + row_h * .5), fs * .55, palette.accent)
                        draw_ellipsized_text(row_dl, (lo[0] + fs * 1.3, lo[1]), (hi[0] - tail - fs * .3, hi[1]),
                                             label, palette.text)
                        item = DropdownItemContext(
                            index=index, value=key, text=label, selected=selected, hovered=hovered,
                            position=lo, size=(row_w, row_h), tail_position=(hi[0] - tail, lo[1]),
                            tail_size=(tail, row_h))
                        self._draw_model_overlay(item)
                        if pins is not None:
                            imgui.same_line(0.0, 0.0)
                            pins.draw_tail(item)
                        if selected and self._scroll_to_selected:
                            imgui.set_scroll_here_y(.5)
                            self._scroll_to_selected = False
                        if clicked and not running:
                            if key != session.model_key:
                                session.model_key = str(key)
                                session.mark_updated()
                                changed = True
                            self._show_pane("effort", now)
                    finally:
                        imgui.pop_id()
                self._scroll_to_selected = False
            imgui.end_child()
        finally:
            imgui.pop_style_var(2)
        return changed

    def _draw_search_field(self, lo: Vec2, width: float, height: float) -> None:
        visuals = self._styles()
        fs = imgui.get_font_size()
        dl = imgui.get_window_draw_list()
        hi = (lo[0] + width, lo[1] + height)
        draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(visuals.row_hover),
                                visuals.theme.radius.control_inner, target="controls")
        self.rects["model_search"] = lo, hi
        inset = fs * .45
        imgui.set_cursor_screen_pos((lo[0] + inset, lo[1]))
        if self._search_focus:
            imgui.set_keyboard_focus_here()
            self._search_focus = False
        scope = push_text_input()
        # The rounded plate above is the visible field; the input draws no frame of its own.
        for col in (imgui.Col.FRAME_BG, imgui.Col.FRAME_BG_HOVERED, imgui.Col.FRAME_BG_ACTIVE, imgui.Col.BORDER):
            imgui.push_style_color(col, _TRANSPARENT)
        imgui.push_style_var(imgui.StyleVar.FRAME_BORDER_SIZE, 0.0)
        imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (0.0, max(0.0, (height - fs) * .5)))
        imgui.set_next_item_width(max(1.0, width - inset * 2))
        try:
            edited, text = imgui.input_text_with_hint("##AgentModelSearchInput",
                                                      _T("Search models", MODEL_REASONING_TCTX),
                                                      self._search_text)
        finally:
            imgui.pop_style_var(2)
            imgui.pop_style_color(4)
            scope.pop()
        if edited and text != self._search_text:
            self._search_text = text
            self._scroll_top = True

    def _draw_resize_handles(self, pos: Vec2, size: Vec2, pad: float, *, vertical: bool) -> None:
        """Right edge resizes the width; on the model list the outer edge also resizes its height."""
        entry = imgui.get_cursor_screen_pos()
        handle = max(4.0, pad * .6)
        x0, y0 = pos
        x1, y1 = x0 + size[0], y0 + size[1]
        # Above the trigger the card grows upward, so its top edge is the one to drag.
        top_edge = bool(self._popup_above)
        edge_y = y0 if top_edge else y1 - handle
        targets: list[tuple[str, Vec2, Vec2, int, bool, bool]] = [
            ("##AgentModelResizeR", (x1 - handle, y0 + handle), (handle, max(1.0, size[1] - handle * 2)),
             imgui.MouseCursor.RESIZE_EW, True, False)]
        if vertical:
            targets.append(("##AgentModelResizeV", (x0 + handle, edge_y), (max(1.0, size[0] - handle * 2), handle),
                            imgui.MouseCursor.RESIZE_NS, False, True))
            targets.append(("##AgentModelResizeC", (x1 - handle, edge_y), (handle, handle),
                            imgui.MouseCursor.RESIZE_NESW if top_edge else imgui.MouseCursor.RESIZE_NWSE,
                            True, True))
        lit_x = lit_y = active_any = False
        for ident, at, extent, cursor, horizontal, vert in targets:
            imgui.set_cursor_screen_pos(at)
            imgui.invisible_button(ident, extent)
            self.rects[ident.lstrip("#")] = (at, (at[0] + extent[0], at[1] + extent[1]))
            hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
            if not (hovered or active):
                continue
            imgui.set_mouse_cursor(cursor)
            lit_x, lit_y = lit_x or horizontal, lit_y or vert
            active_any = active_any or active
            if not active:
                continue
            mouse = tuple(imgui.get_mouse_pos())
            if imgui.is_item_activated() or self._resize_anchor is None:
                self._resize_anchor = (mouse, self._layout_size[0], self._layout_size[1])
            start, width0, list0 = self._resize_anchor
            if horizontal:
                self._user_width = width0 + mouse[0] - start[0]
            if vert:
                dy = mouse[1] - start[1]
                self._user_list_h = max(1.0, list0 + (-dy if top_edge else dy))
        if not active_any:
            self._resize_anchor = None
        if lit_x or lit_y:
            draw_resize_edge_highlights(imgui.get_window_draw_list(), pos, size[0], size[1],
                                        right=lit_x, top=lit_y and top_edge,
                                        bottom=lit_y and not top_edge, active=active_any)
        imgui.set_cursor_screen_pos(entry)

    def _draw_reasoning(self, session: Session, model: ModelOption | None,
                        row_h: float, gap: float, *, config: AgentConfig, running: bool,
                        width: float | None = None) -> bool:
        theme = self._styles().theme
        fs = imgui.get_font_size()
        start = tuple(imgui.get_cursor_screen_pos())
        if width is None:
            width = imgui.get_content_region_avail()[0]
        selected = self._selection(session, model, config)
        levels = model.reasoning_levels if model is not None else ()
        adjustable = len(levels) > 1
        dl = imgui.get_window_draw_list()
        reset_side = row_h * .8 if adjustable else 0.0
        auto_width = row_h * 1.8 if adjustable else 0.0
        label = reasoning_label(levels[0] if len(levels) == 1 else selected) if levels else _T(
            "Fixed reasoning" if model is not None and model.reasoning_preset in _FIXED_PRESETS else "No adjustable reasoning",
            MODEL_REASONING_TCTX)
        label_end = start[0] + width - reset_side - auto_width - (gap * 2 if adjustable else 0)
        title_w = min(self._title_width, width * .5)
        draw_ellipsized_text(dl, start, (start[0] + title_w, start[1] + row_h),
                            _T("Reasoning level", MODEL_REASONING_TCTX), theme.palette.text_muted)
        if not adjustable:
            # Adjustable models show their level on the gauge below; a readout here would repeat it.
            draw_ellipsized_text(dl, (start[0] + title_w + gap, start[1]), (label_end, start[1] + row_h),
                                 label, theme.palette.text, align=(1.0, .5))
        imgui.dummy((width, row_h))
        changed = False
        if adjustable:
            overridden = session.has_reasoning_override(model.key)
            imgui.set_cursor_screen_pos((label_end + gap, start[1]))
            imgui.begin_disabled(running or (overridden and selected == "auto"))
            try:
                auto = (Button(self._styles().trigger, "##AgentReasoningServerAuto")
                        .size(auto_width, row_h).sound("switch").render(reasoning_label("auto")))
            finally:
                imgui.end_disabled()
            self.rects["reasoning_server_auto"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED) or imgui.is_item_focused():
                request_item_tooltip(_T("Use automatic reasoning for this conversation.", MODEL_REASONING_TCTX))
            if auto:
                changed = session.set_reasoning_level(model.key, "auto", levels)
                selected, overridden = "auto", True
            imgui.set_cursor_screen_pos((start[0] + width - reset_side, start[1] + (row_h - reset_side) * .5))
            imgui.begin_disabled(running or not overridden)
            try:
                reset = self._draw_reset(reset_side)
            finally:
                imgui.end_disabled()
            self.rects["reasoning_auto"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED) or imgui.is_item_focused():
                request_item_tooltip(_T("Already following this model's saved default." if not overridden
                                        else "Restore saved default\nFollow this model's default from Settings.", MODEL_REASONING_TCTX))
            if reset:
                changed = session.reset_reasoning_level(model.key) or changed
                selected = self._selection(session, model, config)
        imgui.set_cursor_screen_pos((start[0], start[1] + row_h + gap))
        if adjustable:
            draw_levels = self._draw_led if self._display_style == "LED" else self._draw_slider
            level = draw_levels(levels, selected, width, disabled=running,
                                model_key=session.id + ":" + model.key)
            if level is not None:
                changed = session.set_reasoning_level(model.key, level, levels) or changed
        else:
            fixed_start = tuple(imgui.get_cursor_screen_pos())
            # Single-level and fixed-thinking models must not imply a range
            # of provider capabilities which does not exist.
            self._gauge.reset()
            fixed_h = layout(fixed_start, width, fs).height
            imgui.dummy((width, fixed_h))
            self.rects["reasoning_fixed"] = (fixed_start, (fixed_start[0] + width, fixed_start[1] + fixed_h))
        return changed

    def _draw_reset(self, side: float) -> bool:
        """The bare refresh glyph of the asset bench: a hover plate, and the arrow spins while hovered."""
        visuals = self._styles()
        palette = visuals.theme.palette
        clicked = CustomWidgets.invisible_button("##AgentReasoningAuto", (side, side), "switch", hover_sound=False)
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        hovered = imgui.is_item_hovered() or imgui.is_item_active()
        if hovered:
            draw_smooth_rect_filled(imgui.get_window_draw_list(), lo, hi, imgui.get_color_u32(visuals.row_hover),
                                    visuals.theme.radius.control_inner, target="controls")
        draw_refresh_icon_visual("##AgentReasoningAuto", material_icon("refresh"), (lo[0] + hi[0]) * .5,
                                 (lo[1] + hi[1]) * .5, side * .6, hovered=hovered,
                                 tint_col=palette.text if hovered else palette.text_muted)
        return clicked

    def _draw_slider(self, levels: tuple[str, ...], selected: str, width: float, *, disabled: bool,
                     model_key: str = "", interactive: bool = True) -> str | None:
        theme = self._styles().theme
        fs = imgui.get_font_size()
        index = levels.index(selected) if selected in levels else 0
        automatic = selected == "auto"
        level_labels = self._level_labels(levels)
        start = tuple(imgui.get_cursor_screen_pos())
        geometry = layout(start, width, fs)
        slider_h = geometry.slider_rect[1][1] - geometry.slider_rect[0][1]
        # Keep native focus/navigation and disabled/popup hit testing. The
        # painted track uses our exact endpoint geometry for absolute clicks.
        imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (0.0, (slider_h - fs) * .5))
        for color in (imgui.Col.FRAME_BG, imgui.Col.FRAME_BG_HOVERED, imgui.Col.FRAME_BG_ACTIVE,
                      imgui.Col.SLIDER_GRAB, imgui.Col.SLIDER_GRAB_ACTIVE):
            imgui.push_style_color(color, _TRANSPARENT)
        imgui.set_next_item_width(width)
        try:
            if interactive:
                changed, new_index = imgui.slider_int("##AgentReasoningSlider", index, 0, len(levels) - 1,
                                                    "", imgui.SliderFlags.NO_INPUT | imgui.SliderFlags.ALWAYS_CLAMP)
            else:
                imgui.dummy((width, slider_h))
                changed, new_index = False, index
        finally:
            imgui.pop_style_color(5)
            imgui.pop_style_var()
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        self.rects["reasoning_slider"] = lo, hi
        track_l, track_r = geometry.axis_left, geometry.axis_right
        self.rects["reasoning_track"] = geometry.track_rect
        active = interactive and imgui.is_item_active()
        hovered = interactive and imgui.is_item_hovered()
        focused = interactive and imgui.is_item_focused()
        dragging = active and imgui.is_mouse_down(imgui.MouseButton.LEFT) and not disabled
        if dragging:
            ratio = max(0.0, min(1.0, (imgui.get_mouse_pos()[0] - track_l) / max(1.0, track_r - track_l)))
            new_index = int(ratio * (len(levels) - 1) + .5)
            changed = automatic or new_index != index
        elif focused and imgui.is_window_focused() and not disabled:
            if imgui.is_key_pressed(imgui.Key.KEY_HOME):
                new_index, changed = 0, True
            elif imgui.is_key_pressed(imgui.Key.KEY_END):
                new_index, changed = len(levels) - 1, True
            elif imgui.is_key_pressed(imgui.Key.KEY_LEFT_ARROW):
                new_index, changed = max(0, index - 1), True
            elif imgui.is_key_pressed(imgui.Key.KEY_RIGHT_ARROW):
                new_index, changed = (0 if automatic else min(len(levels) - 1, index + 1)), True
        changed = changed and not disabled
        if changed:
            automatic = False
            index = new_index
        dl = imgui.get_window_draw_list()
        frame = self._gauge.draw(
            dl, geometry, levels, "auto" if automatic else levels[index],
            now=effects_policy.animation_time(imgui.get_time()) if interactive else 0.0, disabled=disabled,
            reduced_motion=not interactive or effects_policy.reduced_motion(), dragging=dragging,
            hovered=hovered, focus=focused, model_key=model_key,
        )
        step = (track_r - track_l) / (len(levels) - 1)
        self.rects["reasoning_ticks"] = ((track_l, geometry.tick_top),
                                        (track_r, geometry.tick_bottom))
        if not automatic:
            cx, cy, radius = track_l + (track_r - track_l) * frame.fraction, geometry.center_y, geometry.thumb_radius
            self.rects["reasoning_thumb"] = ((cx - radius, cy - radius), (cx + radius, cy + radius))
        for i, level in enumerate(levels):
            x = track_l + step * i
            self.rects["reasoning_tick:" + level] = ((x - geometry.scale, geometry.tick_top),
                                                    (x + geometry.scale, geometry.tick_bottom))
            self.rects["reasoning:" + level] = ((x - min(geometry.thumb_radius, step * .45), lo[1]),
                                               (x + min(geometry.thumb_radius, step * .45), hi[1]))
            left = lo[0] if i == 0 else x - step * .5
            right = hi[0] if i == len(levels) - 1 else x + step * .5
            # Center on the major tick where space permits. Long translations
            # may shift within their own cell to stay readable at the ends.
            spare = right - left - self._level_widths[i]
            align_x = max(0.0, min(1.0, (x - left - self._level_widths[i] * .5) / spare)) if spare > 0 else .5
            draw_ellipsized_text(dl, (left, geometry.label_top),
                                (right, geometry.label_top + geometry.label_height), level_labels[i],
                                frame.palette.ink if not automatic and i == index else theme.palette.text_muted,
                                (align_x, .5))
        imgui.set_cursor_screen_pos((start[0], start[1] + slider_h))
        imgui.dummy((width, geometry.height - slider_h))
        return levels[index] if changed else None

    def _draw_led(self, levels: tuple[str, ...], selected: str, width: float, *, disabled: bool,
                  model_key: str = "", interactive: bool = True) -> str | None:
        """Use native button targets while sharing the same provider level values."""
        theme = self._styles().theme
        fs = imgui.get_font_size()
        start = tuple(imgui.get_cursor_screen_pos())
        labels = self._level_labels(levels)
        geometry = self._led_geometry(start, width, levels)
        context = (model_key, levels)
        if self._led_context != context:
            self._led_context, self._led_focus = context, None
            self._gauge.reset()
        selected_index = levels.index(selected) if selected in levels else -1
        chosen: str | None = None
        interactions: list[tuple[bool, bool, bool]] = []
        for index, (lo, hi) in enumerate(geometry.cells):
            imgui.set_cursor_screen_pos(lo)
            if interactive:
                clicked = imgui.invisible_button("##AgentReasoningLED:" + levels[index],
                                                 (hi[0] - lo[0], hi[1] - lo[1]), imgui.ButtonFlags.ENABLE_NAV)
                if self._led_focus == index and not disabled:
                    imgui.focus_item()
                    self._led_focus = None
                hovered, active, focused = imgui.is_item_hovered(), imgui.is_item_active(), imgui.is_item_focused()
                if clicked and not disabled:
                    chosen = levels[index]
                if focused and imgui.is_window_focused() and not disabled:
                    new_index: int | None = None
                    if imgui.is_key_pressed(imgui.Key.KEY_HOME):
                        new_index = 0
                    elif imgui.is_key_pressed(imgui.Key.KEY_END):
                        new_index = len(levels) - 1
                    elif imgui.is_key_pressed(imgui.Key.KEY_LEFT_ARROW):
                        new_index = 0 if selected_index < 0 else max(0, selected_index - 1)
                    elif imgui.is_key_pressed(imgui.Key.KEY_RIGHT_ARROW):
                        new_index = 0 if selected_index < 0 else min(len(levels) - 1, selected_index + 1)
                    if new_index is not None and chosen is None:
                        chosen, self._led_focus = levels[new_index], new_index
                if hovered and self._level_widths[index] > hi[0] - lo[0] - fs:
                    request_item_tooltip(labels[index])
            else:
                imgui.dummy((hi[0] - lo[0], hi[1] - lo[1]))
                hovered = active = focused = False
            self.rects["reasoning:" + levels[index]] = lo, hi
            self.rects["reasoning_led:" + levels[index]] = lo, hi
            interactions.append((hovered, active, focused))
        selected = chosen or selected
        selected_index = levels.index(selected) if selected in levels else -1
        frame = self._gauge.frame(levels, selected,
                                  now=effects_policy.animation_time(imgui.get_time()) if interactive else 0.0,
                                  disabled=disabled, reduced_motion=not interactive or effects_policy.reduced_motion(),
                                  model_key=model_key)
        dl = imgui.get_window_draw_list()
        for index, ((lo, hi), (hovered, active, focused)) in enumerate(zip(geometry.cells, interactions)):
            is_selected = index == selected_index
            draw_led_cell(dl, lo, hi, frame.palette, lit=0 <= index <= selected_index,
                          selected=is_selected, hovered=hovered, active=active, focused=focused,
                          disabled=disabled, scale=geometry.scale)
            ink = frame.palette.ink if is_selected else theme.palette.text_muted
            label_lo, label_hi = geometry.label_rects[index]
            draw_ellipsized_text(dl, label_lo, label_hi, labels[index], ink, align=(.5, .5))
        imgui.set_cursor_screen_pos(start)
        imgui.dummy((width, geometry.height))
        return chosen


_preview_control: ModelReasoningControl | None = None
_PREVIEW_LEVELS = ("none", "low", "medium", "high", "xhigh", "max")


def measure_reasoning_style_preview(style: str, width: float) -> float:
    """Reserve the same translated layout used by the detached preview."""
    global _preview_control
    if _preview_control is None:
        _preview_control = ModelReasoningControl()
    if style == "LED":
        return _preview_control._led_geometry((0.0, 0.0), width, _PREVIEW_LEVELS).height
    return layout((0.0, 0.0), width, imgui.get_font_size()).height


def draw_reasoning_style_preview(style: str, width: float) -> None:
    """Draw the actual component without reading or writing any conversation."""
    global _preview_control
    if _preview_control is None:
        _preview_control = ModelReasoningControl()
    control = _preview_control
    control._set_display_style(style)
    imgui.push_id("ReasoningStylePreview")
    try:
        draw = control._draw_led if control._display_style == "LED" else control._draw_slider
        draw(_PREVIEW_LEVELS, "max", width, disabled=False, model_key="preview", interactive=False)
    finally:
        imgui.pop_id()
