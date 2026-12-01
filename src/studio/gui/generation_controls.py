"""Shared model selector and primary submit control for generation surfaces."""
from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fragfx import effects as fxe
from slimgui import imgui

from .app.style_scopes import push_button_primary
from .app.themes import Theme, get_theme
from .app.themes.const import _WHITE, _WHITE_OVERLAY
from .app.vfx.vfx import emit
from . import effects_policy
from .controls import (
    BoxStyle,
    Drag,
    Dropdown,
    DropdownItemContext,
    Frame,
    IconButton,
    decorated_control_metrics,
    drag_style,
    dropdown_style,
    icon_button_style,
)
from .paint import draw_stroke_layers, stroke_layers
from .settings_surfaces import draw_settings_selection_rim
from .texture import TexturePool
from .tooltip import request_item_tooltip
from .widgets import CustomWidgets
from ..core.pricing import PriceAmount, format_price
from ...i18n import PROP_TCTX, _T
from ...logger import logger
from ...utils import get_pref

if TYPE_CHECKING:
    from .app.app import App
    from ..panels.app import AIStudio


_SEAMLESS_GRADIENT_STOPS = (
    (0.3, (1.0, 1.0, 1.0, 1.0)),
    (0.7, (1.0, 1.0, 1.0, 0.1)),
    (0.8, (1.0, 1.0, 1.0, 0.0)),
)
_SEAMLESS_GRADIENT_ANGLE = 230.0
_SEAMLESS_BLUE_STOPS = tuple((position, (*color[:3], color[3] * 0.35))
                             for position, color in _SEAMLESS_GRADIENT_STOPS)


GENERATION_BATCH_MAX = 16


def clamp_batch_count(value: float) -> int:
    """A stored or dragged batch count as a whole number of runs within 1..GENERATION_BATCH_MAX."""
    return max(1, min(GENERATION_BATCH_MAX, int(round(value))))


class GenerationBatchCount:
    """The pill "Batch Count" drag of the generation panels: how many runs one click submits."""

    def __init__(self, ident: str) -> None:
        self._drag = Drag(drag_style(rounding=100.0), ident)

    def render(self, count: int, width: float = 0.0) -> int:
        """Draw at the decorated control height; returns the (possibly changed) count."""
        control_height, strokes = decorated_control_metrics()
        changed, value = (self._drag.style(drag_style(rounding=100.0)).stroke(*strokes)
                          .size(width, control_height).range(1.0, float(GENERATION_BATCH_MAX)).speed(1.0)
                          .fmt("%d").text(_T("Batch Count", PROP_TCTX)).reset_to(1.0).render(float(count)))
        return clamp_batch_count(value) if changed else count


def generation_submit_label(price: PriceAmount | None, *, estimated: bool = False) -> str:
    """Format the shared primary action label, including its current cost."""
    label = "  " + _T("Start")
    if price is not None or estimated:
        label += _T("(est. %s/use)" if estimated else "(%s/use)") % (format_price(price) if price is not None else "?")
    return label


@dataclass(frozen=True)
class GenerationCampaignPrice:
    estimated: PriceAmount
    original: PriceAmount


def draw_generation_model_dropdown(
    dropdown: Dropdown,
    current: str,
    items: Iterable[tuple[str, str]],
    width: float,
) -> tuple[bool, str]:
    """Render the model picker used by generation and image editing."""
    control_height, strokes = decorated_control_metrics()
    padding = get_theme().spacing.card_padding[0] * 2
    dropdown.style(dropdown_style(rounding=100.0)).sound("model_select").padding(padding)
    dropdown.size(width, control_height).stroke(*strokes)
    changed, selected = dropdown.render(current, items, current)
    return changed, str(selected)


_MODEL_PIN_TAIL_WIDTH = 32.0
_MODEL_PIN_STAR_RADIUS = 7.5


def read_pinned_models(raw: str) -> tuple[str, ...]:
    """Parse the stored pin list; anything malformed reads as no pins."""
    if not raw:
        return ()
    try:
        data = json.loads(raw)
    except ValueError:
        logger.warning("Ignoring malformed pinned model list")
        return ()
    if not isinstance(data, list):
        return ()
    return tuple(dict.fromkeys(name for name in data if isinstance(name, str) and name))


def pinned_first(names: Iterable[str], pinned: tuple[str, ...]) -> list[str]:
    """Pinned models first in pin order, then the rest in their original order."""
    ordered = list(names)
    present = set(ordered)
    head = [name for name in pinned if name in present]
    head_set = set(head)
    return head + [name for name in ordered if name not in head_set]


def _star_points(cx: float, cy: float, radius: float) -> list[tuple[float, float]]:
    inner = radius * 0.45
    points = []
    for i in range(10):
        r = radius if i % 2 == 0 else inner
        angle = -math.pi / 2 + i * math.pi / 5
        points.append((cx + math.cos(angle) * r, cy + math.sin(angle) * r))
    return points


class ModelPinOrder:
    """Starred models float to the top of a model picker.

    Pinned rows always show a filled star in their tail; hovering another row
    shows a hollow one.  Clicking a hollow star pins that model to the front,
    clicking a filled one unpins it.  The order is stored as JSON in the
    string preference ``pref_name`` and shared by every picker bound to it.
    Rows whose value is empty (a "follow default" entry) never get a star.
    """

    def __init__(self, app: "App", pref_name: str = "generation_pinned_models") -> None:
        self._app = app
        self._pref_name = pref_name
        self._raw: str | None = None
        self._pinned: tuple[str, ...] = ()
        # Value scheduled for the preference but not written yet.
        self._pending: str | None = None

    def pinned(self) -> tuple[str, ...]:
        if self._pending is not None:
            if self._read() != self._pending:
                return self._pinned
            self._pending = None
        raw = self._read()
        if raw != self._raw:
            self._raw, self._pinned = raw, read_pinned_models(raw)
        return self._pinned

    def _read(self) -> str:
        # The preference name is per picker, so it is resolved dynamically.
        return str(getattr(get_pref(), self._pref_name))

    def order(self, names: Iterable[str]) -> list[str]:
        return pinned_first(names, self.pinned())

    def order_items(self, items: list[tuple[str, str]]) -> list[tuple[str, str]]:
        """Order (key, label) rows; an empty-key row stays first and unpinnable."""
        head = [item for item in items if not item[0]]
        labels = dict(item for item in items if item[0])
        return head + [(key, labels[key]) for key in self.order(labels)]

    def toggle(self, name: str) -> None:
        """Unpin a pinned model, otherwise pin it in front of the others."""
        pinned = self.pinned()
        if name in pinned:
            self._store(tuple(other for other in pinned if other != name))
        else:
            self._store((name, *pinned))

    def _store(self, updated: tuple[str, ...]) -> None:
        value = json.dumps(list(updated), ensure_ascii=False)
        # Draw callbacks may not write RNA; keep the new order visible until the write lands.
        self._raw, self._pinned, self._pending = value, updated, value
        pref_name = self._pref_name
        self._app.schedule_action(lambda _context: setattr(get_pref(), pref_name, value))

    @property
    def tail_width(self) -> float:
        """Width a custom model list reserves at the end of each row for the star."""
        return _MODEL_PIN_TAIL_WIDTH

    def bind(self, dropdown: Dropdown) -> None:
        dropdown.item_tail(_MODEL_PIN_TAIL_WIDTH, self.draw_tail)

    def draw_tail(self, item: DropdownItemContext) -> None:
        """Submit the star toggle in ``item``'s tail; custom model lists call this per row."""
        # Always submit the tail item so the next row starts on a new line.
        clicked = CustomWidgets.invisible_button("##pin", item.tail_size, "button", hover_sound=False)
        # Handle the click before the row-hover gate: while the star is held,
        # it is the active item, so the popup reports itself unhovered and the
        # row arrives with hovered=False on the release frame.
        name = str(item.value)
        if not name:
            return
        if clicked:
            self.toggle(name)
        pinned = name in self.pinned()
        star_active = imgui.is_item_active()
        if not (pinned or item.hovered or star_active):
            return
        star_hovered = imgui.is_item_hovered() or star_active
        x, y = item.tail_position
        w, h = item.tail_size
        points = _star_points(x + w * 0.5, y + h * 0.5, _MODEL_PIN_STAR_RADIUS)
        palette = get_theme().palette
        draw_list = imgui.get_window_draw_list()
        if pinned:
            draw_list.add_concave_poly_filled(points, imgui.get_color_u32(palette.warning))
        else:
            color = palette.warning if star_hovered else palette.text_muted
            draw_list.add_polyline(points, imgui.get_color_u32(color), imgui.DrawFlags.CLOSED, 1.5)
        if star_hovered:
            request_item_tooltip(_T("Unpin") if pinned else _T("Pin to top"))


def emit_generation_pattern(
    pmin: tuple[float, float],
    pmax: tuple[float, float],
    scroll: float,
    *,
    rounding: float | None = None,
    scale: float = 240.0,
    theme: Theme | None = None,
    stops: tuple[tuple[float, tuple[float, float, float, float]], ...] = _SEAMLESS_GRADIENT_STOPS,
) -> None:
    """Draw the shared seamless pattern on a generation surface."""
    resolved_theme = theme if theme is not None else get_theme()
    pattern_left = pmin[0] + (pmax[0] - pmin[0]) * 0.56
    pattern_width = pmax[0] - pattern_left
    pattern_height = pmax[1] - pmin[1]
    emit(
        imgui.get_window_draw_list(),
        fxe.rounded_image_linear_gradient(
            TexturePool.get_tex_id("common/decor/seamless"),
            (pattern_left, pmin[1]),
            pmax,
            (0.10, -scroll),
            (0.10 + pattern_width / scale, pattern_height / scale - scroll),
            angle_degrees=_SEAMLESS_GRADIENT_ANGLE,
            stops=stops,
            rounding=resolved_theme.radius.pill if rounding is None else rounding,
            flags=imgui.DrawFlags.ROUND_CORNERS_RIGHT,
        ),
    )


class GenerationSubmitButton:
    """Stateful primary generation button shared across editor surfaces."""

    def __init__(self) -> None:
        self.uv_scroll = 0.0
        self.last_hovered = False
        self._text_sizes: dict[str, tuple[imgui.Font, float, str, tuple[float, float]]] = {}

    def _measure_text(self, role: str, text: str) -> tuple[float, float]:
        font, size = imgui.get_font(), imgui.get_font_size()
        cached = self._text_sizes.get(role)
        if cached is not None and cached[0] is font and cached[1] == size and cached[2] == text:
            return cached[3]
        measured = tuple(imgui.calc_text_size(text))
        self._text_sizes[role] = (font, size, text, measured)
        return measured

    def render(
        self,
        app: "AIStudio",
        ident: str,
        size: tuple[float, float],
        label: str,
        *,
        disabled: bool = False,
        caption: str = "",
        campaign_price: GenerationCampaignPrice | None = None,
    ) -> tuple[bool, tuple[float, float], tuple[float, float]]:
        """Show a secondary caption or a struck-through original price beside the label."""
        theme = get_theme()
        # Flat themes (no rim on their controls) draw one solid pill; rimmed
        # themes frame the action like their windows.
        solid = theme.controls.buttons.default.stroke.width == 0
        border = () if solid else stroke_layers(theme.controls.window.stroke)
        overlay = () if solid else ((_WHITE_OVERLAY, 6),)
        frame = Frame(BoxStyle(theme.radius.pill, strokes=border), ident).size(*size).overlay(*overlay).push()
        clicked = False
        try:
            app.font_manager.push_h1_font(26)
            try:
                label_size = self._measure_text("label", label)
                icon_size = label_size[1]
                label_offset = max(30.0, icon_size + 8.0)
                main_width = label_offset + label_size[0]
                compact = campaign_price is not None and main_width + 8.0 > frame.content_size[0]
                if campaign_price is not None:
                    original = format_price(campaign_price.original)
                    caption = original if compact else _T("(%s/use)") % original
                compact_rows: tuple[tuple[str, tuple[float, float]], ...] = ()
                caption_size = (0.0, 0.0)
                caption_font = imgui.get_font()
                caption_font_size = 0.0
                if caption:
                    app.font_manager.push_h4_font(16)
                    try:
                        caption_font, caption_font_size = imgui.get_font(), imgui.get_font_size()
                        caption_size = self._measure_text("caption", caption)
                        if compact and campaign_price is not None:
                            title = _T("Start")
                            estimate = f"≈{format_price(campaign_price.estimated)}"
                            compact_rows = ((title, self._measure_text("compact_title", title)),
                                            (estimate, self._measure_text("compact_estimate", estimate)))
                    finally:
                        app.font_manager.pop_font()
                scope = push_button_primary()
                try:
                    if solid and disabled:
                        disabled_fill = theme.controls.buttons.primary.fill.disabled
                        imgui.push_style_var(imgui.StyleVar.DISABLED_ALPHA, 1.0)
                        imgui.push_style_color(imgui.Col.BUTTON, disabled_fill)
                        imgui.push_style_color(imgui.Col.BUTTON_HOVERED, disabled_fill)
                        imgui.push_style_color(imgui.Col.BUTTON_ACTIVE, disabled_fill)
                    imgui.begin_disabled(disabled)
                    try:
                        clicked = CustomWidgets.button(f"{ident}Button", frame.content_size, sound_key="generate")
                    finally:
                        imgui.end_disabled()
                        if solid and disabled:
                            imgui.pop_style_color(3)
                            imgui.pop_style_var()
                finally:
                    scope.pop()

                pmin, pmax = frame.outer_min, frame.outer_max
                inner_width = main_width + (8.0 + caption_size[0] if caption else 0.0)
                stacked = bool(caption and inner_width > frame.content_size[0])
                if stacked:
                    inner_width = main_width
                inner_height = label_size[1] + (4.0 + caption_size[1] if stacked else 0.0)
                offset_x = (pmax[0] - pmin[0] - inner_width) * 0.5
                offset_y = (pmax[1] - pmin[1] - inner_height) * 0.5
                content_min = (pmin[0] + offset_x, pmin[1] + offset_y)
                hovered = imgui.is_item_hovered()
                active = imgui.is_item_active()
                label_colors = theme.controls.buttons.primary.label
                text_color = (label_colors.disabled if disabled else label_colors.pressed if active
                              else label_colors.hovered if hovered else label_colors.normal)
                foreground = text_color if solid else theme.controls.window.stroke.outer or _WHITE
                color = imgui.get_color_u32(foreground)
                draw_list = imgui.get_window_draw_list()
                # The original texture drifts on hover; keep it below the white
                # foreground and above the opaque blue plate in this theme.
                self.last_hovered = bool(hovered)
                if solid and not disabled and hovered and not effects_policy.reduced_motion():
                    delta_time = max(1.0 / 60.0, float(imgui.get_io().delta_time))
                    self.uv_scroll = (self.uv_scroll + delta_time / 4.6) % 1.0
                    try:
                        app._tag_host_redraw()
                    except (AttributeError, ReferenceError, RuntimeError, TypeError):
                        pass
                if solid and not disabled:
                    emit_generation_pattern(pmin, pmax, self.uv_scroll, theme=theme,
                                            stops=_SEAMLESS_BLUE_STOPS)
                if solid and not disabled:
                    draw_settings_selection_rim(draw_list, pmin, pmax, radius=theme.radius.pill)
                if compact_rows:
                    center = (pmin[0] + pmax[0]) * .5
                    height = sum(row_size[1] + 3.0 for _, row_size in compact_rows) + caption_size[1]
                    y = (pmin[1] + pmax[1] - height) * .5
                    for row_text, row_size in compact_rows:
                        draw_list.add_text(caption_font, caption_font_size, (center - row_size[0] * .5, y),
                                           color, row_text)
                        y += row_size[1] + 3.0
                    caption_pos = (center - caption_size[0] * .5, y)
                else:
                    draw_list.add_image(
                        TexturePool.get_tex_id("generation/start"),
                        content_min,
                        (content_min[0] + icon_size, content_min[1] + icon_size),
                        col=color,
                    )
                    draw_list.add_text((content_min[0] + label_offset, content_min[1]), color, label)
                    caption_pos = ((content_min[0] + (main_width - caption_size[0]) * .5,
                                    content_min[1] + label_size[1] + 4.0) if stacked else
                                   (content_min[0] + main_width + 8.0,
                                    content_min[1] + label_size[1] - caption_size[1]))
                if caption:
                    caption_color = color if campaign_price is None else imgui.get_color_u32(
                        (*foreground[:3], foreground[3] * .75))
                    draw_list.add_text(caption_font, caption_font_size, caption_pos, caption_color, caption)
                    if campaign_price is not None:
                        x, y = caption_pos[0], caption_pos[1] + caption_size[1] * .54
                        draw_list.add_line((x, y), (x + caption_size[0], y), caption_color,
                                           max(1.0, caption_font_size * .075))
                if not solid:
                    if not disabled and hovered:
                        delta_time = max(1.0 / 60.0, float(imgui.get_io().delta_time))
                        self.uv_scroll = (self.uv_scroll + delta_time / 4.6) % 1.0
                        try:
                            app._tag_host_redraw()
                        except (AttributeError, ReferenceError, RuntimeError, TypeError):
                            pass
                    emit_generation_pattern(frame.outer_min, frame.outer_max, self.uv_scroll, theme=theme)
                if hovered and not disabled and not solid:
                    hover_color = (*theme.palette.accent_hovered[:3], 0.9)
                    draw_stroke_layers(
                        draw_list,
                        frame.outer_min,
                        frame.outer_max,
                        theme.radius.pill,
                        ((hover_color, 1.5),),
                    )
                return clicked, frame.outer_min, frame.outer_max
            finally:
                app.font_manager.pop_font()
        finally:
            frame.pop()


class PlaceholderToggle:
    """The "Placeholder" switch beside a generate button: whether the generation places a box or a board in the
    scene where its result will land. One switch for every generate button and the Agent's menu (see
    core/generation_placeholders.SWITCH); the preference keeps it across sessions. ``tips`` replaces its on/off
    hover text (untranslated) where the switch means something else, like a panorama replacing the world's."""

    def __init__(self, ident: str, tips: tuple[str, str] | None = None) -> None:
        self._tips = tips
        theme = get_theme()
        self._button = IconButton(icon_button_style(theme.controls.buttons.secondary.fill,
                                                    theme.controls.buttons.secondary.label), ident)

    def render(self, size: tuple[float, float], enabled: bool) -> bool:
        """Draw the switch; True when the user flipped it this frame."""
        theme = get_theme()
        colors = theme.controls.buttons.selected if enabled else theme.controls.buttons.secondary
        style = icon_button_style(colors.fill, colors.label, rounding=theme.radius.pill)
        clicked = self._button.style(style).size(*size).icon_size(size[1] * .46).render("material_symbols/view_in_ar")
        if imgui.is_item_hovered() and self._tips is not None:
            request_item_tooltip(_T(self._tips[0] if enabled else self._tips[1]))
        elif imgui.is_item_hovered():
            request_item_tooltip(_T("Placeholder: on. While it generates, a box or a board in the scene shows where "
                                    "the result will land; drag it to move the landing.") if enabled else
                                 _T("Placeholder: off. The result goes to the generation history only."))
        return clicked
