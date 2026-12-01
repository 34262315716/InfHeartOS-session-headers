"""The usage plan card: a budget (or none), what was spent, how long the credits last, and where they went.

The owner builds an immutable ``PlanCardSpec`` from the account's usage
history and applies the returned ``PlanCardAction`` (plan, budget, overrun and
reminder changes). Figures are one line each; how they are estimated lives in
the hover cards the owner draws for ``hovered``. Daily spending is one series,
so its bars share one hue with today emphasized; the kinds of spending use the
validated categorical order with a grey "other" and keep their legend.
"""
from __future__ import annotations

from dataclasses import dataclass

from slimgui import imgui

from ....i18n import _T
from ..app.style_scopes import push_text_input
from ..paint import draw_smooth_rect, draw_smooth_rect_filled
from ..role_text import RoleFonts, draw_role_text, push_role, role_text_width
from ..scene_surfaces import scene_button, scene_button_width, surface_visuals
from ..typography import FIGURE, LABEL, NOTE, STRONG_NOTE, font_px
from ..widgets import mouse_hovering_rect
from .floating_panel import draw_switch

Point = tuple[float, float]
Rect = tuple[Point, Point]

# Design pixels.
_PAD = 16.0
_GAP = 12.0
_ROW = 38.0
_TILE_HEIGHT = 82.0
_METER = 14.0
_CHART = 170.0
_AXIS = 26.0
_BAR_MAX = 22.0
_STACK = 14.0
_REMINDER_ROW = 40.0
# The budget field: as tall as the segments, the number on its line and "credits" inside on the right.
_BUDGET_WIDTH = 150.0
_FIELD_PAD = 12.0
# Daily spending (one series): history bars and today's bar.
_BAR = (201 / 255, 133 / 255, 0.0, 1.0)
_TODAY = (255 / 255, 212 / 255, 59 / 255, 1.0)
# Kinds of spending in the validated order (dataviz palette check), "other" grey.
CATEGORY_COLORS = {"model": (57 / 255, 135 / 255, 229 / 255, 1.0), "image": (217 / 255, 89 / 255, 38 / 255, 1.0),
                   "video": (25 / 255, 158 / 255, 112 / 255, 1.0), "exchange": (144 / 255, 133 / 255, 233 / 255, 1.0),
                   "other": (124 / 255, 124 / 255, 134 / 255, 1.0)}
PLAN_MODES = (("none", "Unlimited"), ("day", "Daily"), ("week", "Weekly"), ("month", "Monthly"))
OVERRUN_MODES = (("remind", "Only remind"), ("ask", "Ask before automatic charges"))


@dataclass(frozen=True)
class PlanTile:
    key: str
    label: str
    value: str
    unit: str = ""


@dataclass(frozen=True)
class PlanMeter:
    title: str  # "本月已用 460 / 6,000 积分 · 还剩 5,540"
    fraction: float
    projected: float | None  # fraction of the budget at the period's end
    projected_text: str
    tone: str  # "ok", "low" or "critical"
    state: str  # one short line under the meter


@dataclass(frozen=True)
class PlanBar:
    label: str  # axis label ("" to skip), e.g. "10/21" or "今天"
    amount: float
    today: bool = False


@dataclass(frozen=True)
class PlanReminder:
    key: str
    label: str
    on: bool


@dataclass(frozen=True)
class PlanCardSpec:
    mode: str
    budget: int
    overrun: str
    tiles: tuple[PlanTile, ...]
    meter: PlanMeter | None
    bars: tuple[PlanBar, ...]
    categories: tuple[tuple[str, str, float], ...]  # (key, label, amount)
    reminders: tuple[PlanReminder, ...]
    chart_title: str
    categories_title: str


@dataclass(frozen=True)
class PlanCardAction:
    mode: str | None = None
    budget: int | None = None
    overrun: str | None = None
    toggled: str | None = None
    hovered: str | None = None  # "tile:<key>", "bar:<index>" or "category:<key>"
    hovered_rect: Rect | None = None


def _tone(tone: str):
    visuals = surface_visuals()
    return {"ok": visuals["success"], "low": visuals["warning"], "critical": visuals["danger"]}.get(
        tone, visuals["muted"])


def _segment_width(labels: tuple[str, ...], unit: float) -> float:
    return sum(scene_button_width(label, unit=unit, label_size=LABEL.px) for label in labels)


def plan_card_height(spec: PlanCardSpec, width: float, unit: float, fonts: RoleFonts) -> float:
    """The height ``draw_plan_card`` takes at ``width``."""
    pad, gap = _PAD * unit, _GAP * unit
    height = pad + _plan_bar_height(spec, width, unit, fonts) + gap + _TILE_HEIGHT * unit
    if spec.meter is not None:
        height += gap + (26 + _METER + 6 + 24) * unit
    height += gap + 26 * unit + _CHART * unit + _AXIS * unit
    height += gap + (26 + _STACK + 8) * unit + _legend_rows(spec, width, unit, fonts) * 24 * unit
    height += gap + _reminder_rows(spec, width, unit) * (_REMINDER_ROW + 6) * unit
    return height + pad


def _plan_bar_height(spec: PlanCardSpec, width: float, unit: float, fonts: RoleFonts) -> float:
    if _plan_bar_fits(spec, width, unit, fonts):
        return _ROW * unit
    return (2 * _ROW + 8) * unit


def _plan_bar_fits(spec: PlanCardSpec, width: float, unit: float, fonts: RoleFonts) -> bool:
    """Whether the budget and what happens past it fit on the modes' line."""
    if spec.mode == "none":
        return True
    modes = _segment_width(tuple(_T(label) for _key, label in PLAN_MODES), unit)
    rest = ((16 + 8 + 12 + 8) * unit + role_text_width(_T("Budget"), fonts, NOTE, unit) + _BUDGET_WIDTH * unit
            + role_text_width(_T("Past it"), fonts, NOTE, unit)
            + _segment_width(tuple(_T(label) for _key, label in OVERRUN_MODES), unit))
    return modes + rest <= width - 2 * _PAD * unit


def _legend_text(spec: PlanCardSpec) -> list[tuple[str, str]]:
    total = sum(amount for _key, _label, amount in spec.categories)
    return [(key, f"{label}  {_compact(amount)} · {amount / total:.0%}" if total > 0 else f"{label}  0")
            for key, label, amount in spec.categories]


def _legend_rows(spec: PlanCardSpec, width: float, unit: float, fonts: RoleFonts) -> int:
    rows, x, limit = 1, 0.0, width - 2 * _PAD * unit
    for _key, text in _legend_text(spec):
        item = 18 * unit + role_text_width(text, fonts, NOTE, unit) + 24 * unit
        if x > 0 and x + item > limit:
            rows, x = rows + 1, 0.0
        x += item
    return rows


def _reminder_rows(spec: PlanCardSpec, width: float, unit: float) -> int:
    columns = 2 if width >= 640 * unit else 1
    return -(-len(spec.reminders) // columns)


def _budget_field(ident: str, value: int, x: float, y: float, unit: float, fonts: RoleFonts) -> int | None:
    """The budget field from ``(x, y)``; returns the new budget when it was edited."""
    visuals = surface_visuals()
    dl = imgui.get_window_draw_list()
    width, height = _BUDGET_WIDTH * unit, _ROW * unit
    lo, hi = (x, y), (x + width, y + height)
    pad, rounding = _FIELD_PAD * unit, 8 * unit
    suffix = _T("credits")
    suffix_w = role_text_width(suffix, fonts, NOTE, unit)
    scope = push_text_input()
    try:
        # The theme's field colours draw the frame; the input inside it stays transparent.
        fill = imgui.get_style_color_vec4(imgui.Col.FRAME_BG)
        border = imgui.get_style_color_vec4(imgui.Col.BORDER)
        draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(fill), rounding, target="controls")
        push_role(fonts, LABEL, unit)
        imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (0.0, max(0.0, (height - font_px(LABEL, unit)) * .5)))
        imgui.push_style_var(imgui.StyleVar.FRAME_BORDER_SIZE, 0.0)
        for color in (imgui.Col.FRAME_BG, imgui.Col.FRAME_BG_HOVERED, imgui.Col.FRAME_BG_ACTIVE):
            imgui.push_style_color(color, (0.0, 0.0, 0.0, 0.0))
        try:
            imgui.set_cursor_screen_pos((x + pad, y))
            imgui.set_next_item_width(max(1.0, width - 2 * pad - suffix_w - 6 * unit))
            changed, edited = imgui.input_int(f"##{ident}", value, 0, 0)
            hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
        finally:
            imgui.pop_style_color(3)
            imgui.pop_style_var(2)
            imgui.pop_font()
        edge = visuals["accent"] if active else (*visuals["text"][:3], .45) if hovered else border
        draw_smooth_rect(dl, lo, hi, imgui.get_color_u32(edge), rounding, max(1.0, unit), target="controls")
        draw_role_text(dl, (hi[0] - pad - suffix_w, y), (hi[0] - pad + 1, hi[1]), suffix, visuals["muted"], fonts,
                       NOTE, unit)
    finally:
        scope.pop()
    if changed and edited != value:
        return max(0, min(10_000_000, int(edited)))
    return None


def _segmented(ident: str, options: tuple[tuple[str, str], ...], value: str, x: float, y: float,
               unit: float) -> str | None:
    chosen = None
    for key, label in options:
        text = _T(label)
        width = scene_button_width(text, unit=unit, label_size=LABEL.px)
        imgui.set_cursor_screen_pos((x, y))
        if scene_button(f"{ident}:{key}", text, size=(width, _ROW * unit), unit=unit, kind="segment",
                        selected=key == value, label_size=LABEL.px) and key != value:
            chosen = key
        x += width + 2 * unit
    return chosen


def draw_plan_card(ident: str, spec: PlanCardSpec, *, origin: Point, width: float, unit: float,
                   fonts: RoleFonts) -> PlanCardAction:
    """Draw the card's contents from ``origin`` (inside a card the owner frames)."""
    visuals = surface_visuals()
    dl = imgui.get_window_draw_list()
    pad, gap = _PAD * unit, _GAP * unit
    left, right = origin[0] + pad, origin[0] + width - pad
    y = origin[1] + pad
    mode = budget = overrun = toggled = hovered = None
    hovered_rect: Rect | None = None

    # The plan (the section title names it): no limit, or a budget per day, week or month, and what happens past it.
    x = left
    mode = _segmented(f"{ident}:mode", PLAN_MODES, spec.mode, x, y, unit)
    x += _segment_width(tuple(_T(label) for _key, label in PLAN_MODES), unit) + 16 * unit
    if spec.mode != "none":
        if not _plan_bar_fits(spec, width, unit, fonts):
            x, y = left, y + (_ROW + 8) * unit
        budget_label = _T("Budget")
        w = role_text_width(budget_label, fonts, NOTE, unit)
        draw_role_text(dl, (x, y), (x + w + 1, y + _ROW * unit), budget_label, visuals["muted"], fonts, NOTE, unit)
        x += w + 8 * unit
        budget = _budget_field(f"{ident}:budget", spec.budget, x, y, unit, fonts)
        x += (_BUDGET_WIDTH + 12) * unit
        after = _T("Past it")
        w = role_text_width(after, fonts, NOTE, unit)
        draw_role_text(dl, (x, y), (x + w + 1, y + _ROW * unit), after, visuals["muted"], fonts, NOTE, unit)
        overrun = _segmented(f"{ident}:overrun", OVERRUN_MODES, spec.overrun, x + w + 8 * unit, y, unit)
    y += _ROW * unit + gap

    # Four figures; how each is worked out is in its hover card.
    count = max(1, len(spec.tiles))
    tile_w = (right - left - (count - 1) * 10 * unit) / count
    for index, tile in enumerate(spec.tiles):
        lo = (left + index * (tile_w + 10 * unit), y)
        hi = (lo[0] + tile_w, y + _TILE_HEIGHT * unit)
        draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(visuals["outer"]), 11 * unit, target="surfaces")
        draw_smooth_rect(dl, lo, hi, imgui.get_color_u32(visuals["border"]), 11 * unit, max(1.0, unit),
                         target="surfaces")
        draw_role_text(dl, (lo[0] + 12 * unit, lo[1] + 8 * unit), (hi[0] - 10 * unit, lo[1] + 32 * unit), tile.label,
                       visuals["muted"], fonts, NOTE, unit)
        value_w = role_text_width(tile.value, fonts, FIGURE, unit)
        value_lo = (lo[0] + 12 * unit, lo[1] + 32 * unit)
        draw_role_text(dl, value_lo, (min(hi[0] - 10 * unit, value_lo[0] + value_w + 1), hi[1] - 8 * unit),
                       tile.value, visuals["text"], fonts, FIGURE, unit)
        if tile.unit:
            draw_role_text(dl, (value_lo[0] + value_w + 6 * unit, value_lo[1] + 8 * unit),
                           (hi[0] - 10 * unit, hi[1] - 8 * unit), tile.unit, visuals["muted"], fonts, NOTE, unit)
        if mouse_hovering_rect(lo, hi):
            hovered, hovered_rect = f"tile:{tile.key}", (lo, hi)
    y += _TILE_HEIGHT * unit

    meter = spec.meter
    if meter is not None:
        y += gap
        draw_role_text(dl, (left, y), (right, y + 22 * unit), meter.title, visuals["text"], fonts, NOTE, unit)
        y += 26 * unit
        lo, hi = (left, y), (right, y + _METER * unit)
        color = _tone(meter.tone)
        draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32((*color[:3], .22)), _METER * .5 * unit,
                                target="controls")
        if meter.fraction > 0:
            fill_right = left + (right - left) * min(1.0, meter.fraction)
            draw_smooth_rect_filled(dl, lo, (max(fill_right, left + _METER * unit), hi[1]),
                                    imgui.get_color_u32(color), _METER * .5 * unit, target="controls")
        if meter.projected is not None:
            px = left + (right - left) * min(1.0, meter.projected)
            dl.add_rect_filled((px - unit, y - 4 * unit), (px + unit, hi[1] + 4 * unit),
                               imgui.get_color_u32(visuals["text"]), unit)
            if mouse_hovering_rect((px - 8 * unit, y - 6 * unit), (px + 8 * unit, hi[1] + 6 * unit)):
                hovered, hovered_rect = "meter:projection", ((px - 8 * unit, y - 6 * unit), (px + 8 * unit, hi[1]))
        y = hi[1] + 6 * unit
        draw_role_text(dl, (left, y), (right, y + 22 * unit), meter.state, color if meter.tone != "ok" else
                       visuals["muted"], fonts, NOTE, unit)
        y += 24 * unit

    # Daily spending over the last fourteen days.
    y += gap
    draw_role_text(dl, (left, y), (right, y + 22 * unit), spec.chart_title, visuals["text"], fonts, STRONG_NOTE,
                   unit)
    y += 26 * unit
    bars = spec.bars
    top_value = max([bar.amount for bar in bars] + [1.0])
    step = _nice_step(top_value)
    ceiling = step * max(1, int(-(-top_value // step)))
    axis_w = role_text_width(_compact(ceiling), fonts, NOTE, unit) + 10 * unit
    plot_lo, plot_hi = (left + axis_w, y + 6 * unit), (right, y + _CHART * unit)
    grid = imgui.get_color_u32((*visuals["border"][:3], .55))
    ticks = int(round(ceiling / step))
    for tick in range(ticks + 1):
        value = step * tick
        ty = plot_hi[1] - (plot_hi[1] - plot_lo[1]) * value / ceiling
        dl.add_line((plot_lo[0], ty), (plot_hi[0], ty), grid if tick else imgui.get_color_u32(visuals["border"]),
                    max(1.0, unit))
        draw_role_text(dl, (left, ty - 10 * unit), (plot_lo[0] - 6 * unit, ty + 10 * unit), _compact(value),
                       visuals["muted"], fonts, NOTE, unit, align=(1.0, .5))
    if bars:
        band = (plot_hi[0] - plot_lo[0]) / len(bars)
        bar_w = min(_BAR_MAX * unit, band * .62)
        for index, bar in enumerate(bars):
            bx = plot_lo[0] + band * index + (band - bar_w) * .5
            height = (plot_hi[1] - plot_lo[1]) * bar.amount / ceiling
            if height > 0:
                draw_smooth_rect_filled(dl, (bx, plot_hi[1] - max(height, 2 * unit)), (bx + bar_w, plot_hi[1]),
                                        imgui.get_color_u32(_TODAY if bar.today else _BAR), min(4 * unit, height),
                                        target="controls")
            if bar.label:
                draw_role_text(dl, (bx - band, plot_hi[1] + 4 * unit), (bx + bar_w + band, plot_hi[1] + 24 * unit),
                               bar.label, visuals["text"] if bar.today else visuals["muted"], fonts, NOTE, unit,
                               align=(.5, .5))
            hit_lo, hit_hi = (plot_lo[0] + band * index, plot_lo[1]), (plot_lo[0] + band * (index + 1), plot_hi[1])
            if mouse_hovering_rect(hit_lo, hit_hi):
                dl.add_rect_filled(hit_lo, hit_hi, imgui.get_color_u32((1, 1, 1, .05)))
                hovered, hovered_rect = f"bar:{index}", (hit_lo, hit_hi)
    y = plot_hi[1] + _AXIS * unit

    # Where the last seven days went.
    y += gap
    draw_role_text(dl, (left, y), (right, y + 22 * unit), spec.categories_title, visuals["text"], fonts,
                   STRONG_NOTE, unit)
    y += 26 * unit
    total = sum(amount for _key, _label, amount in spec.categories)
    x = left
    for key, label, amount in spec.categories:
        if total <= 0 or amount <= 0:
            continue
        segment = (right - left) * amount / total
        lo, hi = (x, y), (x + max(segment - 2 * unit, unit), y + _STACK * unit)
        dl.add_rect_filled(lo, hi, imgui.get_color_u32(CATEGORY_COLORS.get(key, visuals["muted"])), 3 * unit)
        if mouse_hovering_rect(lo, hi):
            hovered, hovered_rect = f"category:{key}", (lo, hi)
        x += segment
    if total <= 0:
        dl.add_rect_filled((left, y), (right, y + _STACK * unit),
                           imgui.get_color_u32((*visuals["border"][:3], .6)), 3 * unit)
    y += (_STACK + 8) * unit
    x = left
    for key, text in _legend_text(spec):
        item = 18 * unit + role_text_width(text, fonts, NOTE, unit) + 24 * unit
        if x > left and x + item > right:
            x, y = left, y + 24 * unit
        dl.add_rect_filled((x, y + 6 * unit), (x + 11 * unit, y + 17 * unit),
                           imgui.get_color_u32(CATEGORY_COLORS.get(key, visuals["muted"])), 2 * unit)
        draw_role_text(dl, (x + 18 * unit, y), (x + item, y + 24 * unit), text, visuals["text"], fonts, NOTE, unit)
        x += item
    y += 24 * unit

    # Reminders, one switch each.
    y += gap
    columns = 2 if width >= 640 * unit else 1
    column_w = (right - left - (columns - 1) * 16 * unit) / columns
    for index, reminder in enumerate(spec.reminders):
        column, row = index % columns, index // columns
        lo = (left + column * (column_w + 16 * unit), y + row * (_REMINDER_ROW + 6) * unit)
        hi = (lo[0] + column_w, lo[1] + _REMINDER_ROW * unit)
        imgui.set_cursor_screen_pos(lo)
        if imgui.invisible_button(f"##{ident}:reminder:{reminder.key}", (column_w, _REMINDER_ROW * unit)):
            toggled = reminder.key
        hover = imgui.is_item_hovered()
        if hover:
            draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(visuals["hovered"]), 8 * unit, target="controls")
        draw_switch(dl, (lo[0] + 6 * unit, (lo[1] + hi[1]) * .5 - 9 * unit), reminder.on, unit, visuals)
        draw_role_text(dl, (lo[0] + 48 * unit, lo[1]), (hi[0] - 6 * unit, hi[1]), reminder.label, visuals["text"],
                       fonts, NOTE, unit)
    return PlanCardAction(mode=mode, budget=budget, overrun=overrun, toggled=toggled, hovered=hovered,
                          hovered_rect=hovered_rect)


def _nice_step(top: float) -> float:
    """A round grid step that splits ``top`` into at most five rows."""
    raw = max(top / 5.0, 1.0)
    magnitude = 10 ** int(len(str(int(raw))) - 1)
    for factor in (1, 2, 5, 10):
        if raw <= factor * magnitude:
            return float(factor * magnitude)
    return float(10 * magnitude)


def _compact(value: float) -> str:
    """Axis and legend numbers: 0, 450, 1.2K, 12K."""
    if value >= 10_000:
        return f"{value / 1000:.0f}K"
    if value >= 1000:
        return f"{value / 1000:.1f}".rstrip("0").rstrip(".") + "K"
    return f"{value:.0f}" if value == int(value) or value >= 100 else f"{value:.1f}".rstrip("0").rstrip(".")


__all__ = ["CATEGORY_COLORS", "OVERRUN_MODES", "PLAN_MODES", "PlanBar", "PlanCardAction", "PlanCardSpec",
           "PlanMeter", "PlanReminder", "PlanTile", "draw_plan_card", "plan_card_height"]
