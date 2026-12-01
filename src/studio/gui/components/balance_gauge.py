"""The balance gauge: a battery, whole Tripo credits and a CP gem on one line.

The HUD's second row, the plate under the viewport companion and the wallet's
runway pill draw the same gauge, so its level and colours always agree. The
battery's level and tone come from ``account/wallet_view.WalletView``: teal
when the credits last, amber when they run low, red when they are gone, a grey
full battery while the usage history is still learning and an empty grey
outline when nobody is signed in.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR

from slimgui import imgui

from ..app.themes import get_theme
from ..paint import draw_smooth_rect, draw_smooth_rect_filled

Point = tuple[float, float]

# Battery geometry in design pixels; the caller passes its own scale.
BATTERY_WIDTH = 22.0
BATTERY_HEIGHT = 12.0
_NUB_WIDTH = 2.6
_NUB_HEIGHT = 4.4
_BORDER = 1.5
_INSET = 1.6
_GAP = 6.0
_GEM = 12.0
_GEM_GAP = 2.0
# The CP gem: indigo, amber when CP runs low.
_GEM_COLOR = (143 / 255, 132 / 255, 255 / 255, 1.0)


@dataclass(frozen=True)
class GaugeSpec:
    """What one gauge shows; ``credits`` and ``cp`` are display text, ``off_text`` replaces both when signed out."""

    level: float | None
    tone: str
    credits: str = ""
    cp: str = ""
    cp_low: bool = False
    off_text: str = ""


def whole_credits(amount: Decimal | None) -> str:
    """Credits rounded down to whole numbers and grouped: 7782.8 reads 7,782."""
    if amount is None:
        return "--"
    return f"{int(amount.to_integral_value(rounding=ROUND_FLOOR)):,}"


def exact_credits(amount: Decimal | None) -> str:
    """Credits with grouped digits and up to two decimals, for hover cards: 7595.5 reads 7,595.5."""
    if amount is None:
        return "--"
    value = amount.quantize(Decimal("0.01"), rounding=ROUND_FLOOR)
    whole, _, fraction = format(value, "f").partition(".")
    fraction = fraction.rstrip("0")
    return f"{int(whole):,}" + (f".{fraction}" if fraction else "")


def short_cp(amount: Decimal | None) -> str:
    """CP without decimals from 10 up, one decimal below: 101.1953 reads 101 and 3.04 reads 3."""
    if amount is None:
        return "--"
    if amount >= 10:
        return f"{int(amount.to_integral_value(rounding=ROUND_FLOOR)):,}"
    value = amount.quantize(Decimal("0.1"), rounding=ROUND_FLOOR)
    return format(value, "f").rstrip("0").rstrip(".") or "0"


def tone_color(tone: str) -> tuple[float, float, float, float]:
    palette = get_theme().palette
    return {"ok": palette.success, "low": palette.warning, "critical": palette.danger}.get(
        tone, palette.text_disabled)


def draw_battery(dl: imgui.DrawList, left: float, middle: float, level: float | None, tone: str,
                 scale: float) -> float:
    """A battery whose left edge is ``left`` and vertical centre ``middle``; returns its right edge."""
    palette = get_theme().palette
    width, height = BATTERY_WIDTH * scale, BATTERY_HEIGHT * scale
    lo, hi = (left, middle - height * .5), (left + width, middle + height * .5)
    off = tone == "off"
    frame = palette.text_disabled if off else palette.text_muted if tone == "unknown" else (
        tone_color(tone) if tone == "critical" else palette.text)
    border = max(1.0, _BORDER * scale)
    draw_smooth_rect(dl, lo, hi, imgui.get_color_u32(frame), 3 * scale, border, target="controls")
    nub_h = _NUB_HEIGHT * scale
    dl.add_rect_filled((hi[0] + scale * .4, middle - nub_h * .5), (hi[0] + _NUB_WIDTH * scale, middle + nub_h * .5),
                       imgui.get_color_u32(frame), scale)
    inset = border + _INSET * scale * .5
    inner = width - 2 * inset
    if not off:
        fill = 1.0 if level is None else max(0.0, min(1.0, level))
        color = palette.text_muted if level is None else tone_color(tone)
        alpha = .55 if level is None else 1.0
        if fill > 0:
            # A sliver stays visible down to one percent, like a phone battery.
            right = lo[0] + inset + max(2 * scale, inner * fill)
            draw_smooth_rect_filled(dl, (lo[0] + inset, lo[1] + inset), (right, hi[1] - inset),
                                    imgui.get_color_u32((*color[:3], alpha)), 1.5 * scale, target="controls")
    return hi[0] + _NUB_WIDTH * scale


def draw_gem(dl: imgui.DrawList, left: float, middle: float, size: float, low: bool) -> float:
    """The Genesis CP gem; returns its right edge."""
    color = get_theme().palette.warning if low else _GEM_COLOR
    half = size * .5
    top, bottom = middle - half, middle + half
    points = ((left + half, top), (left + size, middle - half * .3), (left + half, bottom),
              (left, middle - half * .3))
    dl.add_convex_poly_filled(points, imgui.get_color_u32(color))
    return left + size


def _text_width(text: str, font, size: float) -> float:
    imgui.push_font(font, size)
    try:
        return float(imgui.calc_text_size(text)[0])
    finally:
        imgui.pop_font()


def _text(dl: imgui.DrawList, left: float, middle: float, text: str, color, font, size: float) -> float:
    imgui.push_font(font, size)
    try:
        width, height = imgui.calc_text_size(text)
        dl.add_text((left, middle - height * .5), imgui.get_color_u32(color), text)
        return left + width
    finally:
        imgui.pop_font()


def gauge_width(spec: GaugeSpec, font, size: float, scale: float) -> float:
    """The width ``draw_balance_gauge`` takes, for centering it on a plate."""
    width = (BATTERY_WIDTH + _NUB_WIDTH + _GAP) * scale
    if spec.tone == "off" or not spec.credits:
        return width + _text_width(spec.off_text, font, size)
    width += _text_width(spec.credits, font, size)
    if spec.cp:
        width += (_GAP + 2 + _GEM + _GEM_GAP) * scale + _text_width(spec.cp, font, size)
    return width


def draw_balance_gauge(dl: imgui.DrawList, left: float, middle: float, spec: GaugeSpec, *, font, size: float,
                       scale: float) -> float:
    """Draw the gauge from ``left`` on the line through ``middle``; returns where it ends."""
    palette = get_theme().palette
    x = draw_battery(dl, left, middle, spec.level, spec.tone, scale) + _GAP * scale
    if spec.tone == "off" or not spec.credits:
        return _text(dl, x, middle, spec.off_text, palette.text_muted, font, size)
    x = _text(dl, x, middle, spec.credits, palette.text, font, size)
    if spec.cp:
        x = draw_gem(dl, x + (_GAP + 2) * scale, middle, _GEM * scale, spec.cp_low) + _GEM_GAP * scale
        x = _text(dl, x, middle, spec.cp, palette.warning if spec.cp_low else (217 / 255, 213 / 255, 1.0, 1.0),
                  font, size)
    return x


__all__ = ["BATTERY_HEIGHT", "BATTERY_WIDTH", "GaugeSpec", "draw_balance_gauge", "draw_battery", "draw_gem",
           "exact_credits", "gauge_width", "short_cp", "tone_color", "whole_credits"]
