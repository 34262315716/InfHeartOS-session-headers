"""Server cards: pick 国服 / 国际服 like a game server, with signal bars and the account on each.

The owner (the account center) passes immutable ``ServerCardsState`` each
frame and handles the returned ``ServerCardsAction``: choosing a card while
signed in asks for confirmation first, because each server has its own account
and wallet. Measuring only times the routes and recommends one; it never
switches. Explanations (which network a server suits, where its accounts are
registered) live in the card's hover card, so each card keeps one line per fact.
"""
from __future__ import annotations

from dataclasses import dataclass

from slimgui import imgui

from ....i18n import _T
from ..paint import draw_smooth_rect, draw_smooth_rect_filled
from ..role_text import RoleFonts, draw_role_text, role_text_width
from ..scene_surfaces import scene_button, scene_button_width, surface_visuals
from ..typography import CARD_TITLE, LABEL, NOTE, STRONG_NOTE
from ..widgets import mouse_hovering_rect

Point = tuple[float, float]
Rect = tuple[Point, Point]

# Design pixels.
CARD_HEIGHT = 150.0
_PAD = 16.0
_GAP = 14.0
_RADIUS = 14.0
_EMBLEM = 44.0
_STACK_BELOW = 560.0
_CONFIRM_HEIGHT = 112.0
_BUTTON_HEIGHT = 38.0
# Latency bands, in milliseconds.
_FAST, _GOOD, _SLOW = 100.0, 250.0, 600.0
_EMBLEM_COLORS = {"cn": ((224, 71, 61), (143, 29, 34)), "ov": ((59, 130, 246), (30, 58, 138))}


@dataclass(frozen=True)
class ServerCard:
    key: str  # "cn" or "ov"
    name: str
    code: str  # the emblem's two letters
    site: str  # the website its accounts are registered on
    hint: str  # which network it suits, shown on hover
    latency_ms: float | None = None  # None: not measured yet, or unreachable when ``measured``
    measured: bool = False
    current: bool = False
    recommended: bool = False
    account_name: str = ""
    account_balance: str = ""  # display text, empty when unknown
    account_live: bool = False  # this session's own account, not a remembered one


@dataclass(frozen=True)
class ServerCardsState:
    cards: tuple[ServerCard, ...]
    signed_in: bool
    measuring: bool = False
    pending: str | None = None  # a card waiting for the switch confirmation
    other_tasks: int = 0  # tasks still finishing on the current server


@dataclass(frozen=True)
class ServerCardsAction:
    choose: str | None = None
    confirm: bool = False
    cancel: bool = False
    # The card under the pointer, for the owner's hover card (``hover_lines``).
    hovered: str | None = None
    hovered_rect: Rect | None = None


def hover_lines(card: ServerCard) -> tuple[str, tuple[str, ...]]:
    """The hover card of ``card``: its name and site, the network it suits and where accounts are registered."""
    return f"{card.name} · {card.site}", (card.hint,
                                           _T("Accounts registered on developers.{site}").format(site=card.site))


def signal(card: ServerCard, measuring: bool) -> tuple[int, str, str]:
    """Bars lit (0-4), the latency tone and its word."""
    if measuring and not card.measured:
        return 0, "unknown", _T("Measuring…")
    if not card.measured:
        return 0, "unknown", _T("Not measured")
    if card.latency_ms is None or card.latency_ms > _SLOW:
        return 1, "critical", _T("Unreachable")
    if card.latency_ms <= _FAST:
        return 4, "ok", _T("Excellent")
    if card.latency_ms <= _GOOD:
        return 3, "ok", _T("Good")
    return 2, "low", _T("Slow")


def _tone(tone: str):
    visuals = surface_visuals()
    return {"ok": visuals["success"], "low": visuals["warning"], "critical": visuals["danger"]}.get(
        tone, visuals["muted"])


def _rgb(value: tuple[int, int, int], alpha: float = 1.0) -> tuple[float, float, float, float]:
    return value[0] / 255, value[1] / 255, value[2] / 255, alpha


def draw_signal_bars(dl: imgui.DrawList, left: float, bottom: float, lit: int, tone: str, unit: float) -> float:
    """Four rising bars from ``left`` standing on ``bottom``; returns the right edge."""
    visuals = surface_visuals()
    on, off = imgui.get_color_u32(_tone(tone)), imgui.get_color_u32((*visuals["muted"][:3], .35))
    width, gap = 3.2 * unit, 1.8 * unit
    for index, height in enumerate((4.5, 7.0, 9.5, 12.0)):
        x = left + index * (width + gap)
        dl.add_rect_filled((x, bottom - height * unit), (x + width, bottom), on if index < lit else off, unit)
    return left + 4 * width + 3 * gap


def _emblem(dl: imgui.DrawList, lo: Point, key: str, code: str, fonts: RoleFonts, unit: float) -> None:
    top, bottom = _EMBLEM_COLORS.get(key, ((90, 90, 100), (50, 50, 60)))
    width, height = _EMBLEM * unit, _EMBLEM * 1.09 * unit
    cx, cy = lo[0] + width * .5, lo[1] + height * .5
    points = [(cx, lo[1]), (lo[0] + width, lo[1] + height * .23), (lo[0] + width, lo[1] + height * .77),
              (cx, lo[1] + height), (lo[0], lo[1] + height * .77), (lo[0], lo[1] + height * .23)]
    dl.add_convex_poly_filled(points, imgui.get_color_u32(_rgb(bottom)))
    inner = [(cx + (x - cx) * .86, cy + (y - cy) * .86 - 1.5 * unit) for x, y in points]
    dl.add_convex_poly_filled(inner, imgui.get_color_u32(_rgb(top)))
    dl.add_polyline(points, imgui.get_color_u32((1, 1, 1, .35)), imgui.DrawFlags.CLOSED, max(1.0, unit))
    draw_role_text(dl, (lo[0], lo[1]), (lo[0] + width, lo[1] + height), code, (1, 1, 1, 1), fonts,
                   STRONG_NOTE, unit, align=(.5, .5))


def _badge(dl: imgui.DrawList, left: float, middle: float, text: str, fill, edge, ink, fonts: RoleFonts,
           unit: float) -> float:
    width = role_text_width(text, fonts, STRONG_NOTE, unit) + 16 * unit
    lo, hi = (left, middle - 12 * unit), (left + width, middle + 12 * unit)
    draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(fill), 12 * unit, target="controls")
    if edge is not None:
        draw_smooth_rect(dl, lo, hi, imgui.get_color_u32(edge), 12 * unit, max(1.0, unit), target="controls")
    draw_role_text(dl, lo, hi, text, ink, fonts, STRONG_NOTE, unit, align=(.5, .5))
    return hi[0]


def _card(ident: str, card: ServerCard, state: ServerCardsState, lo: Point, hi: Point, fonts: RoleFonts,
          unit: float) -> tuple[bool, bool]:
    visuals = surface_visuals()
    dl = imgui.get_window_draw_list()
    imgui.set_cursor_screen_pos(lo)
    clicked = imgui.invisible_button(ident, (max(1.0, hi[0] - lo[0]), max(1.0, hi[1] - lo[1])))
    hovered = imgui.is_item_hovered()
    pending = state.pending == card.key
    fill = visuals["hovered"] if hovered and not card.current else visuals["inner"]
    draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(fill), _RADIUS * unit, target="surfaces")
    edge = visuals["accent"] if card.current or pending else visuals["border"]
    draw_smooth_rect(dl, lo, hi, imgui.get_color_u32((*edge[:3], .55 if pending else 1.0)), _RADIUS * unit,
                     max(1.0, (2.0 if card.current else 1.5) * unit), target="surfaces")
    left, right = lo[0] + _PAD * unit, hi[0] - _PAD * unit
    top = lo[1] + _PAD * unit
    _emblem(dl, (left, top), card.key, card.code, fonts, unit)
    text_left = left + (_EMBLEM + 12) * unit
    name_mid = top + 14 * unit
    name_w = role_text_width(card.name, fonts, CARD_TITLE, unit)
    draw_role_text(dl, (text_left, name_mid - 16 * unit), (min(right, text_left + name_w + 1), name_mid + 16 * unit),
                   card.name, visuals["text"], fonts, CARD_TITLE, unit)
    x = text_left + name_w + 10 * unit
    if card.current and x < right:
        x = _badge(dl, x, name_mid, _T("Current"), visuals["accent"], None, (1, 1, 1, 1), fonts, unit) + 6 * unit
    if card.recommended and x < right:
        _badge(dl, x, name_mid, _T("Recommended"), (*visuals["success"][:3], .14), (*visuals["success"][:3], .5),
               visuals["success"], fonts, unit)
    site_mid = name_mid + 26 * unit
    draw_role_text(dl, (text_left, site_mid - 11 * unit), (right, site_mid + 11 * unit),
                   _T("{site} account").format(site=card.site), visuals["muted"], fonts, NOTE, unit)
    ping_mid = top + (_EMBLEM * 1.09 + 22) * unit
    lit, tone, word = signal(card, state.measuring)
    x = draw_signal_bars(dl, left, ping_mid + 6 * unit, lit, tone, unit) + 8 * unit
    if card.measured and card.latency_ms is not None:
        ms = f"{round(card.latency_ms)} ms"
        ms_w = role_text_width(ms, fonts, STRONG_NOTE, unit)
        draw_role_text(dl, (x, ping_mid - 11 * unit), (x + ms_w + 1, ping_mid + 11 * unit), ms, visuals["text"],
                       fonts, STRONG_NOTE, unit)
        x += ms_w + 8 * unit
    draw_role_text(dl, (x, ping_mid - 11 * unit), (right, ping_mid + 11 * unit), word, _tone(tone), fonts,
                   NOTE, unit)
    account_mid = ping_mid + 28 * unit
    if card.account_name:
        if card.account_balance:
            text = (_T("{name} · {balance}") if card.account_live else _T("{name} · last seen {balance}")).format(
                name=card.account_name, balance=card.account_balance)
        else:
            text = card.account_name
        color = visuals["text"]
    else:
        text = _T("Not signed in") if state.signed_in or card.current else _T("Sign in with a {site} account").format(
            site=card.site)
        color = visuals["muted"]
    draw_role_text(dl, (left, account_mid - 11 * unit), (right, account_mid + 11 * unit), text, color, fonts,
                   NOTE, unit)
    return clicked and not card.current, hovered and mouse_hovering_rect(lo, hi)


def server_cards_height(state: ServerCardsState, width: float, unit: float) -> float:
    stacked = width < _STACK_BELOW * unit
    rows = len(state.cards) if stacked else 1
    height = rows * CARD_HEIGHT * unit + (rows - 1) * _GAP * unit
    if state.pending and state.signed_in:
        height += (_GAP + _CONFIRM_HEIGHT) * unit
    if state.other_tasks:
        height += 30 * unit
    return height


def draw_server_cards(ident: str, state: ServerCardsState, *, origin: Point, width: float, unit: float,
                      fonts: RoleFonts) -> ServerCardsAction:
    """The cards from ``origin``, then the confirmation and the running-tasks note; the owner reserves the height."""
    stacked = width < _STACK_BELOW * unit
    count = max(1, len(state.cards))
    card_w = width if stacked else (width - (count - 1) * _GAP * unit) / count
    choose = hovered = None
    hovered_rect: Rect | None = None
    for index, card in enumerate(state.cards):
        x = origin[0] + (0 if stacked else index * (card_w + _GAP * unit))
        y = origin[1] + (index * (CARD_HEIGHT + _GAP) * unit if stacked else 0)
        rect = ((x, y), (x + card_w, y + CARD_HEIGHT * unit))
        clicked, over = _card(f"{ident}:{card.key}", card, state, rect[0], rect[1], fonts, unit)
        if clicked:
            choose = card.key
        if over:
            hovered, hovered_rect = card.key, rect
    rows = count if stacked else 1
    y = origin[1] + rows * CARD_HEIGHT * unit + (rows - 1) * _GAP * unit
    confirm = cancel = False
    if state.pending and state.signed_in:
        target = next((card for card in state.cards if card.key == state.pending), None)
        if target is not None:
            confirm, cancel = _confirm(ident, target, state, (origin[0], y + _GAP * unit), width, fonts, unit)
            y += (_GAP + _CONFIRM_HEIGHT) * unit
    if state.other_tasks:
        dl = imgui.get_window_draw_list()
        draw_role_text(dl, (origin[0], y + 4 * unit), (origin[0] + width, y + 30 * unit),
                       _T("Tasks continuing in the other region: {count}").format(count=state.other_tasks),
                       surface_visuals()["muted"], fonts, NOTE, unit)
    return ServerCardsAction(choose=choose, confirm=confirm, cancel=cancel, hovered=hovered,
                             hovered_rect=hovered_rect)


def _confirm(ident: str, card: ServerCard, state: ServerCardsState, lo: Point, width: float, fonts: RoleFonts,
             unit: float) -> tuple[bool, bool]:
    visuals = surface_visuals()
    dl = imgui.get_window_draw_list()
    hi = (lo[0] + width, lo[1] + _CONFIRM_HEIGHT * unit)
    draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(visuals["accent_soft"]), 12 * unit, target="surfaces")
    draw_smooth_rect(dl, lo, hi, imgui.get_color_u32(visuals["accent"]), 12 * unit, max(1.0, 1.5 * unit),
                     target="surfaces")
    left, right = lo[0] + _PAD * unit, hi[0] - _PAD * unit
    draw_role_text(dl, (left, lo[1] + 10 * unit), (right, lo[1] + 36 * unit),
                   _T("Switch to {name}?").format(name=card.name), visuals["text"], fonts, STRONG_NOTE, unit)
    detail = _T("New tasks use the {site} account; running tasks finish on the current server").format(site=card.site)
    draw_role_text(dl, (left, lo[1] + 36 * unit), (right, lo[1] + 60 * unit), detail, visuals["muted"], fonts,
                   NOTE, unit)
    switch_label, cancel_label = _T("Switch server"), _T("Cancel")
    y = hi[1] - (_BUTTON_HEIGHT + 10) * unit
    switch_w = scene_button_width(switch_label, unit=unit, label_size=LABEL.px)
    imgui.set_cursor_screen_pos((left, y))
    confirm = scene_button(f"{ident}:confirm", switch_label, size=(switch_w, _BUTTON_HEIGHT * unit), unit=unit,
                           selected=True, label_size=LABEL.px)
    cancel_w = scene_button_width(cancel_label, unit=unit, label_size=LABEL.px)
    imgui.set_cursor_screen_pos((left + switch_w + 8 * unit, y))
    cancel = scene_button(f"{ident}:cancel", cancel_label, size=(cancel_w, _BUTTON_HEIGHT * unit), unit=unit,
                          kind="row", label_size=LABEL.px)
    return confirm, cancel


__all__ = ["CARD_HEIGHT", "ServerCard", "ServerCardsAction", "ServerCardsState", "draw_server_cards",
           "draw_signal_bars", "hover_lines", "server_cards_height", "signal"]
