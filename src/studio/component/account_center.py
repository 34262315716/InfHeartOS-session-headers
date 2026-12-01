"""Account-center content for the unified Studio settings surface."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal

from slimgui import imgui

from ..account import Account
from ..account.genesis_cp import EXCHANGE_PACKS, exchange_quote, format_genesis_cp
from ..account.tripo_status import OUTCOME_MESSAGES, TripoAccountView, format_credits
from ..account.usage_ledger import UsageLedger, UsagePlan, local_day
from ..account.wallet_view import WalletView, default_exchange_pack
from ..config import release_features
from ..gui.app.themes import get_theme
from ..gui.app.style_scopes import push_button_style
from ..gui.app.themes.scheme import state
from ..gui.paint import (
    STATIC_STATE,
    BoxStyle,
    WidgetState,
    draw_centered_icon,
    draw_ellipsized_text,
    draw_nested_box,
    draw_smooth_rect,
    paint_box,
    stroke_layers,
)
from ..gui.texture import TexturePool
from ..gui.credit_refresh import draw_credit_refresh_button
from ..gui.components.balance_gauge import draw_battery, draw_gem
from ..gui.components.floating_panel import PanelMenuItem, draw_panel_menu
from ..gui.components.server_cards import (ServerCard, ServerCardsState, draw_server_cards, draw_signal_bars,
                                           hover_lines as server_hover_lines, server_cards_height,
                                           signal as server_signal)
from ..gui.components.usage_plan_card import (PlanBar, PlanCardAction, PlanCardSpec, PlanMeter, PlanReminder,
                                              PlanTile, draw_plan_card, plan_card_height)
from ..gui.display_scale import ui_unit
from ..gui.role_text import RoleFonts, draw_role_text, push_role, role_fonts, role_text_size, role_text_width
from ..gui.scene_surfaces import surface_visuals
from ..gui.tooltip import draw_text_tooltip
from ..gui.typography import (CP_AMOUNT, CP_FRACTION, LABEL, NOTE, PACK_TITLE, SECTION_TITLE, STRONG_NOTE,
                              WALLET_AMOUNT, WALLET_FRACTION, TextRole)
from ..gui.widgets import CustomWidgets, mouse_hovering_rect
from ...i18n import _T
from ...utils import get_pref
from .user_status_bar import UserStatusBar, user_account_display
from .local_profile_editor import LocalProfileEditor
from .vip_membership import VipMembershipDialog
from .vip_purchase import VipPurchaseDialog

if TYPE_CHECKING:
    from ..panels.app import AIStudio


_ASSET_ROOT = Path(__file__).resolve().parents[3] / "assets" / "icons" / "studio"
_RENDER_IMAGE = _ASSET_ROOT / "illustrations" / "settings" / "account" / "scene_render.jpg"
_CLAY_IMAGE = _ASSET_ROOT / "illustrations" / "settings" / "account" / "scene_clay.jpg"
_LOGIN_ICON = _ASSET_ROOT / "account" / "login.png"

_CARD_BG = (38 / 255, 37 / 255, 37 / 255, 1.0)
_CARD_BORDER = (48 / 255, 48 / 255, 48 / 255, 1.0)
_PANEL_BG = (24 / 255, 24 / 255, 24 / 255, 1.0)
_TEXT = (229 / 255, 229 / 255, 229 / 255, 1.0)
_WHITE = (1.0, 1.0, 1.0, 1.0)
_MUTED = (166 / 255, 166 / 255, 166 / 255, 1.0)
_DISABLED = (128 / 255, 128 / 255, 128 / 255, 1.0)
_REFERENCE_OUTER = (24 / 255, 24 / 255, 24 / 255, 1.0)
_REFERENCE_MIDDLE = (48 / 255, 48 / 255, 48 / 255, 1.0)
_REFERENCE_INNER = (0.0, 0.0, 0.0, 1.0)
_LOGIN_BUTTON_FILL = state(
    (1.0, 141 / 255, 26 / 255, 1.0),
    (1.0, 157 / 255, 51 / 255, 1.0),
    (232 / 255, 117 / 255, 9 / 255, 1.0),
    (76 / 255, 64 / 255, 54 / 255, 1.0),
)
# The SVG uses a 20% white inner overlay. These are its precomposited colors
# for each fill state, which keeps the result stable across render backends.
_LOGIN_BUTTON_BORDER = state(
    (1.0, 164 / 255, 72 / 255, 1.0),
    (1.0, 177 / 255, 92 / 255, 1.0),
    (237 / 255, 145 / 255, 58 / 255, 1.0),
    (112 / 255, 102 / 255, 94 / 255, 1.0),
)
_LOGOUT_HOVER = (212 / 255, 48 / 255, 48 / 255, 1.0)
_SOURCE_ASPECT = 1152.0 / 1728.0
_REFRESH_BUTTON = "##AccountRefreshCredits"
# How long the armed "Confirm reset" state of the LLM key button waits for the second click.
_LLM_RESET_CONFIRM_SECONDS = 6.0
# Kept for compatibility with smoke hosts that reset this field.  Exchange
# selection is now explicit and has no timeout: the user confirms or cancels
# from a dedicated action row below the options.
_EXCHANGE_CONFIRM_SECONDS = 6.0
# Label layout of ``_draw_action_button`` in design units; ``_action_button_fit_width`` measures with the same values.
_ACTION_PADDING = 10.0
_ACTION_ICON_GAP = 10.0
_ACTION_ICON = 24.0
_ACTION_ICON_HEIGHT_RATIO = 0.46
# The page's sections, in settings units (0.6 design px each).
_SECTION_HEADING_H = 52.0
_IDENTITY_H = 136.0
_IDENTITY_BUTTON_H = 60.0
# Measuring the servers again when the page opens waits this long after the last measurement.
_MEASURE_AGAIN_SECONDS = 300.0
_SCROLL_FRAMES = 3
# Balance wallet geometry: the Tripo tier above the Genesis CP tier and its exchange.
_WALLET_PAD_X = 30.0
_WALLET_PAD_Y = 27.0
_WALLET_ICON = 67.0
_WALLET_ICON_GAP = 30.0
_WALLET_GEM = 50.0
_WALLET_LABEL_H = 38.0
_WALLET_AMOUNT_H = 100.0
_WALLET_CP_AMOUNT_H = 66.0
_WALLET_USAGE_H = 34.0
_WALLET_PILL_H = 50.0
_WALLET_PILL_PAD = 20.0
_WALLET_BUTTON_H = 67.0
_WALLET_COLUMN_GAP = 17.0
_WALLET_GAP = 20.0
_WALLET_PACK_W = 160.0
_WALLET_PACK_H = 90.0
_WALLET_PACK_GAP = 14.0
_WALLET_EXCHANGE_MIN_W = 190.0
_WALLET_CP_LEFT_MIN = 330.0
_WALLET_STACK_BELOW = 1000.0
_WALLET_DIVIDER = (62 / 255, 62 / 255, 62 / 255, 1.0)
_WALLET_BAR_BG = (31 / 255, 31 / 255, 31 / 255, 1.0)
_WALLET_PILL_FILL = (28 / 255, 28 / 255, 28 / 255, 1.0)
_WALLET_FAINT = (128 / 255, 130 / 255, 133 / 255, 1.0)
_WALLET_ATTENTION = (216 / 255, 166 / 255, 87 / 255, 1.0)
_WALLET_ATTENTION_FILL = (36 / 255, 29 / 255, 18 / 255, 1.0)
_WALLET_ATTENTION_EDGE = (74 / 255, 60 / 255, 36 / 255, 1.0)
_WALLET_COIN_FILL = (43 / 255, 39 / 255, 22 / 255, 1.0)
_WALLET_COIN_EDGE = (90 / 255, 77 / 255, 28 / 255, 1.0)
_WALLET_CLEAR = (0.0, 0.0, 0.0, 0.0)
# The servers, as players know them; names and hints are message ids.
SERVER_NAMES = {"cn": "China server", "ov": "Global server"}
SERVER_CODES = {"cn": "CN", "ov": "GL"}
SERVER_SITES = {"cn": "tripo3d.com", "ov": "tripo3d.ai"}
SERVER_HINTS = {"cn": "Suits networks in mainland China", "ov": "Suits networks outside mainland China"}
# A plan's starting budget when the user first picks a period.
_DEFAULT_BUDGETS = {"none": 0, "day": 300, "week": 1500, "month": 6000}
_CATEGORY_LABELS = (("model", "3D models"), ("image", "Images"), ("video", "Videos"),
                    ("exchange", "CP exchanges"), ("other", "Other"))

Color = tuple[float, float, float, float]


@dataclass(frozen=True)
class _TripoButton:
    """One right-aligned control of the Tripo card."""

    label_id: str
    label: str
    icon: str | None
    width: float  # minimum; a longer label (e.g. after translation) widens the button
    disabled: bool = False
    hover_fill: Color | None = None


@dataclass(frozen=True)
class AccountSnapshot:
    """Shared account presentation, including the established rank/XP defaults."""

    logged_in: bool
    waiting_for_login: bool
    nickname: str
    tier: str
    level: int
    current_xp: int
    next_xp: int
    credits: int
    services_connected: bool
    balance_text: str = ""  # up to two decimals from the Tripo wallet; empty while unknown
    genesis_cp_text: str = ""  # up to four decimals from ``/v1/auth/state``; empty while unknown
    exchange_busy: bool = False  # a genesis_cp exchange is in flight

    @classmethod
    def from_state(cls, state) -> "AccountSnapshot":
        return cls(
            logged_in=_state_bool(state, "is_logged_in", "logged_in"),
            waiting_for_login=_state_bool(
                state,
                "is_waiting_for_login",
                "waiting_for_login",
            ),
            nickname=str(getattr(state, "nickname", "") or ""),
            tier=str(getattr(state, "account_tier", "") or ""),
            level=max(1, int(getattr(state, "account_level", 10) or 1)),
            current_xp=max(
                0,
                int(getattr(state, "account_current_xp", 126) or 0),
            ),
            next_xp=max(
                1,
                int(getattr(state, "account_next_xp", 3553) or 1),
            ),
            credits=max(0, int(getattr(state, "credits", 0) or 0)),
            services_connected=bool(getattr(state, "services_connected", False)),
            balance_text=_balance_text(state),
            genesis_cp_text=_genesis_cp_text(state),
            exchange_busy=bool(getattr(state, "exchange_busy", False)),
        )

    @classmethod
    def from_app(cls, app: "AIStudio") -> "AccountSnapshot":
        state = app.state
        display = user_account_display(app)
        return cls(
            logged_in=_state_bool(state, "is_logged_in", "logged_in"),
            waiting_for_login=_state_bool(
                state,
                "is_waiting_for_login",
                "waiting_for_login",
            ),
            nickname=display.nickname,
            tier=display.tier,
            level=display.level,
            current_xp=int(display.current_xp),
            next_xp=int(display.next_xp),
            credits=max(0, int(getattr(state, "credits", 0) or 0)),
            services_connected=bool(getattr(state, "services_connected", False)),
            balance_text=_balance_text(state),
            genesis_cp_text=_genesis_cp_text(state),
            exchange_busy=bool(getattr(state, "exchange_busy", False)),
        )


def _balance_text(state) -> str:
    """The Tripo wallet with two decimals; smoke hosts without a wallet show nothing."""
    balance = getattr(state, "tripo_balance", None)
    if balance is None:
        return ""
    return format_credits(balance.available_credits)


def _genesis_cp_text(state) -> str:
    """The genesis_cp balance with up to four decimals; unknown (or a smoke host) shows nothing."""
    amount = getattr(state, "genesis_cp", None)
    if not isinstance(amount, Decimal):
        return ""
    return format_genesis_cp(amount)


def _parse_exchange_amount(value: str) -> Decimal | None:
    """Parse a displayed wallet amount without letting malformed state break the UI."""
    if not value:
        return None
    try:
        amount = Decimal(value)
    except (ArithmeticError, ValueError):
        return None
    return amount if amount.is_finite() else None


def _state_bool(state, method_name: str, attr_name: str) -> bool:
    method = getattr(state, method_name, None)
    if callable(method):
        try:
            return bool(method())
        except (AttributeError, RuntimeError, TypeError):
            pass
    return bool(getattr(state, attr_name, False))


class AccountCenter:
    """Interactive signed-out and signed-in account settings views."""

    def __init__(self, app: "AIStudio") -> None:
        self.app = app
        self._comparison_split = 0.0
        self.profile_editor = LocalProfileEditor(app)
        self.vip_membership = VipMembershipDialog()
        self.vip_purchase = VipPurchaseDialog()
        self._region_tasks_checked_at = 0.0
        self._other_region_tasks = 0
        # Rotating the LLM key invalidates the old one at once: the ⋯ menu asks twice.
        self._llm_reset_armed_until = 0.0
        # The pack the user picked; 0 follows the default (the remembered pack, else 50).
        # The old field name is retained because a few external smoke hosts reset it.
        self._exchange_armed_pack = 0
        self._exchange_armed_until = 0.0
        # The local profile editor opens from Edit profile under the identity strip.
        self._profile_open = False
        # A server the user chose while signed in, waiting for the switch confirmation.
        self._server_pending: str | None = None
        # The page times both servers once each time the settings window opens.
        self._measure_on_show = True
        # Scrolling to a section ("wallet", "plan", "servers") on the next frame.
        self._scroll_request: str | None = None
        self._scroll_frames = 0
        self._scroll_target: float | None = None
        self._section_tops: dict[str, float] = {}
        self.layout_rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}

    def reset_comparison_session(self) -> None:
        """Restore the comparison to its default for a newly opened window."""
        self._comparison_split = 0.0
        self._measure_on_show = True
        self._server_pending = None

    def request_section(self, section: str) -> None:
        """Scroll the account page to ``section`` ("wallet", "plan" or "servers") when it is next drawn.

        The request holds for a few frames: content that just appeared (the switch confirmation) reaches the
        scroll range a frame or two later.
        """
        self._scroll_request = section
        self._scroll_frames = _SCROLL_FRAMES

    def preselect_exchange(self, pack: int) -> None:
        """Select ``pack`` for the next exchange; nothing is spent until Exchange is pressed."""
        self._exchange_armed_pack = pack
        self._exchange_armed_until = 0.0

    def take_scroll_target(self) -> float | None:
        """The screen y the settings content should scroll to, once."""
        target, self._scroll_target = self._scroll_target, None
        return target

    @property
    def snapshot(self) -> AccountSnapshot:
        return AccountSnapshot.from_app(self.app)

    def draw(self, unit: Callable[[float], float]) -> None:
        snapshot = self.snapshot
        # The outer settings body owns vertical scrolling. Keep enough content
        # width for account operations, with horizontal access in small hosts.
        minimum_width = self._profile_row_width(unit) if snapshot.logged_in else unit(260)
        width = max(minimum_width, imgui.get_content_region_avail()[0])
        imgui.set_next_window_content_size((width, 0.0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        # Its horizontal scrollbar leaves it a few pixels of vertical range; the wheel must pass to the settings body.
        shown = imgui.begin_child(
            "##AccountContentViewport", (0.0, 0.0),
            imgui.ChildFlags.AUTO_RESIZE_Y | imgui.ChildFlags.ALWAYS_AUTO_RESIZE,
            imgui.WindowFlags.HORIZONTAL_SCROLLBAR | imgui.WindowFlags.NO_BACKGROUND
            | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE,
        )
        try:
            if shown:
                self._draw_content(unit, snapshot)
        finally:
            imgui.end_child()
            imgui.pop_style_var()
        if release_features.PRO_MEMBERSHIP_UI_ENABLED:
            self.vip_membership.draw(self.app)
            self.vip_purchase.draw(self.app)

    def _draw_content(self, unit: Callable[[float], float], snapshot: AccountSnapshot) -> None:
        self._section_tops.clear()
        self.layout_rects.clear()
        imgui.dummy((0.0, unit(10)))
        self._draw_page_heading(unit)
        if snapshot.logged_in:
            self._draw_signed_in(unit, snapshot)
        else:
            self.profile_editor._profile_key = ""
            self.profile_editor._nickname = ""
            self.profile_editor._message = ""
            self.profile_editor.control_rects.clear()
            self._profile_open = False
            if self._draw_servers(unit, signed_in=False):
                snapshot = AccountSnapshot.from_app(self.app)
            imgui.dummy((0.0, unit(20)))
            self._draw_signed_out(unit, snapshot)
        request = self._scroll_request
        if request is not None and request in self._section_tops:
            self._scroll_target = self._section_tops[request]
            self._scroll_frames -= 1
            if self._scroll_frames <= 0:
                self._scroll_request = None

    def _font_unit(self) -> float:
        """Raw ImGui units per design pixel, for type roles and design-pixel components."""
        return ui_unit(self.app.screen_scale)

    def _fonts(self) -> RoleFonts:
        return role_fonts(self.app.font_manager)

    def _role_text(self, lo, hi, text: str, color, role: TextRole, align=(0.0, 0.5)) -> bool:
        return draw_role_text(imgui.get_window_draw_list(), lo, hi, text, color, self._fonts(), role,
                              self._font_unit(), align=align)

    def _role_width(self, text: str, role: TextRole) -> float:
        return role_text_width(text, self._fonts(), role, self._font_unit())

    def _section_heading(self, unit: Callable[[float], float], name: str, title: str,
                         note: str = "") -> tuple[float, float, float]:
        """A section title row with an optional muted note after it; returns its left, top and right."""
        origin = imgui.get_cursor_screen_pos()
        width = max(1.0, imgui.get_content_region_avail()[0])
        self._section_tops[name] = origin[1]
        height = unit(_SECTION_HEADING_H)
        title_w = self._role_width(title, SECTION_TITLE)
        self._role_text(origin, (origin[0] + min(width, title_w + 1.0), origin[1] + height), title, _TEXT,
                        SECTION_TITLE)
        if note:
            note_left = origin[0] + title_w + unit(20)
            self._role_text((note_left, origin[1]), (origin[0] + width, origin[1] + height), note, _MUTED, NOTE)
        imgui.dummy((width, height))
        return origin[0], origin[1], origin[0] + width

    # ------------------------------------------------------------------ servers

    def _server_cards_state(self, signed_in: bool) -> ServerCardsState | None:
        account = self.app.state
        if not isinstance(account, Account):
            return None
        now = time.monotonic()
        if now - self._region_tasks_checked_at >= .5:
            self._region_tasks_checked_at = now
            self._other_region_tasks = sum(
                1 for task in account.task_history.find_needs_sync_tasks()
                if task.scope is not None and task.scope.region != account.tripo_region
            )
        timings = account.region_timings
        recommended = account.recommended_region
        current = account.tripo_region
        cards = []
        for key in ("cn", "ov"):
            timing = timings.get(key)
            name, credits = account.remembered_region_account(key)
            cards.append(ServerCard(
                key=key, name=_T(SERVER_NAMES[key]), code=SERVER_CODES[key], site=SERVER_SITES[key],
                hint=_T(SERVER_HINTS[key]),
                latency_ms=timing.seconds * 1000.0 if timing is not None and timing.seconds is not None else None,
                measured=timing is not None, current=key == current, recommended=key == recommended,
                account_name=name,
                account_balance=(_T("{credits} credits").format(credits=self.grouped_credits(credits))
                                 if credits is not None else ""),
                account_live=key == current,
            ))
        pending = self._server_pending if signed_in else None
        return ServerCardsState(tuple(cards), signed_in, account.region_measuring, pending, self._other_region_tasks)

    def _draw_servers(self, unit: Callable[[float], float], *, signed_in: bool) -> bool:
        """The server cards; returns whether the server was switched this frame."""
        state = self._server_cards_state(signed_in)
        if state is None:
            return False
        account = self.app.state
        if self._measure_on_show and not state.measuring:
            self._measure_on_show = False
            if time.monotonic() - account.region_measured_at > _MEASURE_AGAIN_SECONDS or not account.region_measured_at:
                account.measure_regions()
        left, top, right = self._section_heading(unit, "servers", _T("Server"))
        height = unit(_SECTION_HEADING_H)
        button_label = _T("Measure again")
        button_h = unit(52)
        button_w = max(unit(120), self._action_button_fit_width(button_label, "account/refresh", button_h, unit))
        button_lo = (right - button_w, top + (height - button_h) * .5)
        if self._draw_action_button("##AccountServersMeasure", button_lo, (right, button_lo[1] + button_h),
                                    button_label, "account/refresh", unit, disabled=state.measuring):
            account.measure_regions()
        recommended = next((card for card in state.cards if card.recommended), None)
        status = (_T("Measuring…") if state.measuring else
                  _T("Recommended: {name}").format(name=recommended.name) if recommended is not None else "")
        if status:
            status_w = self._role_width(status, NOTE)
            self._role_text((max(left, button_lo[0] - unit(16) - status_w), top),
                            (button_lo[0] - unit(16), top + height), status, _MUTED, NOTE, align=(1.0, .5))
        imgui.dummy((0.0, unit(10)))
        origin = imgui.get_cursor_screen_pos()
        width = max(1.0, imgui.get_content_region_avail()[0])
        px = self._font_unit()
        action = draw_server_cards("##AccountServers", state, origin=origin, width=width, unit=px,
                                   fonts=self._fonts())
        imgui.set_cursor_screen_pos(origin)
        imgui.dummy((width, server_cards_height(state, width, px)))
        if action.hovered is not None and action.hovered_rect is not None:
            card = next(card for card in state.cards if card.key == action.hovered)
            title, lines = server_hover_lines(card)
            draw_text_tooltip(self.app, title, lines, anchor=action.hovered_rect, hovered=True,
                              hover_key=f"account:server:{card.key}")
        if action.cancel:
            self._server_pending = None
        if action.choose is not None:
            if signed_in:
                # The confirmation strip appears under the cards: bring the section into view.
                self._server_pending = action.choose
                self.request_section("servers")
            else:
                self._switch_server(action.choose)
                return True
        if action.confirm and self._server_pending is not None:
            region, self._server_pending = self._server_pending, None
            self._switch_server(region)
            return True
        return False

    def _switch_server(self, region: str) -> None:
        self._exchange_armed_pack = 0
        self._llm_reset_armed_until = 0.0
        self._region_tasks_checked_at = 0.0
        self.app.state.switch_region(region)

    def _draw_page_heading(self, unit) -> None:
        self.app.font_manager.push_h1_font(max(18.0, unit(32)))
        imgui.push_text_wrap_pos(imgui.get_cursor_pos_x() + imgui.get_content_region_avail()[0])
        imgui.text(_T("Account Center"))
        imgui.pop_text_wrap_pos()
        self.app.font_manager.pop_font()
        description = _T("Account sign-in and management")
        self.app.font_manager.push_h4_font(max(11.0, unit(20)))
        imgui.push_text_wrap_pos(imgui.get_cursor_pos_x() + imgui.get_content_region_avail()[0])
        imgui.text_colored(_MUTED, description)
        imgui.pop_text_wrap_pos()
        self.app.font_manager.pop_font()
        imgui.dummy((0.0, unit(36)))

    def _begin_card(self, label: str, height: float, unit) -> bool:
        imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, unit(18))
        imgui.push_style_var(imgui.StyleVar.CHILD_BORDER_SIZE, max(1.0, unit(3)))
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        imgui.push_style_color(imgui.Col.CHILD_BG, _CARD_BG)
        imgui.push_style_color(imgui.Col.BORDER, _CARD_BORDER)
        child_flags = imgui.ChildFlags.BORDERS | imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING
        if height == 0.0:
            child_flags |= imgui.ChildFlags.AUTO_RESIZE_Y | imgui.ChildFlags.ALWAYS_AUTO_RESIZE
        return imgui.begin_child(
            label,
            (0.0, height),
            child_flags,
            imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE,
        )

    @staticmethod
    def _end_card() -> None:
        imgui.end_child()
        imgui.pop_style_color(2)
        imgui.pop_style_var(3)

    def _draw_signed_out(self, unit, snapshot: AccountSnapshot) -> None:
        if imgui.get_content_region_avail()[0] < unit(1250):
            self._draw_signed_out_compact(unit, snapshot)
            return
        card_h = unit(647)
        if self._begin_card("##AccountSignedOut", card_h, unit):
            origin = imgui.get_window_pos()
            width, height = imgui.get_window_size()
            image_min = (origin[0] + unit(22), origin[1] + unit(21))
            image_w = min(unit(509), max(unit(260), width * 0.42))
            image_max = (image_min[0] + image_w, origin[1] + height - unit(29))
            self._draw_model_comparison(image_min, image_max, unit)

            right_x = max(image_max[0] + unit(91), origin[0] + unit(660))
            right_max_x = origin[0] + width - unit(84)
            right_w = max(unit(250), right_max_x - right_x)
            dl = imgui.get_window_draw_list()

            eyebrow_y = origin[1] + unit(52)
            eyebrow_h = unit(46)
            eyebrow_max_x = min(right_x + right_w, right_x + unit(366))
            self._draw_reference_capsule(
                dl,
                (right_x, eyebrow_y),
                (eyebrow_max_x, eyebrow_y + eyebrow_h),
                unit,
            )
            eyebrow_icon_size = min(unit(24), eyebrow_h * 0.52)
            eyebrow_icon_min = (right_x + unit(14), eyebrow_y)
            eyebrow_icon_max = (
                eyebrow_icon_min[0] + eyebrow_icon_size,
                eyebrow_y + eyebrow_h,
            )
            draw_centered_icon(
                dl,
                eyebrow_icon_min,
                eyebrow_icon_max,
                "account/login",
                (eyebrow_icon_size, eyebrow_icon_size),
                _WHITE,
            )
            self._draw_fitted_text(
                dl,
                (eyebrow_icon_max[0] + unit(10), eyebrow_y),
                (eyebrow_max_x - unit(18), eyebrow_y + eyebrow_h),
                _T("Codename: Heart of Infinity"),
                get_theme().palette.text_muted,
                preferred_size=max(12.0, unit(24)),
                minimum_size=max(10.0, unit(16)),
                font_kind="h3",
                align=(0.0, 0.5),
            )

            title_gap = unit(30)
            heading_y = eyebrow_y + eyebrow_h + title_gap
            heading_h = unit(67)
            self._draw_fitted_text(
                dl,
                (right_x, heading_y),
                (right_x + right_w, heading_y + heading_h),
                _T("Create like playing a game"),
                get_theme().palette.text,
                preferred_size=max(18.0, unit(48)),
                minimum_size=max(12.0, unit(18)),
                font_kind="h1",
                max_lines=2,
            )

            bullet_y = heading_y + heading_h + title_gap
            for label in (
                "One-stop AI super framework from idea to delivery",
                "Agent teams perfectly integrated with Blender",
                "Leading generative services from around the world",
                "Automate repetitive work in batches",
                "Inspire and plan creative work",
            ):
                self._draw_reference_bullet(
                    right_x,
                    bullet_y,
                    right_w,
                    _T(label),
                    unit,
                )
                bullet_y += unit(47)

            # A sign-in uses the whole column; when its controls need rows of their own it grows upwards.
            view = self._tripo_login_view()
            button_max = (right_max_x, origin[1] + unit(610))
            left = button_max[0] - unit(556) if view is None else right_x
            button_min = (left, button_max[1] - self._login_slot_height(view, button_max[0] - left, unit))
            self._draw_login_button(unit, snapshot, view, button_min, button_max)
        self._end_card()

    def _draw_signed_out_compact(self, unit: Callable[[float], float], snapshot: AccountSnapshot) -> None:
        if self._begin_card("##AccountSignedOutCompact", 0.0, unit):
            pad = unit(22)
            imgui.set_cursor_pos((pad, pad))
            width = max(1.0, imgui.get_window_size()[0] - 2 * pad)
            for text, size, gap in (
                ("Codename: Heart of Infinity", 20, 12),
                ("Create like playing a game", 36, 20),
                ("One-stop AI super framework from idea to delivery", 20, 8),
                ("Agent teams perfectly integrated with Blender", 20, 8),
                ("Leading generative services from around the world", 20, 8),
                ("Automate repetitive work in batches", 20, 8),
                ("Inspire and plan creative work", 20, 20),
            ):
                imgui.set_cursor_pos_x(pad)
                self.app.font_manager.push_h3_font(unit(size))
                imgui.push_text_wrap_pos(pad + width)
                imgui.text(_T(text))
                imgui.pop_text_wrap_pos()
                self.app.font_manager.pop_font()
                imgui.dummy((0.0, unit(gap)))
            imgui.set_cursor_pos_x(pad)
            button_min = tuple(imgui.get_cursor_screen_pos())
            view = self._tripo_login_view()
            button_max = (button_min[0] + width, button_min[1] + self._login_slot_height(view, width, unit))
            self._draw_login_button(unit, snapshot, view, button_min, button_max)
            imgui.set_cursor_screen_pos((button_min[0], button_max[1] + unit(22)))
            image_min = tuple(imgui.get_cursor_screen_pos())
            image_max = (image_min[0] + width, image_min[1] + min(unit(260), width * .65))
            self._draw_model_comparison(image_min, image_max, unit)
            imgui.set_cursor_screen_pos((image_min[0], image_max[1]))
            imgui.dummy((width, pad))
        self._end_card()

    def _draw_login_button(
        self, unit: Callable[[float], float], snapshot: AccountSnapshot, view: TripoAccountView | None,
        button_min: tuple[float, float], button_max: tuple[float, float],
    ) -> None:
        """The Tripo device authorization is the login: a CTA at rest, code / countdown / controls while it runs."""
        if view is not None:
            self._draw_tripo_login(unit, view, button_min, button_max)
            return
        waiting = snapshot.waiting_for_login
        label = (_T("Waiting for sign-in") + "." * (int(imgui.get_time() / .45) % 4)
                 if waiting else _T("Sign In / Sign Up"))
        clicked = self._draw_action_button(
            "##AccountLogin", button_min, button_max, label, None, unit,
            disabled=waiting, login_cta=True,
        )
        if clicked and not waiting:
            login = getattr(self.app.state, "login", None)
            if callable(login):
                login()

    def _draw_model_comparison(self, pmin, pmax, unit) -> None:
        entry_cursor = imgui.get_cursor_screen_pos()
        imgui.set_cursor_screen_pos(pmin)
        CustomWidgets.invisible_button(
            "##AccountModelComparison",
            (max(1.0, pmax[0] - pmin[0]), max(1.0, pmax[1] - pmin[1])),
            sound_key="switch",
        )
        hovered = imgui.is_item_hovered()
        mouse_x = float(imgui.get_mouse_pos()[0]) if hovered else pmin[0]
        self._update_comparison_split(hovered, mouse_x, pmin[0], pmax[0])

        dl = imgui.get_window_draw_list()
        rounding = unit(16)
        render_tex = TexturePool.get_tex_id(str(_RENDER_IMAGE))
        clay_tex = TexturePool.get_tex_id(str(_CLAY_IMAGE))
        CustomWidgets.draw_fitted_image(
            dl,
            render_tex,
            pmin,
            pmax,
            _SOURCE_ASPECT,
            1.0,
            rounding,
            mode="FILL",
        )
        split = self._comparison_split
        if split > 0.001:
            split_x = pmin[0] + (pmax[0] - pmin[0]) * split
            imgui.push_clip_rect(pmin, (split_x, pmax[1]), True)
            CustomWidgets.draw_fitted_image(
                dl,
                clay_tex,
                pmin,
                pmax,
                _SOURCE_ASPECT,
                1.0,
                rounding,
                mode="FILL",
            )
            imgui.pop_clip_rect()
            line_col = _TEXT if hovered else _MUTED
            dl.add_line(
                (split_x, pmin[1] + unit(12)),
                (split_x, pmax[1] - unit(12)),
                imgui.get_color_u32(line_col),
                max(1.5, unit(3)),
            )
            center_y = (pmin[1] + pmax[1]) * 0.5
            dl.add_circle_filled(
                (split_x, center_y),
                unit(12),
                imgui.get_color_u32(_PANEL_BG),
                24,
            )
            dl.add_circle(
                (split_x, center_y),
                unit(12),
                imgui.get_color_u32(line_col),
                24,
                max(1.0, unit(2)),
            )
        draw_smooth_rect(
            dl,
            pmin,
            pmax,
            imgui.get_color_u32((1.0, 1.0, 1.0, 0.20)),
            rounding,
            max(1.0, unit(2)),
            target="surfaces",
        )
        imgui.set_cursor_screen_pos(entry_cursor)

    @staticmethod
    def comparison_split_for_x(mouse_x: float, left: float, right: float) -> float:
        """Map the full component width to 0..1, including both edges."""
        width = max(1.0, float(right) - float(left))
        return min(1.0, max(0.0, (float(mouse_x) - float(left)) / width))

    def _update_comparison_split(
        self,
        hovered: bool,
        mouse_x: float,
        left: float,
        right: float,
    ) -> float:
        if hovered:
            self._comparison_split = self.comparison_split_for_x(
                mouse_x,
                left,
                right,
            )
        else:
            self._comparison_split = 0.0
        return self._comparison_split

    def _draw_reference_bullet(
        self,
        x: float,
        y: float,
        width: float,
        label: str,
        unit,
    ) -> None:
        dl = imgui.get_window_draw_list()
        self.app.font_manager.push_h3_font(max(11.0, unit(20)))
        draw_ellipsized_text(
            dl,
            (x, y),
            (x + width, y + unit(30)),
            f"· {label}",
            _MUTED,
        )
        self.app.font_manager.pop_font()

    def _draw_reference_capsule(
        self,
        dl,
        pmin,
        pmax,
        unit,
        *,
        widget_state: WidgetState = STATIC_STATE,
        interactive: bool = False,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Draw the exact three-layer capsule geometry from the supplied SVG."""
        inner_fill = _REFERENCE_INNER
        if interactive:
            theme = get_theme()
            inner_fill = state(
                _REFERENCE_INNER,
                theme.controls.buttons.default.fill.hovered,
                theme.skins.navigation.image.fill.pressed,
                _CARD_BORDER,
            )
        return draw_nested_box(
            dl,
            pmin,
            pmax,
            (pmax[1] - pmin[1]) * 0.5,
            (
                (_REFERENCE_OUTER, max(1.0, unit(3))),
                (_REFERENCE_MIDDLE, max(1.0, unit(3))),
            ),
            inner_fill,
            widget_state,
            target="surfaces",
        )

    def _draw_fitted_text(
        self,
        dl,
        pmin,
        pmax,
        label: str,
        color,
        *,
        preferred_size: float,
        minimum_size: float,
        font_kind: str,
        align: tuple[float, float] = (0.0, 0.5),
        max_lines: int = 1,
    ) -> float:
        """Wrap then shrink translated display text against its real bounds."""
        push_font = getattr(self.app.font_manager, f"push_{font_kind}_font")
        available_w = max(1.0, pmax[0] - pmin[0])
        available_h = max(1.0, pmax[1] - pmin[1])
        preferred_size = max(float(minimum_size), float(preferred_size))
        push_font(preferred_size)
        full_size = imgui.calc_text_size(label)
        lines = [label]
        words = label.split()
        single_line_size = min(
            preferred_size,
            preferred_size * available_w / max(1.0, full_size[0]),
            preferred_size * available_h / max(1.0, full_size[1]),
        )
        if (
            max_lines > 1
            and len(words) > 1
            and single_line_size < minimum_size
        ):
            candidates = []
            for split_at in range(1, len(words)):
                candidate = (" ".join(words[:split_at]), " ".join(words[split_at:]))
                widths = tuple(imgui.calc_text_size(line)[0] for line in candidate)
                candidates.append((max(widths), abs(widths[0] - widths[1]), candidate))
            lines = list(min(candidates, key=lambda item: (item[0], item[1]))[2])
        measured_sizes = [imgui.calc_text_size(line) for line in lines]
        self.app.font_manager.pop_font()
        measured_w = max(1.0, *(size[0] for size in measured_sizes))
        measured_h = max(1.0, *(size[1] for size in measured_sizes)) * len(lines)
        fitted_size = max(
            float(minimum_size),
            min(
                preferred_size,
                preferred_size * available_w / measured_w,
                preferred_size * available_h / measured_h,
            ),
        )
        push_font(fitted_size)
        line_h = available_h / len(lines)
        for index, line in enumerate(lines):
            line_min = (pmin[0], pmin[1] + line_h * index)
            line_max = (pmax[0], line_min[1] + line_h)
            draw_ellipsized_text(dl, line_min, line_max, line, color, align=align)
        self.app.font_manager.pop_font()
        return fitted_size

    def _draw_signed_in(self, unit, snapshot: AccountSnapshot) -> None:
        view = self.app.wallet.tick()
        if self._begin_card("##AccountProfile", unit(_IDENTITY_H), unit):
            self._draw_identity_strip(unit)
        self._end_card()
        if self._profile_open:
            imgui.dummy((0.0, unit(16)))
            if self._begin_card("##AccountLocalProfile", unit(294), unit):
                self.profile_editor.draw(unit)
            self._end_card()
        imgui.dummy((0.0, unit(32)))
        self._draw_balance_heading(unit)
        imgui.dummy((0.0, unit(12)))
        # Measure at the card's own width so the child fits the rows this frame needs.
        height = self._draw_wallet(unit, (0.0, 0.0), imgui.get_content_region_avail()[0], snapshot, view, draw=False)
        if self._begin_card("##AccountBalance", height, unit):
            self._draw_balance_card(unit, snapshot, view)
        self._end_card()
        imgui.dummy((0.0, unit(32)))
        self._draw_plan_section(unit, view)
        imgui.dummy((0.0, unit(32)))
        self._draw_servers(unit, signed_in=True)
        imgui.dummy((0.0, unit(24)))

    # ------------------------------------------------------------------ identity

    def _draw_identity_strip(self, unit) -> None:
        """Avatar, name and rank, the server chip, then Edit profile, ⋯ and Log out on the right.

        Too narrow for all three buttons, Edit profile moves into ⋯.
        """
        origin = imgui.get_window_pos()
        width, height = imgui.get_window_size()
        edit_fits = width >= self._profile_row_width(unit, edit=True)
        UserStatusBar.draw_account_identity(
            self.app,
            (origin[0] + unit(31), origin[1] + (height - unit(105)) * .5),
            unit(345),
            scale=unit(1),
            progress=False,
        )
        button_h = unit(_IDENTITY_BUTTON_H)
        middle = origin[1] + height * .5
        right = origin[0] + width - unit(28)
        logout_w = max(unit(129), self._action_button_fit_width(_T("Sign Out"), "account/logout", button_h, unit))
        logout_min = (right - logout_w, middle - button_h * .5)
        if self._draw_action_button("##AccountLogout", logout_min, (right, middle + button_h * .5), _T("Sign Out"),
                                    "account/logout", unit, hover_fill=_LOGOUT_HOVER):
            logout = getattr(self.app.state, "logout", None)
            if callable(logout):
                logout()
        more_max = (logout_min[0] - unit(12), middle + button_h * .5)
        more_min = (more_max[0] - button_h, middle - button_h * .5)
        self.layout_rects["account:more"] = (more_min, more_max)
        if self._draw_action_button("##AccountMore", more_min, more_max, "", None, unit):
            imgui.open_popup("##AccountMoreMenu")
        dl = imgui.get_window_draw_list()
        for offset in (-1, 0, 1):
            dl.add_circle_filled(((more_min[0] + more_max[0]) * .5 + offset * unit(10), middle), max(1.5, unit(2.6)),
                                 imgui.get_color_u32(_TEXT))
        self._draw_more_menu(unit, (more_min, more_max), edit_profile=not edit_fits)
        limit = more_min[0] - unit(16)
        if edit_fits:
            edit_label = _T("Close profile") if self._profile_open else _T("Edit profile")
            edit_w = max(unit(150), self._action_button_fit_width(edit_label, None, button_h, unit))
            edit_max = (more_min[0] - unit(12), middle + button_h * .5)
            if self._draw_action_button("##AccountEditProfile", (edit_max[0] - edit_w, middle - button_h * .5),
                                        edit_max, edit_label, None, unit, selected=self._profile_open):
                self._profile_open = not self._profile_open
            limit = edit_max[0] - edit_w - unit(16)
        chip_left = origin[0] + unit(31 + 345 + 20)
        self._draw_server_chip(unit, chip_left, middle, limit)

    def _draw_server_chip(self, unit, left: float, middle: float, limit: float) -> None:
        """Signal bars and the server's name; a click scrolls to the server cards."""
        account = self.app.state
        if not isinstance(account, Account):
            return
        region = account.tripo_region
        timing = account.region_timings.get(region)
        card = ServerCard(key=region, name=_T(SERVER_NAMES.get(region, "Global server")), code="", site="", hint="",
                          latency_ms=timing.seconds * 1000.0 if timing is not None and timing.seconds is not None
                          else None, measured=timing is not None)
        lit, tone, _word = server_signal(card, account.region_measuring)
        text = card.name if card.latency_ms is None else f"{card.name} · {round(card.latency_ms)} ms"
        px = self._font_unit()
        height = 30 * px
        width = (16 + 22 + 8) * px + self._role_width(text, STRONG_NOTE) + 28 * px
        if left + width > limit:
            return
        lo, hi = (left, middle - height * .5), (left + width, middle + height * .5)
        imgui.set_cursor_screen_pos(lo)
        clicked = CustomWidgets.invisible_button("##AccountServerChip", (width, height), sound_key="switch")
        hovered = imgui.is_item_hovered()
        dl = imgui.get_window_draw_list()
        visuals = surface_visuals()
        dl.add_rect_filled(lo, hi, imgui.get_color_u32(visuals["hovered"] if hovered else _WALLET_PILL_FILL),
                           height * .5)
        dl.add_rect(lo, hi, imgui.get_color_u32(_WALLET_DIVIDER), height * .5, thickness=max(1.0, px))
        x = draw_signal_bars(dl, lo[0] + 14 * px, middle + 6 * px, lit, tone, px) + 8 * px
        self._role_text((x, lo[1]), (hi[0] - 22 * px, hi[1]), text, _TEXT, STRONG_NOTE)
        cx, cy, arm = hi[0] - 15 * px, middle + 1.5 * px, 4 * px
        dl.add_polyline(((cx - arm, cy - arm * .5), (cx, cy + arm * .5), (cx + arm, cy - arm * .5)),
                        imgui.get_color_u32(_MUTED), imgui.DrawFlags.NONE, max(1.0, 1.6 * px))
        if hovered:
            draw_text_tooltip(self.app, _T("Server"), (_T("Show the servers and their latency"),),
                              anchor=(lo, hi), hovered=True, hover_key="account:server-chip")
        if clicked:
            self.request_section("servers")

    def _draw_more_menu(self, unit, anchor, *, edit_profile: bool = False) -> None:
        """⋯ holds Reset LLM key (and Edit profile when the strip has no room for it); the first choice of the reset
        arms it and reopens the menu for the confirmation."""
        armed = time.monotonic() < self._llm_reset_armed_until
        items = [PanelMenuItem("reset_llm", _T("Confirm reset LLM key") if armed else _T("Reset LLM key"),
                               icon="account/refresh", danger=armed)]
        show_membership = (release_features.PRO_MEMBERSHIP_UI_ENABLED
                           and vars(self.app.state).get("vip_state") is not None)
        if show_membership:
            items.insert(0, PanelMenuItem("vip_membership", _T("PRO membership"), icon="common/status/info"))
            items.insert(1, PanelMenuItem("vip_purchase", _T("PRO purchase and orders"), icon="account/refresh"))
        if edit_profile:
            items.insert(0, PanelMenuItem("profile", _T("Close profile") if self._profile_open else _T("Edit profile"),
                                          icon="material_symbols/edit"))
        chosen = draw_panel_menu("##AccountMoreMenu", tuple(items), anchor, self._font_unit(), self.layout_rects,
                                 "account:more")
        if chosen == "profile":
            self._profile_open = not self._profile_open
            return
        if show_membership and chosen == "vip_membership":
            self.vip_membership.open(self.app.state)
            return
        if show_membership and chosen == "vip_purchase":
            self.vip_purchase.open(self.app.state)
            return
        if chosen != "reset_llm":
            return
        if not armed:
            self._llm_reset_armed_until = time.monotonic() + _LLM_RESET_CONFIRM_SECONDS
            imgui.open_popup("##AccountMoreMenu")
            return
        self._llm_reset_armed_until = 0.0
        reset = getattr(self.app.state, "reset_llm_key", None)
        if callable(reset):
            reset()

    def _profile_row_width(self, unit: Callable[[float], float], *, edit: bool = False) -> float:
        """The identity capsule, ⋯ and Log out side by side with the card's margins (with ``edit``, Edit profile too).

        Without ``edit`` it is the account page's narrowest width: below it the page scrolls sideways.
        """
        button_h = unit(_IDENTITY_BUTTON_H)
        width = (unit(31 + 345 + 16 + 12 + 28) + button_h
                 + max(unit(129), self._action_button_fit_width(_T("Sign Out"), "account/logout", button_h, unit)))
        if edit:
            width += unit(12) + max(unit(150), *(self._action_button_fit_width(label, None, button_h, unit)
                                                 for label in (_T("Edit profile"), _T("Close profile"))))
        return width

    # ------------------------------------------------------------------ wallet
    def _draw_balance_heading(self, unit: Callable[[float], float]) -> None:
        """The Wallet title, Usage & plan (scrolls to the plan) and the one refresh for both balances."""
        left, top, right = self._section_heading(unit, "wallet", _T("Wallet"))
        size = unit(_SECTION_HEADING_H)
        # Icon only and anchored to the row's right edge, so no language moves it.
        imgui.set_cursor_screen_pos((right - size, top))
        refresh_scope = push_button_style(get_theme().controls.buttons.default)
        try:
            draw_credit_refresh_button(self.app, _REFRESH_BUTTON, (size, size), icon_size=unit(22))
        finally:
            refresh_scope.pop()
        plan_label = _T("Usage & plan") + " ›"
        plan_w = self._action_button_fit_width(plan_label, None, size, unit)
        plan_lo = (right - size - unit(12) - plan_w, top)
        if self._draw_action_button("##AccountUsagePlanLink", plan_lo, (plan_lo[0] + plan_w, top + size), plan_label,
                                    None, unit, variant="ghost"):
            self.request_section("plan")
        imgui.set_cursor_screen_pos((left, top + size))

    def _draw_balance_card(self, unit: Callable[[float], float], snapshot: AccountSnapshot,
                           view: WalletView) -> None:
        """Tripo credits above Genesis CP and its exchange, inside the ``##AccountBalance`` card."""
        self._draw_wallet(unit, imgui.get_window_pos(), imgui.get_window_size()[0], snapshot, view, draw=True)

    def _wallet_show_usage(self) -> bool:
        """The one-line usage hints follow the settings center's Detailed mode."""
        return bool(get_pref().settings_show_descriptions)

    def _tripo_amount_text(self, view: TripoAccountView | None, snapshot: AccountSnapshot) -> str:
        """The signed-in Tripo wallet; hosts without a Tripo view fall back to the snapshot."""
        if view is not None and view.signed_in:
            if view.balance_text:
                return view.balance_text
            return "…" if view.balance_loading else "--"
        return snapshot.balance_text or str(snapshot.credits)

    @staticmethod
    def grouped_credits(amount: Decimal) -> str:
        """Credits with grouped digits and up to two decimals, as the wallet shows them: ``7,595.5``."""
        whole, fraction = AccountCenter.wallet_amount_parts(format_credits(amount))
        return whole + fraction

    @staticmethod
    def wallet_amount_parts(text: str) -> tuple[str, str]:
        """Group the whole part of a displayed amount; the fraction keeps every digit it has.

        ``"8553.8"`` becomes ``("8,553", ".8")`` and ``"23.5488"`` ``("23", ".5488")``:
        a balance is never rounded for display.  Placeholders such as ``…`` or
        ``--`` pass through unchanged.
        """
        sign = text[:1] if text[:1] in ("+", "-") else ""
        whole, dot, fraction = text[len(sign):].partition(".")
        if not whole.isdigit():
            return text, ""
        return f"{sign}{int(whole):,}", f".{fraction}" if dot and fraction else ""

    @staticmethod
    def exchange_rate_text() -> str:
        """``1 Tripo credit = 1 CP`` while every plan shares one rate; empty otherwise."""
        rates = {exchange_quote(pack).estimated_cp / exchange_quote(pack).cost_credits for pack in EXCHANGE_PACKS}
        if len(rates) != 1:
            return ""
        return _T("1 Tripo credit = {cp} CP").format(cp=format_genesis_cp(rates.pop()))

    def _remembered_pack(self) -> int:
        return int(get_pref().wallet_exchange_pack)

    def _selected_pack(self, credits: Decimal | None) -> int:
        """The user's pick while it stays affordable, else the default pack."""
        costs = {pack: exchange_quote(pack).cost_credits for pack in EXCHANGE_PACKS}
        picked = self._exchange_armed_pack
        if picked in costs and (credits is None or credits >= costs[picked]):
            return picked
        return default_exchange_pack(costs, credits, self._remembered_pack())

    @staticmethod
    def runway_text(view: WalletView) -> str:
        """The pill beside Top up: how long the credits last at the recent pace."""
        if view.credits is not None and view.credits <= 0:
            return _T("Credits used up")
        if view.runway is None:
            return _T("Estimating")
        if math.isinf(view.runway):
            return _T("30+ days")
        if view.runway < 1:
            return _T("Less than a day")
        return _T("About {days} days").format(days=int(view.runway))

    def _draw_wallet(
        self,
        unit: Callable[[float], float],
        origin: tuple[float, float],
        width: float,
        snapshot: AccountSnapshot,
        view: WalletView,
        *,
        draw: bool,
    ) -> float:
        """Return the wallet's height at ``width``; with ``draw`` also paint it from ``origin``.

        Measuring and drawing run this same layout, so the card is sized for
        exactly the rows the current width and state need.
        """
        tripo_h = self._draw_wallet_tripo(unit, origin, width, snapshot, view, draw=draw)
        cp_top = origin[1] + tripo_h
        cp_h = self._draw_wallet_cp(unit, (origin[0], cp_top), width, snapshot, view, draw=False)
        if draw:
            dl = imgui.get_window_draw_list()
            border = max(1.0, unit(3))  # ``_begin_card``'s border, which the plate must not cover
            x0, x1 = origin[0] + border, origin[0] + width - border
            dl.add_rect_filled((x0, cp_top), (x1, cp_top + cp_h - border), imgui.get_color_u32(_WALLET_BAR_BG),
                               max(0.0, unit(18) - border), imgui.DrawFlags.ROUND_CORNERS_BOTTOM)
            dl.add_line((x0, cp_top), (x1, cp_top), imgui.get_color_u32(_WALLET_DIVIDER), max(1.0, unit(1.5)))
            self._draw_wallet_cp(unit, (origin[0], cp_top), width, snapshot, view, draw=True)
        return tripo_h + cp_h

    def _draw_wallet_tripo(self, unit, origin, width: float, snapshot: AccountSnapshot, view: WalletView, *,
                           draw: bool) -> float:
        """The Tripo tier: coin, label with badges, the amount, usage; runway and Top up on the right."""
        tripo = self._tripo_view()
        signed_in = tripo is not None and tripo.signed_in
        show_usage = self._wallet_show_usage()
        pad_x, pad_y = unit(_WALLET_PAD_X), unit(_WALLET_PAD_Y)
        left = origin[0] + pad_x + unit(_WALLET_ICON + _WALLET_ICON_GAP)
        right = origin[0] + width - pad_x
        button_h = unit(_WALLET_BUTTON_H)
        top_up_label = _T("Top up")
        top_up_w = max(unit(170), self._action_button_fit_width(top_up_label, "account/buy", button_h, unit))
        pill_text = self.runway_text(view)
        pill_w = unit(_WALLET_PILL_PAD) * 2 + unit(56) + self._role_width(pill_text, NOTE)
        column_w = max(top_up_w, pill_w) if signed_in else pill_w
        stacked = width < unit(_WALLET_STACK_BELOW)
        body_h = unit(_WALLET_LABEL_H + _WALLET_AMOUNT_H) + (unit(_WALLET_USAGE_H) if show_usage or view.today else 0)
        column_h = unit(_WALLET_PILL_H) + (unit(_WALLET_COLUMN_GAP) + button_h if signed_in else 0)
        height = pad_y * 2 + (body_h + unit(_WALLET_COLUMN_GAP) + button_h if stacked else max(body_h, column_h))
        if not draw:
            return height
        dl = imgui.get_window_draw_list()
        top = origin[1] + pad_y
        # The coin.
        coin_lo = (origin[0] + pad_x, top + unit(6))
        coin_hi = (coin_lo[0] + unit(_WALLET_ICON), coin_lo[1] + unit(_WALLET_ICON))
        dl.add_rect_filled(coin_lo, coin_hi, imgui.get_color_u32(_WALLET_COIN_FILL), unit(18))
        dl.add_rect(coin_lo, coin_hi, imgui.get_color_u32(_WALLET_COIN_EDGE), unit(18), thickness=max(1.0, unit(1.5)))
        draw_centered_icon(dl, coin_lo, coin_hi, "brand/tripo-mark", (unit(44), unit(44)), _WHITE)
        # Label, ⓘ and badges.
        text_right = right if stacked else right - column_w - unit(_WALLET_GAP)
        label = _T("Tripo credits")
        label_w = min(self._role_width(label, LABEL), max(1.0, text_right - left))
        label_mid = top + unit(_WALLET_LABEL_H) * .5
        self._role_text((left, top), (left + label_w, top + unit(_WALLET_LABEL_H)), label, _MUTED, LABEL)
        x = left + label_w + unit(10)
        if signed_in:
            x = self._draw_wallet_details(unit, tripo, x, label_mid, text_right)
            badges: list[tuple[str, bool]] = []
            frozen = _parse_exchange_amount(tripo.frozen_text)
            if frozen is not None and frozen > 0:
                badges.append((_T("{frozen} frozen").format(frozen=tripo.frozen_text), True))
            if tripo.env and tripo.env != "production":
                badges.append((tripo.env, False))
            for text, attention in badges:
                next_x = self._draw_wallet_badge(unit, x, label_mid, text_right, text, attention)
                if next_x is None:
                    break
                x = next_x
        # The amount: a large whole part, a quieter fraction, then the unit.
        amount_top = top + unit(_WALLET_LABEL_H)
        amount_h = unit(_WALLET_AMOUNT_H)
        whole, fraction = self.wallet_amount_parts(self._tripo_amount_text(tripo, snapshot))
        x = self._draw_amount(dl, left, amount_top, amount_h, text_right, whole, fraction, _T("credits"),
                              WALLET_AMOUNT, WALLET_FRACTION)
        if show_usage or view.today is not None:
            usage_top = amount_top + amount_h
            parts = [_T("For image, video and 3D generation")] if show_usage else []
            if view.today is not None:
                parts.append(_T("Today {amount}").format(amount=self.grouped_credits(view.today)))
            self._role_text((left, usage_top), (text_right, usage_top + unit(_WALLET_USAGE_H)),
                            "   ".join(parts), _WALLET_FAINT, NOTE)
        # Runway and Top up.
        if stacked:
            row_top = top + body_h + unit(_WALLET_COLUMN_GAP)
            pill_lo = (left, row_top + (button_h - unit(_WALLET_PILL_H)) * .5)
            top_up_lo = (right - top_up_w, row_top)
        else:
            pill_lo = (right - pill_w, top)
            top_up_lo = (right - top_up_w, top + unit(_WALLET_PILL_H + _WALLET_COLUMN_GAP))
        self._draw_runway_pill(unit, pill_lo, pill_w, pill_text, view)
        if signed_in and self._draw_action_button("##TripoTopUp", top_up_lo,
                                                  (top_up_lo[0] + top_up_w, top_up_lo[1] + button_h),
                                                  top_up_label, "account/buy", unit, variant="primary"):
            self._dispatch_tripo_clicks({"##TripoTopUp": True})
        return height

    def _draw_amount(self, dl, left: float, top: float, height: float, right: float, whole: str, fraction: str,
                     unit_text: str, whole_role: TextRole, fraction_role: TextRole) -> float:
        """``7,782`` large, ``.8`` smaller and muted on the same baseline, then the unit; returns the end."""
        whole_w, whole_h = role_text_size(whole, self._fonts(), whole_role, self._font_unit())
        whole_top = top + (height - whole_h) * .5
        self._role_text((left, whole_top), (min(right, left + whole_w + 1.0), whole_top + whole_h), whole, _TEXT,
                        whole_role)
        x = left + whole_w
        for text, role in ((fraction, fraction_role), (unit_text, NOTE)):
            if not text or x >= right:
                continue
            gap = 0.0 if role is fraction_role else self._font_unit() * 8
            width, text_h = role_text_size(text, self._fonts(), role, self._font_unit())
            # Both glyph boxes keep about 80% above the baseline.
            text_top = whole_top + (whole_h - text_h) * .8
            self._role_text((x + gap, text_top), (min(right, x + gap + width + 1.0), text_top + text_h), text,
                            _MUTED, role)
            x += gap + width
        return x

    def _draw_wallet_details(self, unit, tripo: TripoAccountView, x: float, middle: float, limit: float) -> float:
        """Key name, client and user id are for support: available on hover, never in the way."""
        details = [part for part in (
            _T("Key: {name}").format(name=tripo.key_name) if tripo.key_name else "",
            _T("Client: …{tail}").format(tail=tripo.client_tail) if tripo.client_tail else "",
            _T("User ID: #{id}").format(id=tripo.user_id) if tripo.user_id else "",
        ) if part]
        icon = unit(22)
        if not details or x + icon > limit:
            return x
        low, high = (x, middle - icon * 0.5), (x + icon, middle + icon * 0.5)
        draw_centered_icon(imgui.get_window_draw_list(), low, high, "common/status/info", (icon, icon), _MUTED)
        draw_text_tooltip(
            self.app, _T("Tripo account"), details, anchor=(low, high),
            hovered=mouse_hovering_rect(low, high), hover_key="account:tripo-details",
        )
        return high[0] + unit(10)

    def _draw_runway_pill(self, unit, lo: tuple[float, float], width: float, text: str, view: WalletView) -> None:
        """Battery and how long the credits last; a click scrolls to the usage plan."""
        height = unit(_WALLET_PILL_H)
        hi = (lo[0] + width, lo[1] + height)
        entry = imgui.get_cursor_screen_pos()
        imgui.set_cursor_screen_pos(lo)
        clicked = CustomWidgets.invisible_button("##WalletRunway", (width, height), sound_key="switch")
        hovered = imgui.is_item_hovered()
        imgui.set_cursor_screen_pos(entry)
        dl = imgui.get_window_draw_list()
        visuals = surface_visuals()
        dl.add_rect_filled(lo, hi, imgui.get_color_u32(visuals["hovered"] if hovered else _WALLET_PILL_FILL),
                           height * .5)
        dl.add_rect(lo, hi, imgui.get_color_u32(_WALLET_DIVIDER), height * .5, thickness=max(1.0, unit(1.5)))
        px = self._font_unit()
        tone = "off" if not view.signed_in else view.tone
        x = draw_battery(dl, lo[0] + unit(_WALLET_PILL_PAD), (lo[1] + hi[1]) * .5, view.level, tone, px)
        self._role_text((x + 8 * px, lo[1]), (hi[0] - unit(_WALLET_PILL_PAD), hi[1]), text, _TEXT, NOTE)
        if hovered:
            if view.average is not None:
                lines = (_T("At the last 7 days' average of {amount} credits a day").format(
                    amount=self.grouped_credits(view.average.quantize(Decimal("1")))),)
            else:
                lines = (_T("Estimates start after 3 days of history"),)
            draw_text_tooltip(self.app, _T("How long the credits last"), lines, anchor=(lo, hi), hovered=True,
                              hover_key="account:runway")
        if clicked:
            self.request_section("plan")

    def _draw_wallet_cp(self, unit, origin, width: float, snapshot: AccountSnapshot, view: WalletView, *,
                        draw: bool) -> float:
        """The Genesis CP tier: gem, label, the amount, usage; the packs and the exchange on the right."""
        show_usage = self._wallet_show_usage()
        pad_x, pad_y = unit(_WALLET_PAD_X), unit(_WALLET_PAD_Y)
        left = origin[0] + pad_x + unit(_WALLET_ICON + _WALLET_ICON_GAP)
        right = origin[0] + width - pad_x
        busy = snapshot.exchange_busy
        credits = view.credits if view.credits is not None else _parse_exchange_amount(snapshot.balance_text)
        costs = {pack: exchange_quote(pack).cost_credits for pack in EXCHANGE_PACKS}
        affordable = {pack: credits is None or credits >= cost for pack, cost in costs.items()}
        none = credits is not None and not any(affordable.values())
        selected = 0 if none else self._selected_pack(credits)
        cp_text = snapshot.genesis_cp_text or (format_genesis_cp(view.cp) if view.cp is not None else "")
        cp = view.cp if view.cp is not None else _parse_exchange_amount(cp_text)
        cp_low = cp is not None and cp < view.reminders.cp_below
        body_h = unit(_WALLET_LABEL_H + _WALLET_CP_AMOUNT_H) + (unit(_WALLET_USAGE_H) if show_usage or (
            view.cp_runway is not None) else 0)
        pack_w, pack_h, gap = unit(_WALLET_PACK_W), unit(_WALLET_PACK_H), unit(_WALLET_PACK_GAP)
        exchange_label = _T("Exchanging") + "..." if busy else _T("Exchange {cp} CP").format(
            cp=format_genesis_cp(exchange_quote(selected).estimated_cp) if selected else "")
        button_h = unit(_WALLET_BUTTON_H)
        exchange_w = max(unit(_WALLET_EXCHANGE_MIN_W), *(
            self._action_button_fit_width(_T("Exchange {cp} CP").format(cp=format_genesis_cp(exchange_quote(p)
                                                                                          .estimated_cp)),
                                          None, button_h, unit) for p in EXCHANGE_PACKS))
        packs_w = len(EXCHANGE_PACKS) * pack_w + (len(EXCHANGE_PACKS) - 1) * gap
        if none:
            note = _T("Not enough credits to exchange (minimum {cost}); top up first").format(
                cost=format_credits(min(costs.values())))
            right_w = self._role_width(note, LABEL) + unit(40)
            right_h = button_h
        else:
            right_w = packs_w + unit(_WALLET_GAP) + exchange_w
            right_h = pack_h + unit(8) + unit(_WALLET_USAGE_H)
        left_min = unit(_WALLET_CP_LEFT_MIN)
        side = width - 2 * pad_x - unit(_WALLET_ICON + _WALLET_ICON_GAP) >= left_min + unit(_WALLET_GAP) + right_w
        wrap = not side and (width - 2 * pad_x) < right_w  # even the packs and the button need two rows
        if side:
            height = pad_y * 2 + max(body_h, right_h)
        else:
            height = pad_y * 2 + body_h + unit(_WALLET_COLUMN_GAP) + right_h + (button_h + gap if wrap else 0)
        if not draw:
            return height
        dl = imgui.get_window_draw_list()
        top = origin[1] + pad_y
        gem = unit(_WALLET_GEM)
        draw_gem(dl, origin[0] + pad_x + (unit(_WALLET_ICON) - gem) * .5, top + unit(6) + unit(_WALLET_ICON) * .5,
                 gem, cp_low)
        text_right = right - right_w - unit(_WALLET_GAP) if side else right
        label = _T("Genesis CP")
        label_w = min(self._role_width(label, LABEL), max(1.0, text_right - left))
        label_mid = top + unit(_WALLET_LABEL_H) * .5
        self._role_text((left, top), (left + label_w, top + unit(_WALLET_LABEL_H)), label, _MUTED, LABEL)
        if cp_low:
            self._draw_wallet_badge(unit, left + label_w + unit(10), label_mid, text_right, _T("Running low"), True)
        amount_top = top + unit(_WALLET_LABEL_H)
        whole, fraction = self.wallet_amount_parts(cp_text or "--")
        self._draw_amount(dl, left, amount_top, unit(_WALLET_CP_AMOUNT_H), text_right, whole, fraction, "CP",
                          CP_AMOUNT, CP_FRACTION)
        usage_top = amount_top + unit(_WALLET_CP_AMOUNT_H)
        parts = [_T("For Agent official models and web search")] if show_usage else []
        if view.cp_runway is not None:
            parts.append(_T("Lasts about {days} days").format(days=int(view.cp_runway))
                         if not math.isinf(view.cp_runway) else _T("Lasts 30+ days"))
        if parts:
            self._role_text((left, usage_top), (text_right, usage_top + unit(_WALLET_USAGE_H)), "   ".join(parts),
                            _WALLET_FAINT, NOTE)
        if side:
            row_left, row_top = right - right_w, top
        else:
            row_left, row_top = left, top + body_h + unit(_WALLET_COLUMN_GAP)
        if none:
            self._role_text((row_left, row_top), (right, row_top + button_h), note, _WALLET_ATTENTION, LABEL)
            return height
        clicked_pack = 0
        for index, pack in enumerate(EXCHANGE_PACKS):
            low = (row_left + index * (pack_w + gap), row_top)
            high = (low[0] + pack_w, row_top + pack_h)
            quote = exchange_quote(pack)
            subtitle = (_T("Costs {cost} credits").format(cost=self.grouped_credits(quote.cost_credits)) if affordable[pack]
                        else _T("Short by {amount}").format(amount=self.grouped_credits(quote.cost_credits - credits)))
            if self._draw_pack_button(unit, f"##GenesisExchange{pack}", low, high,
                                      f"+{format_genesis_cp(quote.estimated_cp)} CP", subtitle,
                                      selected=pack == selected, disabled=busy or not affordable[pack]):
                clicked_pack = pack
        if wrap:
            button_lo = (row_left, row_top + pack_h + gap)
        else:
            button_lo = (row_left + packs_w + unit(_WALLET_GAP), row_top + (pack_h - button_h) * .5)
        if self._draw_action_button("##GenesisExchangeConfirm", button_lo,
                                    (button_lo[0] + exchange_w, button_lo[1] + button_h), exchange_label, None, unit,
                                    disabled=busy or not selected, variant="accent"):
            self._exchange_confirm_selected()
        after_top = (button_lo[1] + button_h if wrap else row_top + pack_h) + unit(8)
        if selected and not busy:
            preview = self.genesis_exchange_preview(snapshot.balance_text or (
                format_credits(credits) if credits is not None else ""), cp_text, selected)
            self._role_text((row_left, after_top), (right, after_top + unit(_WALLET_USAGE_H)), preview, _MUTED,
                            NOTE, align=(1.0 if side else 0.0, .5))
        if clicked_pack:
            self._exchange_pack_clicked(clicked_pack)
        return height

    def _draw_pack_button(self, unit, label_id: str, low, high, title: str, subtitle: str, *, selected: bool,
                          disabled: bool) -> bool:
        """A two-line plan: ``+50 CP`` over what it costs, the selected one in the theme's selected role."""
        entry = imgui.get_cursor_screen_pos()
        imgui.set_cursor_screen_pos(low)
        clicked = CustomWidgets.invisible_button(label_id, (max(1.0, high[0] - low[0]), max(1.0, high[1] - low[1])),
                                                 sound_key="switch")
        hovered = imgui.is_item_hovered() and not disabled
        active = imgui.is_item_active() and not disabled
        imgui.set_cursor_screen_pos(entry)
        theme = get_theme()
        role = theme.controls.buttons.selected if selected and not disabled else theme.controls.buttons.default
        fill = role.fill if selected and not disabled else state(_WALLET_PILL_FILL, role.fill.hovered,
                                                                 role.fill.pressed, _WALLET_PILL_FILL)
        dl = imgui.get_window_draw_list()
        paint_box(dl, low, high, BoxStyle(rounding=theme.radius.control_inner, fill=fill,
                                          strokes=stroke_layers(role.stroke) if selected else (
                                              (_WALLET_DIVIDER, max(1.0, unit(1.5))),)),
                  WidgetState(hovered=hovered, active=active), target="surfaces")
        ink = WidgetState(hovered=hovered, active=active).pick(role.label) if not disabled else _DISABLED
        middle = (low[1] + high[1]) * .5
        self._role_text((low[0], low[1] + unit(6)), (high[0], middle + unit(4)), title, ink, PACK_TITLE,
                        align=(.5, .5))
        sub_ink = ink if selected and not disabled else (_DISABLED if disabled else _MUTED)
        self._role_text((low[0], middle + unit(2)), (high[0], high[1] - unit(6)), subtitle, sub_ink, NOTE,
                        align=(.5, .5))
        if disabled and not selected and mouse_hovering_rect(low, high):
            draw_text_tooltip(self.app, subtitle, (), anchor=(low, high), hovered=True,
                              hover_key=f"account:exchange-plan:{label_id}")
        return bool(clicked and not disabled)

    def _draw_wallet_badge(
        self,
        unit: Callable[[float], float],
        x: float,
        middle: float,
        limit: float,
        text: str,
        attention: bool,
    ) -> float | None:
        """A small pill after a balance label; returns the next free x, or ``None`` when it does not fit."""
        px = self._font_unit()
        pad, height = 8 * px, 26 * px
        right = x + self._role_width(text, NOTE) + 2.0 * pad
        if right > limit:
            return None
        fill, edge, ink = (
            (_WALLET_ATTENTION_FILL, _WALLET_ATTENTION_EDGE, _WALLET_ATTENTION)
            if attention else (_WALLET_PILL_FILL, _WALLET_DIVIDER, _MUTED)
        )
        dl = imgui.get_window_draw_list()
        low, high = (x, middle - height * 0.5), (right, middle + height * 0.5)
        dl.add_rect_filled(low, high, imgui.get_color_u32(fill), 7 * px)
        dl.add_rect(low, high, imgui.get_color_u32(edge), 7 * px, thickness=max(1.0, 1.5 * px))
        self._role_text(low, high, text, ink, NOTE, align=(0.5, 0.5))
        return right + 8 * px

    # ------------------------------------------------------------------ usage plan

    def _plan_spec(self, view: WalletView, ledger: UsageLedger | None) -> PlanCardSpec:
        plan = ledger.plan if ledger is not None else UsagePlan()
        reminders = view.reminders
        none = "--"
        tiles = (
            PlanTile("today", _T("Spent today"), self.grouped_credits(view.today) if view.today is not None else none,
                     _T("credits")),
            PlanTile("average", _T("Daily average (7 days)"),
                     self.grouped_credits(view.average.quantize(Decimal("1"))) if view.average is not None else none,
                     _T("credits") if view.average is not None else ""),
            PlanTile("runway", _T("Credits last"), *self._days_tile(view.runway, view.credits)),
            PlanTile("cp", _T("Genesis CP lasts"), *self._days_tile(view.cp_runway, view.cp)),
        )
        meter = None
        period = view.plan
        if period is not None:
            name = {"day": _T("Today"), "week": _T("This week"), "month": _T("This month")}[period.mode]
            title = _T("{period}: {used} / {budget} credits used · {remaining} left").format(
                period=name, used=self.grouped_credits(period.used), budget=self.grouped_credits(period.budget),
                remaining=self.grouped_credits(period.remaining))
            projected = float(period.projected / period.budget) if period.projected is not None else None
            if period.fraction >= 1:
                tone, state_text = "critical", _T("This period's budget is used up")
            elif period.fraction >= .8:
                tone, state_text = "low", _T("Used over 80%")
            elif projected is not None and projected > 1 and period.mode != "day":
                tone = "low"
                state_text = _T("At this pace it ends {amount} over").format(
                    amount=self.grouped_credits((period.projected - period.budget).quantize(Decimal("1"))))
            else:
                tone, state_text = "ok", _T("Within the plan")
            state_text += " · " + (_T("Past the budget, automatic charges ask first") if period.overrun == "ask"
                                   else _T("Past the budget, only a reminder"))
            meter = PlanMeter(title, period.fraction, projected if period.mode != "day" else None,
                              self.grouped_credits(period.projected) if period.projected is not None else "", tone,
                              state_text)
        history = ledger.history(14) if ledger is not None else []
        bars = tuple(PlanBar(_T("Today") if index == len(history) - 1 else
                             (f"{day.month}/{day.day}" if index % 2 == 1 else ""), float(amount),
                             today=index == len(history) - 1)
                     for index, (day, amount) in enumerate(history))
        totals = ledger.categories(7) if ledger is not None else {}
        categories = tuple((key, _T(label), float(totals.get(key, 0))) for key, label in _CATEGORY_LABELS)
        rows = (
            PlanReminder("runway", _T("Remind me when credits last under {days} days").format(
                days=reminders.runway_days), reminders.runway),
            PlanReminder("plan", _T("Remind me at 80%, then at 100%"), reminders.plan),
            PlanReminder("cp", _T("Remind me when CP drops below {cp}").format(cp=reminders.cp_below), reminders.cp),
            PlanReminder("spend_float", _T("Show what each generation spent"), reminders.spend_float),
        )
        return PlanCardSpec(plan.mode, int(plan.budget), plan.overrun, tiles, meter, bars, categories, rows,
                            _T("Credits spent per day (14 days)"), _T("Where the last 7 days went"))

    @staticmethod
    def _days_tile(runway: float | None, balance: Decimal | None) -> tuple[str, str]:
        if balance is not None and balance <= 0:
            return "0", _T("days")
        if runway is None:
            return _T("Estimating"), ""
        if math.isinf(runway):
            return "30+", _T("days")
        return (_T("about {days}").format(days=int(runway)) if runway >= 1 else "<1"), _T("days")

    def _draw_plan_section(self, unit: Callable[[float], float], view: WalletView) -> None:
        watcher = self.app.wallet
        ledger = watcher.ledger
        self._section_heading(unit, "plan", _T("Usage plan"),
                              _T("Local statistics are for reference only; actual charges follow official billing"))
        imgui.dummy((0.0, unit(12)))
        spec = self._plan_spec(view, ledger)
        px, fonts = self._font_unit(), self._fonts()
        width = max(1.0, imgui.get_content_region_avail()[0])
        height = plan_card_height(spec, width, px, fonts)
        action = PlanCardAction()
        if self._begin_card("##AccountUsagePlan", height, unit):
            action = draw_plan_card("AccountPlan", spec, origin=imgui.get_window_pos(),
                                    width=imgui.get_window_size()[0], unit=px, fonts=fonts)
        self._end_card()
        if ledger is None:
            return
        plan = ledger.plan
        if action.mode is not None:
            budget = plan.budget if plan.budget > 0 else Decimal(_DEFAULT_BUDGETS[action.mode])
            watcher.set_plan(UsagePlan(action.mode, budget if action.mode != "none" else plan.budget, plan.overrun))
        if action.budget is not None:
            watcher.set_plan(UsagePlan(plan.mode, Decimal(action.budget), plan.overrun))
        if action.overrun is not None:
            watcher.set_plan(UsagePlan(plan.mode, plan.budget, action.overrun))
        if action.toggled is not None:
            reminders = ledger.reminders
            switches = {"runway": reminders.runway, "plan": reminders.plan, "cp": reminders.cp,
                        "spend_float": reminders.spend_float}
            if action.toggled in switches:
                watcher.set_reminders(replace(reminders, **{action.toggled: not switches[action.toggled]}))
        if action.hovered is not None and action.hovered_rect is not None:
            title, lines = self._plan_hover(action.hovered, view, ledger, spec)
            if title:
                draw_text_tooltip(self.app, title, lines, anchor=action.hovered_rect, hovered=True,
                                  hover_key=f"account:plan:{action.hovered}")

    def _plan_hover(self, key: str, view: WalletView, ledger: UsageLedger,
                    spec: PlanCardSpec) -> tuple[str, tuple[str, ...]]:
        kind, _, name = key.partition(":")
        if key == "tile:today":
            return _T("Spent today"), (_T("Counted from balance changes, the website included"),)
        if key == "tile:average":
            return _T("Daily average (7 days)"), (_T("The last 7 complete days, newer days weigh more"),
                                                 _T("Estimates start after 3 days of history"))
        if key == "tile:runway":
            lines = [_T("Balance ÷ daily average")]
            if view.runway is not None and not math.isinf(view.runway):
                end = local_day(time.time() + view.runway * 86400.0)
                lines.append(_T("Until about {month}/{day}").format(month=end.month, day=end.day))
            return _T("Credits last"), tuple(lines)
        if key == "tile:cp":
            return _T("Genesis CP lasts"), (_T("CP balance ÷ CP daily average"),)
        if key == "meter:projection" and spec.meter is not None:
            return _T("Projected"), (_T("About {amount} credits by the end of the period").format(
                amount=spec.meter.projected_text),)
        if kind == "bar":
            history = ledger.history(14)
            index = int(name)
            if 0 <= index < len(history):
                day, amount = history[index]
                return f"{day.month}/{day.day}", (_T("{amount} credits").format(amount=self.grouped_credits(amount)),)
        if kind == "category":
            label = next((label for key_, label, _amount in spec.categories if key_ == name), name)
            amount = next((amount for key_, _label, amount in spec.categories if key_ == name), 0.0)
            lines = [_T("{amount} credits").format(amount=self.grouped_credits(Decimal(str(round(amount, 2)))))]
            if name == "other":
                lines.append(_T("The website, other tools, or spending without a task"))
            else:
                lines.append(_T("From the quotes of tasks submitted here"))
            return label, tuple(lines)
        return "", ()

    # -------------------------------------------------------------- genesis_cp
    @staticmethod
    def genesis_card_texts(balance_text: str, armed_pack: int, busy: bool, dots: str = "") -> tuple[str, str]:
        """Title and muted subtitle of the Genesis CP exchange card.

        ``armed_pack`` is the selected plan.  The argument name remains for
        compatibility with older smoke fixtures; selection no longer asks the
        user to click an exchange control twice.
        """
        title = balance_text or "--"
        if busy:
            return title, _T("Exchanging") + dots
        return title, " · ".join((_T("Genesis CP"), _T("pays for the official models"), _T("bought with Tripo credits")))

    @staticmethod
    def genesis_quote_summary() -> str:
        """Show the cost and estimated CP for every available exchange pack."""
        options = " · ".join(
            _T("{cost} Tripo credits → estimated {cp} Genesis CP").format(
                cost=format_credits(exchange_quote(pack).cost_credits),
                cp=format_genesis_cp(exchange_quote(pack).estimated_cp),
            )
            for pack in EXCHANGE_PACKS
        )
        return _T("Exchange options: {options}").format(options=options)

    @staticmethod
    def genesis_option_texts(
        balance_text: str,
        pack: int,
    ) -> tuple[str, str, str, bool]:
        """Return the three readable lines and disabled state for one plan."""
        quote = exchange_quote(pack)
        cost = format_credits(quote.cost_credits)
        cp = format_genesis_cp(quote.estimated_cp)
        available = _parse_exchange_amount(balance_text)
        if available is None:
            reason = _T("Balance unavailable")
            disabled = False
        elif available < quote.cost_credits:
            shortfall = format_credits(quote.cost_credits - available)
            reason = _T("Short by {shortfall} Tripo credits").format(shortfall=shortfall)
            disabled = True
        else:
            reason = _T("Ready to exchange")
            disabled = False
        return (
            _T("Spend {cost} Tripo credits").format(cost=cost),
            _T("Receive {cp} Genesis CP").format(cp=cp),
            reason,
            disabled,
        )

    @staticmethod
    def genesis_exchange_preview(balance_text: str, genesis_cp_text: str, pack: int) -> str:
        """Show the post-exchange balances while a pack is awaiting confirmation."""
        quote = exchange_quote(pack)
        cost = format_credits(quote.cost_credits)
        cp = format_genesis_cp(quote.estimated_cp)
        available = _parse_exchange_amount(balance_text)
        current_cp = _parse_exchange_amount(genesis_cp_text)
        if available is None or current_cp is None:
            return _T("Spend {cost} Tripo credits · estimated {cp} Genesis CP").format(cost=cost, cp=cp)
        return _T("After exchange: {credits} Tripo credits · {cp} Genesis CP").format(
            credits=AccountCenter.grouped_credits(available - quote.cost_credits),
            cp=format_genesis_cp(current_cp + quote.estimated_cp),
        )

    @staticmethod
    def genesis_controls(
        armed_pack: int,
        busy: bool,
        button_w: float,
        balance_text: str = "",
    ) -> list[_TripoButton]:
        """Compatibility metadata for the selectable plan cards."""
        buttons: list[_TripoButton] = []
        available = _parse_exchange_amount(balance_text)
        for pack in reversed(EXCHANGE_PACKS):
            # Keep this small calculation local so older AST smoke fixtures
            # that extract only ``genesis_controls`` remain self-contained.
            quote = exchange_quote(pack)
            receive = _T("Receive {cp} Genesis CP").format(cp=format_genesis_cp(quote.estimated_cp))
            insufficient = available is not None and available < quote.cost_credits
            buttons.append(_TripoButton(
                f"##GenesisExchange{pack}", receive, None, button_w,
                disabled=busy or insufficient,
            ))
        return buttons

    def _exchange_pack_clicked(self, pack: int) -> None:
        """Select a plan; spending only happens after explicit confirmation."""
        available = _parse_exchange_amount(self.snapshot.balance_text)
        quote = exchange_quote(pack)
        if available is not None and available < quote.cost_credits:
            push_error = getattr(self.app.state, "push_error", None)
            if callable(push_error):
                push_error(_T("Need {cost} Tripo credits; available {available}").format(
                    cost=format_credits(quote.cost_credits),
                    available=format_credits(available),
                ))
            return
        self._exchange_armed_pack = pack
        self._exchange_armed_until = 0.0

    def _exchange_cancel_selection(self) -> None:
        """Return to the default pack without touching the account service."""
        self._exchange_armed_pack = 0
        self._exchange_armed_until = 0.0

    def _exchange_confirm_selected(self) -> None:
        """Submit the selected (or default) pack once, preserving the existing busy guard."""
        snapshot = self.snapshot
        if snapshot.exchange_busy:
            return
        available = _parse_exchange_amount(snapshot.balance_text)
        pack = self._selected_pack(available)
        if not pack:
            return
        quote = exchange_quote(pack)
        if available is not None and available < quote.cost_credits:
            push_error = getattr(self.app.state, "push_error", None)
            if callable(push_error):
                push_error(_T("Need {cost} Tripo credits; available {available}").format(
                    cost=format_credits(quote.cost_credits),
                    available=format_credits(available),
                ))
            return
        # Smoke hosts substitute ``app.state`` with a namespace that has no account methods.
        exchange = getattr(self.app.state, "exchange_genesis_cp", None)
        self._exchange_cancel_selection()
        self._remember_pack(pack)
        if callable(exchange):
            exchange(pack)

    def _remember_pack(self, pack: int) -> None:
        """The next visit starts on the pack exchanged last; the preference is written on the TIMER."""
        if pack == self._remembered_pack():
            return
        self.app.schedule_action(lambda _context: setattr(get_pref(), "wallet_exchange_pack", pack))

    # ------------------------------------------------------------------ Tripo
    def _tripo_view(self) -> TripoAccountView | None:
        """Frame snapshot of the Tripo account (the session and the wallet).

        Smoke hosts substitute ``app.state`` with a plain namespace, which has
        no Tripo login; they keep the plain button and balance.
        """
        account = self.app.state
        if not isinstance(account, Account):
            return None
        return TripoAccountView.from_account(account, time.time())

    def _tripo_login_view(self) -> TripoAccountView | None:
        """The Tripo view while it replaces the signed-out CTA: a sign-in running or just ended, or none offered."""
        view = self._tripo_view()
        if view is not None and (view.starting or view.waiting or view.connecting or view.outcome or not view.available):
            return view
        return None

    @staticmethod
    def tripo_card_texts(view: TripoAccountView, dots: str = "") -> tuple[str, str]:
        """Title and muted subtitle of the account controls for one view state."""
        if view.signed_in:
            title = (_T("{credits} available").format(credits=view.balance_text)
                     if view.balance_text else ("…" if view.balance_loading else "--"))
            parts = [_T("Tripo credits"), _T("{frozen} frozen").format(frozen=view.frozen_text or "--")]
            if view.key_name:
                parts.append(view.key_name)
            if view.client_tail:
                parts.append(f"…{view.client_tail}")
            if view.user_id:
                parts.append(f"#{view.user_id}")
            if view.env != "production":
                parts.append(view.env)
            return title, " · ".join(parts)
        if view.waiting:
            subtitle = _T("Enter this code on the Tripo page · {remaining} left").format(
                remaining=view.remaining
            )
            return view.user_code, subtitle
        if view.starting:
            return _T("Contacting Tripo") + dots, _T("Requesting a device code")
        if view.connecting:
            return _T("Authorized") + dots, _T("Connecting your Tripo account")
        if not view.available:
            return _T("Tripo account"), _T("Tripo sign-in is not available for this region yet")
        if view.outcome:
            message = _T(OUTCOME_MESSAGES[view.outcome]).format(error=view.outcome_error)
            return _T("Tripo account"), message
        return _T("Tripo account"), _T("Sign in with your Tripo developer account to use Tripo models")

    @staticmethod
    def tripo_controls(view: TripoAccountView, button_w: float, button_h: float, login_w: float) -> list[_TripoButton]:
        """Controls of one view state, right-to-left; the refresh control is the square one."""
        if view.signed_in:
            return [
                _TripoButton(_REFRESH_BUTTON, "", None, button_h),
                _TripoButton("##TripoTopUp", _T("Top up"), "account/buy", button_w),
            ]
        if view.waiting:
            return [
                _TripoButton("##TripoCancel", _T("Cancel"), None, button_w),
                _TripoButton("##TripoOpenPage", _T("Open page"), "account/login", button_w),
                _TripoButton("##TripoCopyCode", _T("Copy code"), "context_menu/clipboard", button_w),
            ]
        if view.starting:
            return [_TripoButton("##TripoCancel", _T("Cancel"), None, button_w)]
        if view.connecting:
            return []
        return [_TripoButton("##AccountLogin", _T("Sign In / Sign Up"), "account/login", login_w, disabled=not view.available)]

    def _login_slot_height(self, view: TripoAccountView | None, width: float, unit: Callable[[float], float]) -> float:
        """The CTA's row, unless a sign-in's controls need rows of their own under its code and hint."""
        if view is None:
            return unit(60)
        beside, rows = self._tripo_login_layout(view, width, unit)
        if beside:
            return unit(60)
        return unit(56) + len(rows) * (unit(15) + unit(52))

    def _tripo_login_layout(
        self, view: TripoAccountView, width: float, unit: Callable[[float], float],
    ) -> tuple[bool, list[list[tuple[_TripoButton, float]]]]:
        """``(beside, rows)`` of the sign-in controls, left to right.

        Beside: one row right of the code and hint, as on the Tripo balance card.
        Otherwise the controls wrap into right-aligned rows no wider than ``width``.
        """
        button_h, gap = unit(52), unit(15)
        controls = [
            (button, min(width, max(button.width, self._action_button_fit_width(button.label, button.icon, button_h, unit))))
            for button in reversed(self.tripo_controls(view, unit(129), button_h, unit(180)))
        ]
        # Measured with the longest animation frame, so the cycling dots never flip the layout.
        title, subtitle = self.tripo_card_texts(view, "...")
        self.app.font_manager.push_h1_font(max(13.0, unit(24)))
        text_w = imgui.calc_text_size(title)[0]
        self.app.font_manager.pop_font()
        self.app.font_manager.push_h4_font(max(11.0, unit(18)))
        text_w = max(text_w, imgui.calc_text_size(subtitle)[0])
        self.app.font_manager.pop_font()
        controls_w = sum(button_w for _button, button_w in controls) + gap * (len(controls) - 1)
        if not controls or text_w + gap + unit(8) + controls_w <= width:
            return True, [controls] if controls else []
        rows: list[list[tuple[_TripoButton, float]]] = []
        row_w = 0.0
        for button, button_w in controls:
            if rows and row_w + gap + button_w <= width:
                rows[-1].append((button, button_w))
                row_w += gap + button_w
            else:
                rows.append([(button, button_w)])
                row_w = button_w
        return False, rows

    def _draw_tripo_login(
        self, unit: Callable[[float], float], view: TripoAccountView,
        pmin: tuple[float, float], pmax: tuple[float, float],
    ) -> None:
        """The signed-out slot during a sign-in: controls right-aligned beside the code and hint, or in rows below."""
        dl = imgui.get_window_draw_list()
        dots = "." * (int(imgui.get_time() / 0.45) % 4)
        title, subtitle = self.tripo_card_texts(view, dots)
        button_h, gap = unit(52), unit(15)
        beside, rows = self._tripo_login_layout(view, pmax[0] - pmin[0], unit)
        slot_h = pmax[1] - pmin[1]
        text_top = pmin[1] + (slot_h - unit(56)) * 0.5 if beside else pmin[1]
        top_y = pmin[1] + (slot_h - button_h) * 0.5 if beside else pmin[1] + unit(56) + gap
        text_right = pmax[0]
        clicked: dict[str, bool] = {}
        for row in rows:
            cursor_x = pmax[0]
            for button, button_w in reversed(row):
                bmin = (cursor_x - button_w, top_y)
                clicked[button.label_id] = self._draw_action_button(
                    button.label_id,
                    bmin,
                    (cursor_x, top_y + button_h),
                    button.label,
                    button.icon,
                    unit,
                    disabled=button.disabled,
                    hover_fill=button.hover_fill,
                    login_cta=button.label_id == "##AccountLogin",
                )
                cursor_x = bmin[0] - gap
            if beside:
                text_right = cursor_x - unit(8)
            top_y += button_h + gap

        self.app.font_manager.push_h1_font(max(13.0, unit(24)))
        draw_ellipsized_text(dl, (pmin[0], text_top), (text_right, text_top + unit(30)), title, _TEXT)
        self.app.font_manager.pop_font()
        self.app.font_manager.push_h4_font(max(11.0, unit(18)))
        draw_ellipsized_text(dl, (pmin[0], text_top + unit(32)), (text_right, text_top + unit(56)), subtitle, _MUTED)
        self.app.font_manager.pop_font()
        self._dispatch_tripo_clicks(clicked)

    def _dispatch_tripo_clicks(self, clicked: dict[str, bool]) -> None:
        account = self.app.state
        if clicked.get("##AccountLogin"):
            account.login()
        if clicked.get("##TripoCancel"):
            account.cancel_tripo_login()
        if clicked.get("##TripoOpenPage"):
            account.open_tripo_verification_page()
        if clicked.get("##TripoCopyCode"):
            account.copy_tripo_user_code()
        if clicked.get("##TripoTopUp") or clicked.get("##GenesisTopUp"):
            account.open_tripo_recharge_page()

    def _push_action_label_font(self, unit: Callable[[float], float]) -> None:
        push_role(self._fonts(), LABEL, self._font_unit())

    def _action_button_fit_width(
        self,
        label: str,
        icon: str | None,
        height: float,
        unit: Callable[[float], float],
    ) -> float:
        """Narrowest non-CTA ``_draw_action_button`` that shows ``label`` without an ellipsis."""
        self._push_action_label_font(unit)
        text_w = imgui.calc_text_size(label)[0]
        self.app.font_manager.pop_font()
        stroke = stroke_layers(get_theme().controls.buttons.default.stroke)
        inset = sum(max(0.0, float(width)) for _color, width in stroke)
        needed = text_w + 2.0 * unit(_ACTION_PADDING) + 2.0 * inset
        if icon:
            needed += min(unit(_ACTION_ICON), height * _ACTION_ICON_HEIGHT_RATIO) + unit(_ACTION_ICON_GAP)
        # The box snaps its width to whole pixels, which may round it down.
        return math.ceil(needed) + 1.0

    def _draw_action_button(
        self,
        label_id: str,
        pmin,
        pmax,
        label: str,
        icon: str | None,
        unit,
        *,
        disabled: bool = False,
        login_cta: bool = False,
        hover_fill=None,
        variant: Literal["default", "primary", "accent", "ghost", "plan"] = "default",
        selected: bool = False,
    ) -> bool:
        """Draw one account control; ``variant`` picks its theme role.

        ``primary`` is the one main action of a card (Top up), ``accent`` a
        confirming action in the theme's selected role (Exchange), ``ghost`` and
        an unselected ``plan`` stay transparent until hovered, and ``selected``
        marks an on-state (a chosen plan, an open profile).
        """
        entry_cursor = imgui.get_cursor_screen_pos()
        imgui.set_cursor_screen_pos(pmin)
        clicked = CustomWidgets.invisible_button(
            label_id,
            (max(1.0, pmax[0] - pmin[0]), max(1.0, pmax[1] - pmin[1])),
            sound_key="switch",
        )
        hovered = imgui.is_item_hovered() and not disabled
        active = imgui.is_item_active() and not disabled
        dl = imgui.get_window_draw_list()
        widget_state = WidgetState(hovered=hovered, active=active)
        theme = get_theme()
        if login_cta:
            login_fill = (
                _LOGIN_BUTTON_FILL.disabled if disabled else _LOGIN_BUTTON_FILL
            )
            login_border = (
                _LOGIN_BUTTON_BORDER.disabled if disabled else _LOGIN_BUTTON_BORDER
            )
            content_min, content_max = draw_nested_box(
                dl,
                pmin,
                pmax,
                unit(12),
                ((login_border, max(1.0, unit(4))),),
                login_fill,
                widget_state,
                target="surfaces",
            )
        else:
            base = theme.controls.buttons.default
            role = base
            if variant == "primary" and not disabled:
                # Themes often give primary no distinct disabled fill: it lights up only once actionable.
                role = theme.controls.buttons.primary
            elif (variant == "accent" and not disabled) or selected:
                role = theme.controls.buttons.selected
            fill = role.fill
            if variant == "ghost" or (variant == "plan" and not selected):
                fill = state(_WALLET_CLEAR, base.fill.hovered, base.fill.pressed, _WALLET_CLEAR)
            if hover_fill is not None:
                accent = state(hover_fill)
                fill = state(
                    base.fill.normal,
                    accent.hovered,
                    accent.pressed,
                    base.fill.disabled,
                )
            content_min, content_max = paint_box(
                dl,
                pmin,
                pmax,
                BoxStyle(
                    rounding=theme.radius.control_inner,
                    fill=fill,
                    # Filled roles keep their themed rim (e.g. the selection's inset highlight).
                    strokes=stroke_layers(role.stroke) if role is not base else (),
                ),
                widget_state,
                target="surfaces",
            )

        foreground_color = (
            _WHITE
            if login_cta
            else widget_state.pick(role.label)
        )
        if disabled:
            foreground_color = theme.palette.text_disabled
        icon_size = min(unit(_ACTION_ICON), (pmax[1] - pmin[1]) * _ACTION_ICON_HEIGHT_RATIO)
        if login_cta:
            self.app.font_manager.push_h1_font(max(14.0, unit(30)))
        else:
            self._push_action_label_font(unit)
        text_size = imgui.calc_text_size(label)
        gap = unit(_ACTION_ICON_GAP)
        padding = unit(_ACTION_PADDING)
        if icon:
            total_w = icon_size + gap + text_size[0]
            start_x = content_min[0] + max(
                padding,
                (content_max[0] - content_min[0] - total_w) * 0.5,
            )
            icon_min = (start_x, content_min[1])
            icon_max = (start_x + icon_size, content_max[1])
            draw_centered_icon(
                dl,
                icon_min,
                icon_max,
                icon,
                (icon_size, icon_size),
                foreground_color,
            )
            text_min = (icon_max[0] + gap, content_min[1])
            text_align = (0.0, 0.5)
        else:
            text_min = (content_min[0] + padding, content_min[1])
            text_align = (0.5, 0.5)
        draw_ellipsized_text(
            dl,
            text_min,
            (content_max[0] - padding, content_max[1]),
            label,
            foreground_color if not disabled else _DISABLED,
            align=text_align,
        )
        self.app.font_manager.pop_font()
        imgui.set_cursor_screen_pos(entry_cursor)
        return bool(clicked and not disabled)
