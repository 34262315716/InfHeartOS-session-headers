"""Account identity, local inbox and settings navigation for the Studio header."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

from slimgui import imgui

from ..config import release_features
from ..gui.app.themes import get_theme
from ..gui.paint import draw_circle, draw_circle_filled
from ..gui.panel_transition import PanelEntranceEdge, panel_entrance_state
from ..gui.texture import TexturePool
from ..gui.material_symbols import material_icon
from ..gui.widgets import CustomWidgets
from .account_menu import AccountMenu, activate_account
from ..gui.avatar_texture import avatar_texture
from ..gui.app.themes.update_presentation import update_presentation_colors
from ..gui.components.balance_gauge import (GaugeSpec, draw_balance_gauge, exact_credits, short_cp, tone_color,
                                           whole_credits)
from ..gui.typography import STRONG_NOTE, font_px
from ..gui.components.update_presentation import draw_update_dot, draw_update_ring
from ..gui.effects_policy import animation_time, reduced_motion
from ..gui.tooltip import BLENDER_TOOLTIP_DELAY_MS, draw_item_tooltip
from ..gui.paint import (
    draw_smooth_gradient_rect_filled,
    draw_smooth_rect,
    draw_smooth_rect_filled,
)
from ..gui.window_bounds import (
    USER_STATUS_BAR_GAP,
    USER_STATUS_BAR_REFERENCE_HEIGHT,
    USER_STATUS_BAR_REFERENCE_WIDTH,
    get_viewport_safe_rect,
    history_panel_layout,
    user_status_bar_width,
    user_status_bar_total_height,
)
from ...i18n import _T
from ..account.access import AccessTier
from ..account.local_profile import DEFAULT_AVATAR, GUEST_AVATAR, resolve_profile
from ..account.genesis_cp import format_genesis_cp

if TYPE_CHECKING:
    from ..account.wallet_view import WalletView
    from ..gui.app.themes.base import Palette
    from ..panels.app import AIStudio


_BAR_RADIUS = 40.0

_STATUS_MENU_ICON = material_icon("account_menu")
_STATUS_MAIL_ICON = "user_status/workflow"

# One HUD reference unit in design pixels (the artwork is drawn at 0.6 of its reference size).
_REFERENCE_UNIT_PX = 0.6
# Aurora tucked away: her face on the avatar's lower right corner, in reference units.
_MASTER_BADGE = (65.0, 65.0, 101.0, 101.0)
_MASTER_HEAD = "illustrations/companion/head"
_USERNAME_X = 118.0
_USERNAME_MAX_X = 258.0
_USERNAME_PRO_GAP = 8.0
_PRO_WIDTH = 68.0
# 窗口标志每帧相同; 模块级一次拼好, 避免逐帧 IntFlag OR 运算。
_STATUS_BAR_WIN_FLAGS = (
    imgui.WindowFlags.NO_RESIZE
    | imgui.WindowFlags.NO_COLLAPSE
    | imgui.WindowFlags.NO_TITLE_BAR
    | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
    | imgui.WindowFlags.NO_SCROLLBAR
    | imgui.WindowFlags.NO_SAVED_SETTINGS
    | imgui.WindowFlags.NO_MOVE
    # Docked above the workbench: a click must not raise it above floating panels.
    | imgui.WindowFlags.NO_BRING_TO_FRONT_ON_FOCUS
)


@dataclass(frozen=True)
class UserAccountDisplay:
    """Single display contract shared by the HUD and Account Center."""

    nickname: str
    tier: str
    current_xp: float
    next_xp: float
    level: int
    avatar_icon: str
    logged_in: bool = False
    editable: bool = False
    status: str = "Not signed in"

    @property
    def has_experience(self) -> bool:
        return self.logged_in and self.next_xp > 0.0


def user_account_display(app: "AIStudio") -> UserAccountDisplay:
    account = app.state
    profile = resolve_profile(account)
    # Server fields are optional. Missing membership/experience never acquires
    # a demo value, and a signed-out account cannot expose the previous user.
    values = vars(account)
    waiting = bool(values.get("waiting_for_login", False))
    tier = ""
    if release_features.PRO_MEMBERSHIP_UI_ENABLED and profile.logged_in:
        tier = str(values.get("account_tier") or "")
        if values.get("vip_state") is not None:
            access_tier = account.access_tier
            tier = access_tier.name if access_tier is not AccessTier.STANDARD else ""
    return UserAccountDisplay(
        nickname=profile.display_name if profile.logged_in else _T("Not signed in"),
        tier=tier,
        current_xp=max(0.0, float(values.get("account_current_xp") or 0)) if profile.logged_in else 0.0,
        next_xp=max(0.0, float(values.get("account_next_xp") or 0)) if profile.logged_in else 0.0,
        level=max(0, int(values.get("account_level") or 0)) if profile.logged_in else 0,
        avatar_icon=profile.avatar_ref,
        logged_in=profile.logged_in,
        editable=profile.editable,
        status="Waiting for sign-in" if waiting else "Signed in" if profile.logged_in else "Local use",
    )


def account_ring_color(display: UserAccountDisplay, palette, hovered: bool = False):
    """One authentication indicator for the HUD and the account card."""
    if not display.logged_in:
        return (0.56, 0.58, 0.59, 1.0) if hovered else (0.38, 0.40, 0.41, 1.0)
    return palette.accent_hovered if hovered else palette.accent


def _mix_color(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
    amount: float,
) -> tuple[float, float, float, float]:
    amount = max(0.0, min(1.0, float(amount)))
    return tuple(
        left[index] + (right[index] - left[index]) * amount
        for index in range(4)
    )


def _with_alpha(
    color: tuple[float, float, float, float],
    alpha: float,
) -> tuple[float, float, float, float]:
    return (*color[:3], max(0.0, min(1.0, float(alpha))))


def _status_avatar_tint() -> int:
    """Keep the portrait white while inheriting the active window alpha."""
    return imgui.get_color_u32((1.0, 1.0, 1.0, 1.0))


def _contrast_text(
    background: tuple[float, float, float, float],
    light: tuple[float, float, float, float],
    dark: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Pick readable themed text for a semantic badge fill."""
    luminance = (
        0.2126 * background[0]
        + 0.7152 * background[1]
        + 0.0722 * background[2]
    )
    return dark if luminance > 0.56 else light


class UserStatusBar:
    """A separate, modeless ImGui window above the right-hand asset panel."""

    visible = True

    def __init__(self, app: "AIStudio") -> None:
        self.app = app
        self.menu = AccountMenu(app)
        self._window_rect: tuple[float, float, float, float] | None = None

    @property
    def window_rect(self) -> tuple[float, float, float, float] | None:
        return self._window_rect

    def total_height(self, panel_width: float) -> float:
        safe = get_viewport_safe_rect(
            self.app.screen_width,
            self.app.screen_height,
            self.app.screen_scale,
            area_origin=True,
        )
        return user_status_bar_total_height(panel_width, safe.width)

    def can_reserve(self, app: "AIStudio", panel_width: float) -> bool:
        """Avoid reserving the palette when the right panel cannot fit below it."""
        if panel_width <= 0.0:
            return False
        history = getattr(app, "history_panel", None)
        margin_top = float(getattr(history, "margin_top", 20.0))
        margin_bottom = float(getattr(history, "margin_bottom", 20.0))
        min_height = float(getattr(history, "min_height", 500.0))
        safe = get_viewport_safe_rect(
            app.screen_width,
            app.screen_height,
            app.screen_scale,
            area_origin=True,
        )
        total = self.total_height(panel_width)
        effective_margin = max(0.0, margin_top - total)
        required = min_height + margin_bottom + total + effective_margin
        return safe.height >= required

    def layout(self, app: "AIStudio") -> tuple[float, float, float, float]:
        history = getattr(app, "history_panel", None)
        panel_width = float(getattr(history, "width", 540.0))
        panel_margin_top = float(getattr(history, "margin_top", 20.0))
        panel_margin_bottom = float(getattr(history, "margin_bottom", 20.0))
        min_height = float(getattr(history, "min_height", 500.0))
        history_x, history_y, history_w, _ = history_panel_layout(
            app,
            panel_width=panel_width,
            margin_top=panel_margin_top,
            margin_bottom=panel_margin_bottom,
            min_height=min_height,
        )
        safe = get_viewport_safe_rect(
            app.screen_width,
            app.screen_height,
            app.screen_scale,
            area_origin=True,
        )
        status_width = user_status_bar_width(history_w, safe.width)
        status_height = status_width * USER_STATUS_BAR_REFERENCE_HEIGHT / USER_STATUS_BAR_REFERENCE_WIDTH
        total = status_height + USER_STATUS_BAR_GAP
        # The HUD follows the right edge of the asset panel/viewport.  This
        # keeps its action buttons aligned with the right panel even when the
        # panel itself is resized narrower than the artwork.
        status_x = safe.x_max - status_width
        status_y = history_y - total
        return status_x, status_y, status_width, status_height

    def hit_test(self, position: tuple[float, float] | None) -> bool:
        if position is None or self._window_rect is None:
            return False
        x, y, width, height = self._window_rect
        return width > 0.0 and height > 0.0 and x <= position[0] <= x + width and y <= position[1] <= y + height

    def suspend(self) -> None:
        """A hidden account header must not retain popup or keyboard ownership."""
        self._window_rect = None
        self.menu.suspend()

    def draw(self, app: "AIStudio") -> None:
        history = getattr(app, "history_panel", None)
        panel_width = float(getattr(history, "width", 540.0))
        if not self.visible or not self.can_reserve(app, panel_width):
            self.suspend()
            return

        x, y, width, height = self.layout(app)
        entrance = panel_entrance_state(app, PanelEntranceEdge.TOP)
        x += entrance.offset[0]
        y += entrance.offset[1]
        self._window_rect = (x, y, width, height)
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)

        flags = _STATUS_BAR_WIN_FLAGS
        imgui.push_style_var(
            imgui.StyleVar.ALPHA,
            imgui.get_style().alpha * entrance.alpha,
        )
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_ROUNDING, 0.0)
        # This is a transparent host for the pill, not a framed ImGui panel.
        # Without an explicit zero border Blender's global style draws a
        # rectangular outline around the entire status bar window.
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        imgui.push_style_color(imgui.Col.WINDOW_BG, (0.0, 0.0, 0.0, 0.0))
        imgui.push_style_color(imgui.Col.BORDER, (0.0, 0.0, 0.0, 0.0))
        try:
            visible = imgui.begin("##UserStatusBar", False, flags)[0]
            if visible:
                self._draw_contents(app, width / USER_STATUS_BAR_REFERENCE_WIDTH)
            else:
                self.suspend()
            imgui.end()
        finally:
            imgui.pop_style_color(2)
            imgui.pop_style_var(4)

    def _draw_contents(self, app: "AIStudio", scale: float) -> None:
        scale = max(0.01, scale)
        palette = get_theme().palette
        dl = imgui.get_window_draw_list()
        origin = imgui.get_window_pos()
        display = user_account_display(app)

        def rect(x0: float, y0: float, x1: float, y1: float) -> tuple[tuple[float, float], tuple[float, float]]:
            return ((origin[0] + x0 * scale, origin[1] + y0 * scale),
                    (origin[0] + x1 * scale, origin[1] + y1 * scale))

        view = app.wallet.tick()
        companion = app.wallet_companion
        # Tucked away, Aurora sits on the avatar's corner; she is submitted before the avatar so she wins its hover.
        badge_rect = rect(*_MASTER_BADGE)
        companion.badge_anchor = badge_rect
        master = None
        if companion.badge_visible():
            master = self._button(
                "##UserStatusMaster", *badge_rect,
                tooltip=_T("Summon Aurora") + "\n" + _T("Or drag the battery out"), hover_key="user_status:master",
            )
            if master[0]:
                companion.summon(badge_rect)
        # Under her the avatar neither lights up nor adds its own tooltip to hers.
        avatar = self._button(
            "##UserStatusAvatar", *rect(3, 3, 99, 99),
            tooltip=_T("Account Center" if display.logged_in else display.status
                       if display.status == "Waiting for sign-in" else "Sign In"),
            hover_key="user_status:avatar", covered=master is not None and master[1],
        )
        if avatar[0]:
            activate_account(app)
        # Without experience data (every account today) the second row is the balance battery.
        battery = not display.has_experience
        companion.hud_anchor = rect(112, 55, 315, 87)
        progress = self._button(
            "##UserStatusExperience", *rect(112, 55, 315, 87),
            tooltip=self._battery_tooltip(view, display.logged_in, not companion.shown()) if battery
            else _T("Experience") + "\n" + _T("Account Center"),
            hover_key="user_status:battery" if battery else "user_status:experience",
        )
        if battery and progress[2] and imgui.is_mouse_dragging(imgui.MouseButton.LEFT, 8 * scale):
            # Dragging the battery out of the HUD brings the companion back into the viewport.
            companion.drag_out_of_hud(tuple(imgui.get_mouse_pos()))
        elif progress[0]:
            if battery:
                app.settings_panel.open_account("wallet" if display.logged_in else None)
            else:
                app.settings_panel.open_unified("account")
        tier_hovered = False
        if display.tier:
            _, _, tier_x, tier_width = self._name_tag_layout(display, 326.0, scale, self._font(app, "heavy"))
            tier = self._button(
                "##UserStatusRank", *rect(tier_x, 26, tier_x + tier_width, 54),
                tooltip=display.tier + "\n" + _T("Account Center"), hover_key="user_status:rank",
            )
            tier_hovered = tier[1]
            if tier[0]:
                app.settings_panel.open_unified("account")
        unread = app.inbox_window.unread_count
        mail_tooltip = _T("Mail")
        if unread:
            mail_tooltip += "\n" + _T("{count} unread messages").format(count=unread)
        mail = self._button(
            "##UserStatusMail", *rect(334, 26, 390, 82),
            tooltip=mail_tooltip, hover_key="user_status:mail",
        )
        update = app.update_window
        update_job = update.background_job
        menu_tooltip = _T("Settings menu")
        if update_job is not None:
            menu_tooltip = _T("Updating InfHeartOS") + "\n" + _T("Click to show progress")
        elif update.pending_dot:
            menu_tooltip += "\n" + _T("A new version is available")
        menu = self._button(
            "##UserStatusMenu", *rect(400, 26, 456, 82),
            tooltip=menu_tooltip, hover_key="user_status:menu",
        )
        if mail[0]:
            app.inbox_window.request_open()
        if menu[0] and update_job is not None:
            update.open()
        elif menu[0]:
            self.menu.toggle(rect(400, 26, 456, 82))

        self.draw_account_identity(
            app, origin, 473 * scale, scale=scale, content_right=326.0,
            avatar_hovered=avatar[1], experience_hovered=progress[1], tier_hovered=tier_hovered,
            progress=not battery,
        )
        # The HUD is a fixed-format artwork: a reference unit is 0.6 design pixels.
        px = scale / _REFERENCE_UNIT_PX
        if battery:
            spec = GaugeSpec(view.level, view.tone if display.logged_in else "off",
                             whole_credits(view.credits) if display.logged_in else "",
                             short_cp(view.cp) if display.logged_in and view.cp is not None else "",
                             cp_low=view.cp is not None and view.cp < view.reminders.cp_below,
                             off_text=_T("Sign in to see your balance"))
            if progress[1]:
                lo, hi = rect(112, 55, 315, 87)
                draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(_with_alpha(palette.text, .07)),
                                        16 * scale, target="controls")
            draw_balance_gauge(dl, origin[0] + 120 * scale, origin[1] + 71 * scale, spec,
                               font=self._font(app, "heavy"), size=font_px(STRONG_NOTE, px), scale=px)
        elif display.logged_in:
            # With experience on the second row, the battery shrinks to a dot on the avatar.
            center = (origin[0] + 82 * scale, origin[1] + 82 * scale)
            draw_circle_filled(dl, center, 9 * scale, palette.bg_base)
            draw_circle_filled(dl, center, 6 * scale, tone_color(view.tone))
        if master is not None:
            self._draw_master_badge(dl, badge_rect, scale, hovered=master[1], alert=companion.badge_alert(),
                                    colors=palette)
        for cx, icon, hovered in ((362, _STATUS_MAIL_ICON, mail[1]), (428, _STATUS_MENU_ICON, menu[1])):
            self._draw_circle_action(
                dl, (origin[0] + cx * scale, origin[1] + 54 * scale), 28 * scale,
                icon=icon, hovered=hovered, icon_size=28 * scale, colors=palette,
            )
        menu_center = (origin[0] + 428 * scale, origin[1] + 54 * scale)
        if update_job is not None:
            t = None if reduced_motion() else animation_time(imgui.get_time())
            draw_update_ring(dl, menu_center, 29 * scale, update_job.fraction, update_presentation_colors(), scale, t)
        elif update.pending_dot:
            draw_update_dot(dl, (menu_center[0] + 19 * scale, menu_center[1] - 19 * scale), 6 * scale,
                            update_presentation_colors(), palette.bg_base)
        if unread:
            label = "99+" if unread > 99 else str(unread)
            imgui.push_font(self._font(app, "bold"), 14 * scale)
            try:
                text_width, text_height = imgui.calc_text_size(label)
                badge_width = max(22 * scale, text_width + 10 * scale)
                right, top = origin[0] + 393 * scale, origin[1] + 19 * scale
                lo, hi = (right - badge_width, top), (right, top + 22 * scale)
                draw_smooth_rect_filled(dl, (lo[0] - 2 * scale, lo[1] - 2 * scale),
                                       (hi[0] + 2 * scale, hi[1] + 2 * scale),
                                       imgui.get_color_u32(palette.bg_base), 13 * scale,
                                       target="controls")
                draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(palette.accent),
                                       11 * scale, target="controls")
                dl.add_text((lo[0] + (badge_width - text_width) * .5,
                             top + (22 * scale - text_height) * .5),
                            imgui.get_color_u32((1., 1., 1., 1.)), label)
            finally:
                imgui.pop_font()
        self.menu.draw()

    @staticmethod
    def _draw_master_badge(dl: imgui.DrawList, rect: tuple[tuple[float, float], tuple[float, float]], scale: float,
                           *, hovered: bool, alert: bool, colors: Palette) -> None:
        """Aurora's face on the avatar's corner, ringed white; an amber dot marks a reminder she has not told."""
        (x0, y0), (x1, y1) = rect
        center, radius = ((x0 + x1) * .5, (y0 + y1) * .5), (x1 - x0) * .5
        draw_circle_filled(dl, center, radius + 3 * scale, colors.bg_base)
        texture = TexturePool.get_tex_id(_MASTER_HEAD)
        if not TexturePool.is_placeholder_tex_id(texture):
            dl.add_image_rounded(texture, (x0, y0), (x1, y1), (0.0, 0.0), (1.0, 1.0),
                                 imgui.get_color_u32((1.0, 1.0, 1.0, 1.0)), radius)
        draw_circle(dl, center, radius, colors.accent if hovered else (1.0, 1.0, 1.0, 1.0), 2.4 * scale)
        if alert:
            dot = (center[0] + radius * .72, center[1] - radius * .72)
            draw_circle_filled(dl, dot, 7.5 * scale, colors.bg_base)
            draw_circle_filled(dl, dot, 5.5 * scale, colors.warning)

    @staticmethod
    def _battery_tooltip(view: WalletView, logged_in: bool, tucked: bool) -> str:
        """Exact balances over the rounded ones, then what clicking does and how Aurora comes and goes."""
        master = (_T("Summon Aurora: click her on your avatar, or drag the battery out") if tucked
                  else _T("Drag Aurora here to tuck her away"))
        if not logged_in:
            return _T("Sign in to see your balance") + "\n" + master
        credits = exact_credits(view.credits)
        cp = "--" if view.cp is None else format_genesis_cp(view.cp)
        lines = [_T("Tripo credits {credits} · Genesis CP {cp}").format(credits=credits, cp=cp)]
        if view.runway is not None and not math.isinf(view.runway):
            lines.append(_T("About {days} days at the recent pace").format(days=int(view.runway)))
        lines.extend((_T("Click to open the wallet"), master))
        return "\n".join(lines)

    @classmethod
    def draw_account_identity(
        cls,
        app: "AIStudio",
        origin: tuple[float, float],
        width: float,
        *,
        scale: float = 1.0,
        content_right: float | None = None,
        avatar_hovered: bool = False,
        experience_hovered: bool = False,
        tier_hovered: bool = False,
        progress: bool = True,
    ) -> tuple[float, float, float, float]:
        """Draw the shared account identity capsule without navigation buttons.

        Without ``progress`` the second row (the experience track) is left for
        the caller: the HUD draws the balance battery there, the account
        center's identity strip leaves it out.

        Account Center calls this directly, so nickname, avatar, tier,
        level, experience, fonts, badge colors, and theme response stay in
        lockstep with the viewport user-status bar.
        """
        scale = max(0.01, float(scale))
        data = user_account_display(app)
        theme = get_theme()
        palette = theme.palette
        progress_theme = theme.controls.progress
        dl = imgui.get_window_draw_list()

        def rect(x0: float, y0: float, x1: float, y1: float):
            return (
                (origin[0] + x0 * scale, origin[1] + y0 * scale),
                (origin[0] + x1 * scale, origin[1] + y1 * scale),
            )

        heavy_font = cls._font(app, "heavy")
        medium_font = cls._font(app, "medium")
        design_extent = max(345.0, float(width) / scale)
        pill_right = design_extent - 3.0
        capsule_min, capsule_max = rect(27, 14, pill_right, 94)
        rounding = _BAR_RADIUS * scale
        draw_smooth_rect_filled(
            dl,
            capsule_min,
            capsule_max,
            imgui.get_color_u32(palette.overlay_bar_bg),
            rounding,
            target="surfaces",
        )
        outer_min, outer_max = rect(24, 11, pill_right + 3, 97)
        draw_smooth_rect(
            dl,
            outer_min,
            outer_max,
            imgui.get_color_u32(palette.bg_base),
            rounding + 3 * scale,
            max(1.0, 3 * scale),
            target="surfaces",
        )
        draw_smooth_rect(
            dl,
            capsule_min,
            capsule_max,
            imgui.get_color_u32(palette.border),
            rounding,
            max(1.0, 1.5 * scale),
            target="surfaces",
        )

        avatar_center = (origin[0] + 51 * scale, origin[1] + 51 * scale)
        avatar_radius = 51 * scale
        dl.add_circle_filled(
            avatar_center,
            avatar_radius,
            imgui.get_color_u32(palette.bg_base),
            64,
        )
        avatar_min, avatar_max = rect(14, 14, 88, 88)
        dl.add_image_rounded(
            avatar_texture(data.avatar_icon,
                           fallback=(DEFAULT_AVATAR if data.logged_in else GUEST_AVATAR)),
            avatar_min,
            avatar_max,
            (0, 0),
            (1, 1),
            _status_avatar_tint(),
            37 * scale,
        )
        # Animate the color blend, not an already-opaque alpha, so the
        # original avatar hover breath remains visible in every theme.
        ring_blend = 0.35 + 0.15 * math.sin(imgui.get_time() * 3.0) if avatar_hovered else 0.0
        ring_col = _mix_color(
            account_ring_color(data, palette), account_ring_color(data, palette, True), ring_blend,
        )
        dl.add_circle(
            avatar_center,
            42 * scale,
            imgui.get_color_u32(ring_col),
            64,
            max(1.5, 6 * scale),
        )
        dl.add_circle(
            avatar_center,
            46.5 * scale,
            imgui.get_color_u32(palette.border),
            64,
            max(1.5, 3 * scale),
        )
        dl.add_circle(
            avatar_center,
            38.5 * scale,
            imgui.get_color_u32(palette.bg_base),
            64,
            max(1.0, scale),
        )

        username_size = 24 * scale
        username_x = _USERNAME_X
        available_right = pill_right - 34.0 if content_right is None else content_right
        username, tag, pro_x, pro_width = cls._name_tag_layout(
            data, available_right, scale, heavy_font)
        username_bounds = rect(username_x, 26, pro_x - _USERNAME_PRO_GAP, 52)
        if data.tier:
            pro_min, pro_max = rect(pro_x, 29, pro_x + pro_width, 50)
            pro_left = _mix_color(palette.danger, palette.bg_base, 0.08)
            pro_right = _mix_color(palette.danger, palette.text, 0.22)
            if tier_hovered:
                pro_left = _mix_color(pro_left, palette.accent_hovered, 0.18)
                pro_right = _mix_color(pro_right, palette.accent_hovered, 0.12)
            draw_smooth_gradient_rect_filled(
                dl,
                pro_min,
                pro_max,
                pro_left,
                pro_right,
                10.5 * scale,
                target="surfaces",
            )
            draw_smooth_rect(
                dl,
                pro_min,
                pro_max,
                imgui.get_color_u32(_with_alpha(palette.text, 0.36)),
                10.5 * scale,
                max(1.0, 2 * scale),
                target="surfaces",
            )

            if tier_hovered:
                draw_smooth_rect(
                    dl, pro_min, pro_max,
                    imgui.get_color_u32(_with_alpha(palette.danger, 0.72)),
                    10.5 * scale, max(1.0, scale), target="surfaces",
                )

        if progress:
            # Preserve the reference geometry even when the server has not yet
            # provided experience. Missing values leave an empty track.
            track_right = min(309.0, pill_right - 30.0)
            track_min, track_max = rect(118, 63, track_right, 81)
            draw_smooth_rect_filled(
                dl,
                track_min,
                track_max,
                imgui.get_color_u32(palette.bg_base),
                9 * scale,
                target="surfaces",
            )
            draw_smooth_rect(
                dl,
                track_min,
                track_max,
                imgui.get_color_u32(_with_alpha(palette.border, 0.86)),
                9 * scale,
                max(1.0, 1.5 * scale),
                target="surfaces",
            )
            fraction = min(1.0, max(0.0, data.current_xp / data.next_xp)) if data.has_experience else 0.0
            if fraction > 0.0:
                fill_color = progress_theme.value
                if experience_hovered:
                    fill_color = _mix_color(fill_color, palette.accent_hovered, 0.35)
                draw_smooth_rect_filled(
                    dl,
                    track_min,
                    (
                        track_min[0] + (track_max[0] - track_min[0]) * fraction,
                        track_max[1],
                    ),
                    imgui.get_color_u32(fill_color),
                    9 * scale,
                    target="surfaces",
                )
            if experience_hovered:
                draw_smooth_rect(
                    dl, track_min, track_max,
                    imgui.get_color_u32(_with_alpha(palette.accent_hovered, 0.55)),
                    9 * scale, max(1.0, 1.5 * scale), target="surfaces",
                )

        if data.logged_in and data.level > 0:
            level_min, level_max = rect(17, 83, 85, 104)
            level_left = _mix_color(palette.warning, palette.bg_base, 0.05)
            level_right = _mix_color(palette.warning, palette.text, 0.25)
            if experience_hovered:
                level_left = _mix_color(level_left, palette.accent_hovered, 0.12)
                level_right = _mix_color(level_right, palette.accent_hovered, 0.12)
            draw_smooth_gradient_rect_filled(
                dl,
                level_min,
                level_max,
                level_left,
                level_right,
                10.5 * scale,
                target="surfaces",
            )
            draw_smooth_rect(
                dl,
                level_min,
                level_max,
                imgui.get_color_u32(_with_alpha(palette.text, 0.36)),
                10.5 * scale,
                max(1.0, 2 * scale),
                target="surfaces",
            )

            if experience_hovered:
                draw_smooth_rect(
                    dl, level_min, level_max,
                    imgui.get_color_u32(_with_alpha(palette.warning, 0.78)),
                    10.5 * scale, max(1.0, scale), target="surfaces",
                )

        cls._text(
            dl,
            username_bounds,
            username,
            palette.text,
            username_size,
            font=heavy_font,
        )
        if progress:
            experience_text = f"{int(data.current_xp)}/{int(data.next_xp)}" if data.has_experience else "—/—"
            cls._text(dl, rect(129, 63, track_right, 81), experience_text,
                      palette.text, 20 * scale, font=medium_font)
        if data.tier:
            cls._text(dl, (pro_min, pro_max), tag, palette.text, username_size,
                      center=True, font=heavy_font)
        if data.logged_in and data.level > 0:
            cls._text(dl, (level_min, level_max), f"Lv.{data.level}",
                      _contrast_text(_mix_color(level_left, level_right, 0.5),
                                     palette.text, palette.bg_base),
                      username_size, center=True, font=heavy_font)
        return outer_min[0], outer_min[1], outer_max[0], outer_max[1]

    @classmethod
    def _name_tag_layout(cls, data, available_right: float, scale: float, font=None):
        """Keep the original PRO placement while accommodating local tags.

        Names and custom tags retain the original heading size. Long content
        gives space to the tag, then ellipsizes within its own hit rectangle.
        """
        if not data.tier:
            name = cls._fit_text(data.nickname, max(1.0, available_right - _USERNAME_X) * scale,
                                 24 * scale, font)
            return name, "", available_right + _USERNAME_PRO_GAP, 0.0
        size = 24 * scale
        tag_width = _PRO_WIDTH
        if data.tier != "PRO":
            measured = cls._measure_text(data.tier, size, font) / scale
            tag_width = min(140.0, max(_PRO_WIDTH, measured + 16.0))
        tag_width = min(tag_width, max(_PRO_WIDTH, available_right - _USERNAME_X - 48))
        name_limit = min(_USERNAME_MAX_X, available_right - tag_width)
        name_width = max(40.0, name_limit - _USERNAME_X - _USERNAME_PRO_GAP) * scale
        name = cls._fit_text(data.nickname, name_width, size, font)
        measured_name = cls._measure_text(name, size, font)
        tag_x = min(name_limit, _USERNAME_X + measured_name / scale + _USERNAME_PRO_GAP)
        tag = cls._fit_text(data.tier, (tag_width - 12) * scale, size, font)
        return name, tag, tag_x, tag_width

    def _button(
        self,
        identifier: str,
        pmin: tuple[float, float],
        pmax: tuple[float, float],
        *,
        tooltip: str,
        hover_key: str,
        covered: bool = False,
    ) -> tuple[bool, bool, bool]:
        """An invisible button; ``covered`` when an earlier button on top of it is hovered and takes the pointer."""
        size = (max(1.0, pmax[0] - pmin[0]), max(1.0, pmax[1] - pmin[1]))
        imgui.set_cursor_screen_pos(pmin)
        # A covered button stays silent: otherwise it and the button on top take turns
        # as the last hovered item and the hover sound plays every frame.
        clicked = CustomWidgets.invisible_button(identifier, size, hover_sound=not covered)
        hovered = bool(imgui.is_item_hovered()) and not covered
        active = bool(imgui.is_item_active())
        if hovered:
            imgui.set_mouse_cursor(imgui.MouseCursor.HAND)
        if not covered:
            draw_item_tooltip(
                self.app,
                tooltip,
                preferred="ABOVE",
                hover_key=hover_key,
                hover_delay_ms=BLENDER_TOOLTIP_DELAY_MS,
            )
        return clicked, hovered, active

    @staticmethod
    def _draw_circle_action(
        dl,
        center: tuple[float, float],
        radius: float,
        *,
        icon: str,
        hovered: bool,
        icon_size: float,
        colors=None,
    ) -> None:
        # Match the supplied 56x56 button artwork: dark fill, black outer
        # bezel, a restrained inner highlight, then the icon.  The previous
        # single white stroke read as a generic outlined button at large scale.
        ring_scale = max(0.01, radius / 28.0)
        if colors is None:
            colors = get_theme().palette
        draw_circle_filled(dl, center, radius, colors.bg_base)
        draw_circle_filled(
            dl, center, max(0.0, radius - 3.0 * ring_scale), colors.surface
        )
        # The source artwork places a soft highlight under the dark inner
        # bezel.  Draw it first so the bezel trims its outer edge.
        draw_circle(
            dl,
            center,
            max(0.0, radius - 8.0 * ring_scale),
            _with_alpha(colors.text, 0.16 if not hovered else 0.10),
            max(1.0, 4.0 * ring_scale),
        )
        inner_ring = colors.accent_hovered if hovered else colors.border
        draw_circle(
            dl,
            center,
            max(0.0, radius - 4.5 * ring_scale),
            inner_ring,
            max(1.0, 3.0 * ring_scale),
        )
        half = icon_size * 0.5
        pmin = (center[0] - half, center[1] - half)
        pmax = (center[0] + half, center[1] + half)
        dl.add_image_rounded(
            TexturePool.get_tex_id(icon),
            pmin,
            pmax,
            (0, 0),
            (1, 1),
            imgui.get_color_u32(colors.text),
            max(2.0, icon_size * 0.18),
        )

    @staticmethod
    def _text(dl, bounds, text: str, color, size: float, *, center: bool = False, font=None) -> None:
        pmin, pmax = bounds
        imgui.push_font(font, max(10.0, size))
        try:
            text_size = imgui.calc_text_size(text)
            x = pmin[0] + ((pmax[0] - pmin[0] - text_size[0]) * 0.5 if center else 0.0)
            y = pmin[1] + (pmax[1] - pmin[1] - text_size[1]) * 0.5
            dl.add_text((x, y), imgui.get_color_u32(color), text)
        finally:
            imgui.pop_font()

    @staticmethod
    def _fit_text(text: str, max_width: float, size: float, font=None) -> str:
        """Keep account nicknames inside the name slot at large HUD scale."""
        value = str(text or "").strip() or "Guest"
        imgui.push_font(font, max(10.0, size))
        try:
            if imgui.calc_text_size(value)[0] <= max_width:
                return value
            suffix = "..."
            if imgui.calc_text_size(suffix)[0] > max_width:
                return ""
            lo, hi = 0, len(value)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if imgui.calc_text_size(value[:mid] + suffix)[0] <= max_width:
                    lo = mid
                else:
                    hi = mid - 1
            return value[:lo] + suffix
        finally:
            imgui.pop_font()

    @staticmethod
    def _measure_text(text: str, size: float, font=None) -> float:
        imgui.push_font(font, max(10.0, size))
        try:
            return float(imgui.calc_text_size(text)[0])
        finally:
            imgui.pop_font()

    @staticmethod
    def _font(app: "AIStudio", weight: str):
        """Use the same loaded InfHeart Sans SC faces as the main Studio panels."""
        manager = getattr(app, "font_manager", None)
        return getattr(manager, f"{weight}_font", None) if manager is not None else None

    @staticmethod
    def _username(app: "AIStudio") -> str:
        return user_account_display(app).nickname


__all__ = ["UserAccountDisplay", "UserStatusBar", "user_account_display"]
