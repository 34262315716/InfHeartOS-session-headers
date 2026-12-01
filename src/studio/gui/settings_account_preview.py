"""Reusable account-center previews for the native settings gallery.

The gallery needs a stable visual fixture for both account states, but the
fixture must not depend on the live account store.  This module therefore
owns only drawing and hit testing.  ``state`` is an explicit demo value and
all actions are returned to the caller instead of mutating preferences.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from slimgui import imgui

from ...i18n import _T
from .app.themes import get_theme
from .paint import draw_centered_icon, draw_smooth_rect, draw_smooth_rect_filled
from .texture import TexturePool
from .widgets import CustomWidgets


Point = tuple[float, float]
AccountPreviewState = Literal["signed_in", "signed_out"]

SIGNED_IN: AccountPreviewState = "signed_in"
SIGNED_OUT: AccountPreviewState = "signed_out"


@dataclass(frozen=True)
class AccountPreviewResult:
    """Result of one account preview frame.

    ``action`` is empty when no button was pressed.  Keeping the event as a
    value makes the sample safe to reuse in a gallery or a test harness: the
    caller decides whether an action should change local demo state, while
    this renderer never touches Blender preferences or the account store.
    """

    action: str = ""
    signed_in: bool = False
    height: float = 0.0

    def was_clicked(self, action: str) -> bool:
        """Return whether ``action`` was pressed during this draw call."""
        return self.action == str(action)


def _color(theme, name: str, fallback: tuple[float, float, float, float]):
    value = getattr(theme.palette, name, None)
    return value if value is not None else fallback


def _text(
    dl: imgui.DrawList,
    position: Point,
    value: str,
    color,
    *,
    size: float | None = None,
) -> None:
    """Draw text without leaking a temporary font scope to the caller."""
    value = _T(str(value))
    packed = imgui.get_color_u32(color)
    if size is None:
        dl.add_text(position, packed, value)
        return
    dl.add_text(imgui.get_font(), float(size), position, packed, value)


def _draw_surface(
    dl: imgui.DrawList,
    lo: Point,
    hi: Point,
    *,
    fill,
    edge,
    radius: float,
) -> None:
    draw_smooth_rect_filled(
        dl, lo, hi, imgui.get_color_u32(fill), radius, target="surfaces",
    )
    draw_smooth_rect(
        dl, lo, hi, imgui.get_color_u32(edge), radius, 1.0, target="surfaces",
    )


def _draw_texture_fit(
    dl: imgui.DrawList,
    icon: str,
    lo: Point,
    hi: Point,
    *,
    rounding: float = 0.0,
    tint=(1.0, 1.0, 1.0, 1.0),
) -> None:
    """Fit a packaged artwork texture while preserving its source ratio."""
    texture_id = TexturePool.get_tex_id(icon)
    texture = TexturePool.get_tex(texture_id)
    width = float(getattr(texture, "width", 1.0) or 1.0)
    height = float(getattr(texture, "height", 1.0) or 1.0)
    area_width = max(1.0, hi[0] - lo[0])
    area_height = max(1.0, hi[1] - lo[1])
    source_aspect = width / max(1.0, height)
    target_aspect = area_width / area_height
    if source_aspect > target_aspect:
        draw_width, draw_height = area_width, area_width / source_aspect
    else:
        draw_width, draw_height = area_height * source_aspect, area_height
    left = lo[0] + (area_width - draw_width) * 0.5
    top = lo[1] + (area_height - draw_height) * 0.5
    pmin, pmax = (left, top), (left + draw_width, top + draw_height)
    packed = imgui.get_color_u32(tint)
    if rounding > 0.0 and hasattr(dl, "add_image_rounded"):
        # Keep the source ratio even when the artwork is rounded.  Rounding
        # the destination fit rectangle avoids stretching portrait artwork to
        # the entire hero well.
        dl.add_image_rounded(texture_id, pmin, pmax, (0.0, 0.0), (1.0, 1.0), packed, rounding)
    else:
        dl.add_image(texture_id, pmin, pmax, (0.0, 0.0), (1.0, 1.0), packed)


def _draw_avatar(
    dl: imgui.DrawList,
    lo: Point,
    hi: Point,
    *,
    icon: str = "illustrations/agent/avatar",
    radius: float = 0.0,
) -> None:
    """Draw the demo portrait from TexturePool with a quiet outline."""
    texture_id = TexturePool.get_tex_id(icon)
    pmin, pmax = lo, hi
    if radius > 0.0 and hasattr(dl, "add_image_rounded"):
        dl.add_image_rounded(
            texture_id, pmin, pmax, (0.0, 0.0), (1.0, 1.0),
            imgui.get_color_u32((1.0, 1.0, 1.0, 1.0)), radius,
        )
    else:
        dl.add_image(texture_id, pmin, pmax)


def _draw_action_button(
    ident: str,
    label: str,
    position: Point,
    width: float,
    *,
    primary: bool = False,
    icon: str | None = None,
    height: float = 40.0,
    fill=None,
    hovered=None,
    active=None,
    label_color=None,
) -> bool:
    """Place a themed native button at an absolute position and return its event.

    The gallery intentionally uses the same button implementation as Studio,
    but the account preview needs one design-specific orange action.  Styling
    is scoped to this call so the surrounding settings controls keep their
    normal palette.
    """
    theme = get_theme()
    if fill is None:
        control = theme.controls.buttons.primary if primary else theme.controls.buttons.secondary
        fill = control.fill.normal
        hovered = control.fill.hovered
        active = control.fill.pressed
        label_color = control.label.normal
    else:
        hovered = hovered if hovered is not None else fill
        active = active if active is not None else fill
        label_color = label_color if label_color is not None else theme.palette.text
    imgui.set_cursor_screen_pos(position)
    imgui.push_style_color(imgui.Col.BUTTON, fill)
    imgui.push_style_color(imgui.Col.BUTTON_HOVERED, hovered)
    imgui.push_style_color(imgui.Col.BUTTON_ACTIVE, active)
    imgui.push_style_color(imgui.Col.TEXT, label_color)
    imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, float(theme.radius.control_inner))
    try:
        if icon:
            clicked = CustomWidgets.icon_label_button(
                icon,
                _T(label),
                align="CENTER",
                size=(max(1.0, float(width)), max(1.0, float(height))),
                isize=15.0,
                col=label_color,
                sound_key="account_primary" if primary else "account_action",
            )
        else:
            clicked = CustomWidgets.button(
                f"{_T(label)}##settings_account_{ident}",
                (max(1.0, float(width)), max(1.0, float(height))),
                sound_key="account_primary" if primary else "account_action",
            )
    finally:
        imgui.pop_style_var()
        imgui.pop_style_color(4)
    return bool(clicked)


def _draw_icon(
    dl: imgui.DrawList,
    icon: str,
    lo: Point,
    hi: Point,
    tint,
    *,
    size: float = 16.0,
) -> None:
    """Draw a packaged Material Symbol in a bounded native surface."""
    draw_centered_icon(dl, lo, hi, icon, (size, size), tint)


def _draw_rule(dl: imgui.DrawList, left: float, right: float, y: float, color) -> None:
    dl.add_line((left, y), (right, y), imgui.get_color_u32(color), 1.0)


def _draw_section_heading(
    dl: imgui.DrawList,
    left: float,
    y: float,
    title: str,
    muted,
) -> None:
    _text(dl, (left + 2.0, y), title, muted, size=12.0)


def _draw_account_row(
    dl: imgui.DrawList,
    left: float,
    right: float,
    y: float,
    label: str,
    detail: str,
    *,
    muted,
    text,
    edge,
    icon: str | None = None,
    value: str | None = None,
) -> None:
    """Draw a flat settings row; rows are deliberately not nested cards."""
    if icon:
        _draw_icon(dl, icon, (left, y + 15.0), (left + 28.0, y + 43.0), muted, size=17.0)
        text_left = left + 38.0
    else:
        text_left = left
    _text(dl, (text_left, y + 11.0), label, text, size=13.0)
    _text(dl, (text_left, y + 32.0), detail, muted, size=11.0)
    if value:
        value_width = float(imgui.calc_text_size(_T(value))[0])
        _text(dl, (right - value_width - 22.0, y + 22.0), value, muted, size=11.0)
        _draw_icon(dl, "material_symbols/expand_more", (right - 19.0, y + 16.0), (right, y + 44.0), muted, size=13.0)
    _draw_rule(dl, left, right, y + 62.0, edge)


def _normalized_state(state: str) -> AccountPreviewState:
    """Normalize the gallery's friendly welcome alias to a demo state."""
    normalized = str(state).strip().lower()
    return SIGNED_OUT if normalized in {"signed_out", "welcome", "guest"} else SIGNED_IN


def _compact_width(width: float) -> bool:
    """Use the stacked sample below the design's two-column breakpoint."""
    return float(width) < 600.0


def _account_colors(theme):
    """Resolve the account preview's dark surfaces from the active theme."""
    return {
        "edge": _color(theme, "border", (0.216, 0.224, 0.224, 1.0)),
        "divider": _color(theme, "divider", (0.216, 0.224, 0.224, 1.0)),
        "surface": _color(theme, "surface", (0.149, 0.153, 0.153, 1.0)),
        "field": _color(theme, "bg_base", (0.098, 0.106, 0.106, 1.0)),
        "text": _color(theme, "text", (0.953, 0.957, 0.957, 1.0)),
        "muted": _color(theme, "text_muted", (0.667, 0.682, 0.694, 1.0)),
        "accent": _color(theme, "accent", (0.737, 0.949, 0.043, 1.0)),
        "success": _color(theme, "success", (0.525, 0.804, 0.655, 1.0)),
        "orange": (0.859, 0.463, 0.047, 1.0),
        "orange_hover": (0.965, 0.565, 0.098, 1.0),
        "orange_active": (0.698, 0.318, 0.024, 1.0),
        "orange_text": (1.0, 1.0, 1.0, 1.0),
    }


def _draw_identity_pill(
    dl: imgui.DrawList,
    origin: Point,
    width: float,
    height: float,
    *,
    display_name: str,
    status: str,
    colors: dict,
) -> None:
    """Draw the horizontal account identity capsule from the approved design."""
    x, y = origin
    radius = min(height * 0.5, 42.0)
    draw_smooth_rect_filled(
        dl, (x, y), (x + width, y + height),
        imgui.get_color_u32(colors["field"]), radius, target="surfaces",
    )
    draw_smooth_rect(
        dl, (x, y), (x + width, y + height),
        imgui.get_color_u32(colors["edge"]), radius, 2.0, target="surfaces",
    )
    avatar_size = min(65.0, height - 12.0)
    avatar_x = x + 8.0
    avatar_y = y + (height - avatar_size) * 0.5
    center = (avatar_x + avatar_size * 0.5, avatar_y + avatar_size * 0.5)
    dl.add_circle_filled(
        center, avatar_size * 0.5 + 3.0, imgui.get_color_u32(colors["field"]), 40,
    )
    dl.add_circle(
        center, avatar_size * 0.5, imgui.get_color_u32(colors["accent"]), 40, 5.0,
    )
    _draw_avatar(
        dl,
        (avatar_x + 6.0, avatar_y + 6.0),
        (avatar_x + avatar_size - 6.0, avatar_y + avatar_size - 6.0),
        radius=max(1.0, avatar_size * 0.5 - 6.0),
    )
    copy_x = avatar_x + avatar_size + 13.0
    available = max(80.0, width - (copy_x - x) - 16.0)
    name = str(display_name).strip() or "只剩一瓶辣椒酱"
    # The gallery passes an English placeholder for historical reasons.  The
    # approved settings sample deliberately uses a Chinese demo identity, so
    # keep Latin placeholder data from leaking into the visual fixture.
    if name == "Sunkan Wei" or name.isascii():
        name = "只剩一瓶辣椒酱"
    _text(dl, (copy_x, y + 19.0), name, colors["text"], size=14.0)
    status_width = min(available, max(125.0, float(imgui.calc_text_size(_T(status))[0]) + 20.0))
    status_y = y + height - 31.0
    draw_smooth_rect_filled(
        dl, (copy_x - 5.0, status_y), (copy_x - 5.0 + status_width, status_y + 22.0),
        imgui.get_color_u32(colors["surface"]), 11.0, target="surfaces",
    )
    _text(dl, (copy_x + 5.0, status_y + 4.0), status, colors["muted"], size=11.0)


def _draw_account_sections(
    origin: Point,
    width: float,
    start_y: float,
    *,
    identifier: str,
    colors: dict,
    compact: bool,
) -> tuple[bool, float]:
    """Draw account profile/balance rows and return ``(manage_clicked, bottom)``."""
    dl = imgui.get_window_draw_list()
    x, y = origin
    left = x + (16.0 if compact else 2.0)
    right = x + width - (16.0 if compact else 2.0)
    if compact:
        row_width = max(1.0, right - left)
    else:
        row_width = max(1.0, right - left)

    section_y = start_y
    _draw_section_heading(dl, left, section_y, "账户资料", colors["muted"])
    profile_y = section_y + 18.0
    _draw_account_row(
        dl, left, right, profile_y,
        "账户资料", "管理账户头像和显示名称",
        muted=colors["muted"], text=colors["text"], edge=colors["divider"],
        icon="material_symbols/edit",
    )
    button_width = min(128.0, max(104.0, row_width * 0.30))
    manage = _draw_action_button(
        f"{identifier}:manage", "查看账户", (right - button_width, profile_y + 13.0),
        button_width, icon="material_symbols/edit", height=36.0,
    )

    balance_heading_y = profile_y + 78.0
    _draw_section_heading(dl, left, balance_heading_y, "余额与使用", colors["muted"])
    row_y = balance_heading_y + 18.0
    balance_rows = (
        ("Tripo 积分", "由账户服务提供实际余额。", "登录后显示", "material_symbols/task_alt"),
        ("创世 CP", "由账户服务提供实际余额。", "登录后显示", "material_symbols/dashboard_customize"),
        ("账户中心", "充值、兑换和使用记录继续由现有账户中心处理。", "查看账户", "material_symbols/door_open"),
    )
    for label, detail, value, icon in balance_rows:
        _draw_account_row(
            dl, left, right, row_y, label, detail,
            muted=colors["muted"], text=colors["text"], edge=colors["divider"],
            icon=icon, value=value,
        )
        row_y += 64.0
    return bool(manage), row_y


def account_preview_height(
    width: float,
    state: str = SIGNED_IN,
    height: float = 292.0,
) -> float:
    """Return the minimum height needed by the preview at ``width``.

    The redesign has two distinct vertical rhythms.  A wide welcome view
    needs room for the portrait and Chinese value list, while the signed-in
    view needs room for its two flat information sections.  Narrow gallery
    columns stack those same pieces and therefore receive a larger minimum.
    Callers can use this before laying out content below the preview;
    ``draw_account_preview`` applies the same measurement internally.
    """
    safe_width = max(220.0, float(width))
    requested = max(1.0, float(height))
    if not _compact_width(safe_width):
        return max(requested, 464.0)
    return max(requested, 610.0 if _normalized_state(state) == SIGNED_IN else 566.0)


def _draw_compact_signed_out(
    origin: Point,
    width: float,
    height: float,
    *,
    identifier: str,
) -> AccountPreviewResult:
    """Draw the narrow welcome state with the artwork above the copy."""
    theme = get_theme()
    colors = _account_colors(theme)
    dl = imgui.get_window_draw_list()
    radius = min(float(theme.radius.card), 15.0)
    x, y = origin
    inset = 16.0
    left = x + inset
    right = x + width - inset
    content_width = max(1.0, right - left)
    _draw_surface(
        dl, (x, y), (x + width, y + height),
        fill=colors["surface"], edge=colors["edge"], radius=radius,
    )

    art_height = min(170.0, max(136.0, width * 0.38))
    art_min = (left, y + inset)
    art_max = (right, art_min[1] + art_height)
    _draw_surface(
        dl, art_min, art_max,
        fill=colors["field"], edge=colors["edge"], radius=11.0,
    )
    _draw_texture_fit(
        dl, "illustrations/welcome/opening",
        (art_min[0] + 8.0, art_min[1] + 8.0),
        (art_max[0] - 8.0, art_max[1] - 8.0),
        rounding=8.0,
    )

    copy_y = art_max[1] + 15.0
    code_width = min(content_width, 168.0)
    draw_smooth_rect_filled(
        dl, (left, copy_y), (left + code_width, copy_y + 27.0),
        imgui.get_color_u32(colors["field"]), 14.0, target="surfaces",
    )
    _draw_icon(
        dl, "material_symbols/dashboard_customize",
        (left + 8.0, copy_y + 5.0), (left + 26.0, copy_y + 23.0),
        colors["text"], size=13.0,
    )
    _text(dl, (left + 32.0, copy_y + 7.0), "代号：无限之心", colors["muted"], size=11.0)
    _text(dl, (left, copy_y + 42.0), "像玩游戏那样创作", colors["text"], size=22.0)

    bullet_y = copy_y + 80.0
    for index, line in enumerate((
        "直达交付的一站式 AI 超级框架",
        "完美契合 Blender 的智能体集群",
        "汇聚全球各类顶尖生成式服务",
        "体力型工作全自动批量处理",
        "创意型工作灵感启发 & 辅助规划",
    )):
        cy = bullet_y + index * 21.0
        dl.add_circle_filled(
            (left + 4.0, cy + 7.0), 2.5, imgui.get_color_u32(colors["accent"]),
        )
        _text(dl, (left + 15.0, cy), line, colors["muted"], size=11.0)

    button_h = 44.0
    button_y = y + height - (button_h + 14.0)
    sign_in = _draw_action_button(
        f"{identifier}:sign-in", "登录 / 注册", (left, button_y), content_width,
        primary=True, icon="material_symbols/door_open", height=button_h,
        fill=colors["orange"], hovered=colors["orange_hover"],
        active=colors["orange_active"], label_color=colors["orange_text"],
    )
    # ``learn_more`` remains a recognized legacy action for callers that used
    # the earlier gallery fixture, but the approved welcome card intentionally
    # has one clear primary action and no secondary button.
    learn = False
    return AccountPreviewResult(
        action="sign_in" if sign_in else "learn_more" if learn else "",
        signed_in=False,
    )


def _draw_compact_signed_in(
    origin: Point,
    width: float,
    height: float,
    *,
    identifier: str,
    display_name: str,
    handle: str,
) -> AccountPreviewResult:
    """Draw the narrow signed-in state as a pill followed by flat sections."""
    theme = get_theme()
    colors = _account_colors(theme)
    dl = imgui.get_window_draw_list()
    radius = min(float(theme.radius.card), 15.0)
    x, y = origin
    inset = 16.0
    content_width = max(1.0, width - 2.0 * inset)
    _draw_surface(
        dl, (x, y), (x + width, y + height),
        fill=colors["surface"], edge=colors["edge"], radius=radius,
    )
    pill_y = y + inset
    _draw_identity_pill(
        dl, (x + inset, pill_y), content_width, 86.0,
        display_name=display_name, status="余额暂未获取", colors=colors,
    )
    actions_y = pill_y + 98.0
    if content_width >= 286.0:
        half = (content_width - 8.0) * 0.5
        reset = _draw_action_button(
            f"{identifier}:reset", "重置 LLM 密钥", (x + inset, actions_y), half,
            icon="material_symbols/rotate_left", height=38.0,
            fill=colors["surface"], hovered=colors["field"], active=colors["field"],
            label_color=colors["text"],
        )
        sign_out = _draw_action_button(
            f"{identifier}:sign-out", "登出", (x + inset + half + 8.0, actions_y), half,
            icon="material_symbols/door_open", height=38.0,
            fill=colors["surface"], hovered=colors["field"], active=colors["field"],
            label_color=colors["text"],
        )
    else:
        reset = _draw_action_button(
            f"{identifier}:reset", "重置 LLM 密钥", (x + inset, actions_y), content_width,
            icon="material_symbols/rotate_left", height=38.0,
            fill=colors["surface"], hovered=colors["field"], active=colors["field"],
            label_color=colors["text"],
        )
        sign_out = _draw_action_button(
            f"{identifier}:sign-out", "登出", (x + inset, actions_y + 44.0), content_width,
            icon="material_symbols/door_open", height=38.0,
            fill=colors["surface"], hovered=colors["field"], active=colors["field"],
            label_color=colors["text"],
        )
    sections_y = actions_y + (46.0 if content_width >= 286.0 else 90.0)
    manage, _ = _draw_account_sections(
        (x, y), width, sections_y - y + y,
        identifier=identifier, colors=colors, compact=True,
    )
    action = "manage_account" if manage else "reset_key" if reset else "sign_out" if sign_out else ""
    return AccountPreviewResult(action=action, signed_in=True)


def _draw_signed_out(
    origin: Point,
    width: float,
    height: float,
    *,
    identifier: str,
) -> AccountPreviewResult:
    """Draw the wide welcome state with the artwork on the left."""
    theme = get_theme()
    colors = _account_colors(theme)
    dl = imgui.get_window_draw_list()
    radius = min(float(theme.radius.card), 15.0)
    x, y = origin
    inset = 17.0
    gap = 22.0
    _draw_surface(
        dl, (x, y), (x + width, y + height),
        fill=colors["surface"], edge=colors["edge"], radius=radius,
    )
    inner_left = x + inset
    inner_top = y + inset
    inner_bottom = y + height - inset
    art_width = min(max(220.0, width * 0.43), 360.0)
    art_min = (inner_left, inner_top)
    art_max = (inner_left + art_width, inner_bottom)
    _draw_surface(
        dl, art_min, art_max,
        fill=colors["field"], edge=colors["edge"], radius=11.0,
    )
    _draw_texture_fit(
        dl, "illustrations/welcome/opening",
        (art_min[0] + 8.0, art_min[1] + 8.0),
        (art_max[0] - 8.0, art_max[1] - 8.0),
        rounding=8.0,
    )

    copy_x = art_max[0] + gap
    copy_right = x + width - inset
    copy_width = max(168.0, copy_right - copy_x)
    code_width = min(copy_width, 168.0)
    draw_smooth_rect_filled(
        dl, (copy_x, inner_top + 4.0), (copy_x + code_width, inner_top + 31.0),
        imgui.get_color_u32(colors["field"]), 14.0, target="surfaces",
    )
    _draw_icon(
        dl, "material_symbols/dashboard_customize",
        (copy_x + 8.0, inner_top + 9.0), (copy_x + 26.0, inner_top + 27.0),
        colors["text"], size=13.0,
    )
    _text(dl, (copy_x + 32.0, inner_top + 11.0), "代号：无限之心", colors["muted"], size=11.0)
    _text(dl, (copy_x, inner_top + 51.0), "像玩游戏那样创作", colors["text"], size=25.0)
    bullet_y = inner_top + 101.0
    for index, line in enumerate((
        "直达交付的一站式 AI 超级框架",
        "完美契合 Blender 的智能体集群",
        "汇聚全球各类顶尖生成式服务",
        "体力型工作全自动批量处理",
        "创意型工作灵感启发 & 辅助规划",
    )):
        cy = bullet_y + index * 24.0
        dl.add_circle_filled(
            (copy_x + 4.0, cy + 7.0), 2.5, imgui.get_color_u32(colors["accent"]),
        )
        _text(dl, (copy_x + 15.0, cy), line, colors["muted"], size=11.0)

    button_y = y + height - inset - 45.0
    # The reference welcome card has one full-width primary action in both
    # wide and narrow layouts; keeping the width tied to the copy column also
    # avoids a breakpoint-specific control jump.
    sign_in = _draw_action_button(
        f"{identifier}:sign-in", "登录 / 注册", (copy_x, button_y), max(1.0, copy_width),
        primary=True, icon="material_symbols/door_open", height=45.0,
        fill=colors["orange"], hovered=colors["orange_hover"],
        active=colors["orange_active"], label_color=colors["orange_text"],
    )
    learn = False
    return AccountPreviewResult(
        action="sign_in" if sign_in else "learn_more" if learn else "",
        signed_in=False,
    )


def _draw_signed_in(
    origin: Point,
    width: float,
    height: float,
    *,
    identifier: str,
    display_name: str,
    handle: str,
) -> AccountPreviewResult:
    """Draw the wide signed-in state with a horizontal identity capsule."""
    theme = get_theme()
    colors = _account_colors(theme)
    dl = imgui.get_window_draw_list()
    x, y = origin
    inset = 17.0
    hero_height = 112.0
    action_width = 118.0
    gap = 8.0
    hero_left = x + inset
    hero_width = width - 2.0 * inset
    _draw_surface(
        dl, (x, y), (x + width, y + hero_height),
        fill=colors["surface"], edge=colors["edge"], radius=15.0,
    )
    pill_width = max(240.0, hero_width - 2.0 * action_width - gap - 8.0)
    _draw_identity_pill(
        dl, (hero_left, y + 13.0), pill_width, 86.0,
        display_name=display_name, status="余额暂未获取", colors=colors,
    )
    actions_x = hero_left + pill_width + gap
    reset = _draw_action_button(
        f"{identifier}:reset", "重置 LLM 密钥", (actions_x, y + 18.0), action_width,
        icon="material_symbols/rotate_left", height=36.0,
        fill=colors["surface"], hovered=colors["field"], active=colors["field"],
        label_color=colors["text"],
    )
    sign_out = _draw_action_button(
        f"{identifier}:sign-out", "登出", (actions_x, y + 61.0), action_width,
        icon="material_symbols/door_open", height=36.0,
        fill=colors["surface"], hovered=colors["field"], active=colors["field"],
        label_color=colors["text"],
    )
    manage, _ = _draw_account_sections(
        (x, y), width, y + hero_height + 20.0,
        identifier=identifier, colors=colors, compact=False,
    )
    action = "manage_account" if manage else "reset_key" if reset else "sign_out" if sign_out else ""
    return AccountPreviewResult(action=action, signed_in=True)


def draw_account_preview(
    origin: Point,
    width: float,
    *,
    state: str = SIGNED_IN,
    height: float = 292.0,
    identifier: str = "account-preview",
    display_name: str = "Sunkan Wei",
    handle: str = "@sunkan",
) -> AccountPreviewResult:
    """Draw a fixed signed-in or signed-out account-center hero.

    ``origin`` and ``width`` are screen coordinates/physical pixels, matching
    other gallery helpers.  The function restores the cursor to the panel's
    bottom edge and always returns an :class:`AccountPreviewResult`.

    Accepted demo states are ``signed_in`` and ``signed_out``; ``welcome`` is
    accepted as a friendly alias for ``signed_out`` so callers can expose the
    same label used by the settings sample.
    """
    normalized = _normalized_state(state)
    safe_width = max(220.0, float(width))
    safe_height = account_preview_height(safe_width, normalized, height)
    if _compact_width(safe_width) and normalized == SIGNED_OUT:
        result = _draw_compact_signed_out(origin, safe_width, safe_height, identifier=identifier)
    elif _compact_width(safe_width):
        result = _draw_compact_signed_in(
            origin,
            safe_width,
            safe_height,
            identifier=identifier,
            display_name=display_name,
            handle=handle,
        )
    elif normalized == SIGNED_OUT:
        result = _draw_signed_out(origin, safe_width, safe_height, identifier=identifier)
    else:
        result = _draw_signed_in(
            origin,
            safe_width,
            safe_height,
            identifier=identifier,
            display_name=display_name,
            handle=handle,
        )
    imgui.set_cursor_screen_pos((origin[0], origin[1] + safe_height))
    return AccountPreviewResult(result.action, result.signed_in, safe_height)


__all__ = [
    "AccountPreviewResult",
    "AccountPreviewState",
    "SIGNED_IN",
    "SIGNED_OUT",
    "account_preview_height",
    "draw_account_preview",
]
