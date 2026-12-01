"""Persistent viewport command bar attached to the active role."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

from slimgui import imgui

from ..agent.config import ROLE_COMMAND_SLOT_COUNT
from ..agent.roles import (
    Command,
    RoleDefinition,
    active_locale,
    localized as localized_content,
    role_talent_ids,
    role_talents,
)
from ..agent.terminology import role_display
from ..agent.ui.slot_visuals import (
    draw_action_bar_backdrop,
    draw_command_slot_visual,
    draw_role_slot_visual,
    draw_talent_slot_visual,
)
from ..gui.app.scale import GLOBAL_SCALE
from ..gui.app.style_scopes import push_shell_window
from ..gui.app.themes import get_theme
from ..gui.material_symbols import material_icon
from ..gui.paint import (
    BoxStyle,
    WidgetState,
    draw_centered_icon,
    draw_ellipsized_text,
    draw_smooth_rect_filled,
    paint_box,
    stroke_layers,
)
from ..gui.panel_transition import PanelEntranceEdge, panel_entrance_state
from ..gui.panel_resize import draw_window_drag_handle
from ..gui.scene_surfaces import scene_button
from ..gui.settings_surfaces import draw_settings_selection_rim
from ..gui.texture import TexturePool
from ..gui.tooltip import draw_text_tooltip, request_item_tooltip
from ..gui.widgets import CustomWidgets, mouse_hovering_rect
from ..gui.window_bounds import get_scene_content_rect, get_viewport_safe_rect
from ...i18n import _T

if TYPE_CHECKING:
    from ..agent.roles import RoleSystem
    from ..agent.sessions import Session
    from ..panels.app import AIStudio

"""Reference artwork geometry (the supplied SVG is 1179 x 204 px).

The visible control surface occupies the first 154 px of that artwork; the
remaining 50 px are annotation labels and are intentionally not part of the
runtime bar.  Keeping these values in one place makes the responsive scale a
single uniform transform instead of allowing each group to drift.
"""

_REFERENCE_WIDTH = 1179.0
_REFERENCE_HEIGHT = 154.0
_ROLE_OUTER = (0.0, 0.0, 154.0, 154.0)
_IDENTITY_PANEL = (13.0, 24.0, 255.0, 130.0)
_TALENT_OUTER = (159.0, 34.0, 245.0, 120.0)
_COMMAND_PANEL = (263.0, 24.0, 1179.0, 130.0)
_COMMAND_SLOT_SIZE = 86.0
_COMMAND_SLOT_STEP = 90.0
_COMMAND_SLOT_FIRST_X = 273.0
_COMMAND_SLOT_Y = 34.0
# Keep the trailing inset equal to the 10-unit leading inset in the reference.
_COMMAND_PANEL_SIDE_PADDING = 10.0
_REFERENCE_BORDER = 3.0
_TALENT_LABEL_SIZE = 24.0
_BAR_UI_SCALE = 0.82
_BAR_MIN_FIT_RATIO = 0.75
_PICKER_WIDTH = 380.0
_PICKER_MAX_HEIGHT = 520.0
_PICKER_GAP = 6.0
_ROLE_ROW_HEIGHT = 54.0
_ROLE_AVATAR_ICON = "illustrations/agent/avatar"
_PICKER_THEME = None
_PICKER_ROW_STYLES = ()


def _command_bar_dimensions(width: float, height: float, *, scene_mode: bool, scrollbar_height: float,
                            reference_width: float = _REFERENCE_WIDTH):
    """Fit moderate shortages before using scrolling at a readable minimum."""
    width, height = max(1.0, width), max(1.0, height)
    scale = GLOBAL_SCALE * _BAR_UI_SCALE
    fit_scale = min((width - 4.0) / reference_width, (height - 4.0) / _REFERENCE_HEIGHT)
    if scene_mode:
        scale = min(scale, max(0.01, fit_scale))
    else:
        scale = min(scale, max(scale * _BAR_MIN_FIT_RATIO, fit_scale))
    content_w, content_h = reference_width * scale, _REFERENCE_HEIGHT * scale
    overflow_x = not scene_mode and content_w > width
    bar_w = min(content_w, width)
    bar_h = min(content_h + (scrollbar_height if overflow_x else 0.0), height)
    return scale, bar_w, bar_h, content_w, content_h, overflow_x


def _visible_command_indices(slots, *, editing=False):
    """Keep original indices so compacting never changes command identity."""
    if editing:
        return tuple(range(len(slots)))
    occupied = tuple(index for index, entry in enumerate(slots) if entry is not None)
    empty = next((index for index, entry in enumerate(slots) if entry is None), None)
    return occupied + ((empty,) if empty is not None else ())


def _picker_row_styles(theme):
    """Cache theme-only row skins; interaction and font metrics stay live."""
    global _PICKER_THEME, _PICKER_ROW_STYLES
    if _PICKER_THEME is not theme:
        item = theme.controls.dropdown.popup_item
        _PICKER_ROW_STYLES = (
            BoxStyle(theme.radius.control_inner, item.fill, stroke_layers(item.stroke)),
            BoxStyle(theme.radius.control_inner, theme.controls.buttons.primary.fill)
            if theme.name == "neon" else BoxStyle(
                theme.radius.control_inner, theme.palette.surface_hovered,
                ((theme.palette.accent, 1.0),)),
        )
        _PICKER_THEME = theme
    return _PICKER_ROW_STYLES


def _content(item: object, field: str) -> str:
    return localized_content(item, field, active_locale())


def _role_avatar_icon(role: object | None) -> str:
    """Return a stable portrait key for the role slot and picker rows."""
    icon = getattr(role, "icon", "") if role is not None else ""
    return str(icon).strip() or _ROLE_AVATAR_ICON


class RoleCommandBar:
    """一个 Studio 实例持有一个; 状态(显隐/位置)全部来自用户配置。"""

    def __init__(self) -> None:
        self.window_rect = None
        # 拖动中的临时中心比例坐标; 松手时写回配置并清空
        self._drag_ratio: tuple[float, float] | None = None
        self._was_dragging = False
        self._editing_slots = False
        self._reveal_pending = False
        self.visible_slot_indices = ()
        self.slot_rects = {}
        self._role_popup_requested = False
        self._talent_popup_requested = False
        self._picker_positions: dict[str, tuple[float, float]] = {}
        self._cached_role_id = ""
        self._cached_role_state_id = ""
        self._cached_profile_revision = -1
        self._cached_active_role = None
        self._cached_role_state = None
        self._cached_equipped_talents = ()
        self._cached_slot_signature: tuple[str | None, ...] = ()
        self._cached_resolved_slots: tuple[tuple[str, "Command | None"] | None, ...] = (
            None,
        ) * ROLE_COMMAND_SLOT_COUNT

    def _refresh_hero(self, session: "Session | None", registry: "RoleSystem", profile_revision: int) -> None:
        """Cache only the viewed session's identity and exact persistent instance."""
        active_role_id = session.role_id if session is not None else ""
        active_state_id = session.role_state_id if session is not None else ""
        if (
            active_role_id != self._cached_role_id
            or active_state_id != self._cached_role_state_id
            or profile_revision != self._cached_profile_revision
        ):
            self._cached_active_role = (
                registry.registry.find_role(active_role_id)
                if active_role_id
                else None
            )
            role_state = registry.store.load_role_state(active_state_id) if active_state_id else None
            self._cached_role_state = (
                role_state if role_state is not None and role_state.role_id == active_role_id else None
            )
            self._cached_equipped_talents = (
                role_talents(self._cached_active_role, self._cached_role_state)
                if self._cached_active_role is not None
                else ()
            )
            self._cached_role_id = active_role_id
            self._cached_role_state_id = active_state_id
            self._cached_profile_revision = (
                registry.profile_revision()
                if hasattr(registry, "profile_revision")
                else profile_revision
            )

    def request_role_picker(self) -> None:
        """Open the role selector from another Studio surface."""
        self._role_popup_requested = True

    def suspend_viewport(self) -> None:
        """Withdraw transient geometry without changing the user's loadout."""
        self.window_rect = None
        self.slot_rects = {}
        self.visible_slot_indices = ()
        self._drag_ratio = None
        self._was_dragging = False

    # ------------------------------------------------------------------
    def draw(self, app: "AIStudio") -> None:
        self.window_rect = None
        squad = app.__dict__.get("hero_squad_rail")
        if squad is not None and squad.visible:
            self.suspend_viewport()
            return
        service = app.agent_panel.service
        config = service.config
        floating = config.role_bar_floating()
        if not floating["visible"] and self._role_popup_requested:
            if not self._reveal_pending:
                self._reveal_pending = True

                def reveal(_context):
                    try:
                        config.set_role_bar_floating(visible=True)
                    except (OSError, ValueError) as exc:
                        app.push_error_message(str(exc))
                        self._role_popup_requested = False
                    finally:
                        self._reveal_pending = False

                app.schedule_action(reveal)
            return
        if not floating["visible"]:
            self._drag_ratio = None
            self._was_dragging = False
            self._editing_slots = False
            self.visible_slot_indices = ()
            self.slot_rects = {}
            return

        safe = get_viewport_safe_rect(
            app.screen_width,
            app.screen_height,
            app.screen_scale,
            area_origin=True,
        )
        # Stored drag ratios retain their full-viewport meaning in both modes.
        # Only the visible workbench host is constrained to the scene column.
        scene_mode = bool(getattr(app, "scene_mode", False))
        host = safe if scene_mode else get_scene_content_rect(app)
        if host.width <= 0.0 or host.height <= 0.0:
            return
        theme = get_theme()
        scrollbar_height = 8.0
        def rect(values: tuple[float, float, float, float]):
            x0, y0, x1, y1 = values
            return (
                (x0 * scale, y0 * scale),
                (x1 * scale, y1 * scale),
            )

        registry = service.role_system
        profile_revision = (
            registry.profile_revision()
            if hasattr(registry, "profile_revision")
            else 0
        )
        slot_signature = tuple(config.role_bar_slots())
        if (
            slot_signature != self._cached_slot_signature
            or profile_revision != self._cached_profile_revision
        ):
            resolved = registry.resolve_command_slots(slot_signature)
            resolved.extend([None] * (ROLE_COMMAND_SLOT_COUNT - len(resolved)))
            self._cached_resolved_slots = tuple(resolved[:ROLE_COMMAND_SLOT_COUNT])
            self._cached_slot_signature = slot_signature
        self._refresh_hero(app.agent_panel.current_session(), registry, profile_revision)
        active_role_id = self._cached_role_id
        active_role = self._cached_active_role
        active_state = self._cached_role_state
        equipped_talents = self._cached_equipped_talents
        if self._editing_slots and imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
            self._editing_slots = False
        self.visible_slot_indices = _visible_command_indices(self._cached_resolved_slots, editing=self._editing_slots)
        # Editing exposes every slot and appends a full-size completion slot;
        # reserve its width so the green check remains part of the row even
        # when the command bar needs horizontal scrolling.
        completion_slots = 1 if self._editing_slots else 0
        reference_width = (
            _COMMAND_SLOT_FIRST_X
            + max(0, len(self.visible_slot_indices) + completion_slots - 1) * _COMMAND_SLOT_STEP
            + _COMMAND_SLOT_SIZE
            + _COMMAND_PANEL_SIDE_PADDING
        )
        scale, bar_w, bar_h, content_w, content_h, overflow_x = _command_bar_dimensions(
            host.width, host.height, scene_mode=scene_mode, scrollbar_height=scrollbar_height,
            reference_width=reference_width,
        )
        scrolling = overflow_x or content_h > bar_h
        self.slot_rects = {}
        ratio_x, ratio_y = self._drag_ratio or (floating["x"], floating["y"])
        center_x = safe.x_min + ratio_x * max(1.0, safe.width)
        center_y = safe.y_min + ratio_y * max(1.0, safe.height)
        x = min(
            max(center_x - bar_w * 0.5, host.x_min),
            max(host.x_min, host.x_max - bar_w),
        )
        y = min(
            max(center_y - bar_h * 0.5, host.y_min),
            max(host.y_min, host.y_max - bar_h),
        )
        entrance = panel_entrance_state(app, PanelEntranceEdge.BOTTOM)
        x += entrance.offset[0]
        y += entrance.offset[1]

        self.window_rect = (x, y, bar_w, bar_h)
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((bar_w, bar_h), imgui.Cond.ALWAYS)
        if scrolling:
            imgui.set_next_window_content_size((content_w, content_h))
        flags = (
            imgui.WindowFlags.NO_TITLE_BAR
            | imgui.WindowFlags.NO_RESIZE
            | imgui.WindowFlags.NO_COLLAPSE
            | imgui.WindowFlags.NO_SCROLLBAR
            | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
            | imgui.WindowFlags.NO_SAVED_SETTINGS
            | imgui.WindowFlags.NO_MOVE
            | imgui.WindowFlags.NO_FOCUS_ON_APPEARING
        )
        if scrolling:
            flags &= ~(imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
        if overflow_x:
            flags |= imgui.WindowFlags.HORIZONTAL_SCROLLBAR
        # The transparent window hosts separate identity and command panels.
        imgui.push_style_var(
            imgui.StyleVar.ALPHA,
            imgui.get_style().alpha * entrance.alpha,
        )
        win_scope = push_shell_window(
            window_bg=(0.0, 0.0, 0.0, 0.0),
            include_table_layout=False,
        )
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        if scrolling:
            imgui.push_style_var(imgui.StyleVar.SCROLLBAR_SIZE, scrollbar_height)
            imgui.push_style_color(imgui.Col.SCROLLBAR_BG, (0.0, 0.0, 0.0, 0.0))
            imgui.push_style_color(imgui.Col.SCROLLBAR_GRAB, theme.palette.border)
            imgui.push_style_color(imgui.Col.SCROLLBAR_GRAB_HOVERED, theme.palette.accent)
            imgui.push_style_color(imgui.Col.SCROLLBAR_GRAB_ACTIVE, theme.palette.accent)
        visible = imgui.begin("##RoleCommandBar", False, flags)[0]
        if visible:
            dl = imgui.get_window_draw_list()
            wp = imgui.get_window_pos()
            scroll_x = imgui.get_scroll_x() if scrolling else 0.0
            scroll_y = imgui.get_scroll_y() if scrolling else 0.0

            def screen_rect(values: tuple[float, float, float, float]):
                pmin, pmax = rect(values)
                return (
                    (wp[0] + pmin[0] - scroll_x, wp[1] + pmin[1] - scroll_y),
                    (wp[0] + pmax[0] - scroll_x, wp[1] + pmax[1] - scroll_y),
                )

            role_min, role_max = screen_rect(_ROLE_OUTER)
            identity_min, identity_max = screen_rect(_IDENTITY_PANEL)
            talent_min, talent_max = screen_rect(_TALENT_OUTER)
            command_min, command_max = screen_rect((*_COMMAND_PANEL[:2], reference_width, _COMMAND_PANEL[3]))
            draw_action_bar_backdrop(
                dl,
                identity_min,
                identity_max,
                identity=True,
                theme=theme,
            )
            draw_action_bar_backdrop(
                dl,
                command_min,
                command_max,
                theme=theme,
            )
            imgui.set_cursor_screen_pos(role_min)
            self._draw_role_selector(
                app,
                config,
                registry,
                active_role_id,
                active_role,
                role_max[0] - role_min[0],
                (x, y),
                (bar_w, bar_h),
                safe,
                theme,
            )
            imgui.set_cursor_screen_pos(talent_min)
            self._draw_talent_selector(
                app,
                registry,
                active_role,
                active_state,
                equipped_talents,
                talent_max[0] - talent_min[0],
                talent_max[1] - talent_min[1],
                theme,
            )
            # Visual positions compress, but each command keeps its original slot.
            for visual_index, index in enumerate(self.visible_slot_indices):
                entry = self._cached_resolved_slots[index]
                slot_x = _COMMAND_SLOT_FIRST_X + visual_index * _COMMAND_SLOT_STEP
                slot_min, _slot_max = screen_rect(
                    (
                        slot_x,
                        _COMMAND_SLOT_Y,
                        slot_x + _COMMAND_SLOT_SIZE,
                        _COMMAND_SLOT_Y + _COMMAND_SLOT_SIZE,
                    )
                )
                imgui.set_cursor_screen_pos(slot_min)
                self.slot_rects[index] = (*slot_min, _COMMAND_SLOT_SIZE * scale, _COMMAND_SLOT_SIZE * scale)
                self._draw_slot(app, config, index, entry, _COMMAND_SLOT_SIZE * scale, theme)
            if self._editing_slots:
                # Completion belongs to the same row as the editable slots.
                # A full-size green check is easier to discover and keeps the
                # edit affordance spatially next to the controls it commits.
                done_x = _COMMAND_SLOT_FIRST_X + len(self.visible_slot_indices) * _COMMAND_SLOT_STEP
                done_min, done_max = screen_rect(
                    (
                        done_x,
                        _COMMAND_SLOT_Y,
                        done_x + _COMMAND_SLOT_SIZE,
                        _COMMAND_SLOT_Y + _COMMAND_SLOT_SIZE,
                    )
                )
                imgui.set_cursor_screen_pos(done_min)
                # Keep the native scene-button entry point for consistent
                # input ownership and diagnostics.  The slot painter below
                # supplies the reference-matched square appearance on top of
                # the generic button skin.
                done_clicked = scene_button(
                    "##RoleSlotsDone",
                    size=(_COMMAND_SLOT_SIZE * scale, _COMMAND_SLOT_SIZE * scale),
                    unit=scale,
                    kind="row",
                    sound_key="switch",
                )
                done_min = tuple(imgui.get_item_rect_min())
                done_max = tuple(imgui.get_item_rect_max())
                done_hovered = imgui.is_item_hovered()
                done_active = imgui.is_item_active()
                # Reuse the regular command-slot painter so the completion
                # slot has exactly the same frame, bezel, and hover treatment.
                draw_command_slot_visual(
                    dl,
                    done_min,
                    done_max,
                    icon="",
                    number="",
                    hovered=done_hovered,
                    active=done_active,
                    empty=False,
                    invalid=False,
                    insert_mode=False,
                    theme=theme,
                )
                if "draw_centered_icon" in globals():
                    try:
                        done_icon_color = theme.palette.success
                    except AttributeError:
                        done_icon_color = (0.20, 0.82, 0.42, 1.0)
                    draw_centered_icon(
                        dl,
                        done_min,
                        done_max,
                        "common/status/check_success",
                        (_COMMAND_SLOT_SIZE * scale * 0.42, _COMMAND_SLOT_SIZE * scale * 0.42),
                        (*done_icon_color[:3], 0.82 if done_active else done_icon_color[3]),
                    )
                if done_hovered:
                    request_item_tooltip(_T("Done editing"))
                if done_clicked:
                    self._editing_slots = False
        imgui.end()
        if scrolling:
            imgui.pop_style_color(4)
            imgui.pop_style_var()
        imgui.pop_style_var(2)
        win_scope.pop()
        imgui.pop_style_var()

    # ------------------------------------------------------------------
    def _draw_role_selector(
        self,
        app: "AIStudio",
        config,
        registry: "RoleSystem",
        active_role_id: str,
        active_role: "RoleDefinition | None",
        slot_d: float,
        bar_pos: tuple[float, float],
        bar_size: tuple[float, float],
        safe,
        theme,
    ) -> None:
        imgui.push_id("role_selector")
        clicked = CustomWidgets.invisible_button(
            "##RoleSelector",
            (slot_d, slot_d),
            sound_key="switch",
        )
        pmin = imgui.get_item_rect_min()
        pmax = imgui.get_item_rect_max()
        hovered = imgui.is_item_hovered()
        active = imgui.is_item_active()
        drag_ended = self._update_drag_from_role(
            app,
            config,
            bar_pos,
            bar_size,
            safe,
            active=active,
        )
        missing = bool(active_role_id and active_role is None)
        custom = not active_role_id
        icon = _role_avatar_icon(active_role)
        draw_role_slot_visual(
            imgui.get_window_draw_list(),
            pmin,
            pmax,
            icon=icon,
            status_icon="common/status/warning" if missing else "",
            hovered=hovered,
            active=active,
            missing=missing,
            custom=custom,
            theme=theme,
        )
        if hovered:
            if missing:
                title = role_display(_T("Missing role"))
                details = (
                    active_role_id,
                    role_display(
                        _T("The role file is missing; the current commands were preserved")
                    ),
                    role_display(_T("Click to choose another role")),
                )
            elif active_role is None:
                title = _T("Choose a hero")
                details = (
                    _T("Choose a hero for this conversation. Your favorite cards stay unchanged."),
                )
            else:
                title = _content(active_role, "name")
                details = (
                    _content(active_role, "description"),
                    role_display(_T("Click to switch role")),
                )
            details = (*details, _T("Drag to move the viewport command bar"))
            draw_text_tooltip(app, title, details, auto_width=True)
        if (clicked and not drag_ended) or self._role_popup_requested:
            self._picker_positions.pop("##RolePickerPopup", None)
            imgui.open_popup("##RolePickerPopup")
            self._role_popup_requested = False
        self._draw_role_popup(app, config, registry, active_role_id, (pmin, pmax))
        imgui.pop_id()

    def _draw_talent_selector(
        self,
        app: "AIStudio",
        registry: "RoleSystem",
        active_role: "RoleDefinition | None",
        active_state,
        equipped_talents,
        width: float,
        height: float,
        theme,
    ) -> None:
        """Render the reference artwork's single circular talent entry."""
        imgui.push_id("talent_selector")
        clicked = CustomWidgets.invisible_button(
            "##TalentSelector",
            (width, height),
            sound_key="switch",
        )
        pmin = imgui.get_item_rect_min()
        pmax = imgui.get_item_rect_max()
        hovered = imgui.is_item_hovered()
        active = imgui.is_item_active()
        font_manager = getattr(app, "font_manager", None)
        draw_talent_slot_visual(
            imgui.get_window_draw_list(),
            pmin,
            pmax,
            label=_T("Working habits").replace(" ", "\n", 1),
            font=getattr(font_manager, "medium_font", None),
            font_size=_TALENT_LABEL_SIZE * (height / _COMMAND_SLOT_SIZE),
            hovered=hovered,
            active=active,
            empty=not equipped_talents,
            theme=theme,
        )
        if hovered:
            names = tuple(_content(talent, "name") for talent in equipped_talents)
            draw_text_tooltip(
                app,
                _T("Working habits"),
                names or (_T("No additional working habits"), _T("Open hero working habits")),
                auto_width=True,
            )
        if clicked or self._talent_popup_requested:
            if active_role is not None:
                app.role_window.request_role(active_role.id, customize=True)
            else:
                app.role_window.request_open("roles")
            self._talent_popup_requested = False
        imgui.pop_id()

    @contextmanager
    def _picker_popup(self, app, popup_id, trigger_rect, title, description, row_count, row_h, *, lead_h=0.0):
        """Size before the first Begin so wrapped copy cannot misplace a popup.

        An auto-sized popup starts with almost zero width. Its first wrapped
        header can be hundreds of pixels tall in English; ImGui positions the
        next frame using that inflated height and retains the displaced origin.
        Both pickers instead use a known width, a bounded scrolling height and
        the live trigger rectangle until the user drags the header.
        """
        if not imgui.is_popup_open(popup_id):
            self._picker_positions.pop(popup_id, None)
            yield False
            return
        theme = get_theme()
        dropdown = theme.controls.dropdown
        padding = theme.spacing.window_padding
        spacing = theme.spacing.child_item_spacing
        safe = get_viewport_safe_rect(
            app.screen_width, app.screen_height, app.screen_scale, area_origin=True,
        )
        margin = min(8.0 * GLOBAL_SCALE, safe.width * 0.1, safe.height * 0.1)
        left, top = safe.x_min + margin, safe.y_min + margin
        right, bottom = safe.x_max - margin, safe.y_max - margin
        width = min(_PICKER_WIDTH * GLOBAL_SCALE, max(1.0, right - left))
        # Reserve scrollbar width even before it appears, keeping the header's
        # wrapping identical on the first and all subsequent frames.
        text_width = max(1.0, width - 2 * padding[0] - imgui.get_style().scrollbar_size)
        header_h = (
            imgui.get_text_line_height()
            + imgui.calc_text_size(description, wrap_width=text_width)[1]
            + 3 * spacing[1] + 1.0
        )
        # A leading row sits above the list with its own separator.
        lead = lead_h + 2 * spacing[1] + 1.0 if lead_h else 0.0
        desired_h = (
            2 * padding[1] + header_h + lead
            + row_count * row_h + max(0, row_count - 1) * spacing[1]
        )
        pmin, pmax = trigger_rect
        gap = _PICKER_GAP * GLOBAL_SCALE
        above = max(0.0, pmin[1] - gap - top)
        below = max(0.0, bottom - pmax[1] - gap)
        open_above = above > below
        height = min(
            desired_h,
            _PICKER_MAX_HEIGHT * GLOBAL_SCALE,
            max(1.0, above if open_above else below),
            max(1.0, bottom - top),
        )
        x = min(max(pmin[0], left), max(left, right - width))
        y = pmin[1] - gap - height if open_above else pmax[1] + gap
        x, y = self._picker_positions.get(popup_id, (x, y))
        x = min(max(x, left), max(left, right - width))
        y = min(max(y, top), max(top, bottom - height))
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        # The parent is a transparent, zero-padding HUD; restore popup tokens
        # explicitly instead of inheriting its layout and undecorated surface.
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, padding)
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, spacing)
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.popup)
        imgui.push_style_var(
            imgui.StyleVar.POPUP_BORDER_SIZE, dropdown.popup_stroke.thickness,
        )
        imgui.push_style_color(imgui.Col.POPUP_BG, dropdown.popup_bg)
        imgui.push_style_color(
            imgui.Col.BORDER,
            WidgetState().pick(dropdown.popup_stroke.outer) or theme.palette.border,
        )
        imgui.push_style_color(imgui.Col.TEXT, theme.palette.text)
        imgui.push_style_color(imgui.Col.SEPARATOR, theme.palette.divider)
        try:
            opened = imgui.begin_popup(popup_id, imgui.WindowFlags.NO_MOVE)
            try:
                if opened:
                    header_start = imgui.get_cursor_screen_pos()
                    header_width = max(1.0, imgui.get_content_region_avail()[0])
                    _, (dx, dy) = draw_window_drag_handle(
                        "##PickerDragHandle", (header_width, imgui.get_text_line_height()),
                    )
                    if dx or dy:
                        self._picker_positions[popup_id] = (
                            min(max(x + dx, left), max(left, right - width)),
                            min(max(y + dy, top), max(top, bottom - height)),
                        )
                    imgui.set_cursor_screen_pos(header_start)
                    imgui.text(title)
                    imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
                    imgui.push_text_wrap_pos(imgui.get_cursor_pos()[0] + text_width)
                    try:
                        imgui.text_wrapped(description)
                    finally:
                        imgui.pop_text_wrap_pos()
                        imgui.pop_style_color()
                    imgui.separator()
                yield opened
            finally:
                if opened:
                    imgui.end_popup()
        finally:
            imgui.pop_style_color(4)
            imgui.pop_style_var(4)

    def _draw_talent_popup(
        self,
        app: "AIStudio",
        registry: "RoleSystem",
        active_role: "RoleDefinition | None",
        active_state,
        trigger_rect,
    ) -> None:
        if not imgui.is_popup_open("##TalentPickerPopup"):
            return
        from ..agent.roles import BUILTIN_TALENTS, talent_by_id

        ready = active_role is not None and active_state is not None
        available = list(BUILTIN_TALENTS) if ready else []
        if ready:
            for identifier in role_talent_ids(active_role, None):
                talent = talent_by_id(identifier)
                if talent is not None and all(item.id != talent.id for item in available):
                    available.append(talent)
        description = (
            _T("Choose the habits this role should apply by default")
            if ready else _T("Choose a hero before editing working habits")
        )
        row_h = max(
            48.0 * GLOBAL_SCALE,
            2 * imgui.get_text_line_height() + 14.0 * GLOBAL_SCALE,
        )
        with self._picker_popup(
            app, "##TalentPickerPopup", trigger_rect, _T("Working habits"),
            description, len(available), row_h,
        ) as opened:
            if opened and ready:
                self._draw_talent_rows(
                    app, registry, active_role, active_state, available, row_h,
                )

    @staticmethod
    def _draw_talent_rows(app, registry, active_role, active_state, available, row_h):
        theme = get_theme()
        row_styles = _picker_row_styles(theme)
        selected = set(role_talent_ids(active_role, active_state))
        width = max(1.0, imgui.get_content_region_avail()[0])
        line_h = imgui.get_text_line_height()
        for talent in available:
            imgui.push_id(talent.id)
            row_min = imgui.get_cursor_screen_pos()
            clicked = CustomWidgets.invisible_button("##TalentRow", (width, row_h))
            row_max = (row_min[0] + width, row_min[1] + row_h)
            row_hovered = imgui.is_item_hovered()
            dl = imgui.get_window_draw_list()
            paint_box(
                dl, row_min, row_max, row_styles[int(talent.id in selected)],
                WidgetState(hovered=row_hovered, active=imgui.is_item_active()),
            )
            if theme.name == "neon" and talent.id in selected:
                draw_settings_selection_rim(dl, row_min, row_max, radius=theme.radius.control_inner,
                                            inset=2 * GLOBAL_SCALE, thickness=GLOBAL_SCALE)
            draw_centered_icon(
                imgui.get_window_draw_list(),
                (row_min[0] + 8.0 * GLOBAL_SCALE, row_min[1] + 6.0 * GLOBAL_SCALE),
                (row_min[0] + 34.0 * GLOBAL_SCALE, row_min[1] + 32.0 * GLOBAL_SCALE),
                talent.icon,
                (22.0 * GLOBAL_SCALE, 22.0 * GLOBAL_SCALE),
                (1.0, 1.0, 1.0, 1.0 if theme.name == "neon" and talent.id in selected else 0.95),
            )
            marker = "[x]" if talent.id in selected else "[ ]"
            text_x = row_min[0] + 42.0 * GLOBAL_SCALE
            text_y = row_min[1] + (row_h - 2 * line_h - 2.0 * GLOBAL_SCALE) * 0.5
            text_right = row_max[0] - 10.0 * GLOBAL_SCALE
            ink = (1., 1., 1., 1.) if theme.name == "neon" and talent.id in selected else theme.palette.text
            detail_ink = ink if theme.name == "neon" and talent.id in selected else theme.palette.text_muted
            draw_ellipsized_text(
                dl, (text_x, text_y), (text_right, text_y + line_h),
                f"{marker} {_content(talent, 'name')}", ink,
            )
            draw_ellipsized_text(
                dl, (text_x, text_y + line_h + 2.0 * GLOBAL_SCALE),
                (text_right, text_y + 2 * line_h + 2.0 * GLOBAL_SCALE),
                _content(talent, "description"), detail_ink,
            )
            if row_hovered:
                draw_text_tooltip(
                    app, _content(talent, "name"),
                    (_content(talent, "description"),), auto_width=True,
                )
            if clicked:
                if talent.id in selected:
                    selected.remove(talent.id)
                else:
                    selected.add(talent.id)
                try:
                    registry.update_role_profile(
                        active_role.id,
                        state_id=active_state.id,
                        selected_talent_ids=tuple(
                            item.id for item in available if item.id in selected
                        ),
                    )
                    app.agent_panel.service.refresh_role_prompt(
                        active_role.id,
                        active_state.id,
                    )
                except (OSError, ValueError) as exc:
                    app.push_error_message(str(exc))
            imgui.pop_id()

    def _draw_role_popup(
        self,
        app: "AIStudio",
        config,
        registry: "RoleSystem",
        active_role_id: str,
        trigger_rect,
    ) -> None:
        if not imgui.is_popup_open("##RolePickerPopup"):
            return
        roles = registry.roles()
        description = role_display(
            _T("Choose a hero for this conversation. Your favorite cards stay unchanged.")
            if roles else _T("No heroes found")
        )
        row_h = max(
            _ROLE_ROW_HEIGHT * GLOBAL_SCALE,
            2 * imgui.get_text_line_height() + 16.0 * GLOBAL_SCALE,
        )
        # The bar can be turned off where it is. The compact row leads the
        # list so a long, scrolling roster never hides it.
        hide_h = imgui.get_text_line_height() + 14.0 * GLOBAL_SCALE
        with self._picker_popup(
            app, "##RolePickerPopup", trigger_rect, role_display(_T("Heroes")),
            description, len(roles), row_h, lead_h=hide_h,
        ) as opened:
            if opened:
                if self._draw_hide_bar_row(hide_h):
                    imgui.close_current_popup()
                    self._hide_bar(app)
                imgui.separator()
                for role in roles:
                    imgui.push_id(role.id)
                    if self._draw_role_row(role, role.id == active_role_id):
                        self._equip_role(app, config, role, registry)
                        imgui.close_current_popup()
                    imgui.pop_id()

    @staticmethod
    def _draw_hide_bar_row(row_h: float) -> bool:
        theme = get_theme()
        scale = GLOBAL_SCALE
        width = max(1.0, imgui.get_content_region_avail()[0])
        pmin = imgui.get_cursor_screen_pos()
        clicked = CustomWidgets.invisible_button(
            "##RoleBarHide",
            (width, row_h),
            sound_key="switch",
        )
        hovered = imgui.is_item_hovered()
        pmax = (pmin[0] + width, pmin[1] + row_h)
        dl = imgui.get_window_draw_list()
        paint_box(
            dl, pmin, pmax, _picker_row_styles(theme)[0],
            WidgetState(hovered=hovered, active=imgui.is_item_active()),
        )
        icon_d = row_h - 8.0 * scale
        icon_min = (pmin[0] + 8.0 * scale, pmin[1] + 4.0 * scale)
        icon_max = (icon_min[0] + icon_d, icon_min[1] + icon_d)
        draw_centered_icon(
            dl, icon_min, icon_max, material_icon("hide_surface"),
            (icon_d * 0.7, icon_d * 0.7), theme.palette.text_muted,
        )
        text_y = pmin[1] + (row_h - imgui.get_text_line_height()) * 0.5
        draw_ellipsized_text(
            dl,
            (icon_max[0] + 8.0 * scale, text_y),
            (pmax[0] - 10.0 * scale, text_y + imgui.get_text_line_height()),
            _T("Hide hero command bar"),
            theme.palette.text,
        )
        if hovered:
            request_item_tooltip(_T("Turn it back on from Display in the sidebar or in Settings."))
        return clicked

    @staticmethod
    def _hide_bar(app: "AIStudio") -> None:
        """Display and Settings turn the bar back on; heroes keep working in conversations."""
        def hide(_context) -> None:
            try:
                app.agent_panel.service.config.set_role_bar_floating(visible=False)
            except (OSError, ValueError) as exc:
                app.push_error_message(str(exc))
                return
            app.push_info_message(
                _T("Hero command bar hidden. Turn it back on from Display in the sidebar or in Settings."))

        app.schedule_action(hide)

    @staticmethod
    def _draw_role_row(role: "RoleDefinition", selected: bool) -> bool:
        theme = get_theme()
        scale = GLOBAL_SCALE
        row_h = max(
            _ROLE_ROW_HEIGHT * scale, 2 * imgui.get_text_line_height() + 16.0 * scale,
        )
        width = max(1.0, imgui.get_content_region_avail()[0])
        pmin = imgui.get_cursor_screen_pos()
        clicked = CustomWidgets.invisible_button(
            "##RolePickerRow",
            (width, row_h),
            sound_key="switch",
        )
        hovered = imgui.is_item_hovered()
        pmax = (pmin[0] + width, pmin[1] + row_h)
        dl = imgui.get_window_draw_list()
        paint_box(
            dl, pmin, pmax, _picker_row_styles(theme)[int(selected)],
            WidgetState(hovered=hovered, active=imgui.is_item_active()),
        )
        if theme.name == "neon" and selected:
            draw_settings_selection_rim(dl, pmin, pmax, radius=theme.radius.control_inner,
                                        inset=2 * scale, thickness=scale)
        icon_d = 36.0 * scale
        icon_min = (pmin[0] + 8.0 * scale, pmin[1] + (row_h - icon_d) * 0.5)
        icon_max = (icon_min[0] + icon_d, icon_min[1] + icon_d)
        draw_centered_icon(
            dl,
            icon_min,
            icon_max,
            _role_avatar_icon(role),
            (icon_d * 0.78, icon_d * 0.78),
            (1.0, 1.0, 1.0, 1.0 if hovered or selected and theme.name == "neon" else 0.86),
        )
        text_x = icon_max[0] + 10.0 * scale
        name_h = imgui.get_text_line_height()
        selected_ink = (1., 1., 1., 1.) if selected and theme.name == "neon" else theme.palette.accent
        draw_ellipsized_text(
            dl,
            (text_x, pmin[1] + 7.0 * scale),
            (pmax[0] - 10.0 * scale, pmin[1] + 7.0 * scale + name_h),
            _content(role, "name"),
            selected_ink if selected else theme.palette.text,
        )
        draw_ellipsized_text(
            dl,
            (text_x, pmin[1] + 9.0 * scale + name_h),
            (pmax[0] - 10.0 * scale, pmax[1] - 6.0 * scale),
            _content(role, "description"),
            selected_ink if selected and theme.name == "neon" else theme.palette.text_muted,
        )
        if hovered:
            request_item_tooltip(_content(role, "description"))
        return clicked

    @staticmethod
    def _equip_role(app: "AIStudio", config, role: "RoleDefinition", registry: "RoleSystem") -> None:
        del config, registry
        try:
            session = app.agent_panel._current_session()
            app.agent_panel.service.equip_role(session.id, role.id)
        except (OSError, ValueError) as exc:
            app.push_error_message(str(exc))
            return
        app.push_info_message(role_display(_T("Role loaded: %s")) % _content(role, "name"))

    # ------------------------------------------------------------------
    def _update_drag_from_role(
        self,
        app: "AIStudio",
        config,
        bar_pos: tuple[float, float],
        bar_size: tuple[float, float],
        safe,
        *,
        active: bool,
    ) -> bool:
        """Move the bar by dragging its portrait; return True after a drag ends."""
        if active and imgui.is_mouse_dragging(imgui.MouseButton.LEFT):
            imgui.set_mouse_cursor(imgui.MouseCursor.RESIZE_ALL)
            delta = imgui.get_io().mouse_delta
            if self._drag_ratio is None:
                center_x = bar_pos[0] + bar_size[0] * 0.5
                center_y = bar_pos[1] + bar_size[1] * 0.5
            else:
                center_x = safe.x_min + self._drag_ratio[0] * max(1.0, safe.width)
                center_y = safe.y_min + self._drag_ratio[1] * max(1.0, safe.height)
            center_x += delta[0]
            center_y += delta[1]
            self._drag_ratio = (
                min(1.0, max(0.0, (center_x - safe.x_min) / max(1.0, safe.width))),
                min(1.0, max(0.0, (center_y - safe.y_min) / max(1.0, safe.height))),
            )
            self._was_dragging = True
            return False
        elif self._was_dragging and not active:
            if self._drag_ratio is not None:
                try:
                    config.set_role_bar_floating(
                        x=self._drag_ratio[0],
                        y=self._drag_ratio[1],
                    )
                except (OSError, ValueError) as exc:
                    app.push_error_message(str(exc))
            self._drag_ratio = None
            self._was_dragging = False
            return True
        return False

    # ------------------------------------------------------------------
    def _draw_slot(
        self,
        app: "AIStudio",
        config,
        index: int,
        entry: tuple[str, "Command | None"] | None,
        slot_d: float,
        theme,
    ) -> None:
        """Legacy launch shortcuts share the card library's single editor."""
        dl = imgui.get_window_draw_list()
        imgui.push_id(f"action_slot_{index}")
        clicked = CustomWidgets.invisible_button(
            "##RoleCommandSlot", (slot_d, slot_d), sound_key="switch",
        )
        pmin = imgui.get_item_rect_min()
        pmax = imgui.get_item_rect_max()
        hovered = mouse_hovering_rect(pmin, pmax)
        pressed = imgui.is_item_active()
        qualified = entry[0] if entry is not None else ""
        command = entry[1] if entry is not None else None
        invalid = entry is not None and command is None
        icon = "common/status/warning" if invalid else command.icon if command is not None else ""
        draw_command_slot_visual(
            dl, pmin, pmax,
            icon=icon or ("common/status/none" if entry is not None else ""),
            number=str((index + 1) % 10), hovered=hovered, active=pressed,
            empty=entry is None, invalid=invalid,
            insert_mode=command is not None and command.mode == "insert", theme=theme,
        )
        if entry is None:
            center = ((pmin[0] + pmax[0]) * .5, (pmin[1] + pmax[1]) * .5)
            radius = slot_d * .13
            color = imgui.get_color_u32(theme.palette.text_muted)
            dl.add_line((center[0] - radius, center[1]), (center[0] + radius, center[1]), color, max(1., slot_d * .025))
            dl.add_line((center[0], center[1] - radius), (center[0], center[1] + radius), color, max(1., slot_d * .025))
            if hovered:
                request_item_tooltip(_T("Open card library"))
        elif hovered:
            if invalid:
                draw_text_tooltip(app, _T("Missing command"),
                    (qualified, _T("Open the card library to review this saved shortcut")), auto_width=True)
            else:
                mode_label = _T("Send") if command.mode == "send" else _T("Insert")
                tips = [_content(command, "description"), _T("Mode: %s") % mode_label,
                        command.compose_text(active_locale())[:200], _T("Right-click: card details")]
                if command.mode == "insert":
                    tips.append(_T("Ctrl+Click: send immediately"))
                draw_text_tooltip(app, _content(command, "name"), tuple(tips), auto_width=True)
        if hovered and imgui.is_mouse_clicked(imgui.MouseButton.RIGHT):
            if qualified:
                app.card_workspace.open_card_details("command:" + qualified)
            else:
                self._open_command_sets(app)
        elif clicked:
            if entry is None or invalid:
                self._open_command_sets(app)
            else:
                self._activate_command(app, command, force_send=imgui.get_io().key_ctrl)
        imgui.pop_id()

    # ------------------------------------------------------------------
    def _clear_slot(self, app: "AIStudio", config, index: int) -> None:
        slots = config.role_bar_slots()
        if 0 <= index < len(slots) and slots[index] is not None:
            slots[index] = None
            try:
                config.set_role_bar_slots(slots)
            except (OSError, ValueError) as exc:
                app.push_error_message(str(exc))

    def _open_command_sets(self, app: "AIStudio") -> None:
        app.card_workspace.open_library()

    def _activate_command(
        self,
        app: "AIStudio",
        command: "Command",
        *,
        force_send: bool = False,
    ) -> None:
        """游戏式施放: 直发技能原地发射不打断当前面板, 填入技能才切到 Agent 页。"""
        from ..panels.types import AIStudioPanelType

        panel = app.agent_panel
        session = panel._current_session()
        on_agent_page = app.active_panel == AIStudioPanelType.AI_AGENT
        if force_send or command.mode == "send":
            panel._trigger_command(session, command, force_send=force_send)
            if not on_agent_page:
                app.push_info_message(
                    _T("Command executed: %s") % _content(command, "name")
                )
            return
        # 填入模式需要输入框: 切到 Agent 页并聚焦
        if not on_agent_page:
            app.active_panel = AIStudioPanelType.AI_AGENT
        panel._trigger_command(session, command)
