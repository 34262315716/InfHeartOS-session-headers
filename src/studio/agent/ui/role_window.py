"""Hero profiles and durable tasks, with shared card preparation entry points."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from slimgui import imgui

from ...gui.tooltip import request_item_tooltip
from ...gui.task_status_text import task_state_text
from ... import task_status

from ....i18n import _T
from ..roles import (
    BUILTIN_TALENTS,
    CommandSet,
    RoleDefinition,
    RoleState,
    TaskJob,
    effective_behavior,
    role_talent_ids,
    role_talents,
    talent_by_id,
    TeamDefinition,
    WorkflowPlan,
    active_locale,
    localized as localized_content,
)
from ..terminology import role_display
from .hero_profile_view import HeroProfileView
from ...gui.app.scale import GLOBAL_SCALE
from ...gui.app.style_scopes import (
    push_button_selected,
    push_panel_body,
    push_scrollbar,
    push_shell_window,
    push_text_input,
)
from ...gui.app.themes import get_theme
from ...gui.panel_header import PanelHeaderState, draw_panel_header
from ...gui.panel_resize import draw_resize_edge_highlights
from ...gui.paint import draw_centered_icon, draw_ellipsized_text, draw_smooth_rect_filled
from ...gui.widgets import CustomWidgets, with_child
from ...gui.window_bounds import (
    clamp_size,
    get_viewport_safe_rect,
    history_panel_layout,
)
from ...panels.types import AIStudioPanelType

if TYPE_CHECKING:
    from bpy.types import Context
    from ...panels.app import AIStudio
    from ..runtime.service import AgentService


TAB_ROLES = "roles"
TAB_WORKFLOWS = "workflows"
TAB_COMMANDS = "commands"
TAB_TEAMS = "teams"
TAB_JOBS = "jobs"

_DEFAULT_WIDTH = 900.0
_DEFAULT_HEIGHT = 680.0
_MIN_WIDTH = 340.0
_MIN_HEIGHT = 390.0
_LIST_COLUMN_WIDTH = 210.0
_WINDOW_GAP = 12.0
_WORKFLOW_SPLITTER_HEIGHT = 10.0
_WORKFLOW_DETAILS_MIN_HEIGHT = 80.0

_AI_CREATE_PROMPTS = {
    "role": (
        "Help me create a new role. Ask questions, draft bilingual content, "
        "and wait for my confirmation before installing."
    ),
    "workflow": (
        "Help me create a new workflow. Ask questions about the outcome and "
        "ordered stages, draft bilingual content, and wait for my confirmation "
        "before installing."
    ),
    "command_set": (
        "Help me create a new command set. Ask about its commands and send or "
        "insert behavior, draft bilingual content, and wait for my confirmation "
        "before installing."
    ),
    "team": (
        "Help me create a new team. Ask about its goal, coordination mode, and "
        "members, draft bilingual content, and wait for my confirmation before "
        "installing."
    ),
    "task": (
        "Help me create a new task. Ask about the goal, workflow, team, and "
        "execution mode, then prepare it for my review."
    ),
}


def _match(query: str, *fields: object) -> bool:
    needle = query.strip().casefold()
    if not needle:
        return True
    return any(needle in str(field).casefold() for field in fields)


def _enum_label(value: object) -> str:
    return _T(str(value or "").replace("_", " ").title())


def _state_label(status: str) -> str:
    """A task or stage state in the shared words; other values read as their enum label."""
    word = task_status.HERO_STATES.get(status)
    return task_state_text(word) if word else _enum_label(status)


class RoleCenterWindow:
    """One movable and resizable role-management window per Studio viewport."""

    def __init__(self, window_key: str = "") -> None:
        self.open = False
        self._header_state = PanelHeaderState()
        self.focus_requested = False
        self.pos: list[float] | None = None
        self.size: list[float] | None = None
        self.active_tab = TAB_ROLES
        self.search = ""
        self.task_goal = ""
        self._task_goals: dict[str, str] = {}
        self._goal_owner = ""
        self._card_redirect = ""
        self._expanded_sections: set[str] = set()
        self._workflow_goal_height: float | None = None
        self.selected_role_id = ""
        self.selected_role_state_id = ""
        self._hero_profiles: HeroProfileView | None = None
        self._hero_focus_detail = False
        self._hero_editor_request = ""
        self.selected_workflow_id = ""
        self.selected_command_set_id = ""
        self.selected_team_id = ""
        self.selected_job_id = ""
        self._content_locale = "en_US"
        self.window_id = f"##RoleCenterWindow{window_key}"

    def request_open(self, tab: str = "") -> None:
        # Older launchers keep working, but commands and workflows now belong
        # to the shared card library. A card uses request_workflow for review.
        self._card_redirect = tab if tab in {TAB_COMMANDS, TAB_WORKFLOWS} else ""
        if tab in {
            TAB_ROLES,
            TAB_WORKFLOWS,
            TAB_COMMANDS,
            TAB_TEAMS,
            TAB_JOBS,
        }:
            self.active_tab = tab
        if not self.open:
            self.pos = None
            if self._hero_profiles is not None:
                self._hero_profiles.invalidate()
        self.open = True
        self.focus_requested = True

    def request_workflow(self, workflow_id: str) -> None:
        """Review one multi-step card without starting it or replacing a draft."""
        self.request_open(TAB_ROLES)
        self.search = ""
        self._select_workflow(workflow_id)
        self.active_tab = TAB_WORKFLOWS

    def request_role(self, role_id: str, *, customize: bool = False, state_id: str = "") -> None:
        """Open the one profile editor used by the hero bar and role library."""
        self.request_open(TAB_ROLES)
        self.search = ""
        self.selected_role_id = role_id
        self.selected_role_state_id = state_id
        self._hero_focus_detail = True
        self._hero_editor_request = "habits" if customize else ""
        if customize:
            self._expanded_sections.add(f"memory_{role_id}")

    def _select_workflow(self, workflow_id: str) -> None:
        self._select_goal_owner("workflow:" + workflow_id)
        self.selected_workflow_id = workflow_id

    def _select_goal_owner(self, owner: str) -> None:
        self._task_goals[self._goal_owner] = self.task_goal
        self._goal_owner = owner
        self.task_goal = self._task_goals.get(owner, "")

    def close(self) -> None:
        self.open = False
        self.focus_requested = False

    def toggle(self) -> None:
        self.close() if self.open else self.request_open()

    def _safe_rect(self, app: "AIStudio"):
        return get_viewport_safe_rect(
            app.screen_width,
            app.screen_height,
            app.screen_scale,
            area_origin=True,
        )

    def _initial_position(
        self,
        app: "AIStudio",
        size: tuple[float, float],
    ) -> tuple[float, float]:
        gap = _WINDOW_GAP * GLOBAL_SCALE
        screen_w = max(0.0, float(getattr(app, "screen_width", 0.0) or 0.0))
        screen_h = max(0.0, float(getattr(app, "screen_height", 0.0) or 0.0))
        shell_x, shell_y, shell_w, _ = getattr(
            getattr(app, "studio_shell", None),
            "win_rect",
            (screen_w, 0.0, 0.0, 0.0),
        )
        left_edge = float(shell_x) + float(shell_w)

        # The role center belongs to the workspace between the Studio shell and
        # the history panel.  Both panels calculate their bounds from the same
        # chrome/margin helpers, so this remains centered when the viewport or
        # panel widths change.
        history = getattr(app, "history_panel", None)
        if history is not None:
            right_x, right_y, _, right_h = history_panel_layout(
                app,
                panel_width=float(history.width),
                margin_top=float(history.margin_top),
                margin_bottom=float(history.margin_bottom),
                min_height=float(history.min_height),
            )
        else:
            right_x = screen_w
            right_y = float(shell_y)
            right_h = screen_h

        workspace_w = float(right_x) - left_edge
        if workspace_w > 0.0:
            x = left_edge + (workspace_w - size[0]) * 0.5
        else:
            # Small viewports can leave no true gap; keep the window visible and
            # let clamp_size choose the nearest safe location.
            x = left_edge + gap
        y = float(right_y) + (float(right_h) - size[1]) * 0.5
        if screen_h > 0.0:
            y = min(y, max(0.0, screen_h - size[1]))
        return x, y

    def _ensure_layout(self, app: "AIStudio") -> None:
        safe = self._safe_rect(app)
        if self.size is None:
            self.size = [
                min(_DEFAULT_WIDTH * GLOBAL_SCALE, max(1.0, safe.width)),
                min(_DEFAULT_HEIGHT * GLOBAL_SCALE, max(1.0, safe.height)),
            ]
        if self.pos is None:
            self.pos = list(self._initial_position(app, tuple(self.size)))
        position, size = clamp_size(
            tuple(self.pos),
            tuple(self.size),
            safe,
            min_size=(
                min(_MIN_WIDTH * GLOBAL_SCALE, max(1.0, safe.width)),
                min(_MIN_HEIGHT * GLOBAL_SCALE, max(1.0, safe.height)),
            ),
        )
        self.pos[:] = position
        self.size[:] = size

    def draw(self, app: "AIStudio") -> None:
        if not self.open:
            return
        if self._card_redirect:
            target, self._card_redirect = self._card_redirect, ""
            self.close()
            if target == TAB_WORKFLOWS:
                app.card_workspace.open_workflow_library()
            else:
                app.card_workspace.open_library()
            return
        service: "AgentService" = app.agent_panel.service
        self._content_locale = active_locale()
        theme = get_theme()
        self._ensure_layout(app)
        assert self.pos is not None and self.size is not None
        imgui.set_next_window_pos(tuple(self.pos), imgui.Cond.ALWAYS)
        imgui.set_next_window_size(tuple(self.size), imgui.Cond.ALWAYS)
        if self.focus_requested:
            imgui.set_next_window_focus()
            self.focus_requested = False
        flags = (
            imgui.WindowFlags.NO_RESIZE
            | imgui.WindowFlags.NO_COLLAPSE
            | imgui.WindowFlags.NO_TITLE_BAR
            | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
            | imgui.WindowFlags.NO_SCROLLBAR
            | imgui.WindowFlags.NO_SAVED_SETTINGS
            | imgui.WindowFlags.NO_MOVE
        )
        window_scope = push_shell_window(
            window_bg=theme.palette.surface_raised,
            include_table_layout=False,
        )
        visible = imgui.begin(self.window_id, False, flags)[0]
        if visible:
            self._draw_resize_handles(app)
            self._draw_header(app)
            body_scope = push_panel_body()
            try:
                if self.active_tab != TAB_ROLES:
                    self._draw_tab_row(app)
                    imgui.dummy((0.0, 4.0 * GLOBAL_SCALE))
                if self.active_tab == TAB_ROLES:
                    self._draw_roles_tab(app, service)
                elif self.active_tab == TAB_WORKFLOWS:
                    self._draw_workflows_tab(app, service)
                elif self.active_tab == TAB_COMMANDS:
                    self._draw_commands_tab(app, service)
                elif self.active_tab == TAB_TEAMS:
                    self._draw_teams_tab(app, service)
                else:
                    self._draw_jobs_tab(app, service)
            finally:
                body_scope.pop()
            self._draw_resize_overlay()
        imgui.end()
        window_scope.pop()

    def _resize(
        self,
        app: "AIStudio",
        dx: float,
        dy: float,
        *,
        left: bool = False,
        right: bool = False,
        top: bool = False,
        bottom: bool = False,
    ) -> None:
        if self.pos is None or self.size is None:
            return
        safe = self._safe_rect(app)
        min_w = min(_MIN_WIDTH * GLOBAL_SCALE, max(1.0, safe.width))
        min_h = min(_MIN_HEIGHT * GLOBAL_SCALE, max(1.0, safe.height))
        x0, y0 = self.pos
        x1, y1 = x0 + self.size[0], y0 + self.size[1]
        if left:
            x0 = min(max(x0 + dx, safe.x_min), x1 - min_w)
        if right:
            x1 = max(min(x1 + dx, safe.x_max), x0 + min_w)
        if top:
            y0 = min(max(y0 + dy, safe.y_min), y1 - min_h)
        if bottom:
            y1 = max(min(y1 + dy, safe.y_max), y0 + min_h)
        self.pos[:] = (x0, y0)
        self.size[:] = (x1 - x0, y1 - y0)

    def _draw_resize_handles(self, app: "AIStudio") -> None:
        handle = 10.0 * GLOBAL_SCALE
        entry_cursor = imgui.get_cursor_screen_pos()
        wp = imgui.get_window_pos()
        ww, wh = imgui.get_window_size()
        io = imgui.get_io()
        highlights = {"left": False, "right": False, "top": False, "bottom": False}
        highlight_active = False

        def handle_edge(name, pos, size, cursor, callback, edges) -> None:
            nonlocal highlight_active
            imgui.set_cursor_screen_pos(pos)
            imgui.invisible_button(name, size)
            hovered = imgui.is_item_hovered()
            active = imgui.is_item_active()
            if hovered or active:
                imgui.set_mouse_cursor(cursor)
                for edge in edges:
                    highlights[edge] = True
                highlight_active = highlight_active or active
            if active and imgui.is_mouse_dragging(imgui.MouseButton.LEFT):
                callback(io.mouse_delta)

        handle_edge(
            "##RoleResizeL",
            (wp[0], wp[1] + handle),
            (handle, max(1.0, wh - handle * 2.0)),
            imgui.MouseCursor.RESIZE_EW,
            lambda delta: self._resize(app, delta[0], 0.0, left=True),
            ("left",),
        )
        handle_edge(
            "##RoleResizeR",
            (wp[0] + ww - handle, wp[1] + handle),
            (handle, max(1.0, wh - handle * 2.0)),
            imgui.MouseCursor.RESIZE_EW,
            lambda delta: self._resize(app, delta[0], 0.0, right=True),
            ("right",),
        )
        handle_edge(
            "##RoleResizeT",
            (wp[0] + handle, wp[1]),
            (max(1.0, ww - handle * 2.0), handle),
            imgui.MouseCursor.RESIZE_NS,
            lambda delta: self._resize(app, 0.0, delta[1], top=True),
            ("top",),
        )
        handle_edge(
            "##RoleResizeB",
            (wp[0] + handle, wp[1] + wh - handle),
            (max(1.0, ww - handle * 2.0), handle),
            imgui.MouseCursor.RESIZE_NS,
            lambda delta: self._resize(app, 0.0, delta[1], bottom=True),
            ("bottom",),
        )
        for suffix, pos, cursor, x_edge, y_edge in (
            ("TL", (wp[0], wp[1]), imgui.MouseCursor.RESIZE_NESW, "left", "top"),
            ("TR", (wp[0] + ww - handle, wp[1]), imgui.MouseCursor.RESIZE_NWSE, "right", "top"),
            ("BL", (wp[0], wp[1] + wh - handle), imgui.MouseCursor.RESIZE_NWSE, "left", "bottom"),
            ("BR", (wp[0] + ww - handle, wp[1] + wh - handle), imgui.MouseCursor.RESIZE_NESW, "right", "bottom"),
        ):
            handle_edge(
                f"##RoleResize{suffix}",
                pos,
                (handle, handle),
                cursor,
                lambda delta, xe=x_edge, ye=y_edge: self._resize(
                    app,
                    delta[0],
                    delta[1],
                    **{xe: True, ye: True},
                ),
                (x_edge, y_edge),
            )
        self._resize_highlights = (highlights, highlight_active)
        imgui.set_cursor_screen_pos(entry_cursor)

    def _draw_resize_overlay(self) -> None:
        highlights, active = getattr(
            self,
            "_resize_highlights",
            ({"left": False, "right": False, "top": False, "bottom": False}, False),
        )
        if not any(highlights.values()):
            return
        wp = imgui.get_window_pos()
        ww, wh = imgui.get_window_size()
        draw_resize_edge_highlights(
            imgui.get_window_draw_list(),
            wp,
            ww,
            wh,
            active=active,
            bar=5.0 * GLOBAL_SCALE,
            **highlights,
        )

    def _draw_header(self, app: "AIStudio") -> None:
        title = _T("Multi-step card") if self.active_tab == TAB_WORKFLOWS else role_display(_T("Hero Center"))
        header = draw_panel_header(
            app.font_manager, self._header_state, "##RoleCenterHeader", title,
            "navigation/roles", draggable=True, close_id="##RoleCenterClose",
        )
        if self.pos is not None:
            self.pos[0] += header.drag_delta[0]
            self.pos[1] += header.drag_delta[1]
        if header.closed:
            self.close()

    def _draw_tab_row(self, app: "AIStudio") -> None:
        """Legacy task/workflow views remain reachable below the hero browser."""
        if CustomWidgets.button(_T("Back to heroes") + "##RoleBackToHeroes", (-1, 0)):
            self.active_tab, self.search = TAB_ROLES, ""

    def _draw_fold(self, key: str, label: str) -> bool:
        """Keep secondary profile controls closed until explicitly requested."""
        expanded = key in self._expanded_sections
        marker = "−" if expanded else "+"
        if self._button(f"{marker} {label}", f"##RoleFold_{key}", first=True):
            if expanded:
                self._expanded_sections.discard(key)
            else:
                self._expanded_sections.add(key)
            expanded = not expanded
        return expanded

    @staticmethod
    def _selected(items: Sequence, selected_id: str):
        for item in items:
            if item.id == selected_id:
                return item
        return items[0] if items else None

    def _content(self, item: object, field: str) -> str:
        return localized_content(item, field, self._content_locale)

    @staticmethod
    def _button(
        label: str,
        ident: str,
        *,
        first: bool = False,
    ) -> bool:
        natural = max(
            imgui.get_frame_height(),
            imgui.calc_text_size(label)[0] + 24.0 * GLOBAL_SCALE,
        )
        if not first:
            if imgui.get_content_region_avail()[0] + 0.5 < natural:
                imgui.new_line()
            else:
                imgui.same_line()
        width = min(natural, max(1.0, imgui.get_content_region_avail()[0]))
        clicked = CustomWidgets.button(
            f"{label}{ident}",
            (width, imgui.get_frame_height()),
            sound_key="switch",
        )
        if width + 1.0 < natural and imgui.is_item_hovered():
            request_item_tooltip(label)
        return clicked

    def _draw_search_and_reload(
        self,
        app: "AIStudio",
        service: "AgentService",
        hint: str,
        *,
        create_kind: str = "",
    ) -> None:
        button_size = imgui.get_frame_height()
        spacing = imgui.get_style().item_spacing[0]
        control_count = 2 if create_kind else 1
        imgui.set_next_item_width(
            max(
                80.0,
                imgui.get_content_region_avail()[0]
                - control_count * button_size
                - control_count * spacing,
            )
        )
        input_scope = push_text_input()
        changed, value = imgui.input_text_with_hint(
            "##RoleCenterSearch",
            hint,
            self.search,
        )
        input_scope.pop()
        if changed:
            self.search = value
        if create_kind:
            imgui.same_line()
            if CustomWidgets.colored_image_button(
                f"##RoleCenterAICreate_{create_kind}",
                "generation/genesis",
                (button_size, button_size),
                sound_key="switch",
            ):
                self._start_ai_creation(app, create_kind)
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Create with AI"))
        imgui.same_line()
        if CustomWidgets.colored_image_button(
            "##RoleCenterReload",
            "panels/world_env/reload",
            (button_size, button_size),
            sound_key="switch",
        ):
            try:
                service.refresh_roles()
                app.push_info_message(_T("Role content reloaded"))
            except (OSError, ValueError) as exc:
                app.push_error_message(str(exc))
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Rescan roles, commands, workflows, and teams"))

    def _start_ai_creation(self, app: "AIStudio", kind: str) -> None:
        prompt = _AI_CREATE_PROMPTS.get(kind)
        if not prompt:
            return
        app.select_active_panel(AIStudioPanelType.AI_AGENT)
        app.agent_panel.start_creation(_T(prompt))
        self.close()

    def _draw_list_row(
        self,
        row_id: str,
        label: str,
        icon: str,
        *,
        selected: bool,
        on_select,
    ) -> None:
        theme = get_theme()
        row_h = 42.0 * GLOBAL_SCALE
        avail_w = max(1.0, imgui.get_content_region_avail()[0])
        selected_scope = push_button_selected() if selected else None
        pos = imgui.get_cursor_screen_pos()
        if CustomWidgets.invisible_button(row_id, (avail_w, row_h), sound_key="switch"):
            on_select()
        hovered = imgui.is_item_hovered()
        dl = imgui.get_window_draw_list()
        if selected or hovered:
            fill = theme.palette.surface_hovered if hovered else theme.palette.surface
            draw_smooth_rect_filled(
                dl,
                pos,
                (pos[0] + avail_w, pos[1] + row_h),
                imgui.get_color_u32(fill),
                theme.radius.control,
                target="controls",
            )
        icon_d = row_h * 0.6
        icon_x = pos[0] + 8.0 * GLOBAL_SCALE
        icon_y = pos[1] + (row_h - icon_d) * 0.5
        draw_centered_icon(
            dl,
            (icon_x, icon_y),
            (icon_x + icon_d, icon_y + icon_d),
            icon or "common/status/none",
            (icon_d, icon_d),
            (1.0, 1.0, 1.0, 1.0 if selected else 0.82),
        )
        draw_ellipsized_text(
            dl,
            (icon_x + icon_d + 8.0, pos[1]),
            (pos[0] + avail_w - 8.0, pos[1] + row_h),
            label,
            theme.palette.text if selected else theme.palette.text_muted,
        )
        if selected_scope:
            selected_scope.pop()

    def _draw_split(
        self,
        list_id: str,
        detail_id: str,
        items: Sequence,
        selected_id: str,
        row_icon,
        on_select,
        draw_detail,
        *,
        detail_scrollable: bool = True,
    ) -> None:
        theme = get_theme()
        selected = self._selected(items, selected_id)
        scrollbar_scope = push_scrollbar(theme.palette.bg_base)
        with with_child(
            list_id,
            (_LIST_COLUMN_WIDTH * GLOBAL_SCALE, 0.0),
            imgui.ChildFlags.FRAME_STYLE,
        ):
            for item in items:
                self._draw_list_row(
                    f"##RoleCenterRow_{item.id}",
                    self._content(item, "name"),
                    row_icon(item),
                    selected=selected is not None and item.id == selected.id,
                    on_select=lambda item_id=item.id: on_select(item_id),
                )
        scrollbar_scope.pop()
        imgui.same_line()
        detail_flags = imgui.WindowFlags.NONE
        if not detail_scrollable:
            detail_flags = (
                imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
            )
        with with_child(
            detail_id, (0.0, 0.0), imgui.ChildFlags.FRAME_STYLE, detail_flags,
        ):
            if selected is not None:
                draw_detail(selected)

    def _draw_task_mount_controls(
        self,
        app: "AIStudio",
        service: "AgentService",
        *,
        workflow_id: str = "",
        team_id: str = "",
        input_height: float | None = None,
        stack_actions: bool = False,
    ) -> None:
        owner = "workflow:" + workflow_id if workflow_id else "team:" + team_id if team_id else ""
        if owner != self._goal_owner:
            self._select_goal_owner(owner)
        theme = get_theme()
        team_workflows = tuple(item for item in service.role_workflows() if team_id and item.default_team_id == team_id)
        shared_workflow_id = workflow_id or (team_workflows[0].id if len(team_workflows) == 1 else "")
        run_label = _T("Start multi-step card") if shared_workflow_id else _T("Advanced team run")
        prepare_label = _T("Prepare only") if shared_workflow_id else _T("Attach only")
        imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
        imgui.text(_T("Card goal") if workflow_id else _T("Attach a task"))
        imgui.pop_style_color()
        input_scope = push_text_input()
        try:
            hint = _T("Describe the result you want from this card") if workflow_id else _T("Describe the result you want the role team to complete")
            if input_height is None:
                changed, value = imgui.input_text_with_hint(
                    "##RoleTaskGoal", hint, self.task_goal,
                )
            else:
                changed, value = imgui.input_text_multiline(
                    "##RoleTaskGoal", self.task_goal,
                    (max(1.0, imgui.get_content_region_avail()[0]), input_height),
                    imgui.InputTextFlags.WORD_WRAP,
                )
                if not value and not imgui.is_item_active():
                    pmin, pmax = imgui.get_item_rect_min(), imgui.get_item_rect_max()
                    pad_x, pad_y = imgui.get_style().frame_padding
                    draw_ellipsized_text(
                        imgui.get_window_draw_list(),
                        (pmin[0] + pad_x, pmin[1] + pad_y),
                        (pmax[0] - pad_x, pmin[1] + pad_y + imgui.get_text_line_height()),
                        hint, theme.palette.text_muted,
                    )
        finally:
            input_scope.pop()
        if changed:
            self.task_goal = value
        if input_height is None:
            run_clicked = self._button(run_label, "##MountRun", first=True)
            queue_clicked = self._button(prepare_label, "##MountOnly")
        else:
            width = imgui.get_content_region_avail()[0]
            if not stack_actions:
                width = (width - imgui.get_style().item_spacing[0]) * 0.5
            size = (max(1.0, width), imgui.get_frame_height())
            run_clicked = CustomWidgets.button(
                f'{run_label}##MountRun', size, sound_key="switch",
            )
            if not stack_actions:
                imgui.same_line()
            queue_clicked = CustomWidgets.button(
                f'{prepare_label}##MountOnly', size, sound_key="switch",
            )
        if not (run_clicked or queue_clicked):
            return
        goal = self.task_goal.strip()
        if not goal:
            app.push_error_message(_T("Describe a goal before attaching a task"))
            return
        def prepare(_context: Context) -> None:
            try:
                if shared_workflow_id:
                    session = app.agent_panel._current_session()
                    workspace = app.card_workspace
                    if not workspace.initialized:
                        workspace._initialize()
                    workspace.library.refresh(workflows=service.role_workflows())
                    host = app.agent_panel.hero_tasks
                    job = host.prepare_cards(("workflow:"+shared_workflow_id,), session.id, goal=goal, mode="auto")
                    if job is None:
                        raise ValueError("Finish the current conversation before preparing a workflow")
                    self.selected_job_id = job.id
                    app.agent_panel.reveal_companion_task(job.id)
                    self.close()
                    if run_clicked and job.status == "ready":
                        host.enqueue_run(job.id)
                else:
                    # Team templates without a unique workflow remain an
                    # explicitly advanced entry for their authored runner.
                    job = service.mount_role_task(goal, team_id=team_id, auto_run=run_clicked, start=run_clicked)
                    self.selected_job_id = job.id
                    self.active_tab = TAB_JOBS
                    app.push_info_message(_T("Task attached: %s") % _state_label(job.status))
            except (OSError, ValueError) as exc:
                app.push_error_message(_T(str(exc)))
        app.schedule_action(prepare)

    def _draw_roles_tab(self, app: "AIStudio", service: "AgentService") -> None:
        if self._hero_profiles is None:
            self._hero_profiles = HeroProfileView()
        self._hero_profiles.draw(self, app, service, GLOBAL_SCALE)

    def _start_with_hero(self, app: "AIStudio", service: "AgentService",
                         role: RoleDefinition, state: RoleState | None) -> None:
        """Choose the exact personal instance and preserve the current draft."""
        session_id = app.agent_panel._current_session().id
        state_id = state.id if state is not None else ""

        def activate(_context: Context) -> None:
            try:
                service.activate_role(session_id, role.id, role_state_id=state_id)
                service.config.set_last_role(role.id)
                app.set_scene_mode(False)
                app.select_active_panel(AIStudioPanelType.AI_AGENT)
                app.agent_panel._focus_input = True
                self.close()
            except (OSError, ValueError) as exc:
                app.push_error_message(_T(str(exc)))

        app.schedule_action(activate)

    def _draw_role_detail(
        self,
        app: "AIStudio",
        service: "AgentService",
        role: RoleDefinition,
    ) -> None:
        theme = get_theme()
        role_name = self._content(role, "name")
        role_description = self._content(role, "description")
        role_mission = self._content(role, "mission")
        imgui.text(role_name)
        if role_description:
            imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
            imgui.text_wrapped(role_description)
            imgui.pop_style_color()
        imgui.text_wrapped(_T("Mission: %s") % (role_mission or role_description))
        states = service.role_system.role_states(role.id)
        session = app.agent_panel._current_session()
        state = next((item for item in states if item.id == session.role_state_id), None)
        if state is None:
            state = states[0] if states else service.role_system.ensure_role_state(role.id)
        if self._button(role_display(_T("Activate hero")), "##ActivateRole", first=True):
            try:
                service.equip_role(session.id, role.id)
                app.push_info_message(role_display(_T("Hero activated: %s")) % role_name)
            except (OSError, ValueError) as exc:
                app.push_error_message(_T(str(exc)))
        imgui.separator()
        imgui.text(_T("Working habits"))
        habits = role_talents(role, state)
        if habits:
            for habit in habits[:3]:
                imgui.text_wrapped(self._content(habit, "name"))
                if imgui.is_item_hovered():
                    request_item_tooltip(self._content(habit, "description"))
            if len(habits) > 3:
                imgui.text_wrapped(_T("%d more in customization") % (len(habits) - 3))
        else:
            imgui.text_wrapped(_T("No additional working habits selected"))
        imgui.separator()
        self._draw_recommended_cards(app, service, role)
        imgui.separator()
        if self._draw_fold(f"memory_{role.id}", _T("Memory and customization")):
            memories = service.role_system.memories_for_role(state.id)
            imgui.text_wrapped(_T("Memory items: %d") % len(memories))
            for memory in memories[:5]:
                marker = _T("Approved") if memory.approved else _T("Pending review")
                imgui.text_wrapped(f"{marker}: {memory.content}")
            self._draw_role_profile_editor(app, service, role, state)

    def _draw_recommended_cards(
        self, app: "AIStudio", service: "AgentService", role: RoleDefinition,
    ) -> None:
        imgui.text(_T("Recommended cards"))
        recommendations = [
            (command_set, command)
            for command_set in service.role_command_sets()
            for command in command_set.commands
            if command_set.id in role.command_sets
            or command_set.qualified_id(command) in role.command_slots
        ]
        preferred = {identifier: index for index, identifier in enumerate(role.command_slots) if identifier}
        recommendations.sort(key=lambda pair: preferred.get(pair[0].qualified_id(pair[1]), len(preferred)))
        for command_set, command in recommendations[:4]:
            card_id = "command:" + command_set.qualified_id(command)
            if self._button(self._content(command, "name"), f"##RoleCard_{card_id}", first=True):
                app.card_workspace.open_card_details(card_id)
                self.close()
            if imgui.is_item_hovered():
                request_item_tooltip(self._content(command, "description"))
        if self._button(_T("Browse all cards"), "##RoleBrowseCards", first=True):
            app.card_workspace.open_library()
            self.close()
        imgui.text_wrapped(_T("Switching heroes keeps your favorite cards."))

    def _draw_role_profile_editor(
        self,
        app: "AIStudio",
        service: "AgentService",
        role: RoleDefinition,
        state: RoleState,
    ) -> None:
        """Preserve personal habits and advanced overrides without default clutter."""
        imgui.separator()
        imgui.text(_T("Working habits"))
        imgui.push_style_color(imgui.Col.TEXT, get_theme().palette.text_muted)
        imgui.text_wrapped(_T("Choose reusable habits for this role instance."))
        imgui.pop_style_color()
        selected = set(role_talent_ids(role, state))
        available = list(BUILTIN_TALENTS)
        for identifier in dict.fromkeys((*role_talent_ids(role, None), *role_talent_ids(role, state))):
            talent = talent_by_id(identifier)
            if talent is not None and all(item.id != talent.id for item in available):
                available.append(talent)
        changed_talents = False
        for talent in available:
            imgui.push_id(f"role_profile_talent_{talent.id}")
            changed, checked = imgui.checkbox(
                f"{self._content(talent, 'name')}##TalentToggle",
                talent.id in selected,
            )
            if changed:
                changed_talents = True
                if checked:
                    selected.add(talent.id)
                else:
                    selected.discard(talent.id)
            if imgui.is_item_hovered():
                request_item_tooltip(self._content(talent, "description"))
            imgui.pop_id()
        if changed_talents:
            try:
                state = service.role_system.update_role_profile(
                    role.id,
                    state_id=state.id,
                    selected_talent_ids=tuple(dict.fromkeys((
                        *(talent.id for talent in available if talent.id in selected),
                        *(identifier for identifier in role_talent_ids(role, state)
                          if identifier in selected),
                    ))),
                )
            except (OSError, ValueError) as exc:
                app.push_error_message(str(exc))
            else:
                service.refresh_role_prompt(role.id, state.id)

        imgui.separator()
        if not self._draw_fold(f"behavior_{role.id}", _T("Advanced behavior and records")):
            return
        imgui.text_wrapped(
            _T("Experience %.1f  Reliability %.0f%%  Status %s")
            % (state.total_experience, state.reliability * 100.0, _enum_label(state.status))
        )
        experience = service.role_system.store.list_experience(state.id)
        imgui.text_wrapped(_T("Evidence events: %d") % len(experience))
        if role.routing_tags:
            imgui.text_wrapped(_T("Capabilities: %s") % ", ".join(role.routing_tags))
        imgui.text(_T("Behavior tendencies"))
        imgui.push_style_color(imgui.Col.TEXT, get_theme().palette.text_muted)
        imgui.text_wrapped(
            _T("These values shape how the role plans and communicates; safety rules still apply.")
        )
        imgui.pop_style_color()
        effective = effective_behavior(role, state)
        imgui.text_wrapped(
            _T("Effective: plan %.0f%% · verify %.0f%% · initiative %.0f%%")
            % (
                effective.planning * 100.0,
                effective.verification * 100.0,
                effective.initiative * 100.0,
            )
        )
        behavior_keys = (
            ("initiative", _T("Initiative")),
            ("planning", _T("Planning")),
            ("creativity", _T("Creativity")),
            ("risk_tolerance", _T("Risk tolerance")),
            ("verification", _T("Verification")),
            ("communication", _T("Communication")),
        )
        overrides = dict(state.behavior_overrides)
        changed_behavior = False
        for key, label in behavior_keys:
            value = float(overrides.get(key, getattr(role.behavior, key))) * 100.0
            changed, new_value = CustomWidgets.labeled_slider_float(
                f"##RoleTendency_{key}",
                value,
                0.0,
                100.0,
                text=label,
                fmt="%.0f%%",
                step=1.0,
                hover_border=True,
                reset_value=float(getattr(role.behavior, key)) * 100.0,
            )
            if changed:
                overrides[key] = max(0.0, min(1.0, float(new_value) / 100.0))
                changed_behavior = True
        if changed_behavior:
            try:
                service.role_system.update_role_profile(
                    role.id,
                    state_id=state.id,
                    behavior_overrides=overrides,
                )
            except (OSError, ValueError) as exc:
                app.push_error_message(str(exc))
            else:
                service.refresh_role_prompt(role.id, state.id)
        if self._button(_T("Reset role profile"), "##ResetRoleProfile", first=True):
            try:
                service.role_system.reset_role_profile(role.id, state_id=state.id)
                service.refresh_role_prompt(role.id, state.id)
                app.push_info_message(_T("Role profile reset"))
            except (OSError, ValueError) as exc:
                app.push_error_message(str(exc))

    def _draw_workflows_tab(
        self,
        app: "AIStudio",
        service: "AgentService",
    ) -> None:
        registered = service.role_workflows()
        if self.selected_workflow_id and not any(item.id == self.selected_workflow_id for item in registered):
            imgui.text_wrapped(_T("This multi-step card is no longer available"))
            if self._button(_T("Browse all cards"), "##MissingWorkflowCards", first=True):
                app.card_workspace.open_workflow_library()
                self.close()
            return
        workflows = [
            workflow
            for workflow in registered
            if _match(
                self.search,
                workflow.name,
                workflow.description,
                workflow.goal,
                self._content(workflow, "name"),
                self._content(workflow, "description"),
                self._content(workflow, "goal"),
            )
        ]
        self._draw_search_and_reload(
            app,
            service,
            _T("Search workflows"),
            create_kind="workflow",
        )
        if not workflows:
            imgui.text_wrapped(_T("No workflows found"))
            return
        selected = self._selected(workflows, self.selected_workflow_id)
        if selected is not None and "workflow:" + selected.id != self._goal_owner:
            self._select_workflow(selected.id)
        self._draw_split(
            "##WorkflowPlanList",
            "##WorkflowPlanDetail",
            workflows,
            self.selected_workflow_id,
            lambda _workflow: "navigation/workflows",
            self._select_workflow,
            lambda workflow: self._draw_workflow_detail(app, service, workflow),
            detail_scrollable=False,
        )

    def _draw_workflow_detail(
        self,
        app: "AIStudio",
        service: "AgentService",
        workflow: WorkflowPlan,
    ) -> None:
        style = imgui.get_style()
        avail_w, avail_h = imgui.get_content_region_avail()
        spacing_x, spacing_y = style.item_spacing
        line_h = imgui.get_text_line_height()
        frame_h = imgui.get_frame_height()
        splitter_h = _WORKFLOW_SPLITTER_HEIGHT * GLOBAL_SCALE
        button_w = max(
            imgui.calc_text_size(_T("Start multi-step card"))[0],
            imgui.calc_text_size(_T("Prepare only"))[0],
        ) + style.frame_padding[0] * 2.0
        stack_actions = button_w * 2.0 + spacing_x > avail_w
        action_h = frame_h * 2.0 + spacing_y if stack_actions else frame_h
        # Reserve the entire fixed footer before sizing the scrollable steps.
        footer_h = splitter_h + line_h + action_h + spacing_y * 4.0
        available_input_h = max(1.0, avail_h - footer_h)
        details_min_h = min(
            _WORKFLOW_DETAILS_MIN_HEIGHT * GLOBAL_SCALE, available_input_h * 0.35,
        )
        max_input_h = max(1.0, available_input_h - details_min_h)
        min_input_h = min(line_h * 2.0 + style.frame_padding[1] * 2.0, max_input_h)
        preferred_h = self._workflow_goal_height
        if preferred_h is None:
            preferred_h = line_h * 4.0 + style.frame_padding[1] * 2.0
        input_h = max(min_input_h, min(preferred_h, max_input_h))
        details_h = max(1.0, avail_h - footer_h - input_h)
        scrollbar_scope = push_scrollbar(get_theme().palette.bg_base)
        try:
            with with_child("##WorkflowSteps", (0.0, details_h)):
                self._draw_workflow_steps(service, workflow)
        finally:
            scrollbar_scope.pop()
        self._draw_workflow_goal_splitter(input_h, min_input_h, max_input_h)
        self._draw_task_mount_controls(
            app, service,
            workflow_id=workflow.id,
            team_id=workflow.default_team_id,
            input_height=input_h,
            stack_actions=stack_actions,
        )

    def _draw_workflow_goal_splitter(
        self, input_height: float, min_height: float, max_height: float,
    ) -> None:
        imgui.invisible_button(
            "##WorkflowGoalSplitter",
            (max(1.0, imgui.get_content_region_avail()[0]),
             _WORKFLOW_SPLITTER_HEIGHT * GLOBAL_SCALE),
        )
        hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
        if hovered or active:
            imgui.set_mouse_cursor(imgui.MouseCursor.RESIZE_NS)
        if active and imgui.is_mouse_dragging(imgui.MouseButton.LEFT):
            # The bottom stays anchored; dragging the top edge upward grows it.
            self._workflow_goal_height = max(
                min_height, min(max_height, input_height - imgui.get_io().mouse_delta[1]),
            )
        theme = get_theme()
        color = theme.palette.accent if hovered or active else theme.palette.divider
        pmin, pmax = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        center_x = (pmin[0] + pmax[0]) * 0.5
        center_y = (pmin[1] + pmax[1]) * 0.5
        half_width = min(24.0 * GLOBAL_SCALE, (pmax[0] - pmin[0]) * 0.5)
        imgui.get_window_draw_list().add_line(
            (center_x - half_width, center_y), (center_x + half_width, center_y),
            imgui.get_color_u32(color), 2.0 * GLOBAL_SCALE,
        )

    def _draw_workflow_steps(
        self, service: "AgentService", workflow: WorkflowPlan,
    ) -> None:
        theme = get_theme()
        workflow_name = self._content(workflow, "name")
        workflow_description = self._content(workflow, "description")
        workflow_goal = self._content(workflow, "goal")
        imgui.text(workflow_name)
        if workflow_description:
            imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
            imgui.text_wrapped(workflow_description)
            imgui.pop_style_color()
        imgui.text_wrapped(_T("Goal: %s") % workflow_goal)
        imgui.text_wrapped(_T("Preparing does not run this card. Starting may use models or paid tools under your current permissions."))
        if workflow.default_team_id:
            team = next(
                (
                    item
                    for item in service.role_teams()
                    if item.id == workflow.default_team_id
                ),
                None,
            )
            team_name = (
                self._content(team, "name")
                if team is not None
                else workflow.default_team_id
            )
            imgui.text_wrapped(_T("Default team: %s") % team_name)
        imgui.separator()
        for index, stage in enumerate(workflow.stages, start=1):
            imgui.text(_T("Step %d: %s") % (index, self._content(stage, "name")))
            imgui.text_wrapped(self._content(stage, "goal"))
            details = []
            if stage.required_tags:
                details.append(_T("Capabilities: %s") % ", ".join(stage.required_tags))
            if stage.output_types:
                details.append(_T("Outputs: %s") % ", ".join(stage.output_types))
            if stage.required_slots:
                details.append(_T("Team slots: %s") % ", ".join(stage.required_slots))
            if details:
                imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
                for detail in details:
                    imgui.text_wrapped(detail)
                imgui.pop_style_color()
            imgui.separator()

    def _draw_commands_tab(self, app: "AIStudio", service: "AgentService") -> None:
        command_sets = [
            command_set
            for command_set in service.role_command_sets()
            if _match(
                self.search,
                command_set.name,
                command_set.description,
                self._content(command_set, "name"),
                self._content(command_set, "description"),
                *(command.name for command in command_set.commands),
                *(self._content(command, "name") for command in command_set.commands),
            )
        ]
        self._draw_search_and_reload(
            app,
            service,
            _T("Search commands"),
            create_kind="command_set",
        )
        if not command_sets:
            imgui.text_wrapped(_T("No command sets found"))
            return
        selected = self._selected(command_sets, self.selected_command_set_id)
        if selected is not None:
            self.selected_command_set_id = selected.id
        self._draw_split(
            "##CommandSetList",
            "##CommandSetDetail",
            command_sets,
            self.selected_command_set_id,
            lambda command_set: command_set.icon or "navigation/roles",
            lambda command_set_id: setattr(
                self,
                "selected_command_set_id",
                command_set_id,
            ),
            lambda command_set: self._draw_command_set_detail(
                app,
                service,
                command_set,
            ),
        )

    def _draw_command_set_detail(
        self,
        app: "AIStudio",
        service: "AgentService",
        command_set: CommandSet,
    ) -> None:
        theme = get_theme()
        command_set_name = self._content(command_set, "name")
        command_set_description = self._content(command_set, "description")
        imgui.text(command_set_name)
        if command_set_description:
            imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
            imgui.text_wrapped(command_set_description)
            imgui.pop_style_color()
        if not command_set.commands:
            imgui.text_wrapped(_T("This command set is empty"))
            return
        for command in command_set.commands:
            imgui.push_id(f"command_{command_set.id}_{command.id}")
            command_name = self._content(command, "name")
            command_description = self._content(command, "description")
            imgui.text(command_name)
            if command_description:
                imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
                imgui.text_wrapped(command_description)
                imgui.pop_style_color()
            mode = _T("Send") if command.mode == "send" else _T("Insert")
            imgui.text_wrapped(_T("Mode: %s") % mode)
            if self._button(_T("Open card"), "##OpenCommandCard", first=True):
                app.card_workspace.open_card_details("command:" + command_set.qualified_id(command))
                self.close()
            imgui.separator()
            imgui.pop_id()

    def _draw_teams_tab(self, app: "AIStudio", service: "AgentService") -> None:
        teams = [
            team
            for team in service.role_teams()
            if _match(
                self.search,
                team.name,
                team.description,
                team.goal,
                self._content(team, "name"),
                self._content(team, "description"),
                self._content(team, "goal"),
                *(member.role_id for member in team.members),
            )
        ]
        self._draw_search_and_reload(
            app,
            service,
            _T("Search teams"),
            create_kind="team",
        )
        if not teams:
            imgui.text_wrapped(_T("No teams found"))
            return
        selected = self._selected(teams, self.selected_team_id)
        if selected is not None:
            self.selected_team_id = selected.id
        self._draw_split(
            "##TeamDefinitionList",
            "##TeamDefinitionDetail",
            teams,
            self.selected_team_id,
            lambda _team: "generation/genesis",
            lambda team_id: setattr(self, "selected_team_id", team_id),
            lambda team: self._draw_team_detail(app, service, team),
        )

    def _draw_team_detail(
        self,
        app: "AIStudio",
        service: "AgentService",
        team: TeamDefinition,
    ) -> None:
        theme = get_theme()
        roles = {role.id: role for role in service.role_definitions()}
        team_name = self._content(team, "name")
        team_description = self._content(team, "description")
        team_goal = self._content(team, "goal")
        imgui.text(team_name)
        if team_description:
            imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
            imgui.text_wrapped(team_description)
            imgui.pop_style_color()
        imgui.text_wrapped(
            _T("Coordination: %s") % _enum_label(team.coordination_mode)
        )
        if team_goal:
            imgui.text_wrapped(_T("Goal: %s") % team_goal)
        imgui.separator()
        for member in team.members:
            role = roles.get(member.role_id)
            label = self._content(role, "name") if role is not None else member.role_id
            imgui.text(_T("%s  /  %s") % (label, member.slot))
            stages = ", ".join(member.stage_ids) or _T("Any matching stage")
            imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
            imgui.text_wrapped(_T("Stages: %s") % stages)
            imgui.pop_style_color()
        imgui.separator()
        self._draw_task_mount_controls(app, service, team_id=team.id)

    def _draw_jobs_tab(self, app: "AIStudio", service: "AgentService") -> None:
        jobs = [
            job
            for job in service.role_jobs()
            if _match(
                self.search,
                job.goal,
                self._content(job, "goal"),
                job.status,
                job.workflow.name,
                self._content(job.workflow, "name"),
                job.team.name,
                self._content(job.team, "name"),
            )
        ]
        self._draw_search_and_reload(
            app,
            service,
            _T("Search tasks"),
            create_kind="task",
        )
        if not jobs:
            imgui.text_wrapped(_T("No attached tasks"))
            return
        selected = self._selected(jobs, self.selected_job_id)
        if selected is not None:
            self.selected_job_id = selected.id
        self._draw_split(
            "##TaskJobList",
            "##TaskJobDetail",
            jobs,
            self.selected_job_id,
            lambda job: (
                "common/status/check_success"
                if job.status == "completed"
                else "common/status/warning"
                if job.status in {"failed", "blocked"}
                else "generation/genesis"
            ),
            lambda job_id: setattr(self, "selected_job_id", job_id),
            lambda job: self._draw_job_detail(app, service, job),
        )

    def _draw_job_detail(
        self,
        app: "AIStudio",
        service: "AgentService",
        job: TaskJob,
    ) -> None:
        if job.card_task.get("schema") in {1, 2}:
            imgui.text_wrapped(job.goal)
            imgui.text_wrapped(_T("This task is managed in the shared squad workspace."))
            if self._button(_T("View companion task"), "##OpenCompanionJob", first=True):
                app.schedule_action(lambda _context: app.agent_panel.reveal_companion_task(job.id))
            return
        theme = get_theme()
        imgui.text(self._content(job.workflow, "name"))
        imgui.text_wrapped(self._content(job, "goal"))
        status_color = (
            theme.palette.warning
            if job.status in {"failed", "blocked"}
            else theme.palette.accent
            if job.status in {"queued", "running", "completed"}
            else theme.palette.text_muted
        )
        imgui.push_style_color(imgui.Col.TEXT, status_color)
        imgui.text(_T("Status: %s") % _state_label(job.status))
        imgui.pop_style_color()
        imgui.text_wrapped(
            _T("Team: %s  Coordination: %s")
            % (
                self._content(job.team, "name"),
                _enum_label(job.team.coordination_mode),
            )
        )
        if job.last_error:
            imgui.push_style_color(imgui.Col.TEXT, theme.palette.warning)
            imgui.text_wrapped(job.last_error)
            imgui.pop_style_color()
        if job.status in {"mounted", "paused", "blocked"}:
            if self._button(_T("Resume task"), "##ResumeTask", first=True):
                try:
                    service.resume_role_job(job.id)
                except (OSError, ValueError) as exc:
                    app.push_error_message(str(exc))
        if job.status in {"queued", "running"}:
            if self._button(_T("Stop task"), "##StopTask", first=True):
                service.stop_role_job(job.id)
        imgui.separator()
        assignments = {
            assignment.stage_id: assignment for assignment in job.team.assignments
        }
        stages = {stage.id: stage for stage in job.workflow.stages}
        roles = {role.id: role for role in service.role_definitions()}
        for index, checkpoint in enumerate(job.checkpoints, start=1):
            assignment = assignments.get(checkpoint.stage_id)
            stage = stages.get(checkpoint.stage_id)
            role = roles.get(assignment.role_id) if assignment is not None else None
            role_name = self._content(role, "name") if role is not None else _T("Unassigned")
            stage_name = (
                self._content(stage, "name") if stage is not None else checkpoint.stage_id
            )
            imgui.text(
                _T("Step %d: %s  /  %s")
                % (index, stage_name, _state_label(checkpoint.status))
            )
            imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
            imgui.text_wrapped(_T("Role: %s") % role_name)
            imgui.pop_style_color()
            if checkpoint.output_summary:
                imgui.text_wrapped(checkpoint.output_summary)
            if checkpoint.error:
                imgui.push_style_color(imgui.Col.TEXT, theme.palette.warning)
                imgui.text_wrapped(checkpoint.error)
                imgui.pop_style_color()
            imgui.separator()


__all__ = [
    "RoleCenterWindow",
    "TAB_COMMANDS",
    "TAB_JOBS",
    "TAB_ROLES",
    "TAB_TEAMS",
    "TAB_WORKFLOWS",
]
