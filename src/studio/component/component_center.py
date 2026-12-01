"""One capability-oriented home for cached setup status and explicit preparation."""
from __future__ import annotations

from math import pi

from slimgui import imgui

from ..gui.panel_header import PanelHeaderState, draw_panel_header

from ..gui.display_scale import ui_unit

from ..agent.mcp.errors import format_message
from ..gui.app.style_scopes import push_shell_window
from ..gui.app.themes import get_theme
from ..gui.overlay_manager import OverlayLevel
from ..gui.panel_resize import draw_window_resize_handles
from ..gui.paint import draw_centered_icon, stroke_layers
from ..gui.scene_surfaces import draw_framed_surface, scene_button, scene_label, control_icon_button
from ..gui.tooltip import draw_text_tooltip, request_item_tooltip
from ..gui.widgets import CustomWidgets, mouse_hovering_rect
from ..gui.window_bounds import clamp_pos, get_viewport_safe_rect
from ...i18n import _T
from ...utils import get_pref


_OWNER = "component:center"
_CHECKING_SNAPSHOT = {"state": "checking", "items": (), "busy": False}
_THEME = None
_VISUALS = None
_STATE_LABELS = {
    "ready": "Ready", "configured": "Configured", "not_configured": "Not configured",
    "optional": "Optional", "checking": "Checking", "busy": "Preparing components",
    "missing": "Not ready", "error": "Preparation failed", "attention": "Needs attention",
    "permissions": "Permissions needed", "cancelled": "Canceled",
    "installing": "Preparing components", "restart_required": "Restart required",
}
_PRIORITY = {name: index for index, name in enumerate((
    "error", "permissions", "restart_required", "attention", "busy", "installing", "checking", "missing",
    "not_configured", "cancelled", "optional", "configured", "ready"))}
_CAPABILITIES = (
    ("blender", "Blender Scene Tools", "runtime/blender_scene"),
    ("mcp", "External tool extensions", "runtime/external_tools"),
    ("computer", "Computer control", "runtime/computer_control"),
    ("model_service", "Model service", "runtime/model_service"),
    ("history_path", "Generation history path", "runtime/history_path"),
)
_ACTIONS = {"prepare": "Prepare", "retry": "Retry", "configure": "Configure",
            "permissions": "Permissions"}


def capability_groups(snapshot):
    """Group display rows without concealing an individual server's diagnosis."""
    grouped = {key: [] for key, _label, _icon in _CAPABILITIES}
    for item in snapshot.get("items", ()):
        identity = item.get("id", "")
        grouped[identity if identity in grouped else "mcp"].append(item)
    result = []
    for key, label, icon in _CAPABILITIES:
        items = tuple(grouped[key])
        required = tuple(item for item in items if item.get("required", False))
        candidates = required or items
        lead = min(candidates, key=lambda value: _PRIORITY.get(value.get("state"), 4)) if candidates else None
        state = lead.get("state", "checking") if lead else "optional"
        action_items = tuple(item for item in candidates if item.get("action") in _ACTIONS)
        action_item = min(action_items, key=lambda value: _PRIORITY.get(value.get("state"), 4)) if action_items else None
        result.append({"id": key, "label": label, "icon": icon, "state": state,
                       "required": bool(required), "items": items, "action_item": action_item})
    return tuple(result)


def component_visuals(theme=None):
    """Theme values are resolved once per strong theme identity, not per control."""
    global _THEME, _VISUALS
    theme = get_theme() if theme is None else theme
    if theme is not _THEME:
        palette = theme.palette
        _VISUALS = {"text": palette.text, "muted": palette.text_muted, "body": palette.surface,
                    "ready": palette.text_muted, "configured": palette.text_muted,
                    "optional": palette.text_muted, "not_configured": palette.text_muted,
                    "checking": palette.accent, "busy": palette.accent, "installing": palette.accent,
                    "missing": palette.warning, "attention": palette.warning,
                    "permissions": palette.warning, "restart_required": palette.warning, "cancelled": palette.text_muted,
                    "error": palette.danger, "hover": palette.surface_hovered,
                    "border": palette.border, "stroke": stroke_layers(theme.controls.window.stroke)}
        _THEME = theme
    return _VISUALS


def _progress(value):
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return max(0.0, min(1.0, value)) if value == value else None


class ComponentCenter:
    """Draw snapshots only; network, runtime probes and installs belong to service."""

    def __init__(self, app):
        self.app = app
        self._header_state = PanelHeaderState()
        self.visible = False
        self.keyboard_owned = False
        self.include_computer = False
        self.expanded = set()
        self.rect = None
        self.body_rect = None
        self.status_rect = None
        self.control_rects = {}
        self._position = None
        self._size = None
        self._layout_scale = None
        self._layout = None
        self._focus = False
        self._snapshot_source = None
        self._snapshot_revision = None
        self._service_source = None
        self._last_snapshot = None
        self._groups = ()
        self._diagnostic_expanded = False
        self._scroll_to_diagnostic = False

    @property
    def service(self):
        return getattr(getattr(getattr(self.app, "agent_panel", None), "service", None),
                       "component_readiness", None)

    @property
    def window_rect(self):
        return self.rect if self.visible else None

    def hit_test(self, position):
        if not self.visible or self.rect is None:
            return False
        x, y, width, height = self.rect
        return x <= position[0] < x + width and y <= position[1] < y + height

    def _snapshot(self) -> dict:
        service = self.service
        if service is None:
            self._service_source, self._snapshot_revision = None, None
            return _CHECKING_SNAPSHOT
        # The isolated copy is deep; only take a new one after the service publishes a change.
        if service is not self._service_source or service.revision != self._snapshot_revision:
            self._last_snapshot = service.snapshot()
            self._service_source, self._snapshot_revision = service, self._last_snapshot.get("revision")
        return self._last_snapshot

    def _capabilities(self, snapshot):
        source = snapshot.get("revision")
        source = (self._service_source, source) if source is not None else snapshot
        if source != self._snapshot_source:
            self._snapshot_source = source
            self._groups = capability_groups(snapshot)
        return self._groups

    def activity_status(self) -> dict[str, str | float | None] | None:
        """Preparation and blocking failures reach the activity island; ready stays silent."""
        snapshot = self._snapshot()
        state = snapshot.get("state", "checking")
        if state in {"busy", "installing"}:
            return {"id": "runtime", "status": "preparing", "title": "Runtime environment",
                    "message": "Preparing components", "progress": _progress(snapshot.get("progress")),
                    "revision": "busy"}
        if state in {"error", "missing"}:
            return {"id": "runtime", "status": "waiting", "title": "Runtime environment",
                    "message": _STATE_LABELS[state], "revision": state}
        return None

    def open(self):
        self._sync_generation_history_path()
        self.visible = True
        self._focus = True
        if self._position is None and self.status_rect is not None:
            self._position = self.status_rect[0][0], self.status_rect[1][1] + 8
        return True

    def _sync_generation_history_path(self) -> None:
        """Copy Blender-owned preferences before the worker checks the path."""

        service = self.service
        if service is not None:
            service.update_generation_history_path(
                str(get_pref().output_cache_dir or "")
            )

    def toggle(self):
        if self.visible:
            self.close()
        else:
            self.open()
        return self.visible

    def close(self):
        """Hide the window; an explicit Cancel button owns preparation cancellation."""
        self.visible = False
        self.keyboard_owned = False
        self.rect = self.body_rect = None
        self.control_rects.clear()
        overlays = getattr(self.app, "overlay_manager", None)
        if overlays is not None:
            overlays.invalidate_owner(_OWNER)

    def _resize_by(self, delta, edges, unit, safe) -> None:
        if self._size is None or self._position is None:
            return
        min_width, min_height = min(360 * unit, safe.width), min(420 * unit, safe.height)
        max_width, max_height = safe.width, safe.height
        dx, dy = delta
        left = "left" in edges
        top = "top" in edges
        old_width, old_height = self._size
        new_width = max(min_width, min(max_width, old_width - dx if left else old_width + dx))
        new_height = max(min_height, min(max_height, old_height - dy if top else old_height + dy))
        if left:
            self._position = (self._position[0] + old_width - new_width, self._position[1])
        if top:
            self._position = (self._position[0], self._position[1] + old_height - new_height)
        self._size = (new_width, new_height)
        self._position = clamp_pos(self._position, self._size, safe)

    def _move_by(self, delta, safe) -> None:
        if self._position is None or self._size is None:
            return
        self._position = clamp_pos(
            (self._position[0] + delta[0], self._position[1] + delta[1]),
            self._size,
            safe,
        )

    def _record(self, key):
        self.control_rects[key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))

    def _framed_button(self, key, label="", *, size, unit, **kwargs):
        pos = tuple(imgui.get_cursor_screen_pos())
        pmax = (pos[0] + size[0], pos[1] + size[1])
        draw_framed_surface(imgui.get_window_draw_list(), pos, pmax, unit=unit, rounding=12 * unit,
                            hovered=bool(kwargs.get("enabled", True)) and mouse_hovering_rect(pos, pmax))
        return scene_button(key, label, size=size, unit=unit, kind="row", **kwargs)

    def draw_status_button(self, diameter):
        snapshot = self._snapshot()
        state = snapshot.get("state", "checking")
        visuals = component_visuals()
        diameter = max(1.0, float(diameter))
        clicked = control_icon_button("##ComponentReadiness", "runtime", size=diameter,
                                      unit=diameter / 40.0, selected=False,
                                      icon="runtime/runtime")
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        self.status_rect = lo, hi
        hovered = imgui.is_item_hovered()
        tint = visuals.get(state, visuals["attention"])
        if state in {"busy", "installing", "checking"}:
            fraction = _progress(snapshot.get("progress"))
            start = -pi * .5 if fraction is not None else imgui.get_time() * 2.5
            end = start + pi * 2 * max(.04, fraction if fraction is not None else .23)
            dl = imgui.get_window_draw_list()
            # A small corner arc communicates readiness while the four-grid
            # glyph and common tile remain the primary button shape.
            dl.path_arc_to((hi[0] - diameter * .16, hi[1] - diameter * .16), diameter * .09, start, end, 20)
            dl.path_stroke(imgui.get_color_u32(tint), imgui.DrawFlags.NONE, max(1.0, diameter * .035))
        elif state not in {"ready", "configured"}:
            dl = imgui.get_window_draw_list()
            dl.add_circle_filled((hi[0] - diameter * .16, hi[1] - diameter * .16), diameter * .045,
                                 imgui.get_color_u32(tint))
        rows = [row for row in self._capabilities(snapshot)
                if row["required"] and row["state"] not in {"ready", "configured"}]
        tips = tuple(
            _T(row["label"]) + " · " + _T(_STATE_LABELS.get(row["state"], "Needs attention"))
            for row in rows
        )
        if not tips:
            tips = (_T("Required components are ready") if state == "ready"
                    else _T(_STATE_LABELS.get(state, "Needs attention")),)
        draw_text_tooltip(
            self.app,
            _T("Runtime environment"),
            tips,
            anchor=(lo, hi),
            safe_rect=get_viewport_safe_rect(
                self.app.screen_width, self.app.screen_height, self.app.screen_scale,
            ),
            preferred="BELOW",
            hover_key="studio:components",
            hover_delay_ms=250.0,
            hovered=hovered,
        )
        if clicked:
            self.toggle()
        return bool(clicked)

    def _action(self, item):
        service = self.service
        if service is None:
            return
        action = item.get("action", "none")
        if action in {"prepare", "retry"}:
            service.prepare(include_computer=self.include_computer or item.get("id") == "computer")
        elif action in {"configure", "permissions"}:
            if action == "permissions":
                self.expanded.add("computer" if item.get("id") == "computer" else "mcp")
            callback = getattr(self.app, "open_component_settings", None)
            if callable(callback):
                callback(item.get("id", ""), action)

    def draw(self):
        self.control_rects = {}
        self.rect = self.body_rect = None
        self.keyboard_owned = False
        if not self.visible:
            return
        app = self.app
        unit = ui_unit(app.screen_scale)
        safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
        width, height = min(520 * unit, safe.width), min(560 * unit, safe.height)
        if width < 1 or height < 1:
            return
        safe_layout = (safe.x_min, safe.y_min, safe.x_max, safe.y_max)
        reset_size = (self._size is None or self._layout is None or self._layout[:4] != safe_layout
                      or self._layout_scale != unit)
        if reset_size:
            self._size = (width, height)
        self._layout_scale = unit
        width, height = self._size
        position = clamp_pos(self._position or (safe.x_min + 24 * unit, safe.y_min + 24 * unit), (width, height), safe)
        self._position = position
        layout = (safe.x_min, safe.y_min, safe.x_max, safe.y_max, width, height)
        # The position is owned by the custom title drag handle.  Applying it
        # only on ``APPEARING`` drops the updated position on the next frame,
        # making a successful drag appear to do nothing.
        imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
        self._layout = layout
        # The custom resize handles own the persisted size, so submit it on
        # every frame.  ``APPEARING`` would update ImGui only once and leave
        # the visible window at its pre-drag dimensions after ``_resize_by``
        # changes ``self._size``.
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        if self._focus:
            imgui.set_next_window_focus()
            self._focus = False
        scope = push_shell_window()
        padding = min(16 * unit, width * .035)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (padding, padding))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (8 * unit, 8 * unit))
        flags = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_SAVED_SETTINGS
                 | imgui.WindowFlags.NO_COLLAPSE | imgui.WindowFlags.NO_MOVE
                 | imgui.WindowFlags.NO_RESIZE
                 | imgui.WindowFlags.NO_BACKGROUND | imgui.WindowFlags.NO_SCROLLBAR
                 | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
        try:
            shown = imgui.begin("###InfHeartOSComponentCenter", False, flags)[0]
            try:
                x, y = imgui.get_window_pos()
                w, h = imgui.get_window_size()
                self._position = (x, y)
                self.rect = (x, y, w, h)
                self._size = (w, h)
                draw_framed_surface(imgui.get_window_draw_list(), (x, y), (x + w, y + h), unit=unit)
                overlays = getattr(app, "overlay_manager", None)
                if overlays is not None:
                    overlays.register_current_window(level=OverlayLevel.FLOATING, owner=_OWNER)
                if not shown:
                    return
                draw_window_resize_handles(
                    "##RuntimeEnvironment",
                    lambda delta, edges: self._resize_by(delta, edges, unit, safe),
                    handle=max(12 * unit, 1.0),
                )
                self.keyboard_owned = bool(imgui.is_window_focused(imgui.FocusedFlags.ROOT_AND_CHILD_WINDOWS))
                if self.keyboard_owned and imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                    self.close()
                    return
                snapshot = self._snapshot()
                self._draw_header(snapshot)
                if not self.visible:
                    return
                # On short viewports the whole center scrolls; normal layouts
                # keep the preparation controls available below the capability list.
                available = imgui.get_content_region_avail()
                detail = format_message(snapshot.get("detail"), _T)
                footer_h = self._footer_height(available[0], unit, detail)
                short = available[1] < footer_h + 95 * unit
                body_h = max(1.0, available[1] if short else available[1] - footer_h)
                visible_body = imgui.begin_child("##ComponentCapabilities", (0, body_h), 0, imgui.WindowFlags.NO_BACKGROUND)
                try:
                    bx, by = imgui.get_window_pos()
                    bw, bh = imgui.get_window_size()
                    self.body_rect = (bx, by, bw, bh)
                    if visible_body:
                        if detail and self._diagnostic_expanded:
                            imgui.text(_T("Details"))
                            if self._scroll_to_diagnostic:
                                imgui.set_scroll_here_y(0.0)
                                self._scroll_to_diagnostic = False
                            imgui.text_wrapped(detail)
                            self._record("diagnostic")
                        for group in self._capabilities(snapshot):
                            self._draw_capability(group, snapshot, unit)
                        if short:
                            self._draw_footer(snapshot, unit)
                finally:
                    imgui.end_child()
                if not short:
                    self._draw_footer(snapshot, unit)
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var(2)
            scope.pop()

    def _draw_header(self, snapshot: dict) -> None:
        # Use the bench's title density; viewport fitting still uses ui_unit.
        result = draw_panel_header(self.app.font_manager, self._header_state, "RuntimeEnvironmentHeader",
                                   "Runtime environment", "runtime/blender_scene", draggable=True,
                                   title_font_size=24.0)
        if result.drag_delta != (0.0, 0.0):
            safe = get_viewport_safe_rect(self.app.screen_width, self.app.screen_height, self.app.screen_scale)
            self._move_by(result.drag_delta, safe)
        if result.closed:
            self.close()
        self._record("close")
        imgui.push_style_color(imgui.Col.TEXT, component_visuals().get(snapshot.get("state"), component_visuals()["muted"]))
        try:
            imgui.text_wrapped(_T("Required components are ready") if snapshot.get("state") == "ready"
                               else _T(_STATE_LABELS.get(snapshot.get("state"), "Needs attention")))
        finally:
            imgui.pop_style_color()

    def _draw_capability(self, group, snapshot, unit):
        width = imgui.get_content_region_avail()[0]
        header_h = 56 * unit
        pos = tuple(imgui.get_cursor_screen_pos())
        action_item = group["action_item"]
        narrow = width < 330 * unit
        action_w = min(104 * unit, width) if action_item else 0
        header_w = width if narrow or not action_item else max(1.0, width - action_w - 8 * unit)
        expanded = group["id"] in self.expanded
        if self._framed_button("##ComponentGroup:" + group["id"], size=(header_w, header_h),
                               selected=expanded, unit=unit):
            if expanded:
                self.expanded.discard(group["id"])
            else:
                self.expanded.add(group["id"])
            expanded = not expanded
        self._record("group:" + group["id"])
        if imgui.is_item_hovered():
            request_item_tooltip(_T(group["label"]) + " · " + _T("Click for component details"))
        dl, visuals = imgui.get_window_draw_list(), component_visuals()
        icon_side = min(42 * unit, header_w * .18)
        icon_min = (pos[0] + 12 * unit, pos[1] + (header_h - icon_side) * .5)
        draw_centered_icon(dl, icon_min, (icon_min[0] + icon_side, icon_min[1] + icon_side),
                           group["icon"], (icon_side, icon_side), visuals["text"])
        text_x = icon_min[0] + icon_side + 10 * unit
        text_right = max(text_x, pos[0] + header_w - 32 * unit)
        scene_label(dl, (text_x, pos[1] + 6 * unit), (text_right, pos[1] + 29 * unit),
                    _T(group["label"]), unit=unit, size=18)
        scene_label(dl, (text_x, pos[1] + 30 * unit), (text_right, pos[1] + 50 * unit),
                    _T(_STATE_LABELS.get(group["state"], "Needs attention")), unit=unit, size=16,
                    color=visuals.get(group["state"], visuals["muted"]))
        cx, cy = pos[0] + header_w - 18 * unit, pos[1] + header_h * .5
        arrow = 4 * unit
        direction = -1 if expanded else 1
        dl.add_polyline(((cx - arrow, cy - direction * arrow * .4),
                         (cx, cy + direction * arrow * .6),
                         (cx + arrow, cy - direction * arrow * .4)),
                        imgui.get_color_u32(visuals["muted"]), imgui.DrawFlags.NONE, thickness=1.5 * unit)
        self.control_rects["chevron:" + group["id"]] = ((cx - arrow, cy - arrow), (cx + arrow, cy + arrow))
        if action_item:
            if not narrow:
                imgui.same_line(spacing=8 * unit)
            label = _ACTIONS.get(action_item.get("action"), "Configure")
            enabled = not snapshot.get("busy", False) and snapshot.get("state") != "checking" and self.service is not None
            if action_item.get("action") in {"configure", "permissions"}:
                enabled = enabled and callable(getattr(self.app, "open_component_settings", None))
            if self._framed_button("##ComponentAction:" + group["id"], _T(label),
                                   size=(width if narrow else action_w, 38 * unit if narrow else header_h),
                                   unit=unit, label_size=17, enabled=enabled):
                self._action(action_item)
            self._record("action:" + group["id"])
        if expanded:
            self._draw_details(group, unit)

    def _draw_details(self, group, unit):
        items = group["items"]
        if not items:
            imgui.text_wrapped(_T("No external tool extensions are enabled"))
            return
        for item in items:
            label = _T(item.get("label", "Component"))
            state = _T(_STATE_LABELS.get(item.get("state"), "Needs attention"))
            imgui.text_wrapped(label + " · " + state)
            detail = format_message(item.get("detail"), _T)
            if detail:
                imgui.push_style_color(imgui.Col.TEXT, component_visuals()["muted"])
                try:
                    imgui.text_wrapped(detail)
                finally:
                    imgui.pop_style_color()
            progress = _progress(item.get("progress"))
            if progress is not None and item.get("state") in {"busy", "installing"}:
                imgui.progress_bar(progress, (-1, max(4 * unit, 1)), "")
        imgui.dummy((0, 2 * unit))

    def _footer_height(self, width, unit, detail=""):
        """Measure the icon/action row; native checkbox padding is irrelevant."""
        gap = imgui.get_style().item_spacing[1]
        rows = 2 if width < 330 * unit else 1
        height = gap + rows * 42 * unit + (rows - 1) * gap
        if detail:
            height += gap + imgui.get_text_line_height()
        return height + 1.0

    def _draw_footer(self, snapshot, unit):
        service = self.service
        busy = bool(snapshot.get("busy", False))
        width = imgui.get_content_region_avail()[0]
        gap = 8 * unit
        # Computer Use is an optional preparation capability.  Keep the
        # control compact and visual so the footer follows the same tokenized
        # button language as the rest of InfHeartOS; the explanation lives in
        # a tooltip instead of a long checkbox label that wraps on narrow
        # windows.
        toggle_side = min(42 * unit, width)
        toggle_pos = tuple(imgui.get_cursor_screen_pos())
        toggle_max = (toggle_pos[0] + toggle_side, toggle_pos[1] + toggle_side)
        visuals = component_visuals()
        toggle_hovered = mouse_hovering_rect(toggle_pos, toggle_max)
        toggle_enabled = not busy
        draw_framed_surface(
            imgui.get_window_draw_list(), toggle_pos, toggle_max, unit=unit,
            rounding=12 * unit, hovered=toggle_hovered,
            selected=self.include_computer,
        )
        changed = CustomWidgets.invisible_button(
            "##PrepareComputer", (toggle_side, toggle_side), sound_key="click"
        )
        if changed and toggle_enabled:
            self.include_computer = not self.include_computer
        self._record("include_computer")
        computer_state = next(
            (item.get("state") for item in snapshot.get("items", ())
             if item.get("id") == "computer"),
            "optional",
        )
        state_tint = {
            "error": visuals["error"],
            "permissions": visuals["permissions"],
            "restart_required": visuals["restart_required"],
            "missing": visuals["missing"],
            "attention": visuals["attention"],
            "busy": visuals["busy"],
            "installing": visuals["installing"],
            "checking": visuals["checking"],
        }.get(computer_state)
        icon_tint = state_tint or (visuals["checking"] if self.include_computer else visuals["muted"])
        if busy:
            icon_tint = tuple(component_visuals()["muted"][:3]) + (0.55,)
        draw_centered_icon(
            imgui.get_window_draw_list(), toggle_pos, toggle_max,
            "runtime/computer_control", (toggle_side * .72, toggle_side * .72), icon_tint,
        )
        if imgui.is_item_hovered():
            request_item_tooltip(
                (_T("Include computer control preparation") if self.include_computer else
                 _T("Prepare computer control optionally"))
                + "\n" + _T("Optional. Prepares the computer driver without enabling desktop control.")
            )
        imgui.same_line(spacing=gap)
        narrow = width < 330 * unit
        # Reserve the icon toggle in the footer width calculation.  This keeps
        # the action pair aligned with the shared shell even when the center is
        # reduced to a compact viewport.
        content_width = max(1.0, width - toggle_side - gap)
        action_width = content_width if narrow else max(1, (content_width - gap) * .64)
        can_cancel = busy and snapshot.get("can_cancel", False)
        label = ("Cancel preparation" if can_cancel else "Waiting for preparation") if busy else "Prepare required components"
        computer_preparable = any(row["id"] == "computer" and
                                  (row["action_item"] or {}).get("action") in {"prepare", "retry"}
                                  for row in self._capabilities(snapshot))
        enabled = service is not None and snapshot.get("state") != "checking" and (
            can_cancel if busy else snapshot.get("can_prepare", False) or (self.include_computer and computer_preparable))
        if self._framed_button("##ComponentPrepare", _T(label), size=(action_width, 42 * unit),
                               unit=unit, label_size=17, enabled=enabled):
            if busy:
                service.cancel()
            else:
                service.prepare(include_computer=self.include_computer)
        self._record("cancel" if busy else "prepare")
        if not narrow:
            imgui.same_line(spacing=gap)
        if self._framed_button("##ComponentRefresh", _T("Check again"),
                               size=(width if narrow else max(1, content_width - action_width - gap), 42 * unit),
                               unit=unit, label_size=17, enabled=service is not None and not busy and snapshot.get("state") != "checking"):
            self._sync_generation_history_path()
            service.refresh()
        self._record("refresh")
        detail = format_message(snapshot.get("detail"), _T)
        if detail:
            line_height = imgui.get_text_line_height()
            lo = tuple(imgui.get_cursor_screen_pos())
            hi = (lo[0] + width, lo[1] + line_height)
            if imgui.invisible_button("##ComponentDiagnostic", (width, line_height)):
                self._diagnostic_expanded = not self._diagnostic_expanded
                self._scroll_to_diagnostic = self._diagnostic_expanded
            self._record("detail")
            summary = " ".join(detail.split())
            scene_label(imgui.get_window_draw_list(), lo, hi, summary, unit=1.0,
                        size=imgui.get_font_size(), color=component_visuals()["muted"])
            if imgui.is_item_hovered():
                imgui.set_mouse_cursor(imgui.MouseCursor.HAND)
                request_item_tooltip(detail)
