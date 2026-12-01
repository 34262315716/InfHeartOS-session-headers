"""Optional, compact arrangement controls beside the user's working view."""
from __future__ import annotations

from dataclasses import dataclass, replace
import time
from typing import TYPE_CHECKING

import bpy

from ...align_object.arrangement_runtime import (
    close_settings, current_settings, default_options, is_adjusting, open_settings, options_for_plane,
    request_update, reset_options,
)
from ...i18n import _T
from ...i18n.translations.asset_arrangement import CONTEXT
from ...utils.board_mode import is_board_view
from ..gui.display_scale import ui_unit
from ..gui.app.renderer import imgui
from ..gui.panel_header import PanelHeaderState, PanelHeaderAction, draw_panel_header
from ..gui.app.style_scopes import push_scrollbar, push_shell_window
from ..gui.app.themes import get_theme
from ..gui.controls import Drag, drag_style
from ..gui.overlay_manager import OverlayLevel
from ..gui.scene_surfaces import draw_framed_surface, scene_button, scene_label, surface_visuals
from ..gui.tooltip import draw_text_tooltip
from ..gui.undo_action import last_operator, undo_if_last
from ..gui.widgets import CustomWidgets
from ..gui.window_bounds import ViewportSafeRect, clamp_pos, get_scene_content_rect

if TYPE_CHECKING:
    from ...align_object.arrangement_runtime import ArrangementRecord
    from ..panels.app import AIStudio


_FLAGS = (
    imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_COLLAPSE
    | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
    | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_BACKGROUND
    | imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
)
_OWNER = "scene:arrangement"
_MODES = (
    ("ROW", "Horizontal row", "tools/align/pack_horizontal"),
    ("COLUMN", "Vertical column", "tools/align/pack_vertical"),
    ("GRID", "Grid", "tools/align/pack_grid"),
)
_PLANES = (
    ("GROUND", "Ground", "Lay assets out on the floor; each one stands on Z = 0"),
    ("VIEW", "Front", "Stand assets side by side facing the front, like a wall; depth follows the active asset"),
)
_ARRANGE_OPERATOR = "BAS_OT_arrange_assets"
_SUMMARIES = {
    ("GROUND", "ROW"): "Arranged {items} on the ground in a row",
    ("GROUND", "COLUMN"): "Arranged {items} on the ground in a column",
    ("GROUND", "GRID"): "Arranged {items} on the ground in a grid",
    ("VIEW", "ROW"): "Arranged {items} on the front in a row",
    ("VIEW", "COLUMN"): "Arranged {items} on the front in a column",
    ("VIEW", "GRID"): "Arranged {items} on the front in a grid",
}
_ITEMS = {"MODELS": "{count} models", "MEDIA": "{count} boards", "MIXED": "{count} assets"}


def arrangement_summary(plane: str, mode: str, category: str, count: int) -> str:
    """The result toast's sentence, for example "Arranged 6 models on the ground in a grid"."""
    items = _T(_ITEMS.get(category, "{count} assets")).format(count=count)
    return _T(_SUMMARIES.get((plane, mode), "Arranged {items} on the ground in a grid")).format(items=items)


def arrangement_short_summary(count: int) -> str:
    """The result toast's one-line fallback, for example "6 arranged"."""
    return _T("{count} arranged").format(count=count)


def plane_title(plane: str) -> str:
    return "Ground arrangement" if plane == "GROUND" else "Front arrangement"


@dataclass(frozen=True)
class _Announcement:
    """A finished arrangement waiting for its operator to register, so Undo can check it."""
    before: int
    plane: str
    mode: str
    category: str
    count: int
    board_mode: bool
    created: float
_GROUPS = (
    ("ASSETS", "Assets", "Keep each complete asset and its hierarchy together"),
    ("OBJECTS", "Objects", "Arrange each selected object independently"),
)
_ANCHORS = (
    ("SELECTION", "Selection", "Keep the center of the original selection"),
    ("ACTIVE", "Active", "Keep the active asset's position within the arrangement plane"),
    ("CURSOR", "Cursor", "Center the arrangement on the 3D cursor in the chosen plane"),
)


def _overlap_area(rect: tuple[float, float, float, float],
                  other: tuple[float, float, float, float] | None) -> float:
    if other is None:
        return 0.0
    return (max(0.0, min(rect[2], other[2]) - max(rect[0], other[0]))
            * max(0.0, min(rect[3], other[3]) - max(rect[1], other[1])))


def arrangement_panel_position(
    safe: ViewportSafeRect, size: tuple[float, float],
    selection: tuple[float, float, float, float] | None,
    toolbar: tuple[float, float, float, float] | None,
    *, margin: float,
) -> tuple[tuple[float, float], float]:
    """Choose a side once from cached geometry, never chase moving assets.

    Return position and the fraction covered by selected assets. A cramped host
    can open as a small, explicitly expandable parameter header. Selection
    uses min/max bounds; the toolbar uses x/y/width/height.
    """
    width, height = size
    toolbar_bounds = ((toolbar[0], toolbar[1], toolbar[0] + toolbar[2], toolbar[1] + toolbar[3])
                      if toolbar else None)
    left = safe.x_min + margin
    right = safe.x_max - width - margin
    top = safe.y_min + margin
    bottom = safe.y_max - height - margin
    positions = [(left, top), (right, top), (left, bottom), (right, bottom)]
    if selection:
        positions.extend(((left, selection[3] + margin), (right, selection[3] + margin),
                          (left, selection[1] - height - margin),
                          (right, selection[1] - height - margin)))
    candidates: list[tuple[float, int, tuple[float, float], float]] = []
    for index, candidate in enumerate(positions):
        point = clamp_pos(candidate, size, safe)
        rect = (point[0], point[1], point[0] + width, point[1] + height)
        overlap = _overlap_area(rect, selection)
        score = overlap + _overlap_area(rect, toolbar_bounds) * 4.0
        candidates.append((score, index, point, overlap / max(1.0, width * height)))
    best = min(candidates)
    return best[2], best[3]


class AssetArrangementPanel:
    """Settings are optional; edits use the main-thread undoable runtime."""

    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self._header_state = PanelHeaderState()
        self.rect: tuple[float, float, float, float] | None = None
        self.safe_rect: ViewportSafeRect | None = None
        self.control_rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        self._record: ArrangementRecord | None = None
        self._position: tuple[float, float] | None = None
        self._remembered_position: tuple[float, float] | None = None
        self._advanced = False
        self._minimized = False
        # The compact header keeps the asset bench's coordinates; its last drawn height sizes the window.
        self._header_height = 36.0
        self._numeric_editing = False
        self._gap_text_editing = False
        self._theme = None
        self._gap_control: Drag | None = None
        self._columns_control: Drag | None = None
        self._announcement: _Announcement | None = None

    @staticmethod
    def arrangement_state() -> tuple[str, bool]:
        record = current_settings()
        if record is None:
            return "", False
        return record.options.plane, record.options.follow_view

    @staticmethod
    def plane_for(objects: tuple[bpy.types.Object, ...]) -> str:
        """The plane the next arrangement of ``objects`` uses: the open record's, else the remembered one."""
        plane, _follow_view = AssetArrangementPanel.arrangement_state()
        if plane in {"GROUND", "VIEW"}:
            return plane
        try:
            return default_options(objects).plane if objects else "GROUND"
        except (ReferenceError, ValueError):
            return "GROUND"

    def arrange(self, *, mode: str = "AUTO", plane: str = "AUTO") -> None:
        """Arrange the selection (animated), then offer the other plane and Undo in a toast.

        Board mode has only the front plane.
        """
        def run(host: bpy.types.Context) -> None:
            board_mode = is_board_view(host.region_data)
            with bpy.context.temp_override(window=host.window, area=host.area, region=host.region,
                                           scene=host.scene, view_layer=host.view_layer):
                before = last_operator(bpy.context, _ARRANGE_OPERATOR)
                result = bpy.ops.bas.arrange_assets("INVOKE_DEFAULT", True, mode=mode,
                                                    plane="VIEW" if board_mode else plane)
            record = current_settings()
            if record is not None and {"FINISHED", "RUNNING_MODAL"} & set(result):
                self._announcement = _Announcement(before, record.options.plane, record.options.mode,
                                                   record.category, record.unit_count, board_mode, time.monotonic())

        self.app.schedule_action(run)

    def _announce(self) -> None:
        """Show the result once the arrangement's undo step exists (it lands first when animated)."""
        pending = self._announcement
        if pending is None:
            return
        pointer = last_operator(bpy.context, _ARRANGE_OPERATOR)
        if pointer in (0, pending.before):
            if time.monotonic() - pending.created > 3.0:
                # The operator never finished (it was cancelled): nothing to announce.
                self._announcement = None
            return
        self._announcement = None
        app = self.app
        actions = []
        if not pending.board_mode:
            other = "VIEW" if pending.plane == "GROUND" else "GROUND"
            label = _T("Arrange on the front instead") if other == "VIEW" else _T("Arrange on the ground instead")
            actions.append((label, lambda: self.arrange(mode=pending.mode, plane=other)))
        actions.append((_T("Undo"), lambda: undo_if_last(app, _ARRANGE_OPERATOR, pointer)))
        app.bubble_logger.push_actions_message(
            arrangement_summary(pending.plane, pending.mode, pending.category, pending.count), tuple(actions),
            status="success", short=arrangement_short_summary(pending.count))

    def open(self, mode: str | None = None) -> None:
        """Opening only captures the selection; it never applies transforms."""
        def open_in_host(host: bpy.types.Context) -> None:
            with bpy.context.temp_override(window=host.window, area=host.area, region=host.region,
                                           scene=host.scene, view_layer=host.view_layer):
                open_settings(bpy.context, mode)

        self.app.schedule_action(open_in_host)

    def toggle(self) -> None:
        record = current_settings()
        if record is not None and record.visible:
            close_settings()
            self._clear()
        else:
            self.open()

    def _clear(self) -> None:
        self.rect = None
        self.safe_rect = None
        self.control_rects.clear()
        if self._record is not None:
            self._record.rect = None
            self._record.editing = False
        self._record = None
        self._position = None
        self._gap_text_editing = False
        self.app.overlay_manager.invalidate_owner(_OWNER)

    def _record_control(self, key: str, title: str, help_text: str = "") -> None:
        anchor = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        self.control_rects[key] = anchor
        draw_text_tooltip(
            self.app, _T(title, CONTEXT), (_T(help_text),) if help_text else (),
            anchor=anchor, hover_key="arrangement:" + key,
            hovered=imgui.is_item_hovered(), hover_delay_ms=350.0,
        )

    def _change(self, record: ArrangementRecord, field: str, value: str | float | int | bool) -> None:
        if field == "plane":
            self.app.schedule_action(lambda context: self._apply_plane(context, record, str(value)))
            return
        changes = {field: value}
        if field == "gap":
            # Explicit numerical input owns the value, even when it matches
            # the automatically computed gap (including a typed zero).
            changes["gap_auto"] = False
        if is_adjusting() and field not in {"gap", "columns"}:
            self.app.schedule_action(lambda context: self._deferred_change(context, record, changes))
            return
        options = replace(record.options, **changes)
        if options == record.options:
            return
        record.options = options
        record.dirty = True
        if not record.queued and not is_adjusting():
            record.queued = True
            self.app.schedule_action(lambda context: request_update(context, record))

    @staticmethod
    def _deferred_change(context: bpy.types.Context, record: ArrangementRecord,
                         changes: dict[str, str | float | int | bool]) -> None:
        # The shared queue resumes after a numeric modal has committed. A
        # button clicked while leaving text input owns a separate undo step.
        if current_settings() is not record or not record.visible:
            return
        options = replace(record.options, **changes)
        if options != record.options:
            record.options = options
            record.editing = False
            record.dirty = True
            request_update(context, record)

    @staticmethod
    def _apply_plane(context: bpy.types.Context, record: ArrangementRecord, plane: str) -> None:
        if current_settings() is not record or not record.visible:
            return
        options = options_for_plane(record, plane)
        if options != record.options:
            record.options = options
            record.editing = False
            record.dirty = True
            request_update(context, record)

    @staticmethod
    def _apply_reset(context: bpy.types.Context, record: ArrangementRecord) -> None:
        if current_settings() is not record or not record.visible:
            return
        options = reset_options(record)
        if options != record.options:
            record.options = options
            record.editing = False
            record.dirty = True
            request_update(context, record)

    def _reset(self, record: ArrangementRecord) -> None:
        self.app.schedule_action(lambda context: self._apply_reset(context, record))

    def _label(self, label: str, width: float, height: float, unit: float,
               *, muted: bool = True) -> None:
        lo = tuple(imgui.get_cursor_screen_pos())
        hi = (lo[0] + width, lo[1] + height)
        scene_label(imgui.get_window_draw_list(), lo, hi, label, unit=unit,
                    size=17, color=surface_visuals()["muted" if muted else "text"])
        imgui.dummy((width, height))

    def _choices(self, record: ArrangementRecord, field: str, current: str,
                 choices: tuple[tuple[str, str, str], ...], width: float,
                 unit: float) -> None:
        gap = 6 * unit
        button_width = max(1.0, (width - gap * (len(choices) - 1)) / len(choices))
        for index, (value, label, help_text) in enumerate(choices):
            if index:
                imgui.same_line(0.0, gap)
            key = field + ":" + value
            if scene_button("##Arrangement:" + key, _T(label, CONTEXT), kind="segment",
                            size=(button_width, 32 * unit), unit=unit,
                            selected=current == value, label_size=17):
                self._change(record, field, value)
            self._record_control(key, label, help_text)

    def _option_row(self, record: ArrangementRecord, label: str, field: str,
                    current: str, choices: tuple[tuple[str, str, str], ...],
                    width: float, unit: float) -> None:
        self._label(_T(label), width, 22 * unit, unit)
        self._choices(record, field, current, choices, width, unit)

    def _numeric_state(self, record: ArrangementRecord) -> None:
        temp_input = CustomWidgets._num_temp_input_id
        active = bool(imgui.is_item_active()
                      or (temp_input == imgui.get_item_id() and imgui.temp_input_is_active(temp_input)))
        self._numeric_editing |= active
        # Set before scheduling the edit so the gesture owns a single undo.
        record.editing = self._numeric_editing

    def _draw_body(self, record: ArrangementRecord, unit: float) -> None:
        width = max(1.0, imgui.get_content_region_avail()[0])
        if not is_board_view(self.app.context.region_data):
            # Board mode lays out on the front only.
            self._choices(record, "plane", record.options.plane, _PLANES, width, unit)
        mode_width = max(1.0, (width - 12 * unit) / 3)
        for index, (value, title, icon) in enumerate(_MODES):
            if index:
                imgui.same_line(0.0, 6 * unit)
            key = "mode:" + value
            if scene_button("##Arrangement:" + key, icon=icon, kind="segment",
                            size=(mode_width, 34 * unit), unit=unit,
                            selected=record.options.mode == value):
                self._change(record, "mode", value)
            self._record_control(key, title)
        changed, gap = (self._gap_control.size(width, 34 * unit)
                        .range(0.0, max(10000.0, record.options.gap)).speed(.01)
                        .soft_range(0.0, record.gap_soft_max)
                        .fmt("%.3f").text(_T("Gap")).reset_to(0.0).render(record.options.gap))
        self._numeric_state(record)
        gap_text_editing = bool(imgui.temp_input_is_active(imgui.get_item_id()))
        text_committed = (self._gap_text_editing and not gap_text_editing
                          and not imgui.is_key_pressed(imgui.Key.KEY_ESCAPE))
        self._gap_text_editing = gap_text_editing
        self._record_control("gap", "Gap", "Minimum space between asset bounds, in scene units")
        if changed or text_committed:
            self._change(record, "gap", gap)
        if record.options.plane == "GROUND":
            flag, title = "gap_auto", "Automatic spacing"
            selected = record.options.gap_auto
            help_text = "Use asset size to leave space; manual gap input turns this off"
        else:
            flag, title = "follow_view", "Follow current view"
            selected = record.options.follow_view
            help_text = "Use the view at each arrangement click; keep asset rotation unchanged"
        if scene_button("##Arrangement:" + flag, _T(title), kind="segment",
                        size=(width, 30 * unit), unit=unit, selected=selected, label_size=17,
                        icon="common/status/check_success" if selected else ""):
            self._change(record, flag, not selected)
        self._record_control(flag, title, help_text)
        if record.options.mode == "GRID":
            changed, columns = (self._columns_control.size(width, 34 * unit)
                                .range(0, max(1, record.unit_count)).speed(1).fmt("%d")
                                .text(_T("Columns (0 = Auto)")).reset_to(0)
                                .render(record.options.columns))
            self._numeric_state(record)
            self._record_control("columns", "Columns (0 = Auto)", "Zero chooses a balanced grid automatically")
            if changed:
                self._change(record, "columns", int(columns))
        if scene_button("##ArrangementAdvanced", _T("More arrangement options"),
                        icon="material_symbols/expand_less" if self._advanced else "material_symbols/expand_more",
                        kind="segment", size=(width, 30 * unit), unit=unit,
                        selected=self._advanced, label_size=17):
            self._advanced = not self._advanced
        self._record_control("advanced", "More arrangement options", "Asset grouping and anchor")
        if self._advanced:
            self._option_row(record, "Arrange as", "grouping", record.options.grouping, _GROUPS, width, unit)
            self._option_row(record, "Anchor", "anchor", record.options.anchor, _ANCHORS, width, unit)
            if scene_button("##ArrangementReset", _T("Reset arrangement settings"), kind="segment",
                            size=(width, 30 * unit), unit=unit, label_size=17):
                self._reset(record)
            self._record_control("reset", "Reset arrangement settings", "Restore defaults for this arrangement mode")
        if record.error:
            lo = tuple(imgui.get_cursor_screen_pos())
            imgui.invisible_button("##ArrangementError", (width, 30 * unit))
            scene_label(imgui.get_window_draw_list(), lo, (lo[0] + width, lo[1] + 30 * unit),
                        _T(record.error), unit=unit, size=17, color=surface_visuals()["danger"])
            self._record_control("error", record.error)

    def _draw_header(self, record: ArrangementRecord, unit: float, safe: ViewportSafeRect,
                     size: tuple[float, float]) -> None:
        result = draw_panel_header(self.app.font_manager, self._header_state, "ArrangementHeader",
            plane_title(record.options.plane),
            "material_symbols/dashboard_customize", label=str(record.unit_count), compact=True,
            draggable=True, actions=(PanelHeaderAction("minimize",
                "material_symbols/expand_more" if self._minimized else "material_symbols/expand_less",
                "Expand arrangement settings" if self._minimized else "Collapse arrangement settings"),))
        self._header_height = result.title_rect[3]
        for key, rect in {"title_drag": result.title_rect, "close": result.close_rect, **result.action_rects}.items():
            x, y, w, h = rect
            self.control_rects[key] = ((x, y), (x + w, y + h))
        if result.drag_delta != (0.0, 0.0):
            x, y = imgui.get_window_pos()
            self._position = clamp_pos((x + result.drag_delta[0], y + result.drag_delta[1]), size, safe)
            self._remembered_position = self._position
        if result.action == "minimize":
            self._minimized = not self._minimized
        if result.closed:
            close_settings()

    def draw(self) -> None:
        self._announce()
        self.rect = None
        self.control_rects.clear()
        record = current_settings()
        area = self.app.context.area
        if (record is None or not record.visible or area is None or record.host_area is None
                or record.host_area.as_pointer() != area.as_pointer()):
            self._clear()
            return
        app = self.app
        record.screen_scale = float(app.screen_scale)
        self._numeric_editing = False
        record.editing = False
        unit = ui_unit(app.screen_scale)
        safe = get_scene_content_rect(app)
        self.safe_rect = safe
        width = min(300 * unit, safe.width)
        desired_height = self._header_height + (220 + (40 if record.options.mode == "GRID" else 0)
                                                + (180 if self._advanced else 0) + (36 if record.error else 0)) * unit
        height = min(desired_height, safe.height)
        if min(width, height) < 1:
            self._clear()
            return
        if self._record is not record:
            self._record = record
            # Toolbar state is lazy; these cached bounds can legitimately be absent.
            toolbar = app.__dict__.get("_tool_bar_window_rect")
            selection = app.__dict__.get("_tool_bar_selection_bounds")
            position, overlap = arrangement_panel_position(safe, (width, height), selection,
                                                           toolbar, margin=12 * unit)
            self._position = self._remembered_position or position
            self._minimized = self._remembered_position is None and (safe.width < 420 * unit or overlap > .4)
        if self._minimized:
            height = min(self._header_height + 20 * unit, safe.height)
        position = clamp_pos(self._position, (width, height), safe)
        theme = get_theme()
        if theme is not self._theme:
            self._theme = theme
            style = drag_style()
            self._gap_control = Drag(style, "##ArrangementGap")
            self._columns_control = Drag(style, "##ArrangementColumns")
        imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (10 * unit, 10 * unit))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (6 * unit, 6 * unit))
        imgui.push_font(app.font_manager.medium_font or imgui.get_font(), 17 * unit)
        try:
            shown = imgui.begin("##AssetArrangement", False, _FLAGS)[0]
            try:
                x, y = imgui.get_window_pos()
                w, h = imgui.get_window_size()
                self.rect = record.rect = (x, y, w, h)
                draw_framed_surface(imgui.get_window_draw_list(), (x, y), (x + w, y + h), unit=unit)
                app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner=_OWNER)
                if not shown:
                    return
                self._draw_header(record, unit, safe, (width, height))
                if self._minimized or not record.visible:
                    return
                scrollbar = push_scrollbar(theme.palette.overlay_bar_bg)
                try:
                    opened = imgui.begin_child("##ArrangementBody", (0, 0), 0, imgui.WindowFlags.NO_BACKGROUND)
                    try:
                        if opened:
                            self._draw_body(record, unit)
                    finally:
                        imgui.end_child()
                finally:
                    scrollbar.pop()
            finally:
                imgui.end()
        finally:
            record.editing = self._numeric_editing and record.visible
            imgui.pop_font()
            imgui.pop_style_var(2)
            scope.pop()
