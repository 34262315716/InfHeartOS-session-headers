"""Native training center and a compact, movable practice coach."""

from __future__ import annotations

from time import monotonic
from typing import TYPE_CHECKING

from slimgui import imgui

from ..gui.panel_header import draw_panel_header
from ..gui.material_symbols import material_icon

from ...i18n import _T
from ...i18n.translations.training import STATUS_CONTEXT as TRAINING_STATUS_TCTX
from ..gui.app.style_scopes import push_shell_window, push_text_input
from ..gui.app.themes import get_theme
from ..gui.display_scale import ui_unit
from ..gui.components.coachmark import (
    CoachmarkAction, CoachmarkFonts, CoachmarkSpec, coachmark_height, draw_coachmark,
)
from ..gui.overlay_manager import OverlayLevel
from ..gui.paint import draw_smooth_rect
from ..gui.scene_surfaces import action_tile, draw_chip, draw_framed_surface, scene_button
from ..gui.tooltip import request_item_tooltip
from ..gui.window_bounds import ViewportSafeRect, center_pos_in_safe, clamp_pos, get_scene_content_rect, get_viewport_safe_rect
from ..training.catalog import FIRST_CANVAS

if TYPE_CHECKING:
    from .training_center import TrainingCenterUI


_WINDOW_FLAGS = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE
                 | imgui.WindowFlags.NO_MOVE | imgui.WindowFlags.NO_COLLAPSE
                 | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_BACKGROUND)
_STEP_INDEX = {step.id: index for index, step in enumerate(FIRST_CANVAS.steps)}
_STATUS_LABELS = {"not_started": "Ready to begin", "active": "In progress", "paused": "Paused",
                  "completed": "Lesson complete", "review_needed": "Skipped steps to revisit"}


def _record(ui: TrainingCenterUI, key: str) -> None:
    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
    ui.control_rects[key] = (float(lo[0]), float(lo[1]), float(hi[0] - lo[0]), float(hi[1] - lo[1]))


def _button(ui: TrainingCenterUI, key: str, label: str, unit: float, *, width: float = 0.0,
            primary: bool = False, enabled: bool = True, icon: str = "") -> bool:
    clicked = scene_button("##Training:" + key, _T(label), icon=icon,
                           size=(width, max(34.0 * unit, imgui.get_frame_height())),
                           unit=unit, primary=primary, enabled=enabled, kind="tile", label_size=16)
    _record(ui, key)
    if imgui.is_item_hovered():
        request_item_tooltip(_T(label))
    return clicked


def _paragraph(text: str, *, muted: bool = False, warning: bool = False,
               substitutions: dict[str, int] | None = None, context: str = "") -> None:
    palette = get_theme().palette
    imgui.push_style_color(imgui.Col.TEXT, palette.warning if warning else palette.text_muted if muted else palette.text)
    try:
        translated = _T(text, context) if context else _T(text)
        imgui.text_wrapped(translated.format(**substitutions) if substitutions else translated)
    finally:
        imgui.pop_style_color()


def _heading(text: str, unit: float, *, size: float = 23.0) -> None:
    imgui.push_font(imgui.get_font(), size * unit)
    try:
        imgui.text_wrapped(_T(text))
    finally:
        imgui.pop_font()


def _gap(unit: float, height: float = 8.0) -> None:
    imgui.dummy((0.0, height * unit))


def _center_header(ui: TrainingCenterUI, unit: float) -> None:
    result = draw_panel_header(ui.app.font_manager, ui._header_state, "TrainingCenterHeader",
                              "Creative training center", material_icon("training"), unit=1.0, draggable=True)
    ui.control_rects["center_drag"] = result.title_rect
    ui.control_rects["close"] = result.close_rect
    if ui.window_rect is not None and any(result.drag_delta):
        ui._center_position = (ui.window_rect[0] + result.drag_delta[0], ui.window_rect[1] + result.drag_delta[1])
    if result.closed:
        ui.dismiss()
    _gap(unit, 5)


def _course_intro(ui: TrainingCenterUI, unit: float) -> None:
    course = ui.store.current_course()
    palette = get_theme().palette
    origin = imgui.get_cursor_screen_pos()
    width = max(1.0, imgui.get_content_region_avail()[0])
    chip_width = min(width, imgui.calc_text_size(_T("OFFLINE PRACTICE"))[0] + 20.0 * unit)
    imgui.dummy((chip_width, 26.0 * unit))
    draw_chip(imgui.get_window_draw_list(), origin, (origin[0] + chip_width, origin[1] + 26.0 * unit),
              _T("OFFLINE PRACTICE"), unit=unit, color=palette.accent)
    _gap(unit)
    _heading(FIRST_CANVAS.title, unit, size=28)
    _paragraph(FIRST_CANVAS.summary, muted=True)
    _gap(unit)
    _paragraph("No account, network connection or credits needed.", muted=True)
    _paragraph(FIRST_CANVAS.duration, muted=True)
    _gap(unit, 14)
    _paragraph(_STATUS_LABELS[course.status], context=TRAINING_STATUS_TCTX)
    done = len(course.completed_steps)
    imgui.progress_bar(done / len(FIRST_CANVAS.steps), (-1.0, 6.0 * unit), "")
    _paragraph("{completed} of {total} steps practiced", muted=True,
               substitutions={"completed": done, "total": len(FIRST_CANVAS.steps)})
    _gap(unit)
    enabled = not ui.store.read_only and not ui.running
    if not course.finished:
        key, label = ("start", "Start practice") if course.status == "not_started" else ("resume", "Continue practice")
        if _button(ui, key, label, unit, primary=True, enabled=enabled):
            ui.start()
    if course.status != "not_started" and not course.replay_step_id:
        if _button(ui, "restart", "Practice again" if course.finished else "Restart lesson", unit,
                   primary=course.finished, enabled=enabled):
            ui.start(restart=True)
    if ui.invitation:
        if _button(ui, "skip_invitation", "Skip for now", unit):
            ui.skip_invitation()
        ui.invitation_drawn()
    _gap(unit, 12)
    _paragraph("A separate practice scene keeps this lesson together. Return here to resume or repeat a step.", muted=True)
    if ui.error:
        _gap(unit)
        _paragraph(ui.error, warning=True)
    if ui.notice:
        _gap(unit)
        _paragraph(ui.notice, muted=True)
    if ui.export_path or ui.project_path:
        _gap(unit, 14)
        _heading("Your practice files", unit, size=18)
        for label, path in (("Exported PNG", ui.export_path), ("Editable project", ui.project_path)):
            if path:
                _paragraph(label)
                imgui.push_style_color(imgui.Col.TEXT, palette.text_muted)
                try:
                    imgui.text_wrapped(path)
                finally:
                    imgui.pop_style_color()


def _step_list(ui: TrainingCenterUI, unit: float) -> None:
    course = ui.store.current_course()
    selected_id = ui._selected_step or course.current_step_id or FIRST_CANVAS.steps[0].id
    selected = next((step for step in FIRST_CANVAS.steps if step.id == selected_id), FIRST_CANVAS.steps[0])
    _heading("Choose a skill to practice", unit, size=20)
    _paragraph("Follow the lesson, or return directly to a step.", muted=True)
    scope = push_text_input()
    try:
        imgui.set_next_item_width(max(1.0, imgui.get_content_region_avail()[0]))
        changed, value = imgui.input_text_with_hint("##Training:search", _T("Search lesson steps"), ui._search)
        _record(ui, "search")
        if changed:
            ui.set_search(value)
    finally:
        scope.pop()
    _gap(unit, 4)
    _heading(selected.title, unit, size=18)
    _paragraph(selected.instruction)
    _paragraph(selected.hint, muted=True)
    if _button(ui, "replay:" + selected.id, "Practice this step", unit,
               enabled=course.finished and not ui.store.read_only and not ui.running):
        ui.start(step_id=selected.id)
    if not course.finished:
        _paragraph("Finish this lesson before practicing an individual step", muted=True)
    _gap(unit)
    terms = tuple(ui._search.casefold().split())
    found = False
    for index, step in enumerate(FIRST_CANVAS.steps):
        search_text = " ".join((_T(step.title), _T(step.instruction), _T(step.hint))).casefold()
        if not all(term in search_text for term in terms):
            continue
        found = True
        status = ("Practiced" if step.id in course.completed_steps else "Skipped" if step.id in course.skipped_steps
                  else "Next step" if step.id == course.current_step_id else "Not practiced yet")
        title = f"{index + 1:02d}  {_T(step.title)}"
        clicked = action_tile("##Training:step:" + step.id, title, _T(status),
                              size=(0.0, 60.0 * unit), selected=selected.id == step.id,
                              unit=unit, badge=_T("Review", TRAINING_STATUS_TCTX) if status == "Skipped" else "")
        _record(ui, "step:" + step.id)
        if clicked:
            ui.select_step(step.id)
    if not found:
        _paragraph("No matching steps. Try a different word.", muted=True)


def draw_training_invitation_hint(ui: TrainingCenterUI) -> None:
    """A dismissible coachmark offer that never takes focus or replaces the workbench."""
    app = ui.app
    announcements = app.__dict__.get("announcements_window")
    if (app.inbox_window.visible or app.inbox_window.toast_visible
            or (announcements is not None and announcements.visible)
            or app.overlay_manager.native_popup_active
            or imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP)):
        return
    unit = ui_unit(app.screen_scale)
    safe = get_scene_content_rect(app)
    margin = 12.0 * unit
    width = min(340.0 * unit, safe.width - margin * 2)
    # In a tiny split editor the permanent training rail entry is sufficient;
    # keep this optional offer pending until there is room for readable text.
    if width < 250.0 * unit:
        return
    spec = CoachmarkSpec(
        title=_T("Get to know your workbench"),
        body=_T("Explore at your own pace. Training is always available from the sidebar."),
        primary=_T("Explore training"), secondary=_T("Maybe later"),
    )
    fonts = CoachmarkFonts(title=app.font_manager.bold_font, body=app.font_manager.medium_font)
    imgui.push_font(app.font_manager.medium_font, 15.0 * unit)
    try:
        height = coachmark_height(spec, width, fonts, unit=unit)
        if height > safe.height - margin * 2:
            return
        workspace = app.card_workspace
        # The hand excludes the separately painted context suggestions and
        # footer. Their owner publishes all live envelopes together in rects.
        obstacles = tuple(rect for rect in (app.role_command_bar.window_rect,
                                            app.action_cards.hand_rect, *app.action_cards.rects,
                                            app.action_cards.preview_rect,
                                            workspace.ui.window_rect if workspace.ui is not None else None,
                                            workspace.results_ui.window_rect if workspace.results_ui is not None else None)
                          if rect is not None and rect[2] > 0 and rect[3] > 0)
        position = _invitation_position(safe, (width, height), obstacles, margin)
        if position is None:
            return
        imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        scope = push_shell_window()
        # The coachmark paints its own plate edge to edge.
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        try:
            flags = _WINDOW_FLAGS | imgui.WindowFlags.NO_FOCUS_ON_APPEARING
            shown, _ = imgui.begin("###InfHeartTrainingInvitationHint", False, flags)
            try:
                if not shown:
                    return
                x, y = imgui.get_window_pos()
                w, h = imgui.get_window_size()
                ui.invitation_hint_rect = (x, y, w, h)
                app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING,
                                                            owner="training:invitation_hint")
                result = draw_coachmark("##TrainingHint", spec, fonts, (w, h), unit=unit)
                ui.invitation_hint_controls["open"] = result.controls["primary"]
                ui.invitation_hint_controls["later"] = result.controls["secondary"]
                if result.action is CoachmarkAction.PRIMARY:
                    ui.open_training_from_hint()
                elif result.action is CoachmarkAction.SECONDARY:
                    ui.dismiss_invitation_hint()
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var(2)
            scope.pop()
    finally:
        imgui.pop_font()


def _invitation_position(
    safe: ViewportSafeRect, size: tuple[float, float],
    obstacles: tuple[tuple[float, float, float, float], ...], margin: float,
) -> tuple[float, float] | None:
    """Fit beside persistent panels and above any intersecting command/card row."""
    width, height = size
    columns = (safe.x_max - margin - width, safe.x_min + margin)
    rows = sorted({safe.y_max - margin - height,
                   *(rect[1] - margin - height for rect in obstacles)}, reverse=True)
    for y in rows:
        if y < safe.y_min + margin or y + height > safe.y_max - margin:
            continue
        for x in columns:
            if x < safe.x_min + margin or x + width > safe.x_max - margin:
                continue
            if not any(x < rx + rw + margin and x + width + margin > rx
                       and y < ry + rh + margin and y + height + margin > ry
                       for rx, ry, rw, rh in obstacles):
                return x, y
    return None


def draw_training_center(ui: TrainingCenterUI) -> None:
    """Render one bounded center; narrow viewports scroll without shrinking text."""
    app = ui.app
    unit = ui_unit(app.screen_scale)
    safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
    if min(safe.width, safe.height) <= 1.0:
        return
    size = (min(900.0 * unit, max(1.0, safe.width - 24.0 * unit)),
            min(680.0 * unit, max(1.0, safe.height - 24.0 * unit)))
    pos = clamp_pos(ui._center_position or center_pos_in_safe(size, safe), size, safe)
    imgui.set_next_window_pos(pos, imgui.Cond.ALWAYS)
    imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
    scope = push_shell_window()
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (20.0 * unit, 16.0 * unit))
    imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (10.0 * unit, 8.0 * unit))
    imgui.push_font(imgui.get_font(), 16.0 * unit)
    try:
        if ui._center_focus_pending and not imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP_ID) and not imgui.is_any_item_active():
            imgui.set_next_window_focus()
            ui._center_focus_pending = False
        shown, _opened = imgui.begin("###InfHeartTrainingCenter", False, _WINDOW_FLAGS)
        try:
            if not shown:
                return
            x, y = imgui.get_window_pos()
            w, h = imgui.get_window_size()
            ui.window_rect = (x, y, w, h)
            draw_framed_surface(imgui.get_window_draw_list(), (x, y), (x + w, y + h), unit=unit)
            app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner="training:center")
            _center_header(ui, unit)
            if not ui.visible:
                return
            available = imgui.get_content_region_avail()
            if available[0] >= 720.0 * unit:
                left = max(1.0, min(310.0 * unit, available[0] * .38))
                height = max(1.0, available[1])
                if imgui.begin_child("##Training:course", (left, height), imgui.ChildFlags.NONE,
                                     imgui.WindowFlags.NO_BACKGROUND):
                    _course_intro(ui, unit)
                imgui.end_child()
                imgui.same_line()
                if imgui.begin_child("##Training:steps", (0.0, height), imgui.ChildFlags.NONE,
                                     imgui.WindowFlags.NO_BACKGROUND):
                    _step_list(ui, unit)
                imgui.end_child()
            else:
                _course_intro(ui, unit)
                _gap(unit, 18)
                _step_list(ui, unit)
        finally:
            imgui.end()
    finally:
        imgui.pop_font()
        imgui.pop_style_var(2)
        scope.pop()


def _hud_position(ui: TrainingCenterUI, size: tuple[float, float], safe: ViewportSafeRect,
                  unit: float) -> tuple[float, float]:
    if ui._hud_position is not None:
        return clamp_pos(ui._hud_position, size, safe)
    editor = ui.editor
    canvas = editor.layout_rects.get("canvas") if editor is not None and editor.visible else None
    if canvas is not None:
        x, y, width, height = canvas
        return clamp_pos((x + (width - size[0]) * .5, y + height - size[1] - 12.0 * unit), size, safe)
    return clamp_pos((safe.x_max - size[0] - 18.0 * unit, safe.y_min + 90.0 * unit), size, safe)


def _target_outline(ui: TrainingCenterUI, safe: ViewportSafeRect, unit: float) -> None:
    if imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP_ID):
        return
    rect = ui.target_rect()
    if rect is None:
        return
    x, y, width, height = rect
    if min(width, height) <= 0:
        return
    ui.control_rects["target"] = rect
    dl = imgui.get_foreground_draw_list()
    dl.push_clip_rect((safe.x_min, safe.y_min), (safe.x_max, safe.y_max), True)
    try:
        draw_smooth_rect(dl, (x - 3.0 * unit, y - 3.0 * unit),
                         (x + width + 3.0 * unit, y + height + 3.0 * unit),
                         imgui.get_color_u32(get_theme().palette.accent), 5.0 * unit, 1.5 * unit,
                         target="controls")
    finally:
        dl.pop_clip_rect()


def draw_training_hud(ui: TrainingCenterUI) -> None:
    """Keep one objective and recovery controls beside the real editing tools."""
    step = ui.step
    if step is None:
        return
    app, course = ui.app, ui.store.current_course()
    unit = ui_unit(app.screen_scale)
    safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
    if min(safe.width, safe.height) <= 1.0:
        return
    width = min(460.0 * unit, max(1.0, safe.width - 20.0 * unit))
    imgui.push_font(imgui.get_font(), 16.0 * unit)
    text_width = max(1.0, width - 32.0 * unit)
    body_height = imgui.calc_text_size(_T(step.instruction), wrap_width=text_width)[1]
    help_height = imgui.calc_text_size(_T(step.hint), wrap_width=text_width)[1] + 10.0 * unit if ui.help_open else 0.0
    note = ui.error or ui.notice
    note_height = imgui.calc_text_size(_T(note), wrap_width=text_width)[1] + 10.0 * unit if note else 0.0
    size = (width, min(max(1.0, safe.height - 20.0 * unit), 226.0 * unit + body_height + help_height + note_height))
    imgui.set_next_window_pos(_hud_position(ui, size, safe, unit), imgui.Cond.ALWAYS)
    imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
    editor = ui.editor if ui.editor is not None and ui.editor.visible else None
    if editor is not ui._coach_focus_target:
        ui._coach_focus_target = editor
        ui._coach_focus_pending = True
    # ImGui retains window stacking independently of draw order. Raise the
    # coach once on an editor handoff, without taking an active gesture.
    if ui._coach_focus_pending and not imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP_ID) and not imgui.is_any_item_active():
        imgui.set_next_window_focus()
        ui._coach_focus_pending = False
    scope = push_shell_window()
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (16.0 * unit, 12.0 * unit))
    imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (8.0 * unit, 6.0 * unit))
    try:
        shown, _opened = imgui.begin("###InfHeartTrainingCoach", False, _WINDOW_FLAGS)
        try:
            if not shown:
                return
            x, y = imgui.get_window_pos()
            w, h = imgui.get_window_size()
            ui.hud_rect = (x, y, w, h)
            draw_framed_surface(imgui.get_window_draw_list(), (x, y), (x + w, y + h), unit=unit, selected=True)
            app.overlay_manager.register_current_window(level=OverlayLevel.PINNED, owner="training:coach")
            title = _T("Practice · Step {current}/{total}").format(current=_STEP_INDEX[step.id] + 1,
                                                                   total=len(FIRST_CANVAS.steps))
            header = draw_panel_header(app.font_manager, ui._coach_header_state, "TrainingCoachHeader",
                                       title, material_icon("training"), unit=1.0, compact=True,
                                       draggable=True, closable=False)
            ui.control_rects["hud_drag"] = header.title_rect
            if any(header.drag_delta):
                ui._hud_position = (x + header.drag_delta[0], y + header.drag_delta[1])
            _heading(step.title, unit, size=20)
            _paragraph(step.instruction)
            imgui.progress_bar(len(course.completed_steps) / len(FIRST_CANVAS.steps), (-1.0, 4.0 * unit), "")
            if ui.help_open:
                _paragraph(step.hint, muted=True)
            if note:
                _paragraph(note, warning=bool(ui.error), muted=not ui.error)
            locate_label = ("Finish practice" if step.id == "finish" else
                            "Open image editor" if step.id == "open" else "Show me where")
            if _button(ui, "locate", locate_label, unit, primary=True):
                ui.locate()
            gap = imgui.get_style().item_spacing[0]
            available = max(1.0, imgui.get_content_region_avail()[0])
            narrow = available < 300.0 * unit
            button_width = available if narrow else max(1.0, (available - 2.0 * gap) / 3.0)
            if _button(ui, "help", "Hide hint" if ui.help_open else "Show hint", unit, width=button_width):
                ui.toggle_help()
            if not narrow:
                imgui.same_line()
            if _button(ui, "skip", "Skip step", unit, width=button_width):
                ui.skip()
            if not narrow:
                imgui.same_line()
            if _button(ui, "pause", "Pause lesson", unit, width=button_width):
                ui.pause()
            _paragraph(ui.feedback if monotonic() < ui.feedback_until else "Drag this coach to move it.", muted=True)
        finally:
            imgui.end()
    finally:
        imgui.pop_style_var(2)
        scope.pop()
        imgui.pop_font()
    _target_outline(ui, safe, unit)
