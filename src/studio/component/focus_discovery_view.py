"""The floating discovery panel, the frozen-picture viewer and the scan sweep."""
from __future__ import annotations

from dataclasses import replace
from time import monotonic
from typing import TYPE_CHECKING

from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector
from slimgui import imgui

from ...i18n import _T
from ..gui import effects_policy
from ..gui.asset_drag import asset_drag_source, scene_object_screen_rect
from ..gui.components.discovery_panel import (DiscoveryChoice, DiscoveryGroup, DiscoveryPanelResult,
                                              DiscoveryPanelSpec, DiscoveryPhase, DiscoveryRow, DiscoveryRowState,
                                              discovery_panel_height, draw_discovery_panel)
from ..gui.components.floating_panel import PanelMenuItem, PanelThumb
from ..gui.display_scale import ui_unit
from ..gui.focus_visuals import draw_focus_label, focus_delete_rect
from ..gui.overlay_manager import OverlayLevel
from ..gui.paint import draw_smooth_rect_filled
from ..gui.part_hover import draw_part_hover
from ..gui.panel_header import draw_panel_header
from ..gui.scene_box_fx import SceneBoxStyle, box_corners, draw_scene_box, scan_phase, top_center
from ..gui.scene_surfaces import draw_framed_surface, scene_button, scene_label, scene_label_width, surface_visuals
from ..gui.texture import TexturePool
from ..gui.tooltip import HoverRect, request_item_tooltip
from ..gui.widgets import mouse_hovering_rect
from ..gui.window_bounds import ViewportSafeRect, get_viewport_safe_rect
from ..local_references.focus_hover import KIND_LABELS, focus_hover_media
from ..local_references.focus_overlay_layout import bubble_layout
from ..local_references.models import normalize_rect
from .floating_panel_frame import PanelAnchor

if TYPE_CHECKING:
    from ..local_references.focus_store import FocusRecord
    from ..local_references.imaging import SourcePreview
    from .focus_discovery import FocusDiscoveryUI


Point = tuple[float, float]
_PANEL_FLAGS = (imgui.WindowFlags.NO_DECORATION | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_MOVE
                | imgui.WindowFlags.NO_BACKGROUND | imgui.WindowFlags.NO_SCROLLBAR
                | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE | imgui.WindowFlags.NO_FOCUS_ON_APPEARING
                | imgui.WindowFlags.NO_NAV)
# A dragged row's part; the panel fades during any asset drag, not only its own.
DRAG_OWNER = "local:discovery"


def draw_discovery(ui: FocusDiscoveryUI) -> None:
    ui.window_rect = None
    ui.layout_rects.clear()
    ui._hovered_candidate = ""
    _draw_scan(ui)
    previous_viewer = ui.viewer_rect
    ui.viewer_rect = None
    if ui.viewer_visible:
        _draw_viewer(ui, previous_viewer)
    if ui.visible:
        _draw_panel(ui)
    if imgui.is_mouse_released(imgui.MouseButton.LEFT):
        ui._delete_pressed = ""


# --------------------------------------------------------------------- panel

def _records(ui: FocusDiscoveryUI) -> dict[str, FocusRecord]:
    """Focus records by id, rebuilt only when the service publishes a new snapshot."""
    snapshot = ui.app.asset_focus.snapshot
    cached = ui._record_cache
    if cached[0] is not snapshot:
        cached = ui._record_cache = (snapshot, {record.id: record for record in snapshot})
    return cached[1]


def _thumb(preview: SourcePreview | None, rect: tuple | None) -> PanelThumb | None:
    if preview is None:
        return None
    x0, y0, x1, y1 = rect or (0.0, 0.0, 1.0, 1.0)
    width = max(1.0, preview.width * (x1 - x0))
    height = max(1.0, preview.height * (y1 - y0))
    return PanelThumb(TexturePool.get_tex_id(preview.path), (x0, y0, x1, y1), width / height)


def _row_state(state: str) -> DiscoveryRowState:
    if state == "unlocated":
        return DiscoveryRowState.UNLOCATED
    if state in {"failed", "invalid", "unavailable"}:
        return DiscoveryRowState.FAILED
    if state in {"queued", "preparing"}:
        return DiscoveryRowState.PREPARING
    return DiscoveryRowState.READY


def _engine_text(ui: FocusDiscoveryUI) -> tuple[str, bool]:
    label, follows, ready, reason = ui._engine
    if not ready:
        return _T(reason or "Local recognition could not start"), False
    model = label or "—"
    if follows:
        return _T("Recognition engine {model} (follows the chat) · may incur charges").format(model=model), True
    return _T("Recognition engine {model} · may incur charges").format(model=model), True


def _requests(count: int) -> str:
    return _T("1 request") if count == 1 else _T("{count} requests").format(count=count)


def _ready_spec(ui: FocusDiscoveryUI, title: str, menu: tuple[PanelMenuItem, ...],
                background: str) -> DiscoveryPanelSpec:
    ready = ui._ready
    count = int(ready.get("count", 0))
    name = ready.get("name", "")
    if ready.get("kind") == "attachment":
        subject = _T("AI will find parts of “{name}” you can reference and mark them on the picture.").format(name=name)
        choices: tuple[DiscoveryChoice, ...] = ()
    else:
        if ui.scope == "scene":
            subject = _T("AI will find parts of the whole scene you can reference and mark them on the objects.")
        elif count > 1:
            subject = _T("AI will find parts of the {count} selected objects you can reference and mark them on "
                         "the objects.").format(count=count)
        else:
            subject = _T("AI will find parts of “{name}” you can reference and mark them on the object."
                         ).format(name=name or _T("the selection"))
        if count > 1:
            choices = (DiscoveryChoice("selected", _T("One by one"), _requests(count)),
                       DiscoveryChoice("group", _T("All together"), _requests(1)),
                       DiscoveryChoice("scene", _T("Whole scene"), _requests(1)))
        else:
            choices = (DiscoveryChoice("selected", _T("This object"), _requests(1)),
                       DiscoveryChoice("scene", _T("Whole scene"), _requests(1)))
    requests = ui.request_count()
    engine, engine_ready = _engine_text(ui)
    notice = _T(ready["error"]) if ready.get("error") and ui.scope != "scene" else ""
    start = (_T("Start discovery · 1 request") if requests == 1
             else _T("Start discovery · {count} requests").format(count=requests))
    return DiscoveryPanelSpec(DiscoveryPhase.READY, title, subject=subject, choices=choices, choice=ui.scope,
                              engine=engine, engine_ready=engine_ready, start_label=start,
                              start_enabled=engine_ready and not notice and bool(ready), notice=notice, menu=menu,
                              background=background)


def progress_title(ui: FocusDiscoveryUI) -> str:
    """What the running run is doing now, for the panel and the activity island."""
    count = max(1, ui._more_total or ui._source_count)
    name = ui.source_label(ui._source) if count > 1 else ui._run_subject
    if (ui._capture_pending or ui._future is not None or ui._video_lease) and not ui._source_pages:
        return _T("Preparing the picture…")
    if ui.scope == "scene" and count == 1:
        return _T("Recognizing the whole scene…")
    if ui._run_objects > 1 and count == 1:
        return _T("Recognizing the {count} selected objects…").format(count=ui._run_objects)
    return _T("Recognizing “{name}”…").format(name=name or ui._run_subject)


def results_summary(ui: FocusDiscoveryUI) -> str:
    """The results headline: what the last run found."""
    if ui._run_kind == "more":
        found = len(ui._run_candidate_ids)
        return _T("Found {count} more parts").format(count=found) if found else _T("No new parts found")
    total = len(ui._candidates)
    return _T("Found {count} parts").format(count=total) if total else _T("No parts found")


def _running_spec(ui: FocusDiscoveryUI, title: str, menu: tuple[PanelMenuItem, ...],
                  background: str) -> DiscoveryPanelSpec:
    model = ui._engine[0] or "—"
    count, index = max(1, ui._source_count), max(1, ui._source_index)
    if ui._more_total:
        count, index = ui._more_total, max(1, ui._more_total - len(ui._more_pages))
    if count > 1:
        detail = _T("{index} of {count} · {model}").format(index=index, count=count, model=model)
        progress = (index - .5) / count
    else:
        detail = _T("1 request · {model}").format(model=model)
        progress = None
    return DiscoveryPanelSpec(DiscoveryPhase.RUNNING, title, progress_title=progress_title(ui), progress_detail=detail,
                              progress=progress, menu=menu, background=background,
                              notice=_T("You can close this panel; discovery continues and the markers appear on "
                                        "the object when it finishes."))


def _rows(ui: FocusDiscoveryUI) -> tuple[tuple[DiscoveryRow, ...], tuple[DiscoveryGroup, ...]]:
    records = _records(ui)
    panel = ui.app.agent_panel
    in_chat = {item.local_reference.get("focus_id") for item in panel._composer_reference_items(panel._session_id)}
    # Markers under the pointer (a cluster lights every row in it) or highlighted from a row.
    hovered_focus = {*ui.app.asset_focus_overlay.hovered_ids, ui.app.asset_focus.highlighted_id} - {""}
    pages = ui._source_pages
    grouped = len(pages) > 1
    titles = {}
    if grouped:
        for request, source, _preview in pages:
            titles[request.source_id] = ui.source_label(source)
    rows = []
    counts: dict[str, int] = {}
    for candidate in ui._candidates:
        key = candidate["id"]
        handle = ui._candidate_handles.get(key)
        focus_id = handle.focus_id if handle else ""
        record = records.get(focus_id) if focus_id else None
        state = _row_state(ui.candidate_state(key))
        rect = normalize_rect(candidate.get("rect"))
        if rect is not None:
            thumb = _thumb(ui.candidate_preview(key), rect)
        elif candidate.get("thumb_path"):
            thumb = PanelThumb(TexturePool.get_tex_id(candidate["thumb_path"]))
        else:
            thumb = None
        group = candidate.get("discovery_source_id", "") if grouped else ""
        counts[group] = counts.get(group, 0) + 1
        rows.append(DiscoveryRow(
            key, candidate.get("label", ""), record.display_ordinal if record is not None else 0,
            candidate.get("kind", "part"), _T(KIND_LABELS.get(candidate.get("kind", ""), "Part")),
            candidate.get("description", ""), state, bool(focus_id and focus_id in in_chat), thumb,
            highlighted=bool(focus_id and focus_id in hovered_focus) or key == ui._hovered_candidate,
            selected=key in ui._selected_rows, group=group, reason=_T(candidate.get("adoption_error", ""))))
    groups = []
    if grouped:
        for request, _source, _preview in pages:
            state, reason = ui._source_states.get(request.source_id, ("", ""))
            failure = _T("Discovery failed") if state in {"failed", "unavailable"} else ""
            title = titles[request.source_id] + " · " + str(counts.get(request.source_id, 0))
            groups.append(DiscoveryGroup(request.source_id, title, failure))
    return tuple(rows), tuple(groups)


def _chat_detail(rows: tuple[DiscoveryRow, ...]) -> tuple[str, int]:
    """How many found parts are in the chat, and how many could still join it."""
    chat = sum(row.in_chat for row in rows)
    missing = sum(not row.in_chat and row.state is DiscoveryRowState.READY for row in rows)
    if not chat:
        return _T("Marked on the object, not in the chat"), missing
    text = _T("{count} in the chat").format(count=chat)
    if missing:
        text += " · " + _T("{count} not in the chat").format(count=missing)
    return text, missing


def _results_spec(ui: FocusDiscoveryUI, title: str, menu: tuple[PanelMenuItem, ...],
                  background: str) -> DiscoveryPanelSpec:
    rows, groups = _rows(ui)
    details = []
    missing = 0
    if rows:
        chat, missing = _chat_detail(rows)
        details.append(chat)
    else:
        details.append(_T("Try another scope, or find more from the same picture"))
    unlocated = sum(row.state is DiscoveryRowState.UNLOCATED for row in rows)
    preparing = sum(row.state is DiscoveryRowState.PREPARING for row in rows)
    if unlocated:
        details.append(_T("{count} not located").format(count=unlocated))
    if preparing:
        details.append(_T("{count} preparing").format(count=preparing))
    stale = ui.stale_reason()
    warning = action = ""
    if stale:
        warning = _T("The selection changed; these results are from before" if stale == "selection"
                     else "The object changed; these results are from before")
        action = _T("Discover again")
    elif ui._run_error:
        warning, action = _T(ui._run_error), _T("Retry")
    pages = len(ui._source_pages)
    more = _T("Find more") if pages <= 1 else _T("Find more · {count} requests").format(count=pages)
    preview, _candidates = ui.preview_page()
    return DiscoveryPanelSpec(
        DiscoveryPhase.RESULTS, title, summary=results_summary(ui), summary_detail=" · ".join(details),
        add_all_label=_T("Add all") if missing else "", warning=warning,
        warning_action=action, rows=rows, groups=groups, preview=_thumb(preview, None),
        more_label=more, more_enabled=bool(pages) and not stale, more_tip=_T("Skips the parts already found"),
        menu=menu, background=background,
        row_menu=(PanelMenuItem("details", _T("View details"), "material_symbols/visibility"),
                  PanelMenuItem("rename", _T("Rename"), "material_symbols/edit"),
                  PanelMenuItem("locate", _T("Locate on the object"), "material_symbols/my_location"),
                  PanelMenuItem(""),
                  PanelMenuItem("delete", _T("Delete marker"), "material_symbols/delete", danger=True)))


def _menu(ui: FocusDiscoveryUI, background: str, results: bool) -> tuple[PanelMenuItem, ...]:
    insert = ui.app.local_references.recognition.settings.read().auto_insert
    menu = [PanelMenuItem("settings", _T("Recognition settings…"), "material_symbols/tune"),
            PanelMenuItem("background", _T("Stop discovering while idle") if background
                              else _T("Discover while idle…"), "material_symbols/restart_alt",
                              enabled=not ui.running),
            PanelMenuItem("insert", _T("Add recognition results to the chat"), "material_symbols/add_circle",
                              toggled=insert, detail=_T("Global · shared by sampling and discovery")),
            PanelMenuItem("")]
    if results:
        menu += [PanelMenuItem("viewer", _T("View what the AI saw"), "material_symbols/visibility"),
                 PanelMenuItem("rescope", _T("Discover with another scope"), "material_symbols/auto_awesome")]
    menu += [PanelMenuItem("reset_place", _T("Back to the default place"), "material_symbols/my_location"),
             PanelMenuItem("expand", _T("Expand the panel"), "material_symbols/expand_less") if ui.collapsed
             else PanelMenuItem("collapse", _T("Collapse the panel"), "material_symbols/expand_more")]
    return tuple(menu)


def _phase_spec(ui: FocusDiscoveryUI) -> DiscoveryPanelSpec:
    title = _T("Auto-discover parts")
    if ui._continuation_action is not None:
        panel = ui.app.agent_panel
        return DiscoveryPanelSpec(
            DiscoveryPhase.CONTINUE, title,
            subject=_T("This conversation belongs to another Blender file. Continue it in the current file to "
                       "discover parts."),
            start_label=_T("Continue in current file"),
            start_enabled=not panel._history_composer().busy(panel._session_id))
    background = ""
    if ui.background_active():
        budget, minutes = ui.background_budget()
        background = _T("Discovering while idle · {count} left · valid for {minutes} min").format(
            count=budget, minutes=minutes)
    results = (bool(ui._candidates) or ui._results_shown) and not ui.running
    menu = _menu(ui, background, results)
    if ui._bg_confirm:
        return DiscoveryPanelSpec(
            DiscoveryPhase.CONFIRM_BACKGROUND, title, menu=menu,
            confirm_text=_T("Discovers once now, then again 1.5 seconds after this object changes. At most 5 times "
                            "within 5 minutes; may incur charges."))
    if ui.running:
        return _running_spec(ui, title, menu, background)
    if ui._run_error and not ui._candidates:
        return DiscoveryPanelSpec(DiscoveryPhase.ERROR, title, error_title=_T("Discovery did not finish"),
                                  error_text=_T(ui._run_error), menu=menu, background=background)
    if results:
        return _results_spec(ui, title, menu, background)
    return _ready_spec(ui, title, menu, background)


def panel_spec(ui: FocusDiscoveryUI) -> DiscoveryPanelSpec:
    """What the panel shows now, from memory-only state; collapsed, only its status."""
    spec = _phase_spec(ui)
    if not ui.collapsed:
        return spec
    if spec.phase is DiscoveryPhase.RUNNING:
        return replace(spec, collapsed=True, collapsed_title=spec.progress_title, collapsed_busy=True)
    if spec.phase is DiscoveryPhase.RESULTS:
        detail = _chat_detail(spec.rows)[0] if spec.rows else ""
        return replace(spec, collapsed=True, collapsed_title=spec.summary, collapsed_detail=detail)
    if spec.phase is DiscoveryPhase.ERROR:
        return replace(spec, collapsed=True, collapsed_title=spec.error_title)
    return replace(spec, collapsed=True)


# ----------------------------------------------------------------- placement

def _sampler_rect(ui: FocusDiscoveryUI) -> tuple | None:
    """The preview sampler's window while it discovers a picture."""
    picker = ui.app.local_references
    if ui._ready.get("kind") != "attachment" or picker.rect is None or picker.scene_picking:
        return None
    x, y, width, height = picker.rect
    return (x, y), (x + width, y + height)


def panel_anchors(ui: FocusDiscoveryUI) -> tuple[PanelAnchor, PanelAnchor | None]:
    """Beside the rail's Local recognition button; beside the preview sampler first while it discovers a picture."""
    app = ui.app
    rect, side = app.__dict__.get("_scene_local_recognition_anchor") or (None, "RIGHT")
    rail = PanelAnchor(rect, side, app.__dict__.get("_scene_asset_handle_rect"),
                       app.__dict__.get("_scene_asset_selection_rect"))
    sampler = _sampler_rect(ui)
    return rail, PanelAnchor(sampler, "RIGHT") if sampler is not None else None


def _row_drag(ui: FocusDiscoveryUI, key: str) -> None:
    """A row drags its part out like an asset, with every selected row when it is one of them."""
    asset_drag_source(ui.app, None, source_owner=DRAG_OWNER, source_key=key,
                      payload_factory=lambda: ui.drag_payload(key), selection_on_click=False, draw_selection=False)


def _draw_row_card(ui: FocusDiscoveryUI, spec: DiscoveryPanelSpec, result: DiscoveryPanelResult,
                   position: tuple[float, float], width: float, safe: ViewportSafeRect) -> None:
    """The hovered row's part as a large card beside the panel, as an @reference in the chat shows it."""
    key = result.hovered_row
    if not key or result.hovered_rect is None or ui.panel_state.dragging or ui.app.asset_drag.payload is not None:
        return
    record = _records(ui).get(ui._focus_of(key))
    if record is None:
        return
    crop = ui.app.asset_focus_overlay.previews.crop(record)
    if not crop:
        return
    row = next((value for value in spec.rows if value.key == key), None)
    (_x0, top), (_x1, bottom) = result.hovered_rect
    preferred = "LEFT" if position[0] + width * .5 > (safe.x_min + safe.x_max) * .5 else "RIGHT"
    draw_part_hover(ui.app, focus_hover_media(record, crop, in_chat=row is not None and row.in_chat),
                    anchor=HoverRect((position[0], top), (position[0] + width, bottom)), preferred=preferred)


def _draw_panel(ui: FocusDiscoveryUI) -> None:
    app = ui.app
    frame = ui.frame
    unit = ui_unit(app.screen_scale)
    safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
    spec = panel_spec(ui)
    anchor, prefer = panel_anchors(ui)
    position, width, height, docks = frame.resolve(lambda value: discovery_panel_height(spec, value, unit=unit), unit,
                                                   safe, anchor, prefer=prefer)
    alpha = frame.alpha()
    flags = (_PANEL_FLAGS | imgui.WindowFlags.NO_INPUTS) if frame.fading else _PANEL_FLAGS
    imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
    imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
    imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
    imgui.push_style_var(imgui.StyleVar.ALPHA, imgui.get_style().alpha * alpha)
    result = DiscoveryPanelResult()
    try:
        shown = imgui.begin("##FocusDiscoveryPanel", False, flags)[0]
        try:
            ui.window_rect = (*position, width, height)
            if not frame.fading:
                # Faded during a drag, the panel is no surface: drops reach what lies below it.
                app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner="local:discovery")
            if not shown:
                return
            frame.draw_guides(docks, width, safe, unit)
            result = draw_discovery_panel("##FocusDiscovery", spec, ui.panel_state, width=width, height=height,
                                          unit=unit, row_drag=lambda key: _row_drag(ui, key))
            ui.layout_rects.update(result.rects)
            ui.layout_rects["panel"] = (position, (position[0] + width, position[1] + height))
            frame.follow_drag(result, position, width, height, docks, safe, unit)
            frame.draw_tip(frame.drag_position or position, safe, unit)
        finally:
            imgui.end()
    finally:
        imgui.pop_style_var(3)
    _draw_row_card(ui, spec, result, position, width, safe)
    apply_panel_result(ui, result)


def apply_panel_result(ui: FocusDiscoveryUI, result: DiscoveryPanelResult) -> None:
    """Route one reported panel action to the discovery owner."""
    if result.hovered_row:
        ui.hover_candidate(result.hovered_row)
    action, key = result.action, result.key
    if not action:
        return
    handlers = {
        "close": ui.close, "start": ui.start, "cancel": ui.cancel, "retry": ui.retry_run,
        "warning": ui.warning_action, "preview": ui.open_viewer, "more": ui.find_more, "undo_all": ui.undo_all,
        "engine": ui.open_settings, "background_on": ui.enable_background,
        "background_off": lambda: ui.app.schedule_action(lambda _context: ui.stop()),
        "background_cancel": ui.cancel_background_confirm, "continue": ui.continue_in_current_file,
        "collapse": lambda: ui.set_collapsed(True), "expand": lambda: ui.set_collapsed(False),
        "reset_place": ui.reset_place, "add_all": ui.add_all_to_chat,
    }
    keyed = {
        "menu": ui.menu_action, "choice": ui.change_scope, "chat": ui.toggle_chat,
        "place": ui.place_candidate, "retry_row": ui.retry_candidate, "retry_group": ui.retry_source,
        "rename_cancel": ui.cancel_rename,
    }
    if action in handlers:
        handlers[action]()
    elif action in keyed:
        keyed[action](key)
    elif action == "row":
        ui.select_candidate(key, result.text)
    elif action == "row_menu":
        ui.row_menu_action(key, result.text)
    elif action == "rename":
        ui.rename(key, result.text)


# -------------------------------------------------------------------- viewer

def _delete_control(ui: FocusDiscoveryUI, key: str, lo: tuple[float, float],
                    hi: tuple[float, float], unit: float) -> tuple[bool, bool]:
    delete_rect = focus_delete_rect(lo, hi, unit)
    delete_lo, delete_hi = delete_rect[:2], delete_rect[2:]
    ui.layout_rects["delete:" + key] = (delete_lo, delete_hi)
    hovered = mouse_hovering_rect(delete_lo, delete_hi, allow_when_blocked_by_active_item=True)
    if hovered:
        request_item_tooltip(_T("Delete marker"))
        if imgui.is_mouse_clicked(imgui.MouseButton.LEFT):
            ui._delete_pressed = key
            imgui.consume_io_mouse_clicked(imgui.MouseButton.LEFT)
    if (ui._delete_pressed and not imgui.is_mouse_down(imgui.MouseButton.LEFT)
            and not imgui.is_mouse_clicked(imgui.MouseButton.LEFT) and not imgui.is_mouse_released(imgui.MouseButton.LEFT)):
        ui._delete_pressed = ""
    owned = ui._delete_pressed == key
    if owned and not hovered:
        ui._delete_pressed = "cancelled:" + key
    if owned and imgui.is_mouse_released(imgui.MouseButton.LEFT):
        ui._delete_pressed = ""
        if hovered:
            ui.delete_candidate(key)
    return hovered, owned


def _viewer_rect(ui: FocusDiscoveryUI, unit: float, previous: tuple | None) -> tuple[float, float, float, float]:
    """Centred below the header row and the activity island; dragging keeps it on screen."""
    app = ui.app
    safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
    top = safe.y_min
    island = app.__dict__.get("activity_island")
    for rect in (app.__dict__.get("_os_header_rect"), getattr(island, "window_rect", None)):
        if rect is not None and rect[3] > 0:
            top = max(top, rect[1] + rect[3] + 8 * unit)
    bottom = safe.y_max - 8 * unit
    width = max(1.0, min(980 * unit, safe.width - 24 * unit))
    height = max(1.0, min(720 * unit, bottom - top))
    if previous is not None:
        x, y = previous[0], previous[1]
    else:
        x, y = safe.x_min + (safe.width - width) * .5, top
    x = min(max(x, safe.x_min), max(safe.x_min, safe.x_max - width))
    y = min(max(y, top), max(top, bottom - height))
    return x, y, width, height


def _draw_viewer(ui: FocusDiscoveryUI, previous: tuple | None) -> None:
    app = ui.app
    unit = ui_unit(app.screen_scale)
    x, y, width, height = _viewer_rect(ui, unit, previous)
    imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
    imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
    flags = (imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_COLLAPSE | imgui.WindowFlags.NO_BACKGROUND
             | imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_RESIZE)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (16 * unit, 14 * unit))
    imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
    try:
        shown = imgui.begin("##FocusDiscoveryViewer", False, flags)[0]
        try:
            ui.viewer_rect = (x, y, width, height)
            app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner="local:discovery-viewer")
            draw_framed_surface(imgui.get_window_draw_list(), (x, y), (x + width, y + height), unit=unit,
                                rounding=16 * unit)
            if not shown:
                return
            header = draw_panel_header(app.font_manager, ui._header_state, "FocusDiscoveryViewerHeader",
                                       "What the AI saw", "material_symbols/visibility", label=ui.source_title(),
                                       compact=True, draggable=True)
            if header.drag_delta != (0.0, 0.0):
                ui.viewer_rect = (x + header.drag_delta[0], y + header.drag_delta[1], width, height)
            if header.closed:
                ui.close_viewer()
                return
            content = max(1.0, imgui.get_content_region_avail()[0])
            if len(ui._source_pages) > 1:
                nav = min(140 * unit, content * .3)
                if scene_button("##FocusDiscoveryViewer:previous", _T("Previous asset"), size=(nav, 36 * unit),
                                unit=unit, label_size=16):
                    ui.browse_source(-1)
                imgui.same_line(spacing=8 * unit)
                if scene_button("##FocusDiscoveryViewer:next", _T("Next asset"), size=(nav, 36 * unit),
                                unit=unit, label_size=16):
                    ui.browse_source(1)
            note_height = 30 * unit
            top = imgui.get_cursor_screen_pos()
            preview_height = max(60 * unit, imgui.get_content_region_avail()[1] - note_height - 6 * unit)
            viewport = (top[0], top[1], content, preview_height)
            bubbles = _draw_preview(ui, viewport, unit)
            _draw_preview_labels(ui, bubbles, viewport, unit)
            note_top = top[1] + preview_height + 6 * unit
            scene_label(imgui.get_window_draw_list(), (top[0], note_top), (top[0] + content, note_top + note_height),
                        _T("The picture frozen when discovery started. Boxes are approximate, not exact outlines. "
                           "Scroll to zoom, middle-drag to pan, double-click to reset."),
                        unit=unit, size=15, color=surface_visuals()["muted"])
        finally:
            imgui.end()
    finally:
        imgui.pop_style_var(2)


def _draw_preview(ui: FocusDiscoveryUI, viewport: tuple[float, float, float, float], unit: float) -> list[tuple]:
    x, y, w, h = viewport
    dl = imgui.get_window_draw_list()
    draw_smooth_rect_filled(dl, (x, y), (x + w, y + h), imgui.get_color_u32((.018, .022, .028, 1.)), 12 * unit,
                            target="surfaces")
    ui.layout_rects["viewer"] = ((x, y), (x + w, y + h))
    imgui.set_cursor_screen_pos((x, y))
    imgui.invisible_button("##FocusDiscoveryPreview", (w, h))
    hovered = imgui.is_item_hovered()
    preview, visible_candidates = ui.preview_page()
    if preview is None:
        return []
    transform = ui._preview_transform
    image_size = (preview.width, preview.height)
    io = imgui.get_io()
    if hovered and io.mouse_wheel:
        transform.zoom_at(io.mouse_wheel, tuple(io.mouse_pos), viewport, image_size)
    if hovered and imgui.is_mouse_down(imgui.MouseButton.MIDDLE):
        transform.offset_x += io.mouse_delta[0]
        transform.offset_y += io.mouse_delta[1]
    if hovered and imgui.is_mouse_double_clicked(imgui.MouseButton.LEFT):
        transform.reset()
    transform.clamp(viewport, image_size)
    ix, iy, iw, ih = transform.bounds(viewport, image_size)
    bubbles = []
    dl.push_clip_rect((x, y), (x + w, y + h), True)
    try:
        dl.add_image(TexturePool.get_tex_id(preview.path), (ix, iy), (ix + iw, iy + ih))
        entries = []
        for candidate in visible_candidates:
            rect = normalize_rect(candidate.get("rect"))
            if not rect:
                continue
            key = candidate["id"]
            center = (ix + (rect[0] + rect[2]) * .5 * iw, iy + (rect[1] + rect[3]) * .5 * ih)
            if not (x <= center[0] <= x + w and y <= center[1] <= y + h):
                continue
            label_w = min(160 * unit, max(84 * unit, len(candidate["label"]) * 16 * unit + 54 * unit))
            entries.append(((key,), (center[0] - x, center[1] - y), label_w))
            if key in (ui._hovered_candidate, ui._selected_candidate):
                dl.add_rect((ix + rect[0] * iw, iy + rect[1] * ih), (ix + rect[2] * iw, iy + rect[3] * ih),
                            imgui.get_color_u32(surface_visuals()["accent"]), 3 * unit, thickness=2 * unit)
        layout_key = (tuple(entries), w, h, unit)
        if layout_key != ui._preview_bubble_key:
            ui._preview_bubble_key = layout_key
            ui._preview_bubbles = bubble_layout(tuple(entries), (w, h), unit)
        for bubble in ui._preview_bubbles:
            ids = bubble.ids
            lo = (x + bubble.rect[0], y + bubble.rect[1])
            hi = (x + bubble.rect[2], y + bubble.rect[3])
            key = ui._selected_candidate if ui._selected_candidate in ids else ids[0]
            for identity in ids:
                ui.layout_rects["bubble:" + identity] = (lo, hi)
            delete_hovered, delete_owned = (_delete_control(ui, key, lo, hi, unit)
                                            if len(ids) == 1 else (False, False))
            over = hovered and mouse_hovering_rect(lo, hi)
            if over:
                ui.hover_candidate(key)
                if not delete_hovered and not delete_owned and imgui.is_mouse_clicked(imgui.MouseButton.LEFT):
                    next_key = ids[(ids.index(key) + 1) % len(ids)] if len(ids) > 1 and ui._selected_candidate in ids else key
                    ui.select_candidate(next_key)
            bubbles.append((ids, lo, hi, delete_hovered, delete_owned))
    finally:
        dl.pop_clip_rect()
    return bubbles


def _draw_preview_labels(ui: FocusDiscoveryUI, bubbles: list[tuple],
                         viewport: tuple[float, float, float, float], unit: float) -> None:
    x, y, w, h = viewport
    dl = imgui.get_window_draw_list()
    dl.push_clip_rect((x, y), (x + w, y + h), True)
    try:
        candidates = {candidate["id"]: candidate for candidate in ui._candidates}
        for ids, lo, hi, delete_hovered, delete_owned in bubbles:
            key = ui._selected_candidate if ui._selected_candidate in ids else ids[0]
            if key not in candidates:
                continue
            label = candidates[key]["label"] + (f" +{len(ids) - 1}" if len(ids) > 1 else "")
            draw_focus_label(dl, lo, hi, label, ui.app, unit=unit,
                             hovered=ui._hovered_candidate in ids, selected=ui._selected_candidate in ids,
                             state=ui.candidate_state(key), deletable=len(ids) == 1,
                             delete_hovered=delete_hovered, delete_pressed=delete_owned,
                             delete_visible=ui._hovered_candidate in ids)
    finally:
        dl.pop_clip_rect()


# ---------------------------------------------------------------------- scan

def _scan_rect(ui: FocusDiscoveryUI) -> tuple[tuple[float, float], tuple[float, float]] | None:
    app = ui.app
    picker = app.local_references
    if ui._run_attachment:
        return picker.layout_rects.get("image") if picker.visible else None
    if ui.scope == "scene":
        safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
        return (safe.x_min, safe.y_min), (safe.x_max, safe.y_max)
    lo, hi = [float("inf")] * 2, [float("-inf")] * 2
    for obj in ui._scan_objects[:64]:
        try:
            rect = scene_object_screen_rect(app, obj)
        except ReferenceError:
            continue
        if rect is None:
            continue
        lo = [min(lo[0], rect[0][0]), min(lo[1], rect[0][1])]
        hi = [max(hi[0], rect[1][0]), max(hi[1], rect[1][1])]
    if lo[0] >= hi[0] or lo[1] >= hi[1]:
        return None
    return (lo[0], lo[1]), (hi[0], hi[1])


def _scan_box(ui: FocusDiscoveryUI) -> tuple[Point | None, ...] | None:
    """The models being recognized as one 3D box (their world bounds), its eight corners on screen; None for a
    picture, the whole scene, or models behind the view."""
    if ui._run_attachment or ui.scope == "scene" or not ui._scan_objects:
        return None
    lows, highs = [float("inf")] * 3, [float("-inf")] * 3
    for obj in ui._scan_objects[:64]:
        try:
            geometry = [obj] if obj.type not in {"EMPTY", "ARMATURE"} else [
                child for child in obj.children_recursive if child.type in {"MESH", "CURVE", "SURFACE", "FONT", "META"}]
            for item in geometry:
                for corner in item.bound_box:
                    world = item.matrix_world @ Vector(corner)
                    for axis in range(3):
                        lows[axis] = min(lows[axis], world[axis])
                        highs[axis] = max(highs[axis], world[axis])
        except ReferenceError:
            continue
    if lows[0] > highs[0]:
        return None
    pad = max(highs[axis] - lows[axis] for axis in range(3)) * .04
    centre = tuple((lows[axis] + highs[axis]) * .5 for axis in range(3))
    half = tuple((highs[axis] - lows[axis]) * .5 + pad for axis in range(3))
    context = ui.app.context
    region, view = context.region, context.region_data
    if region is None or view is None:
        return None
    corners = []
    for corner in box_corners(centre, half):
        pixel = location_3d_to_region_2d(region, view, Vector(corner))
        corners.append(None if pixel is None else tuple(ui.app.region_to_imgui_position((pixel.x, pixel.y))))
    return tuple(corners) if any(point is not None for point in corners) else None


def _draw_scan(ui: FocusDiscoveryUI) -> None:
    """A sweep over what is being recognized; decoration only, under every window.

    Models get a 3D box around them with a plane scanning up and down through them; a picture or the whole
    scene keeps the flat sweep across the screen.
    """
    if not ui.running:
        return
    box = _scan_box(ui)
    if box is not None:
        unit = ui_unit(ui.app.screen_scale)
        visuals = surface_visuals()
        accent = visuals["accent"]
        dl = imgui.get_background_draw_list()
        scan = -1. if effects_policy.reduced_motion() else scan_phase(monotonic(), 2.4)
        draw_scene_box(dl, box, SceneBoxStyle(accent, edge_alpha=.45, fill_alpha=.04, brackets=True, scan=scan),
                       unit=unit)
        anchor = top_center(box)
        if anchor is not None:
            label = _T("AI is recognizing…")
            width = scene_label_width(label, unit=unit, size=15) + 20 * unit
            lo = (anchor[0] - width * .5, anchor[1] - 40 * unit)
            hi = (lo[0] + width, lo[1] + 30 * unit)
            dl.add_rect_filled(lo, hi, imgui.get_color_u32((*visuals["outer"][:3], .9)), 9 * unit)
            dl.add_rect(lo, hi, imgui.get_color_u32(accent), 9 * unit, thickness=unit)
            scene_label(dl, (lo[0] + 10 * unit, lo[1]), (hi[0] - 8 * unit, hi[1]), label, unit=unit, size=15,
                        color=visuals["text"])
        return
    rect = _scan_rect(ui)
    if rect is None:
        return
    unit = ui_unit(ui.app.screen_scale)
    (x0, y0), (x1, y1) = rect
    visuals = surface_visuals()
    accent = visuals["accent"]
    dl = imgui.get_background_draw_list()
    dl.push_clip_rect((x0, y0), (x1, y1), True)
    try:
        dl.add_rect_filled((x0, y0), (x1, y1), imgui.get_color_u32((*accent[:3], .10)), 6 * unit)
        if not effects_policy.reduced_motion():
            span = max(40 * unit, (x1 - x0) * .36)
            phase = (monotonic() / 1.5) % 1.0
            left = x0 - span + (x1 - x0 + span) * phase
            clear = imgui.get_color_u32((*accent[:3], 0.0))
            glow = imgui.get_color_u32((*accent[:3], .32))
            middle = left + span * .5
            dl.add_rect_filled_multi_color((left, y0), (middle, y1), clear, glow, glow, clear)
            dl.add_rect_filled_multi_color((middle, y0), (left + span, y1), glow, clear, clear, glow)
        dl.add_rect((x0, y0), (x1, y1), imgui.get_color_u32((*accent[:3], .7)), 6 * unit, thickness=1.5 * unit)
    finally:
        dl.pop_clip_rect()
    label = _T("AI is recognizing…")
    chip_lo = (x0 + 10 * unit, y0 + 10 * unit)
    chip_hi = (chip_lo[0] + scene_label_width(label, unit=unit, size=15) + 20 * unit, chip_lo[1] + 30 * unit)
    width = min(chip_hi[0], x1 - 6 * unit) - chip_lo[0]
    if width > 60 * unit and y1 - y0 > 40 * unit:
        chip_hi = (chip_lo[0] + width, chip_hi[1])
        dl.add_rect_filled(chip_lo, chip_hi, imgui.get_color_u32((*visuals["outer"][:3], .9)), 9 * unit)
        dl.add_rect(chip_lo, chip_hi, imgui.get_color_u32(accent), 9 * unit, thickness=unit)
        scene_label(dl, (chip_lo[0] + 10 * unit, chip_lo[1]), (chip_hi[0] - 8 * unit, chip_hi[1]), label,
                    unit=unit, size=15, color=visuals["text"])


__all__ = ["DRAG_OWNER", "apply_panel_result", "draw_discovery", "panel_anchors", "panel_spec", "progress_title",
           "results_summary"]
