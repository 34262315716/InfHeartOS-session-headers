"""The part detail panel's owner: which marker it shows, where it sits and what its actions do.

Right-clicking a marker or its card, a chat @reference or a discovery row's
Details opens it beside what was clicked. Opening it only reads the marker; it
never adds it to the chat. Its actions run on the modal TIMER, preparing
evidence on a worker thread.
"""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING
from uuid import uuid4

import bpy
from slimgui import imgui

from ..agent.attachment_inputs import PendingAttachment
from ..gui.components.floating_panel import PanelMenuItem, PanelThumb
from ..gui.components.focus_detail_panel import (HERO_HEIGHT, HERO_MIN_HEIGHT, PANEL_WIDTH, FocusDetailPhase,
                                                 FocusDetailRange, FocusDetailResult, FocusDetailSpec,
                                                 FocusDetailState, draw_focus_detail_panel, focus_detail_panel_height)
from ..gui.display_scale import ui_unit
from ..gui.overlay_manager import OverlayLevel
from ..gui.scene_surfaces import control_icon_button, draw_framed_surface, scene_label
from ..gui.texture import TexturePool
from ..gui.window_bounds import get_viewport_safe_rect
from ..local_references.candidates import local_reference_candidates, prepare_candidate_attachment
from ..local_references.editing import prepare_local_reference_edit
from ..local_references.focus_hover import KIND_LABELS, part_description
from ..local_references.focus_store import FocusStoreError
from ..local_references.models import normalize_rect
from ..local_references.targets import FocusCapabilities, focus_capabilities
from ...i18n import _T
from ...logger import logger

if TYPE_CHECKING:
    from ..agent.attachment_inputs import CapturePlaceholder
    from ..image_edit.layers import EditSession
    from ..local_references.capture_queue import CaptureHandle
    from ..local_references.focus_store import FocusRecord
    from ..panels.app import AIStudio


Point = tuple[float, float]
Bounds = tuple[float, float, float, float]

_ZOOM_FLAGS = (imgui.WindowFlags.NO_DECORATION | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_MOVE
               | imgui.WindowFlags.NO_BACKGROUND | imgui.WindowFlags.NO_SCROLLBAR
               | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE | imgui.WindowFlags.NO_NAV)
_FLAGS = _ZOOM_FLAGS | imgui.WindowFlags.NO_FOCUS_ON_APPEARING
# The panel keeps this far inside the canvas and from what it opens beside.
_MARGIN = 8.0
_GAP = 12.0
# Without room beside what was clicked, the panel opens this far below the canvas top.
_TOP = 62.0
# The object stays visible: the panel avoids its box shrunk by this much.
_OBJECT_INSET = 30.0
_BUSY = frozenset({"queued", "recognizing", "running"})
_FAILED = frozenset({"failed", "invalid", "unavailable"})
# The zoom viewer's zoom range, relative to fitting the picture.
_ZOOM_RANGE = (1.0, 8.0)


def _thumb(path: str, max_dimension: int) -> PanelThumb | None:
    """A decoded picture with its aspect, or None while it loads."""
    if not path:
        return None
    texture = TexturePool.get_preview_tex_id(path, max_dimension=max_dimension)
    if TexturePool.is_placeholder_tex_id(texture):
        return None
    decoded = TexturePool.get_tex(texture)
    if decoded is None:
        return None
    return PanelThumb(texture, aspect=decoded.width / max(1, decoded.height))


def _overlaps(first: Bounds, second: Bounds) -> bool:
    return first[0] < second[2] and second[0] < first[2] and first[1] < second[3] and second[1] < first[3]


@dataclass(frozen=True)
class _RecordParts:
    """What changes only with the marker's record: what it can do, the AI's other ranges, its material."""
    capabilities: FocusCapabilities
    candidates: tuple[dict, ...]
    material: str


class FocusZoom:
    """A large view of the part or the whole picture: the wheel zooms at the pointer, a drag pans."""

    def __init__(self) -> None:
        self.path = ""
        self.title = ""
        self.window_rect: tuple[float, float, float, float] | None = None
        self.zoom = 1.0
        self.pan: Point = (0.0, 0.0)

    def open(self, path: str, title: str) -> None:
        self.path, self.title, self.zoom, self.pan = path, title, 1.0, (0.0, 0.0)

    def close(self) -> None:
        self.path, self.window_rect = "", None

    def draw(self, app: AIStudio) -> None:
        self.window_rect = None
        if not self.path:
            return
        unit = ui_unit(app.screen_scale)
        safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
        width, height = safe.width * .86, safe.height * .86
        position = (safe.x_min + (safe.width - width) * .5, safe.y_min + (safe.height - height) * .5)
        imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        try:
            shown = imgui.begin("##FocusDetailZoom", False, _ZOOM_FLAGS)[0]
            try:
                self.window_rect = (*position, width, height)
                app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner="local:detail")
                if shown:
                    self._draw_body(app, position, (width, height), unit)
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var()

    def _draw_body(self, app: AIStudio, position: Point, size: Point, unit: float) -> None:
        dl = imgui.get_window_draw_list()
        hi = (position[0] + size[0], position[1] + size[1])
        draw_framed_surface(dl, position, hi, unit=unit, rounding=16 * unit)
        header = 54 * unit
        button = 34 * unit
        imgui.set_cursor_screen_pos((hi[0] - 10 * unit - button, position[1] + (header - button) * .5))
        if control_icon_button("##FocusDetailZoom:close", "close", size=button, unit=unit):
            self.close()
            return
        scene_label(dl, (position[0] + 18 * unit, position[1]), (hi[0] - button - 24 * unit, position[1] + header),
                    self.title + "  ·  " + _T("Scroll to zoom, drag to move, double-click to fit"), unit=unit, size=16)
        lo = (position[0] + 12 * unit, position[1] + header)
        area_hi = (hi[0] - 12 * unit, hi[1] - 12 * unit)
        area = (area_hi[0] - lo[0], area_hi[1] - lo[1])
        imgui.set_cursor_screen_pos(lo)
        imgui.invisible_button("##FocusDetailZoom:image", (max(1.0, area[0]), max(1.0, area[1])))
        hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
        thumb = _thumb(self.path, 4096)
        if thumb is None:
            return
        fit = min(area[0] / thumb.aspect, area[1])
        if hovered:
            wheel = imgui.get_io().mouse_wheel
            if wheel:
                mouse = imgui.get_mouse_pos()
                previous = self.zoom
                self.zoom = min(_ZOOM_RANGE[1], max(_ZOOM_RANGE[0], self.zoom * 1.15 ** wheel))
                # Keep the picture under the pointer where it is.
                center = (lo[0] + area[0] * .5 + self.pan[0], lo[1] + area[1] * .5 + self.pan[1])
                ratio = self.zoom / previous
                self.pan = (self.pan[0] + (mouse[0] - center[0]) * (1 - ratio),
                            self.pan[1] + (mouse[1] - center[1]) * (1 - ratio))
            if imgui.is_mouse_double_clicked(imgui.MouseButton.LEFT):
                self.zoom, self.pan = 1.0, (0.0, 0.0)
        if active and imgui.is_mouse_dragging(imgui.MouseButton.LEFT, 0.0):
            delta = imgui.get_io().mouse_delta
            self.pan = (self.pan[0] + delta[0], self.pan[1] + delta[1])
        height = fit * self.zoom
        width = height * thumb.aspect
        # Never pan the picture out of sight.
        limit = (max(0.0, (width - area[0]) * .5), max(0.0, (height - area[1]) * .5))
        self.pan = (min(limit[0], max(-limit[0], self.pan[0])), min(limit[1], max(-limit[1], self.pan[1])))
        center = (lo[0] + area[0] * .5 + self.pan[0], lo[1] + area[1] * .5 + self.pan[1])
        dl.push_clip_rect(lo, area_hi, True)
        try:
            dl.add_image(thumb.texture, (center[0] - width * .5, center[1] - height * .5),
                         (center[0] + width * .5, center[1] + height * .5))
        finally:
            dl.pop_clip_rect()


class FocusDetailUI:
    """One marker's details at a time; the marker's snapshot record is read every frame."""

    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self.focus_id = ""
        self.window_rect: tuple[float, float, float, float] | None = None
        self.layout_rects: dict[str, tuple[Point, Point]] = {}
        self.panel_state = FocusDetailState()
        self.view = "part"
        self.zoom = FocusZoom()
        self._anchor: Bounds | None = None
        self._position: Point | None = None
        self._drag_origin: Point | None = None
        self._parts: tuple[FocusRecord | None, _RecordParts | None] = (None, None)
        self._executor: ThreadPoolExecutor | None = None
        self._job: Future[PendingAttachment | EditSession] | None = None
        self._job_context: tuple[str | bool, ...] = ()
        self._closed = False

    @property
    def visible(self) -> bool:
        return bool(self.focus_id)

    def open(self, focus_id: str, *, anchor: Bounds | None = None) -> None:
        """Show ``focus_id``'s details beside ``anchor`` (what was clicked); the chat is left as it is."""
        if self._closed or self.app.asset_focus.snapshot_record(focus_id) is None:
            return
        self.focus_id, self._anchor = focus_id, anchor
        self.view = "part"
        self._position = self._drag_origin = None
        self.panel_state = FocusDetailState()
        self.zoom.close()
        self.app._tag_host_redraw()

    def close(self) -> None:
        self.focus_id = ""
        self.window_rect = None
        self.layout_rects.clear()
        self.zoom.close()
        self._anchor = self._position = self._drag_origin = None

    @property
    def keyboard_owned(self) -> bool:
        """Esc closes the zoom viewer, then the details, wherever the pointer is; a text field keeps its own."""
        app = self.app
        return bool(self.focus_id and not app.owns_text_keyboard() and not app.overlay_manager.native_popup_active
                    and not app.local_references.scene_picking and not app.image_edit.visible)

    def escape(self) -> bool:
        if not self.keyboard_owned:
            return False
        if self.zoom.path:
            self.zoom.close()
        else:
            self.close()
        self.app._tag_host_redraw()
        return True

    def hit_test(self, position: Point | None) -> bool:
        if position is None:
            return False
        for rect in (self.window_rect, self.zoom.window_rect):
            if rect is not None and rect[0] <= position[0] <= rect[0] + rect[2] and rect[1] <= position[1] <= rect[1] + rect[3]:
                return True
        return False

    def shutdown(self) -> None:
        self.close()
        self._closed = True
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    # ---------------------------------------------------------------- the spec

    def _composer_items(self) -> tuple[PendingAttachment | CapturePlaceholder, ...]:
        panel = self.app.agent_panel
        return panel._composer_reference_items(panel._session_id)

    def _draft_item(self, focus_id: str) -> PendingAttachment | None:
        """The ready reference to this marker in the current draft, if there is one."""
        panel = self.app.agent_panel
        return next((item for item in panel._pending_attachments.get(panel._session_id, ())
                     if item.local_reference.get("focus_id") == focus_id), None)

    def _session_ready(self) -> bool:
        panel = self.app.agent_panel
        return bool(panel._session_id) and panel.service.session_matches_current_project(panel._session_id)

    def _phase(self, record: FocusRecord) -> tuple[FocusDetailPhase, str]:
        state = str(record.metadata.get("focus_state") or "ready")
        if state in _BUSY:
            return FocusDetailPhase.RECOGNIZING, ""
        if state == "preparing":
            return FocusDetailPhase.PREPARING, ""
        if state in _FAILED:
            reason = self.app.local_references.recognition.focus_state(record.id).reason
            return FocusDetailPhase.FAILED, _T(reason) if reason else ""
        return FocusDetailPhase.READY, ""

    def _record_parts(self, record: FocusRecord) -> _RecordParts:
        cached_record, cached = self._parts
        if cached_record is record and cached is not None:
            return cached
        metadata = record.metadata
        capabilities = focus_capabilities(metadata)
        candidates = tuple(candidate for candidate in local_reference_candidates(metadata)
                           if candidate["kind"] != "material")
        material = str(metadata.get("material_name") or "") if capabilities.sampled_material else ""
        parts = _RecordParts(capabilities, candidates, material)
        self._parts = (record, parts)
        return parts

    def _ranges(self, record: FocusRecord, candidates: tuple[dict, ...], name: str, kind: str,
                crop: PanelThumb | None, whole: PanelThumb | None) -> tuple[FocusDetailRange, ...]:
        """The marker's own range, then up to two others the AI found here, the whole object first."""
        metadata = record.metadata
        semantic = metadata.get("semantic") or {}
        selected = metadata.get("selected_candidate_id") or semantic.get("primary_id") or ""
        others = sorted((candidate for candidate in candidates if candidate["id"] != selected),
                        key=lambda candidate: ("entity", "part", "appearance").index(candidate["kind"])
                        if candidate["kind"] in ("entity", "part", "appearance") else 3)
        if not others:
            return ()
        tiles = [FocusDetailRange(selected or "self", name, kind, _T(KIND_LABELS.get(kind, "Part")), crop, True)]
        for candidate in others[:2]:
            rect = normalize_rect(candidate.get("rect"))
            thumb = None
            if whole is not None and rect is not None:
                aspect = whole.aspect * (rect[2] - rect[0]) / max(1e-6, rect[3] - rect[1])
                thumb = PanelThumb(whole.texture, rect, aspect)
            tiles.append(FocusDetailRange(candidate["id"], candidate.get("label", ""), candidate["kind"],
                                          _T(KIND_LABELS.get(candidate["kind"], "Part")), thumb))
        return tuple(tiles)

    def _menu(self, record: FocusRecord, capabilities: FocusCapabilities) -> tuple[PanelMenuItem, ...]:
        metadata = record.metadata
        items = [PanelMenuItem("recognize", _T("Recognize again"), "material_symbols/restart_alt")]
        if metadata.get("source_object_id"):
            items.append(PanelMenuItem("resample", _T("Sample again on the object"), "material_symbols/dropper_eye"))
        if capabilities.rectangular_edit:
            items.append(PanelMenuItem("edit", _T("Edit selected area"), "material_symbols/edit"))
        items.append(PanelMenuItem("copy", _T("Copy the part image"), "material_symbols/content_copy"))
        items.append(PanelMenuItem(""))
        items.append(PanelMenuItem("delete", _T("Delete marker"), "material_symbols/delete", danger=True))
        return tuple(items)

    def spec(self, record: FocusRecord) -> FocusDetailSpec:
        metadata = record.metadata
        parts = self._record_parts(record)
        capabilities, candidates, material = parts.capabilities, parts.candidates, parts.material
        evidence = self.app.asset_focus_overlay.previews.evidence(record)
        crop = _thumb(evidence.crop, 1024)
        # The panel shows the part while the whole picture loads; the chosen view is kept.
        whole = _thumb(evidence.snapshot, 2048)
        target = metadata.get("target_candidate") or {}
        kind = str(target.get("kind") or "part")
        name = str(metadata.get("label") or _T("Local reference"))
        semantic = metadata.get("semantic") or {}
        alternatives = tuple(value for value in semantic.get("alternatives", ()) if value != name)[:4]
        phase, reason = self._phase(record)
        session_ready = self._session_ready()
        in_chat = any(item.local_reference.get("focus_id") == record.id for item in self._composer_items())
        return FocusDetailSpec(
            number=record.display_ordinal, name=name, phase=phase, reason=reason, kind=kind,
            kind_label=_T(KIND_LABELS.get(kind, "Part")), description=part_description(metadata),
            alternatives=alternatives, crop=crop, whole=whole, region=normalize_rect(metadata.get("rect")),
            view=self.view, ranges=self._ranges(record, candidates, name, kind, crop, whole), material=material,
            material_analyzable=bool(material) and session_ready, in_chat=in_chat, chat_enabled=session_ready,
            reference_enabled=capabilities.visual_reference, locate_enabled=bool(metadata.get("source_object_id")),
            ranges_enabled=phase is FocusDetailPhase.READY and self._job is None,
            menu=self._menu(record, capabilities))

    # --------------------------------------------------------------- the frame

    def _area(self, unit: float) -> Bounds:
        app = self.app
        safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
        margin = _MARGIN * unit
        return safe.x_min + margin, safe.y_min + margin, safe.x_max - margin, safe.y_max - margin

    def _home(self, width: float, height: float, area: Bounds, unit: float) -> Point:
        """Beside what was clicked, on its side away from the object; else at the canvas's right or left edge."""
        selection = self.app.__dict__.get("_scene_asset_selection_rect")
        inset = _OBJECT_INSET * unit
        avoid = ((selection[0][0] + inset, selection[0][1] + inset, selection[1][0] - inset, selection[1][1] - inset)
                 if selection else None)
        gap = _GAP * unit
        top = area[1] + _TOP * unit
        candidates: list[Point] = []
        anchor = self._anchor
        if anchor is not None:
            middle = (anchor[0] + anchor[2]) * .5
            outward_left = selection is not None and middle < (selection[0][0] + selection[1][0]) * .5
            sides = ((anchor[0] - gap - width, anchor[2] + gap) if outward_left else
                     (anchor[2] + gap, anchor[0] - gap - width))
            y = min(max((anchor[1] + anchor[3]) * .5 - height * .5, area[1]), area[3] - height)
            candidates.extend((x, y) for x in sides)
        candidates.extend(((area[2] - width, top), (area[0], top)))
        for x, y in candidates:
            if x < area[0] or x + width > area[2]:
                continue
            if avoid is not None and avoid[2] > avoid[0] and _overlaps((x, y, x + width, y + height), avoid):
                continue
            return x, max(area[1], min(y, area[3] - height))
        return area[2] - width, area[1]

    def draw(self) -> None:
        self.window_rect = None
        self.layout_rects.clear()
        if not self.focus_id:
            return
        record = self.app.asset_focus.snapshot_record(self.focus_id)
        if record is None:
            self.close()
            return
        app = self.app
        unit = ui_unit(app.screen_scale)
        spec = self.spec(record)
        area = self._area(unit)
        width = min(PANEL_WIDTH * unit, area[2] - area[0])
        available = max(1.0, area[3] - area[1])
        natural = focus_detail_panel_height(spec, width, unit=unit)
        hero = HERO_HEIGHT if natural <= available else max(HERO_MIN_HEIGHT, HERO_HEIGHT - (natural - available) / unit)
        height = min(focus_detail_panel_height(spec, width, unit=unit, hero=hero), available)
        if self._position is None:
            self._position = self._home(width, height, area, unit)
        position = (min(max(self._position[0], area[0]), area[2] - width),
                    min(max(self._position[1], area[1]), area[3] - height))
        imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        result = FocusDetailResult()
        try:
            shown = imgui.begin("##FocusDetailPanel", False, _FLAGS)[0]
            try:
                self.window_rect = (*position, width, height)
                app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner="local:detail")
                if shown:
                    result = draw_focus_detail_panel("##FocusDetail", spec, self.panel_state, width=width,
                                                     height=height, unit=unit, hero=hero)
                    self.layout_rects.update(result.rects)
                    self.layout_rects["panel"] = (position, (position[0] + width, position[1] + height))
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var(2)
        self._follow_drag(result, position, (width, height), area)
        self.zoom.draw(app)
        self.apply(result, record)

    def _follow_drag(self, result: FocusDetailResult, position: Point, size: Point, area: Bounds) -> None:
        if not result.dragging and not result.drag_released:
            return
        if self._drag_origin is None:
            self._drag_origin = position
        target = (self._drag_origin[0] + result.drag_delta[0], self._drag_origin[1] + result.drag_delta[1])
        self._position = (min(max(target[0], area[0]), area[2] - size[0]),
                          min(max(target[1], area[1]), area[3] - size[1]))
        if result.drag_released:
            self._drag_origin = None

    # -------------------------------------------------------------- the actions

    def apply(self, result: FocusDetailResult, record: FocusRecord) -> None:
        """Route one reported panel action; anything that changes Blender or the draft runs on the TIMER."""
        action, focus_id = result.action, record.id
        if not action:
            return
        if action == "close":
            self.close()
        elif action == "view":
            self.view = "whole" if result.key == "whole" else "part"
        elif action in ("rename", "alt"):
            self._rename(focus_id, result.text)
        elif action == "locate":
            self.app.asset_focus.request("locate", focus_id)
            self.app.asset_focus_overlay.pulse(focus_id)
        elif action == "zoom":
            evidence = self.app.asset_focus_overlay.previews.evidence(record)
            path = evidence.snapshot if self.view == "whole" and evidence.snapshot else evidence.crop
            if path:
                self.zoom.open(path, str(record.metadata.get("label") or _T("Local reference")))
        elif action in ("range_swap", "range_add"):
            self._apply_range(focus_id, result.key, append=action == "range_add")
        elif action == "copy_material":
            name = str(record.metadata.get("material_name") or "")
            self.app.schedule_action(lambda context, value=name: self._copy_text(context, value))
        elif action in ("analyze", "image_reference"):
            self.app.schedule_action(lambda _context, kind=action: self._hand_off(focus_id, kind))
        elif action == "chat":
            self.app.schedule_action(lambda _context: self._toggle_chat(focus_id))
        elif action == "stop":
            self.app.schedule_action(lambda _context: self.app.local_references.recognition.cancel_focus(focus_id))
        elif action == "retry":
            self.app.schedule_action(lambda _context: self._recognize(focus_id))
        elif action == "menu":
            self._menu_action(result.key, record)

    def _menu_action(self, key: str, record: FocusRecord) -> None:
        focus_id = record.id
        if key == "recognize":
            self.app.schedule_action(lambda _context: self._recognize(focus_id))
        elif key == "resample":
            self._resample(record)
        elif key == "edit":
            self._edit(focus_id)
        elif key == "copy":
            self.app.schedule_action(lambda _context: self._copy_image(focus_id))
        elif key == "delete":
            self.app.asset_focus.request("delete", focus_id)
            self.close()

    def _attachment(self, focus_id: str) -> PendingAttachment | None:
        """The marker as a reference: its draft entry, or one built from its resolved evidence; TIMER only."""
        draft = self._draft_item(focus_id)
        if draft is not None:
            return draft
        record = self.app.asset_focus.get(focus_id)
        if record is None:
            return None
        reference = record.reference()
        path = reference.get("evidence_path") or reference.get("preview_path") or ""
        if not path:
            self.app.push_warning_message("This focus has no prepared evidence; sample its location again")
            return None
        return PendingAttachment(path=path, preview_path=reference.get("preview_path", ""),
                                 source_object=reference.get("source_object", ""), local_reference=reference)

    def _rename(self, focus_id: str, text: str) -> None:
        name = " ".join(text.split())[:24]
        if not name:
            return

        def apply(_context: bpy.types.Context) -> None:
            panel = self.app.agent_panel
            draft = self._draft_item(focus_id)
            if draft is not None:
                # The draft's rename keeps its names unique and renames the marker too.
                panel.rename_local_reference(draft.id, name, panel._session_id)
                return
            try:
                panel.sync_focus_reference(self.app.asset_focus.rename(focus_id, name))
            except (FocusStoreError, OSError, RuntimeError) as error:
                self.app.push_warning_message(str(error))
        self.app.schedule_action(apply)

    def _toggle_chat(self, focus_id: str) -> None:
        """Add the part to the current draft, or take it out again; the marker always stays."""
        panel = self.app.agent_panel
        session_id = panel._session_id
        present = [item for item in panel._composer_reference_items(session_id)
                   if item.local_reference.get("focus_id") == focus_id]
        record = self.app.asset_focus.get(focus_id)
        label = str(record.metadata.get("label") or "") if record is not None else ""
        if present:
            for item in present:
                panel.remove_capture(item.id, session_id)
            self.app.bubble_logger.push_info_message(
                _T("Removed “{label}” from the chat; the marker stays").format(label=label))
            return
        if record is None:
            self.app.push_warning_message("This marker no longer exists")
            return
        if self.app.local_references.reuse_focus(record.reference(), session_id, focus_input=False):
            self.app.bubble_logger.push_info_message(_T("Added 1 part to the chat"))

    def _hand_off(self, focus_id: str, kind: str) -> None:
        item = self._attachment(focus_id)
        if item is None:
            return
        if kind == "analyze":
            self.app.focus_actions.analyze_material(item)
        else:
            self.app.focus_actions.send_reference(item)
        self.close()

    def _recognize(self, focus_id: str) -> None:
        """Ask the model again; a running recognition of this marker stops first."""
        queue = self.app.local_references.recognition
        queue.cancel_focus(focus_id)
        draft = self._draft_item(focus_id)
        record = self.app.asset_focus.get(focus_id)
        if record is None:
            return
        reference = record.reference()
        # A marker outside the draft recognizes under a stable key of its own.
        item = draft or PendingAttachment(id="focus-" + focus_id, path=reference.get("evidence_path", ""),
                                          preview_path=reference.get("preview_path", ""), local_reference=reference)
        session_id = self.app.agent_panel._session_id
        if not queue.enqueue(item, session_id, force=True):
            reason = queue.focus_state(focus_id).reason or queue.status(session_id).reason
            self.app.push_warning_message(reason or "Local recognition could not start")

    def _copy_text(self, _context: bpy.types.Context, value: str) -> None:
        if value:
            bpy.context.window_manager.clipboard = value
            self.app.push_info_message("Material name copied")

    def _copy_image(self, focus_id: str) -> None:
        record = self.app.asset_focus.get(focus_id)
        path = str(record.metadata.get("crop_path") or record.metadata.get("preview_path") or "") if record else ""
        try:
            result = bpy.ops.bas.copy_image_to_clipboard_by_path(image_path=path) if path else {"CANCELLED"}
        except RuntimeError:
            logger.exception("Could not copy the part image")
            result = {"CANCELLED"}
        if "FINISHED" in result:
            self.app.push_success_message("Image copied to clipboard")
        else:
            self.app.push_error_message(_T("Copy to clipboard failed"))

    def _resample(self, record: FocusRecord) -> None:
        """Place the part again with one click on the object; the new marker replaces this one."""
        focus_id = record.id
        label = str(record.metadata.get("label") or "")
        in_chat = any(item.local_reference.get("focus_id") == focus_id for item in self._composer_items())

        def placed(handle: CaptureHandle | None) -> None:
            if handle is None:
                return

            def replace_old(_context: bpy.types.Context) -> None:
                try:
                    self.app.asset_focus.delete(focus_id)
                except (FocusStoreError, OSError, RuntimeError) as error:
                    self.app.push_warning_message(str(error))
            self.app.schedule_action(replace_old)

        if self.app.local_references.begin_placement(label, placed, attach_to_draft=in_chat):
            self.close()

    # ------------------------------------------------------------- worker jobs

    def _submit(self, kind: str, context: tuple[str | bool, ...],
                job: Callable[[], PendingAttachment | EditSession]) -> None:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="iho-focus-detail")
        self._job = self._executor.submit(job)
        self._job_context = (kind, *context)
        self.app.schedule_action(self._poll)

    def _poll(self, _context: bpy.types.Context) -> None:
        job = self._job
        if job is None or self._closed:
            return
        if not job.done():
            self.app.schedule_action(self._poll)
            return
        self._job = None
        kind, *context = self._job_context
        try:
            prepared = job.result()
        except Exception as error:
            logger.warning("Focus detail action failed: %s", error)
            self.app.push_warning_message(str(error))
            return
        if kind == "edit":
            self.app.image_edit.open_session(prepared)
            self.close()
            return
        focus_id, candidate_id, append, draft_id = context
        try:
            applied = self._commit_range(focus_id, candidate_id, append, draft_id, prepared)
        except (FocusStoreError, OSError, RuntimeError, ValueError) as error:
            self.app.push_warning_message(str(error))
            return
        if not applied:
            self.app.push_warning_message("The reference destination changed; select the region again")
        self.app._tag_host_redraw()

    def _apply_range(self, focus_id: str, candidate_id: str, *, append: bool) -> None:
        """Switch the marker to another range the AI found, or add that range as another marker."""
        if self._job is not None:
            return

        def prepare(_context: bpy.types.Context) -> None:
            item = self._attachment(focus_id)
            if item is None or self._job is not None:
                return
            candidate = next((value for value in local_reference_candidates(item.local_reference)
                              if value["id"] == candidate_id), None)
            if candidate is None:
                self.app.push_warning_message("The selected local reference candidate is invalid")
                return
            draft = self._draft_item(focus_id)
            self._submit("range", (focus_id, candidate_id, append, draft.id if draft is not None else ""),
                         partial(prepare_candidate_attachment, deepcopy(item), deepcopy(candidate)))
        self.app.schedule_action(prepare)

    def _commit_range(self, focus_id: str, candidate_id: str, append: bool, draft_id: str,
                      prepared: PendingAttachment) -> bool:
        panel = self.app.agent_panel
        if draft_id:
            # A part in the draft changes through the draft, which keeps its token and the marker in step.
            return panel.apply_local_reference_candidate(draft_id, candidate_id, panel._session_id,
                                                         expected_reference_id=prepared.local_reference["id"],
                                                         append=append, prepared=prepared)
        metadata = dict(prepared.local_reference)
        recropped = (metadata.get("source_kind") in {"image", "video"}
                     and (metadata.get("target_candidate") or {}).get("scope") == "candidate")
        if recropped:
            metadata["crop_path"] = metadata.get("preview_path") or prepared.preview_path or prepared.path
        metadata["label_origin"] = "auto"
        if append:
            for key in ("focus_id", "focus_revision", "focus_generation", "focus_owner", "focus_ordinal"):
                metadata.pop(key, None)
            metadata.update(id=uuid4().hex, focus_parent_id=focus_id)
            self.app.asset_focus.persist_reference(metadata, session_id=panel._session_id,
                                                   attachment_path=metadata.get("crop_path") or metadata.get(
                                                       "preview_path", ""))
            return True
        panel.sync_focus_reference(self.app.asset_focus.update_reference(
            metadata, session_id=panel._session_id, manual=True, advance_generation=recropped))
        return True

    def _edit(self, focus_id: str) -> None:
        """Open the selected area in the image editor (image and video sources)."""
        if self._job is not None:
            return

        def prepare(_context: bpy.types.Context) -> None:
            item = self._attachment(focus_id)
            if item is None or self._job is not None:
                return
            self._submit("edit", (), partial(prepare_local_reference_edit, deepcopy(item.local_reference),
                                             source_locations=deepcopy(item.source_locations)))
        self.app.schedule_action(prepare)


__all__ = ["FocusDetailUI", "FocusZoom"]
