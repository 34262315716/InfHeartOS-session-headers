"""Automatic part discovery: one explicit Start per run, results marked on the source."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from math import ceil
from time import monotonic, time
from typing import TYPE_CHECKING, Callable
from uuid import uuid4

import bpy

from ..gui.panel_header import PanelHeaderState

from ...i18n import _T
from ...logger import logger
from ...timer import Timer
from ...utils import get_temp_folder
from ...utils.asset_video_preview import video_preview_ready, release_video_preview
from ..gui.asset_drag_payload import AssetDragPayload, bundle_asset_payloads
from ..gui.components.discovery_panel import DiscoveryPanelState
from ..local_references.discovery import DiscoveryController, DiscoveryGrant, DiscoveryRequest
from ..local_references.capture_queue import CaptureHandle
from ..local_references.discovery_dispatch import DiscoveryCaptureHost
from ..local_references.discovery_layout import PreviewTransform, candidate_matches, same_discovered_focus
from ..local_references.discovery_scene import (capture_discovery_source, adopt_discovery_candidate,
                                               discovery_source_signature, discovery_source_groups,
                                               freeze_queued_video_sources, _view_key as discovery_view_key)
from ..local_references.imaging import SourcePreview, prepare_source_preview, source_file_revision
from ..local_references.focus_hover import focus_part_payload
from ..local_references.models import normalize_rect
from ..local_references.targets import new_discovery_reference
from ..scene_actions.activity import Activity
from ..spaces.store import document_id
from .floating_panel_frame import FloatingPanelFrame, PanelPlace
from .focus_discovery_view import draw_discovery, progress_title, results_summary

if TYPE_CHECKING:
    from ..panels.app import AIStudio
    from ..agent.sessions import Session


class FocusDiscoveryUI:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self._header_state = PanelHeaderState()
        self.controller = DiscoveryController(app.local_references.recognition)
        self.visible = False
        self.window_rect: tuple[float, float, float, float] | None = None
        self.viewer_visible = False
        self.viewer_rect: tuple[float, float, float, float] | None = None
        self.panel_state = DiscoveryPanelState()
        # Where the panel goes, its title-bar drag, its remembered place in each layout and its drag fade.
        self.frame = FloatingPanelFrame(app, preference="studio_discovery_panel_places")
        # Collapsed to its title bar; only the user expands it again.
        self.collapsed = False
        self.layout_rects: dict[str, tuple] = {}
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="focus-discovery-image")
        self._future: Future[SourcePreview] | None = None
        self._future_source: dict = {}
        self._source: dict = {}
        self._request: DiscoveryRequest | None = None
        self._preview: SourcePreview | None = None
        self._directory = ""
        self._signature: tuple = ()
        self._stable_since = self._navigation_at = monotonic()
        self._next_observe = 0.0
        self._epoch = self._future_epoch = 0
        self._capture_token = 0
        self._capture_pending = False
        self._video_lease = ""
        self._error = ""
        self._retry_after = 0.0
        self._activity: Activity | None = None
        self._activity_created = 0.0
        self._acknowledged: set[str] = set()
        self._closed = False
        self._continuation_action: Callable[[], None] | None = None
        self._continuation_origin: tuple[tuple[int, str, str], str] | None = None
        self._preview_transform = PreviewTransform()
        self._preview_bubble_key: tuple = ()
        self._preview_bubbles: tuple = ()
        self._candidates: list[dict] = []
        self._candidate_handles: dict[str, CaptureHandle] = {}
        self._candidate_states: dict[str, str] = {}
        self._candidate_origins: dict[str, tuple[str, int, bool]] = {}
        self._created_focus_candidates: set[str] = set()
        self._created_attachment_candidates: set[str] = set()
        self._request_origins: dict[str, tuple[str, int, bool]] = {}
        self._adoption_queue: list[tuple[dict, tuple[str, int, bool]]] = []
        self._processed_request_ids: set[str] = set()
        self._selected_candidate = self._hovered_candidate = ""
        # Rows selected with Ctrl or Shift drag out together; the first entry is not special.
        self._selected_rows: list[str] = []
        self._start_when_ready = self._more_pending = False
        self._pending_automatic = False
        # One explicit run: Start (or Find more) is its consent; it ends once
        # every requested source has answered.
        self._consented = False
        self._run_id = ""
        self._run_kind = ""
        self._run_session = ""
        self._run_error = ""
        self._run_cancelled = False
        self._run_subject = ""
        self._run_objects = 0
        self._run_attachment = False
        self._run_selection: tuple[int, ...] = ()
        self._run_finished_at = 0.0
        self._run_candidate_ids: set[str] = set()
        # The list stays up after a run that found nothing, until it is cleared or undone.
        self._results_shown = False
        self._pending_authorization = ""
        self._more_pages: list[tuple[DiscoveryRequest, dict, SourcePreview]] = []
        self._more_total = 0
        self._scan_objects: tuple[bpy.types.Object, ...] = ()
        self._live_signature: tuple = ()
        self._ready: dict = {}
        self._ready_key: tuple = ()
        self._engine: tuple[str, bool, bool, str] = ("", True, False, "")
        self._next_engine = 0.0
        self._bg_confirm = False
        self._placing = ""
        self._reveal_pending = False
        self._record_cache: tuple = (None, {})
        self._suppressed_candidates: dict[tuple, list[dict]] = {}
        self._deleted_candidates: dict[str, list[tuple[tuple, dict, CaptureHandle, tuple[str, int, bool] | None,
                                                      bool, bool]]] = {}
        self._delete_pressed = ""
        self.scope = "selected"
        self._source_groups: list[tuple[bpy.types.Object, ...]] = []
        self._source_count = 0
        self._source_index = 0
        self._source_pages: list[tuple[DiscoveryRequest, dict, SourcePreview]] = []
        self._candidate_sources: dict[str, tuple[DiscoveryRequest, dict, SourcePreview]] = {}
        self._display_page = -1
        self._batch_authorized = False
        self._batch_binding = ""
        self._batch_origin: tuple[str, int, bool] | None = None
        self._source_states: dict[str, tuple[str, str]] = {}
        self._queued_frozen_sources: dict[tuple[int, ...], dict] = {}
        self._batch_orientation: list[list[float]] | None = None
        self.app.asset_focus.subscribe(self._focus_changed)

    def open(self, *, reveal: bool = False) -> None:
        """Show the panel beside the rail; nothing is captured or requested before Start.

        ``reveal`` (the activity island) keeps the last results even when the
        selection has moved on; other entries start over for the new selection.
        """
        if not self.require_current_session(lambda: self.open(reveal=reveal)):
            return
        picker = self.app.local_references
        if picker.scene_picking and not self._placing:
            picker.stop_picking()
        if not self.visible:
            self.frame.drawn = None
        self.visible = True
        # Opening is asking to see the panel, so a collapsed one expands.
        self.collapsed = False
        self._bg_confirm = False
        self.panel_state.renaming_key = ""
        if reveal and self._run_id and not self.running:
            # Opening a finished run from its toast or the island is reading it.
            self._acknowledged.add(self._run_id)
            self._update_activity()
        if not self.running and self._run_session and self._run_session != self.app.agent_panel._session_id:
            # A result list belongs to the conversation that discovered it.
            self._clear_results()
            self._run_session = ""
        if not reveal and not self.running and self._candidates and self._selection_moved():
            self._clear_results()
        # The first frame already says what Start would do, with which engine, and whether
        # kept results still match.
        self._ready_key = ()
        if self.app.context is not None:
            self._live_signature = self._current_signature(self.app.context)
            self._refresh_ready(self.app.context)
        self._refresh_engine()
        self._next_engine = monotonic() + .5
        self.app._tag_host_redraw()

    def require_current_session(self, action: Callable[[], None]) -> bool:
        """Keep history read-only until the user explicitly opens a continuation."""
        panel = self.app.agent_panel
        session = panel._current_session()
        if panel.service.session_matches_current_project(session.id):
            return True
        self._continuation_action = action
        self._continuation_origin = (panel.service.project_snapshot(), session.id)
        self.visible = True
        self.app._tag_host_redraw()
        return False

    def continue_in_current_file(self) -> None:
        panel = self.app.agent_panel
        action = self._continuation_action
        if action is None or self._continuation_origin != (panel.service.project_snapshot(), panel._session_id):
            return

        def ready(target: Session) -> None:
            if not self.visible or self._continuation_action is not action:
                return
            self.close()
            panel._switch_session(target.id)
            action()

        panel._history_composer().continue_in_current_file(ready)

    def close(self) -> None:
        """Hide the panel only: a started run continues and the activity island reports it."""
        self._continuation_action = self._continuation_origin = None
        self.visible = False
        self.window_rect = None
        self._bg_confirm = False
        self._delete_pressed = ""
        self.panel_state.row_menu_key = self.panel_state.renaming_key = ""
        self.panel_state.drag_press, self.panel_state.dragging = None, False
        self.frame.cancel_drag()
        self.app.overlay_manager.invalidate_owner("local:discovery")

    def open_settings(self) -> None:
        self.app.set_scene_mode(False)
        self.app.restore_keyboard_focus()
        self.app.settings_panel.open_unified("recognition")

    def hit_test(self, position: tuple[float, float] | None, *, include_panel: bool = True) -> bool:
        """``include_panel=False`` (the object rail's own layout) counts only the viewer.

        While an asset is dragged the faded panel lets drops through, so it counts as nothing.
        """
        if position is None:
            return False
        for visible, rect in ((self.visible and include_panel and not self.frame.fading, self.window_rect),
                              (self.viewer_visible, self.viewer_rect)):
            if visible and rect is not None:
                x, y, width, height = rect
                if x <= position[0] < x + width and y <= position[1] < y + height:
                    return True
        return False

    # ------------------------------------------------------------ run state

    @property
    def running(self) -> bool:
        """An explicit run, from Start until every requested source has answered (draw-safe)."""
        return self._consented

    def _in_flight(self) -> bool:
        """Work the explicit run still waits for; checked on the TIMER, never in draw."""
        return bool(self._capture_pending or self._future is not None or self._video_lease
                    or self._source_groups or self._more_pages or self._pending_authorization
                    or self.controller.read().state in {"queued", "running"})

    def background_active(self) -> bool:
        grant = self.controller.grant
        return bool(not self._consented and grant is not None and grant.read().valid
                    and self.app.local_references.recognition.settings.read().discovery_enabled)

    def background_budget(self) -> tuple[int, int]:
        """Requests left in the idle-discovery grant and whole minutes until it expires."""
        grant = self.controller.grant
        if grant is None:
            return 0, 0
        return grant.read().remaining, max(1, ceil((grant.expires_at - monotonic()) / 60))

    def request_count(self) -> int:
        if self._ready.get("kind") == "attachment" or self.scope in {"group", "scene"}:
            return 1
        return max(1, int(self._ready.get("count", 1)))

    def _insert_results(self) -> bool:
        """Found parts join the draft unless the global "Add recognition results to the chat" is off."""
        return self.app.local_references.recognition.settings.read().auto_insert

    # ------------------------------------------------------------ placement

    def places(self) -> dict[str, PanelPlace]:
        """Where the user left the panel in each layout."""
        return self.frame.places()

    def remember_place(self, layout: str, place: PanelPlace | None) -> None:
        self.frame.remember_place(layout, place)

    def reset_place(self) -> None:
        """Double-click on the title or ⋯ › Back to the default place, in the current layout only."""
        self.frame.reset_place()

    def set_collapsed(self, collapsed: bool) -> None:
        """Collapse in place to the title bar with the run's status, or expand again."""
        self.collapsed = collapsed
        self.panel_state.row_menu_key = self.panel_state.renaming_key = ""
        self.app._tag_host_redraw()

    def _selection_identity(self) -> tuple:
        picker = self.app.local_references
        if picker.visible and not picker.scene_picking:
            source = picker.discovery_source()
            if source.get("path"):
                return ("attachment", source.get("session_id", ""), source["path"])
        try:
            return tuple(sorted(int(obj.session_uid) for obj in self.app.context.selected_objects))
        except (AttributeError, ReferenceError):
            return ()

    def _selection_moved(self) -> bool:
        return self._selection_identity() != self._run_selection

    def stale_reason(self) -> str:
        """Why shown results may no longer match: "selection", "object" or ""."""
        if self.running or not self._candidates or not self._signature or not self._live_signature:
            return ""
        if self._live_signature == self._signature:
            return ""
        return "selection" if self._selection_moved() else "object"

    def _clear_results(self) -> None:
        """Forget the last run's list; its markers and draft references stay where they are."""
        self._candidates.clear()
        self._candidate_handles.clear()
        self._candidate_states.clear()
        self._candidate_origins.clear()
        self._candidate_sources.clear()
        self._created_focus_candidates.clear()
        self._created_attachment_candidates.clear()
        self._run_candidate_ids.clear()
        self._adoption_queue.clear()
        self._source_groups.clear()
        self._source_pages.clear()
        self._source_states.clear()
        self._more_pages.clear()
        self._display_page = -1
        self._selected_candidate = self._hovered_candidate = ""
        self._selected_rows.clear()
        self._request = self._preview = None
        self._signature = ()
        self._run_error = ""
        self._results_shown = False
        self.viewer_visible = False
        self.panel_state.row_menu_key = self.panel_state.renaming_key = ""

    def _refresh_ready(self, context: bpy.types.Context) -> None:
        """What Start would discover, recomputed on the TIMER only when the selection changes."""
        key = (self._live_signature, self.app.agent_panel._session_id)
        if key == self._ready_key:
            return
        self._ready_key = key
        picker = self.app.local_references
        source = picker.discovery_source() if picker.visible and not picker.scene_picking else {}
        if source.get("path"):
            metadata = source.get("metadata", {})
            name = metadata.get("source_name") or metadata.get("source_object") or Path(source["path"]).stem
            self._ready = dict(kind="attachment", count=1, name=name, error="")
            return
        try:
            groups = discovery_source_groups(context, "selected")
            error = "" if groups else "Select a model or board to discover its parts"
        except (ValueError, ReferenceError, RuntimeError) as exc:
            groups, error = (), str(exc)
        active = context.object
        name = (active.name if active is not None and active.select_get() else
                groups[0][0].name if groups else "")
        self._ready = dict(kind="scene", count=len(groups), name=name, error=error)
        if self.scope == "group" and len(groups) <= 1:
            self.scope = "selected"

    def _refresh_engine(self) -> None:
        panel = self.app.agent_panel
        status = self.app.local_references.recognition.status(panel._session_id)
        route = panel.service.config.model_service_settings()["overrides"].get("recognition", "")
        self._engine = (status.label, route in {"", "@session"}, status.ready, status.reason)

    def start(self) -> None:
        """Start: freeze the chosen scope now and request as soon as its picture is ready."""
        panel = self.app.agent_panel
        if self.running or self._closed:
            return
        if not panel.service.session_matches_current_project(panel._session_id):
            self.require_current_session(self.open)
            return
        self._begin_run("start")
        self._request = self._preview = None
        self._start_when_ready = True
        self.prepare(self.app.context)
        self.app._tag_host_redraw()

    def _begin_run(self, kind: str) -> None:
        if self.background_active():
            # A manual run replaces discovering while idle; it is not resumed afterwards.
            self.controller.end_run()
            self.app.schedule_action(
                lambda _context: self.app.local_references.recognition.settings.update(discovery_enabled=False))
        self._consented = True
        self._run_id = uuid4().hex
        self._run_kind = kind
        self._run_session = self.app.agent_panel._session_id
        self._run_error = self._error = ""
        self._run_cancelled = False
        self._run_finished_at = 0.0
        self._run_candidate_ids.clear()
        self._bg_confirm = False
        self._more_pending = kind == "more"
        self._pending_automatic = False
        self._activity_created = time()
        self._more_total = 0
        self._next_observe = 0.0

    def cancel(self) -> None:
        """Cancel the explicit run; results already shown stay and keep preparing."""
        if not self._consented:
            return
        self._cancel_queued_capture()
        self._epoch += 1
        self._source_groups.clear()
        self._more_pages.clear()
        self._batch_authorized = False
        self._release_video()
        self._release_queued_sources()
        self._start_when_ready = False
        self._pending_authorization = ""
        self.controller.end_run()
        self._consented = False
        self._run_cancelled = True
        self._run_finished_at = time()
        self._update_activity()
        self.app.push_info_message("Discovery cancelled")

    def retry_run(self) -> None:
        if self._run_kind == "more" and self._source_pages:
            self.find_more()
        else:
            self.start()

    def find_more(self) -> None:
        """Find more: send each frozen picture again, excluding the parts already found there."""
        if self.running or not self._source_pages or self.stale_reason():
            return
        if not self.app.agent_panel.service.session_matches_current_project(self.app.agent_panel._session_id):
            return
        pages = list(self._source_pages)
        self._begin_run("more")
        self._more_total = len(pages) if len(pages) > 1 else 0
        self._more_pages = pages[1:]
        self._run_page(pages[0], more=True)

    def retry_source(self, source_id: str) -> None:
        """Ask one failed source of a multi-object run again, with the picture it was given."""
        page = next((page for page in self._source_pages if page[0].source_id == source_id), None)
        if page is None or self.running:
            return
        self._begin_run("more")
        self._run_page(page, more=False)

    def _run_page(self, page: tuple[DiscoveryRequest, dict, SourcePreview], *, more: bool) -> None:
        request, source, preview = page
        self._request, self._source, self._preview = request, deepcopy(source), preview
        self._more_pending = more
        self.confirm_discovery()

    def warning_action(self) -> None:
        """The results banner: discover the current selection again, or retry a failed run."""
        if self.stale_reason():
            if self._ready.get("error") and self.scope != "scene":
                self._clear_results()
            else:
                self.start()
        elif self._run_error:
            self.retry_run()

    def open_viewer(self) -> None:
        if self._source_pages or self._preview is not None:
            self.viewer_visible = True
            self._preview_transform.reset()

    def close_viewer(self) -> None:
        self.viewer_visible = False
        self.viewer_rect = None
        self.app.overlay_manager.invalidate_owner("local:discovery-viewer")

    def menu_action(self, key: str) -> None:
        if key == "settings":
            self.open_settings()
        elif key == "background":
            if self.background_active():
                self.app.schedule_action(lambda _context: self.stop())
            else:
                self._bg_confirm = True
        elif key == "insert":
            value = not self.app.local_references.recognition.settings.read().auto_insert
            self.app.schedule_action(
                lambda _context: self.app.local_references.recognition.settings.update(auto_insert=value))
        elif key == "viewer":
            self.open_viewer()
        elif key == "rescope":
            self._clear_results()
        elif key == "reset_place":
            self.reset_place()
        elif key in {"collapse", "expand"}:
            self.set_collapsed(key == "collapse")

    def enable_background(self) -> None:
        """Turn on was the consent for up to five idle requests on the current source."""
        self._bg_confirm = False
        if self.running:
            return
        self._run_id = self._run_kind = ""
        if self._request is None or self.stale_reason():
            self._clear_results()
        self.request_discovery(automatic=True)

    def cancel_background_confirm(self) -> None:
        self._bg_confirm = False

    def confirm_background(self) -> None:
        """Settings → Discover while idle: the panel asks before anything is sent."""
        self.open()
        if self.visible and self._continuation_action is None and not self.running:
            self._bg_confirm = True

    # --------------------------------------------------------- result rows

    def _focus_of(self, key: str) -> str:
        handle = self._candidate_handles.get(key)
        return handle.focus_id if handle else ""

    def toggle_chat(self, key: str) -> None:
        """Add a found part to the current draft, or take it out again; the marker always stays."""
        focus_id = self._focus_of(key)
        candidate = next((item for item in self._candidates if item["id"] == key), None)
        if not focus_id or candidate is None:
            return
        label = candidate.get("label", "")

        def apply(_context: bpy.types.Context) -> None:
            panel = self.app.agent_panel
            session_id = panel._session_id
            present = [item for item in panel._composer_reference_items(session_id)
                       if item.local_reference.get("focus_id") == focus_id]
            if present:
                for item in present:
                    panel.remove_capture(item.id, session_id)
                self.app.bubble_logger.push_info_message(
                    _T("Removed “{label}” from the chat; the marker stays").format(label=label))
                return
            record = self.app.asset_focus.get(focus_id)
            if record is None:
                self.app.push_warning_message("This marker no longer exists")
                return
            self.app.local_references.reuse_focus(record.reference(), session_id, focus_input=False)
        self.app.schedule_action(apply)

    def add_all_to_chat(self) -> None:
        """Add every found part that is not in the current draft yet; parts already there stay as they are."""
        focus_ids = [self._focus_of(candidate["id"]) for candidate in self._candidates
                     if self.candidate_state(candidate["id"]) == "ready"]
        focus_ids = [focus_id for focus_id in focus_ids if focus_id]
        if not focus_ids:
            return

        def apply(_context: bpy.types.Context) -> None:
            panel = self.app.agent_panel
            session_id = panel._session_id
            present = {item.local_reference.get("focus_id") for item in panel._composer_reference_items(session_id)}
            added = 0
            for focus_id in focus_ids:
                record = self.app.asset_focus.get(focus_id) if focus_id not in present else None
                if record is not None and self.app.local_references.reuse_focus(record.reference(), session_id,
                                                                                focus_input=False):
                    added += 1
            if added:
                self.app.bubble_logger.push_info_message(_T("Added 1 part to the chat") if added == 1
                                                         else _T("Added {count} parts to the chat").format(count=added))
        self.app.schedule_action(apply)

    def drag_payload(self, key: str) -> AssetDragPayload | None:
        """What a row drags: its part, or every selected part when the row is one of several selected."""
        keys = self._selected_rows if key in self._selected_rows and len(self._selected_rows) > 1 else [key]
        records = {record.id: record for record in self.app.asset_focus.snapshot}
        previews = self.app.asset_focus_overlay.previews
        payloads = []
        for row in keys:
            record = records.get(self._focus_of(row))
            payload = focus_part_payload(record, previews.crop(record)) if record is not None else None
            if payload is not None:
                payloads.append(payload)
        return bundle_asset_payloads(payloads)

    def row_menu_action(self, key: str, item: str) -> None:
        if item == "details":
            focus_id = self._focus_of(key)
            rect = self.window_rect
            if focus_id:
                # The details open beside this panel, away from the object.
                self.app.asset_focus.request("inspect", focus_id, anchor=(rect[0], rect[1], rect[0] + rect[2],
                                                                        rect[1] + rect[3]) if rect else None)
        elif item == "rename":
            candidate = next((value for value in self._candidates if value["id"] == key), None)
            if candidate is not None and self._focus_of(key):
                self.panel_state.renaming_key = key
                self.panel_state.rename_text = candidate.get("label", "")
                self.panel_state.rename_focus = True
        elif item == "locate":
            self.locate_candidate(key)
        elif item == "delete":
            self.delete_candidate(key)

    def rename(self, key: str, text: str) -> None:
        self.panel_state.renaming_key = ""
        name = " ".join(text.split())
        focus_id = self._focus_of(key)
        candidate = next((value for value in self._candidates if value["id"] == key), None)
        if focus_id and name and candidate is not None and name != candidate.get("label"):
            self.app.asset_focus.request("rename", focus_id, name=name)

    def cancel_rename(self, _key: str = "") -> None:
        self.panel_state.renaming_key = ""

    def place_candidate(self, key: str) -> None:
        """An unlocated part is placed by one click on the object, keeping its name."""
        candidate = next((value for value in self._candidates if value["id"] == key), None)
        origin = self._candidate_origins.get(key)
        if candidate is None or self.running or self._focus_of(key):
            return
        self._placing = key
        self.visible = False
        insert = origin[2] if origin else self._insert_results()
        if not self.app.local_references.begin_placement(candidate.get("label", ""), self._placement_done,
                                                         attach_to_draft=insert):
            self._placing = ""
            self.visible = True

    def _placement_done(self, handle: CaptureHandle | None) -> None:
        """The sampler placed the part (or was cancelled); the panel returns once it closes."""
        key, self._placing = self._placing, ""
        self._reveal_pending = True
        candidate = next((value for value in self._candidates if value["id"] == key), None)
        if handle is None or candidate is None:
            return
        self._candidate_handles[key] = handle
        self._created_focus_candidates.add(key)
        if handle.attached:
            self._created_attachment_candidates.add(key)
        candidate["placed"] = True
        self._candidate_states[key] = "preparing"

    def observe_event(self, event: bpy.types.Event) -> None:
        if event.type == "WINDOW_DEACTIVATE" or (event.type == "ESC" and event.value == "PRESS"):
            self._delete_pressed = ""
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "NDOF_MOTION",
                          "TRACKPADPAN", "TRACKPADZOOM"}:
            self._navigation_at = monotonic()

    def _release_video(self) -> None:
        if self._video_lease:
            lease = self._video_lease
            if self._future is not None and not self._future.done():
                self._future.add_done_callback(lambda _future: release_video_preview(lease))
            else:
                release_video_preview(lease)
            self._video_lease = ""

    def _release_queued_sources(self) -> None:
        for source in self._queued_frozen_sources.values():
            lease = source.get("video_preview_path", "")
            if lease:
                release_video_preview(lease)
        self._queued_frozen_sources.clear()

    def invalidate(self) -> None:
        """The file changed: forget every run, request and result; stored markers belong to the file."""
        self._continuation_action = self._continuation_origin = None
        self._cancel_queued_capture()
        self._epoch += 1
        self.controller.shutdown()
        self._clear_results()
        self._source = {}
        self._activity = None
        self._acknowledged.clear()
        self._request_origins.clear()
        self._processed_request_ids.clear()
        self._suppressed_candidates.clear()
        self._deleted_candidates.clear()
        self._delete_pressed = ""
        self._batch_authorized = False
        self._source_count = self._source_index = 0
        self._start_when_ready = False
        self._consented = False
        self._pending_authorization = ""
        self._run_id = self._run_kind = self._run_session = ""
        self._bg_confirm = False
        self._placing = ""
        self._reveal_pending = False
        self._release_video()
        self._release_queued_sources()

    def _current_signature(self, context: bpy.types.Context) -> tuple:
        picker = self.app.local_references
        if picker.visible and not picker.scene_picking and self.scope == "selected":
            source = picker.discovery_source()
            path, metadata = source.get("path", ""), source.get("metadata", {})
            if path:
                try:
                    revision = source_file_revision(path)
                except OSError:
                    revision = "missing"
                return ("attachment", source.get("session_id", ""), path, revision,
                        metadata.get("parent_attachment_id", ""), metadata.get("video_frame", -1))
        return ("scene", discovery_source_signature(context, self.scope, include_view=False),
                self.app.agent_panel._session_id, self.scope)

    def change_scope(self, scope: str) -> None:
        """Choose what Start discovers; nothing is captured until Start."""
        if scope not in {"selected", "group", "scene"} or scope == self.scope or self.running:
            return
        self.scope = scope

    def preview_page(self) -> tuple[SourcePreview | None, tuple[dict, ...]]:
        if 0 <= self._display_page < len(self._source_pages):
            request, _source, preview = self._source_pages[self._display_page]
            candidates = tuple(item for item in self._candidates if item.get("discovery_source_id") == request.source_id)
            return preview, candidates
        source_id = self._request.source_id if self._request else ""
        return self._preview, tuple(item for item in self._candidates
                                   if not item.get("discovery_source_id") or item["discovery_source_id"] == source_id)

    def candidate_preview(self, identifier: str) -> SourcePreview | None:
        origin = self._candidate_sources.get(identifier)
        return origin[2] if origin else self._preview

    def browse_source(self, delta: int) -> None:
        if not self._source_pages:
            return
        current = self._display_page if self._display_page >= 0 else len(self._source_pages)-1
        self._display_page = max(0, min(len(self._source_pages)-1, current+delta))
        self._preview_transform.reset()

    @staticmethod
    def source_label(source: dict) -> str:
        """What a frozen picture shows: the object's name, or how many objects were captured together."""
        captured = len(source.get("metadata", {}).get("discovery", {}).get("sources", {}))
        if captured > 1:
            return _T("{count} objects").format(count=captured)
        return source.get("source_name") or source.get("metadata", {}).get("source_object") or _T("Reference")

    def source_title(self) -> str:
        if not self._source_pages:
            return ""
        index = self._display_page if self._display_page >= 0 else len(self._source_pages)-1
        request, source, _preview = self._source_pages[index]
        name = self.source_label(source)
        state, reason = self._source_states.get(request.source_id, ("", ""))
        if state in {"failed", "unavailable"}:
            name += " · " + _T(reason or "Discovery failed")
        if len(self._source_pages) == 1:
            return name
        return f"{index+1}/{len(self._source_pages)} · {name}"

    def _cancel_queued_capture(self) -> None:
        self._capture_token += 1
        self._capture_pending = False

    def _queue_capture(self, context: bpy.types.Context,
                       callback: Callable[[bpy.types.Context], None]) -> None:
        if self._closed or self._capture_pending or self._future is not None:
            return
        try:
            host = DiscoveryCaptureHost.freeze(context, freeze_view=not self._batch_authorized)
            signature = self._current_signature(context)
            view_signature = discovery_view_key(context) if not self._batch_authorized else None
            scope, epoch = self.scope, self._epoch
            panel = self.app.agent_panel
            session_id = panel._session_id
            project = panel.service.project_snapshot()
            draft_epoch = panel.focus_draft_epoch(session_id)
        except (ValueError, RuntimeError, ReferenceError) as error:
            self._error = str(error)
            self._retry_after = monotonic() + 60
            return
        self._capture_token += 1
        token = self._capture_token
        self._capture_pending = True

        def capture() -> None:
            if self._closed or token != self._capture_token or epoch != self._epoch:
                return
            try:
                if (self.scope != scope or panel._session_id != session_id
                        or panel.service.project_snapshot() != project
                        or not panel.service.session_matches_current_project(session_id)
                        or panel.focus_draft_epoch(session_id) != draft_epoch):
                    return
                with host.resolve() as live_context:
                    if self._current_signature(live_context) != signature:
                        raise ValueError("The discovery source changed; discover it again")
                    if (view_signature is not None
                            and discovery_view_key(live_context) != view_signature):
                        raise ValueError("The source view changed; discover it again")
                    callback(live_context)
            except (ValueError, RuntimeError, ReferenceError, OSError) as error:
                self._error = str(error)
                self._retry_after = monotonic() + 60
                self._batch_authorized = False
                self._source_groups.clear()
                self._release_queued_sources()
                logger.warning("Cannot capture focus discovery source: %s", error)
            finally:
                if token == self._capture_token:
                    self._capture_pending = False
                self.app._tag_host_redraw()

        # Queue the RNA/render transaction so Stop and host invalidation can
        # cancel it before capture. wait_run() would execute immediately here
        # because the UI callback is already on the main thread.
        Timer.put(capture)

    def prepare(self, context: bpy.types.Context) -> None:
        if self._closed or self._capture_pending or self._future is not None:
            return
        # A fresh source never inherits the preceding batch's authorization.
        self._batch_authorized = False
        self._queue_capture(context, self._prepare_capture)

    def _prepare_capture(self, context: bpy.types.Context) -> None:
        if self._closed or self._future is not None:
            return
        self._error = ""
        # A new picture starts a new list; the previous markers stay on their objects.
        self._clear_results()
        self._source_count = self._source_index = 0
        self._batch_authorized = False
        self._release_queued_sources()
        self._batch_orientation = None
        self._preview_transform.reset()
        self.controller.cancel()
        self._epoch += 1
        self._directory = self._directory or get_temp_folder(prefix="focus_discovery")
        session = self.app.agent_panel._current_session()
        self._run_session = session.id
        try:
            source = self.app.local_references.discovery_source()
            self._run_selection = self._selection_identity()
            if (self.scope != "selected" or not source.get("path") or not self.app.local_references.visible
                    or self.app.local_references.scene_picking):
                groups = discovery_source_groups(context, self.scope)
                if not groups:
                    raise ValueError("Select a model or board to discover its parts")
                self._run_attachment = False
                self._run_objects = int(self._ready.get("count", 1)) if self.scope == "group" else len(groups)
                self._scan_objects = tuple(groups[0])
                self._source_groups = list(groups[1:])
                self._source_count, self._source_index = len(groups), 1
                # Freeze later video frames before a potentially slow first
                # model capture, retaining the user's click-time evidence.
                self._queued_frozen_sources = freeze_queued_video_sources(context, groups[1:], self._directory)
                source = capture_discovery_source(context, self._directory, source_objects=groups[0], scope=self.scope)
                self._batch_orientation = source["metadata"].get("view", {}).get("view_matrix")
                source["session_id"] = session.id
                self._run_subject = self._ready.get("name") or source.get("source_name", "")
            else:
                source = deepcopy(source)
                self._source_count = self._source_index = 1
                self._run_attachment, self._run_objects, self._scan_objects = True, 1, ()
                self._run_subject = self._ready.get("name") or Path(source["path"]).stem
            source.setdefault("session_id", session.id)
            source["file_id"] = document_id(create=True)
            self._source = source
            self._signature = self._current_signature(context)
            self._release_video()
            self._video_lease = source.get("video_preview_path", "")
            if self._video_lease and not video_preview_ready(self._video_lease):
                self._stable_since = monotonic()
                return
            self._submit_preview()
        except Exception as error:
            self._error = str(error)
            self._retry_after = monotonic() + 60
            self._release_video()
            self._release_queued_sources()
            logger.exception("Cannot prepare focus discovery source")

    def _submit_preview(self) -> None:
        self._future_epoch = self._epoch
        self._future_source = deepcopy(self._source)
        revision = source_file_revision(self._source["path"])
        self._future = self._worker.submit(prepare_source_preview, self._source["path"], self._directory,
                                           expected_revision=revision)

    def _prepared(self) -> None:
        future, self._future = self._future, None
        try:
            preview = future.result()
            if self._closed or self._future_epoch != self._epoch:
                return
            self._source = self._future_source
            metadata = self._source["metadata"]
            revision = metadata.get("source_revision") or preview.source_revision
            objects = sorted(metadata.get("discovery", {}).get("sources", {}))
            object_key = hashlib.sha256(json.dumps(objects).encode()).hexdigest() if objects else ""
            source_id = (metadata.get("source_object_id") or metadata.get("source_asset_id")
                         or object_key or metadata.get("parent_attachment_id")
                         or hashlib.sha256(str(Path(self._source["path"]).resolve()).encode()).hexdigest())
            view_key = self._source.get("view_key") or json.dumps(
                [metadata.get("view", {}), metadata.get("video_frame", -1)], sort_keys=True)
            self._preview = preview
            self._request = DiscoveryRequest(uuid4().hex, self._source["session_id"],
                self._source["file_id"], source_id, revision, preview.path,
                metadata.get("source_kind", "image"), view_key)
            self._source_pages.append((self._request, deepcopy(self._source), preview))
            self._request_origins[self._request.id] = (self._request.session_id,
                self.app.agent_panel.focus_draft_epoch(self._request.session_id),
                self._insert_results())
            self.controller.observe(self._request, busy=True)
            if self._batch_authorized:
                binding = self.app.local_references.recognition.status(self._request.session_id)
                if binding.binding_id != self._batch_binding:
                    self._abort_run("The recognition model or account changed")
                else:
                    self._request_origins[self._request.id] = self._batch_origin
                    self.authorize(automatic=False)
            elif self._start_when_ready:
                self._start_when_ready = False
                self.request_discovery(more=self._more_pending, automatic=self._pending_automatic)
        except Exception as error:
            self._error = str(error)
            self._retry_after = monotonic() + 60
            logger.exception("Cannot freeze focus discovery image")
        finally:
            self._release_video()
            self.app._tag_host_redraw()

    def _busy(self, context: bpy.types.Context) -> bool:
        if self.app.asset_drag.payload is not None or monotonic() - self._navigation_at < 1.5:
            return True
        if context.screen.is_animation_playing:
            return True
        obj = context.object
        return bool(obj is not None and self.app.scene_video_player.state_for(obj)["playing"])

    def tick(self, context: bpy.types.Context) -> None:
        if self._closed:
            return
        if self._continuation_action is not None:
            # Scene mode does not draw the Agent panel that normally polls
            # continuations. This entry owns progress until it is dismissed.
            self.app.agent_panel._history_composer().poll()
            return
        if self._capture_pending:
            return
        now = monotonic()
        if now < self._next_observe:
            return
        self._next_observe = now + .3
        if self._reveal_pending and not self.app.local_references.visible:
            self._reveal_pending = False
            self.visible = True
        self._drain_adoptions(context)
        self._sync_candidates()
        grant = self.controller.grant
        if (not self.visible and not self._consented and self._future is None and not self._video_lease
                and (grant is None or not grant.read().valid)):
            # Hidden and idle: kept results wait as they are, with nothing to compare against.
            return
        signature = self._current_signature(context)
        self._live_signature = signature
        background = self.background_active()
        session_changed = bool(self._run_session) and self.app.agent_panel._session_id != self._run_session
        if self._consented and session_changed:
            # A run belongs to the conversation that started it.
            self.cancel()
        if not self._consented and self._signature and signature != self._signature and (background or session_changed):
            # Discovering while idle follows its source, and a list belongs to its
            # conversation. An explicit run's results otherwise stay and are marked stale.
            self._epoch += 1
            self.controller.cancel()
            self._update_activity()
            self._clear_results()
            self._start_when_ready = self._batch_authorized = False
            self._release_video()
            self._release_queued_sources()
            self._signature = signature if background else ()
            self._run_session = "" if session_changed else self._run_session
            self._stable_since = now
            self._retry_after = 0.0
        has_source = bool(signature[2]) if signature[0] == "attachment" else bool(signature[1])
        if not has_source and background:
            self.controller.end_run()
        if self._future is not None and self._future.done():
            self._prepared()
        if self._video_lease and self._future is None:
            if video_preview_ready(self._video_lease):
                self._submit_preview()
            elif monotonic() - self._stable_since > 30:
                self._error = "Video frame preparation timed out"
                self._retry_after = now + 60
                self._release_video()
        busy = self._busy(context)
        if self._request is not None:
            self.controller.tick(busy=busy)
            self._accept_results()
            self._record_source_state()
            if self._consented:
                self._advance_source(context)
        if self._consented and not self._in_flight():
            self._finish_run()
        self._update_activity()
        if self.visible and not self._consented:
            self._refresh_ready(context)
        if self.visible and now >= self._next_engine:
            self._next_engine = now + .5
            self._refresh_engine()
        enabled = self.app.local_references.recognition.settings.read().discovery_enabled
        grant = self.controller.grant
        if (self._consented or not enabled or grant is None or not grant.read().valid or busy
                or self._future is not None or self._video_lease):
            self._stable_since = monotonic()
            return
        if (has_source and self._request is None and now >= self._retry_after
                and now - self._stable_since >= 1.5):
            self.prepare(context)

    def _record_source_state(self) -> None:
        """Remember how each source's request ended, for group headings and retries."""
        state = self.controller.read()
        request = self._request
        if (request is None or self._pending_authorization or state.state in {"idle", "waiting"}
                or (state.request_id and state.request_id != request.id)):
            return
        self._source_states[request.source_id] = (state.state, state.reason)

    def _abort_run(self, reason: str) -> None:
        """The remaining sources cannot be asked; the run ends with this reason."""
        self._run_error = self._error = reason
        self._source_groups.clear()
        self._more_pages.clear()
        self._batch_authorized = False
        self._release_queued_sources()

    def _finish_run(self) -> None:
        """Every requested source answered, or the run could not continue: report it once."""
        state = self.controller.read()
        self._consented = False
        self._start_when_ready = False
        self._results_shown = True
        self._run_finished_at = time()
        if self.visible:
            # The user is looking at the results; the island has nothing unread to report.
            self._acknowledged.add(self._run_id)
        if self.controller.grant is not None:
            # An unused single-request grant must not outlive its run.
            self.controller.grant.invalidate()
        if not self._run_error:
            failures = [reason for request, _source, _preview in self._source_pages
                        for value, reason in (self._source_states.get(request.source_id, ("", "")),)
                        if value not in {"", "succeeded"}]
            if self._error:
                self._run_error = self._error
            elif not self._source_pages:
                self._run_error = "Discovery could not start; try again"
            elif self._run_kind != "more" and len(failures) == len(self._source_pages):
                self._run_error = failures[-1] or "Discovery failed"
            elif self._run_kind == "more" and state.state not in {"succeeded", ""} and not self._run_candidate_ids:
                self._run_error = state.reason or "Discovery failed"
        self._update_activity()
        if not self.visible:
            found = len(self._run_candidate_ids)
            if self._run_error and not found:
                text = _T("Discovery did not finish")
            else:
                text = _T("Discovery finished: found {count} parts").format(count=found)
            self.app.bubble_logger.push_action_message(text, _T("Show results"), lambda: self.open(reveal=True))
        self.app._tag_host_redraw()

    def _update_activity(self) -> None:
        """The activity island's entry: one per explicit run, or one per idle request."""
        if self._run_id:
            self._update_run_activity()
            return
        state = self.controller.read()
        if not state.request_id or state.state in {"idle", "waiting"}:
            return
        if self._activity is None or self._activity.target_id != state.request_id:
            self._activity_created = time()
        status = {"queued": "pending", "succeeded": "completed", "unavailable": "error", "authorization": "waiting_for_user",
                  "ignored": "cancelled"}.get(state.state, state.state)
        finished = (self._activity.finished_at if self._activity and self._activity.target_id == state.request_id
                    and self._activity.terminal else time()) if status in {"completed", "failed", "error", "cancelled"} else 0.
        self._activity = Activity("focus_discovery:" + state.request_id, "focus_discovery", "Auto-discover parts",
            status, state.reason or ("Discovery cancelled" if status == "cancelled" else
                                    "Discovery results are ready" if state.candidates
                                    else "Discovering while idle"),
            created_at=self._activity_created, finished_at=finished, revision=state.request_id,
            target_id=state.request_id, can_cancel=status in {"pending", "running"},
            result_ready=bool(state.candidates), acknowledged=state.request_id in self._acknowledged,
            media_kind="image", thumbnail_path=self._preview.path if self._preview else "")

    def _update_run_activity(self) -> None:
        found = len(self._run_candidate_ids)
        if self._consented:
            status, message = "running", progress_title(self)
        elif self._run_cancelled:
            status, message = "cancelled", "Discovery cancelled"
        elif self._run_error and not found:
            status, message = "failed", self._run_error
        else:
            status, message = "completed", results_summary(self)
        thumbnail = self._preview.path if self._preview else ""
        acknowledged = self._run_id in self._acknowledged
        current = self._activity
        if (current is not None and current.target_id == self._run_id and current.status == status
                and current.message == message and current.thumbnail_path == thumbnail
                and current.acknowledged == acknowledged):
            return
        self._activity = Activity("focus_discovery:" + self._run_id, "focus_discovery", "Auto-discover parts",
            status, message, created_at=self._activity_created,
            finished_at=0. if self._consented else self._run_finished_at, revision=self._run_id,
            target_id=self._run_id, can_cancel=self._consented,
            result_ready=None if self._consented else bool(found), acknowledged=acknowledged,
            media_kind="image", thumbnail_path=thumbnail)

    @property
    def activity(self) -> Activity | None:
        return self._activity

    def acknowledge(self, request_id: str) -> None:
        self._acknowledged.add(request_id)
        self._update_activity()

    def stop(self) -> None:
        """Stop discovering while idle; from the activity island it also cancels an explicit run."""
        if self._consented:
            self.cancel()
            return
        self._cancel_queued_capture()
        for candidate, _origin in self._adoption_queue:
            candidate["adoption_error"] = "Discovery cancelled"
            self._candidate_states[candidate["id"]] = "failed"
        self._adoption_queue.clear()
        self._source_groups.clear()
        self._batch_authorized = False
        self._release_queued_sources()
        self._start_when_ready = False
        self.app.local_references.recognition.settings.update(discovery_enabled=False)
        self.controller.end_run()
        self._update_activity()

    def request_discovery(self, *, more: bool = False, automatic: bool = False) -> None:
        """Request the current frozen source, preparing it first; the caller's click was the consent."""
        if not self.app.agent_panel.service.session_matches_current_project(self.app.agent_panel._session_id):
            if not automatic:
                self.require_current_session(lambda: self.request_discovery(more=more))
            return
        self._more_pending, self._pending_automatic = more, automatic
        if self._request is None:
            self._start_when_ready = True
            if self._future is None:
                self.prepare(self.app.context)
            return
        self.confirm_discovery()

    def confirm_discovery(self) -> None:
        if not self.app.agent_panel.service.session_matches_current_project(self.app.agent_panel._session_id):
            return
        if self._request is None:
            return
        request = self._request
        # A new explicit request may discover a removed part again. Background
        # continuations retain the source-scoped interaction tombstones.
        if not self._pending_automatic:
            self._suppressed_candidates.pop(self._signature, None)
        excluded = ()
        if self._more_pending:
            # Find more skips what this picture already gave, not other objects' parts; a part
            # named without a box is skipped anywhere in the picture.
            excluded = tuple((item["label"], tuple(normalize_rect(item.get("rect")) or (0.0, 0.0, 1.0, 1.0)))
                             for item in self._candidates
                             if item.get("discovery_source_id", request.source_id) == request.source_id)
        self._request = replace(request, id=uuid4().hex, excluded_targets=excluded)
        panel = self.app.agent_panel
        self._request_origins[self._request.id] = (request.session_id, panel.focus_draft_epoch(request.session_id),
                                                   self._insert_results())
        self._batch_origin = self._request_origins[self._request.id]
        if self._source_groups and not self._pending_automatic:
            self._batch_authorized = True
            self._batch_binding = self.app.local_references.recognition.status(request.session_id).binding_id
        self._error = ""
        self.authorize(automatic=self._pending_automatic)

    def _advance_source(self, context: bpy.types.Context) -> None:
        """Move an explicit run to its next source once the current one has answered."""
        if (not (self._source_groups or self._more_pages) or self._pending_authorization or self._adoption_queue
                or self._future is not None or self._video_lease or self._capture_pending):
            return
        state = self.controller.read()
        if state.state in {"waiting", "queued", "running"}:
            return
        if state.state not in {"succeeded", "failed"}:
            # The model or account is unavailable: later sources would fail the same way.
            self._abort_run(state.reason or "Discovery failed")
            return
        if self._more_pages:
            self._run_page(self._more_pages.pop(0), more=True)
        elif self._batch_authorized:
            self._queue_capture(context, self._capture_next_source)

    def _capture_next_source(self, context: bpy.types.Context) -> None:
        sources = self._source_groups.pop(0)
        self._source_index += 1
        self._scan_objects = tuple(sources)
        session_id = self._request.session_id if self._request is not None else self._run_session
        self.controller.cancel()
        self._request = None
        try:
            key = tuple(int(obj.session_uid) for obj in sources)
            source = self._queued_frozen_sources.pop(key, None)
            if source is None:
                source = capture_discovery_source(context, self._directory, source_objects=sources,
                                                   scope=self.scope, orientation=self._batch_orientation)
            source.update(session_id=session_id, file_id=document_id(create=True))
            # The run's signature stays the selection Start froze; only the picture changes.
            self._source = source
            self._release_video()
            self._video_lease = source.get("video_preview_path", "")
            self._stable_since = monotonic()
            if not self._video_lease or video_preview_ready(self._video_lease):
                self._submit_preview()
        except (ValueError, RuntimeError, ReferenceError, OSError) as error:
            self._abort_run(str(error))

    def _accept_results(self) -> None:
        state = self.controller.read()
        if state.state != "succeeded" or not state.request_id or state.request_id in self._processed_request_ids:
            return
        self._processed_request_ids.add(state.request_id)
        if len(self._processed_request_ids) > 128:
            self._processed_request_ids = {state.request_id}
        request = self._request
        if request is None or request.id != state.request_id:
            return
        origin = self._request_origins.get(request.id)
        if origin is None:
            # Missing origin cannot authorize inserting into a newer draft.
            origin = (request.session_id, -1, False)
        for raw in state.candidates:
            raw = dict(raw, discovery_source_id=request.source_id)
            if any(candidate_matches(raw, removed) for removed in self._suppressed_candidates.get(self._signature, ())):
                continue
            if any(old.get("discovery_source_id", request.source_id) == request.source_id
                   and candidate_matches(raw, old) for old in self._candidates):
                continue
            candidate = deepcopy(raw)
            candidate["id"] = request.id[:12] + ":" + candidate["id"]
            candidate["semantic_label"] = candidate["label"]
            candidate["discovery_source_id"] = request.source_id
            self._candidate_sources[candidate["id"]] = (request, deepcopy(self._source), self._preview)
            self._candidates.append(candidate)
            self._candidate_origins[candidate["id"]] = origin
            if self._consented:
                self._run_candidate_ids.add(candidate["id"])
            if normalize_rect(candidate.get("rect")):
                self._adoption_queue.append((candidate, origin))
                self._candidate_states[candidate["id"]] = "queued"
            else:
                self._candidate_states[candidate["id"]] = "unlocated"

    def _drain_adoptions(self, context: bpy.types.Context) -> None:
        if not self._adoption_queue:
            return
        # Admission is independent from the composer count; submit a bounded
        # number per tick and leave the remaining results visible and queued.
        captures = self.app.local_references.captures
        if len(captures.jobs) >= 14:
            return
        for _index in range(min(2, len(self._adoption_queue))):
            candidate, origin = self._adoption_queue.pop(0)
            self._adopt_now(context, candidate, origin)

    def _adopt_now(self, context: bpy.types.Context, candidate: dict, origin: tuple[str, int, bool]) -> None:
        request, source_data, preview = self._candidate_sources.get(candidate["id"],
            (self._request, self._source, self._preview))
        if any(candidate_matches(candidate, removed) for removed in self._suppressed_candidates.get(self._signature, ())):
            return
        if request is None or preview is None:
            return
        rect = normalize_rect(candidate.get("rect"))
        if rect is None:
            return
        point = ((rect[0]+rect[2])*.5, (rect[1]+rect[3])*.5)
        try:
            source = deepcopy(source_data["metadata"])
            metadata = adopt_discovery_candidate(context, source, point, rect) if source.get("discovery") else source
            metadata = new_discovery_reference(metadata, verified_scene=bool(source.get("discovery")))
            metadata.update(id=uuid4().hex, label=candidate["label"], label_origin="auto",
                            target_candidate=dict(candidate, source="vision", scope="candidate"))
            panel = self.app.agent_panel
            current_draft = panel.focus_draft_epoch(origin[0]) == origin[1]
            previous_attachments = {item.id for item in panel._composer_reference_items(origin[0])} if current_draft else set()
            owner = self.app.asset_focus._owner(metadata, origin[0], "")
            existing = next((record for record in self.app.asset_focus.snapshot
                             if record.owner == owner and same_discovered_focus(metadata, record.metadata)), None)
            if existing is not None:
                resolved = self.app.asset_focus.get(existing.id)
                if resolved is not None:
                    if origin[2] and current_draft:
                        if not self.app.local_references.reuse_focus(resolved.reference(), origin[0], expected_epoch=origin[1]):
                            candidate["adoption_error"] = "Could not prepare this marker"
                            return
                    attachment = next((item for item in panel._composer_reference_items(origin[0])
                                       if item.local_reference.get("focus_id") == existing.id), None) if current_draft and origin[2] else None
                    handle = CaptureHandle(attachment.id if attachment else "", origin[0], origin[1],
                                           existing_focus_id=existing.id)
                    self._candidate_handles[candidate["id"]] = handle
                    if attachment and attachment.id not in previous_attachments:
                        self._created_attachment_candidates.add(candidate["id"])
                    candidate["label"] = resolved.metadata.get("label") or candidate["label"]
                    return
            handle = self.app.local_references.capture_frozen_job(preview.path, metadata,
                point=point, rect=rect, label=candidate["label"], session_id=origin[0],
                draft_epoch=origin[1], attach_to_draft=origin[2])
            if handle is None:
                candidate["adoption_error"] = "Could not prepare this marker"
                self._candidate_states[candidate["id"]] = "failed"
                return
            self._candidate_handles[candidate["id"]] = handle
            if handle.job is not None:
                self._created_focus_candidates.add(candidate["id"])
            if current_draft and origin[2] and handle.capture_id not in previous_attachments:
                self._created_attachment_candidates.add(candidate["id"])
        except (ValueError, RuntimeError, OSError) as error:
            candidate["adoption_error"] = str(error)
            self._candidate_states[candidate["id"]] = "failed"
            logger.exception("Cannot adopt a discovered focus")

    def candidate_state(self, identifier: str) -> str:
        return self._candidate_states.get(identifier, "ready")

    def retry_candidate(self, identifier: str) -> None:
        candidate = next((item for item in self._candidates if item["id"] == identifier), None)
        origin = self._candidate_origins.get(identifier)
        if candidate is None or origin is None:
            return
        handle = self._candidate_handles.get(identifier)
        if handle and handle.job is not None and handle.job.placeholder.state == "failed":
            retried = self.app.local_references.retry_capture(handle.capture_id, handle.session_id)
            if retried is not None:
                self._candidate_handles[identifier] = retried
                self._candidate_states[identifier] = "preparing"
                candidate.pop("adoption_error", None)
            return
        if not normalize_rect(candidate.get("rect")):
            return
        candidate.pop("adoption_error", None)
        self._candidate_states[identifier] = "queued"
        if not any(item["id"] == identifier for item, _origin in self._adoption_queue):
            self._adoption_queue.append((candidate, origin))

    def _sync_candidates(self) -> None:
        if not self._candidate_handles and not self._adoption_queue:
            return
        records = {record.id: record for record in self.app.asset_focus.snapshot}
        queued = {candidate["id"] for candidate, _origin in self._adoption_queue}
        for candidate in self._candidates:
            key = candidate["id"]
            handle = self._candidate_handles.get(key)
            record = records.get(handle.focus_id) if handle and handle.focus_id else None
            state = "queued" if key in queued else "preparing" if handle else "ready"
            if record is not None:
                state = record.metadata.get("focus_state", "ready")
                candidate["label"] = record.metadata.get("label") or candidate["label"]
                if state == "ready" and "thumb_path" not in candidate and not normalize_rect(candidate.get("rect")):
                    # Without a box on the frozen picture, the row shows the marker's own evidence.
                    resolved = self.app.asset_focus.get(record.id)
                    paths = (resolved.metadata.get(key, "") for key in ("crop_path", "preview_path")) if resolved else ()
                    candidate["thumb_path"] = next((path for path in paths if path and Path(path).is_file()), "")
            if handle and handle.job is not None and handle.job.placeholder.state == "failed":
                state = "failed"
            if candidate.get("adoption_error"):
                state = "failed"
            elif handle is None and not normalize_rect(candidate.get("rect")):
                state = "unlocated"
            self._candidate_states[key] = state

    def hover_candidate(self, identifier: str) -> None:
        self._hovered_candidate = identifier
        handle = self._candidate_handles.get(identifier)
        if handle and handle.focus_id:
            self.app.asset_focus.highlight(handle.focus_id)

    def select_candidate(self, identifier: str, modifier: str = "") -> None:
        """Row click: select the part's marker on the object and its box in the viewer.

        Ctrl adds or removes the row from the rows dragged together; Shift selects
        the rows between the last clicked one and this one.
        """
        order = [candidate["id"] for candidate in self._candidates]
        if identifier not in order:
            return
        anchor = self._selected_candidate
        if modifier == "ctrl":
            if identifier in self._selected_rows:
                self._selected_rows.remove(identifier)
                return
            self._selected_rows.append(identifier)
        elif modifier == "shift" and anchor in order:
            first, last = sorted((order.index(anchor), order.index(identifier)))
            self._selected_rows = list(dict.fromkeys((*self._selected_rows, *order[first:last + 1])))
        else:
            self._selected_rows = [identifier]
        self._selected_candidate = identifier
        source = self._candidate_sources.get(identifier)
        if source is not None:
            self._display_page = next((index for index, page in enumerate(self._source_pages)
                                       if page[0].source_id == source[0].source_id), -1)
            self._preview_transform.reset()
        handle = self._candidate_handles.get(identifier)
        if handle and handle.focus_id:
            # The row and its marker light up together; a ring shows where it is.
            self.app.asset_focus.select_focus(handle.focus_id)
            self.app.asset_focus_overlay.pulse(handle.focus_id)

    def locate_candidate(self, identifier: str) -> None:
        handle = self._candidate_handles.get(identifier)
        if handle and handle.focus_id:
            self.app.asset_focus.request("locate", handle.focus_id)

    def _suppress_candidate(self, candidate: dict) -> None:
        removed = self._suppressed_candidates.setdefault(self._signature, [])
        if not any(candidate_matches(candidate, old) for old in removed):
            removed.append(deepcopy(candidate))
        if len(self._suppressed_candidates) > 128:
            self._suppressed_candidates.pop(next(iter(self._suppressed_candidates)))

    def _discard_candidate(self, identifier: str) -> None:
        self._candidates[:] = [item for item in self._candidates if item["id"] != identifier]
        self._adoption_queue[:] = [item for item in self._adoption_queue if item[0]["id"] != identifier]
        self._candidate_handles.pop(identifier, None)
        self._candidate_origins.pop(identifier, None)
        self._candidate_states.pop(identifier, None)
        self._created_focus_candidates.discard(identifier)
        self._created_attachment_candidates.discard(identifier)
        self._run_candidate_ids.discard(identifier)
        if self._selected_candidate == identifier:
            self._selected_candidate = ""
        if identifier in self._selected_rows:
            self._selected_rows.remove(identifier)
        if self._hovered_candidate == identifier:
            self._hovered_candidate = ""

    def _same_discovery_source(self, metadata: dict) -> bool:
        """Deletion tombstones belong to frozen content, not an object name."""
        source = self._source.get("metadata", {})
        discovery, current_discovery = metadata.get("discovery", {}), source.get("discovery", {})
        same_identity = any(metadata.get(field) and metadata.get(field) == source.get(field)
                            for field in ("source_object_id", "source_asset_id", "parent_attachment_id"))
        same_identity = same_identity or bool(metadata.get("source_object_id") in current_discovery.get("sources", {}))
        if not same_identity:
            return False
        for field in ("source_file_id", "source_scene_id", "source_kind", "source_path",
                      "source_file_revision", "image_id", "video_frame", "video_time"):
            if metadata.get(field) != source.get(field):
                return False
        if discovery or current_discovery:
            # Model adoption replaces source_revision with the hit mesh hash;
            # the discovery record retains the original frozen view identity.
            return bool(discovery.get("view_key") and discovery.get("view_key") == current_discovery.get("view_key")
                        and discovery.get("sources") == current_discovery.get("sources"))
        return metadata.get("source_revision") == source.get("source_revision")

    def _focus_changed(self, action: str, focus_id: str, metadata: dict) -> None:
        """Keep saved result cards in sync without resolving evidence in draw."""
        if self._closed or action not in {"deleted", "undo", "redo"}:
            return
        exists = any(record.id == focus_id for record in self.app.asset_focus.snapshot)
        if not exists:
            removed = []
            for candidate in tuple(self._candidates):
                key = candidate["id"]
                handle = self._candidate_handles.get(key)
                if handle is None or handle.focus_id != focus_id:
                    continue
                self._suppress_candidate(candidate)
                removed.append((self._signature, deepcopy(candidate), handle, self._candidate_origins.get(key),
                                key in self._created_focus_candidates, key in self._created_attachment_candidates))
                self._discard_candidate(key)
            if removed:
                self._deleted_candidates[focus_id] = removed
            candidate = metadata.get("target_candidate")
            if candidate and self._same_discovery_source(metadata):
                self._suppress_candidate(candidate)
                # An already accepted result may still be waiting for a capture
                # slot and have no handle. Remove it now, not just future results.
                for pending in tuple(self._candidates):
                    if (pending["id"] not in self._candidate_handles
                            and candidate_matches(pending, candidate)):
                        self._discard_candidate(pending["id"])
        elif focus_id in self._deleted_candidates:
            for signature, candidate, handle, origin, created_focus, created_attachment in self._deleted_candidates.pop(focus_id):
                if (signature != self._signature or origin is None or self._request is None
                        or origin[0] != self._request.session_id or self.running):
                    continue
                self._results_shown = True
                self._candidates.append(candidate)
                key = candidate["id"]
                self._candidate_handles[key] = CaptureHandle(handle.capture_id, handle.session_id,
                    handle.draft_epoch, existing_focus_id=focus_id)
                self._candidate_origins[key] = origin
                if created_focus:
                    self._created_focus_candidates.add(key)
                if created_attachment:
                    self._created_attachment_candidates.add(key)
            self._sync_candidates()

    def delete_candidate(self, identifier: str) -> None:
        """X deletes the durable focus, including a focus reused by this batch."""
        candidate = next((item for item in self._candidates if item["id"] == identifier), None)
        if candidate is None:
            return
        self._suppress_candidate(candidate)
        handle = self._candidate_handles.get(identifier)
        if handle is not None and handle.focus_id:
            # Keep the handle until the deletion callback for undo restoration.
            self.app.asset_focus.request("delete", handle.focus_id)
        else:
            if handle is not None:
                self.app.schedule_action(lambda _context: self.app.local_references.cancel_capture(handle.capture_id))
            self._discard_candidate(identifier)

    def undo_all(self) -> None:
        """Take back the whole list: markers discovery created and the chat references it added.

        Markers that existed before discovery stay. One toast restores everything.
        """
        if self.running or not self._candidates:
            return
        signature, count = self._signature, len(self._candidates)
        created = {key: handle for key, handle in self._candidate_handles.items()
                   if key in self._created_focus_candidates and handle.focus_id}
        # Rows without a marker of their own come back from this list, not from the focus store.
        kept = [(deepcopy(candidate), self._candidate_handles.get(candidate["id"]),
                 self._candidate_origins.get(candidate["id"]), candidate["id"] in self._created_attachment_candidates,
                 self._candidate_sources.get(candidate["id"]))
                for candidate in self._candidates if candidate["id"] not in created]
        self._adoption_queue.clear()
        self._results_shown = False
        self.panel_state.row_menu_key = self.panel_state.renaming_key = ""

        def apply(_context: bpy.types.Context) -> None:
            panel = self.app.agent_panel
            for candidate, handle, _origin, created_attachment, _source in kept:
                if handle is not None and handle.job is not None:
                    self.app.local_references.cancel_capture(handle.capture_id)
                elif (handle is not None and created_attachment
                        and panel.focus_draft_epoch(handle.session_id) == handle.draft_epoch):
                    panel.remove_capture(handle.capture_id, handle.session_id)
                self._discard_candidate(candidate["id"])
            # Deleting a marker also takes its references out of the draft; undo puts both back.
            token = self.app.asset_focus.delete_many(tuple(handle.focus_id for handle in created.values()))
            self.app.bubble_logger.push_action_message(
                _T("Undid {count} discovered parts").format(count=count), _T("Restore"),
                lambda: self._restore_all(token, signature, kept))
        self.app.schedule_action(apply)

    def _restore_all(self, token: str, signature: tuple,
                     kept: list[tuple[dict, CaptureHandle | None, tuple[str, int, bool] | None, bool, tuple | None]]) -> None:
        """The undo toast: deleted markers come back with their rows; other rows rejoin the list."""
        self.app.asset_focus.restore_deleted_batch(token)
        if self.running or signature != self._signature:
            return
        self._results_shown = True
        panel = self.app.agent_panel
        for candidate, handle, origin, created_attachment, source in kept:
            key = candidate["id"]
            if any(item["id"] == key for item in self._candidates):
                continue
            self._candidates.append(candidate)
            if origin is not None:
                self._candidate_origins[key] = origin
            if source is not None:
                self._candidate_sources[key] = source
            if handle is not None and handle.focus_id:
                self._candidate_handles[key] = CaptureHandle(handle.capture_id, handle.session_id, handle.draft_epoch,
                                                             existing_focus_id=handle.focus_id)
                record = self.app.asset_focus.get(handle.focus_id)
                if (created_attachment and record is not None
                        and panel.focus_draft_epoch(handle.session_id) == handle.draft_epoch):
                    self.app.local_references.reuse_focus(record.reference(), handle.session_id, focus_input=False)
                    self._created_attachment_candidates.add(key)
            elif origin is not None and normalize_rect(candidate.get("rect")):
                candidate.pop("adoption_error", None)
                self._adoption_queue.append((candidate, origin))
        self._sync_candidates()

    def authorize(self, *, automatic: bool) -> None:
        request = self._request
        if request is None:
            return
        if request.id not in self._request_origins:
            self._request_origins[request.id] = (request.session_id,
                self.app.agent_panel.focus_draft_epoch(request.session_id), self._insert_results())
        if not automatic:
            self._pending_authorization = request.id
        token, epoch = self._capture_token, self._epoch
        def apply(_context: bpy.types.Context) -> None:
            if self._pending_authorization == request.id:
                self._pending_authorization = ""
            if (self._request is not request or self._closed
                    or token != self._capture_token or epoch != self._epoch):
                return
            binding = self.app.local_references.recognition.status(request.session_id)
            if not binding.ready:
                self._error = binding.reason
                if self._consented:
                    self._run_error = binding.reason
                return
            grant = DiscoveryGrant(file_id=request.file_id, source_ids=(request.source_id,),
                binding_id=binding.binding_id, max_requests=5 if automatic else 1, allow_unknown_cost=True)
            if automatic:
                self.app.local_references.recognition.settings.update(discovery_enabled=True)
                self.controller.authorize(grant)
                self.controller.resume()
                self.controller.observe(request, busy=True)
            else:
                self.controller.resume()
                # This is a new explicit, authorized user request. Automatic
                # discovery still obeys the controller's no-repeat cache.
                self.controller.request_now(request, grant, force=True)
            self._update_activity()
        self.app.schedule_action(apply)

    def draw(self) -> None:
        if (self._continuation_action is not None
                and self._continuation_origin != (self.app.agent_panel.service.project_snapshot(),
                                                  self.app.agent_panel._session_id)):
            self.close()
        draw_discovery(self)

    def shutdown(self) -> None:
        self._closed = True
        self.invalidate()
        self.close()
        self._worker.shutdown(wait=False, cancel_futures=True)
