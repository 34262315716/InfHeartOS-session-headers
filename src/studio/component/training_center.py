"""Host-owned offline lessons; scene and file mutations run on modal TIMER."""
from __future__ import annotations

import json
import os
import shutil
from hashlib import sha256
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Callable, Literal
from uuid import uuid4

import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector

from ...i18n import _T
from ...logger import logger
from ...ops.image_edit_mode import _selected_material_image_binding, _target_identity
from ..assets.paths import app_data_dir
from ..agent import project_context
from ..gui.panel_header import PanelHeaderState
from ..image_edit.document import ImageDocument, ImageTarget
from ..image_edit.document_elements import DocumentElements
from ..image_edit.editor_ui import ImageEditModeUI
from ..image_edit.pixel_tool_state import PixelToolTransaction
from ..training.catalog import FIRST_CANVAS, TrainingStep
from ..training.canvas_progress import CanvasProgressAdapter
from ..training.canvas_course import canvas_replay_step
from ..training.practice import PracticeVisit, enter_practice, leave_practice
from ..training.progress import TrainingProgressStore
from .training_center_view import draw_training_invitation_hint
from .training_journey import JourneyController

if TYPE_CHECKING:
    from ..panels.app import AIStudio


_INVITED = "_infheartos_training_invited"
_OWNER = "_infheartos_training_owner"
_EDITOR_STEPS = frozenset(("change", "undo", "redo", "export", "save", "apply"))
_EVENTS = {"edit": "change", "undo": "undo", "redo": "redo", "export_png": "export",
           "save_project": "save", "apply_target": "apply"}
_TARGETS = {"undo": ("toolbar:undo",), "redo": ("toolbar:redo",),
            # Export and save live in the File menu: point at the item once it is open, else at the menu.
            "export": ("action:export_png", "action:file"), "save": ("action:save", "action:file"),
            "apply": ("action:apply_target", "action:apply")}
_SHUTDOWN_POLL_INTERVAL = 0.05
_SHUTDOWN_MAX_POLLS = 80
_EDITOR_SWITCH_TIMEOUT = 5.0


class TrainingCenterUI:
    """One reversible practice visit with an isolated image-edit draft."""

    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self._header_state = PanelHeaderState()
        self._coach_header_state = PanelHeaderState()
        self.directory = app_data_dir() / "training"
        self.store = TrainingProgressStore(self.directory)
        self._legacy_store = self.store
        self._legacy_directory = self.directory
        self._canvas_adapter: CanvasProgressAdapter | None = None
        progress = self.store.load()
        namespace = bpy.app.driver_namespace
        should_invite = progress.should_invite and not namespace.get(_INVITED, False)
        self.visible = False
        self._invitation_seen_queued = False
        self.invitation = should_invite
        self._customization_invitation_pending = False
        self.invitation_hint_visible = should_invite
        self.invitation_hint_rect: tuple[float, float, float, float] | None = None
        self.invitation_hint_controls: dict[str, tuple[float, float, float, float]] = {}
        self.visit: PracticeVisit | None = None
        self.editor: ImageEditModeUI | None = None
        self._previous_editor: ImageEditModeUI | None = None
        self._previous_scene_mode = False
        self._sequence = 0
        self._poll_queued = False
        self._next_poll = 0.0
        self._editor_state: Literal["idle", "opening", "ready", "failed", "closing"] = "idle"
        self._editor_deadline = 0.0
        self._editor_epoch = project_context.snapshot()[0]
        self.action_blocker: tuple[str, str, bool] | None = None
        self.blocked_action_message = ""
        self._blocker_since = 0.0
        self._blocker_error = ""
        self._cancel_blocker: tuple[str, str, bool] | None = None
        self._cancel_blocker_epoch = 0
        self._cancel_blocker_visit: PracticeVisit | None = None
        self._cancel_blocker_attempt = ""
        self._exit_pending = False
        self._closed = False
        self._shutdown_pending = False
        self._shutdown_finalized = False
        self._shutdown_on_ready: Callable[[], None] | None = None
        self._shutdown_timer_registered = False
        self._shutdown_poll_attempts = 0
        self._exit_for_file_change = False
        self._fresh_document = False
        self._replay = ""
        self._single_step = ""
        self._resume_path = ""
        self._resume_step = ""
        self._practice_owner = ""
        self._document: ImageDocument | None = None
        self._document_id = ""
        self._last_step = ""
        self._checkpoint_paths: dict[str, str] = {}
        self.export_path = ""
        self.project_path = ""
        self.error = self.store.load_error
        self.notice = ""
        self.help_open = False
        self.feedback = ""
        self.feedback_until = 0.0
        self.window_rect: tuple[float, float, float, float] | None = None
        self.hud_rect: tuple[float, float, float, float] | None = None
        self.control_rects: dict[str, tuple[float, float, float, float]] = {}
        self._center_position: tuple[float, float] | None = None
        self._center_focus_pending = True
        self._coach_focus_target: ImageEditModeUI | None = None
        self._coach_focus_pending = True
        self._hud_position: tuple[float, float] | None = None
        self._search = ""
        self._selected_step = ""
        self._style_theme = None
        self._button_styles = None
        self._read_resume()
        self._legacy_selected = False
        self.journey = JourneyController(self)

    @property
    def running(self) -> bool:
        return self.legacy_running or self.journey.running

    @property
    def legacy_running(self) -> bool:
        return self.visit is not None or self._previous_editor is not None

    @property
    def step(self) -> TrainingStep | None:
        return self.store.current_step()

    def show(self) -> None:
        if self._closed:
            return
        if self.legacy_running:
            self.pause()
            return
        self.dismiss_invitation_hint()
        self.store.load()
        self.error = self.store.load_error
        self._resume_path = self._resume_step = self._practice_owner = ""
        self._checkpoint_paths.clear()
        self.export_path = self.project_path = ""
        self._read_resume()
        self.visible = True
        self._center_focus_pending = True
        self.app.welcome_hub.dismiss()
        self._legacy_selected = False
        self.journey.show()

    def suspend_customization_invitation(self) -> None:
        """Hold an untouched first-use invitation while customization owns the UI.

        This is deliberately presentation-only: entering customization is not a
        visit to training, and must not consume either its disk or session marker.
        """
        if (self._closed or self.running or not self.invitation
                or not self.store.read().should_invite):
            return
        self.visible = False
        self._customization_invitation_pending = True
        self.invitation_hint_visible = False
        self.invitation_hint_rect = None
        self.invitation_hint_controls.clear()

    def offer_after_customization(self) -> None:
        """Offer training beside the workbench, never in front of it."""
        if (self._closed or self.running or not self._customization_invitation_pending
                or not self.store.read().should_invite):
            self._customization_invitation_pending = False
            return
        self._customization_invitation_pending = False
        self.visible = False
        self.invitation_hint_visible = True

    def dismiss_invitation_hint(self) -> None:
        """Hide this offer for now without marking a lesson seen or skipped."""
        self._customization_invitation_pending = False
        self.invitation_hint_visible = False
        self.invitation_hint_rect = None
        self.invitation_hint_controls.clear()

    def open_training_from_hint(self) -> None:
        if not self.invitation_hint_visible:
            return
        self.dismiss_invitation_hint()
        self._request(self.show)

    def begin_frame(self) -> None:
        self.journey.begin_frame()
        self.invitation_hint_rect = None
        self.invitation_hint_controls.clear()

    def draw_invitation_hint(self) -> None:
        """Called only alongside a settled, interactive normal workbench."""
        if (self._closed or not self.invitation_hint_visible or self.visible
                or self.running or self.app.welcome_hub.visible):
            return
        draw_training_invitation_hint(self)

    def toggle(self) -> None:
        if self.visible:
            self.dismiss()
        else:
            self.show()

    def toggle_help(self) -> None:
        self.help_open = not self.help_open

    def set_search(self, query: str) -> None:
        self._search = query

    def select_step(self, step_id: str) -> None:
        self._selected_step = step_id

    def dismiss(self) -> None:
        self.visible = False
        self.journey.visuals.close()

    def skip_invitation(self) -> None:
        if not self.invitation:
            return

        def skip() -> None:
            self._legacy_store.skip_invitation()
            self.invitation = self.visible = False
            bpy.app.driver_namespace[_INVITED] = True

        self._request(skip)

    def invitation_drawn(self) -> None:
        """Persist the offer only after its first visible frame was drawn."""
        if (not self.visible or not self.invitation or self._invitation_seen_queued
                or self._legacy_store.read().invitation != "unseen"):
            return
        self._invitation_seen_queued = True

        def mark_seen() -> None:
            try:
                self._legacy_store.invite_seen()
                bpy.app.driver_namespace[_INVITED] = True
            finally:
                self._invitation_seen_queued = False

        def perform(_context: bpy.types.Context) -> None:
            if self._closed:
                self._invitation_seen_queued = False
                return
            try:
                mark_seen()
            except (OSError, RuntimeError, ValueError, ReferenceError) as error:
                self.error = str(error)
                logger.warning("Training invitation could not be recorded: %s", error)
            self.app._tag_host_redraw()

        self.app.schedule_action(perform)

    def _request(self, action: Callable[[], None]) -> None:
        expected_epoch = project_context.snapshot()[0]
        expected_visit = self.visit
        def perform(_context: bpy.types.Context) -> None:
            if (self._closed or expected_epoch != project_context.snapshot()[0]
                    or expected_visit is not None and self.visit is not expected_visit):
                return
            try:
                action()
            except (OSError, RuntimeError, ValueError, ReferenceError) as error:
                self.record_error(str(error))
                logger.warning("Training action failed: %s", error)
            self.app._tag_host_redraw()
        self.app.schedule_action(perform)

    def record_error(self, message: str) -> None:
        """Keep one error owner for both the image host and shared coach."""
        self.error = message
        self.journey.error = message

    def clear_error(self) -> None:
        self.record_error("")

    def report_editor_error(self, message: str) -> None:
        """Keep the draft owned while releasing a failed editor's exclusive input."""
        self.record_error(message)
        if self.editor is None:
            return
        self._editor_state = "failed"
        self._editor_deadline = 0.0
        self.editor.suspend_training()
        self.app.release_keyboard_focus()
        self.app.reset_pointer_input()
        self.app._tag_host_redraw()

    def tick_editor_transition(self) -> None:
        """Read transition health even when the normal mutation queue is blocked."""
        self._tick_action_blocker()
        editor = self.editor
        if editor is None or self._closed or self._editor_epoch != project_context.snapshot()[0]:
            return
        if self._editor_state == "opening":
            if editor._fullscreen.error:
                self.report_editor_error(editor._fullscreen.error)
            elif editor.training_ready(self._document_id):
                self._editor_state = "ready"
                self._editor_deadline = 0.0
                self.clear_error()
            elif monotonic() >= self._editor_deadline:
                self.report_editor_error("The image editor was not ready within 5 seconds. Retry, restore this step, or pause practice.")
        elif self._editor_state == "closing":
            if editor._fullscreen.error or self._editor_exit_pending() and monotonic() >= self._editor_deadline:
                self.record_error(editor._fullscreen.error or
                    "The image editor did not finish closing within 5 seconds. Retry pausing practice.")
                self._editor_state = "failed"

    def cancel_blocking_action(self) -> None:
        """Record explicit cancellation intent without entering the blocked queue."""
        if not self.running or self.action_blocker is None:
            return
        self._cancel_blocker = self.action_blocker
        self._cancel_blocker_epoch = project_context.snapshot()[0]
        self._cancel_blocker_visit = self.visit
        self._cancel_blocker_attempt = (self.journey.attempt.attempt_id
            if self.journey.running and self.journey.attempt else "")

    def bind_blocking_action_cancel_rect(self, rect: tuple[float, float, float, float]) -> None:
        if self.running and self.action_blocker is not None:
            self.app.bind_training_action_cancel_rect(self.action_blocker, rect)

    def _clear_blocker_error(self) -> None:
        if self._blocker_error and self.error == self._blocker_error:
            self.error = ""
        if self._blocker_error and self.journey.error == self._blocker_error:
            self.journey.error = ""
        self._blocker_error = ""

    def _tick_action_blocker(self) -> None:
        if not self.running or self._closed:
            self.action_blocker = self._cancel_blocker = None
            self.blocked_action_message = ""
            self._clear_blocker_error()
            return
        expected = self._cancel_blocker
        self._cancel_blocker = None
        attempt = self.journey.attempt if self.journey.running else None
        if (expected is not None and self._cancel_blocker_epoch == project_context.snapshot()[0]
                and self._cancel_blocker_visit is self.visit
                and self._cancel_blocker_attempt == (attempt.attempt_id if attempt else "")):
            try:
                self.app.cancel_training_action_blocker(expected)
            except (OSError, RuntimeError, ValueError, ReferenceError) as error:
                self.record_error(str(error))
        blocker = self.app.training_action_blocker()
        if blocker != self.action_blocker:
            self._blocker_since = monotonic()
        self.action_blocker = blocker
        if blocker is None:
            self.blocked_action_message = ""
            self._clear_blocker_error()
            return
        self.blocked_action_message = (
            "A scene import is holding the action queue. Press Esc or cancel the current operation to continue."
            if blocker[0] == "scene_import" else
            "A numeric adjustment is holding the action queue. Press Esc or cancel the current operation to continue.")
        if not blocker[2]:
            self.blocked_action_message = "The current operation has lost its cancellation owner. Save your project and reopen it; training has kept its draft."
        if monotonic() - self._blocker_since >= 5.0 and not self.error and not self.journey.error:
            self._blocker_error = self.blocked_action_message
            self.record_error(self._blocker_error)

    def start(self, *, restart: bool = False, step_id: str = "") -> None:
        self._request(lambda: self._start(restart=restart, step_id=step_id))

    def start_canvas(self, adapter: CanvasProgressAdapter, directory: Path) -> None:
        """Reuse document ownership and checkpoints inside one Journey attempt."""
        self.store, self.directory = adapter, directory
        self._canvas_adapter = adapter
        try:
            self._resume_path = self._resume_step = self._practice_owner = ''
            self._checkpoint_paths.clear()
            self.export_path = self.project_path = ''
            self._document = None
            self._fresh_document = False
            self._read_resume()
            replay = canvas_replay_step(adapter.attempt.course_id)
            source_id = str(adapter.attempt.checkpoint.get('canvas_source_attempt_id', ''))
            if replay and source_id and not self._resume_path:
                source = adapter.journey_store.checkpoint_dir(source_id) / 'canvas' / 'checkpoints' / (replay + '.ihoedit')
                if source.is_file():
                    destination = directory / 'checkpoints' / source.name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, destination)
                    self._checkpoint_paths[replay] = str(destination)
            self._replay = replay
            self._start(restart=False, step_id='')
        except Exception:
            if not self.legacy_running:
                try:
                    adapter.pause()
                finally:
                    self._release_canvas_store()
            raise

    def _release_canvas_store(self) -> None:
        self.store, self.directory = self._legacy_store, self._legacy_directory
        self._canvas_adapter = None
        self._resume_path = self._resume_step = self._practice_owner = ''
        self._checkpoint_paths.clear()
        self.export_path = self.project_path = ''
        self._read_resume()

    def _start(self, *, restart: bool, step_id: str) -> None:
        if self.journey.running and self._canvas_adapter is None and not self.journey._legacy_canvas_active:
            raise ValueError("Pause the current commission before starting the image editing lesson")
        self._legacy_selected = self._canvas_adapter is None
        if self.legacy_running or self._exit_pending:
            return
        namespace = bpy.app.driver_namespace
        if namespace.get(_OWNER) not in (None, id(self)):
            raise ValueError("Training is already running in another viewport")
        previous = self.app.image_edit
        if (previous.visible or previous._close_pending or previous._pending_action
                or self.app.chroma_key.visible):
            raise ValueError("Close the current image editor before starting practice; your draft will be kept")
        if self.app.local_references.visible or self.app.focus_discovery.visible:
            raise ValueError("Finish local reference picking before starting practice")
        if self.store.read_only:
            raise ValueError(self.store.load_error)
        course = self.store.current_course()
        if step_id and not course.finished:
            raise ValueError("Finish this lesson before practicing an individual step")
        if restart and course.replay_step_id:
            raise ValueError("Continue the current practice step before restarting the lesson")
        if course.finished and not (restart or step_id):
            self.visible = True
            return
        self._previous_scene_mode = self.app.scene_mode
        self.visit = enter_practice(self.app.context,
                                    fresh=restart or bool(step_id) or self._canvas_adapter is not None and not self._practice_owner,
                                    owner_id=self._practice_owner)
        self._practice_owner = self.visit.practice.owner_id
        namespace[_OWNER] = id(self)
        try:
            if restart:
                self.store.restart()
                self._fresh_document = True
                self._document = None
                self._checkpoint_paths.clear()
                self._resume_path = self._resume_step = ""
                self.export_path = self.project_path = ""
            elif step_id:
                self.store.replay_step(step_id)
                self._document = None
            else:
                self.store.start()
            if self._canvas_adapter is None:
                self.journey._legacy_canvas_active = self.journey._canvas_active = True
                self.journey.refresh_legacy_canvas()
                self.journey._feedback_begin()
            self._replay = step_id or self.store.current_course().replay_step_id
            self._single_step = self.store.current_course().replay_step_id
            self.editor = ImageEditModeUI(self.app)
            self._editor_state = "idle"
            self._editor_epoch = project_context.snapshot()[0]
            self.editor.training_offline = True
            self._previous_editor = previous
            self.app.image_edit = self.editor
            self._sequence = 0
            self._last_step = ""
            self.error = ""
            self.notice = ""
            self.help_open = False
            self.visible = self.invitation = False
            self.app.welcome_hub.dismiss()
            self.app.set_scene_mode(True)
            self._refresh_context()
            self._advance("prepare")
            if self._exit_pending:
                return
            step = self.step
            if step is not None and step.id in _EDITOR_STEPS:
                self._open_practice_image()
            self._schedule_poll()
        except Exception:
            try:
                if self.editor is not None:
                    self.editor.close(immediate=True)
                    if not self.editor.visible:
                        self.editor._fullscreen.request_exit()
                self.store.pause()
            except (OSError, RuntimeError, ValueError, ReferenceError) as cleanup_error:
                logger.warning("Could not pause failed training start: %s", cleanup_error)
            finally:
                self._exit_pending = True
                self._schedule_poll()
            raise

    def _refresh_context(self) -> None:
        self.app._refresh_fake_context_rna(bpy.context)

    def _advance(self, event: str) -> None:
        before = self.store.current_course()
        previous_step = self.journey.step if self.journey._canvas_active else None
        if self._canvas_adapter is None:
            self.store.record_event(event)
        else:
            output = self.export_path if event == 'export' else self.project_path if event == 'save' else ''
            snapshot = None
            if event == 'apply' and self.visit is not None:
                board = self.visit.practice.board
                identity = self.visit.practice.owner_id + ':board'
                snapshot = dict(id=identity, name=board.name, type=board.type,
                    location=list(board.location), rotation=list(board.rotation_euler),
                    scale=list(board.scale), dimensions=list(board.dimensions))
            self._canvas_adapter.record_event(event, output_path=output,
                object_id=str(snapshot['id']) if snapshot else '', object_snapshot=snapshot)
        after = self.store.current_course()
        if after == before:
            return
        if self.journey._legacy_canvas_active:
            self.journey.refresh_legacy_canvas()
        if previous_step is not None:
            self.journey._canvas_advanced(previous_step)
        self.feedback = "Step complete"
        self.feedback_until = monotonic() + 2.0
        self.help_open = False
        self._last_step = ""
        if not before.replay_step_id:
            self._checkpoint_next()
        else:
            self._resume_path = self._resume_step = ""
            self._write_resume()
        if after.status == "paused" or after.finished:
            self._pause()

    def _checkpoint_next(self, *, overwrite: bool = True) -> None:
        document = self._document
        step = self.step
        if document is not None and step is not None and step.id in _EDITOR_STEPS:
            existing = self._checkpoint_paths.get(step.id, "")
            if overwrite or not existing or not Path(existing).is_file():
                path = self.directory / "checkpoints" / f"{step.id}.ihoedit"
                path.parent.mkdir(parents=True, exist_ok=True)
                document.save_project(path)
                self._checkpoint_paths[step.id] = str(path)
        self._write_resume()

    def _checkpoint_draft(self) -> None:
        step = self.step
        if (self._document is not None and step is not None
                and not (self._single_step and not self.store.current_course().replay_step_id)):
            path = self.directory / "current-practice.ihoedit"
            self._document.save_project(path)
            self._resume_path, self._resume_step = str(path), step.id
        self._write_resume()

    def _read_resume(self) -> None:
        path = self.directory / "practice_resume.json"
        try:
            if not path.is_file() or path.stat().st_size > 16384:
                return
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("version") != 1:
                return
            root = self.directory.resolve()
            resume = data.get("draft", "")
            if isinstance(resume, str) and resume and Path(resume).resolve().is_relative_to(root):
                self._resume_path = resume
                self._resume_step = str(data.get("step", ""))
            self._practice_owner = str(data.get("owner", ""))
            for step in FIRST_CANVAS.steps:
                value = data.get("checkpoints", {}).get(step.id, "")
                if isinstance(value, str) and value and Path(value).resolve().is_relative_to(root):
                    self._checkpoint_paths[step.id] = value
            self.export_path = data.get("export", "") if isinstance(data.get("export"), str) else ""
            self.project_path = data.get("project", "") if isinstance(data.get("project"), str) else ""
        except (OSError, ValueError, TypeError, AttributeError):
            self.notice = "The practice draft is unavailable; a new sample will be prepared"

    def _write_resume(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        destination = self.directory / "practice_resume.json"
        temporary = destination.with_name(f".{uuid4().hex}.tmp")
        payload = dict(version=1, checkpoints=self._checkpoint_paths,
                       draft=self._resume_path, step=self._resume_step, owner=self._practice_owner,
                       export=self.export_path, project=self.project_path)
        try:
            with temporary.open("x", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)

    def _open_practice_image(self) -> None:
        if self.visit is None or self.editor is None or self._exit_pending or self._editor_state == "opening":
            return
        if self.editor._close_pending or self.editor._fullscreen._timer_registered:
            self.record_error("Wait for the current image editor window transition, then retry.")
            return
        self._editor_state = "opening"
        self._editor_epoch = project_context.snapshot()[0]
        self._editor_deadline = monotonic() + _EDITOR_SWITCH_TIMEOUT
        try:
            if (self.editor._training_suspended and self.editor.document is not None
                    and self.editor.document is self._document):
                if not self.editor.resume():
                    raise RuntimeError("The image editor could not resume its current draft")
            else:
                self._prepare_practice_editor()
        except (OSError, RuntimeError, ValueError, ReferenceError) as error:
            self.report_editor_error(str(error))

    def _prepare_practice_editor(self) -> None:
        if self.visit is None or self.editor is None:
            return
        practice = self.visit.practice
        binding = _selected_material_image_binding(practice.board)
        if binding is None:
            raise ValueError("The practice board is unavailable; restart this lesson")
        owner, slot = _target_identity(practice.board, binding)
        target = ImageTarget("image_plane", owner, slot)
        document = self._document
        if self._fresh_document or self._replay or document is None:
            step = self.step
            checkpoint = self._checkpoint_paths.get(step.id, "") if step is not None else ""
            if step is not None and step.id == self._resume_step:
                checkpoint = self._resume_path or checkpoint
            # Keep hash-named assets below the Windows path limit; checkpoints stay with the attempt.
            workspace = self._legacy_directory / "drafts" / uuid4().hex
            if checkpoint and Path(checkpoint).is_file() and not self._fresh_document:
                document = ImageDocument.open_project(Path(checkpoint), workspace)
                # Only the deterministic, host-owned lesson source may be rebound.
                if sha256(practice.image_path.read_bytes()).hexdigest() != document.source_sha256:
                    raise ValueError("The practice source changed; restart this lesson")
                document.source_kind = "image_plane"
                document.source_owner_id = owner
                document.source_slot_id = slot
                document.source_path = str(practice.image_path)
                document.set_target(target)
            else:
                document = ImageDocument(workspace, practice.image_path, 960, 640,
                                         source_kind="image_plane", source_owner_id=owner,
                                         source_slot_id=slot, target=target)
            self._fresh_document = False
            self._replay = ""
        if document is None:
            return
        self._document = document
        self._document_id = document.id
        self._prepare_step()
        if not self.editor.open(str(practice.image_path), document=document):
            raise RuntimeError(self.editor._error or "The image editor refused to open; finish the current image gesture and retry")
        self.editor.begin_training_observation(document.id)
        snapshot = self.editor.training_snapshot(document.id)
        self._sequence = snapshot.sequence if snapshot is not None else 0
        # A resumed draft can contain partial work for the current step. Keep
        # its original entry state available when the user later repeats it.
        self._checkpoint_next(overwrite=False)

    def restore_current_step(self) -> None:
        """Save the recoverable draft before explicitly restoring a step checkpoint."""
        step_id = self.step.id if self.step is not None else ""
        def restore() -> None:
            if self.step is None or self.step.id != step_id or self.editor is None or self._exit_pending:
                return
            if self._editor_state == "opening" or self.editor._pending_action:
                raise RuntimeError("Wait for the current image editor action before restoring this step")
            if not self.editor._require_applied_pixel_preview() or not self.editor._checkpoint_session(force=True):
                raise RuntimeError(self.editor._error or "Finish or cancel the current image gesture before restoring this step")
            self._checkpoint_draft()
            self.editor.close(immediate=True)
            if self.editor.visible or self.editor._training_suspended:
                raise RuntimeError("The image editor could not save its current draft; restore was cancelled")
            # Keep the saved current draft as a recovery artifact; the next
            # explicit open loads this step's entry checkpoint, not that draft.
            self._resume_step = ""
            self._write_resume()
            self._document = None
            self._replay = step_id
            self._editor_state = "idle"
            self.notice = "Step restored. Open the image editor to continue; your previous draft was saved."
            self.clear_error()
        self._request(restore)

    def _prepare_step(self) -> None:
        document, step = self._document, self.step
        if document is None or step is None:
            return
        needs_edit = ((step.id == "undo" and not document.can_undo)
                      or (step.id == "redo" and not document.can_redo and not document.can_undo)
                      or (step.id == "apply" and document.state.frame == document.source_frame))
        if needs_edit:
            transaction = PixelToolTransaction(DocumentElements(document), "", mode="adjust")
            transaction.adjust(brightness=.18)
            transaction.commit(label="Practice preparation")
        needs_undo = step.id == "redo" and not document.can_redo and document.can_undo
        if needs_undo:
            document.undo()
        if needs_edit or needs_undo:
            self.notice = "A sample edit is ready so you can practice this step"
            if self.editor is not None and self.editor.document is document:
                self.editor._sync_document_frame()

    def locate(self) -> None:
        self._request(self._locate)

    def _locate(self) -> None:
        if self.visit is None or self.step is None:
            return
        if self.step.id == "select":
            context = self.app.context
            for obj in context.selected_objects:
                obj.select_set(False)
            self.visit.practice.board.select_set(True)
            context.view_layer.objects.active = self.visit.practice.board
            self.app.scene_focus.request_focus()
        elif self.step.id == "open" or (self.step.id in _EDITOR_STEPS and self.editor is not None and not self.editor.visible):
            self._open_practice_image()
        elif self.step.id == "change" and self.editor is not None:
            self.editor._select_workspace_tool("adjust")
        elif self.step.id == "finish":
            self._advance("finish")
        else:
            self.help_open = True

    def skip(self) -> None:
        expected_step = self.step.id if self.step is not None else ""
        def skip_step() -> None:
            if self.step is None or self.step.id != expected_step or self._editor_state == "opening":
                return
            previous_step = self.journey.step if self.journey._canvas_active else None
            self.store.skip_step()
            if self.journey._legacy_canvas_active:
                self.journey.refresh_legacy_canvas()
            if previous_step is not None:
                self.journey._canvas_advanced(previous_step, skipped=True)
            self._last_step = ""
            self.help_open = False
            if self.store.current_course().finished or self.store.current_course().status == "paused":
                self._pause()
            elif self.step is not None and self.step.id in _EDITOR_STEPS:
                self.notice = "This step needs the image editor. Open it when you are ready."
        self._request(skip_step)

    def pause(self) -> None:
        if self.journey.running and not self.journey._canvas_active:
            self.journey.pause()
        else:
            self._request(self._pause)

    def _pause(self) -> None:
        if self._exit_pending:
            if self._editor_state == "failed" and self.editor is not None:
                self.editor._fullscreen.request_exit()
                self._editor_state = "closing"
                self._editor_deadline = monotonic() + _EDITOR_SWITCH_TIMEOUT
            return
        if self.editor is not None:
            self.editor.close()
            if self.editor.visible or self.editor._training_suspended:
                raise RuntimeError("Save or cancel the current image gesture before leaving training")
        self._checkpoint_draft()
        self.store.pause()
        self._exit_pending = True
        self._editor_state = "closing"
        self._editor_deadline = monotonic() + _EDITOR_SWITCH_TIMEOUT
        self.visible = False
        self._schedule_poll()

    def _restore_visit(self, *, file_changed: bool = False) -> None:
        # Restore the scene first: an Edit Mode refusal must retain ownership
        # and both editors so the user can return to Object Mode and retry.
        if self.visit is not None:
            if file_changed:
                self.visit.active = False
            else:
                restored = leave_practice(self.visit, self.app.context)
                if not restored and self.visit.active:
                    raise RuntimeError("The practice scene could not be restored")
        if self._previous_editor is not None:
            self.app.image_edit = self._previous_editor
        self._previous_editor = None
        if self.editor is not None:
            self.editor.end_training_observation()
        self.editor = None
        self._editor_state = "idle"
        self._editor_deadline = 0.0
        self.visit = None
        self._document = None
        if bpy.app.driver_namespace.get(_OWNER) == id(self):
            bpy.app.driver_namespace.pop(_OWNER, None)
        self._exit_pending = False
        self._exit_for_file_change = False
        self._hud_position = None
        self.hud_rect = None
        if not file_changed:
            self._refresh_context()
        self.app.set_scene_mode(self._previous_scene_mode)
        if not self._closed and not file_changed:
            self.visible = True
            self.clear_error()
        if self._canvas_adapter is not None:
            self._release_canvas_store()
            self._legacy_selected = False
            self.journey._canvas_closed(file_changed=file_changed)
        elif self.journey._legacy_canvas_active:
            self.journey.refresh_legacy_canvas()
            self._legacy_selected = False
            self.journey._canvas_closed(file_changed=file_changed)

    def invalidate_file(self) -> bool:
        if not self.journey.invalidate_file():
            return False
        if not self.legacy_running:
            return True
        # A load handler cannot cancel opening another .blend. Keep failed
        # drafts owned for retry, but never restore their old RNA afterwards.
        self._exit_for_file_change = True
        self.visible = False
        try:
            if not self._exit_pending:
                self._checkpoint_draft()
                self.store.pause()
                if self.editor is not None:
                    self.editor.close(immediate=True)
                    if self.editor.visible or self.editor._training_suspended:
                        raise RuntimeError("Save or cancel the current image gesture before leaving training")
                    self.editor._fullscreen.request_exit()
                self._exit_pending = True
            if self._editor_exit_pending():
                self._schedule_poll()
                return False
            self._restore_visit(file_changed=True)
            return True
        except (OSError, RuntimeError, ValueError, ReferenceError) as error:
            self.error = str(error)
            logger.warning("Could not checkpoint training before file change: %s", error)
            self._schedule_poll()
            return False

    def _editor_exit_pending(self) -> bool:
        editor = self.editor
        if editor is None:
            return False
        fullscreen = editor._fullscreen
        return (editor.visible or editor._training_suspended or editor._close_pending or fullscreen._timer_registered
                or editor._owns_fullscreen)

    def _shutdown_failed(self, message: str) -> None:
        self._shutdown_pending = False
        self._shutdown_timer_registered = False
        self._shutdown_on_ready = None
        self._closed = False
        self.error = message
        self.visible = self.editor is None or not self.editor.visible
        self.app._tag_host_redraw()
        self._schedule_poll()

    def _poll_shutdown(self) -> float | None:
        if not self._shutdown_pending:
            self._shutdown_timer_registered = False
            return None
        if self._editor_exit_pending():
            self._shutdown_poll_attempts += 1
            if self._shutdown_poll_attempts < _SHUTDOWN_MAX_POLLS:
                return _SHUTDOWN_POLL_INTERVAL
            self._shutdown_failed("The practice editor is still leaving fullscreen; retry closing Studio")
            return None
        try:
            self._restore_visit(file_changed=self._exit_for_file_change)
        except (OSError, RuntimeError, ValueError, ReferenceError) as error:
            self._shutdown_failed(str(error))
            return None
        self._shutdown_timer_registered = False
        self._shutdown_pending = False
        self.journey.shutdown()
        self._shutdown_finalized = True
        callback = self._shutdown_on_ready
        self._shutdown_on_ready = None
        if callback is not None:
            callback()
        return None

    def shutdown(self, on_ready: Callable[[], None] | None = None) -> bool:
        """Checkpoint and release practice before allowing the host to close."""
        if self._shutdown_finalized:
            return True
        try:
            if not self.journey.shutdown():
                if not self._shutdown_timer_registered:
                    self._shutdown_timer_registered = True
                    self._shutdown_poll_attempts = 0
                    def finish_journey() -> float | None:
                        self._shutdown_poll_attempts += 1
                        try:
                            ready = self.journey.shutdown()
                        except (OSError, RuntimeError, ValueError, ReferenceError) as error:
                            self._shutdown_failed(str(error))
                            return None
                        if not ready:
                            if self._shutdown_poll_attempts >= _SHUTDOWN_MAX_POLLS:
                                self._shutdown_failed("Practice is still pausing; retry closing Studio after the current action finishes")
                                return None
                            return _SHUTDOWN_POLL_INTERVAL
                        self._shutdown_timer_registered = False
                        if on_ready is not None:
                            on_ready()
                        return None
                    bpy.app.timers.register(finish_journey, first_interval=_SHUTDOWN_POLL_INTERVAL)
                return False
        except (OSError, RuntimeError, ValueError, ReferenceError) as error:
            self.error = str(error)
            self.visible = True
            return False
        if on_ready is not None:
            self._shutdown_on_ready = on_ready
        if self._shutdown_pending:
            return False
        self._closed = True
        self.visible = False
        self.dismiss_invitation_hint()
        if not self.legacy_running:
            self._shutdown_finalized = True
            self._shutdown_on_ready = None
            return True
        try:
            if self.editor is not None:
                self.editor.close(immediate=True)
                if self.editor.visible or self.editor._training_suspended or self.editor._close_pending:
                    self._shutdown_failed("Save or cancel the current image gesture before closing Studio")
                    return False
                self.editor._fullscreen.request_exit()
            self._checkpoint_draft()
            self.store.pause()
            self._exit_pending = True
        except (OSError, RuntimeError, ValueError, ReferenceError) as error:
            self._shutdown_failed(str(error))
            logger.warning("Could not checkpoint training on shutdown: %s", error)
            return False
        if self._editor_exit_pending():
            self._shutdown_pending = True
            self._shutdown_poll_attempts = 0
            try:
                bpy.app.timers.register(self._poll_shutdown, first_interval=_SHUTDOWN_POLL_INTERVAL)
                self._shutdown_timer_registered = True
            except (AttributeError, RuntimeError, ValueError) as error:
                self._shutdown_failed(str(error))
            return False
        try:
            self._restore_visit(file_changed=self._exit_for_file_change)
        except (OSError, RuntimeError, ValueError, ReferenceError) as error:
            self._shutdown_failed(str(error))
            return False
        self._shutdown_finalized = True
        self._shutdown_on_ready = None
        self.journey.shutdown()
        return True

    def _schedule_poll(self) -> None:
        if not self._poll_queued and not self._closed and self.legacy_running:
            self._poll_queued = True
            self.app.schedule_action(self._poll)

    def _poll(self, _context: bpy.types.Context) -> None:
        self._poll_queued = False
        if self._closed or not self.legacy_running:
            return
        try:
            self.tick_editor_transition()
            if self._exit_for_file_change:
                self.invalidate_file()
                return
            if self._exit_pending:
                if self._editor_state == "failed":
                    return
                if not self._editor_exit_pending():
                    self._restore_visit()
                return
            if monotonic() < self._next_poll:
                return
            self._next_poll = monotonic() + .15
            self._refresh_context()
            if self.visit is None or self.app.context.window.scene != self.visit.practice.scene:
                self.notice = "Practice paused because the scene changed"
                self._pause()
                return
            step = self.step
            if step is None:
                self._pause()
                return
            if step.id == "select" and self.app.context.view_layer.objects.active == self.visit.practice.board:
                self._advance("select")
                if self._exit_pending:
                    return
            if self.editor is not None and self.editor.visible and self.editor.document is not None:
                if self.editor.document.id != self._document_id:
                    self.record_error("Return to the practice image to continue this lesson")
                    return
            if (self._editor_state == "ready" and self.editor is not None
                    and self.editor.training_ready(self._document_id) and self.editor.document is not None):
                self._advance("open")
                snapshot = self.editor.training_snapshot(self._document_id)
                if snapshot is not None:
                    for event in snapshot.events:
                        if event.sequence <= self._sequence:
                            continue
                        if event.action == "export_png":
                            self.export_path = event.output_path
                        elif event.action == "save_project":
                            self.project_path = event.output_path
                        self._advance(_EVENTS.get(event.action, ""))
                        self._sequence = event.sequence
            if self.step is not None and self.step.id != self._last_step:
                self._last_step = self.step.id
                self.help_open = False
        except (OSError, RuntimeError, ValueError, ReferenceError) as error:
            self.error = str(error)
            logger.warning("Training progress could not advance: %s", error)
        finally:
            self._schedule_poll()

    def target_rect(self) -> tuple[float, float, float, float] | None:
        step = self.step
        if step is None:
            return None
        if self.editor is not None and self.editor.visible:
            keys = _TARGETS.get(step.id, ())
            if step.id == "change":
                keys = (("pixel:apply",) if self.editor._pixel_tools.gesture_active else
                        ("pixel:brightness", "toolbar_rail:adjust"))
            for key in keys:
                rect = self.editor.training_target_rect(self._document_id, key)
                if rect is not None:
                    return rect
            return None
        if self.visit is None or step.id not in {"select", "open"}:
            return None
        try:
            board = self.visit.practice.board
            context = self.app.context
            points = [location_3d_to_region_2d(context.region, context.region_data, board.matrix_world @ Vector(corner))
                      for corner in board.bound_box]
            converted = [self.app.region_to_imgui_position(tuple(point)) for point in points if point is not None]
            if not converted:
                return None
            x, y = min(p[0] for p in converted), min(p[1] for p in converted)
            return x, y, max(p[0] for p in converted) - x, max(p[1] for p in converted) - y
        except (ReferenceError, RuntimeError, ValueError):
            return None

    def hit_test(self, position: tuple[float, float]) -> bool:
        if self.journey.hit_test(position):
            return True
        for rect in (self.window_rect, self.hud_rect, self.invitation_hint_rect):
            if rect is not None:
                x, y, width, height = rect
                if x <= position[0] <= x + width and y <= position[1] <= y + height:
                    return True
        return False

    def draw(self) -> None:
        if self._closed:
            return
        self.journey.draw()
        self.window_rect, self.hud_rect = self.journey.window_rect, self.journey.hud_rect
        self.control_rects = dict(self.journey.control_rects)
