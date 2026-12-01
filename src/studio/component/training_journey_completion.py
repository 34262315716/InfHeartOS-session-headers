"""Completion owns presentation, while an explicit exit restores the project."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import bpy

from ...logger import logger
from ..agent import project_context
from ..gui.training_journey_layout import JourneyCompletionView, JourneyCoachView, JourneyMediaView, JourneyChoiceView
from ..training.completion import CompletionSummary, summarize_completion
from ..training.canvas_course import CANVAS_COURSE_ID, is_canvas_course

if TYPE_CHECKING:
    from .training_journey import JourneyController
    from ..training.journey import JourneyAttempt


class TrainingJourneyCompletion:
    def _init_completion(self: JourneyController) -> None:
        self._completion_data: CompletionSummary | None = None
        self._completion_view: JourneyCompletionView | None = None
        self.completion_collapsed = False
        self._completion_pending = False
        self._completion_restoring = False
        self._completion_snapshot_saved = False

    def _clear_completion(self: JourneyController) -> None:
        self._completion_data = self._completion_view = None
        self.completion_collapsed = False
        self._completion_pending = False
        self._completion_restoring = False
        self._completion_snapshot_saved = False

    def _completion_attempt(self: JourneyController) -> JourneyAttempt | None:
        if self._completion_data is None:
            return None
        if self._legacy_canvas_snapshot and self._legacy_canvas_snapshot.attempt_id == self._completion_data.attempt_id:
            return self._legacy_canvas_snapshot
        return next((item for item in self.store.read().attempts
                     if item.attempt_id == self._completion_data.attempt_id), None)

    def _present_completion(self: JourneyController, attempt: JourneyAttempt) -> None:
        summary = summarize_completion(attempt)
        if not summary.ready:
            return
        same_file = attempt.file_id == project_context.snapshot()[1]
        active_scene = self.running and self.attempt.attempt_id == attempt.attempt_id
        has_scene = (not is_canvas_course(attempt.course_id) and
            (active_scene or same_file and (self.store.checkpoint_dir(attempt.attempt_id) / 'resume.json').is_file()))
        media = tuple(JourneyMediaView(item.preview_path or item.uri, item.title, 'file', item.source)
                      for item in summary.artifacts if item.kind == 'image' and self._valid_image(item.preview_path or item.uri))
        self._completion_data = summary
        self._completion_view = JourneyCompletionView(
            summary.attempt_id, summary.course_id, summary.course_title, attempt.status,
            summary.completed, summary.total, summary.skipped, summary.achievements, media,
            has_scene=has_scene, can_continue=bool(media) or has_scene,
            artifacts=tuple(JourneyChoiceView(item.id, item.title, item.source,
                            item.uri if item.kind == 'file' else '')
                            for item in summary.artifacts if item.kind != 'image'),
            notice='Some saved files are unavailable. The completion record is preserved.'
            if summary.missing_artifacts or len(media) < sum(item.kind == 'image' for item in summary.artifacts) else '')
        self.completion_collapsed = False
        self._completion_pending = False
        self._completion_restoring = False
        self._demo = None
        self._demo_ready = False
        self._prepared = None
        self.help_open = False
        self.host.visible = False
        self.visuals.release_previews()

    def _finish_completion(self: JourneyController) -> None:
        if self._canvas_active:
            self._completion_pending = True
            return
        attempt = self.attempt
        if attempt is None or not attempt.finished or attempt.pending_tasks:
            return
        self._completion_pending = True
        if self._genesis is not None and not self._genesis.freeze():
            self.notice = 'Waiting for the current scene action before showing your results.'
            self._schedule_poll()
            return
        if self._completion_restoring:
            self._completion_snapshot_saved = True
            self._present_completion(attempt)
            return
        # Snapshot before any free exploration, including courses whose last
        # operation was a read-only review rather than a scene edit.
        try:
            self._scene.save_checkpoint(self.store.checkpoint_dir() / 'resume.json')
            self._save_state()
            self._completion_snapshot_saved = True
        except (OSError, RuntimeError, ValueError) as exc:
            self.error = 'Your practice results are saved, but this practice scene could not be kept for later review. You can still return now.'
            logger.warning('Training completion snapshot failed: %s', exc)
        self._present_completion(self.attempt)
        self._feedback_emit('complete' if attempt.status == 'completed' else 'skipped',
            'Practice complete. Review your results and the steps you tried.' if attempt.status == 'completed'
            else 'Practice saved. Skipped steps are available to revisit.')

    def completion_snapshot(self: JourneyController) -> JourneyCompletionView | None:
        if self._completion_view is None:
            return None
        return replace(self._completion_view, error=self.error)

    def open_completion_artifact(self: JourneyController, artifact_id: str) -> None:
        expected = self._completion_data.attempt_id if self._completion_data else ''
        def open_folder() -> None:
            if self._completion_data is None or self._completion_data.attempt_id != expected:
                return
            artifact = next((item for item in self._completion_data.artifacts
                             if item.id == artifact_id and item.kind == 'file'), None)
            if artifact is None:
                return
            path = Path(artifact.uri)
            if not path.is_absolute() or not path.is_file():
                raise ValueError('The saved practice project is unavailable')
            bpy.ops.wm.path_open(filepath=str(path.parent))
        self._request(open_folder)

    def open_completion(self: JourneyController, course_id: str = '') -> None:
        def show() -> None:
            if course_id == 'legacy_canvas' and self._legacy_canvas_snapshot is not None:
                if not self.running:
                    self._present_completion(self._legacy_canvas_snapshot)
                return
            if self.running:
                if self.attempt and self.attempt.finished:
                    if self._completion_pending:
                        self._finish_completion()
                    else:
                        self._present_completion(self.attempt)
                return
            target = course_id or self.selected_course_id
            attempt = next((item for item in reversed(self.store.read().attempts)
                            if item.course_id == target and item.finished and not item.pending_tasks), None)
            if attempt is not None:
                self._present_completion(attempt)
        self._request(show)

    def continue_completion(self: JourneyController) -> None:
        expected = self._completion_data.attempt_id if self._completion_data else ''
        def view() -> None:
            attempt = self._completion_attempt()
            if attempt is None or attempt.attempt_id != expected:
                return
            snapshot = self._completion_view
            if snapshot is None or not snapshot.can_continue:
                return
            if not self.running and snapshot.has_scene:
                if attempt.file_id != project_context.snapshot()[1]:
                    raise ValueError('Open the original Blender project to continue this practice scene.')
                self.selected_course_id = CANVAS_COURSE_ID if is_canvas_course(attempt.course_id) else attempt.course_id
                self._resume_attempt_id = attempt.attempt_id
                try:
                    self._start(attempt.mode, False)
                except (OSError, RuntimeError, ValueError):
                    self._present_completion(attempt)
                    raise
                if not self.running or self.attempt.attempt_id != expected or self._completion_pending:
                    return
            self.completion_collapsed = True
            self._clear_feedback()
            images = tuple(item.key for item in snapshot.media)
            if images:
                self._demo = JourneyCoachView(attempt.course_id, '', snapshot.title, '', '', 0, snapshot.total,
                    preview_title='Your practice results', preview_assets=images,
                    is_local_sample=False, origin_label='Saved training results', confirmation_label='Done viewing',
                    result_media=snapshot.media)
                self._demo_event = self._demo_step = ''
                self._demo_ready = False
            elif self.running:
                self.app.set_scene_mode(True)
        self._request(view)

    def return_from_completion(self: JourneyController) -> None:
        expected = self._completion_data.attempt_id if self._completion_data else ''
        def leave() -> None:
            attempt = self._completion_attempt()
            if attempt is None or attempt.attempt_id != expected:
                return
            if attempt is not None:
                self.selected_course_id = CANVAS_COURSE_ID if is_canvas_course(attempt.course_id) else attempt.course_id
            if self.running and not self._pause():
                return
            self._clear_completion()
            self._demo = None
            self.host.visible = True
            self._center_focus_pending = True
            self.visuals.release_previews()
            self._clear_feedback()
        self._request(leave)

    def restart_completion(self: JourneyController) -> None:
        expected = self._completion_data.attempt_id if self._completion_data else ''
        def restart() -> None:
            attempt = self._completion_attempt()
            if attempt is None or attempt.attempt_id != expected:
                return
            self.selected_course_id = CANVAS_COURSE_ID if is_canvas_course(attempt.course_id) else attempt.course_id
            self._resume_attempt_id = ''
            self._start('practice', True)
        self._request(restart)
