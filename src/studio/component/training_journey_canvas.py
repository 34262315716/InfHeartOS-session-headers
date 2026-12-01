"""Unified Journey presentation around the owned offline image-editing host."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ..agent import project_context
from ...logger import logger
from ..gui.training_journey_layout import JourneyChoiceView, JourneyCoachView
from ..training.canvas_course import CANVAS_COURSE, CANVAS_COURSE_ID
from ..training.canvas_legacy import make_legacy_canvas_attempt
from ..training.canvas_progress import CanvasProgressAdapter

if TYPE_CHECKING:
    from .training_journey import JourneyController
    from ..training.course_types import JourneyStep
    from ..training.journey import JourneyAttempt


class TrainingJourneyCanvas:
    _canvas_active = False
    _legacy_canvas_active = False
    _legacy_canvas_snapshot: JourneyAttempt | None = None

    def refresh_legacy_canvas(self: JourneyController) -> None:
        try:
            self._legacy_canvas_snapshot = make_legacy_canvas_attempt(
                self.host._legacy_store.current_course(), owner_id=self.host._practice_owner,
                file_id=project_context.snapshot()[1], export_path=self.host.export_path,
                project_path=self.host.project_path)
        except ValueError as exc:
            self._legacy_canvas_snapshot = None
            self.error = str(exc)
            logger.warning('Legacy image training could not be presented: %s', exc)

    def start_legacy_canvas(self: JourneyController) -> None:
        def start() -> None:
            if self.running:
                return
            self._clear_completion()
            self._clear_feedback()
            self._epoch = project_context.snapshot()[0]
            self._material_need = ''
            self.host._start(restart=False, step_id='')
        self._request(start)

    def _start_canvas(self: JourneyController, restart: bool, *, replay_step: str = '') -> None:
        """Activate a durable attempt before opening its private editor resources."""
        file_id = project_context.snapshot()[1]
        requested = self._resume_attempt_id
        self._resume_attempt_id = ''
        previous = self.store.read().latest(self.selected_course_id, 'practice')
        if (previous and not previous.finished and previous.file_id != file_id
                and not restart and not requested):
            raise ValueError('This attempt belongs to another project. Open that project to continue, or explicitly restart.')
        identity = requested or (previous.attempt_id if previous and previous.file_id == file_id and not restart else '')
        adapter = CanvasProgressAdapter(self.store, file_id=file_id, attempt_id=identity)
        if replay_step:
            adapter.begin_replay(replay_step, source_attempt_id=identity)
        elif restart:
            adapter.restart()
        else:
            adapter.start()
        attempt = adapter.attempt
        if attempt is None:
            raise ValueError('Start a training lesson first')
        if attempt.finished:
            self._present_completion(attempt)
            return
        self._cancel_planning()
        self._clear_completion()
        self._clear_feedback()
        self._epoch = project_context.snapshot()[0]
        self._material_need = ''
        self._demo = None
        self._prepared = None
        self.help_open = False
        self._canvas_active = True
        self._legacy_canvas_active = False
        self.selected_course_id = attempt.course_id
        self._board_page = 'skills'
        self._feedback_begin()
        try:
            self.host.start_canvas(adapter, self.store.checkpoint_dir() / 'canvas')
        except Exception:
            if not self.host.legacy_running:
                self._canvas_active = False
                self._clear_feedback()
            raise

    def replay_step(self: JourneyController, step_id: str) -> None:
        def start() -> None:
            if self.running:
                return
            self.selected_course_id = CANVAS_COURSE_ID
            self._start_canvas(False, replay_step=step_id)
        self._request(start)

    def _canvas_replay_choices(self: JourneyController) -> tuple[JourneyChoiceView, ...]:
        attempt = self.store.read().latest(CANVAS_COURSE_ID, 'practice')
        if attempt is None or not attempt.finished or attempt.file_id != project_context.snapshot()[1]:
            return ()
        return tuple(JourneyChoiceView(step.id, step.title) for step in CANVAS_COURSE.steps)

    def _canvas_advanced(self: JourneyController, previous: JourneyStep, *, skipped: bool = False) -> None:
        self.error = self.notice = ''
        self.help_open = False
        if self.attempt and self.attempt.finished:
            if not skipped:
                self.visuals.confirm_step()
            self._completion_pending = True
        else:
            self._feedback_advance(previous, skipped=skipped)

    def _canvas_closed(self: JourneyController, *, file_changed: bool = False) -> None:
        attempt = self.attempt
        self._canvas_active = False
        self._exit_pending = False
        self._demo = None
        self._clear_feedback()
        self._center_focus_pending = True
        self.visuals.release_previews()
        self.selected_course_id = CANVAS_COURSE_ID
        if not file_changed and not self._closed and attempt and attempt.finished:
            self._completion_pending = False
            self._present_completion(attempt)
            self._feedback_emit('complete' if attempt.status == 'completed' else 'skipped',
                'Practice complete. Review your results and the steps you tried.' if attempt.status == 'completed'
                else 'Practice saved. Skipped steps are available to revisit.')
        else:
            self._clear_completion()
            if not file_changed and not self._closed:
                self.host.visible = True
        self._legacy_canvas_active = False

    def _canvas_coach(self: JourneyController) -> JourneyCoachView | None:
        attempt, step = self.attempt, self.step
        if attempt is None:
            return None
        course = attempt.course
        if self.host._exit_pending or attempt.finished:
            return JourneyCoachView(course.id, '01', 'Finishing practice',
                'Waiting for the current scene action before showing your results.', '',
                len(course.steps), len(course.steps), busy=True, action_enabled=False,
                can_skip=False, error=self.host.error)
        if step is None:
            return None
        rect = self.host.target_rect()
        remaining = tuple(item for item in course.steps
                          if item.id not in attempt.completed_steps + attempt.skipped_steps)
        action = ('Finish practice' if step.id == 'finish' else
                  'Open image editor' if step.id == 'open' else 'Show me where')
        opening = self.host._editor_state == 'opening'
        if self.host._editor_state == 'failed':
            action = 'Retry image editor'
        elif step.id not in {'prepare', 'select', 'finish'} and self.host.editor is not None and not self.host.editor.visible:
            action = 'Open image editor'
        self.error, self.notice = self.host.error, self.host.notice
        return JourneyCoachView(
            course.id, '01', step.title, step.instruction, step.hint,
            next(index for index, row in enumerate(course.steps, 1) if row.id == step.id), len(course.steps),
            completed=len(attempt.completed_steps), action_label=action, action_enabled=not opening,
            target_rect=rect, target_unavailable='' if rect or step.id == 'finish' else
                'Open the indicated workspace or control to see its guide.',
            final_step=len(remaining) == 1, final_outcome='After this step, review your practice and available results.'
                if len(remaining) == 1 else '', note=self.host.blocked_action_message or self.host.notice, error=self.host.error,
            mode='practice', help_available=False, can_skip=not opening, busy=opening)
