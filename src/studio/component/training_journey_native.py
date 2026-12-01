"""Native Blender lessons observe the learner; controls never perform the target skill."""
from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING
from uuid import uuid4

import bpy

from ...i18n import _T
from ..gui.training_journey_layout import JourneyCoachView
from ..training.capabilities import JsonValue
from ..training.native_curriculum import course_identity, get_native_lesson, hint_for, persisted_hint_level
from ..training.native_learning import Evaluation, evaluate
from ..training.native_observation import NativeRenderEvidence, capture_native_snapshot
from ..training.native_scene import prepare_native_scene, restore_native_checkpoint

if TYPE_CHECKING:
    from .training_journey import JourneyController


class TrainingJourneyNative:
    def _init_native(self: JourneyController) -> None:
        self._native_binding: dict[str, JsonValue] = {}
        self._native_render: NativeRenderEvidence | None = None
        self._native_next_poll = 0.0
        self._native_reason = ''
        self._native_match = False

    def native_identity(self: JourneyController) -> tuple[str, bool] | None:
        attempt = self.attempt
        return course_identity(attempt.course_id) if attempt and attempt.course.source == 'builtin' else None

    def _native_enter(self: JourneyController) -> None:
        self._init_native()
        identity = self.native_identity()
        if identity is None:
            return
        binding = self.attempt.checkpoint.get('native_binding', {})
        if isinstance(binding, dict):
            self._native_binding = dict(binding)
        self._native_open_receipts()
        self.app.set_scene_mode(True)
        area = self.app.context.area
        if area is not None and area.type == 'VIEW_3D' and identity[0] in {'select', 'move', 'extrude', 'bevel', 'camera'}:
            area.spaces.active.shading.type = 'SOLID'
        self.notice = 'Practice directly in Blender. Your original project is kept separate.'

    def _native_open_receipts(self: JourneyController) -> None:
        identity = self.native_identity()
        if identity is None or identity[0] != 'render' or not self._native_binding:
            return
        if self._native_render is not None:
            self._native_render.close()
        saved = self.attempt.checkpoint.get('native_render', {})
        self._native_render = NativeRenderEvidence(self._scene, self._native_binding,
            saved=saved if isinstance(saved, dict) else None)
        self._native_render.start()

    def _native_store_receipts(self: JourneyController) -> None:
        if self.native_identity() is None or self.attempt.finished:
            return
        payload: dict[str, JsonValue] = {}
        if self._native_binding:
            payload['native_binding'] = self._native_binding
        if self._native_render is not None:
            payload['native_render'] = self._native_render.payload()
        if payload:
            self._save_state(**payload)

    def _native_close(self: JourneyController) -> None:
        if self.native_identity() is not None and self._native_render is not None:
            self._native_render.close()
            self._native_render = None

    def _native_prepare_leave(self: JourneyController) -> None:
        if self.native_identity() is None:
            return
        if bpy.app.is_job_running('RENDER'):
            raise ValueError('Wait for the render to finish or cancel it before leaving practice.')
        if self.app.context.mode != 'OBJECT':
            with bpy.context.temp_override(window=self.app.context.window,
                    area=self.app.context.area, region=self.app.context.region):
                if 'FINISHED' not in bpy.ops.object.mode_set(mode='OBJECT'):
                    raise ValueError('Return to Object Mode before leaving practice.')

    def _native_evaluate(self: JourneyController) -> Evaluation:
        identity = self.native_identity()
        if identity is None or not self._native_binding:
            raise ValueError('Prepare the native practice before checking your work.')
        snapshot = capture_native_snapshot(self.app.context, self._scene, self._native_binding,
                                           render_evidence=self._native_render)
        result = evaluate(*identity, snapshot)
        if self.notice == self._native_reason:
            self.notice = result.reason
        self._native_reason, self._native_match = result.reason, result.matched
        return result

    def _native_poll(self: JourneyController) -> None:
        if self.native_identity() is None or self.step is None or self.step.capability_id != 'native.observe':
            return
        if not self._native_binding or monotonic() < self._native_next_poll:
            return
        self._native_next_poll = monotonic() + .5
        self._native_evaluate()

    def _perform_native(self: JourneyController) -> bool:
        identity = self.native_identity()
        if identity is None:
            return False
        skill, challenge = identity
        step, attempt = self.step, self.attempt
        event = step.event_for(attempt.mode)
        root = self.store.checkpoint_dir()
        if step.capability_id == 'native.prepare':
            if not self._native_binding:
                self._native_binding = prepare_native_scene(self._scene, skill, challenge)
            if not (root / 'native-entry.json').is_file():
                self._scene.save_checkpoint(root / 'native-entry.json')
            self._save_state(native_binding=self._native_binding,
                             native_hint_level=persisted_hint_level(attempt.checkpoint))
            if self._native_render is None:
                self._native_open_receipts()
            self._scene.save_checkpoint(root / 'resume.json')
            self._record(event)
        elif step.capability_id == 'native.observe':
            result = self._native_evaluate()
            if not result.matched:
                self.notice = result.reason
                return True
            self._scene.save_checkpoint(root / 'resume.json')
            self._native_store_receipts()
            self._save_state(native_verified=dict(skill=skill, challenge=challenge,
                evidence=result.evidence, verification='observed',
                assisted=bool(persisted_hint_level(attempt.checkpoint))))
            self._record(event)
        elif step.capability_id in {'native.save', 'native.finish'}:
            result = self._native_evaluate()
            if not result.matched:
                self.notice = 'Your result has changed. Meet the practice goal before saving or finishing.'
                self.error = result.reason
                return True
            if step.capability_id == 'native.save':
                path = root / 'exports' / (skill + '-' + uuid4().hex[:8] + '.blend')
                self._scene.export_project(path)
                if self._native_render is not None:
                    self._native_render.record_project(path)
                    self._native_store_receipts()
                self._scene.save_checkpoint(root / 'resume.json')
                self._save_state(project=str(path), native_project_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                self._record(event, artifact_id=str(path))
            else:
                path = Path(str(attempt.checkpoint.get('project', '')))
                if not path.is_file() or path.stat().st_size <= 12:
                    raise ValueError('Save your editable practice project before finishing.')
                if hashlib.sha256(path.read_bytes()).hexdigest() != attempt.checkpoint.get('native_project_sha256'):
                    raise ValueError('The saved practice project has changed. Restore it or save a new verified copy.')
                if self._native_render is not None:
                    receipt = self._native_render.payload()
                    if (receipt.get('project_sha256') != attempt.checkpoint.get('native_project_sha256')
                            or Path(str(receipt.get('project_path', ''))).resolve() != path.resolve()):
                        raise ValueError('The render has changed since the project was saved. Save the verified project again before finishing.')
                self._record(event)
        return True

    def save_native_render(self: JourneyController) -> None:
        def save() -> None:
            if self.native_identity() is None or self._native_render is None:
                return
            if self.step is None or self.step.capability_id not in {'native.observe', 'native.save', 'native.finish'}:
                return
            path = self.store.checkpoint_dir() / 'exports' / ('render-' + uuid4().hex[:8] + '.png')
            self._native_render.save_completed_render(path)
            self._native_store_receipts()
            self._save_state(preview=str(path))
            self.notice = 'Your rendered image is saved. Check the result to continue.'
        self._request(save)

    def resave_native_project(self: JourneyController) -> None:
        def save() -> None:
            if self.native_identity() is None or self.step is None or self.step.capability_id != 'native.finish':
                return
            result = self._native_evaluate()
            if not result.matched:
                raise ValueError(result.reason)
            path = Path(str(self.attempt.checkpoint.get('project', '')))
            expected = self.store.checkpoint_dir() / 'exports'
            if (not path.is_absolute() or path.is_symlink() or path.parent.resolve() != expected.resolve()
                    or path.suffix != '.blend'):
                raise ValueError('Save your editable practice project before finishing.')
            self._scene.export_project(path, overwrite=True)
            if self._native_render is not None:
                self._native_render.record_project(path)
                self._native_store_receipts()
            self._save_state(native_project_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            self.notice = 'Your verified practice project is saved again.'
        self._request(save)

    def show_native_hint(self: JourneyController) -> None:
        def show() -> None:
            identity = self.native_identity()
            if identity is None:
                return
            level = min(3, persisted_hint_level(self.attempt.checkpoint) + 1)
            self._save_state(native_hint_level=level)
            self.help_open = True
        self._request(show)

    def restore_native_step(self: JourneyController) -> None:
        def restore() -> None:
            if self.native_identity() is None or self.step is None or self.step.capability_id != 'native.observe':
                return
            root = self.store.checkpoint_dir()
            entry = root / 'native-entry.json'
            if not entry.is_file():
                raise ValueError('The step checkpoint is unavailable. Pause and restart this practice.')
            self._scene.save_checkpoint(root / ('before-restore-' + uuid4().hex[:8] + '.json'))
            self._native_store_receipts()
            self._native_close()
            try:
                restore_native_checkpoint(self.app.context, self._scene, entry)
                self.app._refresh_fake_context_rna(bpy.context)
                self._save_state(native_render={})
                self._scene.save_checkpoint(root / 'resume.json')
                self._native_match, self._native_reason = False, ''
                self.notice = 'This step is restored. Your previous work was saved in a separate checkpoint.'
            finally:
                self._native_open_receipts()
        self._request(restore)

    def _native_coach(self: JourneyController, view: JourneyCoachView) -> JourneyCoachView:
        identity = self.native_identity()
        if identity is None:
            return view
        skill, challenge = identity
        lesson = get_native_lesson(skill)
        level = persisted_hint_level(self.attempt.checkpoint)
        hint = hint_for(skill, challenge, level) if self.help_open else ''
        instruction = view.instruction
        if self.step.capability_id == 'native.prepare':
            parts = [view.instruction, lesson.prerequisite]
            if not challenge:
                parts.append(lesson.concept)
            instruction = '\n\n'.join(_T(part) for part in parts)
        verification = _T(('Independent challenge · Help used' if level else 'Independent challenge') if challenge else 'Guided Blender practice')
        if self.step.capability_id == 'native.observe':
            verification += ' · ' + _T('Ready to check' if self._native_match else 'Checked against the real Blender scene')
        return replace(view, instruction=instruction, hint=hint, verification=verification, target_unavailable='',
            note=view.note or self._native_reason if self.step.capability_id == 'native.observe' else view.note)
