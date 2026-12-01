"""Main-thread training integration with the ordinary Genesis composer."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d

from ..agent.attachment_inputs import PendingAttachment
from ..local_references.scene import capture_scene_reference, pick_scene_reference
from ..panels.types import AIStudioPanelType
from ..spaces.identity import IDENTITIES, OBJECT_ID_PROP as REFERENCE_OBJECT_ID_PROP, SCENE_ID_PROP as REFERENCE_SCENE_ID_PROP, identity
from . import genesis_bridge
from .journey import JourneyAttempt
from .journey_scene import JourneyScene, OBJECT_ID_PROP, validate_object

if TYPE_CHECKING:
    from ..panels.app import AIStudio


class TrainingGenesisHost:
    """The owner schedules methods on the Studio modal action queue.

    Scene enter/leave and checkpoint persistence belong to JourneyScene and the
    curriculum host. This adapter owns only a separate conversation and returns
    to the prior one through the existing draft-preserving switching API.
    """
    def __init__(self, app: AIStudio, attempt: JourneyAttempt, scene: JourneyScene) -> None:
        self.app, self.attempt, self.scene = app, attempt, scene
        self.session_id = attempt.session_id
        self.previous_session_id = ""
        self.previous_input_text = ""
        self.previous_panel = app.active_panel
        self.active = False
        self.reference_attachment_id = ""
        self.sign_attachment_id = ""
        self.sign_object_id = ""
        self.sign_reference_object_id = ""
        self.generic_attachment_id = ""
        self.generic_object_id = ""
        self.generic_reference_object_id = ""

    def enter(self, live: bool = False, *, generic: bool = False, draft_text: str = "") -> str:
        panel = self.app.agent_panel
        if not self.active:
            if not panel._session_id:
                # Genesis creates its project conversation lazily on first
                # draw. Bind that source before activating the training chat,
                # otherwise the next draw after pause reopens the training
                # session through the ordinary project-session recovery path.
                unbound_text = panel._input_text
                panel._current_session()
                if unbound_text:
                    panel._input_text = unbound_text
                    panel._composer_workflow.save(panel._session_id)
            self.previous_session_id = panel._session_id
            self.previous_input_text = panel._input_text
            self.previous_panel = self.app.active_panel
        prepared = genesis_bridge.prepare_session(
            panel.service, lesson_id=self.attempt.course_id, attempt_id=self.attempt.attempt_id,
            owner_id=self.attempt.owner_id, scene_id=self.scene.scene_id,
            existing_session_id=self.session_id, live=live, generic=generic,
            draft_text=draft_text, manual=self.scene.manual)
        self.session_id = prepared.session_id
        session = panel.service.get_session(self.session_id)
        previous = session.tool_scope.get("return_session_id", "")
        if (prepared.resumed and self.previous_session_id == self.session_id
                and isinstance(previous, str) and previous != self.session_id):
            self.previous_session_id = previous
        elif self.previous_session_id != self.session_id:
            with session.transcript.lock:
                session.tool_scope = dict(session.tool_scope, return_session_id=self.previous_session_id)
            panel.service.store.save(session, strict=True)
        panel._switch_session(self.session_id)
        self.app.select_active_panel(AIStudioPanelType.AI_AGENT)
        panel._focus_input = True
        self.active = True
        self._restore_attachment_ids()
        return self.session_id

    def _restore_attachment_ids(self) -> None:
        panel = self.app.agent_panel
        session = panel.service.get_session(self.session_id)
        items = (*panel._pending_attachments.get(self.session_id, ()),
                 *(session.attachments.values() if session is not None else ()))
        image = next((item for item in items if item.name == "Training reference · street corner shop"), None)
        if image is not None:
            self.reference_attachment_id = image.id
        reference_target = session.tool_scope.get("reference_training_object_id", "") if session is not None else ""
        if reference_target and any(item.get("id") == reference_target for item in self.scene.snapshot().get("objects", ())):
            target = self.scene.object_for_id(reference_target)
            self.generic_object_id = reference_target
            self.generic_reference_object_id = identity(target, REFERENCE_OBJECT_ID_PROP)
            attached = next((item for item in items if item.local_reference.get("source_object_id") == self.generic_reference_object_id), None)
            if attached is not None:
                self.generic_attachment_id = attached.id
        if not any(item.get("role") == "sign" for item in self.scene.snapshot().get("objects", ())):
            return
        sign = self.scene.object_for_role("sign")
        self.sign_object_id = str(sign[OBJECT_ID_PROP])
        self.sign_reference_object_id = identity(sign, REFERENCE_OBJECT_ID_PROP)
        local = next((item for item in items if item.local_reference.get("source_object_id") == self.sign_reference_object_id), None)
        if local is not None:
            self.sign_attachment_id = local.id

    def _require_active(self) -> None:
        if not self.active or not self.session_id or self.app.agent_panel._session_id != self.session_id:
            raise ValueError("Return to the training conversation before attaching a reference")
        self.scene.snapshot()

    def attach_reference(self, path: str | Path) -> str:
        self._require_active()
        source = Path(path)
        if not source.is_file() or source.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            raise ValueError("The training reference image is unavailable")
        panel = self.app.agent_panel
        previous = next((item for item in panel._pending_attachments.get(self.session_id, ())
                         if item.path == str(source) and not item.local_reference), None)
        if previous is not None:
            self.reference_attachment_id = previous.id
            return previous.id
        item = PendingAttachment(str(source), name="Training reference · street corner shop")
        panel.append_card_attachments(self.session_id, (item,))
        panel._composer_workflow.save(self.session_id)
        attached = next((value for value in panel._pending_attachments.get(self.session_id, ())
                         if value.path == str(source)), None)
        if attached is None:
            raise ValueError("The training image could not be attached")
        self.reference_attachment_id = attached.id
        return attached.id

    def attach_selected_sign(self) -> str:
        """Capture a real visible normal-mesh surface; never invent a reference."""
        attachment_id = self.attach_selected_object("sign")
        self.sign_attachment_id = self.generic_attachment_id
        self.sign_object_id = self.generic_object_id
        self.sign_reference_object_id = self.generic_reference_object_id
        return attachment_id

    def attach_selected_object(self, role: str = "", *, object_id: str = "") -> str:
        """Quote only the selected owned mesh through the ordinary capture pipeline."""
        self._require_active()
        panel = self.app.agent_panel
        context = self.app.context
        if context.window is None or context.area is None or context.area.type != "VIEW_3D":
            raise ValueError("Open the practice in a 3D View before capturing its object")
        region = next((item for item in context.area.regions if item.type == "WINDOW"), None)
        if region is None:
            raise ValueError("The training viewport is unavailable")
        sign = self.scene.object_for_id(object_id) if object_id else self.scene.object_for_role(role)
        if sign.type != "MESH":
            raise ValueError("Select an owned practice mesh before capturing a reference")
        layer = context.window.view_layer
        if layer.objects.active != sign or not sign.select_get(view_layer=layer):
            raise ValueError("Select the intended practice object first")
        validate_object(self.scene.scene, sign, self.attempt.owner_id, self.attempt.attempt_id)
        IDENTITIES.ensure(bpy.data.scenes, REFERENCE_SCENE_ID_PROP)
        IDENTITIES.ensure(bpy.data.objects, REFERENCE_OBJECT_ID_PROP)
        self.generic_object_id = str(sign[OBJECT_ID_PROP])
        self.generic_reference_object_id = identity(sign, REFERENCE_OBJECT_ID_PROP)
        session = panel.service.get_session(self.session_id)
        with session.transcript.lock:
            session.tool_scope = dict(session.tool_scope, reference_training_object_id=self.generic_object_id)
        panel.service.store.save(session, strict=True)
        existing = next((item for item in panel._pending_attachments.get(self.session_id, ())
                         if item.local_reference.get("source_object_id") == self.generic_reference_object_id), None)
        if existing is not None:
            self.generic_attachment_id = existing.id
            return existing.id
        with bpy.context.temp_override(window=context.window, area=context.area, region=region):
            active_context = bpy.context
            location = location_3d_to_region_2d(region, active_context.region_data, sign.matrix_world.translation)
            if location is None:
                raise ValueError("The object is outside the view; focus it and try again")
            pick = pick_scene_reference(active_context, (float(location.x), float(location.y)))
            if pick.local_reference.get("source_object_id") != self.generic_reference_object_id:
                raise ValueError("The target is obscured; orbit the view until its surface is visible")
            capture_dir = panel.service.store.directory / f"{self.session_id}.assets" / "training-local"
            capture = capture_scene_reference(active_context, pick, capture_dir)
        handle = self.app.local_references.capture_frozen_job(
            capture.image_path, capture.metadata, point=capture.image_point,
            label="训练招牌" if role == "sign" else "训练对象", session_id=self.session_id)
        if handle is None:
            raise ValueError("The local object reference could not enter the composer")
        self.generic_attachment_id = handle.attachment_id
        return self.generic_attachment_id

    def observe(self) -> dict:
        result = genesis_bridge.observe_session(
            self.app.agent_panel.service, self.session_id, attempt_id=self.attempt.attempt_id,
            owner_id=self.attempt.owner_id, scene_id=self.scene.scene_id)
        if result.get("status") in {"missing", "wrong_attempt"}:
            return dict(result, reference_ready=False, sign_reference_ready=False, sign_object_id="",
                        generic_reference_ready=False, generic_object_id="")
        panel = self.app.agent_panel
        pending = tuple(panel._pending_attachments.get(self.session_id, ()))
        session = panel.service.get_session(self.session_id)
        sent = tuple(session.attachments.values()) if session is not None else ()
        result["reference_ready"] = any(item.id == self.reference_attachment_id and Path(item.path).is_file()
                                        for item in (*pending, *sent)) if self.reference_attachment_id else False
        result["sign_reference_ready"] = any(
            item.id == self.sign_attachment_id and Path(item.path).is_file()
            and item.local_reference.get("source_object_id") == self.sign_reference_object_id
            and item.local_reference.get("source_kind") == "model" for item in (*pending, *sent)
        ) if self.sign_attachment_id else False
        result["sign_object_id"] = self.sign_object_id
        result["generic_reference_ready"] = any(
            item.id == self.generic_attachment_id and Path(item.path).is_file()
            and item.local_reference.get("source_object_id") == self.generic_reference_object_id
            and item.local_reference.get("source_kind") == "model" for item in (*pending, *sent)
        ) if self.generic_attachment_id else False
        result["generic_object_id"] = self.generic_object_id
        return result

    def freeze(self) -> bool:
        """Stop new training writes without switching the learner's composer."""
        if not self.session_id:
            return True
        return genesis_bridge.pause_session(self.app.agent_panel.service, self.session_id)

    def pause(self) -> bool:
        if not self.session_id:
            return True
        panel = self.app.agent_panel
        if not self.freeze():
            return False
        if panel._session_id == self.session_id:
            panel._composer_workflow.save(self.session_id)
            if self.previous_session_id and panel.service.get_session(self.previous_session_id) is not None:
                panel._switch_session(self.previous_session_id)
            elif not self.previous_session_id:
                # _switch_session requires a real Session. A pre-session
                # composer is a valid original UI state and must stay empty.
                panel.cancel_local_send(self.session_id, "Training was paused; review this draft before sending")
                panel._session_id = ""
                panel._input_text = self.previous_input_text
                panel._view.on_session_switch()
                panel._composer_media.close()
                panel._current_speaker.close()
            self.app.select_active_panel(self.previous_panel)
        self.active = False
        return True
