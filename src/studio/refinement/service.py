"""Host-owned scene/refinement drafts, reusing quoted generation services.

No generation is submitted by a stage transition. The source target is frozen
before reference preparation and never replaced with the current selection.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from ..scene_actions.service import _main_thread
from ..scene_actions.forge import ForgeService
from ..scene_actions.generation_draft import GenerationDraftService
from ..gui.asset_drag_payload import AssetDragPayload, iter_asset_leaves, group_asset_payloads
from .preferences import preferred_model_key, preset_prompt, WORKSHOP_PRESETS
from ..core.source_locations import merge_source_locations
from ...logger import logger


_IN_FLIGHT = frozenset({"submitting", "running", "uncertain"})
_PROMPTS = {
    "preserve": (
        "Produce a detailed reference image of this single isolated asset for 3D modeling. "
        "Keep its silhouette, proportions, orientation and number of parts. Improve material "
        "and surface detail without adding objects, a pedestal, labels or a collage. Use a "
        "clean neutral background. Preserve the source style and palette."
    ),
    "creative": (
        "Redesign this single isolated asset as a detailed reference for 3D modeling. "
        "Keep its intended function and a clear readable silhouette. Apply the requested "
        "creative changes. Use a clean neutral background, no collage, labels or extra objects."
    ),
}


class RefinementModelDraft(GenerationDraftService):
    """Prefer actual Tripo provider metadata without overriding user choices."""

    def _select_default(self):
        if not self.busy and not any(self.key_for(model) == self._model_key for model in self.models):
            candidates = [model for model in self.models
                          if str(model.get("provider", "")).strip().casefold() == "tripo"]
            if candidates:
                chosen = next((model for model in candidates if model.get("is_service_default")), candidates[0])
                # Keep the type-level preferred model authoritative; Tripo is
                # only the legacy fallback when no preference was configured.
                if not self.preferred_model:
                    self._model_key = self.key_for(chosen)
        super()._select_default()


class RefinementService:
    def __init__(self, app, *, generation=None, actions_factory=None,
                 login_check=None, versions=None, scene_api=None, runtime=None,
                 config=None):
        self.app = app
        self._generation = generation
        self._actions_factory = actions_factory
        self._login_check = login_check
        self._versions_api = versions
        self._scene_api = scene_api
        self._runtime_api = runtime
        self._config = config
        self._closed = False
        self._snapshot = None
        self._pending_model_reference = None
        self._original_reference = None
        self._scene_was_running = False
        self._pending_slot = None
        self._scene_overview = None
        self.scene_slots = ()
        self.kind = "refine_model"
        self.stage = "reference"
        self.target = None
        self.scene_snapshot = None
        self.scene_session_id = ""
        self.scene_id = ""
        self.version_id = ""
        self.version_mode = "original"
        self.mode = "preserve"
        self.prompt = ""
        self.reference_route = "enhance"
        self.key_refinement = False
        self.key_limit = 3
        self.error = ""
        self.message = ""
        self._create_services()

    def _create_services(self):
        image_preferred = self._preferred_for("image")
        model_preferred = self._preferred_for("model")
        kwargs = dict(generation=self._generation, login_check=self._login_check,
                      submission_check=self._validate_spend)
        if self._actions_factory is not None:
            kwargs["actions_factory"] = self._actions_factory
        self.image = ForgeService(self.app, preferred_model=image_preferred, **kwargs)
        self.model = RefinementModelDraft(self.app, "MODEL_GENERATION", preferred_model=model_preferred, **kwargs)
        self.image.update(mode="replicate", prompt=_PROMPTS[self.mode])

    def _preferred_for(self, kind):
        # The workbench is constructed before AgentPanel. Resolve its shared
        # configuration when opening/resetting a draft, without loading files
        # in draw or creating a second, stale AgentConfig instance.
        config = self._config
        if config is None:
            panel = getattr(self.app, "agent_panel", None)
            config = getattr(getattr(panel, "service", None), "config", None)
        return preferred_model_key(config, kind)

    @property
    def preferred_model(self):
        """Current type-level model key used by this workshop task."""
        return self._preferred_for("image" if self.kind == "image_to_scene" else "model")

    @property
    def preferred_model_label(self):
        selected = self.image.selected_model if self.kind == "image_to_scene" else self.model.selected_model
        return str((selected or {}).get("model_name") or self.preferred_model or "")

    @property
    def presets(self):
        return WORKSHOP_PRESETS.get(self.kind, ())

    def apply_preset(self, preset="detail", *, custom_prompt="", auto_quote=True):
        """Apply a one-click workshop preset and optionally estimate credits."""
        _main_thread()
        if not self._alive() or self.busy:
            return False
        instruction = str(custom_prompt or "").strip() or preset_prompt(self.kind, preset)
        if self.kind == "refine_model":
            if not self.update(mode="preserve", prompt=instruction):
                return False
            if auto_quote and self.stage in {"image", "model"}:
                return self.prepare_quote(self.stage)
            return True
        self.prompt = instruction
        if auto_quote:
            # Genesis scene creation has its own asynchronous cost; this keeps
            # the preset interaction immediate while preserving that pipeline.
            return True
        return True

    def _versions(self):
        if self._versions_api is None:
            from . import versions
            self._versions_api = versions
        return self._versions_api

    def _validate_spend(self):
        if not self._alive() or self.kind != "refine_model" or self.target is None:
            raise ValueError("The refinement target is unavailable")
        return self._versions().validate_target(self.target)

    def _scenes(self):
        if self._scene_api is None:
            from . import image_scene
            self._scene_api = image_scene
        return self._scene_api

    def _runtime(self):
        if self._runtime_api is None:
            from ..agent.runtime.service import AgentService
            self._runtime_api = AgentService.get_instance()
        return self._runtime_api

    @property
    def attachments(self):
        return self.image.attachments

    @property
    def scene_attachments(self):
        if self.kind == "image_to_scene" and self._scene_overview:
            return self._scene_overview.get("board_attachments", self.attachments)
        return self.attachments

    @property
    def has_scene_overview(self):
        return bool(self._scene_overview and self.kind != "image_to_scene")

    @property
    def logged_in(self):
        return self.image.logged_in

    @property
    def busy(self):
        return bool(self.image.busy or self.model.busy or self.model.phase in _IN_FLIGHT
                    or self.image.phase in _IN_FLIGHT or self.stage == "scene_running" or self._pending_slot)

    @property
    def can_reset(self):
        return not self.busy and self.image.phase != "uncertain" and self.model.phase != "uncertain"

    def accepts(self, action_id):
        return not self._closed and action_id in {"refine_model", "image_to_scene"}

    def _alive(self):
        return not self._closed and not self.app.is_closed() and not self.app.should_exit()

    def _resolve_objects(self, snapshot):
        # Snapshot pointer and per-object asset identities prevent selection and
        # same-name fallback after a scene switch while a UI action is queued.
        context = self.app.context
        if context.scene.as_pointer() != snapshot.scene_identity:
            raise ValueError("Return to the source space before preparing refinement")
        from ...utils.asset_transfer import _source_object
        objects = []
        for item in iter_asset_leaves(snapshot.payload):
            references = item.scene_objects or ((item.scene_object, item.asset_id),)
            for name, identity in references:
                if not name or not identity.startswith("scene:"):
                    raise ValueError("Refinement requires an existing scene object")
                obj = _source_object(context, replace(item, scene_object=name, asset_id=identity))
                if obj not in objects:
                    objects.append(obj)
        return objects

    def open_snapshot(self, snapshot, action_id="refine_model", *, new_attempt=False):
        _main_thread()
        if not self._alive() or not self.accepts(action_id):
            return False
        if not self.can_reset:
            self.error = "A refinement task is still active. Finish or cancel it before choosing another target."
            return False
        try:
            objects = self._resolve_objects(snapshot)
            target = scene = None
            crop = None
            slot_root = None
            crop_warning = ""
            if action_id == "image_to_scene":
                if len(objects) != 1 or snapshot.payload.media_kind != "image":
                    raise ValueError("Choose one image board to create a scene")
                scene = self._scenes().prepare_board(self.app.context, objects[0])
            else:
                if any(item.media_kind != "model" for item in iter_asset_leaves(snapshot.payload)):
                    raise ValueError("Choose static models to refine")
                versions = self._versions()
                existing = versions.record_for_object(objects[0]) if len(objects) == 1 else None
                if existing and not new_attempt:
                    self.image.close()
                    self.model.close()
                    self._create_services()
                    self.kind, self.target, self._snapshot = action_id, existing["target"], snapshot
                    self.version_id, self.version_mode = existing["id"], existing["mode"]
                    self.stage, self.error, self.message = "result", "", "Retained refinement versions restored"
                    return True
                if len(objects) == 1:
                    slot = self._scenes().slot_for_object(objects[0])
                    if slot:
                        from ..spaces.identity import OBJECT_ID_PROP
                        roots = [obj for obj in self.app.context.scene.objects
                                 if obj.get(OBJECT_ID_PROP) == slot["object_id"]]
                        if len(roots) != 1:
                            raise ValueError("The scene asset slot is unavailable or duplicated")
                        objects = roots
                        slot_root = objects[0]
                        try:
                            crop = self._scenes().get_slot_reference(slot_root)
                        except (ValueError, OSError, RuntimeError):
                            crop_warning = "The source crop is unavailable. An isolated model view is used instead."
                target = versions.capture_target(self.app.context, objects)
            self.image.close()
            self.model.close()
            self._create_services()
            self.kind, self.target, self.scene_snapshot = action_id, target, scene
            self.stage = "reference"
            self.error = self.message = self.version_id = self.scene_session_id = self.scene_id = ""
            self.version_mode = "original"
            self.scene_slots = ()
            if scene:
                self._scene_overview = None
            self._snapshot = snapshot
            self._original_reference = self._pending_model_reference = None
            self.reference_route = "enhance" if target else "direct"
            # A multi-model selection is one deliberate refinement unit. Render
            # it together rather than sending unrelated views as one Tripo job.
            if target and snapshot.payload.items:
                snapshot = replace(snapshot, payload=group_asset_payloads(snapshot.payload.items))
            if crop:
                self.reference_route = "direct"
                self.message = "Review this source crop for occlusion and neighboring objects before generating."
                accepted = self.image.add_payload(AssetDragPayload("image", crop["path"],
                    label="Scene reference region", source_locations=merge_source_locations(
                        snapshot.source_locations, crop["source_locations"])))
            elif slot_root is not None:
                # A clicked primitive belongs to the whole asset slot. When its
                # source crop cannot be used, render the root, not just that part.
                owner = self.image._actions
                root_snapshot = owner.capture(self.app.context, objects=[slot_root])
                try:
                    accepted = self.image.add_snapshot(replace(root_snapshot, viewport=snapshot.viewport))
                finally:
                    owner.release(root_snapshot)
                self.message = crop_warning
            else:
                accepted = self.image.add_snapshot(snapshot)
            if not accepted:
                self.error = self.image.error or "Could not prepare refinement reference"
            return bool(accepted)
        except Exception as exc:
            self.error = str(exc)
            logger.exception("Cannot open refinement target")
            return False

    def update(self, *, mode=None, prompt=None, reference_route=None,
               key_refinement=None, key_limit=None):
        _main_thread()
        if not self._alive() or self.busy:
            return False
        if mode is not None and mode not in _PROMPTS:
            return False
        if reference_route is not None and reference_route not in {"direct", "enhance"}:
            return False
        if key_limit is not None and (type(key_limit) is not int or not 1 <= key_limit <= 3):
            return False
        if prompt is not None and len(prompt) > 12000:
            self.error = "Refinement instructions are too long"
            return False
        for name, value in (("mode", mode), ("prompt", prompt), ("reference_route", reference_route),
                            ("key_refinement", key_refinement), ("key_limit", key_limit)):
            if value is not None:
                setattr(self, name, value)
        self.image.update(mode="replicate", prompt=_PROMPTS[self.mode] + "\n\n" + self.prompt)
        self.error = ""
        return True

    def _reference_payload(self):
        if not self.attachments:
            raise ValueError("Prepare a reference before refining")
        if len(self.attachments) != 1:
            raise ValueError("Refinement needs one isolated asset reference")
        from ..agent.attachment_inputs import pending_attachment_payload
        return pending_attachment_payload(self.attachments[0])

    def set_reference_payload(self, payload):
        """Replace only the reference; a drag never changes the frozen target."""
        _main_thread()
        if not self._alive() or self.busy or self.kind != "refine_model" or self.target is None:
            return False
        if payload.media_kind != "image" or payload.items or payload.group_items:
            self.error = "Use one isolated image as the refinement reference"
            return False
        payload = replace(payload, source_locations=merge_source_locations(
            getattr(self._snapshot, "source_locations", ()), payload.source_locations))
        if not self.image.clear():
            return False
        self.stage, self.reference_route = "reference", "direct"
        return self.image.add_payload(payload)

    def begin_model(self):
        _main_thread()
        if not self._alive() or self.busy or self.target is None:
            return False
        try:
            return self._load_model_reference(self._reference_payload())
        except Exception as exc:
            self.error = str(exc)
            return False

    def begin_image(self):
        _main_thread()
        if not self._alive() or self.busy or self.target is None or not self.attachments:
            return False
        self.stage, self.reference_route, self.error = "image", "enhance", ""
        if not self.image.models and not self.image.catalog_loading:
            self.image.refresh_models()
        return True

    def back_to_reference(self):
        _main_thread()
        if not self._alive() or self.busy:
            return False
        self.stage, self.error = "reference", ""
        return True

    def use_refined_image(self, index=0):
        _main_thread()
        if not self._alive() or self.busy or self.target is None:
            return False
        if not 0 <= index < len(self.image.results):
            self.error = "Wait for a completed reference image"
            return False
        return self._load_model_reference(self.image.results[index])

    def _load_model_reference(self, payload):
        if not Path(payload.path).is_file():
            self.error = "The refinement reference is unavailable"
            return False
        # Keep completed history but start a clean explicit draft on transition.
        # No quote or submission is carried across a reference change.
        self.model.close()
        kwargs = dict(generation=self._generation, login_check=self._login_check,
                      submission_check=self._validate_spend)
        if self._actions_factory is not None:
            kwargs["actions_factory"] = self._actions_factory
        self.model = RefinementModelDraft(self.app, "MODEL_GENERATION",
                                          preferred_model=self._preferred_for("model"), **kwargs)
        if not self.model.add_payload(payload):
            self.error = self.model.error
            return False
        self.model.refresh_models()
        self.stage, self.error = "model", ""
        self.message = "Reference ready. Review the model cost before generating."
        return True

    def stage_result(self, index=0):
        _main_thread()
        if not self._alive() or self.busy or self.target is None:
            return False
        if not 0 <= index < len(self.model.results):
            self.error = "Wait for a completed model result"
            return False
        try:
            result = self.model.results[index]
            target = dict(self.target, task_id=result.task_id, source_locations=result.source_locations)
            self.version_id = self._versions().run_stage_operator(self.app.context, target, result.path)
            self.version_mode = "preview"
            self.stage, self.error = "result", ""
            self.message = "Compare the original and refined model, then choose which version to keep."
            scene_id = target.get("scene_id")
            spaces = getattr(self.app, "spaces", None)
            if scene_id and spaces is not None and spaces.current_id != scene_id:
                spaces.request_enter(scene_id)
            return bool(self.version_id)
        except Exception as exc:
            self.error = str(exc)
            logger.exception("Cannot stage refinement result")
            return False

    def prepare_quote(self, stage=None):
        return self._generation_action("prepare_quote", stage)

    def submit(self, stage=None):
        return self._generation_action("submit", stage)

    def _generation_action(self, action, stage):
        _main_thread()
        if not self._alive() or self.kind != "refine_model" or self.target is None:
            return False
        stage = stage or self.stage
        if stage not in {"image", "model"}:
            return False
        try:
            self._versions().validate_target(self.target)
            self.error = ""
            return bool(getattr(self.image if stage == "image" else self.model, action)())
        except Exception as exc:
            self.error = str(exc)
            return False

    def switch_version(self, mode):
        _main_thread()
        if not self._alive() or not self.version_id or mode not in {"original", "preview", "apply", "revert"}:
            return False
        try:
            self._versions().run_version_operator(self.app.context, self.version_id, mode)
            self.version_mode = mode
            self.error = ""
            self.message = {"original": "Showing original model", "preview": "Showing refined model",
                            "apply": "Refined model adopted. The original version is preserved.",
                            "revert": "Original model restored"}[mode]
            return True
        except Exception as exc:
            self.error = str(exc)
            return False

    def start_scene(self):
        _main_thread()
        if not self._alive() or self.busy or not self.scene_snapshot:
            return False
        try:
            instructions = self.prompt.strip()
            if self.key_refinement:
                instructions += (f"\nRecommend at most {self.key_limit} key assets for separate high-detail "
                    "refinement and assign reference regions to them. Reuse repeated assets. "
                    "Do not submit image or Tripo generation jobs; the user reviews their references and quotes separately.")
            else:
                instructions += "\nCreate the editable scene first. Do not submit image or model generation jobs."
            self.scene_session_id = self._scenes().start_genesis(
                self._runtime(), self.scene_snapshot, instructions=instructions,
                key_refinement=self.key_refinement, key_limit=self.key_limit)
            self.stage, self.error = "scene_running", ""
            self._scene_was_running = True
            self.message = "Scene creation started. Follow its steps in Agent Mode."
            return bool(self.scene_session_id)
        except Exception as exc:
            self.error = str(exc)
            return False

    def poll(self):
        _main_thread()
        if not self._alive():
            return
        self.image.poll()
        self.model.poll()
        if self._pending_slot:
            slot_id, scene_id = self._pending_slot
            if not getattr(self.app.spaces, "pending", False):
                self._pending_slot = None
                if self.app.spaces.current_id == scene_id:
                    self.refine_slot(slot_id)
                else:
                    self.error = self.app.spaces.message or "Could not enter the source space"
        if self.stage == "scene_running":
            runtime = self._runtime()
            if not runtime.is_running(self.scene_session_id):
                if runtime.is_waiting_for_user(self.scene_session_id):
                    self.message = "Agent Mode needs your response. Open the conversation to continue."
                    return
                result = self._scenes().request_result(self.scene_snapshot["request_id"])
                self.scene_id = str((result or {}).get("scene_id", ""))
                self.scene_slots = tuple(self._scenes().recommended_slots(
                    (result or {}).get("slots", ()), self.key_limit)) if self.key_refinement else ()
                self.stage = "scene_ready" if self.scene_id else "reference"
                self.message = "Scene ready. Enter the linked space to refine key assets." if self.scene_id else ""
                if not self.scene_id:
                    self.error = "Scene creation did not finish. Open Agent Mode to inspect the result or retry."
                else:
                    self._scene_overview = dict(scene_snapshot=self.scene_snapshot,
                        scene_session_id=self.scene_session_id, scene_id=self.scene_id, scene_slots=self.scene_slots,
                        board_attachments=tuple(self.attachments))

    def return_to_scene(self):
        _main_thread()
        if not self._alive() or self.busy or not self._scene_overview:
            return False
        self.kind, self.stage = "image_to_scene", "scene_ready"
        for name, value in self._scene_overview.items():
            if name != "board_attachments":
                setattr(self, name, value)
        self.error, self.message = "", "Choose another scene asset to refine"
        return True

    def new_refinement(self):
        _main_thread()
        if not self._alive() or self.busy or not self.version_id:
            return False
        try:
            from ..spaces.identity import OBJECT_ID_PROP, SCENE_ID_PROP
            context = self.app.context
            if context.scene.get(SCENE_ID_PROP) != self.target["scene_id"]:
                raise ValueError("Return to the source space before preparing refinement")
            wanted = set(self.target["object_ids"])
            objects = [obj for obj in context.scene.objects if obj.get(OBJECT_ID_PROP) in wanted]
            if len(objects) != len(wanted):
                raise ValueError("The original refinement model no longer exists")
            if not self.switch_version("original"):
                return False
            roots = [obj for obj in objects if obj.parent not in objects]
            actions = self.app.scene_actions.service
            captured = actions.capture(context, objects=roots)
            try:
                return self.open_snapshot(captured, new_attempt=True)
            finally:
                actions.release(captured)
        except Exception as exc:
            self.error = str(exc)
            return False

    def enter_scene(self):
        _main_thread()
        if not self._alive() or not self.scene_id or self.busy:
            return False
        return bool(self.app.spaces.request_enter(self.scene_id))

    def refine_slot(self, slot_id):
        _main_thread()
        if not self._alive() or self.busy:
            return False
        try:
            slot = next((item for item in self.scene_slots if item["slot_id"] == slot_id), None)
            if slot is None:
                raise ValueError("The selected scene asset is unavailable")
            import bpy
            from ..spaces.identity import OBJECT_ID_PROP, SCENE_ID_PROP
            scenes = [scene for scene in bpy.data.scenes if scene.get(SCENE_ID_PROP) == slot["scene_id"]]
            if len(scenes) != 1:
                raise ValueError("The source space is unavailable")
            if self.app.context.scene != scenes[0]:
                if not self.app.spaces.request_enter(slot["scene_id"]):
                    raise ValueError("Wait for the current space operation to finish")
                self._pending_slot = (slot_id, slot["scene_id"])
                return True
            objects = [obj for obj in scenes[0].objects if obj.get(OBJECT_ID_PROP) == slot["object_id"]]
            if len(objects) != 1:
                raise ValueError("The scene asset slot is unavailable or duplicated")
            actions = self.app.scene_actions.service
            snapshot = actions.capture(self.app.context, objects=objects)
            try:
                accepted = self.open_snapshot(snapshot)
                if accepted and self.stage != "result":
                    self.update(mode="preserve", prompt=str(slot.get("refinement_reason", "")))
                return accepted
            finally:
                actions.release(snapshot)
        except Exception as exc:
            self.error = str(exc)
            return False

    def cancel(self):
        """Cancel local preparation; running cloud jobs use the existing facade."""
        _main_thread()
        if not self._alive():
            return False
        if self.stage == "scene_running":
            self._scenes().cancel_scene_request(self.scene_snapshot["request_id"])
            self._runtime().stop(self.scene_session_id)
            self.message = "Stopping scene creation"
            return True
        changed = self.image.cancel_preparation() or self.model.cancel_preparation()
        for service in (self.image, self.model):
            if service.task_id and service.phase == "running":
                try:
                    from ..tasks.task import TaskManager
                    if TaskManager.get_instance().cancel_task(service.task_id):
                        self.message = "Cancellation requested. Waiting for the task status."
                        changed = True
                    else:
                        self.message = "The task is already finished or cannot be cancelled. Check generation history."
                except Exception as exc:
                    self.error = str(exc)
        return bool(changed)

    def close(self):
        _main_thread()
        if self._closed:
            return
        if self.stage == "scene_running" and self.scene_snapshot:
            self._scenes().cancel_scene_request(self.scene_snapshot["request_id"])
            self._runtime().stop(self.scene_session_id)
        self._closed = True
        self._pending_slot = None
        self.image.close()
        self.model.close()
