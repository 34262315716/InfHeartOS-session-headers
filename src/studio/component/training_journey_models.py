"""Explicit optional Tripo drafts, durable task results and owned native imports."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from ...i18n import _T
from ..core.image_asset import ImageAssetList
from ..generation.service import GenerationService, PreparedModelGeneration
from ..panels.types import AIStudioPanelType
from ..training.model_bridge import import_training_model
from ..training.model_contract import inspect_model, retain_model

if TYPE_CHECKING:
    from ..core.local_assets import LocalImageAsset
    from .training_journey import JourneyController


class TrainingJourneyModels:
    def _model_reference(self: JourneyController) -> str:
        images = self._capability_images()
        if len(images) != 1:
            raise ValueError("Choose exactly one verified image for this optional model practice")
        return images[0]

    def _stage_model_draft(self: JourneyController) -> None:
        path = self._model_reference()
        self.app.set_scene_mode(False)
        self.app.select_active_panel(AIStudioPanelType.MODEL_GENERATION)
        config = self.app.client.model_config
        if config is None or config.category != "MODEL_GENERATION" or config.request_builder != "TripoV3ModelBuilder":
            models = [model for model in self.app.model_registry.list_models()
                      if model.category == "MODEL_GENERATION" and model.request_builder == "TripoV3ModelBuilder"]
            if not models:
                raise ValueError("No Tripo image-to-model service is configured. Choose another training route or skip this branch.")
            self.app.select_active_client(models[0].model_name, inherit=False)
            config = self.app.client.model_config
        parameter = next((row["name"] for row in config.parameters if row.get("type") == "IMAGE_LIST"), "")
        if parameter != "reference_images":
            raise ValueError("This Tripo service has no supported image reference input")
        assets = ImageAssetList()
        assets.add(path, name=_T("Training reference"))
        if config.get_parameter("input_mode") is not None:
            self.app.client.set_value("input_mode", "Single")
        self.app.client.set_value(parameter, assets)
        self._reference_path, self._reference_parameter = path, parameter
        self._save_state(model_draft_step=f"{self.store.current_course().revision}:{self.step.id}", reference_parameter=parameter)
        self._generation.save()
        self.notice = "The optional Tripo draft is ready. Review the image, model options and cost before submitting."

    def _validate_model_request(self: JourneyController, prepared: PreparedModelGeneration) -> LocalImageAsset:
        image = prepared.image
        if image is None or Path(image.path).resolve() != Path(self._model_reference()).resolve():
            raise ValueError("The model request must use this step's bound reference image")
        return image

    @staticmethod
    def _model_request_summary(prepared: PreparedModelGeneration) -> tuple[str, ...]:
        request = prepared.request
        price = (f"{_T('Estimated credits')}: {prepared.estimated_credits}" if prepared.estimated_credits is not None
                 else _T("Exact cost is unavailable; this request may incur service fees."))
        options = (f"{_T('Face limit')}: {request.face_limit}", f"{_T('Texture type')}: {request.texture_type}",
                   f"{_T('Texture Quality')}: {request.texture_quality}", f"{_T('Auto size')}: {request.auto_size}")
        extra = tuple(f"{key}: {value}" for key, value in request.optional_params().items())
        return (f"{_T('Model')}: {request.model_name}", Path(request.image_path).name, *options, *extra, price,
                _T("A generated model still needs import and visual inspection."),
                _T("Close this summary, then confirm once to submit this request."))

    def _perform_model_capability(self: JourneyController) -> bool:
        if self.step.capability_id == "generation.model":
            if any(task.submission_key == self.step.id for task in self.attempt.tasks):
                self._poll_model_generation()
            elif self.attempt.checkpoint.get("model_draft_step") != f"{self.store.current_course().revision}:{self.step.id}":
                self._stage_model_draft()
            elif self._prepared is None:
                self._prepare_model_generation()
            elif self._submission_reviewed:
                self._submit_model_generation()
            else:
                self.notice = "Confirm the request review before submitting separately."
            return True
        if self.step.capability_id == "scene.import_model":
            self._import_training_model()
            return True
        return False

    def _prepare_model_generation(self: JourneyController) -> None:
        if self.step is None or self.step.capability_id != "generation.model":
            raise ValueError("Finish the current step before preparing a model request")
        if any(task.submission_key == self.step.id for task in self.attempt.tasks):
            self._poll_model_generation()
            return
        prepared = self._generation.prepare_model()
        self._validate_model_request(prepared)
        self._prepared, self._submission_reviewed = prepared, False
        self._show_example("submission_reviewed", lines=self._model_request_summary(prepared), local=False)

    def _submit_model_generation(self: JourneyController) -> None:
        prepared, step, attempt = self._prepared, self.step, self.attempt
        if prepared is None or not self._submission_reviewed or step is None or attempt is None:
            return
        if step.capability_id != "generation.model" or not isinstance(prepared, PreparedModelGeneration):
            raise ValueError("The reviewed request does not belong to this model step")
        approved_image = self._validate_model_request(prepared)
        try:
            current, image = self._generation.model_request().validated()
            unchanged = (current.model_name == prepared.request.model_name
                         and current.to_params() == prepared.request.to_params()
                         and image is not None and image.sha256 == approved_image.sha256)
        except (ValueError, RuntimeError):
            self._prepared, self._submission_reviewed = None, False
            raise
        if not unchanged:
            self._prepared, self._submission_reviewed = None, False
            raise ValueError("The model draft changed. Review its request and cost again before submitting.")
        task_id = str(uuid4())
        self.store.reserve_submission(step.id)
        self.store.bind_task(task_id, submission_key=step.id)
        self._save_state(submitted_model=prepared.request.model_name, submitted_references=[str(approved_image.path)],
                         submitted_model_reference_sha256=approved_image.sha256)
        self._prepared, self._submission_reviewed = None, False
        # The ID and reference digest are durable before any provider can execute.
        # Ambiguous transport failures remain bound; resume reconciles this ID.
        GenerationService.get_instance().submit_prepared_model(prepared, task_id=task_id)
        self.notice = "Request submitted. Pause preserves its ID; it does not cancel the service task."
        self._feedback_task("submitted")

    def _poll_model_generation(self: JourneyController) -> None:
        attempt, step = self.attempt, self.step
        if step is None or step.capability_id != "generation.model":
            return
        task = next((row for row in attempt.tasks if row.submission_key == step.id), None)
        if task is None:
            return
        if not task.task_id:
            self.notice = "Submission status is unknown. No automatic retry will be made."
            self._feedback_task("unknown")
            return
        if task.status in {"failed", "cancelled"}:
            self.notice = str(attempt.checkpoint.get("model_validation_errors", {}).get(task.task_id) or
                              "The task did not finish successfully. You can pause or restart explicitly.")
            self._feedback_task("failed")
            return
        try:
            result = GenerationService.get_instance().get_existing_task(task.task_id)
        except (RuntimeError, ValueError):
            self.notice = "The saved task is unavailable. Check the original task before choosing a new attempt."
            self._feedback_task("unknown")
            return
        if result.task_id != task.task_id or result.generation_type != "MODEL_GENERATION":
            return
        if result.model_name != attempt.checkpoint.get("submitted_model"):
            self.notice = "The saved task does not match this training model request."
            self._feedback_task("unknown")
            return
        if result.status in {"failed", "cancelled"}:
            self.store.set_task_status(task.task_id, result.status)
            self.notice = result.error_message or "The task did not finish successfully. You can pause or restart explicitly."
            self._feedback_task("failed")
            return
        if result.status != "success":
            self.notice = result.progress_message or "Waiting for the original task"
            self._feedback_task("waiting")
            return
        path = result.get_model_path()
        if not path or not Path(path).is_file():
            self.notice = "The task finished; waiting for a usable downloaded model."
            self._feedback_task("download")
            return
        if result.local_stage == "downloading":
            self.notice = "The task finished; waiting for a usable downloaded model."
            self._feedback_task("download")
            return
        try:
            artifact = retain_model(path, self.store.checkpoint_dir() / "model-results", task.task_id)
        except ValueError as exc:
            # The service finished, but its complete local result cannot satisfy
            # this bounded static-model route. Release the learning step for an
            # explicit skip/restart without reporting it as successful practice.
            errors = dict(attempt.checkpoint.get("model_validation_errors", {}))
            errors[task.task_id] = str(exc)
            self._save_state(model_validation_errors=errors)
            self.store.set_task_status(task.task_id, "failed")
            self.notice = str(exc)
            self._feedback_task("failed")
            return
        results = dict(attempt.checkpoint.get("model_results", {}))
        results[task.task_id] = {"path": artifact.path, "sha256": artifact.sha256}
        self._save_state(model_results=results)
        self.store.set_task_status(task.task_id, "succeeded", artifact_id=artifact.path)
        self._record(step.event_for(attempt.mode), task_id=task.task_id, artifact_id=artifact.path)

    def _import_training_model(self: JourneyController) -> None:
        models = [item for item in self._input_materials() if item.type == "model" and item.verified]
        if len(models) != 1:
            raise ValueError("Choose one verified model result from this training attempt")
        material = models[0]
        task = next((item for item in self.attempt.tasks if item.task_id == material.task_id), None)
        if (material.attempt_id != self.attempt.attempt_id or task is None or task.status != "succeeded"
                or task.artifact_id != material.uri):
            raise ValueError("This model does not belong to a successful task in this training attempt")
        record = self.attempt.checkpoint.get("model_results", {}).get(task.task_id, {})
        if record.get("path") != material.uri or not record.get("sha256"):
            raise ValueError("The model has no matching saved provenance")
        artifact = inspect_model(material.uri)
        if artifact.sha256 != record["sha256"]:
            raise ValueError("The saved model bytes changed after this task finished")
        identifiers = import_training_model(self.app.context, self._scene, artifact.path,
                                            task_id=task.task_id, expected_sha256=artifact.sha256)
        self._scene.save_checkpoint(self.store.checkpoint_dir() / "resume.json")
        self.app.set_scene_mode(True)
        self._scene.select_and_focus(self.app.context, object_id=identifiers[0])
        self._record(self.step.event_for(self.attempt.mode), artifact_id=identifiers[0])
        self.notice = "The model is imported. Inspect its silhouette, back, details and scale before using it."
