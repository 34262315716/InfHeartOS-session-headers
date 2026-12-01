"""Host adapters for validated generated lessons; no model-authored code executes."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

from ...i18n import _T
from ..core.common import WidgetName
from ..core.image_asset import ImageAssetList
from ..panels.types import AIStudioPanelType
from ..training.journey_scene import OBJECT_ID_PROP, transform_object
from ..training.capabilities import JsonValue
from ..training.curriculum import is_capability_course

if TYPE_CHECKING:
    from ..generation.service import PreparedMediaGeneration
    from .training_journey import JourneyController


def _near(left: JsonValue, right: JsonValue, tolerance: float = 1e-4) -> bool:
    return (isinstance(left, (list, tuple)) and isinstance(right, (list, tuple))
            and len(left) == len(right) == 3 and all(type(value) in {int, float} and math.isfinite(value)
                for value in (*left, *right)) and all(abs(a - b) <= tolerance for a, b in zip(left, right)))


class TrainingJourneyCapabilities:
    def _capability_images(self: JourneyController) -> tuple[str, ...]:
        materials = list(self._input_materials())
        requested = str(self.step.parameters.get("material_id") or self.step.parameters.get("reference_id") or "")
        if requested:
            matches = [item for item in self.attempt.materials if item.id == requested and item.verified]
            if len(matches) != 1:
                raise ValueError("The selected material no longer belongs to this training attempt")
            materials.extend(matches)
        paths = tuple(dict.fromkeys(item.uri for item in materials if item.type == "image"))
        if any(not self._valid_image(path) for path in paths):
            self._material_need = "image"
            raise ValueError("A required training image is unavailable; choose a replacement")
        return paths

    def _attach_capability_images(self: JourneyController) -> None:
        paths = self._capability_images()
        if not paths:
            return
        config = self.app.client.model_config
        parameter = next((row["name"] for row in config.parameters if row.get("type") == "IMAGE_LIST"), "") if config else ""
        if not parameter:
            raise ValueError("Choose an image service that supports image references")
        assets = self.app.client.get_value(parameter)
        if not isinstance(assets, ImageAssetList):
            assets = ImageAssetList()
        for path in paths:
            if not any(item.path == path for item in assets):
                assets.add(path, name="Training reference")
        self.app.client.set_value(parameter, assets)
        self._reference_path, self._reference_parameter = paths[0], parameter
        self._save_state(reference_parameter=parameter)

    def _validate_capability_generation(self: JourneyController, prepared: PreparedMediaGeneration) -> None:
        if not is_capability_course(self.store.current_course()) or self.step.capability_id != "generation.image":
            return
        actual = {Path(image.path).resolve() for image in prepared.images}
        expected = {Path(path).resolve() for path in self._capability_images()}
        if not expected.issubset(actual):
            raise ValueError("The request must include this step's bound reference images")

    def _perform_capability(self: JourneyController) -> bool:
        course, step, attempt = self.store.current_course(), self.step, self.attempt
        if not is_capability_course(course):
            return False
        if self._perform_local_capability() or self._perform_model_capability():
            return True
        capability, parameters, event = step.capability_id, step.parameters, step.event_for(attempt.mode)
        if capability == "manual.perform":
            # This explicit learner confirmation never creates task evidence or
            # claims that the host inspected a mesh, node graph, or final result.
            self._scene.save_checkpoint(self.store.checkpoint_dir() / "resume.json")
            confirmations = dict(attempt.checkpoint.get("manual_confirmations", {}))
            confirmations[step.id] = {"verification": "learner_confirmation", "expected": str(parameters["expected"])}
            self._save_state(manual_confirmations=confirmations)
            self._record(event)
            return True
        elif capability == "ui.navigate" and course.id == "prologue_workbench":
            self.notice = "Use the navigation to open the requested workspace."
            return True
        if capability == "ui.navigate":
            panel = str(parameters["panel"])
            if panel == "scene":
                self.app.set_scene_mode(True)
                if self.app.scene_mode:
                    self._record(event)
            elif panel == "results":
                self.app.set_scene_mode(False)
                self.app.select_active_panel(AIStudioPanelType.IMAGE_GENERATION)
                if "generation.results" in self.anchors:
                    self._record(event)
                else:
                    self.notice = "Find the results area, then continue."
            else:
                target = AIStudioPanelType.IMAGE_GENERATION if panel == "image" else AIStudioPanelType.AI_AGENT
                self.app.set_scene_mode(False)
                self.app.select_active_panel(target)
                if self.app.active_panel == target:
                    self._record(event)
        elif capability == "brief.review":
            prompt = _T(str(parameters.get("text") or course.goal))
            if not str(self.app.client.get_value(WidgetName.PROMPT) or "").strip():
                self.app.client.set_value(WidgetName.PROMPT, prompt)
            self._show_example(event, lines=(prompt,), local=False)
        elif capability == "generation.review":
            prepared = self._generation.prepare()
            self._show_example(event, lines=self._request_summary(prepared), local=False)
        elif capability == "generation.image":
            if attempt.checkpoint.get("generated_prompt_step") != f"{course.revision}:{step.id}":
                self.app.client.set_value(WidgetName.PROMPT, _T(str(parameters["prompt"])))
                self._attach_capability_images()
                self._save_state(generated_prompt_step=f"{course.revision}:{step.id}")
                self.app.set_scene_mode(False)
                self.app.select_active_panel(AIStudioPanelType.IMAGE_GENERATION)
                self.notice = "A training draft is ready. Review it before submitting."
            elif self._prepared is None:
                self._prepare_generation()
            elif self._submission_reviewed:
                self._validate_capability_generation(self._prepared)
                self._submit_generation()
            else:
                self.notice = "Confirm the request review before submitting separately."
        elif capability == "material.reference":
            images = self._capability_images()
            if images:
                self._attach_capability_images()
                self._record(event)
            else:
                obj = self._practice_object()
                self._genesis.attach_selected_object(object_id=str(obj[OBJECT_ID_PROP]))
                self.notice = "Waiting for the selected object reference to finish capturing."
        elif capability == "scene.reference":
            obj = self._practice_object()
            self._genesis.attach_selected_object(object_id=str(obj[OBJECT_ID_PROP]))
            self.notice = "Waiting for the selected object reference to finish capturing."
        elif capability in {"scene.select", "scene.focus"}:
            obj = self._practice_object()
            selected = self._scene.select_and_focus(self.app.context, object_id=str(obj[OBJECT_ID_PROP]),
                                                    focus=capability == "scene.focus")
            layer = self.app.context.window.view_layer
            if layer.objects.active == selected and selected.select_get(view_layer=layer):
                self._record(event)
        elif capability == "material.inspect":
            images = self._capability_images()
            if images:
                self._show_example(event, assets=images, local=False)
            else:
                materials = self._input_materials()
                if any(item.type == "object" for item in materials):
                    obj = self._practice_object()
                    self._scene.select_and_focus(self.app.context, object_id=str(obj[OBJECT_ID_PROP]))
                    self._show_example(event, lines=(obj.name, str(tuple(round(value, 3) for value in obj.dimensions))), local=False)
                elif any(item.type == "scene" for item in materials):
                    objects = self._scene.snapshot()["objects"]
                    self._show_example(event, lines=tuple(
                        f"{row['name']}: {tuple(round(value, 3) for value in row['dimensions'])}"
                        for row in objects[:12]), local=False)
                else:
                    paths = tuple(item.uri for item in materials if item.type == "project")
                    if not paths or any(not Path(path).is_file() for path in paths):
                        raise ValueError("The saved practice project is unavailable")
                    self._show_example(event, lines=paths, local=False)
        elif capability == "material.compare":
            images = self._capability_images()
            if len(images) >= 2:
                self._show_example(event, assets=images[:2], comparison=True, local=False)
            else:
                objects = [item for item in self._input_materials() if item.type == "object"]
                if len(objects) < 2 or len({item.id for item in objects}) < 2:
                    raise ValueError("Choose two distinct verified versions before comparing")
                if any(not item.snapshot for item in objects):
                    raise ValueError("This object version has no saved comparison snapshot. Choose another route or ask for help.")
                lines = []
                for item in objects:
                    row = item.snapshot
                    lines.append(str(row.get("name", item.output_id)) + " · " + item.output_id)
                    lines.extend(f"{field}: {tuple(round(value, 3) for value in row[field])}"
                                 for field in ("location", "rotation", "scale", "dimensions"))
                self._show_example(event, lines=tuple(lines), local=False)
        elif capability == "genesis.plan":
            self.app.set_scene_mode(False)
            self.app.select_active_panel(AIStudioPanelType.AI_AGENT)
            if attempt.checkpoint.get("generated_plan_step") != f"{course.revision}:{step.id}":
                panel = self.app.agent_panel
                service = panel.service
                if not service.set_interaction_mode(attempt.session_id, "plan"):
                    self.notice = "Finish the current Agent Mode interaction before preparing another plan."
                    return True
                for path in self._capability_images():
                    self._genesis.attach_reference(path)
                text = ("请先检查当前训练场对象，为下面目标提出简短计划，等待我批准后再执行。"
                        "只使用本次训练场允许的工具和对象，不使用脚本、文件工具或外部服务。\n"
                        + _T(str(parameters["goal"])))
                actions = [dict(step_id=item.id, capability=item.capability_id, parameters=item.parameters,
                                inputs=[dict(name=value.name, step_id=value.step_id, output_id=value.output_id)
                                        for value in item.inputs])
                           for item in course.steps if item.capability_id in {"scene.create_primitive", "scene.transform_object"}
                           and item.id not in attempt.completed_steps + attempt.skipped_steps
                           and any(value.type == 'plan' and value.step_id == step.id for value in item.inputs)]
                text += "\n训练路线要求的实际操作参数（对象由前一步输出绑定）：\n" + json.dumps(actions, ensure_ascii=False)
                panel._input_text = text
                panel._composer_workflow.save(attempt.session_id)
                self._save_state(generated_plan_step=f"{course.revision}:{step.id}")
            self.notice = "Send the bounded draft in Agent Mode, then review its actual plan card."
        elif capability == "genesis.approve":
            self.app.set_scene_mode(False)
            self.app.select_active_panel(AIStudioPanelType.AI_AGENT)
            self.notice = "Approve the reviewed plan in the Agent Mode plan card."
        elif capability in {"scene.create_primitive", "scene.transform_object"}:
            self.app.set_scene_mode(False)
            self.app.select_active_panel(AIStudioPanelType.AI_AGENT)
            self.notice = "Use the approved Agent Mode plan. Completion requires the requested object and transform."
            self._poll_generated_genesis()
        elif capability in {"export.preview", "export.project"}:
            self._export(event)
        elif capability == "export.verify":
            paths = tuple(item.uri for item in self._input_materials() if item.type in {"image", "project", "model"})
            if not paths or any(not Path(path).is_file() or Path(path).stat().st_size < 12 for path in paths):
                raise ValueError("Save the requested training outputs before verifying them")
            self._show_example(event, lines=paths, local=False)
        elif capability == "checkpoint.save":
            self._scene.save_checkpoint(self.store.checkpoint_dir() / "recovery.json")
            self._record(event)
        elif capability == "scene.practice_transform":
            if course.source != 'builtin':
                raise ValueError("This preparation is only available in built-in practice")
            obj = self._practice_object()
            identity = str(obj[OBJECT_ID_PROP])
            expected = {
                'location': tuple(parameters.get('location', tuple(obj.location))),
                'rotation': tuple(obj.rotation_euler),
                'scale': tuple(parameters.get('scale', tuple(obj.scale))),
            }
            snapshot = transform_object(attempt.owner_id, attempt.attempt_id, self._scene.scene_id,
                target_object_id=identity, **expected)
            reported = [row for row in snapshot.get('objects', ())
                        if isinstance(row, dict) and row.get('id') == identity]
            actual = [row for row in self._scene.snapshot()['objects'] if row['id'] == identity]
            if (snapshot.get('modified_object_id') != identity or len(reported) != 1 or len(actual) != 1
                    or reported[0].get('type') != 'MESH' or reported[0] != actual[0]
                    or any(not _near(reported[0].get(field), value) for field, value in expected.items())):
                raise ValueError("The local practice change does not match its verified object")
            result = reported[0]
            self._record(event, object_snapshot=result)
        elif capability == "practice.stop":
            if self._genesis is not None and not self._genesis.pause():
                self.notice = "Wait for the current practice action before restoring the checkpoint."
                return True
            self._save_state(dispatch_stopped=True)
            self._record(event)
        elif capability == "checkpoint.restore":
            if self._genesis is not None and not self._genesis.pause():
                self.notice = "Wait for the current practice action before restoring the checkpoint."
                return True
            inputs = [item for item in self._input_materials() if item.type == "checkpoint"]
            if len(inputs) != 1:
                raise ValueError("Choose the checkpoint belonging to this training attempt")
            path = Path(inputs[0].uri)
            if path.resolve().parent != self.store.checkpoint_dir().resolve():
                raise ValueError("The checkpoint is outside this training attempt")
            self._scene.restore_checkpoint(path)
            if self._genesis is not None:
                self._genesis.enter(live=course.id != "skill_recovery", generic=True)
            self._save_state(dispatch_stopped=False)
            self._record(event)
        else:
            raise ValueError("This generated capability has no supported host action")
        return True

    def _poll_generated_genesis(self: JourneyController) -> bool:
        if not is_capability_course(self.store.current_course()):
            return False
        step, attempt = self.step, self.attempt
        if self._genesis is None or step is None:
            return True
        observation = self._genesis.observe()
        if observation.get("session_id") != attempt.session_id or observation.get("status") in {"missing", "wrong_attempt"}:
            return True
        self._feedback_genesis(str(observation.get("status", "")))
        event, capability = step.event_for(attempt.mode), step.capability_id
        if capability in {"scene.reference", "material.reference"} and observation.get("generic_reference_ready"):
            obj = self._practice_object()
            if observation.get("generic_object_id") == str(obj[OBJECT_ID_PROP]):
                self._record(event)
            return True
        plan = observation.get("plan", {})
        plan_id = str(plan.get("call_id", ""))
        if capability == "genesis.plan":
            if plan_id and plan.get("status") == "waiting" and "genesis.review" in self.anchors:
                self.store.bind_identity(plan_id=plan_id)
                self._plan_seen = plan_id
                self._record(event, artifact_id=plan_id, plan_id=plan_id)
            return True
        if capability == "genesis.approve":
            if plan_id and plan_id == attempt.plan_id and plan.get("status") == "approved":
                self._record(event, plan_id=plan_id)
            return True
        expected = {"scene.create_primitive": "training_create_primitive", "scene.transform_object": "training_transform_object"}.get(capability)
        if not expected or not attempt.plan_id:
            return True
        actions = observation.get("actions", ())
        for action in actions:
            if action.get("training_action") != expected or any(action.get(key) != value for key, value in
                    (("session_id", attempt.session_id), ("attempt_id", attempt.attempt_id),
                     ("owner_id", attempt.owner_id), ("scene_id", self._scene.scene_id), ("plan_call_id", attempt.plan_id))):
                continue
            task_id = str(action.get("event_id", ""))
            if not task_id or any(task.task_id == task_id and task.submission_key != step.id for task in attempt.tasks):
                continue
            artifact_id = self._verify_capability_action(action, actions=actions)
            if not artifact_id:
                continue
            existing = next((task for task in attempt.tasks if task.submission_key == step.id), None)
            if existing is not None and existing.task_id != task_id:
                continue
            if existing is None:
                self.store.reserve_submission(step.id)
                self.store.bind_task(task_id, submission_key=step.id, session_id=attempt.session_id, plan_id=attempt.plan_id)
            self.store.set_task_status(task_id, "succeeded", artifact_id=artifact_id)
            self._scene.save_checkpoint(self.store.checkpoint_dir() / "resume.json")
            historical = next(row for row in action["scene"]["objects"] if row["id"] == artifact_id)
            self._record(event, task_id=task_id, artifact_id=artifact_id, plan_id=attempt.plan_id,
                         object_snapshot=historical)
            break
        return True

    def _verify_capability_action(self: JourneyController, action: dict[str, JsonValue], *,
                                  actions: tuple[dict[str, JsonValue], ...] | list[dict[str, JsonValue]] = ()) -> str:
        parameters = self.step.parameters
        arguments, result = action.get("arguments"), action.get("scene")
        if not isinstance(arguments, dict) or not isinstance(result, dict):
            return ""
        creating = self.step.capability_id == "scene.create_primitive"
        object_id = str(result.get("created_object_id" if creating else "modified_object_id", ""))
        if not object_id:
            return ""
        actual = next((row for row in self._scene.snapshot()["objects"] if row["id"] == object_id), None)
        reported = next((row for row in result.get("objects", ()) if isinstance(row, dict) and row.get("id") == object_id), None)
        if actual is None or reported is None or actual["type"] != "MESH" or reported.get("type") != "MESH":
            return ""
        if creating:
            if reported["role"] != "primitive" or arguments.get("shape") != parameters["shape"]:
                return ""
            if parameters.get("name") and arguments.get("name") != parameters["name"]:
                return ""
            if not _near(arguments.get("dimensions", []), parameters["dimensions"]) or not _near(reported["dimensions"], parameters["dimensions"]):
                return ""
        else:
            obj = self._practice_object()
            if object_id != str(obj[OBJECT_ID_PROP]) or arguments.get("object_id") != object_id:
                return ""
        for field in ("location", "rotation", "scale"):
            if field in parameters and (not _near(arguments.get(field, []), parameters[field]) or not _near(reported[field], parameters[field])):
                return ""
        if actual == reported:
            return object_id
        return object_id if self._verify_later_transforms(action, actions, reported, actual) else ""

    def _verify_later_transforms(self: JourneyController, original: dict[str, JsonValue],
                                 actions: tuple[dict[str, JsonValue], ...] | list[dict[str, JsonValue]],
                                 previous: dict[str, JsonValue], actual: dict[str, JsonValue]) -> bool:
        """Prove an early result through later approved course transforms to present state."""
        course = self.store.current_course()
        index = next((index for index, step in enumerate(course.steps) if step.id == self.step.id), -1)
        if index < 0 or not actions:
            return False
        future = course.steps[index + 1:]
        available_outputs = {(self.step.id, self.step.output_id)}
        seen_steps: set[str] = set()
        original_seen = False
        for action in actions:
            if action.get("event_id") == original.get("event_id"):
                original_seen = True
                continue
            if not original_seen:
                continue
            result, arguments = action.get("scene"), action.get("arguments")
            if not isinstance(result, dict) or not isinstance(arguments, dict):
                return False
            if result.get("modified_object_id") != previous["id"]:
                continue
            if action.get("training_action") != "training_transform_object" or any(
                    action.get(key) != original.get(key) for key in
                    ("session_id", "attempt_id", "owner_id", "scene_id", "plan_call_id")):
                return False
            before = action.get("before")
            if not isinstance(before, dict):
                return False
            before_row = next((row for row in before.get("objects", ()) if isinstance(row, dict) and row.get("id") == previous["id"]), None)
            after_row = next((row for row in result.get("objects", ()) if isinstance(row, dict) and row.get("id") == previous["id"]), None)
            if before_row != previous or after_row is None or arguments.get("object_id") != previous["id"]:
                return False
            if any(after_row.get(field) != previous.get(field) for field in ("id", "name", "type", "role")):
                return False
            if any(not _near(after_row.get(field), arguments.get(field)) for field in ("location", "rotation", "scale")):
                return False
            matching = next((step for step in future if step.id not in seen_steps
                and step.capability_id == "scene.transform_object"
                and (step.parameters.get("object_id") == previous["id"] or any(
                    (item.step_id, item.output_id) in available_outputs and item.type == "object" for item in step.inputs))
                and all(_near(arguments.get(field), step.parameters[field]) for field in ("location", "rotation", "scale")
                        if field in step.parameters)), None)
            if matching is None:
                return False
            seen_steps.add(matching.id)
            available_outputs.add((matching.id, matching.output_id))
            previous = after_row
        return previous == actual
