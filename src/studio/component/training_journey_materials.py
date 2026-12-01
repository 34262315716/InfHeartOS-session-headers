"""Explicit materials and protected continuity between real training chapters."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import TYPE_CHECKING
from uuid import uuid4

import bpy

from ..gui.training_journey_layout import JourneyChoiceView
from ..training.chapter_catalog import course_display_title
from ..training.curriculum import JourneyStep, is_capability_course
from ..training.journey import JsonValue, MaterialRecord
from ..training.journey_scene import OBJECT_ID_PROP

if TYPE_CHECKING:
    from .training_journey import JourneyController

_ASSETS = Path(__file__).resolve().parents[3] / "assets" / "training"


class TrainingJourneyMaterials:
    def _relevant_previous_images(self: JourneyController) -> tuple[MaterialRecord, ...]:
        source_id = str(self.step.parameters.get("source_course_id", "")) if self.step else ""
        if not source_id:
            return ()
        for previous in reversed(self.store.read().attempts):
            if (previous.attempt_id == self.attempt.attempt_id or previous.file_id != self.attempt.file_id
                    or previous.mode == "demo" or previous.course_id != source_id):
                continue
            images = tuple(material for material in previous.materials
                           if material.type == "image" and material.verified and self._valid_image(material.uri))
            if images:
                return images[-4:]
        return ()

    def _previous_image(self: JourneyController) -> str:
        attempt = self.attempt
        for previous in reversed(self.store.read().attempts):
            if previous.attempt_id == attempt.attempt_id or previous.file_id != attempt.file_id or previous.mode == "demo":
                continue
            path = str(previous.checkpoint.get("selected_artifact", ""))
            if path and self._valid_image(path):
                return path
        return ""

    def _restore_previous_scene(self: JourneyController, course_id: str) -> None:
        sources = {"revision": {"genesis"}, "delivery": {"genesis", "revision"},
                   "recovery": {"genesis", "revision", "delivery"}}
        if course_id not in sources:
            return
        attempt = self.attempt
        for previous in reversed(self.store.read().attempts):
            if (previous.attempt_id == attempt.attempt_id or previous.file_id != attempt.file_id
                    or previous.mode == "demo" or previous.course_id not in sources[course_id]):
                continue
            checkpoint = self.store.checkpoint_dir(previous.attempt_id) / "resume.json"
            if checkpoint.is_file():
                try:
                    if checkpoint.stat().st_size > 1024 * 1024:
                        continue
                    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
                    rows = payload.get("objects", ())
                    required = {"sign"} if course_id in {"revision", "recovery"} else {"body"}
                    if not required.issubset({row.get("role") for row in rows}):
                        continue
                except (ValueError, OSError, AttributeError, TypeError):
                    continue
                self._scene.import_checkpoint(checkpoint)
                self.notice = "Continue with the scene from your previous training."
                return

    def _material_choices(self: JourneyController) -> tuple[JourneyChoiceView, ...]:
        if not self._material_need:
            return ()
        if self._material_need == "dependency":
            return (JourneyChoiceView("skip_dependents", "Skip the dependent steps", "Keep the remaining independent practice."),)
        if self._material_need == "scene":
            choices = [JourneyChoiceView("course", "Load a practice starting scene", "Creates separate editable practice objects.")]
            if self._source_objects and self.attempt.course_id not in {"revision", "recovery"}:
                choices.insert(0, JourneyChoiceView("selection", "Copy my selected objects", "Only supported static meshes are copied."))
        else:
            choices = [JourneyChoiceView("existing", "Choose an existing image", "Use your own work as the next input."),
                       JourneyChoiceView("course", "Use a course image", "This does not count as generating an image.")]
        if self._material_need == "image":
            for item in reversed(self._relevant_previous_images()):
                source = next(row for row in self.store.read().attempts if row.attempt_id == item.attempt_id)
                course = self.store.course_for(source)
                title = next((row.title for row in course.steps if row.id == item.step_id), course_display_title(course))
                choices.insert(0, JourneyChoiceView("previous:" + item.id, title, "Previous chapter result"))
        choices.append(JourneyChoiceView("skip_dependents", "Skip the dependent steps", "Keep the remaining independent practice."))
        return tuple(choices)

    def choose_training_material(self: JourneyController, key: str) -> None:
        def choose() -> None:
            if key == "apply_revision":
                self._apply_training_revision()
                return
            if key == "discard_revision":
                self._pending_revision = None
                self._help_text = ""
                return
            if not self.running or not self._material_need:
                return
            if key == "existing" and self._material_need == "image":
                self._choose_training_image()
            elif key.startswith("previous:") and self._material_need == "image":
                material = next((item for item in self._relevant_previous_images() if key == "previous:" + item.id), None)
                if material is None:
                    raise ValueError("The previous chapter image is no longer available")
                self._save_state(previous_material_id=material.id, previous_attempt_id=material.attempt_id)
                self._accept_training_image(material.uri, "previous")
            elif key in {"selection", "course"} and self._material_need == "scene":
                if key == "selection":
                    self._scene.copy_selected(self._source_objects)
                else:
                    self._scene.create_storefront("oversized" if self.attempt.course_id == "revision" else "blockout")
                self._revision_before = self._scene.snapshot()
                self._scene.save_checkpoint(self.store.checkpoint_dir() / "resume.json")
                self._supply_scene_inputs()
                self._material_need = ""
                self._finish_material_choice()
            elif key == "course" and self._material_need == "image":
                name = "night.jpg" if self.attempt.course_id == "reference_iteration" and self.step.capability_id == "generation.image" else "day.jpg"
                if is_capability_course(self.store.current_course()):
                    cover = str(self.step.parameters.get("fallback") or self.store.current_course().cover)
                    if cover not in {"threshold", "sword", "potion", "grove", "camp", "lantern", "emblem", "mascot", "guild"}:
                        cover = "threshold"
                    name = "chronicle/" + cover + ".jpg"
                self._accept_training_image(str(_ASSETS / name), "builtin")
            elif key == "skip_dependents":
                self._material_need = ""
                self._skip_current_and_dependencies()
            else:
                raise ValueError("Choose an available training material")
        self._request(choose)

    def _supply_scene_inputs(self: JourneyController) -> None:
        step = self.step
        if step is None:
            return
        meshes = [row for row in self._scene.snapshot()["objects"] if row["type"] == "MESH"]
        for item in step.inputs:
            if item.type not in {"scene", "object"}:
                continue
            if self.store.material_for_input(item.step_id, item.output_id) is not None:
                continue
            uri = self._scene.scene_id if item.type == "scene" else str(meshes[0]["id"]) if meshes else ""
            if uri:
                self.store.record_material(MaterialRecord(uuid4().hex, item.type, uri, "scene",
                    item.step_id, item.output_id, attempt_id=self.attempt.attempt_id,
                    snapshot_json=json.dumps(meshes[0], allow_nan=False) if item.type == "object" else ""))

    def _accept_training_image(self: JourneyController, path: str, source: str) -> None:
        if not self._valid_image(path):
            raise ValueError("Choose a complete, readable image file")
        origin = Path(path)
        target = self.store.checkpoint_dir() / "materials" / (uuid4().hex + origin.suffix.lower())
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, target)
        step = self.step
        self._selected_artifact = str(target)
        if step.capability_id != "generation.image" or not self._reference_path:
            self._reference_path = str(target)
        supplied = False
        if step.capability_id == "material.choose":
            supplied = True
        elif step.output_type == "image" and step.output_id:
            self.store.record_material(MaterialRecord(uuid4().hex, "image", str(target), source,
                step.id, step.output_id, attempt_id=self.attempt.attempt_id))
            supplied = True
        for item in step.inputs:
            existing = self.store.material_for_input(item.step_id, item.output_id)
            if item.type == "image" and not supplied and (existing is None or not self._valid_image(existing.uri)):
                self.store.record_material(MaterialRecord(uuid4().hex, "image", str(target), source,
                    item.step_id, item.output_id, attempt_id=self.attempt.attempt_id))
                supplied = True
        if not supplied:
            self.store.record_material(MaterialRecord(uuid4().hex, "image", str(target), source,
                attempt_id=self.attempt.attempt_id))
        self._material_need = ""
        self._save_state(material_source=source)
        if step.capability_id == "material.choose":
            self._record(step.event_for(self.attempt.mode), artifact_id=str(target))
        else:
            self._finish_material_choice()

    def _finish_material_choice(self: JourneyController) -> None:
        should_skip = self._material_skip
        self._material_skip = False
        self.notice = "Material is ready. Skipped requests remain marked as skipped."
        if should_skip:
            self._skip_current_and_dependencies()

    def _skip_current_and_dependencies(self: JourneyController) -> None:
        previous = self.step
        result = self.executor.skip()
        # Missing dependent inputs must never leave a course stuck. Supplied
        # alternatives stay usable without pretending their producer completed.
        while self.step is not None and self.step.id in result.blocked_step_ids:
            result = self.executor.skip()
        self._save_state()
        if self.attempt.finished:
            self._finish_completion()
        else:
            self._feedback_advance(previous, skipped=True)

    def _choose_training_image(self: JourneyController) -> None:
        # ops imports the Studio host; delay this import to avoid that cycle.
        from ..ops import FileCallbackRegistry

        self._clear_material_picker()
        attempt_id, step_id, epoch = self.attempt.attempt_id, self.step.id, self._epoch
        def selected(paths: list[str]) -> None:
            self._material_callback_id = ""
            def accept() -> None:
                if (not self.running or self.attempt.attempt_id != attempt_id or self.step is None
                        or self.step.id != step_id or self._epoch != epoch):
                    return
                if len(paths) != 1:
                    raise ValueError("Choose one training image")
                self._accept_training_image(paths[0], "imported")
            self._request(accept)
        identifier = FileCallbackRegistry.register_callback(selected)
        if not identifier:
            raise ValueError("Close the other file chooser before selecting training material")
        self._material_callback_id = identifier
        try:
            bpy.ops.bas.file_importer("INVOKE_DEFAULT", callback_id=identifier,
                                     filter_glob="*.png;*.jpg;*.jpeg;*.webp")
        except Exception:
            self._clear_material_picker()
            raise

    def _clear_material_picker(self: JourneyController) -> None:
        if not self._material_callback_id:
            return
        # File chooser registration lives in ops, which imports this host.
        from ..ops import FileCallbackRegistry

        FileCallbackRegistry.unregister_callback(self._material_callback_id)
        self._material_callback_id = ""

    def _input_materials(self: JourneyController) -> tuple[MaterialRecord, ...]:
        return self.executor.prepare().inputs

    def _practice_object(self: JourneyController) -> bpy.types.Object:
        step = self.step
        identifier = str(step.parameters.get("object_id", ""))
        objects = tuple(item for item in self._input_materials() if item.type == "object")
        if objects:
            identifier = objects[0].uri
        if identifier:
            return self._scene.object_for_id(identifier)
        role = "sign" if self.attempt.course_id in {"revision", "recovery"} else "sample"
        return self._scene.object_for_role(role)

    def _event_materials(self: JourneyController, step: JourneyStep, artifact_id: str,
                         task_id: str, plan_id: str,
                         object_snapshot: dict[str, JsonValue] | None = None) -> tuple[MaterialRecord, ...]:
        if not step.output_id or not step.output_type:
            return ()
        uri = artifact_id
        if step.output_type == "plan":
            uri = plan_id or self.attempt.plan_id
        elif step.output_type == "scene":
            uri = self._scene.scene_id
        elif step.output_type == "object" and not uri:
            uri = str(self._practice_object()[OBJECT_ID_PROP])
        elif step.output_type == "report":
            uri = str(self.attempt.checkpoint.get("print_report", ""))
        elif step.output_type == "checkpoint":
            uri = str(self.store.checkpoint_dir() / "recovery.json")
        elif step.output_type == "image" and not uri:
            uri = self._selected_artifact
        if not uri:
            return ()
        source = (str(self.attempt.checkpoint.get("material_source") or "imported").replace("previous", "imported") if step.capability_id == "material.choose"
                  else "generated" if task_id else "scene")
        snapshot = ""
        if step.output_type == "object":
            state = object_snapshot or next((row for row in self._scene.snapshot()["objects"] if row["id"] == uri), {})
            snapshot = json.dumps(state, allow_nan=False, sort_keys=True)
        return (MaterialRecord(uuid4().hex, step.output_type, uri, source,
            step.id, step.output_id, task_id, self.attempt.attempt_id, snapshot_json=snapshot),)
