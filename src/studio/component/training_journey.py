"""Progressive lessons driven by actual host operations and owned task evidence."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Callable
from uuid import uuid4

import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector
from slimgui import imgui

from ...i18n import _T
from ...logger import logger
from ..agent import project_context
from ..assets.paths import app_data_dir
from ..core.common import WidgetName
from ..core.image_asset import ImageAssetList
from ..generation.service import GenerationService, PreparedMediaGeneration, PreparedModelGeneration
from ..gui.training_journey_layout import JourneyBoardView, JourneyCoachView, JourneyCourseView, JourneyMediaView, JourneyChoiceView, Rect
from ..panels.types import AIStudioPanelType
from ..training.curriculum import JOURNEY_COURSES, JourneyStep, is_capability_course
from ..training.chapter_catalog import course_display_number, course_display_title, course_presentation
from ..training.canvas_course import CANVAS_COURSE_ID, CANVAS_REPLAY_PREFIX, is_canvas_course
from ..training.executor import CourseExecutor
from ..training.generation_bridge import TrainingGenerationBridge, validate_result_image
from ..training.genesis_host import TrainingGenesisHost
from ..training.journey import JourneyAttempt, JourneyEvent, JourneyStore, JsonValue
from ..training.journey_scene import JourneyScene, OBJECT_ID_PROP
from ..training.native_curriculum import course_identity
from .training_journey_native import TrainingJourneyNative
from .training_journey_feedback import TrainingJourneyFeedback
from .training_journey_canvas import TrainingJourneyCanvas
from .training_journey_planning import TrainingJourneyPlanning
from .training_journey_sources import TrainingJourneySources
from .training_journey_materials import TrainingJourneyMaterials
from .training_journey_capabilities import TrainingJourneyCapabilities
from .training_journey_local import TrainingJourneyLocal
from .training_journey_models import TrainingJourneyModels
from .training_journey_completion import TrainingJourneyCompletion
from .training_journey_view import JourneyVisualResources, draw_journey_center, draw_journey_demo, draw_journey_hud, draw_journey_sample_card, draw_journey_completion, draw_journey_completion_return

if TYPE_CHECKING:
    from .training_center import TrainingCenterUI

_OWNER = "_infheartos_training_owner"
_ASSETS = Path(__file__).resolve().parents[3] / "assets" / "training"
# What a practice step's target is, as the guide chip beside it names it (agent_guide context).
_TARGET_LABELS = {
    "studio.regions.navigation": "Navigation", "studio.regions.input": "Input", "studio.regions.scene": "Scene",
    "studio.regions.results": "Results", "generation.results": "Results", "studio.mode.image": "Image generation",
    "studio.mode.video": "Video generation", "studio.mode.model": "Model generation", "studio.mode.genesis": "Agent Mode",
    "studio.entry.training": "Training ground", "studio.entry.settings": "Settings",
    "training.sample.preview": "Preview", "training.sample.place": "Place", "scene.selection": "Practice object",
    "scene.focus": "Practice object", "generation.submit": "Generate", "generation.model": "Model",
    "generation.prompt": "Prompt", "genesis.input": "Input", "genesis.review": "Plan", "genesis.approve": "Approve",
    "genesis.submit": "Send",
}
_MAP = (
    ("studio.regions.navigation", "Navigation chooses image, video, model or Agent Mode work."),
    ("studio.regions.input", "Input describes your goal. Agent Mode uses a conversation here."),
    ("studio.regions.scene", "The central scene contains the objects you can select and edit."),
    ("studio.regions.results", "The results area holds assets. Placing one creates a scene object."),
)
_PLAN = (
    "Inspect the current practice scene and its owned objects.",
    "Create only the exhibit body, canopy and sign in this practice scene.",
    "Check the real objects. Do not change the original project.",
)
_BRIEF = "街角的小型展示亭，日间，标识清楚，结构简洁，保留完整外壳和顶棚，柔和的城市插画风格。"
_ITERATION = "保留参考图的建筑结构、店面构图和相机角度，只把日间改成夜间，增加温暖的招牌灯光。"


class JourneyController(TrainingJourneyNative, TrainingJourneyCanvas, TrainingJourneyCompletion, TrainingJourneyFeedback, TrainingJourneySources, TrainingJourneyPlanning, TrainingJourneyMaterials, TrainingJourneyCapabilities, TrainingJourneyLocal, TrainingJourneyModels):
    """Scene/draft ownership and persistence are independent of the native view."""

    def __init__(self, host: TrainingCenterUI) -> None:
        self.host, self.app = host, host.app
        self.store = JourneyStore(app_data_dir() / "training")
        self.store.load()
        self.executor = CourseExecutor(self.store)
        current = self.store.current_attempt()
        self.selected_course_id = current.course_id if current and not current.finished else "prologue_workbench"
        self.visuals = JourneyVisualResources()
        self.error, self.notice = self.store.load_error, ""
        self.help_open, self.motion_enabled = False, True
        self.window_rect: Rect | None = None
        self.hud_rect: Rect | None = None
        self.control_rects: dict[str, Rect] = {}
        self.anchors: dict[str, Rect] = {}
        self._center_position: tuple[float, float] | None = None
        self._hud_position: tuple[float, float] | None = None
        self._center_focus_pending = True
        self._scene: JourneyScene | None = None
        self._generation: TrainingGenerationBridge | None = None
        self._genesis: TrainingGenesisHost | None = None
        self._previous_scene_mode = False
        self._host_id = uuid4().hex
        self._epoch = project_context.snapshot()[0]
        self._poll_queued, self._exit_pending, self._closed = False, False, False
        self._next_poll = 0.0
        self._demo: JourneyCoachView | None = None
        self._demo_event = ""
        self._demo_step = ""
        self._demo_ready = False
        self._map_index = 0
        self._map_visited: set[int] = set()
        self._prepared: PreparedMediaGeneration | PreparedModelGeneration | None = None
        self._submission_reviewed = False
        self._selected_artifact = ""
        self._image_validation: dict[str, tuple[int, int, bool]] = {}
        self._reference_path = ""
        self._reference_parameter = ""
        self._revision_before: dict[str, JsonValue] = {}
        self._plan_seen = ""
        self._disposed = False
        self._material_need = ""
        self._material_skip = False
        self._material_callback_id = ""
        self._source_objects: tuple[bpy.types.Object, ...] = ()
        self._init_planning()
        self._init_learning_sources()
        self._init_feedback()
        self._init_completion()
        self._init_native()
        if current and not current.finished:
            section = course_presentation(current.course_id).section
            self._board_page = "blender" if course_identity(current.course_id) else "cases" if section in {"cases", "advanced"} else "skills" if section == "skills" or is_canvas_course(current.course_id) else "basics"
            if section == "legacy":
                self._board_page = "goal"
                self.visuals.saved_open = True
        self.refresh_legacy_canvas()

    @property
    def visible(self) -> bool:
        return self.host.visible

    @property
    def running(self) -> bool:
        return self._scene is not None or self._canvas_active

    @property
    def attempt(self) -> JourneyAttempt | None:
        if self._legacy_canvas_active:
            return self._legacy_canvas_snapshot
        return self.store.current_attempt()

    @property
    def step(self) -> JourneyStep | None:
        if self._legacy_canvas_active:
            attempt = self._legacy_canvas_snapshot
            return next((step for step in attempt.course.steps if step.id == attempt.current_step_id), None) if attempt else None
        return self.store.current_step()

    def _request(self, action: Callable[[], None]) -> None:
        expected_epoch = project_context.snapshot()[0]
        expected_attempt = self.attempt.attempt_id if self.running and self.attempt else ""
        def perform(_context: bpy.types.Context) -> None:
            if self._closed or expected_epoch != project_context.snapshot()[0]:
                return
            if expected_attempt and (not self.running or not self.attempt or self.attempt.attempt_id != expected_attempt):
                return
            try:
                self.error = ""
                action()
            except (OSError, RuntimeError, ValueError, ReferenceError) as exc:
                self.error = str(exc)
                if self._canvas_active:
                    self.host.record_error(str(exc))
                logger.warning("Training journey action failed: %s", exc)
            self._sync_feedback()
            self.app._tag_host_redraw()
        self.app.schedule_action(perform)

    def show(self) -> None:
        if self.running:
            if self.attempt and self.attempt.finished:
                self.open_completion()
                return
            self.pause()
            return
        self.store.load()
        self.refresh_legacy_canvas()
        self.error = self.store.load_error
        self.host.visible = True
        self._center_focus_pending = True
        self.app.welcome_hub.dismiss()

    def dismiss(self) -> None:
        self.cancel_source_request()
        self._clear_feedback()
        self._save_goal()
        self._cancel_planning()
        self.host.visible = False
        self._clear_completion()
        self.visuals.close()

    def open_legacy(self) -> None:
        if not self.running:
            self.select_course(CANVAS_COURSE_ID)

    def select_course(self, course_id: str) -> None:
        if not self.running:
            self._clear_feedback()
            self.selected_course_id = self.store.course(course_id).id
            self._resume_attempt_id = ""
            section = course_presentation(course_id).section
            if section in {"basics", "cases", "advanced", "skills", "blender", "blender_challenge"}:
                self._board_page = "blender" if section == "blender_challenge" else "cases" if section == "advanced" else section
            self.notice = ""

    def toggle_help(self) -> None:
        if self.native_identity() is not None and not self.help_open:
            self.show_native_hint()
            return
        self.help_open = not self.help_open

    def toggle_motion(self) -> None:
        self.motion_enabled = not self.motion_enabled

    def start(self, *, mode: str = "practice", restart: bool = False) -> None:
        self._request(lambda: self._start(mode, restart))

    def _start(self, mode: str, restart: bool) -> None:
        if self.running:
            self._pause()
            if self.running:
                return
        if self.host.legacy_running:
            raise ValueError("Pause the image editing lesson before starting this commission")
        if bpy.app.driver_namespace.get(_OWNER) not in (None, id(self.host)):
            raise ValueError("Training is already running in another viewport")
        if (self.app.image_edit.visible or self.app.image_edit.minimized or self.app.image_edit._close_pending
                or self.app.chroma_key.visible
                or self.app.local_references.visible or self.app.focus_discovery.visible):
            raise ValueError("Finish the current editor or reference gesture before starting practice")
        if is_canvas_course(self.selected_course_id):
            self._start_canvas(restart)
            return
        course = self.store.course(self.selected_course_id)
        file_id = project_context.snapshot()[1]
        resume_attempt_id, self._resume_attempt_id = self._resume_attempt_id, ""
        previous = self.store.read().latest(course.id, mode)
        if previous and not previous.finished and previous.file_id != file_id and not restart and not resume_attempt_id:
            raise ValueError("This attempt belongs to another project. Open that project to continue, or explicitly restart.")
        self._cancel_planning()
        self._clear_completion()
        self._material_need = ""
        self._material_skip = False
        self._source_objects = tuple(self.app.context.selected_objects)
        attempt = (self.store.activate_attempt(resume_attempt_id, file_id=file_id) if resume_attempt_id else
                   self.store.restart(course.id, mode, file_id=file_id) if restart
                   else self.store.start(course.id, mode, file_id=file_id))
        self._resume_attempt_id = ""
        course = self.store.course_for(attempt)
        self._help_text = str(attempt.checkpoint.get("help_text", ""))
        self._adjustment_text = str(attempt.checkpoint.get("adjustment_text", ""))
        self._epoch = project_context.snapshot()[0]
        self._previous_scene_mode = self.app.scene_mode
        self._scene = JourneyScene(attempt.owner_id, attempt.attempt_id,
                                   manual=any(step.capability_id == "manual.perform" for step in course.steps)
                                   or course_identity(course.id) is not None
                                   or attempt.checkpoint.get("manual_practice") is True)
        bpy.app.driver_namespace[_OWNER] = id(self.host)
        try:
            checkpoint = self.store.checkpoint_dir() / "resume.json"
            if checkpoint.is_file():
                self._scene.reopen(checkpoint)
            elif mode == "practice":
                self._restore_previous_scene(course.id)
            self._scene.enter(self.app.context)
            self.app._refresh_fake_context_rna(bpy.context)
            self._generation = TrainingGenerationBridge(self.app, self.store.checkpoint_dir())
            self._generation.enter()
            self._genesis = TrainingGenesisHost(self.app, attempt, self._scene)
            # Navigation must never expose the original conversation's composer.
            # Merely choosing live does not send; the user still sends explicitly.
            self._genesis.enter(live=mode != "demo" and course.id != "skill_recovery" and course_identity(course.id) is None,
                                generic=is_capability_course(course), draft_text=course.goal)
            self.store.bind_identity(session_id=self._genesis.session_id)
            self._native_enter()
            if attempt.finished:
                self._selected_artifact = str(attempt.checkpoint.get("selected_artifact", ""))
                self._reference_path = str(attempt.checkpoint.get("reference_path", ""))
                self.host.visible = self.host.invitation = False
                self._completion_restoring = True
                self._finish_completion()
                self._schedule_poll()
                return
            if course.id in {"revision", "delivery", "recovery"}:
                if mode == "demo":
                    self._scene.create_storefront("oversized" if course.id == "revision" else "night")
                elif not any(row["role"] == "sign" for row in self._scene.snapshot()["objects"]):
                    self._material_need = "scene"
            if course.id == "revision":
                if not checkpoint.is_file() and not self._material_need and mode == "practice":
                    self._scene.adjust_sign(1.55)
                saved_before = attempt.checkpoint.get("revision_before")
                self._revision_before = saved_before if isinstance(saved_before, dict) else self._scene.snapshot()
            self._selected_artifact = str(attempt.checkpoint.get("selected_artifact", "")) or self._previous_image()
            self._reference_path = str(attempt.checkpoint.get("reference_path", ""))
            self._map_index = int(attempt.checkpoint.get("map_index", 0)) % len(_MAP)
            self._map_visited = {index for index in attempt.checkpoint.get("map_visited", []) if type(index) is int and index in range(len(_MAP))}
            self._prepared = None
            self._submission_reviewed = False
            self._plan_seen = ""
            self._demo = None
            self.help_open = False
            self.notice = "Training started. Requests are sent only when you choose to submit." if mode != "demo" else "Legacy learning record"
            self.host.visible = self.host.invitation = False
            self.app.welcome_hub.dismiss()
            self.app.set_scene_mode(False)
            active_capability = self.step.capability_id if self.step else ""
            if active_capability == "generation.model":
                self.app.select_active_panel(AIStudioPanelType.MODEL_GENERATION)
            elif course.id in {"genesis", "revision"} or active_capability.startswith("genesis.") or active_capability in {"scene.create_primitive", "scene.transform_object", "scene.reference"}:
                self.app.select_active_panel(AIStudioPanelType.AI_AGENT)
            elif course.id != "workbench":
                self.app.select_active_panel(AIStudioPanelType.IMAGE_GENERATION)
            self._scene.save_checkpoint(self.store.checkpoint_dir() / "resume.json")
            if self.native_identity() is not None:
                self.app.set_scene_mode(True)
                self.notice = 'Practice directly in Blender. Your original project is kept separate.'
            self._save_state()
            self._schedule_poll()
            self._feedback_begin()
        except Exception:
            self._pause()
            raise

    def _live_available(self, course_id: str) -> bool:
        if course_id in {"genesis", "revision"}:
            return bool(self.app.agent_panel.service.config.list_models())
        if course_id in {"first_generation", "reference_iteration"}:
            return any(config.model_id != "bas-ui-debug-image" for config in
                       self.app.model_registry.list_models(category=AIStudioPanelType.IMAGE_GENERATION.value))
        return False

    def begin_frame(self) -> None:
        self.anchors.clear()

    def observe_anchor(self, key: str, rect: Rect) -> None:
        if self.running:
            self.anchors[key] = rect

    def observe_event(self, event: str) -> None:
        attempt, step = self.attempt, self.step
        if not self.running or attempt is None or step is None or self._exit_pending:
            return
        if self.native_identity() is not None:
            # Native credit only comes from the bounded scene verifier in the
            # explicit Check action, never from generic UI notifications.
            return
        recorded_event = event
        if step.capability_id == "ui.navigate" and attempt.course_id == "prologue_workbench":
            expected = {"image": "image_mode_opened", "genesis": "genesis_mode_opened"}.get(step.parameters.get("panel"))
            if event != expected:
                return
            recorded_event = step.event_for(attempt.mode)
        elif event != step.event_for(attempt.mode):
            return
        step_id = step.id
        def accept() -> None:
            if self.step is None or self.step.id != step_id:
                return
            if event == "image_mode_opened" and self.app.active_panel != AIStudioPanelType.IMAGE_GENERATION:
                return
            if event == "genesis_mode_opened" and self.app.active_panel != AIStudioPanelType.AI_AGENT:
                return
            self._record(recorded_event)
        self._request(accept)

    def _record(self, event: str, *, task_id: str = "", artifact_id: str = "", plan_id: str = "",
                object_snapshot: dict[str, JsonValue] | None = None) -> bool:
        attempt, step = self.attempt, self.step
        if attempt is None or step is None or not self.running or self._exit_pending:
            return False
        if self._epoch != project_context.snapshot()[0]:
            return False
        accepted = self.executor.commit(JourneyEvent(
            attempt.attempt_id, attempt.file_id, event,
            f"{attempt.attempt_id}:{step.id}:{event}:{task_id}",
            session_id=attempt.session_id, task_id=task_id,
            plan_id=plan_id or attempt.plan_id, artifact_id=artifact_id),
            materials=self._event_materials(step, artifact_id, task_id, plan_id, object_snapshot))
        if accepted:
            self._cancel_planning()
            self.error = ""
            self._help_text = ""
            self.help_open = False
            self.notice = ""
            if event in {"sample_placed", "storefront_created", "genesis_scene_ready", "sign_adjusted",
                         "genesis_revision_ready", "primitive_created", "object_transformed", "badge_created", "model_imported", "practice_object_transformed", "recovery_error_applied", "checkpoint_restored"}:
                self._scene.save_checkpoint(self.store.checkpoint_dir() / "resume.json")
            self._save_state()
            if self.attempt.finished:
                self._finish_completion()
            else:
                self._feedback_advance(step)
        return accepted

    def _save_state(self, **extra: JsonValue) -> None:
        attempt = self.attempt
        if attempt is None:
            return
        payload = attempt.checkpoint
        payload.update(selected_artifact=self._selected_artifact, reference_path=self._reference_path,
                       map_index=self._map_index, map_visited=sorted(self._map_visited))
        if self._revision_before:
            payload["revision_before"] = self._revision_before
        if self._scene is not None:
            payload["scene_id"] = self._scene.scene_id
            if self._scene.manual:
                payload["manual_practice"] = True
        payload.update(extra)
        self.store.save_checkpoint(payload)

    def _schedule_poll(self) -> None:
        if self.running and not self._canvas_active and not self._poll_queued and not self._closed:
            self._poll_queued = True
            self.app.schedule_action(self._poll)

    def _poll(self, _context: bpy.types.Context) -> None:
        self._poll_queued = False
        if not self.running or self._closed or self._canvas_active:
            return
        try:
            if self._exit_pending:
                self._pause(preserve_feedback=self._feedback_preserve_exit)
                return
            if monotonic() < self._next_poll:
                return
            self._next_poll = monotonic() + .3
            if self._epoch != project_context.snapshot()[0]:
                self.invalidate_file()
                return
            self.app._refresh_fake_context_rna(bpy.context)
            if self.app.context.window.scene != self._scene.scene:
                self.notice = "Practice paused because the scene changed"
                self._pause()
                return
            attempt, step = self.attempt, self.step
            if attempt and attempt.finished and self._completion_pending:
                self._finish_completion()
                return
            if attempt is None or step is None:
                return
            if self._material_need:
                return
            if self.native_identity() is not None:
                self._native_poll()
                return
            if attempt.course_id == "workbench" and step.id == "select":
                try:
                    if self.app.context.view_layer.objects.active == self._scene.object_for_role("sample"):
                        self._record("practice_selected")
                except ValueError:
                    pass
            elif attempt.course_id == "revision" and step.id == "select":
                if self.app.context.view_layer.objects.active == self._scene.object_for_role("sign"):
                    self._record("sign_selected")
            if step.event in {"genesis_reference_attached", "sign_reference_attached"} and self._genesis is not None:
                evidence = self._genesis.observe()
                ready = evidence.get("reference_ready") if step.event == "genesis_reference_attached" else evidence.get("sign_reference_ready")
                if (ready and evidence.get("session_id") == attempt.session_id
                        and evidence.get("status") not in {"missing", "wrong_attempt"}):
                    self._record(step.event)
            if attempt.mode != "demo":
                self._poll_model_generation()
                if step.capability_id == "generation.image" or attempt.course_id in {"first_generation", "reference_iteration"}:
                    self._poll_generation()
                if step.capability_id.startswith("genesis.") or step.capability_id in {"scene.reference", "scene.create_primitive", "scene.transform_object"} or attempt.course_id in {"genesis", "revision"}:
                    self._poll_genesis()
        except (OSError, RuntimeError, ValueError, ReferenceError) as exc:
            self.error = str(exc)
            logger.warning("Training journey observation failed: %s", exc)
        finally:
            self._sync_feedback()
            self._schedule_poll()

    def _show_example(self, event: str, *, artwork: str = "", lines: tuple[str, ...] = (),
                      comparison: bool = False, assets: tuple[str, ...] = (), local: bool = True) -> None:
        step = self.step
        if step is None:
            return
        origin = self._image_origin() if assets else ""
        if lines and event in {"brief_reviewed", "iteration_brief_reviewed"}:
            origin = "Design direction · No request sent"
        if lines and self.attempt.mode == "practice" and event not in {"submission_reviewed", "generation_capability_reviewed", "brief_reviewed", "iteration_brief_reviewed"}:
            origin, local = "Practice explanation", False
        self._demo_step, self._demo_event, self._demo_ready = step.id, event, False
        self._demo = replace(self.coach_snapshot(), artwork=artwork, plan_lines=lines,
                             comparison=comparison, preview_assets=assets, is_local_sample=local,
                             preview_title=step.title, origin_label=origin,
                             confirmation_label="Confirm review" if event in {"submission_reviewed", "generation_capability_reviewed"}
                             else "Confirm direction and continue" if event in {"brief_reviewed", "iteration_brief_reviewed"}
                             else "Confirm and continue")

    def demo_snapshot(self) -> JourneyCoachView | None:
        return self._demo

    def close_demo(self) -> None:
        """Dismissal is never evidence that the learner approved the contents."""
        self._demo = None
        self._demo_event = self._demo_step = ""
        self._demo_ready = False
        self.visuals.release_previews()

    def confirm_demo(self) -> None:
        if not self._demo_ready:
            return
        event, step_id = self._demo_event, self._demo_step
        attempt_id = self.attempt.attempt_id if self.attempt else ""
        revision = self.store.current_course().revision if self.step else None
        self.close_demo()
        def accept() -> None:
            if (self.attempt and self.attempt.attempt_id == attempt_id and self.step is not None
                    and self.step.id == step_id and self.store.current_course().revision == revision):
                if event == "submission_reviewed":
                    self._submission_reviewed = True
                elif event:
                    self._record(event)
        self._request(accept)

    def perform_step(self) -> None:
        if self._demo is not None:
            return
        identity = (self.attempt.attempt_id, self.step.id) if self.attempt and self.step else None
        def perform() -> None:
            if identity and self.attempt and self.step and identity == (self.attempt.attempt_id, self.step.id):
                self._perform()
        self._request(perform)

    def _perform(self) -> None:
        if self._canvas_active:
            self.host._locate()
            return
        attempt, step = self.attempt, self.step
        if not self.running or attempt is None or step is None or self._exit_pending:
            return
        if (self._epoch != project_context.snapshot()[0]
                or self.app.context.window.scene != self._scene.scene):
            raise ValueError("Return to the original practice context before continuing")
        if self._material_need:
            return
        command = self.executor.prepare()
        if attempt.mode == "practice" and not command.available:
            self.notice = " · ".join(command.issues)
            self._material_need = ("image" if any(item.type == "image" for item in step.inputs) else
                                   "scene" if any(item.type in {"object", "scene"} for item in step.inputs) else "dependency")
            return
        if self._perform_native():
            return
        if self._perform_capability():
            return
        event = step.event_for(attempt.mode)
        if step.id in {"image", "genesis", "return_image", "find"} and attempt.course_id == "workbench":
            self.locate()
            return
        if event == "studio_opened":
            self._record(event)
        elif event == "workbench_map_viewed":
            if _MAP[self._map_index][0] not in self.anchors:
                self._reveal_map_region()
                return
            self._map_visited.add(self._map_index)
            if len(self._map_visited) == len(_MAP):
                self._map_index = 0
                self._record(event)
            else:
                self._map_index = next(i for i in range(len(_MAP)) if i not in self._map_visited)
                self._reveal_map_region()
        elif event == "sample_previewed":
            self._show_example(event, artwork="day")
        elif event == "sample_placed":
            obj = self._scene.add_sample(_ASSETS / "day.jpg")
            if obj in tuple(self._scene.scene.objects):
                self._record(event)
        elif event in {"practice_selected", "practice_focused", "sign_selected"}:
            self._scene.select_and_focus(self.app.context, "sign" if event == "sign_selected" else "sample",
                                         focus=event == "practice_focused")
            self._record(event)
        elif event == "journey_paused":
            self._save_state(reopen_host_id=self._host_id, studio_closed=False)
            self._record(event)
            self.notice = "Close Studio, reopen it from the 3D View AI entry, then return here to continue."
            self._pause()
        elif event == "studio_reopened":
            checkpoint = attempt.checkpoint
            if checkpoint.get("studio_closed") and checkpoint.get("reopen_host_id") != self._host_id:
                self._record(event)
                # Last navigation is deliberately learned without an arrow.
                self.app.select_active_panel(AIStudioPanelType.AI_AGENT)
            else:
                self.notice = "Close Studio and reopen it from the 3D View AI entry before continuing."
        elif event in {"brief_reviewed", "iteration_brief_reviewed"}:
            text = str(step.parameters.get("text") or (_ITERATION if event == "iteration_brief_reviewed" else _BRIEF))
            if attempt.mode != "demo":
                prompt = str(self.app.client.get_value(WidgetName.PROMPT) or "").strip()
                if not prompt:
                    self.app.client.set_value(WidgetName.PROMPT, text)
                    self.notice = "A practice draft is ready. Read or edit it, then review the brief."
                    return
                text = prompt
            self._show_example(event, lines=(text, "Keep the subject and constraints specific."), local=attempt.mode == "demo")
        elif event == "generation_capability_reviewed":
            if attempt.mode != "demo":
                prepared = self._generation.prepare()
                self._show_example(event, lines=self._request_summary(prepared), local=False)
            else:
                self._show_example(event, lines=("Offline examples need no account or model.",
                    "Live practice uses your configured image service and may incur fees.",
                    "A successful task must have a usable downloaded image."))
        elif event in {"generation_example_viewed", "iteration_example_viewed"}:
            self._show_example(event, artwork="night" if attempt.course_id == "reference_iteration" else "day")
        elif event in {"generation_result_ready", "iteration_result_ready"}:
            if self._prepared is None:
                self._prepare_generation()
            elif self._submission_reviewed:
                self._submit_generation()
            else:
                self.notice = "Confirm the request review before submitting separately."
        elif event == "generation_result_selected":
            if attempt.mode != "demo" and (not self._selected_artifact or not self._valid_image(self._selected_artifact)):
                self._material_need = "image"
                self.notice = "A required training image is unavailable; choose a replacement"
                return
            self._show_example(event, artwork="day" if attempt.mode == "demo" else "",
                               assets=(self._selected_artifact,) if attempt.mode != "demo" else (), local=attempt.mode == "demo")
        elif event == "reference_attached":
            self._attach_generation_reference()
        elif event == "versions_compared":
            assets = (self._reference_path, self._selected_artifact) if attempt.mode != "demo" else ()
            if assets and not all(Path(path).is_file() for path in assets):
                raise ValueError("Both versions must be available before comparison")
            self._show_example(event, comparison=True, assets=assets, local=attempt.mode == "demo")
        elif event == "genesis_reference_attached":
            path = self._selected_artifact or self._reference_path or self._previous_image()
            if not path:
                self._material_need = "image"
                return
            self._genesis.attach_reference(path)
            self.notice = "Waiting for the training reference to appear in the composer."
        elif event == "genesis_plan_reviewed":
            if attempt.mode == "demo":
                self._show_example(event, lines=_PLAN)
            else:
                self.notice = "Send the bounded draft in Agent Mode, then review its actual plan card."
                self.app.select_active_panel(AIStudioPanelType.AI_AGENT)
        elif event == "genesis_plan_approved":
            if attempt.mode == "demo":
                self._save_state(demo_plan_approved=True)
                self._record(event)
            else:
                self.notice = "Approve the reviewed plan in the Agent Mode plan card."
        elif event == "storefront_created":
            if not attempt.checkpoint.get("demo_plan_approved"):
                raise ValueError("Review and approve the practice plan before building")
            snapshot = self._scene.create_storefront("blockout")
            if {"body", "awning", "sign"}.issubset({row["role"] for row in snapshot["objects"]}):
                self._record(event)
        elif event in {"genesis_scene_ready", "genesis_revision_ready"}:
            self.notice = "Use the approved Agent Mode plan. Completion requires verified practice objects."
        elif event == "revision_problem_viewed":
            self._scene.select_and_focus(self.app.context, "sign", focus=True)
            self._show_example(event, lines=("Inspect the actual sign in the scene: it is too wide and too tall.",
                                            "Change only the sign; keep the storefront and awning."))
        elif event == "sign_reference_attached":
            self._genesis.attach_selected_sign()
            self.notice = "Waiting for the selected sign reference to finish capturing."
        elif event == "sign_adjusted":
            before = self._scene.snapshot()
            after = self._scene.adjust_sign(1.0)
            self._verify_revision(before, after)
            self._record(event)
        elif event == "revision_checked":
            self._verify_revision(self._revision_before, self._scene.snapshot())
            self._show_example(event, lines=("The sign now fits the facade.",
                                            "The body, awning and other practice objects kept their transforms."))
        elif event in {"preview_saved", "project_saved"}:
            self._export(event)
        elif event == "delivery_verified":
            files = (str(attempt.checkpoint.get("preview", "")), str(attempt.checkpoint.get("project", "")))
            if not all(path and Path(path).is_file() and Path(path).stat().st_size > 12 for path in files):
                raise ValueError("Save both the preview and editable project first")
            bpy.ops.wm.path_open(filepath=str(Path(files[0]).parent))
            self._record(event)
        elif event == "recovery_plan_revised":
            self._show_example(event, lines=("Original: change the whole exhibit.", "Revised: adjust only the practice sign.",
                                            "Keep all other objects and the original project unchanged."))
        elif event == "checkpoint_saved":
            self._scene.save_checkpoint(self.store.checkpoint_dir() / "recovery.json")
            self._record(event)
        elif event == "recovery_error_applied":
            self._scene.adjust_sign(1.55)
            self._record(event)
        elif event == "practice_dispatch_stopped":
            if self._genesis.pause():
                self._save_state(dispatch_stopped=True)
                self._record(event)
        elif event == "checkpoint_restored":
            if not attempt.checkpoint.get("dispatch_stopped"):
                raise ValueError("Stop further practice actions before restoring")
            self._scene.restore_checkpoint(self.store.checkpoint_dir() / "recovery.json")
            self._record(event)

    def map_regions(self) -> tuple[tuple[str, str, bool], ...]:
        if self.attempt is None or self.step is None or not (self.step.id == "map" and self.attempt.course_id == "workbench" or self.step.capability_id == "ui.observe" and self.step.parameters.get("target") == "studio.regions"):
            return ()
        labels = ("Navigation", "Input and conversation", "Scene workspace", "Assets and results")
        return tuple((key, labels[index], index == self._map_index) for index, (key, _text) in enumerate(_MAP))

    def select_map_region(self, index: int) -> None:
        if self.map_regions() and index in range(len(_MAP)):
            self._map_index = index
            self._request(self._reveal_map_region)

    def sample_card_visible(self) -> bool:
        return bool(self.running and self.attempt.course_id == "workbench" and self.step and self.step.id in {"preview", "place"})

    def can_place_sample(self) -> bool:
        return bool(self.sample_card_visible() and self.step.id == "place")

    def preview_sample(self) -> None:
        if self.sample_card_visible():
            event = "sample_previewed" if self.step.id == "preview" else ""
            self._request(lambda: self._show_example(event, artwork="day"))

    def place_sample(self) -> None:
        if self.can_place_sample():
            self.perform_step()

    def _reveal_map_region(self) -> None:
        self.app.set_scene_mode(False)
        key = _MAP[self._map_index][0]
        if key == "studio.regions.results":
            self.app.select_active_panel(AIStudioPanelType.IMAGE_GENERATION)
            self.app.history_panel.reveal()
        self.visuals.point_again()
        self._feedback_emit("start", _MAP[self._map_index][1],
                            token=self._feedback_state_token("region", str(self._map_index)))

    def locate(self) -> None:
        self.help_open = True
        self.visuals.point_again()
        if self._canvas_active:
            self.host.locate()
            return
        if self.step and self.step.id == "map":
            self._request(self._reveal_map_region)
        # Location is guidance only: it never clicks or advances the target.

    def skip_step(self) -> None:
        if self._canvas_active:
            self.host.skip()
            return
        if self._demo is not None:
            return
        identity = (self.attempt.attempt_id, self.step.id) if self.attempt and self.step else None
        def skip() -> None:
            if not self.running or self.step is None or identity != (self.attempt.attempt_id, self.step.id):
                return
            if any(task.step_id == self.step.id for task in self.attempt.pending_tasks):
                raise ValueError("Resolve the submitted task before skipping this step")
            if self.step.capability_id == "generation.image":
                self._material_need = "image"
                self._material_skip = True
                self._prepared = None
                self._submission_reviewed = False
                self.notice = "Choose an input for the following practice, or skip its dependent steps."
                return
            self._skip_current_and_dependencies()
        self._request(skip)

    def _attach_generation_reference(self) -> None:
        attempt = self.attempt
        inputs = tuple(item.uri for item in self._input_materials() if item.type == "image")
        path = (inputs[0] if inputs else self._reference_path or self._selected_artifact or self._previous_image())
        if not path or not self._valid_image(path):
            if attempt.mode == "demo":
                path = str(_ASSETS / "day.jpg")
            else:
                self._material_need = "image"
                return
        if attempt.mode != "demo":
            config = self.app.client.model_config
            if config is None:
                raise ValueError("Choose an image service that supports image references")
            parameter = next((row["name"] for row in config.parameters if row.get("type") == "IMAGE_LIST"), "")
            if not parameter:
                raise ValueError("This service has no image reference input; choose one with reference support")
            assets = self.app.client.get_value(parameter)
            if not isinstance(assets, ImageAssetList):
                assets = ImageAssetList()
            if not any(item.path == path for item in assets):
                assets.add(path, name="Training reference")
            self.app.client.set_value(parameter, assets)
            self._reference_parameter = parameter
        else:
            self._scene.add_sample(path)
        self._reference_path = path
        self._save_state(reference_parameter=self._reference_parameter)
        self._record("reference_attached")

    @staticmethod
    def _request_summary(prepared: PreparedMediaGeneration) -> tuple[str, ...]:
        price = (f"{_T('Estimated credits')}: {prepared.estimated_credits}" if prepared.estimated_credits is not None
                 else _T("Exact cost is unavailable; this request may incur service fees."))
        return (f"{_T('Model')}: {prepared.request.model_name}", prepared.request.prompt,
                _T("Reference images: {count}").format(count=len(prepared.images)), price,
                _T("Confirm this review, then submit separately when you are ready."))

    def consume_generation_submit(self) -> bool:
        if self._canvas_active:
            return True
        if not self.running:
            return False
        attempt = self.attempt
        if self.step and self.step.capability_id == "generation.model" and attempt.mode != "demo":
            self._request(self._prepare_model_generation)
            return True
        if attempt.mode == "demo":
            self.notice = "This legacy record cannot submit new requests. Start a new training attempt."
        elif self.step and self.step.capability_id == "generation.image":
            self._request(self._prepare_generation)
        else:
            self.notice = "Finish the current learning step before submitting a practice request."
        return True

    def _prepare_generation(self) -> None:
        attempt = self.attempt
        if any(task.submission_key == self.step.id for task in attempt.tasks):
            self.notice = "This request already exists. Its original task will be checked; it will not be sent again."
            self._poll_generation()
            return
        prepared = self._generation.prepare()
        self._validate_capability_generation(prepared)
        if attempt.course_id == "reference_iteration":
            actual = {Path(image.path).resolve() for image in prepared.images}
            if not self._reference_path or Path(self._reference_path).resolve() not in actual:
                raise ValueError("The submitted request must include this lesson's chosen reference")
        self._prepared = prepared
        self._submission_reviewed = False
        self._show_example("submission_reviewed", lines=self._request_summary(prepared), local=False)

    def _submit_generation(self) -> None:
        prepared, step, attempt = self._prepared, self.step, self.attempt
        if prepared is None or not self._submission_reviewed or step is None or attempt is None:
            return
        task_id = str(uuid4())
        self.store.reserve_submission(step.id)
        self.store.bind_task(task_id, submission_key=step.id)
        self._save_state(submitted_model=prepared.request.model_name, submitted_prompt=prepared.request.prompt,
                         submitted_references=[str(image.path) for image in prepared.images])
        self._prepared = None
        self._submission_reviewed = False
        # Failures after this point remain bound and require reconciliation.
        GenerationService.get_instance().submit_prepared_image(prepared, task_id=task_id)
        self.notice = "Request submitted. Pause preserves its ID; it does not cancel the service task."
        self._feedback_task("submitted")

    def _poll_generation(self) -> None:
        attempt, step = self.attempt, self.step
        if step is None or not step.requires_task or step.capability_id != "generation.image":
            return
        task = next((row for row in attempt.tasks if row.submission_key == step.id), None)
        if task is None:
            return
        if not task.task_id:
            self.notice = "Submission status is unknown. No automatic retry will be made."
            self._feedback_task("unknown")
            return
        try:
            result = GenerationService.get_instance().get_existing_task(task.task_id)
        except (RuntimeError, ValueError):
            self.notice = "The saved task is unavailable. Check the original task before choosing a new attempt."
            self._feedback_task("unknown")
            return
        if result.task_id != task.task_id:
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
        path = next((path for mime, path in result.outputs if mime.startswith("image/") and Path(path).is_file()), "")
        if not path or not self._valid_image(path):
            self.notice = "The task finished; waiting for a usable downloaded image."
            self._feedback_task("download")
            return
        self._selected_artifact = path
        self._save_state(material_source="generated")
        self.store.set_task_status(task.task_id, "succeeded", artifact_id=path)
        self._record(step.event_for(attempt.mode), task_id=task.task_id, artifact_id=path)

    def _valid_image(self, path: str) -> bool:
        try:
            stat = Path(path).stat()
        except OSError:
            return False
        previous = self._image_validation.get(path)
        if previous is not None and previous[:2] == (stat.st_mtime_ns, stat.st_size):
            return previous[2]
        valid = validate_result_image(path)
        self._image_validation[path] = (stat.st_mtime_ns, stat.st_size, valid)
        return valid

    def _poll_genesis(self) -> None:
        attempt, step = self.attempt, self.step
        if self._genesis is None or step is None:
            return
        if is_capability_course(self.store.current_course()):
            self._poll_generated_genesis()
            return
        observation = self._genesis.observe()
        if observation.get("session_id") != attempt.session_id or observation.get("status") in {"missing", "wrong_attempt"}:
            return
        self._feedback_genesis(str(observation.get("status", "")))
        plan = observation.get("plan", {})
        plan_id = str(plan.get("call_id", ""))
        if step.id in {"plan", "approve"} and plan_id and plan.get("status") == "waiting" and "genesis.review" in self.anchors:
            self.store.bind_identity(plan_id=plan_id)
            self._plan_seen = plan_id
            if step.id == "plan":
                self._record("genesis_plan_reviewed", plan_id=plan_id)
        elif step.id == "approve" and plan_id == attempt.plan_id and plan.get("status") == "approved":
            self._record("genesis_plan_approved", plan_id=plan_id)
        elif step.id in {"build", "adjust"}:
            expected = "training_create_blocks" if step.id == "build" else "training_adjust_sign"
            for action in observation.get("actions", ()):
                if action.get("training_action") != expected or any(action.get(key) != value for key, value in
                    (("session_id", attempt.session_id), ("attempt_id", attempt.attempt_id),
                     ("owner_id", attempt.owner_id), ("scene_id", self._scene.scene_id))):
                    continue
                if step.id == "adjust" and not attempt.plan_id:
                    self.store.bind_identity(plan_id=str(action["plan_call_id"]))
                    attempt = self.attempt
                if action.get("plan_call_id") != attempt.plan_id:
                    continue
                snapshot = self._scene.snapshot()
                if step.id == "build" and not {"body", "awning", "sign"}.issubset({row["role"] for row in snapshot["objects"]}):
                    continue
                if step.id == "adjust":
                    self._verify_revision(self._revision_before, snapshot)
                task_id = str(action["event_id"])
                if not any(row.task_id == task_id for row in attempt.tasks):
                    self.store.reserve_submission(step.id)
                    self.store.bind_task(task_id, submission_key=step.id, session_id=attempt.session_id,
                                         plan_id=attempt.plan_id)
                self.store.set_task_status(task_id, "succeeded")
                self._record(step.event_for(attempt.mode), task_id=task_id, plan_id=attempt.plan_id)
                break

    @staticmethod
    def _verify_revision(before: dict[str, JsonValue], after: dict[str, JsonValue]) -> None:
        old = {row["id"]: row for row in before.get("objects", ())}
        new = {row["id"]: row for row in after.get("objects", ())}
        if old.keys() != new.keys() or not old:
            raise ValueError("The practice object set changed; inspect the scene before continuing")
        for identity, row in old.items():
            if row["role"] != "sign" and row != new[identity]:
                raise ValueError("An unrelated practice object changed; restore its checkpoint")
        sign = next(row for row in new.values() if row["role"] == "sign")
        old_sign = old[sign["id"]]
        if any(sign[key] != old_sign[key] for key in old_sign if key not in {"scale", "dimensions"}):
            raise ValueError("Only the sign scale may change during this correction")
        if (sign["scale"] == old_sign["scale"] or not (.35 <= sign["scale"][0] <= 1.1)
                or abs(sign["scale"][1] - 1.0) > 1e-5 or abs(sign["scale"][0] - sign["scale"][2]) > 1e-5):
            raise ValueError("The sign has not yet been corrected to fit the facade")

    def _export(self, event: str) -> None:
        root = self.store.checkpoint_dir() / "exports"
        key = "preview" if event == "preview_saved" else "project"
        suffix = ".png" if key == "preview" else ".blend"
        path = root / ("training-exhibit-" + uuid4().hex[:8] + suffix)
        if key == "preview":
            self._scene.export_preview(path)
        else:
            self._scene.export_project(path)
        self._save_state(**{key: str(path)})
        self.notice = str(path)
        self._record(event, artifact_id=str(path))

    def pause(self) -> None:
        self._request(self._pause)

    def _pause(self, *, file_changed: bool = False, preserve_feedback: bool = False) -> bool:
        if self._canvas_active:
            if not file_changed:
                self.host._pause()
            return not self.host.legacy_running
        self._feedback_preserve_exit = preserve_feedback and not file_changed
        if not self._feedback_preserve_exit:
            self._clear_feedback()
        if not self.running:
            self._clear_completion()
            return True
        self._exit_pending = True
        if self._genesis is not None and not self._genesis.freeze():
            self.notice = "Pausing: waiting for the current local scene action to finish."
            self._schedule_poll()
            return False
        if not file_changed:
            try:
                self._native_store_receipts()
            except (OSError, RuntimeError, ValueError, ReferenceError):
                self._exit_pending = False
                self._feedback_preserve_exit = False
                raise
            # A settled lesson is a frozen record. Later work remains in the
            # Blender scene and must not rewrite its accepted result snapshot.
            if self.attempt and self.attempt.finished and not self._completion_snapshot_saved:
                # The completion record is already stored and leaving keeps the
                # practice Scene in this file, so a failed snapshot only loses
                # later "continue exploring"; it must never trap the learner.
                try:
                    self._scene.save_checkpoint(self.store.checkpoint_dir() / "resume.json")
                    self._save_state()
                    self._completion_snapshot_saved = True
                except (OSError, RuntimeError, ValueError, ReferenceError) as exc:
                    logger.warning("Leaving a finished practice without its scene snapshot: %s", exc)
            elif not self.attempt or not self.attempt.finished:
                try:
                    self._scene.save_checkpoint(self.store.checkpoint_dir() / "resume.json")
                except (OSError, RuntimeError, ValueError, ReferenceError):
                    self._exit_pending = False
                    self._feedback_preserve_exit = False
                    raise
        # Return the original composer only after the practice has been saved.
        # A failed checkpoint leaves this scene visible for an explicit retry.
        if self._genesis is not None and not self._genesis.pause():
            self.notice = "Pausing: waiting for the current local scene action to finish."
            self._schedule_poll()
            return False
        if not file_changed:
            try:
                self._native_prepare_leave()
                self._scene.leave(self.app.context)
            except (OSError, RuntimeError, ValueError, ReferenceError):
                self._exit_pending = False
                self._feedback_preserve_exit = False
                raise
        self._native_close()
        if self._generation is not None:
            self._generation.leave()
        if not self.attempt or not self.attempt.finished:
            self._save_state()
        self.store.pause()
        self._scene = None
        self._generation = None
        self._genesis = None
        self._prepared = None
        self._demo = None
        self._clear_completion()
        self._exit_pending = False
        self._feedback_preserve_exit = False
        self.host.visible = not file_changed
        self._center_focus_pending = True
        if bpy.app.driver_namespace.get(_OWNER) == id(self.host):
            bpy.app.driver_namespace.pop(_OWNER, None)
        if not file_changed:
            self.app._refresh_fake_context_rna(bpy.context)
            self.app.set_scene_mode(self._previous_scene_mode)
        self.visuals.close()
        self._cancel_planning()
        self._clear_material_picker()
        return True

    def invalidate_file(self) -> bool:
        self.cancel_source_request()
        if self._canvas_active:
            self._clear_feedback()
            self._clear_completion()
            return True
        return self._pause(file_changed=True)

    def shutdown(self) -> bool:
        if self._disposed:
            return True
        if self._canvas_active:
            # The editor may refuse closing while a gesture or save is pending.
            # Its host calls shutdown again only after releasing the visit.
            return True
        attempt = self.attempt
        if attempt and self.step and (self.step.event == "studio_reopened" or self.step.capability_id == "ui.observe" and self.step.parameters.get("target") == "studio.entry"):
            self._save_state(studio_closed=True)
        if not self._pause():
            return False
        try:
            self._save_goal()
        except OSError as exc:
            logger.warning("Training goal draft could not be saved: %s", exc)
        self._planner.close()
        self._close_learning_sources()
        self._clear_material_picker()
        self._closed = self._disposed = True
        self.visuals.close()
        return True

    def board_snapshot(self) -> JourneyBoardView:
        progress = self.store.read()
        current_file = project_context.snapshot()[1]
        courses, saved = [], []
        for course in self.store.list_courses():
            if course.id.startswith(CANVAS_REPLAY_PREFIX):
                continue
            attempt = progress.latest(course.id, "practice")
            media = ()
            checkpoint = attempt.checkpoint if attempt else {}
            result, reference = str(checkpoint.get("selected_artifact", "")), str(checkpoint.get("reference_path", ""))
            origin = self._image_origin(str(checkpoint.get("material_source", "")))
            if course.id == "first_generation" and result and self._valid_image(result):
                media = (JourneyMediaView(result, origin, "file", caption=origin),)
            elif course.id == "reference_iteration" and all(path and self._valid_image(path) for path in (reference, result)):
                media = (JourneyMediaView(reference, "Before", "file"), JourneyMediaView(result, "After", "file"))
            elif course.id == "delivery":
                preview = str(checkpoint.get("preview", ""))
                if preview and self._valid_image(preview):
                    media = (JourneyMediaView(preview, "Your preview", "file"), JourneyMediaView("delivery", "Files and preview", "delivery"))
            elif is_capability_course(course) and result and self._valid_image(result):
                media = (JourneyMediaView(result, origin, "file", caption=origin),)
            presentation = course_presentation(course.id)
            if not media and course.id == CANVAS_COURSE_ID:
                media = (JourneyMediaView(str(_ASSETS / 'canvas.png'), 'Course material', 'file', caption='Course material'),)
            elif not media and course.id == "prologue_workbench":
                media = (JourneyMediaView("workbench", "Workbench overview", "workbench"),)
            elif not media and course.id == "chapter_sword":
                media = (
                    JourneyMediaView(str(_ASSETS / "chronicle" / "sword-presentation.jpg"),
                                     "Rendered example", "file", caption="Course material"),
                    JourneyMediaView(str(_ASSETS / "chronicle" / "sword-structure.jpg"),
                                     "Structure", "file", caption="Course material"),
                    JourneyMediaView(str(_ASSETS / "chronicle" / "sword-detail.jpg"),
                                     "Detail", "file", caption="Course material"),
                )
            elif not media and presentation.section not in {"legacy", "blender", "blender_challenge"}:
                media = (JourneyMediaView(course.cover, "Art direction study", caption="Art direction study"),)
            view = JourneyCourseView(course.id, course.number, course_display_title(course), course.summary, presentation.outcome or course.summary,
                artwork=course.cover, duration=course.duration, status=attempt.status if attempt else "not_started",
                done=len(attempt.completed_steps) if attempt else 0, total=len(course.steps), media=media,
                section=presentation.section, industry=presentation.industry, story=presentation.story,
                optional_parent=presentation.optional_parent, next_course_id=presentation.next_course_id,
                has_completion=any(item.course_id == course.id and item.finished and not item.pending_tasks
                                   for item in progress.attempts),
                replay_steps=self._canvas_replay_choices() if course.id == CANVAS_COURSE_ID else (),
                # A paused attempt from another Blender file cannot be continued
                # here; the card must not offer an action the host will refuse.
                foreign_file=bool(attempt and not attempt.finished and attempt.file_id != current_file))
            courses.append(view)
            if course.source == "generated":
                saved.append(view)
        for attempt in progress.attempts:
            if attempt.mode != "practice" or attempt.finished or course_presentation(attempt.course_id).section != "legacy":
                continue
            course = self.store.course_for(attempt)
            if course.source == "generated":
                continue
            saved.append(JourneyCourseView("attempt:" + attempt.attempt_id, course.number,
                course_display_title(course), "Resume the original practice and its saved materials.", "",
                status=attempt.status, done=len(attempt.completed_steps), total=len(course.steps)))
        for attempt in self.store.legacy_pending_attempts():
            course = self.store.course_for(attempt)
            saved.append(JourneyCourseView("legacy:" + attempt.attempt_id, course.number,
                course_display_title(course), "Legacy record · Continue checking the original submitted task.", "",
                status=attempt.status, done=len(attempt.completed_steps), total=len(course.steps)))
        legacy = self._legacy_canvas_snapshot
        if legacy is not None:
            saved.append(JourneyCourseView('legacy_canvas', '', 'Earlier image practice',
                'Continue your saved image-editing progress without changing its files.', '',
                status=legacy.status, done=len(legacy.completed_steps), total=len(legacy.course.steps),
                has_completion=legacy.finished))
        return JourneyBoardView(tuple(courses), self.selected_course_id, invitation=self.host.invitation,
            error=self.error or self.host.error, notice=self.notice, page=self._board_page,
            goal=self._goal_snapshot(), saved_courses=tuple(saved))

    def _image_origin(self, source: str | None = None) -> str:
        if source is None:
            source = str(self.attempt.checkpoint.get("material_source", "")) if self.attempt else ""
        return {"generated": "Your generated result", "builtin": "Course material", "imported": "Your selected image", "previous": "Previous chapter result"}.get(source, "Training material")

    def _target_rect(self, target: str) -> Rect | None:
        if self._demo is not None or imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP_ID):
            return None
        if target in {"scene.selection", "scene.focus"} and self._scene is not None:
            try:
                obj = self._practice_object()
                ctx = self.app.context
                points = [location_3d_to_region_2d(ctx.region, ctx.region_data, obj.matrix_world @ Vector(corner))
                          for corner in obj.bound_box]
                pixels = [self.app.region_to_imgui_position(tuple(point)) for point in points if point is not None]
                if pixels:
                    x, y = min(p[0] for p in pixels), min(p[1] for p in pixels)
                    return x, y, max(p[0] for p in pixels) - x, max(p[1] for p in pixels) - y
            except (ValueError, RuntimeError, ReferenceError):
                pass
        return self.anchors.get(target)

    def coach_snapshot(self) -> JourneyCoachView | None:
        if self._canvas_active:
            return self._canvas_coach()
        attempt, step = self.attempt, self.step
        if attempt and attempt.finished and self._completion_pending:
            course = self.store.current_course()
            return JourneyCoachView(course.id, course_display_number(course.id, course.number), 'Finishing practice',
                'Waiting for the current scene action before showing your results.', '',
                len(course.steps), len(course.steps), completed=len(attempt.completed_steps),
                busy=True, action_enabled=False, can_skip=False, error=self.error)
        if attempt is None or step is None:
            return None
        course = self.store.current_course()
        target, instruction = step.target_id, step.instruction
        if (step.id == "map" and course.id == "workbench") or (step.capability_id == "ui.observe" and step.parameters.get("target") == "studio.regions"):
            target, instruction = _MAP[self._map_index]
        if course.id == "prologue_workbench" and step.id == "return":
            target = ""
        if step.id == "find" and not self.help_open:
            target = ""
        elif step.id == "find":
            target = "studio.mode.image"
        rect = self._target_rect(target) if target else None
        label = step.action_label
        if attempt.mode != "demo" and step.requires_task and step.capability_id in {"generation.image", "generation.model"}:
            label = "Confirm submission · May incur fees" if self._prepared and self._submission_reviewed else "Review the live request"
        model = self._training_model_status()
        self._shown_model_binding = model.binding
        choices = self._material_choices()
        if self._pending_revision is not None:
            choices = (JourneyChoiceView("apply_revision", "Apply remaining steps", "Keep completed work and submitted tasks."),
                       JourneyChoiceView("discard_revision", "Keep the current route"))
        if self._material_need:
            instruction = "Choose a starting material to continue this practice."
            label, rect = "", None
        if is_capability_course(course):
            targets = {"generation.image": "generation.submit", "generation.review": "generation.model",
                       "brief.review": "generation.prompt", "genesis.plan": "genesis.input",
                       "genesis.approve": "genesis.review", "scene.select": "scene.selection",
                       "scene.focus": "scene.focus", "scene.reference": "scene.selection"}
            target = targets.get(step.capability_id, target)
            rect = self._target_rect(target) if target and not self._material_need else None
        source_label, source_image, source_quote, source_url = self.lesson_step_source()
        verification = "Confirmed by you; not automatically checked" if step.capability_id == "manual.perform" else ""
        if step.capability_id == "manual.perform":
            label = "I completed this step"
            instruction += "\n" + _T("Check your result:") + " " + str(step.parameters["expected"])
        remaining = tuple(item for item in course.steps if item.id not in attempt.completed_steps + attempt.skipped_steps)
        final_step = len(remaining) == 1
        if final_step and step.capability_id == "manual.perform":
            label = "Confirm and finish practice"
        view = JourneyCoachView(course.id, course_display_number(course.id, course.number), step.title, instruction, step.hint,
            next(i for i, item in enumerate(course.steps) if item.id == step.id) + 1, len(course.steps),
            completed=len(attempt.completed_steps), action_label=label, action_enabled=not self._exit_pending and self._demo is None,
            awaiting_confirmation=self._demo is not None, final_step=final_step,
            final_outcome="After this step, review your practice and available results." if final_step else "",
            note=self.notice, error=self.error, target_rect=rect, target_label=_TARGET_LABELS.get(target, ""),
            busy=self._feedback_busy or bool(attempt.pending_tasks),
            target_unavailable="Open the indicated workspace or control to see its guide." if target and rect is None else "",
            mode=attempt.mode, choices=choices,
            source_label=source_label, source_image=source_image, source_quote=source_quote,
            source_url=source_url, verification=verification,
            help_busy=self._planner.busy, help_text=self._help_text,
            help_goal=self._adjustment_text,
            help_service=_T("Selected service: {name}. Creating a route or requesting help may incur fees.").format(name=model.label) if model.ready else _T(model.reason),
            help_available=model.ready,
            can_skip=not self._exit_pending and self._demo is None and not any(task.step_id == step.id for task in attempt.pending_tasks))
        return self._native_coach(view)

    def hit_test(self, position: tuple[float, float]) -> bool:
        popup_rects = tuple(rect for key, rect in self.control_rects.items() if key.startswith("dropdown-popup:"))
        for rect in (self.window_rect, self.hud_rect, self.control_rects.get("demo_window"), self.control_rects.get("sample_window"), self.control_rects.get("completion_window"), *popup_rects):
            if rect is not None:
                x, y, width, height = rect
                if x <= position[0] <= x + width and y <= position[1] <= y + height:
                    return True
        return False

    def draw(self) -> None:
        self.window_rect = self.hud_rect = None
        self.control_rects.clear()
        if self._closed:
            return
        self._poll_learning_sources()
        self._poll_planning()
        if self.completion_snapshot() is not None:
            if self.completion_collapsed:
                draw_journey_completion_return(self)
                if self._demo is not None:
                    self._demo_ready = draw_journey_demo(self) or self._demo_ready
            else:
                draw_journey_completion(self)
        elif self.visible:
            draw_journey_center(self)
        elif self.running:
            draw_journey_sample_card(self)
            draw_journey_hud(self)
            if self._demo is not None:
                self._demo_ready = draw_journey_demo(self) or self._demo_ready
        self._schedule_poll()
