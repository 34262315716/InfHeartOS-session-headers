"""Side-rail tool that generates a new material for one scene model.

The draft is a ``MaterialWorkshop``: the panel binds it to a dragged or active
model, sends it to generation history, and leaves versions, comparison and
applying to the material workbench.

With the generation placeholder on, the model shows a working box (its bounding
box) while the material generates, and the finished material replaces the
model's original; with it off, the material goes to the history only.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import bpy
from slimgui import imgui

from ...i18n import _T
from ...logger import logger
from ...utils import get_pref
from ...utils.asset_transfer import AssetTransferError, scene_asset_payload, source_models
from ..account import Account
from ..agent.project_context import capture_guard
from ..assets.paths import app_cache_dir
from ..clients.history.history import StudioHistory, StudioHistoryItem
from ..core.common import GenerationType
from ..core.generation_placeholders import MANUAL_OWNER, PLACEHOLDERS, SWITCH, Placeholder
from ..core.generation_state import ToolState
from ..core.model_import import ModelImportError, import_model_into_scene
from ..core.model_thumbnail import render_scene_object_thumbnail
from ..core.pricing import round_price
from ..core.retexture_request import (DEFAULT_TEXTURE_ALIGNMENT, DEFAULT_TEXTURE_QUALITY, RETEXTURE_MODEL,
                                      TEXTURE_ALIGNMENTS, TEXTURE_GUIDANCE_SLOTS, TEXTURE_QUALITIES)
from ..descriptors.asset_list import _calc_asset_grid, hover_preview_allowed, reference_cell_label
from ..descriptors.images import AppHelperDraw
from ..descriptors.media_tool_ui import IconToolCell
from ..descriptors.reference_cell import (draw_reference_close_icon, reference_close_button, render_reference_add_cell,
                                          render_reference_image_cell)
from ..descriptors.reference_views import VIEW_DIRECTIONS, VIEW_EMPTY_ICONS, VIEW_LABELS
from ..gui.app.style_scopes import push_panel_body, push_scrollbar
from ..gui.app.themes import get_theme
from ..gui.asset_drag import asset_drag_source, current_asset_payload
from ..gui.asset_drag_payload import AssetDragPayload, iter_asset_leaves, material_cover_payload
from ..gui.components.reference_views import ReferenceViewQueue, ReferenceViewSlot
from ..gui.controls import (Box, BoxStyle, Dropdown, DropdownStyle, ImageCell, SegmentedControl,
                            decorated_control_metrics, dropdown_style, segmented_control_style)
from ..gui.display_scale import ui_unit
from ..gui.generation_controls import (GenerationBatchCount, GenerationSubmitButton, PlaceholderToggle,
                                      clamp_batch_count, draw_generation_model_dropdown, generation_submit_label)
from ..gui.material_symbols import material_icon
from ..gui.paint import StrokeLayer
from ..gui.texture import TexturePool
from ..gui.tooltip import HoverRect, draw_item_tooltip, hover_rect, request_item_tooltip
from ..gui.widgets import DEFAULT_CHILD_FLAGS, mouse_hovering_rect, with_child
from ..gui.window_bounds import get_viewport_safe_rect
from ..image_edit.description_input import draw_description_input
from ..ops import FileCallbackRegistry
from ..panels.types import AIStudioPanelType
from ..refinement.material_transfer import single_target, target_object
from ..refinement.material_versions import object_texture_tasks
from ..refinement.material_workshop import MaterialWorkshop, apply_history_material
from .generation_placeholder_view import task_progress
from .refinement_ui import PendingMaterialApplication
from .seamless_texture_form import SeamlessTextureForm
from .reference_image_strip import ReferenceImageStrip, ReferenceStripHooks, draw_reference_box, draw_reference_tools

if TYPE_CHECKING:
    from ..gui.app.themes import Theme
    from ..panels.app import AIStudio

# Key of this panel's inputs in the generation state store.
_STATE_KEY = "material_generation"
# Ring width of the descriptor cards' default double-ring decoration.
_CARD_RING = 3.0
_HEADER_CONFIG = {"icon": material_icon("material_generation"), "title": "Material Generator", "label": "Material"}
# Generation modes: a material baked onto one scene model, or a tileable texture for any surface.
MODE_MODEL = "model"
MODE_SEAMLESS = "seamless"
_MODES = ((MODE_MODEL, "Model material"), (MODE_SEAMLESS, "Seamless texture"))
_NO_MODEL = "Add a model first, then generate its material"
_NO_SELECTION = "Add a model or select one in the 3D view, then generate its material"
_GUIDANCE_LABELS = (("text", "Text guidance"), ("image", "Single-image guidance"), ("images", "Multiview guidance"))
# Hover explanations, in the order of the choices they explain.
_MODE_TIPS = (
    ("Generates a new material for one model in the scene, painted to fit its shape and UVs.",
     "Uses Tripo texturing; the credits follow the texture quality."),
    ("Generates a tileable PBR texture from a description with an image model.",
     "Apply it to any selected surface; it repeats without visible seams."),
)
_GUIDANCE_TIPS = (
    "Describe the material in words; a style reference image is optional.",
    "Paints the model after one reference image of the material or object.",
    "Paints the model after its front, back, left and right views; the front and at least one other view are "
    "required.",
)
_ALIGNMENT_TIPS = (
    "Fits the texture to the model's shape first; colors may differ from the reference image.",
    "Keeps the reference image's colors first; details may fit the shape less closely.",
)
# Height over width of the bound model's preview: the asset viewer's wide frame.
_PREVIEW_ASPECT = 0.48
# Height cap in ui units, shared by the empty slot and the preview: a wide panel must not grow them without bound.
_MODEL_BOX_MAX_HEIGHT = 88.0
# Pixel size of the bound model's rendered still.
_PREVIEW_RESOLUTION = 384
_IMAGE_FILTER_GLOB = "*.png;*.jpg;*.jpeg;*.webp"
# Seconds between history checks for submitted materials waiting to replace the original.
_APPLY_POLL_INTERVAL = 0.25


def accepts_model_payload(payload: AssetDragPayload) -> bool:
    """A scene model (or a group of them) frozen by the drag, or a model-material result: its textured model is
    imported into the scene and bound. Other files and history models are not in the scene."""
    if not payload.items and payload.media_kind == "material" and payload.path:
        return True
    if payload.items or not (payload.scene_object or payload.scene_objects):
        return False
    leaves = tuple(iter_asset_leaves(payload))
    return bool(leaves) and all(leaf.media_kind == "model" for leaf in leaves)


class MaterialGenerationPanel:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self._workshop = MaterialWorkshop(app)
        self._submitting = False
        self._mode_control = SegmentedControl(segmented_control_style(), "##MaterialMode").on_item_hovered(
            lambda index, _value, text: self._tips(list(_MODE_TIPS[index]), text, f"material_generation:mode:{index}"))
        self._dropdown = Dropdown(dropdown_style(), "##MaterialModelSelect")
        self._model_cell = ImageCell("##MaterialTargetCell")
        self._submit_button = GenerationSubmitButton()
        self._active_tool = IconToolCell("material-active-object", "media/material_active_object")
        self._workbench_tool = IconToolCell("material-workbench", "media/material_workbench")
        self._tools = (self._active_tool, self._workbench_tool)
        self._card_style_theme: Theme | None = None
        self._card_style: BoxStyle | None = None
        self._guidance_dropdown = Dropdown(dropdown_style(), "##MaterialGuidance")
        self._alignment_dropdown = Dropdown(dropdown_style(), "##MaterialAlignment")
        self._quality_dropdown = Dropdown(dropdown_style(), "##MaterialQuality")
        self._batch_control = GenerationBatchCount("##MaterialBatchCount")
        self._quality_terms: tuple[str, ...] = ()
        self._quality_choices: list[tuple[str, str]] = []
        self._placeholder_toggle = PlaceholderToggle("##MaterialPlaceholder")
        # Submitted tasks (placeholder on) whose result replaces the bound object's material once history reports
        # success.
        self._material_applications: dict[str, PendingMaterialApplication] = {}
        self._apply_poll_pending = False
        self._next_apply_poll = 0.0
        self._view_queue = ReferenceViewQueue("MaterialViews")
        self._view_cell = ImageCell("##MaterialViewCell")
        # (font, font size, captions) -> the narrowest cell that fits the direction captions.
        self._view_metrics: tuple[imgui.Font | None, float, tuple[str, ...], float] = (None, 0.0, (), 0.0)
        self._option_style: tuple[Theme | None, DropdownStyle | None, tuple[StrokeLayer, ...]] = (None, None, ())
        self._view_picker = ""
        # The bound model's rendered still, and the scene-model drag it starts (it keeps the still as its preview).
        self._preview_path = ""
        self._preview_payload: AssetDragPayload | None = None
        self._references = ReferenceImageStrip(app, "MaterialReference", ReferenceStripHooks(
            paths=self._reference_paths, limit=lambda: 1, add=self._add_reference, remove=self._remove_reference,
            report=self.app.push_warning_message, visible=self._model_visible))
        state = self.app.generation_state_store.tool_state(_STATE_KEY)
        workshop = self._workshop
        prompt = state.get("prompt")
        workshop.prompt = prompt if isinstance(prompt, str) else ""
        guidance = state.get("guidance")
        workshop.guidance_mode = guidance if isinstance(guidance, str) and guidance in TEXTURE_GUIDANCE_SLOTS else "text"
        quality = state.get("quality")
        workshop.texture_quality = (quality if isinstance(quality, str) and quality in TEXTURE_QUALITIES
                                    else DEFAULT_TEXTURE_QUALITY)
        alignment = state.get("alignment")
        workshop.texture_alignment = (alignment if isinstance(alignment, str) and alignment in TEXTURE_ALIGNMENTS
                                      else DEFAULT_TEXTURE_ALIGNMENT)
        mode = state.get("mode")
        self.mode = mode if mode in {MODE_MODEL, MODE_SEAMLESS} else MODE_MODEL
        model = state.get("model")
        # The image model for seamless textures; model materials always use Tripo's texturing.
        self.image_model = model if isinstance(model, str) and model != RETEXTURE_MODEL else ""
        count = state.get("count")
        # Runs per click, shared by both modes.
        self.batch_count = clamp_batch_count(int(count)) if isinstance(count, str) and count.isdigit() else 1
        self._seamless = SeamlessTextureForm(app, self._seamless_visible)

    @property
    def workshop(self) -> MaterialWorkshop:
        return self._workshop

    def _visible(self) -> bool:
        return self.app.active_panel == AIStudioPanelType.MATERIAL_GENERATION

    def _seamless_visible(self) -> bool:
        return self._visible() and self.mode == MODE_SEAMLESS

    def _model_visible(self) -> bool:
        return self._visible() and self.mode == MODE_MODEL

    @property
    def model_name(self) -> str:
        return RETEXTURE_MODEL if self.mode == MODE_MODEL else self.image_model

    def _persist(self) -> None:
        workshop = self._workshop
        state: ToolState = {"prompt": workshop.prompt, "mode": self.mode, "model": self.image_model,
                            "guidance": workshop.guidance_mode, "quality": workshop.texture_quality,
                            "alignment": workshop.texture_alignment, "count": str(self.batch_count)}
        self.app.generation_state_store.save_tool_state(_STATE_KEY, state)

    def shutdown(self) -> None:
        FileCallbackRegistry.unregister_callback(self._view_picker)
        self._clear_preview()
        self._references.close()
        self._seamless.shutdown()
        self._material_applications.clear()
        self._workshop.close()

    def tick(self) -> None:
        """Every frame, drawn or not: collect finished seamless texture jobs and apply finished materials."""
        self._seamless.tick()
        if not self._material_applications or self._apply_poll_pending or time.monotonic() < self._next_apply_poll:
            return
        self._apply_poll_pending = True
        self._next_apply_poll = time.monotonic() + _APPLY_POLL_INTERVAL
        self.app.schedule_action(self._poll_material_applications)

    def _poll_material_applications(self, _context: bpy.types.Context) -> None:
        """Move each task's box along, replace the original material with each successful result (unless the user
        closed its box: then it stays in the history only); failed or vanished tasks are dropped."""
        self._apply_poll_pending = False
        history = StudioHistory.get_instance()
        for task_id, pending in tuple(self._material_applications.items()):
            item = history.find_by_task_id(task_id, pending.scope)
            if item is not None and not item.is_finished():
                PLACEHOLDERS.progress(task_id, task_progress(item))
                continue
            del self._material_applications[task_id]
            holder = PLACEHOLDERS.of_task(task_id)
            if item is None or item.status == item.STATUS_CANCELLED:
                PLACEHOLDERS.finish(task_id)
            elif item.status != item.STATUS_SUCCESS:
                PLACEHOLDERS.finish(task_id, error=item.error_message or _T("Generation failed"))
            elif holder is not None and holder.dropped:
                PLACEHOLDERS.kept(holder.id)
            else:
                self._apply_generated_material(item, pending, holder)

    def _apply_generated_material(self, item: StudioHistoryItem, pending: PendingMaterialApplication,
                                  holder: Placeholder | None) -> None:
        try:
            if not pending.file_current():
                raise ValueError("The original Blender file was closed or reloaded")
            if pending.scope != Account.get_instance().session_scope:
                raise ValueError("The generation account changed")
            tasks = object_texture_tasks(StudioHistory.get_instance().items, pending.scope, pending.target)
            if tasks and tasks[-1].task_id != item.task_id:
                raise ValueError("A newer material version was submitted for this object")
            name = apply_history_material(self.app.context, item, pending.target)
        except (OSError, ValueError, RuntimeError, ReferenceError, TypeError) as error:
            if holder is not None:
                PLACEHOLDERS.fail(holder.id, _T(str(error)))
            self.app.push_warning_message(_T("Texture saved to history. {reason}").format(reason=_T(str(error))))
        else:
            if holder is not None:
                PLACEHOLDERS.landed(holder.id, (name,))
            if pending.target == self._workshop.target:
                # The still shows the material the model now wears.
                self.app.schedule_action(self._recapture_preview)
            self.app.push_success_message(_T("Material applied to “{name}”").format(name=name))

    # -- model binding ---------------------------------------------------------

    def bind_objects(self, objects: tuple[bpy.types.Object, ...]) -> None:
        """Bind the one static mesh under ``objects``; runs on the modal timer because it writes ID properties."""
        if not objects:
            self.app.push_warning_message(_NO_MODEL)
            return
        try:
            obj = single_target(objects)
            self._workshop.bind(obj)
        except ValueError as error:
            self.app.push_warning_message(str(error))
            return
        self._capture_preview(obj)

    def _submit_selected(self, context: bpy.types.Context) -> None:
        """Generate with no model added: bind the one selected in the 3D view, then submit for it."""
        objects = tuple(context.selected_objects)
        if not objects:
            self._submitting = False
            self.app.push_warning_message(_NO_SELECTION)
            return
        self.bind_objects(objects)
        if not self._workshop.can_submit:
            # bind_objects reported why (several meshes, a rigged model, ...).
            self._submitting = False
            return
        self._submit(context)

    def _bind_active(self, context: bpy.types.Context) -> None:
        active = context.active_object
        self.bind_objects((active,) if active is not None else tuple(context.selected_objects))

    def _drop_model(self, payload: AssetDragPayload) -> bool:
        def bind(context: bpy.types.Context) -> None:
            if payload.media_kind == "material":
                self._bind_material_result(payload.path)
                return
            try:
                objects = source_models(context, payload)
            except (AssetTransferError, ReferenceError) as error:
                self.app.push_warning_message(str(error))
                return
            self.bind_objects(tuple(objects))

        self.app.schedule_action(bind)
        return True

    def _bind_material_result(self, path: str) -> None:
        """Import a model-material result's textured model and bind it."""
        try:
            names = import_model_into_scene(path)
        except (ModelImportError, RuntimeError, OSError) as error:
            self.app.push_warning_message(str(error))
            return
        objects = tuple(obj for name in names if (obj := bpy.data.objects.get(name)) is not None)
        self.bind_objects(tuple(obj for obj in objects if obj.parent not in objects))

    def _unbind(self) -> None:
        self._workshop.unbind()
        self._clear_preview()

    # -- model preview ---------------------------------------------------------

    def _capture_preview(self, obj: bpy.types.Object) -> None:
        """Render a still of the bound mesh and keep a scene-model drag for it; runs on the modal timer. A still,
        not a live 3D preview: that one redrew the model every frame and slowed the whole interface."""
        self._clear_preview()
        payload = scene_asset_payload(self.app.context, obj)
        path = str(app_cache_dir("material_generation") / f"model_{uuid4().hex}.png")
        try:
            self._preview_path = render_scene_object_thumbnail(obj, path, _PREVIEW_RESOLUTION)
        except (RuntimeError, ValueError, ReferenceError, OSError) as error:
            logger.warning("Cannot preview the material model: %s", error)
        if payload is not None and payload.media_kind == "model":
            self._preview_payload = replace(payload, preview_path=self._preview_path)

    def _clear_preview(self) -> None:
        path, self._preview_path, self._preview_payload = self._preview_path, "", None
        if path:
            Path(path).unlink(missing_ok=True)

    def _recapture_preview(self, context: bpy.types.Context) -> None:
        if self._workshop.target is None:
            return
        try:
            obj = self._target_object(context)
        except ValueError:
            return
        self._capture_preview(obj)

    def _open_workbench(self, context: bpy.types.Context) -> None:
        """Show the bound model in the material workbench, at its newest version when it has one."""
        workshop = self._workshop
        latest = workshop.latest_version()
        if latest is not None and workshop.scope is not None:
            item = StudioHistory.get_instance().find_by_task_id(latest.task_id, workshop.scope)
            if item is not None:
                self.app.refinement.open_texture_history(item)
                return
        if workshop.target is None:
            self.app.push_warning_message(_NO_MODEL)
            return
        try:
            obj = workshop.target and self._target_object(context)
            snapshot = self.app.scene_actions.service.capture(context, [obj])
        except (ValueError, RuntimeError, ReferenceError) as error:
            self.app.push_warning_message(str(error))
            return
        self.app.scene_actions.start_move(snapshot, "retexture")

    def _target_object(self, context: bpy.types.Context) -> bpy.types.Object:
        return target_object(context, self._workshop.target)

    # -- reference -----------------------------------------------------------

    def _single_slot(self) -> str:
        """The one reference slot of text (style image) and single-image guidance."""
        return TEXTURE_GUIDANCE_SLOTS[self._workshop.guidance_mode][0]

    def _reference_paths(self) -> tuple[str, ...]:
        reference = self._workshop.references.get(self._single_slot())
        return (reference.path,) if reference is not None else ()

    def _set_reference(self, slot: str, path: str) -> None:
        if not self._workshop.can_edit_reference(slot):
            return
        try:
            self._workshop.set_reference_path(slot, path)
        except (ValueError, OSError) as error:
            self.app.push_warning_message(str(error))

    def _add_reference(self, paths: tuple[str, ...]) -> None:
        self._set_reference(self._single_slot(), paths[0])

    def _remove_reference(self, _path: str) -> None:
        self._workshop.clear_reference(self._single_slot())

    def _choose_view_reference(self, slot: str) -> None:
        """Open the file importer for one multiview slot; operators cannot open from the draw callback."""
        FileCallbackRegistry.unregister_callback(self._view_picker)

        def selected(paths: list[str]) -> None:
            self._view_picker = ""
            if paths:
                self.app.schedule_action(lambda _context: self._set_reference(slot, paths[0]))

        self._view_picker = FileCallbackRegistry.register_callback(selected)
        if not self._view_picker:
            self.app.push_warning_message("The file picker is busy. Close it and try again.")
            return
        try:
            bpy.ops.bas.file_importer("INVOKE_DEFAULT", callback_id=self._view_picker, filter_glob=_IMAGE_FILTER_GLOB)
        except (RuntimeError, TypeError, ValueError) as error:
            FileCallbackRegistry.unregister_callback(self._view_picker)
            self._view_picker = ""
            self.app.push_warning_message(str(error))

    def _drop_view(self, slot: str, payload: AssetDragPayload) -> bool:
        workshop = self._workshop
        if not workshop.can_edit_reference(slot):
            return False
        payload = material_cover_payload(payload)
        self.app.schedule_action(lambda _context: workshop.set_reference(slot, payload)
                                 if workshop.can_edit_reference(slot) else None)
        return True

    # -- submit ----------------------------------------------------------------

    def _submit(self, context: bpy.types.Context) -> None:
        workshop = self._workshop
        try:
            if not workshop.begin_submit():
                # The model went away (or was never bound) since the click.
                self.app.push_warning_message(_NO_MODEL)
                return
            file_current = capture_guard()
            for run in range(self.batch_count):
                if run and not workshop.begin_submit():
                    break
                workshop.submit()
                if workshop.phase not in {"running", "uncertain"}:
                    break
                if (SWITCH.enabled and workshop.phase == "running" and workshop.task_id and workshop.scope
                        and workshop.target):
                    self._place(context, workshop.task_id, file_current)
                    self._material_applications[workshop.task_id] = PendingMaterialApplication(
                        workshop.scope, workshop.target, file_current)
                # History owns each submitted task; the next run starts from the same draft.
                workshop.resume_draft()
            self.app.push_success_message("Material generation submitted")
        except ValueError as error:
            self.app.push_warning_message(str(error))
        except Exception as error:
            logger.exception("Material generation submit failed")
            self.app.push_error_message(error)
        finally:
            self._submitting = False
            # History owns the submitted task; the panel goes back to a draft for the same model.
            workshop.resume_draft()

    def _place(self, context: bpy.types.Context, task_id: str, file_current: Callable[[], bool]) -> None:
        """The working box on the model the material goes onto: its bounding box, following the model."""
        try:
            obj = self._target_object(context)
        except (ValueError, ReferenceError):
            return
        PLACEHOLDERS.track(MANUAL_OWNER, task_id, obj.name, tuple(obj.matrix_world.translation), kind="material",
                           target=obj.name, guard=file_current)

    def _request_submit(self) -> None:
        if self.mode == MODE_SEAMLESS:
            blocker = self._seamless.submit_blocker()
            if blocker:
                self.app.push_warning_message(blocker)
                return
            self._seamless.start(self.batch_count)
            return
        if self._submitting or self._workshop.busy:
            return
        error = self._workshop.guidance.validation_error()
        if error:
            self.app.push_warning_message(error)
            return
        if self._workshop.target is None:
            self._submitting = True
            self.app.schedule_action(self._submit_selected)
            return
        if not self._workshop.can_submit:
            self.app.push_warning_message(_NO_MODEL)
            return
        self._submitting = True
        self.app.schedule_action(self._submit)

    # -- drawing ---------------------------------------------------------------

    def draw(self) -> None:
        if self.app.active_panel != AIStudioPanelType.MATERIAL_GENERATION:
            return
        theme = get_theme()
        # The image generator's chrome and body padding, so the panel family lines up.
        imgui.push_style_var_x(imgui.StyleVar.CELL_PADDING, theme.spacing.panel_header_cell_padding[0])
        imgui.push_style_var_y(imgui.StyleVar.ITEM_SPACING, 0)
        self.app.generation_panel.draw_panel_chrome(_HEADER_CONFIG, theme=theme)
        body_scope = push_panel_body()
        try:
            self._draw_body(theme)
        finally:
            body_scope.pop()
            imgui.pop_style_var(2)

    def _draw_body(self, theme: Theme) -> None:
        """Options scrolling above the pinned generate button; called by draw inside the panel body scope."""
        unit = ui_unit(self.app.screen_scale)
        width = imgui.get_content_region_avail()[0]
        button_height = 88 * max(1.0, imgui.get_style().font_scale_main)
        scrollbar = push_scrollbar(theme.palette.input_area_bg)
        with with_child("##MaterialBody", (0, -(button_height + imgui.get_style().item_spacing[1])),
                        imgui.ChildFlags.FRAME_STYLE):
            self._draw_mode()
            self._draw_model_select()
            if self.mode == MODE_SEAMLESS:
                self._draw_seamless(theme, unit)
            else:
                self._draw_model_material(theme, unit)
        scrollbar.pop()
        if self.mode == MODE_SEAMLESS:
            price, disabled = self._seamless.run_price(), False
        else:
            # Charged to the same Tripo balance as model generation, so priced in the button like it.
            price, disabled = TEXTURE_QUALITIES[self._workshop.texture_quality].credits, self._submitting
        # Every run is charged, so the button shows the whole click's cost.
        price = round_price(price * self.batch_count) if price is not None else None
        # The placeholder switch beside the button, like the generation panel's.
        toggle_width = min(button_height, width * .25)
        if self._placeholder_toggle.render((toggle_width, button_height), SWITCH.enabled):
            self.app.set_generation_placeholder(not SWITCH.enabled)
        spacing = imgui.get_style().item_spacing[0]
        imgui.same_line(0., spacing)
        clicked, _, button_max = self._submit_button.render(
            self.app, "##MaterialGenerate", (max(1., width - toggle_width - spacing), button_height),
            generation_submit_label(price), disabled=disabled)
        self.app.studio_shell._panel_align_bottom_y = button_max[1]
        if clicked:
            self._request_submit()

    def _draw_model_material(self, theme: Theme, unit: float) -> None:
        """The workbench's retexture inputs: model, guidance mode and its inputs, texture quality, alignment."""
        workshop = self._workshop
        with self._card(theme, "##MaterialModelCard"):
            imgui.text(_T("Model"))
            self._draw_model_box(theme)
        imgui.begin_disabled(workshop.phase != "draft")
        try:
            choices = [(mode, _T(label)) for mode, label in _GUIDANCE_LABELS]
            modes = [mode for mode, _ in choices]
            changed, mode = self._option_dropdown(self._guidance_dropdown, theme, choices, workshop.guidance_mode)
            if imgui.is_item_hovered():
                self._tips([_T(_GUIDANCE_TIPS[modes.index(workshop.guidance_mode)])], _T("Texture guidance"),
                           "material_generation:guidance")
            if changed and isinstance(mode, str) and mode != workshop.guidance_mode:
                workshop.guidance_mode = mode
                workshop.clear_feedback()
                self._persist()
            if workshop.guidance_mode == "text":
                self._draw_prompt(theme, unit)
                with self._card(theme, "##MaterialReferenceCard"):
                    imgui.text(_T("Style reference image (optional)"))
                    self._references.draw(_T("Style reference image (optional)"))
            elif workshop.guidance_mode == "image":
                with self._card(theme, "##MaterialReferenceCard"):
                    imgui.text(_T("Material reference"))
                    self._references.draw(_T("Material reference"))
            else:
                with self._card(theme, "##MaterialViewsCard"):
                    imgui.text_wrapped(_T("Multiview requires at least two views, including the front view."))
                    self._draw_views(theme)
            self._draw_quality(theme)
            choices = [(value, _T(label)) for value, label in TEXTURE_ALIGNMENTS.items()]
            values = [value for value, _ in choices]
            changed, alignment = self._option_dropdown(self._alignment_dropdown, theme, choices,
                                                       workshop.texture_alignment)
            if imgui.is_item_hovered():
                self._tips([_T(_ALIGNMENT_TIPS[values.index(workshop.texture_alignment)])],
                           _T("Texture alignment priority"), "material_generation:alignment")
            if changed and isinstance(alignment, str) and alignment != workshop.texture_alignment:
                workshop.texture_alignment = alignment
                self._persist()
            self._draw_batch_count()
        finally:
            imgui.end_disabled()

    def _draw_batch_count(self) -> None:
        count = self._batch_control.render(self.batch_count)
        if count != self.batch_count:
            self.batch_count = count
            self._persist()

    def _option_dropdown(self, control: Dropdown, theme: Theme, choices: list[tuple[str, str]],
                         value: str, preview: str = "") -> tuple[bool, str | None]:
        """A full-width option dropdown shaped like the model dropdown above it: a pill of the decorated height."""
        cached_theme, style, strokes = self._option_style
        if cached_theme is not theme or style is None:
            style = dropdown_style(rounding=100.0)
            strokes = decorated_control_metrics()[1]
            self._option_style = (theme, style, strokes)
        if not preview:
            preview = next((label for key, label in choices if key == value), value)
        control.style(style).stroke(*strokes).size(0, decorated_control_metrics()[0])
        control.padding(theme.spacing.card_padding[0] * 2)
        changed, new_value = control.render(preview, choices, value)
        return changed, new_value if isinstance(new_value, str) else None

    def _draw_quality(self, theme: Theme) -> None:
        workshop = self._workshop
        labels = tuple(_T(option.label) for option in TEXTURE_QUALITIES.values())
        caption = _T("{quality} · {credits} credits")
        terms = (caption, *labels)
        if terms != self._quality_terms:
            self._quality_choices = [(key, caption.format(quality=label, credits=option.credits))
                                     for (key, option), label in zip(TEXTURE_QUALITIES.items(), labels)]
            self._quality_terms = terms
        preview = next(label for key, label in self._quality_choices if key == workshop.texture_quality)
        changed, value = self._option_dropdown(self._quality_dropdown, theme, self._quality_choices,
                                               workshop.texture_quality, preview)
        if imgui.is_item_hovered():
            self._tips([_T("Higher levels paint finer detail and take longer."),
                        *(label for _, label in self._quality_choices)],
                       _T("Texture Quality"), "material_generation:quality")
        if changed and isinstance(value, str) and value != workshop.texture_quality:
            workshop.texture_quality = value
            self._persist()

    def _tips(self, lines: list[str], title: str, key: str) -> None:
        """A titled tip below the last item, like the seamless texture options'."""
        AppHelperDraw.draw_tips_with_title(
            self.app, lines, title, width=580,
            anchor=hover_rect(imgui.get_item_rect_min(), imgui.get_item_rect_max()),
            safe_rect=get_viewport_safe_rect(self.app.screen_width, self.app.screen_height,
                                             self.app.screen_scale, area_origin=False),
            preferred="BELOW", hover_key=key, hover_delay_ms=0.0)

    def _draw_views(self, theme: Theme) -> None:
        """Front, back, left and right reference slots of multiview guidance."""
        labels = tuple(_T(label) for label in VIEW_LABELS)
        slots = tuple(ReferenceViewSlot(view, label, icon)
                      for view, label, icon in zip(VIEW_DIRECTIONS, labels, VIEW_EMPTY_ICONS))
        font, font_size = imgui.get_font(), imgui.get_font_size()
        metrics = self._view_metrics
        if metrics[0] is not font or metrics[1] != font_size or metrics[2] != labels:
            metrics = (font, font_size, labels, max(imgui.calc_text_size(label)[0] for label in labels) + 18.0)
            self._view_metrics = metrics
        gap = theme.spacing.item_spacing[0]
        available = imgui.get_content_region_avail()[0]
        size = max(float(get_pref().reference_asset_cell_size), metrics[3])
        layout = _calc_asset_grid(available, len(slots), gap, min(available, size))
        self._view_queue.render(slots, layout=layout, row_gap=gap,
                                draw_cell=lambda slot, width: self._draw_view_cell(slot, width, theme))

    def _draw_view_cell(self, slot: ReferenceViewSlot, width: float, theme: Theme) -> None:
        workshop = self._workshop
        reference = workshop.references.get(slot.key)
        payload = current_asset_payload(self.app)
        editing = workshop.can_edit_reference(slot.key)
        imgui.begin_group()
        try:
            if reference is None:
                icon = 0
                result = render_reference_add_cell(self.app, self._view_cell, width, slot.label, theme,
                                                   icon_name=slot.empty_icon)
            else:
                icon = TexturePool.get_tex_id_async(reference.path)
                result = render_reference_image_cell(self.app, self._view_cell, icon, width, slot.label, theme,
                                                     fit_mode=get_pref().reference_thumbnail_display_mode)
            close = (reference_close_button("##Remove", enabled=editing and payload is None)
                     if reference is not None else None)
            hovered = not result.active and mouse_hovering_rect(result.pmin, result.pmax)
            if close is not None and (hovered or close.hovered):
                draw_reference_close_icon(close, theme)
            if close is not None and close.clicked:
                workshop.clear_reference(slot.key)
            elif editing and result.clicked and payload is None:
                self.app.schedule_action(lambda _context: self._choose_view_reference(slot.key))
            if reference is not None and hovered and payload is None and hover_preview_allowed():
                if TexturePool.get_tex(icon) is not None and not TexturePool.is_placeholder_tex_id(icon):
                    AppHelperDraw.draw_image_preview_tooltip(
                        self.app, icon, reference.label, anchor=HoverRect(result.pmin, result.pmax),
                        hover_key=f"material-generation-view:{slot.key}:{reference.path}")
            if editing and payload is not None:
                self.app.asset_drag.register_target(
                    f"material_generation:view:{slot.key}", result.pmin, result.pmax, slot.label,
                    lambda item: self._drop_view(slot.key, item),
                    accepts=material_cover_payload(payload).media_kind == "image" and not payload.items, priority=35,
                    freeze=lambda: self._model_visible, materials=True)
        finally:
            imgui.end_group()

    def _draw_seamless(self, theme: Theme, unit: float) -> None:
        form = self._seamless
        form.draw_resolution(imgui.get_content_region_avail()[0])
        form.draw_prompt(self._card(theme, "##SeamlessPromptCard"), unit)
        with self._card(theme, "##SeamlessReferenceCard"):
            imgui.text(_T("Reference Images"))
            form.references.draw(_T("Reference Images"))
        form.draw_seam_repair(self._card(theme, "##SeamlessRepairCard"))
        form.draw_local_upscale(self._card(theme, "##SeamlessUpscaleCard"), unit)
        self._draw_batch_count()
        form.draw_error()

    def _draw_mode(self) -> None:
        items = tuple((value, _T(label)) for value, label in _MODES)
        changed, mode = self._mode_control.size(-1, decorated_control_metrics()[0]).render(items, self.mode)
        if changed and mode != self.mode:
            self.mode = str(mode)
            self._persist()

    def _model_items(self) -> Iterator[tuple[str, str]]:
        """Model material lists only Tripo's texturing, seamless texture only the image models."""
        if self.mode == MODE_MODEL:
            yield RETEXTURE_MODEL, RETEXTURE_MODEL
            return
        registry = self.app.model_registry
        for name in self.app.get_available_models(GenerationType.IMAGE):
            # View generators (Tripo Multiview) turn one image into views; they cannot paint a texture.
            if registry.has_model(name) and (registry.get_model(name).get_parameter("reference_images")
                                             or {}).get("multiview_source"):
                continue
            yield name, name

    def _draw_model_select(self) -> None:
        if self.mode == MODE_SEAMLESS and not (self.image_model and self.app.model_registry.has_model(self.image_model)):
            self.image_model = next(iter(self._model_items()), ("", ""))[0]
        changed, selected = draw_generation_model_dropdown(
            self._dropdown, self.model_name, self._model_items(), imgui.get_content_region_avail()[0])
        if changed and self.mode == MODE_SEAMLESS and selected != self.image_model:
            self.image_model = str(selected)
            self._persist()
        self._seamless.bind_model(self.model_name if self.mode == MODE_SEAMLESS else "")

    def _card(self, theme: Theme, ident: str) -> Box:
        """A card like image generation's parameter cards, double ring included; the style is cached per theme."""
        if self._card_style is None or self._card_style_theme is not theme:
            self._card_style = BoxStyle(rounding=theme.radius.control_inner, fill=theme.palette.bg_base,
                                        strokes=((theme.palette.bg_base, _CARD_RING), (theme.palette.border, _CARD_RING)))
            self._card_style_theme = theme
        return Box(self._card_style, ident).flags(child_flags=DEFAULT_CHILD_FLAGS).size(0, 0)

    def _draw_model_box(self, theme: Theme) -> None:
        """The model slot and its tools in the reference-list layout, the whole area a scene-model drop target."""
        rects = draw_reference_box("##MaterialModelBox", self._draw_model_cell, self._draw_model_tools)
        payload = current_asset_payload(self.app)
        if payload is not None:
            self.app.asset_drag.register_target(
                "material_generation:model", rects.images_min, rects.area_max, _T("Model"), self._drop_model,
                accepts=accepts_model_payload(payload) and not self._workshop.busy, priority=35,
                freeze=lambda: self._model_visible, materials=True)

    def _draw_model_cell(self, available_width: float) -> None:
        """The box-wide model slot: an add cell until a model is bound, then its orbitable 3D preview."""
        theme = get_theme()
        height = max(1.0, round(min(available_width * _PREVIEW_ASPECT,
                                    _MODEL_BOX_MAX_HEIGHT * ui_unit(self.app.screen_scale))))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (0.0, 0.0))
        try:
            if not self._workshop.label:
                label = reference_cell_label(_T("Add"), height, show_names=get_pref().show_reference_asset_names,
                                             shortcut_active=False)
                if render_reference_add_cell(self.app, self._model_cell, available_width, label, theme,
                                             height=height).clicked:
                    self.app.schedule_action(self._bind_active)
                if imgui.is_item_hovered():
                    request_item_tooltip(_T("Drop a model here or use the active object") + "\n"
                                         + _T("Generate with none added to use the model selected in the 3D view"))
                return
            self._draw_bound_model(theme, (available_width, height))
        finally:
            imgui.pop_style_var()

    def _draw_bound_model(self, theme: Theme, size: tuple[float, float]) -> None:
        name = self._workshop.label
        lo = imgui.get_cursor_screen_pos()
        hi = (lo[0] + size[0], lo[1] + size[1])
        label = reference_cell_label(name, size[1], show_names=get_pref().show_reference_asset_names,
                                     shortcut_active=False)
        imgui.begin_group()
        if self._preview_path:
            icon = TexturePool.get_preview_tex_id(self._preview_path, max_dimension=_PREVIEW_RESOLUTION)
            render_reference_image_cell(self.app, self._model_cell, icon, size[0], label, theme, fit_mode="FIT",
                                        height=size[1])
        else:
            # The still failed to render: the model icon and name in the same frame.
            icon = TexturePool.get_tex_id("generation/model")
            render_reference_add_cell(self.app, self._model_cell, size[0], label, theme, icon_name="generation/model",
                                      height=size[1])
        if self._preview_payload is not None:
            # Drags the scene model itself, like the scene handle: to the scene, a reference slot or another tool.
            asset_drag_source(self.app, self._preview_payload, icon, selection_on_click=False, draw_selection=False)
        hovered = mouse_hovering_rect(lo, hi)
        dragging = current_asset_payload(self.app) is not None
        close = reference_close_button("##MaterialTargetClear", enabled=not dragging and not self._workshop.busy)
        if close.clicked:
            self._unbind()
        if hovered or close.hovered:
            draw_reference_close_icon(close, theme)
        imgui.end_group()
        if hovered and not close.hovered and not dragging:
            request_item_tooltip(f"{name}\n{_T('Drag to reuse')}")

    def _draw_model_tools(self) -> None:
        imgui.begin_disabled(self._workshop.busy)
        imgui.begin_group()
        try:
            draw_reference_tools(self._tools, "MaterialModelTools", self._run_tool,
                                 lambda index: self._draw_tool_tip(self._tools[index]))
        finally:
            imgui.end_group()
            imgui.end_disabled()

    def _run_tool(self, index: int) -> None:
        tool = self._tools[index]
        if tool is self._active_tool:
            self.app.schedule_action(self._bind_active)
        elif self._workshop.target is None:
            self.app.push_warning_message(_NO_MODEL)
        else:
            self.app.schedule_action(self._open_workbench)

    def _draw_tool_tip(self, tool: IconToolCell) -> None:
        if tool is self._active_tool:
            title, tip = _T("Use the active object"), _T("Generate the material for the active object in the scene")
        else:
            title, tip = _T("Regenerate material"), _T("Open the material workbench to compare and apply versions")
        draw_item_tooltip(self.app, title, (tip,), hover_key=f"material_generation:{tool.key}")

    def _draw_prompt(self, theme: Theme, unit: float) -> None:
        with self._card(theme, "##MaterialPromptCard"):
            imgui.text(_T("Material description"))
            height = max(72.0 * unit, imgui.get_text_line_height() * 5.0 + theme.spacing.card_padding[1] * 2.0)
            imgui.begin_disabled(self._workshop.busy)
            try:
                changed, value = draw_description_input(self.app, "##MaterialPrompt", self._workshop.prompt,
                                                        (imgui.get_content_region_avail()[0], height),
                                                        _T("Describe the material"))
            finally:
                imgui.end_disabled()
            if changed:
                self._workshop.prompt = value
                self._workshop.clear_feedback()
                self._persist()
