"""Scene refinement workbench; drawing consumes values, mutations use the host queue."""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from uuid import uuid4

import bpy
from slimgui import imgui

from ..gui.panel_header import PanelHeaderState, draw_panel_header
from ..gui.components.material_comparison import MaterialComparison, VersionChoice, draw_material_comparison, draw_version_choices
from ..gui.components.reference_views import ReferenceViewQueue, ReferenceViewSlot
from ..gui.model_viewport import ModelViewport
from ..account import Account
from ..account.session_scope import SessionScope
from ..agent.project_context import capture_guard
from ..clients.history.history import StudioHistory, StudioHistoryItem
from ..core.exception import TranslatableExceptionMixin
from ..core.retexture_request import (RETEXTURE_ACTION, TEXTURE_ALIGNMENTS, TEXTURE_IMAGES_FORMATS, TEXTURE_QUALITIES,
                                      MaterialTarget, TextureGuidance)
from ..descriptors.asset_list import _calc_asset_grid, hover_preview_allowed, reference_cell_label
from ..descriptors.images import AppHelperDraw
from ..descriptors.reference_cell import (draw_reference_close_icon, reference_close_button,
                                          render_reference_add_cell, render_reference_image_cell)
from ..descriptors.reference_views import VIEW_DIRECTIONS, VIEW_EMPTY_ICONS, VIEW_LABELS
from ..refinement.material_transfer import capture_target
from ..refinement.material_versions import object_texture_tasks
from ..refinement.material_workshop import MaterialPreview, MaterialWorkshop, apply_history_material

from ..gui.display_scale import ui_unit
from ..gui.app.style_scopes import push_shell_window, push_text_input, push_combo_child_content, push_combo_popup_items
from ..gui.app.themes import get_theme
from ..gui.asset_drag import asset_drag_source, current_asset_payload, get_asset_drag
from ..gui.asset_drag_payload import AssetDragPayload
from ..gui.controls import Dropdown, EnumTile, ImageCell, configure_expanded_enum_tile, dropdown_style, enum_tile_style
from ..gui.overlay_manager import OverlayLevel
from ..gui.scene_surfaces import draw_framed_surface, scene_label
from ..gui.texture import TexturePool
from ..gui.widgets import CustomWidgets, mouse_hovering_rect
from ..gui.window_bounds import clamp_pos, get_scene_content_rect
from ..refinement.service import RefinementService
from ...i18n import _T
from ...logger import logger
from ...utils import get_pref
from ..gui.tooltip import HoverRect, request_item_tooltip


_TITLES = {"refine_model": "Refine model", "image_to_scene": "Image to scene", "retexture": "Regenerate material"}
_STAGES = {"reference": "Prepare reference", "image": "Refine image", "model": "Generate model",
           "result": "Compare versions", "scene_running": "Building scene", "scene_ready": "Scene ready"}
_SETTINGS = (("face_limit", "Face limit"), ("texture_quality", "Texture Quality"),
             ("geometry_quality", "Geometry quality"), ("quad", "Quad mesh"),
             ("resolution", "Resolution"), ("aspect_ratio", "Aspect Ratio"))
_TEXTURE_GUIDANCE_LABELS = (("text", "Text guidance"), ("image", "Single-image guidance"),
                            ("images", "Multiview guidance"))


@dataclass(frozen=True)
class PendingMaterialApplication:
    scope: SessionScope
    target: MaterialTarget
    file_current: Callable[[], bool]


class RefinementUI:
    def __init__(self, app):
        self.app = app
        self._header_state = PanelHeaderState()
        self.service = RefinementService(app)
        self.texture: MaterialWorkshop | None = None
        self._material_applications: dict[str, PendingMaterialApplication] = {}
        self._material_view: ModelViewport | None = None
        self._material_loading = ""
        self._material_view_digests: dict[str, str] = {}
        self._cover_requested: set[tuple[str, str]] = set()
        self._texture_guidance_tile: EnumTile | None = None
        self._texture_alignment_tile: EnumTile | None = None
        self._texture_format_dropdown: Dropdown | None = None
        self._texture_reference_queue: ReferenceViewQueue | None = None
        self._texture_reference_cell: ImageCell | None = None
        self._texture_reference_metrics = None
        self._texture_quality_dropdown: Dropdown | None = None
        self._texture_quality_terms: tuple[str, ...] = ()
        self._texture_quality_choices: list[tuple[str, str]] = []
        self._version_terms = None
        self._version_choices: tuple[VersionChoice, ...] = ()
        self._texture_reference_picker = ""
        self.visible = False
        self.rect = self.body_rect = None
        self.control_rects = {}
        self._closed = False
        self._position = self._layout = None
        self._poll_pending = False
        self._next_poll = 0.0
        self._notice = ""
        self._activity_id = ""
        self._created = 0.0
        self._opening = False
        self._source_snapshot = None
        self._opening_snapshot = None
        self._last_stage = None
        self._seen_result = None
        self._completion_key = None
        self._completed_at = 0.0

    def accepts(self, action_id):
        return (not self._closed and not self._opening and action_id in _TITLES
                and self.service.can_reset and not (self.texture and self.texture.phase == "saving")
                and (action_id == "retexture" or self.service.accepts(action_id)))

    def _clear_texture(self) -> None:
        self._clear_material_view()
        self._cover_requested.clear()
        if self._texture_reference_picker:
            # The file operator imports the Studio host at startup.
            from ..ops import FileCallbackRegistry
            FileCallbackRegistry.unregister_callback(self._texture_reference_picker)
            self._texture_reference_picker = ""
        if self.texture is not None:
            self.texture.close()
            self.texture = None

    def open_texture_history(self, item: StudioHistoryItem, *, new_version: bool = False) -> bool:
        self.visible = True
        if (self.texture and self.texture.owns_history(item)
                and (item.status == item.STATUS_SUCCESS or self.texture.task_id == item.task_id)):
            try:
                self.texture._item(item.task_id)
            except ValueError as error:
                self._notice = str(error)
                return False
            if item.status == item.STATUS_SUCCESS and (not self.texture.preview or self.texture.preview.task_id != item.task_id):
                self._queue(self.texture.select_version, item.task_id)
            if new_version and not self.texture.busy:
                self._queue(self.texture.new_version, base_task_id=item.task_id)
            return True
        if not self.accepts("retexture"):
            self._notice = "Finish the current action first"
            return False
        workshop = MaterialWorkshop(self.app)
        try:
            workshop.open_history(item)
            self._clear_texture()
            self.texture = workshop
            self._opening_snapshot = self._source_snapshot = None
            self._notice = ""
            self._activity_id, self._created = uuid4().hex, time.time()
            if new_version and not self.texture.busy:
                self._queue(self.texture.new_version, base_task_id=item.task_id)
        except (ValueError, RuntimeError, TypeError) as error:
            workshop.close()
            self._notice = str(error)
            return False
        return True

    def apply_material_drop(self, payload: AssetDragPayload, target: bpy.types.Object, *,
                            fallback: Callable[[], bool] | None = None) -> bool:
        """Apply a texture task to ``target``; when that fails, ``fallback`` (if any) runs instead of a warning."""
        if self._closed:
            return False
        item = StudioHistory.get_instance().find_by_task_identity(payload.task_identity)
        if (item is None or item.task_id != payload.task_id or item.spec.action != RETEXTURE_ACTION
                or item.status != item.STATUS_SUCCESS):
            self.app.push_error_message(_T("The texture task is unavailable in this history"))
            return False
        try:
            if item.scope is None or item.scope != Account.get_instance().session_scope:
                raise ValueError("Return to the account that submitted this task")
            context = self.app.context
            name = apply_history_material(context, item, capture_target(context, target))
        except (OSError, ValueError, RuntimeError, ReferenceError, TypeError) as error:
            if fallback is not None:
                logger.info("Material drop falls back: %s", error)
                return fallback()
            self.app.push_warning_message(_T("Material could not be applied. {reason}").format(reason=_T(str(error))))
            return False
        if self.texture is not None:
            self.texture.revalidate()
        self.app.push_success_message(_T("Material applied to “{name}”").format(name=name))
        return True

    def _submit_texture(self, workshop: MaterialWorkshop) -> None:
        if workshop.phase != "preparing":
            return
        file_current = capture_guard()
        try:
            workshop.submit()
        finally:
            if workshop.phase == "running" and workshop.task_id and workshop.scope and workshop.target:
                self._material_applications[workshop.task_id] = PendingMaterialApplication(
                    workshop.scope, workshop.target, file_current)

    def _poll_material_applications(self) -> None:
        if not self._material_applications:
            return
        history = StudioHistory.get_instance()
        for task_id, pending in tuple(self._material_applications.items()):
            item = history.find_by_task_id(task_id, pending.scope)
            if item is not None and not item.is_finished():
                continue
            del self._material_applications[task_id]
            if item is not None and item.status == item.STATUS_SUCCESS:
                self._apply_generated_material(item, pending)

    def _apply_generated_material(self, item: StudioHistoryItem, pending: PendingMaterialApplication) -> None:
        applied = False
        try:
            if not pending.file_current():
                raise ValueError("The original Blender file was closed or reloaded")
            if pending.scope != Account.get_instance().session_scope:
                raise ValueError("The generation account changed")
            tasks = object_texture_tasks(StudioHistory.get_instance().items, pending.scope, pending.target)
            if tasks and tasks[-1].task_id != item.task_id:
                raise ValueError("A newer material version was submitted for this object")
            name = apply_history_material(self.app.context, item, pending.target)
            applied = True
        except (OSError, ValueError, RuntimeError, ReferenceError, TypeError) as error:
            message = _T("Texture saved to history. {reason}").format(reason=_T(str(error)))
            self.app.push_warning_message(message)
        else:
            message = "Material applied"
            self.app.push_success_message(_T("Material applied to “{name}”").format(name=name))
        workshop = self.texture
        if workshop and workshop.task_id == item.task_id and workshop.scope == pending.scope:
            workshop.poll()
            if applied:
                workshop.phase = "applied"
                if workshop.preview and not workshop.preview.applied:
                    workshop.revalidate()
            workshop.message = message

    def open_snapshot(self, snapshot, action_id="refine_model"):
        if self._closed or action_id not in _TITLES:
            return False
        # Keep a refused destination visible so its reason has an actionable home.
        self.visible = True
        self._notice = ""
        if not self.accepts(action_id):
            self._notice = "Finish or cancel the current refinement before starting another"
            return False
        owner = self.app.scene_actions.service
        adopted = owner.adopt_snapshot(snapshot)
        self._opening = True
        self._source_snapshot = adopted
        self._opening_snapshot = adopted
        self._activity_id, self._created = uuid4().hex, time.time()
        def open_target(_context=None):
            try:
                if not self._closed:
                    self._clear_texture()
                    if action_id == "retexture":
                        self.texture = MaterialWorkshop(self.app)
                        self.texture.open(self.service._resolve_objects(adopted), adopted)
                    else:
                        self.service.open_snapshot(adopted, action_id)
            except Exception as error:
                logger.exception("Cannot prepare refinement workbench")
                self._notice = str(error)
            finally:
                self._opening = False
                if self._opening_snapshot is adopted:
                    self._opening_snapshot = None
                    owner.release(adopted)
        self.app.schedule_action(open_target)
        return True

    def _queue(self, callback, *args, **kwargs):
        if self._closed:
            return
        def run(_context=None):
            if self._closed:
                return
            try:
                self._notice = ""
                callback(*args, **kwargs)
            except Exception as error:
                logger.exception("Scene refinement UI action failed")
                self._notice = error.format_message(_T) if isinstance(error, TranslatableExceptionMixin) else str(error)
        self.app.schedule_action(run)

    def _poll(self):
        if self._closed or self._poll_pending or time.monotonic() < self._next_poll:
            return
        self._poll_pending = True
        self._next_poll = time.monotonic() + .1
        def poll(_context=None):
            self._poll_pending = False
            if not self._closed:
                try:
                    self._poll_material_applications()
                    if self.texture is not None:
                        self.texture.poll()
                        return
                    self.service.poll()
                    complete = (self.service.stage == "scene_ready" or
                                self.service.stage == "result" and self.service.version_mode in {"apply", "revert"})
                    key = (self._activity_id, self.service.stage, self.service.version_id, self.service.version_mode) if complete else None
                    if key != self._completion_key:
                        self._completed_at = time.time() if key else 0.0
                        self._completion_key = key
                except Exception as error:
                    logger.exception("Scene refinement poll failed")
                    self._notice = str(error)
        self.app.schedule_action(poll)

    def _record(self, key):
        self.control_rects[key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))

    def _button(self, label, key, *, enabled=True, reason="", size=(-1, 0)):
        imgui.begin_disabled(not enabled)
        try:
            clicked = CustomWidgets.button(_T(label) + "##Refinement:" + key, size)
            self._record(key)
        finally:
            imgui.end_disabled()
        if reason and imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
            request_item_tooltip(_T(reason))
        return clicked and enabled

    def draw(self):
        self.rect = self.body_rect = None
        self.control_rects = {}
        if self._closed:
            return
        self._poll()
        if not self.visible:
            return
        if self.texture and get_asset_drag(self.app).history_source_hidden("material:workshop"):
            return
        app = self.app
        unit = ui_unit(app.screen_scale)
        safe = get_scene_content_rect(app)
        header = getattr(app, "_os_header_layout", None)
        if header is not None:
            # The OS header has its own scale compensation. Use its published
            # geometry, including before an activity arrives; the expanded
            # activity body must not make this workbench jump downward.
            row = getattr(app, "_os_header_rect", None) or header["row"]
            island = getattr(getattr(app, "activity_island", None), "header_rect", None)
            header_bottom = max(row[1] + row[3], island[1] + island[3] if island else row[1])
            top = min(safe.y_max, max(safe.y_min, header_bottom + 12 * header["unit"]))
        else:
            # Compatibility for hosts without a shared header publisher.
            top = safe.y_min + (84 if self._activity_id else 12) * unit
            island = getattr(getattr(app, "activity_island", None), "window_rect", None)
            if island and island[1] < safe.y_min + 120 * unit:
                top = max(top, island[1] + min(island[3], 52 * unit) + 12 * unit)
            top = min(top, safe.y_max - min(240 * unit, safe.height))
        width, height = min(490 * unit, safe.width), min(750 * unit, safe.y_max - top)
        if min(width, height) <= 0:
            return
        layout = (safe.x_min, top, safe.x_max, safe.y_max, width, height)
        preferred = self._position or (safe.x_min + (safe.width - width) * .5, top)
        position = clamp_pos(preferred, (width, height), safe)
        position = (position[0], max(top, position[1]))
        imgui.set_next_window_pos(position, imgui.Cond.ALWAYS if layout != self._layout else imgui.Cond.APPEARING)
        self._layout = layout
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (14 * unit, 14 * unit))
        imgui.push_font(getattr(app.font_manager, "medium_font", None) or imgui.get_font(), 18 * unit)
        flags = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_COLLAPSE | imgui.WindowFlags.NO_SAVED_SETTINGS
                 | imgui.WindowFlags.NO_BACKGROUND | imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
        try:
            shown = imgui.begin("##SceneRefinement", False, flags)[0]
            try:
                x, y = imgui.get_window_pos()
                w, h = imgui.get_window_size()
                self.rect, self._position = (x, y, w, h), (x, y)
                draw_framed_surface(imgui.get_window_draw_list(), (x, y), (x + w, y + h), unit=unit)
                app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner="scene:refinement")
                if not shown:
                    return
                self._draw_header(unit)
                if not self.visible:
                    self.rect = None
                    return
                # One scroll owner, including the footer on very short viewports.
                opened = imgui.begin_child("##RefinementBody", (0, 0), 0, imgui.WindowFlags.NO_BACKGROUND)
                try:
                    bx, by = imgui.get_window_pos()
                    bw, bh = imgui.get_window_size()
                    self.body_rect = (bx, by, bw, bh)
                    if opened:
                        stage = (self.texture.phase, self.texture.task_id) if self.texture else (
                            self.service.kind, self.service.stage, self.service.version_id, getattr(self._source_snapshot, "id", ""))
                        if stage != self._last_stage:
                            imgui.set_scroll_y(0)
                            self._last_stage = stage
                        self._draw_body(unit)
                finally:
                    imgui.end_child()
            finally:
                imgui.end()
        finally:
            imgui.pop_font()
            imgui.pop_style_var()
            scope.pop()

    def _draw_header(self, unit):
        icon = "navigation/workflows" if self.service.kind == "image_to_scene" else "generation/model"
        result = draw_panel_header(self.app.font_manager, self._header_state, "RefinementHeader",
                                   "Regenerate material" if self.texture else _TITLES.get(self.service.kind, "Refine model"), icon)
        self._record("close")
        if result.closed:
            self.visible = False
            self._clear_material_view()

    def _draw_preview(self, item, key, unit, *, drag=False):
        path = getattr(item, "preview_path", "") or getattr(item, "path", "")
        if not path:
            return
        texture = TexturePool.get_tex_id(path)
        gpu = TexturePool.get_tex(texture)
        width, height = max(1, getattr(gpu, "width", 1)), max(1, getattr(gpu, "height", 1))
        side = max(1, min(256 * unit, imgui.get_content_region_avail()[0]))
        scale = side / max(width, height)
        imgui.image(texture, (width * scale, height * scale))
        self._record(key)
        if drag:
            asset_drag_source(self.app, item, texture)
        if imgui.is_item_hovered():
            request_item_tooltip(str(getattr(item, "name", "") or getattr(item, "label", "") or _T("Reference assets")))

    def _draw_body(self, unit):
        service = self.service
        if self._opening:
            imgui.text_wrapped(_T("Preparing your reference…"))
            return
        if self.texture is not None:
            self._draw_texture(self.texture, unit)
            return
        imgui.text(_T(_STAGES.get(service.stage, service.stage or "Prepare reference")))
        if self._notice or service.error:
            imgui.text_wrapped(_T(self._notice or service.error))
        elif service.message:
            imgui.text_wrapped(_T(service.message))
        if service.stage == "reference":
            if service.image.error and service.image.error != service.error:
                imgui.text_wrapped(_T(service.image.error))
            if service.image.phase == "materializing":
                imgui.text_wrapped(_T("Preparing your reference…"))
            if service.image.failed_snapshot is not None and not service.busy:
                if self._button("Retry reference preparation", "retry_reference"):
                    self._queue(service.image.retry_references)
        if service.kind == "image_to_scene":
            self._draw_scene(unit)
            return
        if service.stage == "result":
            self._draw_versions(unit)
            self._draw_return_to_scene()
            return
        attachments = service.model.attachments if service.stage == "model" else service.image.attachments
        if attachments:
            self._draw_preview(attachments[0], "reference", unit)
        if service.stage == "reference":
            self._draw_reference(unit)
        elif service.stage in {"image", "model"}:
            draft = service.model if service.stage == "model" else service.image
            self._draw_generation(draft, unit)
            if service.stage == "image":
                for index, payload in enumerate(draft.results):
                    self._draw_preview(payload, "image_result:" + str(index), unit, drag=True)
                    if self._button("Use this image for 3D", "use_image:" + str(index), enabled=not service.busy):
                        self._queue(service.use_refined_image, index)
                    if index == 0:
                        self._reveal_result_once(draft.task_id)
            elif draft.results and self._button("Preview in scene", "preview_result", enabled=not service.busy,
                                                reason="Fit the generated model to the frozen target and keep the original"):
                self._queue(service.stage_result)
            if service.stage == "model" and draft.results:
                self._reveal_result_once(draft.task_id)
            if self._button("Back to reference", "back", enabled=service.can_reset,
                            reason="Review the source image and refinement instructions"):
                self._queue(service.back_to_reference)
        if service.busy and self._button("Cancel refinement", "cancel"):
            self._queue(service.cancel)
        self._draw_return_to_scene()

    def _draw_texture(self, workshop: MaterialWorkshop, unit: float) -> None:
        imgui.text_wrapped(workshop.label)
        if self._notice or workshop.error:
            imgui.text_wrapped(_T(self._notice or workshop.error))
        elif workshop.message:
            imgui.text_wrapped(_T(workshop.message))
        editing = workshop.phase == "draft"
        draft = editing or workshop.phase == "preparing"
        if draft:
            self._draw_texture_guidance(workshop, unit, editing)
            self._draw_texture_quality(workshop, editing)
            self._draw_texture_alignment(workshop, editing)
            credits = TEXTURE_QUALITIES[workshop.texture_quality].credits
            ready = workshop.can_submit
            reason = workshop.guidance.validation_error() if editing and not ready else ""
            if self._button(_T("Generate and apply · est. {credits} Tripo credits").format(credits=credits),
                            "texture_generate", enabled=ready, reason=reason) and workshop.begin_submit():
                self._notice = ""
                self._queue(self._submit_texture, workshop)
            if workshop.phase == "preparing":
                imgui.text_wrapped(_T("Preparing model…"))
            else:
                imgui.text_wrapped(_T("Applies to “{name}” when ready").format(name=workshop.label))
                imgui.text_wrapped(_T("Generation may upload a GLB snapshot of this mesh and the selected reference images."))
        self._draw_texture_versions(workshop, unit)
        if not draft:
            width = max(1, (imgui.get_content_region_avail()[0] - imgui.get_style().item_spacing[0]) / 2)
            if not workshop.busy:
                if self._button("New material version", "texture_new", size=(width, 0)):
                    self._queue(workshop.new_version)
                imgui.same_line()
            generating = workshop.phase in {"running", "uncertain"}
            job = workshop.task_id if generating or not workshop.preview or not workshop.preview.task_id else workshop.preview.task_id
            if job and self._button("View pending task" if generating else "View task", "texture_task"):
                self._queue(self.view_task, job)
        if workshop.previews:
            draw_material_comparison(MaterialComparison(*workshop.previews), unit)
        if not draft:
            preview = workshop.preview
            guidance = workshop.guidance if generating else preview.guidance if preview else None
            if guidance and guidance.references:
                imgui.text(_T("Reference Images") if generating else _T("Version reference images"))
                self._draw_texture_references(workshop, guidance, editing=False, show_empty=False)

    def _draw_texture_guidance(self, workshop: MaterialWorkshop, unit: float, editing: bool) -> None:
        imgui.text(_T("Texture guidance"))
        choices = [(mode, _T(label)) for mode, label in _TEXTURE_GUIDANCE_LABELS]
        if self._texture_guidance_tile is None:
            self._texture_guidance_tile = EnumTile(enum_tile_style(), "##RetextureGuidance")
        imgui.begin_disabled(not editing)
        try:
            tile = configure_expanded_enum_tile(self._texture_guidance_tile,
                                                fit_labels=tuple(label for _, label in choices))
            changed, mode = tile.render(choices, workshop.guidance_mode)
            self._record("texture_guidance_mode")
        finally:
            imgui.end_disabled()
        if editing and changed and isinstance(mode, str):
            workshop.guidance_mode = mode
            self._notice = workshop.error = workshop.message = ""

        if workshop.guidance_mode == "text":
            imgui.text(_T("Material description"))
            flags = imgui.InputTextFlags.WORD_WRAP
            if not editing:
                flags |= imgui.InputTextFlags.READ_ONLY
            text_scope = push_text_input()
            try:
                changed, prompt = imgui.input_text_multiline("##TexturePrompt", workshop.prompt, (-1, 78 * unit), flags)
                self._record("texture_prompt")
                if changed:
                    workshop.prompt = prompt
                    workshop.error = workshop.message = ""
            finally:
                text_scope.pop()
            imgui.text(_T("Style reference image (optional)"))
        elif workshop.guidance_mode == "image":
            imgui.text(_T("Material reference"))
        else:
            imgui.text_wrapped(_T("Multiview requires at least two views, including the front view."))
        self._draw_texture_references(workshop, workshop.guidance, editing=editing, show_empty=True)
        if workshop.guidance_mode == "images":
            self._draw_texture_images_format(workshop, editing)

    def _draw_texture_images_format(self, workshop: MaterialWorkshop, editing: bool) -> None:
        imgui.text(_T("Multiview request format"))
        style = dropdown_style()
        if self._texture_format_dropdown is None:
            self._texture_format_dropdown = Dropdown(style, "##RetextureImagesFormat")
        dropdown = self._texture_format_dropdown
        choices = [(value, value) for value in TEXTURE_IMAGES_FORMATS]
        imgui.begin_disabled(not editing)
        try:
            changed, value = dropdown.style(style).size(-1, 0).render(
                workshop.images_format, choices, workshop.images_format)
            if dropdown.trigger_rect is not None:
                self.control_rects["texture_images_format"] = dropdown.trigger_rect
        finally:
            imgui.end_disabled()
        if editing and changed and isinstance(value, str):
            workshop.images_format = value
            self._notice = workshop.error = workshop.message = ""

    def _draw_texture_references(self, workshop: MaterialWorkshop, guidance: TextureGuidance, *,
                                 editing: bool, show_empty: bool) -> None:
        if self._texture_reference_queue is None:
            self._texture_reference_queue = ReferenceViewQueue("MaterialReferences")
            self._texture_reference_cell = ImageCell("##MaterialReferenceCell")
        cell = self._texture_reference_cell
        assert cell is not None
        references = {reference.slot: reference for reference in guidance.references}
        multiview = guidance.mode == "images"
        if multiview:
            slots = tuple(ReferenceViewSlot(view, _T(label), icon)
                          for view, label, icon in zip(VIEW_DIRECTIONS, VIEW_LABELS, VIEW_EMPTY_ICONS)
                          if show_empty or view in references)
        else:
            key = "style_image" if guidance.mode == "text" else "image"
            slots = (ReferenceViewSlot(key, _T("Add")),)
        if not slots:
            return
        pref, theme = get_pref(), get_theme()
        gap = theme.spacing.item_spacing[0]
        available = imgui.get_content_region_avail()[0]
        size = float(pref.reference_asset_cell_size)
        if multiview:
            labels = tuple(slot.label for slot in slots)
            font, font_size = imgui.get_font(), imgui.get_font_size()
            metrics = self._texture_reference_metrics
            if metrics is None or metrics[0] is not font or metrics[1:3] != (font_size, labels):
                metrics = (font, font_size, labels, max(imgui.calc_text_size(label)[0] for label in labels) + 18.0)
                self._texture_reference_metrics = metrics
            size = max(size, metrics[3])
        layout = _calc_asset_grid(available, len(slots), gap, min(available, size))
        payload = current_asset_payload(self.app)

        def draw_cell(slot: ReferenceViewSlot, width: float) -> None:
            reference = references.get(slot.key)
            label = slot.label
            if not multiview:
                label = reference_cell_label(reference.label if reference else label, width,
                                             show_names=pref.show_reference_asset_names, shortcut_active=False)
            imgui.begin_group()
            try:
                imgui.begin_disabled(not editing)
                try:
                    if reference is None:
                        result = render_reference_add_cell(self.app, cell, width, label, theme, icon_name=slot.empty_icon)
                    else:
                        icon = TexturePool.get_tex_id_async(reference.path)
                        result = render_reference_image_cell(self.app, cell, icon, width, label, theme,
                                                             fit_mode=pref.reference_thumbnail_display_mode)
                finally:
                    imgui.end_disabled()
                close = reference_close_button("##Remove", enabled=editing and payload is None) if reference else None
                hovered = mouse_hovering_rect(result.pmin, result.pmax) and not result.active
                self.control_rects[f"texture_reference:{slot.key}"] = (result.pmin, result.pmax)
                if close is not None and close.pmin is not None and close.pmax is not None:
                    self.control_rects[f"texture_reference_clear:{slot.key}"] = (close.pmin, close.pmax)
                    if hovered or close.hovered:
                        draw_reference_close_icon(close, theme)
                if close is not None and close.clicked:
                    self._queue(workshop.clear_reference, slot.key)
                elif (editing and result.clicked and payload is None
                      and not (self.app.io.key_ctrl or self.app.io.key_shift)):
                    self._queue(self._choose_texture_reference, workshop, slot.key)
                if reference and hovered and payload is None and hover_preview_allowed():
                    if TexturePool.get_tex(icon) is not None and not TexturePool.is_placeholder_tex_id(icon):
                        AppHelperDraw.draw_image_preview_tooltip(
                            self.app, icon, reference.label, anchor=HoverRect(result.pmin, result.pmax),
                            hover_key=f"material-reference:{slot.key}:{reference.path}")
                if editing and payload is not None:
                    self._register_texture_reference_drop(workshop, slot, result.pmin, result.pmax, payload)
            finally:
                imgui.end_group()

        self._texture_reference_queue.render(slots, layout=layout, row_gap=gap, draw_cell=draw_cell)

    def _texture_reference_guard(self, workshop: MaterialWorkshop, slot: str) -> Callable[[], bool]:
        references = workshop.references
        return lambda: (not self._closed and self.texture is workshop and workshop.references is references
                        and workshop.can_edit_reference(slot))

    def _register_texture_reference_drop(self, workshop: MaterialWorkshop, slot: ReferenceViewSlot,
                                         lo: tuple[float, float], hi: tuple[float, float], payload: AssetDragPayload) -> None:
        valid = self._texture_reference_guard(workshop, slot.key)

        def receive(item: AssetDragPayload) -> bool:
            if not valid():
                return False

            def apply() -> None:
                if valid():
                    workshop.set_reference(slot.key, item)

            self._queue(apply)
            return True

        get_asset_drag(self.app).register_target(
            f"material:reference:{slot.key}", lo, hi, slot.label, receive,
            accepts=payload.media_kind == "image" and not payload.items, priority=35, freeze=lambda: valid)

    def _draw_texture_quality(self, workshop: MaterialWorkshop, editing: bool) -> None:
        imgui.text(_T("Texture Quality"))
        labels = tuple(_T(option.label) for option in TEXTURE_QUALITIES.values())
        caption = _T("{quality} · {credits} credits")
        terms = (caption, *labels)
        if terms != self._texture_quality_terms:
            self._texture_quality_choices = [
                (key, caption.format(quality=label, credits=option.credits))
                for (key, option), label in zip(TEXTURE_QUALITIES.items(), labels)
            ]
            self._texture_quality_terms = terms
        style = dropdown_style()
        if self._texture_quality_dropdown is None:
            self._texture_quality_dropdown = Dropdown(style, "##RetextureQuality")
        dropdown = self._texture_quality_dropdown
        preview = _T(TEXTURE_QUALITIES[workshop.texture_quality].label)
        imgui.begin_disabled(not editing)
        try:
            changed, value = dropdown.style(style).size(-1, 0).render(
                preview, self._texture_quality_choices, workshop.texture_quality)
            if dropdown.trigger_rect is not None:
                self.control_rects["texture_quality"] = dropdown.trigger_rect
        finally:
            imgui.end_disabled()
        if editing and changed and isinstance(value, str):
            workshop.texture_quality = value
            self._notice = workshop.error = workshop.message = ""

    def _draw_texture_alignment(self, workshop: MaterialWorkshop, editing: bool) -> None:
        imgui.text(_T("Texture alignment priority"))
        choices = [(value, _T(label)) for value, label in TEXTURE_ALIGNMENTS.items()]
        if self._texture_alignment_tile is None:
            self._texture_alignment_tile = EnumTile(enum_tile_style(), "##RetextureAlignment")
        imgui.begin_disabled(not editing)
        try:
            tile = configure_expanded_enum_tile(self._texture_alignment_tile,
                                                fit_labels=tuple(label for _, label in choices))
            changed, alignment = tile.render(choices, workshop.texture_alignment)
            self._record("texture_alignment")
        finally:
            imgui.end_disabled()
        if editing and changed and isinstance(alignment, str):
            workshop.texture_alignment = alignment
            self._notice = workshop.error = workshop.message = ""

    def _clear_material_view(self) -> None:
        self._material_loading = ""
        self._material_view_digests.clear()
        if self._material_view is not None:
            self._material_view.clear()
            self._material_view = None

    def _load_material_view(self, workshop: MaterialWorkshop, preview: MaterialPreview) -> None:
        if self.texture is not workshop or not self.visible or workshop.preview is not preview:
            if self._material_loading == preview.path:
                self._material_loading = ""
            return
        if self._material_view is None:
            self._material_view = ModelViewport()
            self._material_view.settings.distance = 2.45
        view = self._material_view
        camera = view.settings
        previous = self._material_view_digests.get(preview.path)
        generation = view.request(preview.path, fresh=previous is not None and previous != preview.digest)
        self._material_view_digests[preview.path] = preview.digest
        view.settings = camera
        try:
            view.load(self.app.context, preview.path, generation)
        finally:
            self._material_loading = ""

    def _draw_texture_versions(self, workshop: MaterialWorkshop, unit: float) -> None:
        if not workshop.versions:
            return
        original_label, reference_label = _T("Original material"), _T("Material reference")
        terms = self._version_terms
        if terms is None or terms[0] is not workshop.versions or terms[1:] != (original_label, reference_label):
            self._version_terms = (workshop.versions, original_label, reference_label)
            self._version_choices = (VersionChoice("", original_label), *(VersionChoice(
                v.task_id, f"V{v.number}", v.description or reference_label, v.cover) for v in workshop.versions
                if v.status == StudioHistoryItem.STATUS_SUCCESS))
        choices = self._version_choices
        preview = workshop.preview
        imgui.text(_T("Material versions"))
        selected = draw_version_choices(choices, preview.task_id if preview else None, unit, self.control_rects)
        if selected is not None:
            self._queue(workshop.select_version, selected)
        if not preview:
            return
        if preview.task_id:
            choice = next((v for v in choices if v.key == preview.task_id), None)
            if choice:
                imgui.text_wrapped(f"{choice.title} · {choice.detail}")
        view = self._material_view
        height = max(100 * unit, min(215 * unit, imgui.get_content_region_avail()[0] * .68))
        matched_view = bool(view is not None and view.path == preview.path and
                            self._material_view_digests.get(preview.path) == preview.digest)
        if not matched_view or (view.loading and not view.loaded):
            if self._material_loading != preview.path:
                self._material_loading = preview.path
                self._queue(self._load_material_view, workshop, preview)
            imgui.dummy((1, height))
        else:
            view.draw("##Material3DView", (max(1, imgui.get_content_region_avail()[0]), height),
                      schedule=self.app.schedule_action, visible=self.app.host_window_active, pace=self.app.timer_pacing.request)
            self._record("texture_viewport")
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Drag to orbit · Scroll to zoom"))
            if view.error:
                imgui.text_wrapped(_T(view.error))
            if preview.needs_cover and view.has_frame and (preview.task_id, preview.digest) not in self._cover_requested:
                self._cover_requested.add((preview.task_id, preview.digest))
                self._queue(self._save_material_cover, workshop, view, preview)
        if not preview.task_id:
            if preview.restore_task and self._button("Restore original material", "texture_apply"):
                self._queue(workshop.apply)
            return
        if preview.reason:
            imgui.text_wrapped(_T(preview.reason))
        can_see = bool((matched_view and view.has_frame) or workshop.previews)
        half = max(1, (imgui.get_content_region_avail()[0] - imgui.get_style().item_spacing[0]) / 2)
        apply_label = "Material applied" if preview.applied else _T("Apply to {name}").format(name=workshop.label)
        if self._button(apply_label, "texture_apply",
                        size=(half, 0), enabled=can_see and preview.target is not None and not preview.applied):
            self._queue(workshop.apply)
        imgui.same_line()
        if self._button("Save model to asset library", "texture_save", enabled=workshop.phase not in {"preparing", "saving"}):
            self._queue(workshop.save_asset)
        if self._button("Compare materials", "texture_compare", size=(half, 0)):
            if workshop.previews:
                workshop.previews = ()
            else:
                self._queue(workshop.compare)
        imgui.same_line()
        self._button("Drag material onto a mesh", "texture_drag")
        asset_drag_source(self.app, preview.drag, source_owner="material:workshop")

    def _save_material_cover(self, workshop: MaterialWorkshop, view: ModelViewport, preview: MaterialPreview) -> None:
        if self.texture is not workshop or workshop.preview is not preview or view.path != preview.path or not view.has_frame:
            self._cover_requested.discard((preview.task_id, preview.digest))
            return
        try:
            workshop.save_preview_cover(preview, lambda path: view.save_cover(path, (256., 256.), long_edge=256))
        except (OSError, RuntimeError, ValueError) as error:
            logger.warning("Could not cache material preview: %s", error)

    def _choose_texture_reference(self, workshop: MaterialWorkshop, slot: str) -> None:
        # Studio ops imports the host which creates this window during registration.
        from ..ops import FileCallbackRegistry
        valid = self._texture_reference_guard(workshop, slot)
        if not valid():
            return
        FileCallbackRegistry.unregister_callback(self._texture_reference_picker)

        def selected(paths: list[str]) -> None:
            self._texture_reference_picker = ""
            if not paths or not valid():
                return

            def apply() -> None:
                if valid():
                    workshop.set_reference_path(slot, paths[0])

            self._queue(apply)

        self._texture_reference_picker = FileCallbackRegistry.register_callback(selected)
        if not self._texture_reference_picker:
            raise ValueError("The file picker is busy. Close it and try again.")
        try:
            status = bpy.ops.bas.file_importer("INVOKE_DEFAULT", callback_id=self._texture_reference_picker,
                                                filter_glob="*.png;*.jpg;*.jpeg;*.webp")
            if "CANCELLED" in status:
                raise ValueError("Unable to open the file browser")
        except Exception:
            FileCallbackRegistry.unregister_callback(self._texture_reference_picker)
            self._texture_reference_picker = ""
            raise

    def _reveal_result_once(self, task_id):
        if task_id and task_id != self._seen_result:
            imgui.set_scroll_here_y(.5)
            self._seen_result = task_id

    def _draw_return_to_scene(self):
        if self.service.has_scene_overview and self._button("Return to scene assets", "return_to_scene", enabled=not self.service.busy):
            self._queue(self.service.return_to_scene)

    def _draw_reference(self, unit):
        service = self.service
        disabled = service.busy
        imgui.begin_disabled(disabled)
        try:
            width = max(1, (imgui.get_content_region_avail()[0] - 8 * unit) / 2)
            for index, (mode, title) in enumerate((("preserve", "Preserve shape"), ("creative", "Creative redesign"))):
                if index:
                    imgui.same_line(spacing=8 * unit)
                label = ("✓ " if service.mode == mode else "") + _T(title)
                if self._button(label, "mode:" + mode, size=(width, 36 * unit)):
                    self._queue(service.update, mode=mode)
            self._draw_prompt(unit)
            changed, enhance = imgui.checkbox(_T("Refine the reference image first") + "##RefinementEnhance", service.reference_route == "enhance")
            self._record("enhance")
            if changed:
                self._queue(service.update, reference_route="enhance" if enhance else "direct")
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Use image refinement for a rough model; clear source images can go directly to 3D"))
            payload = current_asset_payload(self.app)
            imgui.invisible_button("##RefinementReferenceDrop", (max(1, imgui.get_content_region_avail()[0]), 42 * unit))
            lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
            draw_framed_surface(imgui.get_window_draw_list(), lo, hi, unit=unit, hovered=imgui.is_item_hovered())
            scene_label(imgui.get_window_draw_list(), lo, hi, _T("Drop a replacement image reference"), unit=unit, size=18)
            get_asset_drag(self.app).register_target("refinement:reference", lo, hi, _T("Use as refinement reference"),
                lambda item: self._replace_reference(item), accepts=bool(payload and payload.media_kind == "image" and not payload.items and not disabled), priority=35, freeze=self._freeze_asset_destination)
            self._record("drop_reference")
        finally:
            imgui.end_disabled()
        if self._button("Continue to image refinement" if service.reference_route == "enhance" else "Continue to model generation",
                        "continue", enabled=bool(service.image.attachments) and not disabled,
                        reason="Preparing your reference…" if disabled else "Review the reference before continuing", size=(-1, 40 * unit)):
            self._queue(service.begin_image if service.reference_route == "enhance" else service.begin_model)

    def _freeze_asset_destination(self):
        service, identity = self.service, self._activity_id
        return lambda: not self._closed and self.service is service and self._activity_id == identity

    def _replace_reference(self, payload):
        if self._closed or self.service.busy or payload.media_kind != "image" or payload.items:
            return False
        self._queue(self.service.set_reference_payload, payload)
        return True

    def _draw_prompt(self, unit):
        scope = push_text_input()
        try:
            changed, text = imgui.input_text_multiline("##RefinementPrompt", self.service.prompt, (-1, 76 * unit), imgui.InputTextFlags.WORD_WRAP)
            self._record("prompt")
            if changed:
                self._queue(self.service.update, prompt=text)
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Describe the details or style you want to improve"))
        finally:
            scope.pop()

    def _draw_generation(self, draft, unit):
        locked = draft.busy or bool(draft.task_id) or draft.phase == "uncertain"
        imgui.begin_disabled(locked or draft.catalog_loading)
        scope = push_combo_child_content()
        try:
            if self.service.stage == "image":
                self._draw_prompt(unit)
            selected = draft.selected_model
            label = str(selected.get("model_name", "")) if selected else _T("Choose generation model")
            imgui.set_next_item_width(-1)
            if CustomWidgets.begin_combo("##RefinementModel", label):
                items_scope = push_combo_popup_items()
                try:
                    for model in draft.models:
                        key = draft.key_for(model)
                        if self._button(str(model.get("model_name", key)), "select_model:" + key):
                            self._queue(draft.select_model, key)
                            imgui.close_current_popup()
                finally:
                    items_scope.pop()
                    imgui.end_combo()
            self._record("model")
            if self._button("Refresh models", "refresh_models"):
                self._queue(draft.refresh_models)
            if imgui.tree_node(_T("Generation settings") + "##RefinementSettings"):
                try:
                    for name, title in _SETTINGS:
                        params = getattr(draft, "params", {})
                        if name not in params and not hasattr(draft, name):
                            continue
                        value = params.get(name, getattr(draft, name, None))
                        options = draft.parameter_options(name)
                        imgui.text(_T(title))
                        imgui.set_next_item_width(-1)
                        if options and CustomWidgets.begin_combo("##RefinementParam:" + name, _T(str(value))):
                            option_scope = push_combo_popup_items()
                            try:
                                for option in options:
                                    if self._button(str(option), name + ":" + str(option)):
                                        self._queue(draft.update, **{name: option})
                                        imgui.close_current_popup()
                            finally:
                                option_scope.pop()
                                imgui.end_combo()
                        elif not options and isinstance(value, bool):
                            changed, value = imgui.checkbox("##RefinementParam:" + name, value)
                            if changed:
                                self._queue(draft.update, **{name: value})
                        elif not options and isinstance(value, int):
                            changed, value = imgui.input_int("##RefinementParam:" + name, value)
                            if changed:
                                self._queue(draft.update, **{name: value})
                finally:
                    imgui.tree_pop()
        finally:
            scope.pop()
            imgui.end_disabled()
        if draft.error:
            imgui.text_wrapped(_T(draft.error))
        if draft.phase == "uncertain":
            imgui.text_wrapped(_T("Check generation history before retrying this request"))
            if self._button("View generation task", "task"):
                self._queue(self.view_task, draft.task_id)
        elif draft.task_id:
            if draft.task_progress is not None:
                imgui.progress_bar(max(0, min(1, float(draft.task_progress))), (-1, 18 * unit))
            if self._button("View generation task", "task"):
                self._queue(self.view_task, draft.task_id)
            if draft.phase == "error" and hasattr(draft, "new_attempt"):
                if self._button("New generation attempt", "new_attempt"):
                    self._queue(draft.new_attempt)
        elif not draft.logged_in:
            if self._button("Sign in to generate", "login", size=(-1, 40 * unit)):
                self._queue(self.app.state.login)
        elif draft.phase == "quoted" and draft.quote is not None:
            if self._button(_T("Generate · %s credits") % draft.quote.estimated_credits, "submit", enabled=not locked, size=(-1, 40 * unit)):
                self._queue(self.service.submit, self.service.stage)
        else:
            ready = bool(draft.attachments and draft.selected_model) and not locked and not draft.catalog_loading
            reason = "Choose generation model" if not draft.selected_model else "Preparing your reference…" if not draft.attachments else ""
            if self._button("Preparing quote…" if draft.phase == "quoting" else "Review cost", "quote", enabled=ready,
                            reason=reason, size=(-1, 40 * unit)):
                self._queue(self.service.prepare_quote, self.service.stage)

    def _draw_versions(self, unit):
        service = self.service
        for mode, label, tip in (("original", "View original", "Show the original model at its current position"),
                                 ("preview", "View refined version", "Compare the new model using the same camera"),
                                 ("apply", "Use refined version", "Keep the original available for rollback"),
                                 ("revert", "Restore original", "Restore the original model without deleting either version")):
            if self._button(label, "version:" + mode, enabled=bool(service.version_id) and not service.busy,
                            reason=tip, size=(-1, 38 * unit)):
                self._queue(service.switch_version, mode)
        if self._button("New refinement from original", "new_refinement", enabled=service.can_reset):
            self._queue(service.new_refinement)

    def _draw_scene(self, unit):
        service = self.service
        if service.scene_attachments:
            self._draw_preview(service.scene_attachments[0], "scene_reference", unit)
        if service.scene_session_id and self._button("View scene conversation", "scene_conversation"):
            self._queue(self._reveal_scene)
        if service.stage in {"scene_running", "scene_ready"}:
            if service.stage == "scene_ready":
                if self._button("Enter linked scene", "enter_scene", size=(-1, 40 * unit)):
                    self._queue(service.enter_scene)
                for slot in service.scene_slots:
                    slot_id = str(slot.get("slot_id", slot.get("id", "")))
                    name = str(slot.get("name", "") or slot.get("label", "") or _T("Model"))
                    label = _T("Refine") + " · " + (name[:24] + "…" if len(name) > 24 else name)
                    if self._button(label, "slot:" + slot_id, enabled=bool(slot_id) and not service.busy,
                                    reason=str(slot.get("refinement_reason", "") or name), size=(-1, 36 * unit)):
                        self._queue(service.refine_slot, slot_id)
            if service.busy and self._button("Cancel refinement", "cancel"):
                self._queue(service.cancel)
            return
        imgui.begin_disabled(service.busy)
        try:
            self._draw_prompt(unit)
            changed, enabled = imgui.checkbox(_T("Refine key objects") + "##RefinementKeys", service.key_refinement)
            self._record("key_refinement")
            if changed:
                self._queue(service.update, key_refinement=enabled)
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Recommend key objects after the layout; review each reference and cost before generating"))
            if service.key_refinement:
                imgui.text(_T("Maximum key objects"))
                imgui.set_next_item_width(-1)
                changed, limit = imgui.slider_int("##RefinementKeyLimit", service.key_limit, 1, 3)
                self._record("key_limit")
                if changed:
                    self._queue(service.update, key_limit=limit)
        finally:
            imgui.end_disabled()
        if self._button("Build linked scene", "start_scene", enabled=bool(service.scene_attachments) and not service.busy,
                        reason="Start Agent Mode with the frozen board and scene plan", size=(-1, 40 * unit)):
            self._queue(service.start_scene)
        if service.busy and self._button("Cancel preparation", "cancel"):
            self._queue(service.cancel)

    def _reveal_scene(self):
        panel = self.app.agent_panel
        identifier = self.service.scene_session_id
        if identifier and panel.service.get_session(identifier) is not None:
            self.app.set_scene_mode(False)
            from ..panels.types import AIStudioPanelType
            panel._switch_session(identifier)
            self.app.select_active_panel(AIStudioPanelType.AI_AGENT)
            self.visible = False

    def view_task(self, task_id):
        panel = self.app.history_panel
        if self.texture and (self.texture.task_id == task_id or any(v.task_id == task_id for v in self.texture.versions)):
            item = self.texture._item(task_id)
        else:
            item = panel._history.find_by_task_id(task_id) if task_id else None
        if item is None:
            self._notice = "The activity target is no longer available"
            return False
        self.app.set_scene_mode(False)
        panel._content_view, panel._active_tab = "history", None
        panel._viewer.selected_indices = {item.index}
        panel._viewer._detail_item, panel._viewer._detail_popup_requested = item, True
        return True

    @property
    def activity_status(self):
        if not self._activity_id or self._closed:
            return None
        if self.texture:
            texture = self.texture
            return dict(id=self._activity_id, title="Regenerate material", created_at=self._created,
                        status="error" if texture.error else "running" if texture.busy else
                        "completed" if texture.phase == "applied" else "waiting_for_user",
                        message=texture.error or texture.message or texture.label,
                        attachments=(), result_id=self._activity_id + ":" + texture.phase, source_snapshot=self._source_snapshot)
        service = self.service
        complete = (service.stage == "scene_ready" or service.stage == "result" and service.version_mode in {"apply", "revert"})
        return dict(id=self._activity_id, title=_TITLES.get(service.kind, "Refine model"),
                    status="error" if service.error else "running" if service.busy or self._opening else "completed" if complete else "waiting_for_user",
                    message=service.error or service.message or _STAGES.get(service.stage, "Prepare reference"),
                    created_at=self._created, attachments=service.image.attachments,
                    result_id=self._activity_id + ":" + service.stage + ":" + service.version_mode,
                    source_snapshot=self._source_snapshot, finished_at=self._completed_at)

    def reveal_activity(self, identifier=""):
        identifier = str(identifier).removeprefix("refinement:")
        if self._closed or (identifier and identifier != self._activity_id):
            return False
        self.visible = True
        return True

    def hit_test(self, position):
        if not self.visible or self._closed or self.rect is None:
            return False
        x, y, w, h = self.rect
        return x <= position[0] <= x + w and y <= position[1] <= y + h

    def close(self):
        if self._closed:
            return
        self._closed, self.visible = True, False
        self._material_applications.clear()
        self.rect = self.body_rect = None
        self.control_rects.clear()
        if self._opening_snapshot is not None:
            self.app.scene_actions.service.release(self._opening_snapshot)
            self._opening_snapshot = None
        self.service.close()
        self._clear_texture()
