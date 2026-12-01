"""A visible, independent generation destination for scene and panel drops."""
from __future__ import annotations

import time
from uuid import uuid4

from slimgui import imgui

from ..gui.panel_header import PanelHeaderState, draw_panel_header

from ..gui.display_scale import ui_unit
from ..agent.attachment_inputs import pending_attachment_payload
from ..agent.config import AgentConfig
from ..gui.app.style_scopes import push_shell_window, push_text_input, push_combo_child_content, push_combo_popup_items
from ..gui.asset_drag import asset_drag_source, current_asset_payload, get_asset_drag
from ..gui.overlay_manager import OverlayLevel
from ..gui.scene_surfaces import draw_framed_surface, scene_label
from ..gui.texture import TexturePool
from ..gui.widgets import CustomWidgets
from ..gui.window_bounds import clamp_pos, get_scene_content_rect
from ..scene_actions.generation_draft import GenerationDraftService
from ...i18n import _T
from ...logger import logger


_KINDS = {"prepare_model": "MODEL_GENERATION", "prepare_video": "VIDEO_GENERATION"}
_TITLES = {"MODEL_GENERATION": "Image to 3D", "VIDEO_GENERATION": "Image to video"}
_PARAMETERS = {
    "MODEL_GENERATION": (("face_limit", "Face limit"), ("texture_type", "Texture Type"),
                         ("texture_quality", "Texture Quality"), ("auto_size", "Auto Size"),
                         ("orientation", "Orientation"), ("texture_alignment", "Texture alignment"),
                         ("geometry_quality", "Geometry quality"), ("quad", "Quad mesh"),
                         ("smart_low_poly", "Smart low poly"), ("generate_parts", "Generate parts")),
    "VIDEO_GENERATION": (("duration", "Duration"), ("resolution", "Resolution"),
                         ("aspect_ratio", "Aspect Ratio"), ("reference_strategy", "Reference strategy")),
}


class GenerationDraftUI:
    def __init__(self, app):
        self.app = app
        self._header_state = PanelHeaderState()
        self.services = {}
        self.kind = "MODEL_GENERATION"
        self.visible = False
        self.rect = self.body_rect = None
        self.control_rects = {}
        self._closed = False
        self._position = self._layout = None
        self._transfer_conflict = None
        self._transfer_context = None
        self._scroll_to_conflict = False
        self._notice = ""
        self._last_notice = None
        self._records = {}
        self._sources = {}

    @property
    def service(self):
        return self.services.get(self.kind)

    def accepts(self, action_id):
        return not self._closed and action_id in _KINDS

    def open_snapshot(self, snapshot, action_id, *, replace_existing=False):
        if not self.accepts(action_id):
            return False
        self.kind = _KINDS[action_id]
        self.visible = True
        self._notice = ""
        self._transfer_conflict = None
        self._layout = None
        if self.kind not in self.services:
            try:
                config = getattr(getattr(getattr(self.app, "agent_panel", None), "service", None), "config", None)
                config = config or AgentConfig()
                preferred = config.generation_default_model(self.kind)
            except (AttributeError, OSError, ValueError):
                preferred = ""
            self.services[self.kind] = GenerationDraftService(self.app, self.kind,
                                                               preferred_model=preferred)
        service = self.service
        if replace_existing and not service.busy:
            service.clear()
        self._records[self.kind] = (uuid4().hex, time.time())
        self._sources[self.kind] = snapshot
        try:
            service.add_snapshot(snapshot)
            if not service.models and not service.catalog_loading:
                service.refresh_models()
        except Exception as error:
            logger.exception("Cannot prepare dropped generation input")
            self._notice = str(error)
        # The card is the drop destination even when preparation needs repair.
        # Keep it open instead of falling through or losing the user's next step.
        return True

    def _accept_payload(self, payload):
        if self._closed:
            return False
        snapshot = self.app.scene_actions.service.capture(self.app.context, payload=payload)
        try:
            return self.open_snapshot(snapshot, "prepare_model" if self.kind == "MODEL_GENERATION" else "prepare_video")
        finally:
            self.app.scene_actions.service.release(snapshot)

    def _freeze_asset_destination(self):
        service, kind = self.service, self.kind
        attachments = tuple(service.attachments) if service is not None else ()
        return lambda: (not self._closed and self.kind == kind and self.service is service
                        and (tuple(service.attachments) if service is not None else ()) == attachments)

    def _button(self, label, key, *, enabled=True, size=(-1, 0)):
        imgui.begin_disabled(not enabled)
        try:
            clicked = CustomWidgets.button(label + "##GenerationDraft:" + key, size)
            self._record_control(key)
            return clicked
        finally:
            imgui.end_disabled()

    def _record_control(self, key):
        self.control_rects[key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))

    def draw(self):
        self.control_rects = {}
        self.rect = self.body_rect = None
        if self._closed:
            return
        for service in self.services.values():
            service.poll()
        if not self.visible or self.service is None:
            return
        app = self.app
        unit = ui_unit(app.screen_scale)
        safe = get_scene_content_rect(app)
        width = min(460 * unit, safe.width)
        desired_height = (650 if self.kind == "VIDEO_GENERATION" else 570) * unit
        desired_height += (34 if len(self.services) > 1 else 0) * unit
        desired_height += (52 if len(self.service.attachments) > 1 else 0) * unit
        bottom = safe.y_max
        role_rect = getattr(getattr(app, "role_command_bar", None), "window_rect", None)
        if role_rect and role_rect[1] - safe.y_min > 320 * unit:
            bottom = min(bottom, role_rect[1] - 8 * unit)
        height = min(desired_height, bottom - safe.y_min)
        if width < 1 or height < 1:
            return
        layout = (safe.x_min, safe.y_min, safe.x_max, bottom, width, height)
        preferred = self._position or (safe.x_min + (safe.width - width) * .5, safe.y_min + 12 * unit)
        position = clamp_pos(preferred, (width, height), safe)
        position = (position[0], min(position[1], bottom - height))
        imgui.set_next_window_pos(position, imgui.Cond.ALWAYS if self._layout != layout else imgui.Cond.APPEARING)
        self._layout = layout
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (14 * unit, 14 * unit))
        imgui.push_font(getattr(app.font_manager, "medium_font", None) or imgui.get_font(), 18 * unit)
        flags = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_COLLAPSE | imgui.WindowFlags.NO_SAVED_SETTINGS
                 | imgui.WindowFlags.NO_BACKGROUND | imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
        try:
            shown = imgui.begin("##SceneGenerationDraft", False, flags)[0]
            try:
                x, y = imgui.get_window_pos()
                w, h = imgui.get_window_size()
                self.rect = (x, y, w, h)
                self._position = (x, y)
                draw_framed_surface(imgui.get_window_draw_list(), (x, y), (x + w, y + h), unit=unit)
                self.app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner="scene:generation-draft")
                if not shown:
                    return
                self._draw_header(unit)
                if not self.visible:
                    self.rect = None
                    return
                footer_height = 140 if self.service.task_id else 88
                available_height = imgui.get_content_region_avail()[1]
                scroll_footer = available_height < (footer_height + 48) * unit
                child_height = max(1, available_height if scroll_footer else available_height - footer_height * unit)
                opened = imgui.begin_child("##GenerationDraftBody", (0, child_height), 0, imgui.WindowFlags.NO_BACKGROUND)
                try:
                    bx, by = imgui.get_window_pos()
                    bw, bh = imgui.get_window_size()
                    self.body_rect = (bx, by, bw, bh)
                    if opened:
                        self._draw_body(unit)
                        if scroll_footer:
                            self._draw_footer(unit)
                finally:
                    imgui.end_child()
                if not scroll_footer:
                    self._draw_footer(unit)
            finally:
                imgui.end()
        finally:
            imgui.pop_font()
            imgui.pop_style_var()
            scope.pop()

    def _draw_header(self, unit):
        icon = "generation/model" if self.kind == "MODEL_GENERATION" else "generation/video"
        result = draw_panel_header(self.app.font_manager, self._header_state, "GenerationDraftHeader",
                                   _TITLES[self.kind], icon)
        self._record_control("close")
        if result.closed:
            self.visible = False
        if len(self.services) > 1:
            other = "VIDEO_GENERATION" if self.kind == "MODEL_GENERATION" else "MODEL_GENERATION"
            if self._button(_T("Switch to %s") % _T(_TITLES[other]), "switch_kind", size=(-1, 0)):
                self.kind = other
                self._notice = ""
                self._transfer_conflict = None

    def _draw_body(self, unit):
        service = self.service
        if self._transfer_conflict and (service.busy or self._transfer_context != self._current_transfer_context()):
            self._transfer_conflict = None
        notice = (self._notice, service.error, service.status_message)
        if notice != self._last_notice:
            self._last_notice = notice
            imgui.set_scroll_y(0)
        self._draw_assets(unit)
        if service.phase == "materializing":
            imgui.text_wrapped(_T("Preparing your reference…"))
            if self._button(_T("Cancel preparation"), "cancel_preparation"):
                service.cancel_preparation()
        elif service.phase == "quoting":
            imgui.text_wrapped(_T("Preparing quote…"))
            if self._button(_T("Cancel quote"), "cancel_quote"):
                service.cancel_preparation()
        elif service.status_message and not service.error:
            imgui.text_wrapped(_T(service.status_message))
        if self._notice or service.error:
            imgui.text_wrapped(_T(self._notice or service.error))
        if service.failed_snapshot is not None and not service.busy:
            if self._button(_T("Retry reference preparation"), "retry"):
                self._notice = ""
                service.retry_references()
        if service.attachments:
            self._draw_models(unit)
            self._draw_parameters(unit)
        if self._transfer_conflict:
            imgui.separator()
            imgui.text_wrapped(_T("The full panel already has inputs. Use this reference and the preparation settings?"))
            if self._button(_T("Use preparation settings"), "replace_panel"):
                self._expand(replace=True)
            if self._button(_T("Keep panel inputs"), "keep_panel"):
                self._transfer_conflict = None
            if self._scroll_to_conflict:
                # Include the final confirmation button and the child padding
                # so it remains wholly clickable after the next layout frame.
                imgui.set_scroll_from_pos_y(imgui.get_cursor_pos_y() + 12 * unit, 1.0)
                self._scroll_to_conflict = False

    def _draw_assets(self, unit):
        service = self.service
        items = service.attachments
        available = imgui.get_content_region_avail()[0]
        if len(items) > 1:
            imgui.text(_T("Separate tasks: %d · Current: %d") % (len(items), service.selected_index + 1))
            columns = max(1, int(available / (54 * unit)))
            for index, item in enumerate(items):
                if index % columns:
                    imgui.same_line()
                if self._button(str(index + 1), "item:" + str(index), enabled=not service.busy, size=(44 * unit, 32 * unit)):
                    service.select_attachment(index)
                    self._notice = ""
                    self._transfer_conflict = None
        item = service.active_attachment
        side = max(1, min(210 * unit, available))
        imgui.invisible_button("##GenerationDraftReference", (available, side))
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        dl = imgui.get_window_draw_list()
        draw_framed_surface(dl, lo, hi, unit=unit)
        if item is not None:
            texture = TexturePool.get_tex_id(item.path)
            gpu = TexturePool.get_tex(texture)
            w, h = max(1, getattr(gpu, "width", 1)), max(1, getattr(gpu, "height", 1))
            scale = max(1, side - 14 * unit) / max(w, h)
            x, y = lo[0] + (available - w * scale) * .5, lo[1] + (side - h * scale) * .5
            if texture:
                dl.add_image(texture, (x, y), (x + w * scale, y + h * scale))
            asset_drag_source(self.app, pending_attachment_payload(item), texture)
        else:
            scene_label(dl, lo, hi, _T("Drop a reference here"), unit=unit, size=18, align=(.5, .5))
        self.control_rects["drop"] = (lo, hi)
        payload = current_asset_payload(self.app)
        get_asset_drag(self.app).register_target("generation-draft:reference", lo, hi, _T("Add as a separate task"),
                                                self._accept_payload, accepts=service.accepts(payload), priority=36, freeze=self._freeze_asset_destination)
        if item is not None and not service.task_id:
            if self._button(_T("Remove reference"), "remove", enabled=not service.busy and service.phase != "uncertain", size=(-1, 0)):
                service.remove(item.id)

    def _draw_models(self, unit):
        service = self.service
        imgui.begin_disabled(service.busy or bool(service.task_id) or service.phase == "uncertain")
        scope = push_combo_child_content()
        try:
            selected = service.selected_model
            label = selected.get("model_name", "") if selected else _T("Choose generation model")
            imgui.set_next_item_width(-1)
            if CustomWidgets.begin_combo("##GenerationDraftModel", label):
                items_scope = push_combo_popup_items()
                try:
                    for model in service.models:
                        key = service.key_for(model)
                        if CustomWidgets.button(str(model.get("model_name", key)) + "##" + key, (-1, 0)):
                            service.select_model(key)
                            imgui.close_current_popup()
                finally:
                    items_scope.pop()
                    imgui.end_combo()
            self._record_control("model")
            if not service.models or service.error:
                if self._button(_T("Refresh models"), "refresh_models", enabled=not service.catalog_loading):
                    service.refresh_models()
        finally:
            scope.pop()
            imgui.end_disabled()

    def _draw_parameters(self, unit):
        service = self.service
        imgui.begin_disabled(service.busy or bool(service.task_id) or service.phase == "uncertain")
        try:
            if "prompt" in service.params:
                imgui.text(_T("Motion and camera"))
                scope = push_text_input()
                try:
                    changed, value = imgui.input_text_multiline("##GenerationDraftPrompt", str(service.params["prompt"]),
                                                               (-1, 80 * unit), imgui.InputTextFlags.WORD_WRAP)
                    self._record_control("prompt")
                    if changed:
                        service.update(prompt=value)
                finally:
                    scope.pop()
            settings_open = imgui.tree_node(_T("Generation settings") + "##GenerationDraftSettings")
            self._record_control("settings")
            if settings_open:
                try:
                    for name, title in _PARAMETERS[self.kind]:
                        if name not in service.params:
                            continue
                        value = service.params[name]
                        options = service.parameter_options(name)
                        imgui.text(_T(title))
                        imgui.set_next_item_width(-1)
                        if options:
                            scope = push_combo_child_content()
                            try:
                                if CustomWidgets.begin_combo("##DraftParam:" + name, _T(str(value))):
                                    items_scope = push_combo_popup_items()
                                    try:
                                        for option in options:
                                            if CustomWidgets.button(_T(str(option)) + "##" + str(option), (-1, 0)):
                                                service.update(**{name: option})
                                                imgui.close_current_popup()
                                    finally:
                                        items_scope.pop()
                                        imgui.end_combo()
                            finally:
                                scope.pop()
                        elif isinstance(value, bool):
                            changed, new = imgui.checkbox("##DraftParam:" + name, value)
                            if changed:
                                service.update(**{name: new})
                        elif isinstance(value, int):
                            changed, new = imgui.input_int("##DraftParam:" + name, value)
                            if changed:
                                service.update(**{name: new})
                        self._record_control("param:" + name)
                finally:
                    imgui.tree_pop()
        finally:
            imgui.end_disabled()

    def _draw_footer(self, unit):
        service = self.service
        if service.phase == "uncertain":
            if self._button(_T("Check generation history"), "check_history", size=(-1, 40 * unit)):
                self.app.set_scene_mode(False)
                self.app.history_panel._content_view, self.app.history_panel._active_tab = "history", None
        elif service.task_id:
            label = _T("View generation task")
            if service.task_progress is not None:
                imgui.progress_bar(max(0.0, min(1.0, float(service.task_progress))), (-1, 18 * unit))
            if self._button(label, "view_task", size=(-1, 40 * unit)):
                self.view_task()
            if service.phase in {"success", "error"}:
                if self._button(_T("New generation attempt"), "new_attempt", size=(-1, 30 * unit)):
                    service.new_attempt()
        elif not service.logged_in:
            if self._button(_T("Sign in to generate"), "login", size=(-1, 40 * unit)):
                self.app.state.login()
        elif service.quote is not None and service.phase == "quoted":
            label = _T("Generate · %s credits") % service.quote.estimated_credits
            if self._button(label, "generate", enabled=not service.busy, size=(-1, 40 * unit)):
                self._notice = ""
                service.submit()
        else:
            label = _T("Preparing quote…") if service.phase == "quoting" else _T("Review cost")
            if self._button(label, "quote", enabled=not service.busy and bool(service.active_attachment), size=(-1, 40 * unit)):
                self._notice = ""
                service.prepare_quote()
        if self._button(_T("Continue in full panel"), "expand", enabled=self._can_expand(), size=(-1, 34 * unit)):
            self._expand()

    def _current_transfer_context(self):
        service = self.service
        return (self.kind, getattr(service.active_attachment, "id", None), service.model_key, repr(service.params))

    def _can_expand(self):
        service = self.service
        return bool(service and not service.busy and not service.catalog_loading and service.phase != "uncertain"
                    and service.selected_model and service.active_attachment)

    def _expand(self, *, replace=False):
        from ..scene_actions.generation_draft_transfer import transfer_generation_draft
        service = self.service
        if not self._can_expand():
            return
        if replace and self._transfer_context != self._current_transfer_context():
            self._transfer_conflict = None
            return
        result = transfer_generation_draft(self.app, generation_type=self.kind, model_key=service.model_key,
                                           params=dict(service.params), attachment=service.active_attachment, replace=replace)
        if result.status == "transferred":
            self.visible = False
            self._transfer_conflict = None
        elif result.status == "needs_confirmation":
            self._transfer_conflict = result
            self._transfer_context = self._current_transfer_context()
            self._scroll_to_conflict = True
        else:
            self._notice = result.message

    def view_task(self):
        panel = self.app.history_panel
        item = panel._history.find_by_task_id(self.service.task_id)
        if item is None:
            self._notice = "The activity target is no longer available"
            return False
        self.app.set_scene_mode(False)
        panel._content_view, panel._active_tab = "history", None
        panel._viewer.selected_indices = {item.index}
        panel._viewer._detail_item = item
        panel._viewer._detail_popup_requested = True
        self.visible = False
        return True

    @property
    def activity_statuses(self):
        for kind, service in self.services.items():
            if kind not in self._records or service.task_id:
                continue
            identifier, created = self._records[kind]
            status = "running" if service.busy else "error" if service.error else "waiting_for_user"
            yield dict(id=identifier, title=_TITLES[kind], status=status,
                       message=service.error or service.status_message or "Reference received. Continue generation preparation.",
                       created_at=created, result_id=kind, source_snapshot=self._sources.get(kind),
                       source_locations=getattr(service.active_attachment, "source_locations", ()))

    def reveal_activity(self, identifier):
        identifier = str(identifier).removeprefix("generation_draft:")
        for kind, (key, _created) in self._records.items():
            if identifier in {kind, key} and not self._closed:
                self.kind, self.visible = kind, True
                return True
        return False

    def hit_test(self, position):
        if not self.visible or self._closed or self.rect is None:
            return False
        x, y, width, height = self.rect
        return x <= position[0] <= x + width and y <= position[1] <= y + height

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.visible = False
        self.rect = self.body_rect = None
        self.control_rects.clear()
        for service in self.services.values():
            service.close()
