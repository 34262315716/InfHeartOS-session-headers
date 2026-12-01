"""A reference workbench with explicit quote and generation steps."""

from __future__ import annotations

from slimgui import imgui

from ..gui.display_scale import ui_unit
from ..agent.attachment_inputs import pending_attachment_payload
from ..gui.app.style_scopes import push_shell_window, push_text_input, push_combo_child_content, push_combo_popup_items
from ..gui.asset_drag import asset_drag_source, current_asset_payload, get_asset_drag
from ..gui.overlay_manager import OverlayLevel
from ..gui.scene_surfaces import action_tile, draw_framed_surface, draw_chip
from ..gui.texture import TexturePool
from ..gui.widgets import CustomWidgets
from ..gui.window_bounds import clamp_pos, get_scene_content_rect
from ..gui.asset_drag_payload import iter_asset_payloads
from ..scene_actions.forge import ForgeService, MAX_FORGE_ASSETS
from ...i18n import _T
from ..gui.tooltip import request_custom_hover, request_item_tooltip, tooltip_window


class ForgeUI:
    def __init__(self, app):
        self.app = app
        self.service = ForgeService(app)
        self.visible = False
        self.rect = None
        self.body_rect = None
        self.control_rects = {}
        self._closed = False
        self._position = None
        self._layout = None
        self._focus = False
        self._mode_explicit = False
        self._recipe_started = False
        self._seen_quote = None
        self._seen_result_key = None
        self._scroll_target = ""

    def open(self, mode=None):
        if self._closed:
            return False
        self.visible = True
        if self.service.phase == "success" and self.service.results:
            self._scroll_target = "results"
        if self._position is None:
            self._position = tuple(imgui.get_mouse_pos())
        if mode is not None:
            self.service.update(mode=mode)
            self._mode_explicit = True
        if not self.service.models and not self.service.catalog_loading:
            self.service.refresh_models()
        return True

    def open_snapshot(self, snapshot, mode=None):
        if not self.open(mode):
            return False
        self._choose_initial_mode(snapshot.payload)
        accepted = self.service.add_snapshot(snapshot)
        self._recipe_started = self._recipe_started or accepted
        return accepted

    def _choose_initial_mode(self, payload):
        if not self._recipe_started and not self._mode_explicit and not self.service.attachments:
            self.service.update(mode="replicate" if len(tuple(iter_asset_payloads(payload))) == 1 else "fusion")

    def _accept_payload(self, payload):
        self._choose_initial_mode(payload)
        accepted = self.service.add_payload(payload)
        self._recipe_started = self._recipe_started or accepted
        return accepted

    def _freeze_asset_destination(self):
        service = self.service
        state = (service.mode, service.prompt, tuple(service.attachments))
        return lambda: (not self._closed and self.service is service
                        and (service.mode, service.prompt, tuple(service.attachments)) == state)

    def _record(self, key):
        self.control_rects[key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))

    def _button(self, label, key, *, enabled=True, size=(-1, 0)):
        imgui.begin_disabled(not enabled)
        try:
            clicked = CustomWidgets.button(_T(label) + "##Forge" + key, size)
            self._record(key)
            return clicked
        finally:
            imgui.end_disabled()

    def draw(self):
        self.control_rects = {}
        self.rect = None
        self.body_rect = None
        if self._closed:
            return
        self.service.poll()
        self._observe_scroll_targets()
        if not self.visible:
            return
        app, service = self.app, self.service
        unit = ui_unit(app.screen_scale)
        safe = get_scene_content_rect(app)
        width, height = min(520.0 * unit, safe.width), min(720.0 * unit, safe.height)
        if min(width, height) <= 0:
            return
        layout = (safe.x_min, safe.y_min, safe.x_max, safe.y_max)
        position = clamp_pos(self._position or (safe.x_min, safe.y_min), (width, height), safe)
        imgui.set_next_window_pos(position, imgui.Cond.ALWAYS if layout != self._layout else imgui.Cond.APPEARING)
        self._layout = layout
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        imgui.set_next_window_size_constraints((1, 1), (safe.width, max(1, safe.y_max - position[1])))
        scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (14 * unit, 14 * unit))
        imgui.push_font(imgui.get_font(), 18 * unit)
        try:
            shown, opened = imgui.begin(_T("Forge") + "###SceneForge", True,
                                        imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_COLLAPSE
                                        | imgui.WindowFlags.NO_BACKGROUND | imgui.WindowFlags.NO_TITLE_BAR
                                        | imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
            try:
                self.visible = bool(opened)
                if opened:
                    x, y = imgui.get_window_pos()
                    w, h = imgui.get_window_size()
                    self.rect = (x, y, w, h)
                    draw_framed_surface(imgui.get_window_draw_list(), (x, y), (x + w, y + h), unit=unit)
                    overlays = getattr(app, "overlay_manager", None)
                    if overlays is not None:
                        overlays.register_current_window(level=OverlayLevel.FLOATING, owner="scene:forge")
                if not shown:
                    return
                self._draw_header(unit)
                if not self.visible:
                    self.rect = None
                    return
                shown_body = imgui.begin_child("##ForgeBody", (0, 0), 0, imgui.WindowFlags.NO_BACKGROUND)
                try:
                    body_x, body_y = imgui.get_window_pos()
                    body_w, body_h = imgui.get_window_size()
                    self.body_rect = (body_x, body_y, body_w, body_h)
                    if shown_body:
                        self._draw_body(unit)
                finally:
                    imgui.end_child()
            finally:
                imgui.end()
        finally:
            imgui.pop_font()
            imgui.pop_style_var()
            scope.pop()

    def _observe_scroll_targets(self):
        if self.service.phase != "success" and self._scroll_target == "results":
            self._scroll_target = ""
        quote = self.service.quote
        if quote is not self._seen_quote:
            self._seen_quote = quote
            if quote is not None:
                self._scroll_target = "quote"
            elif self._scroll_target == "quote":
                self._scroll_target = ""
        if self.service.phase == "success" and self.service.results:
            key = (self.service.task_id, tuple(result.path for result in self.service.results))
            if key != self._seen_result_key:
                self._seen_result_key = key
                self._scroll_target = "results"

    def _scroll_to(self, target, center):
        if self._scroll_target == target:
            imgui.set_scroll_here_y(center)
            self._scroll_target = ""

    def _draw_body(self, unit):
        app, service = self.app, self.service
        imgui.text_wrapped(_T("Combine references into a new image, or recreate their visual design."))
        content_width = imgui.get_content_region_avail()[0]
        gap = imgui.get_style().item_spacing[0]
        two_columns = content_width >= 360 * unit
        side = max(1, (content_width - gap) * .5 if two_columns else content_width)
        if action_tile("##ForgeFusion", _T("Fusion"), _T("Combine two or more references"),
                       size=(side, 64 * unit), selected=service.mode == "fusion", enabled=not service.busy, unit=unit):
            service.update(mode="fusion")
            self._mode_explicit = True
        self._record("fusion")
        if two_columns:
            imgui.same_line()
        if action_tile("##ForgeReplicate", _T("Replicate"), _T("Recreate from visual references"),
                       size=(side, 64 * unit), selected=service.mode == "replicate", enabled=not service.busy, unit=unit):
            service.update(mode="replicate")
            self._mode_explicit = True
        self._record("replicate")
        imgui.text(_T("References: %d / %d") % (len(service.attachments), MAX_FORGE_ASSETS))
        if service.attachments:
            imgui.same_line()
            if self._button("Clear references", "clear", enabled=not service.busy, size=(0, 0)):
                service.clear()
        self._draw_assets(unit)
        payload = current_asset_payload(app)
        action_tile("##ForgeDrop", _T("Drop assets here"),
                    _T("Images, current video frames, and model views"), size=(0, 68 * unit),
                    enabled=not service.busy, unit=unit)
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        self.control_rects["drop"] = (lo, hi)
        get_asset_drag(app).register_target("forge:references", lo, hi, _T("Add to Forge"),
                                             self._accept_payload, accepts=service.accepts(payload), priority=35, freeze=self._freeze_asset_destination)
        self._draw_model(unit)
        imgui.text(_T("Creative instructions"))
        imgui.begin_disabled(service.busy)
        text_scope = push_text_input()
        try:
            if self._focus and not service.busy:
                imgui.set_keyboard_focus_here()
                self._focus = False
            changed, value = imgui.input_text_multiline("##ForgeInstructions", service.prompt,
                                                       (-1, 80 * unit), imgui.InputTextFlags.WORD_WRAP)
            self._record("prompt")
            if changed:
                service.update(prompt=value)
        finally:
            text_scope.pop()
            imgui.end_disabled()
        imgui.text_wrapped(_T("Output: one new image. Source objects remain reusable."))
        reason = service.validation_reason()
        if reason:
            imgui.text_wrapped(_T(reason))
        if self._button("Prepare specification and quote", "quote", enabled=not service.busy and not service.catalog_loading and not reason):
            service.prepare_quote()
        quote = service.quote
        if quote is not None:
            imgui.separator()
            imgui.text_wrapped(_T("Quoted model: %s") % quote.request.model_name)
            imgui.text(_T("Resolution: %s") % quote.request.resolution)
            imgui.same_line()
            imgui.text(_T("Aspect ratio: %s") % quote.request.aspect_ratio)
            imgui.text(_T("Estimated credits: %s") % quote.estimated_credits)
            if quote.available_credits is not None:
                imgui.same_line()
                imgui.text(_T("Available credits: %s") % quote.available_credits)
            imgui.text_wrapped(_T("Generating submits one task and consumes the quoted credits."))
            if imgui.tree_node(_T("Review generation instructions") + "##ForgeSpec"):
                imgui.text_wrapped(quote.request.prompt)
                imgui.tree_pop()
            sufficient = quote.available_credits is None or quote.available_credits >= quote.estimated_credits
            if not sufficient:
                imgui.text_wrapped(_T("Insufficient credits for this Forge request"))
            if self._button("Confirm and generate", "submit", enabled=not service.busy and not service.catalog_loading and sufficient):
                service.submit()
            self._scroll_to("quote", .9)
        if service.phase == "quoting":
            imgui.text_wrapped(_T("Preparing the specification and quote…"))
            if self._button("Cancel quote", "cancel_quote"):
                service.cancel_preparation()
        elif service.phase == "materializing":
            imgui.text_wrapped(_T("Preparing local references…"))
            if self._button("Cancel preparation", "cancel_references"):
                service.cancel_preparation()
        elif service.phase == "submitting":
            imgui.text_wrapped(_T("Checking the quote and submitting…"))
        elif service.phase == "running":
            imgui.text_wrapped(_T("Forge is generating. You can close this window and continue working."))
            if service.task_message:
                imgui.text_wrapped(_T(service.task_message))
        if service.error:
            imgui.text_wrapped(_T(service.error))
        if service.failed_snapshot is not None and not service.busy:
            if self._button("Retry reference preparation", "retry_references"):
                service.retry_references()
        if service.task_id and self._button("View generation task", "history"):
            self.view_task()
        self._draw_results(unit)

    def _draw_assets(self, unit):
        service = self.service
        available = imgui.get_content_region_avail()[0]
        spacing = imgui.get_style().item_spacing[0]
        columns = max(1, min(6, int((available + spacing) / (70 * unit + spacing))))
        side = max(1, min(80 * unit, (available - spacing * (columns - 1)) / columns))
        for index, item in enumerate(service.attachments):
            imgui.push_id(item.id)
            try:
                if index % columns:
                    imgui.same_line()
                imgui.begin_group()
                texture = TexturePool.get_tex_id(item.path)
                gpu = TexturePool.get_tex(texture)
                width, height = max(1, getattr(gpu, "width", 1)), max(1, getattr(gpu, "height", 1))
                imgui.invisible_button("##ForgeReference", (side, side))
                lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
                dl = imgui.get_window_draw_list()
                draw_framed_surface(dl, lo, hi, unit=unit, rounding=10 * unit,
                                    hovered=imgui.is_item_hovered())
                scale = max(1, side - 12 * unit) / max(width, height)
                x, y = lo[0] + (side - width * scale) * .5, lo[1] + (side - height * scale) * .5
                dl.add_image(texture, (x, y), (x + width * scale, y + height * scale))
                draw_chip(dl, (lo[0] + 5 * unit, lo[1] + 5 * unit),
                          (lo[0] + 24 * unit, lo[1] + 24 * unit), str(index + 1), unit=unit)
                self._record("asset:" + item.id)
                asset_drag_source(self.app, pending_attachment_payload(item), texture)
                if imgui.is_item_hovered():
                    preview_scale = 256 * unit / max(width, height)

                    def draw_reference_preview(texture: int = texture, size: tuple[float, float] = (width * preview_scale, height * preview_scale),
                                               name: str = item.name) -> None:
                        with tooltip_window():
                            imgui.image(texture, size)
                            imgui.text_wrapped(name)

                    request_custom_hover(draw_reference_preview)
                imgui.begin_disabled(service.busy)
                try:
                    if CustomWidgets.button(_T("Remove") + f"##{index}", (side, 0)):
                        service.remove(item.id)
                    self._record("remove:" + item.id)
                finally:
                    imgui.end_disabled()
                imgui.end_group()
            finally:
                imgui.pop_id()

    def _draw_header(self, unit):
        start = tuple(imgui.get_cursor_screen_pos())
        width = imgui.get_content_region_avail()[0]
        imgui.image(TexturePool.get_tex_id("navigation/workflows"), (26 * unit, 26 * unit))
        imgui.same_line()
        imgui.text(_T("Forge"))
        imgui.same_line()
        imgui.set_cursor_screen_pos((start[0] + max(1, width - 28 * unit), start[1]))
        if CustomWidgets.button("×##ForgeClose", (28 * unit, 28 * unit)):
            self.visible = False
        self._record("close")
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Close"))
        imgui.spacing()

    def _draw_model(self, unit):
        service = self.service
        imgui.begin_disabled(service.busy or service.catalog_loading)
        scope = push_combo_child_content()
        try:
            selected = service.selected_model
            label = selected.get("model_name", "") if selected else _T("Choose image model")
            available = imgui.get_content_region_avail()[0]
            spacing = imgui.get_style().item_spacing[0]
            refresh_width = min(available * .4, imgui.calc_text_size(_T("Refresh models"))[0] + 24 * unit)
            imgui.set_next_item_width(max(1, available - refresh_width - spacing))
            if CustomWidgets.begin_combo("##ForgeModel", label):
                items_scope = push_combo_popup_items()
                try:
                    for model in service.models:
                        key = service.key_for(model)
                        name = model.get("model_name", key)
                        provider = model.get("provider", "")
                        if provider:
                            name += " · " + provider
                        if CustomWidgets.button(name + "##" + key, (-1, 0)):
                            service.select_model(key)
                            imgui.close_current_popup()
                finally:
                    items_scope.pop()
                    imgui.end_combo()
            self._record("model")
            imgui.same_line()
            if self._button("Refresh models", "models", size=(refresh_width, 0)):
                service.refresh_models()
            parameters = [(name, title, service.parameter_options(name))
                          for name, title in (("resolution", "Resolution"), ("aspect_ratio", "Aspect Ratio"))]
            parameters = [parameter for parameter in parameters if parameter[2]]
            parameter_width = max(1, (available - spacing * max(0, len(parameters) - 1)) / max(1, len(parameters)))
            for index, (name, title, options) in enumerate(parameters):
                if index:
                    imgui.same_line()
                imgui.begin_group()
                try:
                    imgui.text(_T(title))
                    imgui.set_next_item_width(parameter_width)
                    if CustomWidgets.begin_combo("##Forge" + name, getattr(service, name)):
                        items_scope = push_combo_popup_items()
                        try:
                            for value in options:
                                if CustomWidgets.button(value, (-1, 0)):
                                    service.update(**{name: value})
                                    imgui.close_current_popup()
                        finally:
                            items_scope.pop()
                            imgui.end_combo()
                    self._record(name)
                finally:
                    imgui.end_group()
        finally:
            scope.pop()
            imgui.end_disabled()
        if service.catalog_loading:
            imgui.text_wrapped(_T("Loading available image models…"))

    def _draw_results(self, unit):
        for index, payload in enumerate(self.service.results):
            imgui.separator()
            imgui.text(_T("Forge result"))
            texture = TexturePool.get_tex_id(payload.path)
            gpu = TexturePool.get_tex(texture)
            width, height = max(1, getattr(gpu, "width", 1)), max(1, getattr(gpu, "height", 1))
            side = min(256 * unit, imgui.get_content_region_avail()[0])
            scale = side / max(width, height)
            imgui.image(texture, (width * scale, height * scale))
            asset_drag_source(self.app, payload, texture)
            self._record("result:" + str(index))
            self._scroll_to("results", .5)
            imgui.text_wrapped(_T("Drag this result into the scene or a reference area"))
            if self._button("Use result as a reference", "reuse:" + str(index), enabled=not self.service.busy):
                self.service.add_payload(payload)

    def view_task(self):
        task_id = self.service.task_id
        panel = getattr(self.app, "history_panel", None)
        history = getattr(panel, "_history", None)
        item = history.find_by_task_id(task_id) if history is not None and task_id else None
        if item is None:
            self.app.push_error_message(_T("The activity target is no longer available"))
            return False
        self.app.set_scene_mode(False)
        panel._content_view, panel._active_tab = "history", None
        panel._viewer.selected_indices = {item.index}
        panel._viewer._detail_item = item
        panel._viewer._detail_popup_requested = True
        return True

    @property
    def activity_status(self):
        return self.service.activity_status

    def reveal_activity(self, activity_id=""):
        identifier = str(activity_id).removeprefix("forge:")
        if self._closed or (identifier and identifier != self.service.activity_id):
            return False
        self.visible = True
        if self.service.phase == "success" and self.service.results:
            self._scroll_target = "results"
        return True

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
        self.rect = None
        self.body_rect = None
        self.service.close()
