"""Shared result inspection: explicit destinations, comparisons and continuation."""
from __future__ import annotations

from slimgui import imgui

from ..gui.panel_header import PanelHeaderState, draw_panel_header
from ...i18n import _T
from ..gui.display_scale import ui_unit
from ..gui.typography import ACTION
from ..gui.app.style_scopes import push_shell_window, push_text_input, push_combo_child_content
from ..gui.app.themes import get_theme
from ..gui.overlay_manager import OverlayLevel
from ..gui.scene_surfaces import draw_framed_surface, scene_button
from ..gui.window_bounds import above_rect, get_viewport_safe_rect
from ..gui.task_status_text import task_state_text
from .. import task_status
from ..cards.continuity import readable_result_text


class CardResultsUI:
    def __init__(self, app, workspace):
        self.app, self.workspace = app, workspace
        self._header_state = PanelHeaderState()
        self.visible = False
        self.window_rect = None
        self.control_rects = {}
        self.selected_id = ""
        self.offer = None

    def open(self, result_id=""):
        self.visible, self.offer = True, None
        records = self.workspace._ensure_result_store().snapshot()
        self.selected_id = result_id or self.selected_id or (records[0].id if records else "")
        record = self.workspace.result_store.records.get(self.selected_id)
        if record:
            self.workspace._refresh_result_preview(record)

    def show_offer(self, offer):
        self.visible, self.offer = True, offer

    def close(self):
        self.visible = False
        self.window_rect = None
        self.control_rects.clear()

    @property
    def unit(self) -> float:
        """The panel's unit: these controls match the workbench around them."""
        return ui_unit(self.app.screen_scale)

    def _button(self, key, label, *, enabled=True, width=-1):
        unit = self.unit
        clicked = scene_button("##CardResult:" + key, _T(label), size=(width, 32 * unit),
                               unit=unit, enabled=enabled, kind="tile", label_size=ACTION.px)
        self.control_rects[key] = (imgui.get_item_rect_min(), imgui.get_item_rect_max())
        return clicked

    def _text(self, key, text, height):
        imgui.set_next_item_width(-1)
        scope = push_text_input()
        try:
            imgui.input_text_multiline("##CardResultText:" + key, str(text), (0, height * self.unit),
                                      imgui.InputTextFlags.READ_ONLY)
        finally:
            scope.pop()

    def _action(self, record, action, label, **options):
        if self._button(action + (":" + options.get("destination", "") if "destination" in options else "")
                        + (":" + options["field"] if "field" in options else ""), label):
            self.workspace.enqueue_result(action, record.id, **options)

    def _content(self):
        if self.offer is not None:
            offer = self.offer
            imgui.text_wrapped(_T(offer.title))
            imgui.separator()
            imgui.text_wrapped(_T(offer.description))
            imgui.text_wrapped(_T("Uses the frozen input and preserves existing drafts"))
            if offer.reason:
                imgui.text_wrapped(_T(offer.reason))
            if self._button("use_offer", "Use this action", enabled=offer.state != "blocked"):
                self.workspace.activate_offer(offer.id)
                self.close()
            return
        store = self.workspace.result_store
        records = store.snapshot() if store else ()
        if not records:
            imgui.text_wrapped(_T("Card results will appear here"))
            return
        record = store.records.get(self.selected_id) or records[0]
        self.selected_id = record.id
        combo_scope = push_combo_child_content()
        try:
            imgui.set_next_item_width(-1)
            if imgui.begin_combo("##CardResultSelector", _T(record.title)):
                try:
                    for item in records:
                        if imgui.selectable(_T(item.title) + "##" + item.id, item.id == record.id)[0]:
                            self.selected_id = item.id
                finally:
                    imgui.end_combo()
        finally:
            combo_scope.pop()
        imgui.text_disabled(task_state_text({"prepared": "Draft ready", "queued": task_status.QUEUED,
                                             "running": task_status.WORKING, "complete": task_status.COMPLETED,
                                             "error": task_status.FAILED}.get(record.status, record.status)))
        if imgui.is_item_visible():
            notice = getattr(self.workspace, "notice_result_visible", None)
            if callable(notice):
                notice(record)
        if record.error:
            imgui.text_wrapped(_T(record.error))
        if record.session_id:
            self._action(record, "open_session", "Open task conversation")
        if record.origin.get("image_edit_handle"):
            self._action(record, "review_image_edit",
                         "Review subject candidate" if record.status == "complete" else "Open image document")
        if record.status not in {"complete", "error"}:
            return
        if record.kind == "objects":
            imgui.text_wrapped(_T("Scene objects") + " · " + str(len(record.objects)))
            self._action(record, "locate_objects", "Select result objects")
            self._action(record, "card_details", "Card details")
        if record.kind == "configuration":
            imgui.text_wrapped(str(record.configuration.get("preset", {}).get("model_name", "")))
            if record.configuration.get("undone"):
                self._action(record, "apply_configuration", "Apply configuration again")
            else:
                self._action(record, "undo_configuration", "Undo configuration application")
            self._action(record, "save_configuration", "Save as configuration card")
        if record.text and record.references_valid:
            imgui.separator()
            imgui.text(_T("Result"))
            self._text("output", readable_result_text(record), 120)
            current, error = self.workspace.result_preview(record.id)
            if record.origin.get("kind") == "conversation":
                imgui.text_disabled(_T("Conversation text is read-only; results open in a new draft"))
                imgui.text(_T("Original selected text"))
                start, end = record.selection or (0, len(record.source_text))
                self._text("source", record.source_text[start:end], 60)
                if record.applied_after is not None and current == record.applied_after:
                    imgui.text_disabled(_T("Applied to draft"))
                    self._action(record, "undo", "Undo result application")
                elif error:
                    imgui.text_wrapped(_T(error))
            elif record.origin:
                if error:
                    imgui.text_wrapped(_T(error))
                elif current != record.source_text and current != record.applied_after:
                    imgui.text_colored(get_theme().palette.warning, _T("The original draft has changed"))
                    imgui.text(_T("Current original draft"))
                    self._text("current", current, 90)
                    imgui.text(_T("Original selected text"))
                    start, end = record.selection or (0, len(record.source_text))
                    self._text("source", record.source_text[start:end], 60)
                    self._action(record, "append", "Append to original input", expected=current)
                    self._action(record, "replace_all", "Replace text and preserve resource mentions", expected=current)
                elif record.applied_after is not None and current == record.applied_after:
                    self._action(record, "undo", "Undo result application")
                elif current is not None:
                    self._action(record, "replace", "Replace original selection", expected=current)
                    self._action(record, "append", "Append to original input", expected=current)
            if self._button("copy", "Copy result"):
                imgui.set_clipboard_text(readable_result_text(record))
            if not record.origin.get("reference_contract"):
                self._action(record, "save_prompt", "Save as prompt card")
            self._action(record, "new_draft", "Open as a new draft")
            if record.origin and record.selection:
                self._action(record, "rewrite", "Rewrite")
                self._action(record, "translate", "Translate")
            if not record.origin.get("reference_contract"):
                imgui.text(_T("Send text to"))
                for destination, label in (("genesis", "Agent Mode draft"), ("image", "Image prompt"),
                                           ("video", "Video prompt"), ("model", "Model prompt")):
                    self._action(record, "send_text", label, destination=destination)
        if record.assets:
            imgui.separator()
            kinds = tuple(dict.fromkeys(asset.get("media_kind", "") for asset in record.assets))
            labels = {"image": "Image", "video": "Video", "audio": "Audio", "model": "Model"}
            imgui.text_wrapped(_T("Assets") + " · " + str(len(record.assets)) + " · " + ", ".join(_T(labels.get(kind, kind)) for kind in kinds))
            self._action(record, "place", "Place results in scene")
            imgui.text(_T("Send as references"))
            for destination, label in (("genesis", "Agent Mode draft"), ("image", "Image generation"),
                                       ("video", "Video generation"), ("model", "Model generation")):
                self._action(record, "send_reference", label, destination=destination)
            choices = self.workspace.reference_choices
            if choices and choices[0] == record.id:
                imgui.separator()
                imgui.text(_T("Choose a reference area"))
                for field, label in choices[3]:
                    self._action(record, "send_reference", label, destination=choices[1],
                                 expected_model=choices[2], field=field)
        if record.assets or (record.text and record.references_valid):
            self._action(record, "continue", "Continue processing")

    def draw(self):
        self.window_rect = None
        self.control_rects.clear()
        if not self.visible:
            return
        unit = self.unit
        safe = get_viewport_safe_rect(self.app.screen_width, self.app.screen_height, self.app.screen_scale, area_origin=True)
        # Clear of the card row's buttons, so its Results button closes the window again.
        safe = above_rect(safe, self.app.action_cards.control_row_rect, gap=8 * unit, min_height=320 * unit)
        width, height = min(540 * unit, safe.width - 16 * unit), min(660 * unit, safe.height - 16 * unit)
        x, y = safe.x_min + (safe.width - width) / 2, safe.y_min + (safe.height - height) / 2
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        scope = push_shell_window()
        flags = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
                 | imgui.WindowFlags.NO_COLLAPSE | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_BACKGROUND)
        try:
            shown, _ = imgui.begin("###InfHeartCardResults", False, flags)
            try:
                self.window_rect = (x, y, width, height)
                draw_framed_surface(imgui.get_window_draw_list(), (x, y), (x + width, y + height), unit=unit, theme=get_theme())
                overlay = getattr(self.app, "overlay_manager", None)
                if overlay:
                    overlay.register_current_window(level=OverlayLevel.FLOATING, owner="cards:results")
                if shown:
                    # The asset bench's header coordinates (unit 1), whatever the body's unit.
                    header = draw_panel_header(self.app.font_manager, self._header_state, "CardResultsHeader",
                                               "Action details" if self.offer else "Card results",
                                               "material_symbols/task_alt")
                    self.control_rects["close"] = (imgui.get_item_rect_min(), imgui.get_item_rect_max())
                    if header.closed:
                        self.close()
                    imgui.separator()
                    self._content()
            finally:
                imgui.end()
        finally:
            scope.pop()
