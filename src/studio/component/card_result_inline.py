"""Shared result actions and in-place comparison beside each exact source."""
from __future__ import annotations

from slimgui import imgui
from ...i18n import _T
from ..cards.continuity import readable_result_text
from ..gui.app.style_scopes import push_text_input
from ..gui.scene_surfaces import scene_button
from ..gui.tooltip import request_item_tooltip
from ..gui.task_status_text import task_state_text
from .. import task_status


def result_delivery_state(workspace, record):
    current, error = workspace.result_preview(record.id)
    if record.status in {"prepared", "queued", "running"}:
        return "pending", current, error
    # Non-text results have real destinations without an input draft.
    if record.assets:
        return "assets", current, ""
    if record.kind == "objects":
        return "objects", current, ""
    if record.kind == "configuration":
        return "configuration", current, ""
    if not record.references_valid or not record.text:
        return "error", current, error
    if record.applied_after is not None and current == record.applied_after:
        return "applied", current, ""
    if record.origin.get("kind") == "conversation" or not record.origin:
        return "readonly", current, error if record.applied_origin else ""
    if error:
        return "missing", current, error
    if record.text and record.origin and current != record.source_text:
        return "conflict", current, ""
    return "ready", current, ""


def result_primary_action(workspace, record):
    state, current, error = result_delivery_state(workspace, record)
    actions = {
        "assets": ("continue", "Continue processing", "generation/start"),
        "objects": ("locate_objects", "Select result objects", "context_menu/edit"),
        "applied": ("undo", "Undo result application", "history/refresh"),
        "readonly": ("new_draft", "Open as a new draft", "context_menu/edit"),
        "ready": ("replace", "Return to original input", "context_menu/edit"),
        "conflict": ("compare", "Compare result", "context_menu/edit"),
    }
    if state == "pending" and record.action:
        # A running Rewrite or Translate can be stopped; its conversation opens from More.
        action = ("stop", "Stop", "")
    elif state == "applied" and record.action:
        # The reply went in by itself: nothing was "returned", so plain Undo.
        action = ("undo", "Undo", "history/refresh")
    elif state == "assets" and record.origin.get("image_edit_handle"):
        action = ("review_image_edit", "Review subject candidate", "tools/image/edit_text")
    elif state == "configuration":
        action = (("apply_configuration", "Apply configuration again", "generation/start")
                  if record.configuration.get("undone") else
                  ("undo_configuration", "Undo configuration application", "history/refresh"))
    elif state == "pending" and record.session_id:
        action = ("open_session", "Open task conversation", "context_menu/edit")
    else:
        action = actions.get(state, ("compare", "View result", "prompt/light"))
    if action[0] in {"replace", "new_draft"} and not record.text:
        action = ("compare", "View result", "prompt/light")
    return action, current, error


def result_row_slots(available, unit=1.):
    """Three controls remain on one row down to icon-only narrow layouts."""
    available = max(1., available)
    gap = min(6 * unit, available / 12)
    side = min(30 * unit, max(.1, (available - 2 * gap) / 3))
    return max(.1, available - 2 * side - 2 * gap), side, gap


def _toggle_compare(workspace, record):
    expanded = workspace._inline_result_expanded
    if record.id in expanded:
        expanded.remove(record.id)
    else:
        expanded.add(record.id)
    workspace._result_ui_revision += 1
    workspace._redraw()


def _remember_rect(workspace, record, key):
    workspace._inline_result_rects[(record.id, key)] = (
        tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))


def _action(workspace, record, action, title, *, unit, icon="context_menu/edit", **options):
    width = max(1., imgui.get_content_region_avail()[0])
    label = _T(title) if imgui.calc_text_size(_T(title))[0] + 46 * unit < width else ""
    if scene_button("##InlineResultAction:" + action + str(options.get("destination", ""))
                    + str(options.get("field", "")), label, icon=icon, size=(width, 30 * unit), unit=unit):
        workspace.enqueue_result(action, record.id, **options)
    _remember_rect(workspace, record, action)
    if imgui.is_item_hovered():
        request_item_tooltip(_T(title))


def _text(record, key, label, text, unit, height=70):
    imgui.text_disabled(_T(label))
    scope = push_text_input()
    try:
        imgui.input_text_multiline("##InlineResultText:" + key,
            readable_result_text(record, text), (max(1., imgui.get_content_region_avail()[0]), height * unit),
            imgui.InputTextFlags.READ_ONLY)
    finally:
        scope.pop()


def _draw_comparison(workspace, record, unit):
    current, error = workspace.result_preview(record.id)
    if record.error or (record.text and error):
        imgui.text_wrapped(_T(record.error or error))
    if record.text:
        start, end = record.selection or (0, len(record.source_text))
        if record.source_text:
            _text(record, "selected", "Original selected text", record.source_text[start:end], unit)
        writable = record.origin.get("kind") in {"genesis", "generation"}
        if current is not None:
            _text(record, "current", "Current original draft", current, unit)
        _text(record, "output", "Result", record.text, unit, 100)
        if record.status in {"complete", "error"} and record.references_valid:
            if writable and current is not None and not error:
                _action(workspace, record, "append", "Append to original input", unit=unit, expected=current)
                _action(workspace, record, "replace_all", "Replace text and preserve resource mentions",
                        unit=unit, expected=current)
            elif not writable:
                imgui.text_wrapped(_T("Conversation text is read-only; results open in a new draft"))
                _action(workspace, record, "new_draft", "Open as a new draft", unit=unit)
    if record.status not in {"complete", "error"}:
        return
    if record.assets:
        if record.origin.get("image_edit_handle"):
            _action(workspace, record, "continue", "Continue processing", unit=unit, icon="generation/start")
        imgui.text_disabled(_T("Assets") + " · " + str(len(record.assets)))
        _action(workspace, record, "place", "Place results in scene", unit=unit)
        for destination, title in (("genesis", "Agent Mode draft"), ("image", "Image generation"),
                                   ("video", "Video generation"), ("model", "Model generation")):
            _action(workspace, record, "send_reference", title, unit=unit, destination=destination)
        choices = workspace.reference_choices
        if choices and choices[0] == record.id:
            imgui.text_wrapped(_T("Choose a reference area"))
            for field, title in choices[3]:
                _action(workspace, record, "send_reference", title, unit=unit,
                        destination=choices[1], expected_model=choices[2], field=field)
    if record.kind == "objects":
        imgui.text_disabled(_T("Scene objects") + " · " + str(len(record.objects)))
        _action(workspace, record, "locate_objects", "Select result objects", unit=unit)
    if record.kind == "configuration":
        imgui.text_wrapped(str(record.configuration.get("preset", {}).get("model_name", "")))
        _action(workspace, record, "save_configuration", "Save as configuration card", unit=unit)


def draw_record_result_actions(app, workspace, record, *, compact=False, acknowledge=True):
    """Use for conversation, source input, generation task and media result rows."""
    state, _current, _error = result_delivery_state(workspace, record)
    labels = {"prepared": "Draft ready", "queued": task_status.QUEUED, "running": task_status.WORKING,
              "error": task_status.FAILED, "cancelled": task_status.CANCELLED}
    if record.action and record.status in {"queued", "running"}:
        labels.update(queued="Rewriting…" if record.action == "rewrite" else "Translating…")
        labels.update(running=labels["queued"])
    label = (("Replaced" if record.action else "Applied to draft") if state == "applied"
             else labels.get(record.status, "Card result"))
    imgui.text_disabled(task_state_text(label))
    if acknowledge and imgui.is_item_visible():
        notice = getattr(workspace, "notice_result_visible", None)
        if callable(notice):
            notice(record)
    if record.error and imgui.is_item_hovered():
        request_item_tooltip(_T(record.error))
    unit = max(.65, imgui.get_font_size() / 20.)
    available = max(1., imgui.get_content_region_avail()[0])
    primary_width, side, gap = result_row_slots(available, unit)
    (action, title, icon), current, error = result_primary_action(workspace, record)
    translated = _T(title)
    show_label = imgui.calc_text_size(translated)[0] + 46 * unit < primary_width
    if scene_button("##ResultPrimary:" + record.id, translated if show_label else "", icon=icon,
                    symbol="stop" if action == "stop" else "", size=(primary_width, side), unit=unit):
        if action == "compare":
            _toggle_compare(workspace, record)
        else:
            workspace.enqueue_result(action, record.id, expected=current)
    _remember_rect(workspace, record, "primary")
    if imgui.is_item_hovered():
        request_item_tooltip(_T(error or title))
    imgui.same_line(0, gap)
    if scene_button("##ResultCompare:" + record.id, icon="context_menu/edit" if record.text else "prompt/light",
                    size=(side, side), unit=unit):
        _toggle_compare(workspace, record)
    _remember_rect(workspace, record, "compare")
    if imgui.is_item_hovered():
        request_item_tooltip(_T("Compare result" if record.text else "View result"))
    imgui.same_line(0, gap)
    if scene_button("##ResultMore:" + record.id, symbol="more", size=(side, side), unit=unit):
        imgui.open_popup("##ResultMorePopup:" + record.id)
    _remember_rect(workspace, record, "more")
    if imgui.is_item_hovered():
        request_item_tooltip(_T("More actions"))
    if imgui.begin_popup("##ResultMorePopup:" + record.id):
        try:
            if record.text and record.status in {"complete", "error"}:
                for operation, caption in (("rewrite", "Rewrite"), ("translate", "Translate"),
                                           ("new_draft", "Open as a new draft"), ("save_prompt", "Save as prompt card")):
                    allowed = record.references_valid and (operation != "save_prompt" or not record.origin.get("reference_contract"))
                    if imgui.menu_item(_T(caption), enabled=allowed)[0]:
                        workspace.enqueue_result(operation, record.id)
                if imgui.menu_item(_T("Copy result"))[0]:
                    imgui.set_clipboard_text(readable_result_text(record))
            if record.assets and record.status in {"complete", "error"} and imgui.menu_item(_T("Place results in scene"))[0]:
                workspace.enqueue_result("place", record.id)
            if record.kind == "configuration" and imgui.menu_item(_T("Save as configuration card"))[0]:
                workspace.enqueue_result("save_configuration", record.id)
            if record.action and record.session_id and imgui.menu_item(_T("Open task conversation"))[0]:
                workspace.enqueue_result("open_session", record.id)
            if record.card_id and imgui.menu_item(_T("Card details"))[0]:
                workspace.enqueue_result("card_details", record.id)
            if imgui.menu_item(_T("Card results"))[0]:
                workspace.open_results(record.id)
        finally:
            imgui.end_popup()
    if record.id in workspace._inline_result_expanded:
        _draw_comparison(workspace, record, unit)


def draw_message_results(app, workspace, session_id, message_id):
    records = workspace.message_results(session_id, message_id)
    for record in records[:2]:
        imgui.push_id("result:" + record.id)
        try:
            draw_record_result_actions(app, workspace, record)
        finally:
            imgui.pop_id()


def draw_origin_result_notice(app, workspace, origin):
    records = workspace.origin_results(origin)
    if records:
        imgui.push_id("origin-result:" + records[0].id)
        try:
            draw_record_result_actions(app, workspace, records[0], compact=True)
        finally:
            imgui.pop_id()
