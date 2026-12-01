"""Explicit result inspection and undoable scene placement, outside draw."""
from __future__ import annotations


def show_result(app, payload):
    if payload.task_id:
        panel = app.history_panel
        item = panel._history.find_by_task_id(payload.task_id)
        if item is None:
            raise ValueError("The activity target is no longer available")
        app.set_scene_mode(False)
        panel._content_view, panel._active_tab = "history", None
        panel.reveal()
        panel._viewer.selected_indices = {item.index}
        panel._viewer._detail_item = item
        panel._viewer._detail_popup_requested = True
        return True
    from ..image_edit.entry_points import open_history_document
    open_history_document(payload.path, "", app)
    return True


def place_result(app, payload, done, *, alive):
    """Freeze the destination of the click; never replace an existing object."""
    context = app.context
    window, area, region, scene = context.window, context.area, context.region, context.scene
    mouse = (region.x + region.width // 2, region.y + region.height // 2)
    def place(live, prepared=payload):
        if not alive():
            done(False, "Card execution was cancelled")
            return
        try:
            if (app.context.window != window or app.context.area != area or app.context.region != region
                    or app.context.scene != scene):
                raise ValueError("The destination space changed. Place the result again.")
            import bpy
            with bpy.context.temp_override(window=window, area=area, region=region):
                status = bpy.ops.bas.drop_asset("EXEC_DEFAULT", True,
                    payload_json=prepared.to_bytes().decode("utf-8"), mouse_position=mouse, target_name="")
            done("FINISHED" in status, "" if "FINISHED" in status else "Asset drop failed")
        except Exception as error:
            done(False, str(error))
    if payload.media_kind == "video":
        from ...utils.asset_video_preview import prepare_video_payloads_async
        prepare_video_payloads_async(app, payload, place, valid=alive, on_error=lambda error: done(False, str(error)))
    else:
        place(context)
