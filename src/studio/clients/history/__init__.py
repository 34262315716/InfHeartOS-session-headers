from .history import StudioHistory, StudioHistoryItem, GenerationType
from .model_cover import schedule_material_result_cover
import bpy


@bpy.app.handlers.persistent
def _history_save_pre(*_args):
    history = StudioHistory._INSTANCE
    if history is not None:
        if not history._storage_ready and not history._storage_error:
            history.restore_history()
        history.flush_history()


@bpy.app.handlers.persistent
def _history_load_pre(*_args):
    history = StudioHistory._INSTANCE
    if history is not None:
        history.reset_document()

__all__ = [
    "StudioHistory",
    "StudioHistoryItem",
    "GenerationType",
]


def register():
    history = StudioHistory.get_instance()
    history.schedule_restore()
    history.result_ready_callback = schedule_material_result_cover
    history.bind_task_status_callback()
    for callbacks, callback in ((bpy.app.handlers.save_pre, _history_save_pre), (bpy.app.handlers.load_pre, _history_load_pre)):
        if callback not in callbacks:
            callbacks.append(callback)


def unregister():
    history = StudioHistory._INSTANCE
    if history is not None:
        history.cancel_pending_restore()
        history.flush_history()
        history.unbind_task_status_callback()
        history.result_ready_callback = None
    for callbacks, callback in ((bpy.app.handlers.save_pre, _history_save_pre), (bpy.app.handlers.load_pre, _history_load_pre)):
        while callback in callbacks:
            callbacks.remove(callback)
