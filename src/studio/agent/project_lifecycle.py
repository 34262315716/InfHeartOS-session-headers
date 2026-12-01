"""Blender-owned file events, active even while the Studio panels are closed."""
from __future__ import annotations

import bpy
from collections.abc import Callable
from uuid import uuid4
from bpy.app.handlers import persistent

from ..approvals import ApprovalCenter
from ..spaces.store import read_document, write_document
from . import project_context, project_resume, run_timeline
from .call_journal import journal_for, note_file_loaded
from .config import default_data_dir
from .memory.blend_store import refresh_project_memory_cache
from .tools.main_thread import MainThreadRunner

_initialized = False


def _initialize_file() -> float | None:
    """Registration may run with bpy.data restricted by Blender add-on loading."""
    global _initialized
    if _initialized:
        return None
    try:
        document = read_document(create=True)
        project_context.set_file(str(document["document_id"]), str(bpy.data.filepath))
    except (AttributeError, RuntimeError):
        return .1
    refresh_project_memory_cache()
    _initialized = True
    return None


@persistent
def _load_pre(*_args: str) -> None:
    project_context.begin_file_load()
    # Only existing services subscribe, e.g. to pause the runs of the file being closed.
    for listener in tuple(project_context.file_load_listeners):
        listener()


@persistent
def _load_post(*_args: str) -> None:
    global _initialized
    # Scene changes made before this load are gone unless they were saved (see call_journal).
    note_file_loaded()
    document = read_document(create=True)
    if not bpy.data.filepath:
        # Startup templates may contain their author's saved map identity.
        document["document_id"] = str(uuid4())
        write_document(document)
    project_context.set_file(str(document["document_id"]), str(bpy.data.filepath))
    refresh_project_memory_cache()
    _initialized = True
    project_resume.after_file_load()


@persistent
def _undo_redo_post(*_args: str) -> None:
    # 全局撤销会连带回退 Text datablock; 缓存跟着真源走。
    refresh_project_memory_cache()


@persistent
def _save_pre(*_args: str) -> None:
    # Creating metadata before save preserves identity if the Studio was never
    # opened. A newly loaded startup template receives its identity below.
    read_document(create=True)


@persistent
def _save_post(*_args: str) -> None:
    project_id, path = project_context.snapshot()[1], str(bpy.data.filepath)
    project_context.set_file(project_id, path)
    # A save point: Agent scene changes made before it are in the file.
    journal_for(default_data_dir()).saved(project_id)
    # Only existing services subscribe; saving never starts Agent/MCP services.
    for listener in tuple(project_context.path_saved_listeners):
        listener(project_id, path)


def register() -> None:
    global _initialized
    _initialized = False
    MainThreadRunner.context_guard_factory = project_context.capture_guard
    # Runs measure their Blender main-thread and approval waits; see run_timeline.
    MainThreadRunner.timing_observer = run_timeline.main_thread_timing
    ApprovalCenter.wait_observer = run_timeline.approval_timing
    for handlers, callback in _handler_bindings():
        if callback not in handlers:
            handlers.append(callback)
    if not bpy.app.timers.is_registered(_initialize_file):
        bpy.app.timers.register(_initialize_file, first_interval=.0, persistent=True)


def unregister() -> None:
    global _initialized
    _initialized = False
    if bpy.app.timers.is_registered(_initialize_file):
        bpy.app.timers.unregister(_initialize_file)
    for handlers, callback in _handler_bindings():
        if callback in handlers:
            handlers.remove(callback)
    project_context.begin_file_load()
    MainThreadRunner.context_guard_factory = None
    MainThreadRunner.timing_observer = None
    ApprovalCenter.wait_observer = None


def _handler_bindings() -> tuple[tuple[list, Callable[..., None]], ...]:
    return (
        (bpy.app.handlers.load_pre, _load_pre),
        (bpy.app.handlers.load_post, _load_post),
        (bpy.app.handlers.save_pre, _save_pre),
        (bpy.app.handlers.save_post, _save_post),
        (bpy.app.handlers.undo_post, _undo_redo_post),
        (bpy.app.handlers.redo_post, _undo_redo_post),
    )
