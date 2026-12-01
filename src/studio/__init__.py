import sys

import bpy
from bpy.app.handlers import persistent

from ..logger import logger

modules = [
    "audio",
    "gui",
    "ops",
    "autosave",
    "ime",
    "account",
    "clients",
    "agent",
]

reg, unreg = bpy.utils.register_submodule_factory(__package__, modules)


@persistent
def _generation_state_load_post(_filepath=None, _dummy=None):
    """Reload the global generation store after Blender opens a new file."""
    try:
        from .core.generation_state import GenerationStateStore

        store = GenerationStateStore.get_instance()
        # Opening a file does not necessarily invoke save_pre for an
        # unsaved scene; preserve any debounced edits before re-reading disk.
        store.flush(force=True)
        store.reset_runtime()
        store.load()
        from .panels.app import AIStudio

        for app in AIStudio.list_apps():
            app.generation_state_store = store
    except Exception as exc:
        # File-load recovery must not prevent Blender from completing the load.
        logger.warning(f"Generation state load_post recovery failed: {exc}")


@persistent
def _generation_state_save_pre(_dummy=None):
    """Flush pending global input changes before Blender replaces the scene."""
    try:
        from .core.generation_state import GenerationStateStore

        GenerationStateStore.get_instance().flush(force=True)
    except Exception as exc:
        logger.warning(f"Generation state save_pre flush failed: {exc}")


def register():
    reg()
    from .spaces.store import register_store_lifecycle
    register_store_lifecycle()
    from ..utils.asset_video_preview import register_video_preview_lifecycle

    register_video_preview_lifecycle()
    if _generation_state_load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_generation_state_load_post)
    from .gui.generation_proxies import register_handlers as register_placeholder_objects

    register_placeholder_objects()
    if _generation_state_save_pre not in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.append(_generation_state_save_pre)


def unregister():
    from .spaces.store import unregister_store_lifecycle
    unregister_store_lifecycle()
    from .agent.runtime.service import AgentService
    from .agent.scheduled import ScheduledMessageService
    from .assets.service import AssetLibraryService
    from ..utils.asset_video_preview import unregister_video_preview_lifecycle

    unregister_video_preview_lifecycle()

    # Stop scheduled callbacks before shutting down AgentService.  Otherwise a
    # callback in the unload window could lazily construct a fresh AgentService.
    reverse = sys.modules.get(f"{__package__}.model_services.reverse")
    if reverse is not None:
        reverse.shutdown()
    ScheduledMessageService.shutdown_instance()
    AgentService.shutdown_instance()
    AssetLibraryService.shutdown_instance()
    # A cold disable has no navigation cache. Importing the component here
    # would recreate already-unregistered utils and orphan it when src unloads.
    navigation = sys.modules.get(f"{__package__}.component.board_navigation")
    if navigation is not None:
        navigation.unregister_board_navigation_cache()
    # Editor frames for the Agent's marks hold draw handlers on other editors.
    editor_marks = sys.modules.get(f"{__package__}.component.agent_editor_marks")
    if editor_marks is not None:
        editor_marks.EDITOR_MARKS.close()
    presence = sys.modules.get(f"{__package__}.agent.visibility.presence")
    if presence is not None:
        presence.PRESENCE.clear()
    proxies = sys.modules.get(f"{__package__}.gui.generation_proxies")
    if proxies is not None:
        proxies.unregister_handlers()
    while _generation_state_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_generation_state_load_post)
    while _generation_state_save_pre in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.remove(_generation_state_save_pre)
    try:
        from .core.generation_state import GenerationStateStore

        GenerationStateStore.get_instance().flush(force=True)
    except Exception as exc:
        logger.warning(f"Generation state unregister flush failed: {exc}")
    unreg()
    from .tasks import TaskManager

    TaskManager.shutdown_instance(wait=False)
    inbox = sys.modules.get(f"{__package__}.inbox.service")
    if inbox is not None:
        inbox.reset_inbox_service()
    milestones = sys.modules.get(f"{__package__}.inbox.milestones")
    if milestones is not None:
        milestones.reset_generation_owners()
