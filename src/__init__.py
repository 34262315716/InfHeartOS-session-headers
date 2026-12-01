import bpy

from .logger import logger, close_logger, start_file_logging
from .addon_identity import legacy_upgrade_pending
from .customization_bootstrap import include_legacy_migration

modules = [
    # 模块列表
    "i18n",
    "studio",
    "timer",
    "notification",
    "ui",
    "align_object",
    "ops",
    "color_grade",
    "chroma_key",
    "property",
    "preferences",
    "icons",
    "update",
    "online_update_addon",
    "utils",
    "transform_tool",
    "place_tool",
    "scatter_tool",
    "gizmo",
    "keymap",
]

reg, unreg = bpy.utils.register_submodule_factory(__package__, modules)


def register():
    # Root import already froze file evidence before service imports could
    # create defaults. Add legacy package evidence without re-reading files.
    include_legacy_migration(legacy_upgrade_pending())
    start_file_logging()
    try:
        reg()
        # Preferences exist only after all submodules register. Legacy fields
        # remain recovery data; the shared directory becomes the sole writer.
        from .studio.model_services.config import get_shared_config
        from .studio.model_services.migration import retry_model_service_migration
        from .utils import get_pref

        shared_config = get_shared_config()
        pref = get_pref()
        if not retry_model_service_migration(shared_config, pref.prompt_optimizer_base_url,
                pref.prompt_optimizer_api_key, pref.prompt_optimizer_model_id):
            logger.warning("Legacy model migration requires attention in Models & Services")
        from .utils.computer_use_deps import get_cua_component_manager

        get_cua_component_manager().refresh_async()
    except BaseException:
        close_logger()
        raise
    logger.debug(f"{__package__} registered")


def unregister():
    # Stop prompt-optimization workers before submodule teardown: modules
    # unregister in reverse order, so the Timer bridge stops before ``studio``
    # and a late worker result must never reach a stopped main-thread queue.
    try:
        try:
            from .studio.agent.runtime.service import AgentService
            from .studio.agent.scheduled import ScheduledMessageService

            ScheduledMessageService.shutdown_instance()
            AgentService.shutdown_instance()
        except Exception:
            logger.exception("agent component shutdown failed")
        try:
            from .utils.computer_use_deps import get_cua_component_manager

            get_cua_component_manager().close()
        except Exception:
            logger.exception("computer component shutdown failed")
        try:
            from .studio.prompt_optimizer.service import PromptOptimizationService

            PromptOptimizationService.shutdown_instance()
        except Exception:
            logger.exception("prompt optimizer shutdown failed")
        unreg()
        logger.debug(f"{__package__} unregistered")
    finally:
        # Studio hosts have shut down through ``unreg``. Process-local focus,
        # quiet owners and deduplication must not survive disable/re-enable;
        # saved audio choices are restored by preferences.register().
        try:
            from .studio.gui.feedback_policy import reset as reset_feedback

            reset_feedback()
        except Exception:
            logger.exception("feedback policy shutdown failed")
        finally:
            close_logger()
