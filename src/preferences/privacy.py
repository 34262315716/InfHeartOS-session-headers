import bpy

from .. import logger
from ..network import format_network_error
from ..utils import get_pref, get_addon_version_str
from ..utils.async_request import PostRequestThread
from ..utils.device_info import get_all_devices
from ..utils.memory_info import format_memory_info
from ..i18n import PROP_TCTX, _T


def get_system_info():
    import platform
    try:
        os_string = f"{platform.system()};{platform.version()};{platform.machine()}"
    except Exception as e:
        os_string = "unknown"
        logger.error(e)
    return os_string


def collect_info() -> bool:
    """Send the device statistics; returns whether a request was started.

    ``/v1/sys/device-statistics`` needs the signed session (``-4000``
    otherwise), so nothing goes out before a Tripo key is in place. The account
    queues a call after ``apply_tripo_login`` / ``restore_tripo_session``; the
    privacy preferences call it again when the user opts in.
    """
    pref = get_pref()
    if pref.init_privacy and pref.collect_version_data:
        from ..studio.account import Account
        url = ""
        try:
            account = Account.get_instance()
            url = f"{account.base_url}/v1/sys/device-statistics"

            credential = account.backend_credential
            if not credential:
                logger.info("device statistics wait for a signed session")
                return False

            payload = {
                "blenderVersion": bpy.app.version_string,
                "addonVersionString": get_addon_version_str(),
                **get_all_devices(),
                "memory": format_memory_info(),
                "os": get_system_info()
            }

            def on_request_finished(result, error):
                if result:
                    logger.info("send collect_info finished")
                if error:
                    logger.error(
                        "send collect_info failed: %s",
                        format_network_error(error, url=url),
                    )

            PostRequestThread(url, on_request_finished, credential.headers(), payload, auth=credential.auth).start()
            return True
        except Exception as e:
            logger.error("send collect_info failed: %s", format_network_error(e, url=url))
    return False


def _collect_info_update(_self: "Privacy", _context: bpy.types.Context) -> None:
    """Run collection from an RNA update callback without returning its status."""
    collect_info()


def privacy_tips_popup():
    """当没有初始化隐私设置时弹出窗口进行设置"""
    pref = get_pref()
    if not pref.init_privacy:
        bpy.ops.bas.privacy_tips("INVOKE_DEFAULT")


class Privacy:
    init_privacy: bpy.props.BoolProperty(default=False, update=_collect_info_update,
                                         name="Privacy settings have been initialized", translation_context=PROP_TCTX)
    collect_version_data: bpy.props.BoolProperty(
        default=True, name="Version Data",
        update=_collect_info_update,
        description="Check this box and we will collect your plugin version, Blender version, and hardware information", translation_context=PROP_TCTX)
    save_generated_images_to_cloud: bpy.props.BoolProperty(
        default=True,
        name="Save images generated in stable mode to the cloud",
        description="We retain a copy of the generated image in the cloud to prevent file loss.", translation_context=PROP_TCTX)

    def draw_privacy(self, layout: bpy.types.UILayout) -> None:
        # Reached by name from the preferences page tabs ("PRIVACY" -> draw_privacy).
        column = layout.column()
        column.prop(self, "collect_version_data")
        column.label(text=_T("Check this box and we will collect your plugin version, Blender version, and hardware information"),
                     translate=False)
        column.label(text=_T("to better serve you"), translate=False)
        if bpy.app.version >= (4, 2, 0):
            column.separator(type="LINE")
        else:
            column.separator()
        column.separator()
        column.label(text=_T("You can also change this setting later in Preferences"), translate=False)
