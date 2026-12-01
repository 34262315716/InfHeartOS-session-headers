"""安装 Agent Computer Use 依赖(cua-driver)的操作符。

下载体积较大, 采用 modal + 后台线程异步安装, 不阻塞 UI;
按 ESC 可解除等待光标, 安装继续在后台进行。
"""
import bpy

from ..i18n import _T
from ..i18n.translations.zh_HANS import OPS_TCTX
from ..studio.agent.mcp.errors import format_message
from ..utils.computer_use_deps import (
    CUA_DRIVER_PIP_PACKAGE,
    get_cua_component_manager,
)
from ..utils.ime_event import is_ime_event


def _op(msg) -> str:
    if isinstance(msg, str):
        return _T(msg, OPS_TCTX)
    return format_message(msg, lambda value: _T(value, OPS_TCTX))


class InstallCuaDriver(bpy.types.Operator):
    bl_idname = "bas.install_cua_driver"
    bl_label = "Install Computer Use Driver"
    bl_description = (
        "Install cua-driver via pip (about 25-40 MB download) to enable "
        "agent computer use: screenshot, mouse and keyboard control"
    )
    bl_options = {"INTERNAL"}
    bl_translation_context = OPS_TCTX

    _timer = None
    _manager = None
    _cursor_set = False

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        self._manager = get_cua_component_manager()
        if not self._manager.install_async():
            state = self._manager.snapshot()
            self.report(
                {"INFO"},
                _op(state["detail"] or "cua-driver installation already in progress"),
            )
            return {"CANCELLED"}
        self._timer = context.window_manager.event_timer_add(
            0.5,
            window=context.window,
        )
        context.window_manager.modal_handler_add(self)
        if context.window is not None:
            context.window.cursor_modal_set("WAIT")
            self._cursor_set = True
        self.report(
            {"INFO"},
            _op("Installing cua-driver (about 25-40 MB download)…"),
        )
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if is_ime_event(event):
            # 输入法内部事件没有公开的 Event.type, 读取会刷 RNA 警告
            return {"PASS_THROUGH"}
        if event.type == "ESC":
            # ESC dismisses this legacy waiter. Real cancellation is available
            # in the shared runtime environment, which owns the installation job.
            self._finish_modal(context)
            self.report(
                {"INFO"},
                _op("Installation continues in the runtime environment, where it can be cancelled"),
            )
            return {"CANCELLED"}
        if event.type != "TIMER" or self._manager is None:
            return {"PASS_THROUGH"}
        state = self._manager.snapshot()
        if state["state"] in {"checking", "installing"}:
            return {"PASS_THROUGH"}
        self._finish_modal(context)
        if state["state"] in {"ready", "permissions", "restart_required"}:
            self.report(
                {"INFO"},
                _op(state["detail"]),
            )
            return {"FINISHED"}
        if state["detail"]:
            self.report({"INFO"} if state["state"] == "cancelled" else {"ERROR"}, _op(state["detail"]))
        else:
            self.report(
                {"ERROR"},
                _op("Install failed for %s, see system console")
                % CUA_DRIVER_PIP_PACKAGE,
            )
        return {"CANCELLED"}

    def cancel(self, context: bpy.types.Context) -> None:
        self._finish_modal(context)

    def _finish_modal(self, context: bpy.types.Context) -> None:
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        if self._cursor_set and context.window is not None:
            context.window.cursor_modal_restore()
            self._cursor_set = False


class CancelCuaDriverInstall(bpy.types.Operator):
    bl_idname = "bas.cancel_cua_driver_install"
    bl_label = "Cancel cua-driver Installation"
    bl_description = "Stop the active cua-driver download and installation"
    bl_options = {"INTERNAL"}
    bl_translation_context = OPS_TCTX

    def execute(self, _context):
        if not get_cua_component_manager().cancel():
            self.report({"INFO"}, _op("No cua-driver installation is running"))
            return {"CANCELLED"}
        self.report({"INFO"}, _op("Cancelling cua-driver installation…"))
        return {"FINISHED"}


classes = (InstallCuaDriver, CancelCuaDriverInstall)
