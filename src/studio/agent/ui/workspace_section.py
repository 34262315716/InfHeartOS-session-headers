"""Agent 配置弹窗里的"编码工作区"行: 路径(保留尾部) + 绑定 / 更换 / 解绑 / 打开目录。

从 ``agent_panel.AgentPanel`` 拆出的区块对象 (与 ``MCPRuntimeSection`` 同一模式): 只
依赖 ``app`` (调度 / 提示) 与 ``service`` (绑定 / 解绑 / 运行状态), 画进调用方的
``SettingRows`` 卡片。目录选择器不能在绘制中直接弹出: ``open_picker`` 把它排进
Studio 的调度队列, 并在排队时冻结目标会话, 切换可见对话不会改变选中目录的归属。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from ...gui.tooltip import request_item_tooltip

from .approval_overlay import config_icon_button
from ...gui.components.setting_rows import SettingRows, row_button, row_button_width
from ...ops import FileCallbackRegistry
from ...panels.utils import open_dir
from ....i18n import _T
from ....logger import logger

if TYPE_CHECKING:
    from ..runtime.service import AgentService
    from ..sessions import Session
    from ...gui.app.app import AIStudio


class WorkspaceSection:
    """配置弹窗的编码工作区行; ``open_picker`` / ``bind`` 也是面板与 smoke 的入口。"""

    def __init__(self, app: "AIStudio", service: "AgentService") -> None:
        self.app = app
        self.service = service
        # 同一时间只排一个目录选择器; 排队期间再点绑定不会再排一个。
        self._picker_queued = False

    def draw(self, rows: SettingRows, session: "Session | None") -> None:
        """当前会话的编码工作区: 一行, 路径在右侧浅色显示(保留尾部), 操作按钮在行尾。"""
        label = _T("Coding Workspace")
        if session is None:
            rows.row("workspace", label, meta=_T("No workspace bound"),
                     tip=_T("Create or select a chat to bind a workspace."), info=True)
            return
        root = session.workspace_root
        running = self.service.is_running(session.id)
        if not root:
            bind = _T("Bind Directory")
            row = rows.row("workspace", label, controls=row_button_width(bind),
                           tip=_T("No workspace bound. Bind a plugin project directory to enable the coding tools."),
                           info=True)
            if row_button("##WorkspaceBind", bind, row.controls, enabled=not running):
                self.open_picker(session.id, "")
            if running and imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
                request_item_tooltip(_T("Stop the chat before changing the workspace"))
            return
        metrics = rows.metrics
        row = rows.row("workspace", label, meta=root, keep_meta_end=True,
                       controls=metrics.control * 3 + metrics.gap * 2, info=True,
                       tip=root + "\n" + _T("Coding tools can read, modify, and run commands inside "
                                            "this directory after your approval."))
        self._draw_bound_actions(session, root, running, row.controls[0], metrics.control, metrics.gap)

    def _draw_bound_actions(self, session: "Session", root: str, running: bool, origin: tuple[float, float],
                            side: float, gap: float) -> None:
        x, y = origin
        if config_icon_button("##WorkspaceOpen", "common/actions/open_folder", side, pos=(x, y)):
            open_dir(root)
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Open workspace folder"))
        if running:
            imgui.begin_disabled(True)
        if config_icon_button("##WorkspaceBind", "context_menu/edit", side, pos=(x + side + gap, y)):
            self.open_picker(session.id, root)
        if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
            request_item_tooltip(_T("Stop the chat before changing the workspace") if running else _T("Change"))
        if config_icon_button("##WorkspaceUnbind", "common/chrome/close", side, pos=(x + (side + gap) * 2, y)):
            self.service.unbind_session_workspace(session.id)
            self.app.push_info_message(_T("Workspace unbound"))
        if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
            request_item_tooltip(_T("Stop the chat before changing the workspace") if running else _T("Unbind"))
        if running:
            imgui.end_disabled()

    # ------------------------------------------------------------------ 目录选择器

    def open_picker(self, session_id: str, current_root: str) -> None:
        if self._picker_queued:
            return
        self._picker_queued = True
        # Changing the visible chat while the browser is open must not retarget
        # the selected directory to a different session.
        session_id, current_root = str(session_id), str(current_root or "")

        def open_picker(_context: bpy.types.Context | None) -> None:
            callback_id = ""
            try:
                if self.app.is_closed() or self.app.should_exit():
                    return
                callback_id = FileCallbackRegistry.register_callback(
                    lambda path: self.bind(session_id, path)
                )
                if not callback_id:
                    self.app.push_error_message(_T("The file picker is busy. Close it and try again."))
                    return
                options = {"callback_id": callback_id}
                if current_root:
                    options["directory"] = current_root
                result = bpy.ops.bas.directory_selector("INVOKE_DEFAULT", **options)
                if not result.intersection({"RUNNING_MODAL", "FINISHED"}):
                    FileCallbackRegistry.unregister_callback(callback_id)
                    self.app.push_error_message(_T("Could not open the directory picker"))
            except Exception as exc:
                FileCallbackRegistry.unregister_callback(callback_id)
                logger.exception("Coding workspace directory picker failed")
                self.app.push_error_message(_T("Could not open the directory picker") + ": " + str(exc))
            finally:
                self._picker_queued = False

        self.app.schedule_action(open_picker)

    def bind(self, session_id: str, path: str | None) -> None:
        raw = str(path or "").strip()
        if not raw:
            return
        try:
            bound = self.service.bind_session_workspace(session_id, raw)
        except (ValueError, OSError) as exc:
            self.app.push_error_message(str(exc))
            return
        self.app.push_info_message(
            _T("Workspace bound: {path}").format(path=bound)
        )


__all__ = ["WorkspaceSection"]
