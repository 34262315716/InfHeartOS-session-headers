"""未绑定工作区时的主动绑定网关(workspace_bind 审批票据)。

与 :class:`studio.agent.coding_approval.CodingApprovalManager` 同模式:
router 在分发依赖工作区的编码工具(FileTools/ShellTools)前调用
``ensure``; 会话未绑定工作区时向共享 :class:`ApprovalCenter` 提交一张
``workspace_bind`` 票据并阻塞等待, Studio 的 imgui 弹层渲染专属卡片让
用户当场选择目录。用户选定后经注入的 bind 回调落地绑定(子 agent 折叠到
权限根会话, 与 coding_approval.permission_session_id 一致), 原工具调用
透明继续; 拒绝/超时/取消返回面向模型的区分文案。

每 run 拒绝记忆: 用户拒绝后, 同一 run 内后续调用不再弹窗、直接返回拒绝
文案; AgentService 在每次 run 启动处(_start_session_turn)调用 ``reset``
清除标记。

不依赖 bpy; ``ensure`` 返回 None 表示可继续, 返回 str 为工具错误文案。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable
from uuid import uuid4

from ..approvals import (
    APPROVAL_KIND_WORKSPACE_BIND,
    SCOPE_ONCE,
    ApprovalCenter,
)
from .coding_approval import permission_session_id

#: 绑定卡片的最长等待; 传入的工具 timeout 与其取 min 后生效。
DEFAULT_WORKSPACE_BIND_TIMEOUT_SECONDS = 180.0
#: 目录选择对话框需要操作时间, 等待时长不低于该下限。
MIN_WORKSPACE_BIND_TIMEOUT_SECONDS = 30.0

_DECLINED_MESSAGE = (
    "The user declined to bind a workspace directory for this session. "
    "Do not retry this tool call automatically; if a workspace is still "
    "needed, ask the user to bind a plugin project directory manually "
    "(Agent panel -> Coding Workspace)."
)
_TIMED_OUT_MESSAGE = (
    "The workspace binding request timed out before the user picked a "
    "directory. You may retry the tool call to show the request again."
)
_CANCELLED_MESSAGE = "Agent tool call was cancelled"
_INVALID_DIRECTORY_MESSAGE = (
    "The directory picked by the user could not be bound as the workspace: "
    "{reason}. You may retry the tool call so the user can pick another "
    "directory."
)


@dataclass(frozen=True)
class WorkspaceBindDetails:
    """workspace_bind 审批卡片的 payload。"""

    tool_name: str
    session_title: str


class WorkspaceBindGate:
    """依赖工作区的编码工具在分发前经过的绑定网关。

    resolve_workspace/bind_workspace 由 AgentService 注入:
    前者为 ``_resolve_workspace``(含子 agent 回退根会话), 后者为
    ``bind_session_workspace``(校验目录并随会话持久化, 无效抛 ValueError)。
    """

    def __init__(
        self,
        resolve_workspace: Callable[[object], object],
        bind_workspace: Callable[[str, str], str],
        presenter: Callable[[str], None] | None = None,
        center: ApprovalCenter | None = None,
    ) -> None:
        self._resolve_workspace = resolve_workspace
        self._bind_workspace = bind_workspace
        if center is not None:
            self._center = center
        elif presenter is not None:
            # 测试注入: 私有队列 + presenter 回调, 与共享 UI 队列隔离。
            self._center = ApprovalCenter(presenter)
        else:
            self._center = ApprovalCenter.get_instance()
        self._declined_lock = threading.Lock()
        self._declined_sessions: set[str] = set()

    # ------------------------------------------------------------------
    # run 生命周期(AgentService 在每次 run 启动处调用)
    def reset(self, session_id: str) -> None:
        """清除会话的拒绝记忆; 新 run 内首个工具调用重新弹窗。"""

        with self._declined_lock:
            self._declined_sessions.discard(str(session_id))

    def _is_declined(self, identity: str) -> bool:
        with self._declined_lock:
            return identity in self._declined_sessions

    def _remember_declined(self, identity: str) -> None:
        with self._declined_lock:
            self._declined_sessions.add(identity)

    def is_bound(self, session: object) -> bool:
        """会话(或其根会话)已绑定工作区, ``ensure`` 不会弹卡。"""

        return self._resolve_workspace(session) is not None

    # ------------------------------------------------------------------
    # router 分发入口
    def ensure(
        self,
        session: object,
        tool_name: str,
        cancel: threading.Event,
        timeout: float | None = None,
    ) -> str | None:
        """确保会话已绑定工作区; None=可继续, str=面向模型的错误文案。

        未绑定时提交 workspace_bind 票据并阻塞等待用户选择目录; 选定后
        绑定到权限根会话(子 agent 与根会话共享绑定)并返回 None。
        """

        if self._resolve_workspace(session) is not None:
            return None
        identity = permission_session_id(session)
        if self._is_declined(identity):
            return _DECLINED_MESSAGE
        if cancel.is_set():
            return _CANCELLED_MESSAGE

        wait = DEFAULT_WORKSPACE_BIND_TIMEOUT_SECONDS
        if timeout is not None:
            wait = min(wait, float(timeout))
        wait = max(wait, MIN_WORKSPACE_BIND_TIMEOUT_SECONDS)

        details = WorkspaceBindDetails(
            tool_name=str(tool_name),
            session_title=str(getattr(session, "display_title", "") or ""),
        )
        resolution = self._center.submit(
            kind=APPROVAL_KIND_WORKSPACE_BIND,
            payload=details,
            cancel=cancel,
            timeout=wait,
            ticket_id=uuid4().hex,
            session_id=identity,
            scopes=(SCOPE_ONCE,),
        )
        if resolution.cancelled:
            return _CANCELLED_MESSAGE
        if resolution.timed_out:
            return _TIMED_OUT_MESSAGE
        root = str(resolution.data or "").strip()
        if resolution.approved and root:
            try:
                self._bind_workspace(identity, root)
            except (ValueError, OSError) as exc:
                return _INVALID_DIRECTORY_MESSAGE.format(reason=exc)
            return None
        self._remember_declined(identity)
        return _DECLINED_MESSAGE


__all__ = [
    "DEFAULT_WORKSPACE_BIND_TIMEOUT_SECONDS",
    "MIN_WORKSPACE_BIND_TIMEOUT_SECONDS",
    "WorkspaceBindDetails",
    "WorkspaceBindGate",
]
