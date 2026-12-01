"""编码工具(文件写入/编辑、shell、Blender 内 Python/插件重载)的审批管理器。

与 :class:`studio.generation.approval.GenerationApprovalManager` 同模式:
工具工作线程经 ``request_approval`` 向共享 :class:`ApprovalCenter` 提交票据
并阻塞等待, Studio 的 imgui 弹层(ApprovalOverlay)每帧轮询 ``snapshot`` 渲染
审批卡片并 ``resolve``。编码动作不消耗积分, 不写 permissions.json; 授权
记忆仅有"本会话按 action 记忆"一档(进程内存态, 会话删除时清除)。

Provider 契约(见 tools/file_tools.py 等): approval 回调签名为
``(request, cancel, timeout) -> None``, 不携带 session。集成层(router)在
分发编码工具调用前用 ``bind_call_session`` 把会话身份绑到当前工作线程,
``approve`` 即为可直接注入 Provider 的回调。

不依赖 bpy; 拒绝/超时/取消一律 raise RuntimeError, 消息面向模型且相互区分。
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, ClassVar, Iterator
from uuid import uuid4

from ..approvals import (
    APPROVAL_KIND_CODING,
    SCOPE_ALWAYS,
    SCOPE_ONCE,
    SCOPE_SESSION,
    ApprovalCenter,
)
from ..permissions import (
    ATTACHMENT_UPLOAD_ACTION,
    EXTERNAL_SESSION_ID,
    FULL_ACCESS_SOURCE,
    MCP_READ_ACTION,
    ActionTier,
    PermissionEffect,
    PermissionEngine,
    PermissionMode,
    PermissionPolicyError,
    PermissionRequest,
    PermissionScope,
    approval_wait_seconds,
    is_agent_session,
    is_destructive_root_removal,
    mcp_action_for_annotations,
    mode_auto_allows,
    normalize_permission_mode,
    tier_for_action,
)

#: 外部 MCP 客户端审批卡片的最长等待; Provider 传入的 timeout 与其取 min 后生效。
#: Agent 对话的卡片不设期限, 一直等到用户决定 (见 approval_wait_seconds)。
DEFAULT_CODING_APPROVAL_TIMEOUT_SECONDS = 90.0
#: MCP 审批卡片里参数预览的最大长度。
MCP_APPROVAL_DETAIL_CHARS = 2000

_DECLINED_MESSAGE = "Coding tool approval was declined by the user."
# A timeout is no answer, not a refusal. The model should hand the request
# back to the user instead of treating it as declined or re-asking at once.
_TIMED_OUT_MESSAGE = (
    "Coding tool approval timed out before the user responded. This is not a "
    "refusal and the tool did not run. Tell the user what still needs their "
    "approval and request it again after they reply; do not repeat the request "
    "right away."
)
_CANCELLED_MESSAGE = "Agent tool call was cancelled"
# A one-step scene change that needs a card is previewed first, so the user decides on its exact effect.
_PREVIEW_FIRST_MESSAGE = (
    "This change needs the user's approval, so it was not applied and nothing was asked yet. Call "
    "preview_scene_changes with the same changes, then apply_scene_changes with the returned "
    "expected_fingerprint."
)
#: 断路器命中时卡片上的提示(完全访问以外的档位都弹卡, 且只允许一次)。
ROOT_REMOVAL_NOTICE = (
    "This command removes a protected location (filesystem root, home "
    "directory, or the workspace root)."
)
#: 完全访问从不弹卡: 断路器命中时直接拒绝, 由模型转告用户。
ROOT_REMOVAL_DECLINED = (
    f"{ROOT_REMOVAL_NOTICE} Full access never asks for confirmation, so it was "
    "declined and did not run. Tell the user; if they really want it, they can "
    "run it themselves or switch this conversation's permissions to Needs "
    "confirmation and approve it there."
)


class CodingApprovalError(RuntimeError):
    """拒绝/超时/取消; 消息面向模型, Provider 按 RuntimeError 捕获。"""


@dataclass(frozen=True)
class CodingApprovalDetails:
    """审批卡片 payload; 字段与 Provider 请求 dict 的契约键一一对应。

    Computer actions also name their target (tool, element label, app, whether
    the user's own pointer moves) and may carry the target window's last
    screenshot with where the action lands on it (0..1).
    """

    action: str
    title: str
    detail: str
    diff: str | None = None
    target_tool: str = ""
    target_label: str = ""
    target_app: str = ""
    target_moves_pointer: bool = False
    preview_path: str = ""
    marker: tuple[float, float] | None = None


def _marker(value: tuple[float, ...] | list[float] | None) -> tuple[float, float] | None:
    if (isinstance(value, (tuple, list)) and len(value) == 2
            and all(isinstance(item, (int, float)) and 0. <= float(item) <= 1. for item in value)):
        return float(value[0]), float(value[1])
    return None


def permission_session_id(session: object) -> str:
    """会话的权限身份: 与 GenerationTools 一致, 子 agent 折叠到根会话。"""

    if session is None:
        return EXTERNAL_SESSION_ID
    root_id = str(getattr(session, "root_session_id", "") or "").strip()
    return root_id or str(getattr(session, "id", "") or EXTERNAL_SESSION_ID)


class CodingApprovalManager:
    """编码工具审批与"本会话按 action 记忆"授权的统一门面。"""

    _INSTANCE: ClassVar["CodingApprovalManager | None"] = None
    _INSTANCE_LOCK: ClassVar[threading.Lock] = threading.Lock()

    def __init__(
        self,
        presenter: Callable[[str], None] | None = None,
        center: ApprovalCenter | None = None,
        permission_engine: PermissionEngine | None = None,
    ) -> None:
        if center is not None:
            self._center = center
        elif presenter is not None:
            # 测试注入: 私有队列 + presenter 回调, 与共享 UI 队列隔离。
            self._center = ApprovalCenter(presenter)
        else:
            self._center = ApprovalCenter.get_instance()
        self._grants_lock = threading.Lock()
        self._session_grants: dict[str, set[str]] = {}
        self._thread_state = threading.local()
        self._permission_engine = (
            permission_engine
            if permission_engine is not None
            else self._shared_permission_engine()
            if presenter is None and center is None
            else None
        )

    @staticmethod
    def _shared_permission_engine() -> PermissionEngine:
        from ..generation.approval import GenerationApprovalManager

        return GenerationApprovalManager.get_instance().permission_engine

    @classmethod
    def get_instance(cls) -> "CodingApprovalManager":
        if cls._INSTANCE is None:
            with cls._INSTANCE_LOCK:
                if cls._INSTANCE is None:
                    cls._INSTANCE = cls()
        return cls._INSTANCE

    # ------------------------------------------------------------------
    # 会话身份绑定(router 在分发编码工具调用前后进出)
    @contextmanager
    def bind_call_session(self, session: object) -> Iterator[None]:
        """把 session 的权限身份绑到当前线程, 供 ``approve`` 回调读取。

        Provider 的 approval 回调不携带 session; 编码工具调用链
        (router.call -> provider.call -> approval)在同一工作线程上同步
        执行, 线程绑定即精确绑定。支持嵌套(恢复外层值)。
        """

        previous = getattr(self._thread_state, "session_id", None)
        previous_root = getattr(self._thread_state, "workspace_root", None)
        previous_force = getattr(self._thread_state, "force_prompt", None)
        previous_mode = getattr(self._thread_state, "permission_mode", None)
        self._thread_state.session_id = permission_session_id(session)
        self._thread_state.workspace_root = str(
            getattr(session, "workspace_root", "") or ""
        ).strip()
        # Plan 模式逐次审批; 完全访问下 request_approval 不让它弹卡。
        self._thread_state.force_prompt = (
            str(getattr(session, "interaction_mode", "")) == "plan"
        )
        self._thread_state.permission_mode = normalize_permission_mode(
            getattr(session, "permission_mode", "")
        ).value
        try:
            yield
        finally:
            self._thread_state.session_id = previous
            self._thread_state.workspace_root = previous_root
            self._thread_state.force_prompt = previous_force
            self._thread_state.permission_mode = previous_mode

    def _current_session_id(self) -> str:
        value = getattr(self._thread_state, "session_id", None)
        return value if value else EXTERNAL_SESSION_ID

    def _current_workspace_root(self) -> str:
        value = getattr(self._thread_state, "workspace_root", None)
        return str(value).strip() if value else ""

    def _current_force_prompt(self) -> bool:
        return bool(getattr(self._thread_state, "force_prompt", False))

    def _current_permission_mode(self) -> str:
        value = getattr(self._thread_state, "permission_mode", None)
        return str(value) if value else PermissionMode.ASK.value

    # ------------------------------------------------------------------
    # 会话档位
    def approve_mcp_call(
        self,
        session: object,
        *,
        server_name: str,
        tool_name: str,
        annotations: Mapping[str, object] | None,
        arguments_json: str,
        cancel: threading.Event,
        timeout: float,
    ) -> None:
        """外部 MCP 工具调用的审批入口(router 在 ``_mcp.call`` 之前调用)。

        按 tool annotations 定 action: ``readOnlyHint`` 直接放行, 显式
        ``destructiveHint`` 归 boundary 层, 其余按普通执行类走会话档位与
        规则评估。正常返回 = 允许; 拒绝/超时/取消 raise RuntimeError。
        """

        action = mcp_action_for_annotations(annotations)
        if action == MCP_READ_ACTION:
            return
        detail = str(arguments_json or "").strip() or "{}"
        if len(detail) > MCP_APPROVAL_DETAIL_CHARS:
            detail = detail[:MCP_APPROVAL_DETAIL_CHARS] + "…"
        request = {
            "action": action,
            "title": f"{server_name}: {tool_name}",
            "detail": detail,
            "resource": f"mcp:{server_name}::{tool_name}",
            "diff": None,
        }
        with self.bind_call_session(session):
            self.approve(request, cancel, timeout)

    def allows_attachment_upload(self, session: object, resource: str) -> bool:
        """附件外发到远端 MCP 是否被会话档位直接放行(仅完全访问)。"""

        return self._session_mode_allows(session, ATTACHMENT_UPLOAD_ACTION, resource)

    def _session_mode_allows(
        self,
        session: object,
        action: str,
        resource: str,
    ) -> bool:
        """不经审批卡片的旁路是否被会话档位直接放行。

        放行时写一条审计, 与经引擎放行的动作保持同样的可追溯性。
        Plan 模式下只有完全访问放行(完全访问从不弹卡)。
        """

        mode = normalize_permission_mode(getattr(session, "permission_mode", ""))
        if (
            str(getattr(session, "interaction_mode", "")) == "plan"
            and mode is not PermissionMode.FULL
        ):
            return False
        if not mode_auto_allows(mode, tier_for_action(action)):
            return False
        if self._permission_engine is not None:
            self._permission_engine.record_audit(
                self._permission_request(
                    {},
                    action=action,
                    resource=resource,
                    session_id=permission_session_id(session),
                ),
                scope=PermissionScope.ONCE.value,
                source=f"session_mode:{mode.value}",
                outcome=PermissionEffect.ALLOW.value,
            )
        return True

    # ------------------------------------------------------------------
    # Provider 注入点(ApprovalCallable 契约签名)
    def approve(
        self,
        request: dict,
        cancel: threading.Event,
        timeout: float,
    ) -> None:
        """正常返回 = 允许; 拒绝/超时/取消 raise RuntimeError(面向模型)。"""

        self.request_approval(
            request,
            cancel,
            session_id=self._current_session_id(),
            timeout=timeout,
            force_prompt=self._current_force_prompt(),
            permission_mode=self._current_permission_mode(),
            workspace_root=self._current_workspace_root(),
        )

    def request_approval(
        self,
        request: dict,
        cancel: threading.Event,
        *,
        session_id: str = "",
        timeout: float = DEFAULT_CODING_APPROVAL_TIMEOUT_SECONDS,
        force_prompt: bool = False,
        permission_mode: str = "",
        workspace_root: str = "",
    ) -> None:
        """``permission_mode`` 为空表示不接受档位放行(仅规则与会话记忆)。

        完全访问从不弹卡: ``force_prompt``(Plan 模式)对它不生效, 断路器命中
        与其他本该问人的请求都直接拒绝。其他档位下 ``force_prompt`` 与断路器
        都压过档位: 必弹卡且只允许一次。
        Agent 对话的卡片预选「本会话」(越界层除外), 并且不设期限。
        """

        if cancel.is_set():
            raise CodingApprovalError(_CANCELLED_MESSAGE)
        action = str(request.get("action") or "").strip()
        identity = str(session_id).strip() or EXTERNAL_SESSION_ID
        wait = approval_wait_seconds(identity, min(
            DEFAULT_CODING_APPROVAL_TIMEOUT_SECONDS,
            float(timeout),
        ))
        if wait <= 0:
            raise CodingApprovalError(_TIMED_OUT_MESSAGE)

        resource = str(request.get("resource") or request.get("detail") or action)
        mode = normalize_permission_mode(permission_mode) if permission_mode else None
        full_access = mode is PermissionMode.FULL
        if full_access:
            force_prompt = False
        permission_request = self._permission_request(
            request,
            action=action,
            resource=resource,
            session_id=identity,
        )
        notice = ""
        if action == "shell.run" and is_destructive_root_removal(
            str(request.get("detail") or ""),
            workspace_root,
        ):
            if full_access:
                if self._permission_engine is not None:
                    self._permission_engine.record_audit(
                        permission_request,
                        scope=PermissionScope.ONCE.value,
                        source=FULL_ACCESS_SOURCE,
                        outcome=PermissionEffect.DENY.value,
                    )
                raise CodingApprovalError(ROOT_REMOVAL_DECLINED)
            force_prompt = True
            notice = ROOT_REMOVAL_NOTICE
        if force_prompt:
            mode = None
        if self._permission_engine is not None:
            decision, automatic = self._permission_engine.preflight(
                permission_request,
                mode=mode,
            )
            if decision.effect is PermissionEffect.DENY:
                raise CodingApprovalError(
                    decision.reason or "Coding action blocked by permission policy"
                )
            if decision.effect is PermissionEffect.ALLOW and not force_prompt:
                if automatic is not None:
                    self._permission_engine.release(automatic)
                return
            if automatic is not None:
                self._permission_engine.release(automatic)
        if not force_prompt and action and self._has_grant(identity, action):
            return
        if request.get("preview_before_asking"):
            raise CodingApprovalError(_PREVIEW_FIRST_MESSAGE)

        # A computer tool's target as plain, already bounded fields.
        target = request.get("target")
        target = target if isinstance(target, Mapping) else {}
        details = CodingApprovalDetails(
            action=action,
            title=str(request.get("title") or action or "Coding tool"),
            detail=str(request.get("detail") or ""),
            diff=(
                str(request["diff"])
                if request.get("diff")
                else None
            ),
            target_tool=str(target.get("tool") or ""),
            target_label=str(target.get("label") or ""),
            target_app=str(target.get("app") or ""),
            target_moves_pointer=bool(target.get("moves_pointer")),
            preview_path=str(request.get("preview_path") or ""),
            marker=_marker(request.get("marker")),
        )
        resolution = self._center.submit(
            kind=APPROVAL_KIND_CODING,
            payload=details,
            cancel=cancel,
            timeout=wait,
            ticket_id=uuid4().hex,
            session_id=identity,
            notice=notice,
            scopes=(SCOPE_ONCE,) if force_prompt else self._allowed_scopes(action),
            # In a chat one decision covers the rest of it; boundary actions are decided each time.
            default_scope=(SCOPE_SESSION if is_agent_session(identity)
                           and tier_for_action(action) < ActionTier.BOUNDARY else SCOPE_ONCE),
        )
        if resolution.approved:
            if self._permission_engine is not None:
                try:
                    scope = PermissionScope(resolution.scope)
                    rule_resource = None
                    rule_resource_is_pattern = False
                    if scope is PermissionScope.SESSION:
                        rule_resource = "*"
                        rule_resource_is_pattern = True
                    elif scope is PermissionScope.ALWAYS:
                        rule_resource = self._persistent_workspace_resource(action)
                        rule_resource_is_pattern = True
                        if not rule_resource:
                            raise PermissionPolicyError(
                                "Persistent coding approval requires a bound workspace"
                            )
                    authorization = self._permission_engine.authorize_explicit(
                        permission_request,
                        scope,
                        rule_resource=rule_resource,
                        rule_resource_is_pattern=rule_resource_is_pattern,
                    )
                    self._permission_engine.release(authorization)
                except (PermissionPolicyError, ValueError) as exc:
                    raise CodingApprovalError(str(exc)) from exc
            elif not force_prompt and resolution.scope == SCOPE_SESSION and action:
                self._remember_grant(identity, action)
            return
        if self._permission_engine is not None:
            outcome = "cancelled" if resolution.cancelled else "timed_out" if resolution.timed_out else "deny"
            self._permission_engine.record_audit(
                permission_request,
                scope=resolution.scope,
                source="user",
                outcome=outcome,
            )
        if resolution.cancelled:
            raise CodingApprovalError(_CANCELLED_MESSAGE)
        if resolution.timed_out:
            raise CodingApprovalError(_TIMED_OUT_MESSAGE)
        raise CodingApprovalError(resolution.reason or _DECLINED_MESSAGE)

    def _permission_request(
        self,
        request: dict,
        *,
        action: str,
        resource: str,
        session_id: str,
    ) -> PermissionRequest:
        return PermissionRequest(
            request_id=uuid4().hex,
            action=action or "coding.unknown",
            resource=resource or action or "coding.unknown",
            session_id=session_id,
            uploads_local_data=False,
            billable=False,
        )

    def _allowed_scopes(self, action: str) -> tuple[str, ...]:
        scopes = (SCOPE_ONCE, SCOPE_SESSION)
        if self._permission_engine is None:
            return scopes
        if (
            action in {"file.write", "file.edit"}
            and self._permission_engine.security_policy().allows_persistent_coding_rules
            and self._current_workspace_root()
        ):
            return (*scopes, SCOPE_ALWAYS)
        return scopes

    def _persistent_workspace_resource(self, action: str) -> str | None:
        if action not in {"file.write", "file.edit"}:
            return None
        root = self._current_workspace_root()
        if not root:
            return None
        return f"workspace:{Path(root).expanduser().resolve().as_posix()}::*"

    # ------------------------------------------------------------------
    # 会话级授权记忆
    def _has_grant(self, session_id: str, action: str) -> bool:
        with self._grants_lock:
            return action in self._session_grants.get(session_id, ())

    def _remember_grant(self, session_id: str, action: str) -> None:
        with self._grants_lock:
            self._session_grants.setdefault(session_id, set()).add(action)

    def session_grants(self, session_id: str) -> tuple[str, ...]:
        if self._permission_engine is not None:
            return tuple(
                sorted(
                    {
                        rule.action
                        for rule in self._permission_engine.session_rules(session_id)
                        if not rule.billable
                    }
                )
            )
        with self._grants_lock:
            return tuple(sorted(self._session_grants.get(session_id, ())))

    def clear_session(self, session_id: str) -> None:
        if self._permission_engine is not None:
            self._permission_engine.clear_session(str(session_id))
        with self._grants_lock:
            self._session_grants.pop(str(session_id), None)

    def clear_sessions(self) -> None:
        if self._permission_engine is not None:
            self._permission_engine.clear_sessions()
        with self._grants_lock:
            self._session_grants.clear()

    # ------------------------------------------------------------------
    # UI 侧
    def resolve(
        self,
        request_id: str,
        *,
        approved: bool,
        scope: str = SCOPE_ONCE,
        reason: str = "",
    ) -> bool:
        return self._center.resolve(
            request_id,
            approved=approved,
            scope=scope,
            reason=reason,
        )


__all__ = [
    "DEFAULT_CODING_APPROVAL_TIMEOUT_SECONDS",
    "MCP_APPROVAL_DETAIL_CHARS",
    "ROOT_REMOVAL_DECLINED",
    "ROOT_REMOVAL_NOTICE",
    "CodingApprovalDetails",
    "CodingApprovalError",
    "CodingApprovalManager",
    "permission_session_id",
]
