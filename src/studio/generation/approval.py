"""生成审批入口: 权限预检 -> ApprovalCenter 票据 -> 显式授权与额度预留。

流程: ``request_approval`` 先走 :mod:`studio.permissions` 预检(已保存规则 /
会话授权 / 额度自动托管命中时直接放行), 未命中时向 :class:`ApprovalCenter`
提交票据并阻塞等待 Studio imgui 弹层的用户决定(仅本次 / 本会话 / 始终)。
不再使用 Blender 内置对话框, 本模块不依赖 bpy。

设置面(自动托管额度 / 已保存规则 / 会话授权)通过本管理器的 policy/rule
方法读写, 修改立即对后续预检生效。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, ClassVar
from uuid import uuid4

from ..approvals import (
    APPROVAL_KIND_GENERATION,
    SCOPE_ALWAYS,
    SCOPE_ONCE,
    SCOPE_SESSION,
    ApprovalCenter,
)
from ..core.exception import TranslatableExceptionMixin
from ..core.tripo_multiview import TEXT_MODE
from ..permissions import (
    EXTERNAL_SESSION_ID,
    GenerationBudgetPolicy,
    PermissionAuthorization,
    PermissionAuditEvent,
    PermissionEffect,
    PermissionEngine,
    PermissionPolicyError,
    PermissionRequest,
    PermissionRule,
    PermissionScope,
    PermissionUsage,
    SecurityPolicy,
    approval_wait_seconds,
    normalize_permission_mode,
    with_budget_auto_approve,
)


DEFAULT_APPROVAL_TIMEOUT_SECONDS = 90.0
_VIEW_ROLE_LABELS = {
    "front": "Front view",
    "left": "Left view",
    "back": "Back view",
    "right": "Right view",
}


class GenerationApprovalError(TranslatableExceptionMixin, RuntimeError):
    pass


@dataclass(frozen=True)
class GenerationApprovalDetails:
    model_name: str
    image_path: str
    image_size_bytes: int
    image_mime_type: str
    estimated_credits: int | float | None
    available_credits: int | float | None
    face_limit: int
    texture_type: str
    texture_quality: str
    auto_size: str
    # 额外参数(如 H 系列的 quad/smart_low_poly), (显示名, 值)对。
    parameters: tuple[tuple[str, str], ...] = ()
    assets: tuple[GenerationApprovalAsset, ...] = ()
    input_mode: str = "Single"
    prompt: str = ""
    negative_prompt: str = ""

    @property
    def is_text_input(self) -> bool:
        return self.input_mode == TEXT_MODE

    @property
    def image_name(self) -> str:
        return Path(self.image_path).name


@dataclass(frozen=True)
class GenerationApprovalAsset:
    path: str
    size_bytes: int
    mime_type: str
    role: str = ""

    @property
    def name(self) -> str:
        return Path(self.path).name

    @property
    def role_label(self) -> str:
        """Translation message for the explicit role; never infer by position."""
        return _VIEW_ROLE_LABELS.get(self.role, self.role)


@dataclass(frozen=True)
class MediaGenerationApprovalDetails:
    generation_type: str
    model_name: str
    prompt: str
    assets: tuple[GenerationApprovalAsset, ...]
    estimated_credits: int | float | None
    available_credits: int | float | None
    parameters: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class AssetBatchItem:
    """One asset of a batch: its name, what it looks like, and the user's reference image if any."""

    name: str
    description: str
    reference_path: str = ""

    @property
    def reference_name(self) -> str:
        return Path(self.reference_path).name if self.reference_path else ""


@dataclass(frozen=True)
class AssetBatchApprovalDetails:
    """Whole 3D assets approved together: a reference image (unless given) and a 3D model each."""

    assets: tuple[AssetBatchItem, ...]
    image_model: str
    model_model: str
    estimated_credits: int | float | None
    available_credits: int | float | None


class GenerationApprovalManager:
    """生成审批与权限策略的统一门面(工具线程与设置 UI 共用)。"""

    _INSTANCE: ClassVar["GenerationApprovalManager | None"] = None
    _INSTANCE_LOCK: ClassVar[threading.Lock] = threading.Lock()

    def __init__(
        self,
        presenter: Callable[[str], None] | None = None,
        permission_engine: PermissionEngine | None = None,
        center: ApprovalCenter | None = None,
    ) -> None:
        self._permission_engine = permission_engine or PermissionEngine()
        if center is not None:
            self._center = center
        elif presenter is not None:
            # 测试注入: 私有队列 + presenter 回调, 与共享 UI 队列隔离。
            self._center = ApprovalCenter(presenter)
        else:
            self._center = ApprovalCenter.get_instance()

    @classmethod
    def get_instance(cls) -> "GenerationApprovalManager":
        if cls._INSTANCE is None:
            with cls._INSTANCE_LOCK:
                if cls._INSTANCE is None:
                    cls._INSTANCE = cls()
        return cls._INSTANCE

    @classmethod
    def clear_session_if_created(cls, session_id: str) -> None:
        with cls._INSTANCE_LOCK:
            instance = cls._INSTANCE
        if instance is not None:
            instance._permission_engine.clear_session(session_id)

    @classmethod
    def clear_sessions_if_created(cls) -> None:
        with cls._INSTANCE_LOCK:
            instance = cls._INSTANCE
        if instance is not None:
            instance._permission_engine.clear_sessions()

    @classmethod
    def reload_policies_if_created(cls) -> None:
        """Apply on-disk permissions.json edits without touching sessions."""

        with cls._INSTANCE_LOCK:
            instance = cls._INSTANCE
        if instance is not None:
            instance.reload_policies()

    # ------------------------------------------------------------------
    # Approval flow (worker threads)
    def request_approval(
        self,
        details: GenerationApprovalDetails | MediaGenerationApprovalDetails | AssetBatchApprovalDetails,
        cancel: threading.Event,
        *,
        session_id: str = "",
        timeout: float = DEFAULT_APPROVAL_TIMEOUT_SECONDS,
        permission_mode: str = "",
    ) -> PermissionAuthorization:
        """``permission_mode`` 为会话档位; 空串表示不接受档位放行(外部 MCP 客户端)。

        生成动作属于 boundary 层, 只有"完全访问"会在额度内自动放行; 额度上限
        与价格未知的保护在引擎里统一处理。Agent 对话的卡片不设期限。
        """

        if cancel.is_set():
            raise GenerationApprovalError("Generation approval was cancelled")
        timeout = approval_wait_seconds(session_id.strip() or EXTERNAL_SESSION_ID, timeout)
        if timeout <= 0:
            raise GenerationApprovalError("Generation approval timed out")

        request_id = uuid4().hex
        action, resource, uploads_local_data = _permission_identity(details)
        permission_request = PermissionRequest(
            request_id=request_id,
            action=action,
            resource=resource,
            session_id=session_id.strip() or EXTERNAL_SESSION_ID,
            estimated_credits=details.estimated_credits,
            available_credits=details.available_credits,
            uploads_local_data=uploads_local_data,
        )
        mode = (
            normalize_permission_mode(permission_mode) if permission_mode else None
        )
        decision, authorization = self._permission_engine.preflight(
            permission_request,
            mode=mode,
        )
        if decision.effect is PermissionEffect.DENY:
            raise GenerationApprovalError(
                decision.reason or "Generation is blocked by permission policy"
            )
        if authorization is not None:
            return authorization

        scopes = (
            (SCOPE_ONCE, SCOPE_SESSION, SCOPE_ALWAYS)
            if details.estimated_credits is not None
            else (SCOPE_ONCE,)
        )
        resolution = self._center.submit(
            kind=APPROVAL_KIND_GENERATION,
            payload=details,
            cancel=cancel,
            timeout=timeout,
            ticket_id=request_id,
            session_id=permission_request.session_id,
            notice=decision.reason,
            scopes=scopes,
        )
        if resolution.approved:
            try:
                return self._permission_engine.authorize_explicit(
                    permission_request,
                    PermissionScope(resolution.scope),
                )
            except (PermissionPolicyError, ValueError) as exc:
                raise GenerationApprovalError(str(exc)) from exc
        if resolution.cancelled:
            raise GenerationApprovalError("Agent tool call was cancelled")
        if resolution.timed_out:
            raise GenerationApprovalError("Generation approval timed out")
        raise GenerationApprovalError(
            resolution.reason or "Generation was not approved"
        )

    def get_details(
        self,
        request_id: str,
    ) -> GenerationApprovalDetails | MediaGenerationApprovalDetails | AssetBatchApprovalDetails | None:
        payload = self._center.get_details(request_id)
        if isinstance(
            payload,
            (GenerationApprovalDetails, MediaGenerationApprovalDetails, AssetBatchApprovalDetails),
        ):
            return payload
        return None

    def get_notice(self, request_id: str) -> str:
        return self._center.get_notice(request_id)

    def resolve(
        self,
        request_id: str,
        *,
        approved: bool,
        scope: PermissionScope | str = PermissionScope.ONCE,
        reason: GenerationApprovalError | str | None = None,
    ) -> bool:
        scope_value = (
            scope.value if isinstance(scope, PermissionScope) else str(scope)
        )
        return self._center.resolve(
            request_id,
            approved=approved,
            scope=scope_value,
            reason=str(reason) if reason is not None else "",
        )

    def commit(self, authorization: PermissionAuthorization) -> bool:
        return self._permission_engine.commit(authorization)

    def release(self, authorization: PermissionAuthorization) -> bool:
        return self._permission_engine.release(authorization)

    def settle(self, authorization: PermissionAuthorization, credits: int | float) -> bool:
        """Count the credits a batch actually submitted and free the rest of its reservation."""
        return self._permission_engine.settle(authorization, credits)

    # ------------------------------------------------------------------
    # Permission settings facade (Studio UI)
    def budget_policy(self) -> GenerationBudgetPolicy:
        return self._permission_engine.store.generation_budget()

    @property
    def permission_engine(self) -> PermissionEngine:
        """共享给编码审批与其他 Agent 工具的权限引擎实例。"""

        return self._permission_engine

    def set_budget_policy(self, policy: GenerationBudgetPolicy) -> None:
        self._permission_engine.store.set_generation_budget(policy)

    def budget_auto_approve_policy(self) -> GenerationBudgetPolicy:
        """The budget that approving within budget from a generation card would set."""
        return with_budget_auto_approve(self.budget_policy())

    def enable_budget_auto_approve(self) -> GenerationBudgetPolicy:
        """Approve later generation within budget without asking (raises OSError if unsaved)."""
        policy = self.budget_auto_approve_policy()
        self.set_budget_policy(policy)
        return policy

    def security_policy(self) -> SecurityPolicy:
        return self._permission_engine.security_policy()

    def set_security_profile(self, profile: str) -> SecurityPolicy:
        return self._permission_engine.set_security_profile(profile)

    def apply_security_profile(self, profile: str) -> SecurityPolicy:
        return self._permission_engine.apply_security_profile(profile)

    def policy_error(self) -> str:
        return self._permission_engine.store.load_error

    def saved_rules(self) -> tuple[PermissionRule, ...]:
        return self._permission_engine.store.rules()

    def remove_saved_rule(self, rule_id: str) -> bool:
        return self._permission_engine.store.remove_rule(rule_id)

    def clear_saved_rules(self) -> int:
        return self._permission_engine.clear_saved_rules()

    def audit_events(self, limit: int = 100) -> tuple[PermissionAuditEvent, ...]:
        return self._permission_engine.audit_events(limit)

    def clear_audit(self) -> int:
        return self._permission_engine.clear_audit()

    def reset_safe_defaults(self) -> None:
        self._permission_engine.reset_safe_defaults()

    def session_rules(self, session_id: str) -> tuple[PermissionRule, ...]:
        return self._permission_engine.session_rules(session_id)

    def usage(self, session_id: str) -> PermissionUsage:
        return self._permission_engine.usage(session_id)

    def reload_policies(self) -> None:
        self._permission_engine.store.reload()

    def clear_session(self, session_id: str) -> None:
        self._permission_engine.clear_session(session_id)

    def clear_sessions(self) -> None:
        self._permission_engine.clear_sessions()


def _permission_identity(
    details: GenerationApprovalDetails | MediaGenerationApprovalDetails | AssetBatchApprovalDetails,
) -> tuple[str, str, bool]:
    if isinstance(details, AssetBatchApprovalDetails):
        # The 3D service receives every reference image, generated or the user's.
        resource = f"{details.image_model or 'default'}+{details.model_model or 'default'}"
        return "generation.assets", resource, True
    if isinstance(details, MediaGenerationApprovalDetails):
        action = (
            "generation.image"
            if details.generation_type == "IMAGE_GENERATION"
            else "generation.video"
        )
        resource = details.model_name or "default"
        if details.generation_type == "IMAGE_GENERATION":
            generation_action = next(
                (
                    value
                    for name, value in details.parameters
                    if name == "Action"
                ),
                "generate",
            )
            resource = f"{resource}:{generation_action}"
        return action, resource, bool(details.assets)
    return "generation.model", details.model_name or "service-default", not details.is_text_input


__all__ = [
    "AssetBatchApprovalDetails",
    "AssetBatchItem",
    "DEFAULT_APPROVAL_TIMEOUT_SECONDS",
    "GenerationApprovalAsset",
    "GenerationApprovalDetails",
    "GenerationApprovalError",
    "GenerationApprovalManager",
    "GenerationBudgetPolicy",
    "MediaGenerationApprovalDetails",
    "PermissionAuthorization",
    "PermissionRule",
    "PermissionScope",
]
