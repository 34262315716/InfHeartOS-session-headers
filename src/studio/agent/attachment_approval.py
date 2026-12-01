"""One-shot approval for sending local attachments to remote MCP servers.

审批经由 :class:`studio.approvals.ApprovalCenter` 排队, 由 Studio 的 imgui
弹层处理; 附件传输不支持记忆授权, 每次请求单独确认。不依赖 bpy。
"""

from __future__ import annotations

import threading
from typing import Callable, ClassVar
from uuid import uuid4

from ..approvals import APPROVAL_KIND_ATTACHMENT, SCOPE_ONCE, ApprovalCenter
from ..core.exception import TranslatableExceptionMixin
from .attachments import AttachmentTransferDetails, AttachmentTransferItem


DEFAULT_ATTACHMENT_APPROVAL_TIMEOUT_SECONDS = 90.0


class AttachmentTransferApprovalError(
    TranslatableExceptionMixin,
    RuntimeError,
):
    pass


class AttachmentTransferApprovalManager:
    _INSTANCE: ClassVar["AttachmentTransferApprovalManager | None"] = None
    _INSTANCE_LOCK: ClassVar[threading.Lock] = threading.Lock()

    def __init__(
        self,
        presenter: Callable[[str], None] | None = None,
        center: ApprovalCenter | None = None,
    ) -> None:
        if center is not None:
            self._center = center
        elif presenter is not None:
            # 测试注入: 私有队列 + presenter 回调, 与共享 UI 队列隔离。
            self._center = ApprovalCenter(presenter)
        else:
            self._center = ApprovalCenter.get_instance()

    @classmethod
    def get_instance(cls) -> "AttachmentTransferApprovalManager":
        if cls._INSTANCE is None:
            with cls._INSTANCE_LOCK:
                if cls._INSTANCE is None:
                    cls._INSTANCE = cls()
        return cls._INSTANCE

    def request_approval(
        self,
        details: AttachmentTransferDetails,
        cancel: threading.Event,
        *,
        timeout: float = DEFAULT_ATTACHMENT_APPROVAL_TIMEOUT_SECONDS,
        session_id: str = "",
    ) -> None:
        if cancel.is_set():
            raise AttachmentTransferApprovalError(
                "Attachment transfer approval was cancelled"
            )
        if timeout <= 0:
            raise AttachmentTransferApprovalError(
                "Attachment transfer approval timed out"
            )

        resolution = self._center.submit(
            kind=APPROVAL_KIND_ATTACHMENT,
            payload=details,
            cancel=cancel,
            timeout=timeout,
            ticket_id=uuid4().hex,
            session_id=session_id,
            scopes=(SCOPE_ONCE,),
        )
        if resolution.approved:
            return
        if resolution.cancelled:
            raise AttachmentTransferApprovalError(
                "Agent tool call was cancelled"
            )
        if resolution.timed_out:
            raise AttachmentTransferApprovalError(
                "Attachment transfer approval timed out"
            )
        raise AttachmentTransferApprovalError(
            resolution.reason or "Attachment transfer was not approved"
        )

    def get_details(
        self,
        request_id: str,
    ) -> AttachmentTransferDetails | None:
        payload = self._center.get_details(request_id)
        return payload if isinstance(payload, AttachmentTransferDetails) else None

    def resolve(
        self,
        request_id: str,
        *,
        approved: bool,
        reason: AttachmentTransferApprovalError | str | None = None,
    ) -> bool:
        return self._center.resolve(
            request_id,
            approved=approved,
            reason=str(reason) if reason is not None else "",
        )


__all__ = [
    "DEFAULT_ATTACHMENT_APPROVAL_TIMEOUT_SECONDS",
    "AttachmentTransferApprovalError",
    "AttachmentTransferApprovalManager",
    "AttachmentTransferDetails",
    "AttachmentTransferItem",
]
