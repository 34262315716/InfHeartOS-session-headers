"""共享通知事件与本地展示、外部消息通道的接线层。

NotificationCenter 是通用的全局线程安全存储, 任何子系统都可以经 ``notify()``
推送通知 (生成任务 / 系统事件等); 普通系统通知由 NotificationStack 展示,
Agent 主动提醒与定时投递失败由灵动岛展示。通知常驻
直到用户手动关闭; 带 ``key`` 的推送为 upsert 语义 (进度类通知复用同一卡片)。

本模块内置两个事件源的接线:

- Agent 聊天回合结束只转发到用户已配置的外部 Webhook; 本地完成状态由灵动岛读取。
- Agent 聊天等待用户 (提问或计划暂停、审批卡片打开超过 REMINDER_SECONDS) 也只转发
  到外部 Webhook, 让离开电脑的用户知道任务在等他; 本地由卡片与灵动岛提示。
- 定时任务投递失败进入灵动岛, 并按现有设置转发到外部 Webhook。
"""

from __future__ import annotations

import time
import uuid
from types import ModuleType
from typing import TYPE_CHECKING

from ..i18n import _T

from .center import (
    PRESENTATION_ACTIVITY,
    PRESENTATION_EXTERNAL,
    PRESENTATION_STACK,
    SEVERITY_ERROR,
    SEVERITY_INFO,
    SEVERITY_SUCCESS,
    SEVERITY_WARNING,
    NotificationCenter,
)
from .webhook import (
    WebhookNotification,
    dispatch_notification,
    shutdown_webhook_dispatcher,
)
from ..logger import logger

if TYPE_CHECKING:
    from ..studio.agent.runtime.service import RunFinishedEvent, RunWaitingEvent
    from ..studio.approvals import ApprovalCenter, ApprovalTicketView

def notify(
    title: str,
    body: str,
    *,
    severity: str = SEVERITY_INFO,
    source: str = "",
    key: str = "",
    forward_webhook: bool = True,
    presentation: str = PRESENTATION_STACK,
    target_id: str = "",
) -> str:
    """任意子系统推送通知的统一入口; 返回通知 id。

    severity: "info" / "success" / "warning" / "error";
    source: 卡片上的来源标签 (如 "生成任务");
    key: 可选 upsert 键, 同 key 的活动通知会被原地更新 (进度 → 结果)。
    forward_webhook: 是否同时投递到已配置的外部消息 Webhook。
    presentation: "stack" 为系统浮卡, "activity" 为灵动岛, "external" 仅外发。
    target_id: 可选来源会话 id; 本地 upsert 按展示通道、会话与 key 隔离。
    """
    if presentation not in {
        PRESENTATION_STACK, PRESENTATION_ACTIVITY, PRESENTATION_EXTERNAL,
    }:
        raise ValueError(f"Unknown notification presentation: {presentation}")
    if presentation == PRESENTATION_EXTERNAL:
        # A stable run key lets webhook consumers identify replayed deliveries
        # without keeping invisible notifications in the local store.
        notification_id = (
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"InfHeartOS:notification:external:{target_id}:{key}",
            ).hex
            if key else uuid.uuid4().hex
        )
    else:
        notification_id = NotificationCenter.push(
            title,
            body,
            severity=severity,
            source=source,
            key=key,
            presentation=presentation,
            target_id=target_id,
        )
    if forward_webhook:
        try:
            dispatch_notification(
                WebhookNotification(
                    event_id=notification_id,
                    title=title,
                    body=body,
                    severity=severity,
                    source=source,
                    created_at=time.time(),
                )
            )
        except Exception:
            # 外部投递不能影响视口通知或发出通知的业务线程。
            logger.exception("webhook notification enqueue failed")
    return notification_id


_SKIPPED_STATUSES = frozenset({"cancelled", "interrupted"})
_STATUS_SEVERITY = {
    "completed": SEVERITY_SUCCESS,
    "error": SEVERITY_ERROR,
    "incomplete": SEVERITY_WARNING,
}
_STATUS_FALLBACK_BODY = {
    "completed": "Task completed",
    "error": "Task failed",
    "incomplete": "Agent turn ended before the task list was completed",
}


def _on_agent_run_finished(event: "RunFinishedEvent") -> None:
    try:
        if event.status in _SKIPPED_STATUSES:
            return
        if event.job_id:
            return  # 角色任务的阶段会话是内部执行记录, 逐阶段通知会刷屏
        body = event.final_text or event.error
        if not body:
            fallback = _STATUS_FALLBACK_BODY.get(event.status, "Task completed")
            body = _T(fallback)
        notify(
            event.origin_label or event.title,
            body,
            severity=_STATUS_SEVERITY.get(event.status, SEVERITY_INFO),
            source=(
                _T("Scheduled Message")
                if event.origin_label
                else "Agent"
            ),
            presentation=PRESENTATION_EXTERNAL,
            target_id=str(event.session_id or ""),
            key=(
                f"agent-run:{event.run_id}"
                if getattr(event, "run_id", "") else ""
            ),
        )
    except Exception:
        logger.exception("agent run notification failed")


def _on_agent_run_waiting(event: "RunWaitingEvent") -> None:
    """A chat paused on a question or plan: tell the user's message channel."""
    try:
        if event.job_id:
            return
        notify(
            event.title,
            _T("The task is waiting for your answer"),
            source="Agent",
            presentation=PRESENTATION_EXTERNAL,
            target_id=str(event.session_id or ""),
        )
    except Exception:
        logger.exception("agent waiting notification failed")


def _chat_title(session_id: str) -> str:
    """A chat's title for a notification; "Agent" when it is not loaded."""
    agent_service, _scheduled = _agent_hooks()
    service = agent_service.AgentService.instance_if_created()
    session = service.get_session(session_id) if service is not None else None
    return session.display_title if session is not None else "Agent"


def _on_approval_waiting(ticket: "ApprovalTicketView") -> None:
    """A chat's approval card is still open: tell the user's message channel once."""
    try:
        notify(
            _chat_title(ticket.session_id),
            _T("The task is waiting for your approval"),
            source="Agent",
            presentation=PRESENTATION_EXTERNAL,
            target_id=str(ticket.session_id or ""),
            key=f"agent-approval:{ticket.id}",
        )
    except Exception:
        logger.exception("approval waiting notification failed")


def _on_scheduled_delivery_failed(task_name: str, error: str) -> None:
    try:
        notify(
            task_name or _T("Scheduled Message"),
            (_T("Message delivery failed: {error}").format(error=error)
             if error else _T("Message delivery failed")),
            severity=SEVERITY_ERROR,
            source=_T("Scheduled Message"),
            presentation=PRESENTATION_ACTIVITY,
        )
    except Exception:
        logger.exception("scheduled delivery notification failed")


def _agent_hooks() -> tuple[ModuleType, ModuleType]:
    # 函数内 import 用于打破循环: studio 包在模块加载期间接触达本包,
    # 顶层反向导入 studio.agent 会形成环; register 时二者均已加载完毕。
    from ..studio.agent.runtime import service as agent_service
    from ..studio.agent.scheduled import service as scheduled_service

    return agent_service, scheduled_service


def _approval_center() -> type["ApprovalCenter"]:
    # Imported at registration for the same reason as _agent_hooks.
    from ..studio.approvals import ApprovalCenter

    return ApprovalCenter


def register() -> None:
    agent_service, scheduled_service = _agent_hooks()
    agent_service.run_finished_listeners.append(_on_agent_run_finished)
    agent_service.run_waiting_listeners.append(_on_agent_run_waiting)
    _approval_center().reminder_observer = _on_approval_waiting
    scheduled_service.delivery_failed_listeners.append(
        _on_scheduled_delivery_failed
    )


def unregister() -> None:
    agent_service, scheduled_service = _agent_hooks()
    if _on_agent_run_finished in agent_service.run_finished_listeners:
        agent_service.run_finished_listeners.remove(_on_agent_run_finished)
    if _on_agent_run_waiting in agent_service.run_waiting_listeners:
        agent_service.run_waiting_listeners.remove(_on_agent_run_waiting)
    _approval_center().reminder_observer = None
    if _on_scheduled_delivery_failed in scheduled_service.delivery_failed_listeners:
        scheduled_service.delivery_failed_listeners.remove(
            _on_scheduled_delivery_failed
        )
    shutdown_webhook_dispatcher()
    NotificationCenter.reset()
