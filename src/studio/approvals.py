"""Thread-safe approval tickets shared by Agent tools and the Studio UI.

工具工作线程通过 ``submit`` 登记一张审批票据并阻塞等待; Studio 的 imgui
弹层每帧调用 ``snapshot`` 读取待审队列, 用 ``resolve`` 落定结果。取消与
超时由 submit 侧自行收敛, 因此 UI 消失/关闭不会泄漏票据。

本模块不依赖 bpy; 多个请求并发时按提交时间排队, 不会相互顶替。
``timeout`` 为无穷时票据一直等到用户决定或调用被取消 (Agent 对话的审批)。
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Callable, ClassVar
from uuid import uuid4

APPROVAL_KIND_GENERATION = "generation"
APPROVAL_KIND_ATTACHMENT = "attachment"
APPROVAL_KIND_CODING = "coding"
APPROVAL_KIND_WORKSPACE_BIND = "workspace_bind"
APPROVAL_KIND_MEMORY = "memory"

SCOPE_ONCE = "once"
SCOPE_SESSION = "session"
SCOPE_ALWAYS = "always"
KNOWN_SCOPES = (SCOPE_ONCE, SCOPE_SESSION, SCOPE_ALWAYS)
# A ticket without a deadline that is still open after this long is reported
# once to ``ApprovalCenter.reminder_observer`` (e.g. to notify the user).
REMINDER_SECONDS = 30.0


@dataclass(frozen=True)
class ApprovalResolution:
    """一张票据的终态。``timed_out``/``cancelled`` 与用户拒绝相互区分。

    ``data`` 携带票据类型自定义的附加结果(如 workspace_bind 票据中用户
    选定的目录路径); 默认空串, 既有票据类型不受影响。
    """

    approved: bool
    scope: str = SCOPE_ONCE
    reason: str = ""
    timed_out: bool = False
    cancelled: bool = False
    data: str = ""


@dataclass(frozen=True)
class ApprovalTicketView:
    """Immutable snapshot of one pending ticket for UI rendering."""

    id: str
    kind: str
    payload: object
    session_id: str
    notice: str
    scopes: tuple[str, ...]
    created_at: float
    expires_at: float
    # The session whose tool asked, when it is not ``session_id``: a subagent
    # files its tickets under its root chat's permissions (see approvals_from).
    origin_session_id: str = ""
    # The scope the card preselects; always one of ``scopes``.
    default_scope: str = SCOPE_ONCE

    @property
    def waits_for_user(self) -> bool:
        """The ticket has no deadline: it waits until the user decides or the call stops."""
        return math.isinf(self.expires_at)

    def seconds_remaining(self) -> float:
        return max(0.0, self.expires_at - time.monotonic())


_ORIGIN_SESSION: ContextVar[str] = ContextVar("infheartos_approval_origin_session", default="")


@contextmanager
def approvals_from(session_id: str) -> Iterator[None]:
    """Attribute tickets submitted in this context to the session whose tool is running."""
    token = _ORIGIN_SESSION.set(str(session_id))
    try:
        yield
    finally:
        _ORIGIN_SESSION.reset(token)


@dataclass
class _Ticket:
    view: ApprovalTicketView
    event: threading.Event = field(default_factory=threading.Event)
    resolution: ApprovalResolution | None = None


class ApprovalCenter:
    """审批票据队列: 工具线程 ``submit`` 阻塞等待, UI 线程 ``snapshot``/``resolve``。"""

    _INSTANCE: ClassVar["ApprovalCenter | None"] = None
    _INSTANCE_LOCK: ClassVar[threading.Lock] = threading.Lock()
    # Optional (kind, waited_seconds) observer, called on the submitting thread.
    wait_observer: ClassVar[Callable[[str, float], None] | None] = None
    # Optional observer of a ticket without a deadline still open after
    # REMINDER_SECONDS; called once per ticket on the submitting thread.
    reminder_observer: ClassVar[Callable[[ApprovalTicketView], None] | None] = None

    def __init__(
        self,
        presenter: Callable[[str], None] | None = None,
    ) -> None:
        self._presenter = presenter
        self._tickets: dict[str, _Ticket] = {}
        self._lock = threading.RLock()

    @classmethod
    def get_instance(cls) -> "ApprovalCenter":
        if cls._INSTANCE is None:
            with cls._INSTANCE_LOCK:
                if cls._INSTANCE is None:
                    cls._INSTANCE = cls()
        return cls._INSTANCE

    # ------------------------------------------------------------------
    # Worker side
    def submit(
        self,
        *,
        kind: str,
        payload: object,
        cancel: threading.Event,
        timeout: float,
        ticket_id: str = "",
        session_id: str = "",
        notice: str = "",
        scopes: tuple[str, ...] = (SCOPE_ONCE,),
        default_scope: str = SCOPE_ONCE,
    ) -> ApprovalResolution:
        """Register one ticket and block until it settles.

        The ticket is always removed on return; tool cancellation and the
        deadline settle it as declined with the matching flag set. An infinite
        ``timeout`` waits for the user's decision without a deadline.
        """

        identifier = ticket_id or uuid4().hex
        allowed = tuple(
            scope for scope in scopes if scope in KNOWN_SCOPES
        ) or (SCOPE_ONCE,)
        deadline = time.monotonic() + max(0.0, timeout)
        ticket = _Ticket(
            view=ApprovalTicketView(
                id=identifier,
                kind=str(kind),
                payload=payload,
                session_id=str(session_id),
                notice=str(notice),
                scopes=allowed,
                created_at=time.time(),
                expires_at=deadline,
                origin_session_id=_ORIGIN_SESSION.get(),
                default_scope=default_scope if default_scope in allowed else allowed[0],
            )
        )
        with self._lock:
            if identifier in self._tickets:
                raise ValueError(f"Duplicate approval ticket: {identifier}")
            self._tickets[identifier] = ticket
        submitted_at = time.monotonic()
        remind = ticket.view.waits_for_user
        try:
            if self._presenter is not None:
                self._presenter(identifier)
            while not ticket.event.wait(
                min(0.1, max(0.0, deadline - time.monotonic()))
            ):
                if remind and time.monotonic() - submitted_at >= REMINDER_SECONDS:
                    remind = False
                    self._remind(ticket.view)
                if cancel.is_set():
                    self._settle(
                        identifier,
                        ApprovalResolution(approved=False, cancelled=True),
                    )
                    break
                if time.monotonic() >= deadline:
                    self._settle(
                        identifier,
                        ApprovalResolution(approved=False, timed_out=True),
                    )
                    break
            with self._lock:
                resolution = ticket.resolution
            return resolution or ApprovalResolution(approved=False)
        finally:
            with self._lock:
                self._tickets.pop(identifier, None)
            observer = type(self).wait_observer
            if observer is not None:
                try:
                    observer(str(kind), time.monotonic() - submitted_at)
                except Exception:
                    pass  # Measurement never changes an approval decision.

    @classmethod
    def _remind(cls, view: ApprovalTicketView) -> None:
        observer = cls.reminder_observer
        if observer is None:
            return
        try:
            observer(view)
        except Exception:
            pass  # A reminder never changes an approval decision.

    def _settle(self, ticket_id: str, resolution: ApprovalResolution) -> bool:
        with self._lock:
            ticket = self._tickets.get(ticket_id)
            if ticket is None or ticket.event.is_set():
                return False
            ticket.resolution = resolution
            ticket.event.set()
            return True

    # ------------------------------------------------------------------
    # UI side
    def resolve(
        self,
        ticket_id: str,
        *,
        approved: bool,
        scope: str = SCOPE_ONCE,
        reason: str = "",
        data: str = "",
    ) -> bool:
        """落定一张票据; 已落定或不存在时返回 False。

        授权时的 scope 必须在票据允许的范围内, 否则视为拒绝(fail closed)。
        ``data`` 原样透传给 ApprovalResolution(票据类型自定义语义)。
        """

        with self._lock:
            ticket = self._tickets.get(ticket_id)
            if ticket is None or ticket.event.is_set():
                return False
            scope_value = str(scope or SCOPE_ONCE)
            resolved_approved = bool(approved)
            resolved_reason = str(reason or "")
            if resolved_approved and scope_value not in ticket.view.scopes:
                resolved_approved = False
                resolved_reason = "Invalid approval scope"
                scope_value = SCOPE_ONCE
            ticket.resolution = ApprovalResolution(
                approved=resolved_approved,
                scope=scope_value,
                reason=resolved_reason,
                data=str(data or ""),
            )
            ticket.event.set()
            return True

    def get_details(self, ticket_id: str) -> object | None:
        with self._lock:
            ticket = self._tickets.get(ticket_id)
            return ticket.view.payload if ticket is not None else None

    def get_notice(self, ticket_id: str) -> str:
        with self._lock:
            ticket = self._tickets.get(ticket_id)
            return ticket.view.notice if ticket is not None else ""

    def snapshot(self) -> tuple[ApprovalTicketView, ...]:
        """按提交时间排序的待审票据; 已落定的票据不再出现。"""

        with self._lock:
            pending = [
                ticket.view
                for ticket in self._tickets.values()
                if not ticket.event.is_set()
            ]
        pending.sort(key=lambda view: view.created_at)
        return tuple(pending)

    def pending_count(self) -> int:
        with self._lock:
            return sum(
                1
                for ticket in self._tickets.values()
                if not ticket.event.is_set()
            )


__all__ = [
    "APPROVAL_KIND_ATTACHMENT",
    "APPROVAL_KIND_CODING",
    "APPROVAL_KIND_GENERATION",
    "APPROVAL_KIND_MEMORY",
    "APPROVAL_KIND_WORKSPACE_BIND",
    "KNOWN_SCOPES",
    "REMINDER_SECONDS",
    "SCOPE_ALWAYS",
    "SCOPE_ONCE",
    "SCOPE_SESSION",
    "ApprovalCenter",
    "ApprovalResolution",
    "ApprovalTicketView",
]
