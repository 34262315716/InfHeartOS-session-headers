"""Immutable mailbox values shared by the service and viewport UI."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


class AccountOwnerState(Protocol):
    logged_in: bool
    account_id: str | int
    account_origin: str


@dataclass(frozen=True)
class MailTemplate:
    template_id: str
    kind: str
    title: str
    body: str
    action_label: str = ""
    action_target: str = ""


@dataclass(frozen=True)
class InboxMessage:
    message_id: str
    template_id: str
    kind: str
    title: str
    body: str
    created_at: float
    read: bool = False
    archived: bool = False
    action_label: str = ""
    action_target: str = ""


@dataclass(frozen=True)
class InboxSnapshot:
    owner_key: str = ""
    messages: tuple[InboxMessage, ...] = ()
    unread_count: int = 0
    notifications_enabled: bool = False
    revision: int = 0
    storage_error: str = ""


@dataclass(frozen=True)
class InboxToast:
    owner_key: str
    message_id: str
    title: str
    body: str = "A new message is waiting in your local mailbox."


@dataclass(frozen=True)
class StoredMessage:
    template_id: str
    created_at: float
    read: bool = False
    archived: bool = False


@dataclass
class OwnerInbox:
    messages: dict[str, StoredMessage] = field(default_factory=dict)
    milestones: dict[str, str] = field(default_factory=dict)
    notifications_enabled: bool = False
    # If both history copies are damaged, unknown milestone history must not
    # make an old completion appear to be a new first success.
    milestone_history_uncertain: bool = False
    read_only: bool = False
    storage_error: str = ""

    def copy(self) -> OwnerInbox:
        return OwnerInbox(dict(self.messages), dict(self.milestones),
                          self.notifications_enabled, self.milestone_history_uncertain,
                          self.read_only, self.storage_error)
