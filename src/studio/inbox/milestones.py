"""Freeze action owners and deliver mail only at committed success boundaries."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Iterable

from ...logger import logger

if TYPE_CHECKING:
    from .service import AccountOwnerState


_generation_owners: OrderedDict[str, str] = OrderedDict()
_generation_lock = RLock()
_MAX_PENDING_GENERATIONS = 4096


def capture_owner(state: AccountOwnerState | None = None) -> str:
    # Account imports task_sync, which imports this bridge. Resolve the mailbox
    # and optional Account singleton only after that initialization is complete.
    try:
        from .service import owner_key_from_state
        if state is None:
            from ..account import Account
            state = Account.get_instance()
        return owner_key_from_state(state)
    except Exception:
        # Mail is ancillary: a temporarily unavailable account must never block
        # a generation, scene transaction or an explicit local file export.
        logger.warning("Could not capture mailbox action owner", exc_info=True)
        return ""


def freeze_generation_owner(task_id: str, owner_key: str) -> None:
    """Only newly submitted tasks enroll; restored history never backfills mail."""
    if not task_id or not owner_key:
        return
    with _generation_lock:
        _generation_owners.setdefault(task_id, owner_key)
        while len(_generation_owners) > _MAX_PENDING_GENERATIONS:
            _generation_owners.popitem(last=False)


def forget_generation_owner(task_id: str) -> None:
    with _generation_lock:
        _generation_owners.pop(task_id, None)


def record_milestone(owner_key: str, milestone_id: str, event_id: str) -> bool:
    if not owner_key or not event_id:
        return False
    # See capture_owner: this import would form a cycle during Account startup.
    try:
        from .service import get_inbox_service
        return get_inbox_service().record_success(owner_key, milestone_id, event_id)
    except Exception:
        # The primary operation has already committed. Do not turn successful
        # work into an error just because optional mailbox delivery failed.
        logger.warning("Could not deliver local milestone mail", exc_info=True)
        return False


def record_saved_generation(task_id: str, outputs: Iterable[tuple[str, str]]) -> bool:
    with _generation_lock:
        owner_key = _generation_owners.get(task_id, "")
    if not owner_key:
        return False
    try:
        paths = [Path(path) for _mime, path in outputs if path]
        if not paths or any(not path.is_file() or path.stat().st_size <= 0 for path in paths):
            return False
    except (OSError, TypeError, ValueError):
        return False
    with _generation_lock:
        # Cancellation can happen while filesystem checks are in progress.
        if _generation_owners.get(task_id) != owner_key:
            return False
        delivered = record_milestone(owner_key, "generation_saved", task_id)
        if delivered:
            _generation_owners.pop(task_id, None)
        return delivered


def reset_generation_owners() -> None:
    """Discard session-only registrations when the add-on is disabled."""
    with _generation_lock:
        _generation_owners.clear()
