"""Task state words in their own translation context; other labels read as before."""

from __future__ import annotations

from ...i18n import _T
from ...i18n.translations.task_status import CONTEXT, MESSAGES

_WORDS = frozenset(row[0] for row in MESSAGES)


def task_state_text(label: str) -> str:
    """Translate a task state word (``studio/task_status.py``) or any other label."""

    return _T(label, CONTEXT) if label in _WORDS else _T(label)
