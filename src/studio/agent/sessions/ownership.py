"""Read-only project ownership checks shared by execution entry points."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from .. import project_context

if TYPE_CHECKING:
    from .session import Session

UNASSIGNED_ERROR = "This conversation is not linked to a file. Continue it in the current file to start a new conversation."
OTHER_PROJECT_ERROR = "This conversation belongs to another file. Continue it in the current file or open its source file before running it."


def execution_error(session: Session, resolve: Callable[[str], Session | None] | None = None) -> str:
    """Resolve child ownership through its root without granting orphan access."""
    if not project_context.capture_guard()():
        return "The Blender project changed. Return to the source file or continue this conversation in the current file."
    current_id = project_context.snapshot()[1]
    owner = session.project_id
    if session.kind == "subagent" and resolve is not None:
        root = resolve(session.root_session_id or session.parent_session_id)
        if root is None or root.kind != "chat":
            return UNASSIGNED_ERROR
        if owner and owner != root.project_id:
            return OTHER_PROJECT_ERROR
        owner = root.project_id
    if not owner:
        return UNASSIGNED_ERROR
    return "" if owner == current_id else OTHER_PROJECT_ERROR
