"""One word per task state, shared by every surface that shows a task.

The words are message ids of ``i18n/translations/task_status.py`` and are
translated in its own context (``gui/task_status_text.task_state_text``). A state
reads the same in the speaker row, the activity island, hero cards and squads,
plans, tool steps, queued messages, cards and generation lists. Pure Python:
runtime projections store these ids and the interface translates them.
"""

from __future__ import annotations

WORKING = "Working"
THINKING = "Thinking"
PLANNING = "Planning"
GENERATING = "Generating"
REVIEWING = "Reviewing"
CORRECTING = "Correcting"
SPEAKING = "Speaking"
GUIDING = "Guiding you"
PREPARING = "Preparing"
CHECKING_STATUS = "Checking task status"
CHECKING_PREVIOUS = "Checking previous request"
WAITING_FOR_YOU = "Waiting for your input"
NEEDS_INPUT = "Needs input"
WAITING_FOR_TEAMMATE = "Waiting for a teammate"
QUEUED = "Queued"
RETRYING = "Retrying"
SERVICE_BUSY = "Service busy"
PAUSED = "Paused"
READY = "Ready"
STANDING_BY = "Standing by"
COMPLETED = "Completed"
PARTIALLY_COMPLETE = "Partially complete"
INCOMPLETE = "Incomplete"
FAILED = "Failed"
NEEDS_ATTENTION = "Needs attention"
INTERRUPTED = "Interrupted"
CANCELLED = "Canceled"
PLAN_DELIVERED = "Plan delivered"
SUBMITTED_FOR_REVIEW = "Submitted for review"
VERIFIED_RESULT = "Verified result"
DONE_UNCHECKED = "Done, appearance not checked"
RESULT_UNCONFIRMED = "Result not yet confirmed"
ISSUES_FOUND = "Issues found"
CHECKS_PASSED = "Checks passed"
REPLY_DELIVERED = "Reply delivered"
NO_TEAMMATE_RESPONSE = "No teammate response"

# Activity island rows and space task rows. A running generation reads
# GENERATING (see activity_state); asset preparation, imports and other local
# work read WORKING.
ACTIVITY_STATES = {
    "pending": QUEUED, "preparing": PREPARING, "running": WORKING, "processing": WORKING,
    "submitted": WORKING, "unknown": CHECKING_STATUS, "approval": WAITING_FOR_YOU,
    "waiting_for_user": WAITING_FOR_YOU, "waiting": WAITING_FOR_YOU, "question": WAITING_FOR_YOU,
    "plan": WAITING_FOR_YOU, "success": COMPLETED, "completed": COMPLETED, "failed": FAILED,
    "error": FAILED, "incomplete": NEEDS_ATTENTION, "interrupted": INTERRUPTED, "cancelled": CANCELLED,
    "idle": STANDING_BY,
}
_GENERATION_ACTIVE = frozenset({"running", "processing", "submitted"})

# A hero's card task and its squad, wherever they are shown (hero rail, squad
# header, task plan, conversation activity).
HERO_STATES = {
    "ready": READY, "preparing": PREPARING, "guiding": GUIDING, "pending": QUEUED, "queued": QUEUED,
    "planning": PLANNING, "working": WORKING, "running": WORKING, "reviewing": REVIEWING,
    "correcting": CORRECTING, "speaking": SPEAKING, "waiting": WAITING_FOR_TEAMMATE,
    "standby": STANDING_BY, "approval": WAITING_FOR_YOU, "waiting_for_user": WAITING_FOR_YOU,
    "manual": WAITING_FOR_YOU, "review": WAITING_FOR_YOU, "paused": PAUSED, "blocked": NEEDS_ATTENTION,
    "partial": PARTIALLY_COMPLETE, "uncertain": CHECKING_PREVIOUS, "completed": COMPLETED,
    "done": COMPLETED, "failed": FAILED, "error": FAILED, "incomplete": NEEDS_ATTENTION,
    "cancelled": CANCELLED,
}

# A conversation or subagent run (``Session.run_status``).
RUN_STATES = {
    "idle": STANDING_BY, "running": WORKING, "completed": COMPLETED, "incomplete": INCOMPLETE,
    "interrupted": INTERRUPTED, "error": FAILED, "cancelled": CANCELLED, "waiting_for_user": WAITING_FOR_YOU,
}


def activity_state(kind: str, status: str) -> str:
    """The word for an activity row; empty for a status without one."""

    if kind == "generation" and status in _GENERATION_ACTIVE:
        return GENERATING
    return ACTIVITY_STATES.get(status, "")

