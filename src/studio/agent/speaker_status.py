"""Small, read-only role status derived from the existing conversation runtime."""
from __future__ import annotations

from dataclasses import dataclass


# Labels are words of studio/task_status.py, kept literal: this module loads on its own.
@dataclass(frozen=True, slots=True)
class SpeakerStatus:
    key: str
    label: str
    icon: str
    description: str


READY = SpeakerStatus("ready", "Standing by", "common/status/check_success", "Ready for your next message")
THINKING = SpeakerStatus("thinking", "Thinking", "generation/agent", "Preparing a response")
PLANNING = SpeakerStatus("planning", "Planning", "commands/plan_stages", "Preparing a plan for review")
EXECUTING = SpeakerStatus("executing", "Working", "generation/start", "Running the current task")
WAITING = SpeakerStatus("waiting", "Waiting for your input", "common/status/warning", "Review the pending request to continue")
RETRYING = SpeakerStatus("retrying", "Retrying", "context_menu/regenerate", "Waiting to send the model request again")
PAUSED = SpeakerStatus("paused", "Service busy", "common/status/warning",
                       "The model service is busy; the task retries automatically")
SPEAKER_STATUSES = (READY, THINKING, PLANNING, EXECUTING, WAITING, RETRYING, PAUSED)


def resolve_speaker_status(*, running=False, waiting=False, approval=False,
                           interaction_mode="agent", blocks=()):
    """Completed historic blocks cannot turn an idle conversation into work."""
    if waiting or approval:
        return WAITING
    if not running:
        return READY
    if blocks and getattr(blocks[-1], "kind", "") == "retry":
        # The round waits to send its request again, briefly or paused.
        return PAUSED if blocks[-1].paused else RETRYING
    if interaction_mode == "plan":
        return PLANNING
    if any(getattr(block, "kind", "") == "tool_call" and getattr(block, "status", "") == "running"
           for block in reversed(blocks)):
        return EXECUTING
    return THINKING


def speaker_row_layout(width, height, status_width):
    """Reserve status before truncating the role; all offsets stay in the row."""
    width, height = max(1.0, float(width)), max(1.0, float(height))
    avatar = min(max(1.0, height - 6.0), width)
    text_start = min(width, avatar + 12.0)
    # At the supported narrow panel sizes this retains both avatar and a short
    # role label. Tiny transient sizes clip the role first instead of overlap.
    reserve = min(max(0.0, float(status_width)), max(0.0, width - text_start))
    status_start = width - reserve
    name_end = max(text_start, status_start - min(12.0, max(0.0, status_start - text_start)))
    return text_start, name_end, status_start, width
