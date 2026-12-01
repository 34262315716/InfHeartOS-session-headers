"""Immutable, bounded companion speech on the shared narration scheduler."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CompanionNarrationEvent:
    task_id: str
    step_id: str
    event_id: str
    text: str
    actor_name: str
    avatar_path: str
    role_id: str
    state_id: str
    kind: str = "greeting"
    frequency: str = ""

    def __post_init__(self) -> None:
        for value, limit in ((self.task_id, 256), (self.step_id, 128), (self.event_id, 256),
                             (self.text, 1200), (self.actor_name, 256), (self.avatar_path, 4096),
                             (self.role_id, 256), (self.state_id, 256)):
            if not isinstance(value, str) or len(value) > limit:
                raise ValueError("Companion speech must contain bounded text")
        if not self.task_id or not self.event_id or not self.text.strip():
            raise ValueError("Companion speech needs a task, event and text")
        if self.frequency not in {"", "KEY", "STANDARD", "DETAILED"}:
            raise ValueError("Unknown companion speech frequency")
        if self.kind not in {"greeting", "handoff", "suggestion", "reply", "decision", "error", "complete"}:
            raise ValueError("Unknown companion speech event")

    @property
    def task_key(self) -> str:
        return "companion:" + self.task_id
