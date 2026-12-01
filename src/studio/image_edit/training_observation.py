"""Opt-in, document-scoped observations of completed local editor actions.

The training controller owns persistence and lesson progression. This bounded
in-memory journal only reports successful operations; it never starts an edit,
exports a file, or changes a document. Sequence numbers are local to one watch.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal


EditorTrainingAction = Literal["edit", "undo", "redo", "export_png", "save_project", "apply_target"]


@dataclass(frozen=True)
class EditorTrainingEvent:
    sequence: int
    document_id: str
    action: EditorTrainingAction
    revision: int
    output_path: str = ""
    label: str = ""


@dataclass(frozen=True)
class EditorTrainingSnapshot:
    document_id: str
    sequence: int
    revision: int
    visible: bool
    events: tuple[EditorTrainingEvent, ...]


class EditorTrainingObservation:
    """Keep only events for the explicitly watched document, in success order."""

    def __init__(self, document_id: str) -> None:
        if not document_id:
            raise ValueError("A training observation requires a document identity")
        self.document_id = document_id
        self.sequence = 0
        self.revision = 0
        self._events: deque[EditorTrainingEvent] = deque(maxlen=64)

    def record(self, document_id: str, action: EditorTrainingAction, revision: int,
               *, output_path: str = "", label: str = "") -> None:
        if document_id != self.document_id:
            return
        self.sequence += 1
        self.revision = revision
        self._events.append(EditorTrainingEvent(
            self.sequence, document_id, action, revision, output_path, label,
        ))

    def snapshot(self, *, visible: bool, revision: int | None = None) -> EditorTrainingSnapshot:
        return EditorTrainingSnapshot(
            self.document_id, self.sequence,
            self.revision if revision is None else revision, visible, tuple(self._events),
        )
