"""Bounded, host-authored training feedback; no model, transcript or task input."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from string import Formatter
from typing import Literal


TrainingNarrationKind = Literal["start", "success", "waiting", "error", "skipped", "complete"]
TrainingNarrationPhase = Literal["pending", "speaking", "caption", "quiet"]
TrainingValue = str | int | float | bool
_KINDS = frozenset({"start", "success", "waiting", "error", "skipped", "complete"})


@dataclass(frozen=True)
class TrainingNarrationEvent:
    """Publish only after the host accepts an action or verifies its result.

    ``step_id`` identifies the new current step, including when the sentence
    acknowledges the previous one. ``event_id`` stays stable across polling.
    Templates are authored by the training host, never supplied by a provider.
    """

    owner_id: str
    step_id: str
    event_id: str
    kind: TrainingNarrationKind
    msgid: str
    kwargs: tuple[tuple[str, TrainingValue], ...] = ()

    def __post_init__(self) -> None:
        for value, limit in ((self.owner_id, 256), (self.step_id, 128),
                             (self.event_id, 256), (self.msgid, 512)):
            if not isinstance(value, str) or not value.strip() or len(value) > limit:
                raise ValueError("Training narration requires bounded, nonempty text")
        if self.kind not in _KINDS or not isinstance(self.kwargs, tuple) or len(self.kwargs) > 8:
            raise ValueError("Invalid training narration event")
        names: set[str] = set()
        for pair in self.kwargs:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError("Training narration parameters must be immutable pairs")
            key, value = pair
            if not isinstance(key, str) or not key.isidentifier() or key in names:
                raise ValueError("Training narration parameter names must be unique identifiers")
            if type(value) not in {str, int, float, bool}:
                raise ValueError("Training narration values must be simple scalars")
            if isinstance(value, str) and len(value) > 256 or isinstance(value, float) and not isfinite(value):
                raise ValueError("Training narration values must be bounded")
            names.add(key)
        for _, field, specification, conversion in Formatter().parse(self.msgid):
            if field is not None and (field not in names or specification or conversion):
                raise ValueError("Training narration accepts named plain placeholders only")

    @property
    def task_key(self) -> str:
        return "training:" + self.owner_id


@dataclass(frozen=True)
class TrainingNarrationRhythm:
    """One visible narration frame; consumers must check owner, step and age."""

    cue_id: str
    text: str
    phase: TrainingNarrationPhase
    progress: float | None
    duration: float
    started_at: float
    observed_at: float
    owner_id: str
    step_id: str
