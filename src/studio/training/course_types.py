"""Immutable course data shared by legacy, chapter and generated training."""
from __future__ import annotations

from dataclasses import dataclass
import json


@dataclass(frozen=True)
class MaterialInput:
    name: str
    step_id: str
    output_id: str
    type: str


@dataclass(frozen=True)
class JourneyStep:
    id: str
    title: str
    instruction: str
    hint: str
    event: str
    target_id: str
    action_label: str
    kind: str = "practice"
    live_event: str = ""
    requires_task: bool = False
    requires_artifact: bool = False

    capability_id: str = ""
    parameters_json: str = "{}"
    depends_on: tuple[str, ...] = ()
    inputs: tuple[MaterialInput, ...] = ()
    output_id: str = ""
    output_type: str = ""
    capability_version: int = 1
    source_refs: tuple[str, ...] = ()

    @property
    def parameters(self) -> dict:
        return json.loads(self.parameters_json)

    def event_for(self, mode: str) -> str:
        return self.live_event if mode in {"live", "practice"} and self.live_event else self.event


@dataclass(frozen=True)
class JourneyCourse:
    id: str
    number: str
    title: str
    summary: str
    duration: str
    cover: str
    steps: tuple[JourneyStep, ...]
    live_supported: bool = False
    version: int = 1
    schema_version: int = 1
    goal: str = ""
    source: str = "builtin"
    revision: int = 1
