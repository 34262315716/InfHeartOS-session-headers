"""Bind generated instructions to frozen, actually read tutorial evidence."""
from __future__ import annotations

from .capabilities import JsonValue
from .course_types import JourneyCourse


def validate_source_grounding(course: JourneyCourse, context: dict[str, JsonValue]) -> None:
    evidence = context.get('source_evidence')
    if evidence is None:
        if any(step.source_refs for step in course.steps):
            raise ValueError('This course cites tutorial evidence that was not supplied')
        return
    if not isinstance(evidence, dict):
        raise ValueError('Invalid lesson source evidence')
    cues, frames = evidence.get('cues', []), evidence.get('frames', [])
    if not isinstance(cues, list) or not isinstance(frames, list):
        raise ValueError('Invalid lesson source evidence')
    ids = {row['id'] for row in cues + frames if isinstance(row, dict) and isinstance(row.get('id'), str)}
    if not ids:
        raise ValueError('Read subtitles or analyze video frames before creating this lesson')
    for step in course.steps:
        if not step.source_refs or not set(step.source_refs).issubset(ids):
            raise ValueError('Every tutorial step must cite evidence that was actually supplied')
