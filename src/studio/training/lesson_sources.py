"""Immutable, bounded teaching evidence; metadata never claims video understanding."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import re

MAX_SOURCE_DURATION = 4 * 60 * 60
MAX_SOURCE_TEXT = 32000
MAX_SOURCE_CUES = 1000
MAX_SOURCE_PARTS = 200
_HASH = re.compile(r"^[0-9a-f]{64}$")
_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,100}$")


@dataclass(frozen=True)
class SourceCue:
    id: str = ""
    start: float = 0.0
    end: float = 0.0
    text: str = ""


@dataclass(frozen=True)
class SourcePart:
    index: int = 1
    cid: str = ""
    title: str = ""
    duration: float = 0.0


@dataclass(frozen=True)
class LessonSource:
    id: str = ""
    kind: str = ""
    title: str = ""
    url: str = ""
    duration: float = 0.0
    part: int = 1
    parts: tuple[SourcePart, ...] = ()
    cues: tuple[SourceCue, ...] = ()
    cover_path: str = ""
    video_path: str = ""
    content_sha256: str = ""
    notice: str = ""
    evidence_kind: str = "metadata"

    @property
    def has_evidence(self) -> bool:
        """Only extracted text is understood here; local videos await analysis."""
        return bool(self.cues) and self.evidence_kind in {"subtitles", "text"}


def source_identity(source: LessonSource) -> str:
    """Bind cache/selection identity to origin, part and the exact acquired text."""
    evidence = [source.kind, source.url, source.title, source.duration, source.part,
                [asdict(part) for part in source.parts], source.content_sha256,
                [asdict(cue) for cue in source.cues], source.evidence_kind]
    return "source_" + hashlib.sha256(json.dumps(evidence, ensure_ascii=False, sort_keys=True,
                                                allow_nan=False).encode()).hexdigest()


def identify_source(source: LessonSource) -> LessonSource:
    return replace(source, id=source_identity(source))


def _text(value: str, limit: int, label: str) -> str:
    if not isinstance(value, str) or len(value) > limit or "\x00" in value:
        raise ValueError("Invalid source " + label)
    return value


def _time(value: float, label: str) -> float:
    if type(value) not in {int, float} or not math.isfinite(value) or not 0 <= value <= MAX_SOURCE_DURATION:
        raise ValueError("Invalid source " + label)
    return value


def validate_source(source: LessonSource) -> LessonSource:
    if not isinstance(source.kind, str) or source.kind not in {"bilibili", "file", "text"}:
        raise ValueError("Unsupported lesson source kind")
    if not isinstance(source.evidence_kind, str) or source.evidence_kind not in {"metadata", "subtitles", "text", "video"}:
        raise ValueError("Unsupported lesson evidence kind")
    _text(source.title, 500, "title")
    _text(source.url, 4096, "URL")
    _text(source.notice, 3000, "notice")
    _time(source.duration, "duration")
    if type(source.part) is not int or not 1 <= source.part <= MAX_SOURCE_PARTS:
        raise ValueError("Invalid source part")
    if not isinstance(source.content_sha256, str) or not _HASH.fullmatch(source.content_sha256):
        raise ValueError("Invalid source content hash")
    if not isinstance(source.parts, tuple) or len(source.parts) > MAX_SOURCE_PARTS:
        raise ValueError("Too many source parts")
    if not isinstance(source.cues, tuple) or len(source.cues) > MAX_SOURCE_CUES:
        raise ValueError("Too many source cues")
    indices: set[int] = set()
    for part in source.parts:
        if not isinstance(part, SourcePart) or type(part.index) is not int or not 1 <= part.index <= MAX_SOURCE_PARTS or part.index in indices:
            raise ValueError("Invalid or duplicate source part")
        indices.add(part.index)
        _text(part.title, 500, "part title")
        _text(part.cid, 40, "part identity")
        if part.cid and not part.cid.isdecimal():
            raise ValueError("Invalid source content identity")
        _time(part.duration, "part duration")
    if source.parts and source.part not in indices:
        raise ValueError("Selected source part is unavailable")
    cue_ids: set[str] = set()
    previous = -1.0
    count = 0
    for cue in source.cues:
        if not isinstance(cue, SourceCue) or not isinstance(cue.id, str) or not _ID.fullmatch(cue.id) or cue.id in cue_ids:
            raise ValueError("Invalid or duplicate source cue")
        cue_ids.add(cue.id)
        _time(cue.start, "cue start")
        _time(cue.end, "cue end")
        if cue.end < cue.start or cue.start < previous or source.duration and cue.end > source.duration + .1:
            raise ValueError("Source cues must be ordered inside the media duration")
        previous = cue.start
        _text(cue.text, 4000, "cue text")
        if not cue.text.strip():
            raise ValueError("Source cues need readable text")
        count += len(cue.text)
    if count > MAX_SOURCE_TEXT:
        raise ValueError("Source text exceeds the teaching budget")
    if source.evidence_kind in {"subtitles", "text"} and not source.cues:
        raise ValueError("Teaching text needs actual source cues")
    if source.evidence_kind in {"metadata", "video"} and source.cues:
        raise ValueError("Source evidence classification does not match its cues")
    for value in (source.cover_path, source.video_path):
        _text(value, 4096, "local path")
        if value and (not Path(value).is_absolute() or ".." in Path(value).parts):
            raise ValueError("Source assets require absolute local paths")
    if source.evidence_kind == "video" and not source.video_path:
        raise ValueError("A video source needs a local file")
    if source.id != source_identity(source):
        raise ValueError("Source identity does not match its evidence")
    return source


def source_to_payload(source: LessonSource) -> dict:
    validate_source(source)
    return {"schema_version": 1, **asdict(source)}


def source_from_payload(payload: dict) -> LessonSource:
    if not isinstance(payload, dict) or len(json.dumps(payload, allow_nan=False)) > 300000:
        raise ValueError("Invalid lesson source snapshot")
    fields = set(LessonSource.__dataclass_fields__)
    if set(payload) - fields - {"schema_version"} or type(payload.get("schema_version")) is not int or payload["schema_version"] != 1:
        raise ValueError("Unsupported lesson source snapshot")
    values = {key: value for key, value in payload.items() if key != "schema_version"}
    try:
        if not isinstance(values.get("parts", ()), (tuple, list)) or not isinstance(values.get("cues", ()), (tuple, list)):
            raise ValueError("Invalid source parts or cues")
        values["parts"] = tuple(SourcePart(**part) for part in values.get("parts", ()))
        values["cues"] = tuple(SourceCue(**cue) for cue in values.get("cues", ()))
        source = LessonSource(**values)
    except (TypeError, KeyError) as exc:
        raise ValueError("Invalid source snapshot fields") from exc
    return validate_source(source)


def select_source_range(source: LessonSource, start: float, end: float) -> LessonSource:
    """Select overlapping cues, keeping absolute video times and original cue IDs."""
    validate_source(source)
    _time(start, "range start")
    _time(end, "range end")
    if end <= start or source.duration and end > source.duration + .1:
        raise ValueError("Choose a range inside the source duration")
    cues = tuple(replace(cue, start=max(start, cue.start), end=min(end, cue.end))
                 for cue in source.cues if cue.end > start and cue.start < end)
    if source.cues and not cues:
        raise ValueError("The selected range has no teaching text")
    if source.evidence_kind == "text":
        raise ValueError("Untimed notes cannot be selected by video time")
    return validate_source(identify_source(replace(source, cues=cues)))
