"""Process-local, immutable Agent results shared by every Studio viewport.

Run boundaries own publication; polling a mutable Session cannot reliably see
two turns that finish between frames. Nothing here restores transcript history,
touches Blender data, performs I/O, or controls the execution of a task.
"""
from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass, field

from ...core.source_locations import normalize_source_locations
from ...core.task_steps import TaskStep
from ..messages import is_reference_audio, is_reference_model, is_reference_video
from ..transcript import FileBlock, ImageBlock, TextBlock, ToolCallBlock
from .narration_snapshot import NarrationAction, session_narration_snapshot


_RESULT_STATUSES = frozenset({"completed", "error", "incomplete"})
_READ_RESULT_LIMIT = 128
_MESSAGE_ID_LOCK = threading.Lock()


def _source_run_id(session) -> str:
    explicit = str(getattr(session, "source_run_id", "") or "")
    if explicit:
        return explicit
    runs = getattr(session, "source_runs", ())
    if runs and getattr(session, "run_source_locations", ()):
        latest = runs[-1]
        if (isinstance(latest, dict)
                and latest.get("created_at") == getattr(session, "started_at", None)):
            return str(latest.get("id", "") or "")
    return ""


def begin_activity_run(session) -> str:
    """Call under transcript.lock once at a new run, never on a paused resume."""
    session._activity_run_id = _source_run_id(session) or uuid.uuid4().hex
    session._activity_run_started_at = getattr(session, "started_at", None)
    session._card_action_run_id = str(getattr(session, "_next_card_action_id", "") or "")
    session._next_card_action_id = ""
    session._card_action_message_start = len(session.transcript.messages)
    if session._card_action_run_id and session.transcript.messages:
        message = session.transcript.messages[-1]
        if message.role == "user":
            message.run_id = session._activity_run_id
            message.card_action_id = session._card_action_run_id
    key = activity_run_key(session)
    session._narration_run_key = key
    session._narration_message_start = len(session.transcript.messages)
    session._narration_snapshot_cache = None
    return key


def activity_run_id(session) -> str:
    """Read a stable identity without mutating a Session in a drawing path."""
    started_at = getattr(session, "started_at", None)
    identity = str(getattr(session, "_activity_run_id", "") or "")
    if identity and getattr(session, "_activity_run_started_at", None) == started_at:
        return identity
    return _source_run_id(session) or str(started_at or 0)


def activity_run_key(session) -> str:
    return "agent:" + str(session.id) + ":" + activity_run_id(session)


def activity_message_id(message, *, create=False) -> str:
    """A non-persisted message anchor, unaffected by row deletion or retries.

    Python object ids can be reused after a removed message is collected. A
    private UUID prevents a new message from acknowledging that old result.
    Message serialization deliberately does not include private attributes.
    """
    if not create:
        return str(getattr(message, "_activity_message_id", "") or
                   (getattr(message, "message_id", "") if getattr(message, "card_action_id", "") else ""))
    with _MESSAGE_ID_LOCK:
        identifier = getattr(message, "_activity_message_id", "")
        if not identifier:
            identifier = str(getattr(message, "message_id", "") or uuid.uuid4().hex)
            message._activity_message_id = identifier
        return identifier


@dataclass(frozen=True)
class RunActivityResult:
    key: str
    session_id: str
    title: str
    status: str
    message: str
    started_at: float
    finished_at: float
    revision: str
    message_id: str = ""
    run_id: str = ""
    kind: str = "chat"
    parent_session_id: str = ""
    origin_label: str = ""
    job_id: str = ""
    task_steps: tuple[TaskStep, ...] = ()
    thumbnail_path: str = ""
    result_thumbnail_path: str = ""
    media_kind: str = ""
    narration_action: NarrationAction | None = None
    actor_name: str = "Assistant"
    avatar_path: str = "illustrations/agent/avatar"
    role_id: str = ""
    actor_name_translations: tuple[tuple[str, str], ...] = ()
    background: bool = False
    card_action_id: str = ""
    output_text: str = ""
    output_task_ids: tuple[str, ...] = ()
    _output_assets_json: str = field(default="[]", repr=False)
    _source_locations_json: str = field(default="[]", repr=False)

    @property
    def output_assets(self):
        return tuple(json.loads(self._output_assets_json))

    @property
    def source_locations(self) -> tuple[dict, ...]:
        # Existing source navigation accepts dictionaries. Returning detached
        # values keeps that interface without exposing mutable cache contents.
        return tuple(json.loads(self._source_locations_json))

    def card_result_dict(self) -> dict:
        """A local persisted return value, separate from unread Activity state."""
        return {
            "card_action_id": self.card_action_id, "key": self.key,
            "session_id": self.session_id, "run_id": self.run_id, "message_id": self.message_id,
            "title": self.title, "status": self.status, "message": self.message,
            "started_at": self.started_at, "finished_at": self.finished_at,
            "revision": self.revision, "output_text": self.output_text,
            "output_task_ids": list(self.output_task_ids),
            "output_assets": list(self.output_assets), "source_locations": list(self.source_locations),
        }

    @classmethod
    def from_card_result(cls, value):
        """Restore only host-owned output metadata; never parse tool result text."""
        if not isinstance(value, dict) or not value.get("card_action_id"):
            return None
        try:
            assets = value.get("output_assets", ())
            assets = [dict(item) for item in assets if isinstance(item, dict) and item.get("path")][:128]
            return cls(
                key=str(value["key"]), session_id=str(value["session_id"]),
                run_id=str(value["run_id"]), title=str(value.get("title", ""))[:256],
                message_id=str(value.get("message_id", ""))[:256],
                status=str(value["status"]), message=str(value.get("message", ""))[:2048],
                started_at=float(value.get("started_at", 0)), finished_at=float(value.get("finished_at", 0)),
                revision=str(value["revision"]), card_action_id=str(value["card_action_id"])[:256],
                output_text=str(value.get("output_text", ""))[:200000],
                output_task_ids=tuple(str(item)[:256] for item in value.get("output_task_ids", ())[:128]),
                _output_assets_json=json.dumps(assets, ensure_ascii=False),
                _source_locations_json=json.dumps(normalize_source_locations(value.get("source_locations")), ensure_ascii=False),
            )
        except (KeyError, TypeError, ValueError):
            return None


def card_output_asset(value):
    """Convert host-authored ToolCallBlock.output_assets, never raw tool JSON."""
    if not isinstance(value, dict) or value.get("status") != "available" or not value.get("path"):
        return None
    return {"path": str(value["path"]), "label": str(value.get("name", "")),
            "media_kind": str(value.get("type", "file")), "preview_path": str(value.get("preview_path", "")),
            "attachment_id": str(value.get("attachment_id", "")), "task_id": str(value.get("task_id", "")),
            "source_locations": normalize_source_locations(value.get("source_locations", ()))}


def capture_activity_result(session, *, card_terminal=False) -> RunActivityResult | None:
    """Freeze the completed turn while the producer still owns its Session."""
    with session.transcript.lock:
        status = str(getattr(session, "run_status", ""))
        if status not in _RESULT_STATUSES and not (
                card_terminal and getattr(session, "_card_action_run_id", "")
                and status in {"cancelled", "interrupted"}):
            return None
        final_message = None
        for message in reversed(session.transcript.messages):
            if message.role == "user":
                break
            if message.role == "assistant":
                final_message = message
                break
        preview = ""
        media_kind = ""
        card_action_id = str(getattr(session, "_card_action_run_id", "") or "")
        output_text, output_assets, output_task_ids = "", [], []
        # Only already-produced local metadata is captured. Image decoding and
        # file validation remain the presentation layer's responsibility.
        if final_message is not None:
            if card_action_id:
                final_message.card_action_id = card_action_id
                final_message.run_id = activity_run_id(session)
                output_text = "\n\n".join(str(block.text) for block in final_message.blocks
                                          if isinstance(block, TextBlock))[:200000]
                for block in final_message.blocks:
                    if isinstance(block, (ImageBlock, FileBlock)) and block.path:
                        attachment = getattr(session, "attachments", {}).get(block.attachment_id)
                        asset_kind = "image" if isinstance(block, ImageBlock) else getattr(attachment, "kind", "")
                        if not asset_kind:
                            asset_kind = next((kind for kind, predicate in (
                                ("video", is_reference_video), ("audio", is_reference_audio),
                                ("model", is_reference_model)) if predicate(block.path)), "file")
                        output_assets.append({"path": str(block.path), "label": str(getattr(block, "name", "")),
                                              "media_kind": asset_kind,
                                              "attachment_id": str(getattr(block, "attachment_id", "")),
                                              "preview_path": str(getattr(block, "preview_path", "")),
                                              "source_object": str(getattr(block, "source_object", "")),
                                              "source_asset_id": str(getattr(block, "source_asset_id", "")),
                                              "video_frame": getattr(block, "video_frame", -1),
                                              "video_time": getattr(block, "video_time", -1.),
                                              "model_structure": str(getattr(block, "model_structure", "")),
                                              "source_locations": normalize_source_locations(getattr(block, "source_locations", ()))})
            for block in final_message.blocks:
                kind = type(block).__name__
                if kind in {"ImageBlock", "FileBlock"}:
                    preview = str(getattr(block, "preview_path", "") or "")
                    if kind == "ImageBlock":
                        preview = preview or str(getattr(block, "path", "") or "")
                        media_kind = "image"
                    if preview:
                        break
        if card_action_id:
            start = max(0, int(getattr(session, "_card_action_message_start", len(session.transcript.messages))))
            for message in session.transcript.messages[start:]:
                if message.role != "assistant":
                    continue
                for block in message.blocks:
                    if not isinstance(block, ToolCallBlock):
                        continue
                    for value in block.output_assets:
                        if not isinstance(value, dict):
                            continue
                        task_id = str(value.get("task_id", ""))
                        if task_id and task_id not in output_task_ids:
                            output_task_ids.append(task_id)
                        asset = card_output_asset(value)
                        if asset and not any(item["path"] == asset["path"] for item in output_assets):
                            output_assets.append(asset)
        steps = tuple(
            TaskStep(str(item.get("id", ""))[:256],
                     str(item.get("content", ""))[:1024],
                     str(item.get("status", "pending"))[:64])
            for item in getattr(session, "todos", ())[:128]
            if isinstance(item, dict)
        )
        run_id = activity_run_id(session)
        finished_at = float(getattr(session, "finished_at", 0) or 0)
        narration = session_narration_snapshot(session, activity_run_key(session))
        return RunActivityResult(
            key=activity_run_key(session), session_id=str(session.id),
            title=str(getattr(session, "display_title", "") or "")[:256],
            status=status,
            message=str(getattr(session, "run_error", "")
                        or getattr(session, "final_result", "") or "")[:2048],
            started_at=float(getattr(session, "started_at", 0) or 0),
            finished_at=finished_at, revision=f"{run_id}:{status}:{finished_at}",
            message_id=activity_message_id(final_message, create=True) if final_message is not None else "",
            run_id=run_id, kind=str(getattr(session, "kind", "chat")),
            parent_session_id=str(getattr(session, "parent_session_id", "") or ""),
            origin_label=str(getattr(session, "origin_label", "") or "")[:256],
            job_id=str(getattr(session, "job_id", "") or ""),
            task_steps=steps, result_thumbnail_path=preview[:4096], media_kind=media_kind,
            narration_action=narration.action, actor_name=narration.actor_name,
            avatar_path=narration.avatar_path, actor_name_translations=narration.actor_name_translations,
            role_id=narration.role_id,
            background=narration.background,
            card_action_id=card_action_id, output_text=output_text,
            output_task_ids=tuple(output_task_ids[:128]),
            _output_assets_json=json.dumps(output_assets, ensure_ascii=False),
            _source_locations_json=json.dumps(normalize_source_locations(
                getattr(session, "run_source_locations", ())), ensure_ascii=False),
        )


class RunActivityRecords:
    """Keep every unread result; bound only already-read presentation payloads."""

    def __init__(self):
        self._lock = threading.Lock()
        self._records: dict[str, RunActivityResult] = {}
        self._read: dict[str, str] = {}
        self._read_payloads: dict[str, None] = {}
        self._message_keys: dict[tuple[str, str], set[str]] = {}
        self._snapshot: tuple[RunActivityResult, ...] | None = ()
        self._closed = False

    def publish(self, record: RunActivityResult | None) -> bool:
        if record is None:
            return False
        with self._lock:
            if self._closed:
                return False
            previous = self._records.get(record.key)
            if previous == record:
                return True
            if previous is not None:
                self._unindex_locked(previous)
            self._records[record.key] = record
            if record.message_id:
                self._message_keys.setdefault((record.session_id, record.message_id), set()).add(record.key)
            if record.key in self._read:
                self._read_payloads.setdefault(record.key, None)
            self._snapshot = None
            self._prune_read_locked()
            return True

    def snapshot(self) -> tuple[RunActivityResult, ...]:
        with self._lock:
            if self._snapshot is None:
                self._snapshot = tuple(self._records.values())
            return self._snapshot

    def acknowledge(self, key: str) -> bool:
        with self._lock:
            record = self._records.get(key)
            if record is None or key in self._read:
                return False
            self._read[key] = record.session_id
            self._read_payloads[key] = None
            self._prune_read_locked()
            return True

    def is_read(self, key: str) -> bool:
        with self._lock:
            return key in self._read

    def acknowledge_messages(self, session_id: str, message_ids) -> tuple[str, ...]:
        """Consume only results whose exact assistant messages became visible."""
        with self._lock:
            acknowledged = []
            for message_id in set(message_ids):
                for key in self._message_keys.get((session_id, str(message_id)), ()):
                    if key not in self._read:
                        self._read[key] = session_id
                        self._read_payloads[key] = None
                        acknowledged.append(key)
            if acknowledged:
                self._prune_read_locked()
            return tuple(acknowledged)

    def discard_sessions(self, session_ids) -> None:
        removed = set(session_ids)
        with self._lock:
            self._records = {key: record for key, record in self._records.items()
                             if record.session_id not in removed}
            self._read = {key: value for key, value in self._read.items() if value not in removed}
            self._read_payloads = {key: None for key in self._read_payloads if key in self._records}
            self._message_keys = {key: value for key, value in self._message_keys.items()
                                  if key[0] not in removed}
            self._snapshot = None

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._records.clear()
            self._read.clear()
            self._read_payloads.clear()
            self._message_keys.clear()
            self._snapshot = ()

    def _unindex_locked(self, record: RunActivityResult) -> None:
        identity = (record.session_id, record.message_id)
        keys = self._message_keys.get(identity)
        if keys is not None:
            keys.discard(record.key)
            if not keys:
                del self._message_keys[identity]

    def _prune_read_locked(self) -> None:
        # Unread work can legitimately grow throughout a long session. Do not
        # scan every unread result when another worker publishes or UI reads.
        while len(self._read_payloads) > _READ_RESULT_LIMIT:
            key = next(iter(self._read_payloads))
            del self._read_payloads[key]
            self._unindex_locked(self._records.pop(key))
            self._snapshot = None
