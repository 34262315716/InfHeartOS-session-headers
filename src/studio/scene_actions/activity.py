"""Plain activity snapshots and a bounded, silent viewport presentation model."""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import islice
from math import isfinite
from pathlib import Path
import time
from ..core.source_locations import normalize_source_locations, merge_source_locations
from ..core.task_steps import session_task_steps


ACTIVE_STATES = frozenset({"pending", "preparing", "running", "processing", "submitted", "unknown"})
WAITING_STATES = frozenset({"approval", "waiting_for_user", "waiting", "question", "plan"})
TERMINAL_STATES = frozenset({"success", "completed", "failed", "error", "incomplete", "cancelled", "interrupted"})
_SUCCESS_STATES = frozenset({"success", "completed"})
_ATTENTION_STATES = frozenset({"failed", "error", "incomplete", "interrupted"})


@dataclass(frozen=True)
class Activity:
    key: str
    kind: str
    title: str
    status: str
    message: str = ""
    progress: float | None = None
    created_at: float = 0.0
    finished_at: float = 0.0
    revision: str = ""
    target_id: str = ""
    can_cancel: bool = False
    source_snapshot: object = None
    source_locations: tuple = ()
    media_kind: str = ""
    thumbnail_path: str = ""
    result_thumbnail_path: str = ""
    task_steps: tuple = ()
    message_id: str = ""
    unread: bool = False
    notice_id: str = ""
    # ``None`` means the producer did not expose result readiness.  Producers
    # that know their output can set this explicitly to suppress false success
    # celebrations for terminal-but-empty runs.
    result_ready: bool | None = None
    narration_action: object = None
    actor_name: str = "Assistant"
    avatar_path: str = "illustrations/agent/avatar"
    actor_name_translations: tuple = ()
    background: bool = False
    role_id: str = ""
    generation_task_ids: tuple[str, ...] = ()
    # Only producers with a shared read-state owner set this. Legacy unread=False
    # must not suppress a newly completed result.
    acknowledged: bool = False
    # Monotonic time the conversation last produced output (any transcript
    # change); a long silence while thinking is reported, not hidden.
    feedback_at: float = 0.0

    @property
    def terminal(self):
        return self.status in TERMINAL_STATES

    @property
    def priority(self):
        if self.status in WAITING_STATES:
            return 0
        if self.status in {"failed", "error", "incomplete", "interrupted"}:
            return 1
        if self.status in ACTIVE_STATES:
            return 2
        return 3

    @property
    def token(self):
        # Streaming message/progress changes do not make a new result unread.
        return (self.key, self.status, self.revision, self.finished_at)


def known_progress(value, *, percent=False):
    """Only callers with measured progress should pass a value here."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(value):
        return None
    if percent or value > 1.0:
        value /= 100.0
    return min(1.0, max(0.0, value))


_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".exr"})
_GENERATION_LABELS = {
    "image": "Image generation", "video": "Video generation", "model": "3D generation",
    "splat": "Gaussian Splat generation",
    "audio": "Audio generation", "text": "Text generation",
}


def _get(value, name, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def _media_kind(value):
    value = str(getattr(value, "value", value) or "").lower().removesuffix("_generation")
    value = value.split("/", 1)[0]
    return "model" if value == "3d" else value if value in {"image", "video", "model", "audio", "text", "group", "splat"} else ""


def _local_image(value):
    """Only reuse existing local images; never fetch, decode video or render."""
    if not isinstance(value, (str, Path)):
        return ""
    raw = str(value).strip()
    if not raw or "://" in raw or raw.startswith(("\\\\", "//")):
        return ""
    try:
        path = Path(raw)
        return raw if path.is_absolute() and path.suffix.lower() in _IMAGE_SUFFIXES and path.is_file() else ""
    except (OSError, ValueError):
        return ""


def _first_preview(*values):
    """Inspect a small metadata budget, excluding transcripts and scene data."""
    remaining = 64

    def visit(value, depth):
        nonlocal remaining
        if value is None or remaining <= 0 or depth > 5:
            return ""
        remaining -= 1
        if isinstance(value, (str, Path)):
            return _local_image(value)
        if isinstance(value, (tuple, list)):
            children = value
        else:
            # Previews are preferred to originals, notably for video/model
            # attachments and resource groups. Do not inspect arbitrary attrs.
            children = (_get(value, key) for key in (
                "thumbnail_path", "preview_path", "path", "image_path", "items", "attachment",
                "attachments", "payload", "results", "outputs", "paths",
            ))
        for child in islice(children, 32):
            path = visit(child, depth + 1)
            if path:
                return path
        return ""

    for value in values:
        path = visit(value, 0)
        if path:
            return path
    return ""


def _reference_values(spec):
    params = _get(spec, "params", {})
    if not isinstance(params, dict):
        return ()
    return tuple(value for key, value in islice(params.items(), 64)
                 if (isinstance(value, dict) and "__asset_list__" in value)
                 or key in {"image", "image_path", "reference_images", "references", "start_image", "end_image",
                            "first_frame", "last_frame", "start_frame", "end_frame", "multi_source_media"})


def _attachment_values(value):
    return tuple(islice(value.values(), 32)) if isinstance(value, dict) else tuple(value[:32]) if isinstance(value, (list, tuple)) else ()


def _attachment_kind(values):
    kinds = {_media_kind(_get(value, "media_kind") or _get(value, "kind") or _get(value, "media_type")
                         or _get(value, "mime_type")) for value in islice(values, 32)}
    kinds.discard("")
    return next(iter(kinds)) if len(kinds) == 1 else "group" if kinds else ""


class ActivityFeed:
    """Retain recent results once, without resurrecting persisted old history."""

    def __init__(self, started_at, *, result_seconds=30.0):
        self.started_at = started_at
        self.result_seconds = result_seconds
        self._order = {}
        self._next_order = 0
        self._terminal = {}
        self._acknowledged = set()
        self._seen_terminal_tokens = set()
        self._last_tokens = {}
        self._observed_active = set()
        self._completed_forge_tasks = set()
        self._recent = {}
        self._completion = {}
        self._attention = {}
        self._dismissed_attention = set()
        # Unfinished work the user moved out of the summary, by exact token: a
        # state change (finished, failed, asking again) brings it back.
        self._set_aside = {}
        # Keys seen queued or running during this feed. A wait never seen
        # running here began before the feed, in an earlier session.
        self._seen_active = set()
        # Earlier waits the user moved back into the summary, by exact token.
        self._kept_current = {}
        self.items = ()

    def set_aside(self, item: Activity) -> bool:
        """Move unfinished work out of the summary without changing the work."""
        if item.terminal or not item.key:
            return False
        self._set_aside[item.key] = item.token
        return True

    def move_back(self, item: Activity) -> bool:
        """Return set-aside work, or an earlier wait, to the summary."""
        self._set_aside.pop(item.key, None)
        if item.status in WAITING_STATES:
            self._kept_current[item.key] = item.token
        return True

    def is_set_aside(self, item: Activity) -> bool:
        return self._set_aside.get(item.key) == item.token

    def is_earlier(self, item: Activity) -> bool:
        """A wait left from an earlier session no longer claims the summary."""
        return (item.status in WAITING_STATES and 0 < item.created_at < self.started_at
                and item.key not in self._seen_active and self._kept_current.get(item.key) != item.token)

    def _clearable(self, key: str) -> bool:
        return key not in self._terminal and key not in self._attention

    def clearable_recent(self) -> bool:
        return any(self._clearable(key) for key in self._recent)

    def clear_recent(self) -> None:
        """Forget finished records already read; unread results and reminders stay."""
        for key in tuple(self._recent):
            if self._clearable(key):
                del self._recent[key]

    def forget(self, key: str) -> bool:
        """Drop one read, finished record from the lists; its source is untouched."""
        if not self._clearable(key):
            return False
        removed = self._recent.pop(key, None) is not None
        return self._completion.pop(key, None) is not None or removed

    @property
    def unread_items(self):
        """Unopened results outlive their brief prominent presentation."""
        return tuple(sorted((item for item, _ in self._terminal.values()),
                            key=lambda item: (item.priority, self._order[item.key], item.key)))

    @property
    def recent_items(self):
        """At most 20 current-session terminal snapshots, including read ones."""
        return tuple(sorted(self._recent.values(), key=self._recent_order, reverse=True))

    @property
    def attention_items(self):
        """Reading an error does not resolve it or dismiss its reminder."""
        return tuple(sorted(self._attention.values(),
                            key=lambda item: (item.priority, self._order.get(item.key, 0), item.key)))

    def completion_items(self, now):
        """Brief success feedback survives acknowledgement; uses update's wall clock."""
        return tuple(item for item, appeared in sorted(self._completion.values(),
                     key=lambda value: (value[1], value[0].key), reverse=True)
                     if 0 <= now - appeared < 4.0)

    def dismiss_attention(self, key, token=None):
        """Dismiss this exact failure reminder without removing its recent record."""
        item = self._attention.get(key)
        if item is None or token is not None and item.token != token:
            return False
        self._dismissed_attention.add(item.token)
        self._attention.pop(key, None)
        return True

    def _recent_order(self, item):
        return (item.finished_at or item.created_at, self._order.get(item.key, 0), item.key)

    def _observe_result_surfaces(self, item, now):
        key = item.key
        if not item.terminal:
            # A same-key retry must never expose the old attempt's controls.
            self._recent.pop(key, None)
            self._completion.pop(key, None)
            self._attention.pop(key, None)
            return
        token = item.token
        fresh = (token not in self._seen_terminal_tokens and
                 (item.unread or key in self._observed_active or item.finished_at >= self.started_at))
        if item.acknowledged or token in self._acknowledged:
            item = replace(item, acknowledged=True, unread=False)
        previous = self._recent.get(key)
        if fresh or previous is not None and previous.token == token:
            self._recent[key] = item
        elif previous is not None:
            self._recent.pop(key, None)
        completed = self._completion.get(key)
        if fresh and item.status in _SUCCESS_STATES and item.result_ready is not False:
            self._completion[key] = (item, now)
        elif completed is not None:
            if completed[0].token == token:
                self._completion[key] = (item, completed[1])
            else:
                self._completion.pop(key, None)
        attention = self._attention.get(key)
        if item.status not in _ATTENTION_STATES or token in self._dismissed_attention:
            self._attention.pop(key, None)
        elif fresh or attention is not None and attention.token == token:
            self._attention[key] = item
        elif attention is not None:
            self._attention.pop(key, None)

    def update(self, records, now):
        by_key = {}
        for item in records:
            if not item.key or item.status not in ACTIVE_STATES | WAITING_STATES | TERMINAL_STATES:
                continue
            previous = by_key.get(item.key)
            if previous is None or item.priority < previous.priority:
                by_key[item.key] = item
        # Forge and StudioHistory describe the same submitted generation. The
        # current Forge owns its navigation; a completed Forge task must not
        # reappear as a new history result after its draft/result is replaced.
        # Remember exact task IDs for this feed's lifetime, including tasks
        # whose history row has not arrived yet. Unfinished tasks may still
        # pass back to history if their Forge owner disappears.
        forge_tasks = set()
        for item in by_key.values():
            if item.kind == "forge" and item.target_id:
                forge_tasks.add(item.target_id)
                if item.terminal:
                    self._completed_forge_tasks.add(item.target_id)
            elif item.kind == "action_card":
                # One card owns its image/model stages. Keep history as the
                # fallback only when an unfinished card owner disappears.
                forge_tasks.update(item.generation_task_ids)
                if item.terminal:
                    self._completed_forge_tasks.update(item.generation_task_ids)
        for task_id in forge_tasks | self._completed_forge_tasks:
            key = "generation:" + task_id
            by_key.pop(key, None)
            self._terminal.pop(key, None)
        for key, item in by_key.items():
            if key not in self._order:
                self._order[key] = self._next_order
                self._next_order += 1
            self._observe_result_surfaces(item, now)
            if item.status in ACTIVE_STATES:
                self._seen_active.add(key)
            if not item.terminal:
                self._observed_active.add(key)
                self._terminal.pop(key, None)
            elif item.acknowledged:
                self._terminal.pop(key, None)
                self._acknowledged.add(item.token)
                self._seen_terminal_tokens.add(item.token)
                self._observed_active.discard(key)
            elif self._last_tokens.get(key) != item.token:
                self._terminal.pop(key, None)
                fresh = item.unread or key in self._observed_active or item.finished_at >= self.started_at
                if fresh and item.status != "cancelled" and item.token not in self._seen_terminal_tokens:
                    self._terminal[key] = (item, now)
                self._seen_terminal_tokens.add(item.token)
                self._observed_active.discard(key)
            elif key in self._terminal:
                # Outputs can arrive after the terminal status. Refresh preview
                # metadata without restarting its emphasis or unread lifetime.
                self._terminal[key] = (item, self._terminal[key][1])
            self._last_tokens[key] = item.token
        current = [item for item in by_key.values() if not item.terminal]
        for key, (item, appeared) in tuple(self._terminal.items()):
            if ((item.kind in {"local", "forge", "notice", "refinement", "action_card", "asset_preparation"} and key not in by_key)
                    or item.token in self._acknowledged):
                del self._terminal[key]
            elif now - appeared < self.result_seconds:
                current.append(item)
        self.items = tuple(sorted(current, key=lambda item: (item.priority, self._order[item.key], item.key)))
        # Producers keep read current-session records in `records`. A missing
        # owner (deleted task/session or replaced local draft) is not actionable.
        # Owned generation rows were already removed from by_key above, so this
        # also deduplicates all result surfaces through the same ownership rule.
        for surface in (self._recent, self._completion, self._attention):
            for key in surface.keys() - by_key.keys():
                del surface[key]
        for marks in (self._set_aside, self._kept_current):
            for key, token in tuple(marks.items()):
                item = by_key.get(key)
                if item is None or item.token != token:
                    del marks[key]
        for key, (_, appeared) in tuple(self._completion.items()):
            if now - appeared >= 4.0:
                del self._completion[key]
        for item in self.recent_items[20:]:
            self._recent.pop(item.key, None)
        # Keep rich records only for live sources and unread results. Seen
        # terminal identities last until close so a source reload cannot turn
        # an old or acknowledged result into a new notification.
        keep = set(by_key) | set(self._terminal)
        self._order = {key: value for key, value in self._order.items() if key in keep}
        self._last_tokens = {key: value for key, value in self._last_tokens.items() if key in keep}
        self._observed_active.intersection_update(keep)
        self._seen_active.intersection_update(keep)
        return self.items

    def acknowledge(self, key):
        item = self._terminal.get(key, (None, 0))[0]
        if item is not None:
            self._acknowledged.add(item.token)
            self._terminal.pop(key, None)
            self.items = tuple(value for value in self.items if value.key != key)
            # These surfaces retain their purpose after read state changes:
            # recent navigation, a finite success signal, and unresolved errors.
            for surface in (self._recent, self._attention):
                value = surface.get(key)
                if value is not None and value.token == item.token:
                    surface[key] = replace(value, acknowledged=True, unread=False)
            completed = self._completion.get(key)
            if completed is not None and completed[0].token == item.token:
                self._completion[key] = (replace(completed[0], acknowledged=True, unread=False), completed[1])

    def clear_results(self):
        for item in self.unread_items:
            self.acknowledge(item.key)

    def close(self):
        self.items = ()
        self._order.clear()
        self._terminal.clear()
        self._last_tokens.clear()
        self._observed_active.clear()
        self._acknowledged.clear()
        self._seen_terminal_tokens.clear()
        self._completed_forge_tasks.clear()
        self._recent.clear()
        self._completion.clear()
        self._attention.clear()
        self._dismissed_attention.clear()
        self._set_aside.clear()
        self._seen_active.clear()
        self._kept_current.clear()


def history_activity(item, *, can_cancel=False, include_previews=True):
    identifier = str(item.task_id or "")
    if not identifier or getattr(item, "is_debug_fixture", False) or not getattr(item, "show_in_panel", True):
        return None
    # StudioHistory is the business state: SUBMITTED remains active after the
    # local worker finishes, and estimated elapsed-time progress is not used.
    value = getattr(item, "progress", None)
    progress = known_progress(value) if value and item.status not in {"submitted", "unknown"} else None
    spec = getattr(item, "spec", None)
    media_kind = _media_kind(_get(spec, "generation_type"))
    outputs = getattr(item, "outputs", ())
    if not media_kind:
        media_kind = next((_media_kind(output[0]) for output in islice(outputs, 32)
                           if isinstance(output, (tuple, list)) and len(output) == 2 and _media_kind(output[0])), "")
    model = str(getattr(item, "model", "") or "")
    message = str(getattr(item, "error_message", "") or getattr(item, "progress_message", ""))
    if model and model != message:
        message = "\n".join(value for value in (message, model) if value)
    return Activity(
        "generation:" + identifier, "generation", _GENERATION_LABELS.get(media_kind, "Generation task"), str(item.status),
        message,
        progress, float(getattr(item, "created_at", 0) or 0), float(getattr(item, "finished_at", 0) or 0),
        target_id=identifier, can_cancel=bool(can_cancel and item.status in ACTIVE_STATES - {"submitted", "unknown"}),
        source_locations=tuple(normalize_source_locations(getattr(getattr(item, "spec", None), "source_locations", ()))),
        media_kind=media_kind, thumbnail_path=_first_preview(_reference_values(spec)) if include_previews else "",
        result_thumbnail_path=_first_preview(outputs) if include_previews else "",
        result_ready=bool(outputs) if item.status in TERMINAL_STATES else None,
    )


def session_activity(session, *, running=False, waiting=False, approval=False, run_key=""):
    """Call under transcript.lock; do not carry transcript blocks into draw."""
    status = "approval" if approval else "waiting_for_user" if waiting else "running" if running else str(session.run_status)
    steps = session_task_steps(session)
    current = next((item for item in steps if item.status == "in_progress"), None)
    message = current.content if current else ""
    if approval:
        message = "Review the pending request to continue"
    elif waiting:
        message = "Open the conversation to provide the requested input"
    if status in TERMINAL_STATES:
        message = str(getattr(session, "run_error", "") or getattr(session, "final_result", ""))
    attachments = _attachment_values(getattr(session, "attachments", ()))
    narration = None
    feedback_at = 0.0
    if getattr(session, "transcript", None) is not None:
        from ..agent.runtime.activity_records import activity_run_key
        from ..agent.runtime.narration_snapshot import session_narration_snapshot
        run_key = run_key or activity_run_key(session)
        narration = session_narration_snapshot(session, run_key)
        version = getattr(session.transcript, "version", None)
        observed = session.__dict__.get("_activity_feedback")
        if observed is None or observed[0] != version:
            observed = session._activity_feedback = (version, time.monotonic())
        feedback_at = observed[1]
    return Activity(
        run_key or "agent:" + str(session.id), "agent", str(session.display_title or "AGENT"), status,
        message, None, float(getattr(session, "started_at", 0) or 0), float(getattr(session, "finished_at", 0) or 0),
        revision=str(getattr(session, "started_at", "")), target_id=str(session.id),
        can_cancel=bool(running and not approval and not waiting and not getattr(session, "job_id", "")),
        source_locations=tuple(normalize_source_locations(getattr(session, "run_source_locations", ()) or
                                                          getattr(session, "source_locations", ()))),
        media_kind=_attachment_kind(attachments), thumbnail_path=_first_preview(attachments),
        result_thumbnail_path=_first_preview(getattr(session, "result_thumbnail_path", ""),
                                             getattr(session, "results", ())),
        task_steps=steps,
        narration_action=getattr(narration, "action", None),
        actor_name=getattr(narration, "actor_name", "Assistant"),
        avatar_path=getattr(narration, "avatar_path", "illustrations/agent/avatar"),
        role_id=getattr(narration, "role_id", ""),
        actor_name_translations=getattr(narration, "actor_name_translations", ()),
        background=getattr(narration, "background", bool(getattr(session, "job_id", ""))),
        result_ready=(bool(getattr(session, "result_thumbnail_path", ""))
                      or bool(getattr(session, "final_result", ""))) if status in TERMINAL_STATES else None,
        feedback_at=feedback_at,
    )


def agent_result_activity(result):
    """Adapt a frozen run result; the next run cannot overwrite this identity."""
    return Activity(
        result.key, "agent", result.title, result.status, result.message,
        created_at=result.started_at, finished_at=result.finished_at,
        revision=result.revision, target_id=result.session_id,
        source_locations=tuple(normalize_source_locations(result.source_locations)),
        media_kind=result.media_kind, thumbnail_path=result.thumbnail_path,
        result_thumbnail_path=result.result_thumbnail_path, task_steps=result.task_steps,
        message_id=result.message_id, unread=True,
        narration_action=getattr(result, "narration_action", None),
        actor_name=getattr(result, "actor_name", "Assistant"),
        avatar_path=getattr(result, "avatar_path", "illustrations/agent/avatar"),
        role_id=getattr(result, "role_id", ""),
        actor_name_translations=getattr(result, "actor_name_translations", ()),
        background=bool(getattr(result, "background", False) or getattr(result, "job_id", "")
                        or getattr(result, "origin_label", "")),
        result_ready=(bool(result.result_thumbnail_path) or bool(result.message))
        if result.status in TERMINAL_STATES else None,
    )


def notification_activity(notice):
    """Explicit notices share the island, without pretending to run a task."""
    if notice.presentation != "activity" or notice.dismissed_at is not None:
        return None
    status = {"error": "error", "warning": "incomplete"}.get(notice.severity, "completed")
    return Activity(
        "notice:" + notice.id, "notice", notice.title, status, notice.body,
        created_at=notice.created_at, finished_at=notice.created_at,
        revision=notice.revision,
        target_id=notice.target_id, notice_id=notice.id, unread=True,
    )


def status_activity(value, *, kind):
    """Adapt local action snapshots without importing their services."""
    if value is None:
        return None
    get = value.get if isinstance(value, dict) else lambda name, default=None: getattr(value, name, default)
    identifier = str(get("id", "") or get("request_id", "") or kind)
    status = str(get("status", "idle"))
    attachments = _attachment_values(get("attachments", ()))
    source = get("source_snapshot")
    payload = _get(source, "payload")
    return Activity(
        f"{kind}:{identifier}", kind, str(get("title", "") or "Master Move"),
        status, str(get("message", "") or get("error", "")), known_progress(get("progress")),
        float(get("created_at", 0) or 0), float(get("finished_at", 0) or 0),
        revision=str(get("result_id", "") or get("revision", "")),
        target_id=str(get("target_session_id", "") or get("session_id", "") or get("task_id", "")),
        can_cancel=bool(get("can_cancel", False)),
        source_snapshot=get("source_snapshot"),
        source_locations=tuple(merge_source_locations(get("source_locations", ()), getattr(get("source_snapshot"), "source_locations", ()))),
        media_kind=_media_kind(get("media_kind") or get("generation_type") or _get(payload, "media_kind"))
                   or _attachment_kind(attachments),
        thumbnail_path=_first_preview(get("thumbnail_path"), get("preview_path"), get("attachment"), attachments, payload),
        result_thumbnail_path=_first_preview(get("result_thumbnail_path"), get("results"), get("outputs"), get("result")),
        generation_task_ids=tuple(dict.fromkeys(str(item) for item in get("generation_task_ids", ()) if item)),
        task_steps=tuple(get("task_steps", ()) or ()), result_ready=get("result_ready"),
        unread=bool(get("unread", False)), acknowledged=bool(get("acknowledged", False)),
    )
