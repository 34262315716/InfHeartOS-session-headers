"""Bounded, event-driven commentary for real Agent activity.

Producers supply immutable semantic snapshots. This policy never reads tool
arguments/results, transcripts, Blender data or files. UI translation belongs
on the main thread. Commentary controls never control the underlying task.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from time import monotonic

from .narration_phrases import NARRATION_MSGIDS, PHRASES
from .narration_semantics import reading_seconds, safe_phrase
from .training_narration import TrainingNarrationEvent
from .companion_narration import CompanionNarrationEvent

_ACTIVE = frozenset({"pending", "preparing", "running", "processing", "submitted", "unknown"})
_WAITING = frozenset({"approval", "waiting_for_user", "waiting", "question", "plan"})
_SUCCESS = frozenset({"success", "completed"})
_TERMINAL = _SUCCESS | {"failed", "error", "incomplete", "interrupted", "cancelled"}
_INTERVALS = {"KEY": 12.0, "STANDARD": 4.5, "DETAILED": 3.0}
_QUEUE_LIFETIME = 15.0
_COMPLETION_READING = 3.0
_COMPLETION_FADE = .25
_AUDIO_PENDING_LIMIT = 3.0
_AUDIO_PLAYING_LIMIT = 20.0
_TEXT_REVEAL_LIMIT = 20.0
_ACTION_STAGES = {
    "inspect": "understand", "search": "understand", "plan": "plan",
    "generate": "execute", "edit": "execute", "verify": "verify",
    "delegate": "execute", "organize": "execute", "execute": "execute",
    "observe": "understand", "control": "execute", "code": "execute", "point": "plan",
}
@dataclass(frozen=True)
class NarrationPreferences:
    mode: str = "DIALOG"  # OFF, STATUS, DIALOG, IMMERSIVE
    frequency: str = "STANDARD"  # OFF, KEY, STANDARD, DETAILED
    celebration: str = "LIGHT"
    sound: bool = False
    tone: str = "LIVELY"  # PROFESSIONAL, LIVELY, ENERGETIC; independent of rate
    completion_duration: str = "8"  # 5, 8, 12, MANUAL


@dataclass(frozen=True)
class NarrationCue:
    task_key: str
    stage: str
    title: str
    msgid: str
    kwargs: tuple[tuple[str, object], ...] = ()
    terminal: bool = False
    outcome: str = ""
    actor_name: str = "InfHeartOS"
    avatar_path: str = ""
    created_at: float = 0.0
    expires_at: float = 0.0
    replayed: bool = False
    priority: int = 2
    event_id: tuple = ()
    actor_name_translations: tuple[tuple[str, str], ...] = ()
    emotion: str = "CALM"
    semantic: tuple = ()
    role_id: str = ""
    source: str = "agent"

    def reading_duration(self, text=None):
        return reading_seconds(self.text if text is None else text, important=self.priority < 2)

    def format(self, translate, *, locale="") -> str:
        """Call with the shared _T from the main-thread presentation layer."""
        kwargs = dict(self.kwargs)
        if locale:
            names = dict(self.actor_name_translations)
            kwargs["actor"] = names.get(locale, names.get(locale.split("_", 1)[0], self.actor_name))
        return translate(self.msgid).format(**kwargs)

    @property
    def text(self) -> str:
        """English compatibility view; translated UIs use format(_T)."""
        return self.msgid.format(**dict(self.kwargs))


@dataclass(frozen=True)
class _Observation:
    status: str
    action: tuple[str, str, str, str, str, str, int]
    todos: tuple[tuple[str, str], ...]
    ready: bool
    current_goal: str
    next_goal: str
    step_goals: tuple[tuple[str, str], ...]


@dataclass
class _CompletionPresentation:
    minimum_until: float
    reading_until: float
    manual: bool = False
    reported: bool = False
    ready_at: float | None = None
    text_complete: bool = True
    text_wait_at: float = 0.0
    audio_state: str = "finished"
    audio_wait_at: float = 0.0
    playing_at: float | None = None
    hold_seconds: float = 0.0
    timed_out: bool = False


def _get(value, name, default=""):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def _label(value, fallback="", limit=80):
    return " ".join(str(value or "").split())[:limit] or fallback


def _action(value):
    if isinstance(value, (tuple, list)) and len(value) >= 3:
        identifier, category, state = value[:3]
        subject, goal, fact, count = (*value[3:7], "", "", "", 0)[:4]
    else:
        identifier = _get(value, "id", _get(value, "identifier", ""))
        category, state = _get(value, "category"), _get(value, "state")
        subject, goal = _get(value, "subject"), _get(value, "goal")
        fact, count = _get(value, "fact"), _get(value, "count", 0)
    category, state = str(category or "").lower(), str(state or "").lower()
    valid_fact = fact == "imported" and type(count) is int and 0 < count <= 256 and state == "completed"
    return (str(identifier or "")[:256], category if category in _ACTION_STAGES else "execute", state,
            safe_phrase(subject, limit=48), safe_phrase(goal), "imported" if valid_fact else "", count if valid_fact else 0)


def _safe_goal(value):
    """Compatibility helper: a short intention, never a result assertion."""
    return safe_phrase(value)


def _snapshot(event):
    source_steps = tuple(_get(event, "task_steps", ()) or ())[:128]
    todos = tuple((str(_get(step, "identifier", _get(step, "id", "")))[:256],
                   str(_get(step, "status", "pending"))) for step in source_steps)
    goals = tuple((identifier, _safe_goal(_get(step, "content")))
                  for (identifier, _), step in zip(todos, source_steps))
    current = next((index for index, (_, state) in enumerate(todos) if state == "in_progress"), None)
    goal = goals[current][1] if current is not None else ""
    next_goal = next((goals[index][1] for index, (_, state) in enumerate(todos)
                      if state == "pending" and (current is None or index > current)), "")
    return _Observation(str(_get(event, "status", "")).lower(),
                        _action(_get(event, "narration_action", None)), todos,
                        (_get(event, "result_ready", False) is True
                         and not any(state in {"pending", "in_progress"} for _, state in todos)),
                        goal, next_goal, goals)


def stage_for_status(status: str) -> str:
    status = str(status or "").lower()
    if status in _WAITING:
        return "confirm"
    if status in _SUCCESS:
        return "complete"
    if status in _TERMINAL:
        return "attention"
    return "execute" if status in {"running", "processing", "submitted"} else "understand"


class NarrationController:
    """Latest useful event wins; historical terminals never become a broadcast.

    update_many consumes snapshots during the owner's normal polling step; tick
    handles time while drawing. Only current occupies screen space. The queue
    retains at most three tasks, one recent sentence per task. read_keys are the
    shared activity service's exact run identities, never session identities.
    """

    def __init__(self):
        self._observations: dict[str, _Observation] = {}
        self._active_seen: set[str] = set()
        self._terminal_seen: set[tuple] = set()
        self._muted_terminal: set[str] = set()
        self._ready_terminal: set[str] = set()
        self._read_keys: set[str] = set()
        self._pending: dict[str, NarrationCue] = {}
        self._history: tuple[NarrationCue, ...] = ()
        self._current: NarrationCue | None = None
        self._preferences = NarrationPreferences()
        self._enabled = True
        self._paused = False
        self._wake = False
        self._resume_pending = False
        self._resume_key = ""
        self._last_emit_at = float("-inf")
        self._last_tick_at: float | None = None
        self._foreground_key = ""
        self._phrase_counts: dict[tuple, int] = {}
        self._last_semantic: dict[str, tuple] = {}
        self._localized_key: tuple | None = None
        self._reading_duration = 0.0
        self._completion: _CompletionPresentation | None = None
        self._training_owners: dict[str, str] = {}
        self._training_seen: dict[tuple[str, str, str], None] = {}
        self._companion_owners: dict[str, str] = {}
        self._companion_seen: dict[tuple[str, str], None] = {}

    def clear_companion(self, task_id: str) -> None:
        key = "companion:" + task_id
        self._companion_owners.pop(key, None)
        self._pending.pop(key, None)
        self._history = tuple(cue for cue in self._history if cue.task_key != key)
        if self._current is not None and self._current.task_key == key:
            self._current = None
            self._completion = None

    def offer_companion(self, event: CompanionNarrationEvent,
                        preferences: NarrationPreferences | None = None, *,
                        now: float | None = None) -> bool:
        now = self._now(now)
        token = (event.task_id, event.event_id)
        if token in self._companion_seen:
            return False
        self._companion_seen[token] = None
        while len(self._companion_seen) > 256:
            self._companion_seen.pop(next(iter(self._companion_seen)))
        previous = self._companion_owners.get(event.task_key)
        if previous is not None and previous != event.step_id:
            self.clear_companion(event.task_id)
        self._companion_owners[event.task_key] = event.step_id
        while len(self._companion_owners) > 16:
            self.clear_companion(next(iter(self._companion_owners)).removeprefix("companion:"))
        if preferences is not None:
            self._preferences = preferences
            self._enabled = preferences.mode != "OFF" and preferences.frequency != "OFF"
        if not self._enabled or self._paused:
            return False
        if (event.frequency or self._preferences.frequency) == "KEY" and event.kind in {"greeting", "suggestion", "handoff"}:
            return False
        # Text is a value, never a format string: custom names may contain braces.
        cue = NarrationCue(task_key=event.task_key, stage="attention" if event.kind == "error" else
            "complete" if event.kind == "complete" else "execute", title="Companion task",
            msgid="{line}", kwargs=(("line", event.text),), actor_name=event.actor_name,
            avatar_path=event.avatar_path, role_id=event.role_id, source="companion",
            created_at=now, expires_at=now + _QUEUE_LIFETIME,
            terminal=event.kind == "complete", outcome="success" if event.kind == "complete" else "",
            priority=0 if event.kind in {"error", "decision"} else 1 if event.kind in {"complete", "reply"} else 2,
            event_id=token, emotion="CONCERNED" if event.kind == "error" else "CALM")
        self._queue(cue)
        return True

    @property
    def current(self):
        return self._current

    def _finished_result_visible(self):
        return bool(self._current and self._current.terminal and self._current.outcome == "success")

    @property
    def paused(self):
        return self._paused

    @property
    def pending_count(self):
        return len(self._pending)

    @property
    def history(self):
        return self._history

    @staticmethod
    def _now(now):
        value = monotonic() if now is None else float(now)
        if not isfinite(value):
            raise ValueError("Commentary time must be finite")
        return value

    def reset(self):
        self.__init__()

    close = reset

    def clear_training(self, owner_id: str) -> None:
        """Forget one lesson's presentation without touching any Agent run."""
        key = "training:" + owner_id
        self._training_owners.pop(key, None)
        self._pending.pop(key, None)
        self._history = tuple(cue for cue in self._history if cue.task_key != key)
        self._training_seen = {identity: value for identity, value in self._training_seen.items()
                               if identity[0] != owner_id}
        if self._current is not None and self._current.task_key == key:
            self._current = None
            self._completion = None

    def offer_training(self, event: TrainingNarrationEvent,
                       preferences: NarrationPreferences | None = None, *,
                       now: float | None = None) -> bool:
        """Queue a verified host event; drawing owns when it becomes visible."""
        now = self._now(now)
        identity = (event.owner_id, event.step_id, event.event_id)
        if identity in self._training_seen:
            return False
        key = event.task_key
        previous_step = self._training_owners.get(key)
        changed_step = previous_step is not None and previous_step != event.step_id
        pending = self._pending.get(key)
        current = self._current if self._current is not None and self._current.task_key == key else None
        resolved_feedback = event.kind != "error" and (
            pending is not None and pending.stage == "attention"
            or current is not None and (current.stage == "attention"
                                       or event.kind in {"success", "skipped", "complete"}))
        if changed_step or resolved_feedback:
            self._pending.pop(key, None)
            self._history = tuple(cue for cue in self._history if cue.task_key != key)
            if self._current is not None and self._current.task_key == key:
                self._current = None
                self._completion = None
        self._training_owners[key] = event.step_id
        while len(self._training_owners) > 4:
            oldest = next(iter(self._training_owners))
            self.clear_training(oldest.removeprefix("training:"))
        self._training_seen[identity] = None
        while len(self._training_seen) > 128:
            self._training_seen.pop(next(iter(self._training_seen)))
        if preferences is not None:
            self._preferences = preferences
            self._enabled = preferences.mode != "OFF" and preferences.frequency != "OFF"
        if not self._enabled or self._paused:
            self._current = None
            self._completion = None
            self._pending.clear()
            return False
        if self._preferences.frequency == "KEY" and event.kind in {"waiting", "success"}:
            return False
        stage = {"start": "goal", "success": "execute", "waiting": "execute",
                 "error": "attention", "skipped": "execute", "complete": "complete"}[event.kind]
        cue = NarrationCue(task_key=key, stage=stage, title="Training ground", msgid=event.msgid,
            kwargs=event.kwargs, terminal=event.kind == "complete",
            outcome="success" if event.kind == "complete" else "",
            created_at=now, expires_at=now + _QUEUE_LIFETIME,
            priority=0 if event.kind == "error" else 1 if event.kind == "complete" else 2,
            event_id=identity, emotion="CONCERNED" if event.kind == "error" else
                "EXCITED" if event.kind == "complete" else "CURIOUS" if event.kind == "start" else "CALM",
            source="training")
        self._queue(cue)
        return True

    def pause(self):
        self._resume_key = (self._current.task_key if self._current else self._foreground_key
                            or (self._history[-1].task_key if self._history else ""))
        self._paused = True
        self._current = None
        self._pending.clear()

    def resume(self):
        if self._paused:
            self._paused = False
            self._wake = True
            self._resume_pending = True

    def dismiss(self):
        if self._current is not None:
            self._pending.pop(self._current.task_key, None)
        self._current = None

    def replay(self, *, now=None):
        """Replay a local sentence; opt-in audio may repeat, celebration may not."""
        now = self._now(now)
        if self._paused or not self._enabled or not self._history:
            return None
        return self._present(replace(self._history[-1], replayed=True), now, remember=False)

    def localize_current(self, text):
        """Apply visible translated prose once, without restarting its clock.

        The presenter calls this only after finding a visible layout. Adjusting
        the duration by its difference preserves any accumulated hover hold.
        A language change may adjust that same reading budget; repeated frames
        with the same text never extend it.
        """
        cue = self._current
        if cue is None:
            return None
        text = str(text)
        identity = (cue.task_key, cue.event_id, cue.created_at, cue.replayed, text)
        if identity != self._localized_key:
            duration = cue.reading_duration(text)
            if self._finished_result_visible() and self._completion is not None:
                self._completion.reading_until = cue.created_at + duration
                self._sync_completion(self._last_tick_at if self._last_tick_at is not None else cue.created_at)
            else:
                self._current = replace(cue, expires_at=cue.expires_at + duration - self._reading_duration)
            self._reading_duration = duration
            self._localized_key = identity
        return self._current

    def report_presentation(self, cue, *, text_complete, audio_state="finished", now=None):
        """Report visible text/audio for the exact current completion card.

        Reports never control a worker or restart a line. Unknown/error/stopped
        audio states mean finished. A stalled producer has a bounded fallback;
        the presenter can use force_text_complete to reveal the whole sentence.
        """
        now = self._now(now)
        current = self._current
        if (not self._finished_result_visible() or self._completion is None or cue is None
                or (cue.task_key, cue.event_id, cue.created_at, cue.replayed)
                != (current.task_key, current.event_id, current.created_at, current.replayed)):
            return current
        state = self._completion
        self._sync_completion(now)
        if state.reported and (state.ready_at is not None or state.timed_out):
            return self._current
        audio = str(audio_state or "finished").lower()
        audio = audio if audio in {"pending", "playing"} else "finished"
        if not state.reported:
            state.reported = True
            state.ready_at = None
            state.text_wait_at = state.audio_wait_at = now
        if audio == "playing" and state.playing_at is None:
            state.playing_at = now
        state.audio_state, state.text_complete = audio, bool(text_complete)
        if state.text_complete and audio == "finished":
            state.ready_at = now
        self._sync_completion(now)
        return self._current

    def _sync_completion(self, now):
        state, cue = self._completion, self._current
        if state is None or not self._finished_result_visible():
            return
        if state.reported and state.ready_at is None:
            if state.audio_state == "pending":
                limit = (state.playing_at + _AUDIO_PLAYING_LIMIT if state.playing_at is not None
                         else state.audio_wait_at + _AUDIO_PENDING_LIMIT)
            elif state.audio_state == "playing":
                limit = (state.playing_at if state.playing_at is not None else state.audio_wait_at) + _AUDIO_PLAYING_LIMIT
            else:
                limit = state.text_wait_at + _TEXT_REVEAL_LIMIT
            if now >= limit:
                # The fallback becomes visible on this presentation tick, not
                # at a past deadline while a modal/window had no draw frames.
                state.ready_at, state.timed_out = now, True
            reading_end = (state.ready_at if state.ready_at is not None else limit) + _COMPLETION_READING
        else:
            reading_end = (state.ready_at if state.ready_at is not None else cue.created_at) + _COMPLETION_READING
        deadline = max(state.minimum_until, state.reading_until, reading_end) + state.hold_seconds
        if deadline != cue.expires_at:
            self._current = replace(cue, expires_at=deadline)

    def presentation_progress(self, now=None):
        """Read-only fade/timeout state for the current frozen sentence."""
        now = self._now(now)
        cue = self._current
        if cue is None:
            return dict(phase="hidden", opacity=0.0, fade_progress=1.0, manual=False,
                        force_text_complete=False, remaining=0.0)
        state = self._completion if self._finished_result_visible() else None
        manual = bool(state and state.manual)
        progress = (max(0.0, min(1.0, (now - cue.expires_at) / _COMPLETION_FADE))
                    if state and not manual else 0.0)
        return dict(phase="fading" if progress > 0 or state and not manual and now >= cue.expires_at else "showing",
                    opacity=1.0 - progress, fade_progress=progress, manual=manual,
                    force_text_complete=bool(state and state.timed_out),
                    remaining=max(0.0, cue.expires_at - now))

    def update(self, event, preferences=None, *, now=None):
        """Incremental single-activity adapter; absence does not delete peers."""
        return self.update_many(() if event is None else (event,), preferences, now=now, _complete_feed=False)

    def update_many(self, events, preferences=None, *, now=None, read_keys=(), foreground_key="", present=True,
                    _complete_feed=True):
        """Consume the complete current feed; removed sources lose live cues.

        ``_complete_feed`` is used only by the incremental ``update`` adapter.
        Explicit historical replays remain readable without a live source.
        """
        now = self._now(now)
        preferences = preferences or self._preferences
        enabled = str(preferences.mode).upper() != "OFF" and str(preferences.frequency).upper() != "OFF"
        wake = self._wake or (enabled and not self._enabled)
        resumed = self._resume_pending
        self._wake = False
        self._resume_pending = False
        if wake:
            self._last_emit_at = float("-inf")
        self._enabled, self._preferences = enabled, preferences
        self._foreground_key = foreground_key
        self._read_keys.update(str(key) for key in read_keys)
        for key in self._read_keys:
            self._pending.pop(key, None)
        if self._current and self._current.task_key in self._read_keys and not self._finished_result_visible():
            self._current = None
        if not enabled or self._paused:
            self._current = None
            self._pending.clear()
        records = list(events)
        if _complete_feed:
            live_keys = ({str(_get(item, "key")) for item in records if str(_get(item, "kind")) == "agent"}
                         | self._training_owners.keys() | self._companion_owners.keys())
            self._pending = {key: cue for key, cue in self._pending.items() if key in live_keys}
            if (self._current and self._current.task_key not in live_keys and not self._current.replayed
                    and not self._finished_result_visible()):
                self._current = None
        if foreground_key:
            records.sort(key=lambda item: str(_get(item, "key")) == foreground_key)
        wake_key = ""
        if wake:
            eligible = [str(_get(item, "key")) for item in records
                        if str(_get(item, "kind")) == "agent"
                        and str(_get(item, "status", "")).lower() in _ACTIVE | _WAITING
                        and not bool(_get(item, "background", False))
                        and str(_get(item, "key")) not in self._read_keys]
            wake_key = (self._resume_key if resumed and self._resume_key in eligible else
                        foreground_key if foreground_key in eligible else eligible[-1] if eligible else "")
        for event in records:
            if str(_get(event, "kind")) != "agent":
                continue
            key = str(_get(event, "key"))
            if not key:
                continue
            observation = _snapshot(event)
            previous = self._observations.get(key)
            self._observations[key] = observation
            if observation.status in _ACTIVE | _WAITING:
                self._active_seen.add(key)
            elif observation.status not in _TERMINAL:
                continue
            if previous and previous.status != observation.status:
                self._pending.pop(key, None)
                if self._current and self._current.task_key == key and self._current.stage == "confirm":
                    self._current = None
            elif previous and (previous.action != observation.action or previous.todos != observation.todos
                               or previous.current_goal != observation.current_goal):
                queued = self._pending.get(key)
                if queued is not None and queued.priority == 2:
                    self._pending.pop(key, None)
            can_show = (enabled and not self._paused and key not in self._read_keys
                        and not bool(_get(event, "background", False)))
            if not can_show:
                self._pending.pop(key, None)
                if self._current and self._current.task_key == key and not self._finished_result_visible():
                    self._current = None
            cue = self._observe(event, key, observation, previous, now,
                                wake=wake and key == wake_key and can_show, can_show=can_show)
            if cue is not None and can_show:
                if resumed and key == wake_key and not cue.terminal:
                    cue = replace(cue, replayed=True)
                self._queue(cue)
        return self.tick(now) if present else None

    def _observe(self, event, key, snapshot, previous, now, *, wake, can_show):
        status = snapshot.status
        frequency = str(self._preferences.frequency).upper()
        action_id, category, action_state, subject, action_goal, fact, count = snapshot.action
        if status in _TERMINAL:
            # A later readiness arrival can earn one completion, but thumbnail,
            # message and revision updates cannot replay that completion.
            canonical = "completed" if status in _SUCCESS else "failed" if status in {"failed", "error"} else status
            token = (key, canonical, snapshot.ready if status in _SUCCESS else False)
            if token in self._terminal_seen:
                return None
            self._terminal_seen.add(token)
            if status in _SUCCESS and not snapshot.ready and key in self._ready_terminal:
                return None
            if status in _SUCCESS and snapshot.ready:
                self._ready_terminal.add(key)
            if not can_show:
                self._muted_terminal.add(key)
            if key not in self._active_seen or key in self._muted_terminal or not can_show:
                return None
            name = ("complete" if snapshot.ready else "pending_result") if status in _SUCCESS else {
                "failed": "failure", "error": "failure", "incomplete": "incomplete",
                "cancelled": "cancelled", "interrupted": "interrupted",
            }[status]
            outcome = ("success" if snapshot.ready else "incomplete") if status in _SUCCESS else {
                "cancelled": "cancelled", "incomplete": "incomplete", "interrupted": "interrupted",
            }.get(status, "failure")
            return self._cue(event, key, name, "complete" if outcome == "success" else "attention",
                             now, token, terminal=True, outcome=outcome,
                             priority=0 if outcome in {"failure", "incomplete", "interrupted"} else 1)
        if status in _WAITING:
            if previous and previous.status == status and not wake:
                return None
            return self._cue(event, key, "waiting", "confirm", now, (key, "waiting", status), priority=0)
        if not can_show:
            return None
        if snapshot.action != (previous.action if previous else None) and action_state == "error":
            if frequency != "KEY":
                return self._cue(event, key, "step_error", "attention", now,
                                 (key, action_id, "error"), priority=0)
        goal = action_goal or snapshot.current_goal
        focus = (subject + " · " + safe_phrase(goal, limit=40)
                 if subject and goal and subject != goal else subject or goal)
        current_todo = next(((index + 1, identifier) for index, (identifier, state) in enumerate(snapshot.todos)
                             if state == "in_progress"), None)
        old_todo = next(((index + 1, identifier) for index, (identifier, state) in enumerate(previous.todos)
                         if state == "in_progress"), None) if previous else None
        todo_changed = bool(current_todo) and (previous is None or current_todo != old_todo
                                              or snapshot.current_goal != previous.current_goal)
        old_states = dict(previous.todos) if previous else {}
        completed = next(((index + 1, identifier) for index, (identifier, state) in enumerate(snapshot.todos)
                          if state == "completed" and old_states.get(identifier) in {"pending", "in_progress"}), None)
        done_goal = dict(snapshot.step_goals).get(completed[1], "") if completed else ""
        opening = previous is None or wake
        if frequency == "KEY":
            return self._cue(event, key, "start", stage_for_status(status), now,
                             (key, "wake" if wake else "start", action_id)) if opening else None

        # A verified import receipt is a scene fact, not merely a successful call.
        if fact and (previous is None or snapshot.action != previous.action):
            return self._cue(event, key, "imported_goal" if subject else "imported", "execute", now,
                             (key, action_id, fact), focus=subject, count=count)
        if completed and todo_changed and done_goal and snapshot.current_goal:
            return self._cue(event, key, "transition", "execute", now,
                             (key, "transition", completed[1], current_todo[1]),
                             focus=snapshot.current_goal, done=done_goal)

        # Different object or goal is useful even within one category. A new
        # opaque call ID without new semantics does not create filler dialogue.
        semantic = (category, subject, action_goal, snapshot.current_goal)
        action_changed = action_id and action_state in {"running", "completed"} and (opening or
            snapshot.action != previous.action
            or action_state == "running" and snapshot.current_goal != previous.current_goal)
        already_described = (action_state == "completed" and previous and previous.action[0] == action_id
                             and self._last_semantic.get(key, ())[:3] == semantic[:3])
        if action_changed and not already_described and (opening or semantic != self._last_semantic.get(key)):
            name = "context" if action_state == "completed" else category + ("_goal" if focus else "")
            # A later TODO edit cannot retrospectively become a completed
            # call's intention. Only its own frozen subject/goal is used here.
            if action_state == "completed":
                focus = subject or action_goal
            if focus or (category != "execute" and action_state == "running"):
                return self._cue(event, key, name, _ACTION_STAGES[category], now,
                                 (key, action_id, action_state, subject, action_goal, snapshot.current_goal),
                                 focus=focus, semantic=semantic)
        if action_changed and action_state == "running":
            # A new call with nothing to say must not leave the previous call's
            # line on screen describing work that is no longer happening.
            self._retire_action_line(key, now)
        if todo_changed:
            return self._cue(event, key, "todo_goal" if snapshot.current_goal else "todo", "execute", now,
                             (key, "todo", current_todo[1], snapshot.current_goal), step=current_todo[0],
                             focus=snapshot.current_goal)
        if completed:
            return self._cue(event, key, "todo_done_goal" if done_goal else "todo_done", "execute", now,
                             (key, "todo_done", completed[1]), step=completed[0], done=done_goal)
        if (frequency == "DETAILED" and previous and snapshot.next_goal
                and snapshot.next_goal != previous.next_goal and snapshot.current_goal):
            return self._cue(event, key, "next", "plan", now,
                             (key, "next", snapshot.next_goal), focus=snapshot.next_goal)
        if opening:
            # Do not narrate an unknown command or a quick tool return as an
            # ongoing action. The run's actual start is still a useful fact.
            return self._cue(event, key, "start", stage_for_status(status), now,
                             (key, "wake" if wake else "start", action_id))
        return None

    def _retire_action_line(self, key, now):
        current = self._current
        if (current is not None and current.task_key == key and not current.terminal and not current.replayed
                and current.priority == 2 and current.stage not in {"confirm", "attention", "complete"}):
            self._current = replace(current, expires_at=min(current.expires_at, now))

    def _cue(self, event, key, name, stage, now, event_id, *, terminal=False, outcome="", priority=2,
             step=None, focus="", done="", count=0, semantic=()):
        actor = _label(_get(event, "actor_name"), "InfHeartOS", 48)
        tone = str(self._preferences.tone).upper()
        variants = PHRASES.get(tone, PHRASES["LIVELY"])[name]
        variant_key = (key, tone, name)
        variant_index = self._phrase_counts.get(variant_key, 0)
        self._phrase_counts[variant_key] = variant_index + 1
        msgid = variants[variant_index % len(variants)][0]
        kwargs = (("actor", actor), ("focus", focus), ("done", done), ("count", count))
        if step is not None:
            kwargs += (("step", step),)
        translations = tuple((str(item[0])[:32], _label(item[1], limit=48))
                             for item in tuple(_get(event, "actor_name_translations", ()) or ())[:16]
                             if isinstance(item, (tuple, list)) and len(item) == 2)
        emotion = ("CONCERNED" if stage == "attention" else "EXCITED" if outcome == "success"
                   or name.startswith("imported") or tone == "ENERGETIC" and stage == "execute"
                   else "CURIOUS" if stage in {"understand", "verify", "confirm"} else "CALM")
        return NarrationCue(key, stage, _label(_get(event, "title"), "InfHeartOS"), msgid, kwargs,
                            terminal, outcome, actor, str(_get(event, "avatar_path", "") or "")[:4096],
                            now, now + _QUEUE_LIFETIME, False, priority, event_id, translations, emotion, semantic,
                            _label(_get(event, "role_id"), limit=256))

    def _queue(self, cue):
        self._pending.pop(cue.task_key, None)
        self._pending[cue.task_key] = cue
        if len(self._pending) > 3:
            worst = max(self._queue_priority(value) for value in self._pending.values())
            oldest = next(key for key, value in self._pending.items() if self._queue_priority(value) == worst)
            self._pending.pop(oldest)

    @staticmethod
    def _queue_priority(cue: NarrationCue) -> tuple[int, int]:
        # Real failures/approvals/completions keep their important presentation;
        # ordinary lessons take precedence over background process commentary.
        source = (int(cue.source == "training") if cue.priority < 2
                  else int(cue.source != "training"))
        return cue.priority, source

    def tick(self, now=None, *, hold=False, defer_training=False, defer_companion=False):
        now = self._now(now)
        delta = max(0.0, now - self._last_tick_at) if self._last_tick_at is not None else 0.0
        self._last_tick_at = now
        if not self._enabled or self._paused:
            return None
        self._sync_completion(now)
        self._pending = {key: cue for key, cue in self._pending.items() if now < cue.expires_at}
        candidates = (cue for cue in self._pending.values()
                      if not (defer_training and cue.source == "training" and cue.priority > 0)
                      and not (defer_companion and cue.source == "companion" and cue.priority > 0))
        next_cue = min(candidates, key=lambda cue: (*self._queue_priority(cue),
                       cue.task_key != self._foreground_key), default=None)
        interval = _INTERVALS.get(str(self._preferences.frequency).upper(), _INTERVALS["STANDARD"])
        preempt = next_cue is not None and (self._current is None or
            self._queue_priority(next_cue) < self._queue_priority(self._current)) and (
                next_cue.priority < 2 or now - self._last_emit_at >= interval)
        if hold and self._current and not preempt:
            if self._finished_result_visible() and self._completion is not None:
                self._completion.hold_seconds += delta
                self._sync_completion(now)
            else:
                self._current = replace(self._current, expires_at=self._current.expires_at + delta)
            return None
        if self._current:
            completion = self._completion if self._finished_result_visible() else None
            if not (completion and completion.manual):
                end = self._current.expires_at + (_COMPLETION_FADE if completion else 0)
                if now >= end:
                    self._current = None
        if next_cue is None:
            return None
        urgent = next_cue.priority < 2
        if self._current and not preempt:
            return None
        if not urgent and now - self._last_emit_at < interval:
            return None
        self._pending.pop(next_cue.task_key)
        return self._present(next_cue, now)

    def _present(self, cue, now, *, remember=True):
        duration = cue.reading_duration()
        self._current = replace(cue, created_at=now, expires_at=now + duration)
        self._completion = None
        if self._finished_result_visible():
            setting = str(self._preferences.completion_duration).upper()
            seconds = float(setting) if setting in {"5", "8", "12"} else 8.0
            self._completion = _CompletionPresentation(now + seconds, now + duration,
                                                        manual=setting == "MANUAL", ready_at=now)
            self._sync_completion(now)
        self._reading_duration, self._localized_key = duration, None
        remember = remember and not cue.replayed
        if remember and cue.semantic:
            self._last_semantic[cue.task_key] = cue.semantic
        self._last_emit_at = self._last_tick_at = now
        if remember:
            self._history = (*self._history, self._current)[-3:]
        return self._current


def celebration_for_status(status: str, intensity: str = "LIGHT", *, reduce_motion: bool = False,
                           result_ready: bool = True):
    """Compatibility descriptor; the presenter owns one-shot run identities."""
    status = str(status or "").lower()
    intensity = str(intensity or "LIGHT").upper()
    if status not in _SUCCESS or intensity == "OFF" or not result_ready:
        return {"enabled": False, "duration": 0.0, "style": "none"}
    if reduce_motion:
        return {"enabled": True, "duration": 0.0, "style": "静态高亮"}
    values = {"LIGHT": (0.8, "glow"), "STANDARD": (1.1, "spark"), "MILESTONE": (1.5, "badge")}
    duration, style = values.get(intensity, values["LIGHT"])
    return {"enabled": True, "duration": duration, "style": style}
