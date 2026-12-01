"""Read-only conversation activity, derived from the existing run and squad.

This is presentation memory only: no transcript entries, execution transitions,
or persistence. A versioned, bounded tail detects actual output; the existing
narration snapshot owns tool semantics and current-run identity.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..runtime.activity_records import activity_run_key
from ..visibility.actions import Phrase, action_phrase
from ..runtime.narration_snapshot import DEFAULT_AVATAR, session_narration_snapshot
from ..visibility.presence import ControlTarget
from ...core.task_steps import TaskStep, session_task_steps
from ... import task_status

if TYPE_CHECKING:
    from ..sessions import Session


_TERMINAL = frozenset({"completed", "error", "interrupted", "cancelled", "incomplete"})
_WAITING = frozenset({"waiting", "waiting_for_user", "approval", "paused", "guiding", "blocked", "uncertain", "partial"})


@dataclass(frozen=True, slots=True)
class ConversationActivity:
    state: str = "idle"
    visible: bool = False
    animated: bool = False
    actor_name: str = ""
    avatar: str = DEFAULT_AVATAR
    label_key: str = ""
    completed: int = 0
    total: int = 0
    quiet_seconds: int = 0
    steps: tuple[TaskStep, ...] = ()
    title: str = ""
    # What the running call does, in the shared action vocabulary.
    kind: str = ""
    phrase: Phrase | None = None


class ConversationActivityTracker:
    """One viewed run, with O(1) unchanged reads and bounded changed reads."""

    def __init__(self) -> None:
        self._key: tuple = ()
        self._tail_key: tuple = ()
        self._tail: tuple = ()
        self._feedback_key: tuple = ()
        self._feedback_at = 0.0
        self._text_key: tuple = ()
        self._text_at = float("-inf")

    def _output_tail(self, session: Session, run_key: str) -> tuple:
        transcript = session.transcript
        signature = (run_key, transcript.version, len(transcript.messages))
        if signature == self._tail_key:
            return self._tail
        self._tail_key = signature
        self._tail = ()
        # The boundary is process-local metadata set by begin_activity_run.
        start = session.__dict__.get("_narration_message_start")
        owned = session.__dict__.get("_narration_run_key") == run_key and isinstance(start, int)
        lower = max(start if owned else 0, len(transcript.messages) - 32)
        for index in range(len(transcript.messages) - 1, lower - 1, -1):
            message = transcript.messages[index]
            if not owned and message.role == "user":
                break
            if message.role != "assistant" or message.host_only:
                continue
            # Inspect the tail only, never raw tool results or reasoning text.
            for block in reversed(message.blocks[-128:]):
                if block.kind == "retry":
                    # The round waits to send its request again; it is not thinking.
                    self._tail = ("retry", block.uid, "paused" if block.paused else "backoff")
                    return self._tail
                if block.kind == "reasoning" and block.running:
                    self._tail = ("thinking", block.uid, len(block.text))
                    return self._tail
                if block.kind == "text" and block.text:
                    self._tail = ("replying", block.uid, len(block.text))
                    return self._tail
                if block.kind == "tool_call":
                    self._tail = ("tool", block.uid, block.status)
                    return self._tail
            break
        return self._tail

    def sample(self, session: Session, *, running: bool, waiting: bool,
               squad: dict, identity: dict, locale: str, now: float,
               control: ControlTarget | None = None) -> ConversationActivity:
        """Call under transcript.lock; all inputs are in-memory snapshots."""
        run_key = activity_run_key(session)
        # A card task may own the conversation while the model worker is idle.
        card = bool(squad.get("job_id"))
        raw_squad_status = str(squad.get("status", ""))
        card_running = card and raw_squad_status in {"running", "pending"}
        active = (running and session.run_status not in _TERMINAL) or card_running
        confirmation = waiting or card and raw_squad_status == "approval"
        waiting = waiting or (card and raw_squad_status in _WAITING)
        key = (id(session), run_key, squad.get("job_id", ""))
        if key != self._key:
            self.__init__()
            self._key = key
            self._feedback_at = now
        narration = session_narration_snapshot(session, run_key)
        tail = self._output_tail(session, run_key)
        heroes = squad.get("heroes", ())
        live_heroes = tuple(hero for hero in heroes if hero.get("display_active") or
                            hero.get("status") in {"working", "running", "planning", "reviewing"}
                            or (waiting and hero.get("status") in _WAITING))
        live_hero = next((hero for hero in live_heroes if narration.role_id and
                         hero.get("role_id") == narration.role_id), live_heroes[0] if live_heroes else {})
        actor_matches = (not live_hero
                         or bool(narration.role_id) and narration.role_id == live_hero.get("role_id")
                         or not narration.role_id and narration.actor_name == live_hero.get("name"))
        action = narration.action
        action_key = (action.id, action.state) if action else ()
        feedback = (tail, action_key, raw_squad_status, squad.get("step_id", ""),
                    live_hero.get("state_id", ""), waiting, active)
        if feedback != self._feedback_key:
            self._feedback_key, self._feedback_at = feedback, now
        if tail and tail[0] == "replying" and tail != self._text_key:
            self._text_key, self._text_at = tail, now
        steps = session_task_steps(session)
        completed = sum(step.status == "completed" for step in steps)
        total = len(steps)
        if card:
            # The model's last TODO plan belongs to its run, not a follow-up
            # card. Use the card host's actual stage counter instead.
            total = max(0, int(squad.get("stage_count", 0)))
            completed = min(total, max(0, int(squad.get("stage_index", 0))))
            if raw_squad_status == "completed":
                completed = total
            steps = ()
        # A current squad executor takes priority over the previous hero's
        # last message during hand-off; otherwise use the frozen message actor.
        if live_hero:
            name = str(live_hero.get("name") or "Hero")
            avatar = str(live_hero.get("avatar") or DEFAULT_AVATAR)
        elif narration.actor_name != "Assistant":
            translations = dict(narration.actor_name_translations)
            name = translations.get(locale, narration.actor_name)
            avatar = narration.avatar_path
        else:
            translations = identity.get("name_translations", {})
            name = str(translations.get(locale) or identity.get("name") or "Agent")
            avatar = str(identity.get("avatar") or DEFAULT_AVATAR)
        # A round waiting to retry has a known reason; it is not silence.
        retry = tail[2] if active and not card and tail and tail[0] == "retry" else ""
        quiet = max(0, int(now - self._feedback_at)) if active and not waiting and not retry else 0
        kind, phrase = "", None
        if waiting:
            state = "waiting"
            label = (task_status.WAITING_FOR_YOU if confirmation
                     else task_status.HERO_STATES.get(raw_squad_status, task_status.NEEDS_ATTENTION))
        elif retry == "paused":
            # Paused until its next automatic attempt: shown like a wait, without motion.
            state, label = "waiting", task_status.SERVICE_BUSY
        elif active:
            if retry:
                state, label = "retrying", task_status.RETRYING
            elif (control is not None or action is not None and action.state == "running") and not card and actor_matches:
                kind, phrase = action_phrase(action, control=control)
                state, label = "executing", ""
            elif tail and tail[0] == "replying" and now - self._text_at < 1.5 and not card and actor_matches:
                state, label = "replying", "Replying"
            elif card:
                state, label = "executing", task_status.WORKING
            else:
                state, label = "thinking", task_status.THINKING
        elif card and raw_squad_status in {"failed", "cancelled"}:
            state, label = ("error", task_status.FAILED) if raw_squad_status == "failed" else ("cancelled", "Stopped")
        elif not card and session.run_status in {"error", "interrupted", "cancelled", "incomplete"}:
            state = session.run_status
            label = {"error": task_status.FAILED, "interrupted": task_status.INTERRUPTED, "cancelled": "Stopped",
                     "incomplete": task_status.NEEDS_ATTENTION}[state]
        else:
            state, label = "idle", "Progress"
        return ConversationActivity(
            state=state, visible=active or waiting or bool(total), animated=active and not waiting and retry != "paused",
            actor_name=name, avatar=avatar, label_key=label, completed=completed, total=total,
            quiet_seconds=quiet if quiet >= 25 else 0, steps=steps, title=str(session.display_title or ""),
            kind=kind, phrase=phrase,
        )
