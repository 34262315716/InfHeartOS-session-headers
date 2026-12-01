"""Bounded, run-owned narration metadata; never copy reasoning or raw payloads.

Call ``session_narration_snapshot`` under the transcript lock. The existing
transcript version invalidates the cache; unchanged polling is O(1). A bounded
tail is inspected on change, so a long transcript or streaming reply cannot
cause an unbounded draw-time walk. Producers already freeze message speakers.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import islice

from ..visibility.actions import DETAIL_TOOLS, tool_detail, tool_kind
from .narration_semantics import tool_semantics


DEFAULT_AVATAR = "illustrations/agent/avatar"
_MESSAGE_BUDGET = 32
_BLOCK_BUDGET = 128


@dataclass(frozen=True)
class NarrationAction:
    id: str
    category: str
    state: str
    subject: str = ""
    goal: str = ""
    fact: str = ""
    count: int = 0
    # The tool's name and one bounded identifier refining it (the editor a
    # screenshot shows); see visibility/actions. Times are the call's wall clock.
    tool: str = ""
    detail: str = ""
    started_at: float = 0.0
    finished_at: float = 0.0


@dataclass(frozen=True)
class NarrationSnapshot:
    action: NarrationAction | None = None
    actor_name: str = "Assistant"
    avatar_path: str = DEFAULT_AVATAR
    background: bool = False
    actor_name_translations: tuple[tuple[str, str], ...] = ()
    role_id: str = ""


def tool_category(name: str) -> str:
    """Unknown tools stay generic; names, code and arguments are not narrated."""
    return tool_kind(name)


def speaker_fields(speaker) -> tuple[str, str, tuple]:
    if not isinstance(speaker, dict):
        return "Assistant", DEFAULT_AVATAR, ()
    name = speaker.get("name")
    avatar = speaker.get("avatar")
    translations = speaker.get("name_translations", {})
    localized = tuple((key, value[:256]) for key, value in islice(translations.items(), 16)
                      if isinstance(key, str) and isinstance(value, str)) if isinstance(translations, dict) else ()
    return (name[:256] if isinstance(name, str) and name else "Assistant",
            avatar[:4096] if isinstance(avatar, str) and avatar else DEFAULT_AVATAR, localized)


class NarrationSnapshotCache:
    def __init__(self):
        self._signature = None
        self._snapshot = NarrationSnapshot()

    def snapshot(self, session, run_key: str) -> NarrationSnapshot:
        transcript = getattr(session, "transcript", None)
        messages = getattr(transcript, "messages", ())
        background = bool(getattr(session, "job_id", "") or getattr(session, "origin_label", ""))
        signature = (run_key, getattr(transcript, "version", None), len(messages), background)
        if signature == self._signature:
            return self._snapshot
        self._signature = signature
        name, avatar, translations = "Assistant", DEFAULT_AVATAR, ()
        role_id = ""
        action = None
        explicit_start = getattr(session, "_narration_message_start", None)
        boundary_key = getattr(session, "_narration_run_key", None)
        start = explicit_start if boundary_key == run_key and isinstance(explicit_start, int) else None
        if start is not None and not 0 <= start <= len(messages):
            start = None
        remaining = _BLOCK_BUDGET
        lower = max(start or 0, len(messages) - _MESSAGE_BUDGET)
        started_at = float(getattr(session, "started_at", 0) or 0)
        speaker_found = False
        for index in range(len(messages) - 1, lower - 1, -1):
            message = messages[index]
            if start is None and getattr(message, "role", "") == "user":
                break
            if getattr(message, "role", "") != "assistant":
                continue
            if not speaker_found:
                name, avatar, translations = speaker_fields(getattr(message, "speaker", None))
                speaker = getattr(message, "speaker", None)
                if isinstance(speaker, dict) and isinstance(speaker.get("role_id"), str):
                    role_id = speaker["role_id"][:256]
                speaker_found = True
            for block in islice(reversed(getattr(message, "blocks", ())), remaining):
                remaining -= 1
                if getattr(block, "kind", "") != "tool_call":
                    continue
                # A restored run has no in-memory message boundary. Never reuse
                # a previous run's call as evidence of what is happening now.
                if start is None and float(getattr(block, "started_at", 0) or 0) < started_at:
                    continue
                status = str(getattr(block, "status", "") or "")
                state = {"pending": "pending", "running": "running", "success": "completed",
                         "error": "error", "cancelled": "cancelled"}.get(status)
                if state is None:
                    continue
                call_id = str(getattr(block, "call_id", "") or getattr(block, "uid", ""))
                if not call_id:
                    continue
                tool_name = str(getattr(block, "tool_name", "") or "")
                action = NarrationAction(run_key + ":" + call_id,
                                         tool_category(tool_name), state,
                                         *tool_semantics(block, tool_name, state), tool=tool_name[:64],
                                         detail=(tool_detail(tool_name, getattr(block, "arguments", ""))
                                                 if tool_name in DETAIL_TOOLS else ""),
                                         started_at=float(getattr(block, "started_at", 0) or 0),
                                         finished_at=float(getattr(block, "finished_at", 0) or 0))
                break
            if action is not None or remaining <= 0:
                break
        value = NarrationSnapshot(action, name, avatar, background, translations, role_id)
        if value != self._snapshot:
            self._snapshot = value
        return self._snapshot


def session_narration_snapshot(session, run_key: str) -> NarrationSnapshot:
    """Return immutable metadata only; no scene, filesystem, or worker access."""
    cache = getattr(session, "_narration_snapshot_cache", None)
    if cache is None:
        cache = session._narration_snapshot_cache = NarrationSnapshotCache()
    return cache.snapshot(session, run_key)
