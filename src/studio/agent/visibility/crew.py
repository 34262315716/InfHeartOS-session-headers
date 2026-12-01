"""Heroes building at once: who is on the crew, what each is doing, and whose objects are whose.

When the user asks several heroes to each build their own copy ("三位英雄各做一把椅子"), the squad
runtime starts a crew for the conversation: one member per hero, with the names its objects start with
(``parts``, such as "椅子_A"). Each hero works in a conversation of its own at the same time.

A member's objects are its territory: those whose names start with one of its parts, and those it made
(Blender may rename a new object, so the names it really got count). While the crew works, a scene tool
call from one hero that names another hero's object is refused (``intrusion``), and the refusal says
whose it is. When the heroes are done the territory is lifted, and the members stay listed for the stage
until the next task.

The stage bar and the island read members here: thinking, working on a step, done, stopped or failed.
``taking_turns`` says the model service limited parallel requests, so the heroes now take turns asking
it. Nothing here touches Blender; members are frozen and kept under a lock.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
import threading
import time

# "undone": the user undid the hero's round once it was done.
STATUSES = ("thinking", "done", "stopped", "failed", "undone")
# A name continues a part after one of these: "椅子_A_腿", "椅子_A.001", "椅子_A 2".
_JOINS = ("_", ".", " ", "-")


@dataclass(frozen=True)
class CrewMember:
    actor: str
    name: str
    parts: tuple[str, ...] = ()
    # What the hero builds, as the stage names it ("椅子 A").
    label: str = ""
    speaker: dict = field(default_factory=dict, hash=False, compare=False)
    status: str = "thinking"
    # Objects the hero made, by the names Blender gave them.
    made: frozenset[str] = frozenset()
    # Hold the hero's next change on the stage ("Pause only him" while it thinks).
    paused: bool = False
    note: str = ""
    # Changes to the scene the hero made so far.
    changes: int = 0
    # Where the hero's share stands in the scene (x, y, z): its pointer waits there while it thinks.
    spot: tuple[float, float, float] | None = None

    def owns(self, name: str) -> bool:
        if name in self.made:
            return True
        return any(name == part or (name.startswith(part) and name[len(part)] in _JOINS) for part in self.parts)


@dataclass(frozen=True)
class CrewState:
    session_id: str
    members: tuple[CrewMember, ...]
    started: float
    # The heroes still work: their territory holds.
    working: bool = True
    taking_turns: bool = False
    # Why the whole crew paused, when only the user can fix it: "balance" or "auth"; "" otherwise.
    blocked: str = ""


class Crew:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._crews: dict[str, CrewState] = {}
        self._revision = 0

    @property
    def revision(self) -> int:
        return self._revision

    # ------------------------------------------------------------------ the crew

    def start(self, session_id: str, members: Iterable[CrewMember]) -> CrewState | None:
        """A crew starts working for the conversation; a previous one there is replaced."""
        members = tuple(members)
        if not session_id or not members:
            return None
        with self._lock:
            crew = CrewState(session_id, members, self._clock())
            self._crews[session_id] = crew
            self._revision += 1
            return crew

    def block(self, session_id: str, reason: str) -> bool:
        """The whole crew paused for ``reason`` ("balance", "auth"): the stage bar says so and offers its fix."""
        with self._lock:
            crew = self._crews.get(session_id)
            if crew is None or crew.blocked == reason:
                return False
            self._crews[session_id] = replace(crew, blocked=reason)
            self._revision += 1
            return True

    def finish(self, session_id: str) -> None:
        """The heroes are done: their territory is lifted; the members stay listed."""
        with self._lock:
            crew = self._crews.get(session_id)
            if crew is not None and crew.working:
                members = tuple(member if member.status != "thinking" else replace(member, status="done")
                                for member in crew.members)
                self._crews[session_id] = replace(crew, members=members, working=False)
                self._revision += 1

    def clear(self, session_id: str) -> None:
        with self._lock:
            if self._crews.pop(session_id, None) is not None:
                self._revision += 1

    def get(self, session_id: str) -> CrewState | None:
        with self._lock:
            return self._crews.get(session_id)

    def current(self) -> CrewState | None:
        """The newest crew (the stage shows one at a time)."""
        with self._lock:
            return max(self._crews.values(), key=lambda crew: crew.started, default=None)

    def member(self, session_id: str, actor: str) -> CrewMember | None:
        with self._lock:
            crew = self._crews.get(session_id)
            return next((member for member in crew.members if member.actor == actor), None) if crew else None

    def working(self, session_id: str) -> bool:
        with self._lock:
            crew = self._crews.get(session_id)
            return crew is not None and crew.working

    def _update(self, session_id: str, actor: str, **changes: str | bool | int | frozenset) -> bool:
        crew = self._crews.get(session_id)
        if crew is None:
            return False
        members = tuple(replace(member, **changes) if member.actor == actor else member for member in crew.members)
        if members == crew.members:
            return False
        self._crews[session_id] = replace(crew, members=members)
        self._revision += 1
        return True

    def set_status(self, session_id: str, actor: str, status: str, note: str = "") -> bool:
        if status not in STATUSES:
            return False
        with self._lock:
            return self._update(session_id, actor, status=status, note=note[:160])

    def pause(self, session_id: str, actor: str, paused: bool) -> bool:
        with self._lock:
            return self._update(session_id, actor, paused=paused)

    def paused(self, session_id: str, actor: str) -> bool:
        member = self.member(session_id, actor)
        return member is not None and member.paused

    def take_turns(self, session_id: str, taking: bool = True) -> bool:
        """The model service limits parallel requests: the heroes take turns asking it; ``taking`` False when
        requests went through again and they ask together once more."""
        with self._lock:
            crew = self._crews.get(session_id)
            if crew is None or crew.taking_turns == taking:
                return False
            self._crews[session_id] = replace(crew, taking_turns=taking)
            self._revision += 1
            return True

    # ------------------------------------------------------------------ territory

    def claim(self, session_id: str, actor: str, names: Iterable[str]) -> None:
        """A hero's change was recorded: it counts, and the objects it made are the hero's own, by the names
        they got."""
        names = frozenset(name for name in names if name)
        if not actor:
            return
        with self._lock:
            crew = self._crews.get(session_id)
            member = next((item for item in crew.members if item.actor == actor), None) if crew else None
            if member is not None and crew.working:
                self._update(session_id, actor, made=member.made | names, changes=member.changes + 1)

    def owner(self, session_id: str, name: str) -> CrewMember | None:
        with self._lock:
            crew = self._crews.get(session_id)
            return next((member for member in crew.members if member.owns(name)), None) if crew else None

    def intrusion(self, session_id: str, actor: str, names: Iterable[str]) -> tuple[str, CrewMember] | None:
        """The first of ``names`` that belongs to another hero while the crew works, and that hero."""
        with self._lock:
            crew = self._crews.get(session_id)
            if crew is None or not crew.working or not any(member.actor == actor for member in crew.members):
                return None
            for name in names:
                owner = next((member for member in crew.members if member.owns(name)), None)
                if owner is not None and owner.actor != actor:
                    return name, owner
            return None

    def claims(self, session_id: str, names: Iterable[str]) -> frozenset[str]:
        """Of ``names``, those in some hero's territory (a change to them takes its turn by object)."""
        with self._lock:
            crew = self._crews.get(session_id)
            if crew is None:
                return frozenset()
            return frozenset(name for name in names if any(member.owns(name) for member in crew.members))


CREW = Crew()

__all__ = ["CREW", "Crew", "CrewMember", "CrewState", "STATUSES"]
