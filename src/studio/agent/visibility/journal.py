"""The task journal: every change to the scene in a task, and what the user did on the stage, in order.

A task is what the Agent does between two of the user's messages. A journal entry (``JournalStep``)
is one of three kinds:
- a demonstrated step (``demo``);
- a scene tool's edit (``tool``);
- something the user did on the stage (``user``): paused a hero, took a step over, wrote to a hero.

Recording does not depend on Demo mode. Each entry names who did it (the hero, or the user), what it
did in a short caption, the objects it changed, made or removed, and where a hand pointed. It also
names the snapshot files that hold the changed objects after it, and any objects as they were before
their first change in the task (``component/step_snapshots.py``).

The whole-task replay (``component/demo_replay.py``) plays a task back from these entries, in their
order and one pointer per hero. Nothing here touches Blender; entries are frozen and kept under a
lock. A session keeps its latest tasks, and the snapshot files of dropped entries are handed to
``on_drop`` so they can be deleted.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import threading
import time

Point3 = tuple[float, float, float]

KINDS = ("demo", "tool", "user")
# The user's own row on the stage and in the replay.
USER_ACTOR = "you"
MAX_STEPS = 400
MAX_TASKS = 6


@dataclass(frozen=True)
class JournalStep:
    """One entry of a task, in recording order (``index``, counted per session)."""

    index: int
    session_id: str
    task: int
    kind: str
    actor: str
    caption: str
    at: float
    speaker: dict = field(default_factory=dict, hash=False, compare=False)
    action: str = ""
    # A tool step's call arguments (its caption is said from them when shown).
    arguments: str = ""
    objects: tuple[str, ...] = ()
    created: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    # The snapshot holding ``objects`` and ``created`` after the step, and the one holding objects as they
    # were before this step changed them for the first time in the task.
    snapshot: str = ""
    before: str = ""
    before_objects: tuple[str, ...] = ()
    # Where a hand pointed (world space), and a drag's end and pivot.
    target: Point3 | None = None
    end: Point3 | None = None
    pivot: Point3 | None = None
    keys: tuple[str, ...] = ()
    path: tuple[str, ...] = ()
    value: str = ""
    drag: bool = False
    ok: bool = True

    @property
    def paths(self) -> tuple[str, ...]:
        return tuple(path for path in (self.snapshot, self.before) if path)


class TaskJournal:
    def __init__(self, clock: Callable[[], float] = time.monotonic,
                 on_drop: Callable[[tuple[str, ...]], None] | None = None) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._steps: dict[str, list[JournalStep]] = {}
        self._tasks: dict[str, int] = {}
        self._touched: dict[tuple[str, int], set[str]] = {}
        self._next: dict[str, int] = {}
        self.on_drop = on_drop

    # ------------------------------------------------------------------ tasks

    def new_task(self, session_id: str) -> int:
        """The user wrote: what comes next is a new task. A task with nothing in it is reused."""
        if not session_id:
            return 0
        with self._lock:
            task = self._tasks.get(session_id, 0)
            if any(step.task == task for step in self._steps.get(session_id, ())):
                task += 1
                self._tasks[session_id] = task
            return task

    def current_task(self, session_id: str) -> int:
        with self._lock:
            return self._tasks.get(session_id, 0)

    def tasks(self, session_id: str) -> tuple[int, ...]:
        with self._lock:
            return tuple(sorted({step.task for step in self._steps.get(session_id, ())}))

    def latest(self, session_id: str) -> int | None:
        """The latest task with a change to the scene in it."""
        with self._lock:
            tasks = [step.task for step in self._steps.get(session_id, ()) if step.kind != "user"]
            return max(tasks) if tasks else None

    # ------------------------------------------------------------------ entries

    def first_touch(self, session_id: str, names: tuple[str, ...]) -> tuple[str, ...]:
        """Of ``names``, those the current task has not touched yet (their state before needs keeping)."""
        with self._lock:
            touched = self._touched.get((session_id, self._tasks.get(session_id, 0)), set())
            return tuple(name for name in dict.fromkeys(names) if name and name not in touched)

    def record(self, session_id: str, kind: str, caption: str, *, actor: str = "", speaker: dict | None = None,
               **details: str | bool | tuple | dict | None) -> JournalStep | None:
        """Add an entry to the session's current task; returns it (``None`` for an unknown kind)."""
        if not session_id or kind not in KINDS:
            return None
        dropped: list[str] = []
        with self._lock:
            task = self._tasks.get(session_id, 0)
            index = self._next.get(session_id, 0)
            self._next[session_id] = index + 1
            step = JournalStep(index, session_id, task, kind, actor if kind != "user" else USER_ACTOR,
                               str(caption)[:120], self._clock(), dict(speaker or {}), **details)
            steps = self._steps.setdefault(session_id, [])
            steps.append(step)
            touched = self._touched.setdefault((session_id, task), set())
            touched.update(step.objects + step.created + step.removed + step.before_objects)
            # Keep the latest tasks, and at most MAX_STEPS entries.
            kept_tasks = sorted({item.task for item in steps})[-MAX_TASKS:]
            while steps and (steps[0].task not in kept_tasks or len(steps) > MAX_STEPS):
                gone = steps.pop(0)
                dropped.extend(gone.paths)
                if all(item.task != gone.task for item in steps):
                    self._touched.pop((session_id, gone.task), None)
        if dropped and self.on_drop is not None:
            self.on_drop(tuple(dropped))
        return step

    def steps(self, session_id: str, task: int | None = None) -> tuple[JournalStep, ...]:
        """A task's entries in order (the latest task with a change when ``task`` is ``None``)."""
        if task is None:
            task = self.latest(session_id)
            if task is None:
                return ()
        with self._lock:
            return tuple(step for step in self._steps.get(session_id, ()) if step.task == task)

    def touched(self, session_id: str, task: int) -> frozenset[str]:
        with self._lock:
            return frozenset(self._touched.get((session_id, task), ()))

    def forget(self, session_id: str) -> tuple[str, ...]:
        """Drop a session's journal; returns the snapshot files it held."""
        with self._lock:
            steps = self._steps.pop(session_id, [])
            self._tasks.pop(session_id, None)
            self._next.pop(session_id, None)
            for key in [key for key in self._touched if key[0] == session_id]:
                self._touched.pop(key, None)
        return tuple(path for step in steps for path in step.paths)

    def clear(self) -> tuple[str, ...]:
        with self._lock:
            sessions = list(self._steps)
        return tuple(path for session_id in sessions for path in self.forget(session_id))


def touched_names(steps: tuple[JournalStep, ...]) -> tuple[str, ...]:
    """Every object a task changed, made or removed, in the order it first comes up. An object only kept as
    it was (it was selected when a change began) and never changed is not one: it shows as the scene has it."""
    changed = {name for step in steps for name in step.objects + step.created + step.removed}
    names: dict[str, None] = {}
    for step in steps:
        for name in step.before_objects + step.objects + step.created + step.removed:
            if name in changed:
                names.setdefault(name, None)
    return tuple(names)


def state_at(steps: tuple[JournalStep, ...], position: int) -> dict[str, str]:
    """Which snapshot shows each object the task touched once its first ``position`` entries are done.

    "" hides the object: it is made later, or it was removed. An object not changed yet shows as it was
    before the task (its kept state). Without a kept state it shows its first known state, and a step
    whose snapshot is missing leaves the object as the previous one showed it.
    """
    shown: dict[str, str] = {}
    for name in touched_names(steps):
        latest: str | None = None
        for step in steps[:max(0, position)]:
            if name in step.removed:
                latest = ""
            if (name in step.objects or name in step.created) and step.snapshot:
                latest = step.snapshot
        if latest is not None:
            shown[name] = latest
            continue
        before = next((step.before for step in steps if name in step.before_objects and step.before), "")
        if before:
            shown[name] = before
        elif any(name in step.created for step in steps):
            shown[name] = ""
        else:
            shown[name] = next((step.snapshot for step in steps
                                if (name in step.objects or name in step.created) and step.snapshot), "")
    return shown


def hero_round(steps: tuple[JournalStep, ...], actor: str) -> tuple[tuple[str, str], ...]:
    """What undoing one hero's round of a task puts back ("撤回他这一轮"), in the order the hero first touched it.

    Each entry is an object the hero made, changed or removed, with the snapshot holding it as it was just
    before the hero's first change to it. "" stands for an object the hero made: it goes. An object whose
    earlier state was never kept is left out, so it stays as it is.
    """
    result: dict[str, str] = {}
    for position, step in enumerate(steps):
        if step.actor != actor or step.kind == "user":
            continue
        for name in step.created + step.objects + step.removed:
            if name in result:
                continue
            if name in step.created:
                result[name] = ""
                continue
            earlier = next((item.snapshot for item in reversed(steps[:position])
                            if (name in item.objects or name in item.created) and item.snapshot), "")
            kept = next((item.before for item in steps if name in item.before_objects and item.before), "")
            if earlier or kept:
                result[name] = earlier or kept
    return tuple(result.items())


class ReplayGuard:
    """The whole-task replay shows a temporary scene in the window. Before the Agent runs a scene tool or a
    demo, the replay closes and the user's scene comes back (``release``, on the main thread)."""

    def __init__(self) -> None:
        self._close: Callable[[], None] | None = None

    def set(self, close: Callable[[], None] | None) -> None:
        self._close = close

    def release(self) -> bool:
        close, self._close = self._close, None
        if close is None:
            return False
        close()
        return True


JOURNAL = TaskJournal()
REPLAY_GUARD = ReplayGuard()

__all__ = ["JOURNAL", "JournalStep", "KINDS", "MAX_STEPS", "MAX_TASKS", "REPLAY_GUARD", "ReplayGuard", "TaskJournal",
           "USER_ACTOR", "hero_round", "state_at", "touched_names"]
