"""Live, bounded facts about what an Agent is doing on screen.

Tools publish marks here from any thread: what it looked at, which objects it
reads or edits, where it moves the view and which window it operates. The
viewport reads immutable snapshots on its draw path. Nothing here touches
Blender data, the scene or a worker, and every mark expires on its own, so a
tool that fails cannot leave a mark behind. Finished looks, reads, edits and
view moves stay in a short list of footprints the user can replay.

A guide (``point_to``) is an ordered list of places the user walks through
one step at a time. One guide is on screen at once; it stays until the user
finishes or collapses it, and calls made shortly after one another join it.
A step can carry a check; the presenter reads it on Blender's main thread and
marks the step done, which moves the guide on by itself. In a hands-on guide
("Try it yourself" after a demo) the user does every step and "Show this step"
plays that step's demo; finished guides are kept until the presenter records them.

Computer control is also gated here: a control that would move the user's
real pointer waits for a short, visible countdown, and Esc or Stop in the
viewport cancels control for the rest of that run.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
import threading
import time


Rect = tuple[float, float, float, float]
Point = tuple[float, float]

COUNTDOWN_SECONDS = 3.0
# A new control within this time continues the same sequence without a new countdown.
SEQUENCE_SECONDS = 20.0
_MAX_MARKS = 48
# A look, read or edit stays on screen at least this long from its start, then fades out.
MIN_DWELL = 1.5
FADE = .4
# How long a finished mark stays visible after its tool ends, by kind.
_LINGER = {"observe": FADE, "screen": FADE, "inspect": FADE, "edit": FADE, "organize": 8.0, "control": 1.2}
_DWELL_KINDS = frozenset({"observe", "screen", "inspect", "edit"})
# Running marks without an end (a crashed or abandoned tool) expire after this.
_RUNNING_LIMIT = 180.0
# Finished marks the user can replay from the activity island, newest last.
FOOTPRINT_KINDS = frozenset({"observe", "inspect", "edit", "organize"})
_MAX_FOOTPRINTS = 16
# The same look, read or edit repeated within this time stays one footprint.
_FOOTPRINT_JOIN_SECONDS = 10.0
# A replayed footprint shows its frame this long, then fades.
REPLAY_SECONDS = 3.0
# A guide holds at most this many steps; calls within GUIDE_JOIN_SECONDS of the last one join it.
MAX_GUIDE_STEPS = 12
GUIDE_JOIN_SECONDS = 20.0
# A step seen done moves on after this long; the last one finishes the guide after GUIDE_FINISH_SECONDS.
GUIDE_ADVANCE_SECONDS = .8
GUIDE_FINISH_SECONDS = 1.5
# What a step's check can read (see GuideCheck).
CHECK_KINDS = ("property", "selected", "active", "mode", "modifier", "tab")


@dataclass(frozen=True)
class ControlTarget:
    """What a computer tool is about to do; every text field is already bounded."""

    tool: str
    label: str = ""
    app: str = ""
    window_point: Point | None = None
    window_frame: Rect | None = None
    takes_pointer: bool = False
    blender: bool = False


@dataclass(frozen=True)
class Mark:
    id: int
    kind: str
    session_id: str
    started_at: float
    ended_at: float = 0.0
    ok: bool = True
    area_type: str = ""
    area_key: int = 0
    window_key: int = 0
    objects: tuple[str, ...] = ()
    count: int = 0
    control: ControlTarget | None = None
    countdown_until: float = 0.0
    restore_id: int = 0

    @property
    def running(self) -> bool:
        return not self.ended_at


def visible_until(mark: Mark) -> float:
    """When a finished mark leaves the screen; looks, reads and edits stay at least ``MIN_DWELL``."""
    until = mark.ended_at + _LINGER.get(mark.kind, FADE)
    if mark.kind in _DWELL_KINDS:
        until = max(until, mark.started_at + MIN_DWELL + FADE)
    return until


@dataclass(frozen=True)
class Footprint:
    """A finished look, read, edit or view move, kept so the user can see it again."""

    id: int
    kind: str
    session_id: str
    at: float
    objects: tuple[str, ...] = ()
    area_type: str = ""
    area_key: int = 0
    restore_id: int = 0


@dataclass(frozen=True)
class GuideCheck:
    """What shows that a step is done; ``point_to`` bounds every field.

    ``property``: the RNA ``path`` (from scene, object, world, view_layer or
    material) reads ``value``; ``selected`` / ``active``: the object ``name`` is
    selected / the active object; ``mode``: the active object's mode is
    ``value``; ``modifier``: ``name`` (or the active object) has a modifier of
    type ``value``; ``tab``: a Properties editor shows the tab ``value``.
    """

    kind: str
    value: str = ""
    path: str = ""
    name: str = ""


@dataclass(frozen=True)
class GuideStep:
    """One place the user is shown: a Studio control, a Blender editor or a scene object.

    ``tab`` switches the Properties editor; ``label`` is the text Blender's own
    search (Properties) or filter (Outliner) lights. ``check`` completes the
    step when it holds; ``source`` is the ``point_to`` call that showed it.
    Every field is bounded by ``point_to``.
    """

    kind: str
    key: str
    message: str
    title: str = ""
    tab: str = ""
    label: str = ""
    offer_help: bool = False
    check: GuideCheck | None = None
    source: str = ""


@dataclass(frozen=True)
class Guide:
    id: int
    session_id: str
    steps: tuple[GuideStep, ...]
    index: int = 0
    # Every (re)play of a step, including Replay and reopening a collapsed guide, starts a new run.
    run: int = 0
    collapsed: bool = False
    updated_at: float = 0.0
    # A hands-on guide ("Try it yourself"): the user does each step; a Properties tab waits for their click.
    hands_on: bool = False
    # Steps seen done, the ones the Agent did, and when the current step was seen done
    # (0 when it was done before the user came back to it, so it does not move on again).
    done: frozenset[int] = frozenset()
    helped: frozenset[int] = frozenset()
    done_at: float = 0.0
    # The step being done for the user ("Show this step"), when that ended while its check
    # had not held yet, and a step whose showing ended without it being done.
    helping: int = -1
    help_ended: float = 0.0
    missed: int = -1

    @property
    def step(self) -> GuideStep:
        return self.steps[self.index]

    @property
    def last(self) -> bool:
        return self.index >= len(self.steps) - 1


@dataclass(frozen=True)
class GuideEnd:
    """A guide that left the screen: ``done`` (the user went through it), ``closed`` or ``replaced``."""

    guide: Guide
    reason: str
    at: float


class PresenceBus:
    def __init__(self, clock: Callable[[], float] = time.monotonic,
                 wall: Callable[[], float] = time.time) -> None:
        self._clock, self._wall = clock, wall
        self._lock = threading.Lock()
        self._marks: dict[int, Mark] = {}
        self._next_id = 1
        self._revision = 0
        # Session -> wall time of the user's Esc or Stop; a run started earlier stays stopped.
        self._control_cancelled: dict[str, float] = {}
        # Session -> clock time the last pointer-taking control ended.
        self._pointer_sequence: dict[str, float] = {}
        self._footprints: deque[Footprint] = deque(maxlen=_MAX_FOOTPRINTS)
        self._replay: tuple[Footprint, float] | None = None
        self._guide: Guide | None = None
        self._next_guide = 1
        self._ended: deque[GuideEnd] = deque(maxlen=8)

    @property
    def revision(self) -> int:
        return self._revision

    def now(self) -> float:
        return self._clock()

    def begin(self, kind: str, session_id: str, *, area_type: str = "", area_key: int = 0,
              window_key: int = 0, objects: tuple[str, ...] = (), count: int = 0,
              control: ControlTarget | None = None, restore_id: int = 0) -> int:
        with self._lock:
            mark_id = self._next_id
            self._next_id += 1
            self._marks[mark_id] = Mark(
                mark_id, kind, str(session_id or ""), self._clock(), area_type=area_type, area_key=area_key,
                window_key=window_key, objects=tuple(objects)[:16], count=count, control=control,
                restore_id=restore_id)
            self._prune()
            self._revision += 1
            return mark_id

    def update(self, mark_id: int, *, countdown_until: float | None = None,
               control: ControlTarget | None = None, objects: tuple[str, ...] | None = None) -> None:
        with self._lock:
            mark = self._marks.get(mark_id)
            if mark is None:
                return
            if countdown_until is not None:
                mark = replace(mark, countdown_until=countdown_until)
            if control is not None:
                mark = replace(mark, control=control)
            if objects is not None:
                mark = replace(mark, objects=tuple(objects)[:16])
            self._marks[mark_id] = mark
            self._revision += 1

    def end(self, mark_id: int, *, ok: bool = True, objects: tuple[str, ...] | None = None,
            count: int | None = None) -> None:
        with self._lock:
            mark = self._marks.get(mark_id)
            if mark is None or mark.ended_at:
                return
            ended = replace(mark, ended_at=max(self._clock(), mark.started_at + 1e-6), ok=ok, countdown_until=0.0)
            if objects is not None:
                ended = replace(ended, objects=tuple(objects)[:16])
            if count is not None:
                ended = replace(ended, count=count)
            self._marks[mark_id] = ended
            if ended.kind == "control" and ended.control is not None and ended.control.takes_pointer:
                self._pointer_sequence[ended.session_id] = ended.ended_at
            if ended.ok and ended.kind in FOOTPRINT_KINDS:
                self._remember(ended)
            self._revision += 1

    def dismiss(self, mark_id: int) -> None:
        with self._lock:
            if self._marks.pop(mark_id, None) is not None:
                self._revision += 1

    # ------------------------------------------------------------------ footprints

    def _remember(self, mark: Mark) -> None:
        """Keep a finished mark the user can replay; a repeat of the last one only moves its time."""
        if mark.kind in {"inspect", "edit"} and not mark.objects:
            return
        if mark.kind == "organize" and not mark.restore_id:
            return
        last = self._footprints[-1] if self._footprints else None
        if (last is not None and mark.kind != "organize" and last.kind == mark.kind
                and last.session_id == mark.session_id and last.objects == mark.objects
                and last.area_type == mark.area_type and mark.ended_at - last.at <= _FOOTPRINT_JOIN_SECONDS):
            self._footprints[-1] = replace(last, at=mark.ended_at)
            return
        self._footprints.append(Footprint(mark.id, mark.kind, mark.session_id, mark.ended_at, mark.objects,
                                          mark.area_type, mark.area_key, mark.restore_id))

    def footprints(self, limit: int = 8) -> tuple[Footprint, ...]:
        """The newest footprints first."""
        with self._lock:
            return tuple(reversed(self._footprints))[:max(0, limit)]

    def replay(self, footprint_id: int) -> bool:
        """Show a footprint again for ``REPLAY_SECONDS``; a new replay replaces the previous one."""
        with self._lock:
            footprint = next((item for item in self._footprints if item.id == footprint_id), None)
            if footprint is None:
                return False
            self._replay = (footprint, self._clock())
            self._revision += 1
            return True

    def replaying(self, now: float | None = None) -> tuple[Footprint, float] | None:
        """The replayed footprint and when its replay started, until it has faded."""
        now = self._clock() if now is None else now
        with self._lock:
            replay = self._replay
        if replay is None or now - replay[1] > REPLAY_SECONDS + FADE:
            return None
        return replay

    # ------------------------------------------------------------------ guides

    def show_guide(self, session_id: str, steps: tuple[GuideStep, ...], *, join: bool = True,
                   hands_on: bool = False) -> Guide | None:
        """Show steps to the user: they join the session's open guide or replace whatever is shown."""
        steps = tuple(steps)[:MAX_GUIDE_STEPS]
        if not steps:
            return None
        session_id = str(session_id or "")
        with self._lock:
            now = self._clock()
            current = self._guide
            if (join and current is not None and current.session_id == session_id
                    and now - current.updated_at <= GUIDE_JOIN_SECONDS and len(current.steps) < MAX_GUIDE_STEPS):
                guide = replace(current, steps=(current.steps + steps)[:MAX_GUIDE_STEPS], updated_at=now,
                                hands_on=current.hands_on or hands_on)
            else:
                if current is not None:
                    self._ended.append(GuideEnd(current, "replaced", now))
                guide = Guide(self._next_guide, session_id, steps, updated_at=now, hands_on=hands_on)
                self._next_guide += 1
            self._guide = guide
            self._revision += 1
            return guide

    def guide(self) -> Guide | None:
        with self._lock:
            return self._guide

    def _change_guide(self, guide_id: int, **changes: int | bool | float) -> Guide | None:
        with self._lock:
            guide = self._guide
            if guide is None or guide.id != guide_id:
                return None
            self._guide = replace(guide, **changes)
            self._revision += 1
            return self._guide

    def guide_go(self, guide_id: int, index: int) -> None:
        """Show another step (and play it from the start)."""
        guide = self.guide()
        if guide is not None and guide.id == guide_id:
            self._change_guide(guide_id, index=max(0, min(int(index), len(guide.steps) - 1)), run=guide.run + 1,
                               collapsed=False, done_at=0.0)

    def guide_replay(self, guide_id: int) -> None:
        guide = self.guide()
        if guide is not None and guide.id == guide_id:
            self._change_guide(guide_id, run=guide.run + 1, collapsed=False)

    def guide_collapse(self, guide_id: int) -> None:
        self._change_guide(guide_id, collapsed=True)

    def guide_expand(self, guide_id: int) -> None:
        """Reopen a collapsed guide at its current step, pointing it out again."""
        self.guide_replay(guide_id)

    def finish_guide(self, guide_id: int, reason: str = "done") -> None:
        """The guide leaves the screen; ``reason`` is ``done`` (the user went through it) or ``closed``."""
        with self._lock:
            if self._guide is not None and self._guide.id == guide_id:
                self._ended.append(GuideEnd(self._guide, reason, self._clock()))
                self._guide = None
                self._revision += 1

    def guide_done(self, guide_id: int, index: int) -> None:
        """A step's check held, or the Agent did it: the step is done (and moves on, see guide_advance)."""
        with self._lock:
            guide = self._guide
            if guide is None or guide.id != guide_id or not 0 <= index < len(guide.steps) or index in guide.done:
                return
            helped = guide.helped | {index} if guide.helping == index else guide.helped
            self._guide = replace(guide, done=guide.done | {index}, helped=helped,
                                  done_at=self._clock() if index == guide.index else guide.done_at,
                                  helping=-1 if guide.helping == index else guide.helping,
                                  help_ended=0.0 if guide.helping == index else guide.help_ended,
                                  missed=-1 if guide.missed == index else guide.missed)
            self._revision += 1

    def guide_advance(self, guide_id: int, now: float | None = None) -> bool:
        """Move past the current step once it has been done for a moment; the last one finishes the guide."""
        with self._lock:
            guide = self._guide
            if guide is None or guide.id != guide_id or guide.index not in guide.done or not guide.done_at:
                return False
            now = self._clock() if now is None else now
            if now - guide.done_at < (GUIDE_FINISH_SECONDS if guide.last else GUIDE_ADVANCE_SECONDS):
                return False
            if guide.last:
                self._ended.append(GuideEnd(guide, "done", now))
                self._guide = None
            else:
                self._guide = replace(guide, index=guide.index + 1, run=guide.run + 1, done_at=0.0,
                                      collapsed=False)
            self._revision += 1
            return True

    def guide_help(self, guide_id: int, index: int) -> bool:
        """The user asked the Agent to do a step; its run reports back with ``guide_help_finished``."""
        with self._lock:
            guide = self._guide
            if (guide is None or guide.id != guide_id or not 0 <= index < len(guide.steps) or index in guide.done
                    or guide.helping >= 0):
                return False
            self._guide = replace(guide, helping=index, help_ended=0.0,
                                  missed=-1 if guide.missed == index else guide.missed)
            self._revision += 1
            return True

    def guide_help_finished(self, guide_id: int, index: int, *, ok: bool) -> None:
        """The Agent's run for a step ended.

        A step without a check is done when the run went well; one with a check
        stays "being done" until the presenter reads it (``guide_done``) or gives
        up (``guide_help_missed``); a failed run leaves the step to the user.
        """
        with self._lock:
            guide = self._guide
            if guide is None or guide.id != guide_id or guide.helping != index:
                return
            now = self._clock()
            if ok and guide.steps[index].check is None:
                guide = replace(guide, helping=-1, help_ended=0.0, done=guide.done | {index},
                                helped=guide.helped | {index}, done_at=now if index == guide.index else guide.done_at)
            elif ok:
                guide = replace(guide, help_ended=now)
            else:
                guide = replace(guide, helping=-1, help_ended=0.0, missed=index)
            self._guide = guide
            self._revision += 1

    def guide_help_missed(self, guide_id: int, index: int) -> None:
        """The Agent's run ended well but the step's check still does not hold."""
        with self._lock:
            guide = self._guide
            if guide is None or guide.id != guide_id or guide.helping != index or index in guide.done:
                return
            self._guide = replace(guide, helping=-1, help_ended=0.0, missed=index)
            self._revision += 1

    def take_ended(self) -> tuple[GuideEnd, ...]:
        """Guides that left the screen since the last call, oldest first."""
        with self._lock:
            ended = tuple(self._ended)
            self._ended.clear()
            return ended

    def collapse_guides(self, session_id: str) -> None:
        """The user wrote to the conversation: its guide steps aside without disappearing."""
        with self._lock:
            guide = self._guide
            if guide is not None and guide.session_id == str(session_id or "") and not guide.collapsed:
                self._guide = replace(guide, collapsed=True)
                self._revision += 1

    def get(self, mark_id: int) -> Mark | None:
        with self._lock:
            return self._marks.get(mark_id)

    def marks(self, now: float | None = None) -> tuple[Mark, ...]:
        """Running marks and recently finished ones, oldest first."""
        now = self._clock() if now is None else now
        with self._lock:
            return tuple(mark for mark in self._marks.values() if self._visible(mark, now))

    @staticmethod
    def _visible(mark: Mark, now: float) -> bool:
        if mark.running:
            return now - mark.started_at <= _RUNNING_LIMIT
        return now <= visible_until(mark)

    def _prune(self) -> None:
        now = self._clock()
        for mark_id in [key for key, mark in self._marks.items() if not self._visible(mark, now)]:
            del self._marks[mark_id]
        while len(self._marks) > _MAX_MARKS:
            del self._marks[next(iter(self._marks))]

    def clear(self) -> None:
        with self._lock:
            self._marks.clear()
            self._control_cancelled.clear()
            self._pointer_sequence.clear()
            self._footprints.clear()
            self._replay = None
            self._guide = None
            self._ended.clear()
            self._revision += 1

    # ------------------------------------------------------------------ control

    def cancel_control(self, session_id: str) -> None:
        """Esc or Stop in the viewport: no further control in this run.

        Running control marks leave at once, so the frame and the pointer never
        suggest the Agent still holds the mouse; their tools see the mark gone.
        """
        session_id = str(session_id or "")
        with self._lock:
            self._control_cancelled[session_id] = self._wall()
            for mark_id, mark in list(self._marks.items()):
                if mark.kind == "control" and mark.session_id == session_id and mark.running:
                    del self._marks[mark_id]
            self._revision += 1

    def control_cancelled(self, session_id: str, run_started_at: float) -> bool:
        """Whether the user stopped control after this run began (wall time)."""
        with self._lock:
            cancelled = self._control_cancelled.get(str(session_id or ""))
        return cancelled is not None and cancelled >= float(run_started_at or 0.0)

    def needs_countdown(self, session_id: str) -> bool:
        with self._lock:
            last = self._pointer_sequence.get(str(session_id or ""))
        return last is None or self._clock() - last > SEQUENCE_SECONDS

    def wait_countdown(self, mark_id: int, seconds: float, cancel: threading.Event,
                       run_started_at: float, *, step: float = .05) -> bool:
        """Worker thread: show the countdown, then continue unless stopped."""
        mark = self.get(mark_id)
        if mark is None:
            return False
        self.update(mark_id, countdown_until=self._clock() + seconds)
        deadline = self._clock() + seconds
        while self._clock() < deadline:
            if cancel.is_set() or self.control_cancelled(mark.session_id, run_started_at):
                return False
            current = self.get(mark_id)
            if current is None or not current.running:
                return False
            if cancel.wait(step):
                return False
        self.update(mark_id, countdown_until=0.0)
        return not self.control_cancelled(mark.session_id, run_started_at)

    def active_control(self, now: float | None = None) -> Mark | None:
        """The newest running control mark, if any."""
        now = self._clock() if now is None else now
        with self._lock:
            running = [mark for mark in self._marks.values()
                       if mark.kind == "control" and mark.running and now - mark.started_at <= _RUNNING_LIMIT]
        return running[-1] if running else None


PRESENCE = PresenceBus()
