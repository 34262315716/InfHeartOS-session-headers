"""The stage the Agent's demos play on: one track per hero, their clocks, and who may change the scene.

The ``demonstrate`` tool posts a demo from its worker and waits for it. Every hero that
demonstrates gets a track of its own (``actor``), so several heroes show their work side by side,
each with its own pointer. The player on Blender's main thread plays every track at a person's
pace: a hero's pointer glides to each step's target, key caps or a menu path say what is pressed,
a drag line carries the value, and the step's action runs once, as one undo step, while a caption
names it.

Pointers move together, but a change to the scene takes the stage: a track asks for it (``gate``)
when its step is about to change something, and waits while another hero's change is running, while
another hero keeps edit mode (Blender's mode, selection and active object are shared by everyone),
for a moment after the last change so it can be seen, for the user's go-ahead in step-by-step mode,
or while the user does the step themselves. A waiting track's clock stands still, so it resumes
exactly where it stopped.

A demonstrated step takes the whole stage. A scene tool's change (a "tool" step, from heroes building
at once) names the objects it changes, enters and leaves edit mode itself and never relies on the
selection, so it takes the stage only for those objects: changes to different objects go on together,
and a change to an object another change holds waits for it (``waiting_on`` names the object).

The user can pause one hero or everyone, change the speed, hold the scene (their hand in the view),
take a step over, or write; a message stops a demo once its current step is done, so the hero hears
it before the next one. Nothing here touches Blender: the player claims a step's action when its
time comes, runs it and reports the result. Every change is a new frozen ``Demo`` under one lock,
so the draw path reads consistent snapshots while workers wait on a condition.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
import threading
import time

# A step's timeline at 1x, in seconds: the pointer glides to the target, the keys or the menu
# path show and the click lands at CUE, a drag runs over DRAG, the action runs at ACT (at the
# drag's end when there is one) and the step holds its result until END. The player plans each
# run's hand and moves these times with it (``set_beats``): a far or small target takes longer.
GLIDE = .8
CUE = .8
DRAG = (1.5, 2.4)
ACT = 1.6
END = 3.6
SPEEDS = (.5, 1.0, 2.0, 4.0)
MAX_STEPS = 12
# The demo menu's hero count: 0 lets the task decide, otherwise exactly this many heroes, at most MAX_HEROES.
MAX_HEROES = 8
# The hero count the menu shows before the user picks one (its − and + start here).
DEFAULT_CREW = 3
# A finished demo stays on screen until closed; a stopped or failed one leaves after this.
LINGER = 6.0
# Two changes to the scene are at least this far apart (at 1x), so each can be seen.
QUIET = 1.0
STATUSES = ("playing", "finished", "stopped", "failed")
# Why a step's change waits: another hero's change runs, another hero keeps edit mode, the last
# change is still being seen, the user has not let it go yet (step by step), or the user does it.
WAITS = ("busy", "mode", "quiet", "approve", "user")
# Actions that change Blender's mode, selection, active object or view: they wait while another
# hero keeps edit mode. Modifiers, materials and property values change data only.
SHARED_ACTIONS = frozenset({"add", "select", "mode", "select_faces", "move", "rotate", "scale", "extrude", "inset",
                            "bevel", "loop_cut", "smooth", "view"})


@dataclass(frozen=True)
class DemoStep:
    """One action the Agent shows. ``params`` were validated by the tool; ``keys``, ``path`` and
    ``value`` are what the overlay shows (key caps, the menu path and what a drag carries)."""

    action: str
    caption: str
    params: dict = field(default_factory=dict, hash=False, compare=False)
    keys: tuple[str, ...] = ()
    path: tuple[str, ...] = ()
    value: str = ""
    drag: bool = False

    @property
    def act_at(self) -> float:
        return DRAG[1] if self.drag else ACT

    @property
    def gate_at(self) -> float:
        """When the step asks for the stage: before its drag starts, or when its action is due."""
        return DRAG[0] if self.drag else ACT


@dataclass(frozen=True)
class StepResult:
    """What a step's action did: ``note`` names what it made or why it failed (for the model);
    ``undo`` is the registered operator that holds its undo step, 0 when there is none, and
    ``faces`` the mesh's face count after a mesh edit (0 otherwise). ``by_user`` marks a step the
    user did themselves."""

    ok: bool
    note: str = ""
    objects: tuple[str, ...] = ()
    undo: int = 0
    faces: int = 0
    by_user: bool = False


@dataclass(frozen=True)
class Demo:
    id: int
    session_id: str
    title: str
    steps: tuple[DemoStep, ...]
    source: str = ""
    index: int = 0
    # When the current step's timeline started, moved by pauses and speed changes so the
    # elapsed time stays continuous.
    started: float = 0.0
    paused: bool = False
    held: bool = False
    stopped_clock: float = 0.0
    speed: float = 1.0
    results: tuple[StepResult | None, ...] = ()
    # The current step's action was handed to the player and has not reported yet.
    acting: bool = False
    status: str = "playing"
    ended_at: float = 0.0
    # Every (re)play of a step starts a new run, so a late result of an earlier run is ignored.
    run: int = 0
    # Only this step is shown ("Show this step" while the user tries it).
    single: bool = False
    # The hero this track belongs to (one track per hero and conversation), the speaker snapshot
    # the player names and shows it by, and its color: the order heroes came on stage.
    actor: str = ""
    speaker: dict = field(default_factory=dict, hash=False, compare=False)
    slot: int = 0
    # Why the current step's change waits (WAITS, "" when it does not), the track it waits for and, for a
    # scene tool's change, the object that track holds.
    waiting: str = ""
    waiting_for: int = 0
    waiting_on: str = ""
    # The run whose change has the stage, the run the user let go (step by step) and the run the
    # user does themselves ("I'll do this step") with the hands-on guide that shows it.
    gated: int = -1
    approved: int = -1
    user_run: int = -1
    guide_id: int = 0
    # The user asked to do the hero's next step (the current one had already started).
    user_next: bool = False
    # Stop once the current step is done ("message": the user wrote) and why the demo stopped.
    stop_after: str = ""
    reason: str = ""
    # "Finish now": the steps run at once, without their animation.
    rush: bool = False
    # The object this hero works on; an action without an object uses it.
    focus: str = ""
    # When this run's action is due and when the run ends (1x seconds), as the player planned the
    # hero's hand for it (``set_beats``); 0 uses the step's own times.
    act_time: float = 0.
    end_time: float = 0.

    @property
    def step(self) -> DemoStep:
        return self.steps[min(self.index, len(self.steps) - 1)]

    @property
    def act_at(self) -> float:
        return self.act_time or self.step.act_at

    @property
    def end_at(self) -> float:
        return self.end_time or END

    @property
    def frozen(self) -> bool:
        return self.paused or self.held or bool(self.waiting)

    def elapsed(self, now: float) -> float:
        """Seconds of the current step's timeline played so far, at 1x."""
        if self.rush:
            return self.end_at + 1.0
        clock = self.stopped_clock if self.frozen else now
        return max(0.0, (clock - self.started) * self.speed)

    def done_steps(self) -> int:
        return sum(1 for result in self.results if result is not None and result.ok)


def _freeze(demo: Demo, now: float, **changes: bool | str | int) -> Demo:
    """``demo`` with ``changes`` to what freezes it; the clock stops or goes on from where it stood."""
    was = demo.frozen
    demo = replace(demo, **changes)
    if demo.frozen and not was:
        return replace(demo, stopped_clock=now)
    if was and not demo.frozen:
        return replace(demo, started=demo.started + now - demo.stopped_clock)
    return demo


class DemoBus:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Condition()
        self._demos: dict[int, Demo] = {}
        self._next_id = 1
        self._revision = 0
        # The tracks whose change runs now (a demonstrated step holds the whole stage: None; a scene tool's
        # change the objects it names), the track that keeps edit mode, and when the next change may come so
        # the last one can be seen (any change, or one to these objects).
        self._busy: dict[int, frozenset[str] | None] = {}
        self._edit_owner = 0
        self._quiet_until = 0.0
        self._quiet_objects: dict[str, float] = {}
        # When the player last drew the stage; a staged scene tool runs at once when nobody plays it.
        self._seen = 0.0
        # Conversations played step by step, and each conversation's heroes in the order they came on stage.
        self._step_sessions: set[str] = set()
        self._slots: dict[str, list[str]] = {}

    @property
    def revision(self) -> int:
        return self._revision

    def now(self) -> float:
        return self._clock()

    # ------------------------------------------------------------------ reading

    def current(self) -> Demo | None:
        """The newest track on stage (the only one while a single hero demonstrates)."""
        with self._lock:
            return self._demos[max(self._demos)] if self._demos else None

    def tracks(self) -> tuple[Demo, ...]:
        """Every track on stage, in the order they came."""
        with self._lock:
            return tuple(self._demos[key] for key in sorted(self._demos))

    def get(self, demo_id: int) -> Demo | None:
        with self._lock:
            return self._demos.get(demo_id)

    def step_by_step(self, session_id: str) -> bool:
        with self._lock:
            return str(session_id or "") in self._step_sessions

    @property
    def edit_owner(self) -> int:
        return self._edit_owner

    # ------------------------------------------------------------------ changes

    def _set(self, demo: Demo) -> Demo:
        self._demos[demo.id] = demo
        self._revision += 1
        self._lock.notify_all()
        return demo

    def _get(self, demo_id: int) -> Demo | None:
        return self._demos.get(demo_id)

    def _release(self, demo_id: int) -> None:
        """A track that stops playing gives back the stage and edit mode."""
        self._busy.pop(demo_id, None)
        if self._edit_owner == demo_id:
            self._edit_owner = 0

    def _end(self, demo: Demo, status: str, reason: str = "") -> Demo:
        self._release(demo.id)
        return replace(demo, status=status, ended_at=self._clock(), acting=False, waiting="", waiting_for=0,
                       waiting_on="", reason=reason or demo.reason, paused=False, held=False)

    def _slot(self, session_id: str, actor: str) -> int:
        heroes = self._slots.setdefault(session_id, [])
        if actor not in heroes:
            heroes.append(actor)
        return heroes.index(actor)

    def seat(self, session_id: str, actors: tuple[str, ...]) -> None:
        """A crew comes on stage: its heroes take the pointer colors in this order, from the first, so a crew of
        eight shows eight different colors (heroes building at once)."""
        with self._lock:
            self._slots[str(session_id or "")] = [str(actor) for actor in actors]

    def slot(self, session_id: str, actor: str) -> int:
        """The hero's color slot in the conversation: the order it came on stage (heroes building at once come
        in the order of the crew)."""
        with self._lock:
            return self._slot(str(session_id or ""), str(actor or ""))

    def start(self, session_id: str, title: str, steps: tuple[DemoStep, ...], *, source: str = "",
              single: bool = False, actor: str = "", speaker: dict | None = None,
              speed: float | None = None) -> Demo | None:
        """Show a new demo from its first step on the hero's track; the hero's demo still playing stops."""
        steps = tuple(steps)[:MAX_STEPS]
        if not steps:
            return None
        session_id, actor = str(session_id or ""), str(actor or "")
        with self._lock:
            now = self._clock()
            for previous in list(self._demos.values()):
                if previous.session_id != session_id or previous.actor != actor:
                    continue
                if previous.status == "playing":
                    self._demos[previous.id] = self._end(previous, "stopped")
                # A hero's track holds its newest demo; an older one that ended leaves the stage.
                if not single and not previous.single:
                    del self._demos[previous.id]
            demo = Demo(self._next_id, session_id, str(title or "")[:80], steps, source, started=now,
                        results=(None,) * len(steps), single=single, actor=actor, speaker=dict(speaker or {}),
                        slot=self._slot(session_id, actor), speed=speed if speed in SPEEDS else 1.0)
            self._next_id += 1
            # The player has a moment to pick a new demo up before a staged tool gives up on it.
            self._seen = max(self._seen, now)
            return self._set(demo)

    def touch(self) -> None:
        """The player draws the stage now."""
        self._seen = self._clock()

    def wait_claim(self, demo_id: int, cancel: threading.Event, *, idle: float = 2.0) -> str:
        """A staged change waits until the player lets it go: "go" once its action is claimed, "stopped" when the
        demo ended or ``cancel`` was set first, "direct" when nobody has drawn the stage for ``idle`` seconds."""
        with self._lock:
            while True:
                demo = self._get(demo_id)
                if demo is None or demo.status != "playing" or cancel.is_set():
                    return "stopped"
                if demo.acting:
                    return "go"
                if self._clock() - self._seen > idle:
                    return "direct"
                self._lock.wait(.1)

    def wait(self, demo_id: int, cancel: threading.Event, timeout: float | None = None, *,
             interrupt: Callable[[], bool] | None = None) -> Demo | None:
        """Block until the demo stops playing, ``cancel`` is set or ``timeout`` passes; return it.

        When ``interrupt`` turns true (the user wrote), the demo stops once its current step is done.
        """
        deadline = None if timeout is None else self._clock() + timeout
        asked = False
        while True:
            if interrupt is not None and not asked and interrupt():
                asked = self.stop_after_step(demo_id, "message")
            with self._lock:
                demo = self._get(demo_id)
                if demo is None or demo.status != "playing" or cancel.is_set():
                    return demo
                remaining = None if deadline is None else deadline - self._clock()
                if remaining is not None and remaining <= 0:
                    return demo
                self._lock.wait(min(.25, remaining) if remaining is not None else .25)

    def pause(self, demo_id: int, paused: bool) -> bool:
        with self._lock:
            demo = self._get(demo_id)
            if demo is None or demo.status != "playing" or demo.paused == paused:
                return False
            self._set(_freeze(demo, self._clock(), paused=paused))
            return True

    def pause_session(self, session_id: str, paused: bool) -> bool:
        """Pause or play every hero of a conversation."""
        with self._lock:
            changed = False
            for demo in list(self._demos.values()):
                if demo.session_id == session_id and demo.status == "playing" and demo.paused != paused:
                    self._set(_freeze(demo, self._clock(), paused=paused))
                    changed = True
            return changed

    def hold(self, demo_id: int, held: bool) -> bool:
        """The user's hand is in the scene: the demo waits until it is gone."""
        with self._lock:
            demo = self._get(demo_id)
            if demo is None or demo.status != "playing" or demo.held == held:
                return False
            self._set(_freeze(demo, self._clock(), held=held))
            return True

    def hold_all(self, held: bool) -> bool:
        """The user's hand is in the scene: every hero waits until it is gone."""
        with self._lock:
            changed = False
            for demo in list(self._demos.values()):
                if demo.status == "playing" and demo.held != held:
                    self._set(_freeze(demo, self._clock(), held=held))
                    changed = True
            return changed

    def set_speed(self, demo_id: int, speed: float) -> bool:
        if speed not in SPEEDS:
            return False
        with self._lock:
            demo = self._get(demo_id)
            if demo is None or demo.speed == speed:
                return False
            self._set(self._speed(demo, speed))
            return True

    def set_session_speed(self, session_id: str, speed: float) -> bool:
        """Every hero of a conversation plays at ``speed`` from now on."""
        if speed not in SPEEDS:
            return False
        with self._lock:
            changed = False
            for demo in list(self._demos.values()):
                if demo.session_id == session_id and demo.speed != speed:
                    self._set(self._speed(demo, speed))
                    changed = True
            return changed

    def _speed(self, demo: Demo, speed: float) -> Demo:
        now = self._clock()
        elapsed = demo.elapsed(now) if not demo.rush else 0.0
        clock = demo.stopped_clock if demo.frozen else now
        return replace(demo, speed=speed, started=clock - elapsed / speed)

    def set_step_by_step(self, session_id: str, on: bool) -> None:
        """Step by step: every change to the scene waits for the user's go-ahead (``approve``)."""
        with self._lock:
            session_id = str(session_id or "")
            if on:
                self._step_sessions.add(session_id)
            else:
                self._step_sessions.discard(session_id)
                for demo in list(self._demos.values()):
                    if demo.session_id == session_id and demo.waiting == "approve":
                        self._set(_freeze(demo, self._clock(), waiting="", waiting_for=0, waiting_on=""))
            self._revision += 1
            self._lock.notify_all()

    def approve(self, demo_id: int | None = None, session_id: str = "") -> Demo | None:
        """Let a waiting change go: that track's, or the one of ``session_id`` that has waited longest."""
        with self._lock:
            waiting = [demo for demo in self._demos.values() if demo.status == "playing" and demo.waiting == "approve"
                       and (demo_id is None or demo.id == demo_id) and (not session_id or demo.session_id == session_id)]
            if not waiting:
                return None
            demo = min(waiting, key=lambda item: item.stopped_clock)
            return self._set(_freeze(demo, self._clock(), approved=demo.run, waiting="", waiting_for=0,
                                     waiting_on=""))

    def awaiting(self, session_id: str = "") -> Demo | None:
        """The track whose change has waited longest for the user's go-ahead."""
        with self._lock:
            waiting = [demo for demo in self._demos.values() if demo.status == "playing" and demo.waiting == "approve"
                       and (not session_id or demo.session_id == session_id)]
            return min(waiting, key=lambda item: item.stopped_clock) if waiting else None

    # ------------------------------------------------------------------ the stage

    def gate(self, demo_id: int, run: int, objects: frozenset[str] = frozenset()) -> bool:
        """The step's change asks for the stage; until it gets it the track's clock stands still.

        ``objects`` are the objects a scene tool's change touches (the player reads them from the scene).
        """
        with self._lock:
            return self._gate(demo_id, run, objects)

    def _holder(self, demo: Demo, objects: frozenset[str]) -> tuple[int, str]:
        """The running change this one waits for, and the object they share ("" when it is the whole stage)."""
        light = demo.step.action == "tool"
        for other, held in self._busy.items():
            if other == demo.id or other not in self._demos:
                continue
            if not light or held is None:
                return other, ""
            shared = sorted(objects & held)
            if shared:
                return other, shared[0]
        return 0, ""

    def _quiet(self, demo: Demo, objects: frozenset[str], now: float) -> bool:
        """The last change (any, or one to these objects for a scene tool's change) is still being seen."""
        if demo.rush:
            return False
        if now < self._quiet_until:
            return True
        return demo.step.action == "tool" and any(now < self._quiet_objects.get(name, 0.) for name in objects)

    def _gate(self, demo_id: int, run: int, objects: frozenset[str] = frozenset()) -> bool:
        demo = self._get(demo_id)
        if demo is None or demo.status != "playing" or demo.run != run or demo.paused or demo.held:
            return False
        if demo.gated == run:
            return True
        now = self._clock()
        wait, other, held = "", 0, ""
        holder, shared = self._holder(demo, objects)
        if demo.user_run == run:
            wait = "user"
        elif demo.session_id in self._step_sessions and demo.approved != run and not demo.rush:
            wait = "approve"
        elif holder:
            wait, other, held = "busy", holder, shared
        elif (demo.step.action in SHARED_ACTIONS and self._edit_owner and self._edit_owner != demo.id
              and self._edit_owner in self._demos):
            wait, other = "mode", self._edit_owner
        elif self._quiet(demo, objects, now):
            wait = "quiet"
        if wait:
            if demo.waiting != wait or demo.waiting_for != other or demo.waiting_on != held:
                self._set(_freeze(demo, now, waiting=wait, waiting_for=other, waiting_on=held))
            return False
        self._busy[demo.id] = frozenset(objects) if demo.step.action == "tool" else None
        self._set(_freeze(demo, now, waiting="", waiting_for=0, waiting_on="", gated=run))
        return True

    def set_beats(self, demo_id: int, run: int, act: float, end: float) -> bool:
        """The player planned this run's hand: its action is due at ``act`` and it ends at ``end``
        (1x seconds into the run). Only before the action has run."""
        with self._lock:
            demo = self._get(demo_id)
            if (demo is None or demo.status != "playing" or demo.run != run or demo.acting
                    or demo.results[demo.index] is not None or act <= 0. or end < act):
                return False
            if (demo.act_time, demo.end_time) != (act, end):
                self._set(replace(demo, act_time=act, end_time=end))
            return True

    def claim_action(self, demo_id: int, run: int, objects: frozenset[str] = frozenset()) -> DemoStep | None:
        """The player takes the current step's action when its time has come; once per run."""
        with self._lock:
            demo = self._get(demo_id)
            if (demo is None or demo.status != "playing" or demo.run != run or demo.acting
                    or demo.results[demo.index] is not None or demo.elapsed(self._clock()) < demo.act_at):
                return None
            # The gate also says why the change waits (another hero, step by step, the user doing it).
            if not self._gate(demo_id, run, objects):
                return None
            demo = self._get(demo_id)
            self._set(replace(demo, acting=True))
            return demo.step

    def report(self, demo_id: int, run: int, result: StepResult, *, edit: bool | None = None) -> bool:
        """The current step's action ended; a failed action ends the demo.

        ``edit`` says whether the scene is in edit mode now: the hero keeps edit mode until it leaves it.
        """
        with self._lock:
            demo = self._get(demo_id)
            if demo is None or demo.run != run or not demo.acting:
                return False
            results = list(demo.results)
            results[demo.index] = result
            focus = result.objects[0] if result.ok and result.objects else demo.focus
            demo = replace(demo, results=tuple(results), acting=False, focus=focus)
            held = self._busy.pop(demo.id, None)
            if not demo.rush:
                until = self._clock() + QUIET / max(demo.speed, .01)
                if demo.step.action != "tool":
                    self._quiet_until = until
                else:
                    # A scene tool's change is seen where it happened: only changes to its objects wait.
                    now = self._clock()
                    self._quiet_objects = {name: value for name, value in self._quiet_objects.items() if value > now}
                    self._quiet_objects.update(dict.fromkeys(held or (), until))
            if edit is True and result.ok:
                self._edit_owner = demo.id
            elif edit is False and self._edit_owner == demo.id:
                self._edit_owner = 0
            if not result.ok:
                demo = self._end(demo, "failed")
            self._set(demo)
            return True

    def advance(self, demo_id: int, run: int) -> bool:
        """Move on once the step's action reported and its time is up; the last step finishes the demo."""
        with self._lock:
            demo = self._get(demo_id)
            if (demo is None or demo.status != "playing" or demo.run != run or demo.acting
                    or demo.results[demo.index] is None or demo.elapsed(self._clock()) < demo.end_at):
                return False
            now = self._clock()
            if demo.index >= len(demo.steps) - 1:
                self._set(self._end(demo, "finished"))
            elif demo.stop_after:
                self._set(self._end(demo, "stopped", demo.stop_after))
            else:
                # A step the user asked for starts as theirs: the hero watches from its first moment.
                self._set(replace(demo, index=demo.index + 1, run=demo.run + 1, started=now, stopped_clock=now,
                                  gated=-1, waiting="", waiting_for=0, waiting_on="", act_time=0., end_time=0.,
                                  user_run=demo.run + 1 if demo.user_next else -1, user_next=False))
            return True

    def stop_after_step(self, demo_id: int, reason: str) -> bool:
        """Stop once the current step is done (at once when its change has not started)."""
        with self._lock:
            demo = self._get(demo_id)
            if demo is None or demo.status != "playing":
                return False
            if not demo.acting and demo.results[demo.index] is None and demo.gated != demo.run:
                self._set(self._end(demo, "stopped", reason))
            else:
                self._set(replace(demo, stop_after=reason))
            return True

    def rush(self, demo_id: int) -> bool:
        """Finish now: the remaining steps run at once, without their animation."""
        with self._lock:
            demo = self._get(demo_id)
            if demo is None or demo.status != "playing" or demo.rush:
                return False
            self._set(_freeze(demo, self._clock(), rush=True, paused=False, held=False,
                              waiting="" if demo.waiting in {"approve", "quiet"} else demo.waiting))
            return True

    def rush_session(self, session_id: str) -> bool:
        changed = False
        for demo in self.tracks():
            if demo.session_id == session_id:
                changed = self.rush(demo.id) or changed
        return changed

    # ------------------------------------------------------------------ the user does a step

    def take_over(self, demo_id: int) -> str:
        """The user does a step themselves; the hero watches until they are done or give it back.

        "now": the current step, which has not started changing the scene; "next": the step after it
        (the current one had started); "" when there is none left to take.
        """
        with self._lock:
            demo = self._get(demo_id)
            if demo is None or demo.status != "playing" or demo.user_run == demo.run:
                return ""
            if not demo.acting and demo.results[demo.index] is None and demo.gated != demo.run:
                self._set(_freeze(demo, self._clock(), user_run=demo.run, guide_id=0, paused=False))
                return "now"
            if demo.index >= len(demo.steps) - 1:
                return ""
            self._set(replace(demo, user_next=True))
            return "next"

    def attach_guide(self, demo_id: int, guide_id: int) -> bool:
        """The hands-on guide now showing the user's step."""
        with self._lock:
            demo = self._get(demo_id)
            if demo is None or demo.user_run != demo.run:
                return False
            self._set(replace(demo, guide_id=guide_id))
            return True

    def user_done(self, demo_id: int, result: StepResult) -> bool:
        """The user did the step: it counts as done and the hero goes on with the next one."""
        with self._lock:
            demo = self._get(demo_id)
            if demo is None or demo.status != "playing" or demo.user_run != demo.run:
                return False
            results = list(demo.results)
            results[demo.index] = replace(result, by_user=True)
            now = self._clock()
            demo = replace(demo, results=tuple(results), user_run=-1, guide_id=0, waiting="", waiting_for=0,
                           waiting_on="", paused=False, held=False, gated=demo.run)
            # The step's time is up at once: it moves on as soon as the player sees it.
            self._set(replace(demo, started=now - (demo.end_at + .01) / max(demo.speed, .01), stopped_clock=now))
            return True

    def give_back(self, demo_id: int) -> bool:
        """The user hands the step back (or the next one they asked for): the hero does it."""
        with self._lock:
            demo = self._get(demo_id)
            if demo is None or (demo.user_run < 0 and not demo.user_next):
                return False
            self._set(_freeze(demo, self._clock(), user_run=-1, guide_id=0, user_next=False,
                              waiting="" if demo.waiting == "user" else demo.waiting))
            return True

    # ------------------------------------------------------------------ replay, stop, close

    def replay_step(self, demo_id: int, *, reverted: bool) -> bool:
        """Play the current step again; ``reverted`` says its action was undone, so it runs again."""
        with self._lock:
            demo = self._get(demo_id)
            if demo is None or demo.status != "playing" or demo.acting:
                return False
            results = list(demo.results)
            if reverted:
                results[demo.index] = None
            now = self._clock()
            self._busy.pop(demo.id, None)
            self._set(replace(demo, run=demo.run + 1, started=now, stopped_clock=now, results=tuple(results),
                              paused=False, gated=-1, waiting="", waiting_for=0, waiting_on="", user_run=-1,
                              guide_id=0, act_time=0., end_time=0.))
            return True

    def restart(self, demo_id: int) -> bool:
        """Play the whole demo again from its first step ("Watch again"); its changes were undone."""
        with self._lock:
            demo = self._get(demo_id)
            if demo is None or demo.status == "playing":
                return False
            now = self._clock()
            self._set(replace(demo, index=0, run=demo.run + 1, started=now, stopped_clock=now, paused=False,
                              held=False, results=(None,) * len(demo.steps), acting=False, status="playing",
                              ended_at=0.0, gated=-1, approved=-1, waiting="", waiting_for=0, waiting_on="",
                              user_run=-1, guide_id=0, user_next=False, stop_after="", reason="", rush=False,
                              act_time=0., end_time=0.))
            return True

    def stop(self, demo_id: int) -> bool:
        with self._lock:
            demo = self._get(demo_id)
            if demo is None or demo.status != "playing":
                return False
            self._set(self._end(demo, "stopped"))
            return True

    def close(self, demo_id: int) -> bool:
        """Take the demo off the stage; one still playing stops first."""
        with self._lock:
            demo = self._demos.pop(demo_id, None)
            if demo is None:
                return False
            self._release(demo_id)
            if not self._demos:
                self._quiet_until = 0.0
                self._quiet_objects.clear()
            self._revision += 1
            self._lock.notify_all()
            return True


DEMO = DemoBus()


__all__ = ["ACT", "CUE", "DEMO", "DRAG", "Demo", "DemoBus", "DemoStep", "END", "GLIDE", "LINGER", "MAX_HEROES",
           "MAX_STEPS", "QUIET", "SHARED_ACTIONS", "SPEEDS", "STATUSES", "StepResult", "WAITS"]
