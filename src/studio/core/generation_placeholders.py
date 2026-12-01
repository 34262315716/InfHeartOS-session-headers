"""Placeholders for generations: a box or a board in the scene where each generating result will land.

Shared by the Agent's generation tools, the generate buttons and the scene's generation drafts; it imports nothing
else of the add-on, so any of them can use it.

With the "Generation placeholder" switch on, every generation gets one as soon as it is submitted:

* a 3D model or a Gaussian splat: a box standing on the ground, as large as the result will be;
* a picture or a clip: an upright board facing the world front, in the aspect ratio the request asked for.

The Agent's ``create_3d_assets`` registers its boxes itself (its batch places the models). Every other generation
(the Agent's ``generate_image``, ``generate_video`` and ``generate_model``, and the generate button of each
generation panel) registers a placeholder by its task ID with ``track``; when the task succeeds the result lands
where the placeholder is (``component/generation_placeholder_view.py`` imports it on Blender's main thread), when
it fails the placeholder turns red. On Blender's main thread each working placeholder stands in the scene as a
placeholder object (``gui/generation_proxies.py``): the user moves, turns and scales it like any object, and the
result lands where it stands; deleting it, like its ×, keeps the result in the generation history only.

Placeholders submitted together share a ``row``: they line up left to right along world X, a new row to the right of
the one before (``row_layout``).

Pure Python under a lock: worker threads publish, the main thread draws, edits and lands results. Nothing here
touches Blender.
"""
from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
import math
import threading
import time
from collections.abc import Callable
from typing import Protocol

# A placeholder whose request gave no size is this large (meters); a splat's box a little larger.
DEFAULT_SIZE = 1.0
SPLAT_SIZE = 1.5
# A board's height as a share of the view distance: a third of it, so the board, its label and its neighbours all
# fit in the view (a dropped picture takes half, but it comes alone).
BOARD_VIEW_SHARE = 1. / 3.
# A board is never taller than this (meters), nor shorter than BOARD_MIN.
BOARD_MAX = 3.
BOARD_MIN = .3
# How long a placeholder whose result was placed stays, fading out (seconds).
LANDED_LINGER = .9
# Stages a generating result goes through: an asset batch's, then a single task's.
STAGES = ("queued", "image", "model", "placing", "running", "landing")
# A finished placeholder that failed, or whose result the user kept out of the scene, leaves after this long.
FINISHED_LINGER = 120.0
# What a placeholder stands for: its result's kind.
KINDS = ("model", "splat", "image", "video", "material")
# Kinds whose result goes onto what is already there (``Placeholder.attached``): a material onto a scene object (its
# box is the object's bounding box). They have no placeholder object; the panel that submitted them follows their
# work and applies the result itself.
ATTACHED_KINDS = ("material",)
# Placeholders a conversation or the panels may hold at once (the oldest finished go first).
MAX_PLACEHOLDERS = 48
# Two placeholders of one request stand this far apart (a share of their width), side by side.
ROW_GAP = .15
# Placeholders in a row stand this far apart: a share of their median width (as arranging assets spaces them).
ROW_SPACING = .1


@dataclass(frozen=True)
class Placeholder:
    """One generating result's box or board.

    ``location`` is the bottom centre (x, y, z) in meters; ``size`` the box's largest dimension, or the board's
    height; ``aspect`` a board's width over its height; ``facing`` the direction a board faces before its turn
    (x, y, z, unit, horizontal: the world front, -Y, unless a caller says otherwise); ``rotation_z`` the turn about
    Z in degrees of a box or a board (the wheel turns it while the user drags). ``stage`` is one of STAGES or "placed", "failed",
    "cancelled", "kept"; ``progress`` 0–1 within the whole job. ``task_id`` names the generation task a placeholder
    follows by itself (empty for an asset batch's).
    """

    id: str
    session_id: str
    batch_id: str
    index: int
    name: str
    location: tuple[float, float, float]
    size: float
    rotation_z: float = 0.
    stage: str = "queued"
    progress: float = 0.
    error: str = ""
    # The hero whose request it is (its pointer color), by speaker state id; "" for the user's own.
    actor: str = ""
    actor_name: str = ""
    # The user moved the box: the result lands where the box is now; turned it: at its turn (rotation_z).
    moved: bool = False
    turned: bool = False
    # The user closed the box: the result is still generated and kept, but not placed in the scene.
    dropped: bool = False
    started: float = 0.
    # When it stopped working (placed, failed, cancelled, kept); -1 while it still works.
    ended: float = -1.
    kind: str = "model"
    task_id: str = ""
    aspect: float = 1.
    facing: tuple[float, float, float] = (0., -1., 0.)
    # The result file to land, once the task succeeded (set by ``finish``); the scene objects it became.
    result: str = ""
    placed: tuple[str, ...] = ()
    # Placeholders submitted together (one generate click, one Agent message, one asset batch) share a row.
    row: str = ""
    # The caller chose where it stands (an asset batch's explicit location): it keeps that spot, out of the row.
    fixed: bool = False
    # The user scaled its placeholder object: the result takes this size.
    resized: bool = False
    # Its placeholder object's world matrix (16 numbers, row by row) once it stands in the scene; None: the pose
    # its location, size and turn give (``placeholder_matrix``).
    matrix: tuple[float, ...] | None = None
    # Its copies' world matrices (the user duplicated its object): the same result lands at each of them too.
    copies: tuple[tuple[float, ...], ...] = ()
    # A material's scene object, by name: its box is that object's bounding box.
    target: str = ""

    @property
    def working(self) -> bool:
        return self.stage in STAGES and not self.dropped

    @property
    def failed(self) -> bool:
        return self.stage in {"failed", "cancelled"}

    @property
    def board(self) -> bool:
        return self.kind in {"image", "video"}

    @property
    def attached(self) -> bool:
        """Its result goes onto a scene object or the world: no placeholder object, no landing of its own."""
        return self.kind in ATTACHED_KINDS

    @property
    def waiting_to_land(self) -> bool:
        """The task succeeded and its result waits on Blender's main thread to land here."""
        return self.stage == "landing" and bool(self.result) and not self.dropped


@dataclass(frozen=True)
class Landing:
    """Where an asset batch's asset lands: its box's place and turn when the user changed them (None: as
    requested), and whether to place it at all."""

    location: tuple[float, float, float] | None = None
    rotation_z: float | None = None
    wanted: bool = True
    size: float | None = None
    # Copies of its box: the asset lands at each of these world matrices as well, moved from where its box
    # (``origin``, its world matrix) stands as each copy is moved from it.
    copies: tuple[tuple[float, ...], ...] = ()
    origin: tuple[float, ...] = ()


def board_facing(item: Placeholder) -> tuple[float, float]:
    """The horizontal direction a board faces after its turn."""
    turn = math.radians(item.rotation_z)
    x, y = item.facing[0], item.facing[1]
    return x * math.cos(turn) - y * math.sin(turn), x * math.sin(turn) + y * math.cos(turn)


def elapsed_text(seconds: float) -> str:
    """How long a generation has run, as its label shows it: "18s", "1m05s"."""
    seconds = max(0, int(seconds))
    return f"{seconds}s" if seconds < 60 else f"{seconds // 60}m{seconds % 60:02d}s"


def stage_progress(stage: str, task_progress: float) -> float:
    """The whole job's progress from its stage and the current task's own progress (0–1): for an asset batch the
    reference image takes the first fifth, the model most of the rest; a single task runs to 95%."""
    task = max(0., min(1., task_progress))
    if stage == "queued":
        return 0.
    if stage == "image":
        return .2 * task
    if stage == "model":
        return .2 + .72 * task
    if stage == "running":
        return .95 * task
    if stage in {"placing", "landing"}:
        return .95
    return 1. if stage == "placed" else 0.


def estimated_progress(elapsed: float, expected: float) -> float:
    """A task's progress from how long it has run and how long such a task usually takes (seconds), easing toward
    99% so it never seems finished before it is (as the generation history estimates it)."""
    if elapsed <= 0 or expected <= 0:
        return 0.
    return min(.99, .99 * (1. - math.exp(-2. * elapsed / expected)))


def board_size(view_distance: float) -> float:
    """A new board's height for the current view: a third of the view distance, within BOARD_MIN–BOARD_MAX."""
    return max(BOARD_MIN, min(BOARD_MAX, float(view_distance) * BOARD_VIEW_SHARE))


def aspect_ratio(text: str, fallback: float = 1.) -> float:
    """A request's aspect ratio ("16:9", "2:3", "Auto") as width over height; ``fallback`` when it names none."""
    left, sep, right = str(text or "").strip().partition(":")
    if not sep:
        return fallback
    try:
        width, height = float(left), float(right)
    except ValueError:
        return fallback
    if width <= 0 or height <= 0:
        return fallback
    return max(.2, min(5., width / height))


# A box's eight corners in its placeholder object's space (``bound_box`` order): a unit cube on its bottom centre.
_BOX_SIGNS = ((-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1), (1, -1, -1), (1, -1, 1), (1, 1, 1), (1, 1, -1))


def _facing_turn(board: bool, facing: tuple[float, float, float]) -> float:
    """A board's turn about Z (radians) that makes its front, -Y in its own space, face ``facing``; 0 for a box."""
    if not board or math.hypot(facing[0], facing[1]) < 1e-6:
        return 0.
    return math.atan2(facing[0], -facing[1])


def placeholder_matrix(item: Placeholder) -> tuple[float, ...]:
    """The placeholder object's world matrix (16 numbers, row by row): its object's own once it stands in the
    scene, else its bottom centre, turned to face the way it faces and scaled to its size (a unit box or a board
    one unit tall)."""
    if item.matrix is not None:
        return item.matrix
    turn = _facing_turn(item.board, item.facing) + math.radians(item.rotation_z)
    cos, sin, size = math.cos(turn) * item.size, math.sin(turn) * item.size, item.size
    x, y, z = item.location
    return (cos, -sin, 0., x, sin, cos, 0., y, 0., 0., size, z, 0., 0., 0., 1.)


def matrix_pose(matrix: tuple[float, ...], board: bool,
                facing: tuple[float, float, float] = (0., -1., 0.)) -> tuple[tuple[float, float, float], float, float]:
    """A placeholder object's bottom centre, turn about Z (degrees) and size (a box's largest side, a board's
    height) from its world matrix."""
    lengths = [math.sqrt(matrix[column] ** 2 + matrix[4 + column] ** 2 + matrix[8 + column] ** 2)
               for column in range(3)]
    size = lengths[2] if board else max(lengths)
    turn = math.degrees(math.atan2(matrix[4], matrix[0]) - _facing_turn(board, facing))
    return (matrix[3], matrix[7], matrix[11]), turn % 360., size


def local_corners(item: Placeholder) -> tuple[tuple[float, float, float], ...]:
    """A box's eight corners (``bound_box`` order) or a board's four (bottom left, bottom right, top right, top
    left, seen from its front) in its placeholder object's space."""
    if item.board:
        half = item.aspect * .5
        return (-half, 0., 0.), (half, 0., 0.), (half, 0., 1.), (-half, 0., 1.)
    return tuple((sx * .5, sy * .5, (sz + 1) * .5) for sx, sy, sz in _BOX_SIGNS)


def world_corners(item: Placeholder,
                  matrix: tuple[float, ...] | None = None) -> tuple[tuple[float, float, float], ...]:
    """The placeholder's corners in world space, where its object stands (or at ``matrix``: one of its copies, its
    object where it stands this frame)."""
    m = placeholder_matrix(item) if matrix is None else matrix
    return tuple((m[0] * x + m[1] * y + m[2] * z + m[3], m[4] * x + m[5] * y + m[6] * z + m[7],
                  m[8] * x + m[9] * y + m[10] * z + m[11]) for x, y, z in local_corners(item))


def bounds_matrix(world: tuple[float, ...], low: tuple[float, float, float],
                  high: tuple[float, float, float]) -> tuple[float, ...]:
    """The world matrix (16 numbers, row by row) that stretches the unit box of ``local_corners`` over the box
    from ``low`` to ``high`` in the space of an object whose world matrix is ``world``: a material's box on its
    object. A flat side keeps a sliver of thickness (a hundredth of the longest side), so the box stays a box."""
    floor = max(max(b - a for a, b in zip(low, high)) * .01, 1e-4)
    sx, sy, sz = (max(b - a, floor) for a, b in zip(low, high))
    cx, cy = (low[0] + high[0]) * .5, (low[1] + high[1]) * .5
    bz = low[2] if high[2] - low[2] >= floor else (low[2] + high[2] - floor) * .5
    local = (sx, 0., 0., cx, 0., sy, 0., cy, 0., 0., sz, bz, 0., 0., 0., 1.)
    return tuple(sum(world[row * 4 + k] * local[k * 4 + column] for k in range(4))
                 for row in range(4) for column in range(4))


def footprint(item: Placeholder) -> tuple[float, float]:
    """Its left and right edges along world X."""
    xs = [corner[0] for corner in world_corners(item)]
    return min(xs), max(xs)


def row_spacing(widths: tuple[float, ...] | list[float]) -> float:
    """The gap between placeholders in a row: a tenth of their median width."""
    ordered = sorted(max(0., float(width)) for width in widths)
    if not ordered:
        return 0.
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) * .5
    return median * ROW_SPACING


def row_layout(widths: tuple[float, ...] | list[float], *, after: float | None = None, centre: float = 0.,
               gap: float | None = None) -> tuple[float, ...]:
    """Centres along world X for placeholders of ``widths`` in a row, left to right: starting one gap right of
    ``after`` (the right edge of what stands before them), or else centred on ``centre``."""
    widths = [max(0., float(width)) for width in widths]
    if not widths:
        return ()
    spacing = row_spacing(widths) if gap is None else max(0., float(gap))
    total = sum(widths) + spacing * (len(widths) - 1)
    left = after + spacing if after is not None else centre - total * .5
    centres = []
    for width in widths:
        centres.append(left + width * .5)
        left += width + spacing
    return tuple(centres)


def row_offsets(count: int, width: float) -> tuple[float, ...]:
    """Where ``count`` placeholders of one request stand along a row, centred, each ``width`` wide."""
    step = width * (1. + ROW_GAP)
    return tuple((index - (count - 1) * .5) * step for index in range(count))


class Placeholders:
    """The placeholders of this add-on session, by id."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._items: dict[str, Placeholder] = {}
        self._guards: dict[str, Callable[[], bool]] = {}
        self._revision = 0

    @property
    def revision(self) -> int:
        return self._revision

    def add(self, session_id: str, batch_id: str, index: int, name: str, location: tuple[float, float, float],
            size: float | None, rotation_z: float = 0., *, actor: str = "", actor_name: str = "",
            kind: str = "model", task_id: str = "", aspect: float = 1.,
            facing: tuple[float, float, float] = (0., -1., 0.), row: str = "", fixed: bool = False,
            target: str = "") -> Placeholder:
        identifier = f"{batch_id}:{index}"
        default = SPLAT_SIZE if kind == "splat" else DEFAULT_SIZE
        item = Placeholder(identifier, str(session_id), str(batch_id), int(index), str(name)[:64],
                           tuple(float(value) for value in location), float(size) if size else default,
                           float(rotation_z), actor=str(actor)[:160], actor_name=str(actor_name)[:64],
                           started=self._clock(), kind=kind if kind in KINDS else "model", task_id=str(task_id),
                           aspect=max(.2, min(5., float(aspect))), facing=tuple(float(value) for value in facing),
                           row=str(row or batch_id), fixed=bool(fixed) or kind in ATTACHED_KINDS,
                           target=str(target))
        with self._lock:
            # A task followed again (its file reopened) replaces what is left of the earlier placeholder.
            for key in [key for key, old in self._items.items()
                        if task_id and old.task_id == task_id and (kind not in ATTACHED_KINDS or key == identifier)]:
                del self._items[key]
                self._guards.pop(key, None)
            self._items[identifier] = item
            self._trim()
            self._revision += 1
        return item

    def track(self, session_id: str, task_id: str, name: str, location: tuple[float, float, float], *,
              kind: str, size: float | None = None, aspect: float = 1.,
              facing: tuple[float, float, float] = (0., -1., 0.), actor: str = "", actor_name: str = "",
              guard: Callable[[], bool] | None = None, row: str = "", target: str = "",
              index: int = 0) -> Placeholder:
        """A placeholder that follows generation task ``task_id`` by itself (``progress``, ``finish``) and lands
        its result when it succeeds. ``guard`` says whether the scene it was placed in is still open (a result
        never lands in another file). An attached kind (ATTACHED_KINDS) is followed by the panel that submitted
        it instead; ``target`` names a material's object and ``index`` tells apart several objects of one task."""
        item = self.add(session_id, "task-" + task_id, index, name, location, size, actor=actor,
                        actor_name=actor_name, kind=kind, task_id=task_id, aspect=aspect, facing=facing,
                        row=row or "task-" + task_id, target=target)
        with self._lock:
            self._items[item.id] = replace(item, stage="running")
            if guard is not None:
                self._guards[item.id] = guard
            self._revision += 1
            return self._items[item.id]

    def rebind(self, identifier: str, guard: Callable[[], bool]) -> None:
        """The file holding the placeholder was opened again: its result lands there."""
        with self._lock:
            if identifier in self._items:
                self._guards[identifier] = guard

    def same_file(self, identifier: str) -> bool:
        """Whether the file the placeholder was placed in is still the open one (True without a guard)."""
        with self._lock:
            guard = self._guards.get(identifier)
        return guard is None or bool(guard())

    def _trim(self) -> None:
        if len(self._items) <= MAX_PLACEHOLDERS:
            return
        finished = sorted((item for item in self._items.values() if not item.working),
                          key=lambda item: item.started)
        for item in finished[:len(self._items) - MAX_PLACEHOLDERS]:
            del self._items[item.id]
            self._guards.pop(item.id, None)

    def get(self, identifier: str) -> Placeholder | None:
        with self._lock:
            return self._items.get(identifier)

    def all(self) -> tuple[Placeholder, ...]:
        with self._lock:
            return tuple(self._items.values())

    def of_batch(self, batch_id: str) -> tuple[Placeholder, ...]:
        with self._lock:
            return tuple(sorted((item for item in self._items.values() if item.batch_id == batch_id),
                                key=lambda item: item.index))

    def of_task(self, task_id: str) -> Placeholder | None:
        with self._lock:
            found = [item for item in self._items.values() if task_id and item.task_id == task_id]
        return next((item for item in found if item.ended < 0), found[0] if found else None)

    def tracked(self) -> tuple[Placeholder, ...]:
        """Placeholders that follow a task by themselves and are not finished yet (attached ones are followed by
        their panels)."""
        with self._lock:
            return tuple(item for item in self._items.values()
                         if item.task_id and item.ended < 0 and not item.attached)

    def all_of_task(self, task_id: str) -> tuple[Placeholder, ...]:
        """Every placeholder of task ``task_id`` (a seamless texture's, one per object it goes onto)."""
        with self._lock:
            return tuple(sorted((item for item in self._items.values() if task_id and item.task_id == task_id),
                                key=lambda item: item.index))

    def advance(self, identifier: str, task_progress: float) -> bool:
        """A working placeholder's own progress (0–1) while its task runs, by placeholder id."""
        item = self.get(identifier)
        return item is not None and item.stage == "running" and self._set(identifier, "running", task_progress)

    def fail(self, identifier: str, error: str) -> bool:
        """Its task failed (by placeholder id): it turns red with ``error``; a closed one just goes."""
        item = self.get(identifier)
        if item is None or item.ended >= 0:
            return False
        if item.dropped:
            return self.kept(identifier)
        return self._set(identifier, "failed", 0., error)

    def kept(self, identifier: str) -> bool:
        """Its result stays in the generation history only (closed, or nothing to apply): it goes quietly."""
        with self._lock:
            current = self._items.get(identifier)
            if current is None or current.ended >= 0:
                return False
            self._items[identifier] = replace(current, dropped=True, stage="kept", progress=1., ended=self._clock())
            self._revision += 1
        return True

    def visible(self, now: float | None = None) -> tuple[Placeholder, ...]:
        """The placeholders to draw now: working ones, failed ones still waiting for the user, and placed ones
        while they fade out."""
        now = self._clock() if now is None else now
        with self._lock:
            stale = [key for key, item in self._items.items() if item.ended >= 0 and (
                now - item.ended > (LANDED_LINGER if item.stage == "placed" else FINISHED_LINGER))]
            for key in stale:
                del self._items[key]
                self._guards.pop(key, None)
            if stale:
                self._revision += 1
            return tuple(item for item in self._items.values()
                         if not item.dropped and (item.working or item.failed or item.stage == "placed"))

    def update(self, batch_id: str, index: int, stage: str, task_progress: float = 0., error: str = "") -> bool:
        """The batch's worker reports an asset's stage; False when it has no placeholder."""
        return self._set(f"{batch_id}:{index}", stage, task_progress, error)

    def progress(self, task_id: str, task_progress: float) -> bool:
        """A tracked task's own progress (0–1) while it runs."""
        item = self.of_task(task_id)
        return item is not None and item.stage == "running" and self._set(item.id, "running", task_progress)

    def finish(self, task_id: str, result: str = "", error: str = "") -> bool:
        """A tracked task ended: with ``result`` (the file to land) it waits to land; with ``error`` it failed; with
        neither (cancelled, or nothing to land) it is cancelled."""
        item = self.of_task(task_id)
        if item is None or item.ended >= 0:
            return False
        if result:
            with self._lock:
                current = self._items.get(item.id)
                if current is None:
                    return False
                if current.dropped:
                    self._items[item.id] = replace(current, stage="kept", progress=1., ended=self._clock())
                else:
                    self._items[item.id] = replace(current, stage="landing", progress=.95, result=str(result))
                self._revision += 1
            return True
        return self._set(item.id, "failed" if error else "cancelled", 0., error)

    def landed(self, identifier: str, objects: tuple[str, ...]) -> bool:
        """The result landed where the placeholder is: it fades out."""
        with self._lock:
            item = self._items.get(identifier)
            if item is None:
                return False
            self._items[identifier] = replace(item, stage="placed", progress=1., placed=tuple(objects),
                                              ended=self._clock())
            self._revision += 1
            return True

    def _set(self, identifier: str, stage: str, task_progress: float = 0., error: str = "") -> bool:
        with self._lock:
            item = self._items.get(identifier)
            if item is None:
                return False
            progress = max(item.progress, stage_progress(stage, task_progress)) if stage in STAGES else (
                1. if stage == "placed" else item.progress)
            ended = item.ended if item.ended >= 0 else (self._clock() if stage not in STAGES else -1.)
            changed = replace(item, stage=stage, progress=progress, error=str(error)[:300], ended=ended)
            if changed != item:
                self._items[identifier] = changed
                self._revision += 1
            return True

    def move(self, identifier: str, location: tuple[float, float, float]) -> bool:
        """The user dragged the box: the result will land here."""
        with self._lock:
            item = self._items.get(identifier)
            if item is None or not item.working:
                return False
            self._items[identifier] = replace(item, location=tuple(float(value) for value in location), moved=True)
            self._revision += 1
            return True

    def turn(self, identifier: str, rotation_z: float) -> bool:
        """The user turned the box or board (the wheel while dragging): the result will land at this turn."""
        with self._lock:
            item = self._items.get(identifier)
            if item is None or not item.working:
                return False
            self._items[identifier] = replace(item, rotation_z=float(rotation_z) % 360., turned=True)
            self._revision += 1
            return True

    def pose(self, identifier: str, matrix: tuple[float, ...]) -> bool:
        """Its placeholder object's world matrix now (16 numbers, row by row): the result lands where it stands,
        at its turn and size."""
        matrix = tuple(float(value) for value in matrix)
        if len(matrix) != 16:
            return False
        with self._lock:
            item = self._items.get(identifier)
            if item is None or not item.working:
                return False
            old = placeholder_matrix(item)
            if all(abs(a - b) < 1e-6 for a, b in zip(matrix, old)):
                if item.matrix is None:
                    self._items[identifier] = replace(item, matrix=matrix)
                return False
            location, rotation_z, size = matrix_pose(matrix, item.board, item.facing)
            moved = any(abs(a - b) > 1e-5 for a, b in zip(location, item.location))
            turned = abs(((rotation_z - item.rotation_z + 180.) % 360.) - 180.) > 1e-4 or any(
                abs(matrix[index] / max(size, 1e-9) - old[index] / max(item.size, 1e-9)) > 1e-4
                for index in (2, 6, 8, 9))
            resized = abs(size - item.size) > 1e-5
            self._items[identifier] = replace(item, location=location, rotation_z=rotation_z, size=size, matrix=matrix,
                                              moved=item.moved or moved, turned=item.turned or turned,
                                              resized=item.resized or resized)
            self._revision += 1
            return True

    def set_copies(self, identifier: str, copies: tuple[tuple[float, ...], ...]) -> bool:
        """The world matrices of its object's copies, where the result lands as well."""
        copies = tuple(tuple(float(value) for value in matrix) for matrix in copies)
        with self._lock:
            item = self._items.get(identifier)
            if item is None or item.copies == copies:
                return False
            self._items[identifier] = replace(item, copies=copies)
            self._revision += 1
            return True

    def restore(self, identifier: str) -> bool:
        """Its placeholder object came back (undo after deleting it): the result lands again, if still working."""
        with self._lock:
            item = self._items.get(identifier)
            if item is None or not item.dropped or item.ended >= 0:
                return False
            self._items[identifier] = replace(item, dropped=False)
            self._revision += 1
            return True

    def drop(self, identifier: str) -> bool:
        """The user closed the box: a working result is generated and kept but not placed; a failed one goes."""
        with self._lock:
            item = self._items.get(identifier)
            if item is None:
                return False
            if item.failed or item.stage == "kept":
                del self._items[identifier]
                self._guards.pop(identifier, None)
            elif item.waiting_to_land:
                self._items[identifier] = replace(item, dropped=True, stage="kept", ended=self._clock())
            else:
                self._items[identifier] = replace(item, dropped=True)
            self._revision += 1
            return True

    def landing(self, batch_id: str, index: int) -> Landing:
        """Where and at what turn the asset lands now (its box's, when the user moved or turned it; else None for
        what was requested) and whether it should be placed at all (False after the user closed its box)."""
        with self._lock:
            item = self._items.get(f"{batch_id}:{index}")
        if item is None:
            return Landing()
        return Landing(item.location if item.moved else None, item.rotation_z if item.turned else None,
                       not item.dropped, item.size if item.resized else None, item.copies,
                       placeholder_matrix(item) if item.copies else ())

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            for key in [key for key, item in self._items.items() if item.session_id == session_id]:
                del self._items[key]
                self._guards.pop(key, None)
            self._revision += 1

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._guards.clear()
            self._revision += 1


class _Transcript(Protocol):
    lock: AbstractContextManager[bool]
    messages: list


class _Conversation(Protocol):
    transcript: _Transcript


def _call_message(session: _Conversation, call_id: str) -> tuple[dict, str]:
    """The speaker and id of the transcript message holding tool call ``call_id``, or ({}, "")."""
    transcript = session.__dict__.get("transcript")
    if not call_id or transcript is None or "messages" not in transcript.__dict__:
        return {}, ""
    with transcript.lock:
        for message in reversed(transcript.messages):
            if any(block.__dict__.get("call_id") == call_id for block in message.blocks):
                speaker = message.speaker
                return (dict(speaker) if isinstance(speaker, dict) else {}), str(message.__dict__.get("message_id", ""))
    return {}, ""


def call_speaker(session: _Conversation, call_id: str) -> dict:
    """The speaker of the transcript message holding tool call ``call_id`` (the hero who asked), or {}.

    Test doubles and external MCP callers may pass a session without a full transcript: it reads as {}.
    """
    return _call_message(session, call_id)[0]


def call_row(session: _Conversation, call_id: str) -> str:
    """The row a tool call's placeholder joins: the calls of one Agent message line up together ("" if unknown)."""
    return _call_message(session, call_id)[1]


class PlaceholderSwitch:
    """The "Generation placeholder" switch and the effect placeholders show (gui/scene_box_fx.EFFECT_CHOICES):
    one switch for the Agent's menu and the generate buttons, on by default. The main thread mirrors the user's
    preferences here, so generation threads read them without touching Blender."""

    def __init__(self) -> None:
        self.enabled = True
        self.effect = "sweep"
        # What a label shows of the work: "TIME" (seconds so far, the default) or "PERCENT" (an estimate).
        self.progress = "TIME"
        # On: a splat's placeholder always shows the gathering particles, whatever the effect. Off (the default):
        # it follows the chosen effect like every placeholder.
        self.splat_gathers = False


# A view to place new placeholders against: where the view looks (its centre on the ground), how far away it is
# and the direction it looks along, as the scene view last saw them. Set on Blender's main thread.
@dataclass(frozen=True)
class ViewAnchor:
    centre: tuple[float, float, float] = (0., 0., 0.)
    distance: float = 6.
    forward: tuple[float, float, float] = (0., 1., 0.)
    right: tuple[float, float, float] = (1., 0., 0.)
    # Board mode (the view locked to the front): new placeholders stand on the front plane, not the ground.
    board: bool = False

    @property
    def facing(self) -> tuple[float, float, float]:
        """The horizontal direction a board faces so the viewer sees its front."""
        x, y = -self.forward[0], -self.forward[1]
        length = math.hypot(x, y)
        return (x / length, y / length, 0.) if length > 1e-6 else (0., -1., 0.)


class ViewAnchors:
    """The latest view anchor, published by the main thread and read by worker threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._anchor = ViewAnchor()

    def set(self, anchor: ViewAnchor) -> None:
        with self._lock:
            self._anchor = anchor

    def get(self) -> ViewAnchor:
        with self._lock:
            return self._anchor


def spot_for(anchor: ViewAnchor, kind: str, index: int, count: int, width: float,
             taken: tuple[tuple[float, float, float], ...] = ()) -> tuple[float, float, float]:
    """Where placeholder ``index`` of ``count`` new ones stands: in a row across the view's centre on the ground,
    moved aside past ``taken`` spots still working there, to the right and the left in turn, so new ones neither
    stack on old ones nor drift out of the view on one side."""
    offsets = row_offsets(count, width)
    step = width * (1. + ROW_GAP) * count
    x, y = anchor.centre[0], anchor.centre[1]
    for attempt in range(9):
        # 0, +1, -1, +2, -2 … rows away from the centre.
        shift = step * ((attempt + 1) // 2) * (1 if attempt % 2 else -1) if attempt else 0.
        x = anchor.centre[0] + anchor.right[0] * (offsets[index] + shift)
        y = anchor.centre[1] + anchor.right[1] * (offsets[index] + shift)
        if all(math.hypot(x - spot[0], y - spot[1]) >= width * .9 for spot in taken):
            return x, y, anchor.centre[2]
    return x, y, anchor.centre[2]


# Placeholders the panels' own generation drafts (the scene's image forge, 3D and video drafts) ask for by task:
# a task id and its kind and request parameters, picked up on the main thread by the scene view (which places them
# like the generate buttons' own). Kept here so those services need not import the view.
_REQUESTS: list[tuple[str, str, dict]] = []
_REQUESTS_LOCK = threading.Lock()


def request_for_task(task_id: str, kind: str, params: dict | None = None) -> None:
    """Ask for a placeholder for a task a panel submitted; nothing happens with the switch off."""
    if not SWITCH.enabled or not task_id or kind not in KINDS:
        return
    with _REQUESTS_LOCK:
        _REQUESTS.append((str(task_id), kind, dict(params or {})))


def take_requests() -> tuple[tuple[str, str, dict], ...]:
    """The placeholders asked for since the last call (main thread)."""
    with _REQUESTS_LOCK:
        taken = tuple(_REQUESTS)
        _REQUESTS.clear()
    return taken


# The conversation id the generate buttons' placeholders (and saved ones followed again) belong to.
MANUAL_OWNER = "manual"

PLACEHOLDERS = Placeholders()
SWITCH = PlaceholderSwitch()
VIEW = ViewAnchors()

__all__ = ["ATTACHED_KINDS", "BOARD_MAX", "BOARD_MIN", "BOARD_VIEW_SHARE", "DEFAULT_SIZE", "FINISHED_LINGER", "KINDS", "LANDED_LINGER", "MAX_PLACEHOLDERS",
           "Landing", "MANUAL_OWNER", "PLACEHOLDERS", "ROW_SPACING", "Placeholder", "PlaceholderSwitch", "Placeholders", "ROW_GAP", "SPLAT_SIZE", "STAGES",
           "SWITCH", "VIEW", "ViewAnchor", "ViewAnchors", "aspect_ratio", "board_facing", "board_size", "bounds_matrix", "call_row", "call_speaker",
           "elapsed_text",
           "estimated_progress", "footprint", "local_corners", "matrix_pose", "placeholder_matrix", "world_corners", "request_for_task", "row_layout", "row_offsets", "row_spacing", "spot_for", "stage_progress", "take_requests"]
