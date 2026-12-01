"""How a hero's hand moves its pointer: a move's time, path and corrections, aiming, drift and drags.

A person reaching for something makes one fast primary movement that lands near the target (a
little short of it, or past it), then makes one or two small corrections, and pauses to aim before
clicking something small. Far or small targets take longer (Fitts: ``a + b·log2(1 + D/W)``). The
speed peaks early, because a hand speeds up faster than it slows down. Every hero has its own hand:
steady, nimble or fine (``HandFeel``).

A resting hand drifts a pixel or two. After a change it backs off a little, so the result shows. A
drag speeds up and slows down and wanders off the line; a rotation follows an arc around its pivot.

Everything here is arithmetic on points and seconds in the caller's space, so it can be tested
without Blender or ImGui. The same seed gives the same move on every frame. ``unit`` is the
caller's design-pixel size, and moves are made of ``guide_motion.Leg`` strokes, so the pointer
follows them in any editor (``component/agent_editor_marks.py``).
"""
from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, hypot, log2, pi, sin
from zlib import crc32

from .guide_motion import Leg, Point, minimum_jerk, seeded, skew


@dataclass(frozen=True)
class HandFeel:
    """How one hero's hand moves.

    - ``a`` + ``b``·log2(1 + D/W): how long a move takes, in seconds.
    - ``curve``: how far a path bows, as a fraction of the distance.
    - ``s_bend``: how often the path bends into an S.
    - ``overshoot``: how often the hand lands past the target.
    - ``fixes``: how many small corrections follow the main movement.
    - ``aim``: how long the hand pauses before a click, in seconds.
    - ``peak``: where a move's speed peaks, as a fraction of the move.
    - ``drift``: how far the hand wanders at rest, in design pixels.
    - ``step_back``: how far the hand backs off after a change, in design pixels.
    """

    name: str
    a: float
    b: float
    curve: tuple[float, float]
    s_bend: float
    overshoot: float
    fixes: tuple[int, int]
    aim: tuple[float, float]
    peak: float
    drift: float
    step_back: float


STEADY = HandFeel("steady", .2, .15, (.03, .09), .05, .05, (0, 1), (.06, .14), .44, .8, 18.)
NIMBLE = HandFeel("nimble", .1, .11, (.1, .24), .25, .55, (0, 1), (0., .05), .36, 1.4, 26.)
FINE = HandFeel("fine", .22, .19, (.05, .15), .12, .12, (1, 2), (.16, .32), .46, 1., 22.)
FEELS = (STEADY, NIMBLE, FINE)
# Each bundled hero's hand. Any other hero gets one by its name; the conversation's own Agent is steady.
_ROLE_FEELS = {
    "hard-surface-modeler": STEADY, "lookdev-lighting-artist": NIMBLE, "scene-builder": FINE,
    "character-artist": FINE, "environment-designer": NIMBLE, "product-renderer": STEADY,
    "rigging-animation-artist": NIMBLE, "scene-recreator": FINE, "brief-analyst": STEADY,
    "quality-reviewer": FINE, "optimization-delivery-specialist": STEADY,
}
# A small target (in design pixels) makes the hand aim longer.
_SMALL = 18.
# How long the hand takes to back off after a change, and to settle the last bit onto the target.
_STEP_BACK_SECONDS = .35
_SETTLE_SECONDS = .12


def hand_feel(role_id: str, actor: str) -> HandFeel:
    """The hand of the hero with ``role_id``, else one chosen by ``actor``, else the steady one."""
    feel = _ROLE_FEELS.get(role_id)
    if feel is not None:
        return feel
    if not actor:
        return STEADY
    return FEELS[crc32(actor.encode("utf-8")) % len(FEELS)]


@dataclass(frozen=True)
class HandMove:
    """A planned move. ``legs`` are its strokes; ``arrive`` is when the hand reaches the target, and
    ``ready`` is when it clicks, after aiming. Times are on the caller's clock."""

    legs: tuple[Leg, ...]
    arrive: float
    ready: float


def _lerp(origin: Point, target: Point, t: float) -> Point:
    return origin[0] + (target[0] - origin[0]) * t, origin[1] + (target[1] - origin[1]) * t


def _stroke(start: float, duration: float, origin: Point, target: Point, peak: float = .5) -> Leg:
    """A short straight stroke, with its speed peaking at ``peak``."""
    return Leg(start, duration, origin, target, bezier=(_lerp(origin, target, 1 / 3), _lerp(origin, target, 2 / 3)),
               peak=peak)


def plan_move(origin: Point, target: Point, feel: HandFeel, seed: object, *, start: float, size: float, unit: float,
              avoid: tuple[Point, ...] = ()) -> HandMove:
    """How the hand goes from ``origin`` to ``target`` (``size`` design pixels across), starting at ``start``.

    The path bows away from the points in ``avoid``, such as other heroes' pointers.
    """
    rng = seeded(seed, "hand")
    size = max(size, 4.) * unit
    aim = rng.uniform(*feel.aim) * (1.4 if size < _SMALL * unit else 1.)
    dx, dy = target[0] - origin[0], target[1] - origin[1]
    distance = hypot(dx, dy)
    if distance < 3. * unit:
        return HandMove((), start, start + aim)
    nx, ny = -dy / distance, dx / distance
    duration = (feel.a + feel.b * log2(1. + distance / size)) * rng.uniform(.9, 1.12)
    over = rng.random() < feel.overshoot
    along = rng.uniform(1.03, 1.08) if over else rng.uniform(.9, .97)
    miss = rng.uniform(-1., 1.) * min(9. * unit, size * .3 + distance * .02)
    hit = (origin[0] + dx * along + nx * miss, origin[1] + dy * along + ny * miss)
    side = -1. if rng.random() < .5 else 1.
    if avoid:
        middle = _lerp(origin, target, .5)

        def room(sign: float) -> float:
            bow = (middle[0] + nx * sign * distance * .15, middle[1] + ny * sign * distance * .15)
            return min(hypot(bow[0] - point[0], bow[1] - point[1]) for point in avoid)

        if room(-side) > room(side) + 8. * unit:
            side = -side
    bow = rng.uniform(*feel.curve) * distance * side
    turn = -rng.uniform(.3, .8) if rng.random() < feel.s_bend else rng.uniform(.5, 1.2)
    first, second = rng.uniform(.2, .36), rng.uniform(.6, .78)
    legs = [Leg(start, duration * .8, origin, hit, bezier=(
        (origin[0] + dx * first + nx * bow, origin[1] + dy * first + ny * bow),
        (origin[0] + dx * second + nx * bow * turn, origin[1] + dy * second + ny * bow * turn)), peak=feel.peak)]
    clock, current = start + duration * .8, hit
    fixes = max(1 if over else 0, rng.randint(*feel.fixes))
    for index in range(fixes):
        clock += rng.uniform(.02, .07)
        last = index == fixes - 1
        aim_at = target if last else (current[0] + (target[0] - current[0]) * .75 + rng.uniform(-2., 2.) * unit,
                                      current[1] + (target[1] - current[1]) * .75 + rng.uniform(-2., 2.) * unit)
        reach = hypot(aim_at[0] - current[0], aim_at[1] - current[1]) / unit
        stroke = max(.1, min(.24, .1 + reach * .006)) * rng.uniform(.9, 1.15)
        legs.append(_stroke(clock, stroke, current, aim_at))
        clock += stroke
        current = aim_at
    if current != target:
        legs.append(_stroke(clock, _SETTLE_SECONDS, current, target))
        clock += _SETTLE_SECONDS
    return HandMove(tuple(legs), clock, clock + aim)


def step_back(target: Point, came_from: Point, feel: HandFeel, start: float, unit: float) -> Leg:
    """After a change the hand backs off a little toward where it came from, so the result shows."""
    dx, dy = came_from[0] - target[0], came_from[1] - target[1]
    distance = hypot(dx, dy)
    if distance < 1e-3:
        dx, dy, distance = 1., -1., 2. ** .5
    reach = feel.step_back * unit
    back = (target[0] + dx / distance * reach, target[1] + dy / distance * reach)
    return _stroke(start, _STEP_BACK_SECONDS, target, back, .45)


def drift(feel: HandFeel, elapsed: float, seed: object, unit: float) -> Point:
    """A resting hand never holds still: a slow wander of a pixel or two, different for every hero."""
    phase = (crc32(str(seed).encode("utf-8")) % 628) / 100.
    amount = feel.drift * unit
    return (amount * (sin(elapsed * 1.7 + phase) * .7 + sin(elapsed * 3.3 + phase * 2.) * .3),
            amount * (sin(elapsed * 1.25 + phase * 1.5) * .7 + sin(elapsed * 2.6 + phase) * .3))


def drag_point(start: Point, end: Point, progress: float, seed: object, unit: float, *,
               pivot: Point | None = None) -> Point:
    """Where a drag is at ``progress`` (0 to 1).

    The hand speeds up and slows down and wanders a little off the line. With a ``pivot`` it turns
    around it the short way (a rotation), its radius easing from the start's to the end's.
    """
    if progress <= 0.:
        return start
    if progress >= 1.:
        return end
    eased = minimum_jerk(skew(progress, .42))
    wander = seeded(seed, "drag").uniform(-6., 6.) * unit * sin(pi * eased)
    if pivot is not None:
        first = atan2(start[1] - pivot[1], start[0] - pivot[0])
        turn = (atan2(end[1] - pivot[1], end[0] - pivot[0]) - first + pi) % (2. * pi) - pi
        near = hypot(start[0] - pivot[0], start[1] - pivot[1])
        radius = near + (hypot(end[0] - pivot[0], end[1] - pivot[1]) - near) * eased + wander * .5
        angle = first + turn * eased
        return pivot[0] + cos(angle) * radius, pivot[1] + sin(angle) * radius
    base = _lerp(start, end, eased)
    dx, dy = end[0] - start[0], end[1] - start[1]
    distance = hypot(dx, dy) or 1.
    return base[0] - dy / distance * wander, base[1] + dx / distance * wander


__all__ = ["FEELS", "FINE", "HandFeel", "HandMove", "NIMBLE", "STEADY", "drag_point", "drift", "hand_feel",
           "plan_move", "step_back"]
