"""Timing and geometry shared by every guide on screen.

The Agent's pointing (``component/agent_presence.py``), the training ground's
practice guide (``component/training_journey_view.py``) and replayed
footprints draw one guide frame, chip and pointer
(``gui/components/guide_marks.py``). Everything here is arithmetic on
rectangles ``(x, y, width, height)``, points and clocks in the caller's
coordinate space, so it can be tested without Blender or ImGui. Callers pass
``unit`` (their design-pixel size) wherever a distance is involved, and a seed
(a step's run) where a glide and its landing should vary as a hand's would; a
seed gives the same result on every frame.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import cos, hypot, isfinite, log, pi, sin
from random import Random, random


Rect = tuple[float, float, float, float]
Point = tuple[float, float]

GLIDE_SECONDS = .7
SWEEP_SECONDS = .7
# One way of the frame's breath and of a resting pointer's float; both go out and back.
BREATH_SECONDS = 2.4
FLOAT_SECONDS = 1.8
# A pointer resting inside a large target steps aside after this long.
REST_SECONDS = .9
REST_FADE_SECONDS = .45
# How far behind a moving pointer its three trail dots are.
TRAIL_SECONDS = (.045, .09, .135)
# Mixed into every seed, so a session's first guide does not move like the last session's.
_SESSION = random()


@dataclass(frozen=True)
class Leg:
    """One glide of the pointer: from ``origin`` to ``target`` along an eased arc.

    ``lift`` raises the arc's middle, in the caller's units. The rest is how a hand varies, as
    fractions of the distance: ``bend`` bows the path to one side (positive: left of the way it
    goes), ``wobble`` adds a faint S and ``overshoot`` carries the pointer past the target before
    it settles back. ``power`` is the ease-out's exponent; ``smooth`` mixes in a gentle start.

    A leg with ``bezier`` control points is one stroke of a hand (``gui/hand_motion.py``) instead: it
    follows that cubic curve with a minimum-jerk profile whose speed peaks at ``peak`` (a fraction
    of the stroke); the arc's settings do not apply to it.
    """

    start: float
    duration: float
    origin: Point
    target: Point
    lift: float = 0.
    bend: float = 0.
    wobble: float = 0.
    overshoot: float = 0.
    power: float = 3.
    smooth: float = 0.
    bezier: tuple[Point, Point] | None = None
    peak: float = .5


def ease_out(t: float, power: float = 3.) -> float:
    t = max(0., min(1., t)) if isfinite(t) else 1.
    return 1. - (1. - t) ** power


def minimum_jerk(t: float) -> float:
    """The smoothest way from 0 to 1: a hand speeds up, then slows down."""
    t = max(0., min(1., t)) if isfinite(t) else 1.
    return t * t * t * (10. - 15. * t + 6. * t * t)


def skew(t: float, peak: float) -> float:
    """``t`` warped so a minimum-jerk profile peaks at ``peak`` instead of halfway (a hand speeds up
    faster than it slows down)."""
    t = max(0., min(1., t)) if isfinite(t) else 1.
    peak = max(.05, min(.95, peak))
    return t ** (log(.5) / log(peak))


def cubic(origin: Point, first: Point, second: Point, target: Point, t: float) -> Point:
    """The point at ``t`` on a cubic Bézier curve."""
    m = 1. - t
    k0, k1, k2, k3 = m * m * m, 3. * m * m * t, 3. * m * t * t, t * t * t
    return (k0 * origin[0] + k1 * first[0] + k2 * second[0] + k3 * target[0],
            k0 * origin[1] + k1 * first[1] + k2 * second[1] + k3 * target[1])


def seeded(seed: object, part: str) -> Random:
    """Numbers that stay the same for a seed (a step's run), so a glide never changes while it plays."""
    return Random(f"{_SESSION}/{seed}/{part}")


def vary(leg: Leg, seed: object, unit: float) -> Leg:
    """This seed's version of a glide, as a hand would make it this time.

    The arc is higher or flatter and bows a little to one side, sometimes with a faint S or a small
    overshoot that settles back; it starts more or less gently and takes up to 14% less time
    (never more, so an arrival the caller times something to is never late).
    """
    distance = hypot(leg.target[0] - leg.origin[0], leg.target[1] - leg.origin[1])
    if distance < 1.:
        return leg
    rng = seeded(seed, "glide")
    bend = rng.choice((-1., 1.)) * min(rng.uniform(.03, .11) * distance, 60. * unit) / distance
    wobble = rng.uniform(-.03, .03) if rng.random() < .5 else 0.
    overshoot = min(rng.uniform(.03, .07), 16. * unit / distance) if rng.random() < .5 else 0.
    return replace(leg, duration=leg.duration * rng.uniform(.86, 1.), lift=leg.lift * rng.uniform(.35, 1.15),
                   bend=bend, wobble=wobble, overshoot=overshoot, power=rng.uniform(2.5, 3.5),
                   smooth=rng.uniform(.15, .6))


def glide_leg(origin: Point, target: Point, start: float, unit: float, *,
              duration: float = GLIDE_SECONDS, seed: object = None) -> Leg:
    """A glide whose arc rises with the horizontal distance, as a hand would move; a ``seed`` varies it."""
    lift = min(90. * unit, abs(target[0] - origin[0]) * .15 + 24. * unit)
    leg = Leg(start, duration, origin, target, lift)
    return leg if seed is None else vary(leg, seed, unit)


def _past(t: float) -> float:
    """How far past its target an overshooting pointer is (0 to 1): late in the glide, then back."""
    u = (t - .55) / .45
    return sin(pi * u) if 0. < u < 1. else 0.


def leg_point(leg: Leg, elapsed: float) -> Point:
    t = 1. if leg.duration <= 0 else (elapsed - leg.start) / leg.duration
    if not t < 1.:
        return leg.target
    if leg.bezier is not None:
        return cubic(leg.origin, leg.bezier[0], leg.bezier[1], leg.target, minimum_jerk(skew(t, leg.peak)))
    eased = ease_out(t, leg.power)
    if leg.smooth > 0. and t > 0.:
        # A minimum-jerk profile: the hand speeds up before it slows down.
        eased += (t * t * t * (10. - 15. * t + 6. * t * t) - eased) * leg.smooth
    (x, y), (tx, ty) = leg.origin, leg.target
    dx, dy = tx - x, ty - y
    along = eased + leg.overshoot * _past(t)
    side = leg.bend * sin(pi * eased) + leg.wobble * sin(2. * pi * eased)
    # (dy, -dx) points left of the way the pointer goes, with y growing downward.
    return x + dx * along + dy * side, y + dy * along - dx * side - sin(pi * eased) * leg.lift


def path_point(legs: tuple[Leg, ...], elapsed: float) -> Point | None:
    """Where the pointer is: the first origin before it starts, the last target after it ends."""
    if not legs:
        return None
    if elapsed < legs[0].start:
        return legs[0].origin
    current = legs[0]
    for leg in legs:
        if elapsed >= leg.start:
            current = leg
    return leg_point(current, elapsed)


def path_end(legs: tuple[Leg, ...]) -> float:
    return max((leg.start + leg.duration for leg in legs), default=0.)


def moving(legs: tuple[Leg, ...], elapsed: float) -> bool:
    return any(leg.start <= elapsed < leg.start + leg.duration for leg in legs)


def path_trail(legs: tuple[Leg, ...], elapsed: float, unit: float) -> tuple[tuple[Point, float], ...]:
    """Up to three fading dots behind a moving pointer; none while it rests."""
    if not moving(legs, elapsed):
        return ()
    head = path_point(legs, elapsed)
    dots = []
    for index, delay in enumerate(TRAIL_SECONDS):
        point = path_point(legs, max(legs[0].start, elapsed - delay))
        if head is None or point is None or hypot(point[0] - head[0], point[1] - head[1]) < 4. * unit:
            continue
        dots.append((point, .55 - .17 * index))
    return tuple(dots)


def breath(elapsed: float, *, reduced: bool) -> float:
    """0 at the frame's resting strength, 1 at its strongest; static when motion is reduced."""
    if reduced or not isfinite(elapsed) or elapsed < 0.:
        return 0.
    return .5 - .5 * cos(pi * elapsed / BREATH_SECONDS)


def sweep(since: float, *, reduced: bool) -> float | None:
    """Progress (0..1) of the one highlight that crosses a frame, or ``None`` when none is running."""
    if reduced or not isfinite(since) or since < 0. or since > SWEEP_SECONDS:
        return None
    return ease_out(since / SWEEP_SECONDS)


def float_lift(elapsed: float, *, reduced: bool) -> float:
    """0..1 lift of a resting pointer; callers scale it to three design pixels."""
    if reduced or not isfinite(elapsed) or elapsed < 0.:
        return 0.
    return .5 - .5 * cos(pi * elapsed / FLOAT_SECONDS)


def rest_alpha(since_arrival: float, *, big: bool) -> float:
    """A pointer stays on a small target; on a large one it steps aside once the frame is seen."""
    if not big or since_arrival <= REST_SECONDS:
        return 1.
    return max(0., 1. - (since_arrival - REST_SECONDS) / REST_FADE_SECONDS)


def fade_out(age: float, duration: float) -> float:
    if duration <= 0.:
        return 0. if age >= 0. else 1.
    return max(0., min(1., 1. - age / duration))


def is_big(target: Rect, safe: Rect) -> bool:
    """A target spanning most of the view, such as a whole workspace region."""
    return target[2] * target[3] >= safe[2] * safe[3] * .2 and min(target[2], target[3]) >= min(safe[2], safe[3]) * .3


def frame_rect(target: Rect, safe: Rect, pad: float, room: float) -> tuple[Rect, bool]:
    """The frame around a target and whether it glows inward.

    The outer glow needs ``room`` beyond the frame. A target at the safe area's
    edge glows inward instead, so no part of its frame is cut off.
    """
    x, y, width, height = target
    sx, sy, sw, sh = safe
    grown = (x - pad, y - pad, width + pad * 2, height + pad * 2)
    gx, gy, gw, gh = grown
    if gx - room >= sx and gy - room >= sy and gx + gw + room <= sx + sw and gy + gh + room <= sy + sh:
        return grown, False
    left, top = max(x, sx), max(y, sy)
    right, bottom = min(x + width, sx + sw), min(y + height, sy + sh)
    return (left, top, max(0., right - left), max(0., bottom - top)), True


def chip_rect(frame: Rect, size: tuple[float, float], safe: Rect, gap: float, *, inner: bool) -> Rect:
    """A chip above the frame's left edge, else below it, else inside its top-left corner."""
    x, y, width, height = frame
    chip_width, chip_height = min(size[0], safe[2]), min(size[1], safe[3])
    sx, sy, sw, sh = safe
    left = max(sx, min(x, sx + sw - chip_width))
    if not inner:
        if y - gap - chip_height >= sy:
            return left, y - gap - chip_height, chip_width, chip_height
        if y + height + gap + chip_height <= sy + sh:
            return left, y + height + gap, chip_width, chip_height
    inside = gap * 1.5
    left = max(sx, min(x + inside, sx + sw - chip_width))
    top = max(sy, min(y + inside, sy + sh - chip_height))
    return left, top, chip_width, chip_height


def rest_point(target: Rect, unit: float, *, big: bool, seed: object) -> Point:
    """Where the pointer settles on a target, a little differently for every seed (a step's run).

    In a region (``big``) it stays in the upper-left part, so the frame is seen; on a control it
    hovers the lower-right part, hiding little of the label; on anything larger, such as an object,
    it points near the middle.
    """
    x, y, width, height = target
    rng = seeded(seed, "rest")
    if big:
        return x + min(rng.uniform(32., 140.) * unit, width * .3), y + min(rng.uniform(60., 180.) * unit, height * .4)
    if min(width, height) < 80. * unit:
        return x + width * rng.uniform(.55, .85), y + height * rng.uniform(.5, .82)
    return x + width * rng.uniform(.36, .64), y + height * rng.uniform(.38, .66)


def nudge(point: Point, reach: tuple[float, float], seed: object) -> Point:
    """Where a hand lands near ``point``: within ``reach`` (x, y) of it, the same for the same seed."""
    rng = seeded(seed, "nudge")
    angle, share = rng.uniform(0., 2. * pi), rng.uniform(.3, 1.)
    return point[0] + cos(angle) * share * reach[0], point[1] + sin(angle) * share * reach[1]


def edge_point(rect: Rect, toward: Point, unit: float) -> Point:
    """Where a pointer leaves a card: its side facing ``toward``, at the avatar's height."""
    x, y, width, height = rect
    top = y + min(30. * unit, height * .5)
    if toward[0] >= x + width:
        return x + width - 18. * unit, top
    if toward[0] <= x:
        return x + 18. * unit, top
    return x + width * .5, (y + height - 10. * unit) if toward[1] > y + height else top


__all__ = ["BREATH_SECONDS", "FLOAT_SECONDS", "GLIDE_SECONDS", "Leg", "Point", "REST_SECONDS", "Rect",
           "SWEEP_SECONDS", "TRAIL_SECONDS", "breath", "chip_rect", "cubic", "ease_out", "edge_point", "fade_out",
           "float_lift", "frame_rect", "glide_leg", "is_big", "leg_point", "minimum_jerk", "moving", "nudge",
           "path_end", "path_point", "path_trail", "rest_alpha", "rest_point", "seeded", "skew", "sweep", "vary"]
