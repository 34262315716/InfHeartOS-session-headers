"""Ease arranged assets from where they were to where the arrangement put them.

The arrange operator computes the layout at once, then plays it as a short
modal: the moved roots start where they were and ease to the result, and the
operator finishes, pushing its undo step, only once they have landed. Studio
actions wait for the landing; any click or key lands it at once. Undo, redo
and file loads drop it without writing. Reduced motion skips the animation.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import bpy
from mathutils import Vector

from ..utils import get_pref

DURATION = 0.32


@dataclass(frozen=True)
class _Track:
    obj: bpy.types.Object
    start: Vector
    end: Vector


_tracks: tuple[_Track, ...] = ()
_started = 0.0
_dropped = False


def ease(t: float) -> float:
    """Ease-out cubic: a quick start and a soft landing."""
    t = min(max(t, 0.0), 1.0)
    return 1.0 - (1.0 - t) ** 3


def enabled() -> bool:
    """The Studio's effects rule: reduced motion or the low profile shows the result at once."""
    pref = get_pref()
    return not (pref.ui_reduce_motion or pref.ui_effects_profile == "LOW")


def running() -> bool:
    return bool(_tracks)


def dropped() -> bool:
    return _dropped


def begin(moves: tuple[tuple[bpy.types.Object, Vector], ...]) -> bool:
    """Move each object back to its start; its current location is where it lands. False if nothing moves."""
    global _tracks, _started, _dropped
    tracks = tuple(_Track(obj, start.copy(), obj.location.copy())
                   for obj, start in moves if (obj.location - start).length > 1e-6)
    _dropped = False
    if not tracks:
        return False
    for track in tracks:
        track.obj.location = track.start
    _tracks, _started = tracks, time.monotonic()
    return True


def step() -> bool:
    """Advance the motion; True once every object has landed."""
    if not _tracks:
        return True
    t = (time.monotonic() - _started) / DURATION
    if t >= 1.0:
        land()
        return True
    factor = ease(t)
    try:
        for track in _tracks:
            track.obj.location = track.start.lerp(track.end, factor)
    except (ReferenceError, RuntimeError):
        land()
        return True
    return False


def land() -> None:
    """Put every object on its final location now and end the motion."""
    global _tracks
    tracks, _tracks = _tracks, ()
    for track in tracks:
        try:
            track.obj.location = track.end
        except (ReferenceError, RuntimeError):
            continue


def drop() -> None:
    """Forget the motion without writing: undo, redo or a file load replaces the scene."""
    global _tracks, _dropped
    if _tracks:
        _dropped = True
    _tracks = ()
