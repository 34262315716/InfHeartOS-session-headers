"""Placeholder working effects drawn on the GPU: every shape's faces in one batch, the effect worked out per pixel.

``scene_box_fx`` draws an effect as ImGui polygons worked out in Python (a sweep's nine slices per face, a gather's
120 points, a voxel's 64 cubes), which grows heavy with many placeholders on screen. Here a shape adds only its
front faces (up to three of a box, a board's one) as triangles carrying the effect's parameters; the shader in
``gui/app/vfx/scene_fx.py`` draws the sweep band, holo scan lines, gathered points, voxel cells, breathing glow and
progress tint from them. The few strokes that stay cheap in ImGui (the wire's pen, the solid scan plane) still go
through ``scene_box_fx.draw_effect_strokes``.

A frame's batch goes into the draw list as one callback (``emit``) before the shapes' outlines and labels, so the
effects sit beneath them; the ImGui renderer dispatches it to the GPU renderer by its userdata. Without a GPU
renderer (``SCENE_FX_GPU.ready`` stays False) callers draw the ImGui effects instead.

This module is plain arithmetic, so the vertex layout can be tested without Blender.
"""
from __future__ import annotations

from math import sin

import numpy as np
from slimgui import imgui

from .scene_box_fx import (EFFECTS, FACES, SIDES, SWEEP_PEAK, SWEEP_WIDTH, Color, Corners, EffectFrame, Point,
                           sweep_phase)

# One vertex: Position (2), Shape (face u, face v, height, side) (4), Color (4), Fx (effect, progress, time, seed)
# (4), Band (per effect: the sweep's centre, width, peak and edge flash; the holo's scan offset; the breath's
# pulse) (4), Extra (unit, flicker, still, board) (4).
ATTRIBUTES: tuple[tuple[str, int, int], ...] = (
    ("Position", 0, 2), ("Shape", 2, 4), ("Color", 6, 4), ("Fx", 10, 4), ("Band", 14, 4), ("Extra", 18, 4))
STRIDE = 22
EFFECT_IDS: dict[str, int] = {name: index for index, name in enumerate(EFFECTS)}
# Each face is a quad from its bottom left going round; its two triangles.
_QUAD_UV: tuple[Point, ...] = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
_TRIANGLES = (0, 1, 2, 0, 2, 3)
# A box corner's height (0 bottom, 1 top), in bound_box order; a board's four, bottom left going round.
_BOX_HEIGHTS = (0., 1., 1., 0., 0., 1., 1., 0.)
_BOARD_HEIGHTS = (0., 0., 1., 1.)
# The sweep band's direction on screen: from the lower left to the upper right.
_SWEEP_AXIS = (.6, -.8)


class SceneFxGpuState:
    """Whether a GPU renderer for these effects is running (set once its shader compiles)."""

    def __init__(self) -> None:
        self.ready = False


SCENE_FX_GPU = SceneFxGpuState()


def _area(points: tuple[Point, ...]) -> float:
    return sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1]))


def holo_flicker(frame: EffectFrame) -> float:
    """The holo effect's flicker this frame (1 when still), as ``scene_box_fx`` draws it."""
    if frame.still:
        return 1.
    now = frame.now
    return max(.35, min(1., .84 + .12 * sin(now * 21.) * sin(now * 6.7)
                        - (.4 if sin(now * 1.9 + frame.seed) > .985 else 0.)))


def _sweep_band(corners: Corners, frame: EffectFrame, unit: float) -> tuple[float, float, float, float]:
    """The sweep band this frame: its centre and half width along the slant, its peak and whether edges flash."""
    phase = .5 if frame.still else sweep_phase(frame.now)
    if phase is None:
        return 0., 0., 0., 0.
    spread = [point[0] * _SWEEP_AXIS[0] + point[1] * _SWEEP_AXIS[1] for point in corners if point is not None]
    low, high = min(spread), max(spread)
    width = max(4. * unit, (high - low) * SWEEP_WIDTH)
    centre = low - width + (high - low + 2. * width) * phase
    return centre, width, SWEEP_PEAK * (.35 if frame.still else 1.), 0. if frame.still else 1.


class SceneFxBatch:
    """One frame's placeholder effects, as triangles for the GPU; ``add`` each shape, then the renderer draws it."""

    __slots__ = ("rows", "shapes")

    def __init__(self) -> None:
        self.rows: list[float] = []
        self.shapes = 0

    def add(self, corners: Corners, color: Color, frame: EffectFrame, *, unit: float) -> bool:
        """Add a shape's working effect; False when none of its faces is on screen."""
        count = len(corners)
        if count == 4:
            faces: list[tuple[int, tuple[int, ...], bool]] = []
            if all(point is not None for point in corners):
                faces.append((0, (0, 1, 2, 3), True))
            heights = _BOARD_HEIGHTS
        elif count == 8:
            # Seen faces only: the bottom and top (caps), then the upright sides, each bottom edge first.
            faces = []
            for index, face in enumerate(FACES[:2]):
                points = tuple(corners[corner] for corner in face)
                if all(point is not None for point in points) and _area(points) < 0:
                    faces.append((index, face, False))
            for index, face in enumerate(SIDES):
                points = tuple(corners[corner] for corner in face)
                if all(point is not None for point in points) and _area(points) < 0:
                    faces.append((2 + index, face, True))
            heights = _BOX_HEIGHTS
        else:
            return False
        if not faces:
            return False
        effect = EFFECT_IDS.get(frame.effect, 0)
        flicker = 1.
        # Band carries what the effect needs this frame, worked out once per shape rather than per pixel.
        if frame.effect == "sweep":
            band = _sweep_band(corners, frame, unit)
        elif frame.effect == "holo":
            flicker = holo_flicker(frame)
            band = (1. / 18. if frame.still else (frame.now * .3) % (1. / 9.), 0., 0., 0.)
        elif frame.effect == "breath":
            band = (.6 if frame.still else .5 + .5 * sin(frame.now * 2.2), 0., 0., 0.)
        else:
            band = (0., 0., 0., 0.)
        progress = max(0., min(1., frame.progress))
        still = 1. if frame.still else 0.
        board = 1. if count == 4 else 0.
        extend = self.rows.extend
        for key, face, side in faces:
            # Each face keeps its own seed, so its points and cells stay put as the view turns.
            # The time wraps (every 10 minutes) so single-precision math on the GPU stays smooth.
            fx = (float(effect), progress, frame.now % 600., float(frame.seed + key * 37))
            tail = (*color, *fx, *band, unit, flicker, still, board)
            for slot in _TRIANGLES:
                corner = face[slot]
                point = corners[corner]
                u, v = _QUAD_UV[slot]
                extend((point[0], point[1], u, v, heights[corner], 1. if side else 0., *tail))
        self.shapes += 1
        return True

    def array(self) -> np.ndarray:
        """The vertices, one row of ``STRIDE`` floats each."""
        return np.asarray(self.rows, dtype=np.float32).reshape(-1, STRIDE)


def _dispatched(_dl: imgui.DrawList, _cmd: imgui.DrawCmd, _batch: SceneFxBatch) -> None:
    """The callback a batch rides on: the renderer dispatches the batch by its userdata and never runs this."""
    raise RuntimeError("this renderer does not draw placeholder effects (callback was run instead of dispatched)")


def emit(dl: imgui.DrawList, batch: SceneFxBatch) -> None:
    """Put the batch into the draw list here; shapes added to it later this frame still draw at this point."""
    dl.add_callback(_dispatched, batch)


__all__ = ["ATTRIBUTES", "EFFECT_IDS", "SCENE_FX_GPU", "STRIDE", "SceneFxBatch", "SceneFxGpuState", "emit",
           "holo_flicker"]
