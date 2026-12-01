"""Point cloud rendering for the preview and the asset library's covers: points into an offscreen target.

``SplatRenderer`` holds one splat's sampled points
(``core/splat_conversion.splat_preview_points``), framed in a unit sphere as
the model preview frames a model, and draws them with a ``ModelViewState``
camera (orbit, pan, zoom, orthographic), display mode (``splat_points``),
point size, grid and axes. It draws no ImGui: ``splat_preview.SplatPreview``
composites its texture on the canvas, and ``render_splat_cover`` renders the
preview's opening view as a card's cover (``assets/model_previews.py``).
"""
from __future__ import annotations

import math
from pathlib import Path

import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Euler, Matrix, Vector
from numpy.typing import NDArray

from ..core.splat_conversion import splat_point_count, splat_preview_points
from .cover_image import compose_backdrop, save_png
from .model_view_state import ModelViewState
from .preview_grid import PreviewGrid
from .splat_points import VIEW_MODES, point_colors, point_size

# Points an automatic cover draws, as the Medium preview does.
COVER_POINTS = 120_000
# The automatic cover's edge in pixels; its points are as large as on a canvas this wide.
COVER_EDGE = 512
_COVER_CANVAS = 400.0
_RED, _GREEN, _BLUE = (.9, .14, .18, 1.0), (.22, .8, .34, 1.0), (.2, .4, 1.0, 1.0)


class SplatRenderer:
    """One splat's sampled points and the offscreen target they draw into."""

    def __init__(self) -> None:
        self.positions: NDArray[np.float32] | None = None
        self.base: NDArray[np.float32] | None = None
        self.total = 0
        self.ground = self.top = 0.0
        self.target: gpu.types.GPUOffScreen | None = None
        self._points: gpu.types.GPUShader | None = None
        self._lines: gpu.types.GPUShader | None = None
        self._grid: PreviewGrid | None = None
        self._batch: gpu.types.GPUBatch | None = None
        self._batch_key: tuple | None = None

    @property
    def loaded(self) -> bool:
        return self.positions is not None

    @property
    def count(self) -> int:
        return 0 if self.positions is None else len(self.positions)

    def load(self, path: Path, limit: int) -> None:
        """Read at most ``limit`` evenly spaced points of ``path`` (every point for 0), framed in a unit sphere."""
        total = splat_point_count(path)
        positions, colors = splat_preview_points(path, limit or total)
        low, high = positions.min(axis=0), positions.max(axis=0)
        centre = (low + high) * .5
        radius = max(float(np.linalg.norm(high - low)) * .5, 1e-6)
        self.positions = ((positions - centre) / radius).astype(np.float32)
        self.base = colors.astype(np.float32)
        self.ground, self.top = float(self.positions[:, 2].min()), float(self.positions[:, 2].max())
        self.total = total
        self._batch = self._batch_key = None

    def release(self) -> None:
        self.free_target()
        self.positions = self.base = None
        self.total = 0
        self._batch = self._batch_key = None

    def free_target(self) -> None:
        if self.target is not None:
            self.target.free()
            self.target = None

    @staticmethod
    def matrices(state: ModelViewState, width: float, height: float) -> tuple[Matrix, Matrix]:
        """The model preview's camera (``ModelViewport.matrices``): yaw, pitch, distance, target, orthographic."""
        aspect, near, far = width / max(height, 1.0), max(.0005, min(.01, state.distance * .005)), 100.0
        vertical = math.tan(math.radians(45) / 2) / min(1.0, aspect)
        if state.orthographic:
            span = state.distance * vertical
            projection = Matrix(((1 / (aspect * span), 0, 0, 0), (0, 1 / span, 0, 0),
                                 (0, 0, -2 / (far - near), -(far + near) / (far - near)), (0, 0, 0, 1)))
        else:
            projection = Matrix(((1 / (aspect * vertical), 0, 0, 0), (0, 1 / vertical, 0, 0),
                                 (0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)), (0, 0, -1, 0)))
        rotation = Euler((math.pi / 2 - state.pitch, 0, state.yaw), "XYZ").to_matrix().to_4x4()
        view = Matrix.Translation((0, 0, -state.distance)) @ rotation.inverted() @ Matrix.Translation(-Vector(state.target))
        return view, projection

    def project(self, state: ModelViewState, size: tuple[float, float], limit: int = 30_000) -> NDArray[np.float64]:
        """At most ``limit`` evenly spaced points on a ``size`` canvas, in pixels from its top left."""
        if self.positions is None:
            return np.zeros((0, 2))
        view, projection = self.matrices(state, *size)
        matrix = np.array(projection @ view, dtype=np.float64)
        points = self.positions[::max(1, math.ceil(len(self.positions) / limit))].astype(np.float64)
        clip = np.column_stack((points, np.ones(len(points)))) @ matrix.T
        front = clip[:, 3] > 1e-6
        ndc = clip[front, :2] / clip[front, 3:4]
        return np.column_stack(((ndc[:, 0] * .5 + .5) * size[0], (.5 - ndc[:, 1] * .5) * size[1]))

    def render(self, state: ModelViewState, size: tuple[float, float], width: int, height: int, scale: float) -> None:
        """Draw into a ``width`` x ``height`` target for a ``size`` canvas; ``scale`` is the UI scale."""
        if self.positions is None:
            return
        target = self.target
        if target is None or target.width != width or target.height != height:
            self.free_target()
            target = self.target = gpu.types.GPUOffScreen(width, height)
        self._draw(target, state, size, scale)

    def pixels(self, target: gpu.types.GPUOffScreen) -> NDArray[np.float32]:
        data = np.array(target.texture_color.read(), dtype=np.float32).reshape(-1, 4)
        return data / 255 if data.max() > 1 else data

    def save_cover(self, state: ModelViewState, path: Path, size: tuple[float, float], edge: int, scale: float) -> None:
        """Render ``state``'s view at ``edge`` pixels on the longer side over its backdrop and save it as PNG.

        A target of its own: the preview's texture stays on screen meanwhile.
        """
        ratio = edge / max(1.0, *size)
        target_size = tuple(max(16, round(value * ratio)) for value in size)
        cover = gpu.types.GPUOffScreen(*target_size)
        try:
            self._draw(cover, state, size, scale)
            pixels = self.pixels(cover)
        finally:
            cover.free()
        save_png(path, compose_backdrop(pixels, target_size, state.background), target_size)

    def _draw(self, target: gpu.types.GPUOffScreen, state: ModelViewState, size: tuple[float, float],
              scale: float) -> None:
        if self._points is None:
            self._points = gpu.shader.from_builtin("POINT_FLAT_COLOR")
            self._lines = gpu.shader.from_builtin("UNIFORM_COLOR")
        view, projection = self.matrices(state, *size)
        # View-shaded modes recolour the points when the camera moves; the others keep their batch.
        key = (state.mode, tuple(tuple(row) for row in view) if state.mode in VIEW_MODES else None)
        if self._batch is None or key != self._batch_key:
            colors = point_colors(state.mode, self.base, self.positions, view=np.array(view, dtype=np.float64),
                                  low=self.ground, high=self.top)
            self._batch = batch_for_shader(self._points, "POINTS", {"pos": self.positions, "color": colors})
            self._batch_key = key
        old_depth, old_mask = gpu.state.depth_test_get(), gpu.state.depth_mask_get()
        old_blend, old_viewport = gpu.state.blend_get(), gpu.state.viewport_get()
        try:
            with target.bind(), gpu.matrix.push_pop():
                gpu.state.viewport_set(0, 0, target.width, target.height)
                gpu.state.active_framebuffer_get().clear(color=(0.0, 0.0, 0.0, 0.0), depth=1.0)
                gpu.state.depth_test_set("LESS_EQUAL")
                gpu.state.depth_mask_set(True)
                gpu.state.blend_set("NONE")
                gpu.state.point_size_set(max(1.0, point_size(state.point_size) * target.width / max(1.0, size[0]) * scale))
                gpu.matrix.load_projection_matrix(projection)
                gpu.matrix.load_matrix(view)
                self._batch.draw(self._points)
                if state.grid:
                    if self._grid is None:
                        self._grid = PreviewGrid()
                    # Below the cloud and depth occluded; straight RGBA for ImGui's later blend, as the model
                    # preview stores it.
                    self._grid.draw(view, projection, self.ground - .002, state.distance, state.target)
                if state.axes:
                    gpu.state.depth_mask_set(False)
                    gpu.state.blend_set("ALPHA")
                    self._lines.bind()
                    for end, color in (((1.4, 0.0, self.ground), _RED), ((0.0, 1.4, self.ground), _GREEN),
                                       ((0.0, 0.0, 1.4), _BLUE)):
                        self._lines.uniform_float("color", color)
                        batch_for_shader(self._lines, "LINES", {"pos": [(0.0, 0.0, self.ground), end]}).draw(self._lines)
        finally:
            gpu.state.depth_test_set(old_depth)
            gpu.state.depth_mask_set(old_mask)
            gpu.state.blend_set(old_blend)
            gpu.state.viewport_set(*old_viewport)


def render_splat_cover(context: bpy.types.Context, source: str, destination: str) -> None:
    """A splat asset's automatic cover: the preview's opening view of at most 120 000 points on its gradient."""
    renderer = SplatRenderer()
    try:
        renderer.load(Path(source), COVER_POINTS)
        size = (_COVER_CANVAS, _COVER_CANVAS)
        renderer.save_cover(ModelViewState(), Path(destination), size, COVER_EDGE, 1.0)
    finally:
        renderer.release()
