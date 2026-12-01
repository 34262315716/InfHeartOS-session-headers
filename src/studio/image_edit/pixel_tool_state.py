"""Frozen, cancelable native pixel gestures with one document commit on release."""
from __future__ import annotations

import math
from typing import Literal

import numpy as np

from ...utils.image_transforms import adjust_rgba_array
from ...chroma_key.matting import apply_chroma_key_rgba, estimate_key_color_rgba
from .brush_settings import BrushDynamics
from .document_elements import DocumentElements, StagedCommit, _State
from .magic_wand import WandSettings, select_color_region
from .pixel_layers import map_row_bands
from .pixel_selection import element_affine, sample_native
from .shape_layer import paint_over as _over


PixelToolMode = Literal["paint", "mask", "adjust", "chroma", "blur", "fill"]
TEXT_LAYER_BLOCKED = "Text layers can't be painted; select a pixel layer"
SHAPE_LAYER_BLOCKED = "Shape layers can't be painted; rasterize the layer first"
STEADY_DYNAMICS = BrushDynamics()
# Sixteen-bit stroke coverage lets low-flow dabs keep building up smoothly.
_COVERAGE_SCALE = 65535.0
# Distance between dabs as a share of the tip radius.
_DAB_SPACING = 0.35


def _fill_region(source: np.ndarray, region: np.ndarray, color: np.ndarray, opacity: float) -> np.ndarray:
    """``source`` with opaque ``color`` laid over coverage ``region`` (0..255) at ``opacity``.

    Equals ``paint_over`` across the whole image, but untouched pixels are
    copied as is and fully covered ones take the fill color directly, so only
    soft edges and partial opacity pay for the blend.
    """
    out = source.copy()
    flat_out = out.reshape(-1, 4)
    flat_region = region.reshape(-1)
    for start in range(0, flat_region.size, 1 << 20):
        coverage = flat_region[start:start + (1 << 20)]
        touched = np.flatnonzero(coverage)
        if not touched.size:
            continue
        values = coverage[touched]
        if opacity == 1.0:
            # Full coverage gives alpha 1 and premultiplied color 255 * color exactly.
            solid = values == 255
            flat_out[start + touched[solid]] = (*np.rint(np.clip(color * 255, 0, 255)).astype(np.uint8), 255)
            touched, values = touched[~solid], values[~solid]
            if not touched.size:
                continue
        index = start + touched
        share = values.astype(np.float32) / 255 * opacity
        flat_out[index] = _over(flat_out[index], color, share)
    return out


class PixelToolTransaction:
    """Own preview pixels until an explicit commit; stale gestures never write.

    Brush points and radius enter in document pixels. The selected layer's
    inverse transform maps them to its native pixels, including flips/rotation.
    A preview may be discarded at any time without a history entry.
    """

    def __init__(self, elements: DocumentElements, element_id: str = "", *, mode: PixelToolMode = "paint",
                 selection: np.ndarray | None = None) -> None:
        if mode not in {"paint", "mask", "adjust", "chroma", "blur", "fill"}:
            raise ValueError("Unknown pixel tool mode")
        self.elements = elements
        self.element_id = element_id
        self.mode = mode
        self.document_id = elements.document.id
        self.revision = elements.document.revision
        self.generation = 0
        self.closed = False
        self.scale = 1.0
        frame = elements.document.state.frame
        self._document_size = (float(frame.width), float(frame.height))
        self._initial_chroma_mask: np.ndarray | None = None
        if element_id:
            selected = next((item for item in elements.elements() if item.id == element_id), None)
            if selected is None:
                raise KeyError(element_id)
            if selected.locked:
                raise ValueError("Unlock the pixel layer before editing")
            # Text and shape pixels are re-rendered from their spec, so painted pixels would be lost.
            if selected.text_spec and mode != "mask":
                raise ValueError(TEXT_LAYER_BLOCKED)
            if selected.shape_spec and mode != "mask":
                raise ValueError(SHAPE_LAYER_BLOCKED)
            if mode == "mask" and not selected.mask_enabled:
                raise ValueError("Enable the layer mask before painting")
            # Dabs stay round in native pixels; a stretched layer uses the mean axis scale.
            self.scale = math.sqrt(selected.scale * selected.vertical_scale)
            source = (elements.element_mask(element_id) if mode == "mask"
                      else elements.native_element_rgba(element_id))
            if mode == "chroma":
                self._initial_chroma_mask = (elements.element_mask(element_id) if selected.mask_enabled
                                             else np.full(source.shape[:2], 255, dtype=np.uint8))
        else:
            if mode == "mask":
                raise ValueError("Select a pixel layer to edit its mask")
            if elements.background_locked():
                raise ValueError("Unlock the background before editing")
            source = elements.base_rgba()
        self.source = source
        self.result = source.copy()
        # Native-pixel share of every edit that may land (0..255); ``None`` edits everything.
        self._limit = self._native_limit(selection) if selection is not None else None
        self._coverage = np.zeros(source.shape[:2], dtype=np.uint16)
        # Last input in document pixels with its dab radius and opacity, and travel since the last dab.
        self._last_input: tuple[float, float, float, float] | None = None
        self._since_dab = 0.0
        self._brush_settings: tuple[float, ...] | None = None
        self._dynamics: BrushDynamics | None = None
        # Native-pixel bounds changed since the preview last consumed them.
        self.dirty_bounds: tuple[int, int, int, int] | None = None

    def _native_limit(self, selection: np.ndarray) -> np.ndarray:
        height, width = self.source.shape[:2]
        if not self.element_id:
            if selection.shape == (height, width):
                return selection
            affine = element_affine((0.0, 0.0), (selection.shape[1] / width, 0.0), (0.0, selection.shape[0] / height))
            return sample_native(selection, affine, (width, height))
        mapped = [self.elements.element_to_document(self.element_id, x, y) for x, y in ((0, 0), (1, 0), (0, 1))]
        return sample_native(selection, element_affine(*mapped), (width, height))

    def _limited(self, result: np.ndarray) -> np.ndarray:
        """Blend a whole-layer result back toward the source outside the selection."""
        if self._limit is None:
            return result
        out = result.copy()
        for row in range(0, out.shape[0], 256):
            share = self._limit[row:row + 256].astype(np.float32) / 255
            if out.ndim == 3:
                share = share[..., None]
            original = self.source[row:row + 256].astype(np.float32)
            out[row:row + 256] = np.rint(original + (result[row:row + 256].astype(np.float32) - original) * share
                                         ).astype(np.uint8)
        if out.ndim == 3:
            out[..., :3][out[..., 3] == 0] = 0
        return out

    def limited_proxy(self, source: np.ndarray, filtered: np.ndarray) -> np.ndarray:
        """Apply the selection to a reduced-size preview of ``source``."""
        if self._limit is None:
            return filtered
        height, width = filtered.shape[:2]
        rows = np.minimum(np.arange(height) * self._limit.shape[0] // height, self._limit.shape[0] - 1)
        columns = np.minimum(np.arange(width) * self._limit.shape[1] // width, self._limit.shape[1] - 1)
        share = self._limit[rows[:, None], columns[None, :]].astype(np.float32)[..., None] / 255
        original = source.astype(np.float32)
        out = np.rint(original + (filtered.astype(np.float32) - original) * share).astype(np.uint8)
        out[..., :3][out[..., 3] == 0] = 0
        return out

    def _check_live(self) -> None:
        if self.closed:
            raise ValueError("Pixel gesture is already closed")
        if self.elements.document.id != self.document_id or self.elements.document.revision != self.revision:
            self.cancel()
            raise ValueError("The document changed; start a new pixel gesture")

    def stroke_to(self, point: tuple[float, float], *, radius_pixels: float = 12,
                  strength: float = 1.0, hardness: float = 0.75,
                  color: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
                  erase: bool = False, dynamics: BrushDynamics = STEADY_DYNAMICS,
                  pressure: float = 1.0, build_up: int = 0) -> None:
        """Extend the stroke to document ``point``.

        ``pressure`` is this sample's pen pressure; ``build_up`` adds that many
        dabs at ``point``, as an airbrush does while it is held still.
        """
        self._check_live()
        if self.mode not in {"paint", "mask"}:
            raise ValueError("An adjustment gesture cannot paint")
        if (not all(math.isfinite(value) for value in (*point, radius_pixels, strength, hardness, *color))
                or radius_pixels <= 0 or not 0 <= strength <= 1 or not 0 <= hardness <= 1
                or len(color) != 4 or any(not 0 <= value <= 1 for value in color)):
            raise ValueError("Invalid pixel brush settings")
        stamped = self._stamp(point, (radius_pixels, strength, hardness, *color, float(erase)),
                              dynamics, pressure, build_up)
        if stamped is None:
            return
        left, top, right, bottom = stamped
        # Each band reads its own coverage rows and writes its own result rows.
        map_row_bands(lambda row, end: self._blend_rows(row, end, left, right, color, erase),
                      top, bottom, right - left)
        self._mark_dirty(stamped)

    def _blend_rows(self, row: int, end: int, left: int, right: int,
                    color: tuple[float, float, float, float], erase: bool) -> None:
        """Rebuild result rows ``row:end`` inside columns ``left:right`` from the source and stroke coverage."""
        coverage = self._coverage[row:end, left:right].astype(np.float32) / _COVERAGE_SCALE
        if self._limit is not None:
            coverage *= self._limit[row:end, left:right].astype(np.float32) / 255
        original = self.source[row:end, left:right]
        if self.mode == "mask":
            target_value = 0 if erase else 255
            self.result[row:end, left:right] = np.rint(original.astype(np.float32) * (1 - coverage)
                                                      + target_value * coverage).astype(np.uint8)
            return
        old_alpha = original[..., 3].astype(np.float32) / 255
        target = self.result[row:end, left:right]
        target[:] = original
        if erase:
            alpha = old_alpha * (1 - coverage)
            target[..., 3] = np.rint(alpha * 255).astype(np.uint8)
        else:
            foreground_alpha = coverage * color[3]
            remaining = old_alpha * (1 - foreground_alpha)
            alpha = foreground_alpha + remaining
            safe_alpha = np.maximum(alpha, 1e-12)
            paint = np.asarray(color[:3], dtype=np.float32) * 255
            # Per-channel planes instead of three-channel broadcast temporaries.
            for channel in range(3):
                plane = original[..., channel].astype(np.float32)
                plane *= remaining
                plane += paint[channel] * foreground_alpha
                plane /= safe_alpha
                np.clip(plane, 0, 255, out=plane)
                np.rint(plane, out=plane)
                target[..., channel] = plane
            target[..., 3] = np.rint(alpha * 255).astype(np.uint8)
        target[..., :3][target[..., 3] == 0] = 0

    def _stamp(self, point: tuple[float, float], settings: tuple[float, ...], dynamics: BrushDynamics,
               pressure: float, build_up: int) -> tuple[int, int, int, int] | None:
        """Extend the stroke coverage to ``point``; return the native bounds it touched.

        Each dab closes ``flow`` of the gap to its opacity, so overlapping dabs
        build up but the stroke never passes its opacity.
        """
        if ((self._brush_settings is not None and settings != self._brush_settings)
                or (self._dynamics is not None and dynamics != self._dynamics)):
            raise ValueError("Finish the current gesture before changing brush settings")
        if not math.isfinite(pressure) or not 0 <= pressure <= 1 or not 0 < dynamics.flow <= 1 or build_up < 0:
            raise ValueError("Invalid pixel brush settings")
        self._brush_settings = settings
        self._dynamics = dynamics
        radius_pixels, strength, hardness = settings[:3]
        radius = max(radius_pixels * (pressure if dynamics.pressure_size else 1.0), 0.5 * self.scale)
        opacity = strength * (pressure if dynamics.pressure_opacity else 1.0)
        dabs = self._walk(point, radius, opacity)
        dabs.extend([(point[0], point[1], radius, opacity)] * build_up)
        feather = 1.0 - hardness
        bounds: tuple[int, int, int, int] | None = None
        for x, y, dab_radius, dab_opacity in dabs:
            for mirrored in self._mirrored((x, y), dynamics):
                touched = _wash_dab(self._coverage, self._native_point(mirrored), dab_radius / self.scale,
                                    feather, dab_opacity, dynamics.flow)
                if touched is not None:
                    bounds = touched if bounds is None else (
                        min(bounds[0], touched[0]), min(bounds[1], touched[1]),
                        max(bounds[2], touched[2]), max(bounds[3], touched[3]))
        return bounds

    def _walk(self, point: tuple[float, float], radius: float,
              opacity: float) -> list[tuple[float, float, float, float]]:
        """Evenly spaced dabs along the input path; leftover travel carries to the next sample."""
        previous = self._last_input
        self._last_input = (point[0], point[1], radius, opacity)
        if previous is None:
            self._since_dab = 0.0
            return [(point[0], point[1], radius, opacity)]
        ax, ay, start_radius, start_opacity = previous
        distance = math.hypot(point[0] - ax, point[1] - ay)
        dabs: list[tuple[float, float, float, float]] = []
        travelled = 0.0
        while distance > 0:
            ratio = travelled / distance
            spacing = max((start_radius + (radius - start_radius) * ratio) * _DAB_SPACING, self.scale)
            step = max(spacing - self._since_dab, 0.0)
            if travelled + step > distance:
                break
            travelled += step
            self._since_dab = 0.0
            ratio = travelled / distance
            dabs.append((ax + (point[0] - ax) * ratio, ay + (point[1] - ay) * ratio,
                         start_radius + (radius - start_radius) * ratio,
                         start_opacity + (opacity - start_opacity) * ratio))
        self._since_dab += distance - travelled
        return dabs

    def _mirrored(self, point: tuple[float, float], dynamics: BrushDynamics) -> list[tuple[float, float]]:
        """``point`` and its reflections across the document's center lines.

        Dabs sample pixel ``i`` at coordinate ``i``, so the center line sits at ``(size - 1) / 2``.
        """
        width, height = self._document_size[0] - 1, self._document_size[1] - 1
        x, y = point
        points = [point]
        if dynamics.symmetry in ("vertical", "both"):
            points.append((width - x, y))
        if dynamics.symmetry in ("horizontal", "both"):
            points.append((x, height - y))
        if dynamics.symmetry == "both":
            points.append((width - x, height - y))
        return points

    def _mark_dirty(self, bounds: tuple[int, int, int, int]) -> None:
        left, top, right, bottom = bounds
        previous = self.dirty_bounds
        self.dirty_bounds = bounds if previous is None else (
            min(previous[0], left), min(previous[1], top), max(previous[2], right), max(previous[3], bottom))
        self.generation += 1

    def _native_point(self, point: tuple[float, float]) -> tuple[float, float]:
        return self.elements.document_to_element(self.element_id, *point) if self.element_id else point

    def compute_fill(self, point: tuple[float, float], color: tuple[float, float, float], *,
                     tolerance: int = 32, contiguous: bool = True, anti_alias: bool = True,
                     opacity: float = 1.0, composite: np.ndarray | None = None) -> np.ndarray:
        """Paint-bucket ``color`` over the region similar to the pixel at document ``point``.

        Reads only frozen inputs, so a worker may call it. ``composite`` samples
        the visible document instead of the edited pixels. With an active
        selection the bucket fills the whole selection, like Photoshop's Edit >
        Fill; ``adopt_result`` then applies the selection's soft edges once.
        """
        if self.mode != "fill":
            raise ValueError("Only a fill gesture can fill")
        if (not all(math.isfinite(value) for value in (*point, *color, opacity)) or not 0 <= opacity <= 1
                or any(not 0 <= value <= 1 for value in color)):
            raise ValueError("Invalid fill settings")
        settings = WandSettings(tolerance=tolerance, contiguous=contiguous, anti_alias=anti_alias)
        height, width = self.source.shape[:2]
        if self._limit is not None:
            region = np.full((height, width), 255, dtype=np.uint8)
        elif composite is None:
            local = self._native_point(point)
            region = select_color_region(self.source, (local[0] / width, local[1] / height), settings)
        else:
            document_mask = select_color_region(
                composite, (point[0] / composite.shape[1], point[1] / composite.shape[0]), settings)
            if self.element_id:
                mapped = [self.elements.element_to_document(self.element_id, x, y) for x, y in ((0, 0), (1, 0), (0, 1))]
                affine = element_affine(*mapped)
            else:
                affine = element_affine((0.0, 0.0), (composite.shape[1] / width, 0.0),
                                        (0.0, composite.shape[0] / height))
            region = sample_native(document_mask, affine, (width, height))
        return _fill_region(self.source, region, np.asarray(color, dtype=np.float32), opacity)

    def compute_gradient(self, start: tuple[float, float], end: tuple[float, float],
                         start_color: tuple[float, float, float], end_color: tuple[float, float, float], *,
                         radial: bool = False, reverse: bool = False, opacity: float = 1.0) -> np.ndarray:
        """Blend a linear or radial gradient from document ``start`` to ``end`` over the pixels."""
        if self.mode != "fill":
            raise ValueError("Only a fill gesture can draw a gradient")
        if (not all(math.isfinite(value) for value in (*start, *end, *start_color, *end_color, opacity))
                or not 0 <= opacity <= 1):
            raise ValueError("Invalid gradient settings")
        if reverse:
            start_color, end_color = end_color, start_color
        ax, ay = self._native_point(start)
        bx, by = self._native_point(end)
        dx, dy = bx - ax, by - ay
        length_squared = dx * dx + dy * dy
        if length_squared < 1e-6:
            raise ValueError("Drag a longer gradient")
        first = np.asarray(start_color, dtype=np.float32)
        second = np.asarray(end_color, dtype=np.float32)
        height, width = self.source.shape[:2]
        xs = np.arange(width, dtype=np.float32) + 0.5 - ax
        out = self.source.copy()
        for row in range(0, height, 256):
            ys = (np.arange(row, min(row + 256, height), dtype=np.float32) + 0.5 - ay)[:, None]
            if radial:
                t = np.sqrt(xs[None, :] ** 2 + ys ** 2) / math.sqrt(length_squared)
            else:
                t = (xs[None, :] * dx + ys * dy) / length_squared
            t = np.clip(t, 0, 1)[..., None]
            colors = first + (second - first) * t
            share = np.full(t.shape[:2], opacity, dtype=np.float32)
            out[row:row + 256] = _over(self.source[row:row + 256], colors, share)
        return out

    def take_dirty_bounds(self) -> tuple[int, int, int, int] | None:
        bounds, self.dirty_bounds = self.dirty_bounds, None
        return bounds

    def adjust(
        self,
        *,
        brightness: float = 0.0,
        contrast: float = 0.0,
        saturation: float = 0.0,
        highlights: float = 0.0,
        shadows: float = 0.0,
    ) -> None:
        self._check_live()
        if self.mode != "adjust":
            raise ValueError("Only an adjustment gesture can adjust colors")
        self.result = adjust_rgba_array(
            self.source,
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            highlights=highlights,
            shadows=shadows,
        )
        self.result[..., :3][self.result[..., 3] == 0] = 0
        self.result = self._limited(self.result)
        self.dirty_bounds = None
        self.generation += 1

    def adopt_result(self, result: np.ndarray) -> None:
        """Use full-resolution pixels computed off the main thread."""
        self._check_live()
        if self.mode not in {"adjust", "chroma", "blur", "fill"} or result.shape != self.source.shape or result.dtype != np.uint8:
            raise ValueError("The computed result does not match this gesture")
        self.result = self._limited(result)
        self.dirty_bounds = None
        self.generation += 1

    def invert_mask(self) -> None:
        self._check_live()
        if self.mode != "mask":
            raise ValueError("Select a layer mask before inverting")
        self.result = self._limited(255 - self.source)
        self.generation += 1

    def estimate_key_color(self) -> tuple[float, float, float]:
        self._check_live()
        return estimate_key_color_rgba(self.source)

    def chroma_key(self, key_color: tuple[float, float, float], *, tolerance: float = 0.25,
                   falloff: float = 0.08) -> None:
        self._check_live()
        if self.mode != "chroma":
            raise ValueError("Only a chroma-key gesture can remove a key color")
        self.result = self._limited(apply_chroma_key_rgba(self.source, key_color, tolerance=tolerance, falloff=falloff))
        self.generation += 1

    def _chroma_mask(self, result: np.ndarray | None = None) -> np.ndarray:
        assert self._initial_chroma_mask is not None
        result = self.result if result is None else result
        alpha = self.source[..., 3].astype(np.float32)
        matte = np.zeros(alpha.shape, dtype=np.float32)
        np.divide(result[..., 3].astype(np.float32) * self._initial_chroma_mask,
                  alpha, out=matte, where=alpha > 0)
        return np.rint(np.clip(matte, 0, 255)).astype(np.uint8)

    def preview_rgba(self, *, max_edge: int | None = None) -> np.ndarray:
        self._check_live()
        return self.preview_for_result(self.result, max_edge=max_edge)

    def preview_for_result(self, result: np.ndarray, *, max_edge: int | None = None) -> np.ndarray:
        """Composite a candidate ``result`` without changing the gesture.

        Reads only frozen inputs, so a worker may call it for a proxy preview.
        """
        if self.mode == "mask":
            return self.elements.preview_element_mask(self.element_id, result, max_edge=max_edge)
        if self.mode == "chroma" and self.element_id:
            return self.elements.preview_element_mask(self.element_id, self._chroma_mask(result),
                                                       max_edge=max_edge, enabled=True)
        if self.element_id:
            return self.elements.preview_element_rgba(self.element_id, result, max_edge=max_edge)
        return self.elements.preview_with_base(result, max_edge=max_edge)

    def target_state(self) -> _State | None:
        """Construct the candidate document state without committing."""
        self._check_live()
        if self.generation == 0:
            return None
        if self.mode == "mask":
            return self.elements.target_state_element_mask(self.element_id, self.result)
        if self.mode == "chroma" and self.element_id:
            return self.elements.target_state_element_mask(self.element_id, self._chroma_mask(), enabled=True)
        if self.element_id:
            return self.elements.target_state_element_rgba(self.element_id, self.result)
        return self.elements.target_state_base_rgba(self.result)

    def stage_commit(self) -> StagedCommit | None:
        """Stage compression, PNG writing and hashing in worker."""
        state = self.target_state()
        if state is None:
            return None
        return self.elements.stage_commit(state)

    def commit(self, *, label: str = "Edit pixels") -> bool:
        self._check_live()
        if self.generation == 0:
            self.closed = True
            return False
        if self.mode == "mask":
            changed = self.elements.update_element_mask(self.element_id, self.result, label=label)
        elif self.mode == "chroma" and self.element_id:
            changed = self.elements.update_element_mask(self.element_id, self._chroma_mask(), label=label, enabled=True)
        elif self.element_id:
            changed = self.elements.apply_element_rgba(self.element_id, self.result, label=label)
        else:
            changed = self.elements.apply_base_rgba(self.result, label=label)
        self.closed = True
        return changed

    def cancel(self) -> None:
        self.closed = True


def _wash_dab(coverage: np.ndarray, center: tuple[float, float], radius: float, feather: float,
              opacity: float, flow: float) -> tuple[int, int, int, int] | None:
    """Raise ``coverage`` toward ``opacity`` under one round dab; return the native box it touched."""
    height, width = coverage.shape
    center_x, center_y = center
    radius = max(radius, 0.5)
    x0 = max(int(center_x - radius) - 1, 0)
    x1 = min(int(center_x + radius) + 2, width)
    y0 = max(int(center_y - radius) - 1, 0)
    y1 = min(int(center_y + radius) + 2, height)
    if x0 >= x1 or y0 >= y1:
        return None
    xs = np.arange(x0, x1, dtype=np.float32)[None, :]
    ys = np.arange(y0, y1, dtype=np.float32)[:, None]
    # In-place passes: a large dab is a few hundred thousand pixels per sample.
    distance = (xs - center_x) ** 2 + (ys - center_y) ** 2
    np.sqrt(distance, out=distance)
    if feather > 0.0:
        shape = np.subtract(radius, distance, out=distance)
        shape /= max(radius * feather, 1.0)
        np.clip(shape, 0.0, 1.0, out=shape)
    else:
        shape = (distance <= radius).astype(np.float32)
    region = coverage[y0:y1, x0:x1]
    current = region.astype(np.float32)
    current /= _COVERAGE_SCALE
    gap = np.subtract(opacity, current)
    np.maximum(gap, 0.0, out=gap)
    gap *= shape
    gap *= flow
    current += gap
    current *= _COVERAGE_SCALE
    np.rint(current, out=current)
    region[:] = current
    return x0, y0, x1, y1
