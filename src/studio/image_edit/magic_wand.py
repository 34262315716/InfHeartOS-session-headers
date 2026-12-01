"""High-resolution vectorized magic wand selection and bounded downsampling.

Provides Photoshop-style contiguous and non-contiguous colour region selection
with reference sample averaging, perceptual CIE Lab (D50) distance, 4-connected
run-graph flood fill, and a distance-ramp anti-aliased edge.

Colour distance is Euclidean in Lab, so "looks close" and "measures close"
agree far better than they do for per-channel RGB bounds; the alpha channel
joins the distance at the same scale so translucent edges still separate from
opaque paint.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np

from ...utils.image_processor import ImageProcessor

MAX_SELECTION_EDGE = 2048
# Slider tolerance (0-255) -> Lab distance threshold. Tuned so a default
# tolerance of 24 separates neighbouring flat colours but keeps shading ramps.
LAB_TOLERANCE_SCALE = 0.5
# Width of the anti-alias ramp in Lab units; capped by the threshold so a
# small tolerance still reaches full coverage at the seed colour.
ANTI_ALIAS_WIDTH = 4.0
# Squared-distance margin for the comparisons.  float32 rounding puts two
# conversions of the same colour a hair apart, so without this a tolerance of 0
# would reject the clicked pixel itself; it stays far below one 8-bit code step.
_DISTANCE_EPSILON = 1e-6
_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="image-edit-wand")


@dataclass(frozen=True)
class WandSettings:
    tolerance: int = 32
    sample_size: int = 1
    contiguous: bool = True
    anti_alias: bool = True

    def __post_init__(self) -> None:
        if (
            isinstance(self.tolerance, bool)
            or not isinstance(self.tolerance, Integral)
            or not 0 <= self.tolerance <= 255
        ):
            raise ValueError("tolerance must be an integer from 0 to 255")
        if (
            isinstance(self.sample_size, bool)
            or not isinstance(self.sample_size, Integral)
            or self.sample_size not in (1, 3, 5)
        ):
            raise ValueError("sample_size must be 1, 3, or 5")
        if not isinstance(self.contiguous, bool):
            raise ValueError("contiguous must be a boolean")
        if not isinstance(self.anti_alias, bool):
            raise ValueError("anti_alias must be a boolean")


def _box_downsample_axis(arr: np.ndarray, out_len: int, axis: int) -> np.ndarray:
    in_len = arr.shape[axis]
    if in_len == out_len:
        return arr
    arr_moved = np.moveaxis(arr, axis, -1)
    orig_shape = arr_moved.shape
    arr_2d = np.ascontiguousarray(arr_moved.reshape(-1, in_len))

    cum = np.zeros((arr_2d.shape[0], in_len + 1), dtype=np.float64)
    np.cumsum(arr_2d, axis=1, out=cum[:, 1:])

    edges = np.linspace(0.0, float(in_len), out_len + 1, dtype=np.float64)
    starts = edges[:-1]
    ends = edges[1:]

    s_idx = np.floor(starts).astype(np.int64)
    s_frac = starts - s_idx
    s_clamp = np.minimum(s_idx, in_len - 1)

    e_idx = np.floor(ends).astype(np.int64)
    e_frac = ends - e_idx
    e_clamp = np.minimum(e_idx, in_len - 1)

    f_starts = cum[:, s_idx] + s_frac * arr_2d[:, s_clamp]
    f_ends = cum[:, e_idx] + e_frac * arr_2d[:, e_clamp]

    span = ends - starts
    out_2d = (f_ends - f_starts) / span
    out = out_2d.reshape(orig_shape[:-1] + (out_len,))
    return np.moveaxis(out, -1, axis)


def downsample_rgba_for_selection(rgba: np.ndarray, max_edge: int = MAX_SELECTION_EDGE) -> np.ndarray:
    """Area-average (box filter, alpha-weighted / premultiplied) downsample so max(h, w) <= max_edge.

    Returns input unchanged when max(h, w) <= max_edge. Output is straight-alpha uint8 RGBA.
    Handles non-divisible sizes correctly.
    """
    if (
        not isinstance(rgba, np.ndarray)
        or rgba.dtype != np.uint8
        or rgba.ndim != 3
        or rgba.shape[2] != 4
    ):
        raise ValueError("rgba must be a uint8 array with shape (H, W, 4)")
    if (
        isinstance(max_edge, bool)
        or not isinstance(max_edge, Integral)
        or max_edge < 1
    ):
        raise ValueError("max_edge must be a positive integer")

    height, width = rgba.shape[:2]
    longest = max(height, width)
    if longest <= max_edge:
        return rgba

    scale = max_edge / float(longest)
    out_width = max(1, round(width * scale))
    out_height = max(1, round(height * scale))

    alpha = rgba[..., 3].astype(np.float64)
    rgb = rgba[..., :3].astype(np.float64)
    premultiplied_rgb = rgb * (alpha[..., None] / 255.0)

    # Downsample along axis 1 (width)
    if width != out_width:
        premultiplied_rgb = _box_downsample_axis(premultiplied_rgb, out_width, axis=1)
        alpha = _box_downsample_axis(alpha, out_width, axis=1)

    # Downsample along axis 0 (height)
    if height != out_height:
        premultiplied_rgb = _box_downsample_axis(premultiplied_rgb, out_height, axis=0)
        alpha = _box_downsample_axis(alpha, out_height, axis=0)

    # Unpremultiply straight-alpha
    safe_alpha = np.maximum(alpha, 1e-6)
    straight_rgb = premultiplied_rgb / (safe_alpha[..., None] / 255.0)
    straight_rgb = np.where(alpha[..., None] > 0.0, straight_rgb, 0.0)

    out = np.empty((out_height, out_width, 4), dtype=np.uint8)
    out[..., :3] = np.clip(np.rint(straight_rgb), 0.0, 255.0).astype(np.uint8)
    out[..., 3] = np.clip(np.rint(alpha), 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(out)


def _build_srgb_to_lab_matrix() -> np.ndarray:
    """Fold sRGB-linear -> XYZ(D65) -> Bradford D50 -> white point into one 3x3 matrix."""
    srgb_to_xyz_d65 = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float64)
    bradford_d65_to_d50 = np.array([
        [1.0478112, 0.0228866, -0.0501270],
        [0.0295424, 0.9904844, -0.0170491],
        [-0.0092345, 0.0150436, 0.7521316],
    ], dtype=np.float64)
    white_d50 = np.array([0.96422, 1.0, 0.82521], dtype=np.float64)
    normalized = (bradford_d65_to_d50 @ srgb_to_xyz_d65) / white_d50[:, None]
    return np.ascontiguousarray(normalized.T, dtype=np.float32)


_SRGB_VALUES = np.arange(256, dtype=np.float64) / 255.0
# uint8 sRGB -> linear lookup: the decode is exact per 8-bit level, and a table
# beats a full-image pow by an order of magnitude at 2048x2048.
_SRGB_TO_LINEAR = np.where(
    _SRGB_VALUES <= 0.04045,
    _SRGB_VALUES / 12.92,
    ((_SRGB_VALUES + 0.055) / 1.055) ** 2.4,
).astype(np.float32)
_SRGB_TO_LAB = _build_srgb_to_lab_matrix()
_LAB_EPS = np.float32(216.0 / 24389.0)
_LAB_KAPPA = np.float32(24389.0 / 27.0)
# float32 ``power`` runs ~3x faster than ``cbrt`` on a full image and agrees to
# float32 rounding; the exponent is a scalar so numpy keeps the array dtype.
_LAB_CBRT_POWER = np.float32(1.0 / 3.0)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """uint8 sRGB (H, W, 3) -> CIE Lab D50 float32 (H, W, 3)."""
    linear = _SRGB_TO_LINEAR[rgb]
    xyz = linear @ _SRGB_TO_LAB
    # Saturated colours can produce a negative D50 Z, which the linear branch
    # below absorbs; ``where`` keeps ``power`` from seeing those inputs at all.
    low = xyz <= _LAB_EPS
    f = np.zeros_like(xyz)
    np.power(xyz, _LAB_CBRT_POWER, out=f, where=~low)
    if low.any():
        f[low] = (_LAB_KAPPA * xyz[low] + np.float32(16.0)) / np.float32(116.0)
    return np.stack((
        116.0 * f[..., 1] - 16.0,
        500.0 * (f[..., 0] - f[..., 1]),
        200.0 * (f[..., 1] - f[..., 2]),
    ), axis=-1)


def _lab_for_selection(rgba: np.ndarray) -> np.ndarray:
    """Lab of ``rgba`` with fully transparent pixels pinned to the zero colour.

    Transparent pixels often keep stale RGB; they must read as one colour so a
    click on empty canvas takes the whole empty area instead of colour patches.
    """
    lab = rgb_to_lab(rgba[..., :3])
    transparent = rgba[..., 3] == 0
    if transparent.any():
        lab[transparent] = 0.0
    return lab


def _distance_sq(lab: np.ndarray, reference: np.ndarray, alpha: np.ndarray, reference_alpha: np.float32) -> np.ndarray:
    """Squared perceptual distance to ``reference``; alpha joins at the tolerance scale."""
    delta = lab - reference
    dist2 = np.einsum("...c,...c->...", delta, delta)
    alpha_delta = alpha.astype(np.float32)
    alpha_delta -= reference_alpha
    alpha_delta *= np.float32(LAB_TOLERANCE_SCALE)
    dist2 += alpha_delta * alpha_delta
    return dist2


def _visible(pixels: np.ndarray) -> np.ndarray:
    """``pixels`` as int16 with fully transparent colour dropped: every alpha-0 pixel is (0, 0, 0, 0)."""
    values = pixels.astype(np.int16)
    values[values[..., 3] == 0] = 0
    return values


def _compute_reference_color(
    rgba: np.ndarray,
    seed_x: int,
    seed_y: int,
    sample_size: int,
) -> np.ndarray:
    """Compute rounded average RGBA reference colour over a clipped box around the seed."""
    radius = (sample_size - 1) // 2
    if radius == 0:
        return _visible(rgba[seed_y, seed_x])

    height, width = rgba.shape[:2]
    y_min = max(0, seed_y - radius)
    y_max = min(height, seed_y + radius + 1)
    x_min = max(0, seed_x - radius)
    x_max = min(width, seed_x + radius + 1)

    box = _visible(rgba[y_min:y_max, x_min:x_max])
    avg = np.mean(box, axis=(0, 1))
    return np.rint(avg).astype(np.int16)


def _within_tolerance(pixels: np.ndarray, reference: np.ndarray, tolerance: int) -> np.ndarray:
    """Pixels whose Chebyshev distance to ``reference`` is within ``tolerance``.

    Each channel is an interval test on the uint8 data, so no widened copy of
    the image or per-pixel distance map is ever built.
    """
    allowed: np.ndarray | None = None
    for channel in range(pixels.shape[2]):
        value = int(reference[channel])
        low, high = max(0, value - tolerance), min(255, value + tolerance)
        if low == 0 and high == 255:
            continue
        values = pixels[..., channel]
        if low == 0:
            hit = values <= high
        elif high == 255:
            hit = values >= low
        else:
            hit = (values >= low) & (values <= high)
        if allowed is None:
            allowed = hit
        else:
            allowed &= hit
    if allowed is None:
        return np.ones(pixels.shape[:2], dtype=bool)
    return allowed


def _component_roots(count: int, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Root (smallest member) of each node's connected component over edges ``u``-``v``.

    Vectorized union-find: every round hooks each root to its smallest
    neighbouring root, then fully compresses the forest. Each component either
    hooks or receives a hook, so the number of components with a remaining
    cross edge at least halves per round, and the loop always converges; a
    fixed round cap would leave long or noisy regions split into fragments.
    """
    parent = np.arange(count, dtype=np.int64)
    while u.size:
        ru, rv = parent[u], parent[v]
        cross = ru != rv
        if not cross.any():
            break
        u, v, ru, rv = u[cross], v[cross], ru[cross], rv[cross]
        np.minimum.at(parent, np.maximum(ru, rv), np.minimum(ru, rv))
        while True:
            grand = parent[parent]
            if np.array_equal(grand, parent):
                break
            parent = grand
    return parent


def _select_contiguous_runs(
    allowed: np.ndarray,
    seed_x: int,
    seed_y: int,
) -> np.ndarray:
    """Extract horizontal runs, link adjacent 4-connected overlaps, and return selected mask."""
    height, width = allowed.shape

    padded = np.zeros((height, width + 2), dtype=np.int8)
    padded[:, 1:-1] = allowed
    diff = np.diff(padded, axis=1)
    # Transitions alternate start/end within each row, so one scan yields both.
    edge_r, edge_c = np.nonzero(diff)
    runs_r, runs_sc = edge_r[0::2], edge_c[0::2]
    runs_ec = edge_c[1::2]

    num_runs = len(runs_r)
    if num_runs == 0:
        return np.zeros((height, width), dtype=bool)

    # Locate the run containing the seed pixel
    seed_key = seed_y * (width + 2) + seed_x
    start_keys = runs_r * (width + 2) + runs_sc
    candidate_idx = np.searchsorted(start_keys, seed_key, side="right") - 1
    if (
        candidate_idx < 0
        or runs_r[candidate_idx] != seed_y
        or not (runs_sc[candidate_idx] <= seed_x < runs_ec[candidate_idx])
    ):
        return np.zeros((height, width), dtype=bool)

    if num_runs == 1:
        selected_runs = np.array([0], dtype=np.int64)
    else:
        # Build adjacency edges between consecutive rows
        m = width + 2
        end_keys = runs_r * m + runs_ec
        target_starts = (runs_r + 1) * m + (runs_ec - 1)
        target_ends = (runs_r + 1) * m + runs_sc

        right_indices = np.searchsorted(start_keys, target_starts, side="right")
        left_indices = np.searchsorted(end_keys, target_ends, side="right")

        valid_i = np.nonzero((runs_r < height - 1) & (right_indices > left_indices))[0]
        if len(valid_i) > 0:
            counts = right_indices[valid_i] - left_indices[valid_i]
            u = np.repeat(valid_i, counts)
            offsets = np.arange(len(u), dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
            v = np.repeat(left_indices[valid_i], counts) + offsets

            labels = _component_roots(num_runs, u, v)
            seed_label = labels[candidate_idx]
            selected_runs = np.nonzero(labels == seed_label)[0]
        else:
            selected_runs = np.array([candidate_idx], dtype=np.int64)

    # Rasterize selected runs into boolean mask. Runs in a row are separated
    # by gaps, so no start shares a cell with an end and int8 suffices.
    stride = width + 1
    edges = np.zeros(height * stride, dtype=np.int8)
    rows = runs_r[selected_runs] * stride
    edges[rows + runs_sc[selected_runs]] = 1
    edges[rows + runs_ec[selected_runs]] = -1
    return np.cumsum(edges.reshape(height, stride), axis=1, dtype=np.int8)[:, :width] > 0


def select_color_region(
    rgba: np.ndarray,
    point: tuple[float, float],
    settings: WandSettings,
) -> np.ndarray:
    """Select a colour region in uint8 HxW mask 0..255.

    point is normalized (u, v) top-down, clamped to image bounds.
    """
    if (
        not isinstance(rgba, np.ndarray)
        or rgba.dtype != np.uint8
        or rgba.ndim != 3
        or rgba.shape[2] != 4
    ):
        raise ValueError("rgba must be a uint8 array with shape (H, W, 4)")
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        raise ValueError("point must be a 2-tuple of normalized coordinates")
    if not isinstance(settings, WandSettings):
        raise ValueError("settings must be a WandSettings instance")

    return _select_from_lab(rgba, _lab_for_selection(rgba), point, settings)


def _select_from_lab(
    rgba: np.ndarray,
    lab: np.ndarray,
    point: tuple[float, float],
    settings: WandSettings,
) -> np.ndarray:
    """Selection over a prepared Lab image (``_lab_for_selection`` of ``rgba``)."""
    height, width = rgba.shape[:2]
    x = min(width - 1, max(0, int(point[0] * width)))
    y = min(height - 1, max(0, int(point[1] * height)))

    ref_color = _compute_reference_color(rgba, x, y, settings.sample_size)
    reference = rgb_to_lab(np.asarray(ref_color[:3], dtype=np.uint8).reshape(1, 1, 3))[0, 0]
    reference_alpha = np.float32(ref_color[3])

    threshold = settings.tolerance * LAB_TOLERANCE_SCALE
    gate_squared = threshold * threshold + _DISTANCE_EPSILON

    dist2 = _distance_sq(lab, reference, rgba[..., 3], reference_alpha)

    # The averaged reference of a noisy sample can drift away from the clicked
    # pixel; selecting from there would grow a region the user did not point at.
    if float(dist2[y, x]) > gate_squared:
        return np.zeros((height, width), dtype=np.uint8)

    allowed = dist2 <= gate_squared
    if settings.contiguous:
        selected = _select_contiguous_runs(allowed, x, y)
    else:
        selected = allowed

    if not settings.anti_alias or threshold <= 0.0:
        return selected.view(np.uint8) * np.uint8(255)

    # Coverage falls linearly from 1 at (threshold - width) to 0 at the
    # threshold; the width is capped by the threshold so the seed colour always
    # reaches full coverage.
    ramp_width = min(ANTI_ALIAS_WIDTH, threshold)
    coverage = np.clip((threshold - np.sqrt(dist2)) / ramp_width, 0.0, 1.0)
    out = np.rint(coverage * 255.0).astype(np.uint8)
    out[~selected] = 0
    return out


def connected_selection(
    rgba: np.ndarray,
    point: tuple[float, float],
    tolerance: int,
) -> np.ndarray:
    """Backward-compatible wrapper: keep today's exact contract.

    Transparent seed (alpha==0) returns an all-zero mask, transparent pixels are
    never selected, 4-connected, binary 0/255, single-pixel sample, RGB-only distance.
    Implemented with the new vectorized engine.
    """
    if (
        not isinstance(rgba, np.ndarray)
        or rgba.dtype != np.uint8
        or rgba.ndim != 3
        or rgba.shape[2] != 4
    ):
        raise ValueError("rgba must be a uint8 array with shape (H, W, 4)")
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        raise ValueError("point must be a 2-tuple of normalized coordinates")

    height, width = rgba.shape[:2]
    x = min(width - 1, max(0, int(point[0] * width)))
    y = min(height - 1, max(0, int(point[1] * height)))

    if rgba[y, x, 3] == 0:
        return np.zeros((height, width), dtype=np.uint8)

    tol = max(0, min(255, int(tolerance)))
    # RGB-only distance; transparent pixels never join.
    allowed = _within_tolerance(rgba[..., :3], rgba[y, x, :3], tol)
    allowed &= rgba[..., 3] > 0

    if not allowed[y, x]:
        return np.zeros((height, width), dtype=np.uint8)

    selected = _select_contiguous_runs(allowed, x, y)
    return selected.view(np.uint8) * np.uint8(255)


class MagicWand:
    def __init__(self) -> None:
        self._future: Future[np.ndarray] | None = None
        self._cache_key: tuple[str, int, int] | None = None
        self._pixels: np.ndarray | None = None
        self._lab: np.ndarray | None = None

    @property
    def busy(self) -> bool:
        return self._future is not None

    def reset(self) -> None:
        if self._future is not None:
            self._future.cancel()
        self._future = None

    def request(
        self,
        path: str,
        point: tuple[float, float],
        settings: WandSettings,
    ) -> bool:
        if self._future is not None:
            return False
        if not isinstance(settings, WandSettings):
            raise ValueError("settings must be a WandSettings instance")
        self._future = _WORKER.submit(self._select, path, point, settings)
        return True

    def take_result(self) -> np.ndarray | None:
        future = self._future
        if future is None or not future.done():
            return None
        self._future = None
        return future.result()

    def _select(
        self,
        path: str,
        point: tuple[float, float],
        settings: WandSettings,
    ) -> np.ndarray:
        stat = Path(path).stat()
        key = (path, stat.st_mtime_ns, stat.st_size)
        if key != self._cache_key or self._pixels is None or self._lab is None:
            pixels = ImageProcessor._load_rgba_array(path)
            if pixels is None:
                raise ValueError("Source image is unavailable")
            self._pixels = downsample_rgba_for_selection(pixels, MAX_SELECTION_EDGE)
            self._lab = _lab_for_selection(self._pixels)
            self._cache_key = key
        return _select_from_lab(self._pixels, self._lab, point, settings)
