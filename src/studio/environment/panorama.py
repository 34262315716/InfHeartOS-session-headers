"""Equirectangular panorama math for seamless panoramic environments (pure numpy).

Images are float32 ``(height, width, 3)`` arrays. Display-referred images hold
sRGB values in ``[0, 1]``.

The wrap seam is repaired by rolling the panorama half a turn so the seam sits
in the middle, regenerating a square crop around it with image-to-image, and
blending that crop back with a multi-band (Laplacian) blend that only takes the
centre of the repair, so the crop's own borders never show.
"""
from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

FloatImage = NDArray[np.float32]

_BINOMIAL = np.array((1.0, 4.0, 6.0, 4.0, 1.0), dtype=np.float32) / 16.0
# Repair crop columns (as a fraction of the crop width) taken fully / faded out.
_REPAIR_CORE = 0.25
_REPAIR_FEATHER = 0.45
# Latitude where pole smoothing begins; the cutoff reaches DC at the pole.
_POLE_START_DEGREES = 60.0
# Width of the strip blanked over the seam for AI repair, as a fraction of the crop; inside the repair core.
_SEAM_GAP = 0.16
_GAP_GREY = 0.5


def roll_half(image: FloatImage) -> FloatImage:
    """Rotate the panorama by 180 degrees of longitude; its own inverse for even widths."""
    return np.roll(image, image.shape[1] // 2, axis=1)


def unroll_half(image: FloatImage) -> FloatImage:
    return np.roll(image, -(image.shape[1] // 2), axis=1)


def wrap_pad(image: FloatImage, columns: int) -> FloatImage:
    """Extend both sides with the columns that wrap around, so filters see the far edge."""
    return np.ascontiguousarray(np.concatenate((image[:, -columns:], image, image[:, :columns]), axis=1))


def crop_wrap_pad(image: FloatImage, columns: int) -> FloatImage:
    return np.ascontiguousarray(image[:, columns:image.shape[1] - columns])


def seam_crop_box(width: int, height: int) -> tuple[int, int]:
    """Left column and size of the square crop centred on the rolled seam."""
    size = min(width, height)
    return width // 2 - size // 2, size


def seam_crop(image: FloatImage) -> FloatImage:
    """Square region of the half-rolled panorama with the wrap seam at its centre."""
    height, width = image.shape[:2]
    left, size = seam_crop_box(width, height)
    return np.ascontiguousarray(roll_half(image)[:size, left:left + size])


def seam_gap_box(size: int) -> tuple[int, int]:
    """First column and width of the blank strip over the seam in a ``size`` crop."""
    gap = max(2, round(size * _SEAM_GAP))
    return size // 2 - gap // 2, gap


def blank_seam(crop: FloatImage) -> FloatImage:
    """The seam crop with a flat grey strip over the seam, so a model must repaint it rather than copy it."""
    left, gap = seam_gap_box(crop.shape[1])
    blanked = crop.copy()
    blanked[:, left:left + gap] = _GAP_GREY
    return blanked


def seam_gap_filled(repaired: FloatImage, *, tolerance: float = 0.02) -> bool:
    """False when the model left the grey strip (or most of it) flat instead of painting it in."""
    left, gap = seam_gap_box(repaired.shape[1])
    strip = repaired[:, left + gap // 4:left + gap - gap // 4]
    flat = np.all(np.abs(strip - _GAP_GREY) < tolerance, axis=2)
    return float(flat.mean()) < 0.5


def _resample_taps(source: int, target: int) -> tuple[NDArray[np.intp], NDArray[np.float32]]:
    """Row-normalised triangle filter that antialiases when shrinking: for each target sample, the source samples
    it reads and their weights (zero past either end)."""
    scale = source / target
    support = max(1.0, scale)
    centres = (np.arange(target, dtype=np.float64) + 0.5) * scale - 0.5
    # Every source sample with a non-zero weight lies strictly within ``support`` of the centre.
    positions = np.floor(centres - support).astype(np.intp)[:, None] + 1 + np.arange(int(math.ceil(2.0 * support)) + 1)
    weights = np.clip(1.0 - np.abs(positions - centres[:, None]) / support, 0.0, None)
    weights[(positions < 0) | (positions >= source)] = 0.0
    totals = weights.sum(axis=1, keepdims=True)
    weights /= np.where(totals > 0.0, totals, 1.0)
    return np.clip(positions, 0, source - 1), weights.astype(np.float32)


def _resample_rows(image: FloatImage, target: int) -> FloatImage:
    """Resample along the first axis, one filter tap at a time.

    Blender's bundled numpy has no optimised BLAS, so the dense matrix product this replaces took over twenty
    seconds for one 2K image there.
    """
    positions, weights = _resample_taps(image.shape[0], target)
    shape = (target,) + (1,) * (image.ndim - 1)
    result = np.zeros((target,) + image.shape[1:], dtype=np.float32)
    for tap in range(positions.shape[1]):
        result += weights[:, tap].reshape(shape) * image[positions[:, tap]]
    return result


def resize(image: FloatImage, width: int, height: int) -> FloatImage:
    if image.shape[0] == height and image.shape[1] == width:
        return image.astype(np.float32, copy=False)
    source = image.astype(np.float32, copy=False)
    vertical = source if source.shape[0] == height else _resample_rows(source, height)
    if vertical.shape[1] == width:
        return np.ascontiguousarray(vertical)
    return np.ascontiguousarray(np.moveaxis(_resample_rows(np.moveaxis(vertical, 1, 0), width), 0, 1))


def _blur(image: NDArray[np.float32]) -> NDArray[np.float32]:
    padded = np.pad(image, ((2, 2), (2, 2)) + ((0, 0),) * (image.ndim - 2), mode="reflect")
    rows = sum(_BINOMIAL[i] * padded[i:i + image.shape[0]] for i in range(5))
    return sum(_BINOMIAL[i] * rows[:, i:i + image.shape[1]] for i in range(5))


def _downsample(image: NDArray[np.float32]) -> NDArray[np.float32]:
    return _blur(image)[::2, ::2]


def _upsample(image: NDArray[np.float32], shape: tuple[int, int]) -> NDArray[np.float32]:
    expanded = np.zeros((shape[0], shape[1]) + image.shape[2:], dtype=np.float32)
    expanded[::2, ::2] = image[:(shape[0] + 1) // 2, :(shape[1] + 1) // 2]
    return _blur(expanded) * 4.0


def laplacian_blend(base: FloatImage, overlay: FloatImage, mask: NDArray[np.float32], *, levels: int = 6) -> FloatImage:
    """Blend ``overlay`` into ``base`` where ``mask`` is 1, band by band."""
    levels = max(1, min(levels, int(math.log2(max(2, min(base.shape[:2])))) - 2))
    gaussian_base, gaussian_overlay, gaussian_mask = [base], [overlay], [mask[..., None]]
    for _ in range(levels):
        gaussian_base.append(_downsample(gaussian_base[-1]))
        gaussian_overlay.append(_downsample(gaussian_overlay[-1]))
        gaussian_mask.append(_downsample(gaussian_mask[-1]))
    result = gaussian_base[-1] + gaussian_mask[-1] * (gaussian_overlay[-1] - gaussian_base[-1])
    for level in range(levels - 1, -1, -1):
        shape = gaussian_base[level].shape[:2]
        band_base = gaussian_base[level] - _upsample(gaussian_base[level + 1], shape)
        band_overlay = gaussian_overlay[level] - _upsample(gaussian_overlay[level + 1], shape)
        weight = gaussian_mask[level]
        result = _upsample(result, shape) + band_base + weight * (band_overlay - band_base)
    return result.astype(np.float32)


def repair_mask(size: int) -> NDArray[np.float32]:
    """Column weights for a repair crop: full in the core, cosine fade to zero before the edges."""
    offset = np.abs(np.arange(size, dtype=np.float32) + 0.5 - size / 2.0) / size
    ramp = np.clip((offset - _REPAIR_CORE) / (_REPAIR_FEATHER - _REPAIR_CORE), 0.0, 1.0)
    return (0.5 + 0.5 * np.cos(ramp * math.pi)).astype(np.float32)


def merge_seam_repair(image: FloatImage, repaired: FloatImage) -> FloatImage:
    """Blend a regenerated :func:`seam_crop` (any resolution) back into the panorama."""
    height, width = image.shape[:2]
    left, size = seam_crop_box(width, height)
    rolled = roll_half(image)
    region = rolled[:size, left:left + size]
    overlay = resize(repaired, size, size)
    mask = np.broadcast_to(repair_mask(size)[None, :], (size, size))
    rolled = rolled.copy()
    rolled[:size, left:left + size] = laplacian_blend(region, overlay, np.ascontiguousarray(mask))
    return np.clip(unroll_half(rolled), 0.0, 1.0)


def wrap_blend_mask(width: int, band: int) -> NDArray[np.float32]:
    """Column weights for :func:`blend_wrap`: 0 left of the centre, 1 right of it, smoothstep across ``band``."""
    position = (np.arange(width, dtype=np.float32) + 0.5 - width / 2.0) / max(band, 1) + 0.5
    t = np.clip(position, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _box_columns(image: NDArray[np.float32], radius: int) -> NDArray[np.float32]:
    """Twice box-blurred along columns; odd reflection at the ends keeps the slope there."""
    for _ in range(2):
        padded = np.pad(image, ((0, 0), (radius + 1, radius)) + ((0, 0),) * (image.ndim - 2),
                        mode="reflect", reflect_type="odd")
        summed = np.cumsum(padded, axis=1, dtype=np.float64)
        image = ((summed[:, 2 * radius + 1:] - summed[:, :-2 * radius - 1]) / (2 * radius + 1)).astype(np.float32)
    return image


def _continue_past_edge(block: FloatImage) -> FloatImage:
    """Content for the columns beyond ``block``'s first column, nearest first.

    Detail is mirrored, so a thin feature on the edge column does not flood the
    extension. The smooth part (light, sky gradients) is point-reflected instead,
    which carries its slope across the edge rather than folding it into a visible
    ridge, then eases to the edge value so the trend is not extrapolated far.
    """
    reach = block.shape[1]
    smooth = _box_columns(block, max(1, reach // 8))
    edge = smooth[:, :1]
    decay = (0.5 + 0.5 * np.cos(np.arange(reach, dtype=np.float32) / reach * math.pi))[None, :, None]
    return (block - smooth) + edge + (edge - smooth) * decay


def blend_wrap(image: FloatImage, *, reach_fraction: float = 0.25, band_fraction: float = 1.0 / 24.0) -> FloatImage:
    """Join the two edges of a panorama whose content does not wrap.

    The half-rolled panorama has the wrap in its centre. Each side is mirrored
    across it, so both continue smoothly past the seam, and the two are blended
    band by band: low frequencies (colour, light, horizon) fade over up to
    ``reach_fraction`` of the width per side, detail only over ``band_fraction``.
    Columns further than ``reach_fraction`` from the wrap are returned unchanged.
    """
    height, width = image.shape[:2]
    reach = max(2, min(width // 2, round(width * reach_fraction)))
    rolled = roll_half(image)
    centre = width // 2
    left = rolled[:, centre - reach:centre]
    right = rolled[:, centre:centre + reach]
    extended_left = np.concatenate((left, _continue_past_edge(left[:, ::-1])), axis=1)
    extended_right = np.concatenate((_continue_past_edge(right)[:, ::-1], right), axis=1)
    band = max(2, round(width * band_fraction))
    mask = np.ascontiguousarray(np.broadcast_to(wrap_blend_mask(2 * reach, band)[None, :], (height, 2 * reach)))
    levels = max(1, int(math.log2(max(2, reach // 4))))
    blended = laplacian_blend(extended_left, extended_right, mask, levels=levels)
    rolled = rolled.copy()
    rolled[:, centre - reach:centre + reach] = blended
    return np.clip(unroll_half(rolled), 0.0, 1.0)


def closest_aspect(options: tuple[str, ...], target: float = 2.0) -> str:
    """The ``"w:h"`` option nearest ``target`` width over height in log scale; ``""`` when none is numeric."""
    best, best_distance = "", math.inf
    for option in options:
        parts = option.split(":")
        if len(parts) != 2:
            continue
        try:
            ratio = float(parts[0]) / float(parts[1])
        except (ValueError, ZeroDivisionError):
            continue
        if ratio <= 0.0:
            continue
        distance = abs(math.log(ratio / target))
        if distance < best_distance:
            best, best_distance = option, distance
    return best


def to_panorama_frame(image: FloatImage) -> FloatImage:
    """Resample to the 2:1 equirectangular frame, keeping the height."""
    height = image.shape[0]
    return resize(image, 2 * height, height)


def _smooth_rows(values: NDArray[np.float32], radius: int) -> NDArray[np.float32]:
    """Box-smooth per-row values down the image (twice, roughly Gaussian)."""
    kernel = np.ones(2 * radius + 1, dtype=np.float32) / (2 * radius + 1)
    for _ in range(2):
        padded = np.pad(values, ((radius, radius), (0, 0)), mode="edge")
        values = np.stack([np.convolve(padded[:, channel], kernel, mode="valid") for channel in range(values.shape[1])], axis=1)
    return values.astype(np.float32)


def dissolve_wrap_step(image: FloatImage, *, width_fraction: float = 1.0 / 48.0, row_radius: int = 2) -> FloatImage:
    """Remove the colour step left across the wrap by spreading it over nearby columns.

    The step is measured per row against the neighbouring column steps, so real
    edges crossing the wrap survive, and cancelled with opposite ramps that fade
    out ``width_fraction`` of the width away on each side.
    """
    width = image.shape[1]
    span = max(2, min(width // 4, round(width * width_fraction)))
    left, right = image[:, 0].astype(np.float32), image[:, -1].astype(np.float32)
    expected = 0.5 * ((image[:, 1] - left) + (right - image[:, -2]))
    excess = _smooth_rows((left - right) - expected, row_radius)
    fade = (0.5 + 0.5 * np.cos(np.arange(span, dtype=np.float32) / span * math.pi))[None, :, None]
    result = image.astype(np.float32, copy=True)
    result[:, :span] -= 0.5 * excess[:, None, :] * fade
    result[:, width - span:] += 0.5 * excess[:, None, :] * fade[:, ::-1]
    return np.clip(result, 0.0, 1.0)


def seam_error(image: FloatImage, *, neighbours: int = 8) -> float:
    """Wrap discontinuity relative to the column steps right next to it.

    About 1 means the wrap reads like any neighbouring column step; a visible
    seam is two or more times larger.
    """
    wrap = float(np.abs(image[:, 0] - image[:, -1]).mean())
    near = np.concatenate((image[:, -neighbours:], image[:, :neighbours]), axis=1)
    steps = np.abs(np.diff(near, axis=1))
    steps[:, neighbours - 1] = np.nan
    return wrap / max(float(np.nanmean(steps)), 1e-6)


def soften_poles(image: FloatImage, *, start_degrees: float = _POLE_START_DEGREES) -> FloatImage:
    """Low-pass rows near the poles to the detail their shrinking circumference can hold.

    Rows above ``start_degrees`` latitude keep frequencies below
    ``(width / 2) * cos(lat) / cos(start)``, so filtering starts at nothing and
    collapses the pole rows to one colour, removing the pinch.
    """
    height, width = image.shape[:2]
    latitude = (0.5 - (np.arange(height) + 0.5) / height) * math.pi
    start = math.radians(start_degrees)
    rows = np.nonzero(np.abs(latitude) > start)[0]
    if not rows.size:
        return image
    nyquist = width / 2.0
    cutoff = nyquist * np.cos(latitude[rows]) / math.cos(start)
    frequencies = np.fft.rfftfreq(width, 1.0 / width)
    ratio = frequencies[None, :] / np.maximum(cutoff[:, None], 1e-6)
    # Smooth roll-off from 0.5x to 1x cutoff avoids ringing at the polar band.
    gain = np.clip((1.0 - ratio) / 0.5, 0.0, 1.0)
    gain = gain * gain * (3.0 - 2.0 * gain)
    gain[:, 0] = 1.0
    spectrum = np.fft.rfft(image[rows].astype(np.float64), axis=1)
    result = image.copy()
    result[rows] = np.fft.irfft(spectrum * gain[:, :, None], n=width, axis=1).astype(np.float32)
    return result
