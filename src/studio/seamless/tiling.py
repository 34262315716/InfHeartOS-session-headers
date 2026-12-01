"""Tileable texture math (pure numpy): closing both wrap seams, AI cross repair and PBR maps.

Images are float32 ``(height, width, channels)`` arrays of display-referred
values in ``[0, 1]``. A texture tiles when it wraps on both axes like a torus,
so every filter here is circular: rolls and FFT convolutions never see a border.
"""
from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from ..environment import panorama

FloatImage = NDArray[np.float32]

# Width of each blanked seam strip for AI repair, as a fraction of the side; inside the repair core.
_SEAM_GAP = 0.12
_GAP_GREY = 0.5
# Repair weights by distance from a seam line, as a fraction of the side: full in the core, cosine fade after.
_REPAIR_CORE = 0.09
_REPAIR_FEATHER = 0.22
_LUMA = np.array((0.2126, 0.7152, 0.0722), dtype=np.float32)
# Every map is tuned on a 1024 px tile; blur radii and slopes scale with the side so a 4K tile looks the same.
_REFERENCE_SIDE = 1024.0
# Relief scales, as Gaussian sigmas in reference pixels, from the finest grain to broad forms, and their weights.
# Broad forms weigh most so the relief reads as shapes rather than as noise.
_HEIGHT_SIGMAS = (0.0, 1.5, 3.0, 6.0, 12.0, 24.0, 48.0)
_HEIGHT_WEIGHTS = (0.4, 0.35, 0.35, 0.5, 0.7, 0.8, 0.7)
# Gap polarity: thin structures up to this radius (reference pixels), measured on a copy at most this side,
# count as light gaps when their light energy exceeds the dark one by this ratio.
_POLARITY_RADIUS = 10.0
_POLARITY_SIDE = 1024
_POLARITY_RATIO = 1.2
# The local average every scale is measured against: removes lighting gradients and colour patches.
_HEIGHT_BASE_SIGMA = 128.0
# Gamma lifting the darks before relief is read, so crevices separate from mid tones.
_HEIGHT_GAMMA = 0.45
# Slope gain of the per-pixel normals, before they are averaged over several scales.
_NORMAL_SLOPE = 20.0
_NORMAL_SIGMAS = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
_NORMAL_WEIGHTS = (0.3, 0.35, 0.5, 0.8, 1.0, 0.95, 0.8)
# Tilt boost after averaging: averaging flattens normals, this restores a readable surface.
_NORMAL_CONTRAST = 1.6
# Ambient occlusion: horizon search directions, distances (reference pixels) and the relief depth it assumes.
_AO_DIRECTIONS = 8
_AO_DISTANCES = (1.0, 2.0, 4.0, 7.0, 12.0, 20.0, 32.0)
_AO_DEPTH = 10.0
_AO_STRENGTH = 1.0
_AO_SMOOTHING = 2.0
# Horizon tracing runs at most at this side; occlusion is smooth enough to be upsampled.
_AO_MAX_SIDE = 2048
# Roughness: dielectric base, how much fine brightness detail polishes it, and the detail blur size.
_ROUGHNESS_BASE = 0.68
_ROUGHNESS_DETAIL = 1.6
_ROUGHNESS_DETAIL_SIGMA = 24.0
# Albedo de-lighting: lighting gradients broader than this are evened out, keeping hue and saturation.
_DELIGHT_SIGMA = 160.0
_DELIGHT_STRENGTH = 0.6


def roll_both(image: FloatImage) -> FloatImage:
    """Move both wrap seams to the centre lines; its own inverse for even sizes."""
    return np.roll(image, (image.shape[0] // 2, image.shape[1] // 2), axis=(0, 1))


def unroll_both(image: FloatImage) -> FloatImage:
    return np.roll(image, (-(image.shape[0] // 2), -(image.shape[1] // 2)), axis=(0, 1))


def _transposed(image: FloatImage) -> FloatImage:
    return np.ascontiguousarray(image.transpose(1, 0, *range(2, image.ndim)))


def close_seams(image: FloatImage) -> FloatImage:
    """Blend the left/right and the top/bottom edges into each other, free and local."""
    horizontal = panorama.dissolve_wrap_step(panorama.blend_wrap(image))
    vertical = panorama.dissolve_wrap_step(panorama.blend_wrap(_transposed(horizontal)))
    return _transposed(vertical)


def wrap_pad(image: FloatImage, pixels: int) -> FloatImage:
    """Extend every side with the pixels that wrap around, so a filter sees the far edges."""
    return np.ascontiguousarray(np.pad(image, ((pixels, pixels), (pixels, pixels), (0, 0)), mode="wrap"))


def crop_pad(image: FloatImage, pixels: int) -> FloatImage:
    return np.ascontiguousarray(image[pixels:image.shape[0] - pixels, pixels:image.shape[1] - pixels])


def to_square(image: FloatImage) -> FloatImage:
    """Resample to a square of the shorter side; models without a 1:1 ratio return near-square images."""
    side = min(image.shape[:2])
    return panorama.resize(image, side, side)


def _gap_box(size: int) -> tuple[int, int]:
    gap = max(2, round(size * _SEAM_GAP))
    return size // 2 - gap // 2, gap


def blank_seams(image: FloatImage) -> FloatImage:
    """The seam-centred texture with a grey cross over both seams, so a model must repaint them."""
    rolled = roll_both(image).copy()
    top, rows = _gap_box(rolled.shape[0])
    left, columns = _gap_box(rolled.shape[1])
    rolled[top:top + rows] = _GAP_GREY
    rolled[:, left:left + columns] = _GAP_GREY
    return rolled


def seams_filled(repaired: FloatImage, *, tolerance: float = 0.02) -> bool:
    """False when the model left (most of) either grey strip flat instead of painting it in."""
    top, rows = _gap_box(repaired.shape[0])
    left, columns = _gap_box(repaired.shape[1])
    strips = (repaired[top + rows // 4:top + rows - rows // 4],
              repaired[:, left + columns // 4:left + columns - columns // 4])
    return all(float(np.all(np.abs(strip - _GAP_GREY) < tolerance, axis=2).mean()) < 0.5 for strip in strips)


def _line_weights(size: int) -> NDArray[np.float32]:
    offset = np.abs(np.arange(size, dtype=np.float32) + 0.5 - size / 2.0) / size
    ramp = np.clip((offset - _REPAIR_CORE) / (_REPAIR_FEATHER - _REPAIR_CORE), 0.0, 1.0)
    return (0.5 + 0.5 * np.cos(ramp * math.pi)).astype(np.float32)


def repair_mask(height: int, width: int) -> NDArray[np.float32]:
    """Union of the two seam-line weights: the repair is taken around the cross only."""
    rows, columns = _line_weights(height)[:, None], _line_weights(width)[None, :]
    return np.ascontiguousarray(1.0 - (1.0 - rows) * (1.0 - columns), dtype=np.float32)


def merge_seam_repair(image: FloatImage, repaired: FloatImage) -> FloatImage:
    """Blend a repainted :func:`blank_seams` image (any resolution) back around the seams."""
    height, width = image.shape[:2]
    rolled = roll_both(image)
    overlay = panorama.resize(repaired, width, height)
    blended = panorama.laplacian_blend(rolled, overlay, repair_mask(height, width))
    return np.clip(unroll_both(blended), 0.0, 1.0)


def _circular_blur(channel: NDArray[np.float32], sigma: float) -> NDArray[np.float32]:
    """Gaussian blur on the torus, through the FFT."""
    if sigma <= 0.0:
        return channel
    height, width = channel.shape
    fy = np.fft.fftfreq(height)[:, None]
    fx = np.fft.rfftfreq(width)[None, :]
    gain = np.exp(-2.0 * (math.pi * sigma) ** 2 * (fx * fx + fy * fy))
    return np.fft.irfft2(np.fft.rfft2(channel.astype(np.float64)) * gain, s=(height, width)).astype(np.float32)


def _normalise(channel: NDArray[np.float32], low: float = 1.0, high: float = 99.0) -> NDArray[np.float32]:
    lo, hi = np.percentile(channel, (low, high))
    return np.clip((channel - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0).astype(np.float32)


def luminance(image: FloatImage) -> NDArray[np.float32]:
    return np.ascontiguousarray(image[..., :3] @ _LUMA, dtype=np.float32)


def _scale(side: int) -> float:
    return side / _REFERENCE_SIDE


def _gain(height: int, width: int, sigma: float) -> NDArray[np.float64]:
    """The FFT response of a circular Gaussian blur of ``sigma`` pixels."""
    fy = np.fft.fftfreq(height)[:, None]
    fx = np.fft.rfftfreq(width)[None, :]
    return np.exp(-2.0 * (math.pi * sigma) ** 2 * (fx * fx + fy * fy))


def _multiscale(channel: NDArray[np.float32], sigmas: tuple[float, ...], weights: tuple[float, ...],
                scale: float, *, base_sigma: float = 0.0) -> NDArray[np.float32]:
    """The weighted mean of ``channel`` blurred at every sigma, minus a broad blur when ``base_sigma`` is set.

    Blurs are linear, so the whole stack is one filter: a single FFT round trip whatever the number of scales.
    """
    height, width = channel.shape
    total = sum(weights)
    response = np.zeros((height, width // 2 + 1))
    for sigma, weight in zip(sigmas, weights):
        response += weight / total * _gain(height, width, sigma * scale)
    if base_sigma > 0.0:
        response -= _gain(height, width, base_sigma * scale)
    spectrum = np.fft.rfft2(channel.astype(np.float64))
    return np.fft.irfft2(spectrum * response, s=(height, width)).astype(np.float32)


def delight(image: FloatImage) -> FloatImage:
    """Even out broad lighting baked into the colour (vignettes, gradients), keeping hue, saturation and detail."""
    rgb = image[..., :3]
    lum = luminance(rgb)
    broad = _circular_blur(lum, _DELIGHT_SIGMA * _scale(min(lum.shape)))
    gain = (float(lum.mean()) + 1e-4) / (np.maximum(broad, 0.0) + 1e-4)
    gain = np.clip(gain, 0.5, 2.0) ** _DELIGHT_STRENGTH
    return np.clip(rgb * gain[..., None], 0.0, 1.0).astype(np.float32)


def _box_extreme(channel: NDArray[np.float32], radius: int, pick: np.ufunc) -> NDArray[np.float32]:
    """Minimum or maximum over a square of ``radius`` around every pixel, wrapping, one axis at a time."""
    for axis in (0, 1):
        source = channel
        channel = channel.copy()
        for shift in range(1, radius + 1):
            pick(channel, np.roll(source, shift, axis=axis), out=channel)
            pick(channel, np.roll(source, -shift, axis=axis), out=channel)
    return channel


def light_gaps(lum: NDArray[np.float32]) -> bool:
    """Whether thin lines brighter than their surroundings (mortar, grout) outweigh thin darker ones (cracks).

    Thin lines between broad shapes are the gaps between them, so when they are light the usual
    "light is high" reading puts the gaps on top and the relief has to be flipped.
    """
    side = min(lum.shape)
    work = lum if side <= _POLARITY_SIDE else panorama.resize(
        lum[..., None], round(lum.shape[1] * _POLARITY_SIDE / side), round(lum.shape[0] * _POLARITY_SIDE / side))[..., 0]
    radius = max(1, round(_POLARITY_RADIUS * min(work.shape) / _REFERENCE_SIDE))
    opened = _box_extreme(_box_extreme(work, radius, np.minimum), radius, np.maximum)
    closed = _box_extreme(_box_extreme(work, radius, np.maximum), radius, np.minimum)
    bright = float((work - opened).mean())
    dark = float((closed - work).mean())
    return bright > _POLARITY_RATIO * max(dark, 1e-6)


def height_map(image: FloatImage) -> NDArray[np.float32]:
    """Relief from the colour: brightness at several scales against its broad average, broad forms weighing most."""
    lum = np.clip(luminance(image), 0.0, 1.0)
    if light_gaps(lum):
        lum = 1.0 - lum
    lum = lum ** _HEIGHT_GAMMA
    relief = _multiscale(lum, _HEIGHT_SIGMAS, _HEIGHT_WEIGHTS, _scale(min(lum.shape)),
                         base_sigma=_HEIGHT_BASE_SIGMA)
    return _normalise(relief, 0.5, 99.5)


def _slopes(height: NDArray[np.float32]) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Height change per pixel along texture u and v (central differences that wrap)."""
    du = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5
    # Image rows run downwards while texture v runs upwards.
    dv = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) * 0.5
    return du, dv


def normal_map(height: NDArray[np.float32]) -> FloatImage:
    """Tangent-space normals (OpenGL, green up, as Blender's Normal Map node reads) encoded in ``[0, 1]``.

    Steep per-pixel normals are averaged over several scales, so the surface keeps its fine grain and its broad
    forms without pixel noise, then their tilt is boosted back.
    """
    scale = _scale(min(height.shape))
    du, dv = _slopes(height)
    slope = _NORMAL_SLOPE * scale
    pixel = np.stack((-du * slope, -dv * slope, np.ones_like(height)), axis=2)
    pixel /= np.linalg.norm(pixel, axis=2, keepdims=True)
    x = _multiscale(pixel[..., 0], _NORMAL_SIGMAS, _NORMAL_WEIGHTS, scale) * _NORMAL_CONTRAST
    y = _multiscale(pixel[..., 1], _NORMAL_SIGMAS, _NORMAL_WEIGHTS, scale) * _NORMAL_CONTRAST
    # A normal cannot tip past horizontal: keep z above a floor before normalising.
    z = np.sqrt(np.clip(1.0 - x * x - y * y, 0.04, 1.0))
    normals = np.stack((x, y, z), axis=2)
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    return (normals * 0.5 + 0.5).astype(np.float32)


def occlusion_map(height: NDArray[np.float32]) -> NDArray[np.float32]:
    """Ambient occlusion traced over the relief: how much of the sky each point's surroundings hide."""
    side = min(height.shape)
    work = height
    if side > _AO_MAX_SIDE:
        rows, columns = (round(size * _AO_MAX_SIDE / side) for size in height.shape)
        work = panorama.resize(height[..., None], columns, rows)[..., 0]
    scale = _scale(min(work.shape))
    # Pixel grain would cast false horizons everywhere (grass, sand); trace over the relief's forms.
    depth = _circular_blur(work.astype(np.float32), _AO_SMOOTHING * scale) * _AO_DEPTH * scale
    hidden = np.zeros_like(depth)
    for index in range(_AO_DIRECTIONS):
        angle = 2.0 * math.pi * index / _AO_DIRECTIONS
        horizon = np.zeros_like(depth)
        for distance in _AO_DISTANCES:
            reach = distance * scale
            dy, dx = round(-math.sin(angle) * reach), round(math.cos(angle) * reach)
            if dx == 0 and dy == 0:
                continue
            rise = (np.roll(depth, (-dy, -dx), axis=(0, 1)) - depth) / math.hypot(dx, dy)
            np.maximum(horizon, rise, out=horizon)
        # Sine of the horizon elevation: the share of this direction's sky that is blocked.
        hidden += horizon / np.sqrt(1.0 + horizon * horizon)
    occlusion = np.clip(1.0 - _AO_STRENGTH * hidden / _AO_DIRECTIONS, 0.0, 1.0).astype(np.float32)
    if work is not height:
        occlusion = panorama.resize(occlusion[..., None], height.shape[1], height.shape[0])[..., 0]
    return np.clip(occlusion, 0.0, 1.0).astype(np.float32)


def roughness_map(image: FloatImage, height: NDArray[np.float32]) -> NDArray[np.float32]:
    """A dielectric base, polished where fine detail is brighter than its surroundings and dulled in recesses."""
    lum = luminance(image)
    detail = lum - _circular_blur(lum, _ROUGHNESS_DETAIL_SIGMA * _scale(min(lum.shape)))
    spread = max(float(np.std(detail)), 1e-4)
    # Detail measured against its own spread, so a low-contrast texture still gets a visible gloss pattern.
    polish = np.clip(detail / (3.0 * spread), -1.0, 1.0) * 0.12 * _ROUGHNESS_DETAIL
    broad = (0.5 - _normalise(lum)) * 0.12
    recess = (0.5 - height) * 0.16
    return np.clip(_ROUGHNESS_BASE - polish + broad + recess, 0.25, 0.98).astype(np.float32)


def _sample(image: NDArray[np.float32], u: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float32]:
    """Bilinear lookup with wrapping; ``v`` runs upwards like texture coordinates."""
    rows, columns = image.shape[:2]
    x = u * columns - 0.5
    y = (1.0 - v) * rows - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    x0, y0 = x0.astype(np.int64) % columns, y0.astype(np.int64) % rows
    x1, y1 = (x0 + 1) % columns, (y0 + 1) % rows
    top = image[y0, x0] * (1.0 - fx) + image[y0, x1] * fx
    bottom = image[y1, x0] * (1.0 - fx) + image[y1, x1] * fx
    return (top * (1.0 - fy) + bottom * fy).astype(np.float32)


def _unit(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-9)


_BALL_NORMAL_STRENGTH = 0.5


def material_ball(base: FloatImage, normals: FloatImage, roughness: NDArray[np.float32],
                  occlusion: NDArray[np.float32], *, size: int = 512, repeat: float = 2.0) -> FloatImage:
    """A lit sphere wearing the maps, RGBA on a transparent background, like a material swatch."""
    render = size * 2
    coords = (np.arange(render, dtype=np.float64) + 0.5) / render * 2.0 - 1.0
    x, y = np.meshgrid(coords * 1.04, -coords * 1.04)
    r2 = x * x + y * y
    inside = r2 < 1.0
    z = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    n = np.stack((x, y, z), axis=-1)
    theta = np.arctan2(x, z)
    phi = np.arcsin(np.clip(y, -1.0, 1.0))
    u = (theta / (2.0 * math.pi) + 0.5) * repeat
    v = (phi / math.pi + 0.5) * repeat * 0.5
    tangent = _unit(np.stack((np.cos(theta), np.zeros_like(theta), -np.sin(theta)), axis=-1))
    bitangent = np.cross(n, tangent)
    albedo = _sample(base[..., :3], u, v).astype(np.float64) ** 2.2
    tangent_normal = _sample(normals, u, v).astype(np.float64) * 2.0 - 1.0
    rough = _sample(roughness[..., None], u, v)[..., 0].astype(np.float64)
    ao = _sample(occlusion[..., None], u, v)[..., 0].astype(np.float64)
    # Half-strength normals: the full map reads as blotches at swatch size.
    bumped = tangent * tangent_normal[..., :1] + bitangent * tangent_normal[..., 1:2] + n * tangent_normal[..., 2:3]
    shading = _unit(n + (bumped - n) * _BALL_NORMAL_STRENGTH)
    view = np.array((0.0, 0.0, 1.0))
    # Lighting sums to about 1 where the sphere faces the viewer, so the albedo keeps its own brightness and
    # saturation; nothing grey is added on top of it.
    irradiance = 0.30 + 0.12 * shading[..., 1:2]
    highlight = np.zeros_like(albedo)
    for direction, strength in (((-0.55, 0.65, 0.75), 1.15), ((0.8, -0.1, 0.45), 0.3)):
        light = _unit(np.array(direction))
        ndl = np.clip(shading @ light, 0.0, None)[..., None]
        irradiance = irradiance + strength * ndl
        half = _unit(light + view)
        shininess = np.clip(2.0 / np.maximum(rough, 0.05) ** 4 - 2.0, 1.0, 2048.0)[..., None]
        ndh = np.clip(shading @ half, 0.0, None)[..., None]
        highlight = highlight + strength * ndl * (shininess + 8.0) / (8.0 * math.pi) * ndh ** shininess * 0.04
    fresnel = (1.0 - np.clip(shading @ view, 0.0, 1.0)) ** 5
    colour = albedo * ao[..., None] * irradiance + highlight + (fresnel * (1.0 - rough) * 0.06)[..., None]
    # Linear up to the shoulder, then a soft roll-off, so only highlights are compressed.
    shoulder = 0.8
    colour = np.where(colour <= shoulder, colour,
                      shoulder + (1.0 - shoulder) * (1.0 - np.exp(-(colour - shoulder) / (1.0 - shoulder))))
    srgb = np.clip(colour, 0.0, 1.0) ** (1.0 / 2.2)
    alpha = np.clip((1.0 - np.sqrt(r2)) * render * 0.5, 0.0, 1.0)
    rgba = np.concatenate((np.where(inside[..., None], srgb, 0.0), alpha[..., None]), axis=-1).astype(np.float32)
    # Premultiplied resampling keeps the dark background from bleeding into the rim.
    rgba[..., :3] *= rgba[..., 3:]
    small = panorama.resize(rgba, size, size)
    small[..., :3] /= np.maximum(small[..., 3:], 1e-6)
    return np.clip(small, 0.0, 1.0)
