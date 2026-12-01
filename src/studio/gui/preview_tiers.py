"""Bounded preview copies of model textures, decoded once. Never touches Blender data.

Runs on worker threads in the session and in the preview preparation
process. A tier keeps its source's alpha: opaque sources become JPEG, which
Blender decodes about ten times faster than PNG; sources with real alpha
stay PNG. Only 8-bit sources are tiered, so a tier never changes how the GPU
samples the image.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
import math
from pathlib import Path

import OpenImageIO as oiio

PREVIEW_EDGE = 256
_SIGNATURES = ((b"\x89PNG", ".png"), (b"\xff\xd8\xff", ".jpg"), (b"RIFF", ".webp"), (b"BM", ".bmp"),
               (b"II*\x00", ".tif"), (b"MM\x00*", ".tif"), (b"v/1\x01", ".exr"))


class UnsupportedSource(ValueError):
    """The source keeps Blender's own copy path (float, deep, multi-image or unreadable)."""


@dataclass(frozen=True)
class Tier:
    edge: int
    path: Path
    size: tuple[int, int]


def pixel_budget(edge: int) -> int:
    return 4_194_304 if edge <= 1024 else 8_388_608 if edge <= 2048 else 16_777_216


def bounded_edge(edge: int, sources: int) -> int:
    """Per-image long edge when ``sources`` images share a quality's texture budget."""
    return min(edge, max(1, int(math.sqrt(pixel_budget(edge) / max(1, sources)))))


def tier_size(size: tuple[int, int], edge: int) -> tuple[int, int]:
    width, height = size
    scale = min(1.0, edge / max(width, height))
    return max(1, int(width * scale)), max(1, int(height * scale))


def suffix_for(data: bytes, fallback: str = ".png") -> str:
    """File suffix for encoded image bytes, so the decoder needs no guess."""
    for signature, suffix in _SIGNATURES:
        if data.startswith(signature):
            return suffix
    return fallback


def write_tiers(source: Path, edges: tuple[int, ...], directory: Path, stem: str,
                cancelled: Callable[[], bool]) -> Iterator[Tier]:
    """Decode ``source`` once and write one bounded copy per edge, smallest first."""
    buffer = oiio.ImageBuf(str(source))
    spec = buffer.spec()
    if buffer.has_error or spec.width <= 0 or spec.height <= 0:
        raise UnsupportedSource(buffer.geterror() or "Unreadable image")
    if spec.format != oiio.UINT8 or spec.deep or spec.nchannels not in (1, 2, 3, 4) or buffer.nsubimages > 1:
        raise UnsupportedSource("Only 8-bit single images are tiered")
    if not buffer.read(force=True):
        raise UnsupportedSource(buffer.geterror())
    channels = spec.nchannels
    if channels in (2, 4):
        stats = oiio.ImageBufAlgo.computePixelStats(buffer)
        if stats.min[channels - 1] >= 1.0:
            # Opaque alpha: Blender reads the image the same without it.
            buffer = oiio.ImageBufAlgo.channels(buffer, tuple(range(channels - 1)))
            channels -= 1
    for edge in sorted(set(edges)):
        if cancelled():
            return
        size = tier_size((spec.width, spec.height), edge)
        if size == (spec.width, spec.height):
            tiered = buffer
        else:
            roi = oiio.ROI(0, size[0], 0, size[1], 0, 1, 0, channels)
            tiered = oiio.ImageBufAlgo.resize(buffer, filtername="triangle", roi=roi, nthreads=2)
        target = directory / f"{stem}-{edge}{'.png' if channels in (2, 4) else '.jpg'}"
        if target.suffix == ".jpg":
            tiered.specmod().attribute("Compression", "jpeg:92")
            tiered.specmod().attribute("jpeg:subsampling", "4:4:4")
        if not tiered.write(str(target), oiio.UINT8):
            raise UnsupportedSource(tiered.geterror())
        yield Tier(edge, target, size)
