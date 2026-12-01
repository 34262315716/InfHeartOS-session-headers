"""Hold video textures still while a model preview is shown.

Every ``GPUOffScreen.draw_view3d`` frees the GPU textures of all movie and
sequence images: Blender's offscreen draw calls
``BKE_image_free_anim_gpu_texture_caches`` unconditionally. The main viewport
then decodes and uploads each video canvas again on its next frame, which in a
scene with large videos costs more than the preview itself, and logs a broken
video's error on every frame.

While a preview is shown, image nodes using a movie point at a still copy of
its current frame; they point back once the preview closes, before a save and
after a load. A still records its movie by name, so the swap is undone from the
data alone, also after undo or in an autosave.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
import time

import bpy
from bpy.app.handlers import persistent
import numpy as np

from ...logger import logger

STILL_OF = "iho_preview_still_of"
STILL_PREFIX = ".InfHeart Preview Still"
MOVING_SOURCES = frozenset(("MOVIE", "SEQUENCE"))
# The preview draws every UI frame while open; a lapse this long means it closed.
LEASE_SECONDS = 1.0
# Blender's look for an image it cannot load.
MISSING_PIXEL = (1.0, 0.0, 1.0, 1.0)


class _Lease:
    def __init__(self) -> None:
        self.until = 0.0
        # Data counts at the last swap; new images or materials need another pass.
        self.signature: tuple[int, int] | None = None


_LEASE = _Lease()
# Videos already reported as unreadable; reopening a preview does not report them again.
_UNREADABLE: set[str] = set()


def _image_nodes() -> Iterator[bpy.types.ShaderNodeTexImage]:
    for material in bpy.data.materials:
        tree = material.node_tree
        if tree is None or material.library is not None:
            continue
        for node in tree.nodes:
            if node.type == "TEX_IMAGE" and node.image is not None:
                yield node


def _signature() -> tuple[int, int]:
    return len(bpy.data.images), len(bpy.data.materials)


def _make_still(movie: bpy.types.Image) -> bpy.types.Image:
    width, height = movie.size
    pixels: np.ndarray | None = None
    if width and height:
        try:
            pixels = np.empty(width * height * 4, dtype=np.float32)
            movie.pixels.foreach_get(pixels)
        except (RuntimeError, ValueError):
            pixels = None
    if pixels is None:
        # A video that cannot be decoded stays broken; one still keeps it from retrying every frame.
        if movie.name not in _UNREADABLE:
            _UNREADABLE.add(movie.name)
            logger.warning("Video %r has no readable frame; showing it as missing during the preview", movie.name)
        width = height = 1
        pixels = np.array(MISSING_PIXEL, dtype=np.float32)
    still = bpy.data.images.new(f"{STILL_PREFIX} {movie.name}", width, height, alpha=True,
                                float_buffer=movie.is_float)
    still.colorspace_settings.name = movie.colorspace_settings.name
    still.alpha_mode = movie.alpha_mode
    still.pixels.foreach_set(pixels)
    still[STILL_OF] = movie.name
    return still


def hold() -> None:
    """Point every movie image node at a still; call outside drawing, before ``draw_view3d``."""
    _LEASE.until = max(_LEASE.until, time.monotonic() + LEASE_SECONDS)
    if not bpy.app.timers.is_registered(_expire):
        bpy.app.timers.register(_expire, first_interval=LEASE_SECONDS)
    if _LEASE.signature == _signature():
        return
    stills = {image[STILL_OF]: image for image in bpy.data.images if STILL_OF in image}
    for node in _image_nodes():
        movie = node.image
        if movie.source not in MOVING_SOURCES or STILL_OF in movie:
            continue
        still = stills.get(movie.name)
        if still is None:
            still = stills[movie.name] = _make_still(movie)
        node.image = still
    _LEASE.signature = _signature()


def keep() -> None:
    """Extend a held swap by one lease; called on every frame a preview is shown."""
    if _LEASE.signature is not None:
        _LEASE.until = time.monotonic() + LEASE_SECONDS


def release() -> None:
    """Point every still's image nodes back at their movie and remove the stills."""
    _LEASE.signature = None
    stills = {image for image in bpy.data.images if STILL_OF in image}
    if not stills:
        return
    stranded: set[bpy.types.Image] = set()
    for node in _image_nodes():
        still = node.image
        if still not in stills:
            continue
        movie = bpy.data.images.get(still[STILL_OF])
        if movie is None:
            # The movie was renamed or removed meanwhile; keep showing its frame.
            stranded.add(still)
            continue
        node.image = movie
    for still in stranded:
        logger.warning("Video %r is gone; its preview still %r stays in use", still[STILL_OF], still.name)
        del still[STILL_OF]
    removal = stills - stranded
    if removal:
        bpy.data.batch_remove(list(removal))


def _expire() -> float | None:
    remaining = _LEASE.until - time.monotonic()
    if remaining > 0:
        return remaining
    try:
        release()
    except Exception:
        logger.exception("Could not restore the videos held still during a model preview")
    return None


@persistent
def _before_save(*_args) -> None:
    # The next preview frame holds them again; a saved file never holds a still.
    release()


@persistent
def _after_undo(*_args) -> None:
    # Undo may bring back movies or stills; the next frame swaps again.
    _LEASE.signature = None


@persistent
def _after_load(*_args) -> None:
    # A file saved by autosave or a crash may still hold stills.
    release()


def _handlers() -> tuple[tuple[list, Callable[..., None]], ...]:
    handlers = bpy.app.handlers
    return ((handlers.save_pre, _before_save), (handlers.undo_post, _after_undo),
            (handlers.redo_post, _after_undo), (handlers.load_pre, _after_undo),
            (handlers.load_post, _after_load))


def register() -> None:
    for handlers, callback in _handlers():
        if callback not in handlers:
            handlers.append(callback)


def unregister() -> None:
    for handlers, callback in _handlers():
        while callback in handlers:
            handlers.remove(callback)
    if bpy.app.timers.is_registered(_expire):
        bpy.app.timers.unregister(_expire)
    release()
