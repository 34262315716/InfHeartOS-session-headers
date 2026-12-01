"""Photoshop-style pixel copy/paste through the system clipboard."""
from __future__ import annotations

import hashlib
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...logger import logger
from ...utils.clipboard import ClipboardContent, read_clipboard, save_clipboard_image, write_clipboard_files
from ...utils.image_processor import ImageProcessor
from .working_png import write_working_png


@dataclass(frozen=True, slots=True)
class ClipboardImage:
    """Straight-alpha pixels and the document position they were copied from."""

    rgba: np.ndarray
    x: float
    y: float


def selection_pixels(rgba: np.ndarray, mask: np.ndarray | None) -> ClipboardImage | None:
    """Pixels of a document-frame render inside ``mask``, cropped to their visible bounds."""
    if mask is not None and mask.shape != rgba.shape[:2]:
        raise ValueError("Selection mask must match the document canvas")
    alpha = rgba[..., 3] if mask is None else np.rint(
        rgba[..., 3].astype(np.float32) * mask.astype(np.float32) / 255).astype(np.uint8)
    rows = np.flatnonzero(alpha.any(axis=1))
    if not rows.size:
        return None
    columns = np.flatnonzero(alpha.any(axis=0))
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    left, right = int(columns[0]), int(columns[-1]) + 1
    out = rgba[top:bottom, left:right].copy()
    out[..., 3] = alpha[top:bottom, left:right]
    out[..., :3][out[..., 3] == 0] = 0
    return ClipboardImage(out, float(left), float(top))


def _digest(data: bytes) -> str:
    return hashlib.blake2b(data, digest_size=32).hexdigest()


class LayerClipboard:
    """Keeps the last copy in memory and mirrors it to the system clipboard as PNG.

    Pasting our own copy restores its original position; an image copied by
    another application pastes centered on the canvas.
    """

    def __init__(self, folder: Path | None = None) -> None:
        self._folder = folder or Path(tempfile.gettempdir()) / "iho_image_clipboard"
        self._image: ClipboardImage | None = None
        self._path: Path | None = None
        self._digest = ""
        self._system_ok = False

    @property
    def has_image(self) -> bool:
        return self._image is not None

    def copy(self, image: ClipboardImage) -> str:
        """Store ``image``; returns an error message when the system clipboard refused it."""
        self._image = image
        self._folder.mkdir(parents=True, exist_ok=True)
        previous = self._path
        path = self._folder / f"layer_{time.strftime('%Y%m%d_%H%M%S')}_{time.monotonic_ns() % 1_000_000}.png"
        self._digest = write_working_png(path, image.rgba)
        self._path = path
        if previous is not None and previous != path:
            previous.unlink(missing_ok=True)
        ok, error = write_clipboard_files([path])
        self._system_ok = ok
        if not ok:
            logger.warning("Image clipboard write failed: %s", error)
        return "" if ok else error

    def _is_own(self, content: ClipboardContent) -> bool:
        if self._path is None:
            return False
        own = str(self._path.resolve()).lower()
        if any(str(Path(path).resolve()).lower() == own for path in content.image_file_paths):
            return True
        return content.image_bytes is not None and _digest(content.image_bytes) == self._digest

    def take(self, frame: tuple[int, int]) -> ClipboardImage | None:
        """The image to paste into a ``(width, height)`` document, or ``None``."""
        content = read_clipboard()
        if not content.has_image:
            # Without a working system clipboard our copy is the only clipboard.
            return self._image if not self._system_ok else None
        if self._image is not None and self._is_own(content):
            return self._image
        self._folder.mkdir(parents=True, exist_ok=True)
        source = save_clipboard_image(content, self._folder, prefix="external")
        if source is None:
            return None
        rgba = ImageProcessor._load_straight_rgba_array(source)
        if Path(source).parent.resolve() == self._folder.resolve():
            Path(source).unlink(missing_ok=True)
        if rgba is None:
            raise ValueError("Unable to decode the clipboard image")
        height, width = rgba.shape[:2]
        return ClipboardImage(rgba, float((frame[0] - width) // 2), float((frame[1] - height) // 2))
