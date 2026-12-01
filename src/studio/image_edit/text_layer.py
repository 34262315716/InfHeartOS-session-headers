"""Rasterize text layers with Blender's font engine (blf) into RGBA pixels.

OpenImageIO in Blender is built without FreeType, so text uses ``blf``
drawing into an ``imbuf`` buffer. The bundled InfHeart Sans font covers CJK.
``blf`` writes premultiplied coverage; the result is returned straight-alpha.
"""
from __future__ import annotations

import math
from pathlib import Path
from tempfile import TemporaryDirectory

import blf
import imbuf
import numpy as np

from ...utils.image_processor import ImageProcessor
from .text_spec import MAX_TEXT_LENGTH, MAX_TEXT_SIZE, TEXT_WEIGHTS, TextSpec


FONT_DIRECTORY = Path(__file__).resolve().parents[1] / "gui" / "app" / "fonts"
TEXT_FONTS = {weight: FONT_DIRECTORY / f"InfHeartSansSC-{weight}.ttf" for weight in TEXT_WEIGHTS}
__all__ = ("MAX_TEXT_LENGTH", "MAX_TEXT_SIZE", "TEXT_FONTS", "TextLayout", "TextSpec", "render_text_layout",
           "render_text_rgba")
_font_ids: dict[str, int] = {}


def _font(weight: str) -> int:
    font = _font_ids.get(weight)
    if font is None:
        font = blf.load(str(TEXT_FONTS[weight]))
        if font < 0:
            raise RuntimeError("The text font could not be loaded")
        _font_ids[weight] = font
    return font


class TextLayout:
    """Untrimmed line geometry shared by the rasterizer and the typing caret.

    Coordinates are top-down pixels of the padded layout box; the tight
    raster from ``render_text_layout`` starts at its returned crop.
    """

    def __init__(self, spec: TextSpec, *, font_path: str = "") -> None:
        self.text = spec.text
        self.font = blf.load(font_path) if font_path else _font(spec.weight)
        if self.font < 0:
            raise ValueError("The text font could not be loaded")
        self.font_size = spec.size
        blf.size(self.font, spec.size)
        # ``split`` keeps a trailing empty line so a caret after Enter has a row.
        self.lines = spec.text.split("\n")
        # Tracking sits between characters, so a line's last glyph ends the line.
        self.tracking = spec.size * spec.letter_spacing / 1000
        self.widths = [max(1.0, blf.dimensions(self.font, line or " ")[0] + self.tracking * max(len(line) - 1, 0))
                       for line in self.lines]
        self.line_height = spec.size * spec.line_spacing
        self.padding = int(math.ceil(spec.size * 0.25))
        widest = max(self.widths)
        self.offsets = [{"left": 0.0, "center": (widest - width) / 2, "right": widest - width}[spec.align]
                        for width in self.widths]
        self.width = int(math.ceil(widest)) + 2 * self.padding
        self.height = int(math.ceil(self.line_height * (len(self.lines) - 1) + spec.size * 1.3)) + 2 * self.padding

    def _caret_x(self, line: int, column: int) -> float:
        prefix = self.lines[line][:column]
        if not prefix:
            return self.padding + self.offsets[line]
        blf.size(self.font, self.font_size)
        return self.padding + self.offsets[line] + self.advance(line, column)

    def advance(self, line: int, column: int) -> float:
        """Pen offset of character ``column`` (or the line end) from its line's start; ``blf`` size must be set."""
        text = self.lines[line]
        if not column:
            return 0.0
        return blf.dimensions(self.font, text[:column])[0] + self.tracking * min(column, max(len(text) - 1, 0))

    def caret(self, index: int) -> tuple[float, float, float]:
        """Caret (x, top, height) before character ``index``."""
        before = self.text[:max(0, min(index, len(self.text)))].split("\n")
        line = len(before) - 1
        return self._caret_x(line, len(before[-1])), self.padding + line * self.line_height, self.font_size * 1.25

    def index_at(self, point: tuple[float, float]) -> int:
        """Character index whose caret slot is closest to ``point``."""
        row = int(math.floor((point[1] - self.padding) / max(self.line_height, 1e-6)))
        line = min(max(row, 0), len(self.lines) - 1)
        column = min(range(len(self.lines[line]) + 1), key=lambda slot: abs(self._caret_x(line, slot) - point[0]))
        return sum(len(text) + 1 for text in self.lines[:line]) + column


def render_text_layout(spec: TextSpec, *, font_path: str = "") -> tuple[np.ndarray, tuple[int, int]]:
    """Rasterize ``spec`` into a tight straight-alpha RGBA array plus its crop.

    The crop is the (left, top) of the tight raster inside ``TextLayout``'s box.
    Main thread only: ``blf`` is not thread-safe. A typical title renders in
    a few milliseconds, so the cost stays well below one frame.
    """
    spec.validate()
    layout = TextLayout(spec, font_path=font_path)
    font, padding, line_height = layout.font, layout.padding, layout.line_height
    width, height = layout.width, layout.height
    if width * height > 8192 * 8192:
        raise ValueError("The text layer is too large")
    buffer = imbuf.new((width, height))
    # blf draws bottom-up; the first line sits at the top of the buffer.
    baseline = height - padding - spec.size
    with blf.bind_imbuf(font, buffer, display_name="sRGB"):
        blf.color(font, 1.0, 1.0, 1.0, 1.0)
        for index, (line, offset) in enumerate(zip(layout.lines, layout.offsets)):
            y = baseline - index * line_height
            if not layout.tracking:
                blf.position(font, padding + offset, y, 0)
                blf.draw_buffer(font, line)
                continue
            for column, character in enumerate(line):
                blf.position(font, padding + offset + layout.advance(index, column), y, 0)
                blf.draw_buffer(font, character)
    with TemporaryDirectory(prefix="iho-text-") as folder:
        path = Path(folder) / "text.png"
        imbuf.write(buffer, filepath=str(path))
        buffer.free()
        coverage = ImageProcessor._load_straight_rgba_array(str(path))
    if coverage is None:
        raise RuntimeError("The text could not be rasterized")
    alpha = coverage[..., 3].astype(np.float32)
    if not spec.anti_alias:
        # Hard edges: a pixel at least half covered becomes solid, the rest clears.
        alpha = np.where(alpha >= 128.0, 255.0, 0.0).astype(np.float32)
    alpha *= spec.color[3]
    output = np.zeros(coverage.shape, dtype=np.uint8)
    output[..., :3] = np.rint(np.asarray(spec.color[:3], dtype=np.float32) * 255.0)
    output[..., 3] = np.rint(alpha)
    output[..., :3][output[..., 3] == 0] = 0
    visible = np.argwhere(output[..., 3] > 0)
    if not len(visible):
        raise ValueError("The text has no visible glyphs")
    (top, left), (bottom, right) = visible.min(axis=0), visible.max(axis=0) + 1
    return np.ascontiguousarray(output[top:bottom, left:right]), (int(left), int(top))


def render_text_rgba(spec: TextSpec) -> np.ndarray:
    """Rasterize ``spec`` into a tight straight-alpha RGBA array."""
    return render_text_layout(spec)[0]
