"""Editable text-layer parameters, kept free of Blender so documents can persist them."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math


TEXT_WEIGHTS = ("Medium", "Bold")
# Layers saved before the 900 face was dropped re-open with the nearest packaged weight.
_LEGACY_WEIGHTS = {"Heavy": "Bold"}
TEXT_ALIGNS = ("left", "center", "right")
MAX_TEXT_SIZE = 1000
MAX_TEXT_LENGTH = 2000
MIN_LETTER_SPACING, MAX_LETTER_SPACING = -200.0, 1000.0
_SPEC_FIELDS = {"text", "size", "color", "weight", "line_spacing", "align"}
_OPTIONAL_FIELDS = {"letter_spacing", "anti_alias"}


@dataclass(frozen=True)
class TextSpec:
    """One point-text layer: Photoshop's character panel essentials."""

    text: str
    size: float = 64.0
    color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    weight: str = "Bold"
    line_spacing: float = 1.2
    align: str = "left"
    # Extra advance between characters in 1/1000 em, like Photoshop's tracking.
    letter_spacing: float = 0.0
    # Soft glyph edges; off keeps whole pixels only, for pixel-art lettering.
    anti_alias: bool = True

    def validate(self) -> None:
        if not self.text.strip() or len(self.text) > MAX_TEXT_LENGTH:
            raise ValueError("Text must contain 1 to 2000 characters")
        if not math.isfinite(self.size) or not 4.0 <= self.size <= MAX_TEXT_SIZE:
            raise ValueError("Text size must be between 4 and 1000 pixels")
        if self.weight not in TEXT_WEIGHTS:
            raise ValueError("Unknown text weight")
        if self.align not in TEXT_ALIGNS:
            raise ValueError("Unknown text alignment")
        if not 0.8 <= self.line_spacing <= 3.0:
            raise ValueError("Line spacing must be between 0.8 and 3.0")
        if (not math.isfinite(self.letter_spacing)
                or not MIN_LETTER_SPACING <= self.letter_spacing <= MAX_LETTER_SPACING):
            raise ValueError("Letter spacing must be between -200 and 1000")
        if len(self.color) != 4 or any(not 0.0 <= value <= 1.0 for value in self.color):
            raise ValueError("Text color must contain four values between 0 and 1")
        if type(self.anti_alias) is not bool:
            raise ValueError("Invalid text anti-alias setting")

    def to_json(self) -> str:
        """Canonical JSON stored with the layer so it stays re-editable.

        Letter spacing and hard edges are written only when set, so older records stay unchanged.
        """
        record: dict[str, str | float | bool | list[float]] = {
            "text": self.text, "size": float(self.size), "color": [float(value) for value in self.color],
            "weight": self.weight, "line_spacing": float(self.line_spacing), "align": self.align}
        if self.letter_spacing:
            record["letter_spacing"] = float(self.letter_spacing)
        if not self.anti_alias:
            record["anti_alias"] = False
        return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def text_spec_from_json(data: str) -> TextSpec:
    """Decode and validate a layer record written by ``TextSpec.to_json``."""
    try:
        record = json.loads(data)
    except json.JSONDecodeError as error:
        raise ValueError("Invalid text-layer record") from error
    if (type(record) is not dict or set(record) - _OPTIONAL_FIELDS != _SPEC_FIELDS
            or record.get("anti_alias", False) is not False):
        raise ValueError("Invalid text-layer record")
    color = record["color"]
    letter_spacing = record.get("letter_spacing", 0.0)
    numbers = (record["size"], record["line_spacing"], letter_spacing, *(color if type(color) is list else ()))
    if (type(record["text"]) is not str or type(record["weight"]) is not str or type(record["align"]) is not str
            or type(color) is not list or len(color) != 4
            or any(type(value) not in (int, float) for value in numbers)):
        raise ValueError("Invalid text-layer record")
    spec = TextSpec(
        text=record["text"], size=float(record["size"]),
        color=(float(color[0]), float(color[1]), float(color[2]), float(color[3])),
        weight=_LEGACY_WEIGHTS.get(record["weight"], record["weight"]),
        line_spacing=float(record["line_spacing"]), align=record["align"],
        letter_spacing=float(letter_spacing), anti_alias="anti_alias" not in record,
    )
    spec.validate()
    return spec


@dataclass(frozen=True)
class TextPlacement:
    """Scale, rotation and flips a re-edited text layer keeps.

    Geometry matches ``PixelElement.local_to_document``: ``origin`` is the
    unrotated top-left, rotation and flips pivot on the scaled center.
    """

    scale: float = 1.0
    rotation_degrees: float = 0.0
    flip_x: bool = False
    flip_y: bool = False
    # Vertical scale; ``scale`` is the horizontal one and stands in when omitted.
    scale_y: float | None = None

    @property
    def vertical_scale(self) -> float:
        return self.scale if self.scale_y is None else self.scale_y

    def to_document(self, origin: tuple[float, float], size: tuple[int, int],
                    local: tuple[float, float]) -> tuple[float, float]:
        width, height = size
        dx = (local[0] - width / 2) * self.scale * (-1 if self.flip_x else 1)
        dy = (local[1] - height / 2) * self.vertical_scale * (-1 if self.flip_y else 1)
        angle = math.radians(self.rotation_degrees % 360)
        cosine, sine = math.cos(angle), math.sin(angle)
        return (origin[0] + width * self.scale / 2 + cosine * dx - sine * dy,
                origin[1] + height * self.vertical_scale / 2 + sine * dx + cosine * dy)

    def corners(self, origin: tuple[float, float], size: tuple[int, int]) -> tuple[tuple[float, float], ...]:
        """Document positions of the raster's top-left, top-right, bottom-right, bottom-left."""
        width, height = size
        return tuple(self.to_document(origin, size, corner)
                     for corner in ((0.0, 0.0), (width, 0.0), (width, height), (0.0, height)))

    def to_local(self, origin: tuple[float, float], size: tuple[int, int],
                 point: tuple[float, float]) -> tuple[float, float]:
        """Inverse of ``to_document``: raster pixel under a document point."""
        width, height = size
        dx = point[0] - origin[0] - width * self.scale / 2
        dy = point[1] - origin[1] - height * self.vertical_scale / 2
        angle = math.radians(self.rotation_degrees % 360)
        cosine, sine = math.cos(angle), math.sin(angle)
        local_x = (cosine * dx + sine * dy) / max(self.scale, 1e-6) * (-1 if self.flip_x else 1)
        local_y = (-sine * dx + cosine * dy) / max(self.vertical_scale, 1e-6) * (-1 if self.flip_y else 1)
        return local_x + width / 2, local_y + height / 2

    def contains(self, origin: tuple[float, float], size: tuple[int, int], point: tuple[float, float]) -> bool:
        local_x, local_y = self.to_local(origin, size, point)
        return 0.0 <= local_x <= size[0] and 0.0 <= local_y <= size[1]
