"""Shared viewport state for handing images between edit modes."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ImageEditorViewState:
    """Zoom relative to fit and the image point under the canvas center."""

    zoom: float
    focus: tuple[float, float]
