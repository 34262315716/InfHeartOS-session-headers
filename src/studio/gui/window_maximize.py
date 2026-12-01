"""Maximize state shared by Studio's floating windows.

A maximized window fills the viewport safe rect; its windowed position and
size are never written while maximized, so restoring simply draws the
untouched windowed rect again. The owner forwards every change to the app's
Focus Mode holder so Blender hides its panels while any window is maximized.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from .material_symbols import material_icon
from .panel_header import PanelHeaderAction

if TYPE_CHECKING:
    from .window_bounds import ViewportSafeRect

MAXIMIZE_ACTION = "maximize"


class WindowMaximize:
    """One window's maximized flag plus the rect it should be drawn at."""

    def __init__(self, on_change: Callable[[WindowMaximize, bool], None] | None = None) -> None:
        self._active = False
        self._on_change = on_change

    @property
    def active(self) -> bool:
        return self._active

    def set(self, active: bool) -> None:
        if self._active == active:
            return
        self._active = active
        if self._on_change is not None:
            self._on_change(self, active)

    def toggle(self) -> None:
        self.set(not self._active)

    def rect(self, safe: ViewportSafeRect, pos: tuple[float, float] | list[float],
             size: tuple[float, float] | list[float]) -> tuple[tuple[float, float], tuple[float, float]]:
        """The rect to draw: the whole safe rect while maximized, else the window's own."""
        if self._active:
            return (safe.x_min, safe.y_min), (safe.width, safe.height)
        return (float(pos[0]), float(pos[1])), (float(size[0]), float(size[1]))

    @property
    def icon(self) -> str:
        return material_icon("window_unmaximize" if self._active else "window_maximize")

    @property
    def tooltip(self) -> str:
        return "Restore window size" if self._active else "Maximize window"

    def header_action(self) -> PanelHeaderAction:
        return PanelHeaderAction(MAXIMIZE_ACTION, self.icon, self.tooltip)
