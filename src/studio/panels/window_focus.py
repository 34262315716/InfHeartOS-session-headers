"""Blender Focus Mode held for maximized Studio windows.

Several floating windows may be maximized at once; Focus Mode is entered when
the first one maximizes and left (restoring the previous screen state, which
``ImageEditFullscreen`` remembers) when the last one restores or closes.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import bpy

from ..image_edit.fullscreen import ImageEditFullscreen

if TYPE_CHECKING:
    from ..gui.window_maximize import WindowMaximize


def _layout_unchanged() -> None:
    """Maximized windows re-read the safe rect every frame; nothing to invalidate."""


class WindowFocusMode:
    """Reference-count maximized windows onto one Focus Mode transition."""

    def __init__(self, window: Callable[[], bpy.types.Window | None],
                 host_area: Callable[[bpy.types.Window], bpy.types.Area | None] | None = None) -> None:
        self._window = window
        self._fullscreen = ImageEditFullscreen(_layout_unchanged, host_area)
        self._holders: list[WindowMaximize] = []

    @property
    def held(self) -> bool:
        return bool(self._holders)

    def changed(self, maximize: WindowMaximize, active: bool) -> None:
        """``WindowMaximize`` change callback."""
        if active:
            if maximize in self._holders:
                return
            self._holders.append(maximize)
            if len(self._holders) == 1 and self._fullscreen.automatic_fullscreen_available:
                self._fullscreen.request_enter(self._window())
            return
        if maximize not in self._holders:
            return
        self._holders.remove(maximize)
        if not self._holders:
            self._fullscreen.request_exit()

    def release_all(self) -> None:
        """Restore every maximized window, leaving Focus Mode if it was entered for them."""
        for maximize in tuple(self._holders):
            maximize.set(False)
