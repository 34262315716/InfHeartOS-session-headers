"""Temporary right-dock visibility, independent of saved layout and tasks."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RightPanelYield:
    host_key: int = 0
    sidebar_open: bool = False
    hidden: bool = False
    manual_open: bool = False
    # The user's saved history toggle: each native-sidebar opening starts
    # from it, so a chosen open dock survives new hosts and restarts.
    prefer_open: bool = False
    _engaged: bool = False

    def update(self, *, host_key: int, sidebar_open: bool,
               enabled: bool, gesture_active: bool) -> bool:
        """Return whether this frame begins a temporary hide.

        A manual recovery lasts for one native-sidebar opening, unless the
        user's saved toggle prefers the dock open. Pointer gestures finish
        before hiding; native toggles are observed rather than captured.
        """
        previous_hidden = self.hidden
        if host_key != self.host_key:
            self.host_key = host_key
            self.sidebar_open = False
            self.hidden = False
            self.manual_open = False
            self._engaged = False
        self.sidebar_open = bool(sidebar_open)
        if not enabled or not self.sidebar_open:
            self.hidden = False
            self.manual_open = False
            self._engaged = False
            return False
        if not self._engaged:
            self._engaged = True
            self.manual_open = self.prefer_open
        if self.manual_open:
            self.hidden = False
        elif not gesture_active:
            self.hidden = True
        return self.hidden and not previous_hidden

    def restore(self) -> None:
        if self.sidebar_open:
            self.manual_open = True

    def hide(self) -> None:
        if self.sidebar_open:
            self.manual_open = False
