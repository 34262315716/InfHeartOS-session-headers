"""Keyboard gesture ownership is independent of hovered UI surfaces."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .app import App


class KeyboardGestureRouter:
    """Keep repeat and release with the owner chosen at the first press."""

    def __init__(self) -> None:
        self._pressed: dict[str, bool] = {}

    def route(self, key: str, value: str, *, capture: bool, repeat: bool = True) -> bool:
        """Route one key edge; ``repeat=False`` marks a fresh physical press.

        A fresh press always starts a new gesture: Blender popups (Ctrl+A's
        Apply menu) swallow the key-up, and a stale entry would otherwise pin
        every later press of that key to its old owner.
        """
        if value == "RELEASE":
            return self._pressed.pop(key, False)
        if value == "PRESS":
            if not repeat:
                self._pressed[key] = capture
                return capture
            return self._pressed.setdefault(key, capture)
        return False

    def clear(self) -> None:
        self._pressed.clear()

    def owns(self, key: str) -> bool:
        return self._pressed.get(key, False)


_drawing_owner: App | None = None


def set_drawing_keyboard_owner(owner: App | None) -> None:
    global _drawing_owner
    _drawing_owner = owner


def request_current_keyboard_focus() -> None:
    if _drawing_owner is not None:
        _drawing_owner.request_keyboard_focus()


def publish_current_text_input(active: bool) -> None:
    """Publish activation in the same frame, before WantTextInput catches up."""
    if active and _drawing_owner is not None:
        _drawing_owner.publish_text_keyboard()
