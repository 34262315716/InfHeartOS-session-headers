"""Digit keys shared by the Ctrl/Alt+number quick-insert shortcuts."""
from __future__ import annotations

from slimgui import imgui

NUMBER_SHORTCUT_KEYS = (
    imgui.Key.KEY_1,
    imgui.Key.KEY_2,
    imgui.Key.KEY_3,
    imgui.Key.KEY_4,
    imgui.Key.KEY_5,
    imgui.Key.KEY_6,
    imgui.Key.KEY_7,
    imgui.Key.KEY_8,
    imgui.Key.KEY_9,
)
NUMBER_SHORTCUT_KEYPAD_KEYS = (
    imgui.Key.KEY_KEYPAD1,
    imgui.Key.KEY_KEYPAD2,
    imgui.Key.KEY_KEYPAD3,
    imgui.Key.KEY_KEYPAD4,
    imgui.Key.KEY_KEYPAD5,
    imgui.Key.KEY_KEYPAD6,
    imgui.Key.KEY_KEYPAD7,
    imgui.Key.KEY_KEYPAD8,
    imgui.Key.KEY_KEYPAD9,
)
NUMBER_SHORTCUT_COUNT = len(NUMBER_SHORTCUT_KEYS)


def pressed_number_shortcut_slot() -> int | None:
    """Return the zero-based slot of a digit pressed this frame (no key repeat)."""
    for slot, (main_key, keypad_key) in enumerate(
        zip(NUMBER_SHORTCUT_KEYS, NUMBER_SHORTCUT_KEYPAD_KEYS)
    ):
        if imgui.is_key_pressed(main_key, repeat=False) or imgui.is_key_pressed(
            keypad_key,
            repeat=False,
        ):
            return slot
    return None
