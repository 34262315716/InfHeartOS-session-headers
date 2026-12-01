from string import ascii_uppercase

import bpy


_MOUSE_BUTTON_VALUES = frozenset({1, 2, 3, 7, 8, 18, 19})
# Every letter reaches ImGui so single-key shortcuts (image editor tools,
# Ctrl+letter commands) work without registering each key by hand.
BLENDER_LETTER_KEY_NAMES = tuple((letter, f"KEY_{letter}") for letter in ascii_uppercase)
BLENDER_DIGIT_KEY_NAMES = (
    ("ONE", "KEY_1"),
    ("TWO", "KEY_2"),
    ("THREE", "KEY_3"),
    ("FOUR", "KEY_4"),
    ("FIVE", "KEY_5"),
    ("SIX", "KEY_6"),
    ("SEVEN", "KEY_7"),
    ("EIGHT", "KEY_8"),
    ("NINE", "KEY_9"),
    ("NUMPAD_1", "KEY_KEYPAD1"),
    ("NUMPAD_2", "KEY_KEYPAD2"),
    ("NUMPAD_3", "KEY_KEYPAD3"),
    ("NUMPAD_4", "KEY_KEYPAD4"),
    ("NUMPAD_5", "KEY_KEYPAD5"),
    ("NUMPAD_6", "KEY_KEYPAD6"),
    ("NUMPAD_7", "KEY_KEYPAD7"),
    ("NUMPAD_8", "KEY_KEYPAD8"),
    ("NUMPAD_9", "KEY_KEYPAD9"),
)


def forward_imgui_key_event(
    io,
    key_map: dict[str, object],
    event,
    *,
    mod_ctrl,
    mod_shift,
    mod_alt,
    mod_super,
) -> None:
    """Forward one Blender key transition, including modifier snapshots, to ImGui."""
    is_press = event.value == "PRESS"
    io.add_key_event(mod_ctrl, event.ctrl)
    io.add_key_event(mod_shift, event.shift)
    io.add_key_event(mod_alt, event.alt)
    io.add_key_event(mod_super, event.oskey)
    if event.value in {"RELEASE", "PRESS"}:
        key = key_map.get(event.type)
        if key is not None:
            io.add_key_event(key, is_press)


def _stateful_event_types() -> frozenset[str]:
    """Mirror Blender's ISKEYBOARD_OR_BUTTON classification for public RNA events."""
    try:
        items = bpy.types.Event.bl_rna.properties["type"].enum_items
    except (AttributeError, KeyError, TypeError):
        return frozenset(
            {
                "LEFTMOUSE",
                "MIDDLEMOUSE",
                "RIGHTMOUSE",
                "BUTTON4MOUSE",
                "BUTTON5MOUSE",
                "BUTTON6MOUSE",
                "BUTTON7MOUSE",
            }
        )
    return frozenset(
        item.identifier
        for item in items
        if item.identifier
        and (
            item.value in _MOUSE_BUTTON_VALUES
            or 32 <= item.value <= 255
            or 300 <= item.value <= 323
            or 401 <= item.value <= 448
        )
    )


_STATEFUL_EVENT_TYPES = _stateful_event_types()


def is_keyboard_event(event: bpy.types.Event) -> bool:
    return (event.value in {"PRESS", "RELEASE"}
            and event.type in _STATEFUL_EVENT_TYPES
            and not event.type.endswith("MOUSE"))


class Event:
    def __init__(
        self,
        e: "bpy.types.Event",
        *,
        type_prev: str,
        value_prev: str,
    ):
        self._ref: "bpy.types.Event" = e
        self.alt = e.alt
        self.ascii = e.ascii
        self.ctrl = e.ctrl
        # self.direction = e.direction
        self.is_consecutive = e.is_consecutive
        self.is_mouse_absolute = e.is_mouse_absolute
        self.is_repeat = e.is_repeat
        self.is_tablet = e.is_tablet
        self.mouse_prev_press_x = e.mouse_prev_press_x
        self.mouse_prev_press_y = e.mouse_prev_press_y
        self.mouse_prev_x = e.mouse_prev_x
        self.mouse_prev_y = e.mouse_prev_y
        self.mouse_region_x = e.mouse_region_x
        self.mouse_region_y = e.mouse_region_y
        self.mouse_x = e.mouse_x
        self.mouse_y = e.mouse_y
        self.oskey = e.oskey
        self.pressure = e.pressure
        self.shift = e.shift
        self.tilt = e.tilt
        self.type = e.type
        self.type_prev = type_prev
        self.unicode = e.unicode
        self.value = e.value
        self.value_prev = value_prev


class EventSnapshotState:
    """Track Blender's previous keyboard/button state without reading its lossy RNA enum."""

    def __init__(self):
        self.type = "NONE"
        self.value = "NOTHING"

    @staticmethod
    def _state_value_after(event_value: str) -> str | None:
        if event_value in {"PRESS", "RELEASE"}:
            return event_value
        if event_value == "DOUBLE_CLICK":
            return "PRESS"
        if event_value == "CLICK":
            return "RELEASE"
        return None

    def _update(self, event_type: str, event_value: str) -> None:
        state_value = self._state_value_after(event_value)
        if state_value is None:
            return
        if not event_type:
            # Blender intentionally excludes CAPSLOCKKEY and UNKNOWNKEY from
            # the public RNA enum. Normalize an unsupported state instead of
            # retaining a stale public identifier.
            self.type = "NONE"
            self.value = state_value
            return
        if event_type in _STATEFUL_EVENT_TYPES:
            self.type = event_type
            self.value = state_value

    def seed(self, event: "bpy.types.Event") -> None:
        self._update(event.type, event.value)

    def capture(self, event: "bpy.types.Event") -> Event:
        snapshot = Event(
            event,
            type_prev=self.type,
            value_prev=self.value,
        )
        self._update(snapshot.type, snapshot.value)
        return snapshot
