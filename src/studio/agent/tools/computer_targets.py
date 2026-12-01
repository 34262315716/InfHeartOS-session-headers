"""What a computer tool acts on, from the driver's own recent answers.

The computer tools remember, per runtime, the apps and windows the driver
listed and the last accessibility snapshot of each window. That lets the
viewport, the approval card and the conversation name a target ("Save" in
Finder) and map a pixel click on Blender's own window into the viewport,
without another driver call. Everything is bounded; typed text is never kept.
"""
from __future__ import annotations

import base64
import binascii
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import struct

from ..visibility.actions import KEY_NAME
from ..visibility.presence import ControlTarget
from ..visibility.safe_text import JsonValue, safe_phrase


Rect = tuple[float, float, float, float]
_MAX_APPS = 64
_MAX_WINDOWS = 128
_MAX_SNAPSHOTS = 4
_MAX_ELEMENTS = 1024
# Tools that act through a pixel position rather than an accessibility element.
_PIXEL_TOOLS = frozenset({"computer_click", "computer_scroll", "computer_drag", "computer_move"})
_WINDOW_KEYS = ("pid", "window_id", "element_token", "element_index", "snapshot_id")


@dataclass(frozen=True)
class WindowInfo:
    window_id: int
    pid: int
    app: str = ""
    bounds: Rect | None = None


@dataclass(frozen=True)
class Element:
    label: str
    frame: Rect | None = None


@dataclass(frozen=True)
class WindowSnapshot:
    window_id: int
    pid: int
    snapshot_id: str
    image: str = ""
    mime: str = ""
    size: tuple[int, int] | None = None
    tokens: tuple[tuple[str, Element], ...] = ()
    indices: tuple[tuple[int, Element], ...] = ()


def _int(value: JsonValue) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _number(value: JsonValue) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _rect(value: JsonValue) -> Rect | None:
    """``{x, y, width, height}`` or four numbers."""
    if isinstance(value, Mapping):
        raw = [value.get(key) for key in ("x", "y", "width", "height")]
    elif isinstance(value, list) and len(value) == 4:
        raw = value
    else:
        return None
    numbers = [_number(item) for item in raw]
    if any(number is None for number in numbers):
        return None
    x, y, width, height = (float(number or 0.) for number in numbers)
    return (x, y, width, height) if width > 0 and height > 0 else None


def _label(entry: Mapping[str, JsonValue]) -> str:
    for key in ("label", "title", "name", "value", "description"):
        text = safe_phrase(entry.get(key), limit=36)
        if text:
            return text
    return ""


def png_size(data: str) -> tuple[int, int] | None:
    """Width and height from a base64 PNG header; other formats report nothing."""
    try:
        head = base64.b64decode(data[:44], validate=False)
    except (binascii.Error, ValueError):
        return None
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    width, height = struct.unpack(">II", head[16:24])
    return (width, height) if width > 0 and height > 0 else None


class TargetCache:
    def __init__(self) -> None:
        self._apps: OrderedDict[int, str] = OrderedDict()
        self._windows: OrderedDict[int, WindowInfo] = OrderedDict()
        self._snapshots: OrderedDict[int, WindowSnapshot] = OrderedDict()

    def clear(self) -> None:
        self._apps.clear()
        self._windows.clear()
        self._snapshots.clear()

    def _remember_app(self, pid: int, name: str) -> None:
        name = safe_phrase(name, limit=40)
        if pid and name:
            self._apps[pid] = name
            self._apps.move_to_end(pid)
            while len(self._apps) > _MAX_APPS:
                self._apps.popitem(last=False)

    def _remember_window(self, entry: Mapping[str, JsonValue]) -> None:
        window_id, pid = _int(entry.get("window_id")), _int(entry.get("pid"))
        if not window_id:
            return
        app = safe_phrase(entry.get("app_name") or entry.get("app") or "", limit=40) or self._apps.get(pid, "")
        self._windows[window_id] = WindowInfo(window_id, pid, app, _rect(entry.get("bounds") or entry.get("frame")))
        self._windows.move_to_end(window_id)
        while len(self._windows) > _MAX_WINDOWS:
            self._windows.popitem(last=False)
        self._remember_app(pid, app)

    def observe(self, tool: str, arguments: Mapping[str, JsonValue], structured: Mapping[str, JsonValue] | None,
                images: Sequence[tuple[str, str]]) -> None:
        """Learn names and geometry from one driver answer."""
        data = structured if isinstance(structured, Mapping) else {}
        for entry in data.get("apps", ()) if isinstance(data.get("apps"), list) else ():
            if isinstance(entry, Mapping):
                self._remember_app(_int(entry.get("pid")), str(entry.get("name") or entry.get("bundle_id") or ""))
        if tool == "computer_launch_app":
            self._remember_app(_int(data.get("pid")), str(data.get("name") or arguments.get("name")
                                                          or data.get("bundle_id") or arguments.get("bundle_id") or ""))
        for entry in data.get("windows", ()) if isinstance(data.get("windows"), list) else ():
            if isinstance(entry, Mapping):
                if tool == "computer_launch_app" and not entry.get("pid"):
                    entry = {**entry, "pid": data.get("pid")}
                self._remember_window(entry)
        if tool != "computer_window_state":
            return
        window_id, pid = _int(arguments.get("window_id")), _int(arguments.get("pid"))
        if isinstance(data.get("window"), Mapping):
            self._remember_window({"window_id": window_id, "pid": pid, **data["window"]})
        tokens, indices = [], []
        elements = data.get("elements") if isinstance(data.get("elements"), list) else []
        for entry in elements[:_MAX_ELEMENTS]:
            if not isinstance(entry, Mapping):
                continue
            element = Element(_label(entry), _rect(entry.get("frame")))
            token = entry.get("element_token")
            if isinstance(token, str) and token:
                tokens.append((token[:128], element))
            index = entry.get("element_index")
            if isinstance(index, int) and not isinstance(index, bool):
                indices.append((index, element))
        image, mime = images[0] if images else ("", "")
        snapshot_id = data.get("snapshot_id")
        self._snapshots[window_id] = WindowSnapshot(
            window_id, pid, snapshot_id if isinstance(snapshot_id, str) else "", image, mime,
            png_size(image) if mime == "image/png" else None, tuple(tokens), tuple(indices))
        self._snapshots.move_to_end(window_id)
        while len(self._snapshots) > _MAX_SNAPSHOTS:
            self._snapshots.popitem(last=False)

    def _element(self, arguments: Mapping[str, JsonValue]) -> tuple[WindowSnapshot | None, Element | None]:
        token = arguments.get("element_token")
        index = arguments.get("element_index")
        snapshot_id = arguments.get("snapshot_id")
        for snapshot in reversed(self._snapshots.values()):
            if isinstance(token, str) and token:
                element = dict(snapshot.tokens).get(token)
                if element is not None:
                    return snapshot, element
            elif isinstance(index, int) and snapshot_id and snapshot.snapshot_id == snapshot_id:
                return snapshot, dict(snapshot.indices).get(index)
        window_id = _int(arguments.get("window_id"))
        return self._snapshots.get(window_id), None

    def app_name(self, arguments: Mapping[str, JsonValue]) -> str:
        pid, window_id = _int(arguments.get("pid")), _int(arguments.get("window_id"))
        window = self._windows.get(window_id)
        return self._apps.get(pid) or (window.app if window is not None else "")

    def describe(self, tool: str, arguments: Mapping[str, JsonValue], *, own_pid: int) -> ControlTarget:
        """Name and place one computer action; nothing typed is kept."""
        snapshot, element = self._element(arguments)
        window_id = _int(arguments.get("window_id")) or (snapshot.window_id if snapshot is not None else 0)
        window = self._windows.get(window_id)
        pid = _int(arguments.get("pid")) or (window.pid if window is not None else 0) or (snapshot.pid if snapshot else 0)
        app = self._apps.get(pid) or (window.app if window is not None else "")
        if tool == "computer_launch_app":
            label = safe_phrase(arguments.get("name") or arguments.get("bundle_id") or "", limit=36)
        elif tool == "computer_key":
            modifiers = arguments.get("modifiers")
            keys = [*(modifiers if isinstance(modifiers, list) else ()), arguments.get("key")]
            names = [key for key in keys if isinstance(key, str) and KEY_NAME.fullmatch(key)]
            label = "+".join(names) if len(names) == len(keys) and len(names) <= 5 else ""
        else:
            label = element.label if element is not None else ""
        blender = bool(own_pid) and pid == own_pid
        desktop = not any(arguments.get(key) is not None for key in _WINDOW_KEYS)
        pixel = arguments.get("element_token") is None and arguments.get("element_index") is None
        foreground = arguments.get("delivery_mode") == "foreground"
        takes_pointer = (tool == "computer_move" or foreground
                         or (tool in _PIXEL_TOOLS and (desktop or blender) and pixel)
                         or (blender and tool in {"computer_type", "computer_key"}))
        point = None
        if blender and window is not None and window.bounds is not None:
            x, y = _number(arguments.get("x")), _number(arguments.get("y"))
            if tool == "computer_drag":
                x, y = _number(arguments.get("to_x")), _number(arguments.get("to_y"))
            size = snapshot.size if snapshot is not None else None
            if x is not None and y is not None and size:
                # Window-local screenshot pixels to window points.
                point = (x * window.bounds[2] / size[0], y * window.bounds[3] / size[1])
        return ControlTarget(tool, label=label, app=app, window_point=point,
                             window_frame=window.bounds if window is not None else None,
                             takes_pointer=takes_pointer, blender=blender)

    def preview(self, tool: str, arguments: Mapping[str, JsonValue]) -> tuple[str, str, tuple[float, float] | None] | None:
        """The target window's last screenshot and where the action lands on it (0..1)."""
        snapshot, element = self._element(arguments)
        if snapshot is None or not snapshot.image:
            return None
        marker = None
        size = snapshot.size
        if size and element is not None and element.frame is not None:
            x, y, width, height = element.frame
            marker = ((x + width * .5) / size[0], (y + height * .5) / size[1])
        elif size:
            x, y = _number(arguments.get("x")), _number(arguments.get("y"))
            if x is not None and y is not None:
                marker = (x / size[0], y / size[1])
        if marker is not None and not (0. <= marker[0] <= 1. and 0. <= marker[1] <= 1.):
            marker = None
        return snapshot.image, snapshot.mime, marker
