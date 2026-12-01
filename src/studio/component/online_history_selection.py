"""Page-owned selection with release-time clicks and reversible marquee gestures."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

Point = tuple[float, float]
Rect = tuple[Point, Point]


def contains(rect: Rect, point: Point) -> bool:
    return rect[0][0] <= point[0] < rect[1][0] and rect[0][1] <= point[1] < rect[1][1]


def intersects(first: Rect, second: Rect) -> bool:
    return (first[0][0] < second[1][0] and first[1][0] > second[0][0]
            and first[0][1] < second[1][1] and first[1][1] > second[0][1])


def ordered_rect(start: Point, end: Point) -> Rect:
    return ((min(start[0], end[0]), min(start[1], end[1])),
            (max(start[0], end[0]), max(start[1], end[1])))


class OnlineHistorySelection:
    """Selection never materializes assets or depends on rendered/visible rows."""

    def __init__(self) -> None:
        self.ordered: tuple[str, ...] = ()
        self.ids: set[str] = set()
        self.anchor = ""
        self.press_key = ""
        self.dragged = False
        self.marquee_start: Point | None = None
        self.marquee_end: Point | None = None
        self.marquee_active = False
        self._before: set[str] = set()
        self._before_anchor = ""
        self._ctrl = False
        self._shift = False

    @property
    def selected(self) -> tuple[str, ...]:
        return tuple(key for key in self.ordered if key in self.ids)

    @property
    def all_selected(self) -> bool:
        return bool(self.ordered) and all(key in self.ids for key in self.ordered)

    @property
    def indeterminate(self) -> bool:
        """Whether the page has a real, but not complete, selection."""
        return bool(self.selected) and not self.all_selected

    @property
    def gesture_active(self) -> bool:
        return bool(self.press_key or self.marquee_start is not None)

    def sync(self, ordered: Iterable[str], *, reset: bool = False) -> None:
        self.end_gesture()
        self.ordered = tuple(dict.fromkeys(ordered))
        if reset:
            self.ids.clear()
            self.anchor = ""
        else:
            self.ids.intersection_update(self.ordered)
            if self.anchor not in self.ordered:
                self.anchor = ""

    def clear(self) -> None:
        self.end_gesture()
        self.ids.clear()
        self.anchor = ""

    def select_all(self) -> None:
        self.end_gesture()
        self.ids = set(self.ordered)
        self.anchor = self.ordered[0] if self.ordered else ""

    def select_one(self, key: str) -> None:
        if key in self.ordered:
            self.end_gesture()
            self.ids = {key}
            self.anchor = key

    def _snapshot(self, ctrl: bool, shift: bool = False) -> None:
        self._before = set(self.ids)
        self._before_anchor = self.anchor
        self._ctrl = ctrl
        self._shift = shift

    def press(self, key: str, *, ctrl: bool = False, shift: bool = False) -> None:
        if key not in self.ordered:
            return
        self.end_gesture()
        self._snapshot(ctrl, shift)
        self.press_key = key
        # A selected batch stays intact until release distinguishes click/drag.
        if key not in self.ids and not ctrl and not shift:
            self.ids = {key}

    def drag_keys(self, key: str) -> tuple[str, ...]:
        if key not in self.ordered:
            return ()
        return self.selected if key in self.ids else (key,)

    def mark_drag(self) -> None:
        if self.press_key:
            self.dragged = True
            self.ids = set(self.drag_keys(self.press_key))

    def release_click(self, key: str) -> None:
        if self.press_key != key or self.dragged:
            self.end_gesture()
            return
        self.ids = set(self._before)
        anchor = self._before_anchor
        if self._shift and anchor in self.ordered:
            low, high = sorted((self.ordered.index(anchor), self.ordered.index(key)))
            self.ids.update(self.ordered[low:high + 1])
            self.anchor = key
        elif self._ctrl:
            if key in self.ids:
                self.ids.remove(key)
            else:
                self.ids.add(key)
            self.anchor = key
        else:
            self.ids = {key}
            self.anchor = key
        self.end_gesture()

    def begin_marquee(self, start: Point, *, ctrl: bool = False) -> None:
        self.end_gesture()
        self._snapshot(ctrl)
        self.marquee_start = start
        self.marquee_end = start

    def update_marquee(self, end: Point, rects: Mapping[str, Rect], *, active: bool) -> None:
        if self.marquee_start is None:
            return
        self.marquee_end = end
        self.marquee_active = self.marquee_active or active
        if not self.marquee_active:
            return
        rect = ordered_rect(self.marquee_start, end)
        hit = {key for key, bounds in rects.items() if intersects(rect, bounds)}
        self.ids = (self._before | hit) if self._ctrl else hit

    def finish_marquee(self) -> None:
        if not self.marquee_active and not self._ctrl:
            self.ids.clear()
        self.end_gesture()

    def cancel(self) -> None:
        if self.gesture_active:
            self.ids = set(self._before)
            self.anchor = self._before_anchor
            self.end_gesture()
        else:
            self.clear()

    def end_gesture(self) -> None:
        self.press_key = ""
        self.dragged = False
        self.marquee_start = None
        self.marquee_end = None
        self.marquee_active = False
