"""Readable conversation text and cached geometry, independent of the UI host."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
import unicodedata


@dataclass(frozen=True, slots=True)
class SelectionRun:
    start: int
    end: int
    x: float
    y: float
    h: float
    advances: tuple[float, ...]
    atomic: bool = False

    @property
    def width(self):
        return self.advances[-1] if self.advances else 0.0

    def hit(self, x):
        local = x - self.x
        if self.atomic:
            return self.start if local < self.width * .5 else self.end
        index = bisect_left(self.advances, local)
        if 0 < index < len(self.advances):
            if local - self.advances[index - 1] < self.advances[index] - local:
                index -= 1
        return min(self.end, self.start + max(0, index))


@dataclass(frozen=True, slots=True)
class SelectionDocument:
    text: str
    runs: tuple[SelectionRun, ...]

    def hit(self, x, y):
        if not self.runs:
            return 0
        # Called only for pointer gestures; idle replay never measures text.
        vertical = lambda run: max(run.y - y, y - run.y - run.h, 0.0)
        distance = min(vertical(run) for run in self.runs)
        row = [run for run in self.runs if vertical(run) == distance]
        run = min(row, key=lambda item: max(item.x - x, x - item.x - item.width, 0.0))
        return run.hit(x)

    def rectangles(self, start, end):
        start, end = sorted((start, end))
        if start == end:
            return
        for run in self.runs:
            lo, hi = max(start, run.start), min(end, run.end)
            if lo >= hi:
                continue
            left = 0.0 if run.atomic else run.advances[lo - run.start]
            right = run.width if run.atomic else run.advances[hi - run.start]
            yield (run.x + left, run.y), (run.x + right, run.y + run.h)

    def word(self, index):
        for run in self.runs:
            if run.atomic and run.start <= index < run.end:
                return run.start, run.end
        if not self.text:
            return 0, 0
        index = min(max(0, index), len(self.text) - 1)
        def category(char):
            if char.isspace():
                return "space"
            if "\u3400" <= char <= "\u9fff":
                return "cjk"
            return "word" if char.isalnum() or char == "_" or unicodedata.combining(char) else "punctuation"
        kind = category(self.text[index])
        if kind == "cjk":
            return index, index + 1
        lo, hi = index, index + 1
        while lo > 0 and category(self.text[lo - 1]) == kind:
            lo -= 1
        while hi < len(self.text) and category(self.text[hi]) == kind:
            hi += 1
        return lo, hi

    def paragraph(self, index):
        return self.text.rfind("\n", 0, index) + 1, self.text.find("\n", index) if "\n" in self.text[index:] else len(self.text)


class SelectionState:
    def __init__(self):
        self.clear()

    def clear(self):
        self.key = None
        self.document = SelectionDocument("", ())
        self.anchor = self.focus = 0
        self.dragging = False
        self.moved = False
        self.unit = "character"
        self.initial_range = (0, 0)

    @property
    def bounds(self):
        lo, hi = sorted((self.anchor, self.focus))
        if lo != hi:
            for run in self.document.runs:
                if run.atomic and run.start < hi and run.end > lo:
                    lo, hi = min(lo, run.start), max(hi, run.end)
        return lo, hi

    @property
    def selected_text(self):
        lo, hi = self.bounds
        return self.document.text[lo:hi]

    def sync(self, key, document):
        if self.key != key:
            return
        if document is self.document:
            return
        old_text = self.document.text
        if document.text != old_text and not document.text.startswith(old_text):
            # Closing Markdown delimiters can rewrite the streaming tail's
            # readable projection while an earlier selection stays intact.
            end = max(self.anchor, self.focus)
            if document.text[:end] != old_text[:end]:
                self.clear()
                return
        self.document = document

    def begin(self, key, document, index, *, clicks=1, extend=False):
        previous = self.key == key
        self.key, self.document = key, document
        self.dragging, self.moved = True, False
        self.unit = "paragraph" if clicks >= 3 else "word" if clicks == 2 else "character"
        if self.unit == "character":
            self.anchor = self.anchor if extend and previous else index
            self.focus = index
        else:
            self.anchor, self.focus = getattr(document, self.unit)(index)
        self.initial_range = (self.anchor, self.focus)

    def extend(self, index):
        self.moved = True
        if self.unit == "character":
            self.focus = index
        else:
            lo, hi = getattr(self.document, self.unit)(index)
            first, last = self.initial_range
            self.anchor, self.focus = (last, lo) if index < first else (first, hi)
