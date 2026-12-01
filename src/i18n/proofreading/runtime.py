"""Opt-in translation preview and exact drawn-label identity. No Blender dependency."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from collections.abc import Iterator
import threading

from .model import identity


class DisplayText(str):
    def __new__(cls, value: str, source: str, context: str | None) -> DisplayText:
        result = super().__new__(cls, value)
        result.source, result.context = source, context
        return result

    def format(self, *args: str | int | float, **kwargs: str | int | float) -> DisplayText:
        return DisplayText(super().format(*args, **kwargs), self.source, self.context)

    def record_geometry(self, rect: tuple[float, float, float, float], hoverable: bool) -> None:
        record(self, rect, hoverable)


@dataclass(frozen=True)
class DrawnLabel:
    id: str
    rect: tuple[float, float, float, float]
    hoverable: bool


enabled = False
picking = False
preview = False
owner_thread = 0
paused = 0
values: dict[tuple[str | None, str], str] = {}
drawn: list[DrawnLabel] = []
target = ""


def active() -> bool:
    return enabled and not paused and threading.get_ident() == owner_thread


def start() -> None:
    global enabled, owner_thread
    enabled, owner_thread = True, threading.get_ident()


def stop() -> None:
    global enabled, picking, preview, target
    enabled = picking = preview = False
    target = ""
    values.clear()
    drawn.clear()


@contextmanager
def suspend() -> Iterator[None]:
    global paused
    paused += 1
    try:
        yield
    finally:
        paused -= 1


def translated(source: str, context: str | None, normal: str) -> str:
    if not active():
        return normal
    text = values.get((context, source), values.get((None, source), normal)) if preview else normal
    return DisplayText(text, source, context)


def suppress_action() -> bool:
    return picking and active()


def record(text: str, rect: tuple[float, float, float, float], hoverable: bool) -> None:
    if active() and isinstance(text, DisplayText) and rect[2] > rect[0] and rect[3] > rect[1]:
        drawn.append(DrawnLabel(identity("ui", text.context, text.source), rect, hoverable))


def at_pointer(point: tuple[float, float]) -> DrawnLabel | None:
    return next((row for row in reversed(drawn) if row.hoverable and
                 row.rect[0] <= point[0] <= row.rect[2] and row.rect[1] <= point[1] <= row.rect[3]), None)
