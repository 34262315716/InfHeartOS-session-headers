"""Opt-in record of interface text drawn with an ellipsis, for native acceptance runs.

Interface text (a translated label) should wrap or fit, never lose its end to
"…"; user content (file, model and conversation names) may be ellipsized and
shows the whole value on hover. Validations call ``start()``, exercise the
surfaces, then fail on ``offenders()``. Off by default: the fit helpers pay one
boolean check per ellipsized line.
"""
from __future__ import annotations

from dataclasses import dataclass
import sys

enabled = False
_records: dict[tuple[str, str], "Truncation"] = {}


@dataclass(frozen=True)
class Truncation:
    text: str
    source: str
    width: float
    needed: float
    site: str


def start() -> None:
    """Record from now on; the shared fit helpers report through their observers."""
    global enabled
    from . import paint, scene_surfaces
    enabled = True
    _records.clear()
    paint.TRUNCATION_OBSERVER = scene_surfaces.TRUNCATION_OBSERVER = note


def stop() -> None:
    global enabled
    from . import paint, scene_surfaces
    enabled = False
    paint.TRUNCATION_OBSERVER = scene_surfaces.TRUNCATION_OBSERVER = None


def records() -> tuple[Truncation, ...]:
    return tuple(_records.values())


def offenders() -> tuple[Truncation, ...]:
    """Ellipsized interface text: strings that went through ``_T``."""
    return tuple(record for record in _records.values() if record.source)


def note(text: str, width: float, needed: float) -> None:
    """Record one ellipsized line; ``text`` is the full value the helper received."""
    if not enabled:
        return
    source = str(getattr(text, "source", "") or "")
    # note <- fit helper <- draw helper (or the caller) <- the surface.
    frame = sys._getframe(2)
    while frame.f_back is not None and frame.f_code.co_filename.endswith(("/gui/paint.py", "/gui/scene_surfaces.py")):
        frame = frame.f_back
    site = f"{frame.f_code.co_filename.rsplit('/src/', 1)[-1]}:{frame.f_lineno}"
    key = (str(text), site)
    previous = _records.get(key)
    if previous is None or needed - width > previous.needed - previous.width:
        _records[key] = Truncation(str(text), source, float(width), float(needed), site)
