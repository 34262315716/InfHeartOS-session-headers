"""On-screen guidance that viewport tools publish and the Studio draws.

A tool publishes what it is doing: a caption beside the pointer, the keys it
accepts and, for scatter, its sources. The Studio draws them with its shared
components inside the scene's safe area and marks the areas it draws. When no
Studio draws the tool's area, the same keys go to Blender's status bar. Text
is translated by the publisher; this module owns no drawing and no bpy data.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic
from typing import TYPE_CHECKING
from zlib import crc32

if TYPE_CHECKING:
    import bpy

_CONSUMER_FRESH_SECONDS = 1.0
# Distinct, theme-neutral hues for scatter source dots, chosen by name so they stay put.
_SOURCE_HUES = ((.36, .75, .45), (.86, .48, .66), (.47, .66, .94), (.93, .66, .30),
                (.62, .55, .92), (.40, .78, .78), (.80, .80, .45), (.86, .40, .40))


def source_color(name: str) -> tuple[float, float, float]:
    return _SOURCE_HUES[crc32(name.encode("utf-8")) % len(_SOURCE_HUES)]


@dataclass(frozen=True)
class HudKey:
    """One shortcut: key caps joined by ``joiner`` and what they do.

    Without key caps it is a note (``icon`` names a Studio icon, ``tone`` "warning" colors it).
    """
    keys: tuple[str, ...]
    label: str
    active: bool = False
    joiner: str = "+"
    icon: str = ""
    tone: str = ""


@dataclass(frozen=True)
class HudCaption:
    """What the pointer will do; ``tone`` and ``badge_tone`` are accent, neutral, warning or danger."""
    title: str
    badge: str = ""
    badge_tone: str = "accent"
    detail: str = ""
    tone: str = "accent"


@dataclass(frozen=True)
class HudSource:
    """A scatter source; ``name`` is the object name the Studio reports back."""
    name: str
    label: str
    color: tuple[float, float, float]


@dataclass(frozen=True)
class HudSources:
    items: tuple[HudSource, ...]
    hint: str = ""
    picking: bool = False
    pick_label: str = ""


@dataclass(frozen=True)
class SceneHud:
    """``area`` is the publishing area's pointer; ``tool`` must stay active while the HUD shows."""
    owner: str
    area: int
    keys: tuple[HudKey, ...] = ()
    caption: HudCaption | None = None
    pointer: tuple[int, int] | None = None
    sources: HudSources | None = None
    tool: str = ""


@dataclass
class _Consumer:
    drawn_at: float
    owns_pointer: Callable[[bpy.types.Event], bool]


@dataclass
class _State:
    huds: dict[str, SceneHud] = field(default_factory=dict)
    consumers: dict[int, _Consumer] = field(default_factory=dict)
    status_owners: dict[int, str] = field(default_factory=dict)
    status_lines: dict[int, str] = field(default_factory=dict)
    requests: dict[str, set[str]] = field(default_factory=dict)


_STATE = _State()


def status_text(hud: SceneHud) -> str:
    """The status-bar line for ``hud`` when no Studio draws its area."""
    parts = []
    if hud.caption is not None:
        parts.append(hud.caption.title + (f" · {hud.caption.badge}" if hud.caption.badge else ""))
    if hud.sources is not None and not hud.sources.items and hud.sources.hint:
        parts.append(hud.sources.hint)
    parts.extend(f"{key.joiner.join(key.keys)}: {key.label}" if key.keys else key.label for key in hud.keys)
    return "    ".join(part for part in parts if part)


def mark_consumer(area: int, owns_pointer: Callable[[bpy.types.Event], bool]) -> None:
    """Called by a Studio each frame it draws ``area``."""
    _STATE.consumers[area] = _Consumer(monotonic(), owns_pointer)


def drop_consumer(area: int) -> None:
    _STATE.consumers.pop(area, None)


def consumed(area: int) -> bool:
    consumer = _STATE.consumers.get(area)
    return consumer is not None and monotonic() - consumer.drawn_at <= _CONSUMER_FRESH_SECONDS


def pointer_over_ui(area: int, event: bpy.types.Event) -> bool:
    """Whether a Studio drawing ``area`` owns the pointer (its panels, cards or HUD)."""
    consumer = _STATE.consumers.get(area)
    if consumer is None or monotonic() - consumer.drawn_at > _CONSUMER_FRESH_SECONDS:
        return False
    try:
        return bool(consumer.owns_pointer(event))
    except (AttributeError, ReferenceError, RuntimeError):
        return False


def publish(context: bpy.types.Context, hud: SceneHud, *, status: bool = True) -> None:
    """Show ``hud``; fall back to the status bar while no Studio draws its area.

    ``status=False`` never touches the status bar: hover hints published while
    Blender draws only make sense beside the pointer.
    """
    _STATE.huds[hud.owner] = hud
    if not status:
        return
    if consumed(hud.area):
        _release_status(context, hud.area, hud.owner)
        return
    workspace = context.workspace
    line = status_text(hud)
    if workspace is not None and (_STATE.status_owners.get(hud.area) != hud.owner
                                  or _STATE.status_lines.get(hud.area) != line):
        workspace.status_text_set(line or None)
        _STATE.status_owners[hud.area] = hud.owner
        _STATE.status_lines[hud.area] = line


def clear(context: bpy.types.Context | None, owner: str) -> None:
    hud = _STATE.huds.pop(owner, None)
    _STATE.requests.pop(owner, None)
    if hud is not None and context is not None:
        _release_status(context, hud.area, owner)


def _release_status(context: bpy.types.Context, area: int, owner: str) -> None:
    if _STATE.status_owners.get(area) != owner:
        return
    _STATE.status_owners.pop(area, None)
    _STATE.status_lines.pop(area, None)
    workspace = context.workspace
    if workspace is not None:
        workspace.status_text_set(None)


def current(area: int) -> tuple[SceneHud, ...]:
    """Published HUDs for ``area``, oldest first."""
    return tuple(hud for hud in _STATE.huds.values() if hud.area == area)


def request(owner: str, name: str) -> None:
    """A Studio asks the publisher to act (for example, start picking a source)."""
    _STATE.requests.setdefault(owner, set()).add(name)


def take_request(owner: str, name: str) -> bool:
    pending = _STATE.requests.get(owner)
    if not pending or name not in pending:
        return False
    pending.discard(name)
    return True


def reset() -> None:
    """Forget every HUD, consumer and request (add-on unregister, file load)."""
    _STATE.huds.clear()
    _STATE.consumers.clear()
    _STATE.status_owners.clear()
    _STATE.status_lines.clear()
    _STATE.requests.clear()
