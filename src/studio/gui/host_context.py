"""Resolve a Studio host across Blender's temporary fullscreen Screens.

``screen_full_area`` does not resize the original Area in place.  Blender
switches the Window to a temporary Screen and leaves a placeholder on the
original Screen.  During a live transition that placeholder is ``EMPTY``;
after a fullscreen ``.blend``/startup file is reloaded Blender 5.2 restores it
as a regionless ``INFO`` Area.  Draw and modal code must invalidate a cached
RNA target when the Window/Screen/Area changes, rather than keeping a stale
Area proxy alive.

The resolver is intentionally stateless.  ``AIStudio`` owns the last
``HostResolution`` and validates its identities against the current Screen's
live collections; global Screen discovery is reserved for transitions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import bpy


def _pointer(value: Any) -> int | None:
    """Return a live Blender RNA pointer without manufacturing an identity."""
    if value is None:
        return None
    try:
        pointer = int(value.as_pointer())
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        return None
    return pointer if pointer else None


def _areas(screen: Any) -> tuple[Any, ...]:
    try:
        return tuple(screen.areas)
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        return ()


def _screen_name(screen: Any) -> str:
    try:
        return str(screen.name)
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        return ""


@dataclass(frozen=True, slots=True)
class StudioHost:
    """Stable identity of the Window/Screen/Area that opened one Studio."""

    window_pointer: int
    origin_screen_pointer: int
    origin_area_pointer: int
    origin_screen_name: str
    captured_fullscreen_screen_pointer: int | None = None
    captured_fullscreen_area_pointer: int | None = None


@dataclass(frozen=True, slots=True)
class HostResolution:
    """An immutable snapshot of the live target for one draw or modal call."""

    host: StudioHost
    window: Any
    screen: Any
    area: Any
    region: Any
    fullscreen: bool
    window_pointer: int
    screen_pointer: int
    area_pointer: int
    region_pointer: int


def resolution_matches_context(
    resolution: HostResolution | None,
    context: Any | None,
) -> bool:
    """Check event ownership and live host membership without global discovery."""
    if resolution is None or context is None:
        return False
    try:
        window = context.window
        screen = context.screen
        context_area = context.area
        fullscreen = bool(screen.show_fullscreen)
    except (AttributeError, ReferenceError, RuntimeError):
        return False
    if (
        _pointer(window) != resolution.window_pointer
        or _pointer(screen) != resolution.screen_pointer
        or fullscreen != resolution.fullscreen
    ):
        return False

    if context_area is not None and _pointer(context_area) != resolution.area_pointer:
        return False
    # Joining areas can free an Area without changing the Screen pointer.
    # Never use cached RNA proxies to prove that their own memory is alive.
    return live_host_region(resolution, window) is not None


def live_host_region(
    resolution: HostResolution | None,
    window: bpy.types.Window,
) -> bpy.types.Region | None:
    """Find the cached host in live collections without touching old proxies."""
    if resolution is None or _pointer(window) != resolution.window_pointer:
        return None
    screen = window.screen
    if _pointer(screen) != resolution.screen_pointer:
        return None
    for area in _areas(screen):
        if _pointer(area) != resolution.area_pointer:
            continue
        if _area_type(area) != "VIEW_3D":
            return None
        for region in area.regions:
            if _pointer(region) == resolution.region_pointer and region.type == "WINDOW":
                return region
        return None
    return None


def capture_studio_host(context: Any | None = None) -> StudioHost | None:
    """Capture a host only from a live View3D WINDOW context.

    Returning ``None`` is intentional for stale RNA objects and for calls
    from another editor.  No ``id()`` fallback is used: Python object identity
    is not a durable Blender RNA identity.
    """
    context = bpy.context if context is None else context
    try:
        window, screen, area = context.window, context.screen, context.area
        area_type = area.type
    except (AttributeError, ReferenceError, RuntimeError):
        return None
    if area_type != "VIEW_3D" or _window_region(area) is None:
        return None
    window_pointer = _pointer(window)
    screen_pointer = _pointer(screen)
    area_pointer = _pointer(area)
    if None in (window_pointer, screen_pointer, area_pointer):
        return None
    try:
        fullscreen = bool(screen.show_fullscreen)
    except (AttributeError, ReferenceError, RuntimeError):
        fullscreen = False
    if fullscreen:
        parent = _fullscreen_parent_screen(screen)
        if parent is None:
            return None
        placeholder_areas = [
            candidate
            for candidate in _areas(parent)
            if _is_fullscreen_placeholder(candidate)
        ]
        if len(placeholder_areas) != 1:
            return None
        origin_area = placeholder_areas[0]
        parent_pointer = _pointer(parent)
        parent_area_pointer = _pointer(origin_area)
        if parent_pointer is None or parent_area_pointer is None:
            return None
        return StudioHost(
            window_pointer=window_pointer,
            origin_screen_pointer=parent_pointer,
            origin_area_pointer=parent_area_pointer,
            origin_screen_name=_screen_name(parent),
            captured_fullscreen_screen_pointer=screen_pointer,
            captured_fullscreen_area_pointer=area_pointer,
        )
    return StudioHost(
        window_pointer=window_pointer,
        origin_screen_pointer=screen_pointer,
        origin_area_pointer=area_pointer,
        origin_screen_name=_screen_name(screen),
    )


def resolve_studio_host(
    host: StudioHost,
    context: Any | None = None,
    *,
    match_event_area: bool = True,
) -> HostResolution | None:
    """Return this host's current View3D/WINDOW target, or ``None`` safely.

    Normal Screens require the exact original screen and Area pointers.  In a
    fullscreen replacement Screen, the source Screen must still contain that
    exact fullscreen placeholder; only then does its live View3D Area represent
    this Studio.  This prevents an instance from taking another View3D in a
    shared Window when Blender has several candidates.

    ``match_event_area=False`` resolves the host independently of the editor
    receiving the current event, for window-level TIMER work.
    """
    context = bpy.context if context is None else context
    try:
        window, screen = context.window, context.screen
        context_area = context.area if match_event_area else None
        fullscreen = bool(screen.show_fullscreen)
    except (AttributeError, ReferenceError, RuntimeError):
        return None
    window_pointer = _pointer(window)
    screen_pointer = _pointer(screen)
    if window_pointer != host.window_pointer or screen_pointer is None:
        return None

    if not fullscreen:
        if screen_pointer != host.origin_screen_pointer:
            return None
        if context_area is None:
            matches = [
                candidate
                for candidate in _areas(screen)
                if _pointer(candidate) == host.origin_area_pointer
            ]
            area = matches[0] if len(matches) == 1 else None
        else:
            area = context_area
            if _pointer(area) != host.origin_area_pointer:
                return None
    else:
        if screen_pointer == host.origin_screen_pointer:
            return None
        captured_screen = screen_pointer == host.captured_fullscreen_screen_pointer
        # The captured startup/live fullscreen target is already scoped to the
        # opening Window and Area.  Do not scan bpy.data.screens on every
        # TIMER/draw callback; only validate the source placeholder for an
        # uncaptured replacement Screen.
        if not captured_screen and not _fullscreen_origin_matches(host, screen):
            return None
        if context_area is None:
            candidates = [
                candidate
                for candidate in _areas(screen)
                if _area_type(candidate) == "VIEW_3D"
                and _window_region(candidate) is not None
            ]
            if captured_screen and host.captured_fullscreen_area_pointer is not None:
                captured = [
                    candidate
                    for candidate in candidates
                    if _pointer(candidate) == host.captured_fullscreen_area_pointer
                ]
                area = captured[0] if len(captured) == 1 else None
            else:
                area = candidates[0] if len(candidates) == 1 else None
        else:
            area = context_area
            if captured_screen:
                if _pointer(area) != host.captured_fullscreen_area_pointer:
                    return None
            else:
                candidates = [
                    candidate
                    for candidate in _areas(screen)
                    if _area_type(candidate) == "VIEW_3D"
                    and _window_region(candidate) is not None
                ]
                if (
                    len(candidates) != 1
                    or _pointer(area) != _pointer(candidates[0])
                ):
                    return None

    try:
        if area.type != "VIEW_3D":
            return None
    except (AttributeError, ReferenceError, RuntimeError):
        return None
    area_pointer = _pointer(area)
    if area_pointer is None:
        return None
    region = _window_region(area)
    region_pointer = _pointer(region)
    if region is None or region_pointer is None:
        return None
    return HostResolution(
        host=host,
        window=window,
        screen=screen,
        area=area,
        region=region,
        fullscreen=fullscreen,
        window_pointer=window_pointer,
        screen_pointer=screen_pointer,
        area_pointer=area_pointer,
        region_pointer=region_pointer,
    )


def _window_region(area: Any) -> Any | None:
    regions = []
    try:
        regions = [region for region in area.regions if region.type == "WINDOW"]
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        return None
    # A View3D has one WINDOW region.  Multiple candidates make the target
    # ambiguous rather than selecting an arbitrary region.
    return regions[0] if len(regions) == 1 else None


def _area_type(area: Any) -> str:
    try:
        return str(area.type)
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        return ""


def _area_regions(area: Any) -> tuple[Any, ...] | None:
    try:
        return tuple(area.regions)
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        return None


def _is_fullscreen_placeholder(area: Any) -> bool:
    """Recognize Blender's live and serialized fullscreen source Area."""
    area_type = _area_type(area)
    if area_type == "EMPTY":
        return True
    # A normal Info editor owns regions.  Blender 5.2 uses a regionless INFO
    # slot when loading a file that was saved while an Area was fullscreen.
    return area_type == "INFO" and _area_regions(area) == ()


def _fullscreen_origin_matches(host: StudioHost, fullscreen_screen: Any) -> bool:
    """Validate Blender's source placeholder for this fullscreen Area."""
    origin_screen = _find_origin_screen(host, fullscreen_screen)
    if origin_screen is None:
        return False
    for area in _areas(origin_screen):
        if _pointer(area) != host.origin_area_pointer:
            continue
        return _is_fullscreen_placeholder(area)
    return False


def _find_origin_screen(host: StudioHost, fullscreen_screen: Any) -> Any | None:
    """Find the saved origin Screen, using Blender's generated name as a hint."""
    screens = _live_screens()
    for screen in screens:
        if _pointer(screen) == host.origin_screen_pointer:
            return screen

    # Blender normally names the temporary Screen ``<name>-nonnormal``.  The
    # name never establishes ownership by itself: the exact source Area
    # pointer is still verified by ``_fullscreen_origin_matches``.
    current_name = _screen_name(fullscreen_screen)
    expected_name = host.origin_screen_name
    if current_name.endswith("-nonnormal"):
        candidate_name = current_name[: -len("-nonnormal")]
        if candidate_name == expected_name:
            for screen in screens:
                if _screen_name(screen) == candidate_name:
                    return screen
    return None


def _fullscreen_parent_screen(fullscreen_screen: Any) -> Any | None:
    """Resolve Blender's normal Screen while opening Studio in fullscreen."""
    current_name = _screen_name(fullscreen_screen)
    screens = _live_screens()
    if current_name.endswith("-nonnormal"):
        parent_name = current_name[: -len("-nonnormal")]
        matches = [screen for screen in screens if _screen_name(screen) == parent_name]
        if len(matches) == 1:
            return matches[0]

    # Some Blender builds or renamed workspaces do not retain the generated
    # suffix.  A unique other Screen containing a fullscreen placeholder is
    # still sufficient when capture is scoped to the same active Window.
    current_pointer = _pointer(fullscreen_screen)
    candidates = [
        screen
        for screen in screens
        if _pointer(screen) != current_pointer
        and any(_is_fullscreen_placeholder(area) for area in _areas(screen))
    ]
    return candidates[0] if len(candidates) == 1 else None


def _live_screens() -> tuple[Any, ...]:
    try:
        return tuple(bpy.data.screens)
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        return ()
