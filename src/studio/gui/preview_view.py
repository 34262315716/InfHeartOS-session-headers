"""The 3D view model previews draw through: a private SpaceView3D no window shows.

``GPUOffScreen.draw_view3d`` takes its look from a SpaceView3D. Borrowing the
user's view meant writing its shading before every frame and putting it back,
and changing a view's shading type restarts that view's own EEVEE or Cycles
render: previews ran at about 30 FPS while the user's view showed Material
Preview or Rendered. Previews instead keep their settings on a view no window
shows, an inactive editor of another area (an area keeps the editors it showed
before). Its settings are written when they change; user views never are.

The private view stays in its area, and in saved files, as an inactive
editor. It gets its own values back before saves, once previews leave it idle,
and when the user switches its area to the 3D Viewport, after which it is
theirs. A marker lets later sessions reuse it instead of adding another.
Where the screen has no other area for it (an area maximized on its own),
previews borrow the user's view for each frame as before.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
import time

import bpy
from bpy.app.handlers import persistent

from ...logger import logger

ViewValue = bool | float | str | tuple[float, ...]
# (owner, property, value); the owner is "shading", "overlay" or "space".
Setting = tuple[str, str, ViewValue]
# (owner, property, shading type); the type only for type-dependent properties.
Key = tuple[str, str, str]

# Every property previews set, the shading type first: type-dependent properties follow it.
FIELDS = (("shading", "type"), ("shading", "light"), ("shading", "color_type"), ("shading", "single_color"),
          ("shading", "show_shadows"), ("shading", "show_cavity"), ("shading", "show_object_outline"),
          ("shading", "show_xray"), ("shading", "show_backface_culling"), ("shading", "background_type"),
          ("shading", "background_color"), ("shading", "use_scene_world"), ("shading", "use_scene_lights"),
          ("shading", "studio_light"), ("shading", "studiolight_rotate_z"), ("shading", "studiolight_intensity"),
          ("shading", "studiolight_background_alpha"), ("shading", "render_pass"), ("shading", "use_dof"),
          ("shading", "use_compositor"), ("overlay", "show_overlays"), ("space", "show_gizmo"),
          ("space", "show_object_viewport_mesh"))
# One property per shading type: the Solid studio light, the Material Preview HDRI.
TYPE_DEPENDENT = frozenset({("shading", "studio_light")})
# Editors a private view may stay behind, the most common first; none keeps 3D region data.
HOST_EDITORS = ("PROPERTIES", "OUTLINER", "DOPESHEET_EDITOR", "TEXT_EDITOR", "INFO", "CONSOLE")
# A stereoscopy volume opacity no user picks; previews never show stereo volumes.
MARKER = "stereo_3d_volume_alpha"
MARKER_VALUE = 0.0517
IDLE_SECONDS = 60.0
WATCH_SECONDS = 0.5


@dataclass
class PrivateView:
    """A private view of this session, and what previews changed on it."""
    marker: float
    """The marker property's value before marking."""
    originals: dict[Key, ViewValue] = field(default_factory=dict)
    """Values before previews first replaced them, in that order."""


# By SpaceView3D address: a view at that address still marked is the same view.
_VIEWS: dict[int, PrivateView] = {}
_last_use = 0.0
_unavailable = False


def same(current: ViewValue, value: ViewValue) -> bool:
    """Compare an RNA value with a wanted one; RNA stores floats in single precision."""
    if isinstance(value, float):
        return abs(current - value) <= 1e-6 * max(1.0, abs(value))
    if isinstance(value, tuple):
        return all(abs(a - b) <= 1e-6 for a, b in zip(current, value))
    return current == value


def _owner(space: bpy.types.SpaceView3D, owner: str) -> bpy.types.bpy_struct:
    return space.shading if owner == "shading" else space.overlay if owner == "overlay" else space


def _value(struct: bpy.types.bpy_struct, name: str) -> ViewValue:
    value = getattr(struct, name)
    return value if isinstance(value, (bool, float, str)) else tuple(value)


def _marked(space: bpy.types.SpaceView3D) -> bool:
    return abs(space.stereo_3d_volume_alpha - MARKER_VALUE) <= 1e-6


def _default(owner: str, name: str) -> ViewValue:
    """The property's RNA default, which a new 3D view also has."""
    structs = {"shading": bpy.types.View3DShading, "overlay": bpy.types.View3DOverlay, "space": bpy.types.SpaceView3D}
    prop = structs[owner].bl_rna.properties[name]
    if prop.type != "ENUM" and prop.array_length:
        return tuple(prop.default_array)
    return prop.default


def _apply(space: bpy.types.SpaceView3D, originals: dict[Key, ViewValue], settings: Sequence[Setting]) -> None:
    """Write the settings that differ, remembering each property's value before its first write."""
    for owner, name, value in settings:
        struct = _owner(space, owner)
        current = _value(struct, name)
        if not same(current, value):
            mode = space.shading.type if (owner, name) in TYPE_DEPENDENT else ""
            originals.setdefault((owner, name, mode), current)
            setattr(struct, name, value)


def _restore(space: bpy.types.SpaceView3D, originals: dict[Key, ViewValue]) -> None:
    """Put back what previews replaced, the latest first; a type-dependent property in its own type."""
    for (owner, name, mode), value in reversed(originals.items()):
        if mode and space.shading.type != mode:
            space.shading.type = mode
        struct = _owner(space, owner)
        if not same(_value(struct, name), value):
            setattr(struct, name, value)
    originals.clear()


def _views(screen: bpy.types.Screen) -> Iterator[tuple[bpy.types.Area, bpy.types.SpaceView3D]]:
    for area in screen.areas:
        for space in area.spaces:
            if space.type == "VIEW_3D":
                yield area, space


def _record(space: bpy.types.SpaceView3D) -> PrivateView | None:
    """This session's record of a hidden, marked view; one marked by an earlier session joins it."""
    view = _VIEWS.get(space.as_pointer())
    if not _marked(space):
        if view is not None:
            # Freed with its area, and the address reused by another view.
            del _VIEWS[space.as_pointer()]
        return None
    if view is None:
        # Its values may still be the previews' own (autosaves keep them): give back defaults.
        view = _VIEWS[space.as_pointer()] = PrivateView(float(_default("space", MARKER)))
        view.originals.update(((owner, name, ""), _default(owner, name)) for owner, name in FIELDS
                              if (owner, name) not in TYPE_DEPENDENT)
    return view


def _hand_over(area: bpy.types.Area, space: bpy.types.SpaceView3D, view: PrivateView | None) -> None:
    """The user shows a private view in its area: it gets its own values back and is theirs from now on.

    A view marked by an earlier session (``view`` None) may have been
    adjusted since; it only loses the marker.
    """
    if view is not None:
        _restore(space, view.originals)
        _VIEWS.pop(space.as_pointer(), None)
    space.stereo_3d_volume_alpha = view.marker if view is not None else float(_default("space", MARKER))
    area.tag_redraw()
    logger.info("A model preview view is now the user's 3D Viewport")


def _create(screen: bpy.types.Screen) -> bpy.types.SpaceView3D | None:
    """Keep a new 3D view behind another editor: show it in that area, then switch back at once."""
    areas = sorted((area for area in screen.areas if area.type in HOST_EDITORS
                    and not any(space.type == "VIEW_3D" for space in area.spaces)),
                   key=lambda area: HOST_EDITORS.index(area.type))
    if not areas:
        return None
    area = areas[0]
    shown = area.ui_type
    try:
        area.ui_type = "VIEW_3D"
    finally:
        area.ui_type = shown
    space = next((space for space in area.spaces if space.type == "VIEW_3D"), None)
    if space is None or area.type == "VIEW_3D" or area.ui_type != shown:
        raise RuntimeError(f"Could not keep a 3D view behind the {shown} editor")
    _VIEWS[space.as_pointer()] = PrivateView(space.stereo_3d_volume_alpha)
    space.stereo_3d_volume_alpha = MARKER_VALUE
    return space


def private_view(screen: bpy.types.Screen) -> bpy.types.SpaceView3D | None:
    """The screen's private view, or a new one; shown private views are handed over on the way."""
    found = None
    for area, space in _views(screen):
        if area.type == "VIEW_3D":
            view = _VIEWS.get(space.as_pointer())
            if _marked(space):
                _hand_over(area, space, view)
            elif view is not None:
                del _VIEWS[space.as_pointer()]
        elif found is None and _record(space) is not None:
            found = space
    return found if found is not None else _create(screen)


def release() -> None:
    """Give every private view its own values back; previews write theirs again on their next frame."""
    found = set()
    for screen in bpy.data.screens:
        for _area, space in _views(screen):
            view = _VIEWS.get(space.as_pointer())
            if view is not None and _marked(space):
                found.add(space.as_pointer())
                _restore(space, view.originals)
    for pointer in set(_VIEWS) - found:
        # Closed with its area.
        del _VIEWS[pointer]


def _watch() -> float | None:
    """While previews use private views: hand over shown ones, and release all once previews are idle."""
    try:
        if time.monotonic() - _last_use > IDLE_SECONDS:
            release()
            return None
        for window in bpy.context.window_manager.windows:
            for area, space in _views(window.screen):
                view = _VIEWS.get(space.as_pointer())
                if area.type == "VIEW_3D" and view is not None and _marked(space):
                    _hand_over(area, space, view)
    except Exception:
        logger.exception("Model preview view check failed")
        return None
    return WATCH_SECONDS


@contextmanager
def _borrowed(space: bpy.types.SpaceView3D, settings: Sequence[Setting]) -> Iterator[None]:
    """Write the user's view for one frame and put it back."""
    originals: dict[Key, ViewValue] = {}
    try:
        _apply(space, originals, settings)
        yield
    finally:
        _restore(space, originals)


@contextmanager
def borrow_view(settings: Sequence[Setting]) -> Iterator[tuple[bpy.types.SpaceView3D, bpy.types.Region]]:
    """A 3D view with ``settings``, and the user's 3D view region, for ``draw_view3d``."""
    global _last_use, _unavailable
    context = bpy.context
    screen = context.screen
    host = context.area if context.area and context.area.type == "VIEW_3D" else next(
        area for area in screen.areas if area.type == "VIEW_3D")
    region = next(region for region in host.regions if region.type == "WINDOW")
    space = None
    if not _unavailable:
        try:
            space = private_view(screen)
        except Exception:
            # Slower previews, never broken ones: borrow the user's view from now on.
            _unavailable = True
            logger.exception("Model previews cannot keep a private 3D view")
    if space is None:
        user = host.spaces.active
        with _borrowed(user, settings):
            yield user, region
        return
    _apply(space, _VIEWS[space.as_pointer()].originals, settings)
    _last_use = time.monotonic()
    if not bpy.app.timers.is_registered(_watch):
        bpy.app.timers.register(_watch, first_interval=WATCH_SECONDS, persistent=True)
    yield space, region


@persistent
def _before_save(*_args) -> None:
    try:
        # Saved files keep private views with their own values.
        release()
    except Exception:
        # Saving must succeed whatever the views meet.
        logger.exception("Could not restore the model preview view before saving")


@persistent
def _before_load(*_args) -> None:
    # The file's screens go; a later session finds its private views by their marker.
    _VIEWS.clear()


def _handlers() -> tuple[tuple[list, Callable[..., None]], ...]:
    return ((bpy.app.handlers.save_pre, _before_save), (bpy.app.handlers.load_pre, _before_load))


def register() -> None:
    for handlers, callback in _handlers():
        if callback not in handlers:
            handlers.append(callback)


def unregister() -> None:
    try:
        release()
    except Exception:
        logger.exception("Could not restore the model preview view")
    _VIEWS.clear()
    if bpy.app.timers.is_registered(_watch):
        bpy.app.timers.unregister(_watch)
    for handlers, callback in _handlers():
        while callback in handlers:
            handlers.remove(callback)
