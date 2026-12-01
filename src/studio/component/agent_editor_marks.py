"""Guide frames, chips and the pointer inside Blender editors outside Studio's viewport, drawn with ``gpu``.

Studio draws with ImGui only inside its own 3D View. When the Agent looked at
another editor, points at one, or a footprint there is replayed, a draw
handler on that editor's space type paints the same marks as the viewport:
the guide frame (glowing inward, since a region cannot paint outside
itself), its chip, a Properties tab in the navigation bar, and the part of
the pointer's glide that crosses the editor. The pointer follows the same
legs and clock as the viewport (``gui/guide_motion.py``) in window pixels, so
its path is continuous across editors. Frames here are static once the
pointer has arrived: editors redraw only while something moves.

Handlers exist only while a mark is visible; presenters hand over every mark
each frame, and handler changes and redraws run on a timer, never inside a
draw callback. Nothing here changes Blender data.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import cos, pi, sin

import blf
import bpy
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector
from mathutils.geometry import tessellate_polygon

from ..agent.visibility.presence import PRESENCE
from ..gui import guide_motion
from ..gui.agent_marks import Color, cursor_shape, ripple
from ..gui.texture import TexturePool


Rect = tuple[float, float, float, float]
Point = tuple[float, float]

# Area.ui_type -> the space type whose draw handler covers it.
_SPACES: dict[str, type[bpy.types.Space]] = {
    "VIEW_3D": bpy.types.SpaceView3D, "PROPERTIES": bpy.types.SpaceProperties,
    "OUTLINER": bpy.types.SpaceOutliner, "IMAGE_EDITOR": bpy.types.SpaceImageEditor,
    "UV": bpy.types.SpaceImageEditor, "ShaderNodeTree": bpy.types.SpaceNodeEditor,
    "GeometryNodeTree": bpy.types.SpaceNodeEditor, "CompositorNodeTree": bpy.types.SpaceNodeEditor,
    "TextureNodeTree": bpy.types.SpaceNodeEditor, "TEXT_EDITOR": bpy.types.SpaceTextEditor,
    "SEQUENCE_EDITOR": bpy.types.SpaceSequenceEditor, "CLIP_EDITOR": bpy.types.SpaceClipEditor,
    "DOPESHEET": bpy.types.SpaceDopeSheetEditor, "TIMELINE": bpy.types.SpaceDopeSheetEditor,
    "FCURVES": bpy.types.SpaceGraphEditor, "DRIVERS": bpy.types.SpaceGraphEditor,
    "NLA_EDITOR": bpy.types.SpaceNLA, "CONSOLE": bpy.types.SpaceConsole, "INFO": bpy.types.SpaceInfo,
    "FILES": bpy.types.SpaceFileBrowser, "ASSETS": bpy.types.SpaceFileBrowser,
    "SPREADSHEET": bpy.types.SpaceSpreadsheet, "PREFERENCES": bpy.types.SpacePreferences,
}
# Regions a mark paints in besides the main one: the Properties tabs live in its navigation bar.
_EXTRA_REGIONS = {bpy.types.SpaceProperties: ("NAVIGATION_BAR",)}
_PLATE = (.078, .082, .094, .92)
_WHITE = (1., 1., 1., 1.)
_INK = (.075, .078, .18, 1.)
_SHADOW = (0., 0., 0., .45)
_REDRAW_SECONDS = 1 / 60
_RIPPLE_SECONDS = .7
# An editor shorter than this (at scale 1) is short: its label goes to the top.
_SHORT = 260.


@dataclass(frozen=True)
class EditorPointer:
    """The guide pointer's glide in window pixels (top-left origin) and the clock time its run began."""

    legs: tuple[guide_motion.Leg, ...]
    started_at: float
    color: Color
    avatar: int = 0
    badge: str = ""
    # (seconds into the run, window point) of each arrival.
    ripples: tuple[tuple[float, Point], ...] = ()


@dataclass(frozen=True)
class EditorMark:
    """A frame and chip on one editor; ``frame_at`` delays them until the pointer arrives.

    ``done`` marks a guide step seen done: the chip shows a check (with the success ``color``).
    The mark's clock runs from ``started_at`` at ``rate`` (a demo's speed); a ``hold`` of zero or
    more stops it there (a demo waiting or paused). Its pointer and frame follow that clock.
    """

    ui_type: str
    area_key: int
    color: Color
    label: str = ""
    number: str = ""
    quiet: bool = False
    started_at: float = 0.
    frame_at: float = 0.
    alpha: float = 1.
    tab: Rect | None = None
    pointer: EditorPointer | None = None
    done: bool = False
    rate: float = 1.
    hold: float = -1.

    def elapsed(self, now: float) -> float:
        """Seconds into the mark's run on its own clock."""
        return self.hold if self.hold >= 0. else (now - self.started_at) * self.rate


def _region_rect(region: bpy.types.Region, window: bpy.types.Window) -> Rect:
    """A region in window pixels with a top-left origin."""
    return float(region.x), float(window.height - region.y - region.height), float(region.width), float(region.height)


def _to_region(point: Point, region: bpy.types.Region, window: bpy.types.Window) -> Point:
    return point[0] - region.x, window.height - point[1] - region.y


def _rounded(x: float, y: float, width: float, height: float, radius: float, segments: int = 6) -> list[Point]:
    """A rounded rectangle's outline, counter-clockwise, in region pixels (bottom-left origin)."""
    radius = max(0., min(radius, width * .5, height * .5))
    corners = ((x + width - radius, y + radius, -pi * .5), (x + width - radius, y + height - radius, 0.),
               (x + radius, y + height - radius, pi * .5), (x + radius, y + radius, pi))
    points: list[Point] = []
    for cx, cy, start in corners:
        for index in range(segments + 1):
            angle = start + pi * .5 * index / segments
            points.append((cx + cos(angle) * radius, cy + sin(angle) * radius))
    return points


def _fill(points: list[Point], color: Color) -> None:
    if len(points) < 3 or color[3] <= 0:
        return
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    triangles = tessellate_polygon([[Vector((x, y, 0.)) for x, y in points]])
    batch = batch_for_shader(shader, "TRIS", {"pos": points}, indices=triangles)
    shader.uniform_float("color", color)
    batch.draw(shader)


def _stroke(points: list[Point], color: Color, width: float, viewport: tuple[float, float], *,
            closed: bool = True) -> None:
    if len(points) < 2 or color[3] <= 0 or width <= 0:
        return
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    batch = batch_for_shader(shader, "LINE_LOOP" if closed else "LINE_STRIP", {"pos": points})
    shader.uniform_float("viewportSize", viewport)
    shader.uniform_float("lineWidth", width)
    shader.uniform_float("color", color)
    batch.draw(shader)


def _circle(centre: Point, radius: float, segments: int = 28) -> list[Point]:
    return [(centre[0] + cos(2 * pi * index / segments) * radius, centre[1] + sin(2 * pi * index / segments) * radius)
            for index in range(segments)]


def _alpha(color: Color, alpha: float) -> Color:
    return color[0], color[1], color[2], color[3] * max(0., min(1., alpha))


def _frame(rect: Rect, color: Color, scale: float, viewport: tuple[float, float], *, quiet: bool,
           alpha: float) -> None:
    """The guide frame glowing inward over ``rect`` (region pixels, bottom-left origin)."""
    x, y, width, height = rect
    radius = 6. * scale
    _fill(_rounded(x, y, width, height, radius), _alpha(color, (.06 if quiet else .08) * alpha))
    edge, ring, glow = 1.5 * scale, 3. * scale, 3.5 * scale
    for inset, thickness, band in ((edge * .5 + ring + glow * .5, glow, .1), (edge * .5 + ring * .5, ring, .22)):
        if width <= inset * 2 or height <= inset * 2:
            continue
        _stroke(_rounded(x + inset, y + inset, width - inset * 2, height - inset * 2, max(0., radius - inset)),
                _alpha(color, band * alpha), thickness, viewport)
    _stroke(_rounded(x, y, width, height, radius), _alpha(color, alpha), edge, viewport)


def _chip(right: float, bottom: float, label: str, number: str, color: Color, scale: float,
          viewport: tuple[float, float], alpha: float, *, done: bool = False) -> None:
    """A chip whose lower-right corner is at (right, bottom) in region pixels; ``done`` leads with a check."""
    font = 0
    blf.size(font, 15. * scale)
    text_width, text_height = blf.dimensions(font, label)
    lead = (31. if number or done else 11.) * scale
    width, height = lead + text_width + 11. * scale, 28. * scale
    x, y = max(4. * scale, right - width), bottom
    outline = _rounded(x, y, width, height, 9. * scale)
    _fill(outline, _alpha(_PLATE, alpha))
    _stroke(outline, _alpha(color, alpha), max(1., scale), viewport)
    middle = y + height * .5
    if done:
        centre = (x + 14. * scale, middle)
        _fill(_circle(centre, 10. * scale), _alpha(color, alpha))
        size = 5. * scale
        _stroke([(centre[0] - size, centre[1]), (centre[0] - size * .3, centre[1] - size * .7),
                 (centre[0] + size, centre[1] + size * .6)], _alpha(_INK, alpha), 2. * scale, viewport, closed=False)
    elif number:
        _fill(_circle((x + 14. * scale, middle), 10. * scale), _alpha(color, alpha))
        blf.size(font, 12. * scale)
        number_width, number_height = blf.dimensions(font, number)
        blf.position(font, x + 14. * scale - number_width * .5, middle - number_height * .5, 0.)
        blf.color(font, *_alpha(_INK, alpha))
        blf.draw(font, number)
        blf.size(font, 15. * scale)
    blf.position(font, x + lead, middle - text_height * .4, 0.)
    blf.color(font, *_alpha(_WHITE, alpha))
    blf.draw(font, label)


def _avatar(texture_id: int, centre: Point, radius: float) -> None:
    texture = TexturePool.get_tex(texture_id) if texture_id else None
    if texture is None:
        return
    shader = gpu.shader.from_builtin("IMAGE")
    segments = 28
    ring = _circle(centre, radius, segments)
    positions = [centre, *ring, ring[0]]
    coords = [(.5, .5)] + [(.5 + cos(2 * pi * index / segments) * .5, .5 - sin(2 * pi * index / segments) * .5)
                           for index in range(segments)] + [(1., .5)]
    batch = batch_for_shader(shader, "TRI_FAN", {"pos": positions, "texCoord": coords})
    shader.uniform_sampler("image", texture)
    batch.draw(shader)


def _pointer(pointer: EditorPointer, elapsed: float, region: bpy.types.Region, window: bpy.types.Window,
             scale: float, viewport: tuple[float, float]) -> None:
    tip = guide_motion.path_point(pointer.legs, elapsed)
    if tip is None:
        return
    for since, point in pointer.ripples:
        for factor, ring_alpha in ripple(since, elapsed):
            _stroke(_circle(_to_region(point, region, window), 32. * scale * factor, 40),
                    _alpha(pointer.color, ring_alpha), 2.5 * scale, viewport)
    for index, (point, dot_alpha) in enumerate(guide_motion.path_trail(pointer.legs, elapsed, scale)):
        x, y = _to_region((point[0] + 4. * scale, point[1] + 6. * scale), region, window)
        _fill(_circle((x, y), (4. - index * .8) * scale, 16), _alpha(pointer.color, dot_alpha))
    shape = [_to_region(point, region, window) for point in cursor_shape(tip, 30. * scale)]
    _fill([(x + 1.5 * scale, y - 2.5 * scale) for x, y in shape], _SHADOW)
    _fill(shape, pointer.color)
    _stroke(shape, _WHITE, 1.6 * scale, viewport)
    centre = _to_region((tip[0] + 22. * scale, tip[1] + 28. * scale), region, window)
    radius = 11. * scale
    _fill(_circle(centre, radius + 2. * scale), pointer.color)
    if pointer.avatar:
        _avatar(pointer.avatar, centre, radius)
    elif pointer.badge:
        _fill(_circle(centre, radius - 1. * scale), (.106, .11, .125, 1.))
        font = 0
        blf.size(font, 11. * scale)
        width, height = blf.dimensions(font, pointer.badge)
        blf.position(font, centre[0] - width * .5, centre[1] - height * .5, 0.)
        blf.color(font, *_WHITE)
        blf.draw(font, pointer.badge)


class EditorMarks:
    """One shared set of handlers for every Studio viewport."""

    def __init__(self) -> None:
        self._owners: dict[int, tuple[tuple[EditorMark, ...], int]] = {}
        self._marks: tuple[EditorMark, ...] = ()
        self._hosts: frozenset[int] = frozenset()
        self._handles: dict[tuple[type[bpy.types.Space], str], object] = {}
        self._pending = False
        self._animating = False
        self._animate_until = 0.

    def update(self, owner: int, marks: tuple[EditorMark, ...], host_key: int) -> None:
        """A presenter's editor marks this frame; changes apply on the next timer tick."""
        previous = self._owners.get(owner)
        if previous is not None and previous == (marks, host_key):
            return
        if not marks and previous is None:
            return
        if marks:
            self._owners[owner] = (tuple(marks), host_key)
        else:
            self._owners.pop(owner, None)
        self._schedule()

    def release(self, owner: int) -> None:
        if self._owners.pop(owner, None) is not None:
            self._schedule()

    @property
    def handles(self) -> tuple[tuple[str, str], ...]:
        return tuple(sorted((space.__name__, region) for space, region in self._handles))

    def _schedule(self) -> None:
        if not self._pending:
            self._pending = True
            bpy.app.timers.register(self._sync, first_interval=0.0)

    def _sync(self) -> None:
        self._pending = False
        marks = tuple(mark for owner_marks, _host in self._owners.values() for mark in owner_marks)
        hosts = frozenset(host for _marks, host in self._owners.values())
        changed = {mark.ui_type for mark in marks} | {mark.ui_type for mark in self._marks}
        self._marks, self._hosts = marks, hosts
        wanted = set()
        for mark in marks:
            space = _SPACES.get(mark.ui_type)
            if space is None:
                continue
            wanted.add((space, "WINDOW"))
            wanted.update((space, region) for region in _EXTRA_REGIONS.get(space, ()))
            if mark.pointer is not None:
                # A hand also crosses the header, where the editor-type button is.
                wanted.add((space, "HEADER"))
        for key in [key for key in self._handles if key not in wanted]:
            key[0].draw_handler_remove(self._handles.pop(key), key[1])
        for space, region in wanted - set(self._handles):
            self._handles[(space, region)] = space.draw_handler_add(self._draw, (), region, "POST_PIXEL")
        self._redraw(changed)
        ends = [mark.started_at + max(mark.frame_at, guide_motion.path_end(mark.pointer.legs) if mark.pointer else 0.)
                / max(mark.rate, .01) + guide_motion.SWEEP_SECONDS + _RIPPLE_SECONDS for mark in marks
                if mark.hold < 0.]
        self._animate_until = max(ends, default=0.)
        if self._animate_until > PRESENCE.now() and not self._animating:
            self._animating = True
            bpy.app.timers.register(self._animate, first_interval=_REDRAW_SECONDS)
        return None

    def _animate(self) -> float | None:
        """Keep the marked editors redrawing while a pointer glides through them."""
        self._redraw({mark.ui_type for mark in self._marks})
        if PRESENCE.now() > self._animate_until or not self._marks:
            self._animating = False
            return None
        return _REDRAW_SECONDS

    @staticmethod
    def _redraw(ui_types: set[str]) -> None:
        if not ui_types:
            return
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.ui_type in ui_types:
                    area.tag_redraw()

    def _draw(self) -> None:
        context = bpy.context
        area, region, window = context.area, context.region, context.window
        if area is None or region is None or window is None or area.as_pointer() in self._hosts:
            return
        pointer_key = area.as_pointer()
        marks = [mark for mark in self._marks if mark.ui_type == area.ui_type
                 and (not mark.area_key or mark.area_key == pointer_key)]
        if not marks:
            return
        scale = context.preferences.system.ui_scale
        viewport = (float(region.width), float(region.height))
        now = PRESENCE.now()
        gpu.state.blend_set("ALPHA")
        try:
            for mark in marks:
                elapsed = mark.elapsed(now)
                arrived = elapsed >= mark.frame_at
                if region.type == "WINDOW" and arrived and mark.alpha > 0:
                    inset = 4. * scale
                    _frame((inset, inset, region.width - inset * 2, region.height - inset * 2), mark.color, scale,
                           viewport, quiet=mark.quiet, alpha=mark.alpha)
                    if mark.label:
                        # A short editor keeps its label at the top, clear of the buttons a hand clicks below.
                        bottom = (region.height - 40. * scale if region.height < _SHORT * scale and mark.pointer
                                  else 12. * scale)
                        _chip(region.width - 12. * scale, bottom, mark.label, mark.number, mark.color, scale,
                              viewport, mark.alpha, done=mark.done)
                if region.type == "NAVIGATION_BAR" and mark.tab is not None and arrived:
                    x, y = _to_region((mark.tab[0], mark.tab[1] + mark.tab[3]), region, window)
                    _frame((x, y, mark.tab[2], mark.tab[3]), mark.color, scale, viewport, quiet=False,
                           alpha=mark.alpha)
                if mark.pointer is not None:
                    _pointer(mark.pointer, elapsed, region, window, scale, viewport)
        finally:
            gpu.state.blend_set("NONE")

    def close(self) -> None:
        for (space, region), handle in list(self._handles.items()):
            space.draw_handler_remove(handle, region)
        self._handles.clear()
        self._owners.clear()
        self._marks = ()


EDITOR_MARKS = EditorMarks()
