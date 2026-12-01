"""Scale the selection along its box's axes from a corner, an edge or a face (``bas.stretch_object``).

A face stretches one axis, an edge the two beside it; the opposite side stays
where it was. A corner scales evenly by default (``bas_corner_drag``), and
Shift switches between even and free: Shift frees a corner and keeps an edge's
or a face's ratio, as Figma does. Alt scales about the centre instead of the
opposite side. Both can change mid-drag. The pointer's motion maps to the axes
through ``utils/handle_layout.stretch_factors``. One object stretches in its
own axes, several in their shared world box, each along its own axes so a
turned object never shears. Ctrl snaps to whole tenths, Esc or a right-click
puts everything back; the whole drag is one undo step.
"""
from __future__ import annotations

import bpy
from bpy.props import IntVectorProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Matrix, Vector

from ._compat import poll_bas_place_operators
from .stretch_box import selection_box, stretch_matrix, stretchable
from ..i18n import _T
from ..utils import scene_hud
from ..utils.handle_layout import StretchHandle, even_factors, is_corner, keeps_ratio, stretch_factors
from ..utils.ime_event import is_ime_event
from ..utils.scene_tools import TRANSFORM_TOOL
from ..utils import stretch_state
from ..utils.transform_drag import object_alive

_AXIS_NAMES = ("width", "depth", "height")
_HUD_OWNER = "place"
_MODIFIER_KEYS = frozenset({"LEFT_CTRL", "RIGHT_CTRL", "LEFT_SHIFT", "RIGHT_SHIFT", "LEFT_ALT", "RIGHT_ALT"})


def modifier_hint(corner: bool) -> str:
    """A handle's hover detail: what Shift and Alt do on it."""
    # Key names, not ⇧/⌥: the Studio's fonts have no glyph for ⌥.
    if corner and stretch_state.corners_even():
        return _T("Shift: stretch freely · Alt: from the centre")
    return _T("Shift: keep ratio · Alt: from the centre")


def modifier_keys(sides, flat, *, shift: bool, alt: bool, ctrl: bool, even_default: bool,
                  ) -> tuple[scene_hud.HudKey, ...]:
    """The drag's keys: Shift names what it switches to for this handle, Alt the centre."""
    corner = is_corner(sides, flat)
    shift_label = (_T("Stretch freely") if corner and even_default else _T("Keep ratio"))
    return (scene_hud.HudKey(("Shift",), shift_label, active=shift),
            scene_hud.HudKey(("Alt",), _T("From the centre"), active=alt),
            scene_hud.HudKey(("Ctrl",), _T("Snap"), active=ctrl),
            scene_hud.HudKey(("Esc",), _T("Cancel")))


def _decompose_stretch(matrix: Matrix, stretch: Matrix) -> Matrix:
    """``stretch @ matrix`` without shear: each object stretches along its own axes by how much the stretch
    lengthens them, keeping its turn, and its origin moves as the stretch moves it."""
    location, rotation, scale = matrix.decompose()
    linear = stretch.to_3x3()
    rot = rotation.to_matrix()
    new_scale = Vector(tuple(scale[axis] * (linear @ rot.col[axis]).length for axis in range(3)))
    return Matrix.LocRotScale(stretch @ location, rotation, new_scale)


class BAS_OT_stretch_object(bpy.types.Operator):
    """Scale along the box's axes from this corner, edge or face; Shift switches even and free, Alt scales about the centre"""
    bl_idname = "bas.stretch_object"
    bl_label = "Stretch"
    bl_options = {"REGISTER", "UNDO"}

    sides: IntVectorProperty(size=3, default=(0, 0, 1), min=-1, max=1, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return poll_bas_place_operators(context) and bool(stretchable(context))

    def invoke(self, context, event):
        self._objects = stretchable(context)
        box = selection_box(self._objects)
        handle = StretchHandle("face", tuple(int(side) for side in self.sides))
        flat = box.flat if box is not None else (True, True, True)
        sides = tuple(0 if flat[axis] else side for axis, side in enumerate(handle.sides))
        if box is None or not any(sides) or context.region_data is None:
            return {"CANCELLED"}
        self._box, self._sides, self._flat = box, sides, flat
        handle = StretchHandle("face", sides)
        self._anchor = box.anchor(handle)
        self._centre = box.point((.5, .5, .5))
        self._even_default = stretch_state.corners_even()
        self._even = self._centred = False
        self._start = {obj: obj.matrix_world.copy() for obj in self._objects}
        self._press = (event.mouse_region_x, event.mouse_region_y)
        # How far one world unit along each stretched axis moves the handle on screen, measured once.
        grab = box.handle_point(handle)
        here = location_3d_to_region_2d(context.region, context.region_data, grab)
        self._screen_axes = []
        for axis in range(3):
            there = (location_3d_to_region_2d(context.region, context.region_data, grab + box.axes[axis] * .01)
                     if sides[axis] and here is not None else None)
            self._screen_axes.append(((there.x - here.x) / .01, (there.y - here.y) / .01) if there is not None else None)
        self._factors = (1.0, 1.0, 1.0)
        self._area = context.area
        stretch_state.set_dragging(True)
        context.window_manager.modal_handler_add(self)
        self._apply(context, event)
        return {"RUNNING_MODAL"}

    def _apply(self, context, event) -> None:
        drag = (event.mouse_region_x - self._press[0], event.mouse_region_y - self._press[1])
        self._even = keeps_ratio(self._sides, bool(event.shift), corners_even=self._even_default, flat=self._flat)
        self._centred = bool(event.alt)
        factors = stretch_factors(self._screen_axes, self._box.extents, self._sides, drag,
                                  snap=bool(event.ctrl), centred=self._centred)
        self._factors = even_factors(factors, self._sides, self._flat) if self._even else factors
        stretch = stretch_matrix(self._box, self._centre if self._centred else self._anchor, self._factors)
        for obj, start in self._start.items():
            obj.matrix_world = _decompose_stretch(start, stretch)
        context.view_layer.update()
        self._publish(context, event)

    def _publish(self, context, event) -> None:
        if self._area is None:
            return
        if self._even:
            moving = next(axis for axis in range(3) if self._sides[axis])
            title = _T("Scale evenly · {percent}%").format(percent=round(self._factors[moving] * 100))
        else:
            parts = [_T("{axis} {percent}%").format(axis=_T(_AXIS_NAMES[axis]),
                                                   percent=round(self._factors[axis] * 100))
                     for axis in range(3) if self._sides[axis]]
            title = _T("Stretch · {parts}").format(parts=" · ".join(parts))
        detail = _T("The centre stays put") if self._centred else _T("The opposite side stays put")
        caption = scene_hud.HudCaption(title, detail=detail, tone="neutral")
        keys = modifier_keys(self._sides, self._flat, shift=event.shift, alt=event.alt, ctrl=event.ctrl,
                             even_default=self._even_default)
        scene_hud.publish(context, scene_hud.SceneHud(_HUD_OWNER, self._area.as_pointer(), keys, caption,
                                                      (event.mouse_x, event.mouse_y), tool=TRANSFORM_TOOL))

    def _end(self, context) -> None:
        stretch_state.set_dragging(False)
        scene_hud.clear(context, _HUD_OWNER)
        if self._area is not None:
            self._area.tag_redraw()

    def modal(self, context, event):
        if is_ime_event(event):
            return {"PASS_THROUGH"}
        if not all(object_alive(obj) for obj in self._start):
            # An object it stretches was removed under it (by a timer, say): the others stay as stretched.
            self._end(context)
            return {"FINISHED"}
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            for obj, start in self._start.items():
                obj.matrix_world = start
            context.view_layer.update()
            self._end(context)
            return {"CANCELLED"}
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            self._end(context)
            return {"FINISHED"}
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"} or event.type in _MODIFIER_KEYS:
            self._apply(context, event)
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        self._end(context)


classes = (BAS_OT_stretch_object,)

register, unregister = bpy.utils.register_classes_factory(classes)
