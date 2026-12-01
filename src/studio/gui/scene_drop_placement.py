"""Immutable release-time placement; capturing it never changes scene data.

Alignment is resolved here with the same rule as the place tool: model
surfaces follow the preference, boards keep an upright model in front of them
(``push``) and take a dropped picture as a new layer in front (``layer``); a
picture over an upright model face sticks to it like a poster (``stick``).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING

from mathutils import Vector

from ...utils import get_pref
from ...utils.board_mode import is_board_view
from ...utils.move_event import ray_cast
from ...utils.placement_alignment import (
    BOARD_CLEARANCE, SURFACE_BOARD, SURFACE_GROUND, facing_normal, floor_below, follows_surface, resolve_rest,
    sticks_to_face, surface_kind,
)

if TYPE_CHECKING:
    import bpy


@dataclass(frozen=True)
class SceneDropPlacement:
    location: tuple[float, float, float]
    normal: tuple[float, float, float]
    align_to_normal: bool = False
    ground: bool = False
    # The release view as (rotation w, x, y, z, distance); empty when no 3D view was available.
    view: tuple[float, ...] = ()
    # Unit direction to move an upright asset out in front of the board under the pointer.
    push: tuple[float, ...] = ()
    # A board the dropped picture becomes a new layer in front of.
    layer: str = ""
    # The dropped picture sticks to the upright model face under the pointer, facing ``normal``.
    stick: bool = False
    # Where the pointer really hit when the asset stands in front of a board (preview only).
    pointer: tuple[float, ...] = ()
    # The wheel's turn in radians about the landing's up axis (the followed normal, else Z).
    spin: float = 0.0

    @property
    def spins(self) -> bool:
        """Whether the wheel turns this landing: layers, face-stuck pictures and view-facing boards keep the
        orientation their target gives them."""
        return not (self.layer or self.stick)

    def with_spin(self, spin: float) -> SceneDropPlacement:
        return replace(self, spin=spin) if self.spins else self

    def to_json(self) -> str:
        return json.dumps({"version": 1, "location": self.location, "normal": self.normal,
                           "align_to_normal": self.align_to_normal, "ground": self.ground,
                           "view": self.view, "push": self.push, "layer": self.layer,
                           "stick": self.stick, "pointer": self.pointer, "spin": self.spin},
                          separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_json(cls, value: str) -> SceneDropPlacement:
        try:
            data = json.loads(value)
            if not isinstance(data, dict) or data.get("version") != 1:
                raise ValueError("Invalid scene drop placement")
            vectors = []
            for name in ("location", "normal"):
                coordinates = data[name]
                if (not isinstance(coordinates, list) or len(coordinates) != 3
                        or any(type(number) not in {int, float} or not math.isfinite(number)
                               for number in coordinates)):
                    raise ValueError("Invalid scene drop placement")
                vectors.append(tuple(float(number) for number in coordinates))
            if not any(vectors[1]):
                raise ValueError("Invalid scene drop placement")
            if type(data["align_to_normal"]) is not bool or type(data["ground"]) is not bool:
                raise ValueError("Invalid scene drop placement")
            view = data.get("view", [])
            if (not isinstance(view, list) or len(view) not in (0, 5)
                    or any(type(number) not in {int, float} or not math.isfinite(number) for number in view)):
                raise ValueError("Invalid scene drop placement")
            push = data.get("push", [])
            if (not isinstance(push, list) or len(push) not in (0, 3)
                    or any(type(number) not in {int, float} or not math.isfinite(number) for number in push)):
                raise ValueError("Invalid scene drop placement")
            layer = data.get("layer", "")
            if not isinstance(layer, str):
                raise ValueError("Invalid scene drop placement")
            stick = data.get("stick", False)
            pointer = data.get("pointer", [])
            if (type(stick) is not bool or not isinstance(pointer, list) or len(pointer) not in (0, 3)
                    or any(type(number) not in {int, float} or not math.isfinite(number) for number in pointer)):
                raise ValueError("Invalid scene drop placement")
            spin = data.get("spin", 0.0)
            if type(spin) not in {int, float} or not math.isfinite(spin):
                raise ValueError("Invalid scene drop placement")
            return cls(vectors[0], vectors[1], data["align_to_normal"], data["ground"],
                       tuple(float(number) for number in view), tuple(float(number) for number in push), layer,
                       stick, tuple(float(number) for number in pointer), float(spin))
        except (KeyError, TypeError, OverflowError, json.JSONDecodeError) as error:
            raise ValueError("Invalid scene drop placement") from error


def capture_scene_drop_placement(
    context: bpy.types.Context, mouse_position: tuple[int, int], media_kind: str = "",
) -> SceneDropPlacement:
    """Resolve the original viewport ray before import or asynchronous preparation."""
    mouse_x, mouse_y = mouse_position
    event = SimpleNamespace(mouse_x=mouse_x, mouse_y=mouse_y,
                            mouse_region_x=mouse_x - context.region.x,
                            mouse_region_y=mouse_y - context.region.y)
    hit, location, normal, target, fallback = ray_cast(context, event)
    return scene_drop_placement_from_ray(context, hit, location, normal, fallback,
                                         target=target.original if hit and target is not None else None,
                                         media_kind=media_kind)


def scene_drop_placement_from_ray(
    context: bpy.types.Context, hit: bool, location: Vector, normal: Vector, fallback: Vector, *,
    target: bpy.types.Object | None = None, media_kind: str = "",
) -> SceneDropPlacement:
    """Share the hover ray with release placement rather than raycasting twice.

    ``target`` is the original object under the pointer and ``media_kind``
    the dropped asset's kind; a picture over a board becomes its new layer.
    """
    tool = context.scene.bas_place_tool if hasattr(context.scene, "bas_place_tool") else None
    ground = bool(tool.ground_place) if tool is not None else False
    region_3d = context.region_data
    view = ((*region_3d.view_rotation, region_3d.view_distance) if region_3d is not None else ())
    view = tuple(float(number) for number in view)
    if not hit:
        return SceneDropPlacement(tuple(fallback), (0.0, 0.0, 1.0), False, ground, view)
    direction = (region_3d.view_rotation @ Vector((0.0, 0.0, -1.0)) if region_3d is not None
                 else Vector((0.0, 0.0, -1.0)))
    kind = surface_kind(target) if target is not None else SURFACE_GROUND
    front = facing_normal(normal, direction)
    if kind == SURFACE_BOARD and media_kind in {"image", "video"} and abs(front.z) <= .7:
        return SceneDropPlacement(tuple(location), tuple(front), False, ground, view, layer=target.name)
    if sticks_to_face(kind, media_kind in {"image", "video"}, front):
        return SceneDropPlacement(tuple(location), tuple(front), False, ground, view, stick=True)
    follows = follows_surface(get_pref().bas_place_align_mode, kind)
    board_mode = is_board_view(region_3d)
    floor = None
    if kind == SURFACE_BOARD and not follows and not board_mode:
        floor = floor_below(context, location + front * BOARD_CLEARANCE * 2)
    rest = resolve_rest(kind, follows, location, normal, direction, floor=floor, board_mode=board_mode)
    return SceneDropPlacement(tuple(rest.location), tuple(rest.normal), rest.follows, ground, view,
                              tuple(rest.push) if rest.push is not None else (),
                              pointer=tuple(location) if rest.push is not None else ())
