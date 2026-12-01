from __future__ import annotations

import bpy

from ..i18n.translations.zh_HANS import OPS_TCTX
from ..utils.canvas_type import is_layer_object
from .object_targets import collect_target_objects
from ..i18n import PROP_TCTX

_STEP = 0.1
_Y_EPS = 1e-6


def _iter_draw_image_objects(view_layer: bpy.types.ViewLayer) -> list[bpy.types.Object]:
    return [o for o in view_layer.objects if is_layer_object(o)]


def _world_y(obj: bpy.types.Object) -> float:
    return float(obj.matrix_world.translation.y)


def _set_world_y(obj: bpy.types.Object, y: float) -> None:
    obj.matrix_world.translation.y = y


def _deduplicate_layers(layers: list[bpy.types.Object]) -> None:
    """Ensure no two layers share the same world Y.

    Layers are sorted ascending by Y. When a duplicate is found the later
    one is pushed by _STEP so subsequent layers cascade outward.
    """
    layers.sort(key=_world_y)
    for i in range(1, len(layers)):
        if _world_y(layers[i]) < _world_y(layers[i - 1]) + _STEP - _Y_EPS:
            _set_world_y(layers[i], _world_y(layers[i - 1]) + _STEP)


class BAS_OT_draw_image_layer_y_move(bpy.types.Operator):
    """Move active draw-image layer on world Y among other layers."""

    bl_idname = "bas.draw_image_layer_y_move"
    bl_label = "Move Draw Image Layer (Y)"
    bl_description = "Move draw image plane along world Y: up/down to next layer, or to top/bottom among layers"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    direction: bpy.props.EnumProperty(
        name="Direction",
        items=(
            ("UP", "Move Up", "Move to next upper layer on world Y"),
            ("DOWN", "Move Down", "Move to next lower layer on world Y"),
            ("TOP", "Top", "Move to top layer among draw-image layers"),
            ("BOTTOM", "Bottom", "Move to bottom layer among draw-image layers"),
        ),
        default="UP",
        translation_context=PROP_TCTX,
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return bool(collect_target_objects(context, is_layer_object))

    def execute(self, context: bpy.types.Context):
        targets = collect_target_objects(context, is_layer_object)
        if not targets:
            return {"CANCELLED"}

        layers = _iter_draw_image_objects(context.view_layer)
        if len(layers) <= 1:
            return {"FINISHED"}

        _deduplicate_layers(layers)
        direction = self.direction

        if direction in {"UP", "TOP"}:
            ordered_targets = sorted(targets, key=_world_y)
        else:
            ordered_targets = sorted(targets, key=_world_y, reverse=True)

        for obj in ordered_targets:
            sorted_layers = sorted(layers, key=_world_y)
            try:
                idx = sorted_layers.index(obj)
            except ValueError:
                continue

            if direction == "UP":
                if idx == 0:
                    continue
                neighbor = sorted_layers[idx - 1]
                if idx - 2 >= 0:
                    prev_prev = sorted_layers[idx - 2]
                    target = (_world_y(neighbor) + _world_y(prev_prev)) / 2.0
                else:
                    target = _world_y(neighbor) - _STEP
                _set_world_y(obj, target)

            elif direction == "DOWN":
                if idx == len(sorted_layers) - 1:
                    continue
                neighbor = sorted_layers[idx + 1]
                if idx + 2 < len(sorted_layers):
                    next_next = sorted_layers[idx + 2]
                    target = (_world_y(neighbor) + _world_y(next_next)) / 2.0
                else:
                    target = _world_y(neighbor) + _STEP
                _set_world_y(obj, target)

            elif direction == "TOP":
                if idx == 0:
                    continue
                target = _world_y(sorted_layers[0]) - _STEP
                _set_world_y(obj, target)

            elif direction == "BOTTOM":
                if idx == len(sorted_layers) - 1:
                    continue
                target = _world_y(sorted_layers[-1]) + _STEP
                _set_world_y(obj, target)

        return {"FINISHED"}
