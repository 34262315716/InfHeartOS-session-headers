"""Resolve a frozen discovery host on Blender's application timer.

No RNA proxy is retained between the modal event and the render transaction.
In particular a replaced window, file or viewport cannot receive old work.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import bpy

from ..agent import project_context


def _view_key(context: bpy.types.Context) -> tuple:
    view = context.region_data
    return (tuple(tuple(row) for row in view.view_matrix),
            tuple(tuple(row) for row in view.window_matrix))


@dataclass(frozen=True)
class DiscoveryCaptureHost:
    project: tuple[int, str]
    scene_uid: int
    window_pointer: int
    area_pointer: int
    region_pointer: int
    space_pointer: int
    layer_pointer: int
    view: tuple

    @classmethod
    def freeze(cls, context: bpy.types.Context, *, freeze_view: bool) -> DiscoveryCaptureHost:
        if (context.window is None or context.area is None or context.region is None
                or context.space_data is None or context.region_data is None
                or context.area.type != "VIEW_3D" or context.region.type != "WINDOW"):
            raise ValueError("The source viewport is unavailable")
        return cls(project_context.snapshot()[:2], int(context.scene.session_uid),
                   int(context.window.as_pointer()), int(context.area.as_pointer()),
                   int(context.region.as_pointer()), int(context.space_data.as_pointer()),
                   int(context.view_layer.as_pointer()), _view_key(context) if freeze_view else ())

    @contextmanager
    def resolve(self) -> Iterator[bpy.types.Context]:
        if project_context.snapshot()[:2] != self.project:
            raise ValueError("The source file changed; discover it again")
        window = next((value for value in bpy.context.window_manager.windows
                       if int(value.as_pointer()) == self.window_pointer), None)
        if window is None or int(window.scene.session_uid) != self.scene_uid:
            raise ValueError("The source space is unavailable")
        area = next((value for value in window.screen.areas
                     if int(value.as_pointer()) == self.area_pointer), None)
        if area is None or area.type != "VIEW_3D":
            raise ValueError("The source viewport is unavailable")
        region = next((value for value in area.regions
                       if int(value.as_pointer()) == self.region_pointer), None)
        layer = next((value for value in window.scene.view_layers
                      if int(value.as_pointer()) == self.layer_pointer), None)
        if (region is None or region.type != "WINDOW" or layer is None
                or int(area.spaces.active.as_pointer()) != self.space_pointer):
            raise ValueError("The source viewport is unavailable")
        with bpy.context.temp_override(window=window, area=area, region=region,
                                       scene=window.scene, view_layer=layer):
            if self.view and _view_key(bpy.context) != self.view:
                raise ValueError("The source view changed; discover it again")
            yield bpy.context
