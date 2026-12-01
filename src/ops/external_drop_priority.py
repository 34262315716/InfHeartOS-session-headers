"""Prefer Studio importers in their host without changing native drops elsewhere.

Blender opens an importer chooser whenever multiple FileHandlers accept a
drop. Gate overlapping built-in handlers by the active Studio context. Native
extensions outside Studio's supported set retain a separate fallback handler.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import bpy

from .external_asset_drop import _FILE_KINDS, _drop_app
from ..logger import logger


Poll = Callable[[bpy.types.Context], bool]
_NATIVE_MODULES = frozenset({"bl_operators.view3d", "io_scene_gltf2", "io_scene_fbx"})


@dataclass
class _Override:
    handler: type[bpy.types.FileHandler]
    original: classmethod
    replacement: classmethod
    fallback: type[bpy.types.FileHandler] | None


_overrides: list[_Override] = []
_enabled = False


def _guarded_poll(original: Poll) -> classmethod:
    def poll_drop(_cls: type[bpy.types.FileHandler], context: bpy.types.Context) -> bool:
        if _enabled and _drop_app(context) is not None:
            return False
        return original(context)

    return classmethod(poll_drop)


def _fallback_poll(original: Poll) -> classmethod:
    def poll_drop(_cls: type[bpy.types.FileHandler], context: bpy.types.Context) -> bool:
        return _enabled and _drop_app(context) is not None and original(context)

    return classmethod(poll_drop)


def register() -> None:
    global _enabled
    if _enabled:
        return
    # Snapshot before adding fallback classes; registration never happens from
    # a poll callback while Blender is iterating its native FileHandler list.
    for handler in tuple(bpy.types.FileHandler.__subclasses__()):
        if handler.__module__ not in _NATIVE_MODULES:
            continue
        if bpy.types.FileHandler.bl_rna_get_subclass_py(handler.__name__) is not handler:
            # Script reload can leave an unregistered Python class alive.
            continue
        original = handler.__dict__.get("poll_drop")
        if not isinstance(original, classmethod):
            continue
        extensions = tuple(ext for ext in handler.bl_file_extensions.split(";") if ext)
        if not any(ext.lower() in _FILE_KINDS for ext in extensions):
            continue
        unsupported = tuple(ext for ext in extensions if ext.lower() not in _FILE_KINDS)
        fallback = None
        original_poll = handler.poll_drop
        if unsupported:
            name = "BAS_FH_native_" + handler.__name__
            fallback = type(name, (bpy.types.FileHandler,), {
                "__module__": __name__,
                "bl_idname": name,
                "bl_label": handler.bl_label,
                "bl_import_operator": handler.bl_import_operator,
                "bl_file_extensions": ";".join(unsupported),
                "poll_drop": _fallback_poll(original_poll),
            })
            try:
                bpy.utils.register_class(fallback)
            except (RuntimeError, ValueError):
                # Preserve the native handler if its remaining formats cannot
                # be registered. A chooser is preferable to a lost file drop.
                logger.exception("Could not preserve native drop formats for %s", handler.__name__)
                continue
        replacement = _guarded_poll(original_poll)
        handler.poll_drop = replacement
        _overrides.append(_Override(handler, original, replacement, fallback))
    _enabled = True


def unregister() -> None:
    global _enabled
    _enabled = False
    for override in reversed(_overrides):
        # A later add-on may wrap our callback. Do not overwrite its changes;
        # our disabled wrapper simply delegates to the original native poll.
        if override.handler.__dict__.get("poll_drop") is override.replacement:
            override.handler.poll_drop = override.original
        if override.fallback is not None:
            bpy.utils.unregister_class(override.fallback)
    _overrides.clear()
