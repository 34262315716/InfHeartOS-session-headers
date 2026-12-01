"""Capture stable navigation provenance on the main thread, never in workers."""
from __future__ import annotations

from ..core.source_locations import (merge_source_locations, normalize_source_locations,
                                     parameter_source_locations, payload_source_locations,
                                     result_source_locations)


def capture_source_locations(context=None, objects=(), *, create=True):
    import bpy
    from threading import current_thread, main_thread
    from .identity import IDENTITIES, OBJECT_ID_PROP, SCENE_ID_PROP, identity
    from .store import cached_document_id, document_id

    if current_thread() is not main_thread():
        raise RuntimeError("Source locations must be captured on Blender's main thread")
    context = context or bpy.context
    scene = getattr(context, "scene", None)
    if scene is None:
        return []
    if create:
        IDENTITIES.ensure(bpy.data.scenes, SCENE_ID_PROP)
        IDENTITIES.ensure(bpy.data.objects, OBJECT_ID_PROP)
    scene_id = identity(scene, SCENE_ID_PROP)
    doc = document_id(create=True) if create else cached_document_id()
    if not scene_id or not doc:
        return []
    objects = tuple(objects or ())
    selected = tuple(identity(obj, OBJECT_ID_PROP) for obj in objects)
    layer = getattr(context, "view_layer", None)
    active = getattr(getattr(layer, "objects", None), "active", None)
    active_id = identity(active, OBJECT_ID_PROP) if active is not None else ""
    source = dict(document_id=doc, scene_id=scene_id, scene_name=scene.name,
                  view_layer=getattr(layer, "name", ""), selected=selected,
                  active=active_id if active_id in selected else next(iter(selected), ""))
    space = getattr(context, "space_data", None)
    view = getattr(context, "region_data", None) or getattr(space, "region_3d", None)
    if view is not None:
        camera = getattr(space, "camera", None)
        source["view"] = dict(rotation=tuple(view.view_rotation), location=tuple(view.view_location),
            distance=float(view.view_distance), perspective=str(view.view_perspective),
            lens=float(getattr(space, "lens", 50)), camera_zoom=float(view.view_camera_zoom),
            camera_offset=tuple(view.view_camera_offset), lock_rotation=bool(view.lock_rotation),
            use_local_camera=bool(getattr(space, "use_local_camera", False)),
            camera_id=identity(camera, OBJECT_ID_PROP) if camera is not None else "")
    return normalize_source_locations([source])


def capture_if_available(context=None, objects=(), *, create=True):
    """Optional trace metadata must not break standalone generation clients."""
    try:
        return capture_source_locations(context, objects, create=create)
    except (ImportError, AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        return []


def source_for_task(params=None, *, context=None, source_locations=()):
    return (merge_source_locations(source_locations, parameter_source_locations(params))
            or capture_if_available(context))
