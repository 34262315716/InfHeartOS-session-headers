"""Print preparation restricted to an unchanged, owned extruded badge mesh."""
from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4

import bpy
from mathutils import Vector

from .journey_scene import JourneyScene, JourneySceneError, OBJECT_ID_PROP, _mark, validate_object, validate_scene
from .print_geometry import badge_geometry, binary_stl, inspect_print_mesh, mesh_fingerprint

_BADGE_DIMENSIONS = "iho_training_badge_dimensions"
_BADGE_REQUEST = "iho_training_badge_request"
_BADGE_TOPOLOGY = "iho_training_badge_topology"


def _mesh_mm(practice: JourneyScene, obj: bpy.types.Object) -> tuple[list, list]:
    scene = practice.ensure()
    validate_object(scene, obj, practice.owner_id, practice.attempt_id)
    if obj.type != "MESH" or obj.modifiers:
        raise JourneySceneError("Print preparation requires an owned mesh without modifiers")
    factor = scene.unit_settings.scale_length * 1000
    vertices = [tuple(float(n * factor) for n in (obj.matrix_world @ vertex.co)) for vertex in obj.data.vertices]
    faces = [tuple(face.vertices) for face in obj.data.polygons]
    return vertices, faces


def create_badge(practice: JourneyScene, dimensions: list[float], name: str, request_id: str) -> bpy.types.Object:
    vertices, faces = badge_geometry(dimensions)
    scene = practice.ensure()
    validate_scene(scene, practice.owner_id, practice.attempt_id)
    existing = [obj for obj in scene.objects if obj.get(_BADGE_REQUEST) == request_id]
    if existing:
        if len(existing) != 1 or list(existing[0].get(_BADGE_DIMENSIONS, ())) != list(dimensions):
            raise JourneySceneError("The saved badge request has changed")
        return existing[0]
    if not name.strip() or len(name) > 64:
        raise JourneySceneError("Choose a short badge name")
    # Keep the practice scene's established physical scale; geometry always
    # represents the requested millimetres, regardless of prior course assets.
    factor = scene.unit_settings.scale_length * 1000
    mesh = bpy.data.meshes.new("Training · badge")
    _mark(mesh, practice.owner_id, practice.attempt_id, "badge")
    mesh.from_pydata([tuple(n / factor for n in v) for v in vertices], [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    _mark(obj, practice.owner_id, practice.attempt_id, "badge")
    obj[OBJECT_ID_PROP] = uuid4().hex
    obj[_BADGE_REQUEST], obj[_BADGE_DIMENSIONS] = request_id, dimensions
    scene.collection.objects.link(obj)
    for layer in scene.view_layers:
        layer.update()
    actual_vertices, actual_faces = _mesh_mm(practice, obj)
    obj[_BADGE_TOPOLOGY] = mesh_fingerprint(actual_vertices, actual_faces)
    camera = scene.camera
    if camera is not None:
        radius = dimensions[0] / factor
        center = Vector((0, 0, dimensions[2] / factor * .5))
        camera.location = (radius, -radius * 1.4, radius * 1.3)
        camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
        camera.data.ortho_scale = radius * 1.6
        # The default 0.1 m near plane lies beyond a millimetre-sized badge.
        # This owned camera already frames the badge; scale its clipping range
        # with the same physical size so the PNG contains the actual geometry.
        camera.data.clip_start = max(1e-6, radius * .01)
        camera.data.clip_end = max(camera.data.clip_start * 100, radius * 10)
    return obj


def inspect_badge(practice: JourneyScene, obj: bpy.types.Object) -> dict:
    vertices, faces = _mesh_mm(practice, obj)
    dimensions = obj.get(_BADGE_DIMENSIONS)
    unchanged = bool(dimensions and obj.get(_BADGE_TOPOLOGY) == mesh_fingerprint(vertices, faces))
    report = inspect_print_mesh(vertices, faces, known_thickness_mm=float(dimensions[2]) if unchanged else None)
    report.update(owner_id=practice.owner_id, attempt_id=practice.attempt_id, object_id=str(obj[OBJECT_ID_PROP]))
    return report


def write_report(practice: JourneyScene, obj: bpy.types.Object, path: Path) -> dict:
    report = inspect_badge(practice, obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_new(path, json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2).encode())
    return report


def _write_new(path: Path, data: bytes) -> None:
    if path.exists():
        raise JourneySceneError("Choose a new training export path")
    temporary = path.with_name("." + path.name + "." + uuid4().hex + ".tmp")
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def export_stl(practice: JourneyScene, obj: bpy.types.Object, report_path: Path, target: Path) -> Path:
    if report_path.stat().st_size > 100000:
        raise JourneySceneError("The print inspection record is invalid")
    previous = json.loads(report_path.read_text())
    current = inspect_badge(practice, obj)
    if (not current["ready_for_slicer"] or any(previous.get(key) != current[key] for key in
            ("owner_id", "attempt_id", "object_id", "fingerprint"))):
        raise JourneySceneError("Inspect the unchanged badge successfully before exporting STL")
    if target.suffix.lower() != ".stl":
        raise JourneySceneError("Use an STL file for the printable badge")
    vertices, faces = _mesh_mm(practice, obj)
    target.parent.mkdir(parents=True, exist_ok=True)
    _write_new(target, binary_stl(vertices, faces))
    return target
