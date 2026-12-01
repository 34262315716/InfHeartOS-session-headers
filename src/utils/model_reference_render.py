"""Render an isolated asset from the current viewport direction."""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator
from math import pi, tan
from pathlib import Path
from threading import current_thread, main_thread

import bpy
from mathutils import Euler, Matrix, Vector

from .render import BlenderRenderHelper, silent_rendering, with_scene_render_output_settings


_TEMP_DATA = (
    "scenes", "objects", "collections", "meshes", "curves", "armatures",
    "cameras", "lights", "materials", "textures", "actions", "node_groups",
    "images", "worlds",
)
_PADDING = 1.12
_REFERENCE_RENDER_SLOTS = {}


def _view_settings(context):
    area = getattr(context, "area", None)
    space = getattr(context, "space_data", None)
    region = getattr(context, "region", None)
    rv3d = getattr(context, "region_data", None) or getattr(space, "region_3d", None)
    if (area is None or area.type != "VIEW_3D" or region is None
            or region.type != "WINDOW" or rv3d is None):
        raise RuntimeError("Model preview requires a 3D viewport")
    rotation = rv3d.view_matrix.inverted_safe().to_quaternion()
    camera = getattr(space, "camera", None) or context.scene.camera
    if rv3d.view_perspective == "CAMERA" and camera is not None:
        return rotation, camera.data.type == "ORTHO", camera.data.lens, camera.data.sensor_width
    return rotation, not rv3d.is_perspective, float(space.lens), 32.0


def _copy_evaluated_geometry(context, objects, scene):
    from .asset_transfer import _evaluated_mesh_with_materials

    depsgraph = context.evaluated_depsgraph_get()
    copies = []
    for obj in objects:
        if obj.type == "POINTCLOUD":
            # A point cloud has no mesh to evaluate into; the capture shows its own points, unchanged.
            snapshot = bpy.data.objects.new("BAS Reference Points", obj.data)
        else:
            snapshot = bpy.data.objects.new("BAS Reference Geometry", _evaluated_mesh_with_materials(obj, depsgraph))
        scene.collection.objects.link(snapshot)
        snapshot.matrix_world = obj.matrix_world.copy()
        copies.append(snapshot)
    return copies


def _configure_camera(scene, objects, rotation, orthographic, lens, sensor_width):
    points = [obj.matrix_world @ Vector(corner)
              for obj in objects if len(obj.data.points if obj.type == "POINTCLOUD" else obj.data.vertices)
              for corner in obj.bound_box]
    if not points:
        raise RuntimeError("Model contains no geometry")
    view_inverse = rotation.inverted()
    local_points = [view_inverse @ point for point in points]
    low = Vector(tuple(min(point[axis] for point in local_points) for axis in range(3)))
    high = Vector(tuple(max(point[axis] for point in local_points) for axis in range(3)))
    extent = high - low
    if max(extent) < 1e-8:
        raise RuntimeError("Model contains no visible geometry")
    center = (low + high) * 0.5
    camera_data = bpy.data.cameras.new("BAS Reference Camera")
    camera_data.type = "ORTHO" if orthographic else "PERSP"
    camera_data.lens = lens
    camera_data.sensor_width = sensor_width
    camera_data.sensor_fit = "HORIZONTAL"
    camera_data.ortho_scale = max(extent.x, extent.y, max(extent) * 1e-4) * _PADDING
    half_angle_tangent = tan(camera_data.angle_x * 0.5)
    if orthographic:
        distance = extent.z * 0.5 + max(extent) * 2
    else:
        # Fit every point in camera space; near vertices need more room than
        # far vertices, so a world-space bounding sphere can clip long assets.
        distance = max(
            point.z - center.z
            + max(abs(point.x - center.x), abs(point.y - center.y))
            * _PADDING / half_angle_tangent
            for point in local_points
        ) + max(extent) * 0.01
    camera_data.clip_start = max(max(extent) * 1e-5, 1e-6)
    camera_data.clip_end = max(distance + extent.z * 0.5 + max(extent) * 2, 1.0)
    camera = bpy.data.objects.new(camera_data.name, camera_data)
    scene.collection.objects.link(camera)
    camera.rotation_mode = "QUATERNION"
    camera.rotation_quaternion = rotation
    camera.location = rotation @ (center + Vector((0, 0, distance)))
    scene.camera = camera
    return camera


def _configure_lighting(scene, rotation):
    world = bpy.data.worlds.new("BAS Reference World")
    world.use_nodes = True
    nodes = world.node_tree.nodes
    nodes.clear()
    background = nodes.new("ShaderNodeBackground")
    output = nodes.new("ShaderNodeOutputWorld")
    # Newly created node names are localized when data-name translation is on.
    world.node_tree.links.new(background.outputs[0], output.inputs[0])
    background.inputs[0].default_value = (0.5, 0.5, 0.5, 1)
    background.inputs[1].default_value = 0.6
    scene.world = world
    for label, energy, angles in (
        ("Key", 2.5, (0.35, -0.5, 0.0)),
        ("Fill", 1.0, (-0.2, 0.65, 0.0)),
    ):
        light_data = bpy.data.lights.new(f"BAS Reference {label}", "SUN")
        light_data.energy = energy
        light_data.angle = 0.25
        light = bpy.data.objects.new(light_data.name, light_data)
        scene.collection.objects.link(light)
        light.rotation_mode = "QUATERNION"
        light.rotation_quaternion = rotation @ Euler(angles).to_quaternion()


@contextmanager
def _reference_render_slot():
    image = bpy.data.images.get("Render Result")
    if image is None:
        yield
        return
    previous_index = image.render_slots.active_index
    stored = _REFERENCE_RENDER_SLOTS.get(image.as_pointer())
    owned_slot = None
    if stored is not None:
        try:
            if stored[0] == image:
                pointer = stored[1].as_pointer()
                owned_slot = next((slot for slot in image.render_slots
                                   if slot.as_pointer() == pointer), None)
        except ReferenceError:
            pass
    if owned_slot is None:
        owned_slot = image.render_slots.new(name="BAS Model Reference")
        _REFERENCE_RENDER_SLOTS[image.as_pointer()] = (image, owned_slot)
    image.render_slots.active = owned_slot
    try:
        yield
    finally:
        image.render_slots.active_index = previous_index


def _render_isolated_snapshot(context, preview, output_path):
    scene = context.scene
    originals = {obj: bool(obj.hide_render) for obj in scene.objects}
    render_values = {name: getattr(scene.render, name) for name in (
        "engine", "resolution_x", "resolution_y", "resolution_percentage",
        "pixel_aspect_x", "pixel_aspect_y", "film_transparent", "use_border",
        "use_crop_to_border", "use_compositing", "use_sequencer", "use_motion_blur",
        "use_multiview", "use_freestyle",
    ) if hasattr(scene.render, name)}
    material_override = context.view_layer.material_override
    camera, world = scene.camera, scene.world
    bridge = bpy.data.collections.new("BAS Reference Render")
    scene.collection.children.link(bridge)
    try:
        for obj in originals:
            obj.hide_render = True
        for obj in preview.objects:
            bridge.objects.link(obj)
        scene.camera, scene.world = preview.camera, preview.world
        scene.render.engine = preview.render.engine
        scene.render.resolution_x = preview.render.resolution_x
        scene.render.resolution_y = preview.render.resolution_y
        scene.render.resolution_percentage = 100
        scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0
        scene.render.film_transparent = True
        for name in ("use_border", "use_crop_to_border", "use_compositing",
                     "use_sequencer", "use_motion_blur", "use_multiview", "use_freestyle"):
            if hasattr(scene.render, name):
                setattr(scene.render, name, False)
        context.view_layer.material_override = None
        context.view_layer.update()
        # Render slots share indices across scenes but renderer results do not.
        # Using the original scene makes Blender back up its current result into
        # the original slot before writing the dedicated reference slot.
        with (_reference_render_slot(),
              with_scene_render_output_settings(scene, str(output_path)), silent_rendering()):
            scene.render.image_settings.color_mode = "RGBA"
            scene.render.image_settings.color_depth = "8"
            result = bpy.ops.render.render(
                "EXEC_DEFAULT", write_still=True, scene=scene.name, layer=context.view_layer.name,
            )
        if result != {"FINISHED"}:
            raise RuntimeError("Failed to capture model preview")
    finally:
        scene.camera, scene.world = camera, world
        for name, value in render_values.items():
            setattr(scene.render, name, value)
        context.view_layer.material_override = material_override
        for obj, hidden in originals.items():
            obj.hide_render = hidden
        scene.collection.children.unlink(bridge)
        context.view_layer.update()


@contextmanager
def _model_import_context(context: bpy.types.Context, scene: bpy.types.Scene) -> Iterator[bpy.types.Context]:
    """Keep operators and importers on the same temporary scene/view layer.

    Some importers read window.scene instead of the overridden context.scene.
    Merely overriding the latter can therefore import into the user's scene
    while the active-object assignment addresses a different view layer.
    """
    window = context.window
    if window is None:
        raise RuntimeError("Model preview requires a Blender window")
    original_scene, original_layer = window.scene, window.view_layer
    original_active = original_layer.objects.active
    original_selection = {obj for obj in original_layer.objects if obj.select_get(view_layer=original_layer)}
    try:
        window.scene = scene
        window.view_layer = scene.view_layers[0]
        with context.temp_override(window=window, scene=scene, view_layer=scene.view_layers[0],
                                   collection=scene.collection, active_object=None, object=None,
                                   selected_objects=[], selected_editable_objects=[]):
            # An operator's incoming Context can retain its outer overrides.
            # Use the live context, which is also what bpy.ops importers read.
            yield bpy.context
    finally:
        window.scene = original_scene
        window.view_layer = original_layer
        for obj in original_layer.objects:
            obj.select_set(obj in original_selection, view_layer=original_layer)
        original_layer.objects.active = original_active


def render_model_reference(context, output_path, *, objects=(), file_path="", resolution=1024):
    """Create a transparent current-view image without changing the source scene."""
    if current_thread() is not main_thread():
        raise RuntimeError("Asset export must run on Blender's main thread")
    rotation, orthographic, lens, sensor_width = _view_settings(context)
    busy = bool(bpy.app.is_job_running("RENDER"))
    owner = object()
    if busy or not BlenderRenderHelper.try_begin_rendering(busy, owner):
        raise RuntimeError("Another render is in progress")
    before = {name: set(getattr(bpy.data, name)) for name in _TEMP_DATA}
    try:
        scene = bpy.data.scenes.new("BAS Model Reference")
        scene.frame_set(context.scene.frame_current, subframe=context.scene.frame_subframe)
        for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "EEVEE"):
            try:
                scene.render.engine = engine
                break
            except (TypeError, ValueError):
                continue
        else:
            raise RuntimeError("Model preview requires the EEVEE render engine")
        scene.render.resolution_x = scene.render.resolution_y = max(32, min(int(resolution), 1024))
        scene.render.resolution_percentage = 100
        scene.render.film_transparent = True
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.image_settings.color_depth = "8"
        for attr in ("view_transform", "look", "exposure", "gamma"):
            setattr(scene.view_settings, attr, getattr(context.scene.view_settings, attr))
        if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = 16
        if file_path:
            from ..studio.core.model_import import (
                _import_model_objects,
                _resolve_model_import,
                requires_provider_normalization,
            )

            with _model_import_context(context, scene) as import_context:
                imported = _import_model_objects(file_path, context=import_context)
                _path, model_kind = _resolve_model_import(file_path)
                geometry = [obj for obj in imported if obj.type == "MESH"]
                for obj in geometry:
                    if obj.get("bas_asset_snapshot") == 1 and requires_provider_normalization(model_kind):
                        obj.data.transform(Matrix.Rotation(pi / 2, 4, "Z"))
                        del obj["bas_asset_snapshot"]
                    elif obj.get("bas_asset_snapshot") == 1:
                        del obj["bas_asset_snapshot"]
                # Model files can contain lights and cameras; preview lighting
                # belongs to this capture, independently of the source file.
                for obj in imported:
                    if obj.type not in {"MESH", "EMPTY", "ARMATURE"}:
                        obj.hide_render = True
                context.view_layer.update()
        else:
            geometry = _copy_evaluated_geometry(context, objects, scene)
        scene.view_layers[0].update()
        _configure_camera(scene, geometry, rotation, orthographic, lens, sensor_width)
        _configure_lighting(scene, rotation)
        scene.view_layers[0].update()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        _render_isolated_snapshot(context, scene, output_path)
        if not Path(output_path).is_file():
            raise RuntimeError("Failed to capture model preview")
        return str(output_path)
    finally:
        try:
            created = [item for name, previous in before.items()
                       for item in getattr(bpy.data, name) if item not in previous]
            if created:
                bpy.data.batch_remove(ids=created)
        finally:
            BlenderRenderHelper.end_rendering(owner)
