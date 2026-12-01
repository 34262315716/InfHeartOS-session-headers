"""Isolated, compact source rendering with an immutable projection contract.

Only evaluated snapshots enter the temporary scene. No source visibility,
selection, active scene, camera or viewport navigation is changed.
"""
from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import bpy
import gpu
import numpy as np
from mathutils import Matrix, Vector

from ...utils.model_reference_render import _reference_render_slot
from ...utils.render import BlenderRenderHelper, with_scene_render_output_settings, silent_rendering
from . import scene as reference_scene
from .imaging import _write_image
from .scene import SceneReferenceError, _matrix_rows, _viewport


def compact_camera(points: tuple[Vector, ...], orientation: Matrix,
                   *, margin: float = .08, max_size: int = 1200) -> tuple[Matrix, float, int, int, float, float]:
    """Keep the observed direction and tightly fit the complete selected bounds."""
    if not points:
        raise SceneReferenceError("The selected source has no visible geometry")
    rotation = orientation.to_3x3()
    coordinates = tuple(rotation @ point for point in points)
    lo = Vector(tuple(min(point[axis] for point in coordinates) for axis in range(3)))
    hi = Vector(tuple(max(point[axis] for point in coordinates) for axis in range(3)))
    center = (lo + hi) * .5
    span_x, span_y = max(hi.x-lo.x, 1e-4), max(hi.y-lo.y, 1e-4)
    span_x, span_y = span_x*(1+2*margin), span_y*(1+2*margin)
    # Extremely thin objects still need enough pixels for stable surface rays.
    span_x, span_y = max(span_x, span_y/8), max(span_y, span_x/8)
    scale = max(span_x, span_y)
    width, height = max(1, round(max_size*span_x/scale)), max(1, round(max_size*span_y/scale))
    depth = max(hi.z-lo.z, scale*.1, .01)
    eye = rotation.transposed() @ Vector((center.x, center.y, hi.z+depth+scale))
    world = rotation.transposed().to_4x4()
    world.translation = eye
    return world, scale, width, height, max(.001, scale*.0001), depth*3+scale*2


def frozen_projection_ray(view: dict, point: tuple[float, float]) -> tuple[Vector, Vector]:
    """Normalized top-left evidence pixels -> original-scene world ray."""
    inverse = (Matrix(view["projection_matrix"]) @ Matrix(view["view_matrix"])).inverted()
    near = inverse @ Vector((point[0]*2-1, 1-point[1]*2, -1., 1.))
    far = inverse @ Vector((point[0]*2-1, 1-point[1]*2, 1., 1.))
    near, far = near.xyz/near.w, far.xyz/far.w
    return near, (far-near).normalized()


def capture_isolated_models(context: bpy.types.Context, sources: tuple[bpy.types.Object, ...],
                            directory: Path, *, orientation: Matrix | None = None) -> tuple[str, dict]:
    """Snapshot evaluated material surfaces and clean up on success or failure."""
    region, space, viewport = _viewport(context)
    if bpy.app.background:
        raise SceneReferenceError("Viewport reference capture requires a visible Blender window")
    depsgraph = context.evaluated_depsgraph_get()
    evaluated = tuple(source.evaluated_get(depsgraph) for source in sources)
    points = tuple(source.matrix_world @ Vector(corner) for source in evaluated for corner in source.bound_box)
    matrix, scale, width, height, near, far = compact_camera(points, orientation if orientation is not None else viewport.view_matrix)
    temporary = bpy.data.scenes.new(".InfHeartOS Discovery " + uuid4().hex)
    created_objects, created_meshes, created_cameras, created_worlds, created_images = [], [], [], [], []
    offscreen = None
    output = directory / ("isolated-" + uuid4().hex + ".png")
    overlays, gizmos = space.overlay.show_overlays, space.show_gizmo
    reference_scene._CLEAN_CAPTURE_DEPTH += 1
    try:
        space.overlay.show_overlays = space.show_gizmo = False
        temporary.world = context.scene.world
        if space.shading.type == "MATERIAL" and not space.shading.use_scene_world:
            world = bpy.data.worlds.new(".InfHeartOS Discovery Lighting")
            created_worlds.append(world)
            world.use_nodes = True
            temporary.world = world
            background = next(node for node in world.node_tree.nodes if node.type == "BACKGROUND")
            background.inputs[0].default_value = (.5, .5, .5, 1.)
            background.inputs[1].default_value = space.shading.studiolight_intensity
            light = context.preferences.studio_lights.get(space.shading.studio_light)
            if light is not None and Path(light.path).is_file():
                environment = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
                image = bpy.data.images.load(light.path, check_existing=False)
                created_images.append(image)
                environment.image = image
                environment.texture_mapping.rotation[2] = space.shading.studiolight_rotate_z
                world.node_tree.links.new(environment.outputs[0], background.inputs[0])
        temporary.render.engine = context.scene.render.engine
        temporary.render.resolution_x, temporary.render.resolution_y = width, height
        temporary.render.resolution_percentage = 100
        temporary.render.film_transparent = True
        temporary.view_settings.view_transform = context.scene.view_settings.view_transform
        temporary.view_settings.look = context.scene.view_settings.look
        temporary.view_settings.exposure = context.scene.view_settings.exposure
        temporary.view_settings.gamma = context.scene.view_settings.gamma
        temporary.display_settings.display_device = context.scene.display_settings.display_device
        for source in evaluated:
            if source.type == "POINTCLOUD":
                # A point cloud has no mesh to evaluate into; the evidence shows its own points.
                clone = bpy.data.objects.new(source.name, source.original.data)
                created_objects.append(clone)
                clone.matrix_world, clone.color = source.matrix_world.copy(), source.color[:]
                temporary.collection.objects.link(clone)
                if space.local_view:
                    clone.local_view_set(space, True)
                continue
            mesh = bpy.data.meshes.new_from_object(source, preserve_all_data_layers=True, depsgraph=depsgraph)
            created_meshes.append(mesh)
            for index, slot in enumerate(source.material_slots):
                if index < len(mesh.materials):
                    mesh.materials[index] = slot.material
            clone = bpy.data.objects.new(source.name, mesh)
            created_objects.append(clone)
            clone.matrix_world, clone.color = source.matrix_world.copy(), source.color[:]
            temporary.collection.objects.link(clone)
            if space.local_view:
                clone.local_view_set(space, True)
        # Lighting is context, never visible geometry; copy transforms only.
        for source in context.scene.objects:
            use_lights = space.shading.type != "MATERIAL" or space.shading.use_scene_lights
            if use_lights and source.type == "LIGHT" and source.visible_get(view_layer=context.view_layer):
                clone = bpy.data.objects.new(source.name, source.data)
                created_objects.append(clone)
                clone.matrix_world = source.evaluated_get(depsgraph).matrix_world.copy()
                temporary.collection.objects.link(clone)
        camera = bpy.data.cameras.new(".InfHeartOS Discovery Camera")
        created_cameras.append(camera)
        camera.type, camera.ortho_scale, camera.clip_start, camera.clip_end = "ORTHO", scale, near, far
        camera_object = bpy.data.objects.new(camera.name, camera)
        created_objects.append(camera_object)
        camera_object.matrix_world = matrix
        temporary.collection.objects.link(camera_object)
        temporary.camera = camera_object
        layer = temporary.view_layers[0]
        layer.update()
        with context.temp_override(scene=temporary, view_layer=layer):
            projection = camera_object.calc_matrix_camera(context.evaluated_depsgraph_get(), x=width, y=height)
        view = dict(view_matrix=_matrix_rows(matrix.inverted()), projection_matrix=_matrix_rows(projection),
                    viewport_size=[width, height], frame=context.scene.frame_current,
                    view_layer=context.view_layer.name, point=[.5, .5])
        if bpy.app.version[:2] == (5, 1) and space.shading.type in {"MATERIAL", "RENDERED"}:
            # 5.1's Eevee offscreen path replaces the viewport lens with zero.
            # A camera render in the isolated scene avoids that broken path
            # without touching the user's camera, scene or navigation.
            _render_isolated_camera(context, temporary, output)
        else:
            offscreen = gpu.types.GPUOffScreen(width, height)
            offscreen.draw_view3d(temporary, layer, space, region, matrix.inverted(), projection,
                                 do_color_management=True, draw_background=False)
            with offscreen.bind():
                pixels = gpu.state.active_framebuffer_get().read_color(0, 0, width, height, 4, 0, "UBYTE")
                pixels.dimensions = width*height*4
                data = np.asarray(pixels, dtype=np.uint8).reshape(height, width, 4)
                _write_image(output, np.ascontiguousarray(data[::-1]))
        return str(output), view
    finally:
        try:
            if offscreen is not None:
                offscreen.free()
            for clone in created_objects:
                bpy.data.objects.remove(clone, do_unlink=True)
            for mesh in created_meshes:
                bpy.data.meshes.remove(mesh)
            for camera in created_cameras:
                bpy.data.cameras.remove(camera)
            bpy.data.scenes.remove(temporary)
            for world in created_worlds:
                bpy.data.worlds.remove(world)
            for image in created_images:
                bpy.data.images.remove(image)
        finally:
            space.overlay.show_overlays, space.show_gizmo = overlays, gizmos
            reference_scene._CLEAN_CAPTURE_DEPTH -= 1


def _backup_live_render_result(context: bpy.types.Context) -> None:
    """Let the original scene archive its live result into the user's slot.

    Render Result slot indices are shared, but live buffers belong to each
    scene renderer. A tiny native render in our already-active plugin slot
    backs up the original live buffer without copying/flattening its passes.
    """
    render = context.scene.render
    saved = {name: getattr(render, name) for name in (
        "resolution_x", "resolution_y", "resolution_percentage", "pixel_aspect_x", "pixel_aspect_y",
        "use_border", "use_crop_to_border", "use_multiview", "use_stamp", "film_transparent")}
    try:
        render.resolution_x = render.resolution_y = 16
        render.resolution_percentage = 100
        render.pixel_aspect_x = render.pixel_aspect_y = 1.0
        render.use_border = render.use_crop_to_border = render.use_multiview = render.use_stamp = False
        render.film_transparent = True
        result = bpy.ops.render.opengl("EXEC_DEFAULT", view_context=True, write_still=False)
        if result != {"FINISHED"}:
            raise SceneReferenceError("The source image could not be captured")
    finally:
        for name, value in saved.items():
            setattr(render, name, value)


def _render_isolated_camera(context: bpy.types.Context, scene: bpy.types.Scene, output: Path) -> None:
    owner = object()
    busy = bpy.app.is_job_running("RENDER")
    if busy or not BlenderRenderHelper.try_begin_rendering(busy, owner):
        raise SceneReferenceError("Another render is in progress")
    try:
        scene.render.engine = "BLENDER_EEVEE"
        scene.frame_set(context.scene.frame_current, subframe=context.scene.frame_subframe)
        scene.render.resolution_percentage = 100
        scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0
        scene.render.film_transparent = True
        for name in ("use_border", "use_crop_to_border", "use_compositing",
                     "use_sequencer", "use_motion_blur", "use_multiview", "use_freestyle"):
            if hasattr(scene.render, name):
                setattr(scene.render, name, False)
        # Keep the live viewport's dependency graph untouched: linking preview
        # objects and hiding originals can stall its update in Blender 5.1.
        had_render_result = bpy.data.images.get("Render Result") is not None
        with _reference_render_slot(), silent_rendering():
            if had_render_result:
                _backup_live_render_result(context)
            with (with_scene_render_output_settings(scene, str(output)),
                  context.temp_override(scene=scene, view_layer=scene.view_layers[0])):
                scene.render.image_settings.color_mode = "RGBA"
                scene.render.image_settings.color_depth = "8"
                result = bpy.ops.render.render("EXEC_DEFAULT", write_still=True,
                                               scene=scene.name, layer=scene.view_layers[0].name)
        if result != {"FINISHED"}:
            raise SceneReferenceError("The source image could not be captured")
        if not output.is_file():
            raise SceneReferenceError("The source image could not be captured")
    finally:
        BlenderRenderHelper.end_rendering(owner)
