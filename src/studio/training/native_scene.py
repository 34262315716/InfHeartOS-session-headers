"""Prepare isolated native Blender exercises without completing learner actions.

The returned binding is JSON data and belongs to one JourneyScene attempt. Keep
it with the attempt checkpoint; reopening must reuse it, never prepare again.
"""
from __future__ import annotations

import json
from pathlib import Path
import threading
from uuid import uuid4

import bpy
from mathutils import Vector

from .capabilities import JsonValue
from .journey_scene import ATTEMPT_PROP, OBJECT_ID_PROP, OWNER_PROP, ROLE_PROP, SCENE_ID_PROP, JourneyScene, JourneySceneError
from .primitive_geometry import primitive_geometry

NATIVE_SKILLS = frozenset({'select', 'move', 'extrude', 'bevel', 'material', 'camera', 'light', 'render'})
NATIVE_BINDING_VERSION = 1
_PREPARED = 'iho_native_training_prepared'


def _mark(block: bpy.types.ID, journey: JourneyScene, role: str) -> None:
    block[OWNER_PROP] = journey.owner_id
    block[ATTEMPT_PROP] = journey.attempt_id
    block[ROLE_PROP] = role


def _cube(journey: JourneyScene, name: str, location: tuple[float, float, float],
          *, role: str = 'native-target') -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    _mark(mesh, journey, role)
    vertices, faces = primitive_geometry('cube', (2., 2., 2.))
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    _mark(obj, journey, role)
    obj[OBJECT_ID_PROP] = uuid4().hex
    obj.location = location
    journey.scene.collection.objects.link(obj)
    return obj


def prepare_native_scene(journey: JourneyScene, skill: str,
                         challenge: bool = False) -> dict[str, JsonValue]:
    """Allocate lesson-owned starting data once; never reset an existing visit.

    Call after ``journey.enter``. Recover a lesson by reopening its checkpoint
    and retained binding. Repeating preparation is an error, not a hidden reset.
    """
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError('Native practice preparation requires the main thread')
    if skill not in NATIVE_SKILLS or type(challenge) is not bool or not journey.manual:
        raise JourneySceneError('Choose a supported native practice lesson')
    scene = journey.ensure()
    if scene.get(_PREPARED) or any(obj.get(ROLE_PROP) != 'camera' for obj in scene.objects):
        raise JourneySceneError('Resume the saved native exercise instead of replacing its objects')
    if (scene.camera is None or scene.camera.get(OWNER_PROP) != journey.owner_id
            or scene.camera.data.get(OWNER_PROP) != journey.owner_id
            or scene.camera.get(ATTEMPT_PROP) != journey.attempt_id
            or scene.camera.data.get(ATTEMPT_PROP) != journey.attempt_id):
        raise JourneySceneError('The native exercise camera no longer belongs to this attempt')
    # Capture all newly allocated IDs for transactional preparation failure.
    before = set(bpy.data.user_map())
    old_camera = scene.camera.matrix_world.copy()
    old_size = (scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage)
    try:
        location = (1., 0., 1.) if challenge else (0., 0., 1.)
        target = _cube(journey, 'Practice target · ' + skill, location)
        if skill == 'select':
            _cube(journey, 'Practice distractor · left', (-4., 0., 1.), role='native-distractor')
            _cube(journey, 'Practice distractor · right', (4., 2., 1.), role='native-distractor')
        camera = scene.camera
        for layer in scene.view_layers:
            # The orthographic camera outline can cover the learning target.
            # Only framing lessons need that viewport helper; hidden cameras
            # still render and remain explicitly bound for render evidence.
            camera.hide_set(skill != 'camera', view_layer=layer)
        camera.hide_render = False
        camera.location = (7., -10., 7.)
        camera.rotation_euler = (Vector(location) - camera.location).to_track_quat('-Z', 'Y').to_euler()
        camera.data.ortho_scale = 6.
        if skill == 'camera':
            # A camera already framing the cube would award the exercise before
            # the learner does anything. Begin with the subject behind it.
            camera.rotation_euler = (camera.location - Vector(location)).to_track_quat('-Z', 'Y').to_euler()
        if skill == 'render':
            data = bpy.data.lights.new('Practice render area', 'AREA')
            _mark(data, journey, 'native-render-light')
            light = bpy.data.objects.new('Practice render area', data)
            _mark(light, journey, 'native-render-light')
            light[OBJECT_ID_PROP] = uuid4().hex
            scene.collection.objects.link(light)
            light.location = (-3., -4., 5.)
            light.rotation_euler = (Vector(location) - light.location).to_track_quat('-Z', 'Y').to_euler()
            data.energy, data.size = 500., 3.
        scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 320, 240, 100
        scene.render.image_settings.file_format = 'PNG'
        scene.render.image_settings.color_mode = 'RGBA'
        scene.render.image_settings.color_depth = '8'
        # Selection is part of the exercise. Other lessons start with the
        # designated object selected so their unrelated prerequisite is clear.
        for layer in scene.view_layers:
            layer.update()
            for obj in layer.objects:
                obj.select_set(skill != 'select' and obj == target, view_layer=layer)
            layer.objects.active = target if skill != 'select' else None
        binding: dict[str, JsonValue] = dict(
            version=NATIVE_BINDING_VERSION, skill=skill, challenge=challenge,
            owner_id=journey.owner_id, attempt_id=journey.attempt_id, scene_id=journey.scene_id,
            target_id=str(target[OBJECT_ID_PROP]), camera_id=str(camera[OBJECT_ID_PROP]),
            baseline_world_matrix=[float(value) for row in target.matrix_world for value in row],
            baseline_dimensions=[float(value) for value in target.dimensions],
            baseline_vertices=[[float(value) for value in vertex.co] for vertex in target.data.vertices],
            baseline_faces=[list(face.vertices) for face in target.data.polygons])
        scene[_PREPARED] = skill + ('_challenge' if challenge else '')
        return binding
    except Exception:
        bpy.data.batch_remove(set(bpy.data.user_map()) - before)
        camera = scene.camera
        if camera is not None:
            camera.matrix_world = old_camera
        scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = old_size
        raise


def restore_native_checkpoint(context: bpy.types.Context, journey: JourneyScene,
                              path: str | Path) -> dict[str, JsonValue]:
    """Replace only this practice scene with its complete saved native data.

    The caller must save the current draft before choosing this explicit reset.
    Unlike the bounded transform checkpoint, this restores meshes and nodes.
    The original visit stays attached so Pause still returns to the user scene.
    """
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError('Native practice recovery requires the main thread')
    old_scene = journey.ensure()
    if (not journey.manual or context.window is None or context.window.scene != old_scene
            or context.mode != 'OBJECT'):
        raise JourneySceneError('Return to Object Mode in this practice scene before restoring it')
    source = Path(path)
    if not source.is_file() or source.stat().st_size > 1024 * 1024:
        raise JourneySceneError('The native practice checkpoint is unavailable')
    payload = json.loads(source.read_text(encoding='utf-8'))
    if (not isinstance(payload, dict) or payload.get('manual') is not True
            or any(payload.get(key) != expected for key, expected in (
                ('owner_id', journey.owner_id), ('attempt_id', journey.attempt_id),
                ('scene_id', journey.scene_id)))):
        raise JourneySceneError('This checkpoint does not belong to the current native exercise')
    project = source.with_suffix('.blend')
    if not project.is_file():
        raise JourneySceneError('The native practice project is unavailable')
    before = set(bpy.data.user_map())
    try:
        with bpy.data.libraries.load(str(project), link=False) as (available, loaded):
            if len(available.scenes) != 1:
                raise JourneySceneError('A native checkpoint must contain exactly one practice scene')
            loaded.scenes = available.scenes
        restored = loaded.scenes[0]
        if (restored is None or restored.get(SCENE_ID_PROP) != journey.scene_id
                or restored.get(OWNER_PROP) != journey.owner_id
                or restored.get(ATTEMPT_PROP) != journey.attempt_id):
            raise JourneySceneError('The saved native scene has a different identity')
        journey._validate_read(restored)
        old_objects = tuple(old_scene.objects)
        old_name = old_scene.name
        context.window.scene = restored
        journey.scene = restored
    except Exception:
        context.window.scene = old_scene
        journey.scene = old_scene
        bpy.data.batch_remove(set(bpy.data.user_map()) - before)
        raise
    # The old scene is now detached. Never remove a mesh/material or an object
    # linked to another scene; native learner data can deliberately be shared.
    bpy.data.scenes.remove(old_scene)
    for obj in old_objects:
        if not obj.users_scene:
            bpy.data.objects.remove(obj, do_unlink=True)
    restored.name = old_name
    # Studio passes a frozen context whose view_layer still refers to the old
    # scene until the host refreshes it. Calling update on that freed layer can
    # crash Blender; resolve the new live layer through the retained Window.
    context.window.view_layer.update()
    return dict(scene_id=journey.scene_id, owner_id=journey.owner_id,
                attempt_id=journey.attempt_id, restored=True)
