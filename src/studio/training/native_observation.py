"""Bounded, read-only observations of learner-owned native Blender exercises.

Call from the host's main-thread poll, never from draw. Only the active skill's
data is sampled. Render handlers record lifecycle evidence; exporting an
already completed Render Result is a separate, explicit learner action.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import threading
import time

import bmesh
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
import OpenImageIO as oiio

from .capabilities import JsonValue
from .journey_scene import ATTEMPT_PROP, OBJECT_ID_PROP, OWNER_PROP, SCENE_ID_PROP, JourneyScene, JourneySceneError
from .native_scene import NATIVE_BINDING_VERSION, NATIVE_SKILLS

_MAX_VERTICES = 4096
_MAX_FACES = 8192
_MAX_OUTPUT_BYTES = 64 * 1024 * 1024


def _main_thread() -> None:
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError('Native practice observation requires the main thread')


def _identity(obj: bpy.types.Object | None) -> str:
    return str(obj.get(OBJECT_ID_PROP, '')) if obj is not None else ''


def _target(journey: JourneyScene, binding: dict[str, JsonValue]) -> bpy.types.Object:
    scene = journey.ensure()
    if len(scene.objects) > 32:
        raise JourneySceneError('This introductory checker supports at most 32 practice objects')
    if (binding.get('version') != NATIVE_BINDING_VERSION or binding.get('skill') not in NATIVE_SKILLS
            or binding.get('owner_id') != journey.owner_id
            or binding.get('attempt_id') != journey.attempt_id or binding.get('scene_id') != journey.scene_id):
        raise JourneySceneError('The native exercise binding belongs to another attempt')
    identity = binding.get('target_id')
    matches = [obj for obj in scene.objects if identity and _identity(obj) == identity]
    if (len(matches) != 1 or matches[0].get(OWNER_PROP) != journey.owner_id
            or matches[0].get(ATTEMPT_PROP) != journey.attempt_id or matches[0].type != 'MESH'):
        raise JourneySceneError('The designated exercise object is missing or ambiguous')
    return matches[0]


def _corners(target: bpy.types.Object) -> list[Vector]:
    return [target.matrix_world @ Vector(corner) for corner in target.bound_box]


def _viewport(context: bpy.types.Context, target: bpy.types.Object) -> dict[str, JsonValue]:
    # Bind to the host area, rather than choosing an unrelated 3D View that may
    # happen to frame the target while the learner is working elsewhere.
    area, region = context.area, context.region
    if (area is None or area.type != 'VIEW_3D' or region is None or region.type != 'WINDOW'
            or region.width <= 0 or region.height <= 0):
        return {'available': False, 'projection': []}
    space = area.spaces.active
    view = space.region_3d
    if view is None or target.hide_get(view_layer=context.view_layer) or not target.visible_get(view_layer=context.view_layer):
        return {'available': False, 'projection': []}
    projected = []
    for point in _corners(target):
        clip = view.perspective_matrix @ point.to_4d()
        if clip.w <= 1e-8 or not -1. <= clip.z / clip.w <= 1.:
            return {'available': False, 'projection': []}
        projected.append([(clip.x / clip.w + 1.) / 2., (clip.y / clip.w + 1.) / 2., clip.w])
    return dict(available=True, projection=projected)


def _mesh(target: bpy.types.Object, binding: dict[str, JsonValue],
          context: bpy.types.Context) -> dict[str, JsonValue]:
    if target.mode == 'EDIT':
        mesh = bmesh.from_edit_mesh(target.data)
        if len(mesh.verts) > _MAX_VERTICES or len(mesh.faces) > _MAX_FACES:
            return {'limit_exceeded': True}
        vertices = list(mesh.verts)
        indices = {vertex: index for index, vertex in enumerate(vertices)}
        coordinates = [[float(value) for value in vertex.co] for vertex in vertices]
        faces = [[indices[vertex] for vertex in face.verts] for face in mesh.faces]
        selected = [index for index, face in enumerate(mesh.faces) if face.select]
    else:
        mesh = target.data
        if len(mesh.vertices) > _MAX_VERTICES or len(mesh.polygons) > _MAX_FACES:
            return {'limit_exceeded': True}
        coordinates = [[float(value) for value in vertex.co] for vertex in mesh.vertices]
        faces = [list(face.vertices) for face in mesh.polygons]
        selected = [face.index for face in mesh.polygons if face.select]
    return dict(vertices=coordinates, faces=faces, selected_faces=selected,
                select_mode=list(context.tool_settings.mesh_select_mode),
                baseline_vertices=deepcopy(binding.get('baseline_vertices', [])),
                baseline_faces=deepcopy(binding.get('baseline_faces', [])))


def _modifiers(context: bpy.types.Context, target: bpy.types.Object) -> tuple[list[dict], dict]:
    modifiers = []
    for modifier in tuple(target.modifiers)[:16]:
        row = dict(type=modifier.type, show_viewport=modifier.show_viewport, show_render=modifier.show_render)
        if modifier.type == 'BEVEL':
            row.update(width=float(modifier.width), segments=int(modifier.segments), offset_type=modifier.offset_type)
        modifiers.append(row)
    evaluated = dict(vertices=0, faces=0)
    # Only evaluate the declared small Bevel exercise. Arbitrary modifier stacks
    # can expand geometry enormously; they are outside this finite verifier.
    if (len(target.modifiers) == 1 and target.modifiers[0].type == 'BEVEL'
            and target.modifiers[0].segments <= 8 and len(target.data.vertices) <= 64):
        result = target.evaluated_get(context.evaluated_depsgraph_get())
        mesh = result.to_mesh()
        try:
            evaluated = dict(vertices=len(mesh.vertices), faces=len(mesh.polygons))
        finally:
            result.to_mesh_clear()
    return modifiers, evaluated


def _material(target: bpy.types.Object) -> dict[str, JsonValue]:
    failure = dict(assigned=False, surface_connected=False, inputs_unlinked=False)
    if len(target.data.vertices) > _MAX_VERTICES or len(target.data.polygons) > _MAX_FACES:
        return failure
    indices = {face.material_index for face in target.data.polygons}
    if len(indices) != 1:
        return failure
    index = next(iter(indices))
    if index >= len(target.material_slots):
        return failure
    material = target.material_slots[index].material
    if material is None:
        return failure
    failure['assigned'] = True
    tree = material.node_tree if material.use_nodes else None
    if tree is None or len(tree.nodes) > 64:
        return failure
    outputs = [node for node in tree.nodes if node.type == 'OUTPUT_MATERIAL' and node.is_active_output
               and node.target in {'ALL', 'EEVEE'}]
    if len(outputs) != 1:
        return failure
    links = tuple(outputs[0].inputs['Surface'].links)
    if len(links) != 1 or links[0].from_node.type != 'BSDF_PRINCIPLED':
        return failure
    shader = links[0].from_node
    color, roughness = shader.inputs['Base Color'], shader.inputs['Roughness']
    return dict(assigned=True, surface_connected=True,
                inputs_unlinked=not color.is_linked and not roughness.is_linked,
                base_color=[float(value) for value in color.default_value],
                roughness=float(roughness.default_value))


def _camera(scene: bpy.types.Scene, target: bpy.types.Object,
            binding: dict[str, JsonValue]) -> dict[str, JsonValue]:
    camera = scene.camera
    if (camera is None or camera.type != 'CAMERA' or camera.name not in scene.objects or target.hide_render
            or _identity(camera) != binding.get('camera_id')
            or camera.get(OWNER_PROP) != binding.get('owner_id')
            or camera.get(ATTEMPT_PROP) != binding.get('attempt_id')
            or len(camera.users_scene) != 1 or camera.data.users != 1):
        return dict(available=False, active=False, projection=[])
    return dict(available=True, active=True,
                projection=[list(world_to_camera_view(scene, camera, point)) for point in _corners(target)])


def _light(scene: bpy.types.Scene, target: bpy.types.Object) -> dict[str, JsonValue]:
    lights = [obj for obj in scene.objects if obj.type == 'LIGHT']
    if len(lights) != 1:
        return dict(owned=False, type='', count=len(lights))
    light = lights[0]
    # Learners add native lights without our UUID properties. Scene exclusivity
    # proves this is their practice light; it grants no mutation permission.
    exclusive = len(light.users_scene) == 1 and light.users_scene[0] == scene
    direction = light.matrix_world.to_quaternion() @ Vector((0., 0., -1.))
    return dict(owned=exclusive and not light.hide_render, type=light.data.type,
                location=list(light.matrix_world.translation), direction=list(direction),
                target_location=list(target.matrix_world.translation), energy=float(light.data.energy),
                size=float(light.data.size) if light.data.type == 'AREA' else 0.)


def capture_native_snapshot(context: bpy.types.Context, journey: JourneyScene,
                            binding: dict[str, JsonValue], *,
                            render_evidence: NativeRenderEvidence | None = None) -> dict[str, JsonValue]:
    """Read the current exercise only; malformed/foreign bindings fail closed."""
    _main_thread()
    snapshot: dict[str, JsonValue] = dict(owner_valid=False, target_id=str(binding.get('target_id', '')),
                                        active_id='', selected_ids=[], mode=context.mode)
    try:
        target = _target(journey, binding)
        scene = journey.scene
        if context.scene != scene or context.view_layer not in tuple(scene.view_layers):
            return snapshot
        snapshot.update(owner_valid=True, active_id=_identity(context.view_layer.objects.active),
            selected_ids=[_identity(obj) for obj in context.view_layer.objects if obj.select_get(view_layer=context.view_layer)],
            target=dict(world_matrix=[float(value) for row in target.matrix_world for value in row],
                        baseline_world_matrix=deepcopy(binding['baseline_world_matrix']),
                        dimensions=list(target.dimensions), baseline_dimensions=deepcopy(binding['baseline_dimensions'])))
        skill = binding['skill']
        if skill == 'select':
            snapshot['viewport'] = _viewport(context, target)
        elif skill == 'extrude':
            snapshot['mesh'] = _mesh(target, binding, context)
        elif skill == 'bevel':
            snapshot['mesh'] = _mesh(target, binding, context)
            snapshot['modifiers'], snapshot['evaluated_mesh'] = _modifiers(context, target)
        elif skill == 'material':
            snapshot['material'] = _material(target)
        elif skill == 'camera':
            snapshot['camera'] = _camera(scene, target, binding)
        elif skill == 'light':
            snapshot['light'] = _light(scene, target)
        elif skill == 'render':
            snapshot['render'] = render_evidence.snapshot() if render_evidence is not None else {'completed': False}
    except (JourneySceneError, KeyError, ReferenceError, RuntimeError, TypeError, ValueError) as exc:
        snapshot['owner_valid'] = False
        snapshot['observation_error'] = str(exc)
    return snapshot


def _image_details(path: Path) -> tuple[int, int, str]:
    if path.suffix.lower() != '.png' or not path.is_file() or not 8 < path.stat().st_size <= _MAX_OUTPUT_BYTES:
        raise JourneySceneError('Save a PNG from this completed render')
    with path.open('rb') as stream:
        if stream.read(8) != b'\x89PNG\r\n\x1a\n':
            raise JourneySceneError('The saved render is not a PNG image')
    source = oiio.ImageInput.open(str(path))
    if source is None:
        oiio.geterror()
        raise JourneySceneError('The saved PNG cannot be decoded')
    try:
        spec = source.spec()
        if not 1 <= spec.width <= 4096 or not 1 <= spec.height <= 4096 or spec.nchannels not in {3, 4}:
            raise JourneySceneError('The saved PNG dimensions are outside this exercise')
        if source.read_image() is None:
            source.geterror()
            oiio.geterror()
            raise JourneySceneError('The saved PNG pixels cannot be decoded')
        width, height = spec.width, spec.height
    finally:
        source.close()
    return width, height, hashlib.sha256(path.read_bytes()).hexdigest()


def _render_stamp(scene: bpy.types.Scene) -> str:
    # This is a finite classroom scene, not a general scene serializer. Include
    # actual geometry so an undo after rendering cannot preserve a stale pass.
    rows = []
    if len(scene.objects) > 32:
        return ''
    for obj in sorted(scene.objects, key=lambda item: _identity(item) or item.name):
        row = dict(id=_identity(obj) or obj.name, type=obj.type, matrix=[float(value) for values in obj.matrix_world for value in values],
                   hidden=obj.hide_render)
        if obj.type == 'MESH':
            if len(obj.data.vertices) > _MAX_VERTICES or len(obj.data.polygons) > _MAX_FACES:
                return ''
            row['vertices'] = [list(vertex.co) for vertex in obj.data.vertices]
            row['faces'] = [list(face.vertices) for face in obj.data.polygons]
            row['material'] = _material(obj)
            if obj.modifiers:
                return ''
        elif obj.type == 'CAMERA':
            row['camera'] = [obj.data.type, obj.data.lens, obj.data.ortho_scale, obj.data.shift_x, obj.data.shift_y]
        elif obj.type == 'LIGHT':
            row['light'] = [obj.data.type, obj.data.energy, list(obj.data.color)]
            if obj.data.type == 'AREA':
                row['area'] = [obj.data.shape, obj.data.size, obj.data.size_y]
        rows.append(row)
    world: JsonValue = list(scene.world.color) if scene.world else []
    if scene.world is not None and scene.world.use_nodes:
        tree = scene.world.node_tree
        if tree is None or len(tree.nodes) > 16:
            return ''
        outputs = [node for node in tree.nodes if node.type == 'OUTPUT_WORLD' and node.is_active_output]
        if len(outputs) != 1 or len(outputs[0].inputs['Surface'].links) != 1:
            return ''
        background = outputs[0].inputs['Surface'].links[0].from_node
        if (background.type != 'BACKGROUND' or background.inputs['Color'].is_linked
                or background.inputs['Strength'].is_linked):
            return ''
        world = [list(background.inputs['Color'].default_value), float(background.inputs['Strength'].default_value)]
    render = scene.render
    payload = dict(objects=rows, camera=_identity(scene.camera) if scene.camera else '', frame=scene.frame_current,
                   engine=render.engine, size=[render.resolution_x, render.resolution_y, render.resolution_percentage],
                   border=[render.use_border, render.use_crop_to_border],
                   world=world,
                   view=[scene.view_settings.view_transform, scene.view_settings.look,
                         scene.view_settings.exposure, scene.view_settings.gamma])
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


class NativeRenderEvidence:
    """One attempt's render receipt, detached from Blender's global result name.

    No rendering is initiated here. A new render in any scene invalidates the
    right to export the old global Render Result. Existing saved files remain
    independently verifiable through their persisted hashes.
    """

    def __init__(self, journey: JourneyScene, binding: dict[str, JsonValue], *,
                 saved: dict[str, JsonValue] | None = None) -> None:
        self.journey, self.binding = journey, deepcopy(binding)
        self._receipt: dict[str, JsonValue] = {}
        if saved and all(saved.get(key) == binding.get(key) for key in ('owner_id', 'attempt_id', 'scene_id')):
            self._receipt = deepcopy(saved)
        self._completed = threading.Event()
        self._cancelled = threading.Event()
        self._pending_scene: bpy.types.Scene | None = None
        self._pending_stamp = ''
        self._pending_slot = 0
        self._buffer_valid = False
        self._registered = False
        self._serial = 0
        self._file_cache: tuple | None = None
        self._decoded: tuple[int, int, str] | None = None
        self._project_cache: tuple | None = None
        self._project_valid = False

    def start(self) -> None:
        _main_thread()
        if self._registered:
            return
        bpy.app.handlers.render_pre.append(self._on_pre)
        bpy.app.handlers.render_complete.append(self._on_complete)
        bpy.app.handlers.render_cancel.append(self._on_cancel)
        self._registered = True

    def close(self) -> None:
        _main_thread()
        for callbacks, callback in ((bpy.app.handlers.render_pre, self._on_pre),
                                    (bpy.app.handlers.render_complete, self._on_complete),
                                    (bpy.app.handlers.render_cancel, self._on_cancel)):
            if callback in callbacks:
                callbacks.remove(callback)
        self._registered = False
        self._buffer_valid = False

    def _on_pre(self, scene: bpy.types.Scene, *_args: bpy.types.Scene) -> None:
        self._buffer_valid = False
        self._completed.clear()
        self._cancelled.clear()
        self._pending_scene = None
        self._pending_stamp = ''
        self._serial += 1
        # Read-only render-start metadata. Completion/cancellation callbacks
        # below only signal; all image access and saving stays on the main thread.
        if (scene.get(SCENE_ID_PROP) == self.binding.get('scene_id')
                and scene.get(OWNER_PROP) == self.binding.get('owner_id')
                and scene.get(ATTEMPT_PROP) == self.binding.get('attempt_id')):
            self._pending_scene = scene
            self._pending_stamp = _render_stamp(scene)
            image = bpy.data.images.get('Render Result')
            self._pending_slot = image.render_slots.active_index if image is not None else 0

    def _on_complete(self, *_args: bpy.types.Scene) -> None:
        self._completed.set()

    def _on_cancel(self, *_args: bpy.types.Scene) -> None:
        self._cancelled.set()

    def _harvest(self) -> None:
        _main_thread()
        if not self._completed.is_set() or bpy.app.is_job_running('RENDER'):
            return
        self._completed.clear()
        if self._cancelled.is_set() or self._pending_scene != self.journey.ensure() or not self._pending_stamp:
            return
        scene = self.journey.scene
        if _render_stamp(scene) != self._pending_stamp:
            return
        render = scene.render
        self._receipt = dict(owner_id=self.journey.owner_id, attempt_id=self.journey.attempt_id,
            scene_id=self.journey.scene_id, completed=True, stamp=self._pending_stamp,
            width=int(render.resolution_x * render.resolution_percentage / 100),
            height=int(render.resolution_y * render.resolution_percentage / 100),
            serial=self._serial, render_slot=self._pending_slot, completed_at=time.time())
        self._buffer_valid = True
        self._file_cache, self._decoded = None, None

    def payload(self) -> dict[str, JsonValue]:
        self._harvest()
        return deepcopy(self._receipt)

    def save_completed_render(self, path: str | Path) -> dict[str, JsonValue]:
        """Explicitly save this attempt's existing render; never start a render."""
        self._harvest()
        target = Path(path).resolve()
        scene = self.journey.ensure()
        if (not self._buffer_valid or not self._receipt.get('completed')
                or _render_stamp(scene) != self._receipt.get('stamp')):
            raise JourneySceneError('Render this practice scene before saving its image')
        if target.suffix.lower() != '.png' or target.exists():
            raise JourneySceneError('Choose a new PNG path for this practice render')
        image = bpy.data.images.get('Render Result')
        if image is None or image.render_slots.active_index != self._receipt.get('render_slot'):
            raise JourneySceneError('The completed render is no longer available')
        if scene.render.image_settings.file_format != 'PNG':
            raise JourneySceneError('Set the output image format to PNG before saving')
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save_render(str(target), scene=scene)
        width, height, digest = _image_details(target)
        if (width, height) != (self._receipt['width'], self._receipt['height']):
            raise JourneySceneError('The saved image does not match this completed render')
        self._receipt.update(image_path=str(target), image_sha256=digest)
        self._file_cache, self._decoded = None, None
        return self.payload()

    def record_project(self, path: str | Path) -> dict[str, JsonValue]:
        """Bind an explicitly exported, editable native practice project."""
        _main_thread()
        target = Path(path).resolve()
        if target.suffix.lower() != '.blend' or not target.is_file() or target.stat().st_size <= 12:
            raise JourneySceneError('Save an editable practice project')
        with bpy.data.libraries.load(str(target), link=False) as (available, _loaded):
            if available.scenes != [self.journey.ensure().name]:
                raise JourneySceneError('The project does not contain this practice scene')
        self._receipt.update(project_path=str(target), project_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        self._project_cache = None
        return self.payload()

    def snapshot(self) -> dict[str, JsonValue]:
        self._harvest()
        scene = self.journey.ensure()
        render = scene.render
        receipt = self._receipt
        current = bool(receipt.get('completed') and receipt.get('stamp') == _render_stamp(scene))
        result: dict[str, JsonValue] = dict(completed=current, owner_valid=True,
            configured_width=int(render.resolution_x * render.resolution_percentage / 100),
            configured_height=int(render.resolution_y * render.resolution_percentage / 100),
            configured_percentage=int(render.resolution_percentage),
            image_decodable=False, image_width=0, image_height=0,
            image_path=str(receipt.get('image_path', '')), provenance_valid=False,
            project_path=str(receipt.get('project_path', '')), project_valid=False)
        try:
            path = Path(str(receipt.get('image_path', '')))
            stat = path.stat()
            cache_key = (str(path), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
            if cache_key != self._file_cache:
                self._decoded = _image_details(path)
                self._file_cache = cache_key
            width, height, digest = self._decoded
            result.update(image_decodable=True, image_width=width, image_height=height,
                          provenance_valid=current and digest == receipt.get('image_sha256')
                          and (width, height) == (receipt.get('width'), receipt.get('height')))
            project = Path(str(receipt.get('project_path', '')))
            if project.is_file():
                stat = project.stat()
                project_key = (str(project), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
                if project_key != self._project_cache:
                    self._project_valid = hashlib.sha256(project.read_bytes()).hexdigest() == receipt.get('project_sha256')
                    self._project_cache = project_key
                result['project_valid'] = self._project_valid
        except (OSError, RuntimeError, TypeError, ValueError):
            pass
        return result
