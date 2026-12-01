"""Owned, offline practice scenes. Call only from the host's main-thread tick.

Training adds a separate Scene to the current blend file and never deletes it
on exit. Source objects, conversation drafts and editor documents are untouched.
RNA references deliberately expire on file load instead of resolving by name.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
import threading
from uuid import uuid4
import zlib

import bmesh
import bpy
from mathutils import Quaternion, Vector
import numpy as np

from ..assets.paths import app_data_dir
from ...utils.canvas_type import CANVAS_TYPE_IMAGE, set_canvas_type


OWNER_PROP = "iho_training_owner"
ROLE_PROP = "iho_training_role"
VERSION_PROP = "iho_training_version"
IMAGE_PATH_PROP = "iho_training_image_path"
SCENE_ROLE = "first-project"
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class PracticeScene:
    scene: bpy.types.Scene
    board: bpy.types.Object
    reference: bpy.types.Object
    model: bpy.types.Object
    image_path: Path
    owner_id: str


@dataclass(frozen=True)
class _Viewport:
    space: bpy.types.SpaceView3D
    rotation: tuple[float, float, float, float]
    location: tuple[float, float, float]
    distance: float
    perspective: str
    color_type: str


@dataclass
class PracticeVisit:
    practice: PracticeScene
    window: bpy.types.Window
    previous_scene: bpy.types.Scene
    previous_layer: bpy.types.ViewLayer
    selected: tuple[bpy.types.Object, ...]
    active_object: bpy.types.Object | None
    viewports: tuple[_Viewport, ...]
    active: bool = True


def _main_thread() -> None:
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Practice scenes must run on Blender's main thread")


def _mark(block: bpy.types.ID, owner: str, role: str) -> None:
    block[OWNER_PROP] = owner
    block[ROLE_PROP] = role


def _owned_object(scene: bpy.types.Scene, role: str) -> bpy.types.Object | None:
    owner = scene.get(OWNER_PROP)
    return next((item for item in scene.objects
                 if item.get(OWNER_PROP) == owner and item.get(ROLE_PROP) == role), None)


def find_practice_scene(owner_id: str = "") -> PracticeScene | None:
    """Find only complete owned scenes; names and the current selection are irrelevant."""
    _main_thread()
    for scene in bpy.data.scenes:
        owner = str(scene.get(OWNER_PROP, ""))
        if (scene.library is not None or not owner
                or (owner_id and owner != owner_id)
                or scene.get(ROLE_PROP) != SCENE_ROLE
                or scene.get(VERSION_PROP) != SCHEMA_VERSION):
            continue
        board = _owned_object(scene, "board")
        reference = _owned_object(scene, "reference")
        model = _owned_object(scene, "model")
        path = str(scene.get(IMAGE_PATH_PROP, ""))
        if board is not None and reference is not None and model is not None and path:
            return PracticeScene(scene, board, reference, model, Path(path), owner)
    return None


def _write_reference(path: Path) -> None:
    """Create a deterministic opaque PNG with NumPy and the standard library."""
    height, width = 640, 960
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    u, v = x / width, y / height
    image = np.empty((height, width, 3), dtype=np.uint8)
    for channel, (top, bottom) in enumerate(((15, 33), (30, 65), (54, 88))):
        image[:, :, channel] = top + (bottom - top) * v
    sun = ((u - .71) ** 2 + ((v - .30) * height / width) ** 2) < .105 ** 2
    image[sun] = (255, 176, 101)
    far = v > .66 - .24 * np.maximum(0, 1 - np.abs(u - .69) / .33)
    image[far] = (54, 133, 147)
    near = v > .78 - .35 * np.maximum(0, 1 - np.abs(u - .30) / .36)
    image[near] = (101, 203, 183)
    foreground = v > .92 - .20 * np.maximum(0, 1 - np.abs(u - .81) / .65)
    image[foreground] = (29, 86, 99)
    for star_x, star_y in ((.14, .19), (.34, .12), (.48, .29), (.87, .12)):
        star = (abs(u - star_x) < .0017) & (abs(v - star_y) < .0025)
        image[star] = (232, 243, 232)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b"".join(b"\x00" + row.tobytes() for row in image)
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(rows, level=6)) + chunk(b"IEND", b""))
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending")
    pending.write_bytes(png)
    pending.replace(path)


def _material(owner: str, name: str, color: tuple[float, float, float, float],
              image: bpy.types.Image | None = None) -> bpy.types.Material:
    material = bpy.data.materials.new(name)
    _mark(material, owner, "material")
    material.diffuse_color = color
    material.use_nodes = True
    nodes = material.node_tree.nodes
    # Blender localizes default node names in translated interfaces.
    shader = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = color
    shader.inputs["Roughness"].default_value = .42
    if image is not None:
        texture = nodes.new("ShaderNodeTexImage")
        texture.image = image
        nodes.active = texture
        material.node_tree.links.new(texture.outputs["Color"], shader.inputs["Base Color"])
        material.node_tree.links.new(texture.outputs["Color"], shader.inputs["Emission Color"])
        shader.inputs["Emission Strength"].default_value = .8
    return material


def _mesh_object(scene: bpy.types.Scene, owner: str, name: str, role: str,
                 vertices: list[tuple[float, float, float]], faces: list[tuple[int, ...]],
                 material: bpy.types.Material) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    _mark(mesh, owner, role)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    _mark(obj, owner, role)
    mesh.materials.append(material)
    scene.collection.objects.link(obj)
    return obj


def _box(scene: bpy.types.Scene, owner: str, name: str, role: str,
         location: tuple[float, float, float], size: tuple[float, float, float],
         material: bpy.types.Material) -> bpy.types.Object:
    x, y, z = (dimension / 2 for dimension in size)
    vertices = [(-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z),
                (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]
    obj = _mesh_object(scene, owner, name, role, vertices,
                       [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                        (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], material)
    obj.location = location
    bevel = obj.modifiers.new("Soft edges", "BEVEL")
    bevel.width = .035
    bevel.segments = 3
    return obj


def _board(scene: bpy.types.Scene, owner: str, name: str, role: str,
           location: tuple[float, float, float], width: float,
           material: bpy.types.Material, frame_material: bpy.types.Material) -> bpy.types.Object:
    height = width * 2 / 3
    obj = _mesh_object(scene, owner, name, role,
                       [(-width / 2, 0, -height / 2), (width / 2, 0, -height / 2),
                        (width / 2, 0, height / 2), (-width / 2, 0, height / 2)],
                       [(0, 1, 2, 3)], material)
    obj.location = location
    uv = obj.data.uv_layers.new(name="UVMap")
    for loop, coordinate in zip(uv.data, ((0, 0), (1, 0), (1, 1), (0, 1))):
        loop.uv = coordinate
    set_canvas_type(obj, CANVAS_TYPE_IMAGE)
    frame = _box(scene, owner, name + " frame", "decoration",
                 (location[0], location[1] + .065, location[2]),
                 (width + .13, .1, height + .13), frame_material)
    frame.hide_select = True
    return obj


def ensure_practice_scene(*, directory: Path | None = None, fresh: bool = False,
                          owner_id: str = "") -> PracticeScene:
    """Create or reuse a local practice scene without activating it or overwriting work."""
    _main_thread()
    existing = None if fresh else find_practice_scene(owner_id)
    if existing is not None:
        if not existing.image_path.is_file():
            _write_reference(existing.image_path)
        return existing
    owner = uuid4().hex
    root = Path(directory) if directory is not None else app_data_dir() / "training" / "first-project"
    path = root / owner / "reference.png"
    _write_reference(path)
    scene = bpy.data.scenes.new("InfHeartOS · Training")
    _mark(scene, owner, SCENE_ROLE)
    scene[IMAGE_PATH_PROP] = str(path)
    image = bpy.data.images.load(str(path), check_existing=False)
    _mark(image, owner, "reference-image")
    art = _material(owner, "Training · landscape", (.4, .8, .72, 1), image)
    # Board and reference use separate materials/images so applying an edit to
    # the board cannot also replace the reference the user compares it against.
    board_image = image.copy()
    _mark(board_image, owner, "board-image")
    board_material = _material(owner, "Training · editable artwork", (.4, .8, .72, 1), board_image)
    navy = _material(owner, "Training · graphite", (.035, .058, .078, 1))
    pale = _material(owner, "Training · porcelain", (.65, .74, .73, 1))
    mint = _material(owner, "Training · mint", (.20, .67, .57, 1))
    board = _board(scene, owner, "Your artwork", "board", (-1.1, .5, 2.2), 4.5, board_material, navy)
    reference = _board(scene, owner, "Original reference", "reference", (2.7, .52, 3.0), 1.8, art, navy)
    _box(scene, owner, "Training platform", "decoration", (.2, .5, -.15), (8.2, 4.5, .3), navy)
    _box(scene, owner, "Model plinth", "decoration", (2.65, .45, .32), (1.5, 1.3, .64), pale)
    mesh = bpy.data.meshes.new("Training sculpture")
    _mark(mesh, owner, "model")
    bm = bmesh.new()
    try:
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=.65)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    model = bpy.data.objects.new("Practice sculpture", mesh)
    _mark(model, owner, "model")
    scene.collection.objects.link(model)
    model.location = (2.65, .45, 1.3)
    model.rotation_euler = (.1, .2, .15)
    model.data.materials.append(mint)
    world = bpy.data.worlds.new("Training environment")
    _mark(world, owner, "world")
    world.color = (.075, .09, .12)
    scene.world = world
    light_data = bpy.data.lights.new("Training key light", "AREA")
    _mark(light_data, owner, "light")
    light_data.energy = 650
    light_data.shape = "DISK"
    light_data.size = 5
    light = bpy.data.objects.new("Training key light", light_data)
    _mark(light, owner, "light")
    scene.collection.objects.link(light)
    light.location = (1, -3, 7)
    light.rotation_euler = (Vector((0, .4, 1.6)) - light.location).to_track_quat("-Z", "Y").to_euler()
    # Mark complete only after all required resources exist. An interrupted
    # construction cannot be mistaken for a usable existing lesson.
    scene[VERSION_PROP] = SCHEMA_VERSION
    return PracticeScene(scene, board, reference, model, path, owner)


def _viewports(window: bpy.types.Window) -> tuple[_Viewport, ...]:
    result = []
    for area in window.screen.areas:
        if area.type != "VIEW_3D":
            continue
        space = area.spaces.active
        region = space.region_3d
        if region is not None:
            result.append(_Viewport(space, tuple(region.view_rotation), tuple(region.view_location),
                                    region.view_distance, region.view_perspective,
                                    space.shading.color_type))
    return tuple(result)


def enter_practice(context: bpy.types.Context, existing: PracticeVisit | None = None,
                   *, directory: Path | None = None, fresh: bool = False,
                   owner_id: str = "") -> PracticeVisit:
    """Activate training and remember the source Scene/selection/view for this visit."""
    _main_thread()
    if context.window is None:
        raise RuntimeError("Open a Blender window to enter training")
    if context.mode != "OBJECT":
        raise RuntimeError("Return to Object Mode before entering training")
    if existing is not None and existing.active:
        try:
            if context.window == existing.window and context.window.scene == existing.practice.scene:
                return existing
        except ReferenceError:
            existing.active = False
    practice = ensure_practice_scene(directory=directory, fresh=fresh, owner_id=owner_id)
    window = context.window
    layer = window.view_layer
    visit = PracticeVisit(practice, window, window.scene, layer,
                          tuple(item for item in layer.objects if item.select_get(view_layer=layer)),
                          layer.objects.active, _viewports(window))
    window.scene = practice.scene
    layer = window.view_layer
    for item in layer.objects:
        item.select_set(False, view_layer=layer)
    layer.objects.active = None
    direction = Vector((0, .5, 1.95)) - Vector((.6, -12, 5))
    for snapshot in visit.viewports:
        region = snapshot.space.region_3d
        region.view_rotation = direction.to_track_quat("-Z", "Y")
        region.view_location = (.15, .4, 1.95)
        region.view_distance = 10.4
        region.view_perspective = "ORTHO"
        snapshot.space.shading.color_type = "TEXTURE"
    return visit


def leave_practice(visit: PracticeVisit, context: bpy.types.Context | None = None) -> bool:
    """Return if the original window/file still owns this visit; never delete data.

    If the source Scene was deleted, choose an existing non-training Scene. A
    file load invalidates RNA handles, and an independent scene switch wins over
    an old visit. False means no original location could be restored.
    """
    _main_thread()
    if not visit.active:
        return False
    context = bpy.context if context is None else context
    try:
        window = visit.window
        if (not any(item == window for item in context.window_manager.windows)
                or window.scene != visit.practice.scene):
            visit.active = False
            return False
        if any(item.mode != "OBJECT" for item in window.view_layer.objects):
            raise RuntimeError("Return to Object Mode before leaving training")
        source = visit.previous_scene
        source.name  # Fail closed after a file load or removal of the source.
    except ReferenceError:
        visit.active = False
        try:
            if visit.window.scene != visit.practice.scene:
                return False
        except ReferenceError:
            return False
        source = next((scene for scene in bpy.data.scenes if scene.get(ROLE_PROP) != SCENE_ROLE), None)
        if source is None:
            return False
        visit.window.scene = source
        return False
    visit.active = False
    window.scene = source
    try:
        if any(layer == visit.previous_layer for layer in source.view_layers):
            window.view_layer = visit.previous_layer
    except ReferenceError:
        pass
    layer = window.view_layer
    live_objects = {item.as_pointer() for item in layer.objects}
    selected = set()
    for item in visit.selected:
        try:
            if item.as_pointer() in live_objects:
                selected.add(item.as_pointer())
        except ReferenceError:
            continue
    for item in layer.objects:
        item.select_set(item.as_pointer() in selected, view_layer=layer)
    try:
        active = visit.active_object
        layer.objects.active = active if active is not None and active.as_pointer() in live_objects else None
    except ReferenceError:
        layer.objects.active = None
    live_spaces = {space.as_pointer() for area in window.screen.areas for space in area.spaces}
    for snapshot in visit.viewports:
        try:
            if snapshot.space.as_pointer() not in live_spaces:
                continue
            region = snapshot.space.region_3d
            if region is None:
                continue
            region.view_rotation = Quaternion(snapshot.rotation)
            region.view_location = snapshot.location
            region.view_distance = snapshot.distance
            region.view_perspective = snapshot.perspective
            snapshot.space.shading.color_type = snapshot.color_type
        except ReferenceError:
            continue
    return True
