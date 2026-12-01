"""Isolated native PBR viewport; imported data belongs only to this preview."""
from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import time
from typing import TYPE_CHECKING

import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree
from slimgui import imgui

from ..core.model_import import _import_model_objects
from ..core.seamless_texture import is_seamless_texture_file
from ...utils.model_reference_render import _model_import_context, _TEMP_DATA
from .material_preview import MaterialPreview, build_preview
from .model_view_state import ModelViewState
from .preview_grid import PreviewGrid
from .model_view_controls import draw_preview_backdrop
from .cover_image import compose_backdrop, save_png
from .texture import TexturePool
from .widgets import CustomWidgets
from .preview_performance import BUDGETS, SETTLE_SECONDS, MotionSampling, PreviewFrameStats, preview_size
from .preview_runtime import alive, runtime_only, track
from .preview_view import Setting, borrow_view, same
from .preview_textures import PreviewTextures
from .preview_color import preview_color_gain
from .preview_color_pass import PreviewColorPass
from . import preview_video_still
from ...logger import logger

if TYPE_CHECKING:
    from ..assets.preview_prep import PreparedPreview


PRESET_COLORS = {"white": (.72, .74, .78, 1), "graphite": (.045, .065, .075, 1),
                 "gold": (.83, .56, .18, 1), "silver": (.65, .72, .78, 1), "teal": (.02, .65, .65, 1)}
DIAGNOSTIC_MODES = frozenset({"normal", "depth"})
# Recently shown models stay loaded for a quick return, within these bounds.
PARKED_MODELS = 2
PARKED_TRIANGLES = 1_500_000
# The first frame waits this long for texture tiers before rendering without them.
TIER_WAIT_SECONDS = 1.0


@dataclass
class ParkedModel:
    """A loaded preview scene kept for a quick return; the GPU target stays with the viewport."""
    scene: bpy.types.Scene
    owned: list[bpy.types.ID]
    objects: list[bpy.types.Object]
    meshes: list[tuple[bpy.types.Mesh, tuple[bool, ...]]]
    materials: list[tuple[bpy.types.Mesh, tuple[bpy.types.Material | None, ...]]]
    normals: dict[str, tuple[tuple[float, float, float], ...]]
    surface_mode: str
    applied_slots: str
    diagnostics: dict[str, bpy.types.Material]
    presets: dict[str, bpy.types.Material]
    overrides: dict[int, bpy.types.Material]
    textures: PreviewTextures
    center: Vector
    radius: float
    bounds: tuple[Vector, Vector]
    ground: float
    vertices: int
    triangles: int
    missing_textures: tuple[str, ...]
    material: MaterialPreview | None

    def alive(self) -> bool:
        return alive(self.scene) and all(alive(item) for item in self.objects)

    def release(self) -> None:
        self.textures.clear()
        owned = [item for item in self.owned if alive(item)]
        if owned:
            bpy.data.batch_remove(owned)

    def discard(self) -> None:
        """Release the data, or only forget it when undo or a file load already freed it."""
        if self.alive():
            self.release()
        else:
            self.textures.forget()


def _set_input(socket: bpy.types.NodeSocket, value: float | Vector) -> None:
    """Write a node input only on change: each write re-evaluates its material."""
    if isinstance(value, Vector):
        if not same(tuple(socket.default_value), tuple(value)):
            socket.default_value = value
    elif not same(socket.default_value, float(value)):
        socket.default_value = value


class ModelViewport:
    def __init__(self) -> None:
        self.path = self.error = ""
        self.loading = False
        self.settings = ModelViewState()
        self.dynamic_resolution = True
        self.vertices = self.triangles = 0
        self.missing_textures: tuple[str, ...] = ()
        self._generation = 0
        self._scene: bpy.types.Scene | None = None
        self._owned: list[bpy.types.ID] = []
        self._center, self._radius = Vector((0, 0, 0)), 1.0
        self._meshes: list[tuple[bpy.types.Mesh, tuple[bool, ...]]] = []
        self._materials: list[tuple[bpy.types.Mesh, tuple[bpy.types.Material | None, ...]]] = []
        self._pending = False
        self._surface_mode = "original"
        self._normals: dict[str, tuple[tuple[float, float, float], ...]] = {}
        self._offscreen = None
        self._texture_id = 0
        self._render_token: tuple | None = None
        self._shader = None
        self._wire_shader = None
        self._wire = None
        self._surface = None
        self._ground = -1.0
        self._grid: PreviewGrid | None = None
        self._picking: list[tuple[Matrix, BVHTree]] | None = None
        self._diagnostics: dict[str, bpy.types.Material] = {}
        self._presets: dict[str, bpy.types.Material] = {}
        self._last_tick = time.monotonic()
        self.stats = PreviewFrameStats()
        self.textures = PreviewTextures()
        self._color_pass = PreviewColorPass()
        self._serial = self._presented = 0
        self._last_interaction = 0.0
        self._last_draw = 0.0
        self.visible = False
        self._objects: list[bpy.types.Object] = []
        self._bounds: tuple[Vector, Vector] | None = None
        self.load_count = 0
        self.render_count = 0
        self.geometry_metrics: dict[str, float] = {}
        self._applied_slots = "original"
        self._overrides: dict[int, bpy.types.Material] = {}
        self.motion = MotionSampling()
        self._motion_frame = False
        self._render_ms = 0.0
        self._frame_size: tuple[float, float] = (1.0, 1.0)
        self._frame_state: tuple = ()
        self._frame_path = ""
        self._loaded_at = 0.0
        self._parked: OrderedDict[str, ParkedModel] = OrderedDict()
        # A seamless texture shown on preview shapes instead of an imported model.
        self._material: MaterialPreview | None = None
        track(self)

    @property
    def has_frame(self) -> bool:
        """A finished 3D frame of the current model is on screen."""
        return bool(self._texture_id) and self._frame_path == self.path and bool(self.path)

    @property
    def loaded(self) -> bool:
        """The model's data is in memory, so its counts are known."""
        return self._scene is not None

    def request(self, path: str, *, fresh: bool = False, restore: bool = True) -> int:
        """Show ``path`` next; a recently parked copy of it returns at once.

        ``restore`` off (Low quality shows no 3D) leaves the parked copy parked
        for a later return; ``fresh`` loads the model anew.
        """
        self.park()
        parked = self._parked.pop(path, None) if fresh or restore else None
        self.stats = PreviewFrameStats()
        self.path, self.loading = path, True
        if parked is not None:
            if fresh or not parked.alive():
                parked.discard()
            else:
                self._restore(parked)
                self.loading = False
        return self._generation

    def park(self) -> None:
        """Keep the shown model loaded for a quick return; the GPU target stays for the next one."""
        if self._scene is not None and not self.error and self.path and alive(self._scene):
            self._parked[self.path] = self._detach()
            while self._parked and (len(self._parked) > PARKED_MODELS or
                                    sum(item.triangles for item in self._parked.values()) > PARKED_TRIANGLES):
                self._parked.popitem(last=False)[1].discard()
        else:
            self._release_scene()
        self._reset_view_state()

    def _detach(self) -> ParkedModel:
        parked = ParkedModel(
            scene=self._scene, owned=self._owned, objects=self._objects, meshes=self._meshes,
            materials=self._materials, normals=self._normals, surface_mode=self._surface_mode,
            applied_slots=self._applied_slots, diagnostics=self._diagnostics, presets=self._presets,
            overrides=self._overrides, textures=self.textures, center=self._center, radius=self._radius,
            bounds=self._bounds, ground=self._ground, vertices=self.vertices, triangles=self.triangles,
            missing_textures=self.missing_textures, material=self._material)
        self._reset_scene_fields()
        return parked

    def _restore(self, parked: ParkedModel) -> None:
        self._scene, self._owned, self._objects = parked.scene, parked.owned, parked.objects
        self._meshes, self._materials, self._normals = parked.meshes, parked.materials, parked.normals
        self._surface_mode, self._applied_slots = parked.surface_mode, parked.applied_slots
        self._diagnostics, self._presets, self._overrides = parked.diagnostics, parked.presets, parked.overrides
        self.textures, self._center, self._radius = parked.textures, parked.center, parked.radius
        self._bounds, self._ground = parked.bounds, parked.ground
        self.vertices, self.triangles, self.missing_textures = parked.vertices, parked.triangles, parked.missing_textures
        self._material = parked.material
        self._loaded_at = time.monotonic()

    def _release_parked(self) -> None:
        while self._parked:
            self._parked.popitem()[1].discard()

    def _reset_scene_fields(self) -> None:
        self._scene = self._bounds = None
        self._objects, self._owned, self._meshes, self._materials = [], [], [], []
        self._diagnostics, self._presets, self._overrides = {}, {}, {}
        self._applied_slots = self._surface_mode = "original"
        self._normals = {}
        self.textures = PreviewTextures()
        self._surface = self._wire = self._shader = self._wire_shader = None
        self._picking = None
        self.vertices = self.triangles = 0
        self.missing_textures = ()
        self._material = None
        self._center, self._radius, self._ground = Vector((0, 0, 0)), 1.0, -1.0

    def _reset_view_state(self) -> None:
        self._generation += 1
        self._render_token = None
        self.path = self.error = ""
        self.loading = self._pending = False
        self.settings = ModelViewState()
        self.motion = MotionSampling()
        self._serial = self._presented = 0
        self._last_draw = 0.0
        self.visible = False
        self._frame_path = ""

    def load(self, context: bpy.types.Context, path: str, generation: int, *, preview_path: str = "",
             prepared: PreparedPreview | None = None, source: bpy.types.Object | None = None) -> None:
        """Import the model, append its prepared native scene, or copy the scene object ``source`` (``path`` is then
        only the preview's key); the last two need no importer."""
        if self.path != path or generation != self._generation:
            return
        if self.settings.quality == "low" or self._scene is not None:
            self.loading = False
            return
        parked = self._parked.pop(path, None)
        if parked is not None and parked.alive() and not preview_path:
            # Kept while Low showed no 3D; returning to 3D needs no import.
            self._restore(parked)
            self.loading = False
            return
        if parked is not None:
            parked.discard()
        before = {name: set(getattr(bpy.data, name)) for name in _TEMP_DATA}
        try:
            self.load_count += 1
            scene = self._scene = bpy.data.scenes.new("InfHeart Asset Preview")
            scene.render.engine = "BLENDER_EEVEE"
            material = is_seamless_texture_file(path)
            # A texture's single maps must read as stored; AgX would re-tone them.
            scene.view_settings.view_transform = "Standard" if material else "AgX"
            # The shared GPU pass owns exposure, including its identity at EV 0.
            scene.view_settings.exposure = 0.0
            scene.render.use_simplify = True
            scene.render.simplify_subdivision = 0
            scene.eevee.use_shadows = False
            scene.eevee.use_raytracing = False
            if material:
                self._material = build_preview(scene, path, Path(path).parent.name)
                imported = [self._material.active]
            elif prepared is not None:
                imported = self._append(scene, prepared)
            elif source is not None:
                imported = self._copy(context, scene, source)
            else:
                with _model_import_context(context, scene) as import_context:
                    imported = _import_model_objects(preview_path or path, context=import_context)
                    import_context.view_layer.update()
            corners = []
            for source in imported:
                if source.type != "MESH":
                    continue
                self._objects.append(source)
                mesh = source.data
                self._meshes.append((mesh, ()))
                self._materials.append((mesh, tuple(mesh.materials)))
                self.vertices += len(mesh.vertices)
                self.triangles += len(mesh.loops) - 2 * len(mesh.polygons)
                corners.extend(source.matrix_world @ Vector(corner) for corner in source.bound_box)
            if self._material is not None:
                corners = self._material.corners
            if not corners:
                raise ValueError("Model contains no geometry")
            low = Vector(tuple(min(v[i] for v in corners) for i in range(3)))
            high = Vector(tuple(max(v[i] for v in corners) for i in range(3)))
            self._center, self._radius = (low + high) * .5, max((high - low).length * .5, 1e-6)
            self._bounds = ((low - self._center) / self._radius, (high - self._center) / self._radius)
            self._ground = self._bounds[0].z
            materials = list({m.as_pointer(): m for _mesh, slots in self._materials for m in slots if m is not None}.values())
            if self._material is not None:
                # Every map's material shares the budgeted texture copies from the start.
                materials = list(self._material.materials.values())
            self.textures.collect(materials)
            if prepared is not None:
                self.textures.provide(prepared.tiers)
            for material in materials:
                if material.use_nodes:
                    principled = next((n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                    if principled is not None:
                        material.diffuse_color = principled.inputs["Base Color"].default_value
                        texture = next((link.from_node for link in principled.inputs["Base Color"].links
                                        if link.from_node.type == "TEX_IMAGE"), None)
                        if texture is not None:
                            material.node_tree.nodes.active = texture
            self.textures.set_limit(BUDGETS[self.settings.quality].texture)
            images = [image for image in bpy.data.images if image not in before["images"]]
            self.missing_textures = tuple(image.filepath for image in images if image.source == "FILE" and not image.packed_file and not Path(bpy.path.abspath(image.filepath)).is_file())
            if prepared is not None:
                self.missing_textures += prepared.missing_textures
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.loading = False
            self._loaded_at = time.monotonic()
            self._owned = [item for name, previous in before.items() for item in getattr(bpy.data, name) if item not in previous]
            for item in self._owned:
                runtime_only(item)
            if self.error:
                self._release_scene()

    @staticmethod
    def _append(scene: bpy.types.Scene, prepared: PreparedPreview) -> list[bpy.types.Object]:
        """Objects of a prepared scene, appended into the preview scene; no importer, no scene switch."""
        with bpy.data.libraries.load(str(prepared.scene), link=False) as (source, target):
            target.objects = list(source.objects)
        objects = [obj for obj in target.objects if obj is not None]
        for obj in objects:
            scene.collection.objects.link(obj)
        scene.view_layers[0].update()
        return objects

    @staticmethod
    def _copy(context: bpy.types.Context, scene: bpy.types.Scene, source: bpy.types.Object) -> list[bpy.types.Object]:
        """A private copy of ``source``'s evaluated mesh in the preview scene. Its materials and node groups are
        copies too: the preview rewires their image nodes to budgeted textures."""
        depsgraph = context.evaluated_depsgraph_get()
        mesh = bpy.data.meshes.new_from_object(source.evaluated_get(depsgraph), preserve_all_data_layers=True,
                                               depsgraph=depsgraph)
        groups: dict[int, bpy.types.NodeTree] = {}

        def own_groups(tree: bpy.types.NodeTree) -> None:
            for node in tree.nodes:
                if node.type != "GROUP" or node.node_tree is None:
                    continue
                key = node.node_tree.as_pointer()
                if key not in groups:
                    groups[key] = node.node_tree.copy()
                    own_groups(groups[key])
                node.node_tree = groups[key]

        copies: dict[int, bpy.types.Material] = {}
        for index, slot in enumerate(source.material_slots):
            material = slot.material
            if material is None:
                continue
            copy = copies.get(material.as_pointer())
            if copy is None:
                copy = copies[material.as_pointer()] = material.copy()
                if copy.node_tree is not None:
                    own_groups(copy.node_tree)
            if index < len(mesh.materials):
                mesh.materials[index] = copy
            else:
                mesh.materials.append(copy)
        obj = bpy.data.objects.new(source.name, mesh)
        scene.collection.objects.link(obj)
        scene.view_layers[0].update()
        return [obj]

    def _build_picking(self) -> None:
        """Per-object BVH trees from Blender's evaluated meshes, several times faster than lists."""
        started = time.perf_counter()
        depsgraph = self._scene.view_layers[0].depsgraph
        self._picking = [(source.matrix_world.inverted(), BVHTree.FromObject(source, depsgraph))
                         for source in self._objects]
        self.geometry_metrics["picking_ms"] = (time.perf_counter() - started) * 1000

    def _geometry(self) -> None:
        """Depth-seeding surface and wireframe batches for guides, built once per model."""
        if self._surface is not None:
            return
        started = time.perf_counter()
        positions, faces, wire = [], [], []
        offset = 0
        depsgraph = self._scene.view_layers[0].depsgraph
        for source in self._objects:
            evaluated = source.evaluated_get(depsgraph)
            mesh = evaluated.to_mesh()
            try:
                mesh.calc_loop_triangles()
                points = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
                mesh.vertices.foreach_get("co", points)
                matrix = np.array(source.matrix_world, dtype=np.float32)
                points = (points.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3] - np.array(self._center)) / self._radius
                triangles = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
                mesh.loop_triangles.foreach_get("vertices", triangles)
                positions.append(points)
                faces.append(triangles.reshape(-1, 3) + offset)
                offset += len(points)
                indices = np.empty(len(mesh.edges) * 2, dtype=np.int32)
                mesh.edges.foreach_get("vertices", indices)
                stride = max(1, math.ceil(len(mesh.edges) / 100000))
                wire.append(points[indices.reshape(-1, 2)[::stride]].reshape(-1, 3))
            finally:
                evaluated.to_mesh_clear()
        points, triangles = np.concatenate(positions), np.concatenate(faces)
        self._shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        self._surface = batch_for_shader(self._shader, "TRIS", {"pos": points}, indices=triangles)
        self._wire_shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        self._wire = batch_for_shader(self._wire_shader, "LINES", {"pos": np.concatenate(wire)})
        self.geometry_metrics["guides_ms"] = (time.perf_counter() - started) * 1000
        self.geometry_metrics["source_arrays_bytes"] = points.nbytes + triangles.nbytes + sum(value.nbytes for value in wire)

    def apply_quality(self, quality: str, *, explicit: bool = False) -> None:
        self.settings.apply_quality(quality, explicit=explicit)
        self.error = ""
        self.stats.reset_sampling(time.monotonic())
        self.motion = MotionSampling()
        self._render_token = None
        if quality == "low":
            self.loading = False
            self._free_target()
            self.textures.pause()
            self._release_parked()
            self._surface = self._wire = self._shader = None
            self._grid = self._picking = None
        elif self._scene is not None:
            self.textures.set_limit(BUDGETS[quality].texture)

    def _preview_material(self, name: str, color: tuple[float, float, float, float]) -> bpy.types.Material:
        material = bpy.data.materials.new("InfHeart Preview " + name)
        runtime_only(material)
        self._owned.append(material)
        material.use_nodes = True
        shader = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
        shader.inputs["Base Color"].default_value = color
        return material

    def _diagnostic(self, mode: str) -> bpy.types.Material:
        material = bpy.data.materials.new("InfHeart Preview " + mode)
        runtime_only(material)
        self._owned.append(material)
        material.use_nodes = True
        nodes, links = material.node_tree.nodes, material.node_tree.links
        nodes.clear()
        output = nodes.new("ShaderNodeOutputMaterial")
        emission = nodes.new("ShaderNodeEmission")
        links.new(emission.outputs[0], output.inputs["Surface"])
        if mode == "normal":
            geometry = nodes.new("ShaderNodeNewGeometry")
            combine = nodes.new("ShaderNodeCombineXYZ")
            # Offscreen draw_view3d supplies a view matrix without replacing
            # the scene camera used by shader CAMERA-space transforms.
            for axis in range(3):
                dot = nodes.new("ShaderNodeVectorMath")
                dot.name, dot.operation = f"Preview Normal {axis}", "DOT_PRODUCT"
                links.new(geometry.outputs["Normal"], dot.inputs[0])
                links.new(dot.outputs["Value"], combine.inputs[axis])
            mapping = nodes.new("ShaderNodeVectorMath")
            mapping.operation = "MULTIPLY_ADD"
            mapping.inputs[1].default_value = (.5, .5, .5)
            mapping.inputs[2].default_value = (.5, .5, .5)
            links.new(combine.outputs[0], mapping.inputs[0])
            links.new(mapping.outputs[0], emission.inputs[0])
        else:
            camera = nodes.new("ShaderNodeCameraData")
            mapping = nodes.new("ShaderNodeMapRange")
            mapping.inputs["To Min"].default_value, mapping.inputs["To Max"].default_value = 1, 0
            links.new(camera.outputs["View Z Depth"], mapping.inputs["Value"])
            links.new(mapping.outputs[0], emission.inputs[0])
        return material

    def revalidate(self) -> None:
        """After undo or redo: forget scenes Blender freed; the owner reloads the shown model."""
        for path, parked in list(self._parked.items()):
            if not parked.alive():
                parked.textures.forget()
                del self._parked[path]
        if self._scene is not None and not (alive(self._scene) and all(alive(item) for item in self._objects)):
            self.invalidate()

    def invalidate(self) -> None:
        """Drop references to freed preview data without touching it.

        The camera, the model path and the last frame stay: the owner reloads
        the same model while the previous image remains on screen.
        """
        self._generation += 1
        for parked in self._parked.values():
            parked.textures.forget()
        self._parked.clear()
        self.textures.forget()
        self._reset_scene_fields()
        self.loading = self._pending = False
        self.error = ""
        self._render_token = None

    def reset_view(self) -> None:
        self.settings.reset_view()

    def matrices(self, width: float, height: float) -> tuple[Matrix, Matrix]:
        state = self.settings
        aspect, near, far = width / height, max(.0005, min(.01, state.distance * .005)), 100.0
        tangent = math.tan(math.radians(45) / 2)
        # Fit the same bounding sphere in portrait and landscape viewports.
        vertical = tangent / min(1.0, aspect)
        if state.orthographic:
            span = state.distance * vertical
            projection = Matrix(((1 / (aspect * span), 0, 0, 0), (0, 1 / span, 0, 0), (0, 0, -2 / (far - near), -(far + near) / (far - near)), (0, 0, 0, 1)))
        else:
            projection = Matrix(((1 / (aspect * vertical), 0, 0, 0), (0, 1 / vertical, 0, 0), (0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)), (0, 0, -1, 0)))
        rotation = Euler((math.pi / 2 - state.pitch, 0, state.yaw), "XYZ").to_matrix().to_4x4()
        view = Matrix.Translation((0, 0, -state.distance)) @ rotation.inverted() @ Matrix.Translation(-Vector(state.target))
        return view, projection

    def render(self, size: tuple[float, float], *, target_size: tuple[int, int] | None = None,
               samples: int | None = None) -> int:
        """Render the current state; ``samples`` below the quality's count is a motion frame."""
        state = self.settings
        if state.quality == "low" or self._scene is None:
            return 0
        width, height = target_size or preview_size(size, state.quality)
        full = BUDGETS[state.quality].samples
        samples = max(1, min(samples or full, full))
        token = (size, width, height, samples, tuple(state.encode().items()), self._generation)
        if self._offscreen is not None and token == self._render_token:
            return self._texture_id
        target = self._offscreen
        replacement = target is None or target.width != width or target.height != height
        if replacement:
            target = gpu.types.GPUOffScreen(width, height)
        try:
            self._render_frame(size, target, samples)
        except Exception:
            if replacement:
                target.free()
            raise
        # Publish only a completed replacement; allocation/render failures keep
        # the previous image alive. There is never more than one retained target.
        if replacement:
            self._free_target()
            self._offscreen = target
            texture = target.texture_color
            self._texture_id = id(texture)
            TexturePool.TEXTURE_ID_MAP[self._texture_id] = texture
        self._render_token = token
        self._frame_size, self._frame_state, self._frame_path = size, token[4], self.path
        self._serial += 1
        self.render_count += 1
        return self._texture_id

    def _render_frame(self, size: tuple[float, float], target: gpu.types.GPUOffScreen, samples: int) -> None:
        state = self.settings
        if self._material is not None:
            self._sync_material()
        # Projection belongs to the displayed canvas, not the quantized GPU
        # target. Model, guides and picking must use the same logical aspect.
        view, projection = self.matrices(*size)
        native_view = view @ Matrix.Scale(1 / self._radius, 4) @ Matrix.Translation(-self._center)
        self._sync_preview(native_view, samples)
        layer = self._scene.view_layers[0]
        layer.update()
        with borrow_view(self._view_settings()) as (space, region):
            target.draw_view3d(self._scene, layer, space, region, native_view, projection,
                               do_color_management=state.mode not in DIAGNOSTIC_MODES, draw_background=False)
        if BUDGETS[state.quality].lit and state.mode not in DIAGNOSTIC_MODES and (state.exposure != 0 or state.temperature != 6500):
            self._color_pass.apply(target, preview_color_gain(state.exposure, state.temperature))
        self._draw_guides(target, view, projection, size)

    @property
    def is_material(self) -> bool:
        """A seamless texture on preview shapes is shown, not an imported model."""
        return self._material is not None

    def _sync_material(self) -> None:
        """Show the chosen shape wearing the chosen map; the slot mechanism then assigns it."""
        preview, state = self._material, self.settings
        if (state.material_shape, state.material_map) == (preview.shape, preview.map):
            return
        preview.show(state.material_shape, state.material_map)
        source = preview.active
        mesh = source.data
        self._objects = [source]
        self._meshes = [(mesh, ())]
        self._materials = [(mesh, (preview.material,))]
        self.vertices = len(mesh.vertices)
        self.triangles = len(mesh.loops) - 2 * len(mesh.polygons)
        # Guides, picking, surface flags and slots belong to the previous shape or map.
        self._surface = self._wire = self._shader = self._wire_shader = None
        self._picking = None
        self._surface_mode = self._applied_slots = ""

    def _sync_preview(self, native_view: Matrix, samples: int) -> None:
        """Bring preview-owned data to the current state, writing only what changed.

        Writes are not free: a sample count notifies every editor, a material
        slot rebuilds the mesh's GPU data, and a node input re-evaluates its
        material. Steady frames therefore write nothing.
        """
        state = self.settings
        if self._scene.eevee.taa_samples != samples:
            self._scene.eevee.taa_samples = samples
        if state.surface != self._surface_mode:
            for index, (mesh, original) in enumerate(self._meshes):
                if not original:
                    original = tuple(poly.use_smooth for poly in mesh.polygons)
                    self._meshes[index] = (mesh, original)
                    if mesh.has_custom_normals:
                        self._normals[mesh.name] = tuple(tuple(n.vector) for n in mesh.corner_normals)
                flags = original if state.surface == "original" else [state.surface == "smooth"] * len(original)
                mesh.polygons.foreach_set("use_smooth", flags)
                if mesh.name in self._normals:
                    normals = self._normals[mesh.name] if state.surface == "original" else [(0, 0, 0)] * len(mesh.loops)
                    mesh.normals_split_custom_set(normals)
                mesh.update()
            self._surface_mode = state.surface
        if state.mode in DIAGNOSTIC_MODES and state.mode not in self._diagnostics:
            self._diagnostics[state.mode] = self._diagnostic(state.mode)
        if state.mode in PRESET_COLORS and state.mode not in self._presets:
            self._presets[state.mode] = self._preview_material(state.mode, PRESET_COLORS[state.mode])
        if state.mode in DIAGNOSTIC_MODES or state.mode in PRESET_COLORS:
            slots = state.mode
        elif state.mode == "material" and state.material_override and BUDGETS[state.quality].lit:
            slots = "override"
        else:
            slots = "original"
        if slots != self._applied_slots:
            self._apply_slots(slots)
        if state.mode == "normal":
            nodes = self._diagnostics["normal"].node_tree.nodes
            rotation = native_view.to_3x3()
            for axis in range(3):
                _set_input(nodes[f"Preview Normal {axis}"].inputs[1], rotation.row[axis].normalized())
        elif state.mode == "depth":
            mapping = next(n for n in self._diagnostics["depth"].node_tree.nodes if n.type == "MAP_RANGE")
            _set_input(mapping.inputs["From Min"], (state.distance - 1) * self._radius)
            _set_input(mapping.inputs["From Max"], (state.distance + 1) * self._radius)
        elif state.mode in PRESET_COLORS:
            shader = next(node for node in self._presets[state.mode].node_tree.nodes if node.type == "BSDF_PRINCIPLED")
            _set_input(shader.inputs["Roughness"], state.roughness)
            _set_input(shader.inputs["Metallic"], 0.0 if state.mode == "white" else state.metallic)
        elif slots == "override":
            for material in self._override_materials():
                for node in material.node_tree.nodes:
                    if node.type == "BSDF_PRINCIPLED":
                        _set_input(node.inputs["Roughness"], state.roughness)
                        _set_input(node.inputs["Metallic"], state.metallic)

    def _apply_slots(self, slots: str) -> None:
        """Point every material slot at the mode's materials; only mode changes get here."""
        for mesh, materials in self._materials:
            if slots == "original":
                wanted = list(materials)
            elif slots == "override":
                wanted = [self._override(material) for material in materials] or [self._empty_original()]
            else:
                wanted = [self._diagnostics.get(slots) or self._presets[slots]] * max(1, len(materials))
            current = mesh.materials
            if len(current) != len(wanted):
                current.clear()
                for material in wanted:
                    current.append(material)
                continue
            for index, material in enumerate(wanted):
                if current[index] != material:
                    current[index] = material
        self._applied_slots = slots

    def _override(self, material: bpy.types.Material | None) -> bpy.types.Material | None:
        """A preview copy with unlinked roughness and metallic inputs; textures stay linked.

        Imported materials stay untouched, and toggling the override only swaps
        slots between two already compiled materials.
        """
        if material is None or not material.use_nodes:
            return material
        key = material.as_pointer()
        copy = self._overrides.get(key)
        if copy is None:
            copy = self._overrides[key] = material.copy()
            runtime_only(copy)
            self._owned.append(copy)
            tree = copy.node_tree
            for node in tree.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    for name in ("Roughness", "Metallic"):
                        for link in tuple(node.inputs[name].links):
                            tree.links.remove(link)
            self.textures.adopt(material, copy)
        return copy

    def _empty_original(self) -> bpy.types.Material:
        """Stand-in for meshes imported without materials while the override is on."""
        if "original-empty" not in self._presets:
            self._presets["original-empty"] = self._preview_material("Empty original", (.72, .74, .78, 1))
        return self._presets["original-empty"]

    def _override_materials(self) -> list[bpy.types.Material]:
        materials = list(self._overrides.values())
        if "original-empty" in self._presets:
            materials.append(self._presets["original-empty"])
        return materials

    def _view_settings(self) -> list[Setting]:
        """The 3D view settings draw_view3d reads; the shading type first, type-dependent fields after it."""
        state = self.settings
        if BUDGETS[state.quality].lit or state.mode in DIAGNOSTIC_MODES:
            settings: list[Setting] = [
                ("shading", "type", "MATERIAL"), ("shading", "use_scene_world", False),
                ("shading", "use_scene_lights", False), ("shading", "studio_light", state.environment),
                ("shading", "studiolight_rotate_z", float(state.environment_angle)),
                ("shading", "studiolight_intensity", float(state.strength)),
                ("shading", "studiolight_background_alpha", 0.0), ("shading", "render_pass", "COMBINED")]
        else:
            preset = PRESET_COLORS.get(state.mode)
            settings = [("shading", "type", "SOLID"), ("shading", "light", "FLAT"),
                        ("shading", "color_type", "SINGLE" if preset else "TEXTURE"),
                        ("shading", "show_shadows", False), ("shading", "show_cavity", False),
                        # Blender's default 3D view draws it, so previews always have.
                        ("shading", "show_object_outline", True), ("shading", "show_xray", False),
                        ("shading", "show_backface_culling", False), ("shading", "background_type", "VIEWPORT"),
                        ("shading", "background_color", (.025, .025, .031))]
            if preset:
                settings.append(("shading", "single_color", preset[:3]))
        return settings + [("shading", "use_dof", False), ("shading", "use_compositor", "DISABLED"),
                           ("overlay", "show_overlays", False), ("space", "show_gizmo", False),
                           ("space", "show_object_viewport_mesh", True)]

    def _draw_guides(self, target: gpu.types.GPUOffScreen, view: Matrix, projection: Matrix,
                     size: tuple[float, float]) -> None:
        state = self.settings
        if not (state.wire or state.grid or state.axes):
            return
        self._geometry()
        old_depth, old_mask = gpu.state.depth_test_get(), gpu.state.depth_mask_get()
        old_blend = gpu.state.blend_get()
        old_viewport = gpu.state.viewport_get()
        old_scissor = gpu.state.scissor_get()
        try:
            with target.bind(), gpu.matrix.push_pop():
                gpu.state.viewport_set(0, 0, target.width, target.height)
                gpu.state.scissor_set(0, 0, target.width, target.height)
                gpu.state.depth_test_set("LESS_EQUAL")
                gpu.state.blend_set("ALPHA")
                gpu.matrix.load_projection_matrix(projection)
                gpu.matrix.load_matrix(view)
                # draw_view3d resolves its own viewport into the color target;
                # its depth is not copied. Seed depth from the same evaluated
                # geometry, leaving color intact, before drawing visible guides.
                gpu.state.depth_mask_set(True)
                gpu.state.active_framebuffer_get().clear(depth=1.0)
                self._shader.bind()
                self._shader.uniform_float("color", (0, 0, 0, 0))
                self._surface.draw(self._shader)
                gpu.state.depth_mask_set(False)
                def lines(vertices: list, color: tuple) -> None:
                    self._shader.bind()
                    self._shader.uniform_float("color", color)
                    batch_for_shader(self._shader, "LINES", {"pos": vertices}).draw(self._shader)
                if state.grid:
                    if self._grid is None:
                        self._grid = PreviewGrid()
                    # This plane lies below the model and is depth occluded.
                    # Store straight RGBA for ImGui's later alpha blend; blending
                    # into transparent pixels here would darken the lines twice.
                    gpu.state.blend_set("NONE")
                    self._grid.draw(view, projection, self._ground - .002, state.distance, state.target)
                    gpu.state.blend_set("ALPHA")
                if state.axes:
                    for end, color in (((1.4, 0, self._ground), (.9, .14, .18, 1)), ((0, 1.4, self._ground), (.22, .8, .34, 1)), ((0, 0, 1.4), (.2, .4, 1, 1))):
                        lines([(0, 0, self._ground), end], color)
                if state.wire and self._wire:
                    # Bias only the line pass toward the camera so coplanar
                    # edges remain visible without showing the hidden back side.
                    wire_projection = projection.copy()
                    for column in range(4):
                        wire_projection[2][column] -= .0001 * projection[3][column]
                    gpu.matrix.load_projection_matrix(wire_projection)
                    self._wire_shader.bind()
                    self._wire_shader.uniform_float("color", (.06, .06, .07, state.wire_strength))
                    self._wire_shader.uniform_float("viewportSize", (target.width, target.height))
                    self._wire_shader.uniform_float("lineWidth", state.wire_width * target.width / max(1, size[0]))
                    self._wire.draw(self._wire_shader)
        finally:
            gpu.state.depth_test_set(old_depth)
            gpu.state.depth_mask_set(old_mask)
            gpu.state.blend_set(old_blend)
            gpu.state.viewport_set(*old_viewport)
            gpu.state.scissor_set(*old_scissor)

    def draw(self, ident: str, size: tuple[float, float], *,
             schedule: Callable[[Callable[[bpy.types.Context], None]], None], visible: bool = True,
             input_enabled: bool = True, pace: Callable[[float], None] | None = None) -> None:
        """``pace(now)`` runs on every frame the preview moves, asking for new frames at the display's rate."""
        lo = imgui.get_cursor_screen_pos()
        draw_preview_backdrop(lo, size, self.settings.background)
        CustomWidgets.invisible_button(ident, size, play_sound=False, flags=imgui.ButtonFlags.MOUSE_BUTTON_LEFT | imgui.ButtonFlags.MOUSE_BUTTON_MIDDLE | imgui.ButtonFlags.MOUSE_BUTTON_RIGHT)
        if input_enabled:
            # The wheel zooms the model: owning it keeps a scrolling parent (a panel body) still.
            imgui.set_item_key_owner(imgui.Key.KEY_MOUSE_WHEEL_Y)
        io, state, now = imgui.get_io(), self.settings, time.monotonic()
        interacting = False
        if input_enabled and imgui.is_item_hovered() and io.mouse_wheel:
            interacting = True
            wheel = -io.mouse_wheel if bpy.context.preferences.inputs.invert_mouse_zoom else io.mouse_wheel
            state.zoom(wheel)
        if input_enabled and imgui.is_item_active():
            if imgui.is_mouse_dragging(imgui.MouseButton.LEFT) and not io.key_shift:
                interacting = True
                state.rotate(*io.mouse_delta)
            if (imgui.is_mouse_dragging(imgui.MouseButton.MIDDLE)
                    or imgui.is_mouse_dragging(imgui.MouseButton.RIGHT)
                    or (io.key_shift and imgui.is_mouse_dragging(imgui.MouseButton.LEFT))):
                interacting = True
                rotation = Euler((math.pi / 2 - state.pitch, 0, state.yaw), "XYZ").to_matrix()
                delta = rotation @ Vector((-io.mouse_delta[0], io.mouse_delta[1], 0)) * (state.distance / max(1, size[1]))
                state.target = tuple(Vector(state.target) + delta)
        if input_enabled and imgui.is_item_hovered() and imgui.is_mouse_double_clicked(imgui.MouseButton.LEFT):
            self.reset_view()
        if interacting:
            self._last_interaction = now
        previous_draw, self._last_draw = self._last_draw, now if visible else 0.0
        self.visible = visible
        animated = state.quality != "low" and (state.orbit or state.environment_spin and state.quality in {"high", "ultra"})
        self.stats.visible(now, visible and not self.loading and not self.textures.pending and (animated or interacting))
        if pace is not None and self.stats.active:
            pace(now)
        if self._serial != self._presented:
            self._presented = self._serial
            self.stats.presented(now)
            self._feed_motion(now, previous_draw)
        if animated and visible and not interacting:
            state.advance(now - self._last_tick, active=True)
        self._last_tick = now
        if self._scene is not None and state.quality != "low":
            if visible:
                preview_video_still.keep()
            # A model returning from the parked set may carry another budget's tiers.
            self.textures.set_limit(BUDGETS[state.quality].texture)
            # Blender 5.2 locks its GPU viewport during POST_PIXEL. A nested
            # draw_view3d deadlocks the next native frame; render on the modal
            # action queue, then composite the last finished texture here.
            width, height = preview_size(size, state.quality)
            full = BUDGETS[state.quality].samples
            # Moving EEVEE views render fewer samples; the settled frame renders all of them.
            motion = (self.dynamic_resolution and (animated or now - self._last_interaction < SETTLE_SECONDS)
                      and (BUDGETS[state.quality].lit or state.mode in DIAGNOSTIC_MODES))
            samples = self.motion.target(full) if motion else full
            token = (size, width, height, samples, tuple(state.encode().items()), self._generation)
            if visible and not self.error and not self._pending and (self.textures.pending or token != self._render_token):
                generation = self._generation
                self._pending = True
                def prepare(_context: bpy.types.Context) -> None:
                    try:
                        # A switch to Low between scheduling and running cancels the frame.
                        if (generation == self._generation and self._scene is not None and self.visible
                                and self.settings.quality != "low"):
                            if (state.wire or state.grid or state.axes) and self._surface is None:
                                # Guide geometry takes its own tick instead of lengthening a render.
                                self._geometry()
                                return
                            if self.textures.step():
                                self._render_token = None
                            if not self.textures.ready and time.monotonic() - self._loaded_at < TIER_WAIT_SECONDS:
                                # The first frame waits for every preview tier.
                                return
                            # Each preview frame would make the main viewport upload every video again.
                            preview_video_still.hold()
                            count, started = self.render_count, time.perf_counter()
                            self.render(size, target_size=(width, height), samples=samples)
                            if self.render_count != count:
                                self._render_ms = (time.perf_counter() - started) * 1000
                                self._motion_frame = motion
                    except Exception as exc:
                        self.error = str(exc)
                        logger.exception("Asset model preview failed")
                    finally:
                        if generation == self._generation:
                            self._pending = False
                schedule(prepare)
        # A reloading model (after undo) keeps its last frame on screen.
        if self._texture_id and self._frame_path == self.path and state.quality != "low":
            imgui.get_window_draw_list().add_image(self._texture_id, lo, (lo[0] + size[0], lo[1] + size[1]), (0, 1), (1, 0))

    def _feed_motion(self, now: float, previous_draw: float) -> None:
        """Report a presented frame to the sampler.

        The UI frame interval, not the gap between new images, measures the
        render's cost: a slow drag produces images rarely but frames steadily.
        """
        if not self._motion_frame or bpy.app.is_job_running("SHADER_COMPILATION"):
            # Compiling shaders stalls frames regardless of the sample count.
            self.motion.settle()
            return
        interval = (now - previous_draw) * 1000 if previous_draw and now - previous_draw < .25 else None
        self.motion.record(now, self._render_ms, interval, BUDGETS[self.settings.quality].samples)

    def background_at(self, point: tuple[float, float], size: tuple[float, float]) -> bool:
        """Ray-test the model, excluding decorative grid/axes and GPU readback."""
        if self._scene is None or min(size) <= 0:
            return False
        view, projection = self.matrices(*size)
        inverse = (projection @ view).inverted()
        x, y = point[0] / size[0] * 2 - 1, 1 - point[1] / size[1] * 2
        near, far = inverse @ Vector((x, y, -1, 1)), inverse @ Vector((x, y, 1, 1))
        start, end = near.to_3d() / near.w, far.to_3d() / far.w
        direction = (end - start).normalized()
        lower, upper = self._bounds
        tmin, tmax = 0.0, float("inf")
        for axis in range(3):
            if abs(direction[axis]) < 1e-8:
                if not lower[axis] <= start[axis] <= upper[axis]:
                    return True
            else:
                a, b = (lower[axis] - start[axis]) / direction[axis], (upper[axis] - start[axis]) / direction[axis]
                tmin, tmax = max(tmin, min(a, b)), min(tmax, max(a, b))
        if tmax < tmin:
            return True
        # Pick lazily only after the inexpensive bounds hit.
        if self._picking is None:
            self._build_picking()
        world = start * self._radius + self._center
        for inverse, tree in self._picking:
            if tree.ray_cast(inverse @ world, inverse.to_3x3() @ direction)[0] is not None:
                return False
        return True

    def _free_target(self) -> None:
        self._color_pass.free()
        self._render_token = None
        if self._texture_id:
            TexturePool.TEXTURE_ID_MAP.pop(self._texture_id, None)
            self._texture_id = 0
        if self._offscreen is not None:
            self._offscreen.free()
            self._offscreen = None

    def snapshot_view(self, size: tuple[float, float]) -> tuple[ModelViewState, tuple[float, float]]:
        """Freeze the completed frame shown on screen, including its aspect."""
        if self._offscreen is not None and self._render_token is not None:
            return ModelViewState.decode(dict(self._frame_state)), self._frame_size
        return ModelViewState.decode(self.settings.encode()), size

    def save_cover(self, path: Path, size: tuple[float, float], *, long_edge: int = 1024) -> None:
        """Render the frozen logical composition at the requested thumbnail size."""
        # Loading detaches image nodes until the bounded tiers arrive. A
        # one-shot capture finishes that same work first.
        self.textures.finish()
        scale = long_edge / max(1,*size)
        target_size = tuple(max(16,round(value*scale)) for value in size)
        for _ in range(3):
            self._render_token = None
            self.render(size,target_size=target_size)
        pixels = np.array(self._offscreen.texture_color.read(),dtype=np.float32).reshape(-1,4)
        if pixels.max() > 1:
            pixels /= 255
        save_png(path, compose_backdrop(pixels, target_size, self.settings.background), target_size)

    def _release_scene(self) -> None:
        self.textures.clear()
        # Undo may already have freed some of it; never touch a freed data-block.
        owned = [item for item in self._owned if alive(item)]
        if owned:
            bpy.data.batch_remove(owned)
        self._reset_scene_fields()

    def clear(self) -> None:
        """Release the shown model, every parked one and the GPU target."""
        self._release_parked()
        self._release_scene()
        self._free_target()
        self._grid = None
        self._reset_view_state()
