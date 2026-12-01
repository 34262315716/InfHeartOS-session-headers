from __future__ import annotations

import math
import threading
from collections.abc import Callable, Iterable
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

from ...timer import Timer
from ...utils import point_shading
from .exception import TranslatableExceptionMixin


SUPPORTED_MODEL_EXTENSIONS = frozenset({
    ".blend", ".glb", ".gltf", ".fbx", ".obj", ".stl", ".ply",
    ".usd", ".usda", ".usdc", ".usdz", ".abc", ".dae", ".3ds",
})

_SUFFIX_TO_KIND = {
    ".blend": "blend",
    ".glb": "gltf",
    ".gltf": "gltf",
    ".fbx": "fbx",
    ".obj": "obj",
    ".stl": "stl",
    ".ply": "ply",
    ".usd": "usd",
    ".usda": "usd",
    ".usdc": "usd",
    ".usdz": "usd",
    ".abc": "abc",
    ".dae": "dae",
    ".3ds": "3ds",
}
# 无后缀文件(如按 mime 落盘失败的历史输出)按文件头识别。
_MODEL_MAGIC_KINDS = (
    (b"glTF", "gltf"),
    (b"Kaydara FBX Binary", "fbx"),
)

_MODEL_OBJECT_TYPES = frozenset({
    "MESH", "CURVE", "SURFACE", "META", "FONT", "ARMATURE", "GPENCIL", "GREASEPENCIL",
})


class ModelImportError(TranslatableExceptionMixin, RuntimeError):
    pass


def _sniff_model_kind(path: Path) -> str:
    try:
        with path.open("rb") as handle:
            header = handle.read(20)
    except OSError:
        return ""
    for magic, kind in _MODEL_MAGIC_KINDS:
        if header.startswith(magic):
            return kind
    return ""


def _resolve_model_import(file_path: str) -> tuple[Path, str]:
    """解析模型路径并判定导入格式("gltf"/"fbx")。

    优先按后缀; 后缀缺失或不支持时按文件头兜底(quad 输出为 FBX,
    旧版本可能把它落盘成无后缀文件)。
    """
    path = Path(file_path).expanduser().resolve()
    if not path.is_file():
        raise ModelImportError("Model file does not exist: {path}", path=path)
    kind = _SUFFIX_TO_KIND.get(path.suffix.lower()) or _sniff_model_kind(path)
    if not kind:
        supported = ", ".join(sorted(SUPPORTED_MODEL_EXTENSIONS))
        raise ModelImportError(
            "Unsupported model format '{extension}'; expected {supported}",
            extension=path.suffix or "<none>",
            supported=supported,
        )
    return path, kind


def _resolve_model_path(file_path: str) -> Path:
    return _resolve_model_import(file_path)[0]


def _first_operator(*candidates: tuple[str, str]) -> Callable[..., set[str]] | None:
    """The first of ``(module, name)`` operators this Blender registers, or None.

    ``getattr`` on ``bpy.ops`` returns a callable even for operators Blender
    removed, so presence is checked through the operator's RNA type.
    """
    for module, name in candidates:
        operator = getattr(getattr(bpy.ops, module, None), name, None)
        if operator is None:
            continue
        try:
            operator.get_rna_type()
        except (AttributeError, KeyError):
            continue
        return operator
    return None


def points_only_to_cloud(context: bpy.types.Context, objects: list[bpy.types.Object]) -> list[bpy.types.Object]:
    """Turn imported meshes that hold only vertices (a scanned PLY) into point clouds.

    A points-only mesh shows as tiny dots and never renders; a point cloud
    draws its points at a size and takes point materials. Meshes with edges or
    faces stay meshes. Returns ``objects`` with the converted ones replaced.
    """
    result = []
    for obj in objects:
        mesh = obj.data if obj.type == "MESH" else None
        if mesh is None or not len(mesh.vertices) or len(mesh.edges) or len(mesh.polygons):
            result.append(obj)
            continue
        with context.temp_override(selected_objects=[obj], selected_editable_objects=[obj], active_object=obj,
                                   object=obj):
            converted = bpy.ops.object.convert("EXEC_DEFAULT", False, target="POINTCLOUD", keep_original=False)
        cloud = context.view_layer.objects.active if converted == {"FINISHED"} else None
        if cloud is None or cloud.type != "POINTCLOUD":
            result.append(obj)
            continue
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        if point_shading.has_color(cloud.data):
            # Scanned colours show as they are, unlit, as a splat does; Master Move switches to Principled.
            point_shading.set_shading(cloud.data, point_shading.EMISSION)
        result.append(cloud)
    return result


def weld_gltf_vertices(meshes: Iterable[bpy.types.Mesh]) -> None:
    """Reconnect faces the glTF format stored as separate vertices.

    glTF splits a vertex wherever corner normals or UVs differ, and the importer cannot merge
    corners with different normals, so a flat-shaded result arrives as loose triangles. Blender
    keeps UVs and custom normals per corner, so welding co-located vertices leaves both intact.
    """
    for mesh in meshes:
        if not mesh.polygons:
            continue
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
            bm.to_mesh(mesh)
        finally:
            bm.free()
        mesh.update()


def _run_scene_importer(path: Path, kind: str = "", *, context: bpy.types.Context | None = None,
                        weld: bool = False) -> None:
    """按格式调用对应的 Blender 导入器。

    ``weld``: reconnect the glTF meshes this import creates (see ``weld_gltf_vertices``); only model-material
    results need it, so other imports keep the importer's mesh as is.
    """
    kind = kind or _SUFFIX_TO_KIND.get(path.suffix.lower()) or _sniff_model_kind(path)
    if kind == "blend":
        # .blend is a native datablock library, not an interchange format.
        # Append objects directly so the source file is never opened and the
        # current scene remains intact.  Objects loaded this way are not linked
        # automatically, therefore link unlinked objects to the active scene.
        with bpy.data.libraries.load(str(path), link=False) as (data_from, data_to):
            # Load collections as well as loose objects so collection instances
            # and parent relationships remain usable after the drop.
            data_to.collections = list(data_from.collections)
            data_to.objects = list(data_from.objects)
        scene = getattr(context, "scene", None) or bpy.context.scene
        for collection in data_to.collections:
            if collection is not None and all(child != collection for child in scene.collection.children):
                scene.collection.children.link(collection)
        for obj in data_to.objects:
            if obj is not None and not obj.users_collection:
                scene.collection.objects.link(obj)
        return
    if kind == "fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    elif kind == "obj":
        operator = getattr(getattr(bpy.ops, "wm", None), "obj_import", None)
        if operator is None:
            raise ModelImportError("This Blender version cannot import OBJ files")
        operator(filepath=str(path))
    elif kind == "stl":
        # Blender 4.2 replaced import_mesh.stl with the native wm.stl_import; 5.x has only the latter.
        operator = _first_operator(("wm", "stl_import"), ("import_mesh", "stl"))
        if operator is None:
            raise ModelImportError("This Blender version cannot import STL files")
        operator(filepath=str(path))
    elif kind == "ply":
        # Blender 4.0 replaced import_mesh.ply with the native wm.ply_import; 5.x has only the latter.
        operator = _first_operator(("wm", "ply_import"), ("import_mesh", "ply"))
        if operator is None:
            raise ModelImportError("This Blender version cannot import PLY files")
        operator(filepath=str(path))
    elif kind == "usd":
        operator = getattr(getattr(bpy.ops, "wm", None), "usd_import", None)
        if operator is None:
            raise ModelImportError("This Blender version cannot import USD files")
        operator(filepath=str(path))
    elif kind == "abc":
        operator = getattr(getattr(bpy.ops, "wm", None), "alembic_import", None)
        if operator is None:
            raise ModelImportError("This Blender version cannot import Alembic files")
        operator(filepath=str(path))
    elif kind == "dae":
        operator = getattr(getattr(bpy.ops, "wm", None), "collada_import", None)
        if operator is None:
            raise ModelImportError("This Blender version cannot import Collada files")
        operator(filepath=str(path))
    elif kind == "3ds":
        operator = getattr(getattr(bpy.ops, "import_scene", None), "autodesk_3ds", None)
        if operator is None:
            raise ModelImportError("This Blender version cannot import 3DS files")
        operator(filepath=str(path))
    else:
        scene = getattr(context, "scene", None)
        if scene is None:
            scene = bpy.context.scene
        # glTF scene extras may overwrite the destination's custom properties.
        # Space identity, cover Image IDs and saved views belong to that scene,
        # even when this import is only creating a temporary model preview.
        space_metadata = {}
        for key, value in scene.items():
            if not key.startswith("bas_space_"):
                continue
            # IDProperty containers are live proxies that an importer can
            # invalidate. Copy their values while retaining Blender ID links.
            if hasattr(value, "to_dict"):
                value = value.to_dict()
            elif hasattr(value, "to_list"):
                value = value.to_list()
            space_metadata[key] = value
        meshes = set(bpy.data.meshes)
        try:
            bpy.ops.import_scene.gltf(filepath=str(path))
            if weld:
                weld_gltf_vertices(mesh for mesh in bpy.data.meshes if mesh not in meshes)
        finally:
            for key in tuple(scene.keys()):
                if key.startswith("bas_space_") and key not in space_metadata:
                    del scene[key]
            for key, value in space_metadata.items():
                scene[key] = value


def filter_imported_model_objects(
    imported_objects: Iterable[bpy.types.Object], kind: str,
) -> list[bpy.types.Object]:
    """Drop authoring-only cameras/lights from native .blend model imports."""
    imported_objects = list(imported_objects)
    if kind != "blend":
        return imported_objects
    model_objects = [obj for obj in imported_objects if obj.type not in {"CAMERA", "LIGHT"}]
    return model_objects


def _set_mesh_origin_to_bottom_and_apply_z_rotation(
    obj: bpy.types.Object,
    z_radians: float = 0.0,
    eps: float = 1e-4,
) -> None:
    if obj.type != "MESH" or not obj.data or len(obj.data.vertices) == 0:
        return

    mesh = obj.data
    mesh.update_tag()
    mesh.update()
    min_z = min(v.co.z for v in mesh.vertices)

    bm = bmesh.new()
    bm.from_mesh(mesh)
    if abs(min_z) >= eps:
        bmesh.ops.translate(
            bm,
            vec=Vector((0.0, 0.0, -min_z)),
            verts=bm.verts[:],
        )
    if abs(z_radians) >= eps:
        bmesh.ops.rotate(
            bm,
            verts=bm.verts[:],
            cent=Vector((0.0, 0.0, 0.0)),
            matrix=Matrix.Rotation(z_radians, 3, "Z"),
        )
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    if abs(min_z) >= eps:
        matrix_world = obj.matrix_world
        matrix_world.translation += matrix_world.to_3x3() @ Vector(
            (0.0, 0.0, min_z)
        )
    obj.rotation_mode = "XYZ"


def preprocess_imported_model_objects(
    context: bpy.types.Context,
    imported_objects: list[bpy.types.Object],
) -> None:
    for obj in imported_objects:
        _set_mesh_origin_to_bottom_and_apply_z_rotation(
            obj,
            z_radians=math.radians(-90.0),
        )

    if not imported_objects:
        return
    active_obj = imported_objects[0]
    with context.temp_override(
        selected_objects=imported_objects,
        active_object=active_obj,
        object=active_obj,
    ):
        bpy.ops.object.transform_apply(
            location=False,
            rotation=True,
            scale=False,
        )


def requires_provider_normalization(kind: str) -> bool:
    """Return whether an interchange importer needs legacy provider cleanup.

    Blender's glTF importer already applies the file's node transforms and
    coordinate conversion. Rewriting each imported mesh after that changes
    multi-part GLB assets, so GLB/GLTF must retain the native result.
    """
    return kind not in {"blend", "gltf"}


def face_provider_front(context: bpy.types.Context, objects: list[bpy.types.Object]) -> None:
    """Turn a provider model whose front faces +X -90 degrees about Z and apply the turn.

    Generated GLB/glTF results keep the provider's +X front after Blender's native import. The
    turn is baked into the objects (rotation applied) so the result stands at zero rotation,
    facing the Front view (-Y) like other provider formats after their normalization.
    """
    if not objects:
        return
    members = set(objects)
    turn = Matrix.Rotation(-math.pi / 2, 4, "Z")
    for obj in objects:
        if obj.parent not in members:
            obj.matrix_world = turn @ obj.matrix_world
        # glTF instancing shares mesh data, which a rotation cannot be applied to.
        if obj.data is not None and obj.data.users > 1:
            obj.data = obj.data.copy()
    context.view_layer.update()
    active_obj = objects[0]
    with context.temp_override(
        selected_objects=objects,
        selected_editable_objects=objects,
        active_object=active_obj,
        object=active_obj,
    ):
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)


def _import_model_objects(
    file_path: str,
    *,
    context: bpy.types.Context | None = None,
    provider_front: bool = False,
    weld: bool = False,
) -> list[bpy.types.Object]:
    """Import a model file and select its objects.

    ``provider_front``: the file is a generated result facing the provider's front (+X); a native
    GLB/glTF/.blend import is turned and applied to face Blender's Front view. Interchange formats
    already get that turn from the provider normalization. ``weld``: the file is a model-material result whose
    glTF meshes are reconnected after import.
    """
    path, kind = _resolve_model_import(file_path)
    context = context or bpy.context
    before = set(bpy.data.objects)

    _run_scene_importer(path, kind, context=context, weld=weld)

    imported_objects = [obj for obj in bpy.data.objects if obj not in before]
    imported_objects = filter_imported_model_objects(imported_objects, kind)
    if not imported_objects:
        raise ModelImportError("No objects imported from model: {path}", path=path)

    # Linking new objects does not always refresh a temporary scene's layer
    # before a scripted importer returns. Sync the same layer used below.
    view_layer = context.view_layer
    view_layer.update()
    # Native .blend and glTF assets already carry authored orientation and
    # transforms. Keep their native importer result intact.
    if requires_provider_normalization(kind):
        preprocess_imported_model_objects(context, imported_objects)
    elif provider_front:
        face_provider_front(context, imported_objects)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in imported_objects:
        obj.select_set(True, view_layer=view_layer)
    view_layer.objects.active = imported_objects[0]
    return imported_objects


def import_model_into_scene(file_path: str, *, provider_front: bool = False) -> list[str]:
    """Import one supported model non-modally and return new object names."""
    if threading.current_thread() is not threading.main_thread():
        raise ModelImportError(
            "Model import must run on Blender's main thread; "
            "use import_model_on_main_thread"
        )
    return [obj.name for obj in _import_model_objects(file_path, provider_front=provider_front)]


def import_model_on_main_thread(
    file_path: str,
    *,
    timeout: float = 120.0,
    provider_front: bool = False,
) -> list[str]:
    """Run a deterministic, non-modal model import through Blender's timer."""
    return Timer.wait_run(import_model_into_scene, timeout=timeout)(file_path, provider_front=provider_front)
