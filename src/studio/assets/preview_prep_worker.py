"""Background Blender process that prepares model previews; no add-on registration.

Reads one JSON job per stdin line and answers each with one ``IHO-PREP`` JSON
line on stdout. A job imports a model with the add-on's own importer and
writes, atomically, what the session preview needs: texture tiers
(``preview_tiers``), a native scene whose images reference the 256-pixel
tiers, and a manifest. A job may also render the automatic cover, using the
same camera and lighting helpers as the in-session cover renderer.
"""
from __future__ import annotations

import importlib
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import ModuleType

import bpy
from mathutils import Matrix, Quaternion, Vector

PROTOCOL = "IHO-PREP "
VERSION = 1
QUALITY_EDGES = (1024, 2048, 4096)


def bootstrap() -> tuple[ModuleType, ModuleType, ModuleType]:
    """Load the importer, tier writer and cover helpers without the add-on's packages."""
    root = Path(__file__).resolve().parents[2]
    for name, path in (("iho_prep", root), ("iho_prep.studio", root / "studio"),
                       ("iho_prep.studio.core", root / "studio/core"), ("iho_prep.studio.gui", root / "studio/gui"),
                       ("iho_prep.utils", root / "utils")):
        module = ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
    sys.modules["iho_prep.utils"].get_temp_folder = lambda *args, **kwargs: tempfile.gettempdir()
    logger = ModuleType("iho_prep.logger")
    logger.logger = logging.getLogger("iho-preview-prep")
    sys.modules[logger.__name__] = logger
    return (importlib.import_module("iho_prep.studio.core.model_import"),
            importlib.import_module("iho_prep.studio.gui.preview_tiers"),
            importlib.import_module("iho_prep.utils.model_reference_render"))


def stamp(path: Path) -> list:
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def images_of(objects: list[bpy.types.Object]) -> list[bpy.types.Image]:
    """Distinct images of the meshes' image nodes, in the order the session preview finds them."""
    images: dict[int, bpy.types.Image] = {}
    visited: set[int] = set()

    def collect(tree: bpy.types.NodeTree) -> None:
        if tree.as_pointer() in visited:
            return
        visited.add(tree.as_pointer())
        for node in tree.nodes:
            if node.type == "TEX_IMAGE" and node.image is not None:
                images.setdefault(node.image.as_pointer(), node.image)
            elif node.type == "GROUP" and node.node_tree is not None:
                collect(node.node_tree)

    materials = {m.as_pointer(): m for obj in objects if obj.type == "MESH" for m in obj.data.materials if m}
    for material in materials.values():
        if material.use_nodes:
            collect(material.node_tree)
    return list(images.values())


def render_cover(cover: dict, source: Path, objects: list[bpy.types.Object], importer: ModuleType,
                 reference: ModuleType) -> None:
    """The in-session automatic cover, minus the user's scene: same camera, lights and settings."""
    scene = bpy.context.scene
    scene.frame_set(int(cover.get("frame", 1)))
    for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "EEVEE"):
        try:
            scene.render.engine = engine
            break
        except (TypeError, ValueError):
            continue
    scene.render.resolution_x = scene.render.resolution_y = max(32, min(int(cover["resolution"]), 1024))
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    for name, value in cover.get("view", {}).items():
        setattr(scene.view_settings, name, value)
    scene.eevee.taa_render_samples = 16
    _path, kind = importer._resolve_model_import(str(source))
    geometry = [obj for obj in objects if obj.type == "MESH"]
    rotated = [obj for obj in geometry if obj.get("bas_asset_snapshot") == 1 and importer.requires_provider_normalization(kind)]
    for obj in rotated:
        obj.data.transform(Matrix.Rotation(1.5707963267948966, 4, "Z"))
    hidden = [obj for obj in objects if obj.type not in {"MESH", "EMPTY", "ARMATURE"} and not obj.hide_render]
    for obj in hidden:
        obj.hide_render = True
    collections = (bpy.data.objects, bpy.data.cameras, bpy.data.lights, bpy.data.worlds)
    before = [set(collection) for collection in collections]
    try:
        bpy.context.view_layer.update()
        rotation = Quaternion(cover["rotation"])
        reference._configure_camera(scene, geometry, rotation, bool(cover["orthographic"]),
                                    float(cover["lens"]), float(cover["sensor_width"]))
        reference._configure_lighting(scene, rotation)
        bpy.context.view_layer.update()
        scene.render.filepath = str(cover["output"])
        if bpy.ops.render.render(write_still=True) != {"FINISHED"} or not Path(cover["output"]).is_file():
            raise RuntimeError("Failed to capture model preview")
    finally:
        # The cached scene keeps the imported state, not the cover's.
        for obj in rotated:
            obj.data.transform(Matrix.Rotation(-1.5707963267948966, 4, "Z"))
        for obj in hidden:
            obj.hide_render = False
        scene.world = None
        created = [item for collection, previous in zip(collections, before) for item in collection if item not in previous]
        if created:
            bpy.data.batch_remove(created)


def prepare(job: dict, objects: list[bpy.types.Object], tiers: ModuleType, work: Path, output: Path,
            sources: list[list]) -> None:
    """Tiers, a native scene referencing the 256-pixel tiers, and the manifest."""
    meshes = [obj for obj in objects if obj.type == "MESH"]
    images = images_of(objects)
    edges = tuple(sorted({tiers.PREVIEW_EDGE, *(tiers.bounded_edge(edge, len(images)) for edge in QUALITY_EDGES)}))
    tier_files: dict[str, dict[str, str]] = {}
    missing: list[str] = []
    (work / "tiers").mkdir(parents=True)
    for index, image in enumerate(images):
        ident = f"i{index}"
        packed = image.packed_file
        path = Path(bpy.path.abspath(image.filepath, library=image.library)) if image.filepath else Path()
        if image.source != "FILE" or packed is None and not path.is_file():
            if image.source == "FILE" and packed is None:
                missing.append(image.filepath)
            continue
        if packed is None:
            sources.append(stamp(path))
            encoded = path
        else:
            encoded = work / (ident + "-source" + tiers.suffix_for(packed.data, path.suffix or ".png"))
            encoded.write_bytes(packed.data)
        try:
            written = list(tiers.write_tiers(encoded, edges, work / "tiers", ident, lambda: False))
        except tiers.UnsupportedSource:
            # The session keeps Blender's own copy path for this image.
            continue
        finally:
            if packed is not None:
                encoded.unlink(missing_ok=True)
        tier_files[ident] = {str(tier.edge): tier.path.name for tier in written}
        replacement = bpy.data.images.load(str(written[0].path), check_existing=False)
        replacement.name = image.name
        replacement.colorspace_settings.name = image.colorspace_settings.name
        replacement.alpha_mode = image.alpha_mode
        replacement["iho_preview_image"] = ident
        # Images point at their final location; nothing reads them before the move.
        replacement.filepath = str(output / "tiers" / written[0].path.name)
        image.user_remap(replacement)
        bpy.data.images.remove(image)
    for material in {m.as_pointer(): m for obj in meshes for m in obj.data.materials if m}.values():
        # Workbench previews read the base color and the active texture node.
        if material.use_nodes:
            principled = next((n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if principled is not None:
                material.diffuse_color = principled.inputs["Base Color"].default_value
                texture = next((link.from_node for link in principled.inputs["Base Color"].links
                                if link.from_node.type == "TEX_IMAGE"), None)
                if texture is not None:
                    material.node_tree.nodes.active = texture
    bpy.data.libraries.write(str(work / "scene.blend"), set(objects), path_remap="ABSOLUTE")
    # The imported size, so a drag into the scene can preview it without importing (assets/model_extents.py).
    corners = [obj.matrix_world @ Vector(corner) for obj in meshes for corner in obj.bound_box]
    dimensions = [max(point[axis] for point in corners) - min(point[axis] for point in corners)
                  for axis in range(3)] if corners else []
    manifest = {"version": VERSION, "blender": list(bpy.app.version[:2]), "sources": sources,
                "dimensions": dimensions,
                "triangles": sum(len(obj.data.loops) - 2 * len(obj.data.polygons) for obj in meshes),
                "vertices": sum(len(obj.data.vertices) for obj in meshes), "missing_textures": missing,
                "tiers": tier_files, "created": time.time()}
    (work / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def run(job: dict, importer: ModuleType, tiers: ModuleType, reference: ModuleType) -> dict:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    source = Path(job["source"])
    sources = [list(item) for item in job.get("sources", [])]
    objects = importer._import_model_objects(str(source), context=bpy.context)
    if not any(obj.type == "MESH" for obj in objects):
        raise ValueError("Model contains no geometry")
    for item in sources:
        if stamp(Path(item[0])) != item:
            raise RuntimeError("Model changed during preview preparation")
    result = {"id": job["id"], "ok": True, "cover": False, "prepared": False}
    if job.get("cover"):
        render_cover(job["cover"], source, objects, importer, reference)
        result["cover"] = True
    if job.get("prepare"):
        output = Path(job["prepare"]["output"])
        work = output.parent / f".{output.name}-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        try:
            prepare(job, objects, tiers, work, output, sources)
            if output.exists():
                shutil.rmtree(output)
            os.replace(work, output)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        result["prepared"] = True
    return result


def main() -> None:
    importer, tiers, reference = bootstrap()
    print(PROTOCOL + json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        if not line.strip():
            continue
        job = json.loads(line)
        try:
            result = run(job, importer, tiers, reference)
        except Exception as error:
            result = {"id": job.get("id"), "ok": False, "error": f"{type(error).__name__}: {error}"}
        print(PROTOCOL + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
