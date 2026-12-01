"""Standalone Blender subprocess for disposable preview copies; no add-on registration."""
from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
import sys
from types import ModuleType

import bpy


def main() -> None:
    work = Path(sys.argv[sys.argv.index("--") + 1])
    request = json.loads((work / "input.json").read_text())
    root = Path(__file__).resolve().parents[2]
    # Load only the existing importer. Do not start Studio, preferences or providers. ``utils`` is stubbed too:
    # its package __init__ pulls in the whole add-on and a relative import above this synthetic root.
    for name, path in (("iho_proxy", root), ("iho_proxy.utils", root / "utils"), ("iho_proxy.studio", root / "studio"),
                       ("iho_proxy.studio.core", root / "studio/core")):
        module = ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
    importer = importlib.import_module("iho_proxy.studio.core.model_import")
    bpy.data.objects.remove(bpy.data.objects.get("Cube"), do_unlink=True)
    (work / "phase.txt").write_text("Loading source model")
    objects = importer._import_model_objects(request["source"], context=bpy.context)
    meshes = [o for o in objects if o.type == "MESH"]
    if not meshes:
        raise ValueError("Model contains no geometry")
    sources = {stamp[0]: stamp for stamp in request["sources"]}
    for image in bpy.data.images:
        if image.source == 'FILE' and image.filepath and not image.packed_file:
            path = Path(bpy.path.abspath(image.filepath)).resolve()
            if path.is_file():
                stat = path.stat()
                sources[str(path)] = [str(path), stat.st_size, stat.st_mtime_ns]
    for library in bpy.data.libraries:
        path = Path(bpy.path.abspath(library.filepath)).resolve()
        if path.is_file():
            stat = path.stat()
            sources[str(path)] = [str(path), stat.st_size, stat.st_mtime_ns]
    for stamp in sources.values():
        stat = Path(stamp[0]).stat()
        if [stat.st_size, stat.st_mtime_ns] != stamp[1:]:
            raise RuntimeError("Model changed during proxy generation")
    total = sum(sum(max(0, len(p.vertices) - 2) for p in o.data.polygons) for o in meshes)
    ratio = min(1.0, 100_000 / max(1, total))
    (work / "phase.txt").write_text("Simplifying preview mesh")
    result = set()
    for obj in meshes:
        matrix = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = matrix
        # Static proxy preserves the imported material slots and UV layers.
        for modifier in tuple(obj.modifiers):
            obj.modifiers.remove(modifier)
        if ratio < 1:
            modifier = obj.modifiers.new("Preview proxy", "DECIMATE")
            modifier.ratio = ratio
            modifier.use_collapse_triangulate = True
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.modifier_apply(modifier=modifier.name)
        obj.animation_data_clear()
        result.add(obj)
    (work / "phase.txt").write_text("Saving preview proxy")
    texture_edge = min(1024, max(1, int(math.sqrt(8_388_608 / max(1, len(bpy.data.images))))))
    for image in bpy.data.images:
        if image.size[0] > 0 and image.size[1] > 0 and image.source == 'FILE':
            width, height = image.size
            scale = min(1.0, texture_edge / max(width, height))
            if scale < 1:
                image.scale(max(1, int(width * scale)), max(1, int(height * scale)))
            image.pack()
    bpy.data.libraries.write(str(work / "preview.blend"), result, compress=True, path_remap='ABSOLUTE')
    (work / "manifest.json").write_text(json.dumps({"sources": list(sources.values()), "triangles_before": total}))


if __name__ == "__main__":
    main()
