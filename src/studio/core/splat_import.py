"""Load a Tripo Splat through the host's SPZ or PLY importer."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np
from numpy.typing import NDArray

from .splat_conversion import SH_C0, write_splat_ply, write_splat_spz
from ...utils.point_shading import EMISSION, set_shading


def _ply_values(cloud: bpy.types.PointCloud, name: str) -> NDArray[np.float32]:
    values = np.empty(len(cloud.points), dtype=np.float32)
    cloud.attributes[name].data.foreach_get("value", values)
    return values


def _add_legacy_preview(cloud: bpy.types.PointCloud) -> None:
    """Display the PLY vertices as colored points on hosts without Gaussian rendering (radius and "Col")."""
    # Keep the source PLY attributes intact. Approximate each ellipsoid by a
    # sphere with the geometric mean radius, shrinking low-opacity points.
    log_scales = [_ply_values(cloud, f"scale_{axis}") for axis in range(3)]
    log_radius = np.mean(log_scales, axis=0, dtype=np.float64)
    opacity = 1 / (1 + np.exp(-_ply_values(cloud, "opacity")))
    radius = np.minimum(np.exp(log_radius) * np.sqrt(opacity), np.finfo(np.float32).max)
    cloud.attributes.new(name="radius", type="FLOAT", domain="POINT").data.foreach_set("value", radius.astype(np.float32))

    sh0 = [_ply_values(cloud, f"f_dc_{channel}") for channel in range(3)]
    srgb = (np.column_stack(sh0) * SH_C0 + .5).clip(0, 1)
    colors = np.ones((len(cloud.points), 4), dtype=np.float32)
    colors[:, :3] = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
    cloud.attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT").data.foreach_set("color", colors.ravel())


def _convert_legacy_mesh(context: bpy.types.Context, obj: bpy.types.Object) -> bpy.types.Object:
    mesh = obj.data
    count = len(mesh.vertices)
    with context.temp_override(selected_objects=[obj], selected_editable_objects=[obj]):
        result = bpy.ops.object.convert("EXEC_DEFAULT", False, target="POINTCLOUD", keep_original=False)
    converted = context.view_layer.objects.active
    if (result != {"FINISHED"} or converted is None or converted.type != "POINTCLOUD"
            or not count or len(converted.data.points) != count):
        raise ValueError("Failed to import Gaussian Splat")
    if mesh.users == 0:
        bpy.data.meshes.remove(mesh)
    _add_legacy_preview(converted.data)
    return converted


def import_splat(context: bpy.types.Context, path: str, label: str) -> bpy.types.Object:
    """Import into the caller's scene transaction using a temporary conversion."""
    source = Path(bpy.path.abspath(path))
    if not source.is_file():
        raise ValueError("Asset file is missing")
    previous = context.view_layer.objects.active
    options = bpy.app.build_options
    native = bpy.app.version >= (5, 3, 0) and hasattr(options, "io_spz") and options.io_spz
    with TemporaryDirectory(prefix="iho-splat-") as directory:
        if native:
            converted = Path(directory) / "splat.spz"
            write_splat_spz(source, converted)
            result = bpy.ops.wm.spz_import("EXEC_DEFAULT", False, filepath=str(converted))
        else:
            if not options.io_ply:
                raise ValueError("Failed to import Gaussian Splat")
            converted = Path(directory) / "splat.ply"
            write_splat_ply(source, converted)
            result = bpy.ops.wm.ply_import("EXEC_DEFAULT", False, filepath=str(converted),
                                          forward_axis="Z", up_axis="NEGATIVE_Y", import_attributes=True)
    obj = context.view_layer.objects.active
    if result != {"FINISHED"} or obj is None or obj == previous:
        raise ValueError("Failed to import Gaussian Splat")
    if not native and obj.type == "MESH":
        obj = _convert_legacy_mesh(context, obj)
    elif obj.type != "POINTCLOUD" or obj.data.type != "GAUSSIAN_SPLAT":
        raise ValueError("Failed to import Gaussian Splat")
    obj.name = obj.data.name = label or source.stem
    # Every splat starts with its own colours, unlit; Master Move switches it to Principled.
    set_shading(obj.data, EMISSION)
    return obj
