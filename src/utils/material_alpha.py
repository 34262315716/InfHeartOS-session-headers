from __future__ import annotations

import bpy


def _safe_set_attr(target, attr: str, value) -> None:
    if not hasattr(target, attr):
        return
    try:
        setattr(target, attr, value)
    except Exception:
        # Blender API enum/版本差异时静默跳过，避免中断流程。
        pass


def ensure_movie_image_datablock(video_path: str) -> bpy.types.Image | None:
    if not video_path:
        return None
    abs_path = bpy.path.abspath(video_path)
    if not abs_path:
        return None

    for img in bpy.data.images:
        try:
            if bpy.path.abspath(img.filepath_raw) == abs_path and getattr(img, "source", "") == "MOVIE":
                return img
        except Exception:
            continue

    try:
        image = bpy.data.images.load(abs_path, check_existing=True)
    except Exception:
        try:
            image = bpy.data.images.load(abs_path, check_existing=False)
        except Exception:
            return None

    image.source = "MOVIE"
    return image


def ensure_image_datablock(image_path: str) -> bpy.types.Image | None:
    """Return a datablock showing the file at ``image_path`` as it is on disk.

    An image painted in place (a board edited after a double-click) keeps its
    strokes only in memory and outlives the deleted board, so it is never
    reused: a fresh load keeps the file's own pixels.
    """
    if not image_path:
        return None
    abs_path = bpy.path.abspath(image_path)
    if not abs_path:
        return None

    for img in bpy.data.images:
        try:
            if bpy.path.abspath(img.filepath_raw) == abs_path and not img.is_dirty:
                return img
        except Exception:
            continue

    # check_existing would hand back the unsaved painted datablock skipped above.
    try:
        return bpy.data.images.load(abs_path, check_existing=False)
    except Exception:
        return None


def apply_renderer_material_settings(
    material: bpy.types.Material,
    context: bpy.types.Context | None = None,
) -> None:
    material.use_nodes = True

    # 通用透明/阴影开关(兼容不同 Blender 版本字段)
    _safe_set_attr(material, "use_backface_culling", False)
    _safe_set_attr(material, "use_backface_culling_shadow", False)
    _safe_set_attr(material, "use_transparent_shadow", True)
    _safe_set_attr(material, "blend_method", "HASHED")
    _safe_set_attr(material, "shadow_method", "HASHED")
    # 抖动模式可正确写入深度, 避免混合模式下画板间排序错乱
    _safe_set_attr(material, "surface_render_method", "DITHERED")
    _safe_set_attr(material, "displacement_method", "BUMP")

    # Cycles 面板属性(图2)
    cycles = getattr(material, "cycles", None)
    if cycles is not None:
        _safe_set_attr(cycles, "displacement_method", "BUMP")
        _safe_set_attr(cycles, "use_transparent_shadow", True)
        _safe_set_attr(cycles, "sample_as_light", True)
        _safe_set_attr(cycles, "volume_sampling", "MULTIPLE_IMPORTANCE")
        _safe_set_attr(cycles, "volume_interpolation", "LINEAR")
        _safe_set_attr(cycles, "homogeneous_volume", False)

    # 当前渲染器分支(图1/图2)
    render_engine = ""
    if context and context.scene and context.scene.render:
        render_engine = context.scene.render.engine or ""
    if render_engine == "CYCLES" and cycles is not None:
        _safe_set_attr(cycles, "use_bump_map_correction", True)


def create_board_surface_node(tree: bpy.types.NodeTree) -> bpy.types.ShaderNodeBsdfPrincipled:
    """Create an unlit alpha surface that works with Eevee's dithered path.

    Blender 5.1 Vulkan can render the transparent/emission Mix Shader black.
    Principled emission with Alpha avoids that path while retaining depth-aware
    DITHERED transparency. Use the same saved material on every backend so a
    file created with OpenGL also remains usable when opened with Vulkan.
    """
    node = tree.nodes.new("ShaderNodeBsdfPrincipled")
    node.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    node.inputs["Metallic"].default_value = 0.0
    node.inputs["Roughness"].default_value = 1.0
    node.inputs["Specular IOR Level"].default_value = 0.0
    node.inputs["Emission Strength"].default_value = 1.0
    return node


def build_alpha_mix_material_nodes(
    material: bpy.types.Material,
    image: bpy.types.Image,
    uv_layer_name: str | None = None,
) -> bpy.types.Material:
    tree = material.node_tree
    if tree is None:
        return material

    tree.nodes.clear()

    out_node = tree.nodes.new("ShaderNodeOutputMaterial")
    surface_node = create_board_surface_node(tree)
    tex_node = tree.nodes.new("ShaderNodeTexImage")
    uv_node = tree.nodes.new("ShaderNodeUVMap")

    tex_node.image = image
    tex_node.interpolation = "Closest"
    tex_node.extension = "CLIP"
    if getattr(image, "source", "") == "MOVIE":
        image_user = getattr(tex_node, "image_user", None)
        if image_user is not None:
            _safe_set_attr(image_user, "use_auto_refresh", True)
            _safe_set_attr(image_user, "use_cyclic", True)
    if uv_layer_name and hasattr(uv_node, "uv_map"):
        uv_node.uv_map = uv_layer_name

    uv_node.location = (-900, 0)
    tex_node.location = (-650, 0)
    surface_node.location = (-350, 0)
    out_node.location = (180, 0)

    tree.links.new(uv_node.outputs["UV"], tex_node.inputs["Vector"])
    tree.links.new(tex_node.outputs["Color"], surface_node.inputs["Emission Color"])
    tree.links.new(tex_node.outputs["Alpha"], surface_node.inputs["Alpha"])
    tree.links.new(surface_node.outputs["BSDF"], out_node.inputs["Surface"])

    return material
