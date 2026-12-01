"""
图片平面 HUD：纯 blf + gpu 方案。
POST_PIXEL + location_3d_to_region_2d 投影顶边到屏幕，
blf.rotation 让文字跟随物体顶边旋转，IMAGE shader 画图标也跟随旋转。
背面不绘制；字号跟随界面比例，视距只改变锚点与可用宽度。
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import blf
import bpy
import gpu
from bpy_extras.view3d_utils import location_3d_to_region_2d
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from ..studio.gui.display_scale import resolve_display_scale, ui_unit
from ..utils import get_pref
from ..utils.assets import BLENDER_ICONS_ROOT, STUDIO_ICONS_ROOT
from ..utils.canvas_type import (
    CANVAS_TYPE_VIDEO,
    VIDEO_DURATION_PROP,
    VIDEO_FPS_PROP,
    VIDEO_HEIGHT_PROP,
    VIDEO_WIDTH_PROP,
    find_video_path,
    get_canvas_type,
    is_canvas_object,
)
from ..utils.mp4_info import get_mp4_info

_ICON_PATHS = {
    "DEFAULT": BLENDER_ICONS_ROOT / "examples" / "gizmo_hud.png",
    CANVAS_TYPE_VIDEO: STUDIO_ICONS_ROOT / "generation" / "video.png",
}

_HUD_PAD_PX = 4.0
_ICON_TEXT_GAP = 4.0
_NAME_SIZE_GAP = 10.0
_TEXT_COLOR = (1.0, 1.0, 1.0, 0.9)
_ELLIPSIS = "…"

_draw_handle = None
_icon_gpu_textures = {}
_icon_shader = None
_ICON_IMAGE_NAME_PREFIX = ".BlenderAIStudio_gizmo_hud_icon"
_video_metadata_cache = {}
_material_image_cache = {}
_VIDEO_METADATA_CACHE_LIMIT = 64
_MATERIAL_IMAGE_CACHE_LIMIT = 256
_ICON_UVS = ((0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1))


def _is_image_plane_candidate(obj):
    return is_canvas_object(obj)


def _passes_local_view(context, obj):
    """当前 SpaceView3D 处于局部视图时，仅绘制纳入该局部的物体。"""
    space = context.space_data
    if not isinstance(space, bpy.types.SpaceView3D):
        return True
    if not getattr(space, "local_view", None):
        return True
    try:
        return obj.local_view_get(space)
    except Exception:
        return True


def _object_visible_in_current_viewport(context, obj):
    """视图层下物体是否在视口中显示(大纲眼睛 / 集合禁用等)。"""
    view_layer = context.view_layer
    if view_layer is None:
        return False
    try:
        if obj.hide_get(view_layer=view_layer):
            return False
    except TypeError:
        if obj.hide_get():
            return False
    return _passes_local_view(context, obj)


def _get_image_objects(context):
    """仅包含在当前视口实际可见的物体(隐藏于视口的物体不绘制 HUD)。"""
    try:
        candidates = context.visible_objects
    except (AttributeError, TypeError):
        candidates = None

    if candidates is not None:
        for obj in candidates:
            if not _is_image_plane_candidate(obj):
                continue
            if not _passes_local_view(context, obj):
                continue
            yield obj
        return

    for obj in context.scene.objects:
        if not _is_image_plane_candidate(obj):
            continue
        if not _object_visible_in_current_viewport(context, obj):
            continue
        yield obj


def _get_obj_active_material(obj):
    if getattr(obj, "active_material", None):
        return obj.active_material
    if obj.material_slots:
        for slot in obj.material_slots:
            if slot.material:
                return slot.material
    return None


def _image_alive(image) -> bool:
    try:
        image.name
    except ReferenceError:
        return False
    return True


def _get_material_image(obj):
    if not obj or obj.type != "MESH":
        return None
    mat = _get_obj_active_material(obj)
    if not mat or not getattr(mat, "use_nodes", False) or not mat.node_tree:
        return None
    tree = mat.node_tree
    try:
        cache_key = (int(mat.as_pointer()), int(tree.as_pointer()))
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        cache_key = (id(mat), id(tree))
    dirty = bool(
        getattr(mat, "is_updated", False)
        or getattr(tree, "is_updated", False)
    )
    if not dirty and cache_key in _material_image_cache:
        cached = _material_image_cache[cache_key]
        if cached is None or _image_alive(cached):
            return cached
        # 撤销/重做会重建 ID 数据, 材质指针不变但缓存的 Image 已被释放
        del _material_image_cache[cache_key]

    image = None
    for principled in tree.nodes:
        if getattr(principled, "type", None) != "BSDF_PRINCIPLED":
            continue
        alpha_input = principled.inputs.get("Alpha")
        if not alpha_input or not alpha_input.is_linked or not alpha_input.links:
            continue
        from_node = alpha_input.links[0].from_node
        if getattr(from_node, "type", None) != "TEX_IMAGE":
            continue
        image = getattr(from_node, "image", None)
        if image is not None:
            break
    if image is None:
        for node in tree.nodes:
            if getattr(node, "type", None) != "TEX_IMAGE":
                continue
            image = getattr(node, "image", None)
            if image is not None:
                break
    if len(_material_image_cache) >= _MATERIAL_IMAGE_CACHE_LIMIT:
        _material_image_cache.clear()
    _material_image_cache[cache_key] = image
    return image


def _ensure_icon_texture(canvas_type: str):
    icon_key = CANVAS_TYPE_VIDEO if canvas_type == CANVAS_TYPE_VIDEO else "DEFAULT"
    cached = _icon_gpu_textures.get(icon_key)
    if cached is not None:
        return cached
    icon_path = str(_ICON_PATHS[icon_key])
    if not os.path.isfile(icon_path):
        return None
    image_name = f"{_ICON_IMAGE_NAME_PREFIX}_{icon_key.lower()}"
    img = bpy.data.images.get(image_name)
    if img is None:
        img = bpy.data.images.load(icon_path, check_existing=True)
        img.name = image_name
    try:
        texture = gpu.texture.from_image(img)
    except Exception:
        texture = None
    if texture is not None:
        _icon_gpu_textures[icon_key] = texture
    return texture


def _release_icon_texture():
    global _icon_shader
    _icon_gpu_textures.clear()
    _icon_shader = None
    _video_metadata_cache.clear()
    _material_image_cache.clear()


def _format_number(value: float) -> str:
    if abs(value - round(value)) < 0.05:
        return str(int(round(value)))
    return f"{value:.1f}"


def _safe_number(value, default, number_type):
    try:
        result = number_type(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if isinstance(result, float) and not math.isfinite(result):
        return default
    return result


def _cached_legacy_video_info(video_path: str):
    try:
        path = Path(bpy.path.abspath(video_path))
        cache_key = (str(path), path.stat().st_mtime_ns)
    except (OSError, ValueError):
        return None
    cached = _video_metadata_cache.get(cache_key)
    if cached is not None:
        return cached
    try:
        cached = get_mp4_info(path)
    except Exception:
        cached = False
    _video_metadata_cache[cache_key] = cached
    while len(_video_metadata_cache) > _VIDEO_METADATA_CACHE_LIMIT:
        _video_metadata_cache.pop(next(iter(_video_metadata_cache)))
    return cached or None


def _video_hud_text(obj, image) -> str:
    width = _safe_number(obj.get(VIDEO_WIDTH_PROP, 0) or 0, 0, int)
    height = _safe_number(obj.get(VIDEO_HEIGHT_PROP, 0) or 0, 0, int)
    duration = _safe_number(obj.get(VIDEO_DURATION_PROP, 0.0) or 0.0, 0.0, float)
    fps = _safe_number(obj.get(VIDEO_FPS_PROP, 0.0) or 0.0, 0.0, float)

    if width <= 0 or height <= 0:
        alive = image is not None and _image_alive(image)
        width = max(int(image.size[0]), 0) if alive else 0
        height = max(int(image.size[1]), 0) if alive else 0
    if duration <= 0.0:
        video_path = find_video_path(obj)
        info = _cached_legacy_video_info(video_path) if video_path else None
        if info is not None:
            width = int(info.width) or width
            height = int(info.height) or height
            duration = max(float(info.duration), 0.0)

    parts = []
    if duration > 0.0:
        parts.append(f"{_format_number(duration)} s")
    if width > 0 and height > 0:
        parts.append(f"{width} x {height} px")
    if fps > 0.0:
        parts.append(f"{_format_number(fps)} fps")
    return " · ".join(parts)


def _canvas_hud_text(obj, image) -> str:
    if get_canvas_type(obj) == CANVAS_TYPE_VIDEO:
        return _video_hud_text(obj, image)
    if image is None or not _image_alive(image):
        return ""
    width, height = int(image.size[0]), int(image.size[1])
    return f"{width} x {height} px" if width > 0 and height > 0 else ""


def _append_icon_quad(groups, tex, cx, cy, size, angle):
    hs = size * 0.5
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    offsets = [(-hs, -hs), (hs, -hs), (hs, hs), (-hs, hs)]
    corners = []
    for ox, oy in offsets:
        corners.append((cx + ox * cos_a - oy * sin_a,
                         cy + ox * sin_a + oy * cos_a))
    entry = groups.get(id(tex))
    if entry is None:
        entry = (tex, [])
        groups[id(tex)] = entry
    entry[1].extend(
        (corners[0], corners[1], corners[2], corners[0], corners[2], corners[3])
    )


def _draw_icon_batches(groups):
    """Submit all HUD icons in at most one batch per icon texture."""
    global _icon_shader
    if not groups:
        return
    if _icon_shader is None:
        _icon_shader = gpu.shader.from_builtin("IMAGE")
    shader = _icon_shader
    ori_blend = gpu.state.blend_get()
    try:
        gpu.state.blend_set("ALPHA")
        shader.bind()
        for tex, positions in groups.values():
            shader.uniform_sampler("image", tex)
            batch = batch_for_shader(
                shader,
                "TRIS",
                {
                    "pos": positions,
                    "texCoord": _ICON_UVS * (len(positions) // 6),
                },
            )
            batch.draw(shader)
    finally:
        gpu.state.blend_set(ori_blend)


def _truncate_blf(font_id, text, max_w):
    tw, _ = blf.dimensions(font_id, text)
    if tw <= max_w:
        return text
    ew, _ = blf.dimensions(font_id, _ELLIPSIS)
    if ew > max_w:
        return ""
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        cw, _ = blf.dimensions(font_id, text[:mid] + _ELLIPSIS)
        if cw <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + _ELLIPSIS if lo > 0 else _ELLIPSIS


def _get_bbox_top_edge_points(region, rv3d, obj):
    bbox = getattr(obj, "bound_box", None)
    if not bbox:
        return None

    local_corners = [Vector(corner) for corner in bbox]
    mx = obj.matrix_world
    # 优先用本地 bbox 的“上边”(max z)来取左右端点，避免屏幕空间极值导致斜向错边。
    z_max = max(c.z for c in local_corners)
    z_tol = 1e-6
    top_local = [c for c in local_corners if abs(c.z - z_max) <= z_tol]
    if len(top_local) >= 2:
        left_local = min(top_local, key=lambda c: c.x)
        right_local = max(top_local, key=lambda c: c.x)
        if (right_local - left_local).length > 1e-8:
            left_3d = mx @ left_local
            right_3d = mx @ right_local
            left_2d = location_3d_to_region_2d(region, rv3d, left_3d)
            right_2d = location_3d_to_region_2d(region, rv3d, right_3d)
            if left_2d is not None and right_2d is not None:
                left = (left_2d, left_3d)
                right = (right_2d, right_3d)
                if left[0].x > right[0].x:
                    left, right = right, left
                if (right[0] - left[0]).length > 1e-6:
                    return left, right

    # 回退：屏幕空间顶部带，保证极端角度仍可显示
    projected = []
    for local_corner in local_corners:
        co_3d = mx @ local_corner
        co_2d = location_3d_to_region_2d(region, rv3d, co_3d)
        if co_2d is None:
            continue
        projected.append((co_2d, co_3d))
    if len(projected) < 2:
        return None

    y_max = max(item[0].y for item in projected)
    y_tol = max(2.0, float(getattr(region, "height", 0)) * 0.01)
    top_band = [item for item in projected if item[0].y >= y_max - y_tol]
    candidates = top_band if len(top_band) >= 2 else sorted(projected, key=lambda item: item[0].y, reverse=True)[:4]

    best_pair = None
    best_width = -1.0
    best_slope = float("inf")
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            a = candidates[i]
            b = candidates[j]
            width = abs(b[0].x - a[0].x)
            slope = abs(b[0].y - a[0].y)
            if width > best_width + 1e-6 or (abs(width - best_width) <= 1e-6 and slope < best_slope):
                best_width = width
                best_slope = slope
                best_pair = (a, b)

    if best_pair is None or best_width <= 1e-6:
        return None
    left, right = best_pair
    if left[0].x > right[0].x:
        left, right = right, left
    return left, right


def _get_quad_top_edge_points(region, rv3d, obj):
    mesh = obj.data
    mx = obj.matrix_world

    # 保持原有四边形逻辑：0=左下,1=右下,2=右上,3=左上
    top_l_3d = mx @ mesh.vertices[3].co
    top_r_3d = mx @ mesh.vertices[2].co

    p_tl = location_3d_to_region_2d(region, rv3d, top_l_3d)
    p_tr = location_3d_to_region_2d(region, rv3d, top_r_3d)
    if p_tl is None or p_tr is None:
        return None
    return (p_tl, top_l_3d), (p_tr, top_r_3d)



def _draw_callback():
    context = bpy.context
    if not (
            get_pref().is_draw_image
            and context.space_data
            and context.space_data.overlay.show_overlays
    ):
        return

    region = context.region
    rv3d = getattr(context.space_data, "region_3d", None)
    if region is None or rv3d is None:
        return

    pref = get_pref()
    base_font_size = getattr(pref, "image_plane_hud_font_size", 13)
    font_id = 0

    display_scale = resolve_display_scale(context.preferences, pref)
    density = ui_unit(display_scale) * display_scale
    icon_batches = {}

    for obj in _get_image_objects(context):
        canvas_type = get_canvas_type(obj)
        tex = _ensure_icon_texture(canvas_type)
        mesh = obj.data
        if len(mesh.vertices) < 4:
            continue

        if len(mesh.vertices) == 4:
            edge_points = _get_quad_top_edge_points(region, rv3d, obj)
        else:
            edge_points = _get_bbox_top_edge_points(region, rv3d, obj)
        if edge_points is None:
            continue
        (p_tl, top_l_3d), (p_tr, top_r_3d) = edge_points

        dx = p_tr.x - p_tl.x
        dy = p_tr.y - p_tl.y
        edge_len = math.hypot(dx, dy)
        if edge_len < 20:
            continue

        # 确保 u 方向从左到右(屏幕 x 递增)，防止文字镜像
        if dx < 0:
            p_tl, p_tr = p_tr, p_tl
            dx, dy = -dx, -dy

        ux, uy = dx / edge_len, dy / edge_len
        vx, vy = -uy, ux
        angle = math.atan2(dy, dx)

        # Labels describe the asset; zooming the scene must not make them
        # unreadable. Crowded names elide and secondary metadata drops below.
        font_size = max(1, round(base_font_size * density))
        icon_sz = font_size * 1.2

        if bpy.app.version >= (3, 4, 0):
            blf.size(font_id, font_size)
        else:
            blf.size(font_id, font_size, 72)

        pad = _HUD_PAD_PX * density

        # 基线：顶边沿 v 方向外移 pad，文字底部贴在这条线上
        base_tl_x = p_tl.x + vx * pad
        base_tl_y = p_tl.y + vy * pad
        base_tr_x = p_tr.x + vx * pad
        base_tr_y = p_tr.y + vy * pad

        cursor_x = base_tl_x
        cursor_y = base_tl_y

        # 图标：底部对齐基线
        if tex is not None:
            icon_cx = cursor_x + ux * icon_sz * 0.5 + vx * icon_sz * 0.5
            icon_cy = cursor_y + uy * icon_sz * 0.5 + vy * icon_sz * 0.5
            _append_icon_quad(icon_batches, tex, icon_cx, icon_cy, icon_sz, angle)
            cursor_x += ux * (icon_sz + _ICON_TEXT_GAP)
            cursor_y += uy * (icon_sz + _ICON_TEXT_GAP)

        blf.color(font_id, *_TEXT_COLOR)
        blf.enable(font_id, blf.ROTATION)
        blf.rotation(font_id, angle)

        # 文字垂直居中于图标
        text_v_offset = (icon_sz - font_size) * 0.5
        name_x = cursor_x + vx * text_v_offset
        name_y = cursor_y + vy * text_v_offset

        # 先算右侧分辨率文字宽度，再截断名称
        img_mat = _get_material_image(obj)
        size_str = _canvas_hud_text(obj, img_mat)
        tw_size = blf.dimensions(font_id, size_str)[0] if size_str else 0.0

        icon_used = (icon_sz + _ICON_TEXT_GAP) if tex is not None else 0.0
        name_gap = _NAME_SIZE_GAP * density
        if edge_len - icon_used - tw_size - name_gap - pad < font_size * 5:
            size_str, tw_size = "", 0.0
        max_name_w = edge_len - icon_used - tw_size - name_gap - pad
        if max_name_w < font_size * 2:
            blf.disable(font_id, blf.ROTATION)
            continue
        display_name = _truncate_blf(font_id, obj.name, max_name_w)

        blf.position(font_id, name_x, name_y, 0)
        blf.draw(font_id, display_name)

        if size_str:
            size_x = base_tr_x - ux * tw_size + vx * text_v_offset
            size_y = base_tr_y - uy * tw_size + vy * text_v_offset
            blf.position(font_id, size_x, size_y, 0)
            blf.draw(font_id, size_str)

        blf.disable(font_id, blf.ROTATION)

    _draw_icon_batches(icon_batches)


_draw_handle = None


def register():
    global _draw_handle
    if _draw_handle is not None:
        return
    _draw_handle = bpy.types.SpaceView3D.draw_handler_add(
        _draw_callback, (), "WINDOW", "POST_PIXEL"
    )


def unregister():
    global _draw_handle
    if _draw_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handle, "WINDOW")
        _draw_handle = None
    _release_icon_texture()
