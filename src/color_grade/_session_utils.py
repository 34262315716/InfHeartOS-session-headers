"""Shared helpers for compositor work-session windows (color_grade, chroma_key, …)."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import bpy
from mathutils import Matrix, Vector

from ..utils import get_pref, get_temp_folder, save_image_to_temp_folder
from ..utils.board_mode import is_front_view
from ..utils.window import maximize_window_handles, process_window_handles
from ..logger import logger
from . import scene_window


def blender_is_quitting() -> bool:
    try:
        app = bpy.app
        if bool(getattr(app, "is_quitting", False)):
            return True
        ex = getattr(app, "is_exiting", False)
        if callable(ex):
            return bool(ex())
        return bool(ex)
    except Exception:
        logger.debug("Unable to query Blender shutdown state", exc_info=True)
    return False


def unregister_app_timer(timer_cb, *, log_label: str = "session") -> None:
    """Drop a ``bpy.app.timers`` callback if it is still registered."""
    if timer_cb is None:
        return
    try:
        if bpy.app.timers.is_registered(timer_cb):
            bpy.app.timers.unregister(timer_cb)
    except Exception:
        logger.exception("Unable to unregister the %s app timer", log_label)


def window_still_alive(win: bpy.types.Window | None) -> bool:
    if win is None:
        return False
    try:
        ptr = win.as_pointer()
        return any(w.as_pointer() == ptr for w in bpy.context.window_manager.windows)
    except Exception:
        return False


def find_first_view3d_area(win: bpy.types.Window) -> bpy.types.Area | None:
    for area in win.screen.areas:
        if area.type == "VIEW_3D":
            return area
    return None


def ensure_view3d_area(win: bpy.types.Window) -> bpy.types.Area | None:
    area = find_first_view3d_area(win)
    if area:
        return area
    try:
        if win.screen.areas:
            win.screen.areas[0].type = "VIEW_3D"
    except Exception:
        logger.debug("Unable to switch the session area to View3D", exc_info=True)
    return find_first_view3d_area(win)


def first_view3d_space(area: bpy.types.Area) -> bpy.types.SpaceView3D | None:
    try:
        for sp in area.spaces:
            if sp.type == "VIEW_3D":
                return sp  # type: ignore[return-value]
    except Exception:
        return None
    return None


def find_region(area: bpy.types.Area, region_type: str) -> bpy.types.Region | None:
    try:
        for r in area.regions:
            if r.type == region_type:
                return r
    except Exception:
        return None
    return None


def first_image_path_from_active_object(
        context: bpy.types.Context,
        *,
        temp_prefix: str = "bas_color_grade",
) -> str | None:
    """Resolve image file path from active mesh object's material TEX_IMAGE."""
    obj = context.object
    if not obj or obj.type != "MESH":
        return None
    mat = getattr(obj, "active_material", None)
    if mat is None and getattr(obj, "material_slots", None):
        for slot in obj.material_slots:
            if slot.material:
                mat = slot.material
                break
    if not mat or not getattr(mat, "use_nodes", False) or not getattr(mat, "node_tree", None):
        return None

    tree = mat.node_tree
    tex_nodes = [n for n in tree.nodes if getattr(n, "type", None) == "TEX_IMAGE"]
    if not tex_nodes:
        return None

    preferred: bpy.types.Node | None = None
    principleds = [n for n in tree.nodes if getattr(n, "type", None) == "BSDF_PRINCIPLED"]
    for p in principleds:
        bc = p.inputs.get("Base Color") if hasattr(p, "inputs") else None
        if not bc or not bc.is_linked or not bc.links:
            continue
        from_node = bc.links[0].from_node
        if getattr(from_node, "type", None) == "TEX_IMAGE":
            preferred = from_node
            break

    node = preferred or tex_nodes[0]
    image = getattr(node, "image", None)
    if image is None:
        return None

    try:
        filepath_raw = getattr(image, "filepath_raw", "") or ""
        if getattr(image, "packed_file", None) or not filepath_raw:
            temp_dir = get_temp_folder(prefix=temp_prefix, suffix="_img")
            saved = save_image_to_temp_folder(image, temp_dir)
            return saved
        abs_path = bpy.path.abspath(filepath_raw)
        if abs_path and Path(abs_path).exists():
            return abs_path
        return filepath_raw or None
    except Exception:
        return None


def duplicate_active_object_to_scene(
        context: bpy.types.Context,
        target_scene: bpy.types.Scene,
) -> bpy.types.Object | None:
    obj = context.object
    if not obj:
        return None
    try:
        new_obj = obj.copy()
        if getattr(obj, "data", None):
            new_obj.data = obj.data.copy()
        target_scene.collection.objects.link(new_obj)
        new_obj.matrix_world = obj.matrix_world.copy()
        return new_obj
    except Exception:
        return None


_FRONT_FACING = Vector((0.0, -1.0, 0.0))


def face_image_plane_front(obj: bpy.types.Object) -> None:
    """Rotate a copied image plane so its face looks down -Y and center it on the origin.

    The source board may be lying flat or tilted in its own scene; the work scene
    always views it through the FRONT axis, so the copy is re-oriented to match.
    """
    mesh = obj.data
    if not isinstance(mesh, bpy.types.Mesh) or not mesh.polygons:
        return
    world = obj.matrix_world
    normal = (world.to_3x3() @ mesh.polygons[0].normal).normalized()
    if normal.length == 0.0:
        return
    rotation = normal.rotation_difference(_FRONT_FACING).to_matrix().to_4x4()
    center = world @ (sum((v.co for v in mesh.vertices), Vector()) / len(mesh.vertices))
    obj.matrix_world = Matrix.Translation(-(rotation @ center)) @ rotation @ world


def set_enum_if_possible(obj: Any, attr: str, value: str) -> bool:
    if not hasattr(obj, attr):
        return False
    try:
        getattr(obj, attr)
    except Exception:
        return False
    try:
        enum_items = obj.bl_rna.properties[attr].enum_items  # type: ignore[attr-defined]
        allowed = {it.identifier for it in enum_items}
        if value in allowed:
            setattr(obj, attr, value)
            return True
        return False
    except Exception:
        try:
            setattr(obj, attr, value)
            return True
        except Exception:
            return False


def configure_compositor_session_view3d(win: bpy.types.Window) -> None:
    """Configure a new window as VIEW_3D with compositor preview and N-panel."""
    area = ensure_view3d_area(win)
    if not area:
        return
    space = first_view3d_space(area)
    if not space:
        return

    for attr, v in (
            ("show_region_toolbar", False),
            ("show_region_header", False),
            ("show_region_tool_header", False),
            ("show_region_hud", False),
            ("show_gizmo", False),
            ("show_region_ui", True),
    ):
        try:
            if hasattr(space, attr):
                setattr(space, attr, v)
        except Exception:
            logger.warning(
                "Unable to set color-grade View3D space option %s",
                attr,
                exc_info=True,
            )

    try:
        shading = space.shading
        set_enum_if_possible(shading, "type", "MATERIAL") or set_enum_if_possible(shading, "type", "RENDERED")
        if not set_enum_if_possible(shading, "use_compositor", "ALWAYS"):
            try:
                if hasattr(shading, "use_compositor"):
                    setattr(shading, "use_compositor", True)
            except Exception:
                logger.debug("Unable to enable compositor shading", exc_info=True)
        set_enum_if_possible(shading, "render_pass", "COMBINED")
    except Exception:
        logger.warning("Unable to restore session scenes before cleanup", exc_info=True)


def first_node_editor_space(area: bpy.types.Area) -> bpy.types.SpaceNodeEditor | None:
    try:
        for sp in area.spaces:
            if sp.type == "NODE_EDITOR":
                return sp  # type: ignore[return-value]
    except Exception:
        return None
    return None


def find_first_node_editor_area(win: bpy.types.Window) -> bpy.types.Area | None:
    for area in win.screen.areas:
        if area.type == "NODE_EDITOR":
            return area
    return None


def ensure_node_editor_compositor_area(win: bpy.types.Window) -> bpy.types.Area | None:
    area = find_first_node_editor_area(win)
    if not area and win.screen.areas:
        area = win.screen.areas[0]
        try:
            area.type = "NODE_EDITOR"
        except Exception:
            return None
    elif area and area.type != "NODE_EDITOR":
        try:
            area.type = "NODE_EDITOR"
        except Exception:
            return None
    if not area:
        return None
    space = first_node_editor_space(area)
    if space:
        try:
            set_enum_if_possible(space, "tree_type", "CompositorNodeTree")
        except Exception:
            pass
        for attr, v in (
                ("show_region_toolbar", False),
                ("show_region_header", False),
                ("show_region_ui", True),
                ("show_region_asset_shelf", False),
                ("show_backdrop", True),
        ):
            try:
                if hasattr(space, attr):
                    setattr(space, attr, v)
            except Exception as e:
                print(e)
                pass
    return area


def configure_compositor_session_node_editor(win: bpy.types.Window) -> None:
    """Configure a new window as Compositor NODE_EDITOR with N-panel."""
    if not getattr(win, "screen", None) or not win.screen.areas:
        return
    area = win.screen.areas[0]
    try:
        area.type = "NODE_EDITOR"
    except Exception:
        return
    space = first_node_editor_space(area)
    if not space:
        return
    try:
        set_enum_if_possible(space, "tree_type", "CompositorNodeTree")
    except Exception:
        pass
    for attr, v in (
            ("show_region_toolbar", False),
            ("show_region_header", False),
            ("show_region_ui", True),
            ("show_backdrop", False),
            ("show_region_asset_shelf", False),
    ):
        try:
            if hasattr(space, attr):
                setattr(space, attr, v)
        except Exception:
            pass


def switch_to_panel_category(
        context: bpy.types.Context,
        *,
        get_session: Callable[[bpy.types.Context], Any],
        find_window_by_key: Callable[[str], bpy.types.Window | None],
        bl_category: str,
) -> bool:
    session = get_session(context)
    if not session.active:
        return False
    win = find_window_by_key(session.session_window_key)
    if not win:
        return False
    area = ensure_view3d_area(win)
    if not area:
        return False
    space = first_view3d_space(area)
    if space:
        try:
            if not space.show_region_ui:
                space.show_region_ui = True
                return True
        except Exception:
            pass
    for region in area.regions:
        if region.type != "UI":
            continue
        try:
            region.active_panel_category = bl_category
            if region.active_panel_category != bl_category:
                return True
        except Exception:
            pass
    return False


def switch_to_panel_category_node_editor(
        context: bpy.types.Context,
        *,
        get_session: Callable[[bpy.types.Context], Any],
        find_window_by_key: Callable[[str], bpy.types.Window | None],
        bl_category: str,
) -> bool:
    session = get_session(context)
    if not session.active:
        return False
    win = find_window_by_key(session.session_window_key)
    if not win:
        return False
    area = ensure_node_editor_compositor_area(win)
    if not area:
        return False
    space = first_node_editor_space(area)
    if space:
        try:
            if not space.show_region_ui:
                space.show_region_ui = True
                return True
        except Exception:
            pass
    for region in area.regions:
        if region.type != "UI":
            continue
        try:
            region.active_panel_category = bl_category
            if region.active_panel_category != bl_category:
                return True
        except Exception:
            pass
    return False


def deferred_window_ops(
        window_ptr: int,
        *,
        get_session: Callable[[bpy.types.Context], Any],
        find_window_by_key: Callable[[str], bpy.types.Window | None],
        bl_category: str,
        os_windows_before: set[int] | None = None,
) -> float | None:
    """Run heavy UI ops one tick later to avoid black flash on window creation."""
    if blender_is_quitting():
        return None
    try:
        wm = bpy.context.window_manager
        win = None
        for w in wm.windows:
            if w.as_pointer() == window_ptr:
                win = w
                break
        if win is None:
            return None

        area = ensure_view3d_area(win)
        if not area:
            return None
        region_window = find_region(area, "WINDOW")
        if not region_window:
            return None

        if os_windows_before is not None:
            # The OS window exists only once Blender has processed the new window, so maximize here.
            new_handles = process_window_handles() - os_windows_before
            if maximize_window_handles(new_handles):
                return 0.1

        if not win.screen.show_fullscreen:
            # Toggle only once: the op flips state, and this callback re-runs until settled.
            with bpy.context.temp_override(window=win, area=area, region=region_window):
                result = bpy.ops.screen.screen_full_area(use_hide_panels=True)
            return 0.1 if "FINISHED" in result else None

        with bpy.context.temp_override(window=win, area=area, region=region_window):
            if not is_front_view(bpy.context):
                bpy.ops.view3d.view_axis(type="FRONT")
                return 0.1
            if switch_to_panel_category(
                    bpy.context,
                    get_session=get_session,
                    find_window_by_key=find_window_by_key,
                    bl_category=bl_category,
            ):
                return 0.1
            # Frame last, after the N-panel and full-area layout have settled.
            bpy.ops.view3d.view_all(center=False)
    except Exception as e:
        print("deferred_window_ops", e)
        return None
    return None



def render_composited_to_path(scene: bpy.types.Scene, output_path: str) -> None:
    try:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print("render_composited_to_path", e)

    render = scene.render
    image_settings = render.image_settings
    view = bpy.context.preferences.view
    old_filepath = render.filepath
    old_format = image_settings.file_format
    old_color_mode = image_settings.color_mode
    old_color_depth = image_settings.color_depth
    old_media_type = getattr(image_settings, "media_type", None)
    old_resolution_x = render.resolution_x
    old_resolution_y = render.resolution_y
    old_resolution_percentage = render.resolution_percentage
    old_use_border = render.use_border
    old_use_crop_to_border = render.use_crop_to_border
    old_film_transparent = getattr(render, "film_transparent", None)
    old_use_nodes = getattr(scene, "use_nodes", None)
    old_use_compositing = getattr(render, "use_compositing", None)
    old_use_sequencer = getattr(render, "use_sequencer", None)
    last_display_type = getattr(view, "render_display_type", None)

    try:
        if old_use_nodes is not None:
            scene.use_nodes = True
        if old_use_compositing is not None:
            render.use_compositing = True
        if old_use_sequencer is not None:
            render.use_sequencer = False
        render.filepath = output_path
        if hasattr(image_settings, "media_type"):
            image_settings.media_type = "IMAGE"
        image_settings.file_format = "PNG"
        image_settings.color_mode = "RGBA"
        render.resolution_percentage = 100
        render.use_border = False
        render.use_crop_to_border = False
        if old_film_transparent is not None:
            render.film_transparent = True
        if last_display_type is not None:
            view.render_display_type = "NONE"
        bpy.ops.render.render(write_still=True)
    finally:
        def restore_step(label, callback):
            try:
                callback()
            except Exception as exc:
                print(f"render_composited_to_path: unable to restore {label}: {exc}")

        if last_display_type is not None:
            restore_step(
                "render display type",
                lambda: setattr(view, "render_display_type", last_display_type),
            )
        restore_step("filepath", lambda: setattr(render, "filepath", old_filepath))
        if hasattr(image_settings, "media_type"):
            # Blender 5.x exposes file_format as a media-type-dependent enum.
            restore_step(
                "media type",
                lambda: setattr(image_settings, "media_type", old_media_type),
            )
        restore_step(
            "file format",
            lambda: setattr(image_settings, "file_format", old_format),
        )
        restore_step(
            "color mode",
            lambda: setattr(image_settings, "color_mode", old_color_mode),
        )
        restore_step(
            "color depth",
            lambda: setattr(image_settings, "color_depth", old_color_depth),
        )
        restore_step("resolution X", lambda: setattr(render, "resolution_x", old_resolution_x))
        restore_step("resolution Y", lambda: setattr(render, "resolution_y", old_resolution_y))
        restore_step(
            "resolution percentage",
            lambda: setattr(render, "resolution_percentage", old_resolution_percentage),
        )
        restore_step("border toggle", lambda: setattr(render, "use_border", old_use_border))
        restore_step(
            "crop-to-border toggle",
            lambda: setattr(render, "use_crop_to_border", old_use_crop_to_border),
        )
        if old_film_transparent is not None:
            restore_step(
                "film transparency",
                lambda: setattr(render, "film_transparent", old_film_transparent),
            )
        if old_use_sequencer is not None:
            restore_step(
                "sequencer toggle",
                lambda: setattr(render, "use_sequencer", old_use_sequencer),
            )
        if old_use_compositing is not None:
            restore_step(
                "compositing toggle",
                lambda: setattr(render, "use_compositing", old_use_compositing),
            )
        if old_use_nodes is not None:
            restore_step("node toggle", lambda: setattr(scene, "use_nodes", old_use_nodes))


def deferred_restore_and_remove(
        *,
        original_scene_name: str | None,
        work_scene_name: str | None,
        original_window_ptr: int | None,
        attempt: int = 0,
) -> float | None:
    if blender_is_quitting():
        return None
    if not original_scene_name or not work_scene_name:
        return None
    original_scene = bpy.data.scenes.get(original_scene_name)
    work_scene = bpy.data.scenes.get(work_scene_name)
    if original_scene is None or work_scene is None:
        return None

    try:
        for w in bpy.context.window_manager.windows:
            if original_window_ptr is not None and int(w.as_pointer()) == original_window_ptr:
                w.scene = original_scene
            if getattr(w, "scene", None) == work_scene:
                w.scene = original_scene
    except Exception:
        pass

    scene_in_use = False
    try:
        for w in bpy.context.window_manager.windows:
            if getattr(w, "scene", None) == work_scene:
                scene_in_use = True
                break
    except Exception:
        scene_in_use = True

    if scene_in_use:
        if attempt >= 20:
            return None
        return 0.1

    try:
        if work_scene.name in bpy.data.scenes:
            bpy.data.scenes.remove(work_scene)
    except Exception:
        logger.warning("Unable to remove temporary color-grade scene", exc_info=True)
        if attempt >= 20:
            return None
        return 0.1
    return None


def cleanup_work_session(
        context: bpy.types.Context,
        *,
        get_session: Callable[[bpy.types.Context], Any],
        set_session_active: Callable[..., None],
        find_window_by_key: Callable[[str], bpy.types.Window | None],
        close_window: bool = True,
) -> None:
    """Close session window, schedule scene removal, clear session flags."""
    logger.debug("Cleaning up color session (close_window=%s)", close_window)
    s = None
    try:
        s = get_session(context)
        scene = s.work_scene
        win = find_window_by_key(s.session_window_key)
        original_scene_name = getattr(getattr(s, "original_scene", None), "name", None)
        work_scene_name = getattr(scene, "name", None) if scene else None
        original_window_ptr = None
        if getattr(s, "original_window", None):
            try:
                original_window_ptr = int(s.original_window.as_pointer())
            except Exception:
                original_window_ptr = None
        try:
            bpy.app.timers.register(
                lambda: deferred_restore_and_remove(
                    original_scene_name=original_scene_name,
                    work_scene_name=work_scene_name,
                    original_window_ptr=original_window_ptr,
                ),
                first_interval=0.05,
            )
        except Exception:
            logger.warning("Unable to schedule temporary scene cleanup", exc_info=True)
    except Exception:
        logger.warning("Unable to read color session state during cleanup", exc_info=True)
        return
    finally:
        # Clear the session marker even if timer/window cleanup is unavailable.
        try:
            set_session_active(context, active=False)
        except Exception:
            logger.warning("Unable to clear color session state", exc_info=True)
    if blender_is_quitting():
        return
    if close_window and win and window_still_alive(win):
        scene_window.close_window(win)


def restore_original_scene(
        context: bpy.types.Context,
        *,
        get_session: Callable[[bpy.types.Context], Any],
) -> None:
    try:
        s = get_session(context)
        if s.original_scene:
            ow = getattr(s, "original_window", None)
            if ow and window_still_alive(ow):
                try:
                    ow.scene = s.original_scene
                except Exception:
                    pass
            cw = getattr(bpy.context, "window", None)
            if cw and window_still_alive(cw):
                try:
                    cw.scene = s.original_scene
                except Exception:
                    pass
            ws = getattr(s, "work_scene", None)
            try:
                for w in bpy.context.window_manager.windows:
                    if ws and getattr(w, "scene", None) == ws:
                        w.scene = s.original_scene
            except Exception:
                pass
    except Exception as e:
        print("restore_original_scene", e)


def build_output_path_in_cache(src_path: Path, *, stem_suffix: str) -> Path:
    stem = src_path.stem
    suffix = ".png"
    try:
        cache_dir = Path(get_pref().output_cache_dir)
    except Exception:
        cache_dir = src_path.parent
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        cache_dir = src_path.parent

    candidate = cache_dir / f"{stem}{stem_suffix}{suffix}"
    if not candidate.exists():
        return candidate
    idx = 1
    while True:
        p = cache_dir / f"{stem}{stem_suffix}_{idx:03d}{suffix}"
        if not p.exists():
            return p
        idx += 1


def normalize_path_for_compare(path: str) -> str:
    try:
        p = bpy.path.abspath(path or "")
    except Exception:
        p = path or ""
    return os.path.normcase(os.path.normpath(p))


def refresh_and_replace_images_by_source(old_path: str, new_path: str) -> None:
    old_norm = normalize_path_for_compare(old_path)
    new_abs = bpy.path.abspath(new_path)
    new_norm = normalize_path_for_compare(new_path)
    for img in bpy.data.images:
        try:
            raw = getattr(img, "filepath_raw", "") or getattr(img, "filepath", "")
            img_norm = normalize_path_for_compare(raw)
            if img_norm != old_norm:
                continue
            try:
                if getattr(img, "source", None) != "FILE" and hasattr(img, "source"):
                    img.source = "FILE"
            except Exception:
                pass
            if hasattr(img, "filepath_raw"):
                img.filepath_raw = new_abs
            img.filepath = new_abs
            try:
                img.reload()
            except Exception:
                pass
            try:
                img.update()
            except Exception:
                pass
            now_norm = normalize_path_for_compare(getattr(img, "filepath_raw", "") or getattr(img, "filepath", ""))
            if now_norm != new_norm:
                try:
                    if hasattr(img, "filepath_raw"):
                        img.filepath_raw = new_abs
                    img.filepath = new_abs
                    img.reload()
                except Exception:
                    pass
        except Exception:
            continue
    try:
        bpy.context.view_layer.update()
    except Exception:
        pass
