import math
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from threading import Event, Lock, current_thread, main_thread
from traceback import print_exc
from uuid import uuid4

import bpy
from bpy.app.translations import pgettext as _T
from enum import Enum
from mathutils import Euler, Vector

from ..logger import logger
from ..timer import Timer
from ..utils import get_temp_folder
from .render_frame_range import (
    FRAME_RANGE_DEFAULT_RESOLUTION,
    FRAME_RANGE_MAX_FILE_BYTES,
    FRAME_RANGE_MAX_FRAMES,
    FRAME_RANGE_MODE_FRAMES,
    FRAME_RANGE_MODE_TIME,
    FRAME_RANGE_RESOLUTIONS,
    duration_from_frame_range,
    effective_scene_fps,
    frame_count_from_duration,
    frame_range_from_duration,
    frame_range_output_dimensions,
    normalize_frame_range_mode,
    normalize_frame_range_resolution,
    resolve_frame_range_bounds,
    validate_frame_range_bounds,
)


_RENDER_CONTEXT_SNAPSHOT_VERSION = 1


def capture_render_context(context: dict[str, object] | None = None) -> dict[str, object]:
    """Capture only plain identifiers so a worker never owns Blender RNA proxies."""
    if current_thread() is not main_thread():
        raise RuntimeError("Blender render context must be captured on the main thread")
    source = context if context is not None else bpy.context.copy()

    def pointer(value: object) -> int:
        as_pointer = getattr(value, "as_pointer", None)
        if not callable(as_pointer):
            return 0
        try:
            return int(as_pointer())
        except (ReferenceError, RuntimeError, TypeError, ValueError):
            return 0

    scene = source.get("scene")
    view_layer = source.get("view_layer")
    return {
        "__render_context_snapshot__": _RENDER_CONTEXT_SNAPSHOT_VERSION,
        "scene_name": str(getattr(scene, "name", "")),
        "view_layer_name": str(getattr(view_layer, "name", "")),
        "window_ptr": pointer(source.get("window")),
        "area_ptr": pointer(source.get("area")),
        "region_ptr": pointer(source.get("region")),
        "space_data_ptr": pointer(source.get("space_data")),
    }


def _is_render_context_snapshot(context: object) -> bool:
    return (
        isinstance(context, dict)
        and context.get("__render_context_snapshot__") == _RENDER_CONTEXT_SNAPSHOT_VERSION
    )


def _normalize_render_context(context: dict[str, object]) -> dict[str, object]:
    if _is_render_context_snapshot(context):
        return dict(context)
    if current_thread() is not main_thread():
        raise RuntimeError("Live Blender context cannot cross a worker thread")
    return capture_render_context(context)


def _resolve_render_context(snapshot: dict[str, object]) -> dict[str, object]:
    if current_thread() is not main_thread():
        raise RuntimeError("Blender render context must be resolved on the main thread")
    if not _is_render_context_snapshot(snapshot):
        raise TypeError("Invalid Blender render context snapshot")

    scene_name = str(snapshot.get("scene_name", ""))
    scene = bpy.data.scenes.get(scene_name) if scene_name else None
    if scene is None:
        raise ValueError("Scene not found in render context")

    resolved: dict[str, object] = {"scene": scene}
    view_layer_name = str(snapshot.get("view_layer_name", ""))
    view_layer = scene.view_layers.get(view_layer_name) if view_layer_name else None
    if view_layer is not None:
        resolved["view_layer"] = view_layer

    window_ptr = int(snapshot.get("window_ptr", 0) or 0)
    window = next(
        (
            candidate
            for candidate in bpy.context.window_manager.windows
            if int(candidate.as_pointer()) == window_ptr
        ),
        None,
    ) if window_ptr else None
    if window is not None:
        resolved["window"] = window
        resolved["screen"] = window.screen

        area_ptr = int(snapshot.get("area_ptr", 0) or 0)
        area = next(
            (
                candidate
                for candidate in window.screen.areas
                if int(candidate.as_pointer()) == area_ptr
            ),
            None,
        ) if area_ptr else None
        if area is not None:
            resolved["area"] = area

            region_ptr = int(snapshot.get("region_ptr", 0) or 0)
            region = next(
                (
                    candidate
                    for candidate in area.regions
                    if int(candidate.as_pointer()) == region_ptr
                ),
                None,
            ) if region_ptr else None
            if region is not None:
                resolved["region"] = region

            space_ptr = int(snapshot.get("space_data_ptr", 0) or 0)
            space_data = next(
                (
                    candidate
                    for candidate in area.spaces
                    if int(candidate.as_pointer()) == space_ptr
                ),
                None,
            ) if space_ptr else None
            if space_data is not None:
                resolved["space_data"] = space_data
    return resolved


def check_scene_camera_with_exception(scene: bpy.types.Scene):
    if scene.camera:
        return
    raise Exception(_T("No camera in the scene") + " -> " + scene.name)


@contextmanager
def with_scene_render_output_settings(scene: bpy.types.Scene, image_path: str):
    render = scene.render
    image_settings = render.image_settings
    old = render.filepath
    old_fmt = image_settings.file_format
    old_color_mode = image_settings.color_mode
    old_color_depth = image_settings.color_depth
    old_media_type = getattr(image_settings, "media_type", None)
    view = bpy.context.preferences.view
    last_display_type = getattr(view, "render_display_type", None)
    try:
        render.filepath = image_path
        if hasattr(image_settings, "media_type"):
            image_settings.media_type = "IMAGE"
        image_settings.file_format = "PNG"
        if last_display_type is not None:
            view.render_display_type = "NONE"
        yield
    finally:
        for label, restore in (
            ("filepath", lambda: setattr(render, "filepath", old)),
            (
                "media type",
                lambda: setattr(image_settings, "media_type", old_media_type),
            ),
            ("file format", lambda: setattr(image_settings, "file_format", old_fmt)),
            ("color mode", lambda: setattr(image_settings, "color_mode", old_color_mode)),
            ("color depth", lambda: setattr(image_settings, "color_depth", old_color_depth)),
            (
                "render display type",
                lambda: setattr(view, "render_display_type", last_display_type),
            ),
        ):
            if label == "media type" and not hasattr(image_settings, "media_type"):
                continue
            if label == "render display type" and last_display_type is None:
                continue
            try:
                restore()
            except Exception:
                logger.exception("Unable to restore PNG render %s", label)


@contextmanager
def silent_rendering():
    last_display_type = bpy.context.preferences.view.render_display_type  # 渲染不弹出
    bpy.context.preferences.view.render_display_type = "NONE"
    try:
        yield
    finally:
        if hasattr(bpy.context.preferences.view, "render_display_type"):
            setattr(bpy.context.preferences.view, "render_display_type", last_display_type)


@contextmanager
def _viewport_camera_view(space_data: bpy.types.SpaceView3D, camera: bpy.types.Object) -> Iterator[None]:
    """Temporarily look through ``camera`` so a viewport render uses its framing."""
    rv3d = space_data.region_3d
    old_camera = space_data.camera
    old_perspective = rv3d.view_perspective
    space_data.camera = camera
    rv3d.view_perspective = "CAMERA"
    try:
        yield
    finally:
        try:
            space_data.camera = old_camera
        finally:
            rv3d.view_perspective = old_perspective


def render_scene_viewport_opengl_to_png(context: dict, image_path: str, *, from_camera: bool = False):
    """Viewport-render to PNG; ``from_camera`` renders through the scene camera."""
    context = _resolve_render_context(context)
    scene: bpy.types.Scene = context["scene"]
    space_data: bpy.types.SpaceView3D = context["space_data"]
    check_scene_camera_with_exception(scene)
    camera_view = _viewport_camera_view(space_data, scene.camera) if from_camera else nullcontext()
    with bpy.context.temp_override(**context):
        with with_scene_render_output_settings(scene, image_path), camera_view:
            old_engine = scene.render.engine
            old_show_overlays = space_data.overlay.show_overlays
            try:
                for engine in ["BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "EEVEE"]:
                    try:
                        scene.render.engine = engine
                        break
                    except Exception:
                        continue
                space_data.overlay.show_overlays = False
                bpy.ops.render.opengl(write_still=True, view_context=True)
            finally:
                try:
                    scene.render.engine = old_engine
                finally:
                    space_data.overlay.show_overlays = old_show_overlays
    return image_path


def _restore_actions_best_effort(actions: list[object], label: str) -> None:
    errors: list[Exception] = []
    pending = tuple(reversed(actions))
    actions.clear()
    for restore in pending:
        try:
            restore()
        except Exception as exc:
            errors.append(exc)
            logger.exception("Unable to restore %s state", label)
    if errors:
        raise RuntimeError(f"Unable to restore all {label} settings") from errors[0]


def _configure_white_model_render(scene: bpy.types.Scene) -> object:
    """Apply deterministic Workbench clay settings and return an idempotent restore."""

    restore_actions: list[object] = []
    restored = False

    def remember(owner: object, name: str) -> None:
        value = getattr(owner, name)
        copy_value = getattr(value, "copy", None)
        if callable(copy_value):
            value = copy_value()
        restore_actions.append(
            lambda owner=owner, name=name, value=value: setattr(owner, name, value)
        )

    def assign(owner: object, name: str, value: object) -> None:
        if not hasattr(owner, name):
            return
        remember(owner, name)
        setattr(owner, name, value)

    def restore() -> None:
        nonlocal restored
        if restored:
            return
        restored = True
        _restore_actions_best_effort(restore_actions, "white-model render")

    try:
        assign(scene.render, "engine", "BLENDER_WORKBENCH")
        assign(scene.render, "use_compositing", False)
        assign(scene.render, "use_sequencer", False)

        shading = scene.display.shading
        for name, value in (
            ("color_type", "SINGLE"),
            ("single_color", (0.8, 0.8, 0.8)),
            ("light", "STUDIO"),
            ("show_xray", False),
            ("show_shadows", True),
            ("show_cavity", True),
            ("cavity_type", "WORLD"),
            ("show_specular_highlight", False),
            ("background_type", "VIEWPORT"),
            ("background_color", (0.05, 0.05, 0.05)),
        ):
            assign(shading, name, value)
    except Exception:
        try:
            restore()
        except Exception:
            logger.exception("Unable to roll back failed white-model render setup")
        raise
    return restore


def render_scene_to_png(
    scene: bpy.types.Scene,
    image_path: str,
    configure_scene: Callable[[bpy.types.Scene], Callable[[], None]] | None = None,
    on_finished: Callable[[Exception | None], None] | None = None,
) -> None:
    if current_thread() is not main_thread():
        raise RuntimeError("Still renders must start on the main thread")
    if bpy.app.is_job_running("RENDER"):
        raise RuntimeError("A Blender render job is already running")
    check_scene_camera_with_exception(scene)
    render = scene.render
    image_settings = render.image_settings
    old = render.filepath
    old_fmt = image_settings.file_format
    old_color_mode = image_settings.color_mode
    old_color_depth = image_settings.color_depth
    restored = False
    finished = False
    render_completed = Event()
    render_cancelled = Event()
    poll_running = False

    old_media_type = getattr(image_settings, "media_type", None)
    additional_restore = None

    def restore() -> None:
        nonlocal restored
        if restored:
            return
        restored = True
        logger.info("restore render setting")
        ren = scene.render

        errors: list[Exception] = []

        def restore_step(label: str, callback: Callable[[], None]) -> None:
            try:
                callback()
            except Exception as exc:
                errors.append(exc)
                logger.error("Unable to restore render %s: %s", label, exc)
                print_exc()

        restore_step("filepath", lambda: setattr(ren, "filepath", old))
        if hasattr(ren.image_settings, "media_type"):
            restore_step(
                "media type",
                lambda: setattr(ren.image_settings, "media_type", old_media_type),
            )
        restore_step(
            "file format",
            lambda: setattr(ren.image_settings, "file_format", old_fmt),
        )
        restore_step(
            "color mode",
            lambda: setattr(ren.image_settings, "color_mode", old_color_mode),
        )
        restore_step(
            "color depth",
            lambda: setattr(ren.image_settings, "color_depth", old_color_depth),
        )
        if additional_restore is not None:
            restore_step("additional scene state", additional_restore)
        if errors:
            raise RuntimeError("Unable to restore all still-render settings") from errors[0]

    def finish(error: Exception | None) -> None:
        nonlocal finished
        if finished:
            return
        finished = True
        while on_complete in bpy.app.handlers.render_complete:
            bpy.app.handlers.render_complete.remove(on_complete)
        while on_cancel in bpy.app.handlers.render_cancel:
            bpy.app.handlers.render_cancel.remove(on_cancel)
        if not poll_running and bpy.app.timers.is_registered(poll):
            bpy.app.timers.unregister(poll)
        try:
            restore()
        except Exception as exc:
            error = error or exc
        if on_finished is not None:
            try:
                on_finished(error)
            except Exception:
                logger.exception("Unable to finish still-render callback")

    # Blender can call these handlers on its render thread, before the job
    # releases its GPU state. Never restore RNA or notify a waiting worker here.
    def on_complete(*_args: bpy.types.Scene) -> None:
        render_completed.set()

    def on_cancel(*_args: bpy.types.Scene) -> None:
        render_cancelled.set()

    def poll() -> float | None:
        nonlocal poll_running
        poll_running = True
        try:
            if finished:
                return None
            if bpy.app.is_job_running("RENDER"):
                return 0.05
            if render_cancelled.is_set():
                finish(RuntimeError("Render Canceled"))
            elif render_completed.is_set():
                finish(None)
            else:
                finish(RuntimeError("Still render ended without a completion callback"))
            return None
        finally:
            poll_running = False

    try:
        render.filepath = image_path
        if hasattr(image_settings, "media_type"):
            image_settings.media_type = "IMAGE"
        image_settings.file_format = "PNG"
        if configure_scene is not None:
            additional_restore = configure_scene(scene)

        bpy.app.handlers.render_complete.append(on_complete)
        bpy.app.handlers.render_cancel.append(on_cancel)
        execution_context = "EXEC_DEFAULT" if bpy.app.background else "INVOKE_DEFAULT"
        with silent_rendering():
            result = bpy.ops.render.render(execution_context, write_still=True)
        if not ({"RUNNING_MODAL", "FINISHED"} & set(result)):
            raise RuntimeError(f"Unable to start still render: {result}")
        if "FINISHED" in result:
            # EXEC_DEFAULT has returned; background mode cannot service timers
            # while a caller synchronously waits for this completion callback.
            finish(RuntimeError("Render Canceled") if render_cancelled.is_set() else None)
        else:
            bpy.app.timers.register(poll, first_interval=0.05)
    except Exception as exc:
        finish(exc)
        raise


def render_scene_white_model_to_png(
    scene: bpy.types.Scene,
    image_path: str,
    on_finished=None,
):
    return render_scene_to_png(
        scene,
        image_path,
        configure_scene=_configure_white_model_render,
        on_finished=on_finished,
    )


def _configure_depth_render(
    scene: bpy.types.Scene,
    view_layer: bpy.types.ViewLayer | None = None,
) -> object:
    view_layer = view_layer or bpy.context.view_layer
    render = scene.render
    restore_actions: list[object] = []
    restored = False

    def remember(owner: object, name: str) -> None:
        value = getattr(owner, name)
        restore_actions.append(
            lambda owner=owner, name=name, value=value: setattr(owner, name, value)
        )

    def restore() -> None:
        nonlocal restored
        if restored:
            return
        restored = True
        _restore_actions_best_effort(restore_actions, "depth render")

    tree = None
    added_node_names: list[str] = []
    muted_outputs: list[tuple[str, bool]] = []
    original_composite_links: list[tuple[str, str, str, int]] = []
    reused_composite_name = ""
    try:
        remember(view_layer, "use_pass_mist")
        view_layer.use_pass_mist = True
        if hasattr(render, "use_compositing"):
            remember(render, "use_compositing")
            render.use_compositing = True

        if bpy.app.version >= (5, 0):
            old_tree = get_comp_node_tree(scene)
            tree = bpy.data.node_groups.new(
                "Render Layers" + uuid4().hex,
                "CompositorNodeTree",
            )
            restore_actions.append(
                lambda tree=tree: bpy.data.node_groups.remove(tree)
                if tree and tree.name in bpy.data.node_groups
                else None
            )
            restore_actions.append(
                lambda scene=scene, old_tree=old_tree: setattr(
                    scene,
                    "compositing_node_group",
                    old_tree,
                )
            )
            scene.compositing_node_group = tree
            render_layer = tree.nodes.new(type="CompositorNodeRLayers")
            output = tree.nodes.new(type="NodeGroupOutput")
            tree.interface.new_socket(
                name="Output",
                in_out="OUTPUT",
                socket_type="NodeSocketColor",
            )
            tree.links.new(render_layer.outputs["Mist"], output.inputs[0])
            return restore

        remember(scene, "use_nodes")
        scene.use_nodes = True
        tree = scene.node_tree

        def restore_tree() -> None:
            for node_name in added_node_names:
                node = tree.nodes.get(node_name)
                if node is not None:
                    tree.nodes.remove(node)
            reused_composite = tree.nodes.get(reused_composite_name)
            if reused_composite is not None:
                image_input = reused_composite.inputs.get("Image")
                if image_input is None:
                    raise RuntimeError("Composite Image input disappeared during depth render")
                for link in list(image_input.links):
                    tree.links.remove(link)
                for node_name, identifier, socket_name, socket_index in original_composite_links:
                    from_node = tree.nodes.get(node_name)
                    if from_node is None:
                        raise RuntimeError(
                            f"Compositor source node disappeared during depth render: {node_name}"
                        )
                    from_socket = next(
                        (
                            socket
                            for socket in from_node.outputs
                            if identifier and getattr(socket, "identifier", "") == identifier
                        ),
                        None,
                    )
                    if from_socket is None and 0 <= socket_index < len(from_node.outputs):
                        candidate = from_node.outputs[socket_index]
                        if not socket_name or candidate.name == socket_name:
                            from_socket = candidate
                    if from_socket is None:
                        from_socket = from_node.outputs.get(socket_name)
                    if from_socket is None:
                        raise RuntimeError(
                            f"Compositor source socket disappeared during depth render: "
                            f"{node_name}.{identifier or socket_name}"
                        )
                    tree.links.new(from_socket, image_input)
            for node_name, was_muted in muted_outputs:
                node = tree.nodes.get(node_name)
                if node is not None:
                    node.mute = was_muted

        restore_actions.append(restore_tree)
        composites = [
            node
            for node in tree.nodes
            if node.bl_idname == "CompositorNodeComposite"
        ]
        if composites:
            reused_composite = composites[0]
            reused_composite_name = reused_composite.name
            for node in composites:
                muted_outputs.append((node.name, node.mute))
            reused_composite.mute = False
            for node in composites[1:]:
                node.mute = True

        render_layer = tree.nodes.new(type="CompositorNodeRLayers")
        added_node_names.append(render_layer.name)
        output = reused_composite or tree.nodes.new(type="CompositorNodeComposite")
        if reused_composite is None:
            added_node_names.append(output.name)
        else:
            for link in list(output.inputs["Image"].links):
                from_socket = link.from_socket
                socket_index = next(
                    index
                    for index, socket in enumerate(link.from_node.outputs)
                    if socket == from_socket
                )
                original_composite_links.append(
                    (
                        link.from_node.name,
                        str(getattr(from_socket, "identifier", "")),
                        str(from_socket.name),
                        socket_index,
                    )
                )
                tree.links.remove(link)
        tree.links.new(render_layer.outputs["Mist"], output.inputs["Image"])
    except Exception:
        try:
            restore()
        except Exception:
            logger.exception("Unable to roll back failed depth-render setup")
        raise
    return restore


def render_scene_depth_to_png(
    scene: bpy.types.Scene,
    image_path: str,
    on_finished=None,
):
    return render_scene_to_png(
        scene,
        image_path,
        configure_scene=_configure_depth_render,
        on_finished=on_finished,
    )


def ensure_comp_node_tree(sce: bpy.types.Scene):
    if bpy.app.version >= (5, 0):
        tree = bpy.data.node_groups.new("Render Layers" + uuid4().hex, "CompositorNodeTree")
        sce.compositing_node_group = tree
    else:
        sce.use_nodes = True


def get_comp_node_tree(sce: bpy.types.Scene) -> bpy.types.CompositorNodeTree:
    """获取合成节点树"""
    if bpy.app.version >= (5, 0):
        return sce.compositing_node_group
    return sce.node_tree


def check_image_valid(image_path: str) -> bool:
    """验证图片是否有效
    如果图片无法加载或是加载的宽或高为0
    那么这个图片就是错误的
    """
    try:
        image = bpy.data.images.load(image_path, check_existing=True)
        w, h = image.size[:]
        if w == 0 or h == 0:
            return False
        bpy.data.images.remove(image)
        return True
    except Exception as e:
        print(e.args)
        return False


class RenderAgent:
    def __init__(self):
        self._cancel_cb = None
        self._complete_cb = None
        self._post_cb = None
        self._write_cb = None

    def clear_callbacks(self):
        self._cancel_cb = None
        self._complete_cb = None
        self._post_cb = None
        self._write_cb = None

    def attach(self):
        bpy.app.handlers.render_cancel.append(self._cancel)
        bpy.app.handlers.render_complete.append(self._complete)
        bpy.app.handlers.render_post.append(self._post)
        bpy.app.handlers.render_write.append(self._write)

    def detach(self):
        if self._cancel in bpy.app.handlers.render_cancel:
            bpy.app.handlers.render_cancel.remove(self._cancel)
        if self._complete in bpy.app.handlers.render_complete:
            bpy.app.handlers.render_complete.remove(self._complete)
        if self._post in bpy.app.handlers.render_post:
            bpy.app.handlers.render_post.remove(self._post)
        if self._write in bpy.app.handlers.render_write:
            bpy.app.handlers.render_write.remove(self._write)
        self.clear_callbacks()

    def on_cancel(self, cb):
        self._cancel_cb = cb

    def on_complete(self, cb):
        self._complete_cb = cb

    def on_post(self, cb):
        self._post_cb = cb

    def on_write(self, cb):
        self._write_cb = cb

    def _cancel(self, sce, _):
        if self._cancel_cb:
            try:
                self._cancel_cb(sce)
            except Exception:
                print_exc()
        self.detach()

    def _complete(self, sce, _):
        if self._complete_cb:
            try:
                self._complete_cb(sce)
            except Exception:
                print_exc()
        self.detach()

    def _post(self, sce, _):
        if self._post_cb:
            try:
                self._post_cb(sce)
            except Exception:
                print_exc()

    def _write(self, sce, _):
        if self._write_cb:
            try:
                self._write_cb(sce)
            except Exception:
                print_exc()
        self.detach()


def _get_objects_bounding_box(objects: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    all_coords: list[Vector] = []
    for obj in objects:
        for corner in obj.bound_box:
            all_coords.append(obj.matrix_world @ Vector(corner))

    if not all_coords:
        raise ValueError("Selected objects have no bounding box data")

    bb_min = Vector(
        (
            min(c.x for c in all_coords),
            min(c.y for c in all_coords),
            min(c.z for c in all_coords),
        )
    )
    bb_max = Vector(
        (
            max(c.x for c in all_coords),
            max(c.y for c in all_coords),
            max(c.z for c in all_coords),
        )
    )
    return bb_min, bb_max


# 六视图视角定义
#   w_axis / h_axis: 投影平面对应的世界坐标轴索引 (0=X, 1=Y, 2=Z)
#   depth_axis: 深度方向的世界坐标轴索引
#
# 约定与 Blender Numpad 视角一致:
#   Front  (Numpad 1):       从 -Y 看向 +Y → euler (π/2, 0, π)
#   Back   (Ctrl+Numpad 1):  从 +Y 看向 -Y → euler (π/2, 0, 0)
#   Right  (Numpad 3):       从 +X 看向 -X → euler (π/2, 0, π/2)
#   Left   (Ctrl+Numpad 3):  从 -X 看向 +X → euler (π/2, 0, -π/2)
#   Top    (Numpad 7):       从 +Z 看向 -Z → euler (0, 0, 0)
#   Bottom (Ctrl+Numpad 7):  从 -Z 看向 +Z → euler (π, 0, 0)
SIX_VIEW_SPECS = [
    {  # 正视图 (Front): 相机在 -Y 侧, 看向 +Y → 投影到 XZ 平面
        "name": "front",
        "euler": (math.pi / 2, 0, math.pi),
        "w_axis": 0,
        "h_axis": 2,
        "depth_axis": 1,
    },
    {  # 后视图 (Back): 相机在 +Y 侧, 看向 -Y → 投影到 XZ 平面
        "name": "back",
        "euler": (math.pi / 2, 0, 0),
        "w_axis": 0,
        "h_axis": 2,
        "depth_axis": 1,
    },
    {  # 右视图 (Right): 相机在 +X 侧, 看向 -X → 投影到 YZ 平面
        "name": "right",
        "euler": (math.pi / 2, 0, math.pi / 2),
        "w_axis": 1,
        "h_axis": 2,
        "depth_axis": 0,
    },
    {  # 左视图 (Left): 相机在 -X 侧, 看向 +X → 投影到 YZ 平面
        "name": "left",
        "euler": (math.pi / 2, 0, -math.pi / 2),
        "w_axis": 1,
        "h_axis": 2,
        "depth_axis": 0,
    },
    {  # 顶视图 (Top): 相机在 +Z 侧, 看向 -Z → 投影到 XY 平面
        "name": "top",
        "euler": (0, 0, 0),
        "w_axis": 0,
        "h_axis": 1,
        "depth_axis": 2,
    },
    {  # 底视图 (Bottom): 相机在 -Z 侧, 看向 +Z → 投影到 XY 平面
        "name": "bottom",
        "euler": (math.pi, 0, 0),
        "w_axis": 0,
        "h_axis": 1,
        "depth_axis": 2,
    },
]


def _render_six_views(
        context: dict,
        object_names: list[str],
        resolution: int = 1024,
        padding: float = 1.05,
) -> list[str]:
    """对指定物体进行正交六视图渲染(正、后、右、左、顶、底)。

    算法要点:
        1. 计算所有物体联合包围盒 (AABB)
        2. 对每个视角, 取 AABB 在该视角投影平面上的宽度和高度
        3. 以宽高比自适应渲染分辨率, ortho_scale 取较大边使物体铺满画面
        4. 从 euler 角自动推导相机观察方向, 沿反方向偏移放置相机
        5. 渲染完成后删除临时相机, 恢复所有设置

    Args:
        context: Blender 上下文
        object_names: 要渲染的场景物体名称列表
        resolution: 输出图片的最长边像素数(上限 1024)
        padding: 包围盒到画面边缘的留白比例 (>1.0), 例如 1.05 表示 5% 留白

    Returns:
        六张渲染图片的路径列表 [front, back, right, left, top, bottom]
    """
    context = _resolve_render_context(context)
    scene: bpy.types.Scene = context["scene"]
    objects: list[bpy.types.Object] = []
    for name in object_names:
        obj = scene.objects.get(name)
        if obj is None or obj.type != "MESH":
            raise ValueError(f"Selected render object not found: {name}")
        objects.append(obj)
    if not objects:
        raise ValueError("No objects selected for six-view rendering")

    resolution = min(resolution, 1024)

    bb_min, bb_max = _get_objects_bounding_box(objects)
    bb_size = bb_max - bb_min
    bb_center = (bb_min + bb_max) / 2

    max_dim = max(bb_size.x, bb_size.y, bb_size.z)
    if max_dim < 1e-6:
        raise ValueError("Selected objects have zero or near-zero bounding box")

    temp_folder = get_temp_folder(prefix="six_view")
    image_paths: list[str] = []
    created_object_names: list[str] = []
    created_camera_names: list[str] = []

    old_camera_name = scene.camera.name if scene.camera is not None else ""
    old_res_x = scene.render.resolution_x
    old_res_y = scene.render.resolution_y
    old_res_percentage = scene.render.resolution_percentage
    old_engine = scene.render.engine
    old_use_compositing = scene.render.use_compositing
    old_use_sequencer = scene.render.use_sequencer

    primary_error: BaseException | None = None
    try:
        # Reference views must come from the temporary cameras, not a scene's
        # compositor image (possibly missing/magenta) or video sequence.
        scene.render.use_compositing = False
        scene.render.use_sequencer = False
        scene.render.resolution_percentage = 100
        for engine in ["BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "EEVEE"]:
            try:
                scene.render.engine = engine
                break
            except Exception:
                continue

        for spec in SIX_VIEW_SPECS:
            view_name = spec["name"]
            euler_tuple = spec["euler"]
            w_axis = spec["w_axis"]
            h_axis = spec["h_axis"]
            depth_axis = spec["depth_axis"]

            view_width = bb_size[w_axis] * padding
            view_height = bb_size[h_axis] * padding
            view_depth = bb_size[depth_axis]

            if view_width < 1e-6:
                view_width = max_dim * padding
            if view_height < 1e-6:
                view_height = max_dim * padding
            if view_depth < 1e-6:
                view_depth = max_dim

            aspect = view_width / view_height

            if aspect >= 1.0:
                res_x = resolution
                res_y = max(1, round(resolution / aspect))
                ortho_scale = view_width
            else:
                res_x = max(1, round(resolution * aspect))
                res_y = resolution
                ortho_scale = view_height

            scene.render.resolution_x = res_x
            scene.render.resolution_y = res_y

            cam_data = bpy.data.cameras.new(f"_six_view_{view_name}")
            created_camera_names.append(cam_data.name)
            cam_data.type = "ORTHO"
            cam_data.ortho_scale = ortho_scale
            cam_data.sensor_fit = "AUTO"
            cam_data.clip_start = 0.001
            cam_data.clip_end = view_depth * 2 + max_dim * 4

            cam_obj = bpy.data.objects.new(f"_six_view_{view_name}", cam_data)
            created_object_names.append(cam_obj.name)
            scene.collection.objects.link(cam_obj)

            cam_obj.rotation_euler = euler_tuple

            look_dir = -(cam_obj.rotation_euler.to_matrix() @ Vector((0, 0, 1)))
            cam_distance = view_depth / 2 + max_dim * 2
            cam_obj.location = bb_center - look_dir * cam_distance

            scene.camera = cam_obj

            image_path = str(Path(temp_folder) / f"six_view_{view_name}.png")
            with with_scene_render_output_settings(scene, image_path):
                with silent_rendering():
                    with bpy.context.temp_override(**context):
                        bpy.ops.render.render(write_still=True)
            image_paths.append(image_path)
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        cleanup_errors: list[Exception] = []

        def cleanup_step(label: str, callback) -> None:
            try:
                callback()
            except Exception as exc:
                cleanup_errors.append(exc)
                logger.exception("Unable to clean up six-view render %s", label)

        cleanup_step(
            "camera",
            lambda: setattr(
                scene,
                "camera",
                bpy.data.objects.get(old_camera_name) if old_camera_name else None,
            ),
        )
        for object_name in reversed(created_object_names):
            obj = bpy.data.objects.get(object_name)
            if obj is not None:
                cleanup_step(
                    f"object {object_name}",
                    lambda obj=obj: bpy.data.objects.remove(obj, do_unlink=True),
                )
        for camera_name in reversed(created_camera_names):
            camera = bpy.data.cameras.get(camera_name)
            if camera is not None:
                cleanup_step(
                    f"camera data {camera_name}",
                    lambda camera=camera: bpy.data.cameras.remove(camera),
                )
        cleanup_step("resolution X", lambda: setattr(scene.render, "resolution_x", old_res_x))
        cleanup_step("resolution Y", lambda: setattr(scene.render, "resolution_y", old_res_y))
        cleanup_step(
            "resolution percentage",
            lambda: setattr(scene.render, "resolution_percentage", old_res_percentage),
        )
        cleanup_step(
            "compositing",
            lambda: setattr(scene.render, "use_compositing", old_use_compositing),
        )
        cleanup_step(
            "sequencer",
            lambda: setattr(scene.render, "use_sequencer", old_use_sequencer),
        )
        cleanup_step("engine", lambda: setattr(scene.render, "engine", old_engine))
        if cleanup_errors and primary_error is None:
            raise RuntimeError("Unable to restore all six-view render settings") from cleanup_errors[0]

    return image_paths


_PREVIEW_VIEW_EULER = (math.radians(60.0), 0.0, math.radians(45.0))
_PREVIEW_VIEW_PADDING = 1.12
_PREVIEW_VIEW_RESOLUTION = 512


def _preview_camera_framing(
    bb_min: Vector,
    bb_max: Vector,
    euler_tuple: tuple[float, float, float],
    padding: float,
) -> tuple[float, Vector, Vector, float]:
    """Return ortho scale, bbox center, look direction, and depth span."""
    bb_center = (bb_min + bb_max) / 2
    rotation = Euler(euler_tuple, "XYZ").to_matrix()
    cam_right = rotation @ Vector((1.0, 0.0, 0.0))
    cam_up = rotation @ Vector((0.0, 1.0, 0.0))
    look_dir = -(rotation @ Vector((0.0, 0.0, 1.0)))
    corners = [
        Vector((x, y, z))
        for x in (bb_min.x, bb_max.x)
        for y in (bb_min.y, bb_max.y)
        for z in (bb_min.z, bb_max.z)
    ]
    offsets = [corner - bb_center for corner in corners]
    half_w = max((abs(offset.dot(cam_right)) for offset in offsets), default=0.0)
    half_h = max((abs(offset.dot(cam_up)) for offset in offsets), default=0.0)
    depths = [offset.dot(look_dir) for offset in offsets]
    depth = max(depths) - min(depths) if depths else 0.0
    ortho_scale = 2.0 * max(half_w, half_h, 1e-6) * padding
    return ortho_scale, bb_center, look_dir, max(depth, 1e-6)


_PREVIEW_WORLD_HDRI = "city.exr"
# Brighter than the viewport's Material Preview: the small card shows the model without its surroundings.
_PREVIEW_WORLD_STRENGTH = 1.5
_PREVIEW_KEY_ENERGY = 4.0
_PREVIEW_FILL_ENERGY = 2.0


def _preview_world(suffix: str, created_data_names: list[tuple[str, str]]) -> bpy.types.World:
    """A world lit like the viewport's Material Preview, so metals have something bright to reflect."""
    world = bpy.data.worlds.new(f"_bas_thumb_world_{suffix}")
    created_data_names.append(("worlds", world.name))
    world.use_nodes = True
    nodes = world.node_tree.nodes
    background = nodes.get("Background")
    if background is None:
        return world
    hdri_path = Path(bpy.utils.system_resource("DATAFILES", path="studiolights/world")) / _PREVIEW_WORLD_HDRI
    if not hdri_path.is_file():
        background.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1.0)
        return world
    image = bpy.data.images.load(str(hdri_path))
    created_data_names.append(("images", image.name))
    environment = nodes.new("ShaderNodeTexEnvironment")
    environment.image = image
    world.node_tree.links.new(environment.outputs["Color"], background.inputs["Color"])
    background.inputs["Strength"].default_value = _PREVIEW_WORLD_STRENGTH
    return world


def render_object_preview(
    context: dict,
    object_names: list[str],
    output_path: str,
    resolution: int = _PREVIEW_VIEW_RESOLUTION,
) -> str:
    """Render an isolated 3/4 ortho preview of the named mesh objects."""
    context = _resolve_render_context(context)
    scene: bpy.types.Scene = context["scene"]
    objects: list[bpy.types.Object] = []
    for name in object_names:
        obj = scene.objects.get(name)
        if obj is None or obj.type != "MESH":
            raise ValueError(f"Selected render object not found: {name}")
        objects.append(obj)
    if not objects:
        raise ValueError("No objects selected for preview rendering")

    resolution = max(1, min(int(resolution), 1024))
    bb_min, bb_max = _get_objects_bounding_box(objects)
    max_dim = max(bb_max.x - bb_min.x, bb_max.y - bb_min.y, bb_max.z - bb_min.z)
    if max_dim < 1e-6:
        raise ValueError("Selected objects have zero or near-zero bounding box")

    ortho_scale, bb_center, look_dir, view_depth = _preview_camera_framing(
        bb_min,
        bb_max,
        _PREVIEW_VIEW_EULER,
        _PREVIEW_VIEW_PADDING,
    )
    image_path = str(Path(output_path))
    Path(image_path).parent.mkdir(parents=True, exist_ok=True)
    suffix = uuid4().hex[:8]
    created_object_names: list[str] = []
    created_data_names: list[tuple[str, str]] = []

    old_camera_name = scene.camera.name if scene.camera is not None else ""
    old_res_x = scene.render.resolution_x
    old_res_y = scene.render.resolution_y
    old_res_percentage = scene.render.resolution_percentage
    old_engine = scene.render.engine
    old_film_transparent = bool(scene.render.film_transparent)
    old_color_mode = scene.render.image_settings.color_mode
    old_world_name = scene.world.name if scene.world is not None else ""

    primary_error: BaseException | None = None
    try:
        scene.render.resolution_percentage = 100
        scene.render.resolution_x = resolution
        scene.render.resolution_y = resolution
        scene.render.film_transparent = True
        scene.render.image_settings.color_mode = "RGBA"
        for engine in ["BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "EEVEE"]:
            try:
                scene.render.engine = engine
                break
            except Exception:
                continue

        world = _preview_world(suffix, created_data_names)
        scene.world = world

        light_data = bpy.data.lights.new(f"_bas_thumb_key_{suffix}", "SUN")
        created_data_names.append(("lights", light_data.name))
        light_data.energy = _PREVIEW_KEY_ENERGY
        light_data.angle = math.radians(15.0)
        light_obj = bpy.data.objects.new(light_data.name, light_data)
        created_object_names.append(light_obj.name)
        scene.collection.objects.link(light_obj)
        light_obj.rotation_euler = (math.radians(50.0), 0.0, math.radians(40.0))

        # A soft fill from the camera's other side, so the shaded half does not fall into black.
        fill_data = bpy.data.lights.new(f"_bas_thumb_fill_{suffix}", "SUN")
        created_data_names.append(("lights", fill_data.name))
        fill_data.energy = _PREVIEW_FILL_ENERGY
        fill_data.angle = math.radians(60.0)
        fill_obj = bpy.data.objects.new(fill_data.name, fill_data)
        created_object_names.append(fill_obj.name)
        scene.collection.objects.link(fill_obj)
        fill_obj.rotation_euler = (math.radians(65.0), 0.0, math.radians(-50.0))

        cam_data = bpy.data.cameras.new(f"_bas_thumb_cam_{suffix}")
        created_data_names.append(("cameras", cam_data.name))
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = ortho_scale
        cam_data.sensor_fit = "AUTO"
        cam_data.clip_start = 0.001
        cam_data.clip_end = view_depth * 2 + max_dim * 4

        cam_obj = bpy.data.objects.new(cam_data.name, cam_data)
        created_object_names.append(cam_obj.name)
        scene.collection.objects.link(cam_obj)
        cam_obj.rotation_euler = _PREVIEW_VIEW_EULER
        cam_distance = view_depth / 2 + max_dim * 2
        cam_obj.location = bb_center - look_dir * cam_distance
        scene.camera = cam_obj

        with with_scene_render_output_settings(scene, image_path):
            with silent_rendering():
                with bpy.context.temp_override(**context):
                    bpy.ops.render.render(write_still=True)
        if not check_image_valid(image_path):
            raise RuntimeError("Preview render did not produce a valid image")
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        cleanup_errors: list[Exception] = []

        def cleanup_step(label: str, callback) -> None:
            try:
                callback()
            except Exception as exc:
                cleanup_errors.append(exc)
                logger.exception("Unable to clean up object preview render %s", label)

        cleanup_step(
            "camera",
            lambda: setattr(
                scene,
                "camera",
                bpy.data.objects.get(old_camera_name) if old_camera_name else None,
            ),
        )
        cleanup_step(
            "world",
            lambda: setattr(
                scene,
                "world",
                bpy.data.worlds.get(old_world_name) if old_world_name else None,
            ),
        )
        for object_name in reversed(created_object_names):
            obj = bpy.data.objects.get(object_name)
            if obj is not None:
                cleanup_step(
                    f"object {object_name}",
                    lambda obj=obj: bpy.data.objects.remove(obj, do_unlink=True),
                )
        for collection_name, data_name in reversed(created_data_names):
            collection = getattr(bpy.data, collection_name, None)
            data = collection.get(data_name) if collection is not None else None
            if data is not None:
                cleanup_step(
                    f"{collection_name} {data_name}",
                    lambda data=data, collection=collection: collection.remove(data),
                )
        cleanup_step("resolution X", lambda: setattr(scene.render, "resolution_x", old_res_x))
        cleanup_step("resolution Y", lambda: setattr(scene.render, "resolution_y", old_res_y))
        cleanup_step(
            "resolution percentage",
            lambda: setattr(scene.render, "resolution_percentage", old_res_percentage),
        )
        cleanup_step("engine", lambda: setattr(scene.render, "engine", old_engine))
        cleanup_step(
            "film transparent",
            lambda: setattr(scene.render, "film_transparent", old_film_transparent),
        )
        cleanup_step(
            "color mode",
            lambda: setattr(scene.render.image_settings, "color_mode", old_color_mode),
        )
        if cleanup_errors and primary_error is None:
            raise RuntimeError("Unable to restore all preview render settings") from cleanup_errors[0]

    return image_path


class RenderType(str, Enum):
    """渲染类型"""
    NO = "No"
    CAMERA_RENDER = "CameraRender"
    CAMERA_DEPTH = "CameraDepth"
    FAST_RENDER = "FastRender"
    WHITE_MODEL = "WhiteModel"


def display_frame_range_for_asset(
    asset: object,
    scene: object | None = None,
    *,
    use_active_scene: bool = True,
) -> tuple[int, int]:
    """Return the inclusive range shown for a virtual source.

    Time-mode sources keep seconds as their durable value.  When a live scene
    is available, resolve those seconds against its current FPS so labels and
    render configuration stay in sync after the scene settings change.  The
    stored bounds remain the fallback for background/pure-data callers.
    """

    if scene is None and use_active_scene:
        scene = getattr(bpy.context, "scene", None)

    start = int(getattr(asset, "frame_start", 0) or 0)
    end = int(getattr(asset, "frame_end", 0) or 0)
    if normalize_frame_range_mode(getattr(asset, "frame_range_mode", "")) == FRAME_RANGE_MODE_TIME:
        render = getattr(scene, "render", None)
        if render is not None:
            start, end = frame_range_from_duration(
                start,
                getattr(asset, "duration_seconds", 0.0),
                getattr(render, "fps", 1.0),
                getattr(render, "fps_base", 1.0),
            )
    start, end = sorted((start, end))
    if end - start + 1 > FRAME_RANGE_MAX_FRAMES:
        end = start + FRAME_RANGE_MAX_FRAMES - 1
    return start, end


def _validate_frame_range_output(output_path: str, *, remove_oversized: bool) -> int:
    output = Path(output_path)
    if not output.is_file():
        raise RuntimeError("Frame-range render did not produce a valid MP4")
    size = output.stat().st_size
    if size <= 0:
        raise RuntimeError("Frame-range render did not produce a valid MP4")
    if size <= FRAME_RANGE_MAX_FILE_BYTES:
        return size

    if remove_oversized:
        try:
            output.unlink(missing_ok=True)
        except OSError:
            logger.exception("Unable to remove oversized frame-range render")
    raise RuntimeError("Frame-range render exceeds the 200 MB upload limit")


_FRAME_RANGE_RENDER_SESSIONS: dict[str, "_FrameRangeRenderSession"] = {}


def _set_scene_frame_range(scene: bpy.types.Scene, frame_start: int, frame_end: int) -> None:
    """Assign an inclusive range without RNA clamping either bound prematurely."""
    scene.frame_start = min(int(frame_start), int(scene.frame_start))
    scene.frame_end = max(int(frame_end), int(scene.frame_end))
    scene.frame_start = int(frame_start)
    scene.frame_end = int(frame_end)


def _resolve_scene_frame_range(
    context: dict[str, object],
    frame_start: object,
    frame_end: object,
    frame_range_mode: object,
    duration_seconds: object,
) -> tuple[int, int]:
    resolved = _resolve_render_context(context)
    render = resolved["scene"].render
    return resolve_frame_range_bounds(
        frame_start,
        frame_end,
        mode=frame_range_mode,
        duration_seconds=duration_seconds,
        fps=render.fps,
        fps_base=render.fps_base,
    )


class _FrameRangeRenderSession:
    """Main-thread owner for one asynchronous Blender animation render."""

    def __init__(
        self,
        session_id: str,
        itype: RenderType,
        context: dict[str, object],
        output_path: str,
        frame_start: int,
        frame_end: int,
        camera_name: str,
        resolution: str,
        completed: Event,
        result_errors: list[Exception],
        blocking: bool,
        render_owner_token: object,
    ):
        self.session_id = session_id
        self.itype = RenderType(itype)
        self.context = context
        self.scene: bpy.types.Scene = context["scene"]
        self.output_path = output_path
        self.frame_start = frame_start
        self.frame_end = frame_end
        self.camera_name = str(camera_name or "")
        self.resolution = normalize_frame_range_resolution(resolution)
        self.completed = completed
        self.result_errors = result_errors
        self.blocking = blocking
        self.render_owner_token = render_owner_token
        self._restore_actions: list[object] = []
        self._handlers_attached = False
        self._preview_poll_callback = self._poll_preview_render
        self._preview_poll_attempts = 0
        self._preview_poll_running = False
        self._finished = False
        self._pending_error: Exception | None = None
        self._cancel_signal_sent = False

    def _remember_attr(self, owner: object, name: str) -> None:
        value = getattr(owner, name)
        self._restore_actions.append(
            lambda owner=owner, name=name, value=value: setattr(owner, name, value)
        )

    def _configure_camera_and_resolution(self) -> None:
        scene = self.scene
        camera = scene.objects.get(self.camera_name) if self.camera_name else scene.camera
        if camera is None or getattr(camera, "type", "") != "CAMERA":
            if self.camera_name:
                raise ValueError(f"Selected camera not found: {self.camera_name}")
            raise ValueError("Scene Camera Not Found, Please add a camera and try again")

        render = scene.render
        width, height = frame_range_output_dimensions(
            render.resolution_x,
            render.resolution_y,
            render.resolution_percentage,
            self.resolution,
        )
        old_camera_name = scene.camera.name if scene.camera is not None else ""
        self._restore_actions.append(
            lambda scene=scene, name=old_camera_name: setattr(
                scene,
                "camera",
                bpy.data.objects.get(name) if name else None,
            )
        )
        self._remember_attr(render, "resolution_x")
        self._remember_attr(render, "resolution_y")
        self._remember_attr(render, "resolution_percentage")
        scene.camera = camera
        render.resolution_x = width
        render.resolution_y = height
        render.resolution_percentage = 100

    def _configure_output(self) -> None:
        scene = self.scene
        render = scene.render
        image_settings = render.image_settings

        self._remember_attr(render, "filepath")
        self._remember_attr(render, "use_file_extension")
        old_frame = int(scene.frame_current)
        self._restore_actions.append(
            lambda scene=scene, old_frame=old_frame: scene.frame_set(old_frame)
        )
        old_frame_start = int(scene.frame_start)
        old_frame_end = int(scene.frame_end)
        self._restore_actions.append(
            lambda scene=scene, start=old_frame_start, end=old_frame_end: _set_scene_frame_range(
                scene,
                start,
                end,
            )
        )
        self._remember_attr(scene, "frame_step")
        ffmpeg = render.ffmpeg
        ffmpeg_values = (
            ("format", "MPEG4"),
            ("codec", "H264"),
            ("constant_rate_factor", "MEDIUM"),
            ("ffmpeg_preset", "GOOD"),
            ("audio_codec", "NONE"),
        )
        old_ffmpeg = {
            name: getattr(ffmpeg, name)
            for name, _value in ffmpeg_values
            if hasattr(ffmpeg, name)
        }

        def restore_ffmpeg():
            for name, _value in ffmpeg_values:
                if name in old_ffmpeg:
                    try:
                        setattr(ffmpeg, name, old_ffmpeg[name])
                    except (TypeError, ValueError):
                        # Blender 4.2 can expose an empty legacy enum value
                        # after factory startup. It cannot be written back;
                        # leave the valid value selected by the render session.
                        logger.warning(
                            "Unable to restore invalid FFmpeg enum %s=%r",
                            name,
                            old_ffmpeg[name],
                        )

        # Restore FFmpeg properties only after the original output mode is
        # active; changing media/file formats can coerce codec values.
        self._restore_actions.append(restore_ffmpeg)
        self._remember_attr(image_settings, "color_depth")
        self._remember_attr(image_settings, "color_mode")
        self._remember_attr(image_settings, "file_format")
        if hasattr(image_settings, "media_type"):
            # The restore stack runs in reverse. Blender 5.x changes the valid
            # file-format enum with media_type, so restore media_type first.
            self._remember_attr(image_settings, "media_type")

        render.filepath = self.output_path
        render.use_file_extension = True
        _set_scene_frame_range(scene, self.frame_start, self.frame_end)
        scene.frame_step = 1
        scene.frame_set(self.frame_start)
        if hasattr(image_settings, "media_type"):
            image_settings.media_type = "VIDEO"
        image_settings.file_format = "FFMPEG"

        for name, value in ffmpeg_values:
            if name not in old_ffmpeg:
                continue
            setattr(ffmpeg, name, value)

        view = bpy.context.preferences.view
        if hasattr(view, "render_display_type"):
            self._remember_attr(view, "render_display_type")
            view.render_display_type = "NONE"

    def _configure_depth(self) -> None:
        view_layer = self.context.get("view_layer") or bpy.context.view_layer
        restore = _configure_depth_render(self.scene, view_layer=view_layer)
        self._restore_actions.append(restore)

    def _configure_preview(self) -> None:
        scene = self.scene
        self._remember_attr(scene.render, "engine")
        try:
            scene.render.engine = "BLENDER_WORKBENCH"
        except TypeError:
            pass

    def _configure_white_model(self) -> None:
        restore = _configure_white_model_render(self.scene)
        self._restore_actions.append(restore)

    def _attach_handlers(self) -> None:
        if self._handlers_attached:
            return
        bpy.app.handlers.render_complete.append(self._on_complete)
        bpy.app.handlers.render_cancel.append(self._on_cancel)
        self._handlers_attached = True

    def _detach_handlers(self) -> None:
        if not self._handlers_attached:
            return
        self._handlers_attached = False
        for handlers, callback in (
            (bpy.app.handlers.render_complete, self._on_complete),
            (bpy.app.handlers.render_cancel, self._on_cancel),
        ):
            while callback in handlers:
                handlers.remove(callback)

    def _attach_preview_poll(self) -> None:
        if not bpy.app.timers.is_registered(self._preview_poll_callback):
            bpy.app.timers.register(self._preview_poll_callback, first_interval=0.05)

    def _detach_preview_poll(self) -> None:
        if self._preview_poll_running:
            return
        if bpy.app.timers.is_registered(self._preview_poll_callback):
            bpy.app.timers.unregister(self._preview_poll_callback)

    def _is_render_job_running(self) -> bool:
        if bpy.app.is_job_running("RENDER") or bpy.app.is_job_running("RENDER_PREVIEW"):
            return True
        if self.itype != RenderType.FAST_RENDER:
            return False
        window = self.context.get("window")
        for operator in getattr(window, "modal_operators", ()):
            try:
                identifier = str(getattr(operator, "bl_idname", ""))
                if not identifier:
                    identifier = str(operator.bl_rna.identifier)
            except (AttributeError, ReferenceError):
                continue
            if identifier in {"RENDER_OT_opengl", "render.opengl"}:
                return True
        return False

    def _poll_preview_render(self) -> float | None:
        self._preview_poll_running = True
        try:
            if self._finished:
                return None
            if self._is_render_job_running():
                self._preview_poll_attempts = 0
                return 0.05

            output = Path(self.output_path)
            if output.is_file() and output.stat().st_size > 0:
                self._on_complete()
                return None

            self._preview_poll_attempts += 1
            if self._preview_poll_attempts < 20:
                return 0.05
            self._finish(RuntimeError("Preview frame-range render did not produce a valid MP4"))
            return None
        except Exception as exc:
            self._finish(exc)
            return None
        finally:
            self._preview_poll_running = False

    def _restore_state(self) -> None:
        errors: list[Exception] = []
        actions = tuple(reversed(self._restore_actions))
        self._restore_actions.clear()
        for restore in actions:
            try:
                restore()
            except Exception as exc:
                errors.append(exc)
                logger.exception("Unable to restore frame-range render state")
        if errors:
            raise RuntimeError("Unable to restore all frame-range render settings") from errors[0]

    def _finish(self, error: Exception | None = None) -> None:
        if self._finished:
            return
        self._finished = True
        primary_error = error
        try:
            self._detach_handlers()
        except Exception as exc:
            logger.exception("Unable to detach frame-range render handlers")
            primary_error = primary_error or exc
        try:
            self._detach_preview_poll()
        except Exception as exc:
            logger.exception("Unable to detach frame-range preview poll")
            primary_error = primary_error or exc
        try:
            self._restore_state()
        except Exception as exc:
            primary_error = primary_error or exc
        finally:
            if _FRAME_RANGE_RENDER_SESSIONS.get(self.session_id) is self:
                _FRAME_RANGE_RENDER_SESSIONS.pop(self.session_id, None)
            BlenderRenderHelper.end_rendering(self.render_owner_token)
            if primary_error is not None:
                self.result_errors.append(primary_error)
            self.completed.set()

    def _on_complete(self, *_args) -> None:
        error = self._pending_error
        if error is None:
            try:
                _validate_frame_range_output(self.output_path, remove_oversized=True)
            except Exception as exc:
                error = exc
        self._finish(error)

    def _on_cancel(self, *_args) -> None:
        self._finish(self._pending_error or RuntimeError("Render Canceled"))

    def request_abort(self, error: Exception) -> None:
        """Retain render state until Blender reports a real render termination."""
        if self._finished:
            return
        if self._pending_error is None:
            self._pending_error = error
        if not self._is_render_job_running():
            self._finish(self._pending_error)
            return
        if not self._cancel_signal_sent:
            self._cancel_signal_sent = True
            BlenderRenderHelper._cancel_blender_render(self.context)

    def start(self) -> None:
        try:
            self._configure_camera_and_resolution()
            check_scene_camera_with_exception(self.scene)
            self._configure_output()
            if self.itype == RenderType.CAMERA_DEPTH:
                self._configure_depth()
            elif self.itype == RenderType.FAST_RENDER:
                self._configure_preview()
            elif self.itype == RenderType.WHITE_MODEL:
                self._configure_white_model()
            elif self.itype != RenderType.CAMERA_RENDER:
                raise ValueError(f"Unknown input image type: {self.itype}")

            self._attach_handlers()
            execution_context = "EXEC_DEFAULT" if self.blocking else "INVOKE_DEFAULT"
            with bpy.context.temp_override(**self.context):
                if self.itype == RenderType.FAST_RENDER:
                    result = bpy.ops.render.opengl(
                        execution_context,
                        animation=True,
                        view_context=False,
                    )
                else:
                    result = bpy.ops.render.render(execution_context, animation=True)
            if not ({"RUNNING_MODAL", "FINISHED"} & set(result)):
                raise RuntimeError(f"Unable to start frame-range render: {result}")
            if self.itype == RenderType.FAST_RENDER and "RUNNING_MODAL" in result and not self._finished:
                # Viewport animation renders do not emit render_complete on all
                # supported Blender versions, so observe the native render job.
                self._attach_preview_poll()
            if "FINISHED" in result and not self.completed.is_set():
                self._on_complete()
        except Exception as exc:
            self._finish(exc)
            raise


def _start_frame_range_render(
    session_id: str,
    itype: RenderType,
    context: dict[str, object],
    output_path: str,
    frame_start: int,
    frame_end: int,
    camera_name: str,
    resolution: str,
    completed: Event,
    result_errors: list[Exception],
    blocking: bool,
    render_owner_token: object,
) -> None:
    context = _resolve_render_context(context)
    session = _FrameRangeRenderSession(
        session_id,
        itype,
        context,
        output_path,
        frame_start,
        frame_end,
        camera_name,
        resolution,
        completed,
        result_errors,
        blocking,
        render_owner_token,
    )
    _FRAME_RANGE_RENDER_SESSIONS[session_id] = session
    session.start()


def _abort_frame_range_render(session_id: str, error: Exception) -> None:
    session = _FRAME_RANGE_RENDER_SESSIONS.get(session_id)
    if session is not None:
        session.request_abort(error)


class BlenderRenderHelper:
    """
    渲染辅助工具
    负责根据 itype 渲染 Blender 场景，返回渲染结果路径。
    """

    IS_RENDERING = False
    IS_RENDERING_LOCK = Lock()
    RENDER_OWNER_TOKEN: object | None = None
    RENDER_TIMEOUT_SECONDS = 10 * 60
    WAIT_FOR_OTHER_RENDER_SECONDS = 10 * 60

    @classmethod
    def set_is_rendering(cls, value: bool):
        with cls.IS_RENDERING_LOCK:
            cls.IS_RENDERING = value
            cls.RENDER_OWNER_TOKEN = object() if value else None

    @classmethod
    def get_is_rendering(cls) -> bool:
        with cls.IS_RENDERING_LOCK:
            return cls.IS_RENDERING

    @classmethod
    def try_begin_rendering(
        cls,
        blender_is_rendering: bool,
        owner_token: object,
    ) -> bool:
        """Atomically claim the add-on render slot after checking Blender state."""
        with cls.IS_RENDERING_LOCK:
            if blender_is_rendering or cls.IS_RENDERING:
                return False
            cls.IS_RENDERING = True
            cls.RENDER_OWNER_TOKEN = owner_token
            return True

    @classmethod
    def end_rendering(cls, owner_token: object) -> bool:
        """Release only the slot claimed by this render invocation."""
        with cls.IS_RENDERING_LOCK:
            if cls.RENDER_OWNER_TOKEN is not owner_token:
                return False
            cls.IS_RENDERING = False
            cls.RENDER_OWNER_TOKEN = None
            return True

    def __init__(self):
        self.is_rendering = False
        self.render_cancel = False
        self.rendering_time_start = 0

    def cancel(self):
        self.render_cancel = True

    @staticmethod
    def _cancel_blender_render(context: dict[str, object] | None = None) -> bool:
        resolved = (
            _resolve_render_context(context)
            if context and _is_render_context_snapshot(context)
            else (context or {})
        )
        window = resolved.get("window") or getattr(bpy.context, "window", None)
        event_simulate = getattr(window, "event_simulate", None)
        if not callable(event_simulate):
            logger.warning("Unable to request Blender render cancellation: owner window unavailable")
            return False
        try:
            event_simulate(type="ESC", value="PRESS")
            return True
        except Exception:
            logger.exception("Unable to cancel Blender render")
            return False

    def render(
        self,
        itype: RenderType,
        context: dict[str, object],
        frame: int | None = None,
        *,
        viewport: bool = False,
    ) -> str:
        """根据类型渲染场景

        Args:
            itype: 输入图像类型
                - CameraRender: 从相机渲染
                - CameraDepth: 从相机深度渲染
                - FastRender: 快速渲染
                - NoInput: 不渲染，返回空字符串
            frame: 可选帧号，若指定则在渲染前切换到该帧，渲染后恢复
            viewport: FastRender 时使用当前视口视角而非场景相机

        Returns:
            渲染结果的文件路径，如果不需要渲染则返回空字符串

        Raises:
            ValueError: 场景没有相机
            RuntimeError: 渲染失败
        """
        itype = RenderType(itype)
        if itype == RenderType.NO:
            return ""
        context = _normalize_render_context(context)

        # 帧切换(通过 Timer.wait_run 调度到主线程执行，确保线程安全)
        old_frame: int | None = None
        if frame is not None:
            def _get_frame():
                scene = _resolve_render_context(context)["scene"]
                return scene.frame_current
            old_frame = Timer.wait_run(_get_frame)()
            if old_frame != frame:
                def _set_frame(f: int):
                    scene = _resolve_render_context(context)["scene"]
                    scene.frame_set(f)
                Timer.wait_run(_set_frame)(frame)
            else:
                old_frame = None  # 无需恢复

        try:
            return self._render_impl(itype, context, viewport=viewport)
        finally:
            # 恢复帧
            if old_frame is not None:
                def _restore_frame(f: int):
                    scene = _resolve_render_context(context)["scene"]
                    scene.frame_set(f)
                Timer.wait_run(_restore_frame)(old_frame)

    def _render_impl(self, itype: RenderType, context: dict[str, object], *, viewport: bool = False) -> str:
        """实际执行渲染的内部方法"""
        # 创建临时文件
        temp_folder = Timer.wait_run(get_temp_folder)(prefix="generate")
        temp_image_path = tempfile.NamedTemporaryFile(suffix=".png", prefix="Render", delete=False, dir=temp_folder)
        image_path = temp_image_path.name
        temp_image_path.close()
        render_owner_token = object()

        try:
            self._wait_for_rendering(render_owner_token)
            if itype == RenderType.CAMERA_RENDER:
                self._render_camera(image_path, context)
            elif itype == RenderType.CAMERA_DEPTH:
                self._render_depth(image_path, context)
            elif itype == RenderType.FAST_RENDER:
                self._render_opengl_viewport(image_path, context, from_camera=not viewport)
            elif itype == RenderType.WHITE_MODEL:
                self._render_white_model(image_path, context)
            else:
                raise ValueError(f"Unknown input image type: {itype}")
        except Exception:
            try:
                Path(image_path).unlink(missing_ok=True)
            except OSError:
                logger.exception("Unable to remove failed still render")
            raise
        finally:
            BlenderRenderHelper.end_rendering(render_owner_token)

        return image_path

    def render_frame_range(
        self,
        itype: RenderType,
        context: dict[str, object],
        frame_start: int,
        frame_end: int,
        *,
        camera_name: str = "",
        resolution: str = FRAME_RANGE_DEFAULT_RESOLUTION,
        frame_range_mode: str = FRAME_RANGE_MODE_FRAMES,
        duration_seconds: float = 0.0,
    ) -> str:
        """Render an inclusive Blender frame range directly to H.264 MP4."""
        itype = RenderType(itype)
        if itype == RenderType.NO:
            return ""
        context = _normalize_render_context(context)
        Timer.wait_run(_resolve_render_context)(context)
        resolution = normalize_frame_range_resolution(resolution)
        temp_folder = Timer.wait_run(get_temp_folder)(prefix="generate")
        output_path = str(Path(temp_folder) / f"Render-{uuid4().hex}.mp4")
        render_owner_token = object()

        self._wait_for_rendering(render_owner_token)
        try:
            # Resolve time-mode seconds only after the shared render slot is
            # available.  A scene can stay editable while this request waits,
            # so this is the closest main-thread point to native animation
            # startup and uses the FPS that will actually render the MP4.
            frame_start, frame_end = Timer.wait_run(_resolve_scene_frame_range)(
                context,
                frame_start,
                frame_end,
                frame_range_mode,
                duration_seconds,
            )
            frame_start, frame_end = validate_frame_range_bounds(frame_start, frame_end)
            self._run_frame_range_render_job(
                itype,
                context,
                output_path,
                frame_start,
                frame_end,
                camera_name,
                resolution,
                render_owner_token,
            )
        except Exception:
            try:
                Path(output_path).unlink(missing_ok=True)
            except OSError:
                logger.exception("Unable to remove failed frame-range render")
            raise
        finally:
            BlenderRenderHelper.end_rendering(render_owner_token)
        return output_path

    def render_three_views(self, context: dict, object_names: list[str] = None, resolution: int = 1024) -> list[
        str]:
        """渲染选中物体的六视图(正、后、右、左、顶、底)。

        Args:
            object_names: 要渲染的物体名称列表，若为 None 则使用当前选中物体
            resolution: 输出图片最长边像素数(上限 1024)

        Returns:
            六张渲染图片路径 [front, back, right, left, top, bottom]
        """
        context = _normalize_render_context(context)
        if object_names is None:
            object_names = Timer.wait_run(
                lambda: [
                    obj.name
                    for obj in bpy.context.selected_objects
                    if obj.type == "MESH"
                ]
            )()
        if not object_names:
            raise ValueError("No objects selected for six-view rendering")

        render_owner_token = object()
        self._wait_for_rendering(render_owner_token)
        try:
            # 六视图为 6 次完整 EEVEE 渲染, 默认 30s 的 wait_run 超时不够用
            res = Timer.wait_run(_render_six_views, timeout=None)(context, object_names, resolution)
        finally:
            BlenderRenderHelper.end_rendering(render_owner_token)
        return res

    def _wait_for_rendering(self, owner_token: object):
        """等待渲染完成"""
        deadline = time.monotonic() + self.WAIT_FOR_OTHER_RENDER_SECONDS
        logged_wait = False
        while True:
            blender_is_rendering = Timer.wait_run(
                lambda: bpy.app.is_job_running("RENDER")
            )()
            if BlenderRenderHelper.try_begin_rendering(
                blender_is_rendering,
                owner_token,
            ):
                return
            if not logged_wait:
                logged_wait = True
                logger.info("Other rendering is running, waiting for completion")
            if self.render_cancel:
                self.render_cancel = False
                raise RuntimeError("Render Canceled")
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for another Blender render")
            time.sleep(0.1)

    def _run_render_job(self, output_path: str, context: dict[str, object], render_func, label: str) -> None:
        completed = Event()
        result_error: list[Exception] = []
        abort_error: Exception | None = None
        cancel_signal_sent = False
        self.is_rendering = True
        self.rendering_time_start = time.time()

        def on_finished(error: Exception | None) -> None:
            if error is not None:
                result_error.append(error)
            elif not check_image_valid(output_path):
                result_error.append(
                    RuntimeError(f"{label} did not produce a valid image")
                )
            completed.set()

        def start_render() -> None:
            resolved = _resolve_render_context(context)
            scene: bpy.types.Scene = resolved["scene"]
            with bpy.context.temp_override(**resolved):
                render_func(scene, output_path, on_finished=on_finished)

        blocking = current_thread() is main_thread() and bpy.app.background
        try:
            Timer.wait_run(start_render, timeout=None)()

            deadline = time.monotonic() + self.RENDER_TIMEOUT_SECONDS
            while not completed.wait(timeout=0.1):
                if self.render_cancel and abort_error is None:
                    abort_error = RuntimeError("Render Canceled")
                elif time.monotonic() >= deadline and abort_error is None:
                    abort_error = TimeoutError(f"{label} timed out")
                    logger.warning(
                        "%s exceeded its timeout; waiting for Blender to finish before releasing render state",
                        label,
                    )
                if abort_error is not None and not cancel_signal_sent:
                    cancel_signal_sent = True
                    Timer.put((self._cancel_blender_render, context))
        finally:
            self.is_rendering = False
            self.render_cancel = False

        if abort_error is not None:
            raise abort_error
        if result_error:
            raise result_error[0]
        logger.info(f"{label} completed")

    def _run_frame_range_render_job(
        self,
        itype: RenderType,
        context: dict[str, object],
        output_path: str,
        frame_start: int,
        frame_end: int,
        camera_name: str,
        resolution: str,
        render_owner_token: object,
    ) -> None:
        session_id = uuid4().hex
        completed = Event()
        result_errors: list[Exception] = []
        self.is_rendering = True
        self.rendering_time_start = time.time()
        abort_error: Exception | None = None
        blocking = current_thread() is main_thread() and bpy.app.background

        try:
            Timer.wait_run(_start_frame_range_render, timeout=None)(
                session_id,
                itype,
                context,
                output_path,
                frame_start,
                frame_end,
                camera_name,
                resolution,
                completed,
                result_errors,
                blocking,
                render_owner_token,
            )

            # EXEC_DEFAULT blocks Blender's only thread in background mode, so
            # an in-process deadline cannot observe or interrupt that render.
            # The session still validates and propagates its result below.
            if not blocking:
                deadline = time.monotonic() + self.RENDER_TIMEOUT_SECONDS
                while not completed.wait(timeout=0.1):
                    now = time.monotonic()
                    if self.render_cancel and abort_error is None:
                        abort_error = RuntimeError("Render Canceled")
                        Timer.put((_abort_frame_range_render, session_id, abort_error))
                    elif now >= deadline and abort_error is None:
                        abort_error = TimeoutError("Frame-range render timed out")
                        logger.warning(
                            "Frame-range render exceeded its timeout; waiting for Blender to finish "
                            "before restoring scene state"
                        )
                        Timer.put((_abort_frame_range_render, session_id, abort_error))
        finally:
            if not completed.is_set():
                try:
                    Timer.wait_run(_abort_frame_range_render, timeout=None)(
                        session_id,
                        abort_error or RuntimeError("Frame-range render stopped"),
                    )
                except Exception:
                    logger.exception("Unable to finalize frame-range render session")
            self.is_rendering = bool(_FRAME_RANGE_RENDER_SESSIONS)
            self.render_cancel = False

        if abort_error is not None and not result_errors:
            result_errors.append(abort_error)
        if result_errors:
            raise result_errors[0]
        _validate_frame_range_output(output_path, remove_oversized=True)
        logger.info(
            "Frame-range render completed (%s, frames %d-%d): %s",
            itype,
            frame_start,
            frame_end,
            output_path,
        )

    def _render_camera(self, output_path: str, context: dict):
        """渲染相机视图"""
        self._run_render_job(output_path, context, render_scene_to_png, "Render")

    def _render_depth(self, output_path: str, context: dict):
        """渲染深度图"""
        self._run_render_job(output_path, context, render_scene_depth_to_png, "Depth render")

    def _render_white_model(self, output_path: str, context: dict):
        self._run_render_job(
            output_path,
            context,
            render_scene_white_model_to_png,
            "White-model render",
        )

    def _render_opengl_viewport(self, output_path: str, context: dict, *, from_camera: bool):
        """渲染 OpenGL 视图"""
        self.is_rendering = True
        try:
            Timer.wait_run(render_scene_viewport_opengl_to_png, timeout=None)(
                context,
                output_path,
                from_camera=from_camera,
            )
        finally:
            self.is_rendering = False
        # 检查是否取消
        if self.render_cancel:
            self.render_cancel = False
            raise RuntimeError("Render Canceled")

    def get_rendering_time(self) -> float:
        """获取渲染耗时"""
        if self.rendering_time_start == 0:
            return 0
        return time.time() - self.rendering_time_start


@bpy.app.handlers.persistent
def reset_render_status(_, __):
    BlenderRenderHelper.set_is_rendering(False)


def register():
    BlenderRenderHelper.set_is_rendering(False)
    if reset_render_status not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(reset_render_status)


def unregister():
    if _FRAME_RANGE_RENDER_SESSIONS:
        for session in tuple(_FRAME_RANGE_RENDER_SESSIONS.values()):
            session.request_abort(RuntimeError("Add-on unregistered during frame-range render"))
    if not _FRAME_RANGE_RENDER_SESSIONS:
        BlenderRenderHelper.set_is_rendering(False)
    while reset_render_status in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(reset_render_status)

# if __name__ == "__main__":
#     render_agent = RenderAgent()
#
#
#     def on_complete(sce):
#         print("on_complete", sce)
#
#
#     def on_post(sce):
#         print("on_post", sce)
#
#
#     def on_write(sce):
#         print("Render Finished")
#
#
#     def on_cancel(sce):
#         print("Render Cancel")
#
#
#     bpy.app.handlers.render_cancel.append(on_cancel)
#     bpy.app.handlers.render_complete.append(on_complete)
#     bpy.app.handlers.render_post.append(on_post)
#     bpy.app.handlers.render_write.append(on_write)
#
#     render_agent.on_complete(on_complete)
#     render_agent.on_post(on_post)
#     render_agent.on_write(on_write)
#     render_agent.on_cancel(on_write)
#
#     render_agent.attach()
#     bpy.context.scene.render.engine = "CYCLES"
#     output = Path(tempfile.gettempdir()).joinpath(
#         "BlenderAIStudio", "output", "test.png"
#     )
#     bpy.context.scene.render.filepath = output.as_posix()
#     bpy.ops.render.render("INVOKE_DEFAULT", write_still=True)
#     # render_agent.detach()
