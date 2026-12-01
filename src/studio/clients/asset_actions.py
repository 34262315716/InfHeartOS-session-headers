from __future__ import annotations

import time
from pathlib import Path

import bpy
from bpy.app.translations import pgettext_iface as _T

from .reference_workflow import capture_reference_input, clear_references, renumber_reference_slot
from .base import StudioClient
from ..core.asset_list import MediaType, SequentialAssetList
from ..core.image_asset import remove_image_ref
from ..core.media_formats import MEDIA_FORMATS
from ..core.midjourney_prompt import STYLE_REFERENCE_IMAGES
from ...logger import logger
from ...timer import Timer
from ...utils import get_temp_folder
from ...utils.clipboard import read_clipboard, save_clipboard_image


def _filter_glob_for_param(meta: dict) -> str:
    accept = meta.get("accept")
    param_type = meta.get("type")
    suffixes: set[str] = set()
    if accept:
        for media_type in accept:
            try:
                media_kind = MediaType(media_type)
            except (TypeError, ValueError):
                continue
            suffixes.update(
                MEDIA_FORMATS.extensions(
                    media_kind,
                    capability="generation_reference",
                )
            )
    elif param_type == "MEDIA_LIST":
        for media_kind in (MediaType.IMAGE, MediaType.VIDEO, MediaType.AUDIO):
            suffixes.update(
                MEDIA_FORMATS.extensions(
                    media_kind,
                    capability="generation_reference",
                )
            )
    else:
        suffixes.update(
            MEDIA_FORMATS.extensions(
                MediaType.IMAGE,
                capability="generation_reference",
            )
        )
    if not suffixes:
        return "*.png;*.jpg;*.jpeg;"
    return ";".join(f"*{suffix}" for suffix in sorted(suffixes)) + ";"


def _invoke_file_importer(client: StudioClient, prop: str, callback_id: str) -> None:
    filter_glob = _filter_glob_for_param(client.get_meta(prop))
    bpy.ops.bas.file_importer("INVOKE_DEFAULT", callback_id=callback_id, filter_glob=filter_glob)


def clamp_client_image_count(client: StudioClient, prop: str):
    config = client.get_meta(prop)
    limit = config.get("limit") or 10
    images = client.get_value(prop)
    if isinstance(images, SequentialAssetList):
        images.clamp(limit)
    else:
        images[:] = images[:limit]


def upload_image(client: StudioClient, prop: str):
    guard = capture_reference_input(client, prop)
    def upload_image_callback(files_path: list[str]):
        if not guard.valid():
            return
        images = client.get_value(prop)
        for file_path in files_path:
            if file_path not in images:
                images.append(file_path)
        clamp_client_image_count(client, prop)
        persist = getattr(client, "persist_state", None)
        if callable(persist):
            persist()

    from ..ops import FileCallbackRegistry

    callback_id = FileCallbackRegistry.register_callback(upload_image_callback)
    if not callback_id:
        client.push_error(_T("The file picker is busy. Close it and try again."))
        return
    _invoke_file_importer(client, prop, callback_id)


def replace_image(client: StudioClient, prop: str, index: int = -1):
    guard = capture_reference_input(client, prop)
    def replace_image_callback(files_path: list[str]):
        if not guard.valid():
            return
        if len(files_path) >= 1:
            file_path = files_path[0]
            images = client.get_value(prop)
            try:
                images.replace(index, file_path)
            except (IndexError, AttributeError):
                images.append(file_path)
            persist = getattr(client, "persist_state", None)
            if callable(persist):
                persist()

    from ..ops import FileCallbackRegistry

    callback_id = FileCallbackRegistry.register_callback(replace_image_callback)
    if not callback_id:
        client.push_error(_T("The file picker is busy. Close it and try again."))
        return
    _invoke_file_importer(client, prop, callback_id)


def delete_image(client: StudioClient, prop: str, index: int) -> None:
    if prop == STYLE_REFERENCE_IMAGES:
        clear_references(client, (prop,))
        return
    images = client.get_value(prop)
    asset = images[index]
    seq = asset.seq
    images.pop(index)
    remove_bindings = getattr(client, "remove_asset_bindings_for_list_asset", None)
    if callable(remove_bindings):
        remove_bindings(getattr(asset, "id", ""))
    # 同步删除 prompt 中对应的图片引用标记
    prompt = client.get_value("prompt")
    if isinstance(prompt, str):
        client.set_value("prompt", remove_image_ref(prompt, seq))
    # 删除后按位置重新编号, 并同步 prompt 中其余图片引用
    renumber_reference_slot(client, prop)
    persist = getattr(client, "persist_state", None)
    if callable(persist):
        persist()


def paste_image(client: StudioClient, prop: str):
    context = bpy.context.copy()
    guard = capture_reference_input(client, prop)

    def append_image(image_path: str) -> None:
        client.get_value(prop).append(image_path)
        clamp_client_image_count(client, prop)
        persist = getattr(client, "persist_state", None)
        if callable(persist):
            persist()

    def paste_image_callback():
        if not guard.valid():
            return
        # The system clipboard is read directly; Blender's own paste needs an
        # Image Editor, so its temporary window (a visible flash) is only the
        # fallback for clipboard formats the direct reader cannot decode.
        clipboard_path = save_clipboard_image(read_clipboard(), get_temp_folder(prefix="paste_image"), prefix="paste_image")
        if clipboard_path:
            append_image(clipboard_path)
            return
        # 直接新建窗口并设为 Image Editor
        bpy.ops.wm.window_new()
        ctx = bpy.context
        wm = ctx.window_manager
        win = wm.windows[-1]
        screen = win.screen
        area = screen.areas[0]
        area.type = "IMAGE_EDITOR"
        space = area.spaces.active
        region = next(
            (r for r in area.regions if r.type == "WINDOW"),
            area.regions[0] if area.regions else None,
        )

        if not region:
            logger.warning("Paste image: no valid Image Editor region")
            client.push_error(_T("Failed to paste the image"))
            return
        old_images = set(bpy.data.images)
        try:
            context["window"] = win
            context["screen"] = screen
            context["area"] = area
            context["region"] = region
            context["space"] = space
            with bpy.context.temp_override(**context):
                result = bpy.ops.image.clipboard_paste()
            if result != {"FINISHED"}:
                logger.warning("Paste image failed: %s", result)
                client.push_error(_T("Failed to paste the image"))
                return
        except Exception as e:
            logger.error(e)
            client.push_error(e)
            return
        finally:
            # 关闭新建的 Image Editor 窗口
            with bpy.context.temp_override(window=win):
                bpy.ops.wm.window_close()
        new_images = set(bpy.data.images) - old_images
        if new_images:
            image_save_path = get_temp_folder(prefix="paste_image")
            image_name = f"paste_image_{time.time()}.png"
            image_path = Path(image_save_path).joinpath(image_name).as_posix()

            image = new_images.pop()
            image.save(filepath=image_path)
            bpy.data.images.remove(image)
            append_image(image_path)

    Timer.put(paste_image_callback)


def dispatch_image_action(client: StudioClient, prop: str, action: str, index: int = -1) -> None:
    handlers = {
        "upload_image": lambda: upload_image(client, prop),
        "replace_image": lambda: replace_image(client, prop, index),
        "delete_image": lambda: delete_image(client, prop, index),
        "paste_image": lambda: paste_image(client, prop),
    }
    handler = handlers.get(action)
    if handler:
        handler()
