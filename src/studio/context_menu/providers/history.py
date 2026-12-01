"""HistoryItemMenuProvider：历史项上下文菜单提供者。

重构自 studio/history/context_menu.py，保留所有现有逻辑，改为继承 MenuProvider。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from shutil import copyfile
from traceback import print_exc
from typing import TYPE_CHECKING

import bpy
from .base import MenuProvider
from ..core import MenuItem
from ...clients.history.history import GenerationType, StudioHistory, StudioHistoryItem
from ...core.asset_list import MediaType
from ...core.image_asset import ImageAsset
from ...assets.bindings import expand_atomic_reference_tokens
from ...clients.submission_params import prompt_reference_tokens_from_spec
from ...descriptors.base import PropertyType
from ...image_tools import ImageToolRegistry, ToolState
from ...image_tools.apply_to_world_environment_tool import APPLY_TO_WORLD_TOOL_NAME
from ...core.retexture_request import RETEXTURE_ACTION
from ...image_tools.image_asset_resolver import resolve_image_asset_path_async
from ...image_edit.entry_points import open_history_document
from ...ops import FileCallbackRegistry
from .pricing_hints import generate_model_hint, menu_pricing_ctx, regenerate_hint
from ....i18n import _T
from ....logger import logger
from ....timer import Timer
from ....utils.image_processor import ImageProcessor
from ...component.generation_placeholder_view import place_for_tasks

if TYPE_CHECKING:
    from ...studio import AIStudio


def _defer_off_draw(callback):
    """Run *callback* after ImGui draw and after ``Timer.run``.

    History menu clicks fire inside the View3D draw callback. ``wm.window_new``
    and sequencer writes are refused there. ``Timer.run`` is still the wrong
    stack for starting a modal operator; Image Edit waits one extra
    ``bpy.app.timers`` tick, then INVOKE.
    """

    def _from_timer():
        def _deferred():
            try:
                callback()
            except Exception:
                logger.exception("Deferred history menu action failed")
                print_exc()
            return None

        try:
            bpy.app.timers.register(_deferred, first_interval=0)
        except Exception:
            _deferred()

    Timer.put(_from_timer)


def _run_after_studio_draw(app: "AIStudio", callback):
    """Run *callback(context)* after the ImGui draw callback returns.

    Prefer the Studio modal TIMER (it has ``context.window``). Fall back to
    ``Timer.put`` only when the running App has no scheduler.
    """

    def wrapped(context=None):
        try:
            callback(context)
        except Exception:
            logger.exception("History video action failed")
            print_exc()

    schedule = getattr(app, "schedule_action", None)
    if callable(schedule):
        schedule(wrapped)
        return
    Timer.put(lambda: wrapped(None))


def _studio_host(app: "AIStudio"):
    return _context_member(getattr(app, "context", None), "window")


def _operator_accepted(result) -> bool:
    return bool(result) and ("FINISHED" in result or "RUNNING_MODAL" in result)


# ---------------------------------------------------------------------------
# 颜色常量
# ---------------------------------------------------------------------------

_COLOR_BASIC = (67 / 255, 207 / 255, 124 / 255, 1.0)
_COLOR_TASK = (212 / 255, 48 / 255, 48 / 255, 1.0)
_COLOR_TOOL = (42 / 255, 130 / 255, 228 / 255, 1.0)


@dataclass(frozen=True, slots=True)
class HistoryImageResult:
    """One image of a multi-result record, the right-click target of the detail grid."""

    item: StudioHistoryItem
    path: str
    index: int


HistoryMenuTarget = StudioHistoryItem | HistoryImageResult


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def _target_item(target: HistoryMenuTarget) -> StudioHistoryItem:
    return target.item if isinstance(target, HistoryImageResult) else target


def _target_image(target: HistoryMenuTarget) -> str:
    """The image an action works on: the chosen result, else the record's cover."""
    if isinstance(target, HistoryImageResult):
        return target.path
    return target.get_output_file_image()


def _image_slot(item: StudioHistoryItem, image_path: str) -> str:
    """Image editor slot of one result; multi-result records keep one document per file."""
    return Path(image_path).name if len(item.get_output_files_image()) > 1 else ""


def _writeback_task_id(item: StudioHistoryItem, image_path: str) -> str:
    """Write-back tools replace the record's cover, so only the cover may hand them its task."""
    return (item.task_id or "") if image_path == item.get_output_file_image() else ""


def edit_image_with_meta_and_context(file_path, meta, app: "AIStudio", context=None):
    """Open Image Edit (AI) off the Timer.run stack, without wrapping a modal.

    Starting ``open_image_in_new_window`` inside ``temp_override(**bpy.context.copy())``
    is the Blender "context internal state bug": the override pops while the
    operator is still ``RUNNING_MODAL``. That fails intermittently with no
    console output. Color grading already defers one extra timer tick and
    invokes without override; this matches that.
    """
    fp = file_path
    payload = meta or ""

    def _deferred():
        try:
            result = bpy.ops.bas.open_image_in_new_window(
                "INVOKE_DEFAULT",
                image_path=fp,
                data=payload,
            )
            if not result or (
                "FINISHED" not in result and "RUNNING_MODAL" not in result
            ):
                logger.error("open_image_in_new_window returned %s", result)
                app.push_error_message(_T("Image not found and could not be edited. It may have been deleted or moved."))
        except Exception as e:
            logger.error(f"编辑图片失败: {e}")
            print_exc()
            app.push_error_message(_T("Image not found and could not be edited. It may have been deleted or moved."))
        return None

    try:
        bpy.app.timers.register(_deferred, first_interval=0)
    except Exception as e:
        logger.error(f"编辑图片失败: {e}")
        print_exc()
        app.push_error_message(_T("Image not found and could not be edited. It may have been deleted or moved."))


def image_color_grade(file_path, task_id, app: "AIStudio"):
    """从队列/Timer 回调里不要对会 modal_handler_add 的操作符包 temp_override：
    execute 返回 RUNNING_MODAL 后退出 with 会触发 Blender「context internal state bug」。
    再推迟一帧执行，避免在 Timer.run 栈里直接挂模态。"""
    fp = file_path

    def _deferred():
        try:
            bpy.ops.bas.color_grade_modal("EXEC_DEFAULT", filepath=fp, task_id=task_id)
        except Exception as e:
            logger.error(f"调色失败: {e}")
            print_exc()
            app.push_error_message(_T("Image not found and could not be edited. It may have been deleted or moved."))
        return None

    try:
        bpy.app.timers.register(_deferred, first_interval=0)
    except Exception as e:
        logger.error(f"调色失败: {e}")
        print_exc()
        app.push_error_message(_T("Image not found and could not be edited. It may have been deleted or moved."))


def copy_image(file_path, app):
    try:
        res = bpy.ops.bas.copy_image_to_clipboard_by_path(image_path=file_path)
        if "FINISHED" in res:
            app.push_success_message(_T("Image copied to clipboard"))
        else:
            app.push_error_message(_T("Copy to clipboard failed"))
    except Exception as e:
        logger.error(f"复制图片失败: {e}")
        print_exc()
        app.push_error_message(_T("Copy to clipboard failed"))


def copy_media_file(file_path, app):
    try:
        res = bpy.ops.bas.copy_media_file_to_clipboard(file_path=file_path)
        if "FINISHED" in res:
            app.push_success_message(_T("File copied to clipboard"))
        else:
            app.push_error_message(_T("Copy to clipboard failed"))
    except Exception as e:
        logger.error(f"复制文件失败: {e}")
        print_exc()
        app.push_error_message(_T("Copy to clipboard failed"))


def _exec_edit_in_image_editor(target: HistoryMenuTarget, app: "AIStudio"):
    """在图像编辑器中打开图片。"""
    img = _target_image(target)
    if img and Path(img).exists():
        meta = _target_item(target).stringify()
        Timer.put((edit_image_with_meta_and_context, img, meta, app))
    else:
        app.push_error_message(_T("Image not found and could not be edited. It may have been deleted or moved."))


def _exec_open_image_document(target: HistoryMenuTarget, app: "AIStudio"):
    item = _target_item(target)
    image_path = _target_image(target)
    if image_path and Path(image_path).is_file():
        open_history_document(image_path, item.task_id, app, slot_id=_image_slot(item, image_path))
    else:
        app.push_error_message(_T("Image not found and could not be edited. It may have been deleted or moved."))


def _exec_slice_image(target: HistoryMenuTarget, app: "AIStudio") -> None:
    item = _target_item(target)
    image_path = _target_image(target)
    if image_path and Path(image_path).is_file():
        open_history_document(image_path, item.task_id, app, start_slicing=True,
                              slot_id=_image_slot(item, image_path))
    else:
        app.push_error_message(_T("Image not found and could not be edited. It may have been deleted or moved."))


def _exec_color_grading_image_editor(target: HistoryMenuTarget, app: "AIStudio"):
    """调色"""
    img = _target_image(target)
    if img and Path(img).exists():
        Timer.put((image_color_grade, img, _writeback_task_id(_target_item(target), img), app))
    else:
        app.push_error_message(_T("Image not found and could not be edited. It may have been deleted or moved."))


def _exec_copy_image(target: HistoryMenuTarget, app: "AIStudio"):
    img = _target_image(target)
    if img and Path(img).exists():
        Timer.put((copy_image, img, app))
    else:
        app.push_error_message(_T("Image not found and could not be copied. It may have been deleted or moved."))


def _exec_copy_media_file(item: StudioHistoryItem, app: "AIStudio"):
    """以文件形式复制主输出(视频/音频/模型等), 粘贴到聊天软件等即为文件附件。"""
    path = (item.get_output_typed_origin_data() or "").strip()
    if path and Path(path).exists():
        Timer.put((copy_media_file, path, app))
    else:
        app.push_error_message(_T("Output file is missing or has been moved"))


def _get_existing_history_video_path(item: StudioHistoryItem, app: "AIStudio") -> str | None:
    video_path = (item.get_output_file_video() or item.get_output_typed_origin_data() or "").strip()
    if video_path and Path(video_path).exists():
        return video_path
    logger.error("History video path missing or not on disk: %r", video_path)
    _defer_off_draw(lambda: app.push_error_message(_T("Video path not found")))
    return None


def _select_video_generation_panel(app: "AIStudio") -> bool:
    available_models = app.get_video_available_models()
    if not available_models:
        app.push_error_message(_T("No video generation model available"))
        return False

    app.select_video_panel()
    current_model = app.client.current_model_name or app.session.active_client
    if current_model not in available_models:
        current_model = available_models[0]
    app.clear_active_category()
    app.select_active_client(current_model)
    return True


def _media_widget_accepts(widget, media_type: MediaType) -> bool:
    try:
        return media_type in tuple(MediaType(item) for item in widget.accepted_media_types)
    except Exception:
        raw_accept = widget.widget_def.get("accept") or [MediaType.IMAGE, MediaType.VIDEO, MediaType.AUDIO]
        accepted = []
        for item in raw_accept:
            try:
                accepted.append(MediaType(item))
            except ValueError:
                continue
        return media_type in accepted


def _find_video_reference_widget(app: "AIStudio"):
    wrapper = app.client_wrapper
    widgets = []
    try:
        widgets = list(wrapper._iter_current_widgets())
    except Exception:
        widgets = []

    candidates = [
        widget
        for widget in widgets
        if widget.ptype == PropertyType.MEDIA_LIST and _media_widget_accepts(widget, MediaType.VIDEO)
    ]
    if not candidates:
        return None
    for widget in candidates:
        if widget.is_visible():
            return widget
    return candidates[0]


def _find_video_image_reference_widget(app: "AIStudio"):
    wrapper = app.client_wrapper
    widgets = []
    try:
        widgets = list(wrapper._iter_current_widgets())
    except Exception:
        widgets = []

    candidates = []
    for widget in widgets:
        if widget.ptype == PropertyType.IMAGE_LIST:
            candidates.append(widget)
        elif widget.ptype == PropertyType.MEDIA_LIST and _media_widget_accepts(
            widget, MediaType.IMAGE
        ):
            candidates.append(widget)
    if not candidates:
        return None
    for widget in candidates:
        if widget.is_visible():
            return widget
    return candidates[0]


def _copy_prompt_if_empty(app: "AIStudio", prompt: str) -> None:
    if not prompt:
        return
    try:
        current = app.client.get_value("prompt") or ""
    except Exception:
        return
    if str(current).strip():
        return
    try:
        app.client.set_value("prompt", prompt)
    except Exception as exc:
        logger.warning("设置视频提示词失败: %s", exc)


def _apply_generate_video_from_image(
    image_path: str,
    app: "AIStudio",
    prompt: str = "",
) -> None:
    """把图片放进当前视频模型的参考槽并回填提示词；只准备面板，不提交生成。"""
    if not _select_video_generation_panel(app):
        return

    widget = _find_video_image_reference_widget(app)
    if widget is None:
        app.push_error_message(_T("Current video model has no image reference list"))
        return

    if not widget.is_visible():
        _satisfy_widget_visibility(widget, app)

    references = widget.value
    if references is None:
        app.push_error_message(_T("Current video model has no image reference list"))
        return
    added = False
    if image_path not in references:
        limit = widget.widget_def.get("limit")
        type_limits = widget.widget_def.get("type_limits")
        if not references.can_add(
            MediaType.IMAGE,
            limit=limit,
            type_limits=type_limits,
        ):
            app.push_error_message(_T("Image reference limit reached"))
            return
        if widget.ptype == PropertyType.MEDIA_LIST:
            references.add(image_path, media_type=MediaType.IMAGE)
        else:
            references.add(image_path)
        added = True
        persist = getattr(app.client, "persist_state", None)
        if callable(persist):
            persist()

    _copy_prompt_if_empty(app, prompt)
    if added:
        app.push_success_message(_T("Image sent as video reference"))
    else:
        app.push_warning_message(_T("Image already in video reference"))


def _satisfy_widget_visibility(widget, app: "AIStudio") -> None:
    visible_when = widget.visible_when or {}
    for key, expected in visible_when.items():
        value = expected[0] if isinstance(expected, list) else expected
        try:
            app.client.set_value(key, value)
        except Exception as exc:
            logger.warning(f"设置视频参考可见条件失败: {key}={value}, {exc}")


def _exec_send_video_to_reference(item: StudioHistoryItem, app: "AIStudio"):
    video_path = _get_existing_history_video_path(item, app)
    if not video_path:
        return
    logger.info("History menu: Send to Video Reference %s", video_path)
    _run_after_studio_draw(
        app,
        lambda _context: _apply_send_video_to_reference(video_path, app),
    )


def _apply_send_video_to_reference(video_path: str, app: "AIStudio"):
    logger.info("Sending history video to reference: %s", video_path)
    try:
        if not _select_video_generation_panel(app):
            return

        widget = _find_video_reference_widget(app)
        if widget is None:
            app.push_error_message(_T("Current video model has no video reference list"))
            return

        if not widget.is_visible():
            _satisfy_widget_visibility(widget, app)

        references = widget.value
        if video_path in references:
            app.push_warning_message(_T("Video already in video reference"))
            return

        limit = widget.widget_def.get("limit")
        type_limits = widget.widget_def.get("type_limits")
        if not references.can_add(MediaType.VIDEO, limit=limit, type_limits=type_limits):
            app.push_error_message(_T("Video reference limit reached"))
            return

        references.add(video_path, media_type=MediaType.VIDEO)
        persist = getattr(app.client, "persist_state", None)
        if callable(persist):
            persist()
        app.push_success_message(_T("Video sent to video reference"))
    except Exception as exc:
        logger.error("发送视频到参考失败: %s", exc)
        print_exc()
        app.push_error_message(_T("Current video model has no video reference list"))


def _history_scene(app: "AIStudio"):
    scene = getattr(bpy.context, "scene", None)
    if scene is not None:
        return scene
    return getattr(getattr(app, "context", None), "scene", None)


def _exec_send_video_to_track(item: StudioHistoryItem, app: "AIStudio"):
    video_path = _get_existing_history_video_path(item, app)
    if not video_path:
        return
    logger.info("History menu: Send Video to Track %s", video_path)
    app.push_info_message(_T("Sending video to track"))
    _run_after_studio_draw(
        app,
        lambda context: _apply_send_video_to_track(video_path, app, context),
    )


def _apply_send_video_to_track(video_path: str, app: "AIStudio", context=None):
    logger.info("Adding history video to sequencer: %s", video_path)
    try:
        from ....utils.sequencer_tracks import add_video_to_sequencer_track

        scene = getattr(context, "scene", None) if context is not None else None
        scene = scene or _history_scene(app)
        if scene is None:
            app.push_error_message(_T("Unable to add video to track"))
            return
        strip = add_video_to_sequencer_track(scene, video_path)
        if strip is None:
            app.push_error_message(_T("Unable to add video to track"))
            return
        app.push_success_message(_T("Video sent to track"))
    except Exception as exc:
        logger.error("发送视频到轨道失败: %s", exc)
        print_exc()
        app.push_error_message(_T("Unable to add video to track"))


def _context_member(source, key):
    if source is None:
        return None
    try:
        if isinstance(source, dict):
            return source.get(key)
        return getattr(source, key, None)
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        return None


def _captured_operator_override(context) -> dict:
    """Keep only the Window members ``wm.window_new`` actually needs."""
    override = {}
    for key in ("window", "screen", "area", "region", "scene"):
        value = _context_member(context, key)
        if value is not None:
            override[key] = value
    return override


def _snapshot_operator_context(app: "AIStudio") -> dict:
    """Prefer Studio's FakeContext host Window over ``bpy.context.copy()``.

    History menus run inside the View3D draw handler. ``bpy.context.window``
    is often None there, so ``context.copy()`` cannot drive ``wm.window_new``.
    ``app.context`` is the live FakeContext bound to the Studio host Window.
    """
    override = _captured_operator_override(getattr(app, "context", None))
    if _context_member(override, "window") is not None:
        return override
    try:
        copied = bpy.context.copy()
    except Exception:
        copied = None
    copied_override = _captured_operator_override(copied)
    for key, value in copied_override.items():
        override.setdefault(key, value)
    if _context_member(override, "window") is None:
        override.update(_captured_operator_override(bpy.context))
    return override


def _apply_edit_in_video_editor(video_path: str, app: "AIStudio", context=None):
    """Open a dedicated sequencer window, then add the strip.

    Prefer a live host Window from the Studio modal TIMER. Fall back to the
    same INVOKE path Image Edit uses if ``wm.window_new`` still cancels.
    """
    logger.info("Opening video editor for %s", video_path)
    host = _context_member(context, "window") or _studio_host(app)
    try:
        from ....ops.video_editor import open_history_video_editor
        from ....utils.wm_windows import resolve_host_window

        opened = open_history_video_editor(
            video_path,
            host=host or resolve_host_window(),
        )
        if opened:
            app.push_success_message(_T("Video sent to track"))
            return
        logger.error("open_history_video_editor failed for %s", video_path)
    except ImportError:
        pass
    except Exception as exc:
        logger.error("打开视频编辑器失败: %s", exc)
        print_exc()

    try:
        result = bpy.ops.bas.edit_history_in_video_editor(
            "INVOKE_DEFAULT",
            filepath=video_path,
        )
        if _operator_accepted(result):
            app.push_success_message(_T("Video sent to track"))
            return
        logger.error("edit_history_in_video_editor returned %s", result)
    except Exception as exc:
        logger.error("打开视频编辑器失败: %s", exc)
        print_exc()
    app.push_error_message(_T("Unable to open video editor"))


def _exec_edit_in_video_editor(item: StudioHistoryItem, app: "AIStudio"):
    """打开独立序列窗口(SEQUENCER_PREVIEW), 新建序列场景, 再加入历史视频。

    菜单项由 ImGui 的绘制回调同步派发, 而 ``wm.window_new`` 与序列器写入都不能
    在 draw 期执行。成功的 fake 视频在临时目录里有真实 MP4, 失败态 fake 没有
    输出文件。开窗必须用 Studio FakeContext 上的 host Window, 不能只靠
    ``bpy.context.copy()``。
    """
    video_path = _get_existing_history_video_path(item, app)
    if not video_path:
        return
    logger.info("History menu: Edit in Video Editor %s", video_path)
    app.push_info_message(_T("Opening video editor"))
    _run_after_studio_draw(
        app,
        lambda context: _apply_edit_in_video_editor(video_path, app, context),
    )


def _export_path_with_picker(source_path: str, app: "AIStudio", *, filter_glob: str = "*.*", filename_ext: str = ""):
    src = Path(source_path)
    if not src.exists():
        app.push_error_message(_T("File not found. Export failed."))
        return

    def _export_callback(target_path: str):
        try:
            copyfile(str(src), target_path)
            logger.info(f"导出文件到: {target_path}")
        except Exception as e:
            logger.error(f"导出文件失败: {e}")
            print_exc()
            app.push_error_message(_T("File not found. Export failed."))

    callback_id = FileCallbackRegistry.register_callback(_export_callback)
    if not callback_id:
        app.push_error_message(_T("The file picker is busy. Close it and try again."))
        return

    try:
        bpy.ops.bas.file_exporter(
            "INVOKE_DEFAULT",
            callback_id=callback_id,
            filter_glob=filter_glob,
            filename_ext=filename_ext,
            filepath=str(src.with_suffix(filename_ext) if filename_ext else src),
        )
    except Exception as e:
        logger.error(f"打开导出窗口失败: {e}")
        print_exc()
        app.push_error_message(_T("File not found. Export failed."))


def _exec_export_output(target: HistoryMenuTarget, app: "AIStudio"):
    """Export the original media for this type, not its preview image.

    A multi-result record exports every image into one chosen folder.
    """
    if isinstance(target, HistoryImageResult):
        path = target.path
    elif len(target.get_export_paths()) > 1:
        app.history_panel.export_items([target])
        return
    else:
        path = target.get_output_typed_origin_data()
    if path and Path(path).is_file():
        ext = Path(path).suffix
        filter_glob = f"*{ext}" if ext else "*.*"
        _export_path_with_picker(path, app, filter_glob=filter_glob, filename_ext=ext)
    else:
        app.push_error_message(_T("File not found. Export failed."))


def _exec_open_output_folder(target: HistoryMenuTarget, app: "AIStudio"):
    """在文件管理器中打开当前任务主输出文件所在文件夹。"""
    if isinstance(target, HistoryImageResult):
        path_str = target.path
    else:
        path_str = (target.get_output_typed_origin_data() or "").strip()
    if not path_str:
        app.push_warning_message(_T("No output file found"))
        return
    path = Path(path_str)
    try:
        path = path.resolve()
    except OSError:
        pass
    if not path.exists() or not path.is_file():
        app.push_error_message(_T("Output file is missing or has been moved"))
        return
    try:
        from ...studio import open_dir

        open_dir(str(path.parent))
    except Exception as e:
        logger.error(f"打开文件夹失败: {e}")
        print_exc()
        app.push_error_message(_T("Failed to open folder"))


def _open_output_folder_menu_item() -> MenuItem:
    return MenuItem(
        name="open_output_folder",
        display_name="Open Folder",
        icon="common/actions/open_folder",
        category="Basic",
        category_color=_COLOR_BASIC,
        execute=_exec_open_output_folder,
        tooltips=[_T("Open the folder that contains this output")],
    )


def _exec_copy_text(item: StudioHistoryItem, app: "AIStudio"):
    """复制文本输出内容到剪切板。"""
    content = item.get_output_text_content()
    if content:
        bpy.context.window_manager.clipboard = content
        app.push_success_message(_T("Text copied to clipboard"))
    else:
        app.push_warning_message(_T("No text output found"))


def _exec_copy_path(item: StudioHistoryItem, app: "AIStudio"):
    """复制主输出文件的绝对路径到剪切板。"""
    path = (item.get_output_typed_origin_data() or "").strip()
    if path:
        bpy.context.window_manager.clipboard = str(Path(path))
        app.push_success_message(_T("Path copied to clipboard"))
    else:
        app.push_error_message(_T("Output file is missing or has been moved"))


def _exec_open_file(item: StudioHistoryItem, app: "AIStudio"):
    """用系统默认程序打开主输出文件。"""
    path = (item.get_output_typed_origin_data() or "").strip()
    if not path:
        app.push_error_message(_T("Output file is missing or has been moved"))
        return
    from ...studio import open_path

    if not open_path(path):
        app.push_error_message(_T("Output file is missing or has been moved"))


def _exec_generate_model(target: HistoryMenuTarget, app: "AIStudio"):
    """从历史图片生成3D模型（使用服务当前默认模型）。"""
    img_path = _target_image(target)
    if not img_path or not Path(img_path).exists():
        app.push_error_message(_T("Image not found"))
        return

    client = app.client
    account = app.state
    image = ImageAsset(path=img_path, seq=0, name="history_output")

    print("_exec_generate_model", img_path)

    def _on_success(resolved_path: str):
        image_path = ImageProcessor.compress_image_to_tempfile(resolved_path)
        if not image_path:
            Timer.put(lambda: app.push_error_message(_T("Failed to compress image")))
            return
        print("_on_success", image_path)

        def _submit_task():
            item_result, _task = client.add_generate_model_task(image_path, account)
            if not item_result:
                return

        Timer.put(_submit_task)

    def _on_error(msg: str):
        Timer.put(lambda: app.push_error_message(msg))

    resolve_image_asset_path_async(
        image,
        on_success=_on_success,
        on_error=_on_error,
    )


def _history_item_prompt(item: StudioHistoryItem) -> str:
    return expand_atomic_reference_tokens(
        item.get_prompt() or "",
        prompt_reference_tokens_from_spec(item.spec),
    )


def _exec_generate_video(target: HistoryMenuTarget, app: "AIStudio"):
    """把历史图片送到视频生成参考槽，有提示词则提交图生视频。"""
    img_path = _target_image(target)
    if not img_path or not Path(img_path).exists():
        app.push_error_message(_T("Image not found"))
        return
    Timer.put(
        (
            _apply_generate_video_from_image,
            img_path,
            app,
            _history_item_prompt(_target_item(target)),
        )
    )


def _exec_agent_generate_video(target: HistoryMenuTarget, app: "AIStudio"):
    image_path = _target_image(target)
    if not image_path or not Path(image_path).is_file():
        app.push_error_message(_T("Image not found"))
        return
    Timer.put((app.agent_panel.start_video_from_image, image_path, _history_item_prompt(_target_item(target))))


def _apply_render_thumbnail(item: StudioHistoryItem, app: "AIStudio") -> None:
    model_path = item.get_output_file_model()
    if not model_path or not Path(model_path).exists():
        app.push_error_message(_T("Model not found"))
        return

    from ...core.model_thumbnail import ModelImportError
    from ...core.utils import load_into_blender
    from ...clients.history.model_cover import RENDER_BUSY, render_history_model_cover

    try:
        output_path = render_history_model_cover(item)
    except ModelImportError as exc:
        app.push_error_message(exc.format_message(_T))
        return
    except RuntimeError as exc:
        if str(exc) == RENDER_BUSY:
            app.push_error_message(_T("Another render is in progress"))
            return
        logger.exception("渲染模型缩略图失败")
        app.push_error_message(_T("Failed to render thumbnail"))
        return
    except Exception:
        logger.exception("渲染模型缩略图失败")
        app.push_error_message(_T("Failed to render thumbnail"))
        return

    load_into_blender([("image/png", output_path)])
    app.push_success_message(_T("Thumbnail rendered"))


def _exec_render_thumbnail(item: StudioHistoryItem, app: "AIStudio"):
    """导入历史模型并渲染一张封面图，供历史卡片显示。"""
    model_path = item.get_output_file_model()
    if not model_path or not Path(model_path).exists():
        app.push_error_message(_T("Model not found"))
        return
    Timer.put((_apply_render_thumbnail, item, app))


def _exec_copy_task_id(item: StudioHistoryItem, app: "AIStudio"):
    """复制任务ID到剪切板。"""
    bpy.context.window_manager.clipboard = str(item.task_id)
    app.push_success_message(_T("Task ID copied to clipboard"))


def _exec_delete(item: StudioHistoryItem, app: "AIStudio"):
    """从历史记录中删除任务。"""
    StudioHistory.get_instance().remove(item)


def _exec_copy_prompt(target: HistoryMenuTarget, app: "AIStudio"):
    """复制提示词到剪切板。"""
    item = _target_item(target)
    prompt = expand_atomic_reference_tokens(
        item.get_prompt(),
        prompt_reference_tokens_from_spec(item.spec),
    )
    if prompt:
        bpy.context.window_manager.clipboard = prompt
        app.push_success_message(_T("Prompt copied to clipboard"))
    else:
        app.push_warning_message(_T("No prompt found"))


def _exec_set_cover(target: HistoryMenuTarget, app: "AIStudio") -> None:
    if isinstance(target, HistoryImageResult) and target.item.set_cover_image(target.path):
        StudioHistory.get_instance().update_item(target.item)
        app.push_success_message(_T("Cover updated"))


def _exec_regenerate(item: StudioHistoryItem, app: "AIStudio"):
    history = StudioHistory.get_instance()
    before = {record.task_id for record in history.items[:64]}
    if app.client.regenerate_from_history(item, app):
        # With the placeholder switch on, the new task gets a box or a board in the scene like a generate button's.
        place_for_tasks([record for record in history.items[:64] if record.task_id not in before])


def _exec_reuse_parameters(item: StudioHistoryItem, app: "AIStudio"):
    """将历史任务的模型与参数恢复到生成面板, 供编辑后再次生成。"""
    if app.client.restore_history_params(item, app):
        app.push_success_message(_T("History parameters restored"))


def _reuse_parameters_menu_item() -> MenuItem:
    return MenuItem(
        name="reuse_parameters",
        display_name="Restore Task Settings",
        icon="material_symbols/input",
        category="Basic",
        category_color=_COLOR_BASIC,
        execute=_exec_reuse_parameters,
        tooltips=[_T("Restore this task's model and parameters to the generation panel for editing")],
    )


def _menu_item_for_image_tool(tool, bridge_fn, app: "AIStudio", pricing_ctx: dict[str, str]) -> MenuItem:
    is_running = app.get_tool_state(tool) == ToolState.RUNNING
    return MenuItem(
        name=f"tool_{tool.name}",
        display_name=tool.display_name,
        icon=tool.icon,
        category=tool.category,
        category_color=tool.category_color,
        enabled=tool.enabled,
        is_running=is_running,
        execute=bridge_fn(tool),
        tooltips=tool.tooltips(pricing_ctx),
        cost_display=tool.cost_display,
        title=tool.title,
    )


def _bridge_image_tool(tool):
    """将 ImageTool.execute 桥接为 MenuItem.execute 签名。

    从历史项的输出图片构造 ImageAsset，调用 tool 的原始 execute。
    """

    def _exec(target: HistoryMenuTarget, app: "AIStudio"):
        item = _target_item(target)
        img_path = _target_image(target)
        if not img_path:
            app.push_error_message(_T("No image output found"))
            return
        slot = _image_slot(item, img_path)
        if tool.name == "edit_image":
            open_history_document(img_path, item.task_id, app, start_text=True, slot_id=slot)
            return
        if tool.name == "remove_background":
            open_history_document(img_path, item.task_id, app, start_matting=True, slot_id=slot)
            return
        # 透传历史 task_id，供需要回写历史输出路径的工具(如 chroma key)使用；它们回写封面，
        # 所以多结果记录里只有封面带 task_id。
        image = ImageAsset(path=img_path, seq=0, name="history_output", id=_writeback_task_id(item, img_path))
        image_list = app.get_image_list()
        tool.execute(image, 0, image_list, app)

    return _exec


def _make_common_basic_items(item: StudioHistoryItem, *, has_clipboard=True, copy_execute=_exec_copy_image,
                             extra: list[MenuItem] | None = None) -> list[MenuItem]:
    """构造「基本功能」分类的通用菜单项。

    ``copy_execute``: 「复制到剪切板」的行为。图片走位图复制(默认)，
    视频/音频/模型等传 ``_exec_copy_media_file`` 走文件剪切板。
    """
    items: list[MenuItem] = []
    if has_clipboard:
        copy_tip = (_T("Copy the image to the system clipboard") if copy_execute is _exec_copy_image
                    else _T("Copy the file to the system clipboard to paste it as an attachment"))
        items.append(
            MenuItem(
                name="copy_to_clipboard",
                display_name="Copy to Clipboard",
                icon="context_menu/clipboard",
                category="Basic",
                category_color=_COLOR_BASIC,
                execute=copy_execute,
                tooltips=[copy_tip],
            )
        )
    if extra:
        items.extend(extra)
    regenerate = regenerate_hint(item)
    items.extend(
        [
            MenuItem(
                name="regenerate",
                display_name="Regenerate",
                icon="context_menu/regenerate",
                category="Basic",
                category_color=_COLOR_BASIC,
                execute=_exec_regenerate,
                tooltips=regenerate.tooltips,
                cost_display=regenerate.cost_display(),
            ),
            _reuse_parameters_menu_item(),
            MenuItem(
                name="copy_prompt",
                display_name="Copy Prompt",
                icon="context_menu/copy_prompt",
                category="Basic",
                category_color=_COLOR_BASIC,
                execute=_exec_copy_prompt,
                tooltips=[_T("Copy this task's prompt to the clipboard")],
            ),
            MenuItem(
                name="export",
                display_name="Export",
                icon="context_menu/export",
                category="Basic",
                category_color=_COLOR_BASIC,
                execute=_exec_export_output,
                tooltips=[_T("Save the original output file to a chosen location")],
            ),
        ]
    )
    return items


def _make_task_items(*, extra_before: list[MenuItem] | None = None) -> list[MenuItem]:
    """构造「任务」分类的通用菜单项。"""
    items: list[MenuItem] = []
    if extra_before:
        items.extend(extra_before)
    items.extend(
        [
            MenuItem(
                name="copy_task_id",
                display_name="Copy Task ID",
                icon="context_menu/copy_id",
                category="Tasks",
                category_color=_COLOR_TASK,
                execute=_exec_copy_task_id,
                tooltips=[_T("Copy the task ID for support or feedback")],
            ),
            MenuItem(
                name="delete",
                display_name="Delete",
                icon="context_menu/delete",
                category="Tasks",
                category_color=_COLOR_TASK,
                execute=_exec_delete,
                tooltips=[_T("Remove this task from the history list")],
            ),
        ]
    )
    return items


# ---------------------------------------------------------------------------
# 各类型菜单提供者
# ---------------------------------------------------------------------------


_RECORD_ONLY_ITEMS = frozenset({"regenerate", "reuse_parameters", "copy_task_id", "delete"})


class ImageHistoryMenuProvider(MenuProvider):
    """图片类型历史项菜单；``HistoryImageResult`` 得到单张结果的菜单。

    单张结果沿用图片动作(作用于该图)，去掉整条记录的动作，加上「设为封面」。
    """

    def get_menu_items(self, target: HistoryMenuTarget, app: "AIStudio") -> list[MenuItem]:
        items = self._record_items(_target_item(target), app)
        if not isinstance(target, HistoryImageResult):
            return items
        items = [entry for entry in items if entry.name not in _RECORD_ONLY_ITEMS]
        is_cover = target.path == target.item.get_output_file_image()
        items.insert(0, MenuItem(
            name="set_cover",
            display_name="Set as Cover",
            icon="material_symbols/image",
            category="Basic",
            category_color=_COLOR_BASIC,
            enabled=not is_cover,
            execute=_exec_set_cover,
            tooltips=[_T("Show this image on the history card")],
        ))
        return items

    def _record_items(self, item: StudioHistoryItem, app: "AIStudio") -> list[MenuItem]:
        items: list[MenuItem] = []
        pricing_ctx = menu_pricing_ctx(app)
        extra_basic = [
            MenuItem(
                name="slice_image", display_name="Split Image",
                icon="material_symbols/grid_view", category="Basic",
                category_color=_COLOR_BASIC, execute=_exec_slice_image,
                tooltips=[_T("Open the image editor and split this image into tiles")],
            ),
            MenuItem(
                name="open_image_document",
                display_name="Edit Image",
                icon="context_menu/edit",
                category="Basic",
                category_color=_COLOR_BASIC,
                execute=_exec_open_image_document,
                tooltips=[_T("Open this image in the image editor")],
            ),
            MenuItem(
                name="pro_color_grading",
                display_name="Color Grade (Colorista)",
                icon="context_menu/color_palette",
                category="Basic",
                category_color=_COLOR_BASIC,
                execute=_exec_color_grading_image_editor,
                tooltips=[_T("Color grade this image with Colorista")],
            ),
        ]
        apply_tool = ImageToolRegistry.get_tool(APPLY_TO_WORLD_TOOL_NAME)
        if apply_tool:
            extra_basic.append(_menu_item_for_image_tool(apply_tool, _bridge_image_tool, app, pricing_ctx))
        # 基本功能
        items.extend(_make_common_basic_items(item, extra=extra_basic))
        items.append(_open_output_folder_menu_item())
        # 图片工具 — 从 ImageToolRegistry 动态构建，桥接真实 execute
        for tool in ImageToolRegistry.get_tools():
            if tool.name in {APPLY_TO_WORLD_TOOL_NAME, "mask_layer_edit"}:
                continue
            items.append(_menu_item_for_image_tool(tool, _bridge_image_tool, app, pricing_ctx))
        generate_model = generate_model_hint(app)
        # 视觉分析
        items.extend(
            [
                MenuItem(
                    name="generate_video",
                    display_name="Generate Video",
                    icon="context_menu/video",
                    category="Visual Analysis",
                    category_color=_COLOR_TOOL,
                    execute=_exec_generate_video,
                    tooltips=[_T("Send this image to video generation as the reference frame"),
                              _T("Only fills the image and prompt; review and generate manually")],
                ),
                MenuItem(
                    name="agent_generate_video",
                    display_name="Agent Generate Video",
                    icon="generation/genesis",
                    category="Visual Analysis",
                    category_color=_COLOR_TOOL,
                    execute=_exec_agent_generate_video,
                    tooltips=[_T("Let the agent plan and generate a video from this image"),
                              _T("Cost depends on the models the agent uses")],
                ),
                MenuItem(
                    name="generate_model",
                    display_name="Generate Model",
                    icon="context_menu/model",
                    category="Visual Analysis",
                    category_color=_COLOR_TOOL,
                    execute=_exec_generate_model,
                    tooltips=generate_model.tooltips,
                    cost_display=generate_model.cost_display(),
                ),
            ]
        )
        # 任务
        items.extend(_make_task_items())
        return items

    def draw_tools(self, app: "AIStudio") -> None:
        """在 popup 外每帧调用，驱动 ImageTool 的附属弹窗(如 EditTextPanel)。"""
        for tool in ImageToolRegistry.get_tools():
            tool.draw(app)


class VideoHistoryMenuProvider(MenuProvider):
    """视频类型历史项菜单。"""

    def get_menu_items(self, item: StudioHistoryItem, app: "AIStudio") -> list[MenuItem]:
        extra_basic = [
            MenuItem(
                name="edit_in_vse",
                display_name="Edit in Video Editor",
                icon="context_menu/edit",
                category="Basic",
                category_color=_COLOR_BASIC,
                execute=_exec_edit_in_video_editor,
                tooltips=[_T("Open a new video editor window with this video")],
            ),
            MenuItem(
                name="send_to_video_reference",
                display_name="Send to Video Reference",
                icon="context_menu/video",
                category="Basic",
                category_color=_COLOR_BASIC,
                execute=_exec_send_video_to_reference,
                tooltips=[_T("Use this video as a reference in video generation")],
            ),
            MenuItem(
                name="send_video_to_track",
                display_name="Send Video to Track",
                icon="generation/video",
                category="Basic",
                category_color=_COLOR_BASIC,
                execute=_exec_send_video_to_track,
                tooltips=[_T("Add this video to the sequencer track")],
            ),
        ]
        # 视频的「复制到剪切板」走文件剪切板
        items = _make_common_basic_items(item, copy_execute=_exec_copy_media_file, extra=extra_basic)
        items.append(_open_output_folder_menu_item())
        items.extend(_make_task_items())
        return items


class AudioHistoryMenuProvider(MenuProvider):
    """音频类型历史项菜单。"""

    def get_menu_items(self, item: StudioHistoryItem, app: "AIStudio") -> list[MenuItem]:
        # 音频的「复制到剪切板」走文件剪切板
        items = _make_common_basic_items(item, copy_execute=_exec_copy_media_file)
        items.append(_open_output_folder_menu_item())
        items.extend(_make_task_items())
        return items


class SplatHistoryMenuProvider(MenuProvider):
    def get_menu_items(self, item: StudioHistoryItem, app: "AIStudio") -> list[MenuItem]:
        items = [MenuItem(
            name="splat_task_details", display_name="View details", icon="common/status/info",
            category="Basic", category_color=_COLOR_BASIC,
            execute=lambda task, studio: studio.history_panel.show_task_details(task),
        )]
        items.extend(_make_common_basic_items(item, copy_execute=_exec_copy_media_file))
        items.append(_open_output_folder_menu_item())
        items.extend(_make_task_items())
        return items


class ModelHistoryMenuProvider(MenuProvider):
    """3D 模型类型历史项菜单。"""

    def get_menu_items(self, item: StudioHistoryItem, app: "AIStudio") -> list[MenuItem]:
        # 模型的「复制到剪切板」走文件剪切板
        items = _make_common_basic_items(item, copy_execute=_exec_copy_media_file)
        spec = getattr(item, "spec", None)  # Imported media rows may predate generation specs.
        if spec and spec.action == RETEXTURE_ACTION:
            items.append(MenuItem(name="material_workshop", display_name="Review texture result",
                                  icon="generation/material", category="Basic", category_color=_COLOR_BASIC,
                                  execute=lambda record, studio: studio.refinement.open_texture_history(record)))
        items.append(_open_output_folder_menu_item())
        extra_task = [
            MenuItem(
                name="render_thumbnail",
                display_name="Render Thumbnail",
                icon="context_menu/render_thumbnail",
                category="Tasks",
                category_color=_COLOR_TASK,
                execute=_exec_render_thumbnail,
                tooltips=[_T("Render a cover image for this model's history card")],
            ),
        ]
        items.extend(_make_task_items(extra_before=extra_task))
        return items


class TextHistoryMenuProvider(MenuProvider):
    """文本类型历史项菜单。"""

    def get_menu_items(self, item: StudioHistoryItem, app: "AIStudio") -> list[MenuItem]:
        regenerate = regenerate_hint(item)
        items = [
            MenuItem(
                name="copy_text",
                display_name="Copy Text",
                category="Basic",
                category_color=_COLOR_BASIC,
                execute=_exec_copy_text,
                tooltips=[_T("Copy the generated text to the clipboard")],
            ),
            MenuItem(
                name="regenerate",
                display_name="Regenerate",
                category="Basic",
                category_color=_COLOR_BASIC,
                execute=_exec_regenerate,
                tooltips=regenerate.tooltips,
                cost_display=regenerate.cost_display(),
            ),
            _reuse_parameters_menu_item(),
            MenuItem(
                name="copy_prompt",
                display_name="Copy Prompt",
                category="Basic",
                category_color=_COLOR_BASIC,
                execute=_exec_copy_prompt,
                tooltips=[_T("Copy this task's prompt to the clipboard")],
            ),
            _open_output_folder_menu_item(),
        ]
        items.extend(_make_task_items())
        return items


class GenericHistoryMenuProvider(MenuProvider):
    """通用 fallback 历史项菜单。"""

    def get_menu_items(self, item: StudioHistoryItem, app: "AIStudio") -> list[MenuItem]:
        items = [
            MenuItem(
                name="open_file",
                display_name="Open File",
                category="Basic",
                category_color=_COLOR_BASIC,
                execute=_exec_open_file,
                tooltips=[_T("Open the output file with the system default app")],
            ),
            MenuItem(
                name="copy_path",
                display_name="Copy Path",
                category="Basic",
                category_color=_COLOR_BASIC,
                execute=_exec_copy_path,
                tooltips=[_T("Copy the output file path to the clipboard")],
            ),
            _open_output_folder_menu_item(),
        ]
        items.extend(_make_task_items())
        return items


# ---------------------------------------------------------------------------
# 主提供者：根据 GenerationType 分发
# ---------------------------------------------------------------------------


class HistoryItemMenuProvider(MenuProvider):
    """历史项菜单提供者。

    根据 GenerationType 分发到不同的子提供者。
    """

    def __init__(self):
        self._type_providers = {
            GenerationType.IMAGE: ImageHistoryMenuProvider(),
            GenerationType.VIDEO: VideoHistoryMenuProvider(),
            GenerationType.AUDIO: AudioHistoryMenuProvider(),
            GenerationType.MODEL: ModelHistoryMenuProvider(),
            GenerationType.SPLAT: SplatHistoryMenuProvider(),
            GenerationType.TEXT: TextHistoryMenuProvider(),
        }
        self._generic_provider = GenericHistoryMenuProvider()

    def get_menu_items(self, item: HistoryMenuTarget, app: "AIStudio") -> list[MenuItem]:
        """根据历史项类型返回对应的菜单项；单张结果总是图片菜单。"""
        if isinstance(item, HistoryImageResult):
            return self._type_providers[GenerationType.IMAGE].get_menu_items(item, app)
        provider = self._type_providers.get(item.generation_type, self._generic_provider)
        return provider.get_menu_items(item, app)

    def draw_tools(self, app: "AIStudio"):
        """绘制工具附属弹窗(仅 IMAGE 类型需要)。"""
        # 只有 ImageHistoryMenuProvider 需要绘制工具
        image_provider = self._type_providers.get(GenerationType.IMAGE)
        if image_provider:
            image_provider.draw_tools(app)
