"""ImageToolMenuProvider：从 ImageToolRegistry 构建上下文菜单。"""

from __future__ import annotations

from pathlib import Path
from shutil import copyfile
from traceback import print_exc
from typing import TYPE_CHECKING, List, Tuple

import bpy
from .base import MenuProvider
from ..core import MenuItem
from ...core.image_asset import ImageAsset, ImageAssetList
from ...core.pricing import PricingKey
from ...image_tools import ImageToolRegistry, ToolState
from ...image_tools.apply_to_world_environment_tool import APPLY_TO_WORLD_TOOL_NAME
from ...image_tools.image_asset_resolver import resolve_image_asset_path_async
from ...image_edit.entry_points import open_reference_document
from ...ops import FileCallbackRegistry
from .pricing_hints import generate_model_hint
from ....i18n import _T
from ....logger import logger
from ....timer import Timer
from ....utils.image_processor import ImageProcessor

if TYPE_CHECKING:
    from ...studio import AIStudio


# ---------------------------------------------------------------------------
# 颜色常量
# ---------------------------------------------------------------------------

_COLOR_BASIC = (67 / 255, 207 / 255, 124 / 255, 1.0)
_COLOR_TOOL = (42 / 255, 130 / 255, 228 / 255, 1.0)


# ---------------------------------------------------------------------------
# 辅助函数(从 history.py 复用)
# ---------------------------------------------------------------------------


def edit_image_with_meta_and_context(file_path, meta, app: "AIStudio", context=None):
    """Open Image Edit (AI) off the Timer.run stack, without wrapping a modal."""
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


def _exec_generate_video(context: Tuple[ImageAsset, int, ImageAssetList], app: "AIStudio"):
    """把当前参考图送到视频生成参考槽；有提示词则提交图生视频。"""
    image, _, _ = context

    def _on_success(resolved_path: str):
        from .history import _apply_generate_video_from_image

        Timer.put((_apply_generate_video_from_image, resolved_path, app, ""))

    def _on_error(msg: str):
        Timer.put(lambda: app.push_error_message(msg))

    resolve_image_asset_path_async(
        image,
        on_success=_on_success,
        on_error=_on_error,
    )


def _exec_agent_generate_video(context: Tuple[ImageAsset, int, ImageAssetList], app: "AIStudio"):
    image, _, _ = context
    from ...assets.bindings import expand_atomic_reference_tokens
    from ...clients.submission_params import prompt_reference_tokens_from_spec

    spec = app.client.build_task_spec()
    prompt = expand_atomic_reference_tokens(
        str(app.client.get_value("prompt") or ""),
        prompt_reference_tokens_from_spec(spec),
    )

    def _on_success(resolved_path: str):
        Timer.put((app.agent_panel.start_video_from_image, resolved_path, prompt))

    def _on_error(msg: str):
        Timer.put(lambda: app.push_error_message(msg))

    resolve_image_asset_path_async(image, on_success=_on_success, on_error=_on_error)


def _exec_generate_model(context: Tuple[ImageAsset, int, ImageAssetList], app: "AIStudio"):
    """从图片生成3D模型（使用服务当前默认模型）。"""
    image, _, _ = context
    client = app.client
    account = app.state

    def _on_success(resolved_path: str):
        image_path = ImageProcessor.compress_image_to_tempfile(resolved_path)
        if not image_path:
            Timer.put(lambda: app.push_error_message(_T("Failed to compress image")))
            return

        def _submit_task():
            item, _task = client.add_generate_model_task(image_path, account)
            if not item:
                return

        Timer.put(_submit_task)

    def _on_error(msg: str):
        Timer.put(lambda: app.push_error_message(msg))

    resolve_image_asset_path_async(
        image,
        on_success=_on_success,
        on_error=_on_error,
    )


# ---------------------------------------------------------------------------
# ImageAsset 上下文的执行函数
# ---------------------------------------------------------------------------


def _exec_copy_image(context: Tuple[ImageAsset, int, ImageAssetList], app: "AIStudio"):
    """复制图片到剪切板。"""
    image, _, _ = context
    img_path = image.path
    if img_path and Path(img_path).exists():
        Timer.put((copy_image, img_path, app))
    else:
        app.push_error_message(_T("Image not found and could not be copied. It may have been deleted or moved."))


def _exec_edit_in_image_editor(context: Tuple[ImageAsset, int, ImageAssetList], app: "AIStudio"):
    """在图像编辑器中打开图片。"""
    image, _, _ = context
    img_path = image.path
    if img_path and Path(img_path).exists():
        meta = ""  # ImageAsset 没有 meta 信息
        Timer.put((edit_image_with_meta_and_context, img_path, meta, app))
    else:
        app.push_error_message(_T("Image not found and could not be edited. It may have been deleted or moved."))


def _exec_open_image_document(context: Tuple[ImageAsset, int, ImageAssetList], app: "AIStudio"):
    image, _, images = context
    open_reference_document(image, images, app)


def _exec_slice_image(context: Tuple[ImageAsset, int, ImageAssetList], app: "AIStudio") -> None:
    image, _, images = context
    open_reference_document(image, images, app, start_slicing=True)


def _exec_color_grading_image_editor(context: Tuple[ImageAsset, int, ImageAssetList], app: "AIStudio"):
    """专业调色。"""
    image, _, _ = context
    img_path = image.path
    if img_path and Path(img_path).exists():
        task_id = image.id  # 使用 ImageAsset 的 id 作为 task_id
        Timer.put((image_color_grade, img_path, task_id, app))
    else:
        app.push_error_message(_T("Image not found and could not be edited. It may have been deleted or moved."))


def _exec_export_image(context: Tuple[ImageAsset, int, ImageAssetList], app: "AIStudio"):
    """导出图像。"""
    image, _, _ = context
    img_path = image.path
    if img_path and Path(img_path).exists():
        ext = Path(img_path).suffix or ".png"
        filter_glob = f"*{ext}"
        _export_path_with_picker(img_path, app, filter_glob=filter_glob, filename_ext=ext)
    else:
        app.push_error_message(_T("Image not found and could not be exported. It may have been deleted or moved."))


def _exec_open_output_folder(context: Tuple[ImageAsset, int, ImageAssetList], app: "AIStudio"):
    """在文件管理器中打开参考图所在文件夹。"""
    image, _, _ = context
    path_str = (image.path or "").strip()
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


class ImageToolMenuProvider(MenuProvider):
    """从 ImageToolRegistry 构建菜单的提供者。

    将 ImageTool 实例转换为 MenuItem，桥接不同的 execute 签名。
    """

    @staticmethod
    def _menu_item_for_tool(tool, bridge_fn, app: "AIStudio", pricing_ctx: dict) -> MenuItem:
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

    def get_menu_items(self, context: Tuple[ImageAsset, int, ImageAssetList], app: "AIStudio") -> List[MenuItem]:
        """从 ImageToolRegistry 获取工具并转换为菜单项。

        Args:
            context: (image, image_index, images) 元组
            app: AIStudio 实例

        Returns:
            菜单项列表
        """
        items = []
        pricing_ctx = self._get_pricing_ctx(app)

        # 基本功能菜单项
        items.extend(
            [
                MenuItem(
                    name="copy_to_clipboard",
                    display_name="Copy to Clipboard",
                    icon="context_menu/clipboard",
                    category="Basic",
                    category_color=_COLOR_BASIC,
                    execute=_exec_copy_image,
                    tooltips=[_T("Copy the image to the system clipboard")],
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
                    name="slice_image", display_name="Split Image",
                    icon="material_symbols/grid_view", category="Basic",
                    category_color=_COLOR_BASIC, execute=_exec_slice_image,
                    tooltips=[_T("Open the image editor and split this image into tiles")],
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
                MenuItem(
                    name="export",
                    display_name="Export",
                    icon="context_menu/export",
                    category="Basic",
                    category_color=_COLOR_BASIC,
                    execute=_exec_export_image,
                    tooltips=[_T("Save the original output file to a chosen location")],
                ),
                MenuItem(
                    name="open_output_folder",
                    display_name="Open Folder",
                    icon="common/actions/open_folder",
                    category="Basic",
                    category_color=_COLOR_BASIC,
                    execute=_exec_open_output_folder,
                    tooltips=[_T("Open the folder that contains this output")],
                ),
            ]
        )
        apply_tool = ImageToolRegistry.get_tool(APPLY_TO_WORLD_TOOL_NAME)
        if apply_tool:
            items.append(self._menu_item_for_tool(apply_tool, self._bridge_image_tool, app, pricing_ctx))

        # 图片工具菜单项
        for tool in ImageToolRegistry.get_tools():
            if tool.name in {APPLY_TO_WORLD_TOOL_NAME, "mask_layer_edit"}:
                continue
            is_running = app.get_tool_state(tool) == ToolState.RUNNING

            items.append(
                MenuItem(
                    name=f"tool_{tool.name}",
                    display_name=tool.display_name,
                    icon=tool.icon,
                    category=tool.category,
                    category_color=tool.category_color,
                    enabled=tool.enabled,
                    is_running=is_running,
                    execute=self._bridge_image_tool(tool),
                    tooltips=tool.tooltips(pricing_ctx),
                    cost_display=tool.cost_display,
                    title=tool.title,
                )
            )
        generate_model = generate_model_hint(app)
        # 视觉分析菜单项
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

        return items

    def _bridge_image_tool(self, tool):
        """将 ImageTool.execute 桥接为 MenuItem.execute 签名。

        ImageTool.execute 签名: (image, index, images, app)
        MenuItem.execute 签名: (context, app)

        Args:
            tool: ImageTool 实例

        Returns:
            适配后的 execute 函数
        """

        def _exec(context: Tuple[ImageAsset, int, ImageAssetList], app: "AIStudio"):
            image, index, images = context
            tool.execute(image, index, images, app)

        return _exec

    def draw_tools(self, app: "AIStudio"):
        """绘制所有工具的附属弹窗(如 EditTextPanel)。"""
        for tool in ImageToolRegistry.get_tools():
            tool.draw(app)

    def _get_pricing_ctx(self, app: "AIStudio") -> dict:
        """构建定价上下文。"""
        return {
            PricingKey.RESOLUTION: app.get_resolution(),
        }
