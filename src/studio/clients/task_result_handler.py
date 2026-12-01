from __future__ import annotations

import time
from pathlib import Path
from traceback import print_exc
from typing import Any

from .history import StudioHistory
from .history.model_cover import schedule_material_result_cover
from .progress_estimator import TaskProgressEstimator
from ..account import Account
from ..account.session_scope import SessionScope
from ..audio.sound_manager import SoundManager
from ..core.task_spec import PRIVATE_PARAM_KEYS
from ..core.utils import load_into_blender, save_mime_typed_datas_to_temp_files
from ...color_grade._session_utils import refresh_and_replace_images_by_source
from ...utils.image_processor import ImageProcessor
from ..image_edit.result import replace_image_file
from ..tasks import Task, TaskResult
from ..inbox.milestones import record_saved_generation
from ...logger import logger


def save_result_files(parsed_data: list[tuple[str, str | bytes]]):
    return save_mime_typed_datas_to_temp_files(parsed_data)


def update_history_item_on_complete(
    history: StudioHistory,
    task_id: str,
    response_data: list,
    outputs,
    metadata: dict[str, Any],
) -> None:
    scope_data = metadata.get("session_scope")
    scope = SessionScope.from_dict(scope_data) if isinstance(scope_data, dict) else None
    item = history.find_by_task_id(task_id, scope)
    if not item:
        return
    # Raw media bytes are persisted to files below; keeping them in history
    # makes memory usage grow linearly with every generation.
    item.result = []
    item.outputs = outputs
    # 记录任务实际提交的参数(渲染源已解析为真实文件路径), 供再生成直接复用
    resolved = metadata.get("params") or {}
    item.resolved_params = {k: v for k, v in resolved.items() if k not in PRIVATE_PARAM_KEYS}
    item.model = metadata.get("model_name", item.model)
    item.timestamp = time.time()
    item.status = item.STATUS_SUCCESS
    item.finished_at = time.time()
    history.update_item(item)
    schedule_material_result_cover(item)

    if item.started_at > 0:
        elapsed_time = item.finished_at - item.started_at
        TaskProgressEstimator.record_task_completion(item.model, elapsed_time)

    logger.info(f"任务完成: {task_id}")
    SoundManager.get_instance().play_message("message_generatesuccess")


def _replace_original_image_if_requested(
    metadata: dict[str, Any],
    outputs: list[tuple[str, str]],
) -> None:
    """Publish the first image result over its submitted source when opted in."""
    params = metadata.get("params")
    if not isinstance(params, dict) or params.get("__replace_original") is not True:
        return
    source = params.get("main_image")
    if not isinstance(source, str) or not source:
        logger.warning("Original-image edit requested without a source image")
        return
    output = next((path for mime, path in outputs if mime.startswith("image/")), "")
    if not output or Path(output).resolve() == Path(source).resolve():
        return
    try:
        source_path = Path(source)
        replace_image_file(
            source_path.as_posix(),
            output,
            convert_format=ImageProcessor.convert_format,
        )
        # Existing Blender image datablocks keep their source path, so reload
        # them after the file replacement instead of leaving stale pixels in
        # already-open image editors.
        refresh_and_replace_images_by_source(source, source)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        logger.warning("Cannot replace the original image with the edit result: %s", error)


def handle_completed_task(event_data, history: StudioHistory) -> None:
    task: Task = event_data["task"]
    result: TaskResult = event_data["result"]
    parsed_data: list[tuple[str, str | bytes]] = result.data
    metadata: dict[str, Any] = result.metadata
    try:
        outputs = save_result_files(parsed_data)
        _replace_original_image_if_requested(metadata, outputs)
        update_history_item_on_complete(history, task.task_id, parsed_data, outputs, metadata)
        record_saved_generation(task.task_id, outputs)
        load_into_blender(outputs)
        result.data = None
    except Exception:
        logger.exception("处理任务结果时发生错误")
        print_exc()

    Account.get_instance().fetch_credits()
