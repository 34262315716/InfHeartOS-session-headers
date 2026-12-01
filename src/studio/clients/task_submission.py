from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

from .base import StudioHistoryItem
from .post_process_tasks import register_post_process_task
from .spec_builder import build_spec_from_submission
from ..config.model_registry import ModelConfig
from ..core.task_spec import TaskSpec
from ..core.video_reference_validation import check_video_reference_requirement
from ..core.image_size_validation import check_image_size_requirement
from ..core.tripo_multiview import check_tripo_reference_requirement
from ..providers.validators import ModelValidatorRegistry, ProviderValidationContext
from ..tasks import UniversalModelTask
from ..inbox.milestones import capture_owner, forget_generation_owner, freeze_generation_owner
from ...logger import logger

if TYPE_CHECKING:
    from ..account import Account
    from ..account.task_auth import TaskAuth


@dataclass(frozen=True)
class TaskSubmission:
    """Data needed to create a UniversalModelTask."""

    model_id: str
    auth: "TaskAuth"
    params: dict[str, Any]
    context: dict
    task_id: str = ""
    model_config: ModelConfig | None = None


def create_universal_task(submission: TaskSubmission) -> UniversalModelTask:
    task = UniversalModelTask(
        model_id=submission.model_id,
        auth=submission.auth,
        params=submission.params,
        context=submission.context,
        task_id=submission.task_id,
        model_config=submission.model_config,
    )
    return task


def create_history_item(
    task_id: str,
    model_name: str,
    spec: TaskSpec,
    estimated_cost: int | None = None,
) -> StudioHistoryItem:
    item = StudioHistoryItem()
    item.task_id = task_id
    item.model = model_name
    item.created_at = time.time()
    item.started_at = time.time()
    item.status = StudioHistoryItem.STATUS_PREPARING
    item.spec = spec.copy()
    item.estimated_cost = estimated_cost
    return item


def submit_universal_task(
    model_id: str,
    model_name: str,
    model_config: ModelConfig,
    auth: "TaskAuth",
    params: dict[str, Any],
    context: dict,
    task_manager,
    history,
    register_task_callbacks: Callable[[UniversalModelTask], None],
    completed_callback: Callable[[dict], None],
    spec: TaskSpec | None = None,
    task_id: str = "",
    estimated_cost: int | None = None,
) -> tuple[str, StudioHistoryItem, UniversalModelTask]:
    omit_resolution = (
        model_config.category == "IMAGE_GENERATION" and model_config.get_parameter("resolution") is None
    )
    if omit_resolution and "resolution" in params:
        params = params.copy()
        params.pop("resolution")

    refusal = check_tripo_reference_requirement(model_config, params.get)
    if refusal is not None:
        raise refusal
    refusal = check_image_size_requirement(model_config, params.get)
    if refusal is not None:
        raise refusal
    refusal = check_video_reference_requirement(model_config, params.get)
    if refusal is not None:
        raise refusal
    validation = ProviderValidationContext(
        task_id=task_id,
        auth=auth,
        model_config=model_config,
        params=params,
    )
    for validator_name in model_config.validators or []:
        ModelValidatorRegistry.get(validator_name).validate_before_submit(validation)
    submission = TaskSubmission(
        model_id=model_id,
        auth=auth,
        params=params,
        context=context,
        task_id=task_id,
        model_config=model_config,
    )
    task = create_universal_task(submission)
    register_task_callbacks(task)
    task.register_callback("completed", completed_callback)

    if spec is None:
        # 旁路任务入口(线稿提取/API 动作等)直接以提交参数构造 spec
        spec = build_spec_from_submission(model_name, task.model_id, model_config, params)
        from ..spaces.provenance import source_for_task
        spec.source_locations = source_for_task(spec.params)
    else:
        # A regenerated task uses today's route without changing its source record.
        spec = spec.copy()
        spec.model_id = task.model_id
        spec.channel = model_config.channel
        if omit_resolution:
            spec.params.pop("resolution", None)

    freeze_generation_owner(task.task_id, capture_owner())
    task.register_callback("cancelled", lambda _event: forget_generation_owner(task.task_id))
    try:
        submitted_task_id = task_manager.submit_task(task)
    except Exception:
        forget_generation_owner(task.task_id)
        raise
    item = create_history_item(
        submitted_task_id,
        model_name,
        spec,
        estimated_cost=estimated_cost,
    )
    item.scope = auth.scope
    history.add(item)
    logger.info(f"任务已提交: {submitted_task_id}")
    return submitted_task_id, item, task


def submit_batch_tasks(
    batch_count: int,
    auth: "TaskAuth",
    params: dict[str, Any],
    post_process: str,
    account: "Account",
    submit_one: Callable[["TaskAuth", dict[str, Any]], tuple[StudioHistoryItem, UniversalModelTask]],
    submit_post_process_api_action: Callable[[str, Any, str], object],
    push_error: Callable[[Any], None],
) -> bool:
    try:
        for _ in range(batch_count):
            item, task = submit_one(auth, params)
            if post_process != "None":
                register_post_process_task(post_process, item, task, account, submit_post_process_api_action)
        return True
    except Exception as e:
        logger.exception("提交任务时发生错误")
        push_error(e)
        return False


def cancel_generation_task(task_manager, task_id: str) -> str:
    task_manager.cancel_task(task_id)
    return ""
