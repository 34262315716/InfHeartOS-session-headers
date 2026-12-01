from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from ..image_tools.registry import ImageToolRegistry

if TYPE_CHECKING:
    from ..account import Account
    from ..tasks import UniversalModelTask
    from .base import StudioHistoryItem


SubmitApiAction = Callable[[str, "Account", str], object]


def register_post_process_task(
    post_process: str,
    item: "StudioHistoryItem",
    task: "UniversalModelTask",
    account: "Account",
    submit_api_action: SubmitApiAction,
) -> None:
    action = ImageToolRegistry.get_post_process_action(post_process)
    if not action:
        raise ValueError(f"Unknown post process: {post_process}")

    def on_completed(_):
        image_path = item.get_output_file_image()
        if image_path:
            submit_api_action(image_path, account, action)

    task.register_callback("completed", on_completed)
