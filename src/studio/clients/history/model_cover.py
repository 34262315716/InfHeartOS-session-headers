"""Render a history model result's card cover, as the Render Thumbnail action does."""
from __future__ import annotations

from pathlib import Path

import bpy

from .history import StudioHistory, StudioHistoryItem
from ...core.model_import import ModelImportError
from ...core.model_thumbnail import render_model_file_thumbnail, thumbnail_output_path
from ...core.retexture_request import RETEXTURE_ACTION
from ....logger import logger
from ....timer import Timer
from ....utils.render import capture_render_context

RENDER_BUSY = "Another render is in progress"
_RETRY_SECONDS = 3.0
_MAX_ATTEMPTS = 20
_pending: set[str] = set()


def attach_cover_image(item: StudioHistoryItem, image_path: str) -> None:
    """Make ``image_path`` the card cover, replacing any earlier image outputs."""
    rest = [output for output in item.outputs if not str(output[0]).startswith("image/")]
    item.outputs = [("image/png", str(Path(image_path))), *rest]


def render_history_model_cover(item: StudioHistoryItem) -> str:
    """Render the model output's 3/4 preview beside it and show it first on the card.

    Raises ``ModelImportError`` for an unreadable model and ``RuntimeError`` when rendering fails
    (``RENDER_BUSY`` while another render runs).
    """
    model_path = item.get_output_file_model()
    output_path = thumbnail_output_path(model_path)
    render_model_file_thumbnail(model_path, str(output_path), capture_render_context())
    attach_cover_image(item, str(output_path))
    StudioHistory.get_instance().update_item(item)
    return str(output_path)


def schedule_material_result_cover(item: StudioHistoryItem) -> None:
    """Render a finished texture result's cover once, so the card shows the model as it now looks."""
    if item.spec is None or item.spec.action != RETEXTURE_ACTION or item.task_id in _pending:
        return
    model_path = item.get_output_file_model()
    if not model_path or not Path(model_path).is_file():
        return
    _pending.add(item.task_id)
    Timer.put((_render_material_cover, item, model_path, 1))


def _render_material_cover(item: StudioHistoryItem, model_path: str, attempt: int) -> None:
    if item.status != item.STATUS_SUCCESS or item.get_output_file_model() != model_path:
        _pending.discard(item.task_id)
        return
    try:
        render_history_model_cover(item)
    except RuntimeError as error:
        if str(error) == RENDER_BUSY and attempt < _MAX_ATTEMPTS:
            bpy.app.timers.register(lambda: _retry(item, model_path, attempt + 1), first_interval=_RETRY_SECONDS)
            return
        logger.warning("Cannot render the material result cover for %s: %s", item.task_id, error)
    except (ModelImportError, OSError) as error:
        logger.warning("Cannot render the material result cover for %s: %s", item.task_id, error)
    _pending.discard(item.task_id)


def _retry(item: StudioHistoryItem, model_path: str, attempt: int) -> None:
    _render_material_cover(item, model_path, attempt)
