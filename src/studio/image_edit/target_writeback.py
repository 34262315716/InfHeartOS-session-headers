"""Write an edited composite back to the history result or reference it was opened from."""
from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from ..clients.history.generation_store import upsert_generation_record
from ..clients.history.history import StudioHistory, StudioHistoryItem
from ..core.asset_list import MediaType
from ..core.image_asset import ImageAssetList
from ..core.media_asset import MediaAssetList
from ..descriptors.base import PropertyType

if TYPE_CHECKING:
    from ..panels.app import AIStudio
    from .document import ImageTarget

# Targets whose owner the editor rewrites in place; Blender targets go through their own review.
OWNER_TARGET_KINDS = ("history_result", "reference")
BLENDER_TARGET_KINDS = ("material_slot", "image_plane")
APPLY_TARGET_KINDS = OWNER_TARGET_KINDS + BLENDER_TARGET_KINDS


def _history_item(task_id: str) -> StudioHistoryItem | None:
    return next((item for item in StudioHistory.get_instance().items if item.task_id == task_id), None)


def _image_slot(item: StudioHistoryItem, slot_id: str) -> int:
    """Index in ``outputs`` of the edited result: the named file of a multi-image task, else the cover."""
    images = [index for index, (mime, _path) in enumerate(item.outputs) if mime.startswith("image/")]
    if slot_id:
        named = next((index for index in images if Path(item.outputs[index][1]).name == slot_id), None)
        if named is not None:
            return named
    return images[0] if images else -1


def _reference_owner(app: AIStudio, asset_id: str) -> tuple[ImageAssetList | MediaAssetList, int] | None:
    """The reference list holding ``asset_id``, searched over every loaded model of the session."""
    for categories in app.client_wrapper.widgets.values():
        for widgets in categories.values():
            for widget in widgets:
                if widget.ptype not in (PropertyType.IMAGE_LIST, PropertyType.MEDIA_LIST):
                    continue
                assets = widget.value
                if not isinstance(assets, (ImageAssetList, MediaAssetList)):
                    continue
                index = next((i for i, asset in enumerate(assets) if asset.id == asset_id), -1)
                if index >= 0:
                    return assets, index
    return None


def _preserve_in_library(item: StudioHistoryItem) -> None:
    """Keep the image being replaced in the asset library as its own generation record.

    The library lists generation records, so the record under the original task id
    shows the edit while this snapshot keeps the unedited image. It is never added
    to the live history, so the craft bench only shows the edited result.
    """
    original = StudioHistoryItem.load(item.data)
    if original is None:
        return
    original.task_id = uuid.uuid4().hex
    original.backend_task_id = ""
    original.resource_set_id = None
    original.show_in_panel = False
    upsert_generation_record(original.data)


def apply_to_owner(app: AIStudio, target: ImageTarget, output: Path) -> None:
    """Replace the source image with ``output``; raises ValueError when the source no longer exists."""
    path = output.as_posix()
    if target.kind == "history_result":
        item = _history_item(target.owner_id)
        index = _image_slot(item, target.slot_id) if item is not None else -1
        if item is None or index < 0:
            raise ValueError("The generated image this edit came from no longer exists")
        _preserve_in_library(item)
        item.outputs = [(mime, path if i == index else old) for i, (mime, old) in enumerate(item.outputs)]
        StudioHistory.get_instance().update_item(item)
        return
    if target.kind == "reference":
        owner = _reference_owner(app, target.owner_id)
        if owner is None:
            raise ValueError("The reference image this edit came from no longer exists")
        assets, index = owner
        old = assets[index]
        replaced = (assets.replace(index, path, name=old.name, media_type=MediaType.IMAGE)
                    if isinstance(assets, MediaAssetList) else assets.replace(index, path, name=old.name))
        # Prompt references and an editor reopened on it keep resolving by the same identity.
        replaced.id = old.id
        app.client.persist_state()
        return
    raise ValueError("This image has no source to apply to")


def save_copy_beside_owner(app: AIStudio, target: ImageTarget, output: Path) -> None:
    """Add ``output`` next to its source as a separate image; the source stays untouched."""
    path = output.as_posix()
    if target.kind == "history_result":
        item = _history_item(target.owner_id)
        copy = StudioHistoryItem.load(item.data) if item is not None else None
        if copy is None:
            raise ValueError("The generated image this edit came from no longer exists")
        now = time.time()
        copy.task_id = uuid.uuid4().hex
        copy.backend_task_id = ""
        copy.resource_set_id = None
        copy.outputs = [("image/png", path)]
        copy.status = StudioHistoryItem.STATUS_SUCCESS
        copy.progress = 100.0
        copy.progress_message = ""
        copy.error_message = ""
        copy.timestamp = copy.created_at = copy.started_at = copy.finished_at = now
        copy.elapsed_time = 0.0
        copy.show_in_panel = True
        StudioHistory.get_instance().add(copy)
        return
    if target.kind == "reference":
        owner = _reference_owner(app, target.owner_id)
        if owner is None:
            raise ValueError("The reference image this edit came from no longer exists")
        assets, _index = owner
        if isinstance(assets, MediaAssetList):
            assets.add(path, media_type=MediaType.IMAGE)
        else:
            assets.add(path)
        app.client.persist_state()
        return
    raise ValueError("This image has no source to save beside")
