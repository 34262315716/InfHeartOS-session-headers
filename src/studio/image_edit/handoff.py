"""Prepare all editing inputs before the existing atomic panel transfer."""
from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

from ...logger import logger
from ..clients.model_meta import build_default_params
from ..core.generation_state import encode_params
from ..core.image_asset import ImageAssetList
from ..scene_actions.generation_draft_transfer import GenerationDraftTransferResult, _Plan, _commit_plan
from .layers import EditSession
from .submit import prepare_session

if TYPE_CHECKING:
    from ..panels.app import AIStudio


def hand_off_to_generator(app: AIStudio, session: EditSession) -> bool:
    """Replace the target draft atomically; capacity errors never discard assets."""
    prepared = prepare_session(session)
    client = app.client
    config = client._model_registry.get_model(prepared.model_name)
    generation_type = config.category
    values = deepcopy(build_default_params(config, client._get_extra_params_by_generation_type(generation_type)))
    assets = ImageAssetList()
    source_count = len(prepared.image_paths) - len(session.reference_paths)
    for index, path in enumerate(prepared.image_paths):
        asset = assets.add(path)
        if index < source_count:
            asset.source_locations = deepcopy(session.source_locations)
    values["prompt"] = prepared.prompt
    values["reference_images"] = assets
    record = {"params": encode_params(values), "prompt": prepared.prompt, "asset_bindings": []}
    plan = _Plan(GenerationDraftTransferResult("ready"), config, record, generation_type)
    result = _commit_plan(app, plan)
    if result.status != "transferred":
        raise RuntimeError(result.message or "Cannot transfer editing inputs")
    logger.info("image edit handed off to generation panel: %d assets", len(assets))
    return True
