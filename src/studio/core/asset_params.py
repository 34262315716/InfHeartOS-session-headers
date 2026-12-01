from __future__ import annotations

from pathlib import Path
from typing import Any

from .asset_list import SequentialAssetList
from .image_asset import ImageAssetList
from .media_asset import MediaAssetList


ASSET_LIST_TYPES = {"IMAGE_LIST", "MEDIA_LIST"}


def is_asset_list_type(param_type: str | None) -> bool:
    return param_type in ASSET_LIST_TYPES


def empty_asset_list_for_type(param_type: str) -> SequentialAssetList | None:
    if param_type == "IMAGE_LIST":
        return ImageAssetList()
    if param_type == "MEDIA_LIST":
        return MediaAssetList()
    return None


def asset_list_from_dict_list(param_type: str, raw_assets: list[dict]) -> SequentialAssetList | None:
    if param_type == "IMAGE_LIST":
        return ImageAssetList.from_dict_list(raw_assets)
    if param_type == "MEDIA_LIST":
        return MediaAssetList.from_dict_list(raw_assets)
    return None


def collect_missing_asset_paths(assets: SequentialAssetList) -> list[str]:
    missing_paths: list[str] = []
    for asset in assets:
        if asset.source_type.is_render_source:
            continue
        if asset.path and not Path(asset.path).exists():
            missing_paths.append(asset.path)
    return missing_paths


def _asset_accept_errors(value: SequentialAssetList, accepted: list | tuple | None) -> list[str]:
    if not accepted:
        return []
    accepted_set = set(accepted)
    for asset in value:
        media_type = getattr(asset, "media_type", None)
        if media_type is not None and media_type not in accepted_set:
            return ["asset_type_not_accepted"]
    return []


def asset_param_errors(value: SequentialAssetList, meta: dict[str, Any]) -> list[str]:
    errors = value.validate_constraints(limit=meta.get("limit"), type_limits=meta.get("type_limits"))
    errors.extend(_asset_accept_errors(value, meta.get("accept")))
    return errors
