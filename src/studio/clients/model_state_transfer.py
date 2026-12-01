"""Compatibility-aware transfer of one model's UI state to another model."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from ..assets.bindings import ATOMIC_REFERENCE_TOKEN_RE
from ..core.image_asset import ImageAssetList, build_image_ref
from ..core.media_asset import MediaAssetList, MediaType, build_media_ref
from ..core.prompt_text import remove_atomic_token


@dataclass(frozen=True)
class AssetTransferResult:
    prompt: str
    assets_by_param: dict[str, Any]
    bindings: list[Any]


def _ptype(param: dict[str, Any]) -> str:
    return str(param.get("type", "STRING")).upper()


def _semantic_key(param: dict[str, Any]) -> str:
    return str(param.get("inherit_key") or param.get("name") or "")


def _param_index(params: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    return {
        str(item.get("name")): item
        for item in params or []
        if isinstance(item, dict) and item.get("name")
    }


def _compatible_scalar(value: Any, source: dict[str, Any], target: dict[str, Any]) -> bool:
    source_type = _ptype(source)
    target_type = _ptype(target)
    if source_type != target_type:
        return False
    if source_type == "ENUM":
        options = target.get("options") or []
        return value in options
    if source_type in {"NUMBER", "INT", "FLOAT"}:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return False
        minimum = target.get("min")
        maximum = target.get("max")
        if minimum is not None and number < float(minimum):
            return False
        if maximum is not None and number > float(maximum):
            return False
        step = target.get("step")
        if step is not None:
            try:
                step_value = float(step)
                if step_value > 0:
                    origin = float(minimum) if minimum is not None else 0.0
                    quotient = (number - origin) / step_value
                    if abs(quotient - round(quotient)) > 1e-6:
                        return False
            except (TypeError, ValueError):
                return False
        return True
    return source_type in {"STRING", "BOOLEAN", "BOOL"}


def compatible_scalar_params(
    source_params: dict[str, Any],
    source_defs: list[dict[str, Any]] | None,
    target_defs: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Return only same-semantic scalar values accepted by the target."""
    source_index = _param_index(source_defs)
    target_index = _param_index(target_defs)
    target_by_semantic = {
        _semantic_key(param): param
        for param in target_index.values()
        if _semantic_key(param)
    }
    result: dict[str, Any] = {}
    for name, value in source_params.items():
        source_def = source_index.get(name)
        if source_def is None or _ptype(source_def) in {"IMAGE_LIST", "MEDIA_LIST"}:
            continue
        target_def = target_index.get(name) or target_by_semantic.get(_semantic_key(source_def))
        if target_def is None or not _compatible_scalar(value, source_def, target_def):
            continue
        target_name = str(target_def.get("name"))
        result[target_name] = copy.deepcopy(value)
    return result


def _asset_allowed(asset: Any, target_def: dict[str, Any]) -> bool:
    target_type = _ptype(target_def)
    media_type = getattr(asset, "media_type", MediaType.IMAGE)
    try:
        media_type = MediaType(media_type)
    except ValueError:
        return False
    source_type = str(getattr(getattr(asset, "source_type", None), "value", "file"))
    if target_type == "IMAGE_LIST" and media_type is not MediaType.IMAGE:
        return False
    if target_type == "MEDIA_LIST":
        accepted = target_def.get("accept") or ["image", "video"]
        accepted = {str(value).lower() for value in accepted}
        if media_type.value not in accepted:
            return False
        if source_type == "video_frame_range" and "video" not in accepted:
            return False
    return True


def _copy_filtered_list(value: Any, target_def: dict[str, Any]) -> Any:
    if not isinstance(value, (ImageAssetList, MediaAssetList)):
        return None
    limit = target_def.get("limit")
    try:
        limit = int(limit) if limit is not None else None
    except (TypeError, ValueError):
        limit = None
    type_limits = {
        str(key).lower(): int(number)
        for key, number in (target_def.get("type_limits") or {}).items()
        if str(number).lstrip("-").isdigit()
    }
    counts: dict[str, int] = {}
    result = ImageAssetList() if isinstance(value, ImageAssetList) else MediaAssetList()
    for asset in value:
        if not _asset_allowed(asset, target_def):
            continue
        media = getattr(getattr(asset, "media_type", MediaType.IMAGE), "value", "image")
        if media in type_limits and counts.get(media, 0) >= type_limits[media]:
            continue
        if limit is not None and len(result) >= limit:
            break
        cloned = copy.deepcopy(asset)
        # Reallocate target-local sequence numbers while retaining the stable
        # asset id used by PromptAssetBinding.  This prevents stale source
        # ``[图片N]``/``[视频N]`` numbers from pointing at the wrong item.
        cloned.seq = 0
        if hasattr(cloned, "type_seq"):
            cloned.type_seq = 0
        result.append(cloned)
        counts[media] = counts.get(media, 0) + 1
    return result


def _token_for_asset(asset: Any) -> str:
    if asset is None:
        return ""
    if hasattr(asset, "media_type"):
        reference = build_media_ref(asset)
    else:
        reference = build_image_ref(int(getattr(asset, "seq", 0) or 0))
    return f"[#{reference[1:-1]}#]"


def filter_prompt_assets_for_target(
    prompt: str,
    bindings: list[Any],
    source_assets_by_param: dict[str, Any],
    target_defs: list[dict[str, Any]] | None,
    source_defs: list[dict[str, Any]] | None = None,
) -> AssetTransferResult:
    """Filter asset lists and rewrite atomic ``@`` tokens for target lists.

    The source values are never mutated.  Unsupported tokens are removed only
    from the returned target prompt; ordinary ``@[...]`` macros are untouched.
    """
    target_index = _param_index(target_defs)
    source_index = _param_index(source_defs)
    target_by_inherit_key = {
        str(item.get("inherit_key")): item
        for item in target_index.values()
        if item.get("inherit_key")
    }
    target_asset_defs = [
        item for item in target_index.values() if _ptype(item) in {"IMAGE_LIST", "MEDIA_LIST"}
    ]
    target_assets: dict[str, Any] = {}
    asset_map: dict[str, Any] = {}
    source_assets: list[Any] = []
    for source_name, source_list in source_assets_by_param.items():
        if not isinstance(source_list, (ImageAssetList, MediaAssetList)):
            continue
        source_assets.extend(list(source_list))
    if not target_asset_defs:
        target_prompt = str(prompt or "")
        unsupported_tokens = {
            token
            for token in (
                [str(getattr(binding, "token_text", "") or "") for binding in bindings]
                + [_token_for_asset(asset) for asset in source_assets]
            )
            if token
        }
        for match in reversed(tuple(ATOMIC_REFERENCE_TOKEN_RE.finditer(target_prompt))):
            if match.group(0) in unsupported_tokens:
                target_prompt = remove_atomic_token(target_prompt, match.group(0))
        return AssetTransferResult(target_prompt, {}, [])

    for source_name, source_list in source_assets_by_param.items():
        if not isinstance(source_list, (ImageAssetList, MediaAssetList)):
            continue
        target_def = target_index.get(source_name)
        if target_def is None:
            # Different model catalogs may use different display names for
            # the same reference slot.  Only an explicit semantic key may
            # bridge those names; virtual assets must never be guessed into a
            # merely similar list (for example a video frame range).
            source_def = source_index.get(source_name)
            inherit_key = source_def.get("inherit_key") if source_def else None
            if inherit_key:
                target_def = target_by_inherit_key.get(str(inherit_key))
        if target_def is None:
            # Asset parameters are model-specific unless the catalog gives
            # them the same explicit name.  Do not move a video frame list
            # into an unrelated media slot just because the target has one.
            continue
        copied = _copy_filtered_list(source_list, target_def)
        if copied is None:
            continue
        target_name = str(target_def.get("name"))
        existing = target_assets.get(target_name)
        if existing is None:
            target_assets[target_name] = copied
        else:
            for asset in copied:
                existing.append(asset)
        for asset in copied:
            asset_map[str(getattr(asset, "id", ""))] = asset

    token_map: dict[str, str | None] = {}
    for binding in bindings:
        refs = list(getattr(binding, "refs", ()) or ())
        if not refs:
            continue
        mapped = [
            asset_map.get(str(getattr(ref, "list_asset_id", "") or getattr(ref, "asset_id", "")))
            for ref in refs
        ]
        token = str(getattr(binding, "token_text", "") or "")
        if token:
            token_map[token] = _token_for_asset(mapped[0]) if all(mapped) else None

    for source_asset in source_assets:
        old_token = _token_for_asset(source_asset)
        if not old_token:
            continue
        mapped = asset_map.get(str(getattr(source_asset, "id", "")))
        token_map.setdefault(old_token, _token_for_asset(mapped) if mapped else None)

    target_prompt = str(prompt or "")
    for match in reversed(tuple(ATOMIC_REFERENCE_TOKEN_RE.finditer(target_prompt))):
        old_token = match.group(0)
        if old_token not in token_map:
            continue
        replacement = token_map[old_token]
        if replacement is None:
            target_prompt = remove_atomic_token(target_prompt, old_token)
        else:
            target_prompt = target_prompt[: match.start()] + replacement + target_prompt[match.end() :]

    target_bindings: list[Any] = []
    for binding in bindings:
        refs = list(getattr(binding, "refs", ()) or ())
        mapped = [
            asset_map.get(str(getattr(ref, "list_asset_id", "") or getattr(ref, "asset_id", "")))
            for ref in refs
        ]
        if not refs or not all(mapped):
            continue
        clone = copy.deepcopy(binding)
        clone.token_text = _token_for_asset(mapped[0])
        clone.canonical_text = clone.token_text.replace("[#", "[").replace("#]", "]")
        for ref, asset in zip(clone.refs, mapped):
            ref.list_asset_id = str(getattr(asset, "id", ""))
            ref.seq = int(getattr(asset, "seq", 0) or 0)
            ref.type_seq = int(getattr(asset, "type_seq", getattr(asset, "seq", 0)) or 0)
            ref.managed_path = str(getattr(asset, "path", "") or ref.managed_path)
        target_bindings.append(clone)
    return AssetTransferResult(target_prompt, target_assets, target_bindings)


__all__ = [
    "AssetTransferResult",
    "compatible_scalar_params",
    "filter_prompt_assets_for_target",
]
