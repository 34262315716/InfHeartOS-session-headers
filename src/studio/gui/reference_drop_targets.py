"""Reference-list drop policy and frozen targets shared by all asset sources."""
from __future__ import annotations

from dataclasses import replace
from collections import Counter
from pathlib import Path
from typing import Callable, TYPE_CHECKING

from .asset_drag_payload import AssetDragPayload, iter_asset_payloads, iter_asset_leaves, material_cover_payload
from ..assets.bindings import build_atomic_reference_token
from ..core.image_asset import build_image_ref
from ..core.media_asset import build_media_ref
from ..core.media_formats import MEDIA_FORMATS
from ..core.source_locations import payload_source_locations
from ..clients.reference_workflow import renumber_reference_slot
from ..local_references.models import normalize_local_reference
from ..local_references.targets import visual_reference_payload
from ..agent import project_context
from ...i18n import _T
from ...logger import logger
from ...utils.file_identity import find_same_file

if TYPE_CHECKING:
    from ..descriptors.asset_list import AssetListDescriptorBase
    from .app.app import App


def freeze_reference_destination(app: "App", descriptor: "AssetListDescriptorBase") -> "Callable[[], bool]":
    """Pin reference ownership and ordering while remote materials prepare."""
    adapter, assets = descriptor.adapter, descriptor.value
    identities = tuple(asset.id for asset in assets)
    project_guard = project_context.capture_guard()

    def valid() -> bool:
        return (project_guard() and not app.should_exit() and not app.is_closed()
                and descriptor.adapter is adapter and descriptor.value is assets
                and tuple(asset.id for asset in assets) == identities)
    return valid


def _media_kind(asset):
    kind = getattr(asset, "media_type", "image")
    return str(getattr(kind, "value", kind))


def reference_token(asset):
    canonical = build_media_ref(asset) if hasattr(asset, "type_seq") else build_image_ref(asset.seq)
    return build_atomic_reference_token(canonical)


def reference_payload(descriptor, asset, index):
    virtual = bool(getattr(getattr(asset, "source_type", None), "is_render_source", False))
    return AssetDragPayload(
        media_kind=_media_kind(asset),
        path="" if virtual else str(asset.path or ""),
        label=str(asset.name or ""),
        source="reference_virtual" if virtual else "reference",
        asset_id=str(asset.id),
        source_list_id=str(id(descriptor.value)),
        source_index=index,
        source_seq=asset.seq,
        token=reference_token(asset),
        preview_path=getattr(asset, "preview_path", ""),
        video_time=getattr(asset, "video_time", -1.0),
        video_frame=getattr(asset, "video_frame", -1),
        source_locations=getattr(asset, "source_locations", []),
        local_reference=normalize_local_reference(asset.local_reference),
    )


def source_asset_index(assets, payload):
    if payload.source_list_id != str(id(assets)):
        return None
    for index, asset in enumerate(assets):
        if (
            str(asset.id) == payload.asset_id
            and asset.seq == payload.source_seq
            and (payload.source == "reference_virtual" or str(asset.path or "") == payload.path)
        ):
            return index
    return None


def _reference_kind(descriptor, payload, *, target_index=None, mode="append"):
    if source_asset_index(descriptor.value, payload) is not None:
        # Existing references are reordered (or reuse their prompt token), so
        # hovering a different media type must not request a conversion.
        return payload.media_kind
    # A model, or a point cloud in the scene, becomes a capture of its view.
    if payload.media_kind == "model" or (payload.media_kind == "splat" and payload.scene_object):
        return "image"
    accepted = {str(getattr(kind, "value", kind)) for kind in descriptor.accepted_media_types}
    if payload.media_kind == "group":
        image_slot = mode == "replace" and target_index is not None and 0 <= target_index < len(descriptor.value) and _media_kind(descriptor.value[target_index]) == "image"
        return "image" if accepted == {"image"} or image_slot else "group"
    if payload.media_kind == "video" and "image" in accepted and (
        "video" not in accepted or (
            mode == "replace" and target_index is not None
            and 0 <= target_index < len(descriptor.value)
            and _media_kind(descriptor.value[target_index]) == "image"
        )
    ):
        return "image"
    return payload.media_kind


def _materialize_for_reference(context, descriptor, payload, *, target_index=None, mode="append"):
    if payload.media_kind == "video" and _reference_kind(descriptor, payload, target_index=target_index, mode=mode) == "image":
        from ...utils.asset_transfer import materialize_video_reference_payload

        return materialize_video_reference_payload(context, payload)
    from ...utils.asset_transfer import materialize_reference_payload

    return materialize_reference_payload(context, payload)


def _group_reference_issue(payload):
    if payload.media_kind != "group" or not payload.group_items:
        return ""
    members = tuple(iter_asset_leaves(payload))
    if any(item.media_kind not in {"image", "video", "model", "group"} or item.source == "reference_virtual" for item in members):
        return "Some assets are incompatible or the reference limit is reached"
    if all(item.source == "scene_empty" or item.model_structure == "empty" for item in members):
        return "Resource group contains no visible content for an image reference"
    return ""


def _unsupported_reference_audio(payload):
    """A library audio file the video pre-upload cannot take (anything but MP3 / WAV)."""
    return payload.media_kind == "audio" and bool(payload.path) and not MEDIA_FORMATS.is_supported(
        payload.path, "generation_reference")


def reference_drop_allowed(descriptor, payload, *, target_index=None, mode="append"):
    if payload is None:
        return False
    payload = material_cover_payload(payload)
    items = iter_asset_payloads(payload)
    if len(items) > 1:
        return not _batch_drop_issue(descriptor, items, target_index=target_index, mode=mode)
    assets = descriptor.value
    if payload.source_list_id == str(id(assets)):
        return source_asset_index(assets, payload) is not None
    if payload.source == "reference_virtual":
        return False
    if payload.source == "scene_empty" or payload.model_structure == "empty":
        return False
    if _group_reference_issue(payload):
        return False
    accepted = {
        str(getattr(kind, "value", kind))
        for kind in getattr(descriptor, "accepted_media_types", ())
    }
    kind = _reference_kind(descriptor, payload, target_index=target_index, mode=mode)
    if kind not in accepted or kind not in {"image", "video", "audio"}:
        return False
    if _unsupported_reference_audio(payload):
        return False
    pending_remote = payload.source == "online_history" and payload.asset_id and payload.source_list_id
    if not payload.path and not payload.scene_object and not payload.group_items and not pending_remote:
        return False
    if mode == "replace":
        return (
            target_index is not None and 0 <= target_index < len(assets)
            and _media_kind(assets[target_index]) == kind
        )
    meta = descriptor.widget_def
    limit = meta.get("limit")
    if limit is not None and len(assets) >= int(limit):
        return False
    type_limit = (meta.get("type_limits") or {}).get(kind)
    return type_limit is None or sum(_media_kind(asset) == kind for asset in assets) < int(type_limit)


def _batch_drop_issue(descriptor, items, *, target_index=None, mode="append"):
    additions = Counter()
    for item in items:
        if not reference_drop_allowed(descriptor, item, mode="reference"):
            return _T("Some assets are incompatible or the reference limit is reached")
        if source_asset_index(descriptor.value, item) is None:
            additions[_reference_kind(descriptor, item)] += 1
    limit = descriptor.widget_def.get("limit")
    if limit is not None and len(descriptor.value) + sum(additions.values()) > int(limit):
        return _T("Not enough reference slots for {count} assets").format(count=len(items))
    counts = Counter(_media_kind(asset) for asset in descriptor.value)
    for kind, count in additions.items():
        type_limit = (descriptor.widget_def.get("type_limits") or {}).get(kind)
        if type_limit is not None and counts[kind] + count > int(type_limit):
            return _T("Not enough reference slots for {count} assets").format(count=len(items))
    return ""


def reference_drop_label(descriptor, payload, *, target_index=None, mode="append"):
    payload = material_cover_payload(payload)
    if (_unsupported_reference_audio(payload) and not payload.items
            and source_asset_index(descriptor.value, payload) is None):
        return _T("Audio references must be MP3 or WAV")
    if payload.media_kind == "group" and not payload.items:
        issue = _group_reference_issue(payload)
        if issue:
            return _T(issue)
        return _T("Capture resource group as one reference") if _reference_kind(descriptor, payload, target_index=target_index, mode=mode) == "image" else _T("This reference slot does not support resource groups")
    if (payload.source == "scene_empty" or payload.model_structure == "empty") and not payload.items:
        return _T("Empty objects have no image to capture")
    items = iter_asset_payloads(payload)
    if len(items) > 1:
        issue = _batch_drop_issue(descriptor, items, target_index=target_index, mode=mode)
        if issue:
            return issue
        if all(source_asset_index(descriptor.value, item) is not None for item in items):
            return _T("Insert {count} references" if mode == "reference" else "Move {count} assets").format(count=len(items))
        captures = sum(item.media_kind != _reference_kind(descriptor, item) for item in items)
        label = _T("Add {count} references").format(count=len(items))
        return label + _T(" (of which {count} were converted to screenshots)").format(count=captures) if captures else label
    if payload.media_kind == "model" or (payload.media_kind == "splat" and payload.scene_object):
        return _T("Capture view and replace") if mode == "replace" else _T("Capture view and insert") if mode == "insert" else _T("Capture view as reference")
    if payload.media_kind == "video" and _reference_kind(descriptor, payload, target_index=target_index, mode=mode) == "image":
        return _T("Capture video frame and replace") if mode == "replace" else _T("Capture video frame as reference")
    if source_asset_index(descriptor.value, payload) is not None:
        return _T("Insert") if mode == "reference" else _T("Move")
    return _T("Replace") if mode == "replace" else _T("Insert") if mode in {"insert", "reference"} else _T("Add")


def _persist(descriptor):
    persist = getattr(descriptor.adapter, "persist_state", None)
    if callable(persist):
        persist()


def _renumber(descriptor: "AssetListDescriptorBase", mode: str) -> "Callable[[], None] | None":
    """Number the slot's cards by position, remapping prompt tags; returns their undo.

    Prompt insertions ("reference" mode) append and write their own tag from
    a prompt snapshot taken before the drop, so they must not rewrite it here.
    """
    if mode in {"reference", "replace"}:
        # "replace" 只换图片内容, 卡片顺序和 @ 标签保持不变
        return None
    return renumber_reference_slot(descriptor.adapter, descriptor.widget_name)


def _notify_already_listed() -> None:
    """同一张参考图再次加入时记录提示; 由持有 app 的入口 (drop_reference_asset) 统一弹出。"""
    message = _T("This reference is already in the list")
    if message not in _pending_notices:
        _pending_notices.append(message)


_pending_notices: list[str] = []


def flush_reference_notices(app) -> None:
    while _pending_notices:
        message = _pending_notices.pop(0)
        try:
            app.push_info_message(message)
        except Exception:
            pass


def apply_reference_drop(descriptor, payload, *, target_index=None, mode="append", persist=True):
    """Apply a resolved file drop, preserving IDs and reference numbering."""
    if payload.local_reference and source_asset_index(descriptor.value, payload) is None:
        payload = visual_reference_payload(payload)
    if payload.media_kind != _reference_kind(descriptor, payload, target_index=target_index, mode=mode):
        return None
    if not reference_drop_allowed(descriptor, payload, target_index=target_index, mode=mode):
        return None
    assets = descriptor.value
    source_index = source_asset_index(assets, payload)
    if source_index is None and mode != "replace" and payload.path and not payload.local_reference:
        # 同一张图 (同路径或内容相同, 如重复粘贴同一截图) 复用已有参考, 不再新增
        source_index = find_same_file(payload.path, (
            (index, str(getattr(asset, "path", "") or "")) for index, asset in enumerate(assets)
            if _media_kind(asset) == payload.media_kind
        ))
        if source_index is not None:
            _notify_already_listed()
            return assets[source_index]
    if source_index is not None:
        asset = assets[source_index]
        if mode == "replace" and target_index is not None and 0 <= target_index < len(assets):
            # 拖到另一张卡片上: 两张卡片交换图片内容, 位置序号与 @ 标签不变
            if target_index != source_index:
                assets.swap_content(source_index, target_index)
        elif mode != "reference":
            destination = len(assets) if target_index is None else target_index
            if mode in {"insert", "append"} and destination > source_index:
                destination -= 1
            assets.move(source_index, max(0, min(destination, len(assets) - 1)))
            if persist:
                _renumber(descriptor, mode)
                _persist(descriptor)
        return asset
    if not payload.path or not Path(payload.path).is_file():
        return None
    media_list = str(getattr(getattr(descriptor, "ptype", None), "value", "")) == "MEDIA_LIST"
    kwargs = {"media_type": payload.media_kind} if media_list else {}
    if mode == "replace":
        old = assets[target_index]
        asset = assets.replace(target_index, payload.path, payload.label, **kwargs)
        asset.id = old.id
    else:
        asset = assets.add(payload.path, payload.label, **kwargs)
        if mode == "insert" and target_index is not None:
            assets.move(len(assets) - 1, max(0, min(target_index, len(assets) - 1)))
    asset.source_locations = payload_source_locations(payload)
    asset.local_reference = normalize_local_reference(payload.local_reference)
    if media_list and payload.media_kind == "video":
        asset.preview_path = payload.preview_path
        asset.video_time = payload.video_time
        asset.video_frame = payload.video_frame
    if persist:
        _renumber(descriptor, mode)
        _persist(descriptor)
    return asset


def _drop_reference_batch(app, descriptor, payload, *, target_index, mode, on_added, valid):
    items = iter_asset_payloads(payload)
    assets, adapter = descriptor.value, descriptor.adapter
    if _batch_drop_issue(descriptor, items, target_index=target_index, mode=mode):
        return False
    initial_ids = tuple(asset.id for asset in assets)
    destination = len(assets) if target_index is None else target_index + (mode == "replace")

    def still_valid():
        return (
            not app.should_exit() and not app.is_closed()
            and descriptor.adapter is adapter and descriptor.value is assets
            and tuple(asset.id for asset in assets) == initial_ids
            and (valid is None or valid())
        )

    def apply(resolved):
        if not still_valid() or _batch_drop_issue(descriptor, resolved):
            return False
        snapshot = assets.snapshot_state()
        restore_tags = None
        try:
            added = tuple(apply_reference_drop(descriptor, item, mode="reference", persist=False) for item in resolved)
            if any(asset is None for asset in added):
                raise ValueError("Asset source is unavailable")
            if mode != "reference":
                identities = {id(asset) for asset in added}
                assets.move_many([index for index, asset in enumerate(assets) if id(asset) in identities], destination)
            # 批量 "replace" 落点是插入到目标卡片之后, 按插入重新编号
            restore_tags = _renumber(descriptor, "insert" if mode == "replace" else mode)
            _persist(descriptor)
            if on_added is not None:
                on_added(added)
            return True
        except Exception:
            assets.restore_state(snapshot)
            if restore_tags is not None:
                restore_tags()
            _persist(descriptor)
            raise

    needs_files = any(
        source_asset_index(assets, item) is None
        and (item.media_kind == "video" or item.media_kind != _reference_kind(descriptor, item) or item.scene_object or item.path.startswith("//"))
        for item in items
    )
    if not needs_files:
        return apply(items)

    def materialize(context, prepared_payload=payload):
        if not still_valid():
            return
        from ...utils.asset_transfer import discard_materialized_payload, materialize_reference_payload

        resolved = []
        try:
            for item in iter_asset_payloads(prepared_payload):
                if source_asset_index(assets, item) is not None:
                    value = item
                elif item.media_kind == "video" or item.media_kind != _reference_kind(descriptor, item) or item.scene_object:
                    value = _materialize_for_reference(context, descriptor, item)
                elif item.path.startswith("//"):
                    import bpy
                    value = replace(item, path=bpy.path.abspath(item.path))
                else:
                    value = item
                resolved.append(value)
            if not apply(resolved):
                raise ValueError("Asset source is unavailable")
        except Exception as error:
            for original, value in zip(items, resolved):
                discard_materialized_payload(original, value)
            logger.exception("Reference asset batch transfer failed")
            app.push_error_message(_T("Asset batch transfer failed") + ": " + _T(str(error)))

    if any(item.media_kind == "video" for item in iter_asset_leaves(payload)):
        from ...utils.asset_video_preview import prepare_video_payloads_async

        prepare_video_payloads_async(app, payload, materialize, valid=still_valid)
    else:
        app.schedule_action(materialize)
    return True


def drop_reference_asset(app, descriptor, payload, *, target_index=None, mode="append", on_added=None, valid=None):
    payload = material_cover_payload(payload)
    if len(iter_asset_payloads(payload)) > 1:
        return _drop_reference_batch(
            app, descriptor, payload, target_index=target_index, mode=mode, on_added=on_added, valid=valid,
        )
    try:
        return _drop_reference_asset(app, descriptor, payload, target_index=target_index, mode=mode,
                                     on_added=on_added, valid=valid)
    finally:
        flush_reference_notices(app)


def _drop_reference_asset(app, descriptor, payload, *, target_index=None, mode="append", on_added=None, valid=None):
    assets = descriptor.value
    adapter = descriptor.adapter
    if not reference_drop_allowed(descriptor, payload, target_index=target_index, mode=mode):
        return False
    target_id = assets[target_index].id if mode == "replace" else None

    def still_valid():
        return (
            not app.should_exit() and not app.is_closed()
            and descriptor.adapter is adapter and descriptor.value is assets
            and (valid is None or valid())
        )

    def apply(resolved):
        if not still_valid():
            return False
        if target_id is not None and (
            target_index >= len(assets) or assets[target_index].id != target_id
        ):
            return False
        snapshot = assets.snapshot_state()
        restore_tags = None
        try:
            asset = apply_reference_drop(descriptor, resolved, target_index=target_index, mode=mode, persist=False)
            flush_reference_notices(app)
            if asset is None:
                return False
            restore_tags = _renumber(descriptor, mode)
            _persist(descriptor)
            if on_added is not None:
                on_added(asset)
            return True
        except Exception:
            assets.restore_state(snapshot)
            if restore_tags is not None:
                restore_tags()
            _persist(descriptor)
            raise

    requires_materialization = (
        payload.media_kind == "video"
        or payload.media_kind != _reference_kind(descriptor, payload, target_index=target_index, mode=mode)
        or payload.scene_object
        or payload.path.startswith("//")
    )
    if source_asset_index(assets, payload) is None and requires_materialization:
        def materialize(context, prepared_payload=payload):
            if not still_valid():
                return
            resolved = None
            discard = None
            try:
                if payload.media_kind == "video" or payload.scene_object or payload.media_kind != _reference_kind(descriptor, payload, target_index=target_index, mode=mode):
                    from ...utils.asset_transfer import discard_materialized_payload, materialize_reference_payload

                    discard = discard_materialized_payload
                    resolved = _materialize_for_reference(context, descriptor, prepared_payload, target_index=target_index, mode=mode)
                else:
                    import bpy

                    resolved = replace(payload, path=bpy.path.abspath(payload.path))
                if resolved is None or not apply(resolved):
                    if discard is not None:
                        discard(payload, resolved)
                    app.push_error_message(_T("Asset source is unavailable"))
            except Exception as error:
                if discard is not None and not any(asset.path == getattr(resolved, "path", None) for asset in assets):
                    discard(payload, resolved)
                logger.exception("Reference asset transfer failed")
                if payload.media_kind in {"model", "group"}:
                    message = _T("Failed to capture resource group preview" if payload.media_kind == "group" else "Failed to capture model preview")
                    reason = _T(str(error))
                    app.push_error_message(f"{message}: {reason}" if reason else message)
                else:
                    app.push_error_message(_T("Asset source is unavailable"))

        if any(item.media_kind == "video" for item in iter_asset_leaves(payload)):
            from ...utils.asset_video_preview import prepare_video_payloads_async

            prepare_video_payloads_async(app, payload, materialize, valid=still_valid)
        else:
            app.schedule_action(materialize)
        return True
    return apply(payload)


def register_reference_grid(app, descriptor, pmin, width, cols, cell_size, column_gap, row_gap, rows):
    from .asset_drag import current_asset_payload, get_asset_drag

    payload = current_asset_payload(app)
    if payload is None:
        return
    controller = get_asset_drag(app)
    list_id = str(id(descriptor.value))
    height = max(cell_size, rows * cell_size + max(0, rows - 1) * row_gap)
    controller.register_target(
        f"reference:{list_id}:append", pmin, (pmin[0] + width, pmin[1] + height),
        reference_drop_label(descriptor, payload),
        lambda value: drop_reference_asset(app, descriptor, value),
        accepts=reference_drop_allowed(descriptor, payload), priority=10,
        freeze=lambda: freeze_reference_destination(app, descriptor), materials=True,
    )
    edge = min(14.0, max(6.0, cell_size * 0.18))
    for index, _asset in enumerate(descriptor.value):
        x = pmin[0] + (index % cols) * (cell_size + column_gap)
        y = pmin[1] + (index // cols) * (cell_size + row_gap)
        for suffix, left, right, mode, destination in (
            ("before", x, x + edge, "insert", index),
            ("replace", x + edge, x + cell_size - edge, "replace", index),
            ("after", x + cell_size - edge, x + cell_size, "insert", index + 1),
        ):
            label = reference_drop_label(descriptor, payload, target_index=destination, mode=mode)
            controller.register_target(
                f"reference:{list_id}:{index}:{suffix}", (left, y), (right, y + cell_size), label,
                lambda value, target=destination, operation=mode: drop_reference_asset(
                    app, descriptor, value, target_index=target, mode=operation,
                ),
                accepts=reference_drop_allowed(descriptor, payload, target_index=destination, mode=mode),
                priority=20,
                freeze=lambda: freeze_reference_destination(app, descriptor), materials=True,
            )
