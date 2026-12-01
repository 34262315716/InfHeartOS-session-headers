"""Distribute one frozen asset batch over named, empty reference inputs."""
from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ...i18n import _T
from ...logger import logger
from ...utils.asset_transfer import discard_materialized_payload
from ...utils.asset_video_preview import prepare_video_payloads_async
from ..agent import project_context
from ..clients.reference_workflow import ReferenceClearUndo, capture_reference_input, reference_batch
from ..core.tripo_multiview import MULTIVIEW_MODE
from .asset_drag import get_asset_drag
from .asset_drag_payload import AssetDragPayload, iter_asset_leaves, iter_asset_payloads
from .reference_drop_targets import _materialize_for_reference, apply_reference_drop, reference_drop_allowed

if TYPE_CHECKING:
    import bpy
    from ..descriptors.images import StudioImagesDescriptor
    from ..panels.app import AIStudio


@dataclass(frozen=True)
class MultiviewDropPlan:
    targets: tuple[StudioImagesDescriptor, ...]
    items: tuple[AssetDragPayload, ...]
    issue: str = ""

    @property
    def label(self) -> str:
        return self.issue or _T("Add {count} references").format(count=len(self.items))


def plan_multiview_drop(descriptors: tuple[StudioImagesDescriptor, ...],
                        payload: AssetDragPayload) -> MultiviewDropPlan:
    items = iter_asset_payloads(payload)
    empty = tuple(widget for widget in descriptors if not len(widget.value))
    if len(items) > len(empty):
        return MultiviewDropPlan((), items, _T("Need {count} empty slots; {available} available").format(
            count=len(items), available=len(empty)))
    targets = empty[:len(items)]
    if any(not reference_drop_allowed(widget, item) for widget, item in zip(targets, items)):
        return MultiviewDropPlan((), items, _T("Some assets are incompatible or the reference limit is reached"))
    return MultiviewDropPlan(targets, items)


def freeze_multiview_destination(app: AIStudio, descriptors: tuple[StudioImagesDescriptor, ...]) -> Callable[[], bool]:
    client = app.client
    guards = tuple(capture_reference_input(client, widget.widget_name) for widget in descriptors)
    adapters = tuple(widget.adapter for widget in descriptors)
    states = tuple(deepcopy(widget.value.snapshot_state()) for widget in descriptors)

    def valid() -> bool:
        return (not app.is_closed() and not app.should_exit() and app.client is client
                and client.get_value("input_mode") == MULTIVIEW_MODE
                and all(guard.valid() and widget.adapter is adapter and widget.value is guard.target
                        and widget.value.snapshot_state() == state
                        for widget, guard, adapter, state in zip(descriptors, guards, adapters, states)))
    return valid


def drop_multiview_assets(app: AIStudio, descriptors: tuple[StudioImagesDescriptor, ...],
                          payload: AssetDragPayload) -> bool:
    plan = plan_multiview_drop(descriptors, payload)
    if plan.issue or not plan.targets:
        return False
    client = app.client
    valid = freeze_multiview_destination(app, descriptors)

    def commit(resolved: tuple[AssetDragPayload, ...]) -> bool:
        if not valid() or len(resolved) != len(plan.targets):
            return False
        before = {widget.widget_name: deepcopy(widget.value) for widget in descriptors}
        text = client.get_value("prompt")
        bindings = deepcopy(client.get_asset_bindings())
        with reference_batch(client):
            try:
                for widget, item in zip(plan.targets, resolved):
                    if apply_reference_drop(widget, item, persist=False) is None:
                        raise ValueError("Asset source is unavailable")
            except Exception:
                for widget in descriptors:
                    widget.value.restore_state(before[widget.widget_name].snapshot_state())
                raise
        # The existing reference undo restores an exact before/after snapshot;
        # its guards work for this insertion as well as for the clear action.
        undo = ReferenceClearUndo(
            client.model_name, text, text, before, bindings, deepcopy(bindings),
            {widget.widget_name: deepcopy(widget.value.snapshot_state()) for widget in descriptors},
            client.__dict__.get("_reference_epoch", 0), len(resolved), project_context.snapshot()[0],
        )

        def restore() -> None:
            if (app.client is not client or client.get_value("input_mode") != MULTIVIEW_MODE
                    or not undo.restore(client)):
                app.push_warning_message(_T("References changed; undo is no longer available"))
            app._tag_host_redraw()

        app.bubble_logger.push_action_message(
            _T("Added {count} references").format(count=len(resolved)), _T("Undo"), restore)
        app._tag_host_redraw()
        return True

    def materialize(context: bpy.types.Context, prepared: AssetDragPayload) -> None:
        if not valid():
            return
        originals = iter_asset_payloads(prepared)
        resolved: list[AssetDragPayload] = []
        committed = False
        try:
            if len(originals) != len(plan.targets):
                raise ValueError("Asset source is unavailable")
            for widget, item in zip(plan.targets, originals):
                value = _materialize_for_reference(context, widget, item)
                if value is None:
                    raise ValueError("Asset source is unavailable")
                resolved.append(value)
            committed = commit(tuple(resolved))
        except Exception as error:
            logger.exception("Multiview reference batch transfer failed")
            app.push_error_message(_T("Asset batch transfer failed") + ": " + _T(str(error)))
        finally:
            if not committed:
                for original, value in zip(originals, resolved):
                    discard_materialized_payload(original, value)

    def ready(prepared: AssetDragPayload) -> bool:
        if not valid():
            return False
        if any(item.media_kind == "video" for item in iter_asset_leaves(prepared)):
            prepare_video_payloads_async(app, prepared, materialize, valid=valid)
        else:
            app.schedule_action(lambda context: materialize(context, prepared))
        return True

    return get_asset_drag(app).resolve_for_drop(payload, ready, label=plan.label, valid=valid)
