"""Explicit, transactional handoff from an independent draft to a full panel."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from pathlib import Path
from threading import current_thread, main_thread
from types import SimpleNamespace

from ..clients.model_meta import build_default_params
from ..clients.model_state_transfer import compatible_scalar_params
from ..config.model_config import resolve_dynamic_bounds
from ..core.generation_state import decode_params, encode_params, model_identity
from ..core.image_asset import ImageAssetList
from ..core.media_asset import MediaAssetList
from ..core.model_param_store import ModelParamStore
from ..core.tripo_multiview import SINGLE_IMAGE_MODE, TEXT_MODE
from ..gui.asset_drag_payload import AssetDragPayload
from ..gui.reference_drop_targets import apply_reference_drop, reference_drop_allowed
from ...logger import logger


@dataclass(frozen=True)
class GenerationDraftTransferResult:
    status: str
    message: str = ""
    target_model_name: str = ""
    conflict_fields: tuple[str, ...] = ()


@dataclass
class _Plan:
    result: GenerationDraftTransferResult
    config: object
    record: dict
    generation_type: str


def _attachment_payload(attachment):
    path = Path(str(getattr(attachment, "path", attachment) or "")).expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".exr", ".hdr"}:
        raise ValueError("Asset source is unavailable")
    return AssetDragPayload("image", str(path), label=str(getattr(attachment, "name", "") or
        getattr(attachment, "label", "") or path.stem), source="scene_action_result",
        source_locations=getattr(attachment, "source_locations", []))


def _reference_name(definitions, values, generation_type):
    preferred = ("reference_images",) if generation_type in {"IMAGE_GENERATION", "MODEL_GENERATION"} else (
        "start_end_frames" if values.get("reference_strategy") == "StartEndFrame" else "multi_source_media",
        "reference_images")
    for name in preferred:
        definition = definitions.get(name)
        if definition and str(definition.get("type", "")).upper() in {"IMAGE_LIST", "MEDIA_LIST"}:
            return name
    raise ValueError("Drop not supported")


def _build_plan(app, *, generation_type, model_key, params, attachment):
    if current_thread() is not main_thread():
        raise RuntimeError("Scene actions must run on Blender's main thread")
    if app.is_closed() or app.should_exit():
        raise ValueError("InfHeartOS is unavailable")
    generation_type = str(getattr(generation_type, "value", generation_type))
    if generation_type not in {"VIDEO_GENERATION", "MODEL_GENERATION"}:
        raise ValueError("Drop not supported")
    client = app.client
    registry = client._model_registry
    try:
        config = registry.get_model_by_catalog_key(str(model_key))
    except ValueError:
        config = registry.get_model(str(model_key))
    if str(config.category) != generation_type:
        raise ValueError("The generation model changed")
    payload = _attachment_payload(attachment)
    definitions = {value["name"]: value for value in config.parameters if value.get("name")}
    extra = client._get_extra_params_by_generation_type(config.category)
    defaults = copy.deepcopy(build_default_params(config, extra))
    store = client._generation_state_store
    if client.model_name == config.model_name:
        record = client.snapshot_state()
    else:
        record = store.model_state(generation_type, model_identity(config))
    existing = decode_params(record.get("params") or {})
    values = {**defaults, **existing}
    if "prompt" not in existing and record.get("prompt"):
        values["prompt"] = record["prompt"]
    supplied = copy.deepcopy(dict(params or {}))
    if not supplied.get("prompt"):
        supplied.pop("prompt", None)
    # The image is an explicit input, never a raw list supplied by the caller.
    if any(name not in definitions or str(definitions[name].get("type", "")).upper()
           in {"IMAGE_LIST", "MEDIA_LIST"} for name in supplied):
        raise ValueError("The preparation settings are incompatible with the selected model")
    validation_defs = copy.deepcopy(list(definitions.values()))
    candidate_values = {**values, **supplied}
    for definition in validation_defs:
        if str(definition.get("type", "")).upper() in {"NUMBER", "INT", "FLOAT"}:
            definition["min"], definition["max"] = resolve_dynamic_bounds(definition, candidate_values.get)
    scalar = compatible_scalar_params(supplied, validation_defs, validation_defs)
    if len(scalar) != len(supplied):
        raise ValueError("The preparation settings are incompatible with the selected model")
    conflicts = [name for name, value in scalar.items() if record and values.get(name) != value
                 and (name != "prompt" or str(values.get(name) or "").strip())]
    values.update(scalar)
    if generation_type == "MODEL_GENERATION" and values.get("input_mode") == TEXT_MODE:
        values["input_mode"] = SINGLE_IMAGE_MODE
    for name in scalar:
        definition, value = definitions[name], values[name]
        kind = str(definition.get("type", "STRING")).upper()
        if ((kind in {"BOOLEAN", "BOOL"} and not isinstance(value, bool))
                or (kind in {"STRING", "ENUM"} and not isinstance(value, str))
                or (kind in {"NUMBER", "INT", "FLOAT"} and (isinstance(value, bool) or not isinstance(value, (int, float))))
                or (kind == "INT" and not isinstance(value, int))):
            raise ValueError("The preparation settings are incompatible with the selected model")
        if kind in {"NUMBER", "INT", "FLOAT"}:
            minimum, maximum = resolve_dynamic_bounds(definition, values.get)
            if not math.isfinite(value) or (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
                raise ValueError("The preparation settings are incompatible with the selected model")
    name = _reference_name(definitions, values, generation_type)
    definition = definitions[name]
    media_list = str(definition["type"]).upper() == "MEDIA_LIST"
    assets = values.get(name)
    if not isinstance(assets, (ImageAssetList, MediaAssetList)):
        assets = MediaAssetList() if media_list else ImageAssetList()
    else:
        assets = copy.deepcopy(assets)
    values[name] = assets
    accepted = tuple(definition.get("accept") or ("image", "video")) if media_list else ("image",)
    descriptor = SimpleNamespace(value=assets, widget_def=definition, accepted_media_types=accepted,
                                 ptype=SimpleNamespace(value="MEDIA_LIST" if media_list else "IMAGE_LIST"))
    index = next((i for i, asset in enumerate(assets) if str(getattr(getattr(asset, "media_type", "image"), "value",
        getattr(asset, "media_type", "image"))) == "image"), None)
    mode = "replace" if index is not None else "append"
    if index is not None and (str(assets[index].path) != payload.path or
                              bool(getattr(getattr(assets[index], "source_type", None), "is_render_source", False))):
        conflicts.append(name)
    if not reference_drop_allowed(descriptor, payload, target_index=index, mode=mode):
        raise ValueError("Some assets are incompatible or the reference limit is reached")
    added = apply_reference_drop(descriptor, payload, target_index=index, mode=mode, persist=False)
    if added is None:
        raise ValueError("Asset source is unavailable")
    bindings = copy.deepcopy(record.get("asset_bindings") or [])
    for binding in bindings:
        for reference in binding.get("refs") or []:
            if reference.get("list_asset_id") == added.id:
                reference["managed_path"] = added.path
    prepared = {**copy.deepcopy(record), "params": encode_params(values), "asset_bindings": bindings,
                "prompt": str(values.get("prompt") or "")}
    result = GenerationDraftTransferResult("needs_confirmation" if conflicts else "ready",
        target_model_name=config.model_name, conflict_fields=tuple(dict.fromkeys(conflicts)))
    return _Plan(result, config, prepared, generation_type)


def inspect_generation_draft_transfer(app, *, generation_type, model_key, params, attachment):
    """Inspect target inputs without changing panel, client, references or bindings."""
    try:
        return _build_plan(app, generation_type=generation_type, model_key=model_key,
                           params=params, attachment=attachment).result
    except Exception as error:
        return GenerationDraftTransferResult("error", str(error))


def _staged_client(client, plan):
    staged = copy.copy(client)
    for name in ("_meta_cache", "_asset_bindings_by_model", "_state_baselines", "_price_cache"):
        setattr(staged, name, copy.deepcopy(getattr(client, name)))
    staged._model_params = ModelParamStore(staged._default_params)
    staged._model_params._params = copy.deepcopy(client._model_params._params)
    staged._set_current_model_runtime(plan.config.model_name)
    staged._restore_record(plan.record)
    # This is a newly transferred draft, not a persisted record loaded as-is.
    # Let the ordinary persistence path save it after the transaction commits.
    staged._state_baselines.pop(model_identity(plan.config), None)
    return staged


def transfer_generation_draft(app, *, generation_type, model_key, params, attachment, replace=False):
    """Reinspect, then transfer one reference; explicit replacement resolves conflicts.

    Existing reference sequence numbers and IDs remain stable. Other references
    and parameters are retained. A blank/missing draft prompt keeps the old text.
    """
    try:
        plan = _build_plan(app, generation_type=generation_type, model_key=model_key,
                           params=params, attachment=attachment)
        if plan.result.status == "needs_confirmation" and not replace:
            return plan.result
        return _commit_plan(app, plan)
    except Exception as error:
        logger.exception("Cannot transfer generation draft to the full panel")
        return GenerationDraftTransferResult("error", str(error))


def _commit_plan(app, plan):
    from ..clients.wrapper import StudioWrapper
    from ..panels.types import AIStudioPanelType

    client = app.client
    staged = _staged_client(client, plan)
    wrapper = StudioWrapper()
    wrapper.load(staged)
    # Build every potentially failing descriptor before touching live state.
    for widget in wrapper._iter_current_widgets():
        widget.adapter = client
    fields = ("_model_params", "_model_config", "_meta_cache", "_current_model_name",
              "_asset_bindings_by_model", "_asset_bindings_revision", "_state_baselines", "_price_cache", "help_url")
    original = {name: getattr(client, name) for name in fields}
    session_state = {name: getattr(app.session, name) for name in ("active_panel", "active_client", "active_category", "client_wrapper")}
    scene_mode = getattr(app, "scene_mode", False)
    store = client._generation_state_store
    writer = store._writer
    if writer is not None:
        writer.join()
    # Serialize this short in-memory commit with the store's writer. Never
    # roll back an unrelated window's concurrent edits after releasing it.
    with store._lock:
        saved_store = copy.deepcopy(store._state)
        saved_dirty, saved_mutation = store._dirty, store._last_mutation
        try:
            # Preserve edits in the panel we leave, including those whose
            # ordinary autosave has not run yet.
            client.persist_state()
            for name in fields:
                setattr(client, name, getattr(staged, name))
            client._model_params._default_factory = client._default_params
            wrapper._set_active_client(client)
            app.session.client_wrapper = wrapper
            app.session.select_model(plan.config.model_name)
            app.session.select_category(plan.generation_type)
            client.persist_state()
            app.select_active_panel(AIStudioPanelType(plan.generation_type))
        except Exception:
            for name, value in original.items():
                setattr(client, name, value)
            for name, value in session_state.items():
                setattr(app.session, name, value)
            app.scene_mode = scene_mode
            store._state = saved_store
            store._dirty, store._last_mutation = saved_dirty, saved_mutation
            raise
    return GenerationDraftTransferResult("transferred", target_model_name=plan.config.model_name)


def quick_generation_model(app, generation_type):
    """Resolve a type preference from the cached catalog, without switching UI."""
    registry = app.client._model_registry
    agent_config = getattr(getattr(getattr(app, "agent_panel", None), "service", None), "config", None)
    preferred = agent_config.generation_default_model(generation_type) if agent_config else ""
    previous = app.client._generation_state_store.last_model(generation_type)
    keys = [preferred]
    if app.client.generation_type == generation_type:
        keys.append(app.client.model_name)
    keys.extend((previous.get("catalog_key", ""), previous.get("model_name", "")))
    for key in keys:
        if not key:
            continue
        try:
            try:
                config = registry.get_model_by_catalog_key(key)
            except ValueError:
                config = registry.get_model(key)
            if str(config.category) == generation_type:
                return config
        except (KeyError, ValueError):
            continue
    models = registry.list_models(category=generation_type)
    if models:
        return models[0]
    raise ValueError("No compatible generation model is available")


def transfer_quick_generation(app, *, generation_type, model_key, attachments):
    """Replace the complete input of an existing panel only after batch validation.

    This is the Drag Dock handoff. The older single-reference draft transfer
    deliberately keeps its merge/conflict semantics for non-Dock callers.
    """
    try:
        if current_thread() is not main_thread():
            raise RuntimeError("Scene actions must run on Blender's main thread")
        if app.is_closed() or app.should_exit():
            raise ValueError("InfHeartOS is unavailable")
        if generation_type not in {"IMAGE_GENERATION", "VIDEO_GENERATION", "MODEL_GENERATION"}:
            raise ValueError("Drop not supported")
        registry = app.client._model_registry
        config = registry.get_model_by_catalog_key(model_key)
        if str(config.category) != generation_type:
            raise ValueError("The generation model changed")
        payloads = tuple(_attachment_payload(item) for item in attachments)
        if not payloads:
            raise ValueError("Asset source is unavailable")
        definitions = {value["name"]: value for value in config.parameters if value.get("name")}
        values = copy.deepcopy(build_default_params(config, app.client._get_extra_params_by_generation_type(generation_type)))
        name = _reference_name(definitions, values, generation_type)
        definition = definitions[name]
        media = str(definition["type"]).upper() == "MEDIA_LIST"
        values[name] = MediaAssetList() if media else ImageAssetList()
        descriptor = SimpleNamespace(value=values[name], widget_def=definition,
            accepted_media_types=tuple(definition.get("accept") or ("image", "video")) if media else ("image",),
            ptype=SimpleNamespace(value="MEDIA_LIST" if media else "IMAGE_LIST"))
        for payload in payloads:
            if not reference_drop_allowed(descriptor, payload):
                raise ValueError("Some assets are incompatible or the reference limit is reached")
            if apply_reference_drop(descriptor, payload, persist=False) is None:
                raise ValueError("Asset source is unavailable")
        record = {"params": encode_params(values), "prompt": str(values.get("prompt") or ""), "asset_bindings": []}
        plan = _Plan(GenerationDraftTransferResult("ready"), config, record, generation_type)
        return _commit_plan(app, plan)
    except Exception as error:
        logger.exception("Cannot replace generation panel input from Drag Dock")
        return GenerationDraftTransferResult("error", str(error))
