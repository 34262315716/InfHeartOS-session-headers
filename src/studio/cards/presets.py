"""Portable generation settings, without prompts, assets or task submission.

Capture reads only allowed scalar definitions from the selected model. Apply
validates the whole change against the live model before the first write.
Callers own main-thread dispatch and any explicit navigation to another model.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import re
from types import MappingProxyType


class PresetError(ValueError):
    pass


class PresetModelMismatch(PresetError):
    def __init__(self, preset):
        self.model_name = preset["model_name"]
        self.model_id = preset["model_id"]
        self.generation_type = preset["generation_type"]
        super().__init__("Open the original model to use this configuration card")


_MAX_PARAMETERS = 128
_SCALAR_TYPES = {"ENUM", "NUMBER", "INT", "FLOAT", "BOOLEAN", "BOOL"}
_UNSAFE_NAME = re.compile(
    r"prompt|token|password|secret|credential|authorization|auth|api.?key|private|"
    r"path|file|directory|folder|asset|attachment|reference|binding|session|task|"
    r"run.?id|status|progress|endpoint|url|uri|header|cookie|account|channel|provider",
    re.IGNORECASE,
)
_UNSAFE_TEXT = re.compile(r"(?:https?://|file:|data:|[A-Za-z]:[\\/]|\\\\|\[#|asset://|sk-)", re.IGNORECASE)


def _string(value, label, limit=512):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise PresetError("Invalid configuration card " + label)
    return value


def _safe_name(name):
    return (isinstance(name, str) and bool(name) and len(name) <= 128
            and not _UNSAFE_NAME.search(name) and name.lower() not in {"key", "id", "data", "input", "output"})


def _scalar(value):
    if type(value) in {bool, int}:
        return abs(value) <= 2**63 if type(value) is int else True
    if type(value) is float:
        return math.isfinite(value)
    return (type(value) is str and len(value) <= 256 and not _UNSAFE_TEXT.search(value)
            and "\n" not in value and "\r" not in value and "\\" not in value and "/" not in value)


def normalize_preset(value):
    """Validate untrusted saved data and return a detached JSON-safe mapping."""
    value = getattr(value, "preset", value)
    if not isinstance(value, Mapping) or value.get("version") != 1:
        raise PresetError("Unsupported configuration card format")
    fields = {"version", "model_identity", "model_id", "model_name", "generation_type", "parameters"}
    if set(value) != fields:
        raise PresetError("Unexpected configuration card fields")
    result = {"version": 1}
    for key in ("model_identity", "model_id", "model_name", "generation_type"):
        result[key] = _string(value.get(key), key)
    if not result["model_identity"].startswith(result["generation_type"] + ":"):
        raise PresetError("Configuration card model identity is inconsistent")
    parameters = value.get("parameters")
    if not isinstance(parameters, Mapping) or not 0 < len(parameters) <= _MAX_PARAMETERS:
        raise PresetError("This model has no reusable generation settings")
    if any(not _safe_name(key) or not _scalar(item) for key, item in parameters.items()):
        raise PresetError("Configuration cards cannot contain prompts, assets or private data")
    result["parameters"] = dict(parameters)
    return result


def _model(client):
    config = getattr(client, "model_config", None)
    if config is None:
        raise PresetError("Select a generation model before using configuration cards")
    category = getattr(client, "generation_type", None) or getattr(config, "category", "")
    category = str(getattr(category, "value", category))
    model_id = str(getattr(client, "model_id", "") or getattr(config, "model_id", ""))
    name = str(getattr(client, "model_name", "") or getattr(config, "model_name", ""))
    identity = category + ":" + str(getattr(config, "catalog_key", "") or getattr(config, "model_id", ""))
    if not category or not model_id or not name or identity.endswith(":"):
        raise PresetError("Select a generation model before using configuration cards")
    return config, {"version": 1, "model_identity": identity, "model_id": model_id,
                    "model_name": name, "generation_type": category}


def _definitions(config):
    result = {}
    for item in getattr(config, "parameters", ()) or ():
        if not isinstance(item, Mapping):
            continue
        name = item.get("name")
        if (_safe_name(name) and str(item.get("type", "")).upper() in _SCALAR_TYPES
                and not item.get("processor") and not item.get("readonly")
                and item.get("preset_allowed", True) is not False):
            if name in result:
                raise PresetError("Generation model has duplicate parameter definitions")
            result[name] = item
    return result


def _validate_value(name, value, definition, get_value):
    if not _scalar(value):
        raise PresetError("Invalid generation setting: " + name)
    kind = str(definition.get("type", "")).upper()
    if kind == "ENUM":
        if not any(type(value) is type(option) and value == option for option in definition.get("options", ())):
            raise PresetError("A saved choice is no longer supported: " + name)
    elif kind in {"BOOLEAN", "BOOL"}:
        if type(value) is not bool:
            raise PresetError("Invalid boolean generation setting: " + name)
    else:
        if type(value) not in {int, float} or (kind == "INT" and type(value) is not int):
            raise PresetError("Invalid numeric generation setting: " + name)
        # Use the same dependent bounds as the model UI and generation service.
        from ..config.model_config import resolve_dynamic_bounds
        minimum, maximum = resolve_dynamic_bounds(definition, get_value)
        if ((minimum is not None and value < float(minimum))
                or (maximum is not None and value > float(maximum))):
            raise PresetError("A saved setting is outside the current model limits: " + name)
        step = definition.get("step")
        if step is not None:
            step = float(step)
            if not math.isfinite(step) or step <= 0:
                raise PresetError("Invalid generation parameter step: " + name)
            quotient = (value - (float(minimum) if minimum is not None else 0)) / step
            if abs(quotient - round(quotient)) > 1e-6:
                raise PresetError("A saved setting does not match the current model step: " + name)


def capture_preset(client):
    """Capture declared numeric, boolean and enumerated settings only."""
    config, result = _model(client)
    parameters = {}
    for name, definition in _definitions(config).items():
        value = client.get_value(name)
        if value is None:
            continue
        _validate_value(name, value, definition, client.get_value)
        parameters[name] = value
    result["parameters"] = parameters
    return normalize_preset(result)


def _check_model(client, preset):
    config, current = _model(client)
    if any(current[key] != preset[key] for key in ("generation_type", "model_identity", "model_id")):
        raise PresetModelMismatch(preset)
    return config


def _validated(client, preset):
    config = _check_model(client, preset)
    definitions = _definitions(config)
    values = preset["parameters"]
    if set(values) - set(definitions):
        raise PresetError("Some saved settings are no longer supported by this model")
    candidate = lambda name: values[name] if name in values else client.get_value(name)
    for name, value in values.items():
        _validate_value(name, value, definitions[name], candidate)
    return definitions


def _baseline(client, definitions):
    # Other reusable settings also belong to the undo baseline. Prompt and
    # attachments are deliberately neither inspected nor touched by this path.
    return {name: client.get_value(name) for name in definitions}


def _write(client, values):
    before = {name: client.get_value(name) for name in values}
    attempted = []
    try:
        for name, value in values.items():
            attempted.append(name)
            client.set_value(name, value)
            if client.get_value(name) != value:
                raise PresetError("The model did not accept a generation setting")
    except Exception as exc:
        failed = []
        for name in reversed(attempted):
            try:
                client.set_value(name, before[name])
            except Exception:
                if client.get_value(name) != before[name]:
                    failed.append(name)
        if failed:
            # The production client owns a plain parameter store; restoring
            # only these keys preserves asset objects and prompt bindings.
            store = getattr(client, "_model_params", None)
            if store is not None and hasattr(store, "params_for"):
                store.params_for(client.current_model_name).update(before)
                try:
                    client.persist_state()
                except Exception as rollback_error:
                    raise PresetError("Configuration restore could not be saved; reload before continuing") from rollback_error
            else:
                raise PresetError("Configuration restore failed; reload before continuing") from exc
        raise PresetError("Configuration was not applied; previous settings were restored") from exc
    return before


@dataclass(frozen=True)
class PresetUndo:
    client: object
    preset: Mapping
    before: Mapping
    baseline: Mapping


def apply_preset(client, preset):
    """Apply atomically to the same model; never switch models or send a task."""
    preset = normalize_preset(preset)
    definitions = _validated(client, preset)
    before = _write(client, preset["parameters"])
    immutable = dict(preset)
    immutable["parameters"] = MappingProxyType(dict(preset["parameters"]))
    return PresetUndo(client, MappingProxyType(immutable), MappingProxyType(before),
                      MappingProxyType(_baseline(client, definitions)))


def preset_compatibility_reason(client, preset):
    """Read-only reason for a chooser; an empty string means ready to apply."""
    if client is None:
        return "Select a generation model before using configuration cards"
    try:
        _validated(client, normalize_preset(preset))
    except (PresetError, TypeError, ValueError, AttributeError) as exc:
        return str(exc)
    return ""


def preset_undo_available(client, record):
    if not isinstance(record, PresetUndo) or record.client is not client:
        return False
    try:
        definitions = _validated(client, record.preset)
        return _baseline(client, definitions) == record.baseline
    except (PresetError, TypeError, ValueError, AttributeError):
        return False


def undo_preset(client, record):
    """Refuse undo after client/model/parameter changes, preserving later work."""
    if not isinstance(record, PresetUndo) or record.client is not client:
        raise PresetError("This configuration belongs to another generation input")
    definitions = _validated(client, record.preset)
    if _baseline(client, definitions) != record.baseline:
        raise PresetError("Generation settings changed; configuration undo is no longer available")
    _write(client, record.before)
