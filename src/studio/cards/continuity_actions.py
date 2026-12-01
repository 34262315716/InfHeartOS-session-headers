"""Durable handoffs for local objects and safe generation configurations.

Run these methods only from the main-thread card request queue. Object pointers
are resolved immediately, then replaced by the existing space provenance IDs.
Configuration history contains only the preset allowlist, never draft assets.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from types import MappingProxyType

from ..core.source_locations import normalize_source_locations
from . import presets


def _parameter_snapshot(value):
    if not isinstance(value, Mapping) or len(value) > 128:
        raise presets.PresetError("Invalid saved configuration result")
    result = dict(value)
    if any(not presets._safe_name(name) or (item is not None and not presets._scalar(item))
           for name, item in result.items()):
        raise presets.PresetError("Configuration cards cannot contain prompts, assets or private data")
    return result


def serialize_configuration(undo):
    """Detach an existing successful apply record without retaining its client."""
    if not isinstance(undo, presets.PresetUndo):
        raise presets.PresetError("Invalid saved configuration result")
    preset = presets.normalize_preset(undo.preset)
    before, baseline = _parameter_snapshot(undo.before), _parameter_snapshot(undo.baseline)
    if set(before) != set(preset["parameters"]) or not set(before).issubset(baseline):
        raise presets.PresetError("Invalid saved configuration result")
    return {"version": 1, "preset": preset, "before": before, "baseline": baseline, "undone": False}


def restore_configuration(client, value):
    """Validate saved ownership, parameter definitions and both sides of undo."""
    if not isinstance(value, dict) or value.get("version") != 1 or set(value) != {
            "version", "preset", "before", "baseline", "undone"} or type(value.get("undone")) is not bool:
        raise presets.PresetError("Invalid saved configuration result")
    preset = presets.normalize_preset(value["preset"])
    before, baseline = _parameter_snapshot(value["before"]), _parameter_snapshot(value["baseline"])
    definitions = presets._validated(client, preset)
    if set(before) != set(preset["parameters"]) or set(baseline) != set(definitions):
        raise presets.PresetError("Generation model settings changed; the saved result cannot be restored")
    for parameters in (before, baseline):
        # None means a previously unset optional parameter. The original undo
        # path restores it as None; every populated value still uses real model
        # bounds and dependencies instead of trusting persisted JSON.
        populated = {name: item for name, item in parameters.items() if item is not None}
        presets._validated(client, dict(preset, parameters=populated))
    if any(baseline[name] != item for name, item in preset["parameters"].items()):
        raise presets.PresetError("Invalid saved configuration result")
    expected = dict(baseline)
    if value["undone"]:
        expected.update(before)
    if presets._baseline(client, definitions) != expected:
        raise presets.PresetError("Generation settings changed; compare before applying this result")
    return presets.PresetUndo(client, MappingProxyType(preset), MappingProxyType(before), MappingProxyType(baseline))


class CardContinuityActions:
    def _record_local_result(self, card, result):
        from ..spaces.provenance import capture_source_locations
        context = self.app.context
        requested = set(result.object_uids)
        objects = tuple(obj for obj in context.scene.objects if getattr(obj, "session_uid", None) in requested)
        if not requested or len(objects) != len(requested):
            raise ValueError("The local result objects are no longer available")
        locations = capture_source_locations(context, objects=objects, create=False)
        if (not locations or len(locations[0].get("selected", ())) != len(objects)
                or not all(locations[0].get("selected", ()))):
            raise ValueError("The local result location could not be saved")
        location = locations[0]
        entries = [dict(document_id=location["document_id"], scene_id=location["scene_id"], object_id=identifier)
                   for identifier in location["selected"]]
        return self._ensure_result_store().create(card.id, card.title, kind="objects", status="complete",
            origin={"kind": "scene", "location": deepcopy(location)}, objects=entries)

    def _local_result_action(self, record):
        locations = normalize_source_locations([record.origin.get("location")])
        if record.kind != "objects" or not locations:
            raise ValueError("The saved result location is unavailable")
        spaces = getattr(self.app, "spaces", None)
        if spaces is None or not spaces.request_locate_source(locations[0]):
            raise ValueError("The result location is busy; try again")
        return True

    def _record_configuration_result(self, card, undo):
        value = serialize_configuration(undo)
        return self._ensure_result_store().create(card.id, card.title, kind="configuration", status="complete",
            configuration=value,
            origin={"kind": "configuration", "model_identity": value["preset"]["model_identity"],
                    "model_name": value["preset"]["model_name"],
                    "generation_type": value["preset"]["generation_type"]})

    def _configuration_action(self, action, record):
        if record.kind != "configuration":
            raise presets.PresetError("This result has no reusable configuration")
        if action == "save_configuration":
            preset = presets.normalize_preset(record.configuration.get("preset"))
            return self.library.create_preset(record.title, preset)
        if action not in {"apply_configuration", "undo_configuration"}:
            raise ValueError("Unknown configuration result action")
        client = self.app.client
        undo = restore_configuration(client, record.configuration)
        previous = deepcopy(record.configuration)
        if action == "apply_configuration" and not previous["undone"]:
            return record  # Already applied; preserve the useful original undo.
        if action == "undo_configuration":
            if previous["undone"]:
                raise presets.PresetError("There is no configuration application to undo")
            presets.undo_preset(client, undo)
            record.configuration["undone"] = True
        else:
            undo = presets.apply_preset(client, undo.preset)
            record.configuration = serialize_configuration(undo)
        try:
            self._ensure_result_store().save(record)
        except Exception:
            # A failed history write must not leave the UI claiming a different
            # application state than the actual model settings.
            if action == "undo_configuration":
                presets.apply_preset(client, undo.preset)
            else:
                presets.undo_preset(client, undo)
            record.configuration = previous
            raise
        return record
