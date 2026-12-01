"""Serializable, editable production plans. No Blender or network dependency."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import hashlib
import json
import math
import re

RECIPES = ("box", "cylinder", "fence", "workbench", "mechanical_arm")
ROUTES = ("reuse", "parametric", "generate", "manual")
KINDS = ("image", "model", "video", "material")
CAPABILITIES = ("static", "modular", "mechanical", "character", "pbr", "emissive", "transparent")


def identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", value):
        raise ValueError("Plan identifiers must use 1–64 letters, digits, underscores or hyphens")
    return value


def vector(value: list | tuple, *, positive: bool = False) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError("Expected three coordinates")
    if any(type(v) not in (float, int) or not math.isfinite(v) or abs(v) > 10000 for v in value):
        raise ValueError("Coordinates must be finite and within 10000 metres")
    if positive and any(v <= 0 for v in value):
        raise ValueError("Dimensions must be positive")
    return tuple(float(v) for v in value)


@dataclass
class ThemeSlot:
    id: str
    name: str
    kind: str = "model"
    route: str = "generate"
    prompt: str = ""
    asset_id: str = ""
    recipe: str = "box"
    size: tuple[float, float, float] = (1, 1, 1)
    color: tuple[float, float, float] = (.22, .28, .32)
    capabilities: list[str] = field(default_factory=lambda: ["static"])
    dependencies: list[str] = field(default_factory=list)
    sample: bool = False
    notes: str = ""

    @classmethod
    def parse(cls, raw: dict) -> ThemeSlot:
        if not isinstance(raw, dict) or set(raw) - set(cls.__dataclass_fields__):
            raise ValueError("Invalid asset plan fields")
        if not {'id', 'name'} <= set(raw):
            raise ValueError("Each planned asset needs an ID and name")
        slot = cls(**raw)
        identifier(slot.id)
        if not isinstance(slot.name, str) or not slot.name.strip() or len(slot.name) > 160:
            raise ValueError("Each planned asset needs a name")
        if slot.kind not in KINDS or slot.route not in ROUTES or slot.recipe not in RECIPES:
            raise ValueError("Unknown asset kind, production route or module recipe")
        if not isinstance(slot.prompt, str) or len(slot.prompt) > 12000 or not isinstance(slot.notes, str) or len(slot.notes) > 4000:
            raise ValueError("Invalid asset instructions")
        if not isinstance(slot.asset_id, str) or (slot.route == "reuse" and not slot.asset_id):
            raise ValueError("Reuse requires an existing asset ID")
        if slot.route == "generate" and not slot.prompt.strip():
            raise ValueError("Generated assets need production instructions")
        if slot.route == "parametric" and slot.kind not in {"model", "material"}:
            raise ValueError("Parametric modules support models and materials")
        if slot.route == "generate" and slot.kind == "material":
            raise ValueError("PBR material assets require a parametric or manual route")
        slot.size = vector(slot.size, positive=True)
        slot.color = vector(slot.color)
        if any(not 0 <= v <= 1 for v in slot.color):
            raise ValueError("Material color channels must be between 0 and 1")
        if not isinstance(slot.capabilities, list) or any(v not in CAPABILITIES for v in slot.capabilities):
            raise ValueError("Unknown asset capability")
        if not isinstance(slot.dependencies, list) or any(not isinstance(v, str) for v in slot.dependencies):
            raise ValueError("Asset dependencies must be slot IDs")
        if type(slot.sample) is not bool:
            raise ValueError("Sample must be a boolean")
        return slot


@dataclass
class ThemeInstance:
    id: str
    slot_id: str
    location: tuple[float, float, float] = (0, 0, 0)
    rotation: tuple[float, float, float] = (0, 0, 0)
    scale: tuple[float, float, float] = (1, 1, 1)
    locked: bool = False

    @classmethod
    def parse(cls, raw: dict) -> ThemeInstance:
        if not isinstance(raw, dict) or set(raw) - set(cls.__dataclass_fields__):
            raise ValueError("Invalid scene instance fields")
        if not {'id', 'slot_id'} <= set(raw):
            raise ValueError("Each scene instance needs an ID and asset slot")
        item = cls(**raw)
        identifier(item.id)
        identifier(item.slot_id)
        item.location, item.rotation, item.scale = vector(item.location), vector(item.rotation), vector(item.scale, positive=True)
        if type(item.locked) is not bool:
            raise ValueError("Instance lock must be a boolean")
        return item


@dataclass
class ThemeScene:
    id: str
    name: str
    instances: list[ThemeInstance]
    assembly: bool = False

    @classmethod
    def parse(cls, raw: dict) -> ThemeScene:
        if not isinstance(raw, dict) or set(raw) - {"id", "name", "instances", "assembly"}:
            raise ValueError("Invalid scene plan fields")
        identifier(raw.get("id", ""))
        if not isinstance(raw.get("name"), str) or not raw["name"].strip():
            raise ValueError("Scenes need a name")
        items = raw.get("instances")
        if not isinstance(items, list) or not 1 <= len(items) <= 128:
            raise ValueError("Scenes require 1–128 instances")
        instances = [ThemeInstance.parse(item) for item in items]
        if len({item.id for item in instances}) != len(instances):
            raise ValueError("Duplicate instance ID")
        if type(raw.get("assembly", False)) is not bool:
            raise ValueError("Assembly must be a boolean")
        return cls(raw["id"], raw["name"][:160], instances, raw.get("assembly", False))


@dataclass
class ThemePlan:
    style: str
    assumptions: list[str]
    slots: list[ThemeSlot]
    scenes: list[ThemeScene]

    @classmethod
    def parse(cls, raw: dict) -> ThemePlan:
        if not isinstance(raw, dict) or set(raw) != {"style", "assumptions", "slots", "scenes"}:
            raise ValueError("Expected style, assumptions, slots and scenes")
        if not isinstance(raw["style"], str) or not raw["style"].strip() or len(raw["style"]) > 12000:
            raise ValueError("The plan needs a style specification")
        if not isinstance(raw["assumptions"], list) or len(raw["assumptions"]) > 24 or any(not isinstance(v, str) or len(v) > 1000 for v in raw["assumptions"]):
            raise ValueError("Invalid plan assumptions")
        if not isinstance(raw["slots"], list) or not 1 <= len(raw["slots"]) <= 64:
            raise ValueError("Plan 1–64 assets per batch")
        if not isinstance(raw["scenes"], list) or len(raw["scenes"]) > 12:
            raise ValueError("Plan at most 12 scenes or assemblies per batch")
        slots = [ThemeSlot.parse(item) for item in raw["slots"]]
        keys = {item.id for item in slots}
        if len(keys) != len(slots):
            raise ValueError("Duplicate planned asset ID")
        visited: set[str] = set()
        pending: set[str] = set()
        by_id = {item.id: item for item in slots}

        def visit(key: str) -> None:
            if key not in keys:
                raise ValueError("Unknown asset dependency")
            if key in pending:
                raise ValueError("Asset dependencies contain a cycle")
            if key in visited:
                return
            pending.add(key)
            for dep in by_id[key].dependencies:
                visit(dep)
            pending.remove(key)
            visited.add(key)

        for key in keys:
            visit(key)
        scenes = [ThemeScene.parse(item) for item in raw["scenes"]]
        if len({scene.id for scene in scenes}) != len(scenes):
            raise ValueError("Duplicate scene ID")
        if any(item.slot_id not in keys for scene in scenes for item in scene.instances):
            raise ValueError("Scene references an unknown planned asset")
        if any(by_id[item.slot_id].kind not in {"model", "material"} for scene in scenes for item in scene.instances):
            raise ValueError("Scenes can only instantiate models or material samples")
        return cls(raw["style"], list(raw["assumptions"]), slots, scenes)

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self)))

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def slot(self, key: str) -> ThemeSlot:
        for item in self.slots:
            if item.id == key:
                return item
        raise ValueError("Unknown planned asset: " + key)


PLAN_EXAMPLE = {
    "style": "Industrial modules, metre scale, shared dark painted steel",
    "assumptions": ["Static scene; mechanical arm is a pivot-rig sample, not a production character rig"],
    "slots": [
        dict(id="module", name="Wall module", kind="model", route="parametric", recipe="box", size=[4, .2, 3], sample=True),
        dict(id="arm", name="Mechanical arm", kind="model", route="parametric", recipe="mechanical_arm", size=[1, 1, 2], capabilities=["mechanical"], sample=True),
    ],
    "scenes": [dict(id="workstation", name="Workstation", assembly=True, instances=[dict(id="wall-1", slot_id="module"), dict(id="arm-1", slot_id="arm", location=[0, 2, 0])])],
}
