"""Saved location values and immutable map cards; no GUI or Blender imports."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from typing import Any


@dataclass(frozen=True)
class SpaceCard:
    id: str
    name: str
    cover: Any = None
    current: bool = False
    object_count: int = 0
    group_id: str = ""
    position: tuple[float, float] = (0.0, 0.0)
    media_counts: tuple[tuple[str, int], ...] = ()
    task_count: int = 0
    writable: bool = True


@dataclass(frozen=True)
class SpaceGroup:
    id: str
    name: str


@dataclass(frozen=True)
class SpaceRelation:
    id: str
    source_id: str
    target_id: str
    kind: str = "workflow"
    label: str = ""
    count: int = 1
    valid: bool = True


@dataclass(frozen=True)
class SpaceTask:
    key: str
    scene_id: str
    title: str
    status: str
    task_id: str = ""
    source_locations: tuple = ()
    kind: str = "generation"

    @property
    def target_id(self):
        return self.task_id


@dataclass(frozen=True)
class PortalInfo:
    board_id: str
    target_id: str
    target_name: str = ""
    valid: bool = False


@dataclass(frozen=True)
class ViewSnapshot:
    rotation: tuple = (0.880476, 0.279848, -0.115917, -0.364705)
    location: tuple = (0.0, 0.0, 0.0)
    distance: float = 10.0
    perspective: str = "PERSP"
    lens: float = 50.0
    camera_zoom: float = 0.0
    camera_offset: tuple = (0.0, 0.0)
    lock_rotation: bool = False
    use_local_camera: bool = False
    camera_id: str = ""


@dataclass(frozen=True)
class LocationSnapshot:
    scene_id: str
    scene_name: str = ""
    view_layer: str = ""
    selected: tuple[str, ...] = ()
    active: str = ""
    view: ViewSnapshot = field(default_factory=ViewSnapshot)

    def to_json(self):
        return json.dumps(asdict(self), ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, value, scene_id):
        """A malformed custom property must not break navigation or run code."""
        try:
            data = json.loads(value)
            if not isinstance(data, dict) or data.get("scene_id") != scene_id:
                return None
            view = data.get("view", {})
            if not isinstance(view, dict):
                return None
            defaults = ViewSnapshot()
            values = {}
            for key, size in (("rotation", 4), ("location", 3), ("camera_offset", 2)):
                vector = tuple(float(item) for item in view.get(key, getattr(defaults, key)))
                if len(vector) != size or not all(math.isfinite(item) for item in vector):
                    return None
                values[key] = vector
            if sum(item * item for item in values["rotation"]) < 1e-12:
                return None
            for key in ("distance", "lens", "camera_zoom"):
                number = float(view.get(key, getattr(defaults, key)))
                if not math.isfinite(number) or (key != "camera_zoom" and number <= 0):
                    return None
                values[key] = number
            perspective = view.get("perspective", "PERSP")
            if perspective not in {"PERSP", "ORTHO", "CAMERA"}:
                return None
            values.update(perspective=perspective, camera_id=str(view.get("camera_id", "")),
                          lock_rotation=bool(view.get("lock_rotation", False)),
                          use_local_camera=bool(view.get("use_local_camera", False)))
            selected = data.get("selected", [])
            if not isinstance(selected, list) or not all(isinstance(item, str) for item in selected):
                return None
            return cls(scene_id=scene_id, scene_name=str(data.get("scene_name", "")),
                       view_layer=str(data.get("view_layer", "")), selected=tuple(selected),
                       active=str(data.get("active", "")), view=ViewSnapshot(**values))
        except (TypeError, ValueError, OverflowError):
            return None


@dataclass(frozen=True)
class SpaceRequest:
    action: str
    source_id: str
    target_id: str = ""
    board_id: str = ""
    name: str = ""
    data: Any = None
