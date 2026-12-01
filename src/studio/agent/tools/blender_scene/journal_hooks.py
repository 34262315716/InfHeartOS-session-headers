"""The task journal's Blender side: snapshots of what a step changed, and recording scene tools' edits.

Runs on Blender's main thread.

- ``before_tool`` reads the scene before a scene-changing tool runs:
  - the names of the scene's objects;
  - a fingerprint of each object;
  - the objects the call names or the selection holds. These are kept in a snapshot the first time
    the task touches them, so the replay can show them as they were.
- ``after_tool`` compares the scene with that reading: what changed, what was made and what was
  removed. It writes the changed and new objects to a snapshot of their own and records the entry.
- Demo steps and the user's own changes on the stage record through ``record_step``
  (``component/demo_player.py``).
- While several heroes build at once, what a hero's step made becomes that hero's own
  (``visibility/crew.py``), by the names Blender gave it.

Snapshots are ``.blend`` files that hold only the given objects and what they need
(``bpy.data.libraries.write``, with absolute paths so images stay found). They are written to the
system temp folder, in one directory per Blender process. Together they stay under ``MAX_BYTES``:
the oldest files go first, and the replay shows an object whose file is gone in its nearest kept
state. Nothing here changes the scene, except that an object in edit mode syncs its mesh before it
is read.
"""
from __future__ import annotations

from array import array
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from ...visibility.crew import CREW
from ...visibility.journal import JOURNAL, JournalStep, Point3
from .json_types import JsonValue
from .spec import ToolOutcome

if TYPE_CHECKING:
    from bpy.types import Object
    from mathutils import Vector

# Scene tools that change the scene; their edits are journaled.
EDIT_TOOLS = frozenset({"apply_scene_changes", "edit_scene_data", "edit_mesh_objects", "edit_node_graph",
                        "edit_scene_settings", "edit_keyframes", "create_scene_from_reference"})
MAX_BYTES = 1 << 30
# A step whose objects hold more vertices than this is journaled without a snapshot.
MAX_VERTICES = 2_000_000
# Another process's snapshot folder this old is left over from a Blender that quit.
_STALE_SECONDS = 6 * 3600
_MAX_CANDIDATES = 32
_MAX_NAMES = 64
# A tool step keeps its call's arguments (bounded) so the replay can say what it did in the user's language.
_MAX_ARGUMENTS = 4096
_ERRORS = (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError, KeyError, OSError)
# The journal never stops a tool; what goes wrong is reported here (the add-on sets its logger).
report: Callable[[str], None] = lambda _message: None


def _root() -> Path:
    return Path(tempfile.gettempdir()) / "infheartos-replay" / str(os.getpid())


class Snapshots:
    """The snapshot files of this Blender process, oldest first, with their sizes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._files: OrderedDict[str, int] = OrderedDict()
        self._next = 0
        self._pruned = False

    def _prune(self) -> None:
        """Once per process: the folders earlier Blender processes left (they quit without cleaning up) go."""
        if self._pruned:
            return
        self._pruned = True
        parent, mine = _root().parent, _root().name
        cutoff = time.time() - _STALE_SECONDS
        try:
            folders = [item for item in parent.iterdir() if item.is_dir() and item.name != mine]
        except OSError:
            return
        for folder in folders:
            try:
                if folder.stat().st_mtime < cutoff:
                    shutil.rmtree(folder, ignore_errors=True)
            except OSError:
                continue

    def write(self, session_id: str, label: str, names: tuple[str, ...]) -> str:
        """Write the objects ``names`` (and what they need) to a new file; returns its path ("" for none)."""
        import bpy  # Blender-only; the tool registry also loads outside Blender.

        objects = {bpy.data.objects[name] for name in names if name in bpy.data.objects}
        objects = {obj for obj in objects if obj.library is None}
        if not objects:
            return ""
        vertices = 0
        for obj in objects:
            if obj.type == "MESH" and obj.data is not None:
                if obj.mode == "EDIT":
                    # Edit mode keeps its changes in the edit mesh until it is synced.
                    obj.update_from_editmode()
                vertices += len(obj.data.vertices)
        if vertices > MAX_VERTICES:
            report(f"A step's objects are too large for a snapshot ({vertices} vertices)")
            return ""
        with self._lock:
            self._next += 1
            number = self._next
        self._prune()
        folder = _root() / (str(abs(hash(session_id)) % 10 ** 8))
        try:
            folder.mkdir(parents=True, exist_ok=True)
            path = str(folder / f"{number:05d}-{label}.blend")
            bpy.data.libraries.write(path, objects, path_remap="ABSOLUTE", fake_user=True, compress=True)
            size = os.path.getsize(path)
        except _ERRORS:
            report("A step snapshot could not be written")
            return ""
        with self._lock:
            self._files[path] = size
            total = sum(self._files.values())
            stale = []
            while total > MAX_BYTES and len(self._files) > 1:
                old, old_size = self._files.popitem(last=False)
                total -= old_size
                stale.append(old)
        self._delete(stale)
        return path

    def drop(self, paths: tuple[str, ...]) -> None:
        with self._lock:
            for path in paths:
                self._files.pop(path, None)
        self._delete(list(paths))

    def clear(self) -> None:
        with self._lock:
            self._files.clear()
        shutil.rmtree(_root(), ignore_errors=True)

    @staticmethod
    def _delete(paths: list[str]) -> None:
        for path in paths:
            try:
                os.remove(path)
            except OSError:
                pass

    @property
    def total(self) -> int:
        with self._lock:
            return sum(self._files.values())


SNAPSHOTS = Snapshots()
JOURNAL.on_drop = SNAPSHOTS.drop


def object_center(name: str) -> Point3 | None:
    """The middle of an object's bounds in world space."""
    import bpy  # Blender-only; the tool registry also loads outside Blender.

    obj = bpy.data.objects.get(name)
    if obj is None:
        return None
    try:
        corners = [obj.matrix_world @ _vector(corner) for corner in obj.bound_box]
    except _ERRORS:
        return None
    if not corners:
        return tuple(obj.matrix_world.translation)
    return tuple(sum(corner[axis] for corner in corners) / len(corners) for axis in range(3))


def _vector(values: tuple[float, float, float]) -> Vector:
    from mathutils import Vector  # Blender-only; the tool registry also loads outside Blender.

    return Vector(values)


def _fingerprint(obj: Object, deep: bool) -> tuple:
    """What a change to the object would show in: its place, its data and shape, modifiers and materials."""
    matrix = tuple(round(value, 5) for row in obj.matrix_world for value in row)
    shape: tuple = ()
    data = obj.data
    if data is not None:
        shape = (data.as_pointer(),)
        if obj.type == "MESH":
            if deep and obj.mode == "EDIT":
                obj.update_from_editmode()
            shape += (len(data.vertices), len(data.polygons))
            if deep and len(data.vertices):
                values = array("f", bytes(4 * 3 * len(data.vertices)))
                data.vertices.foreach_get("co", values)
                shape += (round(sum(values), 4), round(sum(values[::5]), 4), round(sum(values[1::3]), 4))
    modifiers = tuple((modifier.name, modifier.type, modifier.show_viewport) for modifier in obj.modifiers)
    materials = tuple(slot.material.name if slot.material is not None else "" for slot in obj.material_slots)
    parent = obj.parent.name if obj.parent is not None else ""
    return matrix, shape, modifiers, materials, parent, obj.hide_viewport


def _scene_objects() -> dict[str, Object]:
    import bpy  # Blender-only; the tool registry also loads outside Blender.

    scene = bpy.context.scene
    return {obj.name: obj for obj in scene.objects} if scene is not None else {}


def _named(values: JsonValue, known: dict[str, Object], found: list[str]) -> None:
    """Object names anywhere in a call's arguments, in order."""
    if len(found) >= _MAX_CANDIDATES:
        return
    if isinstance(values, str):
        if values in known and values not in found:
            found.append(values)
    elif isinstance(values, Mapping):
        for value in values.values():
            _named(value, known, found)
    elif isinstance(values, (list, tuple)):
        for value in values:
            _named(value, known, found)


def capture_before(session_id: str, names: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
    """Keep the objects the task has not touched yet as they are now: (snapshot, the names in it)."""
    import bpy  # Blender-only; the tool registry also loads outside Blender.

    fresh = tuple(name for name in JOURNAL.first_touch(session_id, names) if name in bpy.data.objects)
    if not fresh:
        return "", ()
    return SNAPSHOTS.write(session_id, "before", fresh), fresh


@dataclass(frozen=True)
class ToolReading:
    """The scene as a scene-changing tool found it."""

    session_id: str
    tool: str
    actor: str
    speaker: dict
    arguments: str
    names: frozenset[str]
    prints: dict[str, tuple]
    candidates: tuple[str, ...]
    before: str = ""
    before_objects: tuple[str, ...] = ()


def before_tool(session_id: str, tool_name: str, values: Mapping[str, JsonValue], *, actor: str = "",
                speaker: dict | None = None, arguments: str = "") -> ToolReading | None:
    """Read the scene before a scene-changing tool runs (``None`` for any other tool)."""
    if not session_id or tool_name not in EDIT_TOOLS:
        return None
    try:
        import bpy  # Blender-only; the tool registry also loads outside Blender.

        objects = _scene_objects()
        found: list[str] = []
        _named(dict(values), objects, found)
        view_layer = bpy.context.view_layer
        selected = [obj.name for obj in view_layer.objects if obj.select_get(view_layer=view_layer)][:_MAX_CANDIDATES]
        active = view_layer.objects.active
        candidates = tuple(dict.fromkeys([*found, *selected, *([active.name] if active is not None else [])]))
        candidates = candidates[:_MAX_CANDIDATES]
        prints = {name: _fingerprint(obj, name in candidates) for name, obj in objects.items()}
        before, before_objects = capture_before(session_id, candidates)
        return ToolReading(session_id, tool_name, actor, dict(speaker or {}), arguments[:_MAX_ARGUMENTS],
                           frozenset(objects), prints, candidates, before, before_objects)
    except _ERRORS:
        report(f"The journal could not read the scene before {tool_name}")
        return None


def _outcome_names(outcome: ToolOutcome) -> list[str]:
    data = outcome.data if not outcome.is_error else None
    names: list[str] = []
    if not isinstance(data, Mapping):
        return names
    for key in ("changed", "created", "objects"):
        entries = data.get(key)
        if not isinstance(entries, (list, tuple)):
            continue
        for entry in entries[:_MAX_NAMES]:
            name = entry.get("name") if isinstance(entry, Mapping) else entry
            if isinstance(name, str) and name not in names:
                names.append(name)
    return names


def after_tool(reading: ToolReading | None, outcome: ToolOutcome | None) -> JournalStep | None:
    """Journal what a scene-changing tool did, compared with how it found the scene."""
    if reading is None or outcome is None or outcome.is_error:
        return None
    try:
        objects = _scene_objects()
        names = frozenset(objects)
        created = tuple(sorted(names - reading.names))[:_MAX_NAMES]
        removed = tuple(sorted(reading.names - names))[:_MAX_NAMES]
        changed = [name for name in reading.names & names
                   if _fingerprint(objects[name], name in reading.candidates) != reading.prints.get(name)]
        changed += [name for name in _outcome_names(outcome) if name in names and name not in changed
                    and name not in created]
        changed = changed[:_MAX_NAMES]
        if not (changed or created or removed):
            return None
        snapshot = SNAPSHOTS.write(reading.session_id, "tool", tuple(changed) + created)
        first = (created or tuple(changed))[0] if (created or changed) else ""
        CREW.claim(reading.session_id, reading.actor, created)
        return JOURNAL.record(reading.session_id, "tool", "", actor=reading.actor, speaker=reading.speaker,
                              action=reading.tool, arguments=reading.arguments, objects=tuple(changed), created=created,
                              removed=removed, snapshot=snapshot, before=reading.before,
                              before_objects=reading.before_objects, target=object_center(first) if first else None)
    except _ERRORS:
        report(f"The journal could not record {reading.tool}")
        return None


def record_step(session_id: str, kind: str, caption: str, *, actor: str = "", speaker: dict | None = None,
                objects: tuple[str, ...] = (), created: tuple[str, ...] = (), before: str = "",
                before_objects: tuple[str, ...] = (), target: Point3 | None = None,
                **details: str | bool | tuple | None) -> JournalStep | None:
    """Journal a step that changed ``objects`` (and made ``created``): its snapshot is written now."""
    try:
        snapshot = SNAPSHOTS.write(session_id, kind, tuple(dict.fromkeys(objects + created))) if (
            objects or created) else ""
        if target is None:
            first = (created or objects)[0] if (created or objects) else ""
            target = object_center(first) if first else None
        if kind != "user":
            CREW.claim(session_id, actor, created)
        return JOURNAL.record(session_id, kind, caption, actor=actor, speaker=speaker, objects=objects,
                              created=created, snapshot=snapshot, before=before, before_objects=before_objects,
                              target=target, **details)
    except _ERRORS:
        report("The journal could not record a step")
        return None


def scene_names() -> frozenset[str]:
    """The names of the current scene's objects (to tell what a step made)."""
    try:
        return frozenset(_scene_objects())
    except _ERRORS:
        return frozenset()


__all__ = ["EDIT_TOOLS", "MAX_BYTES", "SNAPSHOTS", "Snapshots", "ToolReading", "after_tool", "before_tool",
           "capture_before", "object_center", "record_step", "scene_names"]
