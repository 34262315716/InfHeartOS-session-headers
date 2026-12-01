"""Generation placeholder objects: each working placeholder stands in the scene as a light object.

A model's or a splat's placeholder is a box mesh (a unit cube on its bottom centre, scaled to its size), a picture's
or a clip's a board mesh (one unit tall, as wide as its aspect, facing -Y, marked a board so the layer tools order it
and the board tools snap it). They live in the "Generation placeholder" collection, draw as wire, never render, and
carry their placeholder's id (``utils/canvas_type.PLACEHOLDER_PROP``). The user selects, moves, turns and scales them
with BAS Transform, aligns, arranges and layers them with the align bar, and snaps them like any object; the result
lands where the object stands (``generation_landing.land``).

``PlaceholderObjects.sync`` keeps the objects and the registry (``core/generation_placeholders.py``) together on
Blender's main thread:

* a new working placeholder gets its object, in its submission's row (``core/generation_placeholders.row_layout``):
  left to right along world X, standing on the ground in 3D or bottoms aligned on the front plane in board mode, a
  new row to the right of the placeholders already standing;
* the object's pose becomes the placeholder's (``Placeholders.pose``);
* a deleted object closes its placeholder as its × does (the result stays in the generation history), and an
  undo that brings it back opens it again;
* a placeholder that stopped working loses its object;
* after a file opens, objects saved with a task id follow their task again; the others go.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace

import bpy
from bpy.app.handlers import persistent
from mathutils import Matrix

from ...i18n import _T
from ...i18n.translations.agent_guide import CONTEXT as GUIDE_TCTX
from ...logger import logger
from ...utils.canvas_type import (PLACEHOLDER_BOARD_PROP, PLACEHOLDER_COLLECTION_PROP, PLACEHOLDER_PROP,
                                  is_canvas_object)
from ...property.transform_tool_props import bas_transform_pro_props
from ..agent.project_context import capture_guard
from ..core.generation_placeholders import (MANUAL_OWNER, PLACEHOLDERS, VIEW, Placeholder, ViewAnchor, footprint,
                                            local_corners, placeholder_matrix, row_layout, row_spacing)

COLLECTION_PROP = PLACEHOLDER_COLLECTION_PROP
TASK_PROP = "bas_generation_task"
KIND_PROP = "bas_generation_kind"
NAME_PROP = "bas_generation_name"
ASPECT_PROP = "bas_generation_aspect"
ROW_PROP = "bas_generation_row"
# A copy the user made of a placeholder object (the same result lands there too); the original has none.
COPY_PROP = "bas_generation_copy"
# How far in front of the boards a new row stands in board mode (the layer tools' step).
LAYER_STEP = .1
# The faces of a box in ``bound_box`` corner order.
_BOX_FACES = ((0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (3, 2, 6, 7), (0, 3, 7, 4), (1, 5, 6, 2))
# Set by Blender's handlers: "load" after a file opened (the objects are another file's), "undo" after undo or redo.
_RESCAN: set[str] = set()


@persistent
def _after_load(_path: str = "", _unused: None = None) -> None:
    _RESCAN.add("load")


@persistent
def _after_undo(_scene: bpy.types.Scene | None = None, _unused: None = None) -> None:
    _RESCAN.add("undo")


def register_handlers() -> None:
    # A file opened before the add-on started may hold placeholder objects saved mid-generation.
    _RESCAN.add("load")
    for handlers, handler in ((bpy.app.handlers.load_post, _after_load), (bpy.app.handlers.undo_post, _after_undo),
                              (bpy.app.handlers.redo_post, _after_undo)):
        if handler not in handlers:
            handlers.append(handler)


def unregister_handlers() -> None:
    for handlers, handler in ((bpy.app.handlers.load_post, _after_load), (bpy.app.handlers.undo_post, _after_undo),
                              (bpy.app.handlers.redo_post, _after_undo)):
        while handler in handlers:
            handlers.remove(handler)


def flat(matrix: Matrix) -> tuple[float, ...]:
    """A 4×4 matrix as 16 numbers, row by row."""
    return tuple(float(value) for row in matrix for value in row)


def as_matrix(values: tuple[float, ...]) -> Matrix:
    return Matrix((values[0:4], values[4:8], values[8:12], values[12:16]))


def placeholder_collection(scene: bpy.types.Scene, *, create: bool = True) -> bpy.types.Collection | None:
    """The "Generation placeholder" collection, linked to ``scene`` (made when ``create``)."""
    found = next((collection for collection in bpy.data.collections if collection.get(COLLECTION_PROP)), None)
    if found is None:
        if not create:
            return None
        found = bpy.data.collections.new(_T("Generation placeholder", GUIDE_TCTX))
        found[COLLECTION_PROP] = 1
        found.hide_render = True
    if create and found not in scene.collection.children_recursive:
        scene.collection.children.link(found)
    return found


def _mesh(item: Placeholder, name: str) -> bpy.types.Mesh:
    mesh = bpy.data.meshes.new(name)
    corners = local_corners(item)
    mesh.from_pydata([tuple(corner) for corner in corners], [], [(0, 1, 2, 3)] if item.board else list(_BOX_FACES))
    mesh.update()
    return mesh


def is_proxy_of(obj: bpy.types.Object | None, identifier: str) -> bool:
    try:
        return obj is not None and str(obj.get(PLACEHOLDER_PROP, "")) == identifier
    except ReferenceError:
        return False


def _remove(obj: bpy.types.Object) -> None:
    mesh = obj.data if obj.type == "MESH" else None
    bpy.data.objects.remove(obj, do_unlink=True)
    if mesh is not None and mesh.users == 0:
        bpy.data.meshes.remove(mesh)


def _width(item: Placeholder) -> float:
    return item.size * item.aspect if item.board else item.size


def _height(item: Placeholder) -> float:
    return item.size


class PlaceholderObjects:
    """The placeholder objects of the open file, by placeholder id."""

    def __init__(self) -> None:
        # The object's name by placeholder id (names survive undo; objects do not).
        self._names: dict[str, str] = {}
        # Placeholders whose object stood in this file: a missing one was deleted (or undone away).
        self._made: set[str] = set()
        # The gap between the placeholders of each row, as its first members set it.
        self._gaps: dict[str, float] = {}
        # Each placeholder's objects by name, original first, in the order they came (copies take over in turn).
        self._order: dict[str, list[str]] = {}
        # The placeholder objects by placeholder id, from one walk over the file's objects, kept while nothing in
        # the file changed (``_index_key``): twenty placeholders in a large scene walk it once a frame, not twenty
        # times.
        self._index: dict[str, list[bpy.types.Object]] = {}
        self._index_key: tuple[int, int] | None = None
        # Each placeholder's objects as ``all_of`` sorted them since that walk: a frame asks for a placeholder's
        # object, matrix and copies, and three hundred placeholders would sort their objects a thousand times.
        self._resolved: dict[str, list[bpy.types.Object]] = {}

    # ------------------------------------------------------------------ lookup

    def _indexed(self) -> dict[str, list[bpy.types.Object]]:
        """The placeholder objects standing in the open scene, by placeholder id: one walk over the scene's objects
        a frame (a copy, a delete, an undo all show on the next one). ``Object.users_scene`` and a lookup by name
        each walk the whole file, so they are not used per placeholder."""
        # Objects this view makes or removes keep the index current themselves (``_create``, ``remove``).
        key = (len(bpy.data.objects), _frame_serial())
        if key != self._index_key:
            index: dict[str, list[bpy.types.Object]] = {}
            scene = bpy.context.scene
            for obj in _proxies(scene.objects if scene is not None else ()):
                index.setdefault(str(obj.get(PLACEHOLDER_PROP, "")), []).append(obj)
            self._index, self._index_key, self._resolved = index, key, {}
        return self._index

    def all_of(self, identifier: str) -> list[bpy.types.Object]:
        """Every object of the placeholder in the scene: the original first, then its copies oldest first (the user
        duplicated it: the same result lands at each)."""
        try:
            index = self._indexed()
            cached = self._resolved.get(identifier)
            if cached is not None and all(is_proxy_of(obj, identifier) for obj in cached):
                return list(cached)
            found = [obj for obj in index.get(identifier, ()) if is_proxy_of(obj, identifier)]
        except ReferenceError:
            # An object of the index was removed since: walk again.
            self._index_key = None
            found = [obj for obj in self._indexed().get(identifier, ()) if is_proxy_of(obj, identifier)]
        self._resolved[identifier] = found
        if not found:
            return []
        order = {name: index for index, name in enumerate(self._order.get(identifier, ()))}
        found.sort(key=lambda obj: (order.get(obj.name, len(order)), int(obj.session_uid)))
        self._order[identifier] = [obj.name for obj in found]
        return list(found)

    def find(self, identifier: str) -> bpy.types.Object | None:
        """The placeholder's original object in the open scene (after it went, its oldest copy), or None."""
        name = self._names.get(identifier, "")
        objects = self.all_of(identifier)
        original = next((obj for obj in objects if obj.name == name), None)
        if original is not None:
            return original
        if identifier not in self._made:
            return None
        if not objects:
            return None
        # Renamed by the user, or the original went and its oldest copy takes over.
        self._names[identifier] = objects[0].name
        return objects[0]

    def copies(self, identifier: str) -> list[bpy.types.Object]:
        """The placeholder's copies (every object but the original), each marked a copy (its corner badge)."""
        original = self.find(identifier)
        if original is None:
            return []
        if original.get(COPY_PROP):
            # The original went and this copy took over: it is the original now.
            del original[COPY_PROP]
        found = [obj for obj in self.all_of(identifier) if obj != original]
        for obj in found:
            if not obj.get(COPY_PROP):
                obj[COPY_PROP] = 1
        return found

    def matrix(self, identifier: str) -> tuple[float, ...] | None:
        """The world matrix of the placeholder's object, while it stands in the scene."""
        obj = self.find(identifier)
        return None if obj is None else flat(obj.matrix_world)

    def visible(self, identifier: str) -> bool:
        """Whether the placeholder's object shows in the view (an object the user hid or deleted hides its
        effect)."""
        obj = self.find(identifier)
        if obj is None:
            return identifier not in self._made
        return shows(obj)

    # ------------------------------------------------------------------ keeping objects and placeholders together

    def sync(self, context: bpy.types.Context, alive: Callable[[str], bool]) -> bool:
        """Make, follow and remove placeholder objects; True when the scene changed (an undo step was pushed,
        unless an undo, a redo or a load just ran). ``alive`` says whether a generation task is still known and not
        failed (a saved object follows it)."""
        if context.scene is None:
            return False
        changed = settling = False
        if _RESCAN:
            kinds = set(_RESCAN)
            _RESCAN.clear()
            self._rescan(load="load" in kinds, alive=alive)
            # Objects were removed or followed their task again under a new id: walk the scene anew.
            self._index_key = None
            # What follows an undo, a redo or a load joins the next undo step: a step now would end the redo.
            settling = True
        undone = settling
        fresh: list[Placeholder] = []
        again: list[Placeholder] = []
        for item in PLACEHOLDERS.all():
            if item.attached or not PLACEHOLDERS.same_file(item.id):
                # A material's box is its object's own bounds, a panorama's a label: neither has an object.
                continue
            obj = self.find(item.id)
            if item.working:
                if obj is not None:
                    PLACEHOLDERS.pose(item.id, flat(obj.matrix_world))
                    PLACEHOLDERS.set_copies(item.id, tuple(flat(copy.matrix_world) for copy in self.copies(item.id)))
                elif item.id in self._made and undone:
                    # An undo took away the step that made it: it stands again where it last stood.
                    again.append(item)
                elif item.id in self._made:
                    # The user deleted it: as its ×, the result is generated and kept in the history only.
                    self._made.discard(item.id)
                    PLACEHOLDERS.drop(item.id)
                else:
                    fresh.append(item)
            elif obj is not None:
                if item.dropped and item.ended < 0:
                    # An undo brought back a deleted placeholder's object: it works again.
                    PLACEHOLDERS.restore(item.id)
                    self._made.add(item.id)
                    continue
                self.remove(item.id)
                changed = True
        known = {item.id for item in PLACEHOLDERS.all()}
        for identifier in [key for key in self._names if key not in known]:
            # Its placeholder is gone (its conversation was cleared): so is its object.
            changed = self.remove(identifier) or changed
        if again:
            collection = placeholder_collection(context.scene)
            for item in again:
                self._create(collection, item, placeholder_matrix(item))
            changed = True
        if fresh:
            self._make(context, fresh)
            changed = True
        if changed and not settling:
            try:
                bpy.ops.ed.undo_push(message="Generation placeholder")
            except RuntimeError as error:
                logger.debug("No undo step for the generation placeholders: %s", error)
        return changed

    def remove(self, identifier: str) -> bool:
        """Remove the placeholder's objects, its copies too (its result landed, it failed, or the user closed it)."""
        objects = self.all_of(identifier)
        self._made.discard(identifier)
        self._names.pop(identifier, None)
        self._order.pop(identifier, None)
        if not objects:
            return False
        collections = {collection for obj in objects for collection in obj.users_collection}
        self._index.pop(identifier, None)
        self._resolved.pop(identifier, None)
        for obj in objects:
            _remove(obj)
        for collection in collections:
            if collection.get(COLLECTION_PROP) and not collection.all_objects:
                # The last placeholder went: so does its collection, until the next one.
                bpy.data.collections.remove(collection)
        return True

    def forget(self) -> None:
        self._names.clear()
        self._made.clear()
        self._gaps.clear()
        self._order.clear()
        self._index, self._index_key, self._resolved = {}, None, {}

    # ------------------------------------------------------------------ making objects in rows

    def _make(self, context: bpy.types.Context, items: list[Placeholder]) -> None:
        collection = placeholder_collection(context.scene)
        anchor = VIEW.get()
        rows: dict[str, list[Placeholder]] = {}
        for item in sorted(items, key=lambda value: (value.started, value.index)):
            rows.setdefault(item.row, []).append(item)
        for row, members in rows.items():
            loose = [item for item in members if not item.fixed]
            spots = self._row_spots(context, row, loose, anchor)
            for item in members:
                matrix = list(placeholder_matrix(item))
                if item.id in spots:
                    matrix[3], matrix[7], matrix[11] = spots[item.id]
                self._create(collection, item, tuple(matrix))

    def _standing(self, *, row: str = "") -> list[tuple[Placeholder, tuple[float, ...]]]:
        """Working placeholders whose object stands in this file (of ``row`` only, when given), with its matrix."""
        found = []
        for item in PLACEHOLDERS.all():
            if not item.working or item.fixed or item.attached or (row and item.row != row):
                continue
            matrix = self.matrix(item.id)
            if matrix is not None:
                found.append((item, matrix))
        return found

    def _row_spots(self, context: bpy.types.Context, row: str, items: list[Placeholder],
                   anchor: ViewAnchor) -> dict[str, tuple[float, float, float]]:
        """Where each new placeholder of ``row`` stands (its bottom centre): after its row's standing ones, or as a
        new row to the right of everything standing, or else in the middle of the view. In 3D the row stands on
        the ground; in board mode on the front plane, bottoms aligned, in front of the boards there."""
        if not items:
            return {}
        widths = [_width(item) for item in items]
        mates = self._standing(row=row)
        others = mates or self._standing()
        if others:
            after = max(footprint_of(item, matrix)[1] for item, matrix in others)
            last = max(others, key=lambda pair: footprint_of(*pair)[1])[1]
            base_y = last[7]
            base_z = last[11] if anchor.board or mates else 0.
            # A row keeps the gap its first members set, however its later members trickle in.
            gap = self._gaps.setdefault(row, row_spacing([_width(item) for item, _matrix in mates] + widths))
            xs = row_layout(widths, after=after, gap=gap if mates else None)
        else:
            if anchor.board:
                base_y = _front_of_boards(context)
                base_z = anchor.centre[2] - max(_height(item) for item in items) * .5
            else:
                base_y, base_z = anchor.centre[1], 0.
            self._gaps[row] = row_spacing(widths)
            xs = row_layout(widths, centre=anchor.centre[0])
        return {item.id: (x, base_y, base_z) for item, x in zip(items, xs)}

    def _create(self, collection: bpy.types.Collection, item: Placeholder, matrix: tuple[float, ...]) -> None:
        name = f"{_T('Generation placeholder', GUIDE_TCTX)} · {item.name}"
        obj = bpy.data.objects.new(name, _mesh(item, name))
        obj[PLACEHOLDER_PROP] = item.id
        obj[TASK_PROP] = item.task_id
        obj[KIND_PROP] = item.kind
        obj[NAME_PROP] = item.name
        obj[ASPECT_PROP] = float(item.aspect)
        obj[ROW_PROP] = item.row
        if item.board:
            obj[PLACEHOLDER_BOARD_PROP] = 1
        obj.display_type = "WIRE"
        obj.hide_render = True
        obj.matrix_world = as_matrix(matrix)
        collection.objects.link(obj)
        self._names[item.id] = obj.name
        self._order[item.id] = [obj.name]
        self._made.add(item.id)
        # Made since this frame's walk: the next row lines up after it.
        self._index.setdefault(item.id, []).append(obj)
        self._resolved.pop(item.id, None)
        PLACEHOLDERS.pose(item.id, matrix)

    # ------------------------------------------------------------------ after a file opened, undo, redo

    def _rescan(self, *, load: bool, alive: Callable[[str], bool]) -> None:
        """Find the placeholder objects in the open file again: those of working placeholders stay theirs, saved
        ones whose task still runs (or finished, waiting to land) follow it again, the rest go."""
        if load:
            self.forget()
        # A task's saved objects: the first follows it again, the others are its copies (the same placeholder).
        followed: dict[str, str] = {}
        for obj in sorted(_proxies(bpy.data.objects), key=lambda value: (str(value.get(PLACEHOLDER_PROP, "")),
                                                                         bool(value.get(COPY_PROP)), value.name)):
            identifier = str(obj.get(PLACEHOLDER_PROP, ""))
            task_id = str(obj.get(TASK_PROP, ""))
            if load and task_id in followed:
                obj[PLACEHOLDER_PROP] = followed[task_id]
                continue
            item = PLACEHOLDERS.get(identifier)
            if item is not None and (item.working or (item.dropped and item.ended < 0)):
                if identifier not in self._names:
                    self._names[identifier] = obj.name
                self._made.add(identifier)
                if not PLACEHOLDERS.same_file(identifier):
                    # The file it was placed in was opened again: its result lands here.
                    PLACEHOLDERS.rebind(identifier, capture_guard())
                continue
            if load and task_id and (item is None or not item.working) and alive(task_id):
                again = self._follow(obj, task_id)
                if again is not None:
                    followed[task_id] = again.id
                continue
            _remove(obj)

    def _follow(self, obj: bpy.types.Object, task_id: str) -> Placeholder | None:
        """A saved placeholder object follows its task again: its result lands where the object stands."""
        kind = str(obj.get(KIND_PROP, "model"))
        matrix = flat(obj.matrix_world)
        board = bool(obj.get(PLACEHOLDER_BOARD_PROP))
        lengths = [obj.matrix_world.to_3x3().col[axis].length for axis in range(3)]
        size = lengths[2] if board else max(lengths)
        item = PLACEHOLDERS.track(MANUAL_OWNER, task_id, str(obj.get(NAME_PROP, "")) or obj.name,
                                  (matrix[3], matrix[7], matrix[11]), kind=kind, size=size,
                                  aspect=float(obj.get(ASPECT_PROP, 1.)), guard=capture_guard(),
                                  row=str(obj.get(ROW_PROP, "")))
        obj[PLACEHOLDER_PROP] = item.id
        PLACEHOLDERS.pose(item.id, matrix)
        if COPY_PROP in obj:
            del obj[COPY_PROP]
        self._names[item.id] = obj.name
        self._order[item.id] = [obj.name]
        self._made.add(item.id)
        return item


def footprint_of(item: Placeholder, matrix: tuple[float, ...]) -> tuple[float, float]:
    """A placeholder's left and right edges along world X where its object stands."""
    return footprint(_with_matrix(item, matrix))


def _with_matrix(item: Placeholder, matrix: tuple[float, ...]) -> Placeholder:
    return item if item.matrix == matrix else replace(item, matrix=matrix)


def _front_of_boards(context: bpy.types.Context) -> float:
    """A depth just in front of the boards in view (board mode looks along +Y), or 0 without any: a new row of
    placeholders stands on top, and the layer tools order it among them."""
    view_layer = context.view_layer
    depths = [obj.matrix_world.translation.y for obj in context.scene.objects
              if is_canvas_object(obj) and obj.visible_get(view_layer=view_layer)]
    return min(depths) - LAYER_STEP if depths else 0.


def duplicate_mode(context: bpy.types.Context) -> str:
    """How BAS Transform duplicates ("COPY" a full copy, "INSTANCE" a linked one): copies of a placeholder land the
    same way."""
    props = bas_transform_pro_props(context)
    return str(props.duplicate) if props is not None else "COPY"


def shows(obj: bpy.types.Object) -> bool:
    try:
        return obj.visible_get()
    except (ReferenceError, RuntimeError):
        return True


# Advanced once a frame by the scene view (``next_frame``): placeholder lookups within one frame share one walk.
_FRAME = [0]


def next_frame() -> None:
    _FRAME[0] += 1


def _frame_serial() -> int:
    return _FRAME[0]


def _proxies(objects: Iterable[bpy.types.Object]) -> Iterable[bpy.types.Object]:
    for obj in objects:
        try:
            if obj.get(PLACEHOLDER_PROP):
                yield obj
        except ReferenceError:
            continue


PROXIES = PlaceholderObjects()

__all__ = ["COLLECTION_PROP", "COPY_PROP", "PROXIES", "duplicate_mode", "is_proxy_of", "next_frame", "shows", "PlaceholderObjects", "as_matrix", "flat",
           "placeholder_collection", "register_handlers", "unregister_handlers"]
