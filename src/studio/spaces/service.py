"""Host-owned scene navigation; UI requests never mutate Blender during draw."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import replace
import threading
from time import monotonic
from weakref import WeakSet

import bpy

from .identity import (COVER_PROP, IDENTITIES, OBJECT_ID_PROP, PORTAL_PROP,
                       SCENE_ID_PROP, VIEW_PROP, editable, identity)
from .models import (LocationSnapshot, PortalInfo, SpaceCard, SpaceRequest, ViewSnapshot,
                     SpaceGroup, SpaceRelation, SpaceTask)
from .store import SpaceMapStore
from ...logger import logger


_SERVICES = WeakSet()


def _main_thread():
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Creative spaces must run on Blender's main thread")


def _is_board(obj):
    from ...utils.canvas_type import is_canvas_object
    return obj is not None and is_canvas_object(obj)


def _image(obj):
    from ...utils.asset_transfer import _object_image
    return _object_image(obj)


class CreativeSpaceService:
    """Local Scene metadata and independent navigation history per Studio.

    Call tick from the existing modal TIMER and close with the App. Cards and
    status are cached read-only values. Requests freeze source/board IDs so a
    delayed action cannot silently bind a newly selected object or Scene.
    on_switch(previous_id, current_id) refreshes other host-owned components;
    busy_check() can provide an untranslated reason while local capture runs.
    """

    REFRESH_INTERVAL = 0.25
    IDENTITY_INTERVAL = 1.0
    MAX_HISTORY = 64

    def __init__(self, app, *, on_switch=None, busy_check=None):
        if not _SERVICES:
            IDENTITIES.clear()
        _SERVICES.add(self)
        self.app = app
        self.on_switch = on_switch
        self.busy_check = busy_check
        self.cards = ()
        self.groups = self.relations = self.tasks = ()
        self.document_id = ""
        self._map_store = SpaceMapStore()
        self._content_counts = {}
        self._portal_relations = ()
        self.current_id = self.current_name = ""
        self.selected_board_id = self.selected_board_name = ""
        self.selected_portal = None
        self.can_bind = False
        self.message = ""
        self.message_level = "info"
        self._queue = deque()
        self._history = []
        self._locations = {}
        self._closed = False
        self._next_refresh = self._next_identity = 0.0
        self._scenes = {}
        self._objects = {}
        # A malformed blend-owned task index must not turn the periodic space
        # refresh into an exception/logging loop.  Keep the corrupt Text block
        # untouched, use the live task snapshot for this session, and retry
        # only as part of the normal refresh so a later repair is observed.
        self._task_index_invalid = False
        self._handlers = []
        self._install_handlers()

    @property
    def pending(self):
        return bool(self._queue)

    @property
    def can_go_back(self):
        return bool(self._history)

    @property
    def back_label(self):
        if not self._history:
            return ""
        entry = self._history[-1]
        return next((card.name for card in self.cards if card.id == entry.scene_id), entry.scene_name)

    def _enqueue(self, action, *, target_id="", board_id="", name="", data=None):
        if self._closed:
            return False
        # A deferred switch has one visible destination; repeated clicks do not
        # unexpectedly replay a sequence after a long render.
        if self._queue:
            return False
        self._queue.append(SpaceRequest(action, self.current_id, str(target_id or ""),
                                        str(board_id or ""), str(name or ""), data))
        self.message = ""
        return True

    def request_enter(self, space_id):
        return self._enqueue("enter", target_id=space_id)

    def request_back(self):
        return self._enqueue("back")

    def request_create(self, name="New space", *, board_id=None):
        return self._enqueue("create", name=name, board_id=board_id)

    def request_rename(self, space_id, name):
        return self._enqueue("rename", target_id=space_id, name=name)

    def request_bind(self, target_space_id, board_id=None):
        return self._enqueue("bind", target_id=target_space_id,
                             board_id=self.selected_board_id if board_id is None else board_id)

    def request_unbind(self, board_id=None):
        return self._enqueue("unbind", board_id=self.selected_board_id if board_id is None else board_id)

    def request_set_cover(self, space_id=None, board_id=None):
        return self._enqueue("cover", target_id=self.current_id if space_id is None else space_id,
                             board_id=self.selected_board_id if board_id is None else board_id)

    def request_capture_cover(self):
        return self._enqueue("capture_cover", target_id=self.current_id)

    def request_group_create(self, name):
        return self._enqueue("group_create", name=name)

    def request_group_rename(self, group_id, name):
        return self._enqueue("group_rename", target_id=group_id, name=name)

    def request_group_remove(self, group_id):
        return self._enqueue("group_delete", target_id=group_id)

    def request_assign_group(self, space_id, group_id):
        return self._enqueue("set_group", target_id=space_id, data=str(group_id or ""))

    def request_position(self, space_id, position):
        return self._enqueue("move_node", target_id=space_id, data=tuple(position))

    def request_arrange(self):
        return self._enqueue("arrange", data=tuple(card.id for card in self.cards))

    def request_relation(self, source_id, target_id, label=""):
        return self._enqueue("relation_add", target_id=target_id, name=label, data={"source_id": source_id})

    def request_remove_relation(self, relation_id):
        return self._enqueue("relation_delete", target_id=relation_id)

    def request_rename_relation(self, relation_id, label):
        return self._enqueue("relation_rename", target_id=relation_id, name=label)

    def request_transfer(self, payload, target_id):
        # Payloads are immutable and carry the source identities from pointer down.
        return self._enqueue("transfer", target_id=target_id, data=payload)

    def request_locate_source(self, location):
        from copy import deepcopy
        if not isinstance(location, dict):
            return False
        return self._enqueue("locate", target_id=str(location.get("scene_id", "")), data=deepcopy(location))

    def open_task(self, task):
        from .tasks import open_task
        return open_task(self.app, task)

    def cancel_pending(self):
        self._queue.clear()
        self.message = ""
        self.message_level = "info"

    @contextmanager
    def _live_context(self, context=None):
        context = bpy.context if context is None else context
        refresh = getattr(self.app, "refresh_host_context", None)
        refreshed = refresh(context) if callable(refresh) else True
        host = getattr(self.app, "_host_resolution", None)
        if not refreshed and host is None:
            yield None
            return
        cached = getattr(self.app, "context", context)
        window = getattr(host, "window", None) if host else getattr(cached, "window", None)
        if window is None:
            yield None
            return
        override = {"window": window}
        if host is not None:
            if (window.screen != host.screen or host.area not in tuple(window.screen.areas)
                    or host.area.type != "VIEW_3D" or host.region not in tuple(host.area.regions)):
                yield None
                return
            override.update(area=host.area, region=host.region)
        with bpy.context.temp_override(**override):
            live = bpy.context
            if callable(refresh) and not refresh(live):
                yield None
                return
            self._refresh_fake(live)
            yield live

    def _refresh_fake(self, context):
        refresh = getattr(self.app, "_refresh_fake_context_rna", None)
        if callable(refresh):
            refresh(context)
        else:
            refresh = getattr(getattr(self.app, "context", None), "refresh_rna_pointers", None)
            if callable(refresh):
                refresh(context)

    def _index(self):
        self._scenes = IDENTITIES.ensure(bpy.data.scenes, SCENE_ID_PROP)
        self._objects = IDENTITIES.ensure(bpy.data.objects, OBJECT_ID_PROP)
        self._map_store.load()
        self._map_store.ensure_spaces(self._scenes)
        self.document_id = self._map_store.data["document_id"]
        self._index_content()
        self._next_identity = monotonic() + self.IDENTITY_INTERVAL

    def _index_content(self):
        """Build semantic counts once per index refresh, never during drawing."""
        counts, portals = {}, {}
        for scene_id, scene in self._scenes.items():
            current = {"image": 0, "video": 0, "model": 0, "camera": 0}
            for obj in scene.objects:
                if _is_board(obj):
                    kind = "video" if obj.get("bas_video_path") else "image"
                    target_id = str(obj.get(PORTAL_PROP, ""))
                    if target_id:
                        key = (scene_id, target_id)
                        portals[key] = portals.get(key, 0) + 1
                elif obj.type == "CAMERA":
                    kind = "camera"
                elif obj.type in {"MESH", "CURVE", "SURFACE", "FONT", "META", "EMPTY", "ARMATURE"}:
                    kind = "model"
                else:
                    continue
                current[kind] += 1
            counts[scene_id] = tuple(current.items())
        self._content_counts = counts
        self._portal_relations = tuple(SpaceRelation("portal:" + source + ":" + target,
            source, target, "portal", "", count, target in self._scenes)
            for (source, target), count in sorted(portals.items()))

    def _refresh_map(self):
        data = self._map_store.data
        self.groups = tuple(SpaceGroup(item["id"], item["name"]) for item in data["groups"])
        self.relations = self._portal_relations + tuple(SpaceRelation(
            item["id"], item["source_id"], item["target_id"], item["kind"], item["label"],
            item["count"], item["source_id"] in self._scenes and item["target_id"] in self._scenes)
            for item in data["relations"])
        # Source adapters inspect existing task owners only; navigation never
        # starts a client, resumes an Agent, or polls a paid provider.
        from .tasks import task_snapshots
        from .task_store import InvalidTaskSourceIndexError, sync_task_snapshots
        tasks = []
        live_tasks = task_snapshots(self.app, document=self.document_id)
        try:
            synced_tasks = sync_task_snapshots(live_tasks, self.document_id)
        except InvalidTaskSourceIndexError:
            # The persisted index is user data.  Never overwrite or delete it
            # as an attempted recovery: a bad record should only hide the
            # persisted task cards until the source Text is repaired/removed.
            # More importantly, do not let one bad Text block abort every
            # CreativeSpaceService refresh (which previously produced a
            # repeated error on each modal TIMER and made the UI appear hung).
            if not self._task_index_invalid:
                logger.warning(
                    "Saved task source index is invalid; using live task snapshots"
                )
            self._task_index_invalid = True
            synced_tasks = live_tasks
        else:
            self._task_index_invalid = False
        for task in synced_tasks:
            locations = tuple(task.source_locations)
            for scene_id in dict.fromkeys(item.get("scene_id", "") for item in locations
                                          if item.get("document_id") == self.document_id):
                tasks.append(SpaceTask(task.key, scene_id, task.title, task.status,
                                       task.target_id, locations, task.kind))
        self.tasks = tuple(tasks)

    def _board(self, board_id, source_id):
        obj = self._objects.get(board_id)
        scene = self._scenes.get(source_id)
        if obj is None or scene is None or obj not in tuple(scene.objects) or not _is_board(obj):
            raise ValueError("The source board is no longer available")
        if not editable(obj):
            raise ValueError("This linked board cannot be edited")
        return obj

    def _target(self, space_id):
        target = self._scenes.get(space_id)
        if target is None:
            raise ValueError("The destination space no longer exists")
        return target

    @staticmethod
    def _replace_cover(scene, image):
        previous = scene.get(COVER_PROP)
        # ID properties cannot retain an ID datablock in all Blender versions;
        # use its datablock name and resolve it while building cards.
        try:
            scene[COVER_PROP] = image
        except (TypeError, ValueError, RuntimeError):
            scene[COVER_PROP] = getattr(image, "name", "")
        if previous is image or previous == getattr(image, "name", None):
            return
        try:
            if isinstance(previous, str):
                previous = bpy.data.images.get(previous)
            generated = bool(previous and previous.get("bas_space_generated_cover", False))
            if generated and previous.users == 0:
                bpy.data.images.remove(previous)
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            pass

    def _refresh(self, context):
        self.current_id = identity(context.scene, SCENE_ID_PROP)
        self.current_name = context.scene.name
        self._refresh_map()
        task_counts = {}
        for task in self.tasks:
            task_counts[task.scene_id] = task_counts.get(task.scene_id, 0) + 1
        cards = []
        for scene_id, scene in self._scenes.items():
            cover = scene.get(COVER_PROP)
            if isinstance(cover, str):
                try:
                    cover = bpy.data.images.get(cover)
                except (AttributeError, ReferenceError, RuntimeError):
                    cover = None
            if cover is not None:
                try:
                    if not isinstance(cover, bpy.types.Image):
                        cover = None
                except ReferenceError:
                    cover = None
            metadata = self._map_store.data["spaces"].get(scene_id, {})
            cards.append(SpaceCard(scene_id, scene.name, cover, scene_id == self.current_id,
                                   len(scene.objects), metadata.get("group_id", ""),
                                   tuple(metadata.get("position", (0, 0))), self._content_counts.get(scene_id, ()),
                                   task_counts.get(scene_id, 0), editable(scene)))
        cards = tuple(sorted(cards, key=lambda item: item.name.casefold()))
        if cards != self.cards:
            self.cards = cards
        self.selected_board_id = self.selected_board_name = ""
        self.selected_portal = None
        self.can_bind = False
        selected = tuple(getattr(context, "selected_objects", ()))
        if len(selected) == 1 and _is_board(selected[0]):
            obj = selected[0]
            self.selected_board_id = identity(obj, OBJECT_ID_PROP)
            self.selected_board_name = obj.name
            self.can_bind = bool(self.selected_board_id and editable(obj))
            target_id = obj.get(PORTAL_PROP, "")
            if target_id:
                target = self._scenes.get(target_id)
                self.selected_portal = PortalInfo(self.selected_board_id, str(target_id),
                                                 target.name if target is not None else "",
                                                 target is not None)
        self._next_refresh = monotonic() + self.REFRESH_INTERVAL

    def _blocked(self, context):
        if getattr(context, "mode", "OBJECT") != "OBJECT":
            return "Return to Object Mode before changing spaces"
        # A local view is bound to this viewport's object subset. Silently
        # carrying it across Scene changes can hide the entire destination.
        if getattr(getattr(context, "space_data", None), "local_view", None) is not None:
            return "Exit Local View before changing spaces"
        if getattr(getattr(self.app, "asset_drag", None), "payload", None) is not None:
            return "Finish the asset drag before changing spaces"
        try:
            from ..selection_tools import _has_other_modal
            if _has_other_modal(context.window):
                return "Finish the current operation before changing spaces"
        except (AttributeError, ImportError):
            pass
        if callable(self.busy_check):
            return self.busy_check() or ""
        if getattr(getattr(getattr(self.app, "scene_actions", None), "service", None), "busy", False):
            return "Preparing an asset; space change is waiting"
        return ""

    def tick(self, context=None):
        _main_thread()
        if self._closed:
            return
        try:
            with self._live_context(context) as live:
                if live is None:
                    if self.pending:
                        self.message = "The space viewport is unavailable"
                    return
                now = monotonic()
                if self.pending or now >= self._next_identity:
                    self._index()
                if not self.pending:
                    if now >= self._next_refresh:
                        try:
                            self._refresh(live)
                        except (ReferenceError, RuntimeError, AttributeError):
                            # Blender can delete an ID between the periodic
                            # identity scan and this draw. Rebuild once before
                            # reporting a real navigation failure.
                            self._index()
                            self._refresh(live)
                    return
                request = self._queue[0]
                if request.source_id != identity(live.scene, SCENE_ID_PROP):
                    self._queue.popleft()
                    self.message = "The source space changed; try again"
                    self.message_level = "error"
                    self._refresh(live)
                    return
                reason = self._blocked(live)
                if reason:
                    self.message = reason
                    self.message_level = "info"
                    self._refresh(live)
                    return
                self._queue.popleft()
                self._execute(request, live)
                self._refresh(live)
        except (AttributeError, ReferenceError, RuntimeError, ValueError, TypeError) as error:
            self._queue.clear()
            self._next_identity = self._next_refresh = 0.0
            self.message = str(error) if isinstance(error, ValueError) else "The space operation failed"
            self.message_level = "error"
            logger.exception("Creative space operation failed")

    def inspect_portal(self, board_id=None, *, scene_id=None):
        """Resolve a board entrance by UUID; never falls back to its name."""
        board_id = board_id or self.selected_board_id
        scene_id = scene_id or self.current_id
        try:
            board = self._board(board_id, scene_id)
        except ValueError:
            return PortalInfo(str(board_id or ""), "", "", False)
        target_id = str(board.get(PORTAL_PROP, ""))
        target = self._scenes.get(target_id)
        return PortalInfo(str(board_id), target_id, target.name if target is not None else "",
                          target is not None)

    def _execute(self, request, context):
        if request.action in {"group_create", "group_rename", "group_delete", "set_group", "move_node",
                              "arrange", "relation_add", "relation_delete", "relation_rename"}:
            if request.action in {"set_group", "move_node", "relation_add"}:
                self._target(request.target_id)
            if request.action == "relation_add":
                self._target(request.data["source_id"])
            self._map_store.apply(request.action, target_id=request.target_id, name=request.name, data=request.data)
        elif request.action == "locate":
            self._locate(request.data, context)
            return
        elif request.action == "transfer":
            self._transfer(request, context)
        elif request.action == "enter":
            self._switch(context, self._target(request.target_id))
        elif request.action == "back":
            if not self._history:
                raise ValueError("There is no previous space")
            entry = self._history[-1]
            if entry.scene_id not in self._scenes:
                self._history.pop()
                raise ValueError("The destination space no longer exists")
            self._switch(context, self._target(entry.scene_id), location=entry, returning=True)
        elif request.action == "create":
            board = self._board(request.board_id, request.source_id) if request.board_id else None
            scene = bpy.data.scenes.new(request.name.strip() or "New space")
            # An empty Scene must survive save/reload after navigating away.
            scene.use_fake_user = True
            self._index()
            target_id = identity(scene, SCENE_ID_PROP)
            previous_portal = board.get(PORTAL_PROP) if board is not None else None
            try:
                if board is not None:
                    board[PORTAL_PROP] = target_id
                self._switch(context, scene, location=LocationSnapshot(target_id, scene.name))
            except Exception:
                if board is not None:
                    if previous_portal is None:
                        del board[PORTAL_PROP]
                    else:
                        board[PORTAL_PROP] = previous_portal
                if context.window.scene != scene:
                    bpy.data.scenes.remove(scene)
                raise
        elif request.action == "rename":
            target = self._target(request.target_id)
            if not editable(target):
                raise ValueError("This linked space cannot be edited")
            name = request.name.strip()
            if not name:
                raise ValueError("Enter a space name")
            target.name = name
        elif request.action == "capture_cover":
            target = self._target(request.target_id)
            if not editable(target):
                raise ValueError("This linked space cannot be edited")
            from .preview import capture_space_cover
            self._replace_cover(target, capture_space_cover(context))
        elif request.action in {"bind", "unbind", "cover"}:
            board = self._board(request.board_id, request.source_id)
            if request.action == "unbind":
                if PORTAL_PROP in board:
                    del board[PORTAL_PROP]
            else:
                target = self._target(request.target_id)
                if request.action == "bind":
                    if request.target_id == request.source_id:
                        raise ValueError("Choose another space for this entrance")
                    board[PORTAL_PROP] = request.target_id
                else:
                    if not editable(target):
                        raise ValueError("This linked space cannot be edited")
                    image = _image(board)
                    if image is None:
                        raise ValueError("This board has no image for a space cover")
                    self._replace_cover(target, image)
        self.message = ""
        self.message_level = "info"

    def _locate(self, source, context):
        import json
        if source.get("document_id") != self.document_id:
            raise ValueError("This source belongs to another Blender file")
        target = self._target(source.get("scene_id", ""))
        location = LocationSnapshot.from_json(json.dumps(source), source["scene_id"])
        if location is None:
            raise ValueError("The saved source location is invalid")
        if identity(context.scene, SCENE_ID_PROP) == location.scene_id:
            self._restore(context, location)
        else:
            self._switch(context, target, location=location)
        self._refresh_fake(context)
        chosen = tuple(getattr(context, "selected_objects", ()))
        if chosen and getattr(context, "region_data", None) is not None:
            bpy.ops.view3d.view_selected(use_all_regions=False)
        missing = len(set(location.selected)) - len(chosen)
        self.message = "Some source objects are unavailable; showing the source space" if missing > 0 else ""
        self.message_level = "info"

    def _transfer(self, request, context):
        from .transfer import run_space_transfer
        from ...utils.asset_transfer import AssetTransferError, materialize_drag_payload, discard_materialized_payload

        target = self._target(request.target_id)
        source = self._target(request.source_id)
        if not editable(target):
            raise ValueError("This linked space cannot be edited")
        origin = self._capture(context)
        old_history = list(self._history)
        from copy import deepcopy
        old_metadata = deepcopy(self._map_store.data)
        materialized = []

        def prepare(item):
            if item.items:
                return replace(item, items=tuple(prepare(child) for child in item.items))
            if item.group_items:
                return replace(item, group_items=tuple(prepare(child) for child in item.group_items))
            if item.source == "camera" and item.scene_object:
                value = materialize_drag_payload(context, item)
                materialized.append((item, value))
                return replace(value, scene_object="", scene_objects=(), source="camera_snapshot")
            return item

        def placed(result):
            self._index()
            self._switch(context, target)
            for obj in context.view_layer.objects:
                obj.select_set(False)
            placed_objects = tuple(obj for obj in result.objects if context.view_layer.objects.get(obj.name) is obj)
            for obj in placed_objects:
                obj.hide_set(False)
            # A locked asset arrives locked: it is shown, not selected.
            selected = tuple(obj for obj in placed_objects if not obj.hide_select)
            for obj in selected:
                obj.select_set(True)
            context.view_layer.objects.active = selected[0] if selected else None
            if selected and getattr(context, "region_data", None) is not None:
                bpy.ops.view3d.view_selected(use_all_regions=False)
            self._map_store.apply("transfer_record", target_id=request.target_id,
                                  data={"source_id": request.source_id, "count": len(result.objects)})
            self._refresh_fake(context)

        try:
            payload = prepare(request.data)
            run_space_transfer(context, payload, request.target_id, source_scene=source, on_success=placed)
        except Exception as error:
            context.window.scene = source
            self._restore(context, origin)
            self._history[:] = old_history
            self._map_store.commit(old_metadata)
            self._refresh_fake(context)
            if isinstance(error, AssetTransferError):
                raise ValueError(str(error)) from error
            raise
        finally:
            for original, value in materialized:
                discard_materialized_payload(original, value)

    def _capture(self, context):
        scene = context.window.scene
        view_layer = context.window.view_layer
        space = getattr(context, "space_data", None)
        rv3d = getattr(context, "region_data", None) or getattr(space, "region_3d", None)
        view = ViewSnapshot()
        if rv3d is not None:
            camera = getattr(space, "camera", None)
            view = ViewSnapshot(
                rotation=tuple(rv3d.view_rotation), location=tuple(rv3d.view_location),
                distance=float(rv3d.view_distance), perspective=rv3d.view_perspective,
                lens=float(space.lens), camera_zoom=float(rv3d.view_camera_zoom),
                camera_offset=tuple(rv3d.view_camera_offset), lock_rotation=bool(rv3d.lock_rotation),
                use_local_camera=bool(getattr(space, "use_local_camera", False)),
                camera_id=identity(camera, OBJECT_ID_PROP) if camera is not None else "")
        selected = tuple(identity(obj, OBJECT_ID_PROP) for obj in view_layer.objects
                         if obj.select_get(view_layer=view_layer))
        active = view_layer.objects.active
        return LocationSnapshot(identity(scene, SCENE_ID_PROP), scene.name, view_layer.name,
                                tuple(item for item in selected if item),
                                identity(active, OBJECT_ID_PROP) if active is not None else "", view)

    def _store_location(self, scene, location):
        self._locations[location.scene_id] = location
        if editable(scene):
            value = location.to_json()
            if scene.get(VIEW_PROP) != value:
                scene[VIEW_PROP] = value

    def _saved_location(self, scene):
        scene_id = identity(scene, SCENE_ID_PROP)
        return self._locations.get(scene_id) or LocationSnapshot.from_json(scene.get(VIEW_PROP, ""), scene_id)

    def _restore(self, context, location):
        window = context.window
        scene = window.scene
        layer = scene.view_layers.get(location.view_layer)
        if layer is not None:
            window.view_layer = layer
        layer = window.view_layer
        selected = set(location.selected)
        active = None
        for obj in layer.objects:
            object_id = identity(obj, OBJECT_ID_PROP)
            visible = obj.visible_get(view_layer=layer)
            choose = object_id in selected and visible and not obj.hide_select
            obj.select_set(choose, view_layer=layer)
            if choose and object_id == location.active:
                active = obj
        layer.objects.active = active
        space = getattr(context, "space_data", None)
        rv3d = getattr(context, "region_data", None) or getattr(space, "region_3d", None)
        if rv3d is not None:
            view = location.view
            camera = self._objects.get(view.camera_id)
            if camera is not None and (camera not in tuple(scene.objects) or camera.type != "CAMERA"):
                camera = None
            local_camera = view.use_local_camera and camera is not None
            if hasattr(space, "use_local_camera"):
                space.use_local_camera = local_camera
            if hasattr(space, "camera"):
                space.camera = camera if local_camera else scene.camera
            rv3d.lock_rotation = False
            rv3d.view_rotation = view.rotation
            rv3d.view_location = view.location
            rv3d.view_distance = view.distance
            rv3d.view_camera_zoom = view.camera_zoom
            rv3d.view_camera_offset = view.camera_offset
            rv3d.view_perspective = ("PERSP" if view.perspective == "CAMERA" and
                                     not (camera if local_camera else scene.camera) else view.perspective)
            space.lens = view.lens
            rv3d.lock_rotation = view.lock_rotation
            rv3d.update()

    def _switch(self, context, target, *, location=None, returning=False):
        origin_scene = context.window.scene
        origin_id = identity(origin_scene, SCENE_ID_PROP)
        target_id = identity(target, SCENE_ID_PROP)
        if target_id == origin_id:
            if returning:
                self._history.pop()
            return
        origin = self._capture(context)
        destination = location or self._saved_location(target)
        if destination is None:
            # First visit preserves the Scene's own selection, and chooses an
            # unlocked perspective instead of inheriting another Scene's 2D view.
            destination = LocationSnapshot(target_id, target.name)
            first_visit = True
        else:
            first_visit = False
        player = getattr(self.app, "scene_video_player", None)
        if player is not None:
            player.leave_space(context)
        self._store_location(origin_scene, origin)
        try:
            context.window.scene = target
            if first_visit:
                existing = self._capture(context)
                destination = replace(existing, view=ViewSnapshot())
            self._restore(context, destination)
            self._refresh_fake(context)
        except Exception:
            context.window.scene = origin_scene
            self._restore(context, origin)
            self._refresh_fake(context)
            raise
        if returning:
            self._history.pop()
        else:
            self._history.append(origin)
            self._history[:] = self._history[-self.MAX_HISTORY:]
        self.current_id, self.current_name = target_id, target.name
        if callable(self.on_switch):
            self.on_switch(origin_id, target_id)
        area = getattr(context, "area", None)
        if area is not None:
            area.tag_redraw()

    def _install_handlers(self):
        def save(*_args):
            if self._closed:
                return
            try:
                self._index()
                self._refresh_map()
                with self._live_context() as context:
                    if context is not None:
                        self._store_location(context.window.scene, self._capture(context))
            except Exception:
                logger.exception("Cannot save the current creative space location")

        def reset(*_args, preserve_owners=False):
            self.cancel_pending()
            self._history.clear()
            self._locations.clear()
            self._scenes.clear()
            self._objects.clear()
            self.cards = ()
            self.groups = self.relations = self.tasks = ()
            self._map_store.reset()
            self._content_counts.clear()
            self._portal_relations = ()
            self.document_id = ""
            self.current_id = self.current_name = ""
            self.selected_board_id = self.selected_board_name = ""
            self.selected_portal = None
            self.can_bind = False
            self._next_identity = self._next_refresh = 0.0
            if preserve_owners:
                IDENTITIES.reset_for_undo()
            else:
                IDENTITIES.clear()

        def reset_for_undo(*_args):
            reset(preserve_owners=True)

        for name, callback in (("save_pre", save), ("load_pre", reset),
                               ("undo_pre", reset_for_undo), ("redo_pre", reset_for_undo)):
            callback = bpy.app.handlers.persistent(callback)
            collection = getattr(bpy.app.handlers, name)
            collection.append(callback)
            self._handlers.append((collection, callback))

    def close(self):
        if self._closed:
            return
        _main_thread()
        self._closed = True
        for collection, callback in self._handlers:
            if callback in collection:
                collection.remove(callback)
        self._handlers.clear()
        self.cancel_pending()
        self._history.clear()
        self._locations.clear()
        self._scenes.clear()
        self._objects.clear()
        self.cards = ()
        self.groups = self.relations = self.tasks = ()
        self._map_store.reset()
        self._content_counts.clear()
        self.app = None
        _SERVICES.discard(self)
        if not _SERVICES:
            IDENTITIES.clear()
