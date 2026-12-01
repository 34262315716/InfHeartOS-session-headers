"""Deferred scene actions; rendering/RNA stay on the owning modal's main thread."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
from queue import Empty, Queue
import threading
import time
from uuid import uuid4

from .models import ActionResult, FrozenSource, FrozenViewport, SelectionSnapshot, snapshot_options
from .storage import SceneActionStorage
from ..cards.asset_roles import role_notes
from ..gui.asset_drag_payload import asset_payload_key, bundle_asset_payloads, group_asset_payloads, iter_asset_leaves, iter_asset_payloads
from ...i18n import _T
from ...logger import logger


def _main_thread():
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Scene actions must run on Blender's main thread")


@contextmanager
def _frozen_view(context, viewport):
    """Apply a captured view only for a scheduled render, then restore navigation."""
    space = getattr(context, "space_data", None)
    rv3d = getattr(context, "region_data", None) or getattr(space, "region_3d", None)
    if not viewport.rotation or rv3d is None:
        yield
        return
    fields = {
        "view_rotation": viewport.rotation, "view_location": viewport.location,
        "view_distance": viewport.distance, "view_perspective": viewport.perspective,
        "view_camera_zoom": viewport.camera_zoom, "view_camera_offset": viewport.camera_offset,
    }
    previous = {name: getattr(rv3d, name).copy() if hasattr(getattr(rv3d, name), "copy")
                else getattr(rv3d, name) for name in fields if hasattr(rv3d, name)}
    lens = getattr(space, "lens", None)
    try:
        for name in previous:
            setattr(rv3d, name, fields[name])
        if lens is not None:
            space.lens = viewport.lens
        update = getattr(rv3d, "update", None)
        if callable(update):
            update()
        yield
    finally:
        for name, value in previous.items():
            setattr(rv3d, name, value)
        if lens is not None:
            space.lens = lens
        update = getattr(rv3d, "update", None)
        if callable(update):
            update()


class SceneActionService:
    """One action queue per Studio host; menus own snapshots, not result files.

    Action labels/reasons/result messages are untranslated msgids. The UI uses
    the shared _T helper when presenting them. No action requests a cloud job.
    """

    def __init__(self, app, *, storage=None):
        self.app = app
        if storage is None:
            from ..assets.paths import app_data_dir
            storage = SceneActionStorage(app_data_dir() / "scene_actions")
        self.storage = storage
        self._snapshots = {}
        self._active = None
        self._closed = False
        self._draft_loaded = False
        self._draft_loading = False
        self._draft_count = 0
        self._draft_flushing = False
        self._last_draft_tick = -1e30
        self._io_results = Queue()
        self._pending_io = 0
        self._close_timer_registered = False
        self.draft_message = ""

    @property
    def busy(self):
        return self._active is not None

    @property
    def pending_reference_count(self):
        return self._draft_count

    def _alive(self):
        return not self._closed and not self.app.is_closed() and not self.app.should_exit()

    def capture(self, context, objects=None, *, as_group=False, payload=None, input_hints=None):
        """Freeze one pointer-down selection; never render or export in this call."""
        _main_thread()
        from ...utils.asset_transfer import _object_image, _source_object, freeze_drag_video_frames, scene_asset_payload
        from ...utils.asset_video_preview import retain_video_preview, release_video_preview
        import bpy

        if not self._alive():
            raise RuntimeError("InfHeartOS is unavailable")
        if input_hints is not None:
            from .input_hints import validate_input_hints
            validate_input_hints(context, input_hints)
        from ..spaces.provenance import capture_if_available
        history_only = payload is not None and all(
            item.source in {"history", "online_history"} and not item.scene_object
            for item in iter_asset_leaves(payload)
        )
        if not history_only:
            capture_if_available(context)
        if payload is None:
            from ..gui.asset_drag import scene_asset_drag_values
            selected = tuple(context.selected_objects if objects is None else objects)
            active = getattr(context, "active_object", None)
            describe = (lambda obj: scene_asset_payload(context, obj, input_hints=input_hints)) if input_hints is not None else (
                lambda obj: scene_asset_payload(context, obj))
            values = scene_asset_drag_values(selected, active, describe)
            payload = (group_asset_payloads if as_group else bundle_asset_payloads)(value for _obj, value in values)
        if payload is None:
            raise ValueError("Select a supported scene asset")
        owned = []

        def freeze(item):
            if item.items:
                return bundle_asset_payloads(freeze(child) for child in item.items)
            if item.group_items:
                return replace(item, group_items=tuple(freeze(child) for child in item.group_items))
            if item.media_kind != "video":
                return item
            if item.source in {"history", "online_history"} and not item.scene_object:
                return item
            if input_hints is not None and item.scene_object:
                from .input_hints import video_hint_for
                from ...utils.asset_video_preview import request_video_preview
                hint = video_hint_for(context, _source_object(context, item), input_hints)
                path = request_video_preview(hint.path, timestamp=hint.timestamp, frame_index=hint.index, frame=hint.frame)
                owned.append(path)
                return replace(item, video_frame=hint.index, video_time=hint.timestamp, preview_path=path)
            if item.preview_path:
                if retain_video_preview(item.preview_path) is not None:
                    owned.append(item.preview_path)
                return item
            value = freeze_drag_video_frames(context, item)
            if value.preview_path:
                owned.append(value.preview_path)
            return value

        try:
            payload = freeze(payload)
            sources = []
            for item in iter_asset_leaves(payload):
                references = item.scene_objects or ((item.scene_object, item.asset_id),)
                for name, identity in references:
                    if not name:
                        continue
                    obj = _source_object(context, replace(item, scene_object=name, asset_id=identity))
                    image = _object_image(obj) if item.media_kind == "image" and item.source != "camera" else None
                    sources.append(FrozenSource(identity, name, item.media_kind,
                                                bpy.path.abspath(item.path) if item.path else "",
                                                image.as_pointer() if image is not None else 0, item.source))
            space = getattr(context, "space_data", None)
            rv3d = getattr(context, "region_data", None) or getattr(space, "region_3d", None)
            view = FrozenViewport()
            if input_hints is not None:
                view = input_hints.viewport
            elif rv3d is not None:
                view = FrozenViewport(tuple(rv3d.view_rotation), tuple(rv3d.view_location),
                                      float(rv3d.view_distance), str(rv3d.view_perspective),
                                      float(getattr(space, "lens", 50.0)), float(rv3d.view_camera_zoom),
                                      tuple(rv3d.view_camera_offset))
            from ..spaces.provenance import capture_if_available, payload_source_locations
            provenance = payload_source_locations(payload)
            if not provenance and not history_only:
                provenance = capture_if_available(context, objects)
                if provenance:
                    payload = replace(payload, source_locations=provenance)
            snapshot = SelectionSnapshot(uuid4().hex, payload, context.scene.as_pointer(), context.view_layer.name,
                                         tuple(sources), view, source_locations=provenance)
            self._snapshots[snapshot.id] = {"snapshot": snapshot, "paths": owned, "released": False}
            return snapshot
        except Exception:
            for path in owned:
                release_video_preview(path)
            raise

    def release(self, snapshot):
        _main_thread()
        record = self._snapshots.get(snapshot.id)
        if record is None:
            return
        record["released"] = True
        if self._active is not None and self._active["snapshot"].id == snapshot.id:
            return
        self._release_record(snapshot.id)

    def adopt_snapshot(self, snapshot):
        """Retain another UI owner's frozen source/view without recapturing selection."""
        _main_thread()
        if not self._alive():
            raise RuntimeError("InfHeartOS is unavailable")
        from ...utils.asset_video_preview import retain_video_preview, release_video_preview

        owned = []
        try:
            for item in iter_asset_leaves(snapshot.payload):
                if item.media_kind == "video" and item.preview_path:
                    if retain_video_preview(item.preview_path) is not None:
                        owned.append(item.preview_path)
            captured = replace(snapshot, id=uuid4().hex)
            self._snapshots[captured.id] = {"snapshot": captured, "paths": owned, "released": False}
            return captured
        except Exception:
            for path in owned:
                release_video_preview(path)
            raise

    def prepare_attachments(self, snapshot, on_done, *, as_images=False):
        """Materialize durable originals/previews without modifying a Genesis session."""
        _main_thread()
        if self.busy or snapshot.id not in self._snapshots or not self._alive():
            return False
        from ..agent.attachment_inputs import drag_attachment_resource_count

        try:
            count = len(tuple(iter_asset_payloads(snapshot.payload))) if as_images else drag_attachment_resource_count(snapshot.payload)
        except Exception as error:
            on_done(ActionResult("prepare_attachments", "error", message=str(error)), ())
            return False
        job = {"id": uuid4().hex, "snapshot": snapshot, "action": "prepare_attachments",
               "session_id": "", "export_directory": "", "generated": [], "prepared": None,
               "paths": (), "copying": False, "attachments": (), "as_images": bool(as_images)}
        if as_images:
            option = next(item for item in self.actions(snapshot) if item.id == "export_image")
            if not option.enabled:
                on_done(ActionResult("prepare_attachments", "error", message=option.reason), ())
                return False
        job["callback"] = lambda result: on_done(result, job["attachments"] if result.status == "success" else ())
        self._active = job
        self.app.schedule_action(lambda context: self._begin(context, job))
        return True

    def _release_record(self, identifier):
        from ...utils.asset_video_preview import release_video_preview
        record = self._snapshots.pop(identifier, None)
        if record is not None:
            for path in record["paths"]:
                release_video_preview(path)

    def actions(self, snapshot):
        return snapshot_options(snapshot)

    def _validate(self, context, snapshot):
        _main_thread()
        from ...utils.asset_transfer import _object_image, _source_object, scene_asset_payload
        from ..gui.asset_drag_payload import AssetDragPayload
        import bpy

        if not self._alive():
            raise RuntimeError("InfHeartOS is unavailable")
        if context is None or context.scene.as_pointer() != snapshot.scene_identity or context.view_layer.name != snapshot.view_layer:
            raise ValueError("The source scene changed; select the asset again")
        for source in snapshot.sources:
            probe = AssetDragPayload(source.media_kind, scene_object=source.name, asset_id=source.identity)
            obj = _source_object(context, probe)
            current = scene_asset_payload(context, obj, _component=source.source_kind == "scene_group_component")
            if current is not None and current.media_kind == "group" and source.media_kind in {"image", "video"}:
                current = scene_asset_payload(context, obj, _component=True)
            if current is None or current.media_kind != source.media_kind:
                raise ValueError("Source object is no longer a compatible asset")
            if source.path and bpy.path.abspath(current.path) != source.path:
                raise ValueError("The asset source changed; select it again")
            if source.image_identity:
                image = _object_image(obj)
                if image is None or image.as_pointer() != source.image_identity:
                    raise ValueError("The asset source changed; select it again")

    def validate_snapshot_source(self, snapshot):
        """Validate an already captured reference in its original space.

        Only reads source identity; it never switches the window or recreates
        a reference from the user's new selection. Local materialization still
        uses the normal owning View3D context and its space-switch guard.
        """
        _main_thread()
        context = self.app.context
        if context.scene.as_pointer() == snapshot.scene_identity:
            return self._validate(context, snapshot)
        import bpy
        from types import SimpleNamespace
        source = next((scene for scene in bpy.data.scenes if scene.as_pointer() == snapshot.scene_identity), None)
        layer = source.view_layers.get(snapshot.view_layer) if source is not None else None
        if source is None or layer is None:
            raise ValueError("The source space is no longer available")
        return self._validate(SimpleNamespace(scene=source, view_layer=layer), snapshot)

    def _io(self, work, done):
        """Workers only handle plain paths/data; Timer returns to Blender's thread."""
        from ...timer import Timer

        self._pending_io += 1

        def worker():
            try:
                value, error = work(), None
            except Exception as exc:
                value, error = None, exc
            self._io_results.put((done, value, error))
            Timer.put(self._drain_io)
        threading.Thread(target=worker, name="InfHeartOSSceneActionFiles", daemon=True).start()

    def _drain_io(self):
        _main_thread()
        while True:
            try:
                done, value, error = self._io_results.get_nowait()
            except Empty:
                return
            self._pending_io -= 1
            try:
                done(value, error)
            except Exception:
                logger.exception("Scene action file completion failed")

    def _drain_after_close(self):
        """Addon Timer may stop during disable; finish owned cleanup on Blender's thread."""
        self._drain_io()
        if self._pending_io:
            return 0.05
        self._close_timer_registered = False
        return None

    def execute(self, snapshot, action_id, *, reference_descriptor=None, agent_session_id=None,
                export_directory="", on_done=None, replace_genesis=False, replace_reference=False, asset_roles=(),
                request_text=""):
        """Run one action on a frozen snapshot; ``request_text`` follows the attachments into the composer."""
        _main_thread()
        if (asset_roles or request_text) and (action_id != "send_genesis" or replace_genesis):
            raise ValueError("Asset roles require an append-to-conversation action")
        if self.busy or snapshot.id not in self._snapshots or not self._alive():
            return False
        option = next((item for item in self.actions(snapshot) if item.id == action_id), None)
        if option is None or not option.enabled:
            if on_done is not None:
                on_done(ActionResult(action_id, "error", message=option.reason if option else "Unknown scene action"))
            return False
        job = {"id": uuid4().hex, "snapshot": snapshot, "action": action_id, "callback": on_done,
               "descriptor": reference_descriptor, "session_id": agent_session_id,
               "export_directory": export_directory, "generated": [], "prepared": None, "paths": (),
               "copying": False, "replace_genesis": bool(replace_genesis),
               "replace_reference": bool(replace_reference), "asset_roles": tuple(asset_roles),
               "request_text": str(request_text).strip()}
        self._active = job
        try:
            if action_id == "send_reference":
                descriptor = reference_descriptor if reference_descriptor is not None else self._image_reference_descriptor()
                job["reference_target"] = self._capture_reference_target(descriptor, automatic=reference_descriptor is None)
            elif action_id == "send_genesis":
                panel = self.app.agent_panel
                session = panel.service.get_session(agent_session_id) if agent_session_id else panel._current_session()
                if session is None or not self._genesis_drop_allowed(panel, session.id, snapshot.payload,
                                                                     replace=replace_genesis):
                    raise ValueError("Agent Mode cannot accept these attachments right now")
                job["panel"] = panel
                job["session_id"], job["session"] = session.id, session
                job["pending"] = panel._pending_attachments.setdefault(session.id, [])
        except Exception as error:
            self._finish(job, "error", str(error))
            return False
        self.app.schedule_action(lambda context: self._begin(context, job))
        return True

    def _job_alive(self, job):
        return self._active is job and self._alive()

    def _begin(self, context, job):
        if not self._job_alive(job):
            return
        try:
            self._validate(context, job["snapshot"])
            if job["action"] == "send_genesis":
                panel = job["panel"]
                self._validate_genesis_target(job)
                if not self._genesis_drop_allowed(panel, job["session_id"], job["snapshot"].payload,
                                                  replace=job.get("replace_genesis", False)):
                    raise ValueError("Agent Mode cannot accept these attachments right now")
            payload = job["snapshot"].payload
            if any(item.media_kind == "video" for item in iter_asset_leaves(payload)):
                from ...utils.asset_video_preview import prepare_video_payloads_async
                prepare_video_payloads_async(self.app, payload,
                    lambda live, prepared: self._materialize(live, job, prepared),
                    valid=lambda: self._job_alive(job),
                    on_error=lambda error: self._finish(job, "error", str(error)))
            else:
                self._materialize(context, job, payload)
        except Exception as error:
            self._finish(job, "error", str(error))

    def _materialize(self, context, job, payload):
        if not self._job_alive(job):
            return
        try:
            self._validate(context, job["snapshot"])
            with _frozen_view(context, job["snapshot"].viewport):
                if job["action"] in {"send_genesis", "prepare_attachments"} and not job.get("as_images"):
                    from ..agent.attachment_inputs import prepare_attachment_drop
                    job["prepared"] = prepare_attachment_drop(context, payload)
                    prepared_items = tuple(job["prepared"].items)
                    job["copying"] = True
                    self._io(lambda: self._persist_attachments(prepared_items),
                             lambda value, error: self._files_ready(job, value, error))
                    return
                from ...utils.asset_transfer import materialize_reference_payload, materialize_video_reference_payload
                for item in iter_asset_payloads(payload):
                    resolved = (materialize_video_reference_payload(context, item) if item.media_kind == "video"
                                else materialize_reference_payload(context, item))
                    job["generated"].append((item, resolved))
            resolved_items = tuple(value for _source, value in job["generated"])
            job["copying"] = True
            self._io(lambda: self.storage.copy_results(resolved_items, export_directory=job["export_directory"]),
                     lambda value, error: self._files_ready(job, value, error))
        except Exception as error:
            self._finish(job, "error", str(error))

    def _persist_attachments(self, items):
        from ..agent.attachment_inputs import load_group_attachment
        from ..gui.asset_drag_payload import AssetDragPayload
        result = []
        for item in items:
            copied = self.storage.copy_results((AssetDragPayload(item.media_kind, path=item.path, label=item.name),))[0]
            preview_path = ""
            if item.preview_path:
                preview_path = self.storage.copy_results((AssetDragPayload("image", path=item.preview_path,
                                                                          label=item.name + " preview"),))[0].path
            value = replace(item, path=copied.path, preview_path=preview_path)
            if item.group_members:
                value = load_group_attachment(replace(value, group_members=()), refresh=True)
            result.append(value)
        return tuple(result)

    def _files_ready(self, job, value, error):
        job["copying"] = False
        if self._closed and self._active is job:
            self._finish(job, "cancelled", "Scene action cancelled")
            return
        if not self._job_alive(job):
            return
        if error is not None:
            self._finish(job, "error", str(error))
            return
        job["paths"] = tuple(item.path for item in value)
        self.app.schedule_action(lambda context: self._apply(context, job, value))

    def _apply(self, context, job, items):
        if not self._job_alive(job):
            return
        try:
            self._validate(context, job["snapshot"])
            action = job["action"]
            if action == "prepare_attachments":
                if job.get("as_images"):
                    from ..agent.attachment_inputs import PendingAttachment

                    job["attachments"] = tuple(PendingAttachment(
                        path=item.path, name=item.label, video_frame=item.video_frame,
                        video_time=item.video_time,
                        source_locations=getattr(item, "source_locations", []),
                    ) for item in items)
                else:
                    job["attachments"] = tuple(items)
                self._finish(job, "success", "Scene attachments prepared")
            elif action == "send_genesis":
                from ..agent.attachment_inputs import attachment_resource_count
                session_id, pending = job["session_id"], job["pending"]
                self._validate_genesis_target(job)
                candidate = tuple(items) if job.get("replace_genesis") else (*pending, *items)
                if job.get("replace_genesis"):
                    job["panel"].replace_genesis_input_draft(session_id, items)
                elif job.get("asset_roles") or job.get("request_text"):
                    notes = ""
                    if job.get("asset_roles"):
                        sources = tuple(iter_asset_payloads(job["snapshot"].payload))
                        if len(sources) != len(items):
                            raise ValueError("The prepared assets no longer match their roles")
                        by_source = {asset_payload_key(source): item for source, item in zip(sources, items)}
                        notes = role_notes(job["asset_roles"], lambda source: by_source.get(asset_payload_key(source)), _T)
                    if job.get("request_text"):
                        # A request names its objects by their mentions unless the role notes already do;
                        # it is filled in, never sent.
                        from ..agent.attachment_references import attachment_reference_token
                        request = job["request_text"]
                        if not notes:
                            request = " ".join((*(attachment_reference_token(item) for item in items), request))
                        notes = notes + "\n" + request if notes else request
                    job["panel"].append_card_attachments(session_id, tuple(items), notes)
                else:
                    pending.extend(items)
                self._finish(job, "success", "Assets attached to Agent Mode")
            elif action == "send_reference":
                descriptor = self._frozen_reference_target(job)
                if descriptor is not None and self._apply_reference_items(
                        descriptor, items, replace=job.get("replace_reference", False)):
                    self._finish(job, "success", "Added to image references")
                else:
                    target = job["reference_target"]
                    identity = target[-1] if target is not None else ""
                    job["reference_target_changed"] = target is not None and descriptor is None
                    self._io(lambda: self.storage.append_draft(items, target_identity=identity),
                             lambda count, error: self._draft_saved(job, count, error))
            elif action == "copy_image":
                from ...utils.clipboard import write_clipboard_files
                copied, reason = write_clipboard_files(job["paths"])
                if not copied:
                    raise ValueError(reason or "Copy to clipboard failed")
                self._finish(job, "success", "Images copied")
            else:
                self._finish(job, "success", "Images saved")
        except Exception as error:
            self._finish(job, "error", str(error))

    def _validate_genesis_target(self, job):
        panel = job["panel"]
        session_id = job["session_id"]
        if (self.app.agent_panel is not panel
                or panel.service.get_session(session_id) is not job["session"]
                or panel._pending_attachments.get(session_id) is not job["pending"]
                or ((job.get("asset_roles") or job.get("request_text")) and panel._session_id != session_id)
                or panel.service.is_waiting_for_user(session_id)):
            raise ValueError("The Agent Mode attachment target changed")

    @staticmethod
    def _genesis_drop_allowed(panel, session_id, payload, *, replace=False):
        if not replace:
            return panel._attachment_drop_allowed(session_id, payload)
        from ..agent.attachment_inputs import drag_attachment_resource_count
        try:
            return (all(item.media_kind in {"image", "video", "model", "audio", "group"}
                            and item.source != "reference_virtual" and (item.path or item.scene_object or item.group_items)
                            for item in iter_asset_payloads(payload)))
        except (OSError, ValueError):
            return False

    @staticmethod
    def _reference_target_identity(client):
        from ..core.generation_state import model_identity

        config = getattr(client, "model_config", None)
        generation = str(getattr(client, "generation_type", ""))
        name = str(getattr(client, "model_name", ""))
        identity = model_identity(config, generation) if config is not None else f"{generation}:{name}"
        registry = getattr(client, "_model_registry", None)
        channel = registry.get_selected_channel(name) if registry is not None else ""
        return json.dumps((identity, str(getattr(config, "provider", "")), str(channel or "")), ensure_ascii=False)

    def _capture_reference_target(self, descriptor, *, automatic=True):
        if descriptor is None:
            return None
        client = getattr(self.app, "client", None)
        return (descriptor, descriptor.value, descriptor.adapter, client, getattr(client, "model_name", None),
                getattr(self.app, "client_wrapper", None), automatic, self._reference_target_identity(client))

    def _frozen_reference_target(self, job):
        target = job["reference_target"]
        if target is None:
            return None
        descriptor, assets, adapter, client, model_name, wrapper, automatic, identity = target
        if (getattr(self.app, "client", None) is not client
                or getattr(client, "model_name", None) != model_name
                or self._reference_target_identity(client) != identity
                or getattr(self.app, "client_wrapper", None) is not wrapper
                or descriptor.value is not assets or descriptor.adapter is not adapter):
            return None
        if automatic and self._image_reference_descriptor() is not descriptor:
            return None
        return descriptor

    def _draft_saved(self, job, count, error):
        if not self._job_alive(job):
            return
        if error is not None:
            self._finish(job, "error", str(error))
            return
        self._draft_loaded = True
        self._draft_count = count
        self.draft_message = (
            "The reference target changed; saved to a local draft. Switch back to the original image model to restore it."
            if job.get("reference_target_changed") else "Saved to local image-reference draft"
        )
        self._finish(job, "success", self.draft_message)

    def _image_reference_descriptor(self):
        client = getattr(self.app, "client", None)
        if getattr(client, "generation_type", "") != "IMAGE_GENERATION":
            return None
        wrapper = self.app.client_wrapper
        if getattr(wrapper, "studio_client", None) is not client or wrapper.model_name != client.model_name:
            return None
        return wrapper.get_prompt_asset_widget()

    def _apply_reference_items(self, descriptor, items, *, replace=False):
        from ..gui.reference_drop_targets import apply_reference_drop, reference_drop_allowed
        # A draft-clear disk error after a successful append must not append
        # the same saved files again on the next retry.
        existing = set() if replace else {str(getattr(asset, "path", "")) for asset in descriptor.value}
        pending = tuple(item for item in items if item.path not in existing)
        if not pending:
            return True
        payload = bundle_asset_payloads(pending)
        # Capacity is evaluated against the staged replacement, never against
        # references which are about to be removed.
        from types import SimpleNamespace
        candidate = (SimpleNamespace(value=type(descriptor.value)(), widget_def=descriptor.widget_def,
                                    accepted_media_types=descriptor.accepted_media_types)
                     if replace else descriptor)
        if payload is None or not reference_drop_allowed(candidate, payload):
            self.draft_message = "Image references are full or incompatible; the local draft is retained"
            return False
        assets = descriptor.value
        snapshot = assets.snapshot_state()
        persist = getattr(descriptor.adapter, "persist_state", None)
        try:
            if replace:
                while len(assets):
                    assets.remove(len(assets) - 1)
            for item in pending:
                if item.media_kind != "image" or apply_reference_drop(descriptor, item, persist=False) is None:
                    raise ValueError("Asset source is unavailable")
            if callable(persist):
                persist()
            return True
        except Exception:
            assets.restore_state(snapshot)
            if callable(persist):
                try:
                    persist()
                except Exception:
                    logger.exception("Cannot persist restored image-reference state")
            self.draft_message = "Image references are full or incompatible; the local draft is retained"
            return False

    def _finish(self, job, status, message):
        if self._active is not job:
            return
        from ...utils.asset_transfer import discard_materialized_payload
        try:
            if job["prepared"] is not None:
                job["prepared"].discard()
            for original, resolved in job["generated"]:
                discard_materialized_payload(original, resolved)
        finally:
            self._active = None
            record = self._snapshots.get(job["snapshot"].id)
            if record is not None and record["released"]:
                self._release_record(job["snapshot"].id)
        callback = job["callback"]
        if callback is not None:
            try:
                callback(ActionResult(job["action"], status, job["paths"], message,
                                      str(job.get("session_id") or "") if job["action"] == "send_genesis" else ""))
            except Exception:
                logger.exception("Scene action result callback failed")

    def tick(self):
        """Cheap draw-time check. Any file access is deferred through a worker."""
        if not self._alive() or self.busy or self._draft_flushing or self._draft_loading:
            return
        now = time.monotonic()
        if now - self._last_draft_tick < 1.0:
            return
        self._last_draft_tick = now
        if not self._draft_loaded:
            self._draft_loading = True
            self._io(self.storage.read_draft, self._draft_loaded_result)
        elif self._draft_count and getattr(getattr(self.app, "client", None), "generation_type", "") == "IMAGE_GENERATION":
            self.flush_reference_draft()

    def _draft_loaded_result(self, items, error):
        self._draft_loading = False
        if not self._alive():
            return
        self._draft_loaded = True
        if error is not None:
            self.draft_message = str(error)
        else:
            self._draft_count = len(items)

    def flush_reference_draft(self):
        if not self._alive() or self.busy or self._draft_flushing:
            return False
        target = self._capture_reference_target(self._image_reference_descriptor())
        if target is None:
            return False
        self._draft_flushing = True
        self._io(lambda: self.storage.read_draft(target_identity=target[-1]),
                 lambda items, error: self._draft_read_for_flush(items, error, target))
        return True

    def _draft_read_for_flush(self, items, error, target):
        if not self._alive():
            self._draft_flushing = False
            return
        if error is not None:
            self._draft_flushing = False
            self.draft_message = str(error)
            return
        self.app.schedule_action(lambda context: self._flush_draft_on_main(items, target))

    def _flush_draft_on_main(self, items, target):
        try:
            if not self._alive() or self.busy:
                self._draft_flushing = False
                return
            descriptor = self._frozen_reference_target({"reference_target": target})
            if descriptor is None or not items:
                self._draft_flushing = False
                return
            if any(not Path(item.path).is_file() for item in items):
                self.draft_message = "A local reference draft file is missing"
                self._draft_flushing = False
                return
            if not self._apply_reference_items(descriptor, items):
                self._draft_flushing = False
                return
            paths = tuple(item.path for item in items)
            self._io(lambda: self.storage.remove_draft_paths(paths), self._draft_flushed)
        except Exception as error:
            self._draft_flushing = False
            self.draft_message = str(error)

    def _draft_flushed(self, count, error):
        self._draft_flushing = False
        if not self._alive():
            return
        if error is not None:
            self.draft_message = str(error)
        else:
            self._draft_count = count
            self.draft_message = "Added to image references"

    def close(self):
        _main_thread()
        self._closed = True
        if self._active is not None and not self._active["copying"]:
            self._finish(self._active, "cancelled", "Scene action cancelled")
        for identifier in tuple(self._snapshots):
            if self._active is not None and self._active["snapshot"].id == identifier:
                self._snapshots[identifier]["released"] = True
            else:
                self._release_record(identifier)
        if self._pending_io and not self._close_timer_registered:
            import bpy

            self._close_timer_registered = True
            bpy.app.timers.register(self._drain_after_close, first_interval=0.05)
