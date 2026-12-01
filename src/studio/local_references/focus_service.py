"""Main-thread focus owner registry, undo bridge and cached scene projections."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
from pathlib import Path
from time import monotonic
from typing import Callable, TYPE_CHECKING
from uuid import uuid4

import bpy

from ...i18n import _T
from ...logger import logger
from ..assets.paths import resolve_asset_root
from ..spaces.identity import IDENTITIES, OBJECT_ID_PROP, SCENE_ID_PROP, identity
from ..spaces.store import cached_document_id, document_id
from .focus_blend import BlendFocusBackend
from .discovery_scene import (start_discovery_tracking, reset_discovery_tracking, stop_discovery_tracking,
                              discovery_geometry_epoch, focus_scene_geometry_epoch, focus_source_epoch,
                              selected_visible_meshes)
from .focus_mutations import run_undoable
from .focus_projection import (FocusProjection, ProjectionFrame, focus_source_visible,
                               viewport_focus_visibility, viewport_focus_scope)
from .focus_store import (FileFocusBackend, FocusOwner, FocusRecord, FocusStore, FocusStoreError,
                          clean_metadata, copy_focus, session_focus_directory, EVIDENCE_KEYS)
from .scene import MESH_ID_PROP, focus_scene_reference

if TYPE_CHECKING:
    from ..panels.app import AIStudio


FOCUS_INSTANCE_PROP = "infheartos_focus_instance_owner"
_OBSERVATION_FIELDS = frozenset({"label", "label_origin", "label_base", "label_index", "semantic",
                               "selected_candidate_id", "target_candidate", "focus_state"})


def _observation_source(metadata: dict) -> dict:
    value = clean_metadata(metadata)
    for key in (*EVIDENCE_KEYS, *_OBSERVATION_FIELDS):
        value.pop(key, None)
    if isinstance(value.get("sample_reference"), dict):
        value["sample_reference"] = _observation_source(value["sample_reference"])
    return value


def _observation_paths(metadata: dict, resolved: dict) -> dict:
    value = deepcopy(metadata)
    for key in EVIDENCE_KEYS:
        if key in resolved:
            value[key] = resolved[key]
    if isinstance(value.get("sample_reference"), dict):
        value["sample_reference"] = _observation_paths(value["sample_reference"], resolved.get("sample_reference", {}))
    return value


@dataclass
class _Change:
    token: str
    owner_key: str
    before: FocusRecord | None
    after: FocusRecord | None
    active: bool = True


class FocusService:
    """Mutations are called from TIMER, read-only snapshots are used by draw."""

    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self.snapshot: tuple[FocusRecord, ...] = ()
        self.projected: tuple[FocusProjection, ...] = ()
        self.can_sample_selection = False
        self._stores: dict[str, FocusStore] = {}
        self._lookup: dict[str, str] = {}
        self._changes: list[_Change] = []
        self._subscribers: list[Callable[[str, str, dict], None]] = []
        self._object_owners: dict[int, tuple[str, str]] = {}
        self._next_projection = self._next_identity = 0.0
        self._projection_key: tuple = ()
        self._snapshot_revision = 0
        self._document_id = ""
        self._highlighted = ""
        self._highlight_until = 0.0
        self._invalidated = True
        self._undo_pending = False
        self._closed = False
        self._selected_id = ""
        self._identity_key: tuple = ()
        self._selection_key: tuple = ()
        self._selected_sources: dict[str, bpy.types.Object] = {}
        self._projection_frame: ProjectionFrame | None = None
        self._external_paths: tuple[str, ...] = ()
        self._external_revision: tuple = ()
        self._next_external_check = 0.
        self._scene_records: dict[tuple[str, str], tuple[FocusRecord, ...]] = {}
        self._snapshot_index: tuple[tuple[FocusRecord, ...], dict[str, FocusRecord]] = ((), {})
        start_discovery_tracking()

    @property
    def highlighted_id(self) -> str:
        return self._highlighted if monotonic() < self._highlight_until else ""

    def highlight(self, identifier: str) -> None:
        self._highlighted, self._highlight_until = identifier, monotonic() + .2

    @property
    def selected_id(self) -> str:
        return self._selected_id

    def select_focus(self, identifier: str) -> None:
        self._selected_id = identifier if identifier in self._lookup else ""

    def subscribe(self, callback: Callable[[str, str, dict], None]) -> None:
        if callback not in self._subscribers:
            self._subscribers.append(callback)

    def _notify(self, action: str, identifier: str, metadata: dict) -> None:
        for callback in tuple(self._subscribers):
            try:
                callback(action, identifier, deepcopy(metadata))
            except Exception:
                logger.exception("Focus attachment lifecycle callback failed")

    def _store(self, owner: FocusOwner) -> FocusStore:
        if owner.kind == "session" and self.app.agent_panel.service.get_session(owner.id) is None:
            self._stores.pop(owner.key, None)
            self._refresh_snapshot()
            raise FocusStoreError("The focus session no longer exists")
        old = self._stores.get(owner.key)
        if old is not None:
            return old
        if owner.kind == "blend":
            backend = BlendFocusBackend()
            if backend.owner != owner:
                raise FocusStoreError("This focus belongs to another Blender file")
        elif owner.kind == "session":
            directory = session_focus_directory(self.app.agent_panel.service.store.directory, owner.id)
            backend = FileFocusBackend(directory, owner)
        else:
            directory = resolve_asset_root() / "focuses" / hashlib.sha256(owner.id.encode("utf-8")).hexdigest()
            backend = FileFocusBackend(directory, owner)
        value = FocusStore(backend)
        value.recover_pending()
        self._stores[owner.key] = value
        self._refresh_snapshot()
        return value

    def _owner(self, metadata: dict, session_id: str, asset_id: str) -> FocusOwner:
        if metadata.get("focus_id") and isinstance(metadata.get("focus_owner"), str):
            kind, separator, identifier = metadata["focus_owner"].partition(":")
            if separator and kind in {"blend", "asset", "session"} and identifier:
                return FocusOwner(kind, identifier)
        if metadata.get("source_object_id") and metadata.get("source_file_id"):
            if metadata["source_file_id"] != document_id(create=False):
                raise FocusStoreError("This focus belongs to another Blender file")
            return FocusOwner("blend", metadata["source_file_id"])
        if asset_id:
            return FocusOwner("asset", asset_id)
        return FocusOwner("session", session_id)

    def _refresh_snapshot(self) -> None:
        self.snapshot = tuple(row for store in self._stores.values() for row in store.snapshot)
        self._lookup = {row.id: row.owner.key for row in self.snapshot}
        indexed: dict[tuple[str, str], list[FocusRecord]] = {}
        for row in self.snapshot:
            if row.owner.kind == "blend":
                key = (row.metadata.get("source_scene_id", ""), row.metadata.get("source_object_id", ""))
                indexed.setdefault(key, []).append(row)
        self._scene_records = {key: tuple(rows) for key, rows in indexed.items()}
        self._snapshot_revision += 1

    def get(self, identifier: str, *, resolve: bool = True) -> FocusRecord | None:
        key = self._lookup.get(identifier)
        return self._stores[key].get(identifier, resolve=resolve) if key else None

    def snapshot_record(self, identifier: str) -> FocusRecord | None:
        """The published snapshot's record, without IO: draw code looks markers up here."""
        if self._snapshot_index[0] is not self.snapshot:
            self._snapshot_index = (self.snapshot, {row.id: row for row in self.snapshot})
        return self._snapshot_index[1].get(identifier)

    def _refresh_record(self, record: FocusRecord, *, geometry_changed: bool = True) -> None:
        """Retain unchanged snapshot rows; semantic arrivals are not full scans."""
        old = next((row for row in self.snapshot if row.id == record.id), None)
        if old is None:
            self._refresh_snapshot()
            return
        self.snapshot = tuple(record if row.id == record.id else row for row in self.snapshot)
        if record.owner.kind == "blend":
            previous = (old.metadata.get("source_scene_id", ""), old.metadata.get("source_object_id", ""))
            source = (record.metadata.get("source_scene_id", ""), record.metadata.get("source_object_id", ""))
            if previous != source:
                self._scene_records[previous] = tuple(row for row in self._scene_records.get(previous, ()) if row.id != record.id)
                self._scene_records[source] = (*self._scene_records.get(source, ()), record)
            else:
                self._scene_records[source] = tuple(record if row.id == record.id else row
                                                    for row in self._scene_records.get(source, ()))
        if geometry_changed:
            self._snapshot_revision += 1

    def update_state(self, metadata: dict, state: str) -> dict:
        """Refresh one visible row without evidence IO or invalidating geometry."""
        identifier = metadata.get("focus_id", "")
        key = self._lookup.get(identifier)
        if not key:
            raise FocusStoreError("This focus no longer exists")
        store = self._stores[key]
        if store.owner.kind == "session" and self.app.agent_panel.service.get_session(store.owner.id) is None:
            raise FocusStoreError("The focus session no longer exists")
        record = store.update_state(identifier, state,
            expected_revision=metadata.get("focus_revision", 0),
            expected_generation=metadata.get("focus_generation", 0))
        self._refresh_record(record, geometry_changed=False)
        for change in reversed(self._changes):
            if change.after is not None and change.after.id == identifier and change.active:
                change.after = replace(change.after, metadata=dict(change.after.metadata, focus_state=state))
                break
        # Keep the caller's already resolved evidence paths. This operation
        # changes no source identity, label, evidence or projection anchor.
        return dict(metadata, focus_state=state)

    def records_for(self, *, session_id: str = "", asset_id: str = "", source_object_id: str = "",
                    source_path: str = "") -> tuple[FocusRecord, ...]:
        """Cached rows only; preview callers never cause IO or scan Blender."""
        rows = self.snapshot
        if session_id and not asset_id and not source_object_id:
            rows = tuple(row for row in rows if row.owner == FocusOwner("session", session_id))
        if asset_id:
            rows = tuple(row for row in rows if row.owner == FocusOwner("asset", asset_id)
                         or row.metadata.get("source_asset_id") == asset_id)
        if source_object_id:
            rows = tuple(row for row in rows if row.metadata.get("source_object_id") == source_object_id)
        if source_path:
            rows = tuple(row for row in rows if row.metadata.get("source_path") == source_path)
        return rows

    def object_focus_count(self, source_scene_id: str, source_object_id: str) -> int:
        """Return the cached Blend focus count for one stable scene object."""
        if not source_scene_id or not source_object_id:
            return 0
        return len(self._scene_records.get((source_scene_id, source_object_id), ()))

    def load_owner(self, *, session_id: str = "", asset_id: str = "", refresh: bool = False) -> tuple[FocusRecord, ...]:
        owner = FocusOwner("asset", asset_id) if asset_id else FocusOwner("session", session_id)
        known = owner.key in self._stores
        store = self._store(owner)
        if refresh and known:
            # Asset import can add owner records outside this service. This
            # explicit TIMER read must not recover/cancel live recognition.
            store.reload()
            self._refresh_snapshot()
        return store.snapshot

    def _transaction(self, store: FocusStore, before: FocusRecord | None,
                     mutate: Callable[[], FocusRecord | None]) -> dict:
        token = uuid4().hex
        blend = self._store(FocusOwner("blend", document_id(create=True)))

        def apply() -> dict:
            after = mutate()
            try:
                blend.append_transaction(token)
            except Exception:
                if before is not None:
                    store.restore(before, advance_generation=False)
                elif after is not None:
                    store.remove(after.id)
                raise
            saved_after = replace(after, metadata=store.backend.resolve_evidence(after.metadata)) if after is not None else None
            self._changes.append(_Change(token, store.owner.key, before, saved_after))
            self._refresh_snapshot()
            return after.reference() if after is not None else {}

        return run_undoable(apply)

    def reserve_reference(self, metadata: dict, *, session_id: str, attachment_id: str = "",
                          asset_id: str = "") -> dict:
        store = self._store(self._owner(metadata, session_id, asset_id))
        identifier = metadata.get("focus_id", "")
        if identifier and store.get(identifier, resolve=False) is not None:
            return store.get(identifier, resolve=False).reference()
        value = self._transaction(store, None, lambda: store.create(metadata, preserve=False))
        self._notify("created", value["focus_id"], value)
        return value

    def persist_reference(self, metadata: dict, *, session_id: str, attachment_id: str = "",
                          asset_id: str = "", attachment_path: str = "") -> dict:
        value = deepcopy(metadata)
        if attachment_path:
            value["preview_path"] = value["crop_path"] = attachment_path
        if not value.get("focus_id"):
            value.update({key: item for key, item in self.reserve_reference(
                value, session_id=session_id, attachment_id=attachment_id, asset_id=asset_id).items()
                          if key.startswith("focus_")})
        return self.update_reference(value, session_id=session_id, attachment_id=attachment_id,
                                     asset_id=asset_id, manual=False)

    def update_reference(self, metadata: dict, *, session_id: str = "", attachment_id: str = "",
                         asset_id: str = "", manual: bool = False, advance_generation: bool = False) -> dict:
        identifier = metadata.get("focus_id", "")
        key = self._lookup.get(identifier)
        if not key:
            raise FocusStoreError("This focus no longer exists")
        store = self._stores[key]
        if store.owner.kind == "session" and self.app.agent_panel.service.get_session(store.owner.id) is None:
            raise FocusStoreError("The focus session no longer exists")
        before = store.get(identifier, resolve=False)

        def mutate() -> FocusRecord:
            return store.update(identifier, metadata, expected_revision=metadata.get("focus_revision", 0),
                                expected_generation=metadata.get("focus_generation"), manual=manual,
                                advance_generation=advance_generation)

        if manual:
            value = self._transaction(store, before, mutate)
        else:
            record = mutate()
            resolved_record = store.get(identifier)
            value = resolved_record.reference()
            for change in reversed(self._changes):
                if change.after is not None and change.after.id == identifier and change.active:
                    change.after = resolved_record
                    break
            self._refresh_record(record)
        # Resolve packed evidence only at the use boundary, not in snapshots.
        if manual:
            value = store.get(identifier).reference()
        self._notify("updated", identifier, value)
        return value

    def rename(self, identifier: str, name: str) -> dict:
        record = self.get(identifier)
        if record is None:
            raise FocusStoreError("This focus no longer exists")
        name = name.strip()[:24]
        if not name:
            raise FocusStoreError("Enter a focus name")
        metadata = record.reference()
        metadata.update(label=name, label_origin="manual")
        return self.update_reference(metadata, manual=True)

    def apply_observation(self, reference: dict, changes: dict) -> dict:
        """Apply model observations to already-owned immutable evidence.

        This cannot replace evidence, position, ownership or generation. The
        recognition queue validates the frozen worker and evidence stamp before
        reaching this boundary; repeating image packing here only stalls input.
        """
        if set(changes) - _OBSERVATION_FIELDS:
            raise FocusStoreError("Recognition cannot replace the focus source")
        identifier = reference.get("focus_id", "")
        key = self._lookup.get(identifier)
        if not key:
            raise FocusStoreError("This focus no longer exists")
        store = self._stores[key]
        if store.owner.kind == "session" and self.app.agent_panel.service.get_session(store.owner.id) is None:
            raise FocusStoreError("The focus session no longer exists")
        before = store.get(identifier, resolve=False)
        if _observation_source(before.metadata) != _observation_source(reference):
            raise FocusStoreError("The focus changed before this result was ready")
        # Success and semantic content share one durable commit. Draft syncing
        # can then persist "ready" directly instead of restoring a stale spinner.
        record = store.update(identifier, dict(before.metadata, **(changes | {"focus_state": "ready"})),
            expected_revision=reference.get("focus_revision", 0),
            expected_generation=reference.get("focus_generation", 0), preserve=False)
        value = _observation_paths(record.reference(), reference)
        for change in reversed(self._changes):
            if change.after is not None and change.after.id == identifier and change.active:
                change.after = replace(record, metadata=_observation_paths(record.metadata, reference))
                break
        self._refresh_record(record)
        self._notify("updated", identifier, value)
        return value

    def delete(self, identifier: str) -> None:
        key = self._lookup.get(identifier)
        if not key:
            return
        store = self._stores[key]
        before = store.get(identifier, resolve=False)
        self._transaction(store, before, lambda: (store.remove(identifier), None)[1])
        if self._selected_id == identifier:
            self._selected_id = ""
        self._notify("deleted", identifier, before.reference())

    def restore_deleted(self, identifier: str, token: str) -> None:
        """Restore exactly this removal without undoing unrelated later edits."""
        if self._closed or identifier in self._lookup:
            return
        change = next((change for change in reversed(self._changes)
                       if change.token == token and change.active and change.after is None
                       and change.before is not None and change.before.id == identifier), None)
        if change is None:
            return
        try:
            store = self._store(change.before.owner)
            value = self._transaction(store, None, lambda: store.restore(change.before, advance_generation=True))
            self._notify("undo", identifier, value)
        except (FocusStoreError, OSError, RuntimeError) as error:
            self.app.push_warning_message(_T(str(error)))

    def _offer_delete_undo(self, identifier: str) -> None:
        change = self._changes[-1] if self._changes else None
        if change is None or change.after is not None or change.before is None or change.before.id != identifier:
            return
        bubbles = getattr(self.app, "bubble_logger", None)
        if bubbles is not None:
            token = change.token
            label = change.before.metadata.get("label", "")
            message = _T("Deleted marker “{label}”").format(label=label) if label else _T("Marker deleted")
            bubbles.push_action_message(message, _T("Undo"), lambda: self.restore_deleted(identifier, token))

    def restore_deleted_batch(self, token: str) -> None:
        """Restore every focus one batch removal took, as a single undo step."""
        if self._closed or not token:
            return
        removed = [change.before for change in self._changes
                   if change.token == token and change.active and change.after is None
                   and change.before is not None and change.before.id not in self._lookup]
        if not removed:
            return
        try:
            blend = self._store(FocusOwner("blend", document_id(create=True)))
            stores = {record.owner.key: self._store(record.owner) for record in removed}
        except (FocusStoreError, OSError, RuntimeError) as error:
            self.app.push_warning_message(_T(str(error)))
            return
        backups = {key: store.backend.read() for key, store in stores.items()}
        backups.setdefault(blend.owner.key, blend.backend.read())
        restore_token, restored = uuid4().hex, []

        def apply() -> dict:
            try:
                for record in removed:
                    store = stores[record.owner.key]
                    value = store.restore(record, advance_generation=True)
                    restored.append(replace(value, metadata=store.backend.resolve_evidence(value.metadata)))
                blend.append_transaction(restore_token)
            except Exception:
                for key, saved in backups.items():
                    store = self._stores[key]
                    store.backend.write(saved)
                    store.reload()
                self._refresh_snapshot()
                raise
            self._changes.extend(_Change(restore_token, row.owner.key, None, row) for row in restored)
            self._refresh_snapshot()
            return {}

        try:
            run_undoable(apply)
        except (FocusStoreError, OSError, RuntimeError) as error:
            self.app.push_warning_message(_T(str(error)))
            return
        for row in restored:
            self._notify("undo", row.id, row.reference())

    def _offer_batch_undo(self, token: str, count: int) -> None:
        bubbles = getattr(self.app, "bubble_logger", None)
        if bubbles is not None and token and count:
            bubbles.push_action_message(_T("Cleared {count} local markers").format(count=count), _T("Undo"),
                                        lambda: self.restore_deleted_batch(token))

    def delete_many(self, identifiers: tuple[str, ...]) -> str:
        """One undo boundary; preserve unrelated records and roll back failed owners.

        Returns the batch token for ``restore_deleted_batch``, or "" when nothing matched.
        """
        owners: dict[str, list[str]] = {}
        for identifier in dict.fromkeys(identifiers):
            key = self._lookup.get(identifier)
            if key:
                owners.setdefault(key, []).append(identifier)
        if not owners:
            return ""
        blend = self._store(FocusOwner("blend", document_id(create=True)))
        stores = {key: self._stores[key] for key in owners}
        backups = {key: store.backend.read() for key, store in stores.items()}
        backups.setdefault(blend.owner.key, blend.backend.read())
        token, removed = uuid4().hex, []

        def apply() -> dict:
            try:
                for key, wanted in owners.items():
                    removed.extend(stores[key].remove_many(tuple(wanted)))
                blend.append_transaction(token)
            except Exception:
                for key, saved in backups.items():
                    store = self._stores[key]
                    store.backend.write(saved)
                    store.reload()
                self._refresh_snapshot()
                raise
            self._changes.extend(_Change(token, row.owner.key, row, None) for row in removed)
            self._refresh_snapshot()
            return {}

        run_undoable(apply)
        for row in removed:
            self._notify("deleted", row.id, row.reference())
        if self._selected_id in set(identifiers):
            self._selected_id = ""
        return token

    def clear_object_focuses(self, source_scene_id: str, source_object_id: str) -> int:
        """Remove every Blender focus belonging to one scene object.

        Focuses from sessions and asset libraries may carry the same source
        metadata after a copy, so object cleanup is deliberately restricted to
        the blend owner. ``delete_many`` keeps the whole operation under one
        undo boundary and leaves immutable evidence files available for undo;
        a toast offers the same restoration without Blender's undo stack.
        """
        if not source_scene_id or not source_object_id:
            return 0
        identifiers = tuple(row.id for row in self.snapshot
                            if row.owner.kind == "blend"
                            and row.metadata.get("source_scene_id") == source_scene_id
                            and row.metadata.get("source_object_id") == source_object_id)
        if not identifiers:
            return 0
        self._offer_batch_undo(self.delete_many(identifiers), len(identifiers))
        return len(identifiers)

    def copy_to(self, identifier: str, *, session_id: str = "", asset_id: str = "",
                migration_id: str = "", release_source: bool = False) -> dict:
        key = self._lookup.get(identifier)
        if not key:
            raise FocusStoreError("This focus no longer exists")
        target_owner = FocusOwner("asset", asset_id) if asset_id else FocusOwner("session", session_id)
        target = self._store(target_owner)
        copied = copy_focus(self._stores[key], target, identifier,
                            migration_id=migration_id or f"{identifier}:{target_owner.key}", release_source=release_source)
        self._refresh_snapshot()
        return target.get(copied.id).reference()

    def request(self, action: str, identifier: str, *, name: str = "",
                anchor: tuple[float, float, float, float] | None = None) -> None:
        """Draw only queues; actual use, mutation and navigation run on TIMER.

        "inspect" opens the part's details beside ``anchor`` at once; it reads
        the marker and leaves the chat as it is.
        """
        if action == "inspect":
            self.select_focus(identifier)
            self.app.focus_detail.open(identifier, anchor=anchor)
            return
        # Sampling can close before the timer runs. Keep keyboard ownership
        # with the action that was clicked, not the later tool state.
        focus_input = action != "reuse" or not self.app.local_references.sampling_active
        panel = self.app.agent_panel
        project, session_id = panel.service.project_snapshot(), panel._session_id
        if action == "reuse":
            self.select_focus(identifier)
        def execute(context: bpy.types.Context) -> None:
            if self._closed or panel.service.project_snapshot() != project:
                return
            try:
                if action == "delete":
                    if identifier in self._lookup:
                        self.delete(identifier)
                        self._offer_delete_undo(identifier)
                elif action == "rename":
                    self.rename(identifier, name)
                else:
                    record = self.get(identifier)
                    if record is None:
                        raise FocusStoreError("This focus no longer exists")
                    if action == "locate":
                        success, reason = focus_scene_reference(context, record.metadata, allow_uv_remap=True)
                        if not success:
                            raise FocusStoreError(reason)
                    elif action == "reuse":
                        if panel._session_id != session_id:
                            return
                        if not self.app.focus_discovery.require_current_session(
                                lambda: self.request(action, identifier, name=name)):
                            return
                        self.app.local_references.reuse_focus(record.reference(), focus_input=focus_input)
            except (FocusStoreError, OSError, RuntimeError) as error:
                self.app.push_warning_message(_T(str(error)))
        self.app.schedule_action(execute)

    def invalidate(self, reason: str = "change") -> None:
        self.projected = ()
        self._projection_key = ()
        self._invalidated = True
        self._next_projection = self._next_identity = 0.
        self._projection_frame = None
        self._selection_key = self._identity_key = ()
        self._selected_sources.clear()
        self._external_paths = self._external_revision = ()
        self._next_external_check = 0.
        if reason in {"undo", "redo"}:
            self._undo_pending = True
        if reason in {"load", "file", "load_pre"}:
            reset_discovery_tracking()
            self._stores.clear()
            self._lookup.clear()
            self.snapshot = ()
            self._changes.clear()
            self._object_owners.clear()
            self._document_id = ""
            self._selected_id = ""

    def _reconcile_undo(self, blend: FocusStore) -> None:
        active = set(blend.transactions)
        for change in reversed(self._changes):
            now_active = change.token in active
            if change.active == now_active:
                continue
            store = self._stores[change.owner_key]
            record = change.after if now_active else change.before
            identifier = (change.after or change.before).id
            if record is None:
                store.remove(identifier)
                metadata = (change.after or change.before).reference()
            else:
                restored = store.restore(record, advance_generation=True)
                metadata = restored.reference()
                if now_active:
                    change.after = restored
                else:
                    change.before = restored
            change.active = now_active
            self._refresh_snapshot()
            self._notify("redo" if now_active else "undo", identifier, metadata)
        self._undo_pending = False

    def tick(self, context: bpy.types.Context) -> None:
        if self._closed:
            return
        now = monotonic()
        if not self._invalidated and now < self._next_projection:
            return
        self._next_projection = now + 1. / 60.
        session_id = self.app.agent_panel._session_id
        if session_id:
            try:
                self._store(FocusOwner("session", session_id))
            except FocusStoreError:
                # Another Studio window or chat cleanup deleted the session this
                # panel still names; ``_store`` already dropped its focus store.
                pass
        identifier = cached_document_id() or self._document_id or document_id(create=False)
        if not identifier:
            self.projected = ()
            return
        if self._document_id and self._document_id != identifier:
            self.invalidate("file")
        self._document_id = identifier
        blend = self._store(FocusOwner("blend", identifier))
        if self._invalidated:
            for store in self._stores.values():
                store.reload()
            if self._undo_pending:
                self._reconcile_undo(blend)
            self._refresh_snapshot()
            self._invalidated = False
        selected_roots = tuple(int(obj.session_uid) for obj in context.selected_objects)
        identity_key = (len(bpy.data.objects), len(bpy.data.scenes), len(bpy.data.meshes),
                        tuple(uid for uid in selected_roots if uid not in self._object_owners))
        if identity_key != self._identity_key or self._next_identity == 0.:
            self._next_identity = now
            self._copy_object_focuses(context, blend)
            self._identity_key = (*identity_key[:3],
                                  tuple(uid for uid in selected_roots if uid not in self._object_owners))
        epoch = discovery_geometry_epoch()
        selection_key = (selected_roots, epoch, self._snapshot_revision, int(context.scene.session_uid), context.view_layer.name)
        if selection_key != self._selection_key:
            self._selection_key = selection_key
            selected = selected_visible_meshes(context, max_meshes=4096) if selected_roots else ()
            self.can_sample_selection = bool(selected)
            selected_scene_id = identity(context.scene, SCENE_ID_PROP)
            self._selected_sources = {source_id: obj for obj in selected
                if (source_id := identity(obj, OBJECT_ID_PROP))
                and (selected_scene_id, source_id) in self._scene_records}
        if not self._selected_sources:
            self.projected = ()
            self._projection_key = ()
            self._selected_id = ""
            return
        try:
            view = context.region_data or context.space_data.region_3d
            scene_id = identity(context.scene, SCENE_ID_PROP)
            blend_rows = tuple(row for source_id in self._selected_sources
                               for row in self._scene_records.get((scene_id, source_id), ()))
            identifiers = {row.id for row in blend_rows}
            if self._selected_id not in identifiers:
                self._selected_id = ""
            if not blend_rows:
                self.projected = ()
                self._projection_key = ()
                return
            paths = tuple(sorted({row.metadata.get("source_path", "") for row in blend_rows} - {""}))
            if paths != self._external_paths or now >= self._next_external_check:
                self._external_paths = paths
                self._next_external_check = now + .5
                revisions = []
                for path in paths:
                    try:
                        stat = Path(path).stat()
                        revisions.append((path, stat.st_size, stat.st_mtime_ns))
                    except OSError:
                        revisions.append((path, None, None))
                self._external_revision = tuple(revisions)
            video_ids = {row.metadata.get("source_object_id") for row in blend_rows
                         if row.metadata.get("source_kind") == "video"}
            video_key = tuple(ProjectionFrame.video_signature(context, self._selected_sources[key])
                              for key in sorted(video_ids))
            source_epochs = tuple(focus_source_epoch(obj) for obj in self._selected_sources.values())
            # Read per source, not per focus; no ray casts or whole-scene scan.
            # Visibility membership can change without a geometry/view change
            # (local view, local collections, hiding), just like the X-Ray UI.
            visibility_key = (viewport_focus_visibility(context.space_data), viewport_focus_scope(context.space_data),
                tuple((source_id, focus_source_visible(context, obj))
                      for source_id, obj in self._selected_sources.items()))
            key = (self._snapshot_revision, focus_scene_geometry_epoch(context.scene), source_epochs,
                    int(context.scene.session_uid),
                    context.scene.frame_current, context.view_layer.name, context.region.width, context.region.height,
                    tuple(float(value) for matrix in (view.view_matrix, view.window_matrix) for row in matrix for value in row),
                    selected_roots, self._external_revision, video_key, visibility_key)
            if key == self._projection_key:
                return
            self._projection_key = key
            if self._projection_frame is None:
                self._projection_frame = ProjectionFrame(context)
            frame = self._projection_frame
            frame.refresh(context, self._selected_sources, file_id=identifier,
                          external_revisions=self._external_revision)
            frame.retain(identifiers)
            self.projected = tuple(replace(frame.project(row.id, row.metadata), selected=True) for row in blend_rows)
        except (ValueError, RuntimeError, ReferenceError):
            self.projected = ()

    def _copy_object_focuses(self, context: bpy.types.Context, store: FocusStore) -> None:
        # Observe copied UUIDs before the shared index repairs them. Also catch
        # copies repaired by another service through original data ownership.
        previous = {int(obj.session_uid): str(obj.get(FOCUS_INSTANCE_PROP, identity(obj, OBJECT_ID_PROP)))
                    for obj in bpy.data.objects}
        objects = IDENTITIES.ensure(bpy.data.objects, OBJECT_ID_PROP)
        scenes = IDENTITIES.ensure(bpy.data.scenes, SCENE_ID_PROP)
        IDENTITIES.ensure(bpy.data.meshes, MESH_ID_PROP)
        by_object: dict[str, list[FocusRecord]] = {}
        for row in store.snapshot:
            by_object.setdefault(row.metadata.get("source_object_id", ""), []).append(row)
        changed = False
        for object_id, obj in objects.items():
            uid = int(obj.session_uid)
            old_id = previous[uid]
            if old_id and old_id != object_id and old_id in by_object:
                for scene_id, scene in scenes.items():
                    if scene.objects.get(obj.name) is not obj:
                        continue
                    for old in by_object[old_id]:
                        metadata = store.get(old.id).metadata
                        metadata.update(source_object_id=object_id, source_object=obj.name,
                                        source_scene_id=scene_id, source_asset_id="scene:" + object_id,
                                        source_mesh_id=identity(obj.data, MESH_ID_PROP))
                        copied = store.create(metadata, parent_id=old.id, origin=old.origin,
                                              migration_id=f"object-copy:{old.id}:{object_id}:{scene_id}")
                        self._notify("copied", copied.id, copied.reference())
                        changed = True
            self._object_owners[uid] = (object_id, obj.name)
            if obj.library is None and obj.get(FOCUS_INSTANCE_PROP) != object_id:
                obj[FOCUS_INSTANCE_PROP] = object_id
        if changed:
            self._refresh_snapshot()

    def save_pre(self) -> None:
        for store in self._stores.values():
            store.flush()

    def shutdown(self) -> None:
        if self._closed:
            return
        for store in self._stores.values():
            try:
                store.flush()
            except (FocusStoreError, OSError, RuntimeError):
                logger.exception("Unable to save final focus state")
        stop_discovery_tracking()
        self._closed = True
        self.projected = self.snapshot = ()
        self._stores.clear()
        self._lookup.clear()
        self._changes.clear()
        self._subscribers.clear()
        self._object_owners.clear()
        self._selected_sources.clear()
        self._projection_frame = None
        self._selected_id = ""
        self._scene_records.clear()
