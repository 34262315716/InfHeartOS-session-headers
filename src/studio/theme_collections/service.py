"""Theme plans and receipts belong to the existing asset collection manifest."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
import threading
import uuid

from ..assets.models import AssetCollection, AssetLibrarySnapshot
from ..assets.store import AssetLibraryStore
from ..assets.import_service import AssetImportService
from ..assets.browser_model import generation_key
from .plan import ThemePlan


class ThemeConflict(ValueError):
    """The reviewed input or plan is no longer current."""


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class ThemeCollectionService:
    _collect_lock = threading.RLock()

    def __init__(self, store: AssetLibraryStore) -> None:
        self.store = store

    def get(self, key: str) -> AssetCollection:
        collection = self.store.load().collections.get(key)
        if collection is None or not collection.theme:
            raise ValueError('Theme collection was not found')
        return deepcopy(collection)

    def create(self, name: str, brief: str, references: list[str], *, settings: dict | None = None) -> AssetCollection:
        name = name.strip()
        if not name or not brief.strip():
            raise ValueError('Enter a collection name and brief')
        def change(snapshot: AssetLibrarySnapshot) -> str:
            key = uuid.uuid4().hex
            self._references(snapshot, references)
            snapshot.collections[key] = AssetCollection(id=key, name=name[:160], theme={
                'version': 1, 'revision': 1, 'settings': deepcopy(settings or {}), 'brief': brief, 'references': list(dict.fromkeys(references)),
                'plan': {}, 'confirmed': '', 'reference_hashes': {}, 'results': {}, 'jobs': {},
                'session_id': '', 'scenes': {}, 'result_hashes': {}, 'sample_approvals': {}, 'updated_at': time.time(),
            })
            return key
        _, key = self.store.transaction(change)
        return self.get(key)

    def _references(self, snapshot: AssetLibrarySnapshot, keys: list[str]) -> dict[str, str]:
        values = {}
        for key in keys:
            asset = snapshot.assets.get(key)
            if asset is None or asset.hidden:
                raise ValueError('A referenced asset is missing or in the trash')
            values[key] = file_digest(self.store.managed_path(asset))
        return values

    @staticmethod
    def _theme(snapshot: AssetLibrarySnapshot, key: str, revision: int | None = None) -> dict:
        collection = snapshot.collections.get(key)
        if collection is None or not collection.theme:
            raise ValueError('Theme collection was not found')
        theme = collection.theme
        if revision is not None and theme['revision'] != revision:
            raise ThemeConflict('The theme changed; review the latest plan')
        theme['updated_at'] = time.time()
        return theme

    def update_brief(self, key: str, name: str, brief: str, references: list[str], revision: int, *, settings: dict | None = None) -> None:
        if not name.strip() or not brief.strip():
            raise ValueError('Enter a collection name and brief')
        def change(snapshot: AssetLibrarySnapshot) -> None:
            theme = self._theme(snapshot, key, revision)
            self._references(snapshot, references)
            theme.update(settings=deepcopy(settings or theme.get('settings', {})), brief=brief, references=list(dict.fromkeys(references)), confirmed='', revision=revision + 1)
            snapshot.collections[key].name = name.strip()[:160]
        self.store.transaction(change)

    def propose(self, key: str, raw: dict, revision: int) -> ThemePlan:
        plan = ThemePlan.parse(raw)
        def change(snapshot: AssetLibrarySnapshot) -> None:
            theme = self._theme(snapshot, key, revision)
            for slot in plan.slots:
                if slot.route == 'reuse':
                    self._references(snapshot, [slot.asset_id])
            # Stable slot IDs retain receipts; changed specifications need a new result.
            previous = {s['id']: s for s in theme.get('plan', {}).get('slots', [])}
            changed = {slot['id'] for slot in plan.to_dict()['slots'] if previous.get(slot['id']) != slot}
            if theme.get('plan', {}).get('style') != plan.style:
                changed.update(slot.id for slot in plan.slots if slot.route != 'reuse')
            while True:
                affected = {slot.id for slot in plan.slots if changed.intersection(slot.dependencies)}
                if affected <= changed:
                    break
                changed.update(affected)
            valid = {slot.id for slot in plan.slots} - changed
            results = {k: v for k, v in theme.get('results', {}).items() if k in valid}
            theme.update(plan=plan.to_dict(), confirmed='', revision=revision + 1, results=results)
            for field in ('result_hashes', 'sample_approvals'):
                theme[field] = {k: v for k, v in theme.get(field, {}).items() if k in valid}
        self.store.transaction(change)
        return plan

    def confirm(self, key: str, revision: int) -> str:
        def change(snapshot: AssetLibrarySnapshot) -> str:
            theme = self._theme(snapshot, key, revision)
            plan = ThemePlan.parse(theme['plan'])
            ids = theme['references'] + [s.asset_id for s in plan.slots if s.route == 'reuse']
            theme['reference_hashes'] = self._references(snapshot, list(dict.fromkeys(ids)))
            theme['confirmed'] = plan.digest
            return plan.digest
        return self.store.transaction(change)[1]

    def validate_execution(self, key: str, digest: str) -> ThemePlan:
        theme = self.get(key).theme
        plan = ThemePlan.parse(theme['plan'])
        if not digest or theme['confirmed'] != digest or plan.digest != digest:
            raise ThemeConflict('Confirm the current production plan first')
        live = self._references(self.store.load(), list(theme['reference_hashes']))
        if live != theme['reference_hashes']:
            raise ThemeConflict('Reference files changed after confirmation; confirm again')
        return plan

    def set_session(self, key: str, session_id: str) -> None:
        def change(snapshot: AssetLibrarySnapshot) -> None:
            self._theme(snapshot, key)['session_id'] = session_id
        self.store.transaction(change)

    def bind_asset(self, key: str, slot_id: str, asset_id: str, digest: str) -> None:
        plan = self.validate_execution(key, digest)
        slot = plan.slot(slot_id)
        def change(snapshot: AssetLibrarySnapshot) -> None:
            theme = self._theme(snapshot, key)
            if theme['confirmed'] != digest:
                raise ThemeConflict('The plan changed')
            self._references(snapshot, [asset_id])
            asset = snapshot.assets[asset_id]
            if asset.media_type.value != ('model' if slot.kind == 'material' else slot.kind):
                raise ValueError('The asset type does not match the planned asset')
            theme['results'][slot_id] = asset_id
            theme.setdefault('result_hashes', {})[slot_id] = file_digest(self.store.managed_path(asset))
            theme.setdefault('sample_approvals', {}).pop(slot_id, None)
            if key not in asset.collection_ids:
                asset.collection_ids.append(key)
        self.store.transaction(change)

    def approve_samples(self, key: str, digest: str) -> None:
        plan = self.validate_execution(key, digest)
        samples = [slot for slot in plan.slots if slot.sample]
        def change(snapshot: AssetLibrarySnapshot) -> None:
            theme = self._theme(snapshot, key)
            if theme['confirmed'] != digest:
                raise ThemeConflict('The plan changed')
            approvals = {}
            for slot in samples:
                asset_id = theme['results'].get(slot.id, '')
                if not asset_id:
                    raise ValueError('Complete every sample before approving samples')
                actual = self._references(snapshot, [asset_id])[asset_id]
                if actual != theme.get('result_hashes', {}).get(slot.id):
                    raise ThemeConflict('A produced asset changed; bind it again before continuing')
                approvals[slot.id] = [asset_id, actual]
            theme['sample_approvals'] = approvals
        self.store.transaction(change)

    def validate_samples(self, key: str, plan: ThemePlan) -> None:
        theme = self.get(key).theme
        for slot in plan.slots:
            if not slot.sample:
                continue
            asset_id = theme['results'].get(slot.id, '')
            actual = self._references(self.store.load(), [asset_id]).get(asset_id) if asset_id else ''
            if not actual or theme.get('sample_approvals', {}).get(slot.id) != [asset_id, actual]:
                raise ThemeConflict('Produce and approve the sample assets first')

    def validate_slot(self, key: str, slot_id: str, digest: str) -> ThemePlan:
        plan = self.validate_execution(key, digest)
        slot = plan.slot(slot_id)
        prerequisites: set[str] = set()
        def include_dependencies(item_id: str) -> None:
            for dependency in plan.slot(item_id).dependencies:
                if dependency not in prerequisites:
                    prerequisites.add(dependency)
                    include_dependencies(dependency)
        for sample in plan.slots:
            if sample.sample:
                include_dependencies(sample.id)
        if not slot.sample and slot_id not in prerequisites:
            self.validate_samples(key, plan)
        theme = self.get(key).theme
        for dependency in slot.dependencies:
            asset_id = theme['results'].get(dependency, '')
            if not asset_id:
                raise ValueError('Complete the asset dependencies first')
            actual = self._references(self.store.load(), [asset_id])[asset_id]
            if actual != theme.get('result_hashes', {}).get(dependency):
                raise ThemeConflict('A produced asset changed; bind it again before continuing')
        return plan

    def record_job(self, key: str, slot_id: str, digest: str, payload: dict) -> None:
        task_id = str(payload.get('task_id') or '')
        if not task_id:
            return
        def change(snapshot: AssetLibrarySnapshot) -> None:
            theme = self._theme(snapshot, key)
            # Keep receipts even if the user edits a plan while a job completes.
            theme['jobs'].setdefault(task_id, {'slot_id': slot_id, 'digest': digest})['snapshot'] = payload
        self.store.transaction(change)

    def job_error(self, key: str, task_id: str, message: str) -> None:
        if self.get(key).theme['jobs'][task_id].get('poll_error') == message:
            return
        def change(snapshot: AssetLibrarySnapshot) -> None:
            self._theme(snapshot, key)['jobs'][task_id]['poll_error'] = message
        self.store.transaction(change)

    def collect_output(self, key: str, task_id: str, payload: dict) -> list[str]:
        with self._collect_lock:
            return self._collect_output(key, task_id, payload)

    def _collect_output(self, key: str, task_id: str, payload: dict) -> list[str]:
        collection = self.get(key)
        job = collection.theme['jobs'][task_id]
        if job.get('collected'):
            return list(job.get('assets', []))
        self.record_job(key, job['slot_id'], job['digest'], payload)
        if job.get('poll_error'):
            self.job_error(key, task_id, '')
        status = payload.get('status')
        if status not in {'success', 'succeeded', 'completed', 'failed', 'cancelled'}:
            return []
        imported = []
        if status in {'success', 'succeeded', 'completed'}:
            for output in payload.get('outputs', []):
                path = Path(output.get('file_path', ''))
                if not path.is_file():
                    continue
                asset = AssetImportService(self.store).import_file(path)
                self.store.assign_collection([asset.id], key)
                self.store.link_generation_outputs({asset.id: [generation_key({'task_id': task_id}, str(path))]})
                imported.append(asset.id)
        binding_error = ('The completed task has no usable output files'
                         if status in {'success', 'succeeded', 'completed'} and not imported else '')
        current = self.get(key).theme
        if imported and current['confirmed'] == job['digest']:
            try:
                slot = ThemePlan.parse(current['plan']).slot(job['slot_id'])
                expected = 'model' if slot.kind == 'material' else slot.kind
                snapshot = self.store.load()
                compatible = [k for k in imported if snapshot.assets[k].media_type.value == expected]
                if compatible:
                    self.bind_asset(key, job['slot_id'], compatible[0], job['digest'])
                else:
                    binding_error = 'The completed task has no output matching the planned asset type'
            except (ValueError, OSError) as exc:
                binding_error = str(exc)
        elif imported:
            binding_error = 'The plan changed; completed assets were kept in the collection'
        def finish(snapshot: AssetLibrarySnapshot) -> None:
            receipt = self._theme(snapshot, key)['jobs'][task_id]
            receipt.update(collected=True, assets=imported, binding_error=binding_error)
        self.store.transaction(finish)
        return imported

    def scene_receipt(self, key: str, scene_id: str, data: dict) -> None:
        def change(snapshot: AssetLibrarySnapshot) -> None:
            self._theme(snapshot, key)['scenes'][scene_id] = data
        self.store.transaction(change)

    def export_plan(self, key: str, path: Path) -> None:
        path.write_text(json.dumps(self.get(key).theme['plan'], ensure_ascii=False, indent=2), encoding='utf-8')
