"""Editable native snapshots for scene-to-library drops."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
import subprocess
import time
from typing import TYPE_CHECKING

import bpy

from .asset_transfer import _snapshot_path, source_models, _source_object, scene_asset_payload
from ..studio.assets.import_service import AssetImportCancelled, ImportProgress

if TYPE_CHECKING:
    from ..studio.gui.asset_drag_payload import AssetDragPayload


def snapshot_library_model(context: bpy.types.Context, payload: AssetDragPayload) -> AssetDragPayload:
    component = payload.source == 'scene_group_component'
    if component:
        source = _source_object(context, payload)
        current = scene_asset_payload(context, source, _component=True)
        if current is None or current.media_kind != 'model':
            raise ValueError('Model source is unavailable')
        roots = (source,)
    else:
        roots = source_models(context, payload)
    objects: dict[int, bpy.types.Object] = {}
    pending = [(item, not component) for item in roots]
    expanded: set[int] = set()
    while pending:
        item, children = pending.pop()
        pointer = item.as_pointer()
        if children and pointer not in expanded:
            expanded.add(pointer)
            pending.extend((child, True) for child in item.children)
        if pointer in objects:
            continue
        objects[pointer] = item
        if item.parent is not None:
            pending.append((item.parent, False))
        for modifier in item.modifiers:
            if modifier.type == 'ARMATURE' and modifier.object is not None:
                pending.append((modifier.object, False))
        for constraint in item.constraints:
            if 'target' in constraint.bl_rna.properties and constraint.target is not None:
                pending.append((constraint.target, False))
    if not objects:
        raise ValueError('Model source is unavailable')
    scene = bpy.data.scenes.new('InfHeart Library Snapshot')
    scene.frame_set(context.scene.frame_current, subframe=context.scene.frame_subframe)
    try:
        for item in objects.values():
            scene.collection.objects.link(item)
        with _snapshot_path('.blend') as path:
            bpy.data.libraries.write(path, {scene}, path_remap='ABSOLUTE', fake_user=True, compress=True)
        return replace(payload, path=path, source_list_id='asset-library:native-snapshot')
    finally:
        bpy.data.scenes.remove(scene)


def pack_library_snapshots(payloads: tuple[AssetDragPayload, ...], binary: str,
                           cancelled: Callable[[], bool], progress: Callable[[ImportProgress], None]) -> None:
    worker = Path(__file__).with_name('asset_library_snapshot_worker.py')
    for index, item in enumerate(payloads):
        if item.source_list_id != 'asset-library:native-snapshot':
            continue
        if cancelled():
            raise AssetImportCancelled('Import canceled')
        progress(ImportProgress(index, len(payloads), name=item.label, phase='pack'))
        path = Path(item.path)
        log = path.with_suffix('.log')
        with log.open('wb') as output:
            process = subprocess.Popen([binary, '--background', '--factory-startup', '--disable-autoexec',
                '--python-exit-code', '1', '--python', str(worker), '--', str(path)],
                stdout=output, stderr=subprocess.STDOUT)
            try:
                while process.poll() is None:
                    if cancelled():
                        process.terminate()
                        raise AssetImportCancelled('Import canceled')
                    time.sleep(.1)
                if process.returncode:
                    raise RuntimeError('Could not pack scene asset dependencies: ' + log.read_text(errors='replace')[-1500:])
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
