"""Publish explicitly chosen slice copies to existing local resource owners."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from ...i18n import _T
from ..assets.models import ManagedAsset
from ..assets.service import AssetLibraryService
from ..clients.reference_workflow import capture_reference_input, reference_batch
from ..core.asset_params import asset_param_errors
from ..core.image_asset import ImageAssetList
from ..core.media_asset import MediaAssetList
from .document import ImageDocument
from .document_elements import SliceSpec

if TYPE_CHECKING:
    from ..panels.app import AIStudio


class SliceOutputs:
    def __init__(self, app: AIStudio) -> None:
        self.app = app

    def targets(self) -> tuple[tuple[str, str], ...]:
        client = self.app.client
        choices = [("library", _T("Asset Library"))]
        for name in client.get_properties():
            meta = client.get_meta(name)
            if meta.get("type") not in {"IMAGE_LIST", "MEDIA_LIST"}:
                continue
            if meta.get("accept") and "image" not in meta["accept"]:
                continue
            value = client.get_value(name)
            if isinstance(value, (ImageAssetList, MediaAssetList)):
                label = str(meta.get("display_name") or meta.get("name") or name)
                choices.append(("reference:" + name, _T("Reference slot: {name}").format(name=_T(label))))
        return tuple(choices)

    def publish(self, document: ImageDocument, revision: int, spec: SliceSpec,
                excluded: tuple[int, ...], destination: str, prefix: str) -> None:
        """Freeze the clicked reference owner before deferring any disk work."""
        client = self.app.client
        guard = None
        if destination not in {key for key, _label in self.targets()}:
            self.app.push_error_message(_T("The reference slot changed. Try again."))
            return
        if destination.startswith("reference:"):
            prop = destination.partition(":")[2]
            guard = capture_reference_input(client, prop)

        def run() -> None:
            try:
                if (self.app.is_closed() or self.app.image_edit.document is not document
                        or document.revision != revision or (guard is not None
                            and (self.app.client is not client or not guard.valid()))):
                    raise ValueError("Image or reference target changed before slicing. Try again.")
                editor = self.app.image_edit._shared_elements(document)
                if guard is not None:
                    candidate = deepcopy(guard.target)
                    bounds = editor.slice_bounds(spec) if spec.mode != "alpha" else tuple(
                        tile.bounds for tile in editor.slice_preview(spec))
                    for index in range(1, len(bounds) + 1):
                        if index not in excluded:
                            candidate.add(f"slice_{index:04d}.png")
                    if asset_param_errors(candidate, client.get_meta(guard.prop)):
                        raise ValueError("Selected slices exceed the reference slot limits. Select fewer slices.")
                paths = editor.export_slices(document.workspace / "slice-outputs" / uuid4().hex,
                                              spec, prefix=prefix, excluded_indices=excluded)
                if destination == "library":
                    service = AssetLibraryService.get_instance()
                    def imported(assets: list[ManagedAsset], error: Exception | None) -> None:
                        try:
                            uncategorized = [asset.id for asset in assets if not asset.category]
                            if error is None and uncategorized:
                                collection = service.store.create_collection(Path(document.source_path).stem + " · " + _T("Slices"))
                                service.store.set_assets_category(uncategorized, collection.id)
                        except (KeyError, OSError, RuntimeError, ValueError) as grouping_error:
                            error = grouping_error
                        if not self.app.is_closed():
                            if error is not None:
                                self.app.push_error_message(str(error))
                            else:
                                self.app.push_success_message(_T("Added {count} slices to the asset library").format(count=len(assets)))
                    service.import_files_async([str(path) for path in paths], imported)
                elif guard is not None:
                    # The trial copy validates all additions; the actual list preserves
                    # existing asset identities and prompt bindings.
                    with reference_batch(client):
                        for path in paths:
                            guard.target.add(str(path), name=path.stem)
                    self.app.push_success_message(_T("Added {count} slices as references").format(count=len(paths)))
            except (KeyError, OSError, RuntimeError, ValueError) as error:
                self.app.push_error_message(_T(str(error)))

        self.app.image_edit._schedule_action("publish-image-slices", run)
