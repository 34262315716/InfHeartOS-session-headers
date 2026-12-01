"""A focus marker's part as the user sees and drags it: the hover card and the asset payload.

The object markers, their cards, the discovery panel's rows and chat
@references show the same part card and drag the same payload: the part's crop
with its place on the object. Crops of focuses saved in the .blend are packed,
so draw code reads the resolved files from ``FocusPreviews``, which resolves
them on the TIMER.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ...i18n import _T
from ...logger import logger
from ..gui.asset_drag_payload import AssetDragPayload, iter_asset_leaves
from ..gui.hover_media_types import HoverMedia
from .focus_store import FocusStoreError
from .models import normalize_local_reference

if TYPE_CHECKING:
    from ..panels.app import AIStudio
    from .focus_store import FocusRecord


# Kind tags of discovered parts, as the panel's rows name them.
KIND_LABELS = {"part": "Part", "entity": "Whole object", "appearance": "Appearance"}
_CACHE_LIMIT = 512


@dataclass(frozen=True)
class FocusEvidence:
    """Readable files of one marker: its crop and the clean whole picture it was cut from."""
    crop: str = ""
    snapshot: str = ""


_UNRESOLVED = FocusEvidence()


class FocusPreviews:
    """Readable evidence files of focus markers: draw reads them, the TIMER resolves them.

    The files change only with a new capture (the focus generation); renames,
    recognition and chat changes advance the revision and keep them.
    """

    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self._paths: dict[str, tuple[int, FocusEvidence]] = {}
        self._queued: set[str] = set()

    def crop(self, record: FocusRecord) -> str:
        """The marker's crop as a file path, or "" until it has been resolved."""
        return self.evidence(record).crop

    def evidence(self, record: FocusRecord) -> FocusEvidence:
        """The marker's crop and whole picture, empty until they have been resolved.

        A marker is drawn while its capture is still being prepared: an empty
        result is kept only until the record names its crop.
        """
        cached = self._paths.get(record.id)
        if (cached is not None and cached[0] == record.generation
                and (cached[1].crop or not record.metadata.get("crop_path"))):
            return cached[1]
        if record.id not in self._queued:
            self._queued.add(record.id)
            self.app.schedule_action(lambda _context, identifier=record.id: self._resolve(identifier))
        return _UNRESOLVED

    def _resolve(self, identifier: str) -> None:
        self._queued.discard(identifier)
        try:
            record = self.app.asset_focus.get(identifier)
        except (FocusStoreError, OSError, RuntimeError):
            logger.debug("The focus crop could not be resolved", exc_info=True)
            record = None
        if record is None:
            self._paths.pop(identifier, None)
            return
        if len(self._paths) >= _CACHE_LIMIT:
            self._paths.clear()
        metadata = record.metadata
        crop = str(metadata.get("crop_path") or metadata.get("preview_path") or "")
        snapshot = str(metadata.get("source_snapshot_path") or metadata.get("context_path") or "")
        self._paths[identifier] = (record.generation, FocusEvidence(crop, snapshot))
        self.app._tag_host_redraw()


def focus_part_payload(record: FocusRecord, crop: str) -> AssetDragPayload | None:
    """The part as an image asset that keeps its place on the object, as a dragged @reference does."""
    if not crop:
        return None
    reference = normalize_local_reference(dict(record.reference(), crop_path=crop, preview_path=crop))
    if not reference:
        return None
    return AssetDragPayload("image", path=crop, label=str(record.metadata.get("label") or ""),
                            source="local_reference", asset_id=record.id, source_list_id="asset-focus",
                            preview_path=crop, local_reference=reference)


def focus_part_ids(payload: AssetDragPayload | None) -> tuple[str, ...]:
    """The markers of a payload made only of dragged parts, in order; () for anything else."""
    leaves = tuple(iter_asset_leaves(payload)) if payload is not None else ()
    identifiers = tuple(str(item.local_reference.get("focus_id") or "") for item in leaves
                        if item.source == "local_reference")
    return identifiers if leaves and len(identifiers) == len(leaves) and all(identifiers) else ()


def focus_part_label(record: FocusRecord) -> str:
    """"#3 · Blade": the marker's number and name, as its label on the object reads."""
    label = str(record.metadata.get("label") or _T("Local reference"))
    return f"#{record.display_ordinal} · {label}" if record.display_ordinal else label


def part_description(metadata: dict) -> str:
    """What the AI said about the part: its chosen candidate's description, else the recognition's."""
    candidate = metadata.get("target_candidate") or {}
    semantic = metadata.get("semantic") or {}
    return str(candidate.get("description") or semantic.get("description") or "")


def _part_details(metadata: dict, *, in_chat: bool) -> str:
    """"Part · From “Lamp” · In the chat": the kind, the source and the chat state."""
    candidate = metadata.get("target_candidate") or {}
    details = [_T(KIND_LABELS.get(candidate.get("kind", ""), "Part"))]
    source = str(metadata.get("source_object") or metadata.get("source_name") or "")
    if source:
        details.append(_T("From “{name}”").format(name=source))
    details.append(_T("In the chat") if in_chat else _T("Not in the chat"))
    return " · ".join(details)


def focus_hover_media(record: FocusRecord, crop: str, *, in_chat: bool) -> HoverMedia:
    """The hover card: the crop, the marker's name, the AI's description, its kind, source and chat state."""
    return HoverMedia(path=crop, kind="image", title=focus_part_label(record), note=part_description(record.metadata),
                      details=_part_details(record.metadata, in_chat=in_chat), preview_path=crop,
                      key="focus:" + record.id)


def reference_hover_media(reference: dict, *, title: str) -> HoverMedia:
    """The same card for a chat @reference whose marker is not in this file: its own crop and description."""
    crop = str(reference.get("crop_path") or reference.get("preview_path") or "")
    return HoverMedia(path=crop, kind="image", title=title, note=part_description(reference),
                      details=_part_details(reference, in_chat=True), preview_path=crop,
                      key="reference:" + str(reference.get("id") or crop))


__all__ = ["FocusEvidence", "FocusPreviews", "KIND_LABELS", "focus_hover_media", "focus_part_ids", "focus_part_label",
           "focus_part_payload", "part_description", "reference_hover_media"]
