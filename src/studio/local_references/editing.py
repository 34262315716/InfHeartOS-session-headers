"""Prepare an editable image-mask draft from a frozen local reference.

Preparation is worker-safe and does not open UI, modify Blender or submit a
task. The full clean snapshot is mandatory: a crop or annotated context cannot
stand in for the original canvas. Adoption belongs to ImageEditModeUI on TIMER.
"""
from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path

import numpy as np

from ..core.source_locations import merge_source_locations
from ..image_edit.layers import EditSession
from .imaging import MAX_SOURCE_BYTES, _pixel_rect, _read_image, source_file_revision
from .models import normalize_local_reference, normalize_point, normalize_rect, point_crop_rect


def _reference_sources(metadata: dict, supplied: Sequence[dict]) -> list[dict]:
    object_id = metadata.get("source_object_id", "")
    derived = [{"document_id": metadata.get("source_file_id", ""),
                "scene_id": metadata.get("source_scene_id", ""),
                "view_layer": metadata.get("view", {}).get("view_layer", ""),
                "selected": [object_id] if object_id else [], "active": object_id,
                "view": deepcopy(metadata.get("view", {}).get("state", {}))}]
    return merge_source_locations(tuple(supplied), derived)


def prepare_local_reference_edit(metadata: dict, *, source_locations: Sequence[dict] = (),
                                 instruction: str = "") -> EditSession:
    """Return one full-image session with an undoable rectangular selection.

    The rectangle is an initial editable selection, never a semantic object
    mask. A video's immutable image frame is edited as a still image. Model
    appearance and material samples are deliberately not treated as 3D edits.
    """
    reference = normalize_local_reference(metadata)
    if not reference:
        raise ValueError("The local reference is invalid")
    if reference.get("source_kind") not in {"image", "video"} or reference.get("kind") not in {"point", "region"}:
        raise ValueError("Model surface and material references cannot open the image mask editor")
    raw_path = reference.get("source_snapshot_path", "")
    if not raw_path:
        raise ValueError("This reference has no full image snapshot; pick the region again")
    source = Path(raw_path)
    if not source.is_file():
        raise ValueError("The full image snapshot is unavailable; pick the region again")
    if source.stat().st_size > MAX_SOURCE_BYTES:
        raise ValueError("The local reference source image is too large.")
    point = normalize_point(reference.get("point"))
    region = normalize_rect(reference.get("rect"))
    if (metadata.get("point") is not None and point is None
            or metadata.get("rect") is not None and region is None):
        raise ValueError("The local reference coordinates are invalid.")
    if region is None:
        if point is None:
            raise ValueError("The local reference coordinates are invalid.")
        region = point_crop_rect(point)
    point = point or ((region[0] + region[2]) * .5, (region[1] + region[3]) * .5)
    revision = source_file_revision(source)
    pixels = _read_image(source)
    height, width = pixels.shape[:2]
    del pixels
    if source_file_revision(source) != revision:
        raise ValueError("The source image changed while the reference was captured.")
    selection = np.zeros((height, width), dtype=np.uint8)
    left, top, right, bottom = _pixel_rect(region, width, height)
    selection[top:bottom, left:right] = 255
    session = EditSession(str(source), width, height)
    session.source_image_revision = revision
    session.local_reference = deepcopy(reference)
    session.source_locations = _reference_sources(reference, source_locations)
    layer = session.add_layer(instruction.strip(), record_undo=False)
    layer.add_selection(selection, point)
    return session
