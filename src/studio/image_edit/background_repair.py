"""Offline background-hole preview and self-contained repair handoff.

This module does not submit an AI task. A repair result is an inferred image,
and its candidate must use a dedicated accept action that preserves elements.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import json
import os
import re

import numpy as np

from .document import ImageCandidate, ImageDocument
from .document_elements import DocumentElements, _State, _read_rgba, _save_state, _write_png
from .pixel_layers import composite_layers


PngWriter = Callable[[Path, np.ndarray], None]
RgbaReader = Callable[[Path], np.ndarray]
_FILES = ("source.png", "hole.png", "mask.png")
_ARCHIVE_FILES = frozenset((*_FILES, "repair.json"))
_MAX_BUNDLE_BYTES = 1024 * 1024 * 1024
_MAX_MANIFEST_BYTES = 16 * 1024
_ID = re.compile(r"[0-9a-f]{32}\Z")
_SHA = re.compile(r"[0-9a-f]{64}\Z")


@dataclass(frozen=True)
class HolePreview:
    document_id: str
    base_revision: int
    element_id: str
    source_bounds: tuple[int, int, int, int]
    source_rgba: np.ndarray
    hole_rgba: np.ndarray
    mask: np.ndarray


@dataclass(frozen=True)
class RepairDraft:
    archive: Path
    archive_sha256: str
    document_id: str
    base_revision: int
    element_id: str
    source_frame_asset: str
    pixel_layers_asset: str
    width: int
    height: int
    color_space: str
    source_bounds: tuple[int, int, int, int]
    source_rgba_sha256: str
    hole_rgba_sha256: str
    mask_sha256: str


@dataclass(frozen=True)
class RepairInputs:
    source_png: Path
    hole_png: Path
    mask_png: Path


@dataclass(frozen=True)
class RepairResultInput:
    image_path: Path
    document_id: str
    base_revision: int
    draft_sha256: str
    color_space: str


@dataclass(frozen=True)
class RepairCandidate:
    """A candidate that must use a layer-preserving acceptance transaction."""

    candidate: ImageCandidate
    acceptance: Literal["preserve_pixel_layers"] = "preserve_pixel_layers"

    @property
    def id(self) -> str:
        return self.candidate.id

    @property
    def status(self) -> str:
        return self.candidate.status

    @property
    def base_revision(self) -> int:
        return self.candidate.base_revision

    @property
    def label(self) -> str:
        return self.candidate.label


def _digest_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest_array(array: np.ndarray) -> str:
    return sha256(np.ascontiguousarray(array).data).hexdigest()


def _rgba(value: np.ndarray, width: int, height: int) -> np.ndarray:
    if (not isinstance(value, np.ndarray) or value.dtype != np.uint8
            or value.shape != (height, width, 4)):
        raise ValueError("Repair image must be uint8 RGBA at the document dimensions")
    return value


def hole_preview(elements: DocumentElements, element_id: str) -> HolePreview:
    """Show the selected element's original position as a transparent hole."""
    state = elements._state()
    item = next((item for item in state.elements if item.id == element_id), None)
    if item is None:
        raise KeyError(element_id)
    pixel = item.pixel
    if pixel.source_bounds is None or pixel.selection_mask is None:
        raise ValueError("This element has no editable source selection")
    frame = elements.document.state.frame
    width, height = frame.width, frame.height
    x0, y0, x1, y1 = pixel.source_bounds
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("The element source bounds no longer match the document")
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y0:y1, x0:x1] = np.where(pixel.pixels[..., 3] > 0, pixel.selection_mask, 0)
    if not np.any(mask):
        raise ValueError("The element has no visible pixels to repair")

    # Elements may have moved independently. Rebuild the frozen source by
    # placing every extracted element at its recorded source bounds; this keeps
    # another foreground extraction from turning into an accidental hole in the
    # repair input.
    originals = []
    for extracted in state.elements:
        bounds = extracted.pixel.source_bounds
        if bounds is None:
            raise ValueError("Every extracted element must retain source bounds")
        ox, oy, _, _ = bounds
        originals.append(replace(extracted.pixel, x=float(ox), y=float(oy),
                                 scale=1.0, visible=True, opacity=1.0))
    source = composite_layers(state.base, tuple(originals))
    hole = source.copy()
    for row in range(0, height, 256):
        end = min(row + 256, height)
        remaining = 255 - mask[row:end].astype(np.uint16)
        alpha = source[row:end, :, 3].astype(np.uint16)
        hole[row:end, :, 3] = ((alpha * remaining + 127) // 255).astype(np.uint8)
    hole[..., :3][hole[..., 3] == 0] = 0
    for array in (source, hole, mask):
        array.setflags(write=False)
    return HolePreview(elements.document.id, elements.document.revision, element_id,
                       pixel.source_bounds, source, hole, mask)


def _write_verified_png(path: Path, pixels: np.ndarray, writer: PngWriter, reader: RgbaReader) -> None:
    writer(path, pixels)
    if not path.is_file() or not path.stat().st_size:
        raise OSError("Unable to write background-repair PNG")
    decoded = _rgba(reader(path), pixels.shape[1], pixels.shape[0])
    if not np.array_equal(decoded, pixels):
        raise ValueError("Background-repair PNG changed pixels during encoding")


def _blend_repair_into_base(base: np.ndarray, result: np.ndarray, mask: np.ndarray) -> np.ndarray:
    repaired = base.copy()
    for row in range(0, mask.shape[0], 128):
        end = min(row + 128, mask.shape[0])
        region = repaired[row:end]
        inferred = result[row:end]
        coverage = mask[row:end]
        full = coverage == 255
        region[full] = inferred[full]
        partial = (coverage > 0) & ~full
        if not np.any(partial):
            continue
        weight = coverage[partial].astype(np.float32) / 255.0
        old = region[partial].astype(np.float32)
        new = inferred[partial].astype(np.float32)
        old_alpha = old[:, 3] / 255.0
        new_alpha = new[:, 3] / 255.0
        alpha = old_alpha * (1.0 - weight) + new_alpha * weight
        premultiplied = (old[:, :3] * (old_alpha * (1.0 - weight))[:, None]
                         + new[:, :3] * (new_alpha * weight)[:, None])
        pixels = np.zeros((len(weight), 4), dtype=np.uint8)
        np.divide(premultiplied, alpha[:, None], out=premultiplied, where=alpha[:, None] > 0)
        pixels[:, :3] = np.rint(np.clip(premultiplied, 0, 255)).astype(np.uint8)
        pixels[:, 3] = np.rint(np.clip(alpha * 255, 0, 255)).astype(np.uint8)
        region[partial] = pixels
    return repaired


def _zip_info(name: str) -> ZipInfo:
    info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = ZIP_DEFLATED
    return info


def export_repair_draft(
    elements: DocumentElements,
    element_id: str,
    destination: Path,
    *,
    write_png: PngWriter = _write_png,
    read_rgba: RgbaReader = _read_rgba,
) -> RepairDraft:
    """Freeze source, mask, hole and identity in a portable .ihorepair archive."""
    output = Path(destination)
    if output.suffix.lower() != ".ihorepair" or output.exists():
        raise ValueError("Choose a new .ihorepair output file")
    if output.resolve(strict=False).is_relative_to(elements.document.workspace.resolve()):
        raise ValueError("Export the repair handoff outside the working draft")
    preview = hole_preview(elements, element_id)
    document = elements.document
    if document.revision != preview.base_revision:
        raise ValueError("The document changed during repair preparation")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{uuid4().hex}.tmp")
    try:
        with TemporaryDirectory(prefix=".repair-inputs-", dir=output.parent) as stage_name:
            stage = Path(stage_name)
            mask_rgba = np.empty((*preview.mask.shape, 4), dtype=np.uint8)
            mask_rgba[..., :3] = preview.mask[..., None]
            mask_rgba[..., 3] = 255
            images = {"source.png": preview.source_rgba, "hole.png": preview.hole_rgba,
                      "mask.png": mask_rgba}
            for name, pixels in images.items():
                _write_verified_png(stage / name, pixels, write_png, read_rgba)
            if document.revision != preview.base_revision:
                raise ValueError("The document changed during repair preparation")
            frame = document.state.frame
            manifest = {
                "version": 1, "kind": "background_repair_handoff",
                "document_id": preview.document_id, "base_revision": preview.base_revision,
                "element_id": preview.element_id,
                "source_frame_asset": frame.asset,
                "pixel_layers_asset": document.state.resource("pixel_layers"),
                "width": frame.width, "height": frame.height,
                "color_space": document.color_space,
                "source_bounds": list(preview.source_bounds),
                "mask_convention": "opaque_grayscale_white_repair",
                "result_semantics": "estimated_background",
                "source_rgba_sha256": _digest_array(preview.source_rgba),
                "hole_rgba_sha256": _digest_array(preview.hole_rgba),
                "mask_sha256": _digest_array(preview.mask),
                "files": {name: _digest_file(stage / name) for name in _FILES},
            }
            encoded = json.dumps(manifest, ensure_ascii=False, allow_nan=False,
                                 sort_keys=True, separators=(",", ":")).encode("utf-8")
            if len(encoded) > _MAX_MANIFEST_BYTES:
                raise ValueError("Background-repair metadata is too large")
            with ZipFile(temporary, "w", allowZip64=True) as archive:
                for name in _FILES:
                    archive.write(stage / name, arcname=name)
                archive.writestr(_zip_info("repair.json"), encoded)
        if temporary.stat().st_size > _MAX_BUNDLE_BYTES:
            raise ValueError("Background-repair archive is too large")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return load_repair_draft(output, read_rgba=read_rgba)


def _validate_manifest(raw: dict) -> None:
    if (type(raw) is not dict or set(raw) != {
            "version", "kind", "document_id", "base_revision", "element_id",
            "source_frame_asset", "pixel_layers_asset", "width", "height", "color_space",
            "source_bounds", "mask_convention", "result_semantics",
            "source_rgba_sha256", "hole_rgba_sha256", "mask_sha256", "files",
    } or raw["version"] != 1 or raw["kind"] != "background_repair_handoff"
            or raw["mask_convention"] != "opaque_grayscale_white_repair"
            or raw["result_semantics"] != "estimated_background"):
        raise ValueError("Invalid background-repair metadata")
    if (type(raw["document_id"]) is not str or not _ID.fullmatch(raw["document_id"])
            or type(raw["element_id"]) is not str or not _ID.fullmatch(raw["element_id"])
            or type(raw["base_revision"]) is not int or raw["base_revision"] < 0
            or type(raw["width"]) is not int or not 1 <= raw["width"] <= 8192
            or type(raw["height"]) is not int or not 1 <= raw["height"] <= 8192
            or type(raw["color_space"]) is not str or not 1 <= len(raw["color_space"]) <= 128):
        raise ValueError("Invalid background-repair identity or dimensions")
    bounds = raw["source_bounds"]
    if (type(bounds) is not list or len(bounds) != 4
            or any(type(edge) is not int for edge in bounds)
            or not (0 <= bounds[0] < bounds[2] <= raw["width"]
                    and 0 <= bounds[1] < bounds[3] <= raw["height"])):
        raise ValueError("Invalid background-repair bounds")
    for name in ("source_frame_asset", "pixel_layers_asset"):
        if type(raw[name]) is not str or not raw[name] or len(raw[name]) > 256:
            raise ValueError("Invalid background-repair source identity")
    for name in ("source_rgba_sha256", "hole_rgba_sha256", "mask_sha256"):
        if type(raw[name]) is not str or not _SHA.fullmatch(raw[name]):
            raise ValueError("Invalid background-repair pixel digest")
    files = raw["files"]
    if (type(files) is not dict or set(files) != set(_FILES)
            or any(type(value) is not str or not _SHA.fullmatch(value) for value in files.values())):
        raise ValueError("Invalid background-repair file digests")


def _verify_decoded_images(archive_path: Path, raw: dict, reader: RgbaReader) -> None:
    width, height = raw["width"], raw["height"]
    with TemporaryDirectory(prefix=".repair-verify-") as stage_name:
        stage = Path(stage_name)
        with ZipFile(archive_path) as archive:
            for name in _FILES:
                path = stage / name
                with archive.open(name) as source, path.open("wb") as output:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        output.write(block)
                pixels = _rgba(reader(path), width, height)
                if name == "mask.png":
                    if (not np.array_equal(pixels[..., 0], pixels[..., 1])
                            or not np.array_equal(pixels[..., 0], pixels[..., 2])
                            or not np.all(pixels[..., 3] == 255)):
                        raise ValueError("Background-repair mask must be opaque grayscale")
                    mask = pixels[..., 0]
                    x0, y0, x1, y1 = raw["source_bounds"]
                    if (not np.any(mask[y0:y1, x0:x1])
                            or np.any(mask[:y0]) or np.any(mask[y1:])
                            or np.any(mask[y0:y1, :x0]) or np.any(mask[y0:y1, x1:])):
                        raise ValueError("Background-repair mask exceeds the source element")
                    digest = _digest_array(mask)
                    expected = raw["mask_sha256"]
                else:
                    digest = _digest_array(pixels)
                    expected = raw[f"{name.removesuffix('.png')}_rgba_sha256"]
                if digest != expected:
                    raise ValueError("Background-repair pixel checksum mismatch")
                path.unlink()


def load_repair_draft(
    archive_path: Path, *, read_rgba: RgbaReader | None = None,
) -> RepairDraft:
    """Recover a portable handoff and verify every embedded file checksum."""
    path = Path(archive_path)
    if path.stat().st_size > _MAX_BUNDLE_BYTES:
        raise ValueError("Background-repair archive is too large")
    with ZipFile(path) as archive:
        infos = archive.infolist()
        if (len(infos) != len(_ARCHIVE_FILES)
                or {item.filename for item in infos} != _ARCHIVE_FILES
                or any(item.is_dir() or item.file_size > _MAX_BUNDLE_BYTES for item in infos)
                or sum(item.file_size for item in infos) > _MAX_BUNDLE_BYTES):
            raise ValueError("Invalid background-repair archive entries")
        if archive.getinfo("repair.json").file_size > _MAX_MANIFEST_BYTES:
            raise ValueError("Background-repair metadata is too large")
        raw = json.loads(archive.read("repair.json"))
        _validate_manifest(raw)
        for name in _FILES:
            digest = sha256()
            with archive.open(name) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != raw["files"][name]:
                raise ValueError("Background-repair archive checksum mismatch")
    if read_rgba is not None:
        _verify_decoded_images(path, raw, read_rgba)
    return RepairDraft(
        path, _digest_file(path), raw["document_id"], raw["base_revision"],
        raw["element_id"], raw["source_frame_asset"], raw["pixel_layers_asset"],
        raw["width"], raw["height"], raw["color_space"], tuple(raw["source_bounds"]),
        raw["source_rgba_sha256"], raw["hole_rgba_sha256"], raw["mask_sha256"],
    )


def materialize_repair_inputs(draft: RepairDraft, destination_dir: Path) -> RepairInputs:
    """Extract frozen inputs to a new directory for an explicit later handoff."""
    verified = load_repair_draft(draft.archive)
    if verified != draft:
        raise ValueError("The background-repair handoff changed")
    destination = Path(destination_dir)
    if destination.exists():
        raise FileExistsError("Choose a new directory for repair inputs")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".repair-export-", dir=destination.parent) as stage_name:
        stage = Path(stage_name)
        with ZipFile(draft.archive) as archive:
            for name in _FILES:
                with archive.open(name) as source, (stage / name).open("wb") as output:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        output.write(block)
        os.replace(stage, destination)
    return RepairInputs(destination / "source.png", destination / "hole.png", destination / "mask.png")


def register_repair_result(
    document: ImageDocument,
    draft: RepairDraft,
    result: RepairResultInput,
    *,
    read_rgba: RgbaReader = _read_rgba,
) -> RepairCandidate:
    """Validate a full-frame result and register it as a rejectable candidate.

    Do not call ImageDocument.accept_candidate on this result: that action
    drops pixel layers. The editor must accept a repair via a layer-preserving
    transaction and keep this candidate rejectable until then.
    """
    verified = load_repair_draft(draft.archive, read_rgba=read_rgba)
    if verified != draft or result.draft_sha256 != draft.archive_sha256:
        raise ValueError("The background-repair handoff changed")
    if (result.document_id != draft.document_id or document.id != draft.document_id
            or type(result.base_revision) is not int or result.base_revision != draft.base_revision):
        raise ValueError("Repair result belongs to a different document revision")
    if result.color_space != draft.color_space or document.color_space != draft.color_space:
        raise ValueError("Repair result color space does not match the source")
    if (document.revision == draft.base_revision
            and (document.state.frame.asset != draft.source_frame_asset
                 or document.state.resource("pixel_layers") != draft.pixel_layers_asset)):
        raise ValueError("The source pixels changed without a document revision")
    path = Path(result.image_path)
    if path.suffix.lower() != ".png" or not path.is_file():
        raise ValueError("Repair result must be a readable PNG")
    _rgba(read_rgba(path), draft.width, draft.height)
    candidate = document.add_candidate(
        path, draft.width, draft.height,
        document_id=draft.document_id, base_revision=draft.base_revision,
        label="Background repair (inferred)",
        kind="background_repair",
        repair_draft_path=draft.archive,
        repair_draft_sha256=draft.archive_sha256,
        repair_source_asset=draft.source_frame_asset,
        repair_pixel_layers_asset=draft.pixel_layers_asset,
    )
    return RepairCandidate(candidate)


def _compose_repair_candidate(
    document: ImageDocument,
    elements: DocumentElements,
    candidate_id: str,
    *,
    read_rgba: RgbaReader,
    stage: Path,
) -> tuple[RepairDraft, _State, np.ndarray]:
    if elements.document is not document:
        raise ValueError("The pixel elements belong to a different image document")
    _, candidate = document._find_candidate(candidate_id)
    if candidate.kind != "background_repair":
        raise ValueError("The candidate is not a background-repair result")
    if candidate.status != "ready" or candidate.base_revision != document.revision:
        raise ValueError("The repair candidate is no longer based on this revision")
    if (candidate.repair_source_asset != document.state.frame.asset
            or candidate.repair_pixel_layers_asset != document.state.resource("pixel_layers")):
        raise ValueError("The source or foreground elements changed after repair preparation")

    draft_path = document._asset_path(candidate.repair_draft_asset)
    draft = load_repair_draft(draft_path, read_rgba=read_rgba)
    if (draft.archive_sha256 != candidate.repair_draft_sha256
            or draft.document_id != document.id
            or draft.base_revision != candidate.base_revision
            or draft.source_frame_asset != candidate.repair_source_asset
            or draft.pixel_layers_asset != candidate.repair_pixel_layers_asset
            or (draft.width, draft.height) != (
                document.state.frame.width, document.state.frame.height)
            or draft.color_space != document.color_space):
        raise ValueError("The frozen background-repair identity changed")
    state = elements._state()
    frame = document.state.frame
    width, height = frame.width, frame.height
    result_rgba = _rgba(read_rgba(document.candidate_path(candidate_id)), width, height)
    inputs = materialize_repair_inputs(draft, stage / "inputs")
    mask_rgba = _rgba(read_rgba(inputs.mask_png), width, height)
    repair_mask = mask_rgba[..., 0]
    if not np.any(repair_mask):
        raise ValueError("The background-repair mask contains no pixels")
    repaired_base = _blend_repair_into_base(state.base, result_rgba, repair_mask)
    repaired_state = _State(repaired_base, state.elements, state.groups)
    composite = composite_layers(
        repaired_base, tuple(item.pixel for item in repaired_state.elements),
    )
    if document.revision != draft.base_revision:
        raise ValueError("The document changed during background-repair composition")
    return draft, repaired_state, composite


def preview_repair_candidate(
    document: ImageDocument,
    elements: DocumentElements,
    candidate_id: str,
    *,
    read_rgba: RgbaReader = _read_rgba,
) -> np.ndarray:
    """Return the exact clipped-and-composited RGBA that acceptance would show."""
    with TemporaryDirectory(prefix=".repair-preview-") as temporary_name:
        _, _, composite = _compose_repair_candidate(
            document, elements, candidate_id,
            read_rgba=read_rgba, stage=Path(temporary_name),
        )
    return composite


def accept_repair_result(
    document: ImageDocument,
    elements: DocumentElements,
    candidate_id: str,
    *,
    read_rgba: RgbaReader = _read_rgba,
    write_png: PngWriter = _write_png,
) -> bool:
    """Accept a repair only inside its frozen mask, preserving editable elements."""
    with TemporaryDirectory(prefix=".repair-accept-", dir=document.workspace) as temporary_name:
        stage = Path(temporary_name)
        draft, repaired_state, composite = _compose_repair_candidate(
            document, elements, candidate_id, read_rgba=read_rgba, stage=stage,
        )
        resource_path = stage / "pixel_layers.ihopixels"
        frame_path = stage / "repaired.png"
        _save_state(resource_path, repaired_state, draft.width, draft.height)
        _write_verified_png(frame_path, composite, write_png, read_rgba)
        if document.revision != draft.base_revision:
            raise ValueError("The document changed during background-repair acceptance")
        changed = document.accept_repair_candidate(
            candidate_id, repaired_frame=frame_path, pixel_layers=resource_path,
        )

    elements._cache_key = ""
    elements._cache = None
    return changed
