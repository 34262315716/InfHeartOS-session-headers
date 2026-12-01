"""Pixel elements and atlas exports backed by one image-document history.

The source frame remains owned by ImageDocument. Each element edit stores a
versioned resource plus a composited PNG in one document revision. Slices are
previews until the user explicitly exports them to a new directory.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from hashlib import blake2b, sha256
from io import BytesIO
import json
import math
from numbers import Integral
import os
from pathlib import Path
import re
from threading import Lock
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import TYPE_CHECKING, Literal, NamedTuple
from uuid import uuid4
import weakref
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from .display_proxy import (
    DISPLAY_MAX_EDGE, downsample_by_step, orient_rgba, proxy_rect, union_rect, update_downsampled,
)
from .document import DocumentState, ImageDocument, ResourceKind
from .pixel_layers import (
    BLEND_MODES, BlendMode, PixelElement, composite_layers, composite_layers_into, extract_element, render_element,
)
from .slicing import (
    AtlasSlice, Bounds, cell_bounds, grid_bounds, guide_bounds, slice_by_alpha,
    slice_by_bounds, validate_bounds,
)
from .tile_store import (
    MAX_TILED_MANIFEST_BYTES as _MAX_TILED_MANIFEST_BYTES, TILED_SUFFIX, ArraySpec, TileStore,
    pack_references,
)
from .vector_path import BezierPath, rasterize_path
from .working_png import WorkingPngBands, write_working_png_bands

if TYPE_CHECKING:
    from .layers import MaskLayer


def _hash_file_digest(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DisplayProxy(NamedTuple):
    """The document as the canvas shows it: area-averaged base plus layers."""

    key: str
    base: np.ndarray
    composite: np.ndarray
    step: int


class StagedCommit(NamedTuple):
    """Files written off the main thread, adopted later as one revision."""

    stage_dir: TemporaryDirectory
    image_path: Path
    resource_path: Path
    digests: dict[Path, str]
    width: int
    height: int
    state: _State
    revision: int
    display: DisplayProxy
    extra_resources: dict[ResourceKind, Path]
    # Full-resolution composite already built for the frame PNG; adopting it
    # keeps exact (pixel-mode) display without a second worker round-trip.
    composite: np.ndarray
    png_bands: WorkingPngBands | None = None


SliceMode = Literal["grid", "cells", "guides", "alpha", "manual"]
PixelSource = Literal["background", "current_layer", "composite"]
MaskSourceKind = Literal["", "path", "selection"]
ResampleMethod = Literal["nearest", "bilinear", "bicubic"]
CanvasAnchor = Literal[
    "top_left", "top", "top_right",
    "left", "center", "right",
    "bottom_left", "bottom", "bottom_right",
]
RgbaReader = Callable[[Path], np.ndarray]
PngWriter = Callable[[Path, np.ndarray], None]
_VERSION = 2
# Tiled resources: the v2 manifest as JSON plus tile references into packs.
_TILED_VERSION = 3
_MAX_ELEMENTS = 64
_MAX_SLICES = 4096
_MAX_ALPHA_RUNS = 1_000_000
_MAX_ARCHIVE_BYTES = 1024 * 1024 * 1024
_MAX_MANIFEST_BYTES = 1024 * 1024
_MAX_TEXT_SPEC_CHARS = 16384
_ID_PATTERN = re.compile(r"[0-9a-f]{32}")
# Second staging thread: ZIP deflate runs beside the frame PNG encode.
_STAGE_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="image-stage-resource")
_PREFIX_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")
# Recent states whose display proxy/composite stay resident, so undo, redo and
# just-committed frames redraw without a decode or a smooth intermediate.
_RECENT_STATES = 6
# Full-resolution composites are the large part (8K RGBA is 256 MiB); older
# entries keep only their display proxy beyond this budget.
_RECENT_COMPOSITE_BYTES = 512 * 1024 * 1024
# Area-averaged layer pixels for display proxies, keyed by the identity of the
# native pixels, the applied visibility mask and the factor. Weak references
# keep a deleted layer's native arrays collectable.
_ELEMENT_PROXIES: dict[tuple[int, int, int],
                       tuple[weakref.ref[np.ndarray], weakref.ref[np.ndarray] | None, np.ndarray]] = {}
_ELEMENT_PROXY_LOCK = Lock()


def _downsampled_element_pixels(element: PixelElement, factor: int) -> np.ndarray:
    """``element``'s masked native pixels area-averaged by ``factor``, cached."""
    mask = element.visibility_mask if element.mask_enabled else None
    key = (id(element.pixels), 0 if mask is None else id(mask), factor)
    with _ELEMENT_PROXY_LOCK:
        cached = _ELEMENT_PROXIES.get(key)
    if (cached is not None and cached[0]() is element.pixels
            and (mask is None if cached[1] is None else cached[1]() is mask)):
        return cached[2]
    proxy = downsample_by_step(element.pixels if mask is None else element.masked_pixels(), factor)
    with _ELEMENT_PROXY_LOCK:
        stale = [entry for entry, (pixels, masks, _proxy) in _ELEMENT_PROXIES.items()
                 if pixels() is None or (masks is not None and masks() is None)]
        for entry in stale:
            del _ELEMENT_PROXIES[entry]
        _ELEMENT_PROXIES[key] = (weakref.ref(element.pixels), None if mask is None else weakref.ref(mask), proxy)
    return proxy


@dataclass(frozen=True)
class ElementInfo:
    id: str
    name: str
    native_size: tuple[int, int]
    source_bounds: tuple[int, int, int, int] | None
    x: float
    y: float
    scale: float
    visible: bool
    opacity: float
    rotation_degrees: float = 0.0
    flip_x: bool = False
    flip_y: bool = False
    locked: bool = False
    group_id: str = ""
    has_mask: bool = False
    mask_enabled: bool = True
    mask_source_layer_id: str = ""
    mask_source_kind: MaskSourceKind = ""
    text_spec: str = ""
    blend_mode: BlendMode = "normal"
    shape_spec: str = ""
    # Vertical scale; ``scale`` is the horizontal one and stands in when omitted.
    scale_y: float | None = None

    @property
    def vertical_scale(self) -> float:
        return self.scale if self.scale_y is None else self.scale_y


@dataclass(frozen=True)
class ElementGroup:
    id: str
    name: str


@dataclass(frozen=True)
class SliceSpec:
    mode: SliceMode
    rows: int = 1
    columns: int = 1
    cell_width: int = 1
    cell_height: int = 1
    include_partial: bool = True
    vertical: tuple[int, ...] = ()
    horizontal: tuple[int, ...] = ()
    alpha_threshold: int = 1
    min_area: int = 1
    connectivity: int = 8
    region: Bounds | None = None
    offset_x: int = 0
    offset_y: int = 0
    gap_x: int = 0
    gap_y: int = 0
    rectangles: tuple[Bounds, ...] = ()


@dataclass(frozen=True)
class _Element:
    id: str
    name: str
    pixel: PixelElement
    locked: bool = False
    group_id: str = ""
    mask_source_layer_id: str = ""
    mask_source_kind: MaskSourceKind = ""
    # Opaque TextSpec JSON (``text_spec.TextSpec.to_json``) for re-editable text layers.
    text_spec: str = ""
    # Opaque ShapeSpec JSON (``shape_layer.ShapeSpec.to_json``) for re-editable shape layers.
    shape_spec: str = ""


@dataclass(frozen=True)
class _State:
    base: np.ndarray
    elements: tuple[_Element, ...]
    groups: tuple[ElementGroup, ...] = ()
    # False once the Background became an ordinary layer; ``base`` is then transparent.
    background: bool = True
    # The Background keeps its pixels while hidden, like any other layer.
    background_visible: bool = True
    # A locked Background refuses pixel edits; images open with it unlocked so they can be painted at once.
    background_locked: bool = False

    def render_base(self) -> np.ndarray:
        """Base pixels as composited; a hidden Background contributes transparency."""
        if self.background and not self.background_visible:
            return _transparent_base(self.base.shape)
        return self.base


@lru_cache(maxsize=4)
def _transparent_base(shape: tuple[int, ...]) -> np.ndarray:
    """Shared read-only empty base, keeping identity stable for display caches."""
    pixels = np.zeros(shape, dtype=np.uint8)
    pixels.flags.writeable = False
    return pixels


# Opaque candidate state for callers that preview before committing.
CandidateState = _State


@dataclass(frozen=True, eq=False)
class LayerLift:
    """A layer lifted out of the composite for a GPU-drawn transform drag.

    ``backdrop`` holds every layer beneath the moving one; ``above`` the
    normal-blend layers still drawn over it, bottom to top.
    """

    identifier: str
    source: _State
    backdrop: _State
    layer: PixelElement
    above: tuple[PixelElement, ...]

_Box = tuple[int, int, int, int]
_EMPTY_BOX: _Box = (0, 0, 0, 0)


class _StageSource(NamedTuple):
    """Outputs of the last adopted commit, reused where the next state is unchanged."""

    state: _State
    composite: np.ndarray
    display: DisplayProxy
    png_bands: WorkingPngBands | None


def _changed_box(before: np.ndarray, after: np.ndarray) -> _Box | None:
    """Native ``(left, top, right, bottom)`` of entries differing between same-shape arrays."""
    if before is after:
        return None
    if before.ndim == 3 and before.shape[2] == 4 and before.flags.c_contiguous and after.flags.c_contiguous:
        before, after = before.view(np.uint32)[..., 0], after.view(np.uint32)[..., 0]
    rows = np.zeros(before.shape[0], dtype=bool)
    columns = np.zeros(before.shape[1], dtype=bool)
    for row in range(0, before.shape[0], 256):
        end = min(row + 256, before.shape[0])
        changed = before[row:end] != after[row:end]
        if changed.ndim == 3:
            changed = changed.any(axis=2)
        rows[row:end] = changed.any(axis=1)
        columns |= changed.any(axis=0)
    changed_rows, changed_columns = np.flatnonzero(rows), np.flatnonzero(columns)
    if not changed_rows.size:
        return None
    return (int(changed_columns[0]), int(changed_rows[0]),
            int(changed_columns[-1]) + 1, int(changed_rows[-1]) + 1)


def _document_box(pixel: PixelElement, native: _Box) -> _Box:
    """Document pixels whose samples can read the native texels in ``native``."""
    # One texel of padding covers bilinear taps reaching into the changed area.
    left, top, right, bottom = native[0] - 1, native[1] - 1, native[2] + 1, native[3] + 1
    corners = [pixel.local_to_document(x, y) for x, y in ((left, top), (right, top), (right, bottom), (left, bottom))]
    return (math.floor(min(x for x, _ in corners)), math.floor(min(y for _, y in corners)),
            math.ceil(max(x for x, _ in corners)) + 1, math.ceil(max(y for _, y in corners)) + 1)


def _bounds_box(pixel: PixelElement) -> _Box:
    left, top, right, bottom = pixel.bounds()
    return math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom)


def _same_placement(before: PixelElement, after: PixelElement) -> bool:
    return (before.pixels.shape == after.pixels.shape and before.x == after.x and before.y == after.y
            and before.scale == after.scale and before.vertical_scale == after.vertical_scale
            and before.rotation_degrees == after.rotation_degrees
            and before.flip_x == after.flip_x and before.flip_y == after.flip_y
            and before.visible == after.visible and before.opacity == after.opacity
            and before.blend_mode == after.blend_mode and before.mask_enabled == after.mask_enabled)


def _element_box(before: PixelElement, after: PixelElement) -> _Box | None:
    """Document area where ``after`` composites differently from ``before``."""
    if not _same_placement(before, after):
        hidden = [not item.visible or item.opacity == 0 for item in (before, after)]
        if all(hidden):
            return None
        boxes = [_bounds_box(item) for item, gone in zip((before, after), hidden) if not gone]
        return union_rect(boxes[0], boxes[-1])
    if not after.visible or after.opacity == 0:
        return None
    native = _changed_box(before.pixels, after.pixels)
    if after.mask_enabled and before.visibility_mask is not after.visibility_mask:
        if before.visibility_mask is None or after.visibility_mask is None:
            native = (0, 0, *after.native_size)
        else:
            mask = _changed_box(before.visibility_mask, after.visibility_mask)
            if mask is not None:
                native = mask if native is None else union_rect(native, mask)
    return None if native is None else _document_box(after, native)


def _dirty_box(before: _State, after: _State) -> _Box | None:
    """Clipped document box outside which both states composite identically.

    ``None`` asks for a full recomposite; an empty box means nothing changed.
    """
    height, width = after.base.shape[:2]
    if (before.base.shape != after.base.shape or len(before.elements) != len(after.elements)
            or any(old.id != new.id for old, new in zip(before.elements, after.elements))
            or before.background_visible != after.background_visible
            or before.background != after.background):
        return None
    box = _changed_box(before.base, after.base)
    for old, new in zip(before.elements, after.elements):
        if old.pixel is not new.pixel:
            changed = _element_box(old.pixel, new.pixel)
            if changed is not None:
                box = union_rect(box, changed)
    if box is None:
        return _EMPTY_BOX
    left, top = max(0, box[0]), max(0, box[1])
    right, bottom = min(width, box[2]), min(height, box[3])
    return (left, top, right, bottom) if right > left and bottom > top else _EMPTY_BOX

def _read_rgba(path: Path) -> np.ndarray:
    if path.suffix.lower() in {".exr", ".hdr", ".tif", ".tiff"}:
        raise ValueError("High-dynamic-range and high-bit-depth sources need the advanced editor")
    # ImageProcessor depends on Blender's imaging runtime; pure document tests
    # can pass their own reader without importing that runtime.
    from ...utils.image_processor import ImageProcessor

    rgba = ImageProcessor._load_straight_rgba_array(str(path))
    if rgba is None:
        raise ValueError("Unable to decode the image document frame")
    return rgba


def _write_png(path: Path, rgba: np.ndarray) -> None:
    from ...utils.image_processor import ImageProcessor

    if not ImageProcessor._save_straight_rgba_array(str(path), rgba):
        raise OSError("Unable to write PNG")


def _cropped_pixel(rgba: np.ndarray) -> PixelElement:
    """Document-sized RGBA cropped to its opaque bounds as one placed layer."""
    occupied = np.argwhere(rgba[..., 3] > 0)
    if occupied.size:
        (y0, x0), (y1, x1) = occupied.min(axis=0), occupied.max(axis=0) + 1
    else:
        x0, y0, x1, y1 = 0, 0, 1, 1
    return PixelElement(np.ascontiguousarray(rgba[y0:y1, x0:x1]), x=float(x0), y=float(y0))


def _rgba(rgba: np.ndarray, width: int, height: int) -> np.ndarray:
    if (not isinstance(rgba, np.ndarray) or rgba.dtype != np.uint8
            or rgba.shape != (height, width, 4)):
        raise ValueError("RGBA pixels must match the document frame dimensions")
    if width > 8192 or height > 8192:
        raise ValueError("Pixel elements support images up to 8192 pixels per edge")
    return rgba


def _zip_info(name: str) -> ZipInfo:
    info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = ZIP_DEFLATED
    # Level 0 still writes valid deflate streams the loader accepts, but as
    # stored blocks: photographic pixels barely compress, so higher levels
    # cost ~10x the time per revision for single-digit percent savings.
    info.compress_level = 0
    return info


class _HashingWriter:
    """Binary file writer that hashes bytes as they are written."""

    def __init__(self, path: Path) -> None:
        self._file = path.open("wb")
        self.digest = sha256()

    def write(self, data: bytes) -> int:
        self.digest.update(data)
        return self._file.write(data)

    def tell(self) -> int:
        return self._file.tell()

    def seek(self, offset: int, whence: int = 0) -> int:
        # ZipFile only seeks back to patch local headers when the stream is
        # seekable; reporting unseekable keeps the hash streaming and exact.
        raise OSError("Hashing writer is not seekable")

    def seekable(self) -> bool:
        return False

    def flush(self) -> None:
        self._file.flush()

    def close(self) -> None:
        self._file.flush()
        os.fsync(self._file.fileno())
        self._file.close()


def _write_array(archive: ZipFile, name: str, array: np.ndarray) -> None:
    with archive.open(_zip_info(name), "w", force_zip64=True) as output:
        np.save(output, np.ascontiguousarray(array), allow_pickle=False)


def _read_array(archive: ZipFile, name: str, max_bytes: int) -> np.ndarray:
    info = archive.getinfo(name)
    if info.file_size > max_bytes + 1024:
        raise ValueError("Pixel-element array exceeds its size limit")
    with archive.open(info) as input_file:
        payload = input_file.read(max_bytes + 1025)
    if len(payload) != info.file_size:
        raise ValueError("Incomplete pixel-element array")
    with BytesIO(payload) as input_file:
        result = np.load(input_file, allow_pickle=False, max_header_size=1024)
        if input_file.tell() != len(payload):
            raise ValueError("Unexpected data after pixel-element array")
    if type(result) is not np.ndarray or result.dtype != np.uint8:
        raise ValueError("Pixel-element arrays must be uint8")
    return result


def _save_state(path: Path, state: _State, width: int, height: int) -> str:
    """Write the editable resource and return its SHA-256 digest."""
    arrays, manifest = _encode_state(state, width, height)
    output = _HashingWriter(path)
    try:
        with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=0, allowZip64=True) as archive:
            for name, array in arrays:
                _write_array(archive, name, array)
            archive.writestr(_zip_info("elements.json"), manifest)
    finally:
        output.close()
    if path.stat().st_size > _MAX_ARCHIVE_BYTES:
        raise ValueError("Pixel-element resource is too large")
    return output.digest.hexdigest()


def _encode_state(state: _State, width: int, height: int) -> tuple[list[tuple[str, np.ndarray]], bytes]:
    """Validate ``state`` and return its archive arrays and manifest bytes."""
    arrays, manifest = _state_manifest(state, width, height)
    return arrays, _manifest_bytes(manifest, _MAX_MANIFEST_BYTES)


def _manifest_bytes(manifest: dict, limit: int) -> bytes:
    data = json.dumps(manifest, ensure_ascii=False, allow_nan=False,
                      sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(data) > limit:
        raise ValueError("Pixel-element metadata is too large")
    return data


def _state_manifest(state: _State, width: int, height: int) -> tuple[list[tuple[str, np.ndarray]], dict]:
    """Validate ``state``; return its named arrays and v2 manifest fields."""
    if len(state.elements) > _MAX_ELEMENTS:
        raise ValueError("Too many pixel elements")
    _rgba(state.base, width, height)
    records = []
    arrays = [("base.npy", state.base)]
    for index, item in enumerate(state.elements):
        pixel = item.pixel
        pixel.validate()
        pixels_name = f"elements/{index:03d}.npy"
        mask_name = f"masks/{index:03d}.npy" if pixel.selection_mask is not None else ""
        visibility_name = f"visibility/{index:03d}.npy" if pixel.visibility_mask is not None else ""
        arrays.append((pixels_name, pixel.pixels))
        if mask_name:
            arrays.append((mask_name, pixel.selection_mask))
        if visibility_name:
            arrays.append((visibility_name, pixel.visibility_mask))
        records.append({
            "id": item.id, "name": item.name, "pixels": pixels_name, "mask": mask_name,
            "source_bounds": pixel.source_bounds, "x": pixel.x, "y": pixel.y,
            "scale": pixel.scale, "visible": pixel.visible, "opacity": pixel.opacity,
            "rotation_degrees": pixel.rotation_degrees, "flip_x": pixel.flip_x,
            "flip_y": pixel.flip_y, "visibility_mask": visibility_name, "mask_enabled": pixel.mask_enabled,
            "locked": item.locked, "group_id": item.group_id,
            "mask_source_layer_id": item.mask_source_layer_id,
            "mask_source_kind": item.mask_source_kind,
        })
        if item.text_spec:
            # Only text layers carry the key, so other manifests stay byte-identical.
            records[-1]["text_spec"] = item.text_spec
        if item.shape_spec:
            records[-1]["shape_spec"] = item.shape_spec
        if pixel.blend_mode != "normal":
            records[-1]["blend_mode"] = pixel.blend_mode
        if not pixel.uniform_scale:
            records[-1]["scale_y"] = pixel.vertical_scale
    manifest = {"version": _VERSION, "width": width, "height": height, "elements": records,
                "groups": [{"id": group.id, "name": group.name} for group in state.groups]}
    if not state.background:
        # Only documents without a Background carry the key, so others stay byte-identical.
        manifest["background"] = False
    else:
        # Hidden or locked backgrounds are rare: keep other manifests byte-identical too.
        if not state.background_visible:
            manifest["background_visible"] = False
        if state.background_locked:
            manifest["background_locked"] = True
    _manifest_bytes(manifest, _MAX_MANIFEST_BYTES)
    # npy headers are small; reserve 1024 bytes for each before writing the ZIP.
    if sum(array.nbytes + 1024 for _, array in arrays) > _MAX_ARCHIVE_BYTES:
        raise ValueError("Pixel-element resource is too large")
    return arrays, manifest


def _save_tiled_state(path: Path, state: _State, width: int, height: int, store: TileStore) -> str:
    """Write a tiled resource; only tiles new to ``store`` reach the disk.

    Returns the asset digest name (``b2-`` + BLAKE2b-256 of the manifest).
    """
    arrays, manifest = _state_manifest(state, width, height)
    manifest["version"] = _TILED_VERSION
    manifest["tiles"] = store.write(arrays, path.parent)
    data = _manifest_bytes(manifest, _MAX_TILED_MANIFEST_BYTES)
    with path.open("wb") as output:
        output.write(data)
        output.flush()
        os.fsync(output.fileno())
    return "b2-" + blake2b(data, digest_size=32).hexdigest()


ArrayReader = Callable[[str, int], np.ndarray]


def _decode_state(raw: dict, width: int, height: int, read_array: ArrayReader) -> tuple[_State, set[str]]:
    """Validate a v1-v3 manifest; return the state and the array names it used."""
    if (type(raw) is not dict or type(raw.get("version")) is not int
            or raw.get("version") not in {1, _VERSION, _TILED_VERSION}
            or set(raw) - {"background", "background_visible", "background_locked"} != ({"version", "width", "height", "elements"}
                                             | ({"groups"} if raw["version"] >= _VERSION else set())
                                             | ({"tiles"} if raw["version"] == _TILED_VERSION else set()))
            or ("background" in raw and (raw["version"] < _VERSION or raw["background"] is not False))
            or ("background_visible" in raw and (raw["version"] < _VERSION
                                                or raw["background_visible"] is not False))
            or ("background" in raw and "background_visible" in raw)
            or ("background_locked" in raw and (raw["version"] < _VERSION or raw["background_locked"] is not True
                                               or "background" in raw))
            or raw["width"] != width or raw["height"] != height
            or type(raw["elements"]) is not list or len(raw["elements"]) > _MAX_ELEMENTS):
        raise ValueError("Invalid pixel-element resource metadata")
    if "groups" in raw and type(raw["groups"]) is not list:
        raise ValueError("Invalid pixel-element groups")
    base = _rgba(read_array("base.npy", width * height * 4), width, height)
    expected = {"base.npy"}
    elements = []
    used_ids = set()
    groups = []
    group_ids = set()
    for group in raw.get("groups", []):
        if (type(group) is not dict or set(group) != {"id", "name"}
                or type(group["id"]) is not str or not _ID_PATTERN.fullmatch(group["id"])
                or group["id"] in group_ids or type(group["name"]) is not str
                or not 1 <= len(group["name"]) <= 128 or len(groups) >= _MAX_ELEMENTS):
            raise ValueError("Invalid pixel-element group")
        group_ids.add(group["id"])
        groups.append(ElementGroup(group["id"], group["name"]))
    for index, record in enumerate(raw["elements"]):
        fields = {
            "id", "name", "pixels", "mask", "source_bounds", "x", "y", "scale", "visible", "opacity",
        }
        if raw["version"] >= _VERSION:
            fields |= {"rotation_degrees", "flip_x", "flip_y", "visibility_mask", "mask_enabled", "locked", "group_id"}
        optional = ({"mask_source_layer_id", "mask_source_kind", "text_spec", "shape_spec", "blend_mode",
                     "scale_y"}
                    if raw["version"] >= _VERSION else set())
        if type(record) is not dict or not fields <= set(record) <= fields | optional:
            raise ValueError("Invalid pixel-element record")
        identifier, name = record["id"], record["name"]
        if (type(identifier) is not str or not _ID_PATTERN.fullmatch(identifier) or identifier in used_ids
                or type(name) is not str or not name or len(name) > 128):
            raise ValueError("Invalid pixel-element identity")
        used_ids.add(identifier)
        pixels_name = f"elements/{index:03d}.npy"
        mask_name = f"masks/{index:03d}.npy" if record["mask"] else ""
        if record["pixels"] != pixels_name or record["mask"] != mask_name:
            raise ValueError("Invalid pixel-element array name")
        expected.add(pixels_name)
        pixels = read_array(pixels_name, 8192 * 8192 * 4)
        mask = None
        if mask_name:
            expected.add(mask_name)
            mask = read_array(mask_name, 8192 * 8192)
        visibility_mask = None
        if record.get("visibility_mask", ""):
            visibility_name = f"visibility/{index:03d}.npy"
            if record["visibility_mask"] != visibility_name:
                raise ValueError("Invalid element visibility-mask name")
            expected.add(visibility_name)
            visibility_mask = read_array(visibility_name, 8192 * 8192)
        locked, group_id = record.get("locked", False), record.get("group_id", "")
        mask_source = record.get("mask_source_layer_id", "")
        mask_kind = record.get("mask_source_kind", "")
        if type(mask_source) is not str or len(mask_source) > 128:
            raise ValueError("Invalid layer-mask source")
        if mask_kind not in ("", "path", "selection") or (not mask_source and mask_kind):
            raise ValueError("Invalid layer-mask source kind")
        text_spec = record.get("text_spec", "")
        if type(text_spec) is not str or len(text_spec) > _MAX_TEXT_SPEC_CHARS:
            raise ValueError("Invalid text-layer record")
        shape_spec = record.get("shape_spec", "")
        if (type(shape_spec) is not str or len(shape_spec) > _MAX_TEXT_SPEC_CHARS
                or (shape_spec and text_spec) or "shape_spec" in record and not shape_spec):
            raise ValueError("Invalid shape-layer record")
        blend_mode = record.get("blend_mode", "normal")
        if blend_mode not in BLEND_MODES or blend_mode == "normal" and "blend_mode" in record:
            raise ValueError("Invalid layer blend mode")
        scale_y = record.get("scale_y")
        if scale_y is not None and (type(scale_y) not in (int, float) or scale_y == record["scale"]):
            raise ValueError("Invalid layer vertical scale")
        if type(locked) is not bool or type(group_id) is not str or (group_id and group_id not in group_ids):
            raise ValueError("Invalid pixel-element organization")
        bounds = record["source_bounds"]
        if bounds is not None and (type(bounds) is not list or len(bounds) != 4):
            raise ValueError("Invalid pixel-element source bounds")
        pixel = PixelElement(
            pixels, x=record["x"], y=record["y"], scale=record["scale"],
            visible=record["visible"], opacity=record["opacity"],
            source_bounds=tuple(bounds) if bounds is not None else None,
            selection_mask=mask,
            rotation_degrees=record.get("rotation_degrees", 0.0),
            flip_x=record.get("flip_x", False), flip_y=record.get("flip_y", False),
            visibility_mask=visibility_mask, mask_enabled=record.get("mask_enabled", True),
            blend_mode=blend_mode, scale_y=scale_y,
        )
        if bounds is not None and not (0 <= bounds[0] < bounds[2] <= width
                                       and 0 <= bounds[1] < bounds[3] <= height):
            raise ValueError("Pixel-element source bounds exceed the canvas")
        elements.append(_Element(identifier, name, pixel, locked, group_id, mask_source, mask_kind, text_spec,
                                 shape_spec))
    return _State(base, tuple(elements), tuple(groups), "background" not in raw,
                  "background_visible" not in raw, "background_locked" in raw), expected


def _load_state(path: Path, width: int, height: int, store: TileStore | None = None) -> _State:
    with path.open("rb") as source:
        tiled = source.read(1) == b"{"
    if tiled:
        return _load_tiled_state(path, width, height, store)
    if path.stat().st_size > _MAX_ARCHIVE_BYTES:
        raise ValueError("Pixel-element resource is too large")
    with ZipFile(path) as archive:
        infos = archive.infolist()
        names = [item.filename for item in infos]
        if (len(names) != len(set(names)) or "elements.json" not in names or "base.npy" not in names
                or len(infos) > 2 + 3 * _MAX_ELEMENTS
                or any(item.is_dir() or item.compress_type != ZIP_DEFLATED for item in infos)
                or sum(item.file_size for item in infos) > _MAX_ARCHIVE_BYTES):
            raise ValueError("Invalid pixel-element resource entries")
        if archive.getinfo("elements.json").file_size > _MAX_MANIFEST_BYTES:
            raise ValueError("Pixel-element metadata is too large")
        raw = json.loads(archive.read("elements.json"))
        if type(raw) is dict and raw.get("version") == _TILED_VERSION:
            raise ValueError("Invalid pixel-element resource metadata")
        state, expected = _decode_state(raw, width, height, lambda name, limit: _read_array(archive, name, limit))
        if set(names) != expected | {"elements.json"}:
            raise ValueError("Unexpected pixel-element resource entries")
        return state


def _load_tiled_state(path: Path, width: int, height: int, store: TileStore | None) -> _State:
    if store is None:
        raise ValueError("Tiled pixel-element resources need their document's tile store")
    if path.stat().st_size > _MAX_TILED_MANIFEST_BYTES:
        raise ValueError("Pixel-element metadata is too large")
    raw = json.loads(path.read_bytes())
    if type(raw) is not dict or raw.get("version") != _TILED_VERSION:
        raise ValueError("Invalid pixel-element resource metadata")
    packs = pack_references(raw)
    arrays: dict[str, ArraySpec] = raw["tiles"]["arrays"]

    def read_array(name: str, limit: int) -> np.ndarray:
        spec = arrays.get(name)
        if spec is None:
            raise ValueError("Missing tiled pixel-element array")
        return store.read(spec, packs, limit)

    state, expected = _decode_state(raw, width, height, read_array)
    if set(arrays) != expected:
        raise ValueError("Unexpected pixel-element resource entries")
    return state


class DocumentElements:
    """Document-bound element operations; call once per finished user gesture."""

    def __init__(
        self,
        document: ImageDocument,
        *,
        source_rgba: np.ndarray | None = None,
        read_rgba: RgbaReader = _read_rgba,
        write_png: PngWriter | None = None,
    ) -> None:
        self.document = document
        self._read_rgba = read_rgba
        # Callers that inject a writer own its format; by default editing
        # revisions use the fast parallel working-PNG writer.
        self._write_png = write_png or _write_png
        self._frame_writer = write_png
        self.tiles = TileStore(document.workspace / "assets")
        self._provided_frame = document.state.frame.asset if source_rgba is not None else ""
        self._provided_rgba = (
            _rgba(source_rgba, document.state.frame.width, document.state.frame.height).copy()
            if source_rgba is not None else None
        )
        self._cache_key = ""
        self._cache: _State | None = None
        self._base_proxy: tuple[np.ndarray, int, np.ndarray] | None = None
        # Preview reuse (UI thread or the panel's preview worker; swapped as
        # whole tuples): (base, step, layer pixels, preview) of the last preview
        # and the composite of a cached bottom run of those layers.
        self._preview_previous: tuple[np.ndarray, int, tuple[PixelElement, ...], np.ndarray] | None = None
        self._preview_prefix: tuple[np.ndarray, int, tuple[PixelElement, ...], np.ndarray] | None = None
        # The same two caches for exact pixel-mode regions, keyed by the region
        # rect (left, top, right, bottom) instead of the proxy step.
        self._region_previous: tuple[np.ndarray, tuple[int, int, int, int],
                                     tuple[PixelElement, ...], np.ndarray] | None = None
        self._region_prefix: tuple[np.ndarray, tuple[int, int, int, int],
                                   tuple[PixelElement, ...], np.ndarray] | None = None
        self._display: DisplayProxy | None = None
        # (native base, its display proxy), published as one tuple so a worker
        # never pairs a base with another revision's proxy.
        self._display_source: tuple[np.ndarray, DisplayProxy] | None = None
        self._composite_cache: tuple[str, np.ndarray] | None = None
        # Last adopted commit's outputs; a stroke re-renders only its dirty box.
        self._stage_source: _StageSource | None = None
        # state key -> (display proxy, composite or None); insertion order is recency.
        self._recent: dict[str, tuple[DisplayProxy, np.ndarray | None]] = {}
        # The pixel worker computes proxies/composites while the UI reads them.
        self._recent_lock = Lock()

    def _remember(self, key: str, display: DisplayProxy | None = None,
                  composite: np.ndarray | None = None) -> None:
        with self._recent_lock:
            previous = self._recent.pop(key, None)
            if display is None:
                if previous is None:
                    return
                display = previous[0]
            if composite is None and previous is not None:
                composite = previous[1]
            self._recent[key] = (display, composite)
            while len(self._recent) > _RECENT_STATES:
                del self._recent[next(iter(self._recent))]
            total = sum(entry[1].nbytes for entry in self._recent.values() if entry[1] is not None)
            for old_key in tuple(self._recent)[:-1]:
                if total <= _RECENT_COMPOSITE_BYTES:
                    break
                old_display, old_composite = self._recent[old_key]
                if old_composite is not None:
                    total -= old_composite.nbytes
                    self._recent[old_key] = (old_display, None)

    def _recent_state(self, key: str) -> tuple[DisplayProxy, np.ndarray | None] | None:
        with self._recent_lock:
            return self._recent.get(key)

    def state_key(self) -> str:
        """Identity of the committed pixel state, without decoding it."""
        return self.document.state.resource("pixel_layers") or self.document.state.frame.asset

    def _state(self) -> _State:
        return self._state_for(self.document.state)

    def _state_for(self, snapshot: DocumentState) -> _State:
        """Decode one immutable document state; a worker passes its snapshot.

        ``DocumentState`` is replaced, never mutated, so reading every field
        from one snapshot cannot mix two revisions.
        """
        frame = snapshot.frame
        asset = snapshot.resource("pixel_layers")
        key = asset or frame.asset
        cache, cache_key = self._cache, self._cache_key
        if key == cache_key and cache is not None:
            return cache
        if asset:
            state = _load_state(self.document.asset_path(asset), frame.width, frame.height, self.tiles)
        else:
            pixels = (self._provided_rgba if frame.asset == self._provided_frame
                      else self._read_rgba(self.document.asset_path(frame.asset)))
            state = _State(_rgba(pixels, frame.width, frame.height).copy(), ())
        if snapshot is self.document.state:
            self._cache, self._cache_key = state, key
        return state

    def elements(self) -> tuple[ElementInfo, ...]:
        return tuple(ElementInfo(item.id, item.name, item.pixel.native_size,
                                 item.pixel.source_bounds, item.pixel.x, item.pixel.y,
                                 item.pixel.scale, item.pixel.visible, item.pixel.opacity,
                                 item.pixel.rotation_degrees, item.pixel.flip_x, item.pixel.flip_y,
                                 item.locked, item.group_id, item.pixel.visibility_mask is not None,
                                 item.pixel.mask_enabled, item.mask_source_layer_id, item.mask_source_kind,
                                 item.text_spec, item.pixel.blend_mode, item.shape_spec,
                                 item.pixel.vertical_scale)
                     for item in self._state().elements)

    def preview_rgba(self) -> np.ndarray:
        state = self._state()
        return composite_layers(state.render_base(), tuple(item.pixel for item in state.elements))

    def base_rgba(self) -> np.ndarray:
        """Return editable base pixels without flattening extracted elements."""
        return self._state().base.copy()

    def has_background(self) -> bool:
        """False once the Background was converted into an ordinary layer."""
        return self._state().background

    def background_visible(self) -> bool:
        """Whether the Background contributes to the composite."""
        return self._state().background_visible

    def background_locked(self) -> bool:
        """Whether the Background refuses pixel edits until it is unlocked."""
        state = self._state()
        return state.background and state.background_locked

    def _require_background_unlocked(self, state: _State) -> None:
        if state.background and state.background_locked:
            raise ValueError("Unlock the background before editing")

    def _preview_state(self, state: _State, max_edge: int | None = None) -> np.ndarray:
        if max_edge is None:
            return composite_layers(state.render_base(), tuple(item.pixel for item in state.elements))
        if type(max_edge) is not int or max_edge < 1:
            raise ValueError("Preview edge limit must be a positive integer")
        # Keep dense layer stacks interactive; this only budgets the temporary
        # preview. Native pixels, the release transaction and export are exact.
        if len(state.elements) >= 12:
            max_edge = min(max_edge, 768)
        step = max(1, math.ceil(max(state.base.shape[:2]) / max_edge))
        return self._compose_preview(state, self._proxy_base(state.render_base(), step), step)

    def _compose_preview(self, state: _State, base_proxy: np.ndarray, step: int) -> np.ndarray:
        """Compose the preview proxy, reusing every part of the previous frame that is still valid.

        Two caches narrow a drag frame: the composite of an unchanged bottom run
        of layers, and the previous preview, whose pixels outside the bounds the
        changed layers touch are still exact.
        """
        pixels = tuple(item.pixel for item in state.elements)
        render_base = state.render_base()
        start, backdrop = 0, base_proxy
        prefix = self._preview_prefix
        if (prefix is not None and prefix[0] is render_base and prefix[1] == step and len(prefix[2]) <= len(pixels)
                and all(cached is pixel for cached, pixel in zip(prefix[2], pixels))):
            start, backdrop = len(prefix[2]), prefix[3]
        previous = self._preview_previous
        reusable = (previous is not None and previous[0] is render_base and previous[1] == step
                    and len(previous[2]) == len(pixels))
        split = start
        if reusable:
            split = max(start, next(
                (index for index, (before, pixel) in enumerate(zip(previous[2], pixels)) if before is not pixel),
                len(pixels)))
        if split > start:
            backdrop = composite_layers(backdrop, self._proxy_pixels(pixels[start:split], step))
            self._preview_prefix = (render_base, step, pixels[:split], backdrop)
            start = split
        proxies = self._proxy_pixels(pixels[start:], step)
        rgba = None
        if reusable:
            rgba = self._reuse_preview_region(previous[2], previous[3], pixels, proxies, start, backdrop, step)
        if rgba is None:
            rgba = composite_layers(backdrop, proxies)
        self._preview_previous = (render_base, step, pixels, rgba)
        return rgba

    def _reuse_preview_region(
        self, before: tuple[PixelElement, ...], previous_rgba: np.ndarray,
        pixels: tuple[PixelElement, ...], proxies: Sequence[PixelElement],
        start: int, backdrop: np.ndarray, step: int,
    ) -> np.ndarray | None:
        """Previous preview with only the bounds the changed layers touch recomposited.

        Outside those bounds every remaining layer paints the same pixels as in
        the previous frame, so the previous preview is already correct there.
        ``None`` means the change spans the whole preview and a full pass is due.
        """
        height, width = previous_rgba.shape[:2]
        old_proxies = self._proxy_pixels(before[start:], step)
        left = top = math.inf
        right = bottom = -math.inf
        for old_proxy, proxy, before_pixel, pixel in zip(old_proxies, proxies, before[start:], pixels[start:]):
            if before_pixel is pixel:
                continue
            for item in (old_proxy, proxy):
                item_left, item_top, item_right, item_bottom = item.bounds()
                left, top = min(left, item_left), min(top, item_top)
                right, bottom = max(right, item_right), max(bottom, item_bottom)
        if left > right or top > bottom:
            return previous_rgba
        left, top = max(0, math.floor(left)), max(0, math.floor(top))
        right, bottom = min(width, math.ceil(right)), min(height, math.ceil(bottom))
        if left >= right or top >= bottom:
            return previous_rgba
        if (left, top, right, bottom) == (0, 0, width, height):
            return None
        region = backdrop[top:bottom, left:right].copy()
        composite_layers_into(region, proxies, (left, top, right, bottom), origin=(left, top))
        result = previous_rgba.copy()
        result[top:bottom, left:right] = region
        return result

    @staticmethod
    def _proxy_pixels(pixels: Sequence[PixelElement], step: int) -> list[PixelElement]:
        proxies = []
        for item in pixels:
            # Immutable during composition: share native arrays, only transform
            # into the proxy canvas. Commits and exports still use full pixels.
            pixel = copy(item)
            scale_y = item.vertical_scale
            factor = math.floor(step / max(item.scale, scale_y))
            if factor < 2:
                pixel.x /= step
                pixel.y /= step
                pixel.scale /= step
                pixel.scale_y = scale_y / step
                proxies.append(pixel)
                continue
            # Minified layers sample an area-averaged copy: bilinear taps on the
            # native pixels cost their full size every drag frame and alias.
            width, height = item.native_size
            center_x = (item.x + width * item.scale / 2) / step
            center_y = (item.y + height * scale_y / 2) / step
            pixel.pixels = _downsampled_element_pixels(item, factor)
            pixel.visibility_mask = None
            pixel.selection_mask = None
            pixel.source_bounds = None
            pixel.scale = item.scale * factor / step
            pixel.scale_y = scale_y * factor / step
            proxy_width, proxy_height = pixel.native_size
            pixel.x = center_x - proxy_width * pixel.scale / 2
            pixel.y = center_y - proxy_height * pixel.scale_y / 2
            proxies.append(pixel)
        return proxies

    def _proxy_base(self, base: np.ndarray, step: int) -> np.ndarray:
        """Area-averaged base, cached while the committed base is unchanged."""
        if step == 1:
            return base
        # One tuple, swapped atomically: background previews read it unlocked.
        cached = self._base_proxy
        if cached is not None and cached[0] is base and cached[1] == step:
            return cached[2]
        proxy = downsample_by_step(base, step)
        if self._cache is not None and base is self._cache.render_base():
            self._base_proxy = (base, step, proxy)
        return proxy

    @classmethod
    def _compose_proxy(cls, state: _State, base_proxy: np.ndarray, step: int) -> np.ndarray:
        return composite_layers(base_proxy, cls._proxy_pixels([item.pixel for item in state.elements], step))

    @staticmethod
    def display_step(width: int, height: int) -> int:
        return max(1, math.ceil(max(width, height) / DISPLAY_MAX_EDGE))

    @classmethod
    def _display_for_state(cls, state: _State, key: str,
                           previous: tuple[np.ndarray, DisplayProxy] | None = None) -> DisplayProxy:
        """Display proxy for ``state``; reuses a previous base proxy where pixels match."""
        step = cls.display_step(state.base.shape[1], state.base.shape[0])
        render_base = state.render_base()
        base = None
        if previous is not None and previous[1].step == step:
            base = update_downsampled(previous[0], previous[1].base, render_base, step)
            if base is previous[1].base:
                base = base.copy()
        if base is None:
            base = downsample_by_step(render_base, step) if step > 1 else render_base.copy()
        return DisplayProxy(key, base, cls._compose_proxy(state, base, step), step)

    def cached_display(self) -> DisplayProxy | None:
        """The display proxy if it is already computed for the current state."""
        display = self._display
        key = self.state_key()
        if display is not None and display.key == key:
            return display
        recent = self._recent_state(key)
        return recent[0] if recent is not None else None

    def display_proxy(self) -> DisplayProxy:
        """Compute the canvas display proxy; may decode, so prefer a worker."""
        snapshot = self.document.state
        key = snapshot.resource("pixel_layers") or snapshot.frame.asset
        display = self._display
        if display is None or display.key != key:
            recent = self._recent_state(key)
            state = self._state_for(snapshot)
            display = recent[0] if recent is not None else self._display_for_state(state, key)
            if snapshot is self.document.state:
                self._display = display
                self._display_source = (state.render_base(), display)
                self._remember(key, display)
        return display

    def current_state(self) -> _State:
        """Immutable committed state; workers may read it without locking."""
        return self._state()

    def cached_composite(self) -> tuple[str, np.ndarray] | None:
        """The full-resolution composite if already computed for the current state."""
        key = self.state_key()
        cached = self._composite_cache
        if cached is not None and cached[0] == key:
            return cached
        recent = self._recent_state(key)
        if recent is not None and recent[1] is not None:
            self._composite_cache = (key, recent[1])
            return self._composite_cache
        return None

    def composite_now(self) -> tuple[str, np.ndarray]:
        """Compute the full-resolution composite; safe on a worker thread."""
        # One snapshot for key and pixels: a commit adopted meanwhile must not
        # file the new composite under the old key.
        snapshot = self.document.state
        key = snapshot.resource("pixel_layers") or snapshot.frame.asset
        state = self._state_for(snapshot)
        composite = composite_layers(state.render_base(), tuple(item.pixel for item in state.elements))
        if snapshot is self.document.state:
            self._composite_cache = (key, composite)
        self._remember(key, composite=composite)
        return key, composite

    @staticmethod
    def compose_state_region(state: _State, base_region: np.ndarray, step: int,
                             left: int, top: int) -> np.ndarray:
        """Composite ``state`` layers over one region of a reduced base preview.

        Integer region offsets keep every sample position identical to the
        full display composite, so a region can replace those pixels exactly.
        """
        proxies = []
        for item in state.elements:
            pixel = copy(item.pixel)
            pixel.x = pixel.x / step - left
            pixel.y = pixel.y / step - top
            pixel.scale_y = pixel.vertical_scale / step
            pixel.scale /= step
            proxies.append(pixel)
        return composite_layers(base_region, proxies)

    @staticmethod
    def state_region(state: _State, rect: tuple[int, int, int, int]) -> np.ndarray:
        """Full-resolution composite of ``state`` inside ``rect`` (left, top, right, bottom)."""
        left, top, right, bottom = rect
        base_region = state.render_base()[top:bottom, left:right]
        return (DocumentElements.compose_state_region(state, base_region, 1, left, top)
                if state.elements else base_region)

    def preview_region(self, state: _State, rect: tuple[int, int, int, int]) -> np.ndarray:
        """Exact composite of ``state`` inside ``rect`` (left, top, right, bottom), equal to ``state_region``.

        Like the proxy preview it reuses the composite of an unchanged bottom
        run of layers and the previous region outside the bounds the changed
        layers touch, so a drag frame recomposites only the moving layer's area.
        The result is shared with the cache; callers must not modify it.
        """
        left, top, right, bottom = rect
        pixels = tuple(item.pixel for item in state.elements)
        render_base = state.render_base()
        start, backdrop = 0, render_base[top:bottom, left:right]
        prefix = self._region_prefix
        if (prefix is not None and prefix[0] is render_base and prefix[1] == rect and len(prefix[2]) <= len(pixels)
                and all(cached is pixel for cached, pixel in zip(prefix[2], pixels))):
            start, backdrop = len(prefix[2]), prefix[3]
        previous = self._region_previous
        reusable = (previous is not None and previous[0] is render_base and previous[1] == rect
                    and len(previous[2]) == len(pixels))
        split = start
        if reusable:
            split = max(start, next(
                (index for index, (before, pixel) in enumerate(zip(previous[2], pixels)) if before is not pixel),
                len(pixels)))
        if split > start:
            backdrop = backdrop.copy()
            composite_layers_into(backdrop, pixels[start:split], rect, origin=(left, top))
            self._region_prefix = (render_base, rect, pixels[:split], backdrop)
            start = split
        rgba = None
        if reusable:
            rgba = self._reuse_region(previous[2], previous[3], pixels, start, backdrop, rect)
        if rgba is None:
            rgba = backdrop.copy()
            composite_layers_into(rgba, pixels[start:], rect, origin=(left, top))
        self._region_previous = (render_base, rect, pixels, rgba)
        return rgba

    @staticmethod
    def _reuse_region(
        before: tuple[PixelElement, ...], previous_rgba: np.ndarray, pixels: tuple[PixelElement, ...],
        start: int, backdrop: np.ndarray, rect: tuple[int, int, int, int],
    ) -> np.ndarray | None:
        """Previous region with only the bounds the changed layers touch recomposited; ``None`` if that is all of it."""
        left = top = math.inf
        right = bottom = -math.inf
        for before_pixel, pixel in zip(before[start:], pixels[start:]):
            if before_pixel is pixel:
                continue
            for item in (before_pixel, pixel):
                item_left, item_top, item_right, item_bottom = item.bounds()
                left, top = min(left, item_left), min(top, item_top)
                right, bottom = max(right, item_right), max(bottom, item_bottom)
        if left > right or top > bottom:
            return previous_rgba
        x0, y0 = max(rect[0], math.floor(left)), max(rect[1], math.floor(top))
        x1, y1 = min(rect[2], math.ceil(right)), min(rect[3], math.ceil(bottom))
        if x0 >= x1 or y0 >= y1:
            return previous_rgba
        if (x0, y0, x1, y1) == rect:
            return None
        region = backdrop[y0 - rect[1]:y1 - rect[1], x0 - rect[0]:x1 - rect[0]].copy()
        composite_layers_into(region, pixels[start:], (x0, y0, x1, y1), origin=(x0, y0))
        result = previous_rgba.copy()
        result[y0 - rect[1]:y1 - rect[1], x0 - rect[0]:x1 - rect[0]] = region
        return result

    def has_elements(self) -> bool:
        return bool(self._state().elements)

    def preview_with_base(self, base_rgba: np.ndarray, *, max_edge: int | None = None) -> np.ndarray:
        state = self._state()
        frame = self.document.state.frame
        base = _rgba(base_rgba, frame.width, frame.height)
        return self._preview_state(replace(state, base=base), max_edge)

    def target_state_base_rgba(self, base_rgba: np.ndarray) -> _State | None:
        """Construct candidate state for base rgba update without committing."""
        state = self._state()
        if not state.background:
            raise ValueError("This document has no background layer; select a layer first.")
        frame = self.document.state.frame
        base = _rgba(base_rgba, frame.width, frame.height)
        if np.array_equal(base, state.base):
            return None
        return replace(state, base=base.copy())

    def apply_base_rgba(self, base_rgba: np.ndarray, *, label: str) -> bool:
        """Commit an edited base and its existing elements as one document step."""
        self._require_background_unlocked(self._state())
        state = self.target_state_base_rgba(base_rgba)
        if state is None:
            return False
        self._commit(state, label)
        return True

    def element_rgba(self, identifier: str) -> np.ndarray:
        item = next((item for item in self._state().elements if item.id == identifier), None)
        if item is None:
            raise KeyError(identifier)
        frame = self.document.state.frame
        return render_element(item.pixel, frame.width, frame.height)

    def groups(self) -> tuple[ElementGroup, ...]:
        return self._state().groups

    def commit_flat_frame(
        self, path: Path, width: int, height: int, *, label: str,
        resources: Mapping[ResourceKind, Path] | None = None,
    ) -> bool:
        """Adopt flat edits only without pixel layers, preserving empty groups."""
        retained = dict(resources or {})
        if self.document.state.resource("pixel_layers"):
            state = self._state()
            if state.elements:
                raise ValueError("This tool cannot edit a document with extracted elements yet.")
            if state.groups:
                base = _rgba(self._read_rgba(path), width, height)
                with TemporaryDirectory(prefix=".pixel-elements-", dir=self.document.workspace) as stage_name:
                    resource = Path(stage_name) / "elements.zip"
                    _save_state(resource, replace(state, base=base), width, height)
                    retained["pixel_layers"] = resource
                    return self.document.commit_frame_with_resources(
                        path, width, height, retained, label=label,
                    )
        return self.document.commit_frame_with_resources(path, width, height, retained, label=label)

    def _element(self, identifier: str) -> _Element:
        item = next((item for item in self._state().elements if item.id == identifier), None)
        if item is None:
            raise KeyError(identifier)
        return item

    def native_element_rgba(self, identifier: str) -> np.ndarray:
        """Owned native pixels before the independent editable visibility mask."""
        return self._element(identifier).pixel.pixels.copy()

    def element_mask(self, identifier: str) -> np.ndarray:
        pixel = self._element(identifier).pixel
        return (pixel.visibility_mask.copy() if pixel.visibility_mask is not None
                else np.full(pixel.pixels.shape[:2], 255, dtype=np.uint8))

    def sample_rgba(self, source: PixelSource = "background", *, element_id: str = "") -> np.ndarray:
        """Read the pixels one extraction source selector names."""
        if source == "background":
            return self.base_rgba()
        if source == "composite":
            return self.preview_rgba()
        if source == "current_layer":
            return self.element_rgba(element_id)
        raise ValueError("Unknown pixel sampling source")

    def element_corners(self, identifier: str) -> tuple[tuple[float, float], ...]:
        return self._element(identifier).pixel.corners()

    def element_bounds(self, identifier: str) -> tuple[float, float, float, float]:
        return self._element(identifier).pixel.bounds()

    def document_to_element(self, identifier: str, x: float, y: float) -> tuple[float, float]:
        return self._element(identifier).pixel.document_to_local(x, y)

    def element_to_document(self, identifier: str, x: float, y: float) -> tuple[float, float]:
        return self._element(identifier).pixel.local_to_document(x, y)

    def hit_test(self, x: float, y: float, *, alpha_threshold: int = 1,
                 include_locked: bool = False) -> str | None:
        if not 1 <= alpha_threshold <= 255:
            raise ValueError("Alpha threshold must be between 1 and 255")
        for item in reversed(self._state().elements):
            pixel = item.pixel
            if not pixel.visible or (item.locked and not include_locked):
                continue
            local_x, local_y = pixel.document_to_local(x, y)
            width, height = pixel.native_size
            if not (0 <= local_x < width and 0 <= local_y < height):
                continue
            if item.text_spec:
                # Glyph gaps are transparent; text is picked by its box like Photoshop.
                return item.id
            px, py = math.floor(local_x), math.floor(local_y)
            alpha = float(pixel.pixels[py, px, 3]) * pixel.opacity
            if pixel.visibility_mask is not None and pixel.mask_enabled:
                alpha *= float(pixel.visibility_mask[py, px]) / 255
            if alpha >= alpha_threshold:
                return item.id
        return None

    def _replace_pixel(self, identifier: str, pixel: PixelElement) -> _State:
        state = self._state()
        item = self._element(identifier)
        if item.locked:
            raise ValueError("Unlock the pixel layer before editing")
        return replace(state, elements=tuple(replace(entry, pixel=pixel) if entry.id == identifier else entry
                                             for entry in state.elements))

    def preview_element_rgba(self, identifier: str, rgba: np.ndarray, *, max_edge: int | None = None) -> np.ndarray:
        item = self._element(identifier)
        width, height = item.pixel.native_size
        pixel = replace(item.pixel, pixels=_rgba(rgba, width, height))
        state = self._replace_pixel(identifier, pixel)
        return self._preview_state(state, max_edge)

    def target_state_element_rgba(self, identifier: str, rgba: np.ndarray) -> _State | None:
        """Construct candidate state for element rgba update without committing."""
        item = self._element(identifier)
        width, height = item.pixel.native_size
        pixels = _rgba(rgba, width, height)
        state = self._replace_pixel(identifier, replace(item.pixel, pixels=pixels))
        if np.array_equal(pixels, item.pixel.pixels):
            return None
        return state

    def apply_element_rgba(self, identifier: str, rgba: np.ndarray, *, label: str) -> bool:
        state = self.target_state_element_rgba(identifier, rgba)
        if state is None:
            return False
        self._commit(state, label)
        return True

    def preview_element_mask(self, identifier: str, mask: np.ndarray | None,
                             *, max_edge: int | None = None, enabled: bool | None = None) -> np.ndarray:
        prior = self._element(identifier).pixel
        state = self._replace_pixel(identifier, replace(prior, visibility_mask=mask,
                                    mask_enabled=prior.mask_enabled if enabled is None else enabled))
        return self._preview_state(state, max_edge)

    def target_state_element_mask(self, identifier: str, mask: np.ndarray | None,
                                  *, source_layer_id: str | None = None,
                                  enabled: bool | None = None, source_kind: MaskSourceKind | None = None) -> _State | None:
        """Construct candidate state for element mask update without committing."""
        item = self._element(identifier)
        prior = item.pixel
        source_id = item.mask_source_layer_id if source_layer_id is None else source_layer_id
        kind = item.mask_source_kind if source_kind is None else source_kind
        if mask is None:
            source_id = ""
        if not source_id:
            kind = ""
        if type(source_id) is not str or len(source_id) > 128:
            raise ValueError("Invalid layer-mask source")
        if kind not in ("", "path", "selection"):
            raise ValueError("Invalid layer-mask source kind")
        mask_enabled = prior.mask_enabled if enabled is None else enabled
        state = self._replace_pixel(identifier, replace(prior, visibility_mask=mask, mask_enabled=mask_enabled))
        state = replace(state, elements=tuple(replace(entry, mask_source_layer_id=source_id, mask_source_kind=kind)
                                              if entry.id == identifier else entry for entry in state.elements))
        if (mask_enabled == prior.mask_enabled and source_id == item.mask_source_layer_id and kind == item.mask_source_kind
                and ((prior.visibility_mask is None and mask is None)
                or (prior.visibility_mask is not None and mask is not None
                    and np.array_equal(prior.visibility_mask, mask)))):
            return None
        return state

    def update_element_mask(self, identifier: str, mask: np.ndarray | None,
                            *, label: str = "Edit layer mask", source_layer_id: str | None = None,
                            enabled: bool | None = None, source_kind: MaskSourceKind | None = None) -> bool:
        state = self.target_state_element_mask(identifier, mask, source_layer_id=source_layer_id,
                                              enabled=enabled, source_kind=source_kind)
        if state is None:
            return False
        self._commit(state, label)
        return True

    def invert_element_mask(self, identifier: str, *, label: str = "Invert layer mask") -> bool:
        mask = self._element(identifier).pixel.visibility_mask
        if mask is None:
            return False
        return self.update_element_mask(identifier, 255 - mask, label=label)

    def apply_element_mask(self, identifier: str, *, label: str = "Apply layer mask") -> bool:
        """Bake the layer mask into pixel alpha and remove it, even while it is disabled."""
        item = self._element(identifier)
        prior = item.pixel
        if prior.visibility_mask is None:
            return False
        pixels = prior.pixels.copy()
        pixels[..., 3] = np.rint(pixels[..., 3].astype(np.float32)
                                 * prior.visibility_mask.astype(np.float32) / 255).astype(np.uint8)
        state = self._replace_pixel(identifier, replace(prior, pixels=pixels, visibility_mask=None,
                                                        mask_enabled=True))
        state = replace(state, elements=tuple(replace(entry, mask_source_layer_id="", mask_source_kind="")
                                              if entry.id == identifier else entry for entry in state.elements))
        self._commit(state, label)
        return True

    def apply_selection_mask(self, identifier: str, mask: np.ndarray, *, source_layer_id: str = "",
                             label: str = "Apply selection as layer mask") -> bool:
        """Rebuild a native mask from an explicit document-space selection."""
        frame = self.document.state.frame
        if (not isinstance(mask, np.ndarray) or mask.dtype != np.uint8
                or mask.shape != (frame.height, frame.width)):
            raise ValueError("Selection mask must match the document canvas")
        native_mask = self._native_selection(self._element(identifier).pixel, mask)
        return self.update_element_mask(identifier, native_mask, source_layer_id=source_layer_id, label=label,
                                        enabled=True, source_kind="selection")

    def apply_path_mask(self, identifier: str, path: BezierPath, *, feather_pixels: float = 0.0,
                        source_layer_id: str = "", label: str = "Apply path as layer mask") -> bool:
        """Explicit refresh only: source path identity is durable, pixels stay owned."""
        frame = self.document.state.frame
        mask = rasterize_path(path, frame.width, frame.height, feather_pixels=feather_pixels)
        native_mask = self._native_selection(self._element(identifier).pixel, mask)
        return self.update_element_mask(identifier, native_mask, source_layer_id=source_layer_id, label=label,
                                        enabled=True, source_kind="path")

    @staticmethod
    def _native_selection(pixel: PixelElement, mask: np.ndarray) -> np.ndarray:
        """Sample a canvas selection in the transformed layer's native space."""
        height, width = pixel.pixels.shape[:2]
        angle = math.radians(pixel.rotation_degrees % 360)
        cosine, sine = math.cos(angle), math.sin(angle)
        columns = (np.arange(width, dtype=np.float32)[None, :] + 0.5 - width / 2) * pixel.scale
        rows = (np.arange(height, dtype=np.float32)[:, None] + 0.5 - height / 2) * pixel.vertical_scale
        columns *= -1 if pixel.flip_x else 1
        rows *= -1 if pixel.flip_y else 1
        output = np.zeros((height, width), dtype=np.uint8)
        for row in range(0, height, 128):
            end = min(row + 128, height)
            x = pixel.x + width * pixel.scale / 2 + cosine * columns - sine * rows[row:end] - 0.5
            y = pixel.y + height * pixel.vertical_scale / 2 + sine * columns + cosine * rows[row:end] - 0.5
            left, top = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
            sample = np.zeros((end - row, width), dtype=np.float32)
            for dy in (0, 1):
                iy = top + dy
                for dx in (0, 1):
                    ix = left + dx
                    weight = ((1 - (x - left)) if dx == 0 else x - left) * ((1 - (y - top)) if dy == 0 else y - top)
                    valid = (ix >= 0) & (ix < mask.shape[1]) & (iy >= 0) & (iy < mask.shape[0])
                    sample += mask[np.clip(iy, 0, mask.shape[0] - 1), np.clip(ix, 0, mask.shape[1] - 1)] * weight * valid
            output[row:end] = np.rint(np.clip(sample, 0, 255)).astype(np.uint8)
        return output

    def extract_mask(self, mask: np.ndarray, *, name: str = "", label: str = "Extract element",
                     source: PixelSource = "background", element_id: str = "",
                     mode: Literal["cut", "copy"] = "cut", source_layer_id: str = "",
                     source_kind: MaskSourceKind = "selection") -> str:
        state = self._state()
        frame = self.document.state.frame
        if (not isinstance(mask, np.ndarray) or mask.dtype != np.uint8
                or mask.shape != (frame.height, frame.width)):
            raise ValueError("Selection mask must match the document canvas")
        if mode not in {"cut", "copy"}:
            raise ValueError("Extraction mode must be cut or copy")
        if type(source_layer_id) is not str or len(source_layer_id) > 128:
            raise ValueError("Invalid layer-mask source")
        if source_kind not in ("", "path", "selection"):
            raise ValueError("Invalid layer-mask source kind")
        if len(state.elements) >= _MAX_ELEMENTS:
            raise ValueError("Too many pixel elements")
        if source == "composite" and mode == "cut":
            raise ValueError("Visible composite supports copy only; select a layer to cut")
        identifier = uuid4().hex
        title = name.strip() or f"Element {len(state.elements) + 1}"
        if len(title) > 128:
            raise ValueError("Pixel-element name is too long")
        elements = list(state.elements)
        group_id = ""
        insert_at = len(elements)
        if source == "current_layer":
            item = self._element(element_id)
            if mode == "cut" and item.locked:
                raise ValueError("Unlock the pixel layer before cutting")
            original = item.pixel
            if not original.visible or original.opacity == 0:
                raise ValueError("Selection contains no visible source pixels")
            local_mask = self._native_selection(original, mask)
            effective_pixels = original.masked_pixels()
            effective_pixels[..., 3] = np.rint(effective_pixels[..., 3].astype(np.float32)
                                              * original.opacity).astype(np.uint8)
            remaining, pixel = extract_element(effective_pixels, local_mask)
            assert pixel.source_bounds is not None
            x0, y0, x1, y1 = pixel.source_bounds
            source_crop = original.pixels[y0:y1, x0:x1]
            matte = np.zeros(source_crop.shape[:2], dtype=np.float32)
            np.divide(pixel.pixels[..., 3].astype(np.float32) * 255,
                      source_crop[..., 3], out=matte, where=source_crop[..., 3] > 0)
            center_x, center_y = original.local_to_document((x0 + x1) / 2, (y0 + y1) / 2)
            pixel = replace(pixel, x=center_x - pixel.native_size[0] * original.scale / 2,
                            y=center_y - pixel.native_size[1] * original.vertical_scale / 2,
                            scale=original.scale, scale_y=original.vertical_scale, rotation_degrees=original.rotation_degrees,
                            flip_x=original.flip_x, flip_y=original.flip_y,
                            source_bounds=None, pixels=source_crop,
                            visibility_mask=np.rint(np.clip(matte, 0, 255)).astype(np.uint8))
            source_index = next(index for index, entry in enumerate(elements) if entry.id == element_id)
            insert_at = source_index + 1
            group_id = item.group_id
            if mode == "cut":
                raw_alpha = original.pixels[..., 3].astype(np.float32) * original.opacity
                remaining_mask = np.zeros(raw_alpha.shape, dtype=np.float32)
                np.divide(remaining[..., 3].astype(np.float32) * 255, raw_alpha,
                          out=remaining_mask, where=raw_alpha > 0)
                updated = replace(original, visibility_mask=np.rint(np.clip(remaining_mask, 0, 255)).astype(np.uint8),
                                  mask_enabled=True)
                elements[source_index] = replace(item, pixel=updated)
            base = state.base
        else:
            source_pixels = self.sample_rgba(source)
            remaining, pixel = extract_element(source_pixels, mask)
            assert pixel.source_bounds is not None
            x0, y0, x1, y1 = pixel.source_bounds
            pixel = replace(pixel, pixels=source_pixels[y0:y1, x0:x1],
                            visibility_mask=mask[y0:y1, x0:x1])
            if mode == "cut" and source == "background":
                self._require_background_unlocked(state)
            base = remaining if mode == "cut" else state.base
        elements.insert(insert_at, _Element(identifier, title, pixel, group_id=group_id,
                                            mask_source_layer_id=source_layer_id,
                                            mask_source_kind=source_kind if source_layer_id else ""))
        self._commit(replace(state, base=base, elements=tuple(elements)), label)
        return identifier

    def extract_layer(self, layer: MaskLayer, *, name: str = "", label: str = "Extract element",
                      source: PixelSource = "background", element_id: str = "",
                      mode: Literal["cut", "copy"] = "cut") -> str:
        frame = self.document.state.frame
        return self.extract_mask(layer.mask(frame.width, frame.height), name=name, label=label,
                                 source=source, element_id=element_id, mode=mode, source_layer_id=layer.id)

    def extract_path(self, path: BezierPath, *, feather_pixels: float = 0.0,
                     name: str = "", label: str = "Extract element", source: PixelSource = "background",
                     element_id: str = "", mode: Literal["cut", "copy"] = "cut", source_layer_id: str = "") -> str:
        frame = self.document.state.frame
        mask = rasterize_path(path, frame.width, frame.height, feather_pixels=feather_pixels)
        return self.extract_mask(mask, name=name, label=label, source=source, element_id=element_id, mode=mode,
                                 source_layer_id=source_layer_id, source_kind="path")

    def _updated_element_state(
        self, identifier: str, *, x: float | None = None, y: float | None = None,
        scale: float | None = None, visible: bool | None = None,
        opacity: float | None = None, name: str | None = None,
        rotation_degrees: float | None = None, flip_x: bool | None = None,
        flip_y: bool | None = None, locked: bool | None = None, group_id: str | None = None,
        mask_enabled: bool | None = None, blend_mode: BlendMode | None = None,
        scale_y: float | None = None,
    ) -> tuple[_State, bool]:
        """``scale`` alone sets both axes; ``scale_y`` overrides the vertical one."""
        state = self._state()
        prior = self._element(identifier)
        title = prior.name if name is None else name.strip()
        if not title or len(title) > 128:
            raise ValueError("Pixel-element name must contain 1 to 128 characters")
        if locked is not None and type(locked) is not bool:
            raise ValueError("Layer lock must be bool")
        group = prior.group_id if group_id is None else group_id
        if group and group not in {item.id for item in state.groups}:
            raise ValueError("Unknown layer group")
        current = prior.pixel
        if scale_y is None:
            scale_y = scale
        values = {"x": x, "y": y, "scale": scale, "scale_y": scale_y, "visible": visible, "opacity": opacity,
                  "rotation_degrees": rotation_degrees, "flip_x": flip_x, "flip_y": flip_y, "mask_enabled": mask_enabled,
                  "blend_mode": blend_mode}
        previous = {"x": current.x, "y": current.y, "scale": current.scale, "scale_y": current.vertical_scale,
                    "visible": current.visible, "opacity": current.opacity,
                    "rotation_degrees": current.rotation_degrees, "flip_x": current.flip_x, "flip_y": current.flip_y,
                    "mask_enabled": current.mask_enabled, "blend_mode": current.blend_mode}
        changed_values = {key: value for key, value in values.items() if value is not None and value != previous[key]}
        if prior.locked and any(key != "visible" for key in changed_values):
            raise ValueError("Unlock the pixel layer before editing")
        new_lock = prior.locked if locked is None else locked
        changed = bool(changed_values or title != prior.name or new_lock != prior.locked or group != prior.group_id)
        if not changed:
            return state, False
        if blend_mode is not None and blend_mode not in BLEND_MODES:
            raise ValueError("Unknown layer blend mode")
        # Share the immutable native arrays: ``replace`` would re-copy them in
        # ``__post_init__``, and a transform drag builds this state every frame.
        pixel = copy(current)
        for key, value in changed_values.items():
            setattr(pixel, key, value)
        pixel.validate()
        updated = replace(prior, name=title, pixel=pixel, locked=new_lock, group_id=group)
        return replace(state, elements=tuple(updated if item.id == identifier else item for item in state.elements)), True

    def preview_element_update(
        self, identifier: str, *, x: float | None = None, y: float | None = None,
        scale: float | None = None, visible: bool | None = None, opacity: float | None = None,
        rotation_degrees: float | None = None, flip_x: bool | None = None, flip_y: bool | None = None,
        max_edge: int | None = None, scale_y: float | None = None,
    ) -> np.ndarray:
        return self._preview_state(self.element_update_state(
            identifier, x=x, y=y, scale=scale, visible=visible, opacity=opacity,
            rotation_degrees=rotation_degrees, flip_x=flip_x, flip_y=flip_y, scale_y=scale_y), max_edge)

    def element_update_state(
        self, identifier: str, *, x: float | None = None, y: float | None = None,
        scale: float | None = None, visible: bool | None = None, opacity: float | None = None,
        rotation_degrees: float | None = None, flip_x: bool | None = None, flip_y: bool | None = None,
        scale_y: float | None = None,
    ) -> _State:
        """Candidate state with one element's placement changed; nothing commits."""
        state, _changed = self._updated_element_state(identifier, x=x, y=y, scale=scale, visible=visible,
                                                     opacity=opacity, rotation_degrees=rotation_degrees,
                                                     flip_x=flip_x, flip_y=flip_y, scale_y=scale_y)
        return state

    def preview_state(self, state: _State, max_edge: int) -> np.ndarray:
        """Display-budget composite of a candidate state."""
        return self._preview_state(state, max_edge)

    def layer_lift(self, identifier: str, max_above: int = 8) -> LayerLift | None:
        """Split the current state around one layer so a drag can blend it on the GPU.

        ``None`` when frame-buffer source-over could not reproduce the
        composite: the layer, or a visible layer above it, uses a blend mode,
        or too many layers would have to be drawn over it.
        """
        state = self._state()
        index = next((index for index, item in enumerate(state.elements) if item.id == identifier), None)
        if index is None:
            return None
        layer = state.elements[index].pixel
        if not layer.visible or layer.blend_mode != "normal":
            return None
        above = tuple(item.pixel for item in state.elements[index + 1:]
                      if item.pixel.visible and item.pixel.opacity > 0)
        if len(above) > max_above or any(pixel.blend_mode != "normal" for pixel in above):
            return None
        return LayerLift(identifier, state, replace(state, elements=state.elements[:index]), layer, above)

    def lift_current(self, lift: LayerLift) -> bool:
        """Whether ``lift`` was split from the state the document holds now."""
        return lift.source is self._state()

    def update_element(
        self, identifier: str, *, x: float | None = None, y: float | None = None,
        scale: float | None = None, visible: bool | None = None,
        opacity: float | None = None, name: str | None = None,
        rotation_degrees: float | None = None, flip_x: bool | None = None,
        flip_y: bool | None = None, locked: bool | None = None, group_id: str | None = None,
        mask_enabled: bool | None = None, blend_mode: BlendMode | None = None,
        label: str = "Transform element", scale_y: float | None = None,
    ) -> bool:
        state, changed = self._updated_element_state(identifier, x=x, y=y, scale=scale, visible=visible,
                                                     opacity=opacity, name=name, rotation_degrees=rotation_degrees,
                                                     flip_x=flip_x, flip_y=flip_y, locked=locked, group_id=group_id,
                                                     mask_enabled=mask_enabled, blend_mode=blend_mode,
                                                     scale_y=scale_y)
        if changed:
            self._commit(state, label)
        return changed

    def move_element(self, identifier: str, offset: int, *, label: str = "Reorder layer") -> bool:
        if type(offset) is not int:
            raise ValueError("Layer offset must be an integer")
        state = self._state()
        item = self._element(identifier)
        if item.locked:
            raise ValueError("Unlock the pixel layer before reordering")
        elements = list(state.elements)
        index = next(index for index, entry in enumerate(elements) if entry.id == identifier)
        destination = min(len(elements) - 1, max(0, index + offset))
        if destination == index:
            return False
        elements.insert(destination, elements.pop(index))
        self._commit(replace(state, elements=tuple(elements)), label)
        return True

    def remove_element(self, identifier: str, *, label: str = "Delete layer") -> bool:
        return self.remove_elements((identifier,), label=label)

    def remove_elements(self, identifiers: tuple[str, ...], *, label: str = "Delete layers") -> bool:
        if not identifiers:
            return False
        for identifier in identifiers:
            if self._element(identifier).locked:
                raise ValueError("Unlock the pixel layer before deleting")
        state = self._state()
        self._commit(replace(state, elements=tuple(item for item in state.elements if item.id not in identifiers)), label)
        return True

    def duplicate_element(self, identifier: str, *, label: str = "Duplicate layer") -> str:
        state = self._state()
        if len(state.elements) >= _MAX_ELEMENTS:
            raise ValueError("Too many pixel elements")
        item = self._element(identifier)
        duplicate_id = uuid4().hex
        duplicate = replace(item, id=duplicate_id, name=(item.name[:123] + " copy"), locked=False,
                            pixel=replace(item.pixel))
        elements = list(state.elements)
        index = next(index for index, entry in enumerate(elements) if entry.id == identifier)
        elements.insert(index + 1, duplicate)
        self._commit(replace(state, elements=tuple(elements)), label)
        return duplicate_id

    def merge_down(self, identifier: str, *, label: str = "Merge down") -> str:
        """Bake a layer into the one below; the bottom layer merges into the background.

        The result keeps the lower layer's identity, opacity and blend mode, like Photoshop.
        """
        state = self._state()
        item = self._element(identifier)
        elements = list(state.elements)
        index = next(index for index, entry in enumerate(elements) if entry.id == identifier)
        below = elements[index - 1] if index > 0 else None
        if item.locked or (below is not None and below.locked):
            raise ValueError("Unlock the pixel layers before merging")
        if not item.pixel.visible or (below is not None and not below.pixel.visible):
            raise ValueError("Show the layers before merging")
        if below is None:
            if not state.background:
                raise ValueError("There is no layer below to merge into")
            if not state.background_visible:
                raise ValueError("Show the background before merging into it")
            self._require_background_unlocked(state)
            base = composite_layers(state.base, (item.pixel,))
            self._commit(replace(state, base=base, elements=tuple(elements[1:])), label)
            return ""
        frame = self.document.state.frame
        lower = replace(below.pixel, opacity=1.0, blend_mode="normal")
        merged = composite_layers(np.zeros((frame.height, frame.width, 4), dtype=np.uint8), (lower, item.pixel))
        pixel = replace(_cropped_pixel(merged), visible=below.pixel.visible, opacity=below.pixel.opacity,
                        blend_mode=below.pixel.blend_mode)
        elements[index - 1] = replace(below, pixel=pixel, mask_source_layer_id="", mask_source_kind="", text_spec="",
                                      shape_spec="")
        del elements[index]
        self._commit(replace(state, elements=tuple(elements)), label)
        return below.id

    def merge_visible(self, *, label: str = "Merge visible") -> bool:
        """Flatten every visible layer into the background; hidden layers stay editable.

        Without a Background the visible layers merge into one layer at the lowest one's place.
        """
        state = self._state()
        visible = tuple(item for item in state.elements if item.pixel.visible and item.pixel.opacity > 0)
        if not visible:
            return False
        if any(item.locked for item in visible):
            raise ValueError("Unlock the pixel layers before merging")
        merged_ids = {item.id for item in visible}
        if not state.background or not state.background_visible:
            merged = composite_layers(np.zeros_like(state.base), tuple(item.pixel for item in visible))
            lowest = visible[0]
            layer = replace(lowest, pixel=_cropped_pixel(merged), mask_source_layer_id="", mask_source_kind="",
                            text_spec="", shape_spec="")
            elements = tuple(layer if item.id == lowest.id else item for item in state.elements
                             if item.id == lowest.id or item.id not in merged_ids)
            self._commit(replace(state, elements=elements), label)
            return True
        self._require_background_unlocked(state)
        base = composite_layers(state.base, tuple(item.pixel for item in visible))
        remaining = tuple(item for item in state.elements if item.id not in merged_ids)
        self._commit(replace(state, base=base, elements=remaining), label)
        return True

    def set_background_visible(self, visible: bool, *, label: str = "Show background") -> bool:
        """Hide or show the Background without promoting it."""
        state = self._state()
        if not state.background:
            raise ValueError("This document has no background layer; select a layer first.")
        if state.background_visible == visible:
            return False
        self._commit(replace(state, background_visible=visible),
                     label if visible else "Hide background")
        return True

    def set_background_locked(self, locked: bool, *, label: str = "Lock background") -> bool:
        """Lock or unlock the Background's pixels without promoting it."""
        state = self._state()
        if not state.background:
            raise ValueError("This document has no background layer; select a layer first.")
        if state.background_locked == locked:
            return False
        self._commit(replace(state, background_locked=locked), label if locked else "Unlock background")
        return True

    def promote_background(self, *, name: str = "Layer 0", label: str = "Layer from background") -> str:
        """Turn the Background into an ordinary bottom layer (Photoshop's "Layer from Background").

        The new layer keeps the Background's lock.
        """
        state = self._state()
        if not state.background:
            raise ValueError("The background is already a layer")
        if len(state.elements) >= _MAX_ELEMENTS:
            raise ValueError("Too many pixel elements")
        identifier = uuid4().hex
        layer = _Element(identifier, name, PixelElement(state.base.copy(), x=0.0, y=0.0),
                         locked=state.background_locked)
        self._commit(replace(state, base=np.zeros_like(state.base), elements=(layer, *state.elements),
                             background=False, background_visible=True, background_locked=False), label)
        return identifier

    def reorder_element(self, identifier: str, index: int, *, group_id: str | None = None,
                        label: str = "Reorder layer") -> bool:
        """Move a layer to bottom-up ``index`` (of the list without it), optionally adopting ``group_id``."""
        if type(index) is not int:
            raise ValueError("Layer index must be an integer")
        state = self._state()
        item = self._element(identifier)
        if item.locked:
            raise ValueError("Unlock the pixel layer before reordering")
        group = item.group_id if group_id is None else group_id
        if group and group not in {entry.id for entry in state.groups}:
            raise ValueError("Unknown layer group")
        elements = [entry for entry in state.elements if entry.id != identifier]
        destination = min(len(elements), max(0, index))
        current = next(position for position, entry in enumerate(state.elements) if entry.id == identifier)
        if destination == current and group == item.group_id:
            return False
        elements.insert(destination, replace(item, group_id=group))
        self._commit(replace(state, elements=tuple(elements)), label)
        return True

    def group_elements(self, identifiers: tuple[str, ...], *, name: str = "Group",
                       label: str = "Group layers") -> str:
        if not identifiers:
            raise ValueError("Select layers to group")
        title = name.strip()
        if not 1 <= len(title) <= 128:
            raise ValueError("Group name must contain 1 to 128 characters")
        for identifier in identifiers:
            self._element(identifier)
        state = self._state()
        if len(state.groups) >= _MAX_ELEMENTS:
            raise ValueError("Too many layer groups")
        group = ElementGroup(uuid4().hex, title)
        elements = tuple(replace(item, group_id=group.id) if item.id in identifiers else item
                         for item in state.elements)
        self._commit(replace(state, elements=elements, groups=(*state.groups, group)), label)
        return group.id

    def rename_group(self, identifier: str, name: str, *, label: str = "Rename group") -> bool:
        title = name.strip()
        if not 1 <= len(title) <= 128:
            raise ValueError("Group name must contain 1 to 128 characters")
        state = self._state()
        group = next((group for group in state.groups if group.id == identifier), None)
        if group is None:
            raise KeyError(identifier)
        if group.name == title:
            return False
        self._commit(replace(state, groups=tuple(ElementGroup(identifier, title) if item.id == identifier else item
                                                for item in state.groups)), label)
        return True

    def ungroup(self, identifier: str, *, label: str = "Ungroup layers") -> bool:
        state = self._state()
        if identifier not in {group.id for group in state.groups}:
            raise KeyError(identifier)
        self._commit(replace(state, elements=tuple(replace(item, group_id="") if item.group_id == identifier else item
                                                   for item in state.elements),
                             groups=tuple(group for group in state.groups if group.id != identifier)), label)
        return True

    def export_element(self, identifier: str, destination: Path) -> Path:
        return self._export_png(Path(destination), self.element_rgba(identifier))

    def export_element_mask(self, identifier: str, destination: Path) -> Path:
        """Export the stored mask at native layer size, independent of transforms."""
        return self.export_mask_png(self.element_mask(identifier), destination)

    def export_mask_png(self, mask: np.ndarray, destination: Path) -> Path:
        """Save an owned mask snapshot as opaque grayscale without a document edit."""
        if (not isinstance(mask, np.ndarray) or mask.dtype != np.uint8
                or mask.ndim != 2 or min(mask.shape, default=0) < 1):
            raise ValueError("Mask export requires a nonempty uint8 mask")
        rgba = np.empty((*mask.shape, 4), dtype=np.uint8)
        rgba[..., :3] = mask[..., None]
        rgba[..., 3] = 255
        return self._export_png(Path(destination), rgba)

    def slice_bounds(self, spec: SliceSpec) -> tuple[Bounds, ...]:
        """Validate and project rectangles without composing or copying pixels."""
        if not isinstance(spec, SliceSpec):
            raise TypeError("Expected a SliceSpec")
        frame = self.document.state.frame
        if spec.mode == "grid":
            return grid_bounds(frame.width, frame.height, rows=spec.rows, columns=spec.columns,
                region=spec.region, offset_x=spec.offset_x, offset_y=spec.offset_y,
                gap_x=spec.gap_x, gap_y=spec.gap_y)
        if spec.mode == "cells":
            return cell_bounds(frame.width, frame.height, cell_width=spec.cell_width,
                cell_height=spec.cell_height, include_partial=spec.include_partial,
                region=spec.region, offset_x=spec.offset_x, offset_y=spec.offset_y,
                gap_x=spec.gap_x, gap_y=spec.gap_y)
        if spec.mode == "guides":
            return guide_bounds(frame.width, frame.height, vertical=spec.vertical, horizontal=spec.horizontal)
        if spec.mode == "manual":
            if len(spec.rectangles) > _MAX_SLICES:
                raise ValueError("Too many atlas slices")
            return tuple(validate_bounds(rect, frame.width, frame.height) for rect in spec.rectangles)
        raise ValueError("Unknown atlas slicing mode")

    def slice_preview(self, spec: SliceSpec) -> tuple[AtlasSlice, ...]:
        if not isinstance(spec, SliceSpec):
            raise TypeError("Expected a SliceSpec")
        if spec.mode != "alpha":
            bounds = self.slice_bounds(spec)
            if len(bounds) > _MAX_SLICES:
                raise ValueError("Too many atlas slices")
            return tuple(slice_by_bounds(self.preview_rgba(), bounds))
        rgba = self.preview_rgba()
        if spec.mode == "alpha":
            if (isinstance(spec.alpha_threshold, Integral) and not isinstance(spec.alpha_threshold, bool)
                    and 1 <= spec.alpha_threshold <= 255):
                runs = 0
                for row in rgba[..., 3]:
                    opaque = row >= spec.alpha_threshold
                    runs += int(opaque[0]) + int(np.count_nonzero(opaque[1:] & ~opaque[:-1]))
                    if runs > _MAX_ALPHA_RUNS:
                        raise ValueError("Alpha atlas has too many disconnected spans")
            result = slice_by_alpha(rgba, alpha_threshold=spec.alpha_threshold,
                                    min_area=spec.min_area, connectivity=spec.connectivity)
        else:
            raise ValueError("Unknown atlas slicing mode")
        if len(result) > _MAX_SLICES:
            raise ValueError("Too many atlas slices")
        return tuple(result)

    def export_slices(self, destination_dir: Path, spec: SliceSpec, *, prefix: str = "slice",
                      excluded_indices: tuple[int, ...] = ()) -> tuple[Path, ...]:
        if not _PREFIX_PATTERN.fullmatch(prefix):
            raise ValueError("Slice prefix must contain letters, digits, underscores or hyphens")
        destination = Path(destination_dir)
        if destination.exists():
            raise FileExistsError("Choose a new directory for atlas export")
        alpha_tiles = self.slice_preview(spec) if spec.mode == "alpha" else ()
        bounds = tuple(tile.bounds for tile in alpha_tiles) if spec.mode == "alpha" else self.slice_bounds(spec)
        if (any(type(index) is not int for index in excluded_indices)
                or not set(excluded_indices) <= set(range(1, len(bounds) + 1))):
            raise ValueError("Excluded slice indices must belong to the preview")
        excluded = set(excluded_indices)
        if not any(index not in excluded for index in range(1, len(bounds) + 1)):
            raise ValueError("The atlas has no slices to export")
        rgba = self.preview_rgba() if spec.mode != "alpha" else None
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f".{destination.name}.", dir=destination.parent) as stage_name:
            stage = Path(stage_name)
            records = []
            for index, rect in enumerate(bounds, 1):
                if index in excluded:
                    continue
                pixels = (alpha_tiles[index - 1].rgba if rgba is None
                          else rgba[rect[1]:rect[3], rect[0]:rect[2]])
                filename = f"{prefix}_{index:04d}.png"
                self._write_png(stage / filename, pixels)
                if not (stage / filename).is_file() or not (stage / filename).stat().st_size:
                    raise OSError("Unable to write atlas slice PNG")
                records.append({"index": index, "bounds": rect, "file": filename})
            manifest = {"version": 1, "document_id": self.document.id,
                        "source_sha256": self.document.source_sha256,
                        "source_kind": self.document.source_kind,
                        "source_owner_id": self.document.source_owner_id,
                        "revision": self.document.revision, "mode": spec.mode,
                        "canvas_size": [self.document.state.frame.width, self.document.state.frame.height],
                        "excluded_indices": list(excluded_indices),
                        "layout": asdict(spec), "slices": records}
            (stage / "slices.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            os.replace(stage, destination)
        return tuple(destination / record["file"] for record in records)

    def _export_png(self, destination: Path, rgba: np.ndarray) -> Path:
        if destination.suffix.lower() != ".png" or destination.exists():
            raise ValueError("Choose a new .png output file")
        if destination.resolve(strict=False) in {
            Path(self.document.source_path).resolve(strict=False),
            self.document.current_path.resolve(strict=False),
        }:
            raise ValueError("Element export cannot replace a source or document frame")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(prefix=".iho-", suffix=".png", dir=destination.parent, delete=False) as stage:
            temporary = Path(stage.name)
        try:
            self._write_png(temporary, rgba)
            if not temporary.is_file() or not temporary.stat().st_size:
                raise OSError("Unable to write element PNG")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return destination

    def _commit(self, state: _State, label: str) -> None:
        staged = self.stage_commit(state)
        self.apply_staged_commit(staged, label)

    def transformed_state(self, *, rotation: int = 0, flip_horizontal: bool = False,
                          flip_vertical: bool = False) -> tuple[_State, int, int]:
        """Rotate (clockwise quarter turns) or mirror the whole canvas and its layers.

        Layers keep their native pixels; only their placement, rotation and
        local flips change, using the inverse of ``PixelElement.local_to_document``.
        Source-selection provenance no longer lines up with the moved background,
        so background repair is disabled for transformed layers.
        """
        return self.transform_state(self._state(), rotation=rotation, flip_horizontal=flip_horizontal,
                                    flip_vertical=flip_vertical)

    @staticmethod
    def transform_state(state: _State, *, rotation: int = 0, flip_horizontal: bool = False,
                        flip_vertical: bool = False) -> tuple[_State, int, int]:
        """Pure canvas transform of an immutable state; safe on a worker."""
        if rotation % 90 or (rotation and (flip_horizontal or flip_vertical)):
            raise ValueError("Apply one quarter-turn rotation or one mirror at a time")
        height, width = state.base.shape[:2]
        turns = (rotation // 90) % 4
        base = orient_rgba(state.base, turns, flip_horizontal=flip_horizontal, flip_vertical=flip_vertical)
        new_height, new_width = base.shape[:2]
        elements = []
        for item in state.elements:
            pixel = item.pixel
            native_width, native_height = pixel.native_size
            center_x = pixel.x + native_width * pixel.scale / 2
            center_y = pixel.y + native_height * pixel.vertical_scale / 2
            angle, flip_x, flip_y = pixel.rotation_degrees, pixel.flip_x, pixel.flip_y
            if turns:
                # Each clockwise quarter turn maps (x, y) to (H - y, x).
                for turn in range(turns):
                    turn_height = height if turn % 2 == 0 else width
                    center_x, center_y = turn_height - center_y, center_x
                angle += 90.0 * turns
            if flip_horizontal:
                center_x, angle, flip_x = width - center_x, -angle, not flip_x
            if flip_vertical:
                center_y, angle, flip_y = height - center_y, -angle, not flip_y
            moved = replace(pixel, x=center_x - native_width * pixel.scale / 2,
                            y=center_y - native_height * pixel.vertical_scale / 2,
                            rotation_degrees=angle % 360, flip_x=flip_x, flip_y=flip_y, source_bounds=None)
            elements.append(replace(item, pixel=moved))
        return replace(state, base=base, elements=tuple(elements)), new_width, new_height

    @staticmethod
    def crop_state(state: _State, left: int, top: int, right: int, bottom: int) -> tuple[_State, int, int]:
        """Crop the canvas to ``[left, right) x [top, bottom)``; layers keep native pixels.

        Layers only move by the crop offset. Like a Photoshop non-destructive
        crop, pixels outside the canvas stay in the layer and remain editable.
        """
        height, width = state.base.shape[:2]
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("The crop rectangle must lie inside the image")
        base = np.ascontiguousarray(state.base[top:bottom, left:right])
        elements = tuple(replace(item, pixel=replace(item.pixel, x=item.pixel.x - left, y=item.pixel.y - top,
                                                     source_bounds=None))
                         for item in state.elements)
        return replace(state, base=base, elements=elements), right - left, bottom - top

    @staticmethod
    def resample_rgba_array(
        rgba: np.ndarray,
        out_w: int,
        out_h: int,
        method: ResampleMethod = "bicubic",
        band_size: int = 256,
    ) -> np.ndarray:
        """Resample a uint8 RGBA array to ``(out_h, out_w, 4)`` using numpy.

        Nearest uses direct index mapping. Bilinear and Bicubic (Catmull-Rom Keys
        a=-0.5) run as separable passes on premultiplied float32 with a box pre-filter
        when downscaling by more than 2x along an axis to prevent aliasing.
        Processing is performed in row bands to keep memory bounded.
        """
        if not isinstance(rgba, np.ndarray) or rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
            raise ValueError("resample_rgba_array requires a uint8 RGBA array")
        if out_w <= 0 or out_h <= 0 or out_w > 8192 or out_h > 8192:
            raise ValueError("Target dimensions must be between 1 and 8192")
        in_h, in_w = rgba.shape[:2]
        if (in_w, in_h) == (out_w, out_h):
            return rgba.copy()

        if method == "nearest":
            col_idx = np.clip(np.floor((np.arange(out_w, dtype=np.float64) + 0.5) * (in_w / out_w)).astype(np.int64), 0, in_w - 1)
            row_idx = np.clip(np.floor((np.arange(out_h, dtype=np.float64) + 0.5) * (in_h / out_h)).astype(np.int64), 0, in_h - 1)
            return np.ascontiguousarray(rgba[row_idx[:, None], col_idx[None, :]])

        if method not in ("bilinear", "bicubic"):
            raise ValueError(f"Unknown resample method: {method}")

        # Premultiply to float32
        f = rgba.astype(np.float32)
        alpha = f[..., 3:4] / 255.0
        f[..., :3] *= alpha

        # Box pre-filter when downscaling by > 2x along each axis
        if in_w > 2 * out_w:
            k = int(in_w // out_w)
            r = k // 2
            win = 2 * r + 1
            pad = np.pad(f, ((0, 0), (r, r), (0, 0)), mode="edge")
            cs = np.pad(np.cumsum(pad, axis=1, dtype=np.float32), ((0, 0), (1, 0), (0, 0)))
            f = (cs[:, win:] - cs[:, :-win]) / float(win)

        if in_h > 2 * out_h:
            k = int(in_h // out_h)
            r = k // 2
            win = 2 * r + 1
            pad = np.pad(f, ((r, r), (0, 0), (0, 0)), mode="edge")
            cs = np.pad(np.cumsum(pad, axis=0, dtype=np.float32), ((1, 0), (0, 0), (0, 0)))
            f = (cs[win:] - cs[:-win]) / float(win)

        # Pass 1: Horizontal resample (in_h, in_w) -> (in_h, out_w)
        if method == "bilinear":
            scale_x = in_w / out_w
            src_x = (np.arange(out_w, dtype=np.float32) + 0.5) * scale_x - 0.5
            base_x = np.floor(src_x).astype(np.int64)
            frac_x = (src_x - base_x).astype(np.float32)
            c0 = np.clip(base_x, 0, in_w - 1)
            c1 = np.clip(base_x + 1, 0, in_w - 1)
            wc0 = (1.0 - frac_x)[:, None]
            wc1 = frac_x[:, None]

            f_horiz = np.empty((in_h, out_w, 4), dtype=np.float32)
            for r0 in range(0, in_h, band_size):
                r1 = min(in_h, r0 + band_size)
                band = f[r0:r1]
                f_horiz[r0:r1] = band[:, c0] * wc0 + band[:, c1] * wc1

            # Pass 2: Vertical resample (in_h, out_w) -> (out_h, out_w)
            scale_y = in_h / out_h
            src_y = (np.arange(out_h, dtype=np.float32) + 0.5) * scale_y - 0.5
            base_y = np.floor(src_y).astype(np.int64)
            frac_y = (src_y - base_y).astype(np.float32)
            r0_idx = np.clip(base_y, 0, in_h - 1)
            r1_idx = np.clip(base_y + 1, 0, in_h - 1)
            wr0 = (1.0 - frac_y)[:, None, None]
            wr1 = frac_y[:, None, None]

            f_out = np.empty((out_h, out_w, 4), dtype=np.float32)
            for r_out in range(0, out_h, band_size):
                r_end = min(out_h, r_out + band_size)
                f_out[r_out:r_end] = f_horiz[r0_idx[r_out:r_end]] * wr0[r_out:r_end] + f_horiz[r1_idx[r_out:r_end]] * wr1[r_out:r_end]

        else:  # bicubic
            scale_x = in_w / out_w
            src_x = (np.arange(out_w, dtype=np.float32) + 0.5) * scale_x - 0.5
            base_x = np.floor(src_x).astype(np.int64)
            frac_x = (src_x - base_x).astype(np.float32)

            xm1 = frac_x + 1.0
            x0 = frac_x
            xp1 = 1.0 - frac_x
            xp2 = 2.0 - frac_x

            wm1 = (-0.5 * xm1 + 2.5) * xm1 * xm1 - 4.0 * xm1 + 2.0
            wp2 = (-0.5 * xp2 + 2.5) * xp2 * xp2 - 4.0 * xp2 + 2.0
            w0 = (1.5 * x0 - 2.5) * x0 * x0 + 1.0
            wp1 = (1.5 * xp1 - 2.5) * xp1 * xp1 + 1.0
            w_sum = wm1 + w0 + wp1 + wp2
            wm1 /= w_sum
            w0 /= w_sum
            wp1 /= w_sum
            wp2 /= w_sum

            cm1 = np.clip(base_x - 1, 0, in_w - 1)
            c0 = np.clip(base_x, 0, in_w - 1)
            cp1 = np.clip(base_x + 1, 0, in_w - 1)
            cp2 = np.clip(base_x + 2, 0, in_w - 1)

            wm1_col = wm1[:, None]
            w0_col = w0[:, None]
            wp1_col = wp1[:, None]
            wp2_col = wp2[:, None]

            f_horiz = np.empty((in_h, out_w, 4), dtype=np.float32)
            for r0 in range(0, in_h, band_size):
                r1 = min(in_h, r0 + band_size)
                band = f[r0:r1]
                f_horiz[r0:r1] = (
                    band[:, cm1] * wm1_col +
                    band[:, c0] * w0_col +
                    band[:, cp1] * wp1_col +
                    band[:, cp2] * wp2_col
                )

            scale_y = in_h / out_h
            src_y = (np.arange(out_h, dtype=np.float32) + 0.5) * scale_y - 0.5
            base_y = np.floor(src_y).astype(np.int64)
            frac_y = (src_y - base_y).astype(np.float32)

            ym1 = frac_y + 1.0
            y0 = frac_y
            yp1 = 1.0 - frac_y
            yp2 = 2.0 - frac_y

            wym1 = (-0.5 * ym1 + 2.5) * ym1 * ym1 - 4.0 * ym1 + 2.0
            wyp2 = (-0.5 * yp2 + 2.5) * yp2 * yp2 - 4.0 * yp2 + 2.0
            wy0 = (1.5 * y0 - 2.5) * y0 * y0 + 1.0
            wyp1 = (1.5 * yp1 - 2.5) * yp1 * yp1 + 1.0
            wy_sum = wym1 + wy0 + wyp1 + wyp2
            wym1 /= wy_sum
            wy0 /= wy_sum
            wyp1 /= wy_sum
            wyp2 /= wy_sum

            rm1 = np.clip(base_y - 1, 0, in_h - 1)
            r0 = np.clip(base_y, 0, in_h - 1)
            rp1 = np.clip(base_y + 1, 0, in_h - 1)
            rp2 = np.clip(base_y + 2, 0, in_h - 1)

            wym1_row = wym1[:, None, None]
            wy0_row = wy0[:, None, None]
            wyp1_row = wyp1[:, None, None]
            wyp2_row = wyp2[:, None, None]

            f_out = np.empty((out_h, out_w, 4), dtype=np.float32)
            for r_out in range(0, out_h, band_size):
                r_end = min(out_h, r_out + band_size)
                f_out[r_out:r_end] = (
                    f_horiz[rm1[r_out:r_end]] * wym1_row[r_out:r_end] +
                    f_horiz[r0[r_out:r_end]] * wy0_row[r_out:r_end] +
                    f_horiz[rp1[r_out:r_end]] * wyp1_row[r_out:r_end] +
                    f_horiz[rp2[r_out:r_end]] * wyp2_row[r_out:r_end]
                )

        # Unpremultiply back to uint8
        out = np.empty((out_h, out_w, 4), dtype=np.uint8)
        a = f_out[..., 3]
        out[..., 3] = np.clip(np.round(a), 0, 255).astype(np.uint8)

        mask = a > 1e-4
        safe_a = np.where(mask, a / 255.0, 1.0)
        unpremul = f_out[..., :3] / safe_a[..., None]
        rgb = np.where(mask[..., None], np.clip(np.round(unpremul), 0, 255), 0)
        out[..., :3] = rgb.astype(np.uint8)
        return out

    @staticmethod
    def image_size_state(
        state: _State,
        width: int,
        height: int,
        method: ResampleMethod = "bicubic",
    ) -> tuple[_State, int, int]:
        """Resample document to new width and height.

        For pixel layers, placement (x, y, scale) is adjusted by the scale factors
        instead of resampling native pixels. This is lossless and instant;
        a placement change is visually identical for our transform model.
        Only the background base is actually resampled.
        """
        in_h, in_w = state.base.shape[:2]
        if width <= 0 or height <= 0 or width > 8192 or height > 8192:
            raise ValueError("Target dimensions must be between 1 and 8192")
        if (width, height) == (in_w, in_h):
            return state, width, height

        base = DocumentElements.resample_rgba_array(state.base, width, height, method=method)

        scale_x = width / in_w
        scale_y = height / in_h
        elements = []
        for item in state.elements:
            pixel = item.pixel
            native_width, native_height = pixel.native_size
            quarter = pixel.rotation_degrees % 180
            # Axis-aligned layers stretch per local axis (swapped when turned a
            # quarter); other angles would need shear, so they keep the
            # horizontal factor on both axes around the mapped center.
            if quarter == 0:
                local_x, local_y = scale_x, scale_y
            elif quarter == 90:
                local_x, local_y = scale_y, scale_x
            else:
                local_x = local_y = scale_x
            center_x = (pixel.x + native_width * pixel.scale / 2) * scale_x
            center_y = (pixel.y + native_height * pixel.vertical_scale / 2) * scale_y
            new_scale, new_scale_y = pixel.scale * local_x, pixel.vertical_scale * local_y
            moved = replace(pixel, x=center_x - native_width * new_scale / 2,
                            y=center_y - native_height * new_scale_y / 2,
                            scale=new_scale, scale_y=new_scale_y, source_bounds=None)
            elements.append(replace(item, pixel=moved))

        return replace(state, base=base, elements=tuple(elements)), width, height

    @staticmethod
    def _anchor_offsets(anchor: CanvasAnchor, old_w: int, old_h: int, new_w: int, new_h: int) -> tuple[int, int]:
        dw = new_w - old_w
        dh = new_h - old_h
        norm = anchor.lower().replace("-", "_")
        if norm in ("top_left", "nw"):
            return 0, 0
        if norm in ("top", "top_center", "n"):
            return dw // 2, 0
        if norm in ("top_right", "ne"):
            return dw, 0
        if norm in ("left", "center_left", "w"):
            return 0, dh // 2
        if norm in ("center", "middle", "c"):
            return dw // 2, dh // 2
        if norm in ("right", "center_right", "e"):
            return dw, dh // 2
        if norm in ("bottom_left", "sw"):
            return 0, dh
        if norm in ("bottom", "bottom_center", "s"):
            return dw // 2, dh
        if norm in ("bottom_right", "se"):
            return dw, dh
        raise ValueError(f"Unknown canvas anchor: {anchor}")

    @staticmethod
    def canvas_size_state(
        state: _State,
        width: int,
        height: int,
        anchor: CanvasAnchor = "center",
        fill_rgba: tuple[int, int, int, int] = (0, 0, 0, 0),
    ) -> tuple[_State, int, int]:
        """Change canvas dimensions without resampling pixels.

        The base is padded or cropped around the anchor; layers shift by the anchor offset.
        """
        old_h, old_w = state.base.shape[:2]
        if width <= 0 or height <= 0 or width > 8192 or height > 8192:
            raise ValueError("Canvas dimensions must be between 1 and 8192")
        if len(fill_rgba) != 4 or any(c < 0 or c > 255 for c in fill_rgba):
            raise ValueError("fill_rgba must be a 4-tuple of integers in 0..255")

        ox, oy = DocumentElements._anchor_offsets(anchor, old_w, old_h, width, height)

        # Allocate new base and fill with fill_rgba
        base = np.empty((height, width, 4), dtype=np.uint8)
        base[:] = fill_rgba if state.background else (0, 0, 0, 0)

        # Blit old base into new base
        dst_x0 = max(0, ox)
        dst_y0 = max(0, oy)
        dst_x1 = min(width, ox + old_w)
        dst_y1 = min(height, oy + old_h)

        if dst_x1 > dst_x0 and dst_y1 > dst_y0:
            src_x0 = dst_x0 - ox
            src_y0 = dst_y0 - oy
            src_x1 = src_x0 + (dst_x1 - dst_x0)
            src_y1 = src_y0 + (dst_y1 - dst_y0)
            base[dst_y0:dst_y1, dst_x0:dst_x1] = state.base[src_y0:src_y1, src_x0:src_x1]

        # Shift layers by the anchor offset
        elements = tuple(
            replace(item, pixel=replace(item.pixel, x=item.pixel.x + ox, y=item.pixel.y + oy, source_bounds=None))
            for item in state.elements
        )

        return replace(state, base=base, elements=elements), width, height

    @staticmethod
    def layered_state(base: np.ndarray, layers: Sequence[tuple[str, PixelElement]], *,
                      background: bool = True) -> _State:
        """Build a state from a base image and named pixel layers, bottom first."""
        if len(layers) > _MAX_ELEMENTS:
            raise ValueError("Too many pixel elements")
        elements = tuple(_Element(uuid4().hex, name.strip()[:128] or f"Element {index + 1}", pixel)
                         for index, (name, pixel) in enumerate(layers))
        return _State(np.ascontiguousarray(base), elements, background=background)

    @staticmethod
    def state_has_background(state: _State) -> bool:
        return state.background

    @staticmethod
    def state_layers(state: _State) -> tuple[tuple[str, PixelElement], ...]:
        """Named pixel layers of ``state`` in compositing order (bottom first)."""
        return tuple((item.name, item.pixel) for item in state.elements)

    @staticmethod
    def state_base(state: _State) -> np.ndarray:
        return state.base

    @staticmethod
    def state_has_groups(state: _State) -> bool:
        return bool(state.groups)

    def insert_element_state(self, rgba: np.ndarray, x: float, y: float, *, name: str,
                             text_spec: str = "", shape_spec: str = "", scale: float = 1.0,
                             above: str = "", base: _State | None = None) -> tuple[_State, str]:
        """Return the current state (or ``base``) with a new pixel layer; nothing commits.

        The layer lands directly above ``above`` (Photoshop's active layer), or on top.
        Pass ``base`` from ``current_state()`` to build the state on a worker thread.
        """
        state = base if base is not None else self._state()
        if len(state.elements) >= _MAX_ELEMENTS:
            raise ValueError("Too many pixel elements")
        if len(text_spec) > _MAX_TEXT_SPEC_CHARS:
            raise ValueError("Invalid text-layer record")
        if len(shape_spec) > _MAX_TEXT_SPEC_CHARS or (shape_spec and text_spec):
            raise ValueError("Invalid shape-layer record")
        title = name.strip()[:128] or f"Element {len(state.elements) + 1}"
        identifier = uuid4().hex
        pixel = PixelElement(np.ascontiguousarray(rgba), x=float(x), y=float(y), scale=float(scale))
        elements = list(state.elements)
        index = next((index for index, entry in enumerate(elements) if entry.id == above), -1)
        group_id = elements[index].group_id if index >= 0 else ""
        element = _Element(identifier, title, pixel, group_id=group_id, text_spec=text_spec, shape_spec=shape_spec)
        elements.insert(index + 1 if index >= 0 else len(elements), element)
        return replace(state, elements=tuple(elements)), identifier

    def add_element(self, rgba: np.ndarray, x: float, y: float, *, name: str, scale: float = 1.0,
                    above: str = "", label: str = "Add layer") -> str:
        state, identifier = self.insert_element_state(rgba, x, y, name=name, scale=scale, above=above)
        self._commit(state, label)
        return identifier

    def replace_text_element_state(self, identifier: str, rgba: np.ndarray, *, text_spec: str,
                                   x: float, y: float, name: str = "") -> _State:
        """Return the current state with a text layer re-rendered; nothing commits.

        Scale, rotation, flips, opacity and visibility are kept; the unrotated
        top-left moves to ``x``/``y``. Masks sized for the old raster are dropped.
        """
        state = self._state()
        item = self._element(identifier)
        if item.locked:
            raise ValueError("Unlock the pixel layer before editing")
        if not text_spec or len(text_spec) > _MAX_TEXT_SPEC_CHARS:
            raise ValueError("Invalid text-layer record")
        pixel = replace(item.pixel, pixels=np.ascontiguousarray(rgba), x=float(x), y=float(y),
                        source_bounds=None, selection_mask=None, visibility_mask=None)
        title = name.strip()[:128] or item.name
        updated = replace(item, name=title, pixel=pixel, text_spec=text_spec,
                          mask_source_layer_id="", mask_source_kind="")
        return replace(state, elements=tuple(updated if entry.id == identifier else entry
                                             for entry in state.elements))

    def replace_shape_element_state(self, identifier: str, rgba: np.ndarray, *, shape_spec: str,
                                    offset: tuple[float, float], base: _State | None = None) -> _State:
        """Return the current state (or ``base``) with a shape layer re-rendered; nothing commits.

        ``offset`` is the new raster's top-left in the old raster's native
        pixels, so the shape keeps its document geometry under scale,
        rotation and flips. Masks sized for the old raster are dropped.
        """
        state = base if base is not None else self._state()
        item = next((entry for entry in state.elements if entry.id == identifier), None)
        if item is None:
            raise KeyError(identifier)
        if item.locked:
            raise ValueError("Unlock the pixel layer before editing")
        if not item.shape_spec or not shape_spec or len(shape_spec) > _MAX_TEXT_SPEC_CHARS:
            raise ValueError("Invalid shape-layer record")
        target = item.pixel.local_to_document(*offset)
        trial = replace(item.pixel, pixels=np.ascontiguousarray(rgba), x=0.0, y=0.0,
                        source_bounds=None, selection_mask=None, visibility_mask=None)
        zero = trial.local_to_document(0, 0)
        pixel = replace(trial, x=float(target[0] - zero[0]), y=float(target[1] - zero[1]))
        updated = replace(item, pixel=pixel, shape_spec=shape_spec, mask_source_layer_id="", mask_source_kind="")
        return replace(state, elements=tuple(updated if entry.id == identifier else entry
                                             for entry in state.elements))

    def rasterize_element_state(self, identifier: str) -> _State:
        """Return the current state with a text or shape layer turned into plain pixels."""
        state = self._state()
        item = self._element(identifier)
        if item.locked:
            raise ValueError("Unlock the pixel layer before editing")
        if not item.text_spec and not item.shape_spec:
            raise ValueError("Only text and shape layers can be rasterized")
        updated = replace(item, text_spec="", shape_spec="")
        return replace(state, elements=tuple(updated if entry.id == identifier else entry
                                             for entry in state.elements))

    def rasterize_element(self, identifier: str, *, label: str = "Rasterize layer") -> None:
        """Commit a text or shape layer as plain pixels; its raster is unchanged."""
        self._commit(self.rasterize_element_state(identifier), label)

    def stage_commit(self, state: _State, *, width: int = 0, height: int = 0,
                     extra_resources: Mapping[ResourceKind, Path] | None = None) -> StagedCommit:
        """Composite, serialize and hash ``state``; safe on a worker thread.

        Nothing in the document changes here. ``apply_staged_commit`` adopts
        the staged files on the main thread, or rejects them when the document
        revision moved on in the meantime.
        """
        frame = self.document.state.frame
        width, height = width or frame.width, height or frame.height
        revision = self.document.revision
        stage_dir = TemporaryDirectory(prefix=".pixel-elements-", dir=self.document.workspace)
        try:
            stage = Path(stage_dir.name)
            resource = stage / f"elements{TILED_SUFFIX}"
            image = stage / "frame.png"
            _state_manifest(state, width, height)  # reject invalid state before any write
            # Hashing and zlib release the GIL: store changed tiles while the
            # composite is built and PNG-encoded on this thread.
            resource_future = _STAGE_POOL.submit(_save_tiled_state, resource, state, width, height, self.tiles)
            source = self._stage_source
            box = None
            if source is not None and source.composite.shape == state.base.shape:
                box = _dirty_box(source.state, state)
            png_bands = None
            try:
                pixels = tuple(item.pixel for item in state.elements)
                render_base = state.render_base()
                if box is None:
                    preview = composite_layers(render_base, pixels)
                elif box == _EMPTY_BOX:
                    preview = source.composite
                else:
                    left, top, right, bottom = box
                    preview = source.composite.copy()
                    preview[top:bottom, left:right] = render_base[top:bottom, left:right]
                    composite_layers_into(preview, pixels, box)
                if self._frame_writer is None:
                    previous_bands = None
                    changed_rows = (0, 0)
                    if box is not None:
                        previous_bands, changed_rows = source.png_bands, (box[1], box[3])
                    digest, png_bands = write_working_png_bands(image, preview, previous_bands, changed_rows)
                    image_digest = "b2-" + digest
                else:
                    self._frame_writer(image, preview)
                    image_digest = ""
            finally:
                resource_digest = resource_future.result()
            if not image.is_file() or not image.stat().st_size:
                raise OSError("Unable to write pixel-element frame")
            digests = {image: image_digest or _hash_file_digest(image), resource: resource_digest}
            key = f"assets/{resource_digest}{TILED_SUFFIX}"
            display = None
            if box is not None:
                display = self._display_in_box(source, state, key, box)
            if display is None:
                # A stroke changes a few tiles; re-average only those display blocks.
                display = self._display_for_state(state, key, self._display_source)
            return StagedCommit(stage_dir, image, resource, digests, width, height, state, revision,
                                display, dict(extra_resources or {}), preview, png_bands)
        except Exception:
            stage_dir.cleanup()
            raise

    @classmethod
    def _display_in_box(cls, source: _StageSource, state: _State, key: str, box: _Box) -> DisplayProxy | None:
        """Display proxy recomposited only inside the proxy pixels covering ``box``."""
        step = cls.display_step(state.base.shape[1], state.base.shape[0])
        previous = source.display
        if previous.step != step:
            return None
        base = update_downsampled(source.state.render_base(), previous.base, state.render_base(), step)
        if base is None:
            return None
        if base is previous.base:
            base = base.copy()
        if box == _EMPTY_BOX:
            return DisplayProxy(key, base, previous.composite, step)
        left, top, right, bottom = proxy_rect(box, step, previous.composite.shape[:2])
        composite = previous.composite.copy()
        composite[top:bottom, left:right] = base[top:bottom, left:right]
        composite_layers_into(composite, cls._proxy_pixels([item.pixel for item in state.elements], step),
                              (left, top, right, bottom))
        return DisplayProxy(key, base, composite, step)

    def apply_staged_commit(self, staged: StagedCommit, label: str) -> bool:
        """Adopt staged files as one revision; only manifest work on the main thread."""
        try:
            if staged.revision != self.document.revision:
                return False
            success = self.document.commit_frame_with_resources(
                staged.image_path, staged.width, staged.height,
                {**staged.extra_resources, "pixel_layers": staged.resource_path},
                label=label, move=True, digests=staged.digests,
            )
            if success:
                self._cache = staged.state
                self._cache_key = staged.display.key
                self._display = staged.display
                self._display_source = (staged.state.render_base(), staged.display)
                self._composite_cache = (staged.display.key, staged.composite)
                self._remember(staged.display.key, staged.display, staged.composite)
                self._stage_source = _StageSource(staged.state, staged.composite, staged.display, staged.png_bands)
            else:
                self._cache_key = ""
                self._cache = None
            return success
        finally:
            staged.stage_dir.cleanup()
