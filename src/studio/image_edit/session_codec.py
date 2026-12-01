"""Bounded, self-contained checkpoints for an AI mask-layer edit session.

The archive contains editable stroke data, including wand selections. Source
and reference images remain external; callers supply the source path and size
when loading. Runtime undo/redo and in-flight wand gestures are not persisted.
"""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_STORED, ZipFile
import json
import math
import os

import numpy as np

from .layers import EditSession, MaskLayer, Stroke
from .vector_path import BezierPath


_VERSION = 3
_MANIFEST = "session.json"
_MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
_MAX_MANIFEST_BYTES = 8 * 1024 * 1024
_MAX_SELECTION_BYTES = 64 * 1024 * 1024
_MAX_EDGE = 16384
_MAX_PIXELS = 64 * 1024 * 1024
_MAX_LAYERS = 128
_MAX_STROKES = 20000
_MAX_POINTS = 500000
_MAX_REFERENCES = 128
_MAX_TEXT = 256 * 1024
_MAX_PATH = 4096
_MAX_SUBPATHS = 128
_MAX_ANCHORS = 8192
_MAX_FEATHER = 128.0
# Repeated crops can push normalized stroke geometry to at most one source
# edge per output pixel; anything larger is corrupt.
_MAX_GEOMETRY = float(_MAX_EDGE + 1)


def save_session(session: EditSession, destination: str | Path) -> Path:
    """Atomically save one editable checkpoint without changing the session."""
    manifest, selections = _encode_session(session)
    data = json.dumps(manifest, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(data) > _MAX_MANIFEST_BYTES:
        raise ValueError("Image-edit session metadata is too large")
    target = Path(destination)
    sources = (session.image_path, *session.reference_paths)
    if any(target.resolve(strict=False) == Path(path).resolve(strict=False) for path in sources):
        raise ValueError("Image-edit checkpoint cannot replace an input image")
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=".iho-", suffix=".tmp", dir=target.parent, delete=False) as stage:
        temporary = Path(stage.name)
    try:
        with temporary.open("wb") as output:
            with ZipFile(output, "w", compression=ZIP_STORED, allowZip64=False) as archive:
                archive.writestr(_MANIFEST, data)
                total = len(data)
                for name, selection in selections.items():
                    buffer = BytesIO()
                    np.save(buffer, selection, allow_pickle=False)
                    payload = buffer.getvalue()
                    if len(payload) > _MAX_SELECTION_BYTES + 1024:
                        raise ValueError("Image-edit selection is too large")
                    total += len(payload)
                    if total > _MAX_ARCHIVE_BYTES:
                        raise ValueError("Image-edit session is too large")
                    archive.writestr(name, payload)
            output.flush()
            os.fsync(output.fileno())
        if temporary.stat().st_size > _MAX_ARCHIVE_BYTES:
            raise ValueError("Image-edit session is too large")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def load_session(
    archive_path: str | Path,
    *,
    image_path: str,
    image_width: int,
    image_height: int,
) -> EditSession:
    """Restore editable state against the caller's explicit source identity."""
    _check_dimensions(image_width, image_height)
    _text(image_path, _MAX_PATH, required=True)
    source = Path(archive_path)
    if source.stat().st_size > _MAX_ARCHIVE_BYTES:
        raise ValueError("Image-edit session is too large")
    with ZipFile(source) as archive:
        entries = archive.infolist()
        if not entries or len(entries) > _MAX_STROKES + 1:
            raise ValueError("Invalid image-edit archive entries")
        names = [entry.filename for entry in entries]
        if len(names) != len(set(names)) or _MANIFEST not in names:
            raise ValueError("Invalid image-edit archive entries")
        if any(entry.is_dir() or entry.compress_type != ZIP_STORED for entry in entries):
            raise ValueError("Unsupported image-edit archive encoding")
        if sum(entry.file_size for entry in entries) > _MAX_ARCHIVE_BYTES:
            raise ValueError("Image-edit session is too large")
        if archive.getinfo(_MANIFEST).file_size > _MAX_MANIFEST_BYTES:
            raise ValueError("Image-edit session metadata is too large")
        raw = json.loads(archive.read(_MANIFEST))
        if type(raw) is not dict or type(raw.get("version")) is not int or raw["version"] not in (1, 2, _VERSION):
            raise ValueError("Unsupported image-edit session version")
        _check_dimensions(raw.get("image_width"), raw.get("image_height"))
        if (raw.get("image_width"), raw.get("image_height")) != (image_width, image_height):
            raise ValueError("Image-edit session source dimensions changed")
        session, selection_slots = _decode_session(raw, image_path, image_width, image_height)
        expected = {_MANIFEST, *selection_slots}
        if set(names) != expected:
            raise ValueError("Unexpected image-edit archive entries")
        for name, stroke, shape in selection_slots.values():
            info = archive.getinfo(name)
            if info.file_size > _MAX_SELECTION_BYTES + 1024:
                raise ValueError("Image-edit selection is too large")
            payload = archive.read(name)
            with BytesIO(payload) as buffer:
                selection = np.load(buffer, allow_pickle=False, max_header_size=1024)
                if buffer.tell() != len(payload):
                    raise ValueError("Invalid image-edit selection data")
            if (type(selection) is not np.ndarray or selection.dtype != np.uint8
                    or selection.ndim != 2 or selection.shape != shape):
                raise ValueError("Invalid image-edit selection shape or type")
            selection.setflags(write=False)
            stroke.selection = selection
    return session


def _encode_session(session: EditSession) -> tuple[dict, dict[str, np.ndarray]]:
    _check_dimensions(session.image_width, session.image_height)
    _text(session.image_path, _MAX_PATH, required=True)
    if len(session.layers) > _MAX_LAYERS or len(session.reference_paths) > _MAX_REFERENCES:
        raise ValueError("Image-edit session exceeds item limits")
    _check_metadata(session.local_reference, session.source_locations)
    layers: list[dict] = []
    selections: dict[str, np.ndarray] = {}
    layer_ids: set[str] = set()
    stroke_ids: set[str] = set()
    stroke_count = point_count = 0
    selection_bytes = 0
    for layer_index, layer in enumerate(session.layers):
        layer_id = _text(layer.id, 128, required=True)
        if layer_id in layer_ids:
            raise ValueError("Duplicate image-edit layer identity")
        layer_ids.add(layer_id)
        color = _color(layer.color)
        strokes: list[dict] = []
        for stroke_index, stroke in enumerate(layer.strokes):
            stroke_count += 1
            point_count += len(stroke.points)
            if stroke_count > _MAX_STROKES or point_count > _MAX_POINTS:
                raise ValueError("Image-edit session exceeds stroke limits")
            stroke_id = _text(stroke.cache_id, 128, required=True)
            if stroke_id in stroke_ids:
                raise ValueError("Duplicate image-edit stroke identity")
            stroke_ids.add(stroke_id)
            points = _points(stroke.points)
            selection_name = ""
            selection_shape: list[int] = []
            if stroke.selection is not None:
                selection = _selection(stroke.selection)
                selection_bytes += selection.nbytes + 1024
                if selection_bytes > _MAX_ARCHIVE_BYTES - _MAX_MANIFEST_BYTES:
                    raise ValueError("Image-edit session is too large")
                selection_name = f"selections/{layer_index:03d}-{stroke_index:05d}.npy"
                selection_shape = list(selection.shape)
                selections[selection_name] = selection
            strokes.append({
                "id": stroke_id,
                "points": points,
                "radius": _radius(stroke.radius),
                "erase": _boolean(stroke.erase),
                "strength": _unit(stroke.strength),
                "hardness": _unit(stroke.hardness),
                "undo_group": _text(stroke.undo_group, 128),
                "selection": selection_name,
                "selection_shape": selection_shape,
            })
        layers.append({
            "id": layer_id,
            "description": _text(layer.description, _MAX_TEXT),
            "visible": _boolean(layer.visible),
            "enabled": _boolean(layer.enabled),
            "color": color,
            "strokes": strokes,
            "vector_path": _path_record(layer.vector_path.to_record()),
            "path_feather_pixels": _feather(layer.path_feather_pixels),
        })
    active = _text(session._active_id, 128)
    if active and active not in layer_ids:
        raise ValueError("Image-edit active layer is missing")
    if layer_ids and not active:
        raise ValueError("Image-edit active layer is missing")
    references = [_text(path, _MAX_PATH, required=True) for path in session.reference_paths]
    if len(set(references)) != len(references):
        raise ValueError("Duplicate image-edit references")
    return {
        "version": _VERSION,
        "image_width": session.image_width,
        "image_height": session.image_height,
        "model_name": _text(session.model_name, _MAX_TEXT),
        "global_prompt": _text(session.global_prompt, _MAX_TEXT),
        "local_reference": session.local_reference,
        "source_locations": session.source_locations,
        "source_image_revision": _text(session.source_image_revision, _MAX_TEXT),
        "reference_paths": references,
        "active_layer_id": active,
        "completed": _boolean(session.completed),
        "layers": layers,
    }, selections


def _decode_session(raw: dict, image_path: str, width: int, height: int) -> tuple[EditSession, dict[str, tuple[str, Stroke, tuple[int, int]]]]:
    required = {"version", "image_width", "image_height", "model_name", "global_prompt",
                "local_reference", "source_locations", "source_image_revision", "reference_paths",
                "active_layer_id", "completed", "layers"}
    if set(raw) != required:
        raise ValueError("Invalid image-edit session fields")
    _check_metadata(raw["local_reference"], raw["source_locations"])
    layer_data = _list(raw["layers"], _MAX_LAYERS)
    reference_data = _list(raw["reference_paths"], _MAX_REFERENCES)
    session = EditSession(image_path, width, height, _text(raw["model_name"], _MAX_TEXT))
    session.global_prompt = _text(raw["global_prompt"], _MAX_TEXT)
    session.local_reference = raw["local_reference"]
    session.source_locations = raw["source_locations"]
    session.source_image_revision = _text(raw["source_image_revision"], _MAX_TEXT)
    session.reference_paths = [_text(path, _MAX_PATH, required=True) for path in reference_data]
    if len(set(session.reference_paths)) != len(session.reference_paths):
        raise ValueError("Duplicate image-edit references")
    session.completed = _boolean(raw["completed"])
    layer_ids: set[str] = set()
    stroke_ids: set[str] = set()
    selections: dict[str, tuple[str, Stroke, tuple[int, int]]] = {}
    stroke_count = point_count = 0
    layer_fields = {"id", "description", "visible", "color", "strokes"}
    if raw["version"] >= 2:
        layer_fields |= {"vector_path", "path_feather_pixels"}
    if raw["version"] >= 3:
        layer_fields.add("enabled")
    for item in layer_data:
        if type(item) is not dict or set(item) != layer_fields:
            raise ValueError("Invalid image-edit layer")
        layer_id = _text(item["id"], 128, required=True)
        if layer_id in layer_ids:
            raise ValueError("Duplicate image-edit layer identity")
        layer_ids.add(layer_id)
        layer = MaskLayer(
            description=_text(item["description"], _MAX_TEXT),
            visible=_boolean(item["visible"]),
            enabled=_boolean(item["enabled"]) if raw["version"] >= 3 else True,
            color=tuple(_color(item["color"])),
            id=layer_id,
        )
        if raw["version"] >= 2:
            layer.vector_path = BezierPath.from_record(_path_record(item["vector_path"]))
            layer.path_feather_pixels = _feather(item["path_feather_pixels"])
        for stroke_data in _list(item["strokes"], _MAX_STROKES):
            stroke_count += 1
            if stroke_count > _MAX_STROKES or type(stroke_data) is not dict or set(stroke_data) != {
                "id", "points", "radius", "erase", "strength", "hardness", "undo_group",
                "selection", "selection_shape",
            }:
                raise ValueError("Invalid image-edit stroke")
            stroke_id = _text(stroke_data["id"], 128, required=True)
            if stroke_id in stroke_ids:
                raise ValueError("Duplicate image-edit stroke identity")
            stroke_ids.add(stroke_id)
            points = _points(stroke_data["points"])
            point_count += len(points)
            if point_count > _MAX_POINTS:
                raise ValueError("Image-edit session exceeds point limits")
            stroke = Stroke(
                points=[tuple(point) for point in points],
                radius=_radius(stroke_data["radius"]),
                erase=_boolean(stroke_data["erase"]),
                strength=_unit(stroke_data["strength"]),
                hardness=_unit(stroke_data["hardness"]),
                undo_group=_text(stroke_data["undo_group"], 128),
            )
            stroke.cache_id = stroke_id
            name = _text(stroke_data["selection"], 128)
            shape = stroke_data["selection_shape"]
            if name:
                if (not name.startswith("selections/") or not name.endswith(".npy")
                        or "/" in name[len("selections/"):]):
                    raise ValueError("Invalid image-edit selection name")
                selection_shape = _selection_shape(shape)
                if name in selections:
                    raise ValueError("Duplicate image-edit selection")
                selections[name] = (name, stroke, selection_shape)
            elif shape != []:
                raise ValueError("Invalid image-edit selection shape")
            layer.strokes.append(stroke)
        layer._bind_stroke_recorder(session._record_stroke_added, session._selection_group_is_live_for_layer)
        session.layers.append(layer)
    active = _text(raw["active_layer_id"], 128)
    if (active and active not in layer_ids) or (layer_ids and not active):
        raise ValueError("Image-edit active layer is missing")
    session.select_layer(active)
    return session, selections


def _check_dimensions(width: int, height: int) -> None:
    if (type(width) is not int or type(height) is not int or width <= 0 or height <= 0
            or width > _MAX_EDGE or height > _MAX_EDGE or width * height > _MAX_PIXELS):
        raise ValueError("Invalid image-edit source dimensions")


def _path_record(value: dict) -> dict:
    if type(value) is not dict or set(value) != {"version", "subpaths"}:
        raise ValueError("Invalid image-edit path record")
    subpaths = value["subpaths"]
    if type(subpaths) is not list or len(subpaths) > _MAX_SUBPATHS:
        raise ValueError("Image-edit path exceeds subpath limits")
    if any(type(item) is not dict or type(item.get("anchors")) is not list for item in subpaths):
        raise ValueError("Invalid image-edit path subpath")
    if sum(len(item["anchors"]) for item in subpaths) > _MAX_ANCHORS:
        raise ValueError("Image-edit path exceeds anchor limits")
    path = BezierPath.from_record(value)
    return path.to_record()


def _feather(value: float) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0.0 <= value <= _MAX_FEATHER:
        raise ValueError("Invalid image-edit path feather")
    return float(value)


def _selection(value: np.ndarray) -> np.ndarray:
    if (type(value) is not np.ndarray or value.dtype != np.uint8 or value.ndim != 2
            or not 0 < value.shape[0] <= _MAX_EDGE or not 0 < value.shape[1] <= _MAX_EDGE
            or value.size > _MAX_PIXELS or value.nbytes > _MAX_SELECTION_BYTES):
        raise ValueError("Invalid image-edit selection shape or type")
    return value


def _selection_shape(value: list) -> tuple[int, int]:
    if type(value) is not list or len(value) != 2:
        raise ValueError("Invalid image-edit selection shape")
    height, width = value
    if (type(height) is not int or type(width) is not int or height <= 0 or width <= 0
            or height > _MAX_EDGE or width > _MAX_EDGE or height * width > _MAX_PIXELS):
        raise ValueError("Invalid image-edit selection shape")
    return height, width


def _points(value: list) -> list[list[float]]:
    if type(value) is not list or len(value) > _MAX_POINTS:
        raise ValueError("Invalid image-edit stroke points")
    points: list[list[float]] = []
    for point in value:
        if type(point) not in (tuple, list) or len(point) != 2:
            raise ValueError("Invalid image-edit stroke point")
        points.append([_coordinate(point[0]), _coordinate(point[1])])
    return points


def _coordinate(value: float) -> float:
    # Cropping keeps strokes that cross the new edge, so their samples may lie
    # outside the image; the rasterizer clips each stamp to the canvas.
    if type(value) not in (float, int) or not math.isfinite(value) or abs(value) > _MAX_GEOMETRY:
        raise ValueError("Invalid image-edit stroke coordinate")
    return float(value)


def _radius(value: float) -> float:
    # Normalized against the shorter edge, so a small crop scales it past 1.
    if type(value) not in (float, int) or not math.isfinite(value) or not 0.0 <= value <= _MAX_GEOMETRY:
        raise ValueError("Invalid image-edit stroke radius")
    return float(value)


def _color(value: tuple | list) -> list[float]:
    if type(value) not in (tuple, list) or len(value) != 4:
        raise ValueError("Invalid image-edit layer color")
    return [_unit(component) for component in value]


def _unit(value: float) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("Invalid image-edit normalized value")
    return float(value)


def _boolean(value: bool) -> bool:
    if type(value) is not bool:
        raise ValueError("Invalid image-edit boolean")
    return value


def _text(value: str, limit: int, *, required: bool = False) -> str:
    if type(value) is not str or len(value) > limit or "\x00" in value or (required and not value):
        raise ValueError("Invalid image-edit text")
    return value


def _list(value: list, limit: int) -> list:
    if type(value) is not list or len(value) > limit:
        raise ValueError("Invalid image-edit list")
    return value


def _check_metadata(local_reference: dict, source_locations: list) -> None:
    if type(local_reference) is not dict or type(source_locations) is not list:
        raise ValueError("Invalid image-edit source metadata")
    for item in source_locations:
        if type(item) is not dict:
            raise ValueError("Invalid image-edit source metadata")
    _check_json_value(local_reference, 0)
    _check_json_value(source_locations, 0)


def _check_json_value(value: str | int | float | bool | None | list | dict, depth: int) -> None:
    if depth > 32:
        raise ValueError("Image-edit metadata is too deeply nested")
    if value is None or type(value) is bool:
        return
    if type(value) is str:
        _text(value, _MAX_TEXT)
    elif type(value) is int:
        if abs(value) > 2**63 - 1:
            raise ValueError("Invalid image-edit metadata number")
    elif type(value) is float:
        if not math.isfinite(value):
            raise ValueError("Invalid image-edit metadata number")
    elif type(value) is list:
        for item in value:
            _check_json_value(item, depth + 1)
    elif type(value) is dict:
        for key, item in value.items():
            _text(key, _MAX_TEXT)
            _check_json_value(item, depth + 1)
    else:
        raise ValueError("Invalid image-edit metadata value")
