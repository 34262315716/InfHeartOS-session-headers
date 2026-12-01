"""Bounded, embedded static GLB outputs for optional image-to-model practice."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
from uuid import uuid4

MAX_MODEL_BYTES = 100 * 1024 * 1024


@dataclass(frozen=True)
class ModelArtifact:
    path: str
    sha256: str
    size: int
    mesh_count: int


def inspect_model(path: str | Path) -> ModelArtifact:
    """Reject partial downloads and external/animated resources before native import."""
    source = Path(path)
    if source.suffix.lower() != ".glb" or not source.is_file():
        raise ValueError("This training import requires an embedded static GLB model")
    size = source.stat().st_size
    if not 32 <= size <= MAX_MODEL_BYTES:
        raise ValueError("The training model is empty or larger than 100 MB")
    with source.open("rb") as stream:
        raw = stream.read()
    if len(raw) != size:
        raise ValueError("The model download is incomplete")
    magic, version, length = struct.unpack_from("<4sII", raw)
    if magic != b"glTF" or version != 2 or length != size:
        raise ValueError("The model download is not a complete GLB 2 file")
    chunks: list[tuple[int, bytes]] = []
    offset = 12
    while offset < size:
        if offset + 8 > size:
            raise ValueError("The model chunk header is incomplete")
        chunk_size, chunk_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        if chunk_size % 4 or offset + chunk_size > size:
            raise ValueError("The model chunk is incomplete")
        chunks.append((chunk_type, raw[offset:offset + chunk_size]))
        offset += chunk_size
    if len(chunks) != 2 or chunks[0][0] != 0x4E4F534A or chunks[1][0] != 0x004E4942:
        raise ValueError("The model must contain embedded JSON and geometry")
    try:
        data = json.loads(chunks[0][1])
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError("The model metadata is unreadable") from exc
    if (not isinstance(data, dict) or not isinstance(data.get("asset"), dict)
            or data["asset"].get("version") != "2.0"):
        raise ValueError("The model metadata has an unsupported version")
    # Extensions can carry their own URI fields. Do not let an unfamiliar
    # importer extension load resources outside the single retained file.
    pending = [data]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            if any(str(key).lower() in {"uri", "url"} for key in value):
                raise ValueError("Training models cannot reference external resources")
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    if data.get("animations") or data.get("skins"):
        raise ValueError("This training route imports static models without animation or rigging")
    buffers = data.get("buffers", ())
    if (not isinstance(buffers, list) or len(buffers) != 1 or not isinstance(buffers[0], dict)
            or "uri" in buffers[0] or type(buffers[0].get("byteLength")) is not int
            or not len(chunks[1][1]) - 3 <= buffers[0]["byteLength"] <= len(chunks[1][1])):
        raise ValueError("The model geometry must be embedded in this GLB file")
    for field in ("images", "nodes", "meshes", "accessors", "bufferViews"):
        if not isinstance(data.get(field, []), list) or any(not isinstance(item, dict) for item in data.get(field, [])):
            raise ValueError("The model contains invalid resource metadata")
    for image in data.get("images", ()):
        if "uri" in image or type(image.get("bufferView")) is not int:
            raise ValueError("Training model textures must be embedded in the GLB file")
    nodes, meshes = data.get("nodes", ()), data.get("meshes", ())
    if not meshes or len(meshes) > 32 or len(nodes) > 128:
        raise ValueError("Choose a static model with one to 32 meshes")
    if any(not isinstance(node.get("extensions", {}), dict) for node in nodes):
        raise ValueError("The model contains invalid node extensions")
    if any("skin" in node or "camera" in node or "KHR_lights_punctual" in node.get("extensions", {}) for node in nodes):
        raise ValueError("Training model imports cannot include cameras, lights or rigging")
    vertex_count = 0
    accessors = data.get("accessors", ())
    for mesh in meshes:
        primitives = mesh.get("primitives", ())
        if not isinstance(primitives, list) or not primitives or len(primitives) > 64:
            raise ValueError("The model contains invalid mesh primitives")
        for primitive in primitives:
            if (not isinstance(primitive, dict) or primitive.get("targets") or primitive.get("mode", 4) != 4
                    or not isinstance(primitive.get("attributes"), dict)):
                raise ValueError("Training imports require static triangle mesh geometry")
            position = primitive["attributes"].get("POSITION")
            if type(position) is not int or not 0 <= position < len(accessors):
                raise ValueError("The model position data is invalid")
            count = accessors[position].get("count")
            if type(count) is not int or not 0 < count <= 200000:
                raise ValueError("Each training mesh is limited to 200,000 vertices")
            vertex_count += count
    if vertex_count > 600000:
        raise ValueError("The training model exceeds the total vertex limit")
    return ModelArtifact(str(source.resolve()), hashlib.sha256(raw).hexdigest(), size, len(meshes))


def retain_model(path: str | Path, directory: Path, task_id: str) -> ModelArtifact:
    """Keep immutable downloaded bytes with the already persisted task identity."""
    artifact = inspect_model(path)
    # UUID parsing is deliberately unnecessary: task identity is encoded as a digest,
    # never treated as a path component supplied by a service.
    target = directory / (hashlib.sha256(task_id.encode("utf-8")).hexdigest() + ".glb")
    directory.mkdir(parents=True, exist_ok=True)
    if target.exists():
        existing = inspect_model(target)
        if existing.sha256 != artifact.sha256:
            raise ValueError("The saved model output changed for this task; it was not replaced")
        return existing
    temporary = target.with_name("." + target.name + "." + uuid4().hex + ".tmp")
    try:
        shutil.copyfile(artifact.path, temporary)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != artifact.sha256:
            raise ValueError("The downloaded model changed while retaining it")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return ModelArtifact(str(target.resolve()), artifact.sha256, artifact.size, artifact.mesh_count)
