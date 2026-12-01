"""Session-scoped attachment identities and metadata."""

from __future__ import annotations

import base64
import hashlib
import mimetypes
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import quote
from ..core.source_locations import normalize_source_locations
from ..local_references.models import normalize_local_reference


ATTACHMENT_URI_PREFIX = "attachment://"
FILE_PARAMS_META_KEY = "bas/fileParams"
MAX_INLINE_ATTACHMENT_BYTES = 4 * 1024 * 1024
DEFAULT_REMOTE_APPROVAL_TIMEOUT_SECONDS = 90.0
_ATTACHMENT_ID_PATTERN = re.compile(r"^att_[0-9a-f]{24}$")
ATTACHMENT_KINDS = frozenset(
    {
        "image",
        "video",
        "audio",
        "model",
        "text",
        "document",
        "archive",
        "directory",
        "file",
        "group",
    }
)


@dataclass(frozen=True)
class AttachmentRecord:
    id: str
    path: str
    name: str
    mime_type: str
    size_bytes: int
    kind: str
    sha256: str = ""
    source_locations: list[dict] = field(default_factory=list)
    local_reference: dict = field(default_factory=dict)

    @property
    def uri(self) -> str:
        return ATTACHMENT_URI_PREFIX + self.id

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "path": self.path,
            "name": self.name,
            "mime_type": self.mime_type,
            "size_bytes": self.size_bytes,
            "kind": self.kind,
            "sha256": self.sha256,
            "source_locations": normalize_source_locations(self.source_locations),
            "local_reference": normalize_local_reference(self.local_reference),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "AttachmentRecord | None":
        attachment_id = str(data.get("id") or "")
        path = str(data.get("path") or "")
        kind = str(data.get("kind") or "")
        size_bytes = data.get("size_bytes")
        if (
            not _ATTACHMENT_ID_PATTERN.fullmatch(attachment_id)
            or not path
            or kind not in ATTACHMENT_KINDS
            or isinstance(size_bytes, bool)
            or not isinstance(size_bytes, int)
            or size_bytes < 0
        ):
            return None
        return cls(
            id=attachment_id,
            path=path,
            name=str(data.get("name") or Path(path).name),
            mime_type=str(data.get("mime_type") or "application/octet-stream"),
            size_bytes=size_bytes,
            kind=kind,
            sha256=str(data.get("sha256") or ""),
            source_locations=normalize_source_locations(data.get("source_locations")),
            local_reference=normalize_local_reference(data.get("local_reference")),
        )


@dataclass(frozen=True)
class AttachmentTransferItem:
    name: str
    mime_type: str
    size_bytes: int


@dataclass(frozen=True)
class AttachmentTransferDetails:
    server_name: str
    tool_name: str
    items: tuple[AttachmentTransferItem, ...]


class AttachmentBindingError(ValueError):
    pass


def create_attachment(path: str | Path, kind: str) -> AttachmentRecord:
    if kind not in ATTACHMENT_KINDS:
        raise ValueError(f"Unsupported attachment kind: {kind}")
    file_path = Path(path).expanduser().resolve(strict=True)
    if kind == "directory":
        if not file_path.is_dir():
            raise ValueError(f"Attachment is not a directory: {file_path}")
        return AttachmentRecord(
            id=f"att_{uuid.uuid4().hex[:24]}",
            path=str(file_path),
            name=file_path.name,
            mime_type="inode/directory",
            size_bytes=0,
            kind=kind,
        )
    if not file_path.is_file():
        raise ValueError(f"Attachment is not a file: {file_path}")
    stat = file_path.stat()
    mime_type = {
        ".blend": "model/blend", ".glb": "model/gltf-binary", ".gltf": "model/gltf+json",
    }.get(file_path.suffix.lower()) or mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    return AttachmentRecord(
        id=f"att_{uuid.uuid4().hex[:24]}",
        path=str(file_path),
        name=file_path.name,
        mime_type=mime_type,
        size_bytes=stat.st_size,
        kind=kind,
        sha256=_sha256_file(file_path),
    )


def attachment_id_from_uri(value: str) -> str:
    raw = str(value or "").strip()
    if not raw.startswith(ATTACHMENT_URI_PREFIX):
        return ""
    attachment_id = raw[len(ATTACHMENT_URI_PREFIX) :]
    return attachment_id if _ATTACHMENT_ID_PATTERN.fullmatch(attachment_id) else ""


def file_param_descriptors(tool: dict) -> dict[str, dict]:
    meta = tool.get("_meta")
    if not isinstance(meta, dict):
        return {}
    raw = meta.get(FILE_PARAMS_META_KEY)
    if not isinstance(raw, dict):
        return {}
    descriptors: dict[str, dict] = {}
    for name, descriptor in raw.items():
        if not isinstance(name, str) or not name or not isinstance(descriptor, dict):
            continue
        transport = descriptor.get("transport")
        if transport not in {"path", "data_uri"}:
            continue
        accept = descriptor.get("accept", [])
        descriptors[name] = {
            "transport": transport,
            "accept": [
                str(value)
                for value in accept
                if isinstance(value, str) and value
            ]
            if isinstance(accept, list)
            else [],
        }
    return descriptors


def bind_attachment_arguments(
    arguments: dict,
    descriptors: dict[str, dict],
    resolve: Callable[[str], AttachmentRecord | None],
    *,
    allow_local_paths: bool = True,
) -> dict:
    if not descriptors:
        return arguments
    bound = dict(arguments)
    for name, descriptor in descriptors.items():
        parent, nested, child = name.partition("[].")
        if nested:
            # A file field of each object in an array, such as "assets[].reference_image".
            items = bound.get(parent)
            if isinstance(items, list):
                bound[parent] = [
                    bind_attachment_arguments(item, {child: descriptor}, resolve,
                                              allow_local_paths=allow_local_paths)
                    if isinstance(item, dict) else item
                    for item in items
                ]
            continue
        if name not in bound:
            continue
        value = bound[name]
        if isinstance(value, str):
            bound[name] = _bind_attachment_value(
                value,
                descriptor,
                resolve,
                allow_local_paths=allow_local_paths,
            )
        elif isinstance(value, list):
            bound[name] = [
                _bind_attachment_value(
                    item,
                    descriptor,
                    resolve,
                    allow_local_paths=allow_local_paths,
                )
                if isinstance(item, str)
                else item
                for item in value
            ]
    return bound


def _bind_attachment_value(
    value: str,
    descriptor: dict,
    resolve: Callable[[str], AttachmentRecord | None],
    *,
    allow_local_paths: bool,
) -> str:
    transport = descriptor.get("transport")
    if transport == "path" and not allow_local_paths:
        raise AttachmentBindingError(
            "Remote MCP tools cannot receive local path file parameters; "
            "the server must declare data_uri transport"
        )
    if not value.startswith(ATTACHMENT_URI_PREFIX):
        return value
    record = resolve(value)
    if record is None:
        raise AttachmentBindingError(f"Unknown attachment: {value}")
    _validate_accept(record, descriptor.get("accept", []))
    path = _validated_record_path(record)
    if transport == "path":
        return str(path)
    if record.size_bytes > MAX_INLINE_ATTACHMENT_BYTES:
        raise AttachmentBindingError(
            f"Attachment '{record.name}' exceeds the "
            f"{MAX_INLINE_ATTACHMENT_BYTES}-byte data URI limit"
        )
    data = path.read_bytes()
    if len(data) != record.size_bytes:
        raise AttachmentBindingError(
            f"Attachment '{record.name}' changed after it was attached"
        )
    _validate_image_magic(record, data)
    encoded = base64.b64encode(data).decode("ascii")
    filename = quote(record.name, safe="")
    return f"data:{record.mime_type};name={filename};base64,{encoded}"


def _validate_accept(record: AttachmentRecord, accepted: list[str]) -> None:
    if not accepted:
        return
    if any(
        pattern == record.mime_type
        or (
            pattern.endswith("/*")
            and record.mime_type.startswith(pattern[:-1])
        )
        for pattern in accepted
    ):
        return
    raise AttachmentBindingError(
        f"Attachment '{record.name}' has unsupported type {record.mime_type}"
    )


def _validated_record_path(record: AttachmentRecord) -> Path:
    path = Path(record.path)
    try:
        stat = path.stat()
    except OSError as exc:
        raise AttachmentBindingError(
            f"Attachment file is unavailable: {record.name}"
        ) from exc
    if record.kind == "directory":
        raise AttachmentBindingError(
            f"Attachment is a directory, not a transferable file: {record.name}"
        )
    if not path.is_file() or stat.st_size != record.size_bytes:
        raise AttachmentBindingError(
            f"Attachment '{record.name}' changed after it was attached"
        )
    if record.sha256 and _sha256_file(path) != record.sha256:
        raise AttachmentBindingError(
            f"Attachment '{record.name}' changed after it was attached"
        )
    return path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_image_magic(record: AttachmentRecord, data: bytes) -> None:
    if not record.mime_type.startswith("image/"):
        return
    valid = {
        "image/png": data.startswith(b"\x89PNG\r\n\x1a\n"),
        "image/jpeg": data.startswith(b"\xff\xd8\xff"),
        "image/webp": (
            len(data) >= 12
            and data.startswith(b"RIFF")
            and data[8:12] == b"WEBP"
        ),
    }.get(record.mime_type, False)
    if not valid:
        raise AttachmentBindingError(
            f"Attachment '{record.name}' content does not match {record.mime_type}"
        )


__all__ = [
    "ATTACHMENT_KINDS",
    "ATTACHMENT_URI_PREFIX",
    "FILE_PARAMS_META_KEY",
    "DEFAULT_REMOTE_APPROVAL_TIMEOUT_SECONDS",
    "MAX_INLINE_ATTACHMENT_BYTES",
    "AttachmentBindingError",
    "AttachmentRecord",
    "AttachmentTransferDetails",
    "AttachmentTransferItem",
    "attachment_id_from_uri",
    "bind_attachment_arguments",
    "create_attachment",
    "file_param_descriptors",
]
