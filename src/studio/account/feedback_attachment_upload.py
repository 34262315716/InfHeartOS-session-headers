"""Private ticket uploads, independent from generation resource-set uploads."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
import mimetypes
from pathlib import Path
import secrets
from typing import TYPE_CHECKING

from .feedback_attachments import (
    MAX_ATTACHMENT_BYTES, MAX_ATTACHMENT_COUNT, MAX_ATTACHMENT_TOTAL_BYTES,
    FeedbackAttachment, _expiry, _https_url, _object_session, attachment_name, attachment_size_label, parse_attachments,
)
from .feedback_transport import JsonValue, _data_mapping, _envelope
from .feedback_request import feedback_request
from .network import get_signed_session
from ...multipart import MultipartFileStream

if TYPE_CHECKING:
    from .credential import Credential

UploadProgress = Callable[[int, int], None]
Cancelled = Callable[[], bool]


class FeedbackAttachmentError(ValueError):
    """A safe, localizable attachment failure without paths or signed URLs."""


@dataclass(frozen=True)
class FeedbackSelectedFile:
    path: Path
    file_name: str
    size: int
    modified_ns: int

    @property
    def size_label(self) -> str:
        return attachment_size_label(self.size)

    def to_dict(self) -> dict[str, JsonValue]:
        return {"path": str(self.path), "fileName": self.file_name, "size": self.size, "modifiedNs": self.modified_ns}


def _limits(files: tuple[FeedbackSelectedFile, ...]) -> None:
    if len(files) > MAX_ATTACHMENT_COUNT:
        raise FeedbackAttachmentError("You can attach at most 10 files")
    if any(not 0 < item.size <= MAX_ATTACHMENT_BYTES for item in files):
        raise FeedbackAttachmentError("Each attachment must be nonempty and at most 50 MiB")
    if sum(item.size for item in files) > MAX_ATTACHMENT_TOTAL_BYTES:
        raise FeedbackAttachmentError("Attachments must total at most 200 MiB")


def select_feedback_files(paths: tuple[Path, ...], existing: tuple[FeedbackSelectedFile, ...] = ()) -> tuple[FeedbackSelectedFile, ...]:
    """Capture file facts only on explicit selection, never in the draw loop."""
    selected = {item.path: item for item in existing}
    try:
        for source in paths:
            path = source.resolve(strict=True)
            stat = path.stat()
            if not path.is_file():
                raise FeedbackAttachmentError("An attachment is unavailable; select the file again")
            selected[path] = FeedbackSelectedFile(path, attachment_name(path.name), stat.st_size, stat.st_mtime_ns)
    except (OSError, RuntimeError) as exc:
        raise FeedbackAttachmentError("An attachment is unavailable; select the file again") from exc
    result = tuple(selected.values())
    _limits(result)
    return result


def parse_selected_files(raw: JsonValue) -> tuple[FeedbackSelectedFile, ...]:
    """Restore draft metadata without opening files or reusing upload capabilities."""
    if not isinstance(raw, list) or len(raw) > MAX_ATTACHMENT_COUNT:
        raise ValueError("Invalid feedback attachment draft")
    result: list[FeedbackSelectedFile] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise ValueError("Invalid feedback attachment draft")
        path, size, modified = item.get("path"), item.get("size"), item.get("modifiedNs")
        if (not isinstance(path, str) or not Path(path).is_absolute() or type(size) is not int
                or type(modified) is not int or modified < 0):
            raise ValueError("Invalid feedback attachment draft")
        name = attachment_name(item.get("fileName"))
        if Path(path).name != name:
            raise ValueError("Mismatched feedback attachment draft filename")
        result.append(FeedbackSelectedFile(Path(path), name, size, modified))
    files = tuple(result)
    _limits(files)
    if len({item.path for item in files}) != len(files):
        raise ValueError("Duplicate feedback attachment draft")
    return files


@dataclass(frozen=True)
class _UploadTarget:
    attachment: FeedbackAttachment
    url: str = field(repr=False)
    fields: tuple[tuple[str, str], ...] = field(repr=False)
    expires_at: datetime


def _unchanged(item: FeedbackSelectedFile) -> None:
    try:
        stat = item.path.stat()
        if not item.path.is_file() or (stat.st_size, stat.st_mtime_ns) != (item.size, item.modified_ns):
            raise FeedbackAttachmentError("An attachment changed; remove it and select the file again")
    except OSError as exc:
        raise FeedbackAttachmentError("An attachment is unavailable; select the file again") from exc


def _targets(base_url: str, credential: Credential, files: tuple[FeedbackSelectedFile, ...],
             feedback_id: int | None) -> tuple[_UploadTarget, ...]:
    payload: dict[str, JsonValue] = {"files": [
        {"fileName": item.file_name, "size": item.size,
         "contentType": mimetypes.guess_type(item.file_name)[0] or "application/octet-stream"}
        for item in files]}
    if feedback_id is not None:
        if type(feedback_id) is not int or not 0 < feedback_id <= 9223372036854775807:
            raise ValueError("Invalid feedback ticket identity")
        payload["feedbackId"] = str(feedback_id)
    with feedback_request("pre-upload", sensitive=(credential.token,), preserve=(FeedbackAttachmentError,)) as attempt:
        response = attempt.received(get_signed_session().post(
            f"{base_url.rstrip('/')}/v1/sys/feedback/attachments/pre-upload",
            headers=credential.headers(), auth=credential.auth, json=payload, timeout=(5, 30)))
        if response.status_code in {404, 405}:
            raise FeedbackAttachmentError("This backend does not support attachments; remove them or update the backend")
        data = _data_mapping(_envelope(response))
        raw = data.get("attachments")
        if not isinstance(raw, list) or len(raw) != len(files):
            raise FeedbackAttachmentError("Attachment pre-upload returned an invalid response; please try again later")
        attachments = parse_attachments(raw)
        targets: list[_UploadTarget] = []
        for item, attachment, selected in zip(raw, attachments, files):
            if not isinstance(item, Mapping):
                raise FeedbackAttachmentError("Attachment pre-upload returned an invalid response; please try again later")
            fields = item.get("fields")
            if (not isinstance(fields, Mapping) or not fields or "file" in fields
                    or any(not isinstance(key, str) or not isinstance(value, str) for key, value in fields.items())
                    or (attachment.file_name, attachment.size) != (selected.file_name, selected.size)):
                raise FeedbackAttachmentError("Attachment pre-upload returned an invalid response; please try again later")
            targets.append(_UploadTarget(attachment, _https_url(item.get("uploadUrl")),
                                          tuple(fields.items()), _expiry(item.get("expiresAt"))))
        return tuple(targets)


def upload_feedback_files(base_url: str, credential: Credential, files: tuple[FeedbackSelectedFile, ...], *,
                          feedback_id: int | None = None, progress: UploadProgress | None = None,
                          cancelled: Cancelled | None = None) -> tuple[str, ...]:
    """One signed batch, ordered unsigned multipart POSTs, then IDs for atomic binding.

    Every explicit send gets fresh targets. Partial uploads remain unbound and
    are collected by the backend; a failed or ambiguous ticket write is never
    automatically replayed with an attachment ID that might already be bound.
    """
    if not files:
        return ()
    if not credential:
        raise FeedbackAttachmentError("Sign in to send feedback")
    _limits(files)
    for item in files:
        _unchanged(item)
    if cancelled is not None and cancelled():
        raise FeedbackAttachmentError("Attachment upload cancelled")
    targets = _targets(base_url, credential, files, feedback_id)
    with _object_session() as session:
        for index, (item, target) in enumerate(zip(files, targets)):
            if cancelled is not None and cancelled():
                raise FeedbackAttachmentError("Attachment upload cancelled")
            if datetime.now(timezone.utc) >= target.expires_at:
                raise FeedbackAttachmentError("Attachment upload expired; send again to request a new upload")
            _unchanged(item)
            if progress is not None:
                progress(index, len(files))
            fields = dict(target.fields)
            # OSS checks the file MIME against the policy; display MIME can differ.
            content_type = fields.get("x-oss-content-type", fields.get("Content-Type", "application/octet-stream"))
            boundary = "----InfHeartOS" + secrets.token_hex(12)
            with MultipartFileStream(item.path, fields, boundary, content_type=content_type) as body:
                with feedback_request("oss-upload", sensitive=tuple(value for _, value in target.fields),
                                      size_bytes=item.size) as attempt:
                    response = attempt.received(session.post(
                        target.url, data=body,
                        headers={"Content-Type": body.content_type, "Content-Length": str(len(body))},
                        timeout=(30, 120), allow_redirects=False))
                    response.raise_for_status()
                    if not 200 <= response.status_code < 300:
                        raise FeedbackAttachmentError("Attachment upload failed; try again")
            _unchanged(item)
    if cancelled is not None and cancelled():
        raise FeedbackAttachmentError("Attachment upload cancelled")
    if progress is not None:
        progress(len(files), len(files))
    return tuple(target.attachment.id for target in targets)
