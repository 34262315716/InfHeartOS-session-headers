"""Private feedback files: metadata and short-lived, unsigned object access.

Signed URLs and form policies are transient capabilities. Keep them out of
durable mail state, repr output and logs; only metadata belongs to messages.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit

from requests import Session
from requests.adapters import HTTPAdapter

from .feedback_transport import JsonValue, _data_mapping, _envelope, _field_str
from .network import get_signed_session
from ...network import get_session

if TYPE_CHECKING:
    from .credential import Credential

MAX_ATTACHMENT_COUNT = 10
MAX_ATTACHMENT_BYTES = 50 * 1024 * 1024
MAX_ATTACHMENT_TOTAL_BYTES = 200 * 1024 * 1024
# Received images up to this size are fetched once for an in-thread preview;
# larger ones and every other type stay download-only.
MAX_INLINE_PREVIEW_BYTES = 10 * 1024 * 1024
_INLINE_PREVIEW_SUFFIXES = frozenset((".png", ".jpg", ".jpeg", ".webp", ".bmp"))
_TIMEOUT = (5, 30)


def _object_session() -> Session:
    # urllib3 retry warnings include the URL. Disable those retries for private
    # capabilities while retaining the application's configured proxy.
    session = get_session()
    session.mount("https://", HTTPAdapter(max_retries=0))
    return session


def attachment_size_label(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    return f"{size / 1048576:.1f} MiB" if size >= 1048576 else f"{size / 1024:.1f} KiB"


def attachment_id(value: JsonValue) -> str:
    """The attachment protocol transports positive signed-int64 IDs as strings."""
    if (not isinstance(value, str) or not value.isascii() or not value.isdecimal()
            or value.startswith("0") or len(value) > 19 or int(value) > 9223372036854775807):
        raise ValueError("Invalid feedback attachment identity")
    return value


def attachment_name(value: JsonValue) -> str:
    if (not isinstance(value, str) or not value.strip() or len(value) > 255
            or any(char in value for char in ("/", "\\"))
            or any(ord(char) < 32 or ord(char) == 127 for char in value)
            or value in {".", ".."}):
        raise ValueError("Invalid feedback attachment filename")
    return value


def validate_attachment_ids(values: tuple[str, ...]) -> tuple[str, ...]:
    if len(values) > MAX_ATTACHMENT_COUNT or len(set(values)) != len(values):
        raise ValueError("Invalid feedback attachment identities")
    return tuple(attachment_id(value) for value in values)


@dataclass(frozen=True)
class FeedbackAttachment:
    id: str
    file_name: str
    size: int
    content_type: str

    @property
    def preview_suffix(self) -> str:
        """Lower-case image suffix the native texture loader decodes, else empty."""
        suffix = Path(self.file_name).suffix.lower()
        return suffix if suffix in _INLINE_PREVIEW_SUFFIXES else ""

    @property
    def previewable(self) -> bool:
        """Whether the thread shows this file as an inline image preview."""
        return (self.content_type.startswith("image/") and bool(self.preview_suffix)
                and 0 < self.size <= MAX_INLINE_PREVIEW_BYTES)

    @property
    def size_label(self) -> str:
        return attachment_size_label(self.size)

    def to_dict(self) -> dict[str, JsonValue]:
        return {"id": self.id, "fileName": self.file_name, "size": self.size, "contentType": self.content_type}


def parse_attachments(value: JsonValue) -> tuple[FeedbackAttachment, ...]:
    if not isinstance(value, list) or len(value) > MAX_ATTACHMENT_COUNT:
        raise ValueError("Invalid feedback attachment list")
    result: list[FeedbackAttachment] = []
    seen: set[str] = set()
    for raw in value:
        if not isinstance(raw, Mapping):
            raise ValueError("Invalid feedback attachment metadata")
        identity = attachment_id(raw.get("id"))
        size = raw.get("size")
        if type(size) is not int or not 0 < size <= MAX_ATTACHMENT_BYTES or identity in seen:
            raise ValueError("Invalid feedback attachment size or duplicate identity")
        result.append(FeedbackAttachment(identity, attachment_name(raw.get("fileName")), size,
                                         _field_str(raw, "contentType")))
        seen.add(identity)
    if sum(item.size for item in result) > MAX_ATTACHMENT_TOTAL_BYTES:
        raise ValueError("Feedback attachments exceed the total size limit")
    return tuple(result)


def _https_url(value: JsonValue) -> str:
    if not isinstance(value, str):
        raise ValueError("Invalid feedback attachment address")
    parsed = urlsplit(value)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Invalid feedback attachment address")
    return value


def _expiry(value: JsonValue) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Invalid feedback attachment expiry")
    expires = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if expires.tzinfo is None or expires <= datetime.now(timezone.utc):
        raise ValueError("Feedback attachment address expired; try again")
    return expires


@dataclass(frozen=True)
class FeedbackAttachmentAccess:
    url: str = field(repr=False)
    expires_at: datetime


def fetch_attachment_access(base_url: str, credential: Credential, identity: str, *,
                            disposition: Literal["inline", "attachment"] = "attachment") -> FeedbackAttachmentAccess:
    if not credential:
        raise ValueError("Sign in to view feedback")
    identity = attachment_id(identity)
    if disposition not in {"inline", "attachment"}:
        raise ValueError("Invalid feedback attachment disposition")
    response = get_signed_session().get(
        f"{base_url.rstrip('/')}/v1/sys/feedback/attachments/{identity}/access-url",
        headers=credential.headers(), auth=credential.auth,
        params={"disposition": disposition}, timeout=_TIMEOUT,
    )
    data = _data_mapping(_envelope(response))
    return FeedbackAttachmentAccess(_https_url(data.get("url")), _expiry(data.get("expiresAt")))


def stage_attachment_download(base_url: str, credential: Credential, attachment: FeedbackAttachment,
                              destination: Path) -> Path:
    """Stage bounded bytes beside the destination; the session owner publishes them."""
    access = fetch_attachment_access(base_url, credential, attachment.id)
    staged: Path | None = None
    try:
        # This session has no DCC/Bearer credentials. Never forward login headers
        # to an object URL, including when the object store follows a redirect.
        with _object_session() as session, session.get(access.url, stream=True, timeout=_TIMEOUT,
                                                      allow_redirects=False) as response:
            response.raise_for_status()
            if not 200 <= response.status_code < 300:
                raise ValueError("Feedback attachment download was redirected")
            with NamedTemporaryFile(prefix=".iho-feedback-", suffix=".part", dir=destination.parent,
                                    delete=False) as output:
                staged = Path(output.name)
                count = 0
                for chunk in response.iter_content(chunk_size=65536):
                    count += len(chunk)
                    if count > attachment.size:
                        raise ValueError("Feedback attachment size does not match")
                    output.write(chunk)
                if count != attachment.size:
                    raise ValueError("Feedback attachment size does not match")
        return staged
    except Exception:
        if staged is not None:
            staged.unlink(missing_ok=True)
        raise
