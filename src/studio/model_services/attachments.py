"""Frozen account uploads shared by explicit auxiliary vision requests."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, TypeAlias

from ..agent.attachment_transport import AttachmentUploadError
from ..local_references.recognition_transport import DeadlineTransport
from ..providers.oss_uploader import OssUploader

if TYPE_CHECKING:
    from ..account.credential import Credential

# ``(base_url, regional_scope_namespace, credential)`` captured on the main thread when a request starts:
# the upload signs with that credential, and a later sign-in compares unequal.
AccountBinding: TypeAlias = "tuple[str, str, Credential]"


class RequestMediaCache:
    def __init__(self) -> None:
        self.urls: dict[str, str] = {}

    def remote_media_url(self, digest: str) -> str:
        return self.urls.get(digest, "")

    def remember_remote_media(self, digest: str, url: str, path: str) -> None:
        self.urls[digest] = url


class FrozenImageUploader:
    """URL uploads use the account captured with the request, never live auth."""
    def __init__(self, binding: AccountBinding, transport: DeadlineTransport) -> None:
        self.binding, self.transport = binding, transport
        self.oss = OssUploader(5, log_tag="ModelService")

    @property
    def cache_namespace(self) -> str:
        return self.binding[1]

    def upload(self, paths: Sequence[Path]) -> list[str]:
        base_url, _account_id, credential = self.binding
        self.transport.check()
        if not credential:
            raise AttachmentUploadError("Sign in to upload images for this vision service")
        try:
            file_types = [self.oss.guess_file_type(str(path)) for path in paths]
            data = self.oss.request_pre_upload(
                file_types, credential,
                base_url.rstrip("/") + "/v1", request_timeout=self.transport.timeout(30),
                session_factory=self.transport.session)
            bindings = self.oss.bind_upload_targets(data.get("uploadMap") or {}, file_types)
            urls = []
            for path, (key, object_key) in zip(paths, bindings):
                self.transport.check()
                self.oss.upload_file(str(path), object_key, data,
                    request_timeout=self.transport.timeout(60), session_factory=self.transport.session,
                    check=self.transport.check)
                self.transport.check()
                urls.append(self.oss.uploaded_url(data, key))
            return urls
        except (InterruptedError, TimeoutError):
            raise
        except Exception as exc:
            raise AttachmentUploadError("Model image upload failed") from exc
