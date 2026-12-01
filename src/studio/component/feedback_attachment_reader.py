"""Session-owned background image-preview/download jobs for received feedback files."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import Thread
from time import monotonic
from typing import TYPE_CHECKING

from ..account.feedback_attachments import FeedbackAttachment, stage_attachment_download
from ..core.exception import AuthFailedException, RateLimitedException, ToeknExpiredException
from ..inbox.store import valid_owner_key
from ...logger import logger
from ...timer import Timer

if TYPE_CHECKING:
    from ..account.core import Account
    from ..account.credential import Credential

_MAX_DOWNLOADS = 2
_MAX_PREVIEWS = 2


@dataclass(frozen=True)
class _Read:
    attachment: FeedbackAttachment
    origin: str
    credential: Credential = field(repr=False)
    revision: int
    destination: Path
    preview: bool = False

    @property
    def key(self) -> str:
        return ("preview:" if self.preview else "") + self.attachment.id


class FeedbackAttachmentReader:
    """Download chosen files and quietly cache inline image previews.

    Previews are fetched once per session into ``cache_root/<owner key>``; a
    failure is remembered for the session instead of retried every frame.
    """

    def __init__(self, account: Account, cache_root: Path) -> None:
        self.account = account
        self.cache_root = cache_root
        self._active = True
        self._owner: tuple[int, str, str] | None = None
        self._pending: dict[str, _Read] = {}
        self.threads: dict[str, Thread] = {}
        self.status: dict[str, str] = {}
        self._retry_at: dict[str, float] = {}
        self._images: dict[str, Path] = {}
        self._image_checked: set[str] = set()
        self._image_failed: set[str] = set()

    def sync_session(self) -> None:
        owner = self.account._session_revision, self.account.base_url, str(self.account.account_id)
        if owner != self._owner:
            self._owner = owner
            self._pending.clear()
            self.status.clear()
            self._retry_at.clear()
            self._images.clear()
            self._image_checked.clear()
            self._image_failed.clear()

    def busy(self, identity: str) -> bool:
        return identity in self._pending

    def retry_seconds(self, identity: str) -> float:
        return max(0., self._retry_at.get(identity, 0.) - monotonic())

    def image_loading(self, identity: str) -> bool:
        return "preview:" + identity in self._pending

    def image_failed(self, identity: str) -> bool:
        return identity in self._image_failed

    def start(self, attachment: FeedbackAttachment, destination: Path) -> bool:
        """Download one attachment to a path the user chose."""
        self.sync_session()
        if not self._active or self.busy(attachment.id) or self.retry_seconds(attachment.id):
            return False
        if sum(not request.preview for request in self._pending.values()) >= _MAX_DOWNLOADS:
            self.status[attachment.id] = "Wait for the current attachment transfers to finish"
            return False
        request = self._request(attachment, destination, preview=False)
        if not request.credential:
            self.status[attachment.id] = "Sign in to view feedback"
            return False
        self.status[attachment.id] = "Loading attachment..."
        self._launch(request)
        return True

    def image(self, attachment: FeedbackAttachment, owner_key: str) -> Path | None:
        """Return the cached preview image, starting one quiet fetch when missing.

        Each id probes the filesystem once per session, so draw code may call
        this every frame without stat calls.
        """
        self.sync_session()
        path = self._images.get(attachment.id)
        if path is not None or not attachment.previewable:
            return path
        if (not self._active or attachment.id in self._image_failed
                or self.image_loading(attachment.id) or self.retry_seconds(attachment.id)):
            return None
        if not valid_owner_key(owner_key):
            self._image_failed.add(attachment.id)
            return None
        candidate = self.cache_root / owner_key / (attachment.id + attachment.preview_suffix)
        if attachment.id not in self._image_checked:
            self._image_checked.add(attachment.id)
            try:
                cached = candidate.is_file() and candidate.stat().st_size == attachment.size
            except OSError:
                cached = False
            if cached:
                self._images[attachment.id] = candidate
                return candidate
        if sum(request.preview for request in self._pending.values()) >= _MAX_PREVIEWS:
            return None
        request = self._request(attachment, candidate, preview=True)
        if not request.credential:
            self._image_failed.add(attachment.id)
            return None
        self._launch(request)
        return None

    def _request(self, attachment: FeedbackAttachment, destination: Path, *, preview: bool) -> _Read:
        with self.account._session_lock:
            return _Read(attachment, self.account.base_url, self.account.backend_credential,
                         self.account._session_revision, destination, preview)

    def _launch(self, request: _Read) -> None:
        self._pending[request.key] = request
        thread = Thread(target=self._work, args=(request,), name="InfHeartOS-feedback-file", daemon=True)
        self.threads[request.key] = thread
        thread.start()

    def _work(self, request: _Read) -> None:
        staged: Path | None = None
        error: Exception | None = None
        try:
            request.destination.parent.mkdir(parents=True, exist_ok=True)
            staged = stage_attachment_download(request.origin, request.credential,
                                                request.attachment, request.destination)
        except Exception as exc:
            error = exc
        Timer.put(lambda: self._finish(request, staged, error))

    def _finish(self, request: _Read, staged: Path | None, error: Exception | None) -> None:
        identity = request.attachment.id
        try:
            self.sync_session()
            if not self._active or self._pending.get(request.key) is not request:
                return
            self._pending.pop(request.key)
            if error is None and staged is not None:
                try:
                    staged.replace(request.destination)
                except OSError as exc:
                    error = exc
            if error is not None:
                logger.warning("Feedback attachment read failed (%s)", type(error).__name__)
                if isinstance(error, (AuthFailedException, ToeknExpiredException)):
                    self.account.on_session_rejected(error)
                limited = isinstance(error, RateLimitedException)
                if limited:
                    self._retry_at[identity] = monotonic() + (error.retry_after or 5.)
                if request.preview:
                    if not limited:
                        self._image_failed.add(identity)
                    return
                self.status[identity] = ("Too many requests; please try again shortly" if limited
                                         else "Could not open attachment; try again")
                return
            if request.preview:
                self._images[identity] = request.destination
            else:
                self.status[identity] = "Attachment downloaded"
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)

    def shutdown(self) -> None:
        self._active = False
        self._pending.clear()
