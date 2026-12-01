"""Submit menu background removal without changing the visible image editor."""
from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
import json
from pathlib import Path
from typing import TYPE_CHECKING

from ...i18n import _T
from ...utils.image_processor import ImageProcessor
from ..assets.paths import app_data_dir
from .document import ImageDocument, ImageSubmission, ImageTarget, SourceKind, _hash_file
from .matting import submit_background_matting
from .model_matting import matting_in_flight, start_model_matting
from .result_binding import sync_image_submissions

if TYPE_CHECKING:
    from ..panels.app import AIStudio


def submit_background_removal(
    path: str, app: AIStudio, *, source_kind: SourceKind = "file",
    source_owner_id: str = "", source_slot_id: str = "",
    target: ImageTarget = ImageTarget(), color_space: str = "sRGB",
    source_is_current: Callable[[], bool] | None = None,
) -> ImageSubmission:
    """Keep a private durable draft so repeat clicks cannot duplicate a paid task.

    Called on the main thread after source resolution. The normal task workers
    publish the transparent output to history even with no editor polling it.
    """
    if app.is_closed() or (source_is_current is not None and not source_is_current()):
        raise ValueError("The image or account changed before background removal was submitted.")
    if app.image_edit.training_offline:
        raise ValueError("AI actions are unavailable during this local practice.")
    account, client = app.state, app.client
    source = Path(path).resolve(strict=True)
    size = ImageProcessor.get_image_size(str(source))
    if size is None:
        raise ValueError("The frozen background-removal image could not be decoded.")
    # Account and source contents partition durable request locks. Temporary
    # capture filenames must not let the same scene target submit twice.
    source_digest = _hash_file(source)
    identity = (account.base_url, account.account_id, source_kind, source_owner_id,
                source_slot_id, str(source) if source_kind == "file" else "",
                source_digest, color_space)
    # One compact workspace per source avoids adding another UUID directory to
    # content-addressed assets (which would exceed Windows path limits).
    key = sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()[:32]
    workspace = app_data_dir() / "matting_docs" / key
    if (workspace / "document.json").is_file():
        document = ImageDocument.recover(workspace)
        if (document.source_sha256 != source_digest or document.target != target
                or document.source_kind != source_kind or document.source_owner_id != source_owner_id
                or document.source_slot_id != source_slot_id):
            raise ValueError("The frozen background-removal input changed.")
    else:
        document = ImageDocument(workspace, source, *size, source_kind=source_kind,
            source_owner_id=source_owner_id, source_slot_id=source_slot_id,
            target=target, color_space=color_space)
    # Record finished history outcomes; only a still-running task blocks a retry.
    sync_image_submissions(document, client.history, ImageProcessor.get_image_size)

    def is_current() -> bool:
        try:
            return (not app.is_closed() and app.state is account and app.client is client
                    and (source_is_current is None or source_is_current())
                    and _hash_file(source) == source_digest)
        except OSError:
            return False

    def report_error(message: str) -> None:
        app.push_error_message(_T(message))

    def dispatch(input_path: str, task_id: str) -> str:
        return start_model_matting(document, Path(input_path), task_id, client=client,
            account=account, report_error=report_error, is_current=is_current)

    return submit_background_matting(document, dispatch,
        in_flight=lambda submission: matting_in_flight(submission, client.history))
