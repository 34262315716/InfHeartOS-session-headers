"""Import completed Studio history outputs into their originating image draft."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Callable, Protocol

if TYPE_CHECKING:
    from .document import ImageCandidate, ImageDocument, ImageSubmission


class ImageHistoryItem(Protocol):
    def is_success(self) -> bool: ...
    def is_failed(self) -> bool: ...
    def is_cancelled(self) -> bool: ...
    def get_output_file_image(self) -> str: ...


class ImageHistory(Protocol):
    def find_by_task_identity(self, identity: str) -> ImageHistoryItem | None: ...


def sync_image_submissions(
    document: ImageDocument,
    history: ImageHistory,
    image_size: Callable[[str], tuple[int, int] | None],
    *,
    matting_result: Callable[[ImageDocument, ImageSubmission, Path], ImageCandidate | None] | None = None,
) -> tuple[str, ...]:
    """Return newly imported candidate IDs; never submit or retry a paid task."""
    imported: list[str] = []
    for submission in tuple(document.submissions):
        if submission.status not in ("pending", "unknown"):
            continue
        item = history.find_by_task_identity(submission.processing_identity or submission.task_id)
        if item is None:
            continue
        if item.is_success():
            path = item.get_output_file_image()
            if submission.matting_transform is not None:
                # Never expose a grayscale generation as a transparent candidate.
                if path and Path(path).is_file() and matting_result is not None:
                    candidate = matting_result(document, submission, Path(path))
                    if candidate is not None:
                        imported.append(candidate.id)
                elif not path or not Path(path).is_file():
                    document.set_submission_status(submission.task_id, "unknown")
                continue
            size = image_size(path) if path and Path(path).is_file() else None
            if size is None or size[0] <= 0 or size[1] <= 0:
                document.set_submission_status(submission.task_id, "unknown")
                continue
            candidate = document.complete_submission(submission.task_id, Path(path), *size)
            imported.append(candidate.id)
        elif item.is_failed():
            document.set_submission_status(submission.task_id, "failed")
        elif item.is_cancelled():
            document.set_submission_status(submission.task_id, "cancelled")
    return tuple(imported)
