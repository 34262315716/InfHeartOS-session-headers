"""Materialize clipboard images as durable, owner-scoped feedback draft files."""
from __future__ import annotations

from contextlib import suppress
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from ...utils.clipboard import ClipboardContent, IMAGE_MIME_EXTENSIONS, save_clipboard_image
from ..account.feedback_attachment_upload import FeedbackAttachmentError, FeedbackSelectedFile, select_feedback_files
from ..account.feedback_attachments import MAX_ATTACHMENT_BYTES


def select_clipboard_files(content: ClipboardContent, directory: Path,
                           existing: tuple[FeedbackSelectedFile, ...] = ()) -> tuple[FeedbackSelectedFile, ...]:
    """Run only on an explicit paste, outside drawing; no remote upload occurs."""
    if content.file_paths:
        return select_feedback_files(tuple(Path(path) for path in content.file_paths), existing)
    data = content.image_bytes
    if not data:
        return existing
    if len(data) > MAX_ATTACHMENT_BYTES:
        raise FeedbackAttachmentError("Each attachment must be nonempty and at most 50 MiB")
    suffix = IMAGE_MIME_EXTENSIONS.get((content.image_mime or "").lower(), ".bin")
    path = directory / ("clipboard-" + sha256(data).hexdigest() + suffix)
    temporary = directory / uuid4().hex
    created = False
    try:
        if not path.is_file():
            saved = save_clipboard_image(content, temporary, prefix="feedback")
            if saved is None:
                raise FeedbackAttachmentError("Could not paste attachment; try again")
            Path(saved).replace(path)
            created = True
        return select_feedback_files((path,), existing)
    except (OSError, RuntimeError) as exc:
        raise FeedbackAttachmentError("Could not paste attachment; try again") from exc
    except ValueError:
        if created:
            with suppress(OSError):
                path.unlink(missing_ok=True)
        raise
    finally:
        # Never remove source files or another draft's durable clipboard image.
        with suppress(OSError):
            if temporary.is_dir():
                for file in temporary.iterdir():
                    file.unlink(missing_ok=True)
                temporary.rmdir()
