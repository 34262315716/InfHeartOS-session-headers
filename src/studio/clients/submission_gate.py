"""One pre-submission decision shared by every entry point, taken on the main thread.

Every way of starting a generation — the viewport client, the generation
service, image-edit sessions, the AI-edit operator and history regeneration —
asks :func:`check_submission` before a task or worker exists, so the same
account and model state is refused with the same message everywhere. The
refusals are translatable exceptions: entry points either push them to the
error queue or raise them, and the UI renders the message id.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..core.exception import SubmissionRefusedException, TripoUnavailableException

if TYPE_CHECKING:
    from ..account.core import Account
    from ..config.model_config import ModelConfig

LOGIN_REQUIRED_MESSAGE = "Please sign in first"


def check_submission(account: Account, model_config: ModelConfig) -> Exception | None:
    """The reason this submission is refused, or ``None`` when it may proceed.

    Checked in this order: the region has no Tripo app credentials (nothing
    can be signed, whether or not a key is present, so a login prompt would
    not help), no key (login), then the model's route is unavailable (an
    official channel without a Tripo mapping).
    """
    if not account.tripo_available:
        return TripoUnavailableException()
    if not account.logged_in:
        return SubmissionRefusedException(LOGIN_REQUIRED_MESSAGE)
    reason = model_config.route_unavailable_reason()
    if reason:
        return SubmissionRefusedException(reason)
    return None


def require_submission(account: Account, model_config: ModelConfig) -> None:
    """Raise the refusal instead of returning it, for entry points that report through exceptions."""
    error = check_submission(account, model_config)
    if error is not None:
        raise error


__all__ = ["LOGIN_REQUIRED_MESSAGE", "check_submission", "require_submission"]
