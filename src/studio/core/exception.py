from collections.abc import Iterable
from typing import Any, Callable


class StudioException(Exception):
    """Base class for exceptions in this module."""


class TranslatableExceptionMixin:
    """Keep a stable message id and format values until a UI boundary."""

    def __init__(self, msgid: str, **kwargs: Any) -> None:
        super().__init__(msgid)
        self.msgid = msgid
        self.kwargs = kwargs

    def __str__(self) -> str:
        try:
            return self.msgid.format(**self.kwargs)
        except Exception:
            return self.msgid

    def format_message(self, translate: Callable[[str], str]) -> str:
        try:
            return translate(self.msgid).format(**self.kwargs)
        except Exception:
            return str(self)


class TranslatableNotice(TranslatableExceptionMixin, StudioException):
    """Defer a formatted notification's translation to the main-thread UI boundary."""


class AsyncTaskSubmitted(StudioException):
    """Signal that a remote asynchronous task was accepted successfully.

    ``backend`` names the status backend that must be polled for the result;
    empty means the addon backend. Every task is polled under our own request
    ID, so ``backend_task_ids`` are informational unless ``task_type`` names
    the vendor of a provider-run task (Tripo through the DCC relay) that the
    addon backend imports by its first ID. ``resource_set_id`` is the addon
    backend's pre-upload set holding a Tripo image-to-model / image-to-image
    input; the provider fills it in from the request after the parser raised.
    """

    MESSAGE = "Task submitted. Please wait for the result."

    def __init__(
        self,
        backend_task_ids: Iterable[str | int] | str | int = (),
        backend: str = "",
        task_type: str = "",
        resource_set_id: int | None = None,
    ) -> None:
        if isinstance(backend_task_ids, (str, int)):
            backend_task_ids = (backend_task_ids,)
        self.backend_task_ids = tuple(
            str(task_id)
            for task_id in backend_task_ids
            if task_id is not None and str(task_id)
        )
        self.backend = backend
        self.task_type = task_type
        self.resource_set_id = resource_set_id
        super().__init__(self.MESSAGE)


class NotLoggedInException(StudioException):
    """
    Raised when the user is not logged in.
    """


class ParameterValidationException(StudioException):
    """
    Raised when the parameter validation failed.
    """


class TranslatableParameterValidationException(
    TranslatableExceptionMixin,
    ParameterValidationException,
):
    """Parameter validation error with deferred UI translation."""


class TaskPrepareException(StudioException):
    """
    Raised when the task prepare failed.
    """


class InsufficientBalanceException(StudioException):
    """
    Raised when the user's balance is insufficient.
    """


class TripoInsufficientBalanceException(TranslatableExceptionMixin, InsufficientBalanceException):
    """The user's Tripo wallet cannot cover a Tripo task.

    Top-ups happen on the Tripo developers site of the configured region, not
    in the addon store, so the message carries that ``url``.
    """

    MESSAGE = "Your Tripo balance is insufficient. Top up at {url}"

    def __init__(self, url: str) -> None:
        super().__init__(self.MESSAGE, url=url)
        self.url = url


class DatabaseUpdateException(StudioException):
    """
    Raised when the database update failed.
    """


class InternalException(StudioException):
    """
    Raised when the internal server error.
    """


class APIRequestException(StudioException):
    """
    Raised when the API request failed.
    """


class TripoUnavailableException(TranslatableExceptionMixin, APIRequestException):
    """Tripo issued no DCC app credentials for the configured region / environment.

    Every Tripo call goes through the DCC relay, which cannot be signed
    without them; the user's key is fine, so this never signs them out.
    """

    MESSAGE = "Tripo is not available for the selected region yet"

    def __init__(self) -> None:
        super().__init__(self.MESSAGE)


class SubmissionRefusedException(TranslatableExceptionMixin, StudioException):
    """The account or model state refuses a submission before any task exists.

    ``msgid`` is the message every entry point shows for that state, so the
    viewport, the generation service, image editing and history regeneration
    all say the same thing.
    """


class AuthFailedException(StudioException):
    """
    Raised when the authentication failed.
    """


class ToeknExpiredException(StudioException):
    """
    Raised when the token is expired.
    """


class RateLimitedException(StudioException):
    """Raised when a provider refuses a request because of rate or concurrency limits.

    ``retry_after`` is the provider's suggested wait in seconds (``Retry-After``
    header) when it supplied one; callers back off for at least that long.
    """

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class BackendUnavailableException(TranslatableExceptionMixin, RateLimitedException):
    """The addon backend could not reach the Tripo adapter (``-3/-6010``).

    Nothing is wrong with the key or the request, so the session stays and
    callers retry later; the status poller backs off like a rate limit.
    """

    MESSAGE = "Authentication service is temporarily unavailable. Please try again later."

    def __init__(self) -> None:
        super().__init__(self.MESSAGE)  # the mixin forwards to RateLimitedException(message, retry_after=None)


class DeprecatedEndpointException(TranslatableExceptionMixin, APIRequestException):
    """The addon backend retired the endpoint (``-1/-1999``); a newer plugin uses its replacement."""

    MESSAGE = "This feature needs a newer plugin version."

    def __init__(self) -> None:
        super().__init__(self.MESSAGE)


class ExchangeInProgressException(TranslatableExceptionMixin, RateLimitedException):
    """Another genesis_cp exchange of the account is still running (HTTP 429, ``-1/-1201``).

    The backend sends no ``Retry-After``; the caller keeps its request id and
    tries again after a short pause.
    """

    MESSAGE = "Another exchange is still processing. Please try again in a moment."

    def __init__(self, retry_after: float) -> None:
        super().__init__(self.MESSAGE)
        self.retry_after = retry_after


class ExchangeUnsettledException(TranslatableExceptionMixin, APIRequestException):
    """The backend answered a genesis_cp exchange with an internal error (``-3``) before settling it.

    The precharge did not run or its outcome is unknown, so the caller keeps its
    request id and replays it; the adapter charges one id at most once.
    """

    MESSAGE = "The exchange was not completed ({reason}). Try again later; the same request is retried, so nothing is charged twice."

    def __init__(self, reason: str) -> None:
        super().__init__(self.MESSAGE, reason=reason)


class GenesisCpExchangeFailedException(TranslatableExceptionMixin, APIRequestException):
    """The backend settled a genesis_cp exchange as ``FAILED``; nothing was credited and the request id is spent."""

    MESSAGE = "The Genesis CP exchange failed. No credits were charged; please try again."

    def __init__(self) -> None:
        super().__init__(self.MESSAGE)


class GenesisCpExchangeReviewException(TranslatableExceptionMixin, APIRequestException):
    """The adapter could not tell whether a genesis_cp exchange was charged (``-6003`` or ``REVIEW``).

    Nothing is credited or refunded until the backend reconciles it by hand;
    replaying the id only reads ``REVIEW`` back, so the request id is spent.
    """

    MESSAGE = "The exchange result is being verified. No Genesis CP was credited yet; it will be credited or refunded after the review."

    def __init__(self) -> None:
        super().__init__(self.MESSAGE)


def parse_retry_after(raw: str | None) -> float | None:
    """Seconds for :attr:`RateLimitedException.retry_after` from a numeric ``Retry-After`` header; dates are not supported."""
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        return None
    return seconds if seconds >= 0 else None
