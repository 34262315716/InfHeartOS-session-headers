"""Stage-specific feedback failures with allowlisted, capability-free diagnostics."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
import re
from time import monotonic
from typing import Literal
import xml.etree.ElementTree as ET

import requests

from ...logger import logger
from ..core.exception import APIRequestException, AuthFailedException, RateLimitedException, ToeknExpiredException

FeedbackStage = Literal["pre-upload", "oss-upload", "submit", "reply"]
_REQUEST_ID = re.compile(r"(?:[0-9a-fA-F]{16,64}|iho-[0-9a-f]{16}|[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})")
_OSS_CODES = frozenset({
    "AccessDenied", "AccessForbidden", "InvalidAccessKeyId", "SignatureDoesNotMatch",
    "InvalidPolicyDocument", "PolicyExpired", "InvalidArgument", "MalformedPOSTRequest",
    "InvalidSecurityToken", "SecurityTokenExpired", "RequestTimeTooSkewed", "RequestHasExpired",
    "NoSuchBucket", "EntityTooLarge", "EntityTooSmall", "InvalidDigest", "BadDigest",
    "InvalidRequest", "InternalError", "ServiceUnavailable", "AccessKeyIdAndSecurityTokenNotMatch",
})
_FAILURE_MESSAGES: dict[FeedbackStage, str] = {
    "pre-upload": "Attachment pre-upload failed; please try again later",
    "oss-upload": "Attachment upload failed; please try again later",
    "submit": "Ticket submission failed; refresh your tickets before sending again",
    "reply": "Ticket reply failed; refresh the ticket before sending again",
}
_TIMEOUT_MESSAGES: dict[FeedbackStage, str] = {
    "pre-upload": "Attachment pre-upload timed out; please try again",
    "oss-upload": "Attachment upload timed out; please try again",
    "submit": "Ticket submission timed out; refresh your tickets before sending again",
    "reply": "Ticket reply timed out; refresh the ticket before sending again",
}
_RESPONSE_MESSAGES: dict[FeedbackStage, str] = {
    "pre-upload": "Attachment pre-upload returned an invalid response; please try again later",
    "oss-upload": "Attachment upload returned an invalid response; please try again later",
    "submit": "Ticket submission returned an invalid response; refresh your tickets before sending again",
    "reply": "Ticket reply returned an invalid response; refresh the ticket before sending again",
}


class FeedbackRequestError(APIRequestException):
    """Only a fixed local message reaches the UI, never a transport/server message."""


class FeedbackResponseError(FeedbackRequestError, ValueError):
    """Retain the client's validation-error contract for malformed responses."""


def _transport_failure(error: Exception) -> tuple[str, str]:
    """Classify nested transport failures without returning their private text."""
    if not isinstance(error, requests.RequestException):
        return "none", "none"
    pending: list[tuple[BaseException, int]] = [(error, 0)]
    seen: set[int] = set()
    deepest = -1
    cause_name = "none"
    reason = "none"
    while pending and len(seen) < 32:
        cause, depth = pending.pop()
        if id(cause) in seen:
            continue
        seen.add(id(cause))
        if depth > deepest:
            deepest, cause_name = depth, type(cause).__name__
        if isinstance(cause, requests.ConnectTimeout) and reason != "write-timeout":
            reason = "connect-timeout"
        elif isinstance(cause, requests.ReadTimeout) and reason != "write-timeout":
            reason = "read-timeout"
        for value in (cause.__cause__, cause.__context__, *cause.args):
            if isinstance(value, BaseException):
                pending.append((value, depth + 1))
            elif isinstance(value, str) and "write operation timed out" in value.lower():
                reason = "write-timeout"
    return cause_name, reason


@dataclass
class _Attempt:
    stage: FeedbackStage
    sensitive: tuple[str, ...] = field(repr=False)
    response: requests.Response | None = field(default=None, repr=False)
    request: requests.PreparedRequest | None = field(default=None, repr=False)
    started_at: float = field(default_factory=monotonic, repr=False)

    def received(self, response: requests.Response) -> requests.Response:
        self.response = response
        if isinstance(response, requests.Response):
            self.request = response.request
        return response

    def request_id(self, value: str | None) -> str:
        if (not value or not _REQUEST_ID.fullmatch(value)
                or any(secret and secret in value for secret in self.sensitive)):
            return "none"
        return value

    def diagnostics(self) -> tuple[str, str, int | None, int | None]:
        # The generated correlation ID is the only outgoing header we report.
        request_id = "none"
        if self.request is not None:
            headers = self.request.headers
            self.sensitive += tuple(headers.get(key, "") for key in
                                    ("Authorization", "X-Dcc-Api-Key", "X-Dcc-Signature"))
            request_id = self.request_id(headers.get("X-Dcc-Request-Id"))
        response = self.response
        if response is None:
            return "none", request_id, None, None
        if self.stage != "oss-upload":
            request_id = self.request_id(response.headers.get("X-Request-Id")) if request_id == "none" else request_id
            try:
                body = response.json()
            except ValueError:
                return "none", request_id, None, None
            if isinstance(body, Mapping):
                code, error_code = body.get("code"), body.get("errCode")
                return ("none", request_id, code if type(code) is int else None,
                        error_code if type(error_code) is int else None)
            return "none", request_id, None, None
        request_id = self.request_id(response.headers.get("x-oss-request-id"))
        content = response.content
        if (len(content) > 16384 or b"<!DOCTYPE" in content.upper() or b"<!ENTITY" in content.upper()):
            return "unrecognized", request_id, None, None
        try:
            body = ET.fromstring(content)
        except ET.ParseError:
            return "unrecognized", request_id, None, None
        code = body.findtext("Code", "")
        oss_code = code if code in _OSS_CODES else "unrecognized"
        if request_id == "none":
            request_id = self.request_id(body.findtext("RequestId"))
        return oss_code, request_id, None, None


@contextmanager
def feedback_request(stage: FeedbackStage, *, sensitive: tuple[str, ...] = (),
                     preserve: tuple[type[Exception], ...] = (), size_bytes: int | None = None) -> Iterator[_Attempt]:
    """Log failures once at their stage, preserving login and cooldown handling.

    URLs, exception text, server messages, bodies and form fields are never logged.
    Unknown/malformed OSS responses fall back to the HTTP status and safe headers.
    """
    attempt = _Attempt(stage, sensitive)
    try:
        yield attempt
    except Exception as error:
        if isinstance(error, requests.RequestException):
            if attempt.response is None and error.response is not None:
                attempt.received(error.response)
            if attempt.request is None:
                attempt.request = error.request
        oss_code, request_id, code, error_code = attempt.diagnostics()
        cause_name, transport_reason = _transport_failure(error)
        status = attempt.response.status_code if attempt.response is not None else "none"
        logger.warning("Feedback request failed: stage=%s http=%s oss_code=%s request_id=%s "
                       "code=%s errCode=%s exception=%s cause=%s transport=%s bytes=%s elapsed_ms=%d",
                       stage, status, oss_code, request_id, code, error_code, type(error).__name__,
                       cause_name, transport_reason, size_bytes, int((monotonic() - attempt.started_at) * 1000))
        if isinstance(error, (AuthFailedException, ToeknExpiredException, RateLimitedException, *preserve)):
            raise
        if isinstance(error, requests.Timeout) or transport_reason in {"write-timeout", "connect-timeout", "read-timeout"}:
            message = _TIMEOUT_MESSAGES[stage]
        elif stage == "oss-upload" and oss_code == "InvalidAccessKeyId":
            message = "Attachment upload failed: storage service is unavailable; contact support"
        elif isinstance(error, ValueError):
            raise FeedbackResponseError(_RESPONSE_MESSAGES[stage]) from None
        else:
            message = _FAILURE_MESSAGES[stage]
        raise FeedbackRequestError(message) from None
