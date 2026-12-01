"""One-shot diagnostic HTTP upload; this module never imports Blender."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Lock, Thread

import requests
from requests.adapters import HTTPAdapter

from ...network import TimeoutSession
from .error_report_data import ReportSnapshot

UPLOAD_TIMEOUT = (5, 20)


@dataclass(frozen=True)
class UploadRequest:
    snapshot: ReportSnapshot = field(repr=False)
    proxy_url: str = field(default="", repr=False)


@dataclass(frozen=True)
class UploadResult:
    success: bool
    message: str
    # Log-only service diagnostics (status / code / errCode / errMsg); never request data.
    detail: str = ""


def send_report(request: UploadRequest) -> UploadResult:
    """No retries or redirects: credentials and consent are bound to one endpoint."""
    try:
        with TimeoutSession() as session:
            session.mount("https://", HTTPAdapter(max_retries=0))
            session.mount("http://", HTTPAdapter(max_retries=0))
            if request.proxy_url:
                session.proxies.update({"http": request.proxy_url, "https": request.proxy_url})
            credential = request.snapshot.identity.credential
            response = session.post(
                request.snapshot.endpoint,
                headers=credential.headers(),
                json=request.snapshot.payload,
                timeout=UPLOAD_TIMEOUT,
                allow_redirects=False,
                auth=credential.auth,
            )
            if not 200 <= response.status_code < 300:
                return UploadResult(False, "Report upload failed: HTTP %d" % response.status_code,
                                    "http=%d" % response.status_code)
            try:
                body = response.json()
            except ValueError:
                return UploadResult(False, "Report upload failed: invalid service response", "http=%d non-JSON body" % response.status_code)
            if not isinstance(body, dict) or type(body.get("code")) is not int or body["code"] != 0:
                detail = ("code=%r errCode=%r errMsg=%r responseId=%r" % (
                    body.get("code"), body.get("errCode"), str(body.get("errMsg", ""))[:200], body.get("responseId"))
                    if isinstance(body, dict) else "non-object body")
                return UploadResult(False, "Report upload failed: the service did not accept the report", detail)
            return UploadResult(True, "Report uploaded")
    except requests.Timeout:
        return UploadResult(False, "Report upload timed out; delivery is unknown. No automatic retry was sent", "timeout")
    except requests.RequestException as exc:
        # The exception type only; its text can carry the URL, headers or payload.
        return UploadResult(False, "Report upload failed; delivery is unknown. No automatic retry was sent", type(exc).__name__)
    except Exception:
        # Do not echo request exceptions; they can contain headers and payloads.
        return UploadResult(False, "Report upload failed unexpectedly")


class UploadManager:
    """A process-local single request gate with unload-safe queued completion."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._active = False
        self._enabled = False
        self._epoch = 0
        self.thread: Thread | None = None

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._active

    def register(self) -> None:
        with self._lock:
            self._enabled = True
            self._epoch += 1

    def unregister(self) -> None:
        with self._lock:
            self._enabled = False
            self._epoch += 1

    def start(
        self,
        request: UploadRequest,
        dispatch: Callable[[Callable[[], None]], None],
        complete: Callable[[ReportSnapshot, UploadResult], None],
    ) -> None:
        with self._lock:
            if not self._enabled:
                raise RuntimeError("Error reporting is unavailable")
            if self._active:
                raise RuntimeError("A report upload is already running")
            self._active = True
            epoch = self._epoch

        def run() -> None:
            result = send_report(request)
            with self._lock:
                self._active = False
                valid = self._enabled and self._epoch == epoch
            if not valid:
                return

            def deliver() -> None:
                with self._lock:
                    valid = self._enabled and self._epoch == epoch
                if valid:
                    complete(request.snapshot, result)

            dispatch(deliver)

        self.thread = Thread(target=run, name="InfHeartOS-error-report", daemon=True)
        try:
            self.thread.start()
        except Exception:
            with self._lock:
                self._active = False
            raise
