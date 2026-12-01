"""Request-local deadline and zero-retry HTTP for quick visual observations."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
import socket
import threading
import time
from typing import BinaryIO

import requests
from requests.adapters import HTTPAdapter

from ..agent.llm import openai_client


_WATCHDOG_THREAD = threading.Thread


class RecognitionDeadlineError(TimeoutError):
    pass


class RecognitionAuthorizationError(PermissionError):
    pass


class _BoundedBody:
    def __init__(self, body: BinaryIO, transport: DeadlineTransport) -> None:
        self.body, self.transport = body, transport

    def __len__(self) -> int:
        return len(self.body)

    def read(self, size: int = -1) -> bytes:
        self.transport.check()
        return self.body.read(size)


class _DeadlineSession(requests.Session):
    def __init__(self, transport: DeadlineTransport) -> None:
        super().__init__()
        self.transport = transport
        self.mount("http://", HTTPAdapter(max_retries=0))
        self.mount("https://", HTTPAdapter(max_retries=0))

    def request(self, method: str, url: str, **kwargs) -> requests.Response:
        self.transport.check()
        self.transport.dispatch()
        kwargs["timeout"] = self.transport.timeout(kwargs.get("timeout", 30))
        streaming = kwargs.get("stream", False)
        # Acquire response headers before reading a body, including pre-upload
        # JSON. The same cancellation owner can now interrupt a slow body.
        kwargs["stream"] = True
        body = kwargs.get("data")
        if body is not None and hasattr(body, "read"):
            kwargs["data"] = _BoundedBody(body, self.transport)
        response = super().request(method, url, **kwargs)
        self.transport.set_response(response)
        registered = openai_client._register_active_stream(self.transport.cancel, response)
        if not registered:
            self.transport.check()
        if not streaming:
            try:
                response.content
                self.transport.check()
            finally:
                openai_client._unregister_active_stream(self.transport.cancel, response)
                response.close()
                self.transport.set_response(None)
        return response


class DeadlineTransport:
    """The deadline starts at queue insertion, and covers upload plus inference.

    A cancelled connection may still take time to return in an OS resolver. Its
    worker remains occupied in the scheduler until it actually exits.
    """
    def __init__(self, cancel: threading.Event, deadline: float,
                 on_dispatch: Callable[[], bool] | None = None) -> None:
        self.cancel, self.deadline = cancel, deadline
        self.on_dispatch = on_dispatch
        self.timed_out = threading.Event()
        self._finished = threading.Event()
        self._dispatched = False
        self._response: requests.Response | None = None
        self._response_lock = threading.Lock()

    def start(self) -> None:
        _WATCHDOG_THREAD(target=self._watch, name="InfHeartOSRecognitionDeadline", daemon=True).start()

    def _watch(self) -> None:
        if not self._finished.wait(max(0, self.deadline - time.monotonic())):
            self.timed_out.set()
            self.cancel.set()
            self.interrupt()

    def close(self) -> None:
        self._finished.set()
        self.set_response(None)

    def set_response(self, response: requests.Response | None) -> None:
        with self._response_lock:
            self._response = response

    def interrupt(self) -> None:
        """HTTP/1.0 close streams may already have detached their connection.

        urllib3 then retains the live socket in http.client's response reader.
        Shut that descriptor down before Response.close waits for a read lock.
        """
        with self._response_lock:
            response = self._response
        if response is not None:
            try:
                raw = response.raw
                connection = raw._connection
                sock = connection.sock if connection is not None else None
                if sock is None:
                    sock = raw._fp.fp.raw._sock
                sock.shutdown(socket.SHUT_RDWR)
            except (AttributeError, OSError, ValueError):
                pass
        openai_client.cancel_active_stream(self.cancel)

    def check(self) -> None:
        if self.timed_out.is_set() or time.monotonic() >= self.deadline:
            self.timed_out.set()
            raise RecognitionDeadlineError("Local recognition reached its total time limit; retry explicitly")
        if self.cancel.is_set():
            raise InterruptedError("Local reference recognition cancelled")

    def dispatch(self) -> None:
        if not self._dispatched:
            if self.on_dispatch is not None and not self.on_dispatch():
                raise RecognitionAuthorizationError("Local discovery authorization expired or its budget was exhausted")
            self._dispatched = True

    def timeout(self, requested: float | tuple[float, float]) -> tuple[float, float]:
        self.check()
        remaining = max(.001, self.deadline - time.monotonic())
        connect, read = requested if isinstance(requested, tuple) else (requested, requested)
        return min(float(connect), remaining, 10), min(float(read), remaining)

    @contextmanager
    def session(self) -> Iterator[_DeadlineSession]:
        self.check()
        with _DeadlineSession(self) as session:
            yield session

    def __call__(self, *, url: str, api_key: str, payload: dict,
                 connect_timeout: float, read_timeout: float,
                 cancel: threading.Event | None, trace_dir: Path | None = None) -> Iterator[dict]:
        self.check()
        self.dispatch()
        connect, read = self.timeout((connect_timeout, read_timeout))
        try:
            yield from openai_client._post_stream(url=url, api_key=api_key, payload=payload,
                connect_timeout=connect, read_timeout=read, cancel=cancel, trace_dir=trace_dir,
                session_factory=self.session)
        except (RecognitionDeadlineError, InterruptedError):
            raise
        except (OSError, ValueError, AttributeError):
            # interrupt() shuts the socket down from the deadline thread while the
            # reader is inside http.client; the reader then surfaces whatever state it
            # tripped over (reset, closed file, or a half-torn-down response). Once the
            # deadline has fired, that noise is the deadline, not a transport fault.
            if not self.timed_out.is_set():
                raise
            raise RecognitionDeadlineError("Local recognition reached its total time limit; retry explicitly")
        self.check()
