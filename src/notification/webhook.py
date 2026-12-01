"""Provider-agnostic asynchronous delivery for external notifications.

Blender preferences are copied into an immutable plain-Python snapshot before
worker threads use them. Provider-specific payload and response handling stays
behind a small adapter registry so adding another webhook does not affect the
notification event sources or transport lifecycle.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable
from urllib.parse import urlsplit

import requests

from ..logger import logger
from ..network import get_session
from .webhook_provider import (
    WebhookDeliveryError as _WebhookDeliveryError,
    WebhookNotification,
)
from .webhook_providers import (
    DEFAULT_PROVIDER,
    get_provider_adapter,
)

_DELIVERY_TIMEOUT = (3, 10)
_MAX_QUEUE_SIZE = 100
_RETRY_DELAYS = (0.5, 1.5)


@dataclass(frozen=True)
class WebhookConfig:
    enabled: bool = False
    provider: str = DEFAULT_PROVIDER
    endpoint: str = ""
    secret: str = ""


@dataclass(frozen=True)
class _WebhookDelivery:
    config: WebhookConfig
    notification: WebhookNotification


SessionFactory = Callable[[], requests.Session]

_config_lock = threading.Lock()
_config = WebhookConfig()


def configure_webhook(
    enabled: bool,
    provider: str,
    endpoint: str,
    secret: str,
) -> WebhookConfig:
    """Replace the worker-safe configuration snapshot."""

    snapshot = WebhookConfig(
        enabled=bool(enabled),
        provider=str(provider or DEFAULT_PROVIDER).strip().lower(),
        endpoint=str(endpoint or "").strip(),
        secret=str(secret or "").strip(),
    )
    with _config_lock:
        global _config
        _config = snapshot
    return snapshot


def get_webhook_config() -> WebhookConfig:
    with _config_lock:
        return _config


def _validate_endpoint(endpoint: str) -> None:
    try:
        parsed = urlsplit(endpoint)
    except ValueError as exc:
        raise _WebhookDeliveryError(
            "Webhook endpoint must be a valid HTTPS URL"
        ) from exc
    if parsed.scheme != "https" or not parsed.netloc:
        raise _WebhookDeliveryError("Webhook endpoint must be a valid HTTPS URL")


class WebhookDispatcher:
    """A bounded single-worker dispatcher; HTTP never blocks Agent workers."""

    def __init__(
        self,
        *,
        session_factory: SessionFactory = get_session,
        retry_delays: tuple[float, ...] = _RETRY_DELAYS,
    ) -> None:
        self._session_factory = session_factory
        self._retry_delays = retry_delays
        self._queue: queue.Queue[_WebhookDelivery] = queue.Queue(
            maxsize=_MAX_QUEUE_SIZE
        )
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._stopping = False

    def enqueue(
        self,
        config: WebhookConfig,
        notification: WebhookNotification,
    ) -> bool:
        delivery = _WebhookDelivery(config=config, notification=notification)
        with self._state_lock:
            if self._stopping:
                return False
            try:
                self._queue.put_nowait(delivery)
            except queue.Full:
                logger.warning("webhook notification queue is full; dropping event")
                return False
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run,
                    name="BASWebhookDispatcher",
                    daemon=True,
                )
                self._thread.start()
        return True

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                delivery = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if self._stop_event.is_set():
                return
            try:
                self._deliver(delivery)
            except Exception:
                logger.exception("unexpected webhook delivery failure")

    def _deliver(self, delivery: _WebhookDelivery) -> None:
        config = delivery.config
        adapter = get_provider_adapter(config.provider)
        if adapter is None:
            logger.error("unsupported webhook provider: %s", config.provider)
            return
        try:
            _validate_endpoint(config.endpoint)
        except _WebhookDeliveryError as exc:
            logger.error("webhook delivery failed (%s): %s", config.provider, exc)
            return

        attempt_count = len(self._retry_delays) + 1
        for attempt in range(attempt_count):
            try:
                request = adapter.build_request(
                    delivery.notification,
                    config.endpoint,
                    config.secret,
                    int(time.time()),
                )
                _validate_endpoint(request.endpoint)
                with self._session_factory() as session:
                    response = session.post(
                        request.endpoint,
                        json=request.payload,
                        headers=request.headers,
                        timeout=_DELIVERY_TIMEOUT,
                        allow_redirects=False,
                    )
                adapter.validate_response(response)
                return
            except (requests.RequestException, OSError) as exc:
                error = _WebhookDeliveryError(
                    f"{type(exc).__name__}: request failed",
                    retryable=True,
                )
            except _WebhookDeliveryError as exc:
                error = exc

            if not error.retryable or attempt >= len(self._retry_delays):
                logger.error(
                    "webhook delivery failed (%s): %s",
                    config.provider,
                    error,
                )
                return
            retry_delay = self._retry_delays[attempt]
            if error.retry_after is not None:
                retry_delay = max(retry_delay, error.retry_after)
            if self._stop_event.wait(retry_delay):
                return

    def shutdown(self, wait_seconds: float = 0.5) -> None:
        with self._state_lock:
            self._stopping = True
            self._stop_event.set()
            thread = self._thread
        if (
            thread is not None
            and thread is not threading.current_thread()
            and thread.is_alive()
        ):
            thread.join(timeout=max(0.0, wait_seconds))


_dispatcher_lock = threading.Lock()
_dispatcher: WebhookDispatcher | None = None


def dispatch_notification(notification: WebhookNotification) -> bool:
    config = get_webhook_config()
    if not config.enabled or not config.endpoint:
        return False
    with _dispatcher_lock:
        global _dispatcher
        if _dispatcher is None:
            _dispatcher = WebhookDispatcher()
        dispatcher = _dispatcher
    return dispatcher.enqueue(config, notification)


def shutdown_webhook_dispatcher() -> None:
    with _dispatcher_lock:
        global _dispatcher
        dispatcher, _dispatcher = _dispatcher, None
    if dispatcher is not None:
        dispatcher.shutdown()
