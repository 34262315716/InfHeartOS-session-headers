"""Tripo sign-in through the DCC adapter's device authorization (doc §4.05).

One worker thread drives the whole flow so the UI thread never blocks on the
network: request a device code, put the user code on the clipboard, open the
verification page in the browser, poll ``/cli/device/token`` at the interval
the adapter asked for, and on approval confirm the new key against
``/balance``, which also yields the wallet. Nothing is bound: the key alone
identifies the user.
The thread only touches plain account fields and the owner-only account file;
the UI reads :attr:`flow` each frame.

Availability follows the embedded application credentials: a region /
environment Tripo has not issued credentials for reports the login as
unavailable instead of failing mid-flow.
"""

from __future__ import annotations

import threading
import time
import webbrowser
from collections.abc import Callable
from concurrent.futures import Future
from typing import TYPE_CHECKING

from ..backend_names import TRIPO_BACKEND
from ..tripo_dcc import (
    TripoDccClient,
    adapter_base_url,
    app_credentials_for,
    developers_url,
)
from ..tripo_dcc.device_auth import (
    STATE_APPROVED,
    STATE_DENIED,
    STATE_EXPIRED,
    STATE_WAITING,
    DeviceAuthFlow,
)
from ....logger import logger

if TYPE_CHECKING:
    from ..core import Account

# Becomes the API key's name on the Tripo side; letters, digits and spaces only
# (staging rejects punctuation such as parentheses with 1004 "invalid key name").
CLIENT_NAME = "InfHeartOS Blender"
NOT_AVAILABLE_MESSAGE = "Tripo sign-in is not available for this region yet"
DENIED_MESSAGE = "Tripo authorization was denied in the browser"
EXPIRED_MESSAGE = "Tripo authorization expired before it was approved; start again"
CANCELLED_MESSAGE = "Tripo authorization was cancelled"
CODE_COPIED_MESSAGE = "Tripo verification code copied to the clipboard"

ClientFactory = Callable[[str, str], "TripoDccClient | None"]
ThreadFactory = Callable[..., threading.Thread]
Clock = Callable[[], float]
UrlOpener = Callable[[str], object]
# Called from the login worker as well as the UI thread.
TextCopier = Callable[[str], Future[bool] | bool | None]
LocaleGetter = Callable[[], str]
ChangeCallback = Callable[[], None]


def _default_locale() -> str:
    return "en_US"


def localized_verification_url(url: str, locale: str) -> str:
    """Use Tripo's Chinese authorization page for Chinese interfaces."""
    language = "zh" if locale.casefold().startswith("zh") else "en"
    if "/en/cli-auth" in url:
        return url.replace("/en/cli-auth", f"/{language}/cli-auth", 1)
    if "/zh/cli-auth" in url:
        return url.replace("/zh/cli-auth", f"/{language}/cli-auth", 1)
    return url


def default_client(region: str, env: str) -> TripoDccClient | None:
    """Adapter client for ``(region, env)``; ``None`` while Tripo has not issued app credentials."""
    app = app_credentials_for(region, env)
    if app is None:
        return None
    return TripoDccClient(adapter_base_url(region, env), app)


class TripoWebLogin:
    """Obtains and stores the user's Tripo API key through device authorization."""

    name = TRIPO_BACKEND

    def __init__(
        self,
        account: "Account",
        *,
        client_factory: ClientFactory = default_client,
        thread_factory: ThreadFactory = threading.Thread,
        clock: Clock = time.time,
        open_url: UrlOpener = webbrowser.open,
        copy_text: TextCopier | None = None,
        locale_getter: LocaleGetter = _default_locale,
        on_change: ChangeCallback | None = None,
    ) -> None:
        self.account = account
        self.flow = DeviceAuthFlow()
        self._client_factory = client_factory
        self._thread_factory = thread_factory
        self._clock = clock
        self._open_url = open_url
        self._copy_text = copy_text
        self._locale_getter = locale_getter
        self._on_change = on_change
        self._cancel = threading.Event()
        self._lock = threading.Lock()
        self._copy_serial = 0
        self._copied_code = ""
        self._revision = 0

    def _current(self) -> bool:
        return not self._cancel.is_set() and self.account._session_revision == self._revision

    @property
    def code_copied(self) -> bool:
        """The current pending code was successfully written, not merely queued."""
        return self.flow.state == STATE_WAITING and bool(self._copied_code) and self._copied_code == self.flow.user_code

    # AuthProvider protocol -------------------------------------------------
    def _notify_changed(self) -> None:
        if self._on_change is not None:
            try:
                self._on_change()
            except Exception as exc:
                logger.warning("[TripoDCC] could not refresh login UI: %s", exc)

    def is_available(self) -> bool:
        return app_credentials_for(self.account.tripo_region, self.account.tripo_env) is not None

    def begin_login(self) -> None:
        """Start (or ignore, while one is running) a device authorization."""
        with self._lock:
            if self.flow.active:
                return
            if not self.is_available():
                self.account.push_error(NOT_AVAILABLE_MESSAGE)
                return
            self.flow.start()
            self._copy_serial += 1
            self._copied_code = ""
            self._cancel.clear()
            self._revision = self.account._session_revision
            region, env = self.account.tripo_region, self.account.tripo_env
            locale = self._locale_getter()
        self._notify_changed()
        self._thread_factory(target=self._run, args=(region, env, locale), daemon=True).start()

    def cancel(self) -> None:
        """Stop polling; the browser page, if approved later, simply goes unused."""
        self._cancel.set()

    def revoke(self) -> None:
        self.cancel()
        self.account.sign_out_tripo()

    def clear_outcome(self) -> None:
        """Drop a finished flow so its approval / failure no longer describes the account.

        A running flow keeps its state: the worker records the cancellation itself.
        """
        with self._lock:
            if not self.flow.active:
                self.flow.reset()
        self._notify_changed()

    def open_verification_page(self) -> bool:
        """Re-open the browser page of the running authorization; ``False`` when none is pending."""
        url = self.flow.verification_url if self.flow.state == STATE_WAITING else ""
        url = localized_verification_url(url, self._locale_getter())
        return bool(url) and self._open(url)

    def copy_user_code(self) -> bool:
        """Copy the pending authorization's user code again; ``False`` when none is pending."""
        code = self.flow.user_code if self.flow.state == STATE_WAITING else ""
        return bool(code) and self._copy(code)

    def open_developers_site(self) -> bool:
        """Open the Tripo developers site of the configured region (top-ups, key management)."""
        return self._open(self.developers_site())

    def open_recharge_page(self) -> bool:
        """Open billing directly in the current interface language and Tripo environment."""
        language = "zh" if self._locale_getter().casefold().startswith("zh") else "en"
        # The overseas site has no recharge sub-page; its top-up lives on the billing page itself.
        page = "billing" if self.account.tripo_region == "ov" else "billing/recharge"
        return self._open(f"{self.developers_site()}/{language}/{page}")

    def developers_site(self) -> str:
        return developers_url(self.account.tripo_region, self.account.tripo_env)

    def _open(self, url: str) -> bool:
        try:
            self._open_url(url)
        except Exception as exc:  # no browser; the card still shows the code / link
            logger.warning("[TripoDCC] could not open the browser: %s", exc)
            return False
        return True

    def _copy(self, text: str) -> bool:
        if self._copy_text is None:
            return False
        with self._lock:
            self._copy_serial += 1
            serial = self._copy_serial
            self._copied_code = ""

        def finish(copied: bool) -> None:
            with self._lock:
                if serial != self._copy_serial or self._cancel.is_set() or self.flow.state != STATE_WAITING:
                    return
                if copied:
                    self._copied_code = text
                    self.account.push_notification("success", CODE_COPIED_MESSAGE)
            self._notify_changed()

        def finish_pending(result: Future[bool]) -> None:
            try:
                copied = result.result()
            except Exception as exc:
                logger.warning("[TripoDCC] could not copy the user code: %s", exc)
                return
            finish(copied)

        try:
            result = self._copy_text(text)
        except Exception as exc:  # no clipboard; the card still shows the code
            logger.warning("[TripoDCC] could not copy the user code: %s", exc)
            return False
        if isinstance(result, Future):
            result.add_done_callback(finish_pending)
            return self.code_copied if result.done() else True
        finish(result is not False)
        return result is not False

    # Worker ------------------------------------------------------------------
    def _run(self, region: str, env: str, locale: str) -> None:
        flow = self.flow
        client = self._client_factory(region, env)
        if client is None:
            flow.fail(NOT_AVAILABLE_MESSAGE)
            self.account.push_error(NOT_AVAILABLE_MESSAGE)
            self._notify_changed()
            return
        request_started = time.monotonic()
        try:
            code = client.device_code(CLIENT_NAME)
        except Exception as exc:  # network / adapter refusal
            logger.warning("[TripoDCC] device code request failed: %s", exc)
            if not self._current():
                flow.cancel()
                self._notify_changed()
                return
            flow.fail(str(exc))
            self.account.push_error(exc)
            self._notify_changed()
            return
        if not self._current():
            flow.cancel()
            self._notify_changed()
            return
        flow.begin(code, self._clock())
        self._notify_changed()
        logger.info("[TripoDCC] device authorization started user_code=%s request_ms=%.0f",
                    code.user_code, (time.monotonic() - request_started) * 1000)
        # Main-thread clipboard completion publishes success after the write.
        self._copy(code.user_code)
        try:
            self._open_url(localized_verification_url(code.verification_url_complete, locale))
        except Exception as exc:  # no browser; the UI still shows the code and link
            logger.warning("[TripoDCC] could not open the browser: %s", exc)

        while flow.state == STATE_WAITING:
            wait = max(0.0, flow.next_poll_at - self._clock())
            if self._cancel.wait(wait):
                flow.cancel()
                self._notify_changed()
                return
            try:
                result = client.device_token(code.device_code)
            except Exception as exc:
                logger.warning("[TripoDCC] device token poll failed: %s", exc)
                if not self._current():
                    flow.cancel()
                    self._notify_changed()
                    return
                flow.fail(str(exc))
                self.account.push_error(exc)
                self._notify_changed()
                return
            if not self._current():
                flow.cancel()
                self._notify_changed()
                return
            previous_state = flow.state
            flow.apply(result, self._clock())
            if flow.state != previous_state:
                self._notify_changed()

        if flow.state == STATE_APPROVED:
            self._complete(client, region, env)
        elif flow.state == STATE_DENIED:
            self.account.push_error(DENIED_MESSAGE)
        elif flow.state == STATE_EXPIRED:
            self.account.push_error(EXPIRED_MESSAGE)

    def _complete(self, client: TripoDccClient, region: str, env: str) -> None:
        flow = self.flow
        api_key, key_name = flow.api_key, flow.key_name
        flow.api_key = ""  # the durable copy lives in the account store only
        try:
            balance = client.balance(api_key)
        except Exception as exc:
            logger.warning("[TripoDCC] wallet check failed after approval: %s", exc)
            if not self._current():
                return
            flow.fail(str(exc))
            self.account.push_error(exc)
            self._notify_changed()
            return
        if not self._current():
            return
        self.account.apply_tripo_login(
            api_key=api_key,
            key_name=key_name,
            balance=balance,
            region=region,
            env=env,
            request_revision=self._revision,
        )
        self._notify_changed()
        logger.info(
            "[TripoDCC] signed in client_id=%s user_id=%s available=%s",
            balance.client_id,
            balance.user_id,
            balance.available_credits,
        )


__all__ = [
    "CANCELLED_MESSAGE",
    "CLIENT_NAME",
    "CODE_COPIED_MESSAGE",
    "DENIED_MESSAGE",
    "EXPIRED_MESSAGE",
    "NOT_AVAILABLE_MESSAGE",
    "TripoWebLogin",
    "default_client",
    "localized_verification_url",
]
