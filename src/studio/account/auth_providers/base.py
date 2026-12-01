"""Login flow contract: how a credential for one backend is obtained and dropped.

``Account`` owns session state; a provider only drives the interactive part
(open the browser, poll for approval, hand the key back), so the account can
be tested against a fake flow and a future login method slots in unchanged.
"""

from __future__ import annotations

from typing import Protocol


class AuthProvider(Protocol):
    """One way of signing in against one backend."""

    @property
    def name(self) -> str:
        """Backend this provider authenticates against."""

    def is_available(self) -> bool:
        """Whether the flow can be started in this build (protocol implemented, flag on)."""

    def begin_login(self) -> None:
        """Start the interactive login and return; completion is reported through account state.

        The Tripo flow exposes its progress as ``TripoWebLogin.flow``, which
        ``Account.waiting_for_login`` reads.
        """

    def revoke(self) -> None:
        """Drop the credential this provider obtained."""
