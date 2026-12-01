"""HTTP sessions shared by Agent web search and direct fetch."""

from __future__ import annotations

from typing import Callable


SessionFactory = Callable[[], object]


class _NoAuth:
    """Keep Requests from consulting netrc for arbitrary web hosts."""

    def __call__(self, request):
        return request


def default_session_factory():
    from requests.adapters import HTTPAdapter

    from ....network import get_session

    session = get_session()
    # Preserve the shared session's CA-bundle behavior and explicit proxy while
    # preventing arbitrary search/fetch hosts from receiving netrc credentials.
    session.auth = _NoAuth()
    session.cookies.clear()
    # Web tools own fallback and deadlines. Shared six-attempt GET retries can
    # amplify rate limits and make a nominal timeout last several minutes.
    session.mount("http://", HTTPAdapter(max_retries=0))
    session.mount("https://", HTTPAdapter(max_retries=0))
    return session


__all__ = ["SessionFactory", "default_session_factory"]
