"""Agent web search through the add-on backend, direct fetch, and safety boundaries."""

from .models import (
    FetchPage,
    SearchRequest,
    SearchResult,
    WebError,
)
from .official_search import SearchAccount, set_search_account
from .service import WebService

__all__ = [
    "FetchPage",
    "SearchAccount",
    "SearchRequest",
    "SearchResult",
    "WebError",
    "WebService",
    "set_search_account",
]
