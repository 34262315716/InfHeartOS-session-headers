"""Values shared by Agent web search and fetch."""

from __future__ import annotations

from dataclasses import dataclass

WEB_RECENCY_VALUES = ("day", "week", "month", "year")


class WebError(RuntimeError):
    """A user-facing web tool failure with a stable machine-readable code."""

    def __init__(self, message: str, *, code: str = "unavailable") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class SearchRequest:
    query: str
    max_results: int
    recency: str = ""
    allowed_domains: tuple[str, ...] = ()
    blocked_domains: tuple[str, ...] = ()


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str = ""
    published_at: str = ""

    def to_dict(self, source_id: str) -> dict:
        return {
            "source_id": source_id,
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "published_at": self.published_at,
        }


@dataclass(frozen=True)
class FetchPage:
    url: str
    final_url: str
    title: str
    content: str
    content_type: str
    truncated: bool
    content_hash: str
    provider: str = "direct"

    def to_dict(self, source_id: str = "") -> dict:
        result = {
            "url": self.url,
            "final_url": self.final_url,
            "title": self.title,
            "content": self.content,
            "content_type": self.content_type,
            "truncated": self.truncated,
            "content_hash": self.content_hash,
            "provider": self.provider,
        }
        if source_id:
            result["source_id"] = source_id
        return result


__all__ = [
    "FetchPage",
    "SearchRequest",
    "SearchResult",
    "WEB_RECENCY_VALUES",
    "WebError",
]
