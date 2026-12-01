"""Extract asset-link candidates without filesystem, Blender or UI access.

The presentation layer resolves destinations and decides whether they describe
available media.  Keeping this pass semantic avoids treating example paths in
code blocks as real outputs or duplicating a wrapped link's individual areas.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable, Iterator

from . import parser as md


@dataclass(frozen=True, slots=True)
class MarkdownLink:
    label: str
    url: str


def _span_lists(blocks: Iterable[md.Block]) -> Iterator[list[md.Span]]:
    for block in blocks:
        if isinstance(block, (md.Paragraph, md.Heading)):
            yield block.spans
        elif isinstance(block, md.Quote):
            yield from _span_lists(block.children)
        elif isinstance(block, md.ListBlock):
            for item in block.items:
                yield item.spans
                yield from _span_lists(item.children)
        elif isinstance(block, md.Table):
            yield from block.header
            for row in block.rows:
                yield from row


def extract_markdown_links(text: str) -> tuple[MarkdownLink, ...]:
    """Return first-occurrence links in reading order, with their full labels.

    URLs are intentionally kept unchanged: two distinct URLs may have different
    meanings even when only their case differs.  File identity normalization
    and deduplication against registered attachments belong to the caller.
    """
    result: list[MarkdownLink] = []
    seen: set[str] = set()
    for spans in _span_lists(md.parse_markdown(text)):
        url = ""
        label: list[str] = []

        def flush() -> None:
            if url and url not in seen:
                result.append(MarkdownLink("".join(label), url))
                seen.add(url)

        for span in spans:
            target = span.url if span.flags & md.LINK else ""
            if target != url:
                flush()
                url, label = target, []
            if target:
                label.append(span.text)
        flush()
    return tuple(result)
