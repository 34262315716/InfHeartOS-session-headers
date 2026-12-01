"""Plain prompt fragments with token-safe insertion and conservative undo.

Cards contribute editable text. Resource mentions keep their existing syntax
and ownership; installing or removing a library card never changes a draft.
"""
from __future__ import annotations

from dataclasses import dataclass
import re


_MENTION = re.compile(r"\[\[(?:attachment|asset):[^\]]+\]\]")


@dataclass(frozen=True)
class PromptInsertion:
    before: str
    after: str
    cursor: int
    start: int
    end: int


def insert_fragment(text: str, fragment: str, cursor: int | None = None, *, token_spans=()) -> PromptInsertion:
    """Insert, never replace a user's selection or split a resource reference."""
    text, fragment = str(text), str(fragment).strip()
    if not fragment:
        raise ValueError("A prompt card needs some text")
    cursor = len(text) if cursor is None else max(0, min(int(cursor), len(text)))
    for start, end in (*token_spans, *((m.start(), m.end()) for m in _MENTION.finditer(text))):
        if start < cursor < end:
            cursor = end
    prefix, suffix = text[:cursor], text[cursor:]
    value = (" " if prefix and not prefix[-1].isspace() else "") + fragment
    if suffix and not suffix[0].isspace():
        value += " "
    after = prefix + value + suffix
    return PromptInsertion(text, after, cursor + len(value), cursor, cursor + len(value))


def undo_insertion(current: str, insertion: PromptInsertion) -> str:
    """Never overwrite edits made after a card was inserted."""
    if current != insertion.after:
        raise ValueError("This draft was edited after insertion; use the editor's undo")
    return insertion.before


@dataclass
class PromptTarget:
    key: object
    label: str
    rect: tuple
    read: object
    write: object
    cursor: object
    selection: object
    valid: object
    seen_at: float
    token_spans: object = lambda: ()
    focused: bool = False
    origin: object = None
    selection_range: object = lambda: None
    read_only: bool = False
    references: object = lambda: ()

    def contains(self, position):
        lo, hi = self.rect
        return lo[0] <= position[0] < hi[0] and lo[1] <= position[1] < hi[1]
