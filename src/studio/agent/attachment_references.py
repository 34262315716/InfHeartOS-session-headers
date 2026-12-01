"""Stable composer references, independent of display order and file paths.

Only references to the current pending attachment set can be submitted. At send
time, user-visible labels and model-visible session handles are snapshotted
separately; neither display renames nor later transcript replay can retarget one.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re

from .attachment_inputs import CapturePlaceholder, attachment_input


ATTACHMENT_REFERENCE_PATTERN = re.compile(r"\[\[attachment:([^\]\r\n]*)\]\]")
_REFERENCE_ID_PATTERN = re.compile(r"(?:[0-9a-f]{32}|att_[0-9a-f]{24})\Z")
_TOKEN_SEPARATOR_PUNCTUATION = ".,!?;:，。！？；：)]}>"
_TOKEN_PREFIX_PUNCTUATION = "([{<“‘「『（【《〈〔"


def _token_removal_edit(prompt: str, start: int, end: int) -> tuple[int, int, str]:
    """Match prompt editor spacing when removing an attachment token."""
    start = max(0, min(start, len(prompt)))
    end = max(start, min(end, len(prompt)))
    left_space = start > 0 and prompt[start - 1] == " "
    right_space = end < len(prompt) and prompt[end] == " "
    if right_space and (start == 0 or left_space):
        end += 1
    elif left_space and (
        end == len(prompt)
        or (end < len(prompt) and prompt[end] in _TOKEN_SEPARATOR_PUNCTUATION)
    ):
        start -= 1
    prefix, suffix = prompt[:start], prompt[end:]
    replacement = ""
    if (prefix and not prefix[-1].isspace() and prefix[-1] not in _TOKEN_PREFIX_PUNCTUATION
            and suffix and not suffix[0].isspace() and suffix[0] not in _TOKEN_SEPARATOR_PUNCTUATION):
        replacement = " "
    return start, end, replacement


class AttachmentReferenceError(ValueError):
    """A composer reference no longer names a current attachment."""


@dataclass(frozen=True)
class PreparedAttachmentReferences:
    display_text: str
    model_text: str
    reference_text: str = ""


def ensure_pending_attachment_id(value):
    """Normalize once on insertion; existing PendingAttachment IDs are retained."""
    return attachment_input(value)


def attachment_reference_token(item_or_id) -> str:
    identity = str(getattr(item_or_id, "id", item_or_id))
    if not _REFERENCE_ID_PATTERN.fullmatch(identity):
        raise AttachmentReferenceError("Invalid attachment reference identity")
    return f"[[attachment:{identity}]]"


def attachment_reference_label(value, index: int = 1, *, translate=None) -> str:
    item = attachment_input(value)
    if item.local_reference:
        label = item.local_reference.get("label", "").strip().lstrip("@")
        if label:
            return "@" + label
        kind = {"surface": "Surface", "material": "Material"}.get(item.local_reference.get("kind"), "Local")
        return f"@{translate(kind) if translate else kind}{index}"
    media_kind = item.media_kind
    kind = "Resource group" if media_kind == "group" else media_kind.capitalize()
    if translate is not None:
        kind = translate(kind)
    return f"@{kind}{index}"


def local_reference_automatic_label(reference: dict, base: str, occupied: set[str],
                                    counters: dict[str, int]) -> dict:
    """Allocate a short session label without recycling removed reference numbers."""
    if reference.get("label_origin") == "manual" or (reference.get("label") and reference.get("label_origin") != "auto"):
        return {}
    clean = " ".join(base.split()).lstrip("@").strip()[:17]
    if not clean:
        return {}
    key = clean.casefold()
    previous = reference.get("label_index", 0)
    if (reference.get("label_base", "").casefold() == key and type(previous) is int
            and 0 < previous <= 1000000):
        label = clean + str(previous)
        if label.casefold() not in occupied:
            counters[key] = max(counters.get(key, 0), previous)
            return dict(label=label, label_origin="auto", label_base=clean, label_index=previous)
    index = counters.get(key, 0) + 1
    while index <= 1000000 and (clean + str(index)).casefold() in occupied:
        index += 1
    if index > 1000000:
        return {}
    counters[key] = index
    return dict(label=clean + str(index), label_origin="auto", label_base=clean, label_index=index)


def _reference_entries(values, display_labels: dict[str, str] | None = None):
    entries, counts = {}, {}
    for value in values:
        item = attachment_input(value)
        kind = item.local_reference.get("kind") or item.media_kind
        if kind in {"point", "region"}:
            kind = "local"
        counts[kind] = counts.get(kind, 0) + 1
        label = attachment_reference_label(item, counts[kind])
        for identity in (item.id, *item.reference_aliases):
            if identity in entries and entries[identity][0] != item and (
                    isinstance(item, CapturePlaceholder) or isinstance(entries[identity][0], CapturePlaceholder)
                    or entries[identity][0].path != item.path):
                raise AttachmentReferenceError("Attachment reference identity is ambiguous")
            submitted_label = (display_labels or {}).get(identity)
            entries[identity] = item, submitted_label if isinstance(submitted_label, str) and submitted_label else label
    return entries


@lru_cache(maxsize=128)
def _missing_reference_ids(text: str, identities: frozenset[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        match.group(1) for match in ATTACHMENT_REFERENCE_PATTERN.finditer(text)
        if not _REFERENCE_ID_PATTERN.fullmatch(match.group(1)) or match.group(1) not in identities
    ))


def missing_attachment_reference_ids(text: str, values) -> tuple[str, ...]:
    # Presence depends only on identity, never media classification, labels or
    # recognition animation. Preserve ambiguity validation without resolving files.
    entries = {}
    for value in values:
        item = attachment_input(value)
        for identity in (item.id, *item.reference_aliases):
            previous = entries.get(identity)
            if previous is not None and previous is not item and (
                    isinstance(item, CapturePlaceholder) or isinstance(previous, CapturePlaceholder)
                    or previous.path != item.path):
                raise AttachmentReferenceError("Attachment reference identity is ambiguous")
            entries[identity] = item
    return _missing_reference_ids(str(text), frozenset(entries))


def remove_attachment_references(text: str, values) -> str:
    """Remove every stable reference owned by the supplied attachments.

    References are removed as atomic tokens and adjacent whitespace is kept
    consistent with the image-generation prompt editor.  Both the canonical
    ID and any aliases are accepted so a merged/duplicated pending attachment
    cannot leave an orphaned mention behind.
    """
    identities = {
        identity
        for value in values
        for identity in (
            attachment_input(value).id,
            *attachment_input(value).reference_aliases,
        )
        if identity
    }
    if not identities:
        return str(text)
    source = str(text)
    matches = [
        match for match in ATTACHMENT_REFERENCE_PATTERN.finditer(source)
        if match.group(1) in identities
    ]
    for match in reversed(matches):
        start, end, replacement = _token_removal_edit(source, match.start(), match.end())
        source = source[:start] + replacement + source[end:]
    return source


def render_attachment_references(text: str, values, *, display_labels: dict[str, str] | None = None) -> str:
    """Render without retargeting removed references to a newly numbered item."""
    entries = _reference_entries(values, display_labels)
    return ATTACHMENT_REFERENCE_PATTERN.sub(
        lambda match: entries[match.group(1)][1] if match.group(1) in entries else "@Unavailable attachment",
        str(text),
    )


def prepare_attachment_references(
    text: str, values, attachment_ids: dict[str, str] | None = None,
    *, display_labels: dict[str, str] | None = None,
) -> PreparedAttachmentReferences:
    """Preflight with no IDs, then bind to registered IDs after atomic registration."""
    items = tuple(values)
    missing = missing_attachment_reference_ids(text, items)
    if missing:
        raise AttachmentReferenceError("Attachment reference is unavailable: " + ", ".join(missing))
    entries = _reference_entries(items, display_labels)

    def model_reference(match):
        item, label = entries[match.group(1)]
        if attachment_ids is None:
            return label
        attachment_id = attachment_ids.get(item.path, "")
        if not _REFERENCE_ID_PATTERN.fullmatch(attachment_id) or not attachment_id.startswith("att_"):
            raise AttachmentReferenceError("Attachment reference has no registered file")
        return f"{label} (attachment://{attachment_id})"

    return PreparedAttachmentReferences(
        display_text=render_attachment_references(text, items, display_labels=display_labels),
        model_text=ATTACHMENT_REFERENCE_PATTERN.sub(model_reference, str(text)),
        reference_text=ATTACHMENT_REFERENCE_PATTERN.sub(
            lambda match: attachment_reference_token(attachment_ids[entries[match.group(1)][0].path]),
            str(text),
        ) if attachment_ids is not None else str(text),
    )
