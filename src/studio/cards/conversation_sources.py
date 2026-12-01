"""Frozen readable selections and owned attachment references from one message."""
from __future__ import annotations

from copy import deepcopy
from collections import Counter
from dataclasses import asdict
import re


def attachment_snapshot(item):
    return asdict(item)


def attachment_from_snapshot(value):
    from ..agent.attachment_inputs import PendingAttachment
    data = deepcopy(value)
    data["group_members"] = tuple(attachment_from_snapshot(member) for member in data.get("group_members", ()))
    return PendingAttachment(**data)


def freeze_conversation_selection(session_id, message, block, document, span, references=()):
    start, end = sorted(map(int, span))
    if not 0 <= start < end <= len(document.text):
        raise ValueError("Select some conversation text first")
    # Atomic geometry is the visible-text source of truth, including Markdown
    # code/quotes. It deliberately excludes tool logs and reasoning blocks.
    atoms = tuple((run.start, run.end) for run in document.runs if run.atomic)
    for a, b in atoms:
        if a < end and b > start:
            start, end = min(start, a), max(end, b)
    origin = {"kind": "conversation", "session_id": str(session_id),
              "message_id": str(message.message_id), "role": str(message.role),
              "block_index": message.blocks.index(block), "references": deepcopy(list(references))}
    return {"origin": origin, "text": document.text, "selection": (start, end),
            "token_spans": atoms, "read_only": True}


def references_from_document(document, reference_view):
    if reference_view is None:
        return ()
    tokens = tuple(reference_view.editor.projection.tokens)
    atoms = []
    for run in document.runs:
        pair = (run.start, run.end)
        if run.atomic and pair not in atoms:
            atoms.append(pair)
    if len(tokens) != len(atoms):
        return ()
    result = []
    for token, (start, end) in zip(tokens, atoms):
        item = reference_view.editor._item_for_identity(token.binding_id)
        if item is None:
            continue
        result.append({"start": start, "end": end, "label": document.text[start:end],
                       "binding_id": token.binding_id, "item": attachment_snapshot(item)})
    return tuple(result)


def prepare_conversation_draft(origin, text, *, model_placeholders=False):
    """Validate the complete attachment batch before producing a new draft."""
    from ..agent.composer_references import prepare_transcript_references
    from ..agent.attachment_references import attachment_reference_token
    references = origin.get("reference_contract", ())
    if not references:
        return text, ()
    if any(not item.get("item") for item in references):
        raise ValueError("Resource references can only return to their original input")
    incoming = tuple(attachment_from_snapshot(item["item"]) for item in references)
    pending, _items = prepare_transcript_references((), incoming)
    by_path = {item.path: item for item in pending}
    # The frozen batch was validated together; references keep their real owner.
    from pathlib import Path
    replacements, expected = {}, Counter()
    for reference, item in zip(references, incoming):
        replacement = by_path[str(Path(item.path).expanduser().resolve())]
        token = attachment_reference_token(replacement)
        label = reference["placeholder"] if model_placeholders else reference.get("raw_token") or reference["label"]
        if label in replacements and replacements[label] != token:
            raise ValueError("The result changed a resource reference; revise it before applying")
        replacements[label] = token
        expected[label] += 1
    pattern = re.compile("|".join(re.escape(label) for label in sorted(replacements, key=len, reverse=True)))
    if Counter(pattern.findall(text)) != expected:
        raise ValueError("The result changed a resource reference; revise it before applying")
    if not model_placeholders:
        text = pattern.sub(lambda match: replacements[match.group()], text)
    return text, pending
