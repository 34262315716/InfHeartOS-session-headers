from __future__ import annotations

import re

from .models import AssetLibrarySnapshot, ManagedAsset, PromptAssetBinding
from ..core.prompt_text import (
    prompt_token_needs_leading_separator,
    prompt_token_needs_separator,
    remove_atomic_token,
)


# Reference markers are generated from the supported media labels. Keeping the
# label set closed prevents ordinary text such as ``[#ISO9001#]`` from being
# silently converted into a provider reference.
_REFERENCE_LABEL_PATTERN = r"(?:\u56fe\u7247|Picture|Img|\u97f3\u9891|Aud|\u89c6\u9891|Vid)"
ATOMIC_REFERENCE_TOKEN_RE = re.compile(rf"\[#({_REFERENCE_LABEL_PATTERN}\d+)#\]")
CANONICAL_REFERENCE_TOKEN_RE = re.compile(rf"\[({_REFERENCE_LABEL_PATTERN}\d+)\]")
_NOTE_REFERENCE_SUFFIX_RE = re.compile(r" \(reference (\[[^\[\]\r\n]+?\d+\])\)$", re.MULTILINE)


def binding_token_matches_source_kind(source_kind: str, token: str) -> bool:
    return source_kind == "asset" and is_atomic_prompt_token(token)


def build_atomic_reference_token(canonical_text: str) -> str:
    match = re.fullmatch(r"\[([^\[\]\r\n]+?\d+)\]", canonical_text)
    return f"[#{match.group(1)}#]" if match is not None else canonical_text


def atomic_reference_label(token: str) -> str | None:
    match = ATOMIC_REFERENCE_TOKEN_RE.fullmatch(token)
    return match.group(1) if match is not None else None


def expand_atomic_reference_tokens(
    prompt: str,
    allowed_tokens: set[str] | None = None,
) -> str:
    for match in reversed(tuple(ATOMIC_REFERENCE_TOKEN_RE.finditer(prompt))):
        if allowed_tokens is not None and match.group(0) not in allowed_tokens:
            continue
        replacement = f"[{match.group(1)}]"
        if prompt_token_needs_leading_separator(prompt[:match.start()]):
            replacement = " " + replacement
        if prompt_token_needs_separator(prompt[match.end():]):
            replacement += " "
        prompt = prompt[:match.start()] + replacement + prompt[match.end():]
    return prompt


def is_atomic_prompt_token(token: str) -> bool:
    return atomic_reference_label(token) is not None


def bindings_from_dicts(items: list[dict]) -> list[PromptAssetBinding]:
    return [PromptAssetBinding.from_dict(item) for item in items if isinstance(item, dict)]


def binding_token_spans(prompt: str, token: str):
    if not is_atomic_prompt_token(token):
        return ()
    return tuple((match.start(), match.end()) for match in re.finditer(re.escape(token), prompt))


def prompt_has_binding_token(prompt: str, token: str) -> bool:
    return bool(binding_token_spans(prompt, token))


def prompt_has_asset_binding(prompt: str, binding: PromptAssetBinding) -> bool:
    return (
        binding_token_matches_source_kind(binding.source_kind, binding.token_text)
        and prompt_has_binding_token(prompt, binding.token_text)
    )


def prompt_has_atomic_reference(prompt: str, canonical_text: str) -> bool:
    token = build_atomic_reference_token(canonical_text)
    return token != canonical_text and prompt_has_binding_token(prompt, token)


def asset_binding_for_list_asset(bindings, list_asset_id: str) -> PromptAssetBinding | None:
    """Return the newest valid library binding that owns a prompt-list item."""
    if not list_asset_id:
        return None
    matches = [
        binding
        for binding in bindings
        if binding_token_matches_source_kind(binding.source_kind, binding.token_text)
        and any(
            ref.list_asset_id == list_asset_id
            for ref in binding.refs
        )
    ]
    return max(
        matches,
        key=lambda binding: (float(binding.created_at), binding.id),
        default=None,
    )


def managed_asset_for_list_asset(snapshot: AssetLibrarySnapshot | None, bindings, list_asset_id: str) -> ManagedAsset | None:
    if snapshot is None or not list_asset_id:
        return None
    matches = [
        (binding.created_at, ref.asset_id)
        for binding in bindings
        if binding_token_matches_source_kind(binding.source_kind, binding.token_text)
        for ref in binding.refs
        if ref.list_asset_id == list_asset_id and ref.asset_id
    ]
    if not matches:
        return None
    asset = snapshot.assets.get(max(matches)[1])
    return asset


def remove_binding_token(prompt: str, token: str) -> str:
    return remove_atomic_token(prompt, token) if is_atomic_prompt_token(token) else prompt


def remove_prompt_asset_binding_token(prompt: str, binding: PromptAssetBinding) -> str:
    return (
        remove_binding_token(prompt, binding.token_text)
        if binding_token_matches_source_kind(binding.source_kind, binding.token_text)
        else prompt
    )


def _note_lines(prompt: str, bindings: list[PromptAssetBinding], snapshot: AssetLibrarySnapshot | None, *, accept_canonical: bool) -> list[str]:
    if snapshot is None:
        return []
    ordered = []
    for binding in bindings:
        if not binding_token_matches_source_kind(binding.source_kind, binding.token_text):
            continue
        spans = binding_token_spans(prompt, binding.token_text)
        if spans:
            ordered.append((spans[0][0], binding))
        elif accept_canonical and binding.canonical_text and binding.canonical_text in prompt:
            ordered.append((prompt.index(binding.canonical_text), binding))
    notes, seen = [], set()
    for _position, binding in sorted(
        ordered,
        key=lambda item: (
            item[0],
            float(getattr(item[1], "created_at", 0.0)),
            str(getattr(item[1], "id", "")),
        ),
    ):
        labels = [match.group(0) for match in CANONICAL_REFERENCE_TOKEN_RE.finditer(binding.canonical_text)]
        for ref, label in zip(binding.refs, labels):
            asset = snapshot.assets.get(ref.asset_id)
            note = asset.note.strip() if asset is not None else ""
            if note and label not in seen:
                notes.append(f"{note} (reference {label})")
                seen.add(label)
    return notes


def inject_resolved_prompt_asset_notes(prompt: str, bindings: list[dict] | list[PromptAssetBinding], snapshot: AssetLibrarySnapshot | None = None) -> str:
    resolved = [
        item if isinstance(item, PromptAssetBinding) else PromptAssetBinding.from_dict(item)
        for item in bindings
        if isinstance(item, (dict, PromptAssetBinding))
    ]
    notes = _note_lines(prompt, resolved, snapshot, accept_canonical=True)
    existing = {match.group(1) for match in _NOTE_REFERENCE_SUFFIX_RE.finditer(prompt)}
    missing = [note for note in notes if _NOTE_REFERENCE_SUFFIX_RE.search(note).group(1) not in existing]
    return "\n".join((*missing, prompt)) if missing else prompt


def expand_prompt_asset_bindings(
    prompt: str,
    bindings: list[dict] | list[PromptAssetBinding],
    snapshot: AssetLibrarySnapshot | None = None,
    *,
    reference_tokens: set[str] | None = None,
) -> str:
    resolved = [
        item if isinstance(item, PromptAssetBinding) else PromptAssetBinding.from_dict(item)
        for item in bindings
        if isinstance(item, (dict, PromptAssetBinding))
    ]
    allowed_tokens = None if reference_tokens is None else set(reference_tokens)
    if allowed_tokens is not None:
        allowed_tokens.update(
            binding.token_text
            for binding in resolved
            if binding_token_matches_source_kind(
                binding.source_kind,
                binding.token_text,
            )
        )
    notes = _note_lines(prompt, resolved, snapshot, accept_canonical=False)
    expanded = expand_atomic_reference_tokens(prompt, allowed_tokens)
    return "\n".join((*notes, expanded)) if notes else expanded
