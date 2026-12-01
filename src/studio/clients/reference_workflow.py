"""Atomic reference clearing and guards for deferred generation inputs."""
from __future__ import annotations

import re

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Callable, Iterator

from ..core.image_asset import ImageAssetList, ImageAsset
from ..core.media_asset import MEDIA_REF_LABELS, MediaAssetList, MediaAsset
from ..core.prompt_text import remove_atomic_token
from ..assets.bindings import (
    ATOMIC_REFERENCE_TOKEN_RE,
    CANONICAL_REFERENCE_TOKEN_RE,
    remove_prompt_asset_binding_token,
)
from ..assets.models import PromptAssetBinding
from ..agent import project_context

if TYPE_CHECKING:
    from .universal_client import UniversalClient
    from .base import StudioClient


@dataclass(frozen=True)
class ReferenceInputGuard:
    client: StudioClient
    prop: str
    model: str
    epoch: int
    target: ImageAssetList | MediaAssetList
    project_epoch: int

    def valid(self) -> bool:
        return (self.client.__dict__.get("_current_model_name", "") == self.model
                and project_context.snapshot()[0] == self.project_epoch
                and _slot_epoch(self.client, self.prop) == self.epoch
                and self.client.get_value(self.prop) is self.target)


def capture_reference_input(client: StudioClient, prop: str) -> ReferenceInputGuard:
    return ReferenceInputGuard(client, prop, client.__dict__.get("_current_model_name", ""),
                               _slot_epoch(client, prop), client.get_value(prop), project_context.snapshot()[0])


def _slot_epoch(client: StudioClient, prop: str) -> int:
    return client.__dict__.get("_reference_slot_epochs", {}).get(
        (client.__dict__.get("_current_model_name", ""), prop), 0)


def _advance_slots(client: UniversalClient, names: tuple[str, ...]) -> None:
    epochs = client.__dict__.setdefault("_reference_slot_epochs", {})
    for name in names:
        key = client.__dict__.get("_current_model_name", ""), name
        epochs[key] = epochs.get(key, 0) + 1


@contextmanager
def reference_batch(client: UniversalClient) -> Iterator[None]:
    client._reference_batch_depth = client.__dict__.get("_reference_batch_depth", 0) + 1
    try:
        yield
    finally:
        client._reference_batch_depth -= 1
        if not client._reference_batch_depth:
            client.persist_state()


@dataclass
class ReferenceClearUndo:
    model: str
    before_text: str
    after_text: str
    assets: dict[str, ImageAssetList | MediaAssetList]
    bindings: list[PromptAssetBinding]
    after_bindings: list[PromptAssetBinding]
    cleared_states: dict[str, dict]
    epoch: int
    count: int
    project_epoch: int

    def available(self, client: UniversalClient) -> bool:
        return (client.model_name == self.model
                and project_context.snapshot()[0] == self.project_epoch
                and client.__dict__.get("_reference_epoch", 0) == self.epoch
                and client.get_value("prompt") == self.after_text
                and client.get_asset_bindings() == self.after_bindings
                and all(client.get_value(name).snapshot_state() == state
                        for name, state in self.cleared_states.items()))

    def restore(self, client: UniversalClient) -> bool:
        if not self.available(client):
            return False
        client._reference_epoch = self.epoch + 1
        _advance_slots(client, tuple(self.assets))
        with reference_batch(client):
            for name, value in self.assets.items():
                client.set_value(name, deepcopy(value))
            client.set_asset_bindings(deepcopy(self.bindings))
            client.set_value("prompt", self.before_text)
        return True


def reference_slots(client: UniversalClient) -> dict[str, ImageAssetList | MediaAssetList]:
    return {name: client.get_value(name) for name in client.get_properties()
            if client.get_meta(name).get("type") in {"IMAGE_LIST", "MEDIA_LIST"}
            and isinstance(client.get_value(name), (ImageAssetList, MediaAssetList))}


def _reference_key(item: ImageAsset | MediaAsset) -> tuple[str, int]:
    return (str(item.media_type.value), item.type_seq) if isinstance(item, MediaAsset) else ("image", item.seq)


def _reference_tokens(item: ImageAsset | MediaAsset) -> set[str]:
    kind, ordinal = _reference_key(item)
    labels = ("图片", "Picture", "Img") if kind == "image" else MEDIA_REF_LABELS.get(kind, ())
    return {f"[#{label}{ordinal}#]" for label in labels}


_REFERENCE_LABEL_KINDS: dict[str, str] = {
    "图片": "image", "Picture": "image", "Img": "image",
    "音频": "audio", "Aud": "audio", "视频": "video", "Vid": "video",
}
_REFERENCE_LABEL_RE = re.compile(r"^(.*?)(\d+)$")


def _remap_reference_text(text: str, pattern: re.Pattern[str],
                          changes: dict[tuple[str, int], tuple[str, int]]) -> str:
    """Rewrite every reference token in one pass so chained renames never collide."""
    def substitute(match: re.Match[str]) -> str:
        parts = _REFERENCE_LABEL_RE.match(match.group(1))
        if parts is None:
            return match.group(0)
        label, ordinal = parts.group(1), int(parts.group(2))
        kind = _REFERENCE_LABEL_KINDS.get(label)
        target = changes.get((kind, ordinal)) if kind is not None else None
        if target is None:
            return match.group(0)
        start, end = match.span(1)
        whole = match.group(0)
        offset = match.start()
        return whole[:start - offset] + f"{label}{target[1]}" + whole[end - offset:]
    return pattern.sub(substitute, text)


def _no_restore() -> None:
    return None


def renumber_reference_slot(client: UniversalClient, prop: str) -> Callable[[], None]:
    """Number one slot's references by display position and keep prompt tags on the same assets.

    Called after reordering, inserting or deleting references so the visible
    label of the n-th card is always n and request order matches the cards.
    Tags whose old ordinal is also owned by another reference slot are left
    alone: they are ambiguous and may point at that other slot.

    Returns a callback that restores the prompt and bindings; the caller
    restores the list itself from its own ``snapshot_state``.
    """
    assets = client.get_value(prop)
    if not isinstance(assets, (ImageAssetList, MediaAssetList)):
        return _no_restore
    changes = assets.renumber_by_position()
    if not changes:
        return _no_restore
    prompt_before = client.get_value("prompt")
    bindings_before = client.get_asset_bindings()
    other_keys = {_reference_key(item) for name, values in reference_slots(client).items()
                  if name != prop for item in values}
    prompt_changes = {old: new for old, new in changes.items() if old not in other_keys}
    prompt = client.get_value("prompt")
    if isinstance(prompt, str) and prompt_changes:
        remapped = _remap_reference_text(prompt, ATOMIC_REFERENCE_TOKEN_RE, prompt_changes)
        if remapped != prompt:
            client.set_value("prompt", remapped)
    owned = {item.id: item for item in assets}
    bindings = client.get_asset_bindings()
    changed = False
    for binding in bindings:
        if binding.param_name and binding.param_name != prop:
            continue
        refs = [ref for ref in binding.refs if ref.list_asset_id in owned]
        if not refs:
            continue
        for ref in refs:
            item = owned[ref.list_asset_id]
            ref.seq = item.seq
            ref.type_seq = item.type_seq if isinstance(item, MediaAsset) else item.seq
        binding.token_text = _remap_reference_text(binding.token_text, ATOMIC_REFERENCE_TOKEN_RE, changes)
        binding.canonical_text = _remap_reference_text(binding.canonical_text, CANONICAL_REFERENCE_TOKEN_RE, changes)
        changed = True
    if changed:
        client.set_asset_bindings(bindings)

    def restore() -> None:
        if changed:
            client.set_asset_bindings(bindings_before)
        if isinstance(prompt_before, str) and client.get_value("prompt") != prompt_before:
            client.set_value("prompt", prompt_before)
    return restore


def clear_references(client: UniversalClient, names: tuple[str, ...] | None = None) -> ReferenceClearUndo:
    """Clear exactly one displayed module, keeping other reference work alive.

    Legacy ordinal tags can be ambiguous across slots. Retain such a tag when
    a surviving asset still owns the same type/ordinal instead of deleting a
    reference to the untouched module.
    """
    all_slots = reference_slots(client)
    slots = all_slots if names is None else {name: all_slots[name] for name in dict.fromkeys(names) if name in all_slots}
    before = str(client.get_value("prompt") or "")
    after = before
    bindings = client.get_asset_bindings()
    identifiers = {item.id for values in slots.values() for item in values}
    kept_keys = {_reference_key(item) for name, values in all_slots.items() if name not in slots for item in values}
    kept_bindings, removed_bindings = [], []
    for binding in bindings:
        # An explicit parameter name disambiguates historic duplicated asset IDs.
        owns_slot = not binding.param_name or binding.param_name in slots
        refs = [ref for ref in binding.refs if not (owns_slot and ref.list_asset_id in identifiers)]
        if len(refs) == len(binding.refs):
            kept_bindings.append(binding)
        elif refs:
            kept_bindings.append(replace(binding, refs=refs))
        else:
            removed_bindings.append(binding)
    kept_tokens = {binding.token_text for binding in kept_bindings}
    for binding in removed_bindings:
        if binding.token_text not in kept_tokens and not any(
                (str(ref.media_type.value), ref.type_seq or ref.seq) in kept_keys for ref in binding.refs):
            after = remove_prompt_asset_binding_token(after, binding)
    for values in slots.values():
        for item in values:
            if _reference_key(item) not in kept_keys:
                for token in sorted(_reference_tokens(item) - kept_tokens):
                    after = remove_atomic_token(after, token)
    epoch = client.__dict__.get("_reference_epoch", 0) + 1
    client._reference_epoch = epoch
    _advance_slots(client, tuple(slots))
    undo = ReferenceClearUndo(client.model_name, before, after, deepcopy(slots), deepcopy(bindings),
                              deepcopy(kept_bindings), {}, epoch, sum(len(value) for value in slots.values()),
                              project_context.snapshot()[0])
    with reference_batch(client):
        for name, values in slots.items():
            client.set_value(name, type(values)())
        client.set_asset_bindings(kept_bindings)
        client.set_value("prompt", after)
    undo.cleared_states = {name: deepcopy(client.get_value(name).snapshot_state()) for name in slots}
    return undo
