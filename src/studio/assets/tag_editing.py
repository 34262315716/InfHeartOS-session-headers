"""Explicit tag deltas on the existing asset-store transaction and undo journal."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import TYPE_CHECKING

from .models import AssetLibrarySnapshot

if TYPE_CHECKING:
    from .store import AssetLibraryStore


@dataclass(frozen=True)
class TagEditReceipt:
    asset_id: str
    before: tuple[str, ...]
    after: tuple[str, ...]


def clean_tag(value: str) -> str:
    value = value.strip()
    if not value or len(value) > 64 or any(char in value for char in ",，\n\r\x00"):
        raise ValueError("Invalid tag name")
    return value


def edit_tags(store: AssetLibraryStore, asset_ids: tuple[str, ...], changes: dict[str, bool]) -> tuple[TagEditReceipt, ...]:
    changes = {clean_tag(tag): enabled for tag, enabled in changes.items()}

    def mutate(snapshot: AssetLibrarySnapshot) -> tuple[TagEditReceipt, ...]:
        assets = [snapshot.assets[key] for key in dict.fromkeys(asset_ids)]
        if any(asset.hidden for asset in assets):
            raise ValueError("The asset changed; review tags again")
        receipts = []
        for asset in assets:
            before = tuple(asset.tags)
            for tag, enabled in changes.items():
                if enabled and not any(old.casefold() == tag.casefold() for old in asset.tags):
                    asset.tags.append(tag)
                elif not enabled:
                    asset.tags = [old for old in asset.tags if old.casefold() != tag.casefold()]
            if tuple(asset.tags) != before:
                asset.updated_at = time.time()
                receipts.append(TagEditReceipt(asset.id, before, tuple(asset.tags)))
        return tuple(receipts)
    return store.transaction(mutate)[1]


def rename_tag(store: AssetLibraryStore, old: str, new: str, *, merge: bool = False) -> tuple[TagEditReceipt, ...]:
    old, new = clean_tag(old), clean_tag(new)

    def mutate(snapshot: AssetLibrarySnapshot) -> tuple[TagEditReceipt, ...]:
        if not merge and old.casefold() != new.casefold() and any(
                tag.casefold() == new.casefold() for asset in snapshot.assets.values() for tag in asset.tags):
            raise ValueError("Tag already exists; use merge")
        receipts = []
        for asset in snapshot.assets.values():
            before = tuple(asset.tags)
            if not any(tag.casefold() == old.casefold() for tag in before):
                continue
            values, seen = [], set()
            for tag in before:
                value = new if tag.casefold() == old.casefold() else tag
                if value.casefold() not in seen:
                    values.append(value)
                    seen.add(value.casefold())
            asset.tags = values
            asset.updated_at = time.time()
            receipts.append(TagEditReceipt(asset.id, before, tuple(values)))
        return tuple(receipts)
    return store.transaction(mutate)[1]


def undo_tag_edit(store: AssetLibraryStore, receipts: tuple[TagEditReceipt, ...]) -> tuple[str, ...]:
    def mutate(snapshot: AssetLibrarySnapshot) -> tuple[str, ...]:
        skipped = []
        for receipt in receipts:
            asset = snapshot.assets.get(receipt.asset_id)
            if asset is None or tuple(asset.tags) != receipt.after:
                skipped.append(receipt.asset_id)
                continue
            asset.tags = list(receipt.before)
            asset.updated_at = time.time()
        return tuple(skipped)
    return store.transaction(mutate)[1]
