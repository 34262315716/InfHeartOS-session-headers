"""Category and folder helpers for the shared managed-asset library.

The library groups assets into one flat set of "collections": five preset
categories that always exist and cannot be renamed or deleted, plus custom
user folders stored in the manifest. ``ManagedAsset.category`` holds a preset
key, a custom collection id, or an empty string for uncategorized assets.
Unknown category values (for example a folder deleted by another process)
are treated as uncategorized without rewriting the stored value.
"""

from __future__ import annotations

from .models import AssetCollection, AssetLibrarySnapshot, ManagedAsset


# Preset category keys stored in ``ManagedAsset.category``. Labels are the
# English translation keys rendered through the Studio message context.
PRESET_CATEGORY_LABELS: dict[str, str] = {
    "character": "Character",
    "scene": "Scene",
    "prop": "Prop",
    "style": "Style",
    "other": "Other",
}
PRESET_CATEGORY_KEYS: tuple[str, ...] = tuple(PRESET_CATEGORY_LABELS)

# Filter-only sentinels used by the UI; they are never stored on an asset.
CATEGORY_FILTER_ALL = "all"
CATEGORY_FILTER_UNCATEGORIZED = "uncategorized"
UNCATEGORIZED_LABEL = "Uncategorized"


def normalize_asset_category(
    snapshot: AssetLibrarySnapshot,
    category: str,
) -> str:
    """Map a stored category to a currently valid one; unknown -> uncategorized."""
    if category in PRESET_CATEGORY_LABELS or category in snapshot.collections:
        return category
    return ""


def asset_matches_category_filter(
    snapshot: AssetLibrarySnapshot,
    asset: ManagedAsset,
    category_filter: str,
) -> bool:
    if category_filter == CATEGORY_FILTER_ALL:
        return True
    memberships = asset_collection_ids(snapshot, asset)
    if category_filter == CATEGORY_FILTER_UNCATEGORIZED:
        return not memberships
    descendants = collection_descendants(snapshot, category_filter)
    return bool(memberships.intersection(descendants | {category_filter}))


def asset_collection_ids(snapshot: AssetLibrarySnapshot, asset: ManagedAsset) -> set[str]:
    return {value for value in (asset.category, *asset.collection_ids)
            if normalize_asset_category(snapshot, value)}


def collection_descendants(snapshot: AssetLibrarySnapshot, parent_id: str) -> set[str]:
    children: dict[str, list[str]] = {}
    for folder in snapshot.collections.values():
        children.setdefault(folder.parent_id, []).append(folder.id)
    result: set[str] = set()
    pending = list(children.get(parent_id, ()))
    while pending:
        child = pending.pop()
        if child == parent_id or child in result:
            continue
        result.add(child)
        pending.extend(children.get(child, ()))
    return result


def visible_category_counts(snapshot: AssetLibrarySnapshot) -> dict[str, int]:
    """Count visible assets per preset key, collection id, and uncategorized ("")."""
    counts: dict[str, int] = {"": 0}
    for key in PRESET_CATEGORY_KEYS:
        counts[key] = 0
    for collection_id in snapshot.collections:
        counts[collection_id] = 0
    ancestors = {key: {parent for parent in snapshot.collections
                        if key in collection_descendants(snapshot, parent)}
                 for key in snapshot.collections}
    for asset in snapshot.assets.values():
        if asset.hidden:
            continue
        memberships = asset_collection_ids(snapshot, asset)
        expanded = set(memberships)
        for key in memberships:
            expanded.update(ancestors.get(key, ()))
        for key in expanded or {""}:
            counts[key] += 1
    return counts


def sorted_custom_collections(
    snapshot: AssetLibrarySnapshot,
) -> list[AssetCollection]:
    return sorted(
        snapshot.collections.values(),
        key=lambda collection: (collection.name.casefold(), collection.id),
    )


def category_filter_options(
    snapshot: AssetLibrarySnapshot,
) -> list[tuple[str, str, int]]:
    """Return ``(filter_value, label_or_translation_key, count)`` filter rows.

    The first row is the "all" filter, followed by the five presets, custom
    folders in name order, and the uncategorized bucket. Preset and sentinel
    labels are translation keys; custom folder labels are user text.
    """
    counts = visible_category_counts(snapshot)
    total = sum(not asset.hidden for asset in snapshot.assets.values())
    options: list[tuple[str, str, int]] = [(CATEGORY_FILTER_ALL, "All", total)]
    for key, label in PRESET_CATEGORY_LABELS.items():
        options.append((key, label, counts.get(key, 0)))
    for collection in sorted_custom_collections(snapshot):
        options.append((collection.id, collection.name, counts.get(collection.id, 0)))
    options.append(
        (CATEGORY_FILTER_UNCATEGORIZED, UNCATEGORIZED_LABEL, counts.get("", 0))
    )
    return options


def is_valid_asset_category(snapshot: AssetLibrarySnapshot, category: str) -> bool:
    """Whether a value may be stored on ``ManagedAsset.category`` right now."""
    return (
        category == ""
        or category in PRESET_CATEGORY_LABELS
        or category in snapshot.collections
    )


def is_valid_category_filter(snapshot: AssetLibrarySnapshot, value: str) -> bool:
    """Whether a UI filter value still resolves against the current snapshot."""
    return (
        value in (CATEGORY_FILTER_ALL, CATEGORY_FILTER_UNCATEGORIZED)
        or value in PRESET_CATEGORY_LABELS
        or value in snapshot.collections
    )
