"""Loading and validation of the packaged point catalogs."""

from __future__ import annotations

import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from .models import (
    CatalogError,
    OPTIMIZER_MODE_IMAGE,
    OPTIMIZER_MODE_MODEL,
    OPTIMIZER_MODE_VIDEO,
    OPTIMIZER_MODES,
    ITEM_ORIGIN_EDITED,
    ITEM_ORIGIN_USER,
    CatalogCategory,
    CatalogItem,
    OptimizerCustomization,
    PromptCatalog,
)


_CATALOG_DIR = Path(__file__).resolve().parent / "catalogs"
_CATALOG_FILES = {
    OPTIMIZER_MODE_IMAGE: "image.json",
    OPTIMIZER_MODE_VIDEO: "video.json",
    OPTIMIZER_MODE_MODEL: "model.json",
}

# Generation categories (``ModelConfig.category`` values) that own an optimizer
# mode. Text-to-3D models share the model mode with the 3D generation panel.
_GENERATION_CATEGORY_MODES = {
    "IMAGE_GENERATION": OPTIMIZER_MODE_IMAGE,
    "VIDEO_GENERATION": OPTIMIZER_MODE_VIDEO,
    "MODEL_GENERATION": OPTIMIZER_MODE_MODEL,
}


def mode_for_generation_category(category: str) -> str | None:
    return _GENERATION_CATEGORY_MODES.get(str(category or ""))


@lru_cache(maxsize=None)
def load_catalog(mode: str) -> PromptCatalog:
    if mode not in OPTIMIZER_MODES:
        raise CatalogError(f"Unknown optimizer mode: {mode!r}")
    path = _CATALOG_DIR / _CATALOG_FILES[mode]
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CatalogError(f"Unable to read catalog file: {path.name}") from exc
    except (ValueError, TypeError) as exc:
        raise CatalogError(f"Catalog file is not valid JSON: {path.name}") from exc
    return PromptCatalog.from_dict(raw, expected_mode=mode)


def effective_catalog(base: PromptCatalog, custom: OptimizerCustomization | None) -> PromptCatalog:
    """``base`` with the user's changes: user points lead their category, edits
    replace built-in wording, and user categories follow the built-in ones."""
    if custom is None or custom.is_empty():
        return base
    builtin_ids = base.item_ids()
    added: dict[str, list[CatalogItem]] = {}
    for item in custom.items:
        if item.id not in builtin_ids:
            added.setdefault(item.category_id, []).append(CatalogItem(
                id=item.id, label=item.label, note=item.note, example=item.example, origin=ITEM_ORIGIN_USER,
                image_asset_id=item.image_asset_id,
            ))
    categories: list[CatalogCategory] = []
    for category in base.categories:
        items = list(added.get(category.id, ()))
        for item in category.items:
            text = custom.overrides.get(item.id)
            items.append(item if text is None else CatalogItem(
                id=item.id, label=text.label, note=text.note, example=text.example, origin=ITEM_ORIGIN_EDITED,
                image_asset_id=text.image_asset_id,
            ))
        categories.append(replace(category, items=tuple(items)))
    categories.extend(
        CatalogCategory(id=group.id, label=group.label, items=tuple(added.get(group.id, ())), origin=ITEM_ORIGIN_USER)
        for group in custom.groups
    )
    return PromptCatalog(mode=base.mode, categories=tuple(categories))
