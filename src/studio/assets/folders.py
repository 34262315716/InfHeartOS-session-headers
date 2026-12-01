"""Atomic folder edits for the asset browser's native folder form."""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

from .collections import collection_descendants
from .models import AssetCollection, AssetLibrarySnapshot

if TYPE_CHECKING:
    from .store import AssetLibraryStore


def save_folder(store: AssetLibraryStore, name: str, parent: str, *,
                collection_id: str = "", query: dict | None = None) -> str:
    name = " ".join(name.split())
    if not name or len(name) > 120:
        raise ValueError("Enter a folder name of 1–120 characters")

    def mutate(snapshot: AssetLibrarySnapshot) -> str:
        if parent and (parent not in snapshot.collections or snapshot.collections[parent].query):
            raise ValueError("Choose an existing regular folder")
        if collection_id and collection_id not in snapshot.collections:
            raise ValueError("This folder no longer exists")
        if collection_id and parent and (parent == collection_id or parent in collection_descendants(snapshot, collection_id)):
            raise ValueError("A folder cannot be placed inside itself")
        if any(folder.id != collection_id and folder.parent_id == parent and folder.name.casefold() == name.casefold()
               for folder in snapshot.collections.values()):
            raise ValueError("A folder with this name already exists here")
        if collection_id:
            folder = snapshot.collections[collection_id]
            folder.name, folder.parent_id, folder.updated_at = name, parent, time.time()
        else:
            folder = AssetCollection(name, parent_id=parent, query=dict(query or {}))
            snapshot.collections[folder.id] = folder
        return folder.id
    return store.transaction(mutate)[1]
