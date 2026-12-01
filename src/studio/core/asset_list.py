from __future__ import annotations

import heapq

from collections.abc import Iterator
from enum import Enum
from typing import Any, Generic, Protocol, TypeVar


class MediaType(str, Enum):
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    MODEL = "model"
    SPLAT = "splat"
    GROUP = "group"


class AssetSourceLike(Protocol):
    @property
    def is_render_source(self) -> bool: ...


class SequentialAssetLike(Protocol):
    path: str
    seq: int
    id: str
    source_type: AssetSourceLike

    def to_dict(self) -> dict[str, Any]: ...


AssetT = TypeVar("AssetT", bound=SequentialAssetLike)


class SequentialAssetList(Generic[AssetT]):
    """Shared list behavior for reference assets.

    Each asset keeps a 1-indexed ``seq`` for prompt references and request
    ordering. UI edits call :meth:`renumber_by_position` after reordering or
    removing so the visible labels and the submission order follow display order.
    """

    def __init__(self):
        self._items: list[AssetT] = []
        self._next_seq: int = 1
        self._recycled_seqs: list[int] = []

    # -- core operations --

    def _alloc_seq(self) -> int:
        if self._recycled_seqs:
            return heapq.heappop(self._recycled_seqs)
        seq = self._next_seq
        self._next_seq += 1
        return seq

    def _append_asset(self, asset: AssetT) -> AssetT:
        if asset.seq == 0:
            asset.seq = self._next_seq
            self._next_seq += 1
        else:
            self._next_seq = max(self._next_seq, asset.seq + 1)
        self._items.append(asset)
        return asset

    def remove(self, index: int) -> AssetT:
        asset = self._items.pop(index)
        heapq.heappush(self._recycled_seqs, asset.seq)
        return asset

    def move(self, from_index: int, to_index: int):
        if from_index == to_index:
            return
        item = self._items.pop(from_index)
        self._items.insert(to_index, item)

    def move_many(self, indices, destination: int):
        selected = set(indices)
        boundary = max(0, min(destination, len(self._items)))
        moving = [item for index, item in enumerate(self._items) if index in selected]
        remaining = [item for index, item in enumerate(self._items) if index not in selected]
        boundary -= sum(index < boundary for index in selected)
        self._items[:] = remaining[:boundary] + moving + remaining[boundary:]

    def renumber_by_position(self) -> dict[tuple[str, int], tuple[str, int]]:
        """Assign ``seq`` from display order and return changed reference keys.

        Keys are ``(kind, number)`` pairs as used in prompt tokens; the result
        maps each old key to its new key and omits unchanged assets.
        """
        changes: dict[tuple[str, int], tuple[str, int]] = {}
        for index, asset in enumerate(self._items, start=1):
            if asset.seq != index:
                changes[(MediaType.IMAGE.value, asset.seq)] = (MediaType.IMAGE.value, index)
                asset.seq = index
        self._next_seq = len(self._items) + 1
        self._recycled_seqs.clear()
        return changes

    def swap_content(self, first: int, second: int) -> None:
        """Exchange the content of two slots; each slot keeps its id and number.

        Replacing a card with another card of the same list must leave the
        order and every prompt tag in place, so only the files trade places.
        """
        first_asset, second_asset = self._items[first], self._items[second]
        self._items[first], self._items[second] = second_asset, first_asset
        first_asset.seq, second_asset.seq = second_asset.seq, first_asset.seq
        first_asset.id, second_asset.id = second_asset.id, first_asset.id

    def snapshot_state(self):
        return {
            "items": list(self._items), "next_seq": self._next_seq,
            "recycled_seqs": list(self._recycled_seqs),
            "seqs": [asset.seq for asset in self._items],
            "ids": [asset.id for asset in self._items],
        }

    def restore_state(self, state):
        self._items[:] = state["items"]
        self._next_seq = state["next_seq"]
        self._recycled_seqs[:] = state["recycled_seqs"]
        for asset, seq in zip(self._items, state.get("seqs", ())):
            asset.seq = seq
        for asset, asset_id in zip(self._items, state.get("ids", ())):
            asset.id = asset_id

    def by_seq(self, seq: int) -> AssetT | None:
        for asset in self._items:
            if asset.seq == seq:
                return asset
        return None

    # -- ordering & submission --

    def sorted_by_seq(self) -> list[AssetT]:
        return sorted(self._items, key=lambda asset: asset.seq)

    def paths_for_submission(self) -> list[str]:
        if not self._items:
            return []
        sorted_assets = self.sorted_by_seq()
        max_seq = sorted_assets[-1].seq
        seq_map = {asset.seq: asset.path for asset in sorted_assets}
        return [seq_map.get(i, "") for i in range(1, max_seq + 1)]

    def get_render_sources(self) -> list[AssetT]:
        return [asset for asset in self._items if asset.source_type.is_render_source]

    def has_render_sources(self) -> bool:
        return any(asset.source_type.is_render_source for asset in self._items)

    def get_render_source_info(self) -> dict[str, list[dict[str, Any]]]:
        sources: list[dict[str, Any]] = []
        for index, asset in enumerate(self._items):
            if not asset.source_type.is_render_source:
                continue
            sources.append({"index": index, **asset.to_dict()})
        return {"render_sources": sources}

    def clamp(self, limit: int):
        self._items[:] = self._items[:limit]

    # -- media constraints --

    def _asset_media_type(self, asset: AssetT) -> MediaType | None:
        raw_type = getattr(asset, "media_type", None)
        if raw_type is None:
            return None
        try:
            return MediaType(raw_type)
        except ValueError:
            return None

    def count_by_media_type(self, media_type: MediaType | str) -> int:
        media_type = MediaType(media_type)
        return sum(1 for asset in self._items if self._asset_media_type(asset) == media_type)

    def can_add(
        self,
        media_type: MediaType | str,
        count: int = 1,
        *,
        limit: int | None = None,
        type_limits: dict[str, int] | None = None,
    ) -> bool:
        if count <= 0:
            return True
        if limit is not None and len(self._items) + count > limit:
            return False
        media_type = MediaType(media_type)
        type_limit = (type_limits or {}).get(media_type)
        if type_limit is not None and self.count_by_media_type(media_type) + count > int(type_limit):
            return False
        return True

    def validate_constraints(
        self,
        *,
        limit: int | None = None,
        type_limits: dict[str, int] | None = None,
    ) -> list[str]:
        errors: list[str] = []
        if limit is not None and len(self._items) > limit:
            errors.append("asset_count_exceeds_limit")
        for media_type, type_limit in (type_limits or {}).items():
            try:
                normalized_type = MediaType(media_type)
            except ValueError:
                continue
            if self.count_by_media_type(normalized_type) > int(type_limit):
                errors.append(f"{normalized_type.value}_count_exceeds_limit")
        return errors

    # -- serialization --

    def to_dict_list(self) -> list[dict[str, Any]]:
        return [asset.to_dict() for asset in self._items]

    def _restore_next_seq(self):
        self._next_seq = 1
        for asset in self._items:
            self._next_seq = max(self._next_seq, asset.seq + 1)

    # -- list protocol --

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[AssetT]:
        return iter(self._items)

    def __getitem__(self, index: int) -> AssetT:
        return self._items[index]

    def __contains__(self, item: object) -> bool:
        if isinstance(item, str):
            return any(asset.path == item for asset in self._items)
        return item in self._items

    def __bool__(self) -> bool:
        return bool(self._items)

    def pop(self, index: int = -1) -> AssetT:
        if index < 0:
            index += len(self._items)
        return self.remove(index)

    def insert(self, index: int, item: AssetT):
        self._items.insert(index, item)
        self._restore_next_seq()
