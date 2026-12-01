"""Content-addressed tile packs behind tiled pixel-layer resources.

Every layer array (base, layer pixels, masks) is cut into 256x256 tiles and
each tile is keyed by its BLAKE2b digest. A commit appends only tiles never
stored before to one new *pack* file (one write and one fsync per commit, not
one per tile); unchanged tiles keep pointing into older packs. A stroke on a
4096x4096 canvas therefore writes the few hundred kilobytes it touched instead
of the whole layer stack, and undo history shares unchanged pixels, the way
Krita and Photoshop keep tiled layers.

Packs live beside the other content-addressed assets as
``assets/b2-<blake2b>.ihopk`` and are never rewritten. Tiles are hashed on
every commit (in parallel; hashlib releases the GIL), which costs a few tens
of milliseconds at 4096x4096 and cannot be fooled by in-place array edits.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from hashlib import blake2b
import json
import math
import os
from pathlib import Path
import re
import threading
from typing import BinaryIO, TypedDict

import numpy as np


TILE_EDGE = 256
PACK_SUFFIX = ".ihopk"
TILED_SUFFIX = ".ihotl"
MAX_TILED_MANIFEST_BYTES = 16 * 1024 * 1024
_DIGEST_PATTERN = re.compile(r"[0-9a-f]{32}")
_PACK_PATTERN = re.compile(r"assets/b2-[0-9a-f]{64}\.ihopk")
_POOL = ThreadPoolExecutor(max_workers=max(1, min(4, (os.cpu_count() or 2) - 1)),
                           thread_name_prefix="image-tile-hash")
Rect = tuple[int, int, int, int]


class ArraySpec(TypedDict):
    shape: list[int]
    tiles: list[list[int | str]]


class TiledArrays(TypedDict):
    packs: list[str]
    arrays: dict[str, ArraySpec]


def is_pack_asset(name: str) -> bool:
    return type(name) is str and _PACK_PATTERN.fullmatch(name) is not None


def pack_references(raw: dict) -> list[str]:
    """Validated pack asset names listed by a tiled resource manifest."""
    tiles = raw.get("tiles") if type(raw) is dict else None
    packs = tiles.get("packs") if type(tiles) is dict else None
    if (type(tiles) is not dict or set(tiles) != {"packs", "arrays"} or type(packs) is not list
            or type(tiles["arrays"]) is not dict or not all(is_pack_asset(pack) for pack in packs)
            or len(set(packs)) != len(packs)):
        raise ValueError("Invalid tiled pixel-element resource")
    return packs


def read_pack_references(path: Path, max_bytes: int) -> list[str]:
    """Pack assets a tiled resource file depends on; ``[]`` for other formats."""
    if path.suffix != TILED_SUFFIX:
        return []
    if path.stat().st_size > max_bytes:
        raise ValueError("Pixel-element metadata is too large")
    return pack_references(json.loads(path.read_bytes()))


def tile_rects(shape: tuple[int, ...]) -> list[Rect]:
    """Tile rectangles (top, bottom, left, right) in row-major order."""
    height, width = shape[:2]
    return [(top, min(top + TILE_EDGE, height), left, min(left + TILE_EDGE, width))
            for top in range(0, height, TILE_EDGE) for left in range(0, width, TILE_EDGE)]


def _hash_tiles(array: np.ndarray, rects: list[Rect]) -> list[str]:
    return [blake2b(np.ascontiguousarray(array[top:bottom, left:right]), digest_size=16).hexdigest()
            for top, bottom, left, right in rects]


def tile_digests(array: np.ndarray) -> list[str]:
    """BLAKE2b-128 of every tile, hashed by row on worker threads."""
    rects = tile_rects(array.shape)
    columns = math.ceil(array.shape[1] / TILE_EDGE)
    rows = [rects[index:index + columns] for index in range(0, len(rects), columns)]
    if len(rows) == 1:
        return _hash_tiles(array, rects)
    return [digest for part in _POOL.map(lambda row: _hash_tiles(array, row), rows) for digest in part]


class TileStore:
    """Tile index for one document's ``assets`` directory; thread-safe."""

    def __init__(self, assets_dir: Path) -> None:
        self.assets_dir = Path(assets_dir)
        self._lock = threading.Lock()
        # digest -> (pack asset, byte offset), learned from writes and reads.
        self._index: dict[str, tuple[str, int]] = {}

    def pack_path(self, asset: str) -> Path:
        if not is_pack_asset(asset):
            raise ValueError("Invalid pixel-tile pack name")
        return self.assets_dir / asset.split("/", 1)[1]

    def write(self, arrays: list[tuple[str, np.ndarray]], stage: Path) -> TiledArrays:
        """Store unseen tiles in one new pack; return the manifest array map."""
        hashed = [(name, array, tile_digests(array)) for name, array in arrays]
        with self._lock:
            known = dict(self._index)
        present = {pack: self.pack_path(pack).is_file() for pack in {location[0] for location in known.values()}}
        locations = {digest: location for digest, location in known.items() if present[location[0]]}
        pending: dict[str, np.ndarray] = {}
        for _name, array, digests in hashed:
            for digest, (top, bottom, left, right) in zip(digests, tile_rects(array.shape)):
                if digest not in locations and digest not in pending:
                    pending[digest] = array[top:bottom, left:right]
        if pending:
            pack, offsets = self._write_pack(pending, stage)
            new = {digest: (pack, offset) for digest, offset in offsets.items()}
            locations.update(new)
            with self._lock:
                self._index.update(new)
        packs: list[str] = []
        numbers: dict[str, int] = {}
        result: dict[str, ArraySpec] = {}
        for name, array, digests in hashed:
            tiles: list[list[int | str]] = []
            for digest in digests:
                pack, offset = locations[digest]
                if pack not in numbers:
                    numbers[pack] = len(packs)
                    packs.append(pack)
                tiles.append([numbers[pack], offset, digest])
            result[name] = {"shape": list(array.shape), "tiles": tiles}
        return {"packs": packs, "arrays": result}

    def _write_pack(self, tiles: dict[str, np.ndarray], stage: Path) -> tuple[str, dict[str, int]]:
        temporary = stage / f"tiles{PACK_SUFFIX}"
        digest = blake2b(digest_size=32)
        offsets: dict[str, int] = {}
        offset = 0
        with temporary.open("wb") as output:
            for tile_digest, tile in tiles.items():
                data = np.ascontiguousarray(tile)
                digest.update(data)
                output.write(data)
                offsets[tile_digest] = offset
                offset += data.nbytes
            output.flush()
            os.fsync(output.fileno())
        asset = f"assets/b2-{digest.hexdigest()}{PACK_SUFFIX}"
        destination = self.pack_path(asset)
        if destination.is_file():
            temporary.unlink(missing_ok=True)
        else:
            os.replace(temporary, destination)
        return asset, offsets

    def read(self, spec: ArraySpec, packs: list[str], max_bytes: int) -> np.ndarray:
        """Assemble one array from its tiles, validating every reference."""
        shape = spec.get("shape") if type(spec) is dict else None
        tiles = spec.get("tiles") if type(spec) is dict else None
        if (type(shape) is not list or len(shape) not in (2, 3)
                or any(type(edge) is not int or edge < 1 for edge in shape)
                or (len(shape) == 3 and shape[2] != 4) or math.prod(shape) > max_bytes
                or type(tiles) is not list):
            raise ValueError("Invalid tiled pixel array")
        rects = tile_rects(tuple(shape))
        if len(tiles) != len(rects):
            raise ValueError("Tiled pixel array has the wrong tile count")
        channels = shape[2] if len(shape) == 3 else 1
        output = np.empty(tuple(shape), dtype=np.uint8)
        handles: dict[int, tuple[BinaryIO, int]] = {}
        located: dict[str, tuple[str, int]] = {}
        try:
            for reference, (top, bottom, left, right) in zip(tiles, rects):
                if (type(reference) is not list or len(reference) != 3 or type(reference[0]) is not int
                        or type(reference[1]) is not int or type(reference[2]) is not str
                        or not 0 <= reference[0] < len(packs) or reference[1] < 0
                        or not _DIGEST_PATTERN.fullmatch(reference[2])):
                    raise ValueError("Invalid pixel-tile reference")
                number, offset, digest = reference
                if number not in handles:
                    path = self.pack_path(packs[number])
                    handles[number] = (path.open("rb"), path.stat().st_size)
                handle, size = handles[number]
                target = output[top:bottom, left:right]
                if offset + target.nbytes > size:
                    raise ValueError("Pixel-tile reference exceeds its pack")
                handle.seek(offset)
                data = handle.read(target.nbytes)
                if len(data) != (bottom - top) * (right - left) * channels:
                    raise ValueError("Pixel-tile pack is truncated")
                target[...] = np.frombuffer(data, dtype=np.uint8).reshape(target.shape)
                located[digest] = (packs[number], offset)
        finally:
            for handle, _size in handles.values():
                handle.close()
        # Packs are verified against their content-addressed names when the
        # document is recovered; the tile digests only drive deduplication.
        with self._lock:
            self._index.update(located)
        return output
