"""Bounded preview-only copies of a model's textures.

Worker threads decode each source once and write a 256-pixel tier and a
budget tier (``preview_tiers``); the main thread only loads and packs those
small files. Sources a tier cannot represent (float, tiled, generated,
unreadable) keep the synchronous copy path, promoted one per step.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import queue
import shutil
import tempfile

import bpy

from .preview_runtime import alive, runtime_only
from .preview_tiers import PREVIEW_EDGE, Tier, UnsupportedSource, bounded_edge, suffix_for, tier_size, write_tiers
from ...logger import logger

_POOL: ThreadPoolExecutor | None = None


def _pool() -> ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        workers = min(3, max(1, (os.cpu_count() or 2) // 3))
        _POOL = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="iho-preview-tiers")
    return _POOL


def shutdown_workers() -> None:
    global _POOL
    if _POOL is not None:
        _POOL.shutdown(wait=False, cancel_futures=True)
        _POOL = None


@dataclass(frozen=True)
class _Result:
    generation: int
    key: int
    tier: Tier | None = None
    # A finished job carries no tier; ``unsupported`` sends its source to the copy path.
    unsupported: bool = False
    # Prepared tier files belong to the preview cache and stay on disk.
    prepared: bool = False


def _tier_job(data: bytes | None, path: Path, edges: tuple[int, ...], directory: Path, stem: str,
              generation: int, key: int, results: queue.SimpleQueue, current: list[int]) -> None:
    """Worker thread: never touches Blender data."""
    source = path
    try:
        if data is not None:
            source = directory / (stem + "-source" + suffix_for(data, path.suffix or ".png"))
            source.write_bytes(data)
        for tier in write_tiers(source, edges, directory, stem, lambda: current[0] != generation):
            results.put(_Result(generation, key, tier))
        results.put(_Result(generation, key))
    except UnsupportedSource:
        results.put(_Result(generation, key, unsupported=True))
    except Exception:
        logger.exception("Preview texture tier failed")
        results.put(_Result(generation, key, unsupported=True))
    finally:
        if data is not None:
            source.unlink(missing_ok=True)


class PreviewTextures:
    def __init__(self) -> None:
        self.nodes: list[tuple[bpy.types.ShaderNodeTexImage, bpy.types.Image]] = []
        self.copies: dict[int, bpy.types.Image] = {}
        self.limit = 0
        self._edges: dict[int, int] = {}
        self._sync: list[tuple[bpy.types.Image, int]] = []
        self._jobs: dict[int, tuple[int, ...]] = {}
        self._unsupported: set[int] = set()
        self._results: queue.SimpleQueue[_Result] = queue.SimpleQueue()
        # Prepared budget tiers wait one step, so a first frame decodes only preview tiers.
        self._later: list[_Result] = []
        self._prepared: dict[int, dict[int, Path]] = {}
        # A one-item list, so worker threads read the live generation.
        self._generation = [0]
        self._directory: Path | None = None

    @property
    def pending(self) -> bool:
        return bool(self._jobs or self._sync or self._later or not self._results.empty())

    @property
    def ready(self) -> bool:
        """Every source shows some tier, so a first frame compiles no throwaway shader variant."""
        return not self.pending or all(key in self.copies for key in self._sources())

    def collect(self, materials: list[bpy.types.Material]) -> None:
        visited: set[int] = set()
        def collect_tree(tree: bpy.types.NodeTree) -> None:
            if tree.as_pointer() in visited:
                return
            visited.add(tree.as_pointer())
            for node in tree.nodes:
                if node.type == "TEX_IMAGE" and node.image is not None:
                    self.nodes.append((node, node.image))
                elif node.type == "GROUP" and node.node_tree is not None:
                    collect_tree(node.node_tree)
        for material in materials:
            if material.use_nodes:
                collect_tree(material.node_tree)
        # No full-resolution image is uploaded before the budget is applied.
        for node, _image in self.nodes:
            node.image = None

    def provide(self, tiers: dict[str, dict[int, Path]]) -> None:
        """Prepared tier files by image identity (``iho_preview_image``); no source is decoded."""
        self._prepared = {key: tiers[ident] for key, image in self._sources().items()
                          if (ident := image.get("iho_preview_image")) in tiers}

    def set_limit(self, edge: int) -> None:
        if edge == self.limit:
            return
        self.limit = edge
        self._generation[0] += 1
        generation = self._generation[0]
        self._jobs.clear()
        self._sync.clear()
        self._later.clear()
        sources = self._sources()
        bounded = bounded_edge(edge, len(sources))
        previews, budgets = [], []
        for key, image in sources.items():
            if self._edges.get(key) == bounded:
                continue
            files = self._prepared.get(key, {})
            if bounded in files:
                budget = _Result(generation, key, Tier(bounded, files[bounded], (0, 0)), prepared=True)
                if key not in self.copies and PREVIEW_EDGE in files and bounded > PREVIEW_EDGE:
                    self._results.put(_Result(generation, key, Tier(PREVIEW_EDGE, files[PREVIEW_EDGE], (0, 0)),
                                              prepared=True))
                    self._later.append(budget)
                else:
                    self._results.put(budget)
                continue
            edges = (bounded,) if key in self.copies else (min(PREVIEW_EDGE, bounded), bounded)
            if key in self._unsupported or not self._submit(key, image, edges):
                if key not in self.copies:
                    previews.append((image, edges[0]))
                budgets.append((image, bounded))
        self._sync = previews + budgets

    def step(self) -> bool:
        """Attach finished tiers, or promote one synchronous copy; True when an image changed."""
        largest: dict[int, _Result] = {}
        while not self._results.empty():
            result = self._results.get_nowait()
            if result.generation != self._generation[0]:
                self._discard(result)
                continue
            if result.tier is not None:
                # Of several tiers ready at once, only the largest is worth decoding.
                previous = largest.get(result.key)
                if previous is not None and previous.tier.edge >= result.tier.edge:
                    self._discard(result)
                    continue
                if previous is not None:
                    self._discard(previous)
                largest[result.key] = result
                continue
            edges = self._jobs.pop(result.key, ())
            if result.unsupported:
                self._unsupported.add(result.key)
                image = self._sources().get(result.key)
                if image is not None:
                    self._sync += [(image, edge) for edge in edges if edge != self._edges.get(result.key)]
        changed = False
        for key, result in largest.items():
            changed = self._attach(key, result.tier, keep=result.prepared) or changed
        for result in self._later:
            self._results.put(result)
        self._later.clear()
        if not changed and self._sync:
            changed = self._promote(*self._sync.pop(0))
        return changed

    def finish(self) -> None:
        """Complete every tier synchronously (one-shot captures and tests)."""
        while self.pending:
            if self._jobs and self._results.empty():
                try:
                    # Wait for a worker without spinning; the result is processed below.
                    self._results.put(self._results.get(timeout=60))
                except queue.Empty:
                    logger.warning("Preview texture tiers timed out")
                    self._jobs.clear()
            self.step()

    def adopt(self, original: bpy.types.Material, copy: bpy.types.Material) -> None:
        """Track a material copy's image nodes, so promotions reach the copy too."""
        sources = {node.name: image for node, image in self.nodes if node.id_data == original.node_tree}
        for node in copy.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.name in sources:
                source = sources[node.name]
                self.nodes.append((node, source))
                node.image = self.copies.get(source.as_pointer())

    def pause(self) -> None:
        self._generation[0] += 1
        for node, _original in self.nodes:
            node.image = None
        self._remove_copies()
        self._jobs.clear()
        self._sync.clear()
        self._later.clear()
        self.limit = 0

    def forget(self) -> None:
        """Drop references to data Blender already freed (undo, file load)."""
        self._generation[0] += 1
        self.nodes.clear()
        self.copies.clear()
        self._edges.clear()
        self._jobs.clear()
        self._sync.clear()
        self._later.clear()
        self._prepared.clear()
        self._unsupported.clear()
        self.limit = 0
        if self._directory is not None:
            shutil.rmtree(self._directory, ignore_errors=True)
            self._directory = None

    def clear(self) -> None:
        for node, original in self.nodes:
            try:
                node.image = original
            except ReferenceError:
                # Undo freed the material or the image; nothing to restore.
                pass
        self._remove_copies()
        self.forget()

    def _sources(self) -> dict[int, bpy.types.Image]:
        return {image.as_pointer(): image for _node, image in self.nodes}

    def _submit(self, key: int, image: bpy.types.Image, edges: tuple[int, ...]) -> bool:
        """Hand an encoded source to a worker; False keeps the synchronous copy path."""
        if image.source != "FILE":
            return False
        packed = image.packed_file
        path = Path(bpy.path.abspath(image.filepath, library=image.library))
        if packed is None and not path.is_file():
            return False
        if self._directory is None:
            # Blender deletes its session temp directory on exit.
            self._directory = Path(bpy.app.tempdir or tempfile.gettempdir()) / f"iho-preview-tiers-{id(self):x}"
            self._directory.mkdir(parents=True, exist_ok=True)
        generation = self._generation[0]
        self._jobs[key] = edges
        _pool().submit(_tier_job, packed.data if packed is not None else None, path, edges, self._directory,
                       f"t{key:x}-{generation}", generation, key, self._results, self._generation)
        return True

    def _attach(self, key: int, tier: Tier, *, keep: bool = False) -> bool:
        source = self._sources().get(key)
        try:
            if source is None:
                return False
            image = bpy.data.images.load(str(tier.path), check_existing=False)
            runtime_only(image)
            image.colorspace_settings.name = source.colorspace_settings.name
            image.alpha_mode = source.alpha_mode
            image.name = "InfHeart Preview Texture"
            # Packed tiers outlive their files, temporary or cached.
            image.pack()
        except (RuntimeError, ReferenceError):
            logger.exception("Preview texture tier could not be attached")
            return False
        finally:
            if not keep:
                tier.path.unlink(missing_ok=True)
        self._assign(key, source, image, tier.edge)
        return True

    @staticmethod
    def _discard(result: _Result) -> None:
        if result.tier is not None and not result.prepared:
            result.tier.path.unlink(missing_ok=True)

    def _promote(self, source: bpy.types.Image, edge: int) -> bool:
        key = source.as_pointer()
        old = self.copies.get(key)
        width, height = source.size
        if width <= 0 or height <= 0:
            return False
        size = tier_size((width, height), edge)
        if old is not None and tuple(old.size) == size:
            return False
        image = source.copy()
        runtime_only(image)
        if tuple(image.size) != size:
            image.scale(*size)
        image.name = "InfHeart Preview Texture"
        self._assign(key, source, image, edge)
        return True

    def _assign(self, key: int, source: bpy.types.Image, image: bpy.types.Image, edge: int) -> None:
        old = self.copies.get(key)
        self.copies[key], self._edges[key] = image, edge
        for node, original in self.nodes:
            if original == source:
                node.image = image
        if old is not None and alive(old):
            bpy.data.images.remove(old)

    def _remove_copies(self) -> None:
        for image in self.copies.values():
            if alive(image):
                bpy.data.images.remove(image)
        self.copies.clear()
        self._edges.clear()
