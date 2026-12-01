"""Bounded, asynchronous media discovery for local Markdown links.

The view-facing methods only parse text and consume completed futures. Workers
own all path existence/type checks; they never fetch URLs or touch Blender data.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import time
from urllib.parse import unquote, urlsplit

from ..markdown.asset_links import extract_markdown_links
from ..messages import classify_reference_attachment
from ..transcript import FileBlock, ImageBlock


def local_file_target(url: str) -> Path | None:
    """Parse an absolute local path or file URI without touching the filesystem.

    Raw paths retain literal percent signs and ``#`` characters. File URIs decode
    their path, while remote hosts and other URI schemes stay ordinary links.
    Relative paths have no reliable base in a saved conversation.
    """
    raw = str(url or "").strip()
    if not raw or "\0" in raw:
        return None
    try:
        candidate = Path(raw)
        # Check paths before URL parsing: a Windows drive is not a URI scheme,
        # and a literal '#' can be a valid part of a generated file's name.
        if candidate.is_absolute() and not raw.startswith(("//", "\\\\")):
            return Path(os.path.normpath(raw))
        parsed = urlsplit(raw)
        if parsed.scheme.lower() != "file" or parsed.netloc.lower() not in {"", "localhost"}:
            return None
        value = unquote(parsed.path)
        if "\0" in value or value.startswith(("//", "\\\\")):
            return None
        if len(value) >= 3 and value[0] == "/" and value[2] == ":":
            value = value[1:]
        candidate = Path(value)
        return Path(os.path.normpath(value)) if candidate.is_absolute() else None
    except (OSError, ValueError):
        return None


def _path_key(path: Path | str) -> str:
    return os.path.normcase(os.path.normpath(str(path))).replace("\\", "/")


@dataclass(frozen=True)
class _LocalAsset:
    path: str
    kind: str
    attachment_id: str


def _read_local_asset(path: Path) -> _LocalAsset | None:
    """Worker-only file inspection; loading a media preview remains separate."""
    try:
        path = path.resolve(strict=True)
        if not path.is_file():
            return None
        kind = classify_reference_attachment(path)
        if kind not in {"image", "video", "audio", "model", "group"}:
            return None
        digest = hashlib.sha256(_path_key(path).encode("utf-8")).hexdigest()[:24]
        return _LocalAsset(str(path), kind, "markdown:" + digest)
    except (OSError, ValueError, RuntimeError):
        return None


@dataclass
class _LinkEntry:
    path: Path
    ready: bool = False
    asset: _LocalAsset | None = None
    attempts: int = 0
    retry_at: float = 0.0


@dataclass
class _TextEntry:
    links: tuple
    signature: tuple = ()
    blocks: tuple = ()


class MessageAssetLinks:
    """Per-view link discovery with a bounded work queue and stable asset IDs.

    Call ``poll()`` before message layout and invalidate message heights when it
    returns True. ``get(text)`` initially returns an empty tuple; future calls
    return cached image/file blocks after polling. ``close()`` releases work and
    permits a clean restart when the same conversation view changes session.
    """

    MAX_TEXT_ITEMS = 64
    MAX_TEXT_CHARACTERS = 512 * 1024
    MAX_LINK_ITEMS = 256
    MAX_LINKS_PER_TEXT = 64
    MAX_WORKERS = 2
    RETRY_DELAYS = (2.0, 5.0, 10.0)

    def __init__(self, reader=_read_local_asset, *, extractor=extract_markdown_links,
                 executor_factory=ThreadPoolExecutor, clock=time.monotonic):
        self._reader = reader
        self._extractor = extractor
        self._executor_factory = executor_factory
        self._clock = clock
        self._executor = None
        self._texts = OrderedDict()
        self._text_characters = 0
        self._links = OrderedDict()
        # Only MAX_WORKERS futures are submitted at once. The executor's own
        # unbounded queue therefore cannot grow with each streamed token.
        self._jobs = {}

    def get(self, text: str) -> tuple:
        text = str(text or "")
        if not text:
            return ()
        entry = self._texts.get(text)
        if entry is None:
            links, seen = [], set()
            for link in self._extractor(text):
                path = local_file_target(link.url)
                if path is None:
                    continue
                key = _path_key(path)
                if key in seen:
                    continue
                seen.add(key)
                links.append((key, str(link.label or path.name), path))
                if len(links) >= self.MAX_LINKS_PER_TEXT:
                    break
            entry = self._texts[text] = _TextEntry(tuple(links))
            self._text_characters += len(text)
            while (len(self._texts) > self.MAX_TEXT_ITEMS
                   or self._text_characters > self.MAX_TEXT_CHARACTERS and len(self._texts) > 1):
                old, _ = self._texts.popitem(last=False)
                self._text_characters -= len(old)
        else:
            self._texts.move_to_end(text)

        for key, _label, path in entry.links:
            if key not in self._links:
                self._links[key] = _LinkEntry(path)
            self._links.move_to_end(key)
        while len(self._links) > self.MAX_LINK_ITEMS:
            self._links.popitem(last=False)
        self._schedule()

        signature = tuple((key, self._links[key].asset) for key, _label, _path in entry.links
                          if key in self._links and self._links[key].asset is not None)
        if signature != entry.signature:
            blocks, seen_paths = [], set()
            for key, label, _path in entry.links:
                state = self._links.get(key)
                asset = state.asset if state is not None else None
                if asset is None or asset.path in seen_paths:
                    continue
                seen_paths.add(asset.path)
                block_type = ImageBlock if asset.kind == "image" else FileBlock
                blocks.append(block_type(path=asset.path, name=label, attachment_id=asset.attachment_id))
            entry.blocks, entry.signature = tuple(blocks), signature
        return entry.blocks

    def _schedule(self):
        available = self.MAX_WORKERS - len(self._jobs)
        if available <= 0:
            return
        active = {id(entry) for entry in self._jobs.values()}
        now = self._clock()
        for _key, entry in reversed(self._links.items()):
            if id(entry) in active or entry.asset is not None:
                continue
            if entry.ready and (entry.attempts > len(self.RETRY_DELAYS) or now < entry.retry_at):
                continue
            if self._executor is None:
                self._executor = self._executor_factory(max_workers=self.MAX_WORKERS,
                                                       thread_name_prefix="GenesisAssetLinks")
            future = self._executor.submit(self._reader, entry.path)
            self._jobs[future] = entry
            entry.ready = False
            entry.attempts += 1
            available -= 1
            if available <= 0:
                break

    def poll(self) -> bool:
        changed = False
        for future, entry in tuple(self._jobs.items()):
            if not future.done():
                continue
            self._jobs.pop(future, None)
            # Eviction/restart can have replaced this path's entry while an old
            # job was in flight. An obsolete completion must never publish.
            if self._links.get(_path_key(entry.path)) is not entry:
                continue
            try:
                asset = future.result()
            except Exception:
                asset = None
            changed = changed or entry.asset != asset
            entry.asset = asset
            entry.ready = True
            # A response can link a file while its producer is still writing.
            # Recheck only a finite number of times; absent/unsupported files
            # do not become a permanent filesystem polling workload.
            if asset is None and entry.attempts <= len(self.RETRY_DELAYS):
                entry.retry_at = self._clock() + self.RETRY_DELAYS[entry.attempts - 1]
        self._schedule()
        return changed

    def close(self):
        for future in self._jobs:
            future.cancel()
        self._jobs.clear()
        self._links.clear()
        self._texts.clear()
        self._text_characters = 0
        executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
