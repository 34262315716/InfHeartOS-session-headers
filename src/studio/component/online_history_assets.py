"""Session-owned online history identities and deferred drag materialization.

Only API list records registered by the settings history can start downloads.
The public payload contains no URL or credential; thumbnails are presentation
data and never become a model/video result. All completion callbacks return to
the main-thread dispatcher before touching the file-owned generation history.
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Event
from typing import Callable, TYPE_CHECKING
from uuid import uuid4

from ..clients.history.online import (
    OnlineHistoryItem,
    fetch_history_detail,
    generation_prompt,
    history_results_with_list_fallback,
    materialize_results,
)
from ..core.splat import SPLAT_EXTENSION, is_splat_path
from ..gui.asset_drag_payload import AssetDragPayload, iter_asset_leaves
from ...logger import logger

if TYPE_CHECKING:
    from ..account.credential import Credential
    from ..account.session_scope import SessionScope


_MEDIA_KINDS = {
    "API_MART_IMAGE": "image",
    "TRIPO_IMAGE": "image",
    "API_MART_VIDEO": "video",
    "TRIPO_MODEL": "model",
    "AUDIO_GEN_ASYNC": "audio",
    "AUDIO_GENERATION_ASYNC": "audio",
    "MUSIC_GEN_ASYNC": "audio",
    "TEXT_TO_SPEECH_ASYNC": "audio",
}
_SUFFIXES = {
    "image": frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}),
    "video": frozenset({".mp4", ".mov", ".webm", ".mkv", ".avi"}),
    "model": frozenset({".glb", ".gltf", ".fbx", ".obj", ".blend", ".usdz"}),
    "splat": frozenset({SPLAT_EXTENSION}),
    "audio": frozenset({".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac"}),
}


def history_media_kind(item: OnlineHistoryItem) -> str:
    """Resolve the task's file kind from the DCC history record."""
    return "splat" if item.is_splat else _MEDIA_KINDS.get(item.api_type, "")


@dataclass(frozen=True)
class HistoryAccount:
    base_url: str
    credential: Credential = field(repr=False)
    account_id: str = ""
    scope: SessionScope | None = None
    service_scope: str = ""

    @property
    def owner(self) -> str:
        if not self.credential:
            return ""
        if self.scope is not None:
            return self.scope.cache_key
        identity = self.account_id or self.credential.fingerprint
        return hashlib.sha256((self.service_scope + "\0" + self.base_url.rstrip("/") + "\0" + identity).encode()).hexdigest()


@dataclass(frozen=True)
class _Source:
    item: OnlineHistoryItem
    payload: AssetDragPayload
    outputs: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class _Materialized:
    source: _Source
    outputs: tuple[tuple[str, str], ...]
    prompt: str


@dataclass
class _Request:
    payload: AssetDragPayload
    account: HistoryAccount
    epoch: int
    on_success: Callable[[AssetDragPayload], None]
    on_error: Callable[[str], None]
    cancelled: Event = field(default_factory=Event)


class OnlineHistoryAssetResolver:
    """Resolve frozen batches without retargeting them after account/file changes."""

    def __init__(
        self,
        cache_root: Path,
        account: Callable[[], HistoryAccount],
        dispatch: Callable[[Callable[[], None]], None],
        on_materialized: Callable[[OnlineHistoryItem, list[tuple[str, str]], str], None],
        *,
        executor: ThreadPoolExecutor | None = None,
    ) -> None:
        self._cache_root = cache_root
        self._account = account
        self._dispatch = dispatch
        self._on_materialized = on_materialized
        self._executor = executor or ThreadPoolExecutor(max_workers=2, thread_name_prefix="InfHeartOS-HistoryAssets")
        self._owns_executor = executor is None
        self._account_snapshot = account()
        self._sources: dict[str, _Source] = {}
        self._requests: dict[str, _Request] = {}
        self._epoch = 0
        self._closed = False

    @property
    def owner(self) -> str:
        return self._account_snapshot.owner

    def sync_account(self) -> bool:
        """Called on the main thread, including while the settings are hidden."""
        current = self._account()
        if current == self._account_snapshot:
            return False
        self.cancel_all("The history account changed; drag the asset again")
        self._sources.clear()
        self._account_snapshot = current
        return True

    def register(
        self,
        item: OnlineHistoryItem,
        outputs: tuple[tuple[str, str], ...] = (),
        *,
        source_locations: list[dict] | None = None,
    ) -> AssetDragPayload | None:
        self.sync_account()
        if item.scope != self._account_snapshot.scope and not outputs:
            return None
        kind = history_media_kind(item)
        if self._closed or not self.owner or item.state != "SUCCESS" or not kind:
            self._sources.pop(item.query.identity, None)
            return None
        previous = self._sources.get(item.query.identity)
        if not outputs and previous is not None:
            outputs = previous.outputs
        path = self._primary_path(outputs, kind)
        payload = AssetDragPayload(
            kind,
            path=path,
            label=item.model_display_name or item.model_id or kind.title(),
            source="online_history",
            asset_id=item.query.identity,
            source_list_id=self.owner,
            task_id=item.req_id,
            source_locations=source_locations or (previous.payload.source_locations if previous else []),
        )
        self._sources[item.query.identity] = _Source(item, payload, outputs)
        return payload

    def payload(self, req_id: str, preview_path: str = "") -> AssetDragPayload | None:
        source = self._sources.get(req_id)
        if self._closed or source is None:
            return None
        # File existence checks belong to request/registration, not every draw.
        return replace(source.payload, preview_path=self._still_preview(preview_path))

    @staticmethod
    def _still_preview(path: str) -> str:
        # List previews may be complete movies. Downstream video-reference
        # preparation interprets preview_path as an already captured image;
        # passing a movie here would copy video bytes into a PNG attachment.
        return path if path and Path(path).suffix.lower() in _SUFFIXES["image"] else ""

    def request_resolve(
        self,
        payload: AssetDragPayload,
        on_success: Callable[[AssetDragPayload], None],
        on_error: Callable[[str], None],
    ) -> str:
        self.sync_account()
        request_id = uuid4().hex
        request = _Request(payload, self._account_snapshot, self._epoch, on_success, on_error)
        self._requests[request_id] = request
        try:
            if self._closed:
                raise ValueError("Generation history has been closed")
            leaves = tuple(iter_asset_leaves(payload))
            if len(leaves) > 256:
                raise ValueError("At most 256 assets can be dragged together")
            sources: dict[str, _Source] = {}
            for leaf in leaves:
                if leaf.source != "online_history":
                    continue
                source = self._sources.get(leaf.asset_id)
                if (
                    source is None or leaf.source_list_id != request.account.owner
                    or leaf.media_kind != source.payload.media_kind
                    or leaf.task_id != source.item.req_id
                ):
                    raise ValueError("This history asset is no longer available; refresh generation history")
                sources[leaf.asset_id] = source
        except Exception as exc:
            error = str(exc)
            self._dispatch(lambda: self._finish(request_id, (), error))
            return request_id

        def worker() -> None:
            results: list[_Materialized] = []
            error = ""
            try:
                for source in sources.values():
                    if request.cancelled.is_set():
                        return
                    kind = source.payload.media_kind
                    outputs = source.outputs
                    prompt = ""
                    if not self._primary_path(outputs, kind):
                        if source.item.scope != request.account.scope:
                            raise ValueError("This history asset belongs to another account; switch back to download it")
                        detail = fetch_history_detail(request.account.base_url, request.account.credential, source.item.query)
                        if request.cancelled.is_set():
                            return
                        prompt = generation_prompt(detail, source.item.api_type)
                        resources = history_results_with_list_fallback(detail, source.item)
                        # A list thumbnail may cover a model, but only a MODEL
                        # resource in the trusted detail response is usable here.
                        wire_kind = "model" if kind == "splat" else kind
                        if not any(str(value.get("type", "")).lower() == wire_kind for value in resources):
                            raise ValueError("The generation has no downloadable result of this type")
                        outputs = tuple(materialize_results(
                            resources, source.item.req_id,
                            self._cache_root / request.account.owner,
                            cancelled=request.cancelled.is_set,
                            scope=source.item.scope,
                            expect_splat=kind == "splat",
                        ))
                    if not self._primary_path(outputs, kind) and not (
                        kind == "model" and self._primary_path(outputs, "splat")
                    ):
                        raise ValueError("The downloaded asset is missing or empty")
                    results.append(_Materialized(source, outputs, prompt))
            except Exception as exc:
                logger.warning("Unable to prepare online history assets: %s", exc)
                error = str(exc)
            if not request.cancelled.is_set():
                self._dispatch(lambda: self._finish(request_id, tuple(results), error))

        self._executor.submit(worker)
        return request_id

    def _finish(self, request_id: str, results: tuple[_Materialized, ...], error: str) -> None:
        request = self._requests.pop(request_id, None)
        if request is None or request.cancelled.is_set():
            return
        if self._closed or request.epoch != self._epoch:
            request.on_error("The current file changed; drag the asset again")
            return
        if request.account != self._account():
            self.sync_account()
            request.on_error("The history account changed; drag the asset again")
            return
        if error:
            request.on_error(error)
            return
        resolved: dict[str, AssetDragPayload] = {}
        for result in results:
            payload = result.source.payload
            kind = payload.media_kind
            if kind == "model" and self._primary_path(result.outputs, "splat"):
                kind = "splat"
            path = self._primary_path(result.outputs, kind)
            if not path:
                request.on_error("The downloaded asset is missing or empty")
                return
            resolved[result.source.item.query.identity] = replace(payload, path=path, media_kind=kind)
        # Publish local history only after every asset in the batch validates.
        try:
            for result in results:
                source = result.source
                cached = resolved[source.item.query.identity]
                item = replace(source.item, result_type="SPLAT") if cached.media_kind == "splat" else source.item
                self._sources[item.query.identity] = replace(source, item=item, payload=cached, outputs=result.outputs)
                self._on_materialized(item, list(result.outputs), result.prompt)
        except Exception as exc:
            logger.exception("Unable to retain prepared history assets")
            request.on_error(str(exc))
            return
        request.on_success(self._replace_payload(request.payload, resolved))

    @classmethod
    def _replace_payload(cls, payload: AssetDragPayload, resolved: dict[str, AssetDragPayload]) -> AssetDragPayload:
        if payload.items:
            children = tuple(cls._replace_payload(child, resolved) for child in payload.items)
            return replace(children[0], items=children)
        if payload.group_items:
            return replace(payload, group_items=tuple(cls._replace_payload(child, resolved) for child in payload.group_items))
        if payload.source == "online_history":
            result = resolved[payload.asset_id]
            return replace(payload, source="history", path=result.path, media_kind=result.media_kind,
                           preview_path=cls._still_preview(payload.preview_path))
        return payload

    @staticmethod
    def _primary_path(outputs: tuple[tuple[str, str], ...], kind: str) -> str:
        for mime, value in outputs:
            path = Path(value)
            if path.suffix.lower() in _SUFFIXES[kind] and (kind == "splat" or mime.startswith(kind + "/")):
                try:
                    if path.is_file() and path.stat().st_size > 0:
                        return str(path)
                except OSError:
                    continue
        return ""

    def cancel_resolve(self, request_id: str) -> bool:
        request = self._requests.pop(request_id, None)
        if request is None:
            return False
        request.cancelled.set()
        return True

    def cancel_all(self, reason: str = "The current file changed; drag the asset again") -> None:
        self._epoch += 1
        requests = tuple(self._requests.values())
        self._requests.clear()
        for request in requests:
            request.cancelled.set()
            self._dispatch(lambda request=request: request.on_error(reason))

    def close(self) -> None:
        self._closed = True
        self.cancel_all("Generation history has been closed")
        self._sources.clear()
        if self._owns_executor:
            self._executor.shutdown(wait=False, cancel_futures=True)
