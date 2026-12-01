"""Persistent local generation history shown in a floating workspace window."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Callable

from slimgui import imgui

from .online_history_assets import HistoryAccount, OnlineHistoryAssetResolver, history_media_kind
from .online_history_selection import OnlineHistorySelection, Rect, contains, ordered_rect
from ..account import Account
from ..account.credential import Credential
from ..assets.paths import app_data_dir
from ..assets.ui import managed_file_exists
from ..clients.history import StudioHistory, StudioHistoryItem
from ..clients.history.generation_store import read_generation_records
from ..clients.history.online import (
    OnlineHistoryError,
    OnlineHistoryItem,
    OnlineHistoryPage,
    cached_preview_output,
    cache_preview,
    fetch_history_detail,
    fetch_history_page,
    fetch_model_history_rows,
    filtered_model_history_page,
    generation_prompt,
    history_results_with_list_fallback,
    history_cost,
    identify_splat_rows,
    local_history_is_complete,
    materialize_results,
    resolve_history_page_input,
    validate_primary_result,
)
from ..core.common import GenerationType
from ..core.exception import AuthFailedException, ToeknExpiredException
from ..core.task_spec import TaskSpec
from ..core.source_locations import result_source_locations
from ..core.splat import TRIPO_SPLAT_MODEL_NAME, is_splat_path
from ..descriptors.asset_list import draw_asset_type_badge
from ..gui.app.themes import get_theme
from ..gui.task_status_text import task_state_text
from .. import task_status
from ..gui.app.style_scopes import push_checkbox, push_combo_child_content, push_text_input
from ..gui.controls import Button, Dropdown, dropdown_style, text_button_style
from ..gui.asset_card import (
    asset_card_layout, draw_asset_card_background,
    draw_asset_card_checkbox, draw_asset_card_selection,
)
from ..gui.asset_drag import asset_drag_source, get_asset_drag
from ..gui.components.banner import BannerSpec, BannerTone, draw_banner
from ..gui.components.loading_spinner import draw_loading_spinner
from ..gui.material_symbols import material_icon
from ..gui.asset_drag_payload import AssetDragPayload, bundle_asset_payloads
from ..gui.paint import draw_ellipsized_text, draw_smooth_rect_filled
from ..gui.texture import TexturePool
from ..gui.video_preview import VideoThumbnailCache
from ..gui.tooltip import BLENDER_TOOLTIP_DELAY_MS, clear_hover_delay, draw_item_tooltip, draw_text_tooltip
from ..gui.widgets import CustomWidgets, control_height, mouse_hovering_rect
from ...i18n import _T
from ...logger import logger
from ...timer import Timer
from ...utils import get_pref

if TYPE_CHECKING:
    from ..panels.app import AIStudio


_TYPE_MAP = {
    "API_MART_IMAGE": GenerationType.IMAGE,
    "TRIPO_IMAGE": GenerationType.IMAGE,
    "API_MART_VIDEO": GenerationType.VIDEO,
    "TRIPO_MODEL": GenerationType.MODEL,
    "AUDIO_GEN_ASYNC": GenerationType.AUDIO,
    "AUDIO_GENERATION_ASYNC": GenerationType.AUDIO,
    "MUSIC_GEN_ASYNC": GenerationType.AUDIO,
    "TEXT_TO_SPEECH_ASYNC": GenerationType.AUDIO,
    "TEXT_CHAT_SYNC": GenerationType.TEXT,
}
_BADGE_MAP = {
    "API_MART_IMAGE": "image",
    "TRIPO_IMAGE": "image",
    "API_MART_VIDEO": "video",
    "TRIPO_MODEL": "model",
    "AUDIO_GEN_ASYNC": "audio",
    "AUDIO_GENERATION_ASYNC": "audio",
    "MUSIC_GEN_ASYNC": "audio",
    "TEXT_TO_SPEECH_ASYNC": "audio",
    "TEXT_CHAT_SYNC": "text",
}
_STATE_LABELS = {
    "PENDING": task_status.QUEUED,
    "RUNNING": task_status.GENERATING,
    "SUCCESS": task_status.COMPLETED,
    "FAILED": task_status.FAILED,
    "UNKNOWN": "Unknown",
}
_LOCAL_API_TYPES = {
    GenerationType.IMAGE: "API_MART_IMAGE",
    GenerationType.VIDEO: "API_MART_VIDEO",
    GenerationType.MODEL: "TRIPO_MODEL",
    GenerationType.SPLAT: "TRIPO_MODEL",
    GenerationType.AUDIO: "AUDIO_GEN_ASYNC",
    GenerationType.TEXT: "TEXT_CHAT_SYNC",
}
_LOCAL_STATE_MAP = {
    StudioHistoryItem.STATUS_PENDING: "PENDING",
    StudioHistoryItem.STATUS_PREPARING: "PENDING",
    StudioHistoryItem.STATUS_RUNNING: "RUNNING",
    StudioHistoryItem.STATUS_PROCESSING: "RUNNING",
    StudioHistoryItem.STATUS_SUBMITTED: "UNKNOWN",
    StudioHistoryItem.STATUS_UNKNOWN: "UNKNOWN",
    StudioHistoryItem.STATUS_SUCCESS: "SUCCESS",
    StudioHistoryItem.STATUS_FAILED: "FAILED",
    StudioHistoryItem.STATUS_CANCELLED: "FAILED",
}
_LOCAL_FILTER_TYPES = {
    GenerationType.IMAGE: "IMAGE",
    GenerationType.VIDEO: "VIDEO",
    GenerationType.MODEL: "MODEL",
    GenerationType.SPLAT: "SPLAT",
    GenerationType.AUDIO: "AUDIO",
    GenerationType.TEXT: "TEXT",
}
_SELECTION_PARTIAL_ICON = "history/selection_partial"


def _created_timestamp(value: str) -> float:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return 0.0


def _pagination_summary(
    current_page: int,
    total_pages: int,
    total_count: int,
) -> str:
    page_label = _T("Page {page} of {total}").format(
        page=current_page,
        total=total_pages,
    )
    count_label = _T("Total generations: {count}").format(
        count=max(0, total_count),
    )
    return f"{page_label}  {count_label}"


def _asset_history_pull_states(
    items: tuple[OnlineHistoryItem, ...],
    history: StudioHistory,
    *,
    require_complete: bool = False,
) -> dict[str, str]:
    """Derive local card status from persisted Asset Workshop membership.

    The local projection may label any matching record as present, but the
    remote add action must only suppress records whose primary files are still
    complete.  This keeps a deleted/empty local output eligible for retry.
    """
    states: dict[str, str] = {}
    for item in items:
        if item.state != "SUCCESS":
            continue
        existing = history.find_by_task_identity(item.query.identity)
        if existing is None:
            continue
        if require_complete and not OnlineGenerationHistory._local_result_complete(
            existing, item.api_type, expect_splat=item.is_splat,
        ):
            continue
        states[item.query.identity] = "added"
    return states


def _history_header_should_wrap(
    available: float,
    gap: float,
    filter_width: float,
    selection_width: float,
) -> bool:
    """Put selection actions below filters when the two fixed groups do not fit."""
    return available < filter_width + gap + selection_width


def _history_grid_layout(
    available: float,
    preferred_width: float,
    gap: float,
    *,
    minimum_width: float = 180.0,
) -> tuple[int, float]:
    """Match bench density and add columns before allowing oversized cards."""
    available = max(1.0, available)
    preferred_width = max(1.0, preferred_width)
    minimum_width = max(1.0, min(preferred_width, minimum_width))
    columns = max(1, int((available + gap) // (minimum_width + gap)))
    card_width = min(preferred_width, max(1.0, (available - gap * (columns - 1)) / columns))
    return columns, card_width


def _pagination_widths(
    available: float,
    spacing: float,
    desired_label: float,
    desired_button: float,
    desired_jump: float,
    desired_size: float,
    *,
    minimum_label: float = 44.0,
    minimum_size: float = 76.0,
) -> tuple[bool, float, float, float, float]:
    """Fit the footer while keeping both navigation buttons visible."""
    minimum_button = 70.0
    minimum_jump = 64.0
    minimum_full = (
        minimum_label
        + minimum_jump
        + minimum_size
        + minimum_button * 2.0
        + spacing * 4.0
    )
    if available < minimum_full:
        button = min(
            desired_button,
            max(1.0, (available - minimum_label - spacing * 2.0) * 0.5),
        )
        label = max(1.0, available - button * 2.0 - spacing * 2.0)
        return True, label, 0.0, 0.0, button

    label = desired_label
    button = desired_button
    jump = desired_jump
    size = max(desired_size, minimum_size)
    shortage = max(
        0.0,
        label + jump + size + button * 2.0 + spacing * 4.0 - available,
    )
    reduction = min(shortage, label - minimum_label)
    label -= reduction
    shortage -= reduction
    reduction = min(button - minimum_button, shortage * 0.5)
    button -= reduction
    shortage -= reduction * 2.0
    reduction = min(shortage, jump - minimum_jump)
    jump -= reduction
    shortage -= reduction
    size -= min(shortage, size - minimum_size)
    return False, label, jump, size, button


class OnlineGenerationHistory:
    PAGE_SIZES = (20, 30, 40, 50)
    PAGE_SIZE_OPTIONS = tuple((str(value), str(value)) for value in PAGE_SIZES)
    STATE_OPTIONS = (
        ("", "All states"),
        ("SUCCESS", "Completed"),
        ("PENDING", task_status.QUEUED),
        ("RUNNING", task_status.GENERATING),
        ("FAILED", "Failed"),
    )
    TYPE_OPTIONS = (
        ("", "All types"),
        ("IMAGE", "Image"),
        ("VIDEO", "Video"),
        ("MODEL", "3D Model"),
        ("SPLAT", "Gaussian Splat"),
        ("AUDIO", "Audio"),
    )
    HISTORY_SOURCE_OPTIONS = (
        ("ONLINE", "Online history"),
        ("LOCAL", "Local history"),
    )

    def __init__(self, app: "AIStudio") -> None:
        self.app = app
        self.cache_root = app_data_dir() / "online_history"
        self.page: OnlineHistoryPage | None = None
        self.loading = False
        self.error = ""
        self._local_fallback = False
        self._loaded_token = ""
        self._loaded_account = HistoryAccount("", Credential(token=""))
        # The Gaussian Splat filter exposes the remote source. Integration
        # tests can also exercise the other server filters.
        self._online_test_mode = False
        self._requested_page = 1
        self._local_revision = -1
        self._generation = 0
        self._account_generation = 0
        self._refresh_cancel = Event()
        self._model_rows: tuple[OnlineHistoryItem, ...] | None = None
        self._model_rows_state = ""
        self._preview_paths: dict[str, str] = {}
        self._preview_pending: set[str] = set()
        # A failed cache/decode must not be resubmitted from every draw pass.
        # Keep the URL with the tombstone so a refreshed signed URL can retry
        # without requiring an account change.
        self._preview_failures: dict[str, str] = {}
        self._pull_states: dict[str, str] = {}
        self._local_items: dict[str, StudioHistoryItem] = {}
        self._page_jump = "1"
        self.selection = OnlineHistorySelection()
        self._selection_scope: tuple[str, str, int, int, str, str] | None = None
        self.keyboard_owned = False
        self.pointer_owned = False
        self._card_rects: dict[str, Rect] = {}
        self._list_rect: Rect = ((0.0, 0.0), (0.0, 0.0))
        self._selection_toolbar_rects: dict[str, Rect] = {}
        self.control_rects: dict[str, Rect] = {}
        self._grid_origin: tuple[float, float] | None = None
        self._grid_columns = 1
        self._grid_gap = 0.0
        self._grid_row_h = 0.0
        self._context_req_id = ""
        self._context_target_id = ""
        preferences = get_pref()
        stored_page_size = int(getattr(preferences, "online_history_page_size", 20))
        self.page_size = stored_page_size if stored_page_size in self.PAGE_SIZES else 20
        stored_state = str(getattr(preferences, "online_history_state", "SUCCESS"))
        valid_states = {value for value, _label in self.STATE_OPTIONS}
        self.state_filter = stored_state if stored_state in valid_states else "SUCCESS"
        self.history_source = "LOCAL"
        stored_type = str(getattr(preferences, "online_history_gen_type", ""))
        valid_types = {value for value, _label in self.TYPE_OPTIONS}
        self.gen_type_filter = stored_type if stored_type in valid_types else ""
        self.preview_size = min(
            360.0,
            max(140.0, float(getattr(preferences, "online_history_preview_size", 220.0))),
        )
        self._selection_button_theme = None
        self._selection_add_button: Button | None = None
        self._filter_dropdowns: dict[str, Dropdown] = {}
        self._executor = ThreadPoolExecutor(
            max_workers=3,
            thread_name_prefix="InfHeartOS-OnlineHistory",
        )
        self._closed = False
        self._assets = OnlineHistoryAssetResolver(
            self.cache_root,
            self._current_account,
            Timer.put,
            self._remember_materialized,
        )

    @staticmethod
    def _current_account() -> HistoryAccount:
        account = Account.get_instance()
        return HistoryAccount(
            str(account.base_url), account.backend_credential, str(account.account_id or ""),
            scope=account.session_scope,
            service_scope=account.service_scope.service_key,
        )

    def request_resolve(
        self,
        payload: AssetDragPayload,
        on_success: Callable[[AssetDragPayload], None],
        on_error: Callable[[str], None],
    ) -> str:
        return self._assets.request_resolve(payload, on_success, on_error)

    def cancel_resolve(self, request_id: str) -> bool:
        return self._assets.cancel_resolve(request_id)

    def invalidate_file(self) -> None:
        self._account_generation += 1
        self._model_rows = None
        self._preview_paths.clear()
        self._preview_pending.clear()
        self._preview_failures.clear()
        self._pull_states.clear()
        self._assets.cancel_all()
        self.selection.clear()
        self.cancel_selection_gesture()

    def cancel_selection_gesture(self) -> None:
        if self.selection.gesture_active:
            self.selection.cancel()
        self.keyboard_owned = False
        self.pointer_owned = False

    def _remember_materialized(
        self, item: OnlineHistoryItem, outputs: list[tuple[str, str]], prompt: str,
    ) -> None:
        preview = self._preview_paths.get(item.query.identity, "")
        if item.preview_type == "IMAGE" and preview and Path(preview).is_file():
            if not any(mime.startswith("image/") for mime, _path in outputs):
                outputs = [*outputs, ("image/" + Path(preview).suffix.lstrip("."), preview)]
        self._finish_pull(self._account_generation, item, outputs, prompt, "", notify=False)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._refresh_cancel.set()
        self.cancel_selection_gesture()
        self._generation += 1
        self._account_generation += 1
        self._assets.close()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def refresh(self, page: int = 1, *, reuse_model_rows: bool = False) -> None:
        account = Account.get_instance()
        token = account.session_key if account.logged_in else ""
        account_snapshot = self._current_account()
        self._requested_page = max(1, int(page))
        scope = (self.history_source, account_snapshot.owner, self._requested_page, self.page_size,
                 self.state_filter, self.gen_type_filter)
        if scope != self._selection_scope:
            self.selection.sync((), reset=True)
            self._selection_scope = scope
        else:
            self.cancel_selection_gesture()
        token_changed = account_snapshot != self._loaded_account
        self._loaded_token = token
        self._loaded_account = account_snapshot
        self._generation += 1
        self._refresh_cancel.set()
        self._refresh_cancel = Event()
        if token_changed or not reuse_model_rows:
            self._model_rows = None
        if token_changed:
            self._account_generation += 1
            self._local_fallback = False
            self.page = None
            self._preview_paths.clear()
            self._preview_pending.clear()
            self._preview_failures.clear()
            self._pull_states.clear()
            self._local_items.clear()
        else:
            # ``refresh`` is the explicit retry boundary for a failed preview.
            # Do not clear this from the draw path; otherwise a failed worker
            # would be queued again on every frame.
            self._preview_failures.clear()
        self._assets.sync_account()
        self.error = ""
        if (self.history_source == "ONLINE" or self._online_test_mode) and token:
            self.loading = True
            generation = self._generation
            base_url = str(account.base_url)
            _source, _owner, requested_page, requested_size, requested_state, requested_type = scope
            cancel = self._refresh_cancel
            if requested_type in {"MODEL", "SPLAT"} and self._model_rows is not None and self._model_rows_state == requested_state:
                result = filtered_model_history_page(self._model_rows, requested_page, requested_size, splats=requested_type == "SPLAT")
                self._finish_refresh(generation, result, "")
                return

            known_splat_ids = (
                self._known_splat_ids(account_snapshot)
                if requested_type in {"MODEL", "SPLAT", ""} else frozenset()
            )

            def worker() -> None:
                try:
                    if requested_type in {"MODEL", "SPLAT"}:
                        rows = fetch_model_history_rows(base_url, account_snapshot.credential, state=requested_state,
                                                        known_splat_ids=known_splat_ids, cancelled=cancel.is_set)
                        if not cancel.is_set():
                            owned = tuple(replace(item, scope=account_snapshot.scope) for item in rows)
                            Timer.put((self._finish_model_refresh, generation, requested_state, owned))
                    else:
                        result = fetch_history_page(base_url, account_snapshot.credential, page=requested_page,
                                                    page_size=requested_size, state=requested_state, gen_type=requested_type)
                        items = result.items
                        if not requested_type and not cancel.is_set():
                            items = identify_splat_rows(
                                base_url, account_snapshot.credential, items, known_splat_ids, cancelled=cancel.is_set,
                            )
                        result = replace(result, items=tuple(replace(item, scope=account_snapshot.scope) for item in items))
                        Timer.put((self._finish_refresh, generation, result, ""))
                except Exception as exc:
                    logger.warning("Online generation history refresh failed: %s", exc)
                    # A ``-4`` reply means the key is unusable everywhere; the account signs out once.
                    if isinstance(exc, OnlineHistoryError) and isinstance(
                        exc.backend_error, (AuthFailedException, ToeknExpiredException)
                    ):
                        account.reject_scope(account_snapshot.scope, account_snapshot.credential.fingerprint, exc.backend_error)
                    Timer.put((self._finish_refresh, generation, None, str(exc)))

            self._executor.submit(worker)
            return
        self.loading = False
        # Local mode reads the independent generation-history index.  It is not
        # the Asset Workshop list and therefore survives its deletions.
        self._set_local_fallback(force=True)

    @staticmethod
    def _known_splat_ids(account: HistoryAccount) -> frozenset[str]:
        if account.scope is None:
            return frozenset()
        scope = account.scope.to_dict()
        try:
            records = read_generation_records()
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.warning("Unable to read local generation types: %s", exc)
            return frozenset()
        return frozenset(
            str(record["task_id"]) for record in records
            if record.get("task_id") and record.get("scope") == scope
            and isinstance(record.get("spec"), dict)
            and record["spec"].get("generation_type") == GenerationType.SPLAT.value
        )

    def _finish_model_refresh(self, generation: int, state: str, rows: tuple[OnlineHistoryItem, ...]) -> None:
        if self._closed or generation != self._generation:
            return
        self._model_rows = rows
        self._model_rows_state = state
        result = filtered_model_history_page(rows, self._requested_page, self.page_size, splats=self.gen_type_filter == "SPLAT")
        self._finish_refresh(generation, result, "")

    def _finish_refresh(
        self,
        generation: int,
        page: OnlineHistoryPage | None,
        error: str,
    ) -> None:
        if self._closed or generation != self._generation:
            return
        if self._loaded_account != self._current_account():
            self.refresh()
            return
        self.loading = False
        history = StudioHistory.get_instance()
        local_page = (
            self._local_history_page()
            if page is not None and not page.items
            else None
        )
        remote_empty_with_local_history = bool(local_page and local_page.items)
        self._local_fallback = (page is None and bool(error)) or remote_empty_with_local_history
        if self._local_fallback:
            # A failed or retired remote refresh replaces the previous remote
            # projection; stale preview/pull state must not leak into the local
            # snapshot.  Some retired deployments answer 200 with an empty
            # list, so a matching local page is a second offline signal.
            self._preview_paths.clear()
            self._preview_failures.clear()
            self._pull_states.clear()
        if remote_empty_with_local_history:
            self.page = local_page
        elif page is not None:
            self.page = page
        else:
            self.page = self._local_history_page()
        self.error = error if page is not None and not remote_empty_with_local_history else (
            "Online history is unavailable; showing local history"
            if self.page.items
            else error
        )
        if self.page is not None:
            if page is not None and not remote_empty_with_local_history:
                self._page_jump = str(page.page)
            elif self._local_fallback:
                self._page_jump = str(self.page.page)
            if self._local_fallback:
                self._local_revision = history.revision
            self.selection.sync(item.query.identity for item in self.page.items)
            if self._local_fallback:
                self._pull_states.clear()
            # Refreshing the online page must also notice records that were
            # added from another history window.  Keep an in-flight pull
            # state authoritative until its callback completes.
            membership = _asset_history_pull_states(
                tuple(self.page.items), history, require_complete=True
            )
            for item in self.page.items:
                req_id = item.query.identity
                if self._pull_states.get(req_id) == "pulling":
                    continue
                if req_id in membership:
                    self._pull_states[req_id] = membership[req_id]
                elif self._pull_states.get(req_id) == "added":
                    self._pull_states.pop(req_id, None)
            for item in self.page.items:
                asset_item = history.find_by_task_identity(item.query.identity)
                existing = asset_item or self._local_items.get(item.query.identity)
                self._assets.register(
                    item, tuple(existing.outputs) if existing is not None else (),
                    source_locations=result_source_locations(existing.spec.source_locations, item.req_id) if existing is not None else None,
                )
                if self._local_fallback and existing is not None:
                    _preview_type, preview_path = self._local_output_preview(existing)
                    if preview_path:
                        self._preview_paths[item.query.identity] = preview_path

    @staticmethod
    def _local_output_preview(item: StudioHistoryItem) -> tuple[str, str]:
        if item.generation_type == GenerationType.SPLAT:
            path, _is_input = item.get_splat_cover()
            return ("IMAGE", path) if path else ("", "")
        outputs = item.outputs or ()
        image_path = ""
        for output in outputs:
            if not isinstance(output, (list, tuple)) or len(output) < 2:
                continue
            mime_type, path = str(output[0]), str(output[1])
            if mime_type.startswith("image/"):
                image_path = path
                break
        # A model result may carry an image cover alongside the model file;
        # prefer that still for the card instead of trying to texture a GLB.
        if item.generation_type in (GenerationType.IMAGE, GenerationType.MODEL) and image_path:
            return "IMAGE", image_path
        for output in outputs:
            if not isinstance(output, (list, tuple)) or len(output) < 2:
                continue
            mime_type, path = str(output[0]), str(output[1])
            if mime_type.startswith("video/"):
                return "VIDEO", path
            if mime_type.startswith("model/"):
                return "MODEL", path
        if image_path:
            return "IMAGE", image_path
        return "", ""

    def _local_history_page(self) -> OnlineHistoryPage:
        """Project the independent file-global index into browser records.

        This is a display fallback only. It never turns local records back
        into online records or attempts a download.
        """
        projected: list[OnlineHistoryItem] = []
        self._local_items = {}
        try:
            records = read_generation_records()
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.warning("读取本地生成历史失败: %s", exc)
            records = []
        items: list[StudioHistoryItem] = []
        for record in records:
            try:
                item = StudioHistoryItem.load(record)
            except (AttributeError, TypeError, ValueError, OverflowError):
                logger.warning("忽略损坏的本地生成历史记录")
                continue
            if item is not None:
                items.append(item)
        for item in items:
            if item.scope is not None and item.scope != self._loaded_account.scope:
                continue
            api_type = _LOCAL_API_TYPES.get(item.generation_type, "")
            state = "SUCCESS" if item.is_success() else _LOCAL_STATE_MAP.get(item.status, "UNKNOWN")
            if self.state_filter and state != self.state_filter:
                continue
            if self.gen_type_filter and _LOCAL_FILTER_TYPES.get(item.generation_type, "") != self.gen_type_filter:
                continue
            preview_type, _preview_path = self._local_output_preview(item)
            try:
                timestamp = float(item.timestamp or item.created_at)
                create_time = (
                    datetime.fromtimestamp(timestamp).isoformat()
                    if math.isfinite(timestamp) and timestamp > 0 else ""
                )
            except (TypeError, OverflowError, OSError, ValueError):
                create_time = ""
            req_id = item.task_id or f"local-{item.index}"
            identity = item.query.identity if item.task_id else req_id
            self._local_items[identity] = item
            coin_price = history_cost(item.actual_cost if item.actual_cost is not None else item.estimated_cost)
            try:
                used_time = max(0, int(item.elapsed_time))
            except (TypeError, ValueError, OverflowError):
                used_time = 0
            projected.append(
                OnlineHistoryItem(
                    req_id=req_id,
                    scope=item.scope,
                    api_type=api_type,
                    model_id=item.model,
                    model_display_name=item.model,
                    coin_price=coin_price,
                    state=state,
                    used_time=used_time,
                    message=item.get_prompt(),
                    create_time=create_time,
                    preview_url="",
                    preview_type=preview_type,
                    result_type="SPLAT" if item.generation_type == GenerationType.SPLAT else "",
                    credits_consumed=item.actual_cost,
                )
            )
        total_pages = max(1, (len(projected) + self.page_size - 1) // self.page_size)
        page_number = min(max(1, self._requested_page), total_pages)
        start = (page_number - 1) * self.page_size
        visible = tuple(projected[start:start + self.page_size])
        return OnlineHistoryPage(visible, len(projected), page_number, self.page_size)

    def _set_local_fallback(self, *, force: bool = False) -> None:
        history = StudioHistory.get_instance()
        if (
            not force
            and self._local_fallback
            and self.page is not None
            and self._local_revision == history.revision
        ):
            return
        self._local_fallback = True
        self.page = self._local_history_page()
        self._page_jump = str(self.page.page)
        self._local_revision = history.revision
        self.selection.sync(item.query.identity for item in self.page.items)
        self._pull_states.clear()
        self._pull_states.update(
            _asset_history_pull_states(
                tuple(self.page.items),
                history,
                require_complete=True,
            )
        )
        for item in self.page.items:
            generation_item = self._local_items.get(item.query.identity)
            if generation_item is None:
                continue
            _preview_type, preview_path = self._local_output_preview(generation_item)
            if preview_path:
                self._preview_paths[item.query.identity] = preview_path
            self._assets.register(
                item,
                tuple(generation_item.outputs),
                source_locations=result_source_locations(generation_item.spec.source_locations, item.req_id),
            )

    def _ensure_loaded(self) -> None:
        account = Account.get_instance()
        token = account.session_key if account.logged_in else ""
        history = StudioHistory.get_instance()
        if self._loaded_account != self._current_account():
            # Logout/login transitions must refresh the local projection too;
            # otherwise a local restore can be rejected by the stale account
            # guard in _finish_pull even though the selected files are local.
            self.refresh()
            return
        if not token:
            # A local-only account is the steady state after the first
            # projection.  Do not call the fallback path on every draw: the
            # workshop history revision changes when a local card is deleted,
            # so only a genuinely new revision (or an empty projection) needs
            # to rebuild the page and its asset registrations.
            if (
                not self._local_fallback
                or self.page is None
                or self._local_revision != history.revision
            ):
                self._set_local_fallback()
            return
        if self._local_fallback and self._local_revision != history.revision:
            self._set_local_fallback()
            return
        if self._loaded_account != self._current_account() or (token and self.page is None and not self.loading and not self.error):
            self.refresh()

    def _ensure_preview(self, item: OnlineHistoryItem) -> str:
        cached = self._preview_paths.get(item.query.identity, "")
        if cached and managed_file_exists(Path(cached)):
            self._preview_failures.pop(item.query.identity, None)
            return cached
        failed_url = self._preview_failures.get(item.query.identity)
        if failed_url == item.preview_url:
            return ""
        if failed_url is not None:
            # The service may rotate signed URLs while keeping the same task
            # id.  A different URL is a new cache attempt.
            self._preview_failures.pop(item.query.identity, None)
        if (
            item.preview_type not in {"IMAGE", "VIDEO"}
            or not item.preview_url
            or item.query.identity in self._preview_pending
        ):
            return ""
        self._preview_pending.add(item.query.identity)
        generation = self._generation
        cache_root = self.cache_root / self._assets.owner

        def worker() -> None:
            path = ""
            try:
                cached_path = cache_preview(item, cache_root)
                path = cached_path.as_posix() if cached_path else ""
            except Exception as exc:
                logger.debug("Unable to cache online history preview %s: %s", item.query.identity, exc)
            Timer.put((self._finish_preview, generation, item.query.identity, path, item.preview_url))

        self._executor.submit(worker)
        return ""

    def _finish_preview(
        self,
        generation: int,
        req_id: str,
        path: str,
        preview_url: str = "",
    ) -> None:
        self._preview_pending.discard(req_id)
        if self._closed or generation != self._generation:
            return
        if path:
            self._preview_paths[req_id] = path
            self._preview_failures.pop(req_id, None)
        elif preview_url:
            self._preview_failures[req_id] = preview_url

    def _selected_items(
        self,
        keys: tuple[str, ...] | None = None,
        *,
        successful_only: bool = False,
        supported_only: bool = False,
        exclude_added: bool = False,
    ) -> tuple[OnlineHistoryItem, ...]:
        keys = self.selection.selected if keys is None else keys
        if not keys:
            return ()
        items = {item.query.identity: item for item in self.page.items} if self.page else {}
        if any(key not in items for key in keys):
            raise ValueError("This history asset is no longer available; refresh generation history")
        selected = tuple(items[key] for key in keys)
        if successful_only:
            selected = tuple(item for item in selected if item.state == "SUCCESS")
        elif any(item.state != "SUCCESS" for item in selected):
            raise ValueError("The selection contains unfinished or failed generations; select completed results")
        if supported_only:
            selected = tuple(item for item in selected if item.api_type in _TYPE_MAP)
        if exclude_added:
            selected = tuple(
                item
                for item in selected
                if self._pull_states.get(item.query.identity) not in {"added", "pulling"}
            )
        return selected

    def freeze_selected_payload(self, req_id: str) -> AssetDragPayload | None:
        """Freeze a batch while silently leaving failed records out of it."""
        keys = self.selection.drag_keys(req_id)
        items = self._selected_items(keys, successful_only=True)
        if not items:
            return None
        payloads = tuple(self._assets.payload(item.query.identity, self._preview_paths.get(item.query.identity, ""))
                         for item in items)
        if any(payload is None for payload in payloads):
            raise ValueError("The selection contains results that cannot be dragged as assets")
        return bundle_asset_payloads(payloads)

    def pull_selected(self) -> None:
        try:
            completed = self._selected_items(successful_only=True)
            if not completed:
                raise ValueError("The selection contains no completed generations")
            supported = tuple(item for item in completed if item.api_type in _TYPE_MAP)
            if not supported:
                raise ValueError("The selection contains unsupported generation results")
            # A mixed selection is intentionally non-atomic: already added or
            # currently pulling records are skipped, while every other
            # completed record is submitted in the same click.
            items = tuple(
                item
                for item in supported
                if self._pull_states.get(item.query.identity) not in {"added", "pulling"}
            )
            if not items:
                return
            if (
                not self._local_fallback
                and any(
                    history_media_kind(item)
                    and self._assets.payload(item.query.identity) is None
                    for item in items
                )
            ):
                raise ValueError("This history asset is no longer available; refresh generation history")
        except ValueError as exc:
            self.app.push_error_message(_T(str(exc)))
            return
        for item in items:
            self.pull(item)

    @staticmethod
    def _local_result_complete(existing: StudioHistoryItem | None, api_type: str, *, expect_splat: bool = False) -> bool:
        try:
            if existing is None or not local_history_is_complete(
                existing.outputs, api_type, existing.get_prompt(), require_prompt=False, expect_splat=expect_splat,
            ):
                return False
            if expect_splat or api_type == "TRIPO_MODEL":
                splats = [Path(path) for _mime, path in existing.outputs if is_splat_path(path)]
                if splats:
                    return any(path.is_file() and path.stat().st_size > 0 for path in splats)
            return all(Path(path).is_file() and Path(path).stat().st_size > 0
                       for _mime, path in existing.outputs)
        except (AttributeError, OSError, TypeError, ValueError):
            return False

    def pull(self, item: OnlineHistoryItem) -> None:
        if (
            item.state != "SUCCESS"
            or self._pull_states.get(item.query.identity) == "pulling"
        ):
            return
        existing = StudioHistory.get_instance().find_by_task_identity(item.query.identity)
        if self._local_result_complete(existing, item.api_type, expect_splat=item.is_splat):
            self._pull_states[item.query.identity] = "added"
            self.app.push_info_message(_T("Already in Asset Craft Bench history"))
            return
        if self._local_fallback and not self._online_test_mode:
            local_item = self._local_items.get(item.query.identity)
            if local_item is None or not self._local_result_complete(local_item, item.api_type, expect_splat=item.is_splat):
                self._pull_states[item.query.identity] = "error"
                self.app.push_error_message(
                    _T("This history asset is no longer available; refresh generation history")
                )
                return
            self._finish_pull(
                self._account_generation,
                item,
                list(local_item.outputs),
                local_item.get_prompt(),
                "",
            )
            return
        account = Account.get_instance()
        snapshot = self._current_account()
        if item.scope != snapshot.scope:
            self.app.push_error_message(_T("This history asset is no longer available; refresh generation history"))
            return
        credential = snapshot.credential
        if not credential:
            self.app.push_error_message(_T("Sign in to pull generation results"))
            return
        if history_media_kind(item):
            payload = self._assets.payload(item.query.identity, self._preview_paths.get(item.query.identity, ""))
            if payload is None:
                self.app.push_error_message(_T("This history asset is no longer available; refresh generation history"))
                return
            self._pull_states[item.query.identity] = "pulling"

            def success(_payload: AssetDragPayload) -> None:
                self.app.push_success_message(_T("Added to Asset Craft Bench history"))

            def failed(error: str) -> None:
                self._pull_states[item.query.identity] = "error"
                self.app.push_error_message(_T("Could not pull generation: {error}").format(error=_T(error)))

            self.request_resolve(payload, success, failed)
            return
        base_url = snapshot.base_url
        account_generation = self._account_generation
        self._pull_states[item.query.identity] = "pulling"

        def worker() -> None:
            try:
                detail = fetch_history_detail(base_url, credential, item.query)
                prompt = generation_prompt(detail, item.api_type)
                resources = history_results_with_list_fallback(detail, item)
                outputs = materialize_results(resources, item.req_id, self.cache_root, scope=item.scope, expect_splat=item.is_splat)
                validate_primary_result(outputs, item.api_type, expect_splat=item.is_splat)
                preview = cached_preview_output(item, self.cache_root)
                if preview is not None and not any(mime.startswith("image/") for mime, _path in outputs):
                    outputs.append(preview)
                Timer.put((self._finish_pull, account_generation, item, outputs, prompt, ""))
            except Exception as exc:
                logger.warning("Unable to pull online generation %s: %s", item.query.identity, exc)
                Timer.put((self._finish_pull, account_generation, item, None, "", str(exc)))

        self._executor.submit(worker)

    def _finish_pull(
        self,
        account_generation: int,
        online: OnlineHistoryItem,
        outputs: list[tuple[str, str]] | None,
        prompt: str,
        error: str,
        *,
        notify: bool = True,
    ) -> None:
        if self._closed or account_generation != self._account_generation:
            return
        # The browser may be hidden while login changes, so its refresh epoch
        # alone cannot authorize a delayed result to publish into local history.
        if self._loaded_account != self._current_account():
            return
        if error or not outputs:
            self._pull_states[online.query.identity] = "error"
            self.app.push_error_message(
                _T("Could not pull generation: {error}").format(error=_T(error))
            )
            return
        history = StudioHistory.get_instance()
        item = history.find_by_task_identity(online.query.identity)
        is_splat = online.is_splat or (
            online.api_type == "TRIPO_MODEL" and any(is_splat_path(path) for _mime, path in outputs)
        )
        generation_type = GenerationType.SPLAT if is_splat else _TYPE_MAP.get(online.api_type, GenerationType.UNKNOWN)
        created_at = _created_timestamp(online.create_time)
        if item is None:
            model_name = online.model_display_name or online.model_id
            if is_splat and not model_name:
                model_name = TRIPO_SPLAT_MODEL_NAME
            item = StudioHistoryItem()
            item.task_id = online.req_id
            item.scope = online.scope
            item.spec = TaskSpec(
                model_name=model_name if is_splat else online.model_id or online.model_display_name,
                model_id=online.model_id,
                generation_type=generation_type,
                params={"prompt": prompt} if prompt else {},
                source_locations=(payload.source_locations if (payload := self._assets.payload(online.query.identity)) is not None else []),
            )
            item.model = model_name
            item.created_at = created_at
            item.started_at = created_at
            history.add(item, save=False)
        elif prompt:
            item.spec.params["prompt"] = prompt
        item.outputs = list(outputs)
        if is_splat:
            item.spec.generation_type = GenerationType.SPLAT.value
            item._cached_gen_type = None
            if online.credits_consumed is not None:
                item.actual_cost = online.credits_consumed
        item.status = StudioHistoryItem.STATUS_SUCCESS
        item.progress = 100.0
        item.error_message = ""
        item.elapsed_time = float(online.used_time)
        if not is_splat or item.estimated_cost is None:
            item.estimated_cost = online.coin_price
        item.finished_at = created_at + online.used_time if created_at else 0.0
        item.timestamp = item.finished_at or created_at
        history.update_item(item)
        self._pull_states[online.query.identity] = "added"
        if notify:
            self.app.push_success_message(_T("Added to Asset Craft Bench history"))

    def draw(self, unit: Callable[[float], float]) -> None:
        self._ensure_loaded()
        account = Account.get_instance()
        theme = get_theme()
        imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, theme.radius.card)
        imgui.push_style_var(imgui.StyleVar.CHILD_BORDER_SIZE, 0.0)
        imgui.push_style_var(
            imgui.StyleVar.WINDOW_PADDING,
            (max(6.0, unit(8)), max(6.0, unit(8))),
        )
        imgui.push_style_color(imgui.Col.CHILD_BG, (0.0, 0.0, 0.0, 0.0))
        imgui.push_style_color(imgui.Col.BORDER, theme.palette.border)
        opened = imgui.begin_child(
            "##OnlineGenerationHistorySurface",
            (0.0, 0.0),
            imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING,
            imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE,
        )
        try:
            if not opened:
                return
            if not account.logged_in and not self._local_fallback:
                if draw_banner("##OnlineHistorySignIn",
                               BannerSpec(_T("Sign in to view generation history"),
                                          icon=material_icon("verified"), action=_T("Sign in")),
                               imgui.get_content_region_avail()[0], unit=unit(1.0)):
                    self.app.settings_panel.open_unified("account")
                return
            self._draw_content(unit)
        finally:
            imgui.end_child()
            imgui.pop_style_color(2)
            imgui.pop_style_var(3)

    def _draw_content(self, unit: Callable[[float], float]) -> None:
        self._draw_header_row(unit)
        if self.gen_type_filter == "SPLAT":
            source_width = min(imgui.get_content_region_avail()[0],
                               self._dropdown_minimum_width(self.HISTORY_SOURCE_OPTIONS))
            source = self._draw_filter_combo(
                "##GaussianSplatHistorySource", self.history_source, self.HISTORY_SOURCE_OPTIONS, source_width,
            )
            self.control_rects["history_source"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            if source != self.history_source:
                self.history_source = source
                self.refresh()
        else:
            self.control_rects.pop("history_source", None)
        imgui.dummy((0.0, max(2.0, unit(4))))
        footer_h = self._pagination_height(unit)
        list_h = max(1.0, imgui.get_content_region_avail()[1] - footer_h)
        list_flags = imgui.WindowFlags.ALWAYS_VERTICAL_SCROLLBAR
        list_open = imgui.begin_child(
            "##OnlineGenerationHistoryList",
            (0.0, list_h),
            imgui.ChildFlags.NONE,
            list_flags,
        )
        try:
            if list_open:
                pos, size = imgui.get_window_pos(), imgui.get_window_size()
                content_x = imgui.get_cursor_screen_pos()[0]
                content_width = imgui.get_content_region_avail()[0]
                self._list_rect = (
                    (content_x, pos[1]),
                    (content_x + max(1.0, content_width), pos[1] + size[1]),
                )
                self._card_rects.clear()
                self._grid_origin = None
                self._draw_list(unit)
                self._handle_selection(unit)
                self._draw_context_menu()
            else:
                self.cancel_selection_gesture()
        finally:
            imgui.end_child()
        self._draw_pagination(unit)

    def _draw_header_row(self, unit: Callable[[float], float]) -> None:
        available = max(1.0, imgui.get_content_region_avail()[0])
        gap = max(imgui.get_style().item_spacing[0], unit(8))
        height = control_height()
        has_selection = bool(self.selection.ids)
        metrics = self._selection_toolbar_metrics(unit) if has_selection else None
        # The header and toolbar share exact text measurements, including the
        # count, so reserving this row never truncates the selection quantity.
        selection_width = height if metrics is None else metrics[1] + height + metrics[2] + metrics[3] * 2.0
        filter_minimums = (
            self._dropdown_minimum_width(self.STATE_OPTIONS),
            self._dropdown_minimum_width(self.TYPE_OPTIONS),
        )
        filter_width = min(sum(filter_minimums) + gap, max(1.0, available - height - gap))
        wrap = has_selection and _history_header_should_wrap(
            available, gap, filter_width, selection_width,
        )
        imgui.begin_group()
        try:
            self._draw_filters(unit, filter_width, minimum_widths=filter_minimums)
        finally:
            imgui.end_group()
        if wrap:
            imgui.dummy((0.0, max(0.0, unit(2))))
        else:
            imgui.same_line(0.0, gap)
            selection_start = imgui.get_cursor_pos_x()
            width = selection_width if has_selection else height
            imgui.set_cursor_pos_x(
                max(selection_start, selection_start + imgui.get_content_region_avail()[0] - width)
            )
        imgui.begin_group()
        try:
            self._draw_selection_toolbar(unit, metrics=metrics)
        finally:
            imgui.end_group()

    def _selection_toolbar_metrics(
        self, unit: Callable[[float], float],
    ) -> tuple[str, float, float, float]:
        label = _T("{count} selected").format(count=len(self.selection.ids))
        label_width = max(unit(76), imgui.calc_text_size(label)[0] + unit(8))
        add_width = max(unit(120), imgui.calc_text_size(_T("Add to Asset Craft Bench"))[0] + unit(16))
        return label, label_width, add_width, max(4.0, unit(6))

    def _draw_selection_toolbar(
        self,
        unit: Callable[[float], float],
        *,
        metrics: tuple[str, float, float, float] | None = None,
    ) -> None:
        self._selection_toolbar_rects.clear()
        theme = get_theme()
        height = control_height()
        gap = max(4.0, unit(6))
        width = max(1.0, imgui.get_content_region_avail()[0])
        has_selection = bool(self.selection.ids)
        label_width = 0.0
        add_width = 0.0
        if has_selection:
            if self._selection_button_theme is not theme:
                self._selection_button_theme = theme
                self._selection_add_button = Button(
                    text_button_style(theme.controls.buttons.default.fill,
                                      theme.controls.buttons.default.label,
                                      rounding=theme.radius.control_inner),
                    "##OnlineHistoryAddSelected",
                )
            label, label_width, desired_add_width, gap = metrics or self._selection_toolbar_metrics(unit)
            # On exceptionally small windows the count takes priority over
            # action text; normal windows wrap before either needs shrinking.
            label_width = min(label_width, max(1.0, width - height - gap * 2 - 1.0))
            add_width = min(desired_add_width, max(1.0, width - label_width - height - gap * 2))
            try:
                add_available = bool(self._selected_items(
                    successful_only=True,
                    supported_only=True,
                    exclude_added=True,
                ))
            except ValueError:
                add_available = False
            add_enabled = add_available and not self.loading
            add_disabled = not add_enabled
            # The action leads so its width changes never shift the count/toggle
            # pair, which stays anchored to the right edge of the header.
            if add_disabled:
                imgui.push_style_var(imgui.StyleVar.ALPHA, imgui.get_style().alpha * .45)
            imgui.begin_disabled(add_disabled)
            try:
                if self._selection_add_button is not None and self._selection_add_button.size(add_width, height).render(_T("Add to Asset Craft Bench")):
                    self.pull_selected()
            finally:
                imgui.end_disabled()
                if add_disabled:
                    imgui.pop_style_var()
            self._selection_toolbar_rects["add"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            self._draw_selection_add_tooltip(add_disabled)
            imgui.same_line(0.0, gap)
            pmin = imgui.get_cursor_screen_pos()
            imgui.dummy((label_width, height))
            draw_ellipsized_text(imgui.get_window_draw_list(), pmin,
                                (pmin[0] + label_width, pmin[1] + height),
                                label, theme.palette.text_muted, (0.0, .5))
            imgui.same_line(0.0, gap)
        toggle_disabled = not self.selection.ordered or self.loading
        if toggle_disabled:
            imgui.push_style_var(imgui.StyleVar.ALPHA, imgui.get_style().alpha * .45)
        imgui.begin_disabled(toggle_disabled)
        try:
            self._draw_selection_toggle()
        finally:
            imgui.end_disabled()
            if toggle_disabled:
                imgui.pop_style_var()
        self._selection_toolbar_rects["toggle"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        self._draw_selection_toggle_tooltip(toggle_disabled)

    def _draw_selection_toggle(self) -> None:
        all_selected = self.selection.all_selected
        partial = self.selection.indeterminate
        # A partial selection keeps the regular unchecked frame.  Only the
        # custom mark below communicates the indeterminate state; the filled
        # checked background is reserved for an actual "select all" state.
        scope = push_checkbox(all_selected)
        try:
            changed, checked = imgui.checkbox("##OnlineHistorySelectionToggle", all_selected)
            rect = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        finally:
            scope.pop()
        if partial and not changed:
            self._draw_selection_partial_mark(rect)
        if not changed:
            return
        if checked:
            self.selection.select_all()
        else:
            self.selection.clear()

    @staticmethod
    def _draw_selection_partial_mark(rect: Rect) -> None:
        lo, hi = rect
        side = min(hi[0] - lo[0], hi[1] - lo[1])
        if side <= 0.0:
            return
        texture_id = TexturePool.get_tex_id(_SELECTION_PARTIAL_ICON)
        if not texture_id or TexturePool.is_placeholder_tex_id(texture_id):
            return
        icon_side = side * 0.94
        center = ((lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5)
        icon_lo = (center[0] - icon_side * 0.5, center[1] - icon_side * 0.5)
        icon_hi = (center[0] + icon_side * 0.5, center[1] + icon_side * 0.5)
        mark = get_theme().controls.checkbox.mark
        imgui.get_window_draw_list().add_image(
            texture_id,
            icon_lo,
            icon_hi,
            col=imgui.get_color_u32(mark),
        )

    def _draw_selection_toggle_tooltip(self, disabled: bool) -> None:
        if disabled:
            reason = _T("Generation history is loading; please wait") if self.loading else _T("There are no records to select")
            self._draw_disabled_tooltip(
                self._selection_toolbar_rects.get("toggle"),
                reason,
                "online_history_selection_toggle_disabled",
            )
            return
        tooltip = _T("Clear selection") if self.selection.all_selected else _T("Select all on this page (A / Ctrl+A)")
        draw_item_tooltip(self.app, tooltip, hover_key="online_history_selection_toggle")

    def _draw_selection_add_tooltip(self, disabled: bool) -> None:
        if not disabled:
            return
        if self.loading:
            reason = _T("Generation history is loading; please wait")
        elif not self.selection.ids:
            reason = _T("Select at least one completed generation")
        else:
            try:
                completed = self._selected_items(successful_only=True)
                addable = self._selected_items(
                    successful_only=True,
                    supported_only=True,
                    exclude_added=True,
                )
            except ValueError:
                completed, addable = (), ()
            if not completed:
                reason = _T("The selection contains no completed generations")
            elif completed and not addable:
                reason = _T("All selected generations are already in history or being added")
            else:
                reason = _T("Only completed online history can be added")
        self._draw_disabled_tooltip(
            self._selection_toolbar_rects.get("add"),
            reason,
            "online_history_add_disabled",
        )

    def _draw_disabled_tooltip(
        self,
        rect: Rect | None,
        reason: str,
        hover_key: str,
    ) -> None:
        """Show a reason tooltip for a disabled item using its screen rectangle.

        ImGui does not report disabled items as hovered, so ``draw_item_tooltip``
        cannot be used for this case.  The shared geometric hover helper keeps
        the same popup/modal blocking semantics as normal item tooltips.
        """
        if rect is None:
            return
        draw_text_tooltip(
            self.app,
            _T("Unavailable now"),
            (reason,),
            anchor=rect,
            hovered=mouse_hovering_rect(*rect),
            hover_key=hover_key,
            auto_width=True,
        )

    def _handle_selection(self, unit: Callable[[float], float]) -> None:
        io = imgui.get_io()
        controller = get_asset_drag(self.app)
        mouse = tuple(io.mouse_pos)
        mouse_in_list = mouse_hovering_rect(*self._list_rect)
        left = imgui.MouseButton.LEFT
        focused = imgui.is_window_focused(imgui.FocusedFlags.ROOT_AND_CHILD_WINDOWS)
        self.keyboard_owned = bool(not io.want_text_input and focused)
        self.pointer_owned = self.selection.marquee_start is not None
        if self.pointer_owned and not focused:
            self.selection.cancel()
            self.pointer_owned = False
            return
        if controller.history_cancel_owned and self.selection.gesture_active:
            self.selection.cancel()
            self.pointer_owned = False
            return
        if self.keyboard_owned and imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
            self.selection.cancel()
            self.pointer_owned = False
            return
        if self.keyboard_owned and not self.selection.gesture_active and not self.loading:
            if imgui.is_key_pressed(imgui.Key.KEY_A, repeat=False):
                if self.selection.all_selected:
                    self.selection.clear()
                else:
                    self.selection.select_all()
        if self.loading or controller.payload is not None:
            return
        if imgui.is_mouse_clicked(left) and mouse_in_list and not imgui.is_any_item_active():
            over_card = any(contains(rect, mouse) for rect in self._card_rects.values())
            if not over_card:
                self.selection.begin_marquee(
                    (mouse[0], mouse[1] + imgui.get_scroll_y()),
                    ctrl=io.key_ctrl or (io.config_mac_osx_behaviors and io.key_super),
                )
        if self.selection.marquee_start is not None:
            scroll = imgui.get_scroll_y()
            clipped = (max(self._list_rect[0][0], min(mouse[0], self._list_rect[1][0])),
                       max(self._list_rect[0][1], min(mouse[1], self._list_rect[1][1])))
            content_rects = {key: ((lo[0], lo[1] + scroll), (hi[0], hi[1] + scroll))
                             for key, (lo, hi) in self._card_rects.items()}
            self.selection.update_marquee((clipped[0], clipped[1] + scroll), content_rects,
                                          active=imgui.is_mouse_dragging(left))
            if self.selection.marquee_active and imgui.is_mouse_down(left):
                edge = max(18.0, unit(28))
                speed = 0.0
                if mouse[1] < self._list_rect[0][1] + edge:
                    speed = -min(1.0, (self._list_rect[0][1] + edge - mouse[1]) / edge)
                elif mouse[1] > self._list_rect[1][1] - edge:
                    speed = min(1.0, (mouse[1] - self._list_rect[1][1] + edge) / edge)
                if speed:
                    imgui.set_scroll_y(max(0.0, min(imgui.get_scroll_max_y(), scroll + speed * unit(620) * min(io.delta_time, .05))))
                start = self.selection.marquee_start
                end = self.selection.marquee_end
                if end is not None:
                    rect = ordered_rect((start[0], start[1] - scroll), (end[0], end[1] - scroll))
                    dl = imgui.get_window_draw_list()
                    accent = get_theme().palette.accent
                    dl.push_clip_rect(*self._list_rect, True)
                    dl.add_rect_filled(*rect, imgui.get_color_u32((*accent[:3], .16)))
                    dl.add_rect(*rect, imgui.get_color_u32(accent), thickness=max(1.0, unit(1.5)))
                    dl.pop_clip_rect()
            if imgui.is_mouse_released(left):
                self.selection.finish_marquee()
        elif self.selection.press_key and not imgui.is_mouse_down(left):
            # Release outside its card or after the hidden drag source returns.
            if self.selection.dragged:
                self.selection.end_gesture()
            else:
                self.selection.cancel()
        self.pointer_owned = self.selection.marquee_start is not None

    def _backfill_target(self, req_id: str) -> StudioHistoryItem | None:
        """The local generation record whose task spec can refill the generation panel."""
        if not req_id:
            return None
        item = self._local_items.get(req_id)
        if item is None and self.page is not None:
            online = next((entry for entry in self.page.items if entry.query.identity == req_id), None)
            if online is not None:
                item = StudioHistory.get_instance().find_by_task_identity(online.query.identity)
        if item is None or not item.spec.is_valid():
            return None
        return item

    def _backfill_task(self, item: StudioHistoryItem) -> None:
        if self.app.client.restore_history_params(item, self.app):
            self.app.push_success_message(_T("Task parameters restored"))

    def _draw_context_menu(self) -> None:
        if self._context_req_id:
            if self._context_req_id not in self.selection.ids:
                self.selection.select_one(self._context_req_id)
            imgui.open_popup("##OnlineHistoryActions")
            self._context_target_id = self._context_req_id
            self._context_req_id = ""
        scope = push_combo_child_content()
        try:
            if imgui.begin_popup("##OnlineHistoryActions"):
                try:
                    target = self._backfill_target(self._context_target_id)
                    imgui.begin_disabled(target is None)
                    try:
                        if CustomWidgets.button(_T("Restore Task Settings")) and target is not None:
                            self._backfill_task(target)
                            imgui.close_current_popup()
                    finally:
                        imgui.end_disabled()
                    if target is None:
                        self._draw_disabled_tooltip(
                            (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())),
                            _T("This generation history entry has no parameters to restore"),
                            "online_history_context_backfill_disabled",
                        )
                    context_add_disabled = self.loading or (
                        self._local_fallback
                        and not self._online_test_mode
                        and not self.selection.ids
                    )
                    imgui.begin_disabled(context_add_disabled)
                    try:
                        if CustomWidgets.button(_T("Add to Asset Craft Bench")):
                            self.pull_selected()
                            imgui.close_current_popup()
                    finally:
                        imgui.end_disabled()
                    if context_add_disabled:
                        reason = (
                            _T("Generation history is loading; please wait")
                            if self.loading
                            else _T("Select at least one completed generation")
                        )
                        self._draw_disabled_tooltip(
                            (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())),
                            reason,
                            "online_history_context_add_disabled",
                        )
                    if CustomWidgets.button(_T("Select all on this page")):
                        self.selection.select_all()
                        imgui.close_current_popup()
                    if CustomWidgets.button(_T("Clear selection")):
                        self.selection.clear()
                        imgui.close_current_popup()
                finally:
                    imgui.end_popup()
        finally:
            scope.pop()

    def _draw_list(self, unit: Callable[[float], float]) -> None:
        if self.loading:
            available = imgui.get_content_region_avail()
            height = max(1.0, available[1])
            pmin = imgui.get_cursor_screen_pos()
            imgui.dummy((max(1.0, available[0]), height))
            self._draw_loading_indicator(
                imgui.get_window_draw_list(),
                (pmin[0], pmin[1]),
                (pmin[0] + available[0], pmin[1] + height),
                unit,
            )
            return
        width, scale = imgui.get_content_region_avail()[0], unit(1.0)
        if self.error and not self._local_fallback:
            if draw_banner("##OnlineHistoryRetry", BannerSpec(_T(self.error), BannerTone.DANGER,
                                                              material_icon("warning"), _T("Retry")),
                           width, unit=scale):
                self.refresh()
            return
        if self.error:
            draw_banner("##OnlineHistoryNotice", BannerSpec(_T(self.error), icon=material_icon("warning")),
                        width, unit=scale)
        elif self._local_fallback and not Account.get_instance().logged_in:
            # Local records stay browsable; the online list waits for a sign-in.
            if draw_banner("##OnlineHistorySignIn",
                           BannerSpec(_T("Sign in to view generation history"),
                                      icon=material_icon("verified"), action=_T("Sign in")),
                           width, unit=scale):
                self.app.settings_panel.open_unified("account")
        page = self.page
        if page is None or not page.items:
            imgui.text_colored(get_theme().palette.text_muted, _T("No generations yet"))
            return
        ordered = tuple(item.query.identity for item in page.items)
        if self.selection.ordered != ordered:
            self.selection.sync(ordered)
        available = imgui.get_content_region_avail()[0]
        gap = max(6.0, unit(10))
        columns, card_w = _history_grid_layout(available, unit(self.preview_size), gap, minimum_width=unit(180))
        card_h, _content_w, _header_h = asset_card_layout(
            card_w, imgui.get_style().frame_padding, imgui.get_font_size(),
        )
        row_h = card_h + gap
        self._grid_columns = columns
        self._grid_gap = gap
        self._grid_row_h = row_h
        row_count = (len(page.items) + columns - 1) // columns
        imgui.push_style_var(imgui.StyleVar.CELL_PADDING, (gap * 0.5, gap * 0.5))
        try:
            if not imgui.begin_table(
                "##OnlineGenerationHistoryGrid",
                columns,
                imgui.TableFlags.NO_BORDERS_IN_BODY | imgui.TableFlags.SIZING_FIXED_FIT,
                (card_w * columns + gap * (columns - 1), 0.0),
            ):
                return
            try:
                for column in range(columns):
                    imgui.table_setup_column(
                        f"##OnlineHistoryColumn{column}",
                        imgui.TableColumnFlags.WIDTH_FIXED,
                        card_w,
                    )
                if hasattr(imgui, "ListClipper"):
                    clipper = imgui.ListClipper()
                    clipper.begin(row_count, row_h)
                    try:
                        while clipper.step():
                            self._draw_visible_rows(
                                page.items,
                                columns,
                                card_w,
                                row_h,
                                clipper.display_start,
                                clipper.display_end,
                                unit,
                            )
                    finally:
                        clipper.end()
                else:
                    self._draw_visible_rows(
                        page.items, columns, card_w, row_h, 0, row_count, unit
                    )
            finally:
                imgui.end_table()
        finally:
            imgui.pop_style_var()

    def _draw_visible_rows(
        self,
        items: list[OnlineHistoryItem],
        columns: int,
        card_w: float,
        row_h: float,
        row_start: int,
        row_end: int,
        unit: Callable[[float], float],
    ) -> None:
        total = len(items)
        for row in range(row_start, row_end):
            imgui.table_next_row(imgui.TableRowFlags.NONE, row_h)
            base = row * columns
            end = min(base + columns, total)
            for column in range(columns):
                imgui.table_next_column()
                if base + column < end:
                    index = base + column
                    self._draw_card(items[index], card_w, index, unit)

    @staticmethod
    def _option_label(value: str, options: tuple[tuple[str, str], ...]) -> str:
        return next((_T(label) for key, label in options if key == value), value)

    @staticmethod
    def _dropdown_minimum_width(options: tuple[tuple[str, str], ...]) -> float:
        """Budget the same text, strokes, padding and arrow as Dropdown.render."""
        style = dropdown_style()
        inset = sum(max(0.0, float(width)) for _color, width in style.box.strokes)
        content_height = max(0.0, control_height() - inset * 2.0)
        arrow = min(content_height, style.arrow_size) if style.arrow_size > 0.0 else content_height * .4
        arrow_gap = max(4.0, imgui.get_style().frame_padding[0])
        text_width = max((imgui.calc_text_size(_T(label))[0] for _key, label in options), default=0.0)
        # Dropdown's default horizontal padding is 12 px per side; allow two
        # more pixels for the snapped box edges and fractional font advances.
        return text_width + inset * 2.0 + 24.0 + arrow + arrow_gap + 2.0

    def _draw_filter_combo(
        self,
        control_id: str,
        value: str,
        options: tuple[tuple[str, str], ...],
        width: float,
    ) -> str:
        dropdown = self._filter_dropdowns.get(control_id)
        if dropdown is None:
            dropdown = Dropdown(dropdown_style(), control_id)
            self._filter_dropdowns[control_id] = dropdown
        dropdown.style(dropdown_style()).size(width, control_height())
        labels = [(key, _T(label)) for key, label in options]
        changed, selected = dropdown.render(self._option_label(value, options), labels, value)
        if changed:
            value = str(selected)
        return value

    def _draw_filters(
        self,
        unit: Callable[[float], float],
        width: float,
        *,
        minimum_widths: tuple[float, float],
    ) -> None:
        spacing = imgui.get_style().item_spacing[0]
        gap = max(spacing, unit(8))
        state_width, type_width = minimum_widths
        wrap = width + .5 < state_width + gap + type_width
        row_y = imgui.get_cursor_pos_y()
        previous = (self.state_filter, self.gen_type_filter)
        self.state_filter = self._draw_filter_combo(
            "##OnlineHistoryState", self.state_filter, self.STATE_OPTIONS, min(width, state_width)
        )
        self.control_rects["filter_state"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        if not wrap:
            imgui.same_line(0.0, gap)
            imgui.set_cursor_pos_y(row_y)
        self.gen_type_filter = self._draw_filter_combo(
            "##OnlineHistoryType", self.gen_type_filter, self.TYPE_OPTIONS, min(width, type_width)
        )
        self.control_rects["filter_type"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        if previous != (self.state_filter, self.gen_type_filter):
            if previous[1] == "SPLAT" and self.gen_type_filter != "SPLAT":
                self.history_source = "LOCAL"
            self._persist_preferences()
            self.refresh(1)

    @staticmethod
    def _pagination_height(unit: Callable[[float], float]) -> float:
        button_h = control_height()
        top_gap = max(2.0, unit(4))
        bottom_gap = max(2.0, unit(4))
        return top_gap + button_h + bottom_gap + imgui.get_style().item_spacing[1]

    def _draw_pagination(self, unit: Callable[[float], float]) -> None:
        page = self.page
        total_pages = (
            max(1, (page.total + page.page_size - 1) // page.page_size)
            if page is not None
            else 1
        )
        current_page = page.page if page is not None else 1
        button_w = max(70.0, unit(84))
        button_h = control_height()
        theme = get_theme()
        style = text_button_style(
            theme.controls.buttons.default.fill,
            theme.controls.buttons.default.label,
            rounding=theme.radius.control_inner,
        )
        requested_page = 0
        force_refresh = False
        imgui.dummy((0.0, max(2.0, unit(4))))
        row_y = imgui.get_cursor_pos_y()
        spacing = max(2.0, unit(6))
        available = max(1.0, imgui.get_content_region_avail()[0])
        total_count = max(0, int(page.total)) if page is not None else 0
        page_label = _pagination_summary(current_page, total_pages, total_count)
        short_label = f"{current_page}/{total_pages}"
        desired_label_w = max(unit(110), imgui.calc_text_size(page_label)[0] + unit(20))
        jump_w = max(64.0, unit(64))
        size_w = max(76.0, unit(76), self._dropdown_minimum_width(self.PAGE_SIZE_OPTIONS))
        compact, label_w, jump_w, size_w, button_w = _pagination_widths(
            available,
            spacing,
            desired_label_w,
            button_w,
            jump_w,
            size_w,
            minimum_label=max(44.0, imgui.calc_text_size(short_label)[0] + unit(8)),
            minimum_size=size_w,
        )
        if compact:
            self.control_rects.pop("page_input", None)
            self.control_rects.pop("page_size", None)
        label_min = imgui.get_cursor_screen_pos()
        imgui.dummy((label_w, button_h))
        label_max = (label_min[0] + label_w, label_min[1] + button_h)
        shortened = imgui.calc_text_size(page_label)[0] > label_w
        draw_ellipsized_text(
            imgui.get_window_draw_list(),
            label_min,
            label_max,
            short_label if shortened else page_label,
            theme.palette.text_muted,
            (0.5, 0.5),
        )
        if shortened:
            draw_text_tooltip(
                self.app, page_label, anchor=(label_min, label_max),
                hovered=mouse_hovering_rect(label_min, label_max),
                hover_key="online_history_page_summary", auto_width=True,
            )
        if not compact:
            imgui.same_line(0.0, spacing)
            imgui.set_cursor_pos_y(row_y)
            imgui.set_next_item_width(jump_w)
            input_scope = push_text_input()
            try:
                CustomWidgets._push_control_frame_padding(button_h)
                try:
                    changed, jump_value = imgui.input_text(
                        "##OnlineHistoryPageJump",
                        self._page_jump,
                        imgui.InputTextFlags.CHARS_DECIMAL,
                    )
                finally:
                    imgui.pop_style_var()
            finally:
                input_scope.pop()
            self.control_rects["page_input"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            jump_committed = imgui.is_item_deactivated_after_edit() or (
                imgui.is_item_focused()
                and (
                    imgui.is_key_pressed(imgui.Key.KEY_ENTER, repeat=False)
                    or imgui.is_key_pressed(imgui.Key.KEY_KEYPAD_ENTER, repeat=False)
                )
            )
            if changed:
                self._page_jump = jump_value
            if jump_committed and self._page_jump:
                target = resolve_history_page_input(
                    self._page_jump, current_page, total_pages
                )
                self._page_jump = str(target)
                if target != current_page:
                    requested_page = target
            imgui.same_line(0.0, spacing)
            imgui.set_cursor_pos_y(row_y)
            selected_size = self._draw_filter_combo(
                "##OnlineHistoryPageSize",
                str(self.page_size),
                self.PAGE_SIZE_OPTIONS,
                size_w,
            )
            self.control_rects["page_size"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            if int(selected_size) != self.page_size:
                self.page_size = int(selected_size)
                self._persist_preferences()
                requested_page = 1
                force_refresh = True
        imgui.same_line(0.0, spacing)
        imgui.set_cursor_pos_y(row_y)
        previous_disabled = current_page <= 1 or self.loading
        if previous_disabled:
            imgui.push_style_var(imgui.StyleVar.ALPHA, imgui.get_style().alpha * .45)
        imgui.begin_disabled(previous_disabled)
        try:
            previous_clicked = Button(style, "##OnlineHistoryPrevious").size(button_w, button_h).sound("switch").render(_T("Previous"))
        finally:
            imgui.end_disabled()
            if previous_disabled:
                imgui.pop_style_var()
        if previous_clicked:
            requested_page = current_page - 1
        self.control_rects["previous"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        if previous_disabled:
            reason = _T("Generation history is loading; please wait") if self.loading else (
                _T("Already on the first page") if total_pages > 1 else _T("There is only one page")
            )
            self._draw_disabled_tooltip(
                self.control_rects.get("previous"),
                reason,
                "online_history_previous_disabled",
            )
        imgui.same_line(0.0, spacing)
        imgui.set_cursor_pos_y(row_y)
        next_disabled = current_page >= total_pages or self.loading
        if next_disabled:
            imgui.push_style_var(imgui.StyleVar.ALPHA, imgui.get_style().alpha * .45)
        imgui.begin_disabled(next_disabled)
        try:
            next_clicked = Button(style, "##OnlineHistoryNext").size(button_w, button_h).sound("switch").render(_T("Next"))
        finally:
            imgui.end_disabled()
            if next_disabled:
                imgui.pop_style_var()
        if next_clicked:
            requested_page = current_page + 1
        self.control_rects["next"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        if next_disabled:
            reason = _T("Generation history is loading; please wait") if self.loading else (
                _T("Already on the last page") if total_pages > 1 else _T("There is only one page")
            )
            self._draw_disabled_tooltip(
                self.control_rects.get("next"),
                reason,
                "online_history_next_disabled",
            )
        if requested_page and (force_refresh or not self.loading):
            self.refresh(requested_page, reuse_model_rows=True)

    def _draw_card(self, item: OnlineHistoryItem, width: float, index: int,
                   unit: Callable[[float], float]) -> None:
        theme = get_theme()
        style = imgui.get_style()
        pad_x, pad_y = style.frame_padding
        card_h, content_w, header_h = asset_card_layout(width, style.frame_padding, imgui.get_font_size())
        thumb_h = content_w * 0.75
        clicked = CustomWidgets.invisible_button(
            f"##OnlineHistory_{item.query.identity}",
            (width, card_h),
            sound_key="switch",
        )
        pmin = imgui.get_item_rect_min()
        pmax = imgui.get_item_rect_max()
        if self._grid_origin is None and self.page is not None:
            columns = self._grid_columns
            self._grid_origin = (pmin[0] - (index % columns) * (width + self._grid_gap),
                                 pmin[1] - (index // columns) * self._grid_row_h)
            for position, record in enumerate(self.page.items):
                x = self._grid_origin[0] + (position % columns) * (width + self._grid_gap)
                y = self._grid_origin[1] + (position // columns) * self._grid_row_h
                self._card_rects[record.query.identity] = ((x, y), (x + width, y + card_h))
        self._card_rects[item.query.identity] = (tuple(pmin), tuple(pmax))
        io = imgui.get_io()
        if imgui.is_item_clicked(imgui.MouseButton.LEFT):
            self.selection.press(
                item.query.identity,
                ctrl=io.key_ctrl or (io.config_mac_osx_behaviors and io.key_super),
                shift=io.key_shift,
            )
        if clicked:
            self.selection.release_click(item.query.identity)
        if imgui.is_item_clicked(imgui.MouseButton.RIGHT):
            self._context_req_id = item.query.identity
        hovered = mouse_hovering_rect(pmin, pmax)
        dl = imgui.get_window_draw_list()
        fill = theme.palette.surface_hovered if hovered else theme.palette.surface
        draw_asset_card_background(
            dl, pmin, pmax, imgui.get_color_u32(fill), imgui.get_color_u32(theme.palette.border),
            style.frame_border_size, theme.radius.card,
        )
        selected = item.query.identity in self.selection.ids
        label_min = (pmin[0] + pad_x, pmin[1] + pad_y)
        label_max = (pmax[0] - pad_x, label_min[1] + header_h)
        # Keep the service/local record identifier visible when it is numeric
        # (the reference surface shows cards such as ``#1076``).  Synthetic
        # local identifiers use a page-relative ordinal as a readable fallback.
        req_id = str(item.req_id or "")
        if req_id.isdigit():
            card_label = f"#{req_id}"
        else:
            number = max(1, self.page.total - (self.page.page - 1) * self.page.page_size - index) if self.page else index + 1
            card_label = f"#{number:03d}"
        pull_state = self._pull_states.get(item.query.identity, "")
        status = {
            "pulling": _T("Adding..."), "added": _T("Added"), "error": _T("Retry"),
        }.get(pull_state, "")
        if item.state != "SUCCESS":
            status = task_state_text(_STATE_LABELS.get(item.state, "Unknown"))
        status_width = min(content_w * .58, imgui.calc_text_size(status)[0] + 8.0) if status else 0.0
        draw_ellipsized_text(
            dl, label_min, (label_max[0] - status_width, label_max[1]),
            card_label, theme.palette.text_muted, (0.0, 0.5),
        )
        if status:
            status_color = theme.palette.danger if pull_state == "error" or item.state == "FAILED" else theme.palette.text_muted
            draw_ellipsized_text(
                dl, (label_max[0] - status_width, label_min[1]), label_max,
                status, status_color, (1.0, .5),
            )
        thumb_min = (label_min[0], label_max[1] + 4.0)
        thumb_max = (thumb_min[0] + content_w, thumb_min[1] + thumb_h)
        draw_smooth_rect_filled(dl, thumb_min, thumb_max, imgui.get_color_u32(theme.palette.bg_base), theme.radius.card, target="controls")

        preview = self._ensure_preview(item)
        tex_id = 0
        preview_drawn = False
        preview_loading = item.query.identity in self._preview_pending
        if preview:
            if item.preview_type == "VIDEO":
                fallback = TexturePool.get_tex_id("generation/video")
                tex_id = VideoThumbnailCache.get_tex_id(preview, fallback)
            else:
                tex_id = TexturePool.get_tex_id_async(preview, max_dimension=512)
                # A placeholder can mean either active decoding or a terminal
                # decode/upload failure.  Only the former should animate; a
                # failed thumbnail otherwise looks like it is refreshing forever.
                preview_loading = (
                    TexturePool.is_placeholder_tex_id(tex_id)
                    and TexturePool.is_file_loading(preview)
                )
            if not preview_loading:
                tex = TexturePool.get_tex(tex_id)
                fbw = tex.width / max(tex.width, tex.height) if tex else 1.0
                fbh = tex.height / max(tex.width, tex.height) if tex else 1.0
                CustomWidgets.draw_fitted_image(
                    dl, tex_id, thumb_min, thumb_max, fbw, fbh, theme.radius.card, mode="FILL"
                )
                preview_drawn = True
        if preview_loading:
            self._draw_loading_indicator(dl, thumb_min, thumb_max, unit)
        elif not preview_drawn:
            state_label = task_state_text(_STATE_LABELS.get(item.state, "Unknown"))
            text_size = imgui.calc_text_size(state_label)
            dl.add_text(
                ((thumb_min[0] + thumb_max[0] - text_size[0]) * 0.5, (thumb_min[1] + thumb_max[1] - text_size[1]) * 0.5),
                imgui.get_color_u32(theme.palette.text_muted),
                state_label,
            )
        badge_type = "splat" if item.is_splat else _BADGE_MAP.get(item.api_type, "")
        if badge_type:
            draw_asset_type_badge(dl, self.app, thumb_min, thumb_max, badge_type, min(width, thumb_h), caption_visible=False)

        if selected:
            draw_asset_card_checkbox(dl, thumb_max, True, imgui.get_color_u32(theme.palette.accent))
            draw_asset_card_selection(dl, pmin, pmax, imgui.get_color_u32(theme.palette.accent), theme.radius.card)
        payload = self._assets.payload(item.query.identity, preview)
        source_payload = payload or AssetDragPayload("image", source="online_history",
                                                     source_list_id=self._assets.owner,
                                                     asset_id=item.query.identity)
        asset_drag_source(
            self.app, source_payload, tex_id,
            payload_factory=lambda: self.freeze_selected_payload(item.query.identity),
            source_owner="history:online",
        )
        if get_asset_drag(self.app).source_owner == "history:online":
            self.selection.mark_drag()
        if payload is not None:
            self.app.card_workspace.register_asset_target(
                "online-history:" + payload.source_list_id + ":" + item.query.identity,
                payload, pmin, pmax,
                label=_T("Generation History"),
            )

        hover_key = "online_history_card:" + item.query.identity
        if hovered and not imgui.is_any_item_active() and get_asset_drag(self.app).payload is None:
            detail = {
                "pulling": _T("Downloading locally…"),
                "added": _T("Added to Asset Craft Bench"),
                "error": _T("Could not add · Use Add to retry"),
            }.get(pull_state, _T("Select or drag to use") if item.state == "SUCCESS" else task_state_text(_STATE_LABELS.get(item.state, "Unknown")))
            lines = tuple(line for line in (
                item.model_display_name or item.model_id,
                detail,
                item.message,
            ) if line)
            draw_text_tooltip(
                self.app, card_label, lines, anchor=(tuple(pmin), tuple(pmax)),
                hovered=hovered, hover_key=hover_key,
                hover_delay_ms=BLENDER_TOOLTIP_DELAY_MS,
            )
        else:
            clear_hover_delay(self.app, hover_key)

    def _persist_preferences(self) -> None:
        preferences = get_pref()
        preferences.online_history_page_size = self.page_size
        preferences.online_history_source = self.history_source
        preferences.online_history_state = self.state_filter
        preferences.online_history_gen_type = self.gen_type_filter
        preferences.online_history_preview_size = self.preview_size

    @staticmethod
    def _draw_loading_indicator(dl, pmin, pmax, unit) -> None:
        draw_loading_spinner(dl, pmin, pmax, unit=unit(1.0))
