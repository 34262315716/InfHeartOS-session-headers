from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from .collections import (
    CATEGORY_FILTER_ALL,
    CATEGORY_FILTER_UNCATEGORIZED,
    PRESET_CATEGORY_LABELS,
    asset_matches_category_filter,
    category_filter_options,
    is_valid_category_filter,
)
from .model_previews import custom_model_cover
from .models import AssetLibrarySnapshot, ManagedAsset
from .group_ui import group_preview_texture
from .service import AssetImportBusy, AssetLibraryService
from ..core.asset_list import MediaType
from ..core.media_formats import MEDIA_FORMATS
from ..gui.app.scale import GLOBAL_SCALE
from ..gui.app.style_scopes import (
    push_button_close,
    push_button_selected,
    push_button_surface,
    push_button_style,
    push_scrollbar,
    push_shell_window,
    push_text_input,
)
from ..gui.app.themes import get_theme
from ..gui.asset_drag_payload import AssetDragPayload, model_structure_from_tags
from ..gui.asset_card import (
    asset_card_layout,
    draw_asset_card_background,
    draw_asset_card_selection,
)
from ..gui.controls import Dropdown, dropdown_style
from ..gui.paint import draw_ellipsized_text, draw_smooth_rect_filled
from ..gui.texture import TexturePool
from ..gui.tooltip import (
    HoverPriority,
    request_item_tooltip,
)
from ..gui.video_preview import VideoThumbnailCache
from ..gui.widgets import CustomWidgets, control_height
from ..descriptors.asset_list import draw_asset_type_badge, prepare_asset_type_badge
from ..ops import FileCallbackRegistry
from ...i18n import _T
from ...utils import get_pref

if TYPE_CHECKING:
    from ..panels.app import AIStudio
    from ..component.asset_quick_look import AssetQuickLook


def _asset_library_filter_glob() -> str:
    """Return the shared picker filter for every library-capable format.

    Keep this derived from ``MediaFormatRegistry`` so new image/video/model
    formats appear in the manager without another UI whitelist drifting out
    of sync.  Blender's file browser expects a semicolon separated glob list.
    """
    suffixes = MEDIA_FORMATS.extensions(capability="asset_library")
    return ";".join(f"*{suffix}" for suffix in sorted(suffixes)) + ";"

# Existence probes cost roughly 40us each on Windows, and the manager draws one
# per visible row on every frame; a large library alone can exceed the whole
# frame budget. Amortize the syscall over a short window so a file deleted by
# another process is still noticed promptly.
_FILE_PROBE_TTL_SECONDS = 1.0
_file_probe_cache: dict[str, tuple[float, bool]] = {}

# 行内媒体类型标签每行每帧都算; 枚举 .value 会走 enum.property 描述符,
# 成员内容不变, 模块级预算一次。
_MEDIA_TYPE_TITLE = {media_type: media_type.value.title() for media_type in MediaType}
_MEDIA_TYPE_TITLE[MediaType.GROUP] = "Resource group"
_MEDIA_TYPE_TITLE[MediaType.SPLAT] = "Gaussian Splat"


def managed_file_exists(path: Path) -> bool:
    """``path.is_file()`` with a short time-to-live cache for draw paths."""
    key = str(path)
    now = time.monotonic()
    cached = _file_probe_cache.get(key)
    if cached is not None and now - cached[0] < _FILE_PROBE_TTL_SECONDS:
        return cached[1]
    exists = path.is_file()
    _file_probe_cache[key] = (now, exists)
    return exists


def invalidate_file_probe_cache() -> None:
    """Drop cached probes after an import, delete, or library reload."""
    _file_probe_cache.clear()


# Glyphs a card shows while it has no preview of its own: a thumbnail still
# decoding, evicted, or a model without a cover. They are white artwork meant
# for tinting; fitted across a card they read as a blank white block.
_FALLBACK_GLYPHS = ("media/new", "media/paste", "generation/model", "generation/video", "material_symbols/scatter_plot")
# Glyph edge against the card's short side.
FALLBACK_GLYPH_SCALE = 0.32


def fallback_glyph_ids() -> frozenset[int]:
    """Texture ids of the fallback glyphs; resolve once per frame, not per card."""
    return frozenset(TexturePool.get_tex_id(name) for name in _FALLBACK_GLYPHS)


def draw_fallback_glyph(draw_list: imgui.DrawList, tex_id: int, lo: tuple[float, float],
                        hi: tuple[float, float], tint: int) -> None:
    """Draw a fallback glyph small, centered and tinted instead of filling the card."""
    texture = TexturePool.get_tex(tex_id)
    if texture is None or TexturePool.is_placeholder_tex_id(tex_id):
        return
    edge = min(hi[0] - lo[0], hi[1] - lo[1]) * FALLBACK_GLYPH_SCALE
    longest = max(1, texture.width, texture.height)
    half_w, half_h = edge * texture.width / longest * .5, edge * texture.height / longest * .5
    cx, cy = (lo[0] + hi[0]) * .5, (lo[1] + hi[1]) * .5
    draw_list.add_image(tex_id, (cx - half_w, cy - half_h), (cx + half_w, cy + half_h), col=tint)


def _imgui_visible_text(value: str) -> str:
    return str(value).replace("#", "#\u200b")


def _fit_results_height(
    requested_height: float,
    available_height: float,
    reserved_height_after: float,
) -> float:
    usable_height = max(1.0, available_height - max(0.0, reserved_height_after))
    return max(1.0, min(requested_height, usable_height))


class AssetLibraryUI:
    def __init__(self, owner_id: str):
        self._quick_look: AssetQuickLook | None = None
        self.owner_id = owner_id
        self.search = ""
        self.media_filter = "all"
        self.category_filter = CATEGORY_FILTER_ALL
        self.edit_kind = ""
        self.edit_id = ""
        self.edit_asset_ids: tuple[str, ...] = ()
        self._category_dropdown: Dropdown | None = None
        self.quick_selected_index = 0
        self.last_source_count = 0
        self.library_error = ""
        self.manager_open = False
        self.manager_show_removed = False
        self._quick_snapshot_token: tuple[int, int] | None = None
        self._quick_snapshot_service: AssetLibraryService | None = None
        self._quick_snapshot_store = None
        self._quick_snapshot: AssetLibrarySnapshot | None = None
        self._quick_sources_key: tuple | None = None
        self._quick_sources: tuple = ()
        # The prompt picker is a separate surface from the manager.  Keep its
        # filters and ordering local so opening the manager cannot reshuffle a
        # picker that is already on screen.
        self.quick_search = ""
        self.quick_media_filter = "all"
        self.quick_category_filter = CATEGORY_FILTER_ALL
        self.quick_scroll_y = 0.0
        self._quick_state_ready = False
        self._quick_session_active = False
        self._quick_session_sources: tuple = ()

    @property
    def service(self) -> AssetLibraryService:
        return AssetLibraryService.get_instance()

    @staticmethod
    def visible_counts(snapshot: AssetLibrarySnapshot) -> int:
        """Return the visible managed-asset count for entry-point summaries."""
        return sum(not item.hidden for item in snapshot.assets.values())

    @staticmethod
    def _format_library_counts(asset_count: int) -> str:
        return f"{_T('Assets')} {asset_count}"

    def library_counts(self) -> int | None:
        """Load counts for a compact manager entry without raising into the UI."""
        try:
            return self.visible_counts(self._quick_snapshot_cached())
        except Exception as exc:
            self.library_error = str(exc)
            return None

    @staticmethod
    def _display_name(kind: str, item) -> str:
        return item.display_name

    @staticmethod
    def _is_visible_in_search(name: str, search: str) -> bool:
        return not search.strip() or search.strip().casefold() in name.casefold()

    def _source_search_text(self, kind: str, item) -> str:
        parts = [self._display_name(kind, item)]
        if item.note.strip():
            parts.append(item.note)
        return " ".join(parts)

    def _source_media_types(self, snapshot: AssetLibrarySnapshot, kind: str, item) -> set[MediaType]:
        return {item.media_type}

    def _quick_snapshot_cached(self) -> AssetLibrarySnapshot:
        """Share one detached quick-picker snapshot until the manifest changes."""
        service = self.service
        token = service.snapshot_token()
        # Touching an asset after selection updates ``last_used_at``.  Keep
        # the detached snapshot for the lifetime of one picker so that item
        # cards never jump to a new position under the pointer.
        if (
            getattr(self, "_quick_session_active", False)
            and self._quick_snapshot is not None
            and service is self._quick_snapshot_service
            and service.store is self._quick_snapshot_store
        ):
            return self._quick_snapshot
        if (service is self._quick_snapshot_service
                and service.store is self._quick_snapshot_store
                and token == self._quick_snapshot_token
                and self._quick_snapshot is not None):
            return self._quick_snapshot
        snapshot = service.snapshot()
        self._quick_snapshot = snapshot
        self._quick_snapshot_service = service
        self._quick_snapshot_store = service.store
        # Preserve the token from before the load: a concurrent write during
        # loading must cause another refresh on the next draw.
        self._quick_snapshot_token = token
        self._quick_sources_key = None
        return snapshot

    def begin_quick_library_session(self) -> None:
        """Start a stable prompt-picker view until its owning window closes."""
        if self._quick_session_active:
            return
        self._quick_session_active = True
        self._quick_state_ready = True
        self._quick_snapshot_service = None
        self._quick_snapshot_store = None
        self._quick_snapshot_token = None
        self._quick_snapshot = None
        self._quick_sources_key = None
        self._quick_sources = ()
        self._quick_session_sources = ()
        self.quick_selected_index = 0

    def end_quick_library_session(self) -> None:
        """Release the picker snapshot; the next opening sees current assets."""
        self._quick_session_active = False
        self._quick_state_ready = False
        self._quick_snapshot_service = None
        self._quick_snapshot_store = None
        self._quick_snapshot_token = None
        self._quick_snapshot = None
        self._quick_sources_key = None
        self._quick_sources = ()
        self._quick_session_sources = ()
        self.quick_selected_index = 0

    def _quick_filters(self) -> tuple[str, str, str]:
        """Return picker filters, with a compatibility fallback for old callers."""
        # A few non-UI helpers historically configured ``search`` directly.
        # Preserve that API when no picker session has been opened yet while
        # keeping manager state isolated during normal interaction.
        if not getattr(self, "_quick_state_ready", False):
            return self.search, self.media_filter, self.category_filter
        return self.quick_search, self.quick_media_filter, self.quick_category_filter

    def _sources(self, snapshot: AssetLibrarySnapshot):
        # A folder deleted by another window/process invalidates the filter;
        # fall back to "all" so the picker list and Alt slots stay usable.
        quick_filters = getattr(self, "_quick_filters", None)
        if callable(quick_filters):
            search, media_filter, category_filter = quick_filters()
        else:
            search = getattr(self, "search", "")
            media_filter = getattr(self, "media_filter", "all")
            category_filter = getattr(self, "category_filter", CATEGORY_FILTER_ALL)
        if not is_valid_category_filter(snapshot, category_filter):
            category_filter = CATEGORY_FILTER_ALL
            if getattr(self, "_quick_state_ready", False):
                self.quick_category_filter = category_filter
            else:
                self.category_filter = category_filter
        cacheable = snapshot is getattr(self, "_quick_snapshot", None)
        key = (
            self._quick_snapshot_token,
            search.strip().casefold(),
            category_filter,
            media_filter,
        ) if cacheable else None
        if cacheable and key == self._quick_sources_key:
            return self._quick_sources
        sources = [
            ("asset", item) for item in snapshot.assets.values()
            if not item.hidden and item.media_type not in {MediaType.MODEL, MediaType.SPLAT, MediaType.GROUP}
        ]
        sources.sort(
            key=lambda pair: (
                not bool(getattr(pair[1], "favorite", False)),
                -float(getattr(pair[1], "last_used_at", 0.0)),
                self._display_name(*pair).casefold(),
            )
        )
        if getattr(self, "_quick_session_active", False):
            if not getattr(self, "_quick_session_sources", ()):
                self._quick_session_sources = tuple(sources)
            order = {
                (kind, item.id): index
                for index, (kind, item) in enumerate(self._quick_session_sources)
            }
            sources.sort(key=lambda pair: order.get((pair[0], pair[1].id), len(order)))
        filtered = [
            pair
            for pair in sources
            if self._is_visible_in_search(
                self._source_search_text(*pair),
                search,
            )
        ]
        if category_filter != CATEGORY_FILTER_ALL:
            filtered = [
                pair
                for pair in filtered
                if asset_matches_category_filter(snapshot, pair[1], category_filter)
            ]
        if media_filter != "all":
            media_type = MediaType(media_filter)
            filtered = [pair for pair in filtered if media_type in self._source_media_types(snapshot, *pair)]
        if cacheable:
            self._quick_sources_key = key
            self._quick_sources = tuple(filtered)
            return self._quick_sources
        return filtered

    def shortcut_slots(
        self,
        snapshot: AssetLibrarySnapshot | None = None,
    ) -> dict[tuple[str, str], int]:
        """Return the first nine currently visible quick-picker source slots."""
        if snapshot is None:
            try:
                snapshot = self.service.snapshot()
                self.library_error = ""
            except Exception as exc:
                self.library_error = str(exc)
                return {}
        return {
            (kind, item.id): index
            for index, (kind, item) in enumerate(self._sources(snapshot)[:9])
        }

    def shortcut_source(self, slot: int) -> tuple[str, str] | None:
        """Resolve an Alt+number slot using the same order shown by the quick picker."""
        if slot < 0 or slot >= 9:
            return None
        try:
            snapshot = self._quick_snapshot_cached()
            self.library_error = ""
        except Exception as exc:
            self.library_error = str(exc)
            return None
        sources = self._sources(snapshot)
        if slot >= len(sources):
            return None
        kind, item = sources[slot]
        return kind, item.id

    def _draw_wrapped_choices(
        self,
        choices: tuple[tuple[str, str], ...],
        selected: str,
        id_prefix: str,
        *,
        fill_row: bool = False,
    ) -> str:
        """Draw option buttons without allowing a narrow viewport to overflow."""
        style = imgui.get_style()
        available = max(1.0, imgui.get_content_region_avail()[0])
        spacing = style.item_spacing[0]
        natural_widths = tuple(
            imgui.calc_text_size(label)[0] + style.frame_padding[0] * 2.0
            for _value, label in choices
        )
        fits_one_row = (
            sum(natural_widths) + spacing * max(0, len(choices) - 1)
            <= available
        )
        line_width = 0.0
        result = selected
        for index, ((value, label), natural_width) in enumerate(
            zip(choices, natural_widths)
        ):
            if fill_row:
                width = (
                    (available - spacing * max(0, len(choices) - 1))
                    / max(1, len(choices))
                    if fits_one_row
                    else available
                )
                same_line = fits_one_row and index > 0
            else:
                width = min(natural_width, available)
                same_line = (
                    line_width > 0.0
                    and line_width + spacing + width <= available
                )
            if same_line:
                imgui.same_line()
                line_width += spacing + width
            else:
                line_width = width
            button_scope = (
                push_button_selected()
                if selected == value
                else push_button_surface()
            )
            try:
                button_fn = getattr(
                    globals().get("CustomWidgets"),
                    "button",
                    imgui.button,
                )
                if button_fn(
                    f"{label}##{id_prefix}{value}",
                    (max(1.0, width), getattr(self, "_compact_button_height", 0.0) or 0.0),
                ):
                    result = value
            finally:
                button_scope.pop()
            if natural_width > width and imgui.is_item_hovered():
                request_item_tooltip(
                    label,
                    priority=HoverPriority.TRUNCATED_TEXT,
                )
        return result

    @staticmethod
    def _category_display_label(value: str, label: str) -> str:
        """Translate preset/sentinel labels; custom folder names stay user text."""
        if (
            value in ("", CATEGORY_FILTER_ALL, CATEGORY_FILTER_UNCATEGORIZED)
            or value in PRESET_CATEGORY_LABELS
        ):
            return _T(label)
        return label

    def _category_choice_rows(
        self,
        snapshot: AssetLibrarySnapshot,
        *,
        with_counts: bool = True,
    ) -> list[tuple[str, str]]:
        rows: list[tuple[str, str]] = []
        for value, label, count in category_filter_options(snapshot):
            display = self._category_display_label(value, label)
            rows.append((value, f"{display} ({count})" if with_counts else display))
        return rows

    def _draw_quick_search_and_category(self, snapshot: AssetLibrarySnapshot) -> None:
        """搜索框与分类下拉同一行: 分类按选中文字自适应宽度, 搜索框占剩余宽度。"""
        if not is_valid_category_filter(snapshot, self.quick_category_filter):
            self.quick_category_filter = CATEGORY_FILTER_ALL
        items = self._category_choice_rows(snapshot)
        preview = next((text for value, text in items if value == self.quick_category_filter), items[0][1])
        style = imgui.get_style()
        available = max(1.0, imgui.get_content_region_avail()[0])
        # 与 Dropdown.render 的内部布局一致: 左右内容边距 + 文本 + 文本与箭头间距 + 箭头
        side_pad = get_theme().spacing.card_padding[0] * 2.0
        arrow = control_height() * 0.4
        arrow_gap = max(4.0, style.frame_padding[0])
        natural = side_pad * 2.0 + imgui.calc_text_size(preview)[0] + arrow_gap + arrow + 2.0
        category_width = min(available * 0.5, natural)
        search_width = max(1.0, available - category_width - style.item_spacing[0])
        imgui.set_next_item_width(search_width)
        input_scope = push_text_input()
        changed, value = imgui.input_text_with_hint(
            "##AssetLibraryQuickSearch",
            _T("Search reference assets"),
            self.quick_search,
        )
        input_scope.pop()
        search_height = imgui.get_item_rect_size()[1]
        if changed:
            self.quick_search = value
        imgui.same_line()
        # 下拉与搜索框同高 (以搜索框实际绘制高度为准)
        self._draw_quick_category_filter(snapshot, width=category_width, height=search_height)

    def _draw_quick_category_filter(self, snapshot: AssetLibrarySnapshot, width: float | None = None,
                                    height: float = 0.0) -> None:
        if not is_valid_category_filter(snapshot, self.quick_category_filter):
            self.quick_category_filter = CATEGORY_FILTER_ALL
        items = self._category_choice_rows(snapshot)
        preview = next(
            (text for value, text in items if value == self.quick_category_filter),
            items[0][1],
        )
        if self._category_dropdown is None:
            self._category_dropdown = Dropdown(
                dropdown_style(),
                f"##AssetCategoryFilter_{self.owner_id}",
            )
        theme = get_theme()
        self._category_dropdown.style(dropdown_style()).padding(
            theme.spacing.card_padding[0] * 2.0
        )
        self._category_dropdown.size(
            max(1.0, imgui.get_content_region_avail()[0] if width is None else width),
            height,
        )
        changed, new_value = self._category_dropdown.render(
            preview,
            items,
            self.quick_category_filter,
        )
        if changed:
            self.quick_category_filter = str(new_value)
        if (
            self._category_dropdown.preview_truncated
            and self._category_dropdown.trigger_hovered
        ):
            request_item_tooltip(
                preview,
                priority=HoverPriority.TRUNCATED_TEXT,
            )

    def draw_quick_library(
        self,
        app: "AIStudio",
        *,
        results_height: float = 0.0,
        reserved_height_after_results: float = 0.0,
        on_manage: Callable[[], None] | None = None,
    ) -> tuple[str, str] | None:
        self.begin_quick_library_session()
        try:
            snapshot = self._quick_snapshot_cached()
            self.library_error = ""
        except Exception as exc:
            self.library_error = str(exc)
            snapshot = AssetLibrarySnapshot(read_only=True, diagnostics=(self.library_error,))
        available = max(1.0, imgui.get_content_region_avail()[0])
        # 紧凑的媒体筛选行: 按钮高度压到正文行高 + 少量内边距
        compact_height = imgui.get_text_line_height() + 6.0
        imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (imgui.get_style().frame_padding[0] * 0.75, 3.0))
        self._compact_button_height = compact_height
        filter_row_pos = imgui.get_cursor_pos()
        self.quick_media_filter = self._draw_wrapped_choices(
            (
                ("all", _T("All")),
                ("image", _T("Image")),
                ("video", _T("Video")),
                ("audio", _T("Audio")),
            ),
            self.quick_media_filter,
            "QuickMedia",
        )
        manage_label = _T("Manage")
        style = imgui.get_style()
        manage_width = (
            imgui.calc_text_size(manage_label)[0]
            + style.frame_padding[0] * 2.0
        )
        imgui.set_cursor_pos(
            (
                filter_row_pos[0] + max(0.0, available - manage_width),
                filter_row_pos[1],
            )
        )
        manage_scope = push_button_style(get_theme().controls.buttons.default)
        imgui.push_style_color(imgui.Col.TEXT, get_theme().palette.text_muted)
        if CustomWidgets.button(manage_label, (manage_width, compact_height)):
            self.request_manager()
            # The quick library is also embedded in the App-owned Picker,
            # which is a regular stable window rather than an ImGui Popup.
            # Closing the current native popup here would therefore target an
            # unrelated dropdown/modal when the Picker is pinned.  Let the
            # embedding surface explicitly decide whether it should close.
            if on_manage is not None:
                on_manage()
        imgui.pop_style_color(1)
        manage_scope.pop()
        imgui.pop_style_var(1)
        self._compact_button_height = 0.0
        self._draw_quick_search_and_category(snapshot)

        sources = self._sources(snapshot)
        self.last_source_count = len(sources)
        if results_height <= 0.0:
            return self._draw_quick_sources(snapshot, sources, app)

        results_height = _fit_results_height(
            results_height,
            max(1.0, imgui.get_content_region_avail()[1]),
            reserved_height_after_results,
        )

        scrollbar_scope = push_scrollbar(get_theme().palette.bg_base)
        child_visible = imgui.begin_child(
            "##AssetLibraryQuickResults",
            (0.0, results_height),
            imgui.ChildFlags.FRAME_STYLE,
            imgui.WindowFlags.ALWAYS_VERTICAL_SCROLLBAR,
        )
        picked = self._draw_quick_sources(snapshot, sources, app) if child_visible else None
        if child_visible:
            self.quick_scroll_y = float(imgui.get_scroll_y())
        imgui.end_child()
        scrollbar_scope.pop()
        return picked

    @staticmethod
    def _quick_grid_geometry(available: float) -> tuple[int, float, float]:
        """随可用宽度自适应列数, 规则与资产建造台网格一致 (最小卡宽 180, 间距 10)。"""
        gap = 10.0
        available = max(1.0, float(available))
        minimum_card = 180.0 * GLOBAL_SCALE
        columns = max(1, int((available + gap) / (minimum_card + gap)))
        width = (available - gap * (columns - 1)) / columns
        return columns, max(1.0, width), gap

    def splat_cover(self, asset: ManagedAsset, app: AIStudio) -> tuple[str, bool]:
        """A point cloud's cover, requested when missing, and whether it was set from the preview (rather than
        the preview's opening view)."""
        path = self._model_cover(asset, app)
        return path, bool(path) and path == str(custom_model_cover(self.service.store.root, asset.id))

    def _model_cover(self, asset: ManagedAsset, app: AIStudio, *, force: bool = False) -> str:
        cache = self.service.model_previews
        cache.allow_automatic = get_pref().model_preview_quality != "low"
        return cache.request(asset, app, force=force)

    def _quick_card_texture(
        self,
        snapshot: AssetLibrarySnapshot,
        item,
        app: "AIStudio | None",
    ) -> tuple[int, object | None]:
        """Resolve a card preview without submitting an extra ImGui item."""
        fallback = TexturePool.get_tex_id("media/new")
        path = self.service.store.managed_path(item)
        exists = managed_file_exists(path)
        if item.media_type == MediaType.VIDEO and exists:
            tex_id = VideoThumbnailCache.get_tex_id(str(path), fallback)
        elif item.media_type in {MediaType.MODEL, MediaType.SPLAT}:
            # Lightweight callers may render the picker without an app owner.
            # In that case use an already generated cover and avoid scheduling
            # asynchronous work with a ``None`` app handle.
            preview = (
                self._model_cover(item, app)
                if app is not None
                else self.service.model_previews.path(item)
            )
            fallback_icon = "generation/model" if item.media_type == MediaType.MODEL else "material_symbols/scatter_plot"
            tex_id = TexturePool.get_preview_tex_id(preview) if preview else TexturePool.get_tex_id(fallback_icon)
        elif item.media_type == MediaType.AUDIO:
            tex_id = TexturePool.get_tex_id("media/paste")
        elif item.media_type == MediaType.GROUP and exists:
            tex_id = group_preview_texture(str(path), fallback)
        else:
            tex_id = TexturePool.get_preview_tex_id(str(path)) if exists else fallback
        return tex_id, TexturePool.get_tex(tex_id)

    def _draw_quick_card(
        self,
        snapshot: AssetLibrarySnapshot,
        kind: str,
        item,
        app: "AIStudio | None",
        card_width: float,
        layout: tuple[float, float, float],
        item_index: int,
        selected: bool,
    ) -> bool:
        """Paint one prompt-picker card and return whether it was clicked."""
        card_height, content_width, header_height = layout
        style = imgui.get_style()
        theme = get_theme()
        pad_x, pad_y = style.frame_padding
        card_min = imgui.get_cursor_screen_pos()
        clicked = CustomWidgets.invisible_button(
            "##QuickAssetCard", (card_width, card_height)
        )
        card_max = (card_min[0] + card_width, card_min[1] + card_height)
        hovered = imgui.is_item_hovered()
        if hovered and kind == "asset" and app is not None and imgui.is_mouse_clicked(imgui.MouseButton.MIDDLE):
            self.request_preview(app, asset_id=item.id)
        draw_list = imgui.get_window_draw_list()
        fill = imgui.get_color_u32(theme.palette.surface)
        border = imgui.get_color_u32(imgui.Col.BORDER)
        draw_asset_card_background(
            draw_list,
            card_min,
            card_max,
            fill,
            border,
            style.frame_border_size,
            theme.radius.card,
        )
        if selected:
            draw_asset_card_selection(
                draw_list,
                card_min,
                card_max,
                imgui.get_color_u32(theme.palette.accent),
                theme.radius.card,
            )
        elif hovered:
            draw_smooth_rect_filled(
                draw_list,
                card_min,
                card_max,
                imgui.get_color_u32(theme.palette.surface_hovered),
                theme.radius.card,
                target="controls",
            )

        content_min = (card_min[0] + pad_x, card_min[1] + pad_y)
        title = self._display_name(kind, item)
        if item.favorite:
            title += "  ★"
        if bool(getattr(imgui.get_io(), "key_alt", False)) and item_index < 9:
            title = f"Alt+{item_index + 1}  {title}"
        draw_ellipsized_text(
            draw_list,
            content_min,
            (content_min[0] + content_width, content_min[1] + header_height),
            _imgui_visible_text(title),
            theme.palette.text,
            align=(0.0, 0.5),
        )

        thumb_min = (
            content_min[0],
            content_min[1] + header_height + 4.0,
        )
        thumb_max = (
            content_min[0] + content_width,
            thumb_min[1] + content_width * 0.75,
        )
        tex_id, texture = self._quick_card_texture(snapshot, item, app)
        draw_smooth_rect_filled(
            draw_list,
            thumb_min,
            thumb_max,
            imgui.get_color_u32(theme.palette.bg_base),
            theme.radius.control,
            target="controls",
        )
        if tex_id in fallback_glyph_ids():
            draw_fallback_glyph(draw_list, tex_id, thumb_min, thumb_max,
                                imgui.get_color_u32(theme.palette.text_muted))
        elif texture is not None and texture.width > 0 and texture.height > 0:
            CustomWidgets.draw_fitted_image(
                draw_list,
                tex_id,
                thumb_min,
                thumb_max,
                texture.width / max(texture.width, texture.height, 1),
                texture.height / max(texture.width, texture.height, 1),
                theme.radius.control,
                mode="FILL",
            )
        try:
            badge = prepare_asset_type_badge(
                item.media_type.value,
                content_width * 0.75,
                theme=theme,
            )
            draw_asset_type_badge(
                draw_list,
                app,
                thumb_min,
                thumb_max,
                item.media_type.value,
                content_width * 0.75,
                caption_visible=False,
                prepared=badge,
            )
        except (AttributeError, RuntimeError, TypeError, ValueError):
            # A badge is cosmetic; lightweight test themes may not provide it.
            pass
        if hovered:
            self._draw_quick_card_hover(kind, item, tex_id, texture, app)
        return bool(clicked)

    def _draw_quick_card_hover(self, kind, item, tex_id, texture, app) -> None:
        """资产库卡片悬停: 与资产管理同一套预览 (原始宽高比, 名称/备注/尺寸)。"""
        if app is None or kind != "asset":
            detail = self._source_detail(kind, item)
            if detail:
                request_item_tooltip(detail)
            return
        from ..gui.hover_media import HoverMedia, draw_media_hover

        if item.media_type == MediaType.AUDIO:
            return
        path = str(self.service.store.managed_path(item))
        kind = {MediaType.IMAGE: "image", MediaType.VIDEO: "video"}.get(item.media_type, "file")
        preview = self.service.model_previews.path(item) if item.media_type == MediaType.MODEL else ""
        details = (_T("Resource group · %d items") % item.group_count if item.media_type == MediaType.GROUP
                   else _T("Model") if item.media_type == MediaType.MODEL else "")
        draw_media_hover(app, HoverMedia(
            path=path, kind=kind, title=item.display_name, note=item.note.strip(), details=details,
            preview_path=str(preview or ""), key=f"managed_asset:{item.id}",
        ), tex_id=tex_id if kind != "video" else None)

    def _draw_quick_sources(
        self,
        snapshot: AssetLibrarySnapshot,
        sources,
        app: "AIStudio | None" = None,
    ) -> tuple[str, str] | None:
        picked = None
        if not sources:
            message = self.library_error or _T("No reusable assets yet. Open Manage to import files.")
            imgui.text_wrapped(message)
        else:
            available = max(1.0, imgui.get_content_region_avail()[0])
            columns, card_width, gap = self._quick_grid_geometry(available)
            layout = asset_card_layout(
                card_width,
                imgui.get_style().frame_padding,
                imgui.get_font_size(),
            )
            self.quick_selected_index = max(0, min(self.quick_selected_index, len(sources) - 1))
            if imgui.is_key_pressed(imgui.Key.KEY_UP_ARROW, repeat=True):
                self.quick_selected_index = (self.quick_selected_index - columns) % len(sources)
            if imgui.is_key_pressed(imgui.Key.KEY_DOWN_ARROW, repeat=True):
                self.quick_selected_index = (self.quick_selected_index + columns) % len(sources)
            if imgui.is_key_pressed(imgui.Key.KEY_LEFT_ARROW, repeat=True):
                self.quick_selected_index = (self.quick_selected_index - 1) % len(sources)
            if imgui.is_key_pressed(imgui.Key.KEY_RIGHT_ARROW, repeat=True):
                self.quick_selected_index = (self.quick_selected_index + 1) % len(sources)
            if imgui.is_key_pressed(imgui.Key.KEY_ENTER, repeat=False) \
                or imgui.is_key_pressed(imgui.Key.KEY_KEYPAD_ENTER, repeat=False):
                picked = (sources[self.quick_selected_index][0], sources[self.quick_selected_index][1].id)
            flags = imgui.TableFlags.NO_BORDERS_IN_BODY | imgui.TableFlags.SIZING_FIXED_FIT
            imgui.push_style_var(imgui.StyleVar.CELL_PADDING, (gap * 0.5, gap * 0.5))
            try:
                if imgui.begin_table(
                    "##AssetLibraryQuickCardGrid",
                    columns,
                    flags,
                    (card_width * columns + gap * (columns - 1), 0.0),
                ):
                    try:
                        for column in range(columns):
                            imgui.table_setup_column(
                                f"##AssetLibraryQuickCardColumn{column}",
                                imgui.TableColumnFlags.WIDTH_FIXED,
                                card_width,
                            )
                        row_height = layout[0] + gap
                        rows = (len(sources) + columns - 1) // columns
                        clipper = imgui.ListClipper()
                        clipper.begin(rows, row_height)
                        while clipper.step():
                            for row in range(clipper.display_start, clipper.display_end):
                                imgui.table_next_row(imgui.TableRowFlags.NONE, row_height)
                                for column in range(columns):
                                    imgui.table_next_column()
                                    item_index = row * columns + column
                                    if item_index >= len(sources):
                                        continue
                                    kind, item = sources[item_index]
                                    imgui.push_id(f"{kind}_{item.id}")
                                    try:
                                        if self._draw_quick_card(
                                            snapshot,
                                            kind,
                                            item,
                                            app=app,
                                            card_width=card_width,
                                            layout=layout,
                                            item_index=item_index,
                                            selected=item_index == self.quick_selected_index,
                                        ):
                                            self.quick_selected_index = item_index
                                            picked = (kind, item.id)
                                    finally:
                                        imgui.pop_id()
                        clipper.end()
                    finally:
                        imgui.end_table()
            finally:
                imgui.pop_style_var()
        return picked

    def request_import(self, app: "AIStudio") -> None:
        """Open the existing shared-library file picker from a bench entry."""
        self._invoke_import(app)

    def request_removed_assets(self) -> None:
        """Open durable soft-removed records in the shared asset browser."""
        self.request_manager()
        self.manager_show_removed = True
        self.search = ""
        self.category_filter = CATEGORY_FILTER_ALL
        self._cancel_edit()

    def remove_assets(self, asset_ids: Iterable[str], app: "AIStudio", *, notify: bool = True) -> bool:
        """One transaction for a frozen selection; managed files remain intact.

        ``notify=False`` leaves the success message to a caller that reports a combined count.
        """
        try:
            changed = self.service.store.hide_assets(tuple(asset_ids))
        except Exception as exc:
            app.push_error_message(str(exc))
            return False
        if self.edit_id in changed:
            self._cancel_edit()
        if changed and notify:
            app.push_success_message(_T("Removed %d asset(s). Restore them from Recently removed.") % len(changed))
        return True

    def restore_assets(self, asset_ids: Iterable[str], app: "AIStudio") -> bool:
        try:
            changed = self.service.store.restore_assets(tuple(asset_ids))
        except Exception as exc:
            app.push_error_message(str(exc))
            return False
        if changed:
            app.push_success_message(_T("Restored %d asset(s)") % len(changed))
        return True

    def favorite_assets(self, asset_ids: Iterable[str], favorite: bool, app: "AIStudio") -> bool:
        try:
            self.service.store.set_assets_favorite(tuple(asset_ids), favorite)
        except Exception as exc:
            app.push_error_message(str(exc))
            return False
        return True

    def request_move_assets(self, asset_ids: Iterable[str]) -> None:
        identifiers = tuple(dict.fromkeys(asset_ids))
        if not identifiers:
            return
        self.request_manager()
        self._cancel_edit()
        self.edit_kind = "move"
        self.edit_id = identifiers[0]
        self.edit_asset_ids = identifiers

    def request_edit_asset(self, asset_id: str) -> None:
        """Select an existing asset in the shared asset browser's inspector."""
        asset = self.service.snapshot().assets.get(asset_id)
        if asset is None or asset.hidden:
            return
        self.request_manager()
        self._begin_edit("asset", asset)

    def _invoke_import(self, app: "AIStudio") -> None:
        callback_id = FileCallbackRegistry.register_callback(self._on_files_selected, app)
        if not callback_id:
            app.push_error_message("The file picker is busy. Close it and try again.")
            return
        bpy.ops.bas.file_importer(
            "INVOKE_DEFAULT",
            callback_id=callback_id,
            filter_glob=_asset_library_filter_glob(),
        )

    def _on_files_selected(self, paths: list[str], app: "AIStudio") -> None:
        app.settings_panel._history_window.browser.import_job.selected(paths, app)

    def _asset_drag_payload(self, asset: ManagedAsset) -> AssetDragPayload:
        reference = asset.local_reference
        path = str(self.service.store.managed_path(asset))
        if reference and asset.media_type == MediaType.IMAGE:
            path = reference.get("crop_path") or path
        return AssetDragPayload(
            media_kind=asset.media_type.value, path=path,
            label=asset.display_name, source="library", asset_id=asset.id,
            model_structure=model_structure_from_tags(asset.tags),
            source_locations=asset.source_locations,
            local_reference=deepcopy(reference),
            preview_path=self.service.model_previews.path(asset) if asset.media_type == MediaType.MODEL else "",
        )

    def browser_payload(self, asset: ManagedAsset) -> AssetDragPayload:
        """Share the library drag payload, focus crop included, with the main asset browser."""
        return self._asset_drag_payload(asset)

    def browser_texture(self, asset: ManagedAsset, app: AIStudio) -> tuple[int, bool]:
        return self._manager_card_texture(asset, app)

    def _cancel_edit(self) -> None:
        self.edit_kind = ""
        self.edit_id = ""
        self.edit_asset_ids = ()

    def _begin_edit(self, kind: str, item: ManagedAsset) -> None:
        self._cancel_edit()
        self.edit_kind = kind
        self.edit_id = item.id

    @staticmethod
    def _source_detail(kind: str, item) -> str:
        """Format the tooltip a quick picker card shows without a media preview."""
        name = AssetLibraryUI._display_name(kind, item)
        media_type = _T(_MEDIA_TYPE_TITLE[getattr(item, "media_type", MediaType.IMAGE)])
        note = str(getattr(item, "note", "")).strip()
        return "\n".join(
            part for part in (name, media_type, note) if part
        )

    def _manager_card_texture(
        self,
        asset: ManagedAsset,
        app: "AIStudio",
    ) -> tuple[int, bool]:
        """Resolve a manager card's preview without submitting an ImGui item."""
        path = self.service.store.managed_path(asset)
        fallback = TexturePool.get_tex_id("media/new")
        exists = managed_file_exists(path)
        if asset.media_type == MediaType.VIDEO and (exists or asset.storage_mode == "external"):
            return VideoThumbnailCache.get_tex_id(str(path), fallback), exists
        if asset.media_type == MediaType.MODEL:
            preview = self._model_cover(asset, app)
            return (TexturePool.get_preview_tex_id(preview) if preview else TexturePool.get_tex_id("generation/model")), exists
        if asset.media_type == MediaType.SPLAT:
            # Its cover: the view set from the preview, or the preview's opening view (``model_previews``).
            preview = self._model_cover(asset, app)
            return (TexturePool.get_preview_tex_id(preview) if preview
                    else TexturePool.get_tex_id("material_symbols/scatter_plot")), exists
        if asset.media_type == MediaType.GROUP and exists:
            return group_preview_texture(str(path), fallback), exists
        if asset.media_type == MediaType.AUDIO:
            return TexturePool.get_tex_id("media/paste"), exists
        if exists or asset.storage_mode == "external" and asset.media_type == MediaType.IMAGE:
            return TexturePool.get_preview_tex_id(str(path)), exists
        return fallback, exists

    def request_manager(self) -> None:
        """Open the shared asset browser on the next draw."""
        self.manager_show_removed = False
        self.manager_open = True

    @property
    def quick_preview_active(self) -> bool:
        return self._quick_look is not None and self._quick_look.visible

    @property
    def quick_preview_modal(self) -> bool:
        return self._quick_look is not None and self._quick_look.covers_workspace

    def sync_quick_preview_drag(self) -> None:
        if self._quick_look is not None:
            self._quick_look.sync_drag_visibility()

    def request_preview(self, app: AIStudio, *, asset_id: str = "", record: dict | None = None,
                        output_path: str = "", show_details: bool = False) -> None:
        # AssetBrowser uses this module's managed-file helpers; delay the UI
        # import until both modules have initialized to break that cycle.
        from ..component.asset_quick_look import AssetQuickLook

        if self._quick_look is None:
            self._quick_look = AssetQuickLook(app)
        self._quick_look.open(asset_id=asset_id, record=record, output_path=output_path, show_details=show_details)

    def finish_quick_look_drop(self) -> None:
        if self._quick_look is not None:
            self._quick_look.close()

    def close_manager(self) -> None:
        if self._quick_look is not None:
            self._quick_look.close()
        self.manager_open = False
        self._cancel_edit()

    def draw_lifecycle_overlays(self, app: AIStudio) -> None:
        browser = app.settings_panel._history_window.browser
        app.font_manager.push_content_font(13 * browser.unit)
        try:
            browser.import_job.draw_overlay()
            browser.lifecycle.draw()
            if self.quick_preview_active:
                self._quick_look.browser.lifecycle.draw()
        finally:
            imgui.pop_font()

    def draw_manager(self, app: "AIStudio") -> None:
        if self.quick_preview_active:
            self._quick_look.draw()
            return
        if not self.manager_open:
            return

        # All browse/manage entries now share the persistent asset browser.
        window = app.settings_panel._history_window
        window.open()
        browser = window.browser
        browser.refresh(force=True)
        if self.manager_show_removed:
            browser.state.section, browser.state.category = "trash", "all"
        if self.edit_id:
            ids = set(self.edit_asset_ids or (self.edit_id,))
            browser.state.selected = [row.key for row in browser.rows if row.managed and row.managed.id in ids]
            browser.state.inspector = True
            if self.edit_kind == "move":
                browser._assign_popup = True
        self.manager_open = False
        self.manager_show_removed = False
        self._cancel_edit()
        return
