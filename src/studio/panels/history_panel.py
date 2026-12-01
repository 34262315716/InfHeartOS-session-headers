from __future__ import annotations

import bpy
import gpu
import os
import subprocess
import sys
import time

from datetime import datetime
from functools import lru_cache
from typing import TYPE_CHECKING, Callable, Literal
from pathlib import Path
from shutil import copyfile, copyfileobj, SameFileError

from fragfx import effects as fxe
from slimgui import imgui

from ...i18n import _T
from ..audio.sound_manager import SoundManager
from ..clients.base import StudioHistory, StudioHistoryItem
from ..clients.history.generation_store import read_generation_records
from ..account.session_scope import SessionScope
from ..account.task_query import TaskQuery
from ..clients.submission_params import prompt_reference_tokens_from_spec
from ..context_menu.manager import ContextMenuManager
from ..context_menu.providers.history import HistoryImageResult, HistoryItemMenuProvider
from ..context_menu.providers.bench_asset import BenchAssetMenuProvider, BenchControlsMenuProvider
from ..assets.bindings import expand_atomic_reference_tokens
from ..assets.service import AssetLibraryService
from ..assets.models import ManagedAsset
from ..assets.group_ui import draw_group_expand_button, group_preview_texture
from ..assets.ui import invalidate_file_probe_cache, managed_file_exists
from ..core.common import GenerationType
from ..core.asset_origin import AssetOrigin, payload_asset_origin
from ..core.generation_state import GenerationStateStore
from ..core.splat import is_splat_path
from ..core.source_locations import result_source_locations
from ..core.media_normalize import image_dimensions
from ..core.seamless_texture import file_preview, stored_label, texture_maps
from ..descriptors.asset_list import (
    PreparedAssetTypeBadge,
    draw_asset_count_badge,
    draw_asset_type_badge,
    prepare_asset_type_badge,
)
from ..descriptors.images import AppHelperDraw
from ..gui.scene_surfaces import draw_chip
from ..gui.task_status_text import task_state_text
from .. import task_status
from ..gui.app.style_scopes import (
    push_icon_tab_bar,
    push_panel_body,
    push_scrollbar,
    push_shell_window,
)
from ..gui.panel_header import PanelHeaderState, draw_panel_header
from ..gui.app.scale import GLOBAL_SCALE
from ..gui.app.themes import Theme, get_theme, state
from ..seamless.material import apply_seamless_texture
from ..gui.components.loading_spinner import draw_loading_spinner
from ..gui.app.themes.const import _TRANSPARENT, _WHITE
from ..gui.app.themes.presentation import is_palette_theme
from ..gui.app.vfx.vfx import emit
from ..gui.app.themes.scheme import Color
from ..gui.controls import (
    ImageCell,
    Button,
    Frame,
    IconButton,
    IconButtonStyle,
    TextButtonStyle,
    icon_button_style,
    text_button_style,
)
from ..gui.panel_resize import draw_resize_edge_highlights, draw_window_resize_handles
from ..gui.paint import (
    BoxStyle,
    WidgetState,
    draw_ellipsized_text,
    draw_stroke_layers,
    paint_box,
    draw_smooth_rect,
    draw_smooth_rect_filled,
    stroke_layers,
)
from ..gui.panel_transition import PanelEntranceEdge, panel_entrance_state
from ..gui.texture import TexturePool
from ..gui.video_preview import VideoThumbnailCache
from ..gui.hover_media import media_hover_frame, media_preview_size
from ..gui.tooltip import (
    BLENDER_TOOLTIP_DELAY_MS,
    HoverRect,
    draw_item_tooltip,
    draw_text_tooltip,
)
from ..gui.widgets import CustomWidgets, mouse_hovering_rect, with_child
from ..gui.asset_browser_chrome import THUMBNAIL_SIZE_BAR_HEIGHT, draw_thumbnail_size_bar
from ..gui.display_scale import ui_unit
from ..gui.asset_drag import (
    asset_drag_active,
    asset_drag_source,
    current_asset_payload,
    get_asset_drag,
)
from ..gui.asset_card import (
    asset_card_layout, draw_asset_card_background,
    draw_asset_card_checkbox, draw_asset_card_selection,
)
from ..gui.asset_drag_payload import (
    AssetDragPayload, bundle_asset_payloads, iter_asset_payloads, model_structure_from_tags, material_version_payload,
)
from ...utils.mp4_info import MP4Info, get_mp4_info
from ...utils.asset_video_preview import prepare_video_payloads_async
from ..gui.window_bounds import (
    clamp_size, center_pos_in_safe, compact_panel_drag_hover, get_viewport_safe_rect,
    get_workbench_panel_budget, history_panel_layout,
)
from ..ops import FileCallbackRegistry
from ..profiler import scope_begin, scope_end
from ..scene_actions.activity import known_progress
from ..image_edit.matting_activity import matting_submitting
from ...logger import logger
from ...ops import ReplaceImage, ReplaceModel, ReplaceVideo
from ...ops.drag_splat import begin_splat_placement
from ...timer import Timer
from ...utils import get_pref, mark_preferences_changed

if TYPE_CHECKING:
    from .app import AIStudio

_MP4_INFO_CACHE: dict[str, MP4Info | None] = {}
_BOTTOM_ACTIONS_H = 88.0  # 与 generation_panel 底部生成按钮同高
# Card size of both bench grids, in percent of the 180-unit column baseline;
# the bar edits the same ``asset_bench_card_size_percent`` preference as Settings.
_BENCH_THUMBNAIL_MIN = 50.0
_BENCH_THUMBNAIL_MAX = 180.0
_BENCH_THUMBNAIL_DEFAULT = 100.0
# Ctrl + middle drag: pixels of pointer travel per percent of card size.
_BENCH_ZOOM_PIXELS_PER_PERCENT = 1.8
# How long the bottom refresh shows its done tick.
_BENCH_REFRESH_DONE_SECONDS = 1.5
# 窗口标志每帧相同; 在模块级拼好, 避免逐帧重复 IntFlag 构造/OR 运算。
_HISTORY_WIN_FLAGS = (
    imgui.WindowFlags.NO_RESIZE
    | imgui.WindowFlags.NO_COLLAPSE
    | imgui.WindowFlags.NO_TITLE_BAR
    | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
    | imgui.WindowFlags.NO_SCROLLBAR
    | imgui.WindowFlags.NO_SAVED_SETTINGS
    # A docked base surface like the shell: a click must not raise it above
    # floating panels laid over it, such as automatic part discovery.
    | imgui.WindowFlags.NO_BRING_TO_FRONT_ON_FOCUS
)
_SEAMLESS_STOPS = (
    (0.3, (1.0, 1.0, 1.0, 1.0)),
    (0.7, (1.0, 1.0, 1.0, 0.1)),
    (0.8, (1.0, 1.0, 1.0, 0.0)),
)
_HISTORY_VIDEO_TITLE_COLOR = (1.0, 0.341176, 0.2, 1.0)  # #FF5733
_HISTORY_MODEL_TITLE_COLOR = (1.0, 0.764706, 0.0, 1.0)  # #FFC300
_HISTORY_DETAIL_POPUP_ID = "##HistoryItemDetails"
_HISTORY_DETAIL_SIZE = (1040.0, 900.0)
_HISTORY_DETAIL_MIN_SIZE = (700.0, 560.0)
_BenchToolbarTheme = tuple[BoxStyle, tuple[float, float], float, float, TextButtonStyle]
_BenchToolbarMetrics = tuple[BoxStyle, tuple[float, float], float, float, float]
_BenchSelectionLayout = tuple[tuple[str, str], float, tuple[tuple[float, float], ...], float]
_BENCH_TOOLBAR_THEME_CACHE: tuple[Theme, _BenchToolbarTheme] | None = None


def _history_select_all_shortcut_owned() -> bool:
    """Keep list shortcuts away from text editors, popups and Blender objects."""
    io = imgui.get_io()
    return bool(
        imgui.is_window_focused(imgui.FocusedFlags.CHILD_WINDOWS)
        and not io.want_text_input
        and not imgui.is_any_item_active()
        and not imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP)
    )


def _bench_toolbar_theme() -> _BenchToolbarTheme:
    """Resolve toolbar surfaces once for each active theme identity."""
    global _BENCH_TOOLBAR_THEME_CACHE
    theme = get_theme()
    cached = _BENCH_TOOLBAR_THEME_CACHE
    if cached is not None and cached[0] is theme:
        return cached[1]
    window_stroke = theme.controls.window.stroke
    strokes = tuple((color, window_stroke.thickness)
                    for color in (window_stroke.outer, window_stroke.inner) if color is not None)
    stroke_width = sum(max(0.0, float(width)) for _, width in strokes)
    padding = (theme.spacing.card_padding[0] * 0.6, theme.spacing.card_padding[1] * 0.5)
    frame_style = BoxStyle(theme.radius.card * 1.6, fill=theme.palette.surface_raised, strokes=strokes)
    skin = theme.controls.buttons.default
    button_style = text_button_style(skin.fill, skin.label, rounding=theme.radius.tab)
    values = (frame_style, padding, stroke_width,
              max(4.0, theme.spacing.tab_cell_padding[0] * 2.0), button_style)
    _BENCH_TOOLBAR_THEME_CACHE = (theme, values)
    return values


_BENCH_CLICK_MODE_COUNT = 3  # Place, Replace, Copy


def _wheel_click_mode(mode: int, pending: float, wheel: float) -> tuple[int, float]:
    """Step the click mode one entry per wheel notch, wrapping around.

    Wheel down moves forward (Place -> Replace -> Copy); fractional trackpad
    deltas accumulate so one gesture never skips several modes at once.
    """
    if not wheel:
        return mode, pending
    pending = pending + wheel if pending * wheel >= 0.0 else wheel
    if abs(pending) < 1.0:
        return mode, pending
    step = -1 if pending > 0.0 else 1
    return (mode + step) % _BENCH_CLICK_MODE_COUNT, 0.0


def _bench_toolbar_button_metrics(content_width: float) -> tuple[float, float]:
    """Size the bench toolbar against six history filters and two actions."""
    gap = min(_bench_toolbar_theme()[3], max(2.0, (content_width - 8.0 * 30.0) / 7.0))
    height = max(1.0, min(imgui.get_text_line_height() * 2.0,
                          (content_width - gap * 7.0) / 8.0))
    return height, gap


def _bench_toolbar_frame_metrics(available_width: float) -> _BenchToolbarMetrics:
    frame_style, padding, stroke_width, _default_gap, _button_style = _bench_toolbar_theme()
    content_width = max(1.0, available_width - (stroke_width + padding[0]) * 2.0)
    height, gap = _bench_toolbar_button_metrics(content_width)
    return frame_style, padding, content_width, height, gap


def _push_bench_toolbar_frame(
    identifier: str, metrics: _BenchToolbarMetrics, *, content_height: float | None = None,
) -> Frame:
    frame_style, padding, _content_width, button_height, _gap = metrics
    stroke_width = _bench_toolbar_theme()[2]
    height = button_height if content_height is None else content_height
    return (Frame(frame_style, identifier)
            .size(0, height + (stroke_width + padding[1]) * 2.0)
            .padding(*padding).push())


def _bench_selection_layout(
    available_width: float, button_height: float, gap: float,
) -> _BenchSelectionLayout:
    """Measure the text controls before painting their enclosing toolbar."""
    style = imgui.get_style()
    labels = (_T("Select all"), _T("Clear"))
    button_width = max(button_height, *(imgui.calc_text_size(label)[0] + style.frame_padding[0] * 2.0
                                       for label in labels))
    positions = [(0.0, 0.0)]
    if button_width * 2.0 + gap <= available_width:
        positions.append((button_width + gap, 0.0))
    else:
        positions.append((0.0, button_height + style.item_spacing[1]))
    content_height = positions[-1][1] + button_height
    return labels, button_width, tuple(positions), content_height


def _draw_bench_selection_controls(
    app: AIStudio, count: int, select_all_id: str, clear_id: str,
    *, button_height: float | None = None, gap: float | None = None,
    layout: _BenchSelectionLayout | None = None,
) -> tuple[bool, bool]:
    """Use matching full-height buttons, wrapping inside the toolbar as needed."""
    available_width = imgui.get_content_region_avail()[0]
    if button_height is None or gap is None:
        default_height, default_gap = _bench_toolbar_button_metrics(available_width)
        button_height = default_height if button_height is None else button_height
        gap = default_gap if gap is None else gap
    if layout is None:
        layout = _bench_selection_layout(available_width, button_height, gap)
    labels, button_width, positions, content_height = layout
    origin = imgui.get_cursor_screen_pos()
    button_style = _bench_toolbar_theme()[4]
    padding_x = imgui.get_style().frame_padding[0]
    clicked = []
    for label, identifier, (x, y) in zip(labels, (select_all_id, clear_id), positions):
        imgui.begin_disabled(identifier == clear_id and count == 0)
        clicked.append(Button(button_style, identifier)
                       .position(origin[0] + x, origin[1] + y).size(button_width, button_height)
                       .padding(padding_x, 0.0).render(label))
        imgui.end_disabled()
        if identifier == select_all_id:
            draw_item_tooltip(
                app, _T("Select all current results (Ctrl/Cmd+A)"),
                hover_key=select_all_id + ":tooltip",
            )
    imgui.set_cursor_screen_pos(origin)
    imgui.dummy((available_width, content_height))
    return clicked[0], clicked[1]


def _copy_export_without_overwrite(source: Path, directory: Path) -> Path:
    """Reserve a unique destination before writing, including concurrent exports."""
    candidate = directory / source.name
    suffix = 0
    with source.open("rb") as input_file:
        while True:
            try:
                output_file = candidate.open("xb")
                break
            except FileExistsError:
                suffix += 1
                candidate = directory / f"{source.stem} ({suffix}){source.suffix}"
        try:
            with output_file:
                copyfileobj(input_file, output_file)
        except Exception:
            candidate.unlink(missing_ok=True)
            raise
    return candidate


_HISTORY_DETAIL_PARAM_KEYS = (
    ("resolution", "Resolution"),
    ("aspect_ratio", "Aspect Ratio"),
    ("duration", "Duration"),
    ("seed", "Seed"),
    ("quality", "Quality"),
    ("style", "Style"),
    ("texture_type", "Texture Type"),
    ("texture_quality", "Texture Quality"),
)
_HISTORY_BADGE_TYPES = {
    GenerationType.IMAGE: "image",
    GenerationType.VIDEO: "video",
    GenerationType.MODEL: "model",
    GenerationType.SPLAT: "splat",
    GenerationType.AUDIO: "audio",
    GenerationType.TEXT: "text",
}
_BENCH_BADGE_TYPES = (*_HISTORY_BADGE_TYPES.values(), "material")
_HISTORY_ICON_NAMES = {
    GenerationType.VIDEO: "generation/video",
    GenerationType.AUDIO: "material_symbols/graphic_eq",
    GenerationType.MODEL: "generation/model",
    GenerationType.SPLAT: "material_symbols/scatter_plot",
    GenerationType.TEXT: "generation/text",
}
_MATERIAL_FILTER = "MATERIAL"
# The history icons (history/cat_*) keep about half their canvas empty; Material Symbols fill about 0.8 of
# theirs. Drawn at this share of the button, a Material Symbol has the same ink height as its neighbours.
_MATERIAL_SYMBOL_ICON_SCALE = .6
BenchFilter = GenerationType | Literal["MATERIAL"] | None



# Reused for every history card; keeping these immutable avoids constructing
# temporary set objects in the per-card thumbnail hot path.
_HISTORY_PROGRESS_STATUSES = frozenset(
    (
        StudioHistoryItem.STATUS_PENDING,
        StudioHistoryItem.STATUS_RUNNING,
        StudioHistoryItem.STATUS_PROCESSING,
    )
)
_HISTORY_GENERATING_STATUSES = frozenset(
    (StudioHistoryItem.STATUS_SUBMITTED, StudioHistoryItem.STATUS_UNKNOWN)
)
_ASSET_SOURCE_LABELS = {
    "source:reference": "Uploaded",
    "source:history": "Generated",
    "source:scene": "Scene",
    "source:scene_model_group": "Scene",
    "source:scene_group": "Scene",
    "source:scene_empty": "Scene",
    "source:scene_image_empty": "Scene",
    "source:camera": "Camera",
}


def _history_image_result_payload(item: StudioHistoryItem, path: str, index: int) -> AssetDragPayload:
    """One image of a multi-result record; ``task_id:index`` keeps each result distinct in batches."""
    return AssetDragPayload(
        media_kind="image",
        path=str(path),
        label=Path(path).stem,
        source="history",
        asset_id=f"{item.task_id or item.index}:{index}",
        preview_path=str(path),
        task_id=item.task_id,
        task_identity=item.query.identity,
        source_index=index,
        source_locations=result_source_locations(item.spec.source_locations, item.task_id),
    )


def _history_drag_payload(item: StudioHistoryItem) -> AssetDragPayload | None:
    if item.status != StudioHistoryItem.STATUS_SUCCESS:
        return None
    seamless = item.seamless_texture
    if seamless:
        # A tileable texture drags as its colour map, shown as the material ball; dropping it on a mesh applies it.
        return AssetDragPayload(
            media_kind="image",
            path=seamless,
            label=stored_label(item.spec.params) or Path(seamless).stem,
            source="history",
            asset_id=item.task_id or str(item.index),
            preview_path=texture_maps(seamless)["preview"],
            task_id=item.task_id,
            task_identity=item.query.identity,
            source_locations=result_source_locations(item.spec.source_locations, item.task_id),
        )
    if getattr(item, "history_filter_type", item.generation_type) != item.generation_type:
        return material_version_payload(item)
    kind = _HISTORY_BADGE_TYPES.get(item.generation_type, "")
    if kind == "image":
        images = item.get_output_files_image()
        if len(images) > 1:
            # A multi-result card carries every result, in output order.
            return bundle_asset_payloads(
                [_history_image_result_payload(item, path, index) for index, path in enumerate(images)]
            )
    getter = {
        "image": item.get_output_file_image,
        "video": item.get_output_file_video,
        "model": item.get_output_file_model,
    }.get(kind)
    if kind == "splat":
        path = item.get_output_file_splat()
    else:
        path = item.get_output_file_audio() if kind == "audio" else getter() if getter is not None else ""
    if not path:
        return
    return AssetDragPayload(
            media_kind=kind,
            path=str(path),
            label=Path(path).stem,
            source="history",
            asset_id=item.task_id or str(item.index),
            preview_path=str(item.get_output_file_image() or ""),
            task_id=item.task_id,
            task_identity=item.query.identity,
            source_locations=result_source_locations(item.spec.source_locations, item.task_id),
        )


_HISTORY_DRAG_PAYLOAD_CACHE_LIMIT = 512
# Visible cards register their payload every frame; keyed by result identity.
_history_drag_payload_cache: dict[tuple, tuple[AssetDragPayload | None, tuple[Path, ...]]] = {}


def _history_payload_identity(item: StudioHistoryItem) -> tuple:
    """Everything a card's drag payload is derived from; cheap to read per frame."""
    kind = _HISTORY_BADGE_TYPES.get(item.generation_type, "")
    return (item.task_id, item.query.identity, item.index, item.status, getattr(item, "history_filter_type", item.generation_type),
            tuple(item.get_output_files_image()), item.get_output_file_video(),
            item.get_output_file_model(), item.get_output_file_audio(),
            item.get_output_file_splat() if kind == "splat" else "",
            getattr(item, "material_thumbnail", ""), id(item.spec.source_locations))


def _cached_history_drag_payload(item: StudioHistoryItem) -> tuple[AssetDragPayload | None, tuple[Path, ...]]:
    """Return the card payload and its file paths, rebuilt only when the result changes."""
    key = _history_payload_identity(item)
    cached = _history_drag_payload_cache.get(key)
    if cached is None:
        payload = _history_drag_payload(item)
        cached = (payload, tuple(Path(entry.path) for entry in iter_asset_payloads(payload)))
        if len(_history_drag_payload_cache) >= _HISTORY_DRAG_PAYLOAD_CACHE_LIMIT:
            _history_drag_payload_cache.clear()
        _history_drag_payload_cache[key] = cached
    return cached


def _history_click_origin(item: StudioHistoryItem, path: str) -> str:
    """Freeze the exact clicked result through the same identity as a drag."""
    payload, _paths = _cached_history_drag_payload(item)
    for result in iter_asset_payloads(payload):
        if result.path == path:
            origin = payload_asset_origin(result)
            return origin.to_json() if origin is not None else ""
    return ""


def _zoom_modifier_down(app: "AIStudio") -> bool:
    """Ctrl (Cmd) held: a middle press resizes cards instead of opening the preview."""
    return app.io.key_ctrl or app.io.key_super


def _history_results_missing(item: StudioHistoryItem) -> bool:
    """A finished record whose every result file is gone can no longer be used."""
    if item.status != StudioHistoryItem.STATUS_SUCCESS:
        return False
    entries = iter_asset_payloads(_history_drag_payload(item))
    return bool(entries) and not any(managed_file_exists(Path(entry.path)) for entry in entries)


def _history_drag_batch(items: list[StudioHistoryItem]) -> tuple[AssetDragPayload | None, int, str]:
    """Freeze usable results without changing the user's broader selection."""
    values = []
    unfinished = no_result = missing = 0
    for item in items:
        if item.status != StudioHistoryItem.STATUS_SUCCESS:
            unfinished += 1
            continue
        payload = _history_drag_payload(item)
        if payload is None:
            no_result += 1
            continue
        entries = iter_asset_payloads(payload)
        present = [entry for entry in entries if managed_file_exists(Path(entry.path))]
        missing += len(entries) - len(present)
        values.extend(present)
        if len(values) > 256:
            return None, unfinished + no_result + missing, _T("You can drag up to 256 usable assets at once. Select fewer assets to continue.")
    reasons = []
    if unfinished:
        reasons.append(_T("Not completed: {count}").format(count=unfinished))
    if no_result:
        reasons.append(_T("No result: {count}").format(count=no_result))
    if missing:
        reasons.append(_T("Missing files: {count}").format(count=missing))
    reason = " · ".join(reasons)
    skipped = unfinished + no_result + missing
    if not values:
        message = _T("No usable results to drag")
        return None, skipped, f"{message} ({reason})" if reason else message
    return bundle_asset_payloads(values), skipped, reason


def _library_asset_payload(asset: ManagedAsset, service: AssetLibraryService) -> AssetDragPayload:
    return AssetDragPayload(
        media_kind=asset.media_type.value, path=str(service.store.managed_path(asset)),
        label=asset.display_name, source="library", asset_id=asset.id,
        model_structure=model_structure_from_tags(asset.tags),
        preview_path=service.model_previews.path(asset), source_locations=asset.source_locations,
    )


def _library_drag_batch(assets: list[ManagedAsset], service: AssetLibraryService) -> tuple[AssetDragPayload, tuple[str, str]]:
    """Resolve the selected library snapshot only when its pointer is pressed."""
    values: list[AssetDragPayload] = []
    missing = 0
    for asset in assets:
        payload = _library_asset_payload(asset, service)
        if not Path(payload.path).is_file():
            missing += 1
            continue
        values.append(payload)
        if len(values) > 256:
            raise ValueError(_T("You can drag up to 256 usable assets at once. Select fewer assets to continue."))
    reason = _T("Missing files: {count}").format(count=missing) if missing else ""
    payload = bundle_asset_payloads(values)
    if payload is None:
        message = _T("No usable results to drag")
        raise ValueError(f"{message} ({reason})" if reason else message)
    feedback = (_T("Drag {count} · Skip {skipped}").format(count=len(values), skipped=missing), reason) if missing else ("", "")
    return payload, feedback


def _history_asset_drag_source(
    app: AIStudio, item: StudioHistoryItem, tex_id: int, *, multi_select: bool = False,
) -> None:
    viewer = app.history_panel._viewer
    # The source freezes on pointer-down. Include a newly pressed card before
    # that snapshot, while selected cards keep their batch until click-release.
    if imgui.is_item_clicked(imgui.MouseButton.LEFT):
        viewer._handle_card_selection(item)
    payload, payload_paths = _cached_history_drag_payload(item)
    if payload is not None:
        reason = "" if all(managed_file_exists(path) for path in payload_paths) else "A selected history asset is missing; download it again from Generation History"
        app.card_workspace.register_asset_target(
            "history:" + (item.task_id or str(item.index)), payload,
            imgui.get_item_rect_min(), imgui.get_item_rect_max(),
            label=_T("Generation History"), reason=reason,
        )
        if reason:
            draw_item_tooltip(
                app, _T(reason), hover_key="history-drag-unavailable:" + str(item.index),
            )
    # ImGui only opens a drag source for the active item (pointer pressed on
    # this card); every other visible card would do no work in the call.
    if not imgui.is_item_active():
        return
    asset_drag_source(
        app, payload, tex_id=tex_id, source_owner="history:local", source_key=str(item.index),
        payload_factory=lambda: viewer.freeze_drag_payload(item),
        preview_feedback_factory=lambda: viewer._drag_feedback,
    )


def _emit_seamless_pattern(
    pmin,
    pmax,
    scroll: float,
    *,
    rounding: float | None = None,
    scale: float = 240,
) -> None:
    """在 pmin~pmax 右侧叠加 UV 滚动的无缝图案渐变。"""
    pattern_left = pmin[0] + (pmax[0] - pmin[0]) * 0.56
    pattern_w = pmax[0] - pattern_left
    pattern_h = pmax[1] - pmin[1]
    emit(
        imgui.get_window_draw_list(),
        fxe.rounded_image_linear_gradient(
            TexturePool.get_tex_id("common/decor/seamless"),
            (pattern_left, pmin[1]),
            pmax,
            (0.10, -scroll),
            (0.10 + pattern_w / scale, pattern_h / scale - scroll),
            angle_degrees=230.0,
            stops=_SEAMLESS_STOPS,
            rounding=get_theme().radius.pill if rounding is None else rounding,
            flags=imgui.DrawFlags.ROUND_CORNERS_RIGHT,
        ),
    )


def _get_cached_mp4_info(path: str) -> MP4Info | None:
    if path not in _MP4_INFO_CACHE:
        try:
            _MP4_INFO_CACHE[path] = get_mp4_info(path)
        except Exception:
            _MP4_INFO_CACHE[path] = None
    return _MP4_INFO_CACHE[path]


def _clip_detail(value: str, limit: int = 280) -> str:
    """One hover line: long prompts and errors end in an ellipsis; the detail popup shows them whole."""
    text = " ".join(value.split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def _format_meta_bracket(parts: list[str]) -> str:
    if not parts:
        return ""
    return f" [{' · '.join(parts)}]"


_HISTORY_EMPTY_ILLUSTRATION = "illustrations/history/empty"


@lru_cache(maxsize=256)
def _file_dimensions(path: str) -> tuple[int, int] | None:
    """Header size of a finished output; tooltips ask every frame and outputs never change in place."""
    return image_dimensions(path)
_HISTORY_EMPTY_TEXTS: dict[BenchFilter, tuple[str, str]] = {
    None: ("No generations yet", "Generated content will appear here"),
    GenerationType.IMAGE: ("No image generations yet", "Generated images will appear here"),
    GenerationType.VIDEO: ("No video generations yet", "Generated videos will appear here"),
    GenerationType.MODEL: ("No model generations yet", "Generated models will appear here"),
    GenerationType.SPLAT: ("No Gaussian Splat generations yet", "Generated Gaussian Splats will appear here"),
    _MATERIAL_FILTER: ("No generated materials yet", "Material versions will appear here"),
}


def _history_empty_state_text(
    filter_type: BenchFilter,
    has_any_history: bool,
) -> tuple[str, str]:
    """空状态文案(未翻译英文 key): 区分完全无历史与当前分类无记录两种情形。"""
    if not has_any_history:
        return _HISTORY_EMPTY_TEXTS[None]
    return _HISTORY_EMPTY_TEXTS.get(filter_type, _HISTORY_EMPTY_TEXTS[None])


def _wrap_history_empty_lines(text: str, max_w: float) -> list[str]:
    """把空状态文案按可用宽度贪心断行; 需在目标字体已 push 时调用。"""
    if len(text) < 2 or imgui.calc_text_size(text)[0] <= max_w:
        return [text]
    words = text.split(" ")
    lines: list[str] = []
    if len(words) > 1:
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            if imgui.calc_text_size(candidate)[0] <= max_w:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
        return lines
    # 无空格文本(如中文)按字符贪心断行
    current = ""
    for char in text:
        candidate = current + char
        if current and imgui.calc_text_size(candidate)[0] > max_w:
            lines.append(current)
            current = char
        else:
            current = candidate
    lines.append(current)
    return lines


def _draw_history_icon_button(
    btn_id: str,
    icon_name: str,
    size: tuple[float, float],
    *,
    selected: bool = False,
    sound_key: str | None = None,
    icon_size: tuple[float, float] | None = None,
    icon_tint: Color | None = None,
    rounding: float | None = None,
    use_theme_button: bool = False,
    use_segment_theme: bool = False,
    navigation_type: str | None = None,
) -> bool:
    theme = get_theme()
    key = (navigation_type, use_segment_theme, use_theme_button, selected, rounding, id(icon_tint))
    cached = _HISTORY_ICON_STYLE_CACHE.get(key)
    if cached is not None and cached[0] is theme and cached[1] is icon_tint:
        style = cached[2]
    else:
        style = _history_icon_button_style(
            theme, selected, icon_tint, rounding, use_theme_button, use_segment_theme, navigation_type,
        )
        if len(_HISTORY_ICON_STYLE_CACHE) >= 128:
            _HISTORY_ICON_STYLE_CACHE.clear()
        _HISTORY_ICON_STYLE_CACHE[key] = (theme, icon_tint, style)
    if icon_size is None:
        tex = TexturePool.get_tex(TexturePool.get_tex_id(icon_name))
        if tex is not None:
            scale = size[1] / max(tex.height, 1)
            icon_size = (tex.width * scale, tex.height * scale)
    btn = IconButton(style, btn_id).size(*size).sound(sound_key or icon_name)
    if icon_size is not None:
        btn.icon_size(*icon_size)
    return btn.render(icon_name)


# Per-frame tab/toolbar buttons rebuild identical StateColors; key them by the
# resolved theme identity (strong ref + ``is``) so the style is built once.
_HISTORY_ICON_STYLE_CACHE: dict[tuple[str | None, bool, bool, bool, float | None, int], tuple[Theme, Color | None, IconButtonStyle]] = {}


def _history_icon_button_style(
    theme: Theme,
    selected: bool,
    icon_tint: Color | None,
    rounding: float | None,
    use_theme_button: bool,
    use_segment_theme: bool,
    navigation_type: str | None,
) -> IconButtonStyle:
    if navigation_type:
        nav_fill = getattr(theme.skins.navigation, navigation_type).fill
        default_button = theme.controls.buttons.default
        fill = state(
            nav_fill.normal if selected else default_button.fill.normal,
            nav_fill.hovered,
            nav_fill.pressed,
        )
        tint = state(
            _WHITE if selected else (*_WHITE[:3], 0.5),
            _WHITE,
            _WHITE,
        )
        if is_palette_theme(theme):
            active_ink = theme.controls.buttons.selected.label.normal
            tint = state(active_ink if selected else default_button.label.normal,
                         active_ink, active_ink)
    elif use_segment_theme:
        fill = theme.skins.segment.selected.fill
        tint = theme.skins.segment.selected.label
    elif use_theme_button:
        fill = theme.controls.buttons.selected.fill if selected else theme.controls.buttons.default.fill
        tint = theme.controls.buttons.selected.label if selected else theme.controls.buttons.default.label
    else:
        fill = theme.controls.buttons.selected.fill if selected else theme.controls.buttons.default.fill
        tint = theme.controls.buttons.default.label
    if icon_tint is not None:
        tint = state(icon_tint)
    return icon_button_style(fill, tint, rounding=rounding if rounding is not None else theme.radius.tab)


class HistoryPanel:
    def __init__(self, app: "AIStudio"):
        self.app = app
        self._pref = get_pref()
        self._width = float(getattr(self._pref, "studio_right_panel_width", 0.0)) or 540.0
        self._compact_open = False
        self._compact_hover_started = None
        self._compact_handle_rect = None
        self._yield_hover_started: float | None = None
        self.owns_select_all_shortcut = False
        self._min_width = 300.0
        self._min_height = 500.0
        self._window_rect: tuple[float, float, float, float] | None = None
        self._active_tab: BenchFilter = None
        self._view_mode: int = 0
        self._view_mode_wheel = 0.0
        self._content_view = "history"
        self._asset_tab_hover_started = 0.0
        self._asset_drag_previous_view = None
        self._asset_snapshot_token = None
        self._reveal_asset_id = ""
        self._asset_items = ()
        self._asset_import_pending = False
        self._asset_read_only = False
        self._asset_active_remove_id = ""
        self._asset_tooltip_suppressed_id: str = ""
        self._asset_drag_feedback: tuple[str, str] = ("", "")
        self._asset_multi_select = False
        self._asset_selection_press: tuple[str, bool] | None = None
        self._asset_selection_keys: tuple[tuple[str, str, str], ...] = ()
        self._asset_suspend_viewport: tuple[tuple[float, float], float, float] | None = None
        self._asset_group_popup_owner = ""
        self._asset_context_menu = ContextMenuManager("##BenchAssetMenu", BenchAssetMenuProvider())
        # Library image source path -> its seamless texture preview ("" when it is a plain image).
        self._seamless_previews: dict[str, str] = {}
        self._bench_controls_menu = ContextMenuManager("##BenchControlsMenu", BenchControlsMenuProvider())
        stored_filter = GenerationStateStore.get_instance().navigation().get("last_history_filter", "ALL")
        if stored_filter != "ALL":
            try:
                self._active_tab = _MATERIAL_FILTER if stored_filter == _MATERIAL_FILTER else GenerationType(stored_filter)
            except ValueError:
                self._active_tab = None
        self._history: StudioHistory = StudioHistory.get_instance()
        self._viewer = StudioHistoryViewer(self.app, self._history)
        # Ctrl + middle drag: (pointer offset at press, size at press).
        self._thumbnail_zoom: tuple[float, float] | None = None
        # Per view: monotonic time until which refresh shows its done tick.
        self._refresh_done: dict[str, float] = {}
        self._header_state = PanelHeaderState()
        # The header toggle is a user choice; reopen Studio the way it was left.
        navigation = GenerationStateStore.get_instance().navigation()
        self._hidden: bool = navigation.get("history_panel", "") == "closed"
        self._compact_open = navigation.get("history_panel_compact", "") == "open"
        self.app.right_panel_yield.prefer_open = navigation.get("history_panel", "") == "open"

    @property
    def is_open(self) -> bool:
        budget = get_workbench_panel_budget(self.app)
        return budget.right_width > 0.0

    @property
    def visible(self) -> bool:
        return not getattr(self, "_hidden", False)

    @visible.setter
    def visible(self, value: bool) -> None:
        self._hidden = not value

    def toggle_display(self) -> None:
        """Toggle history panel display in both compact and wide modes."""
        if getattr(self.app, "scene_mode", False):
            self.app.set_scene_mode(False)
            self._hidden = False
            self._compact_open = True
            self._save_display(wide=True, compact=True)
            return

        budget = get_workbench_panel_budget(self.app)
        temporary = self.app.right_panel_yield
        if budget.yielded or temporary.manual_open:
            currently_open = not budget.yielded
            target_open = not currently_open
            if target_open:
                temporary.restore()
            else:
                temporary.hide()
            self._yield_hover_started = None
            # Remembered too: the native sidebar re-hid the dock on every new
            # host (editor fullscreen, reopen, restart) and lost this click.
            # A close here also stays closed once the sidebar is dismissed.
            temporary.prefer_open = target_open
            self._hidden = not target_open
            self._save_display(wide=target_open)
        elif budget.compact:
            self._compact_open = not self._compact_open
            self._compact_hover_started = None
            self._save_display(compact=self._compact_open)
        else:
            self._hidden = not getattr(self, "_hidden", False)
            temporary.prefer_open = not self._hidden
            if not self._hidden:
                # A hidden dock frees its width, so unhiding can tip a narrow
                # host into the compact layout; open its drawer too. A wide
                # host drops this flag on the next draw.
                self._compact_open = True
            self._save_display(wide=not self._hidden)

    @staticmethod
    def _save_display(*, wide: bool | None = None, compact: bool | None = None) -> None:
        store = GenerationStateStore.get_instance()
        store.save_navigation(history_open=wide, history_compact_open=compact)
        # A plain flush() skips writes within 0.35 s of the mutation it just made.
        store.flush(force=True)

    def reveal(self) -> None:
        """Show the dock for a jump to a result; the user's saved toggle is untouched."""
        self._hidden = False
        self._compact_open = True

    def reveal_asset_source(self, origin: AssetOrigin) -> bool:
        """Inspect an explicit saved source; never search by scene name or pointer."""
        library = self.app.asset_library_ui
        if origin.source == "library":
            asset = library.service.snapshot().assets.get(origin.asset_id)
            if asset is None:
                self.app.push_warning_message(_T("The source asset is no longer available"))
                return False
            self.app.set_scene_mode(False)
            self.reveal()
            self._set_content_view("assets")
            key = ("library", "", asset.id)
            self.app.asset_drag.selection.groups["history-library"] = {key}
            self.app.asset_drag.selection.anchors["history-library"] = key
            self._reveal_asset_id = asset.id
            library.request_preview(self.app, asset_id=asset.id, show_details=True)
            return True

        item = self._history.find_by_task_identity(origin.task_identity)
        record = item.data if item is not None else None
        if record is None:
            for candidate in read_generation_records():
                scope_data = candidate.get("scope")
                scope = SessionScope.from_dict(scope_data) if isinstance(scope_data, dict) else None
                if TaskQuery(str(candidate.get("task_id", "")), scope=scope).identity == origin.task_identity:
                    record = candidate
                    break
        if record is None:
            self.app.push_warning_message(_T("The source generation record is no longer available"))
            return False
        outputs = [path for mime, path in record.get("outputs", ())
                   if mime.split("/", 1)[0] == origin.media_kind
                   or (origin.media_kind == "splat" and is_splat_path(path))
                   or (origin.media_kind == "model" and Path(path).suffix.lower() in {".glb", ".gltf", ".obj", ".fbx", ".blend"})]
        output_path = origin.path if origin.path in outputs else (
            outputs[origin.result_index] if origin.result_index < len(outputs) else "")
        if not output_path:
            self.app.push_warning_message(_T("The source asset is no longer available"))
            return False
        self.app.set_scene_mode(False)
        self.reveal()
        self._set_content_view("history")
        self._active_tab = None
        self._viewer.sync_selection_filter(None)
        if item is not None:
            self._viewer.selected_indices = {item.index}
            self._viewer._reveal_index = item.index
        library.request_preview(self.app, record=record, output_path=output_path, show_details=True)
        return True

    def handle_toolbar_drag_hover(self, item_min: tuple[float, float], item_max: tuple[float, float]) -> None:
        budget = get_workbench_panel_budget(self.app)
        temporary = self.app.right_panel_yield
        dragging = current_asset_payload(self.app) is not None
        hovering = mouse_hovering_rect(item_min, item_max, allow_when_blocked_by_active_item=True)
        if budget.yielded or temporary.manual_open:
            currently_open = not budget.yielded
            target_open, self._yield_hover_started = compact_panel_drag_hover(
                currently_open, hovered=hovering,
                dragging=dragging,
                now=time.monotonic(), started=self._yield_hover_started,
            )
            if target_open != currently_open:
                if target_open:
                    temporary.restore()
                else:
                    temporary.hide()
                self._yield_hover_started = None
        elif budget.compact:
            self._compact_open, self._compact_hover_started = compact_panel_drag_hover(
                self._compact_open,
                hovered=hovering,
                dragging=dragging,
                now=time.monotonic(), started=self._compact_hover_started,
            )

    @property
    def toggle(self) -> int:
        return self._view_mode

    @toggle.setter
    def toggle(self, value: int) -> None:
        self._view_mode = value

    @property
    def width(self) -> float:
        if getattr(self.app, "studio_shell", None) is None:
            return self._width
        return get_workbench_panel_budget(self.app).right_width

    @property
    def min_height(self) -> float:
        return self._min_height

    @property
    def margin(self) -> float:
        return self.app.panel_margins.margin_top

    @property
    def margin_top(self) -> float:
        return self.app.panel_margins.margin_top

    @property
    def margin_bottom(self) -> float:
        return self.app.panel_margins.margin_bottom

    def draw(self) -> None:
        """作为独立 imgui 窗口绘制右侧面板，吸附在 N 面板左侧。"""

        self.owns_select_all_shortcut = False
        drag = self.app.asset_drag
        source_hidden = drag.history_source_hidden("history:local")
        source_alpha = drag.source_visibility("history:local")
        if source_hidden:
            self._window_rect = None
            self._compact_handle_rect = None
            if source_alpha <= 0.001:
                return
        theme = get_theme()
        budget = get_workbench_panel_budget(self.app)
        if (not budget.compact and self._compact_open
              and not self.app.right_panel_yield.sidebar_open):
            # Temporary narrow-window state must not follow a restored host.
            self._compact_open = False
            self._compact_hover_started = None
        if budget.right_width <= 0.0:
            self._window_rect = None
            return

        # 计算窗口位置：吸附在 N 面板(sidebar)左侧，并为折叠手柄留白
        history_x, history_y, history_window_w, history_window_h = history_panel_layout(
            self.app,
            panel_width=self._width,
            margin_top=self.margin_top,
            margin_bottom=self.margin_bottom,
            min_height=self._min_height,
        )
        if history_window_w <= 0.0 or history_window_h <= 0.0:
            self._window_rect = None
            return
        entrance = panel_entrance_state(self.app, PanelEntranceEdge.RIGHT)
        history_x += entrance.offset[0]
        history_y += entrance.offset[1]
        # Event routing needs current geometry before the next ImGui frame.
        self._window_rect = None if source_hidden else (
            float(history_x),
            float(history_y),
            float(history_window_w),
            float(history_window_h),
        )

        imgui.set_next_window_pos((history_x, history_y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((history_window_w, history_window_h), imgui.Cond.ALWAYS)

        win_flags = _HISTORY_WIN_FLAGS
        if source_hidden:
            win_flags |= imgui.WindowFlags.NO_INPUTS
        if history_window_h < 420.0:
            imgui.set_next_window_content_size((0.0, 420.0))
            win_flags &= ~(imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
        imgui.push_style_var(
            imgui.StyleVar.ALPHA,
            imgui.get_style().alpha * entrance.alpha * source_alpha,
        )
        win_scope = None
        try:
            win_scope = push_shell_window(
                window_bg=theme.palette.surface_raised,
                include_table_layout=False,
            )
            imgui.begin("##RightPanel", False, win_flags)
            try:
                body_scope = None
                try:
                    scope_begin("history_chrome")
                    try:
                        self._draw_resize_handles()
                        self._draw_header_bar()
                        body_scope = push_panel_body(item_spacing=theme.skins.history.list_item_spacing)
                        gap_y = theme.skins.history.list_item_spacing[1]
                        self._draw_content_segment(theme)
                    finally:
                        scope_end()
                    # 有选中项时为底部操作条预留高度,避免 Outer child 吞掉 hover/click
                    bottom_reserve = (_BOTTOM_ACTIONS_H + gap_y) if self._viewer.selected_indices else 0.0
                    size_bar_reserve = THUMBNAIL_SIZE_BAR_HEIGHT * ui_unit(self.app.screen_scale) + gap_y
                    scope_begin("history_grid")
                    try:
                        if self._content_view == "assets":
                            self._draw_library(size_bar_reserve)
                        else:
                            self._draw_history(gap_y, bottom_reserve=bottom_reserve + size_bar_reserve)
                        self._draw_thumbnail_size_bar()
                    finally:
                        scope_end()
                finally:
                    if body_scope is not None:
                        body_scope.pop()
                self._bench_controls_menu.draw(self.app)

                scope_begin("history_bottom")
                try:
                    if self._content_view == "history":
                        self._draw_bottom_actions()
                finally:
                    scope_end()
                if not source_hidden:
                    self._register_library_drop_target()
            finally:
                imgui.end()
        finally:
            if win_scope is not None:
                win_scope.pop()
            imgui.pop_style_var()

    def _draw_compact_control(self, budget) -> None:
        """Deprecated: Compact toggle is now integrated into ##InfHeartOSModeBar."""
        pass

    def _close_compact(self) -> None:
        if self.app.right_panel_yield.manual_open:
            self.app.right_panel_yield.hide()
            return
        self._compact_open = False
        self._compact_hover_started = None

    def export_items(self, items: list[StudioHistoryItem]) -> None:
        """Export every exportable file of ``items`` into one chosen folder."""
        self._viewer.export_items(items)

    def export_file(self, path: str) -> None:
        self._viewer.export_file(path)

    def show_task_details(self, item: StudioHistoryItem) -> None:
        self._viewer._detail_item = item
        self._viewer._detail_popup_requested = True

    def suspend_for_sidebar(self) -> None:
        """Close dock-owned popups in their original scopes without losing scroll."""
        viewer = self._viewer
        viewer._ctx_menu.dismiss()
        viewer._result_ctx_menu.dismiss()
        self._asset_context_menu.dismiss()
        self._bench_controls_menu.dismiss()
        self._asset_selection_press = None
        viewer._detail_item = None
        viewer._detail_popup_requested = False
        viewer.thumbnail_rects.clear()
        self.owns_select_all_shortcut = False
        self._yield_hover_started = None
        # Exactly zero makes ImGui skip BeginPopup, leaving native capture open.
        imgui.push_style_var(imgui.StyleVar.ALPHA, 1e-6)
        try:
            imgui.begin("##RightPanel", False, _HISTORY_WIN_FLAGS | imgui.WindowFlags.NO_INPUTS)
            try:
                for popup_id in (self._asset_context_menu.popup_id, self._bench_controls_menu.popup_id):
                    if imgui.begin_popup(popup_id):
                        imgui.close_current_popup()
                        imgui.end_popup()
                viewport = viewer._suspend_viewport
                if viewport is not None:
                    size, scroll_y, scroll_max = viewport
                    with with_child("Outer", size, imgui.ChildFlags.FRAME_STYLE):
                        # Keep the retained child content extent, or a cleanup
                        # frame containing only a popup would clamp scroll to 0.
                        imgui.dummy((1.0, size[1] + scroll_max))
                        imgui.set_scroll_y(scroll_y)
                        if imgui.begin_popup(viewer._ctx_menu.popup_id):
                            imgui.close_current_popup()
                            imgui.end_popup()
                        if imgui.is_popup_open(_HISTORY_DETAIL_POPUP_ID):
                            opened = imgui.begin_popup_modal(_HISTORY_DETAIL_POPUP_ID, False)[0]
                            if opened:
                                imgui.close_current_popup()
                                imgui.end_popup()
                asset_viewport = self._asset_suspend_viewport
                if asset_viewport is not None:
                    size, scroll_y, scroll_max = asset_viewport
                    with with_child("##HistoryAssets", size, imgui.ChildFlags.FRAME_STYLE):
                        imgui.dummy((1.0, size[1] + scroll_max))
                        imgui.set_scroll_y(scroll_y)
                        if self._asset_group_popup_owner and imgui.begin_table("##LibraryCardGrid", 1):
                            imgui.table_next_column()
                            imgui.push_id(self._asset_group_popup_owner)
                            if imgui.begin_popup("##SavedGroupMembers"):
                                imgui.close_current_popup()
                                imgui.end_popup()
                            imgui.pop_id()
                            imgui.end_table()
                    self._asset_group_popup_owner = ""
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var()
        self._window_rect = None
        self._compact_handle_rect = None

    def _clear_library_selection(self) -> None:
        selection = self.app.asset_drag.selection
        selection.groups.pop("history-library", None)
        selection.anchors.pop("history-library", None)
        self._asset_selection_press = None

    def _set_content_view(self, value: str) -> None:
        if value != self._content_view:
            self.owns_select_all_shortcut = False
            self._viewer.clear_selection()
            self._clear_library_selection()
            self._asset_context_menu.dismiss()
            self._content_view = value

    def _draw_select_all_shortcut_scope(self, *, library: bool) -> None:
        """Route once through the focused source list or its selection toolbar."""
        owned = _history_select_all_shortcut_owned()
        already_owned = self.owns_select_all_shortcut
        self.owns_select_all_shortcut |= owned
        io = imgui.get_io()
        if (owned and not already_owned and (io.key_ctrl or io.key_super)
                and not io.key_shift and not io.key_alt
                and imgui.is_key_pressed(imgui.Key.KEY_A, repeat=False)):
            if library:
                self._select_all_library_assets()
            else:
                self._viewer.select_all_current_results()

    def _draw_content_segment(self, theme: Theme) -> None:
        origin = imgui.get_cursor_screen_pos()
        spacing = imgui.get_style().item_spacing[0]
        available = imgui.get_content_region_avail()[0]
        height = max(30.0, imgui.get_frame_height())
        mode_width = max(imgui.calc_text_size(_T(label))[0] for label in ("Place", "Replace", "Copy")) + 32.0
        width = max(1.0, (available - mode_width - spacing * 2.0) * 0.5)
        payload = current_asset_payload(self.app)
        if payload is None and self._asset_drag_previous_view is not None and not self._asset_import_pending:
            self._set_content_view(self._asset_drag_previous_view)
            self._asset_drag_previous_view = None
        labels = (_T("Generation history"), _T("Assets"))
        if imgui.calc_text_size(labels[0])[0] + 12.0 > width:
            labels = (_T("History"), labels[1])
        show_labels = all(imgui.calc_text_size(label)[0] + 12.0 <= width for label in labels)
        hovering_assets = False
        for index, (value, label, icon) in enumerate((
            ("history", labels[0], "prompt_optimizer/history"),
            ("assets", labels[1], "panels/right/asset"),
        )):
            skin = theme.skins.segment.selected if self._content_view == value else theme.skins.segment.default
            position = (origin[0] + index * (width + spacing), origin[1])
            identifier = f"##HistoryContent_{value}"
            if show_labels:
                clicked = Button(
                    text_button_style(skin.fill, skin.label, rounding=theme.radius.control_inner), identifier,
                ).position(*position).size(width, height).render(label)
            else:
                clicked = IconButton(
                    icon_button_style(skin.fill, skin.label, rounding=theme.radius.control_inner), identifier,
                ).position(*position).size(width, height).icon_size(height * (.9 if value == "history" else .65)).render(icon)
            if clicked:
                self._set_content_view(value)
            draw_item_tooltip(
                self.app, _T("Generation history") if value == "history" else _T("Assets"),
                hover_key=f"bench:source:{value}",
            )
            if value == "assets" and payload is not None:
                hovering_assets = mouse_hovering_rect(
                    imgui.get_item_rect_min(), imgui.get_item_rect_max(),
                    allow_when_blocked_by_active_item=True,
                )
        if hovering_assets:
            now = time.monotonic()
            if not self._asset_tab_hover_started:
                self._asset_tab_hover_started = now
            elif now - self._asset_tab_hover_started >= 0.5:
                if self._content_view != "assets" and self._asset_drag_previous_view is None:
                    self._asset_drag_previous_view = self._content_view
                self._set_content_view("assets")
        else:
            self._asset_tab_hover_started = 0.0
        self._draw_view_mode_menu(theme, (origin[0] + available - mode_width, origin[1]), (mode_width, height))
        imgui.set_cursor_screen_pos((origin[0], origin[1] + height + imgui.get_style().item_spacing[1]))

    def _register_library_drop_target(self) -> None:
        payload = current_asset_payload(self.app)
        if payload is None or self._window_rect is None:
            return
        x, y, width, height = self._window_rect
        get_asset_drag(self.app).register_target(
            "asset_library",
            (x, y),
            (x + width, y + height),
            _T("Save to assets") if not self._asset_import_pending else _T("Importing assets..."),
            self._queue_library_drop,
            accepts=(
                all(item.media_kind in {"image", "video", "audio", "model", "splat", "group"} and item.source != "reference_virtual"
                    for item in iter_asset_payloads(payload))
                and not self._asset_import_pending
            ),
            priority=5,
        )

    def _queue_library_drop(self, payload: AssetDragPayload) -> bool:
        if self._asset_import_pending or self.app.is_closed() or self.app.should_exit():
            return False
        self._asset_import_pending = True

        def cancelled() -> None:
            self._asset_import_pending = False

        def failed(error: Exception) -> None:
            self._on_library_drop_done([], error)

        def save(context: bpy.types.Context, prepared: AssetDragPayload) -> None:
            if self.app.is_closed() or self.app.should_exit():
                cancelled()
                return
            try:
                from ...utils.asset_transfer import materialize_drag_payload, discard_materialized_payload

                sources = iter_asset_payloads(prepared)
                materialized = []
                try:
                    for source in sources:
                        materialized.append(materialize_drag_payload(context, source))
                except Exception:
                    for source, resolved in zip(sources, materialized):
                        discard_materialized_payload(source, resolved)
                    raise
                def completed(assets, error):
                    for source, resolved in zip(sources, materialized):
                        discard_materialized_payload(source, resolved)
                    self._on_library_drop_done(assets, error)

                try:
                    AssetLibraryService.get_instance().import_dragged_assets_async(materialized, completed)
                except Exception as error:
                    completed([], error)
            except Exception as exc:
                self._on_library_drop_done([], exc)

        try:
            # Retain frozen video stills before the drag controller releases
            # its preview owner; group export consumes them in this callback.
            prepare_video_payloads_async(
                self.app, payload, save, on_error=failed, on_cancel=cancelled,
            )
        except Exception as error:
            failed(error)
            return False
        return True

    def _on_library_drop_done(self, assets, error) -> None:
        self._asset_import_pending = False
        invalidate_file_probe_cache()
        self._asset_snapshot_token = None
        if self.app.is_closed() or self.app.should_exit():
            return
        if error is not None:
            logger.warning("Asset drag import failed: %s", error)
            self.app.push_error_message(str(error))
            return
        self._set_content_view("assets")
        self._asset_drag_previous_view = None
        self.app.push_success_message(_T("Saved to assets"))
        self.app._tag_host_redraw()

    def _select_all_library_assets(self) -> None:
        self._asset_multi_select = True
        selection = self.app.asset_drag.selection
        selection.groups["history-library"] = set(self._asset_selection_keys)
        if self._asset_selection_keys:
            selection.anchors["history-library"] = self._asset_selection_keys[0]
        self._asset_selection_press = None

    def _draw_library_controls(self) -> None:
        if self._asset_multi_select:
            self._draw_selection_toolbar(library=True)
            return
        metrics = _bench_toolbar_frame_metrics(imgui.get_content_region_avail()[0])
        toolbar = _push_bench_toolbar_frame("##BenchAssetsToolbar", metrics)
        origin = toolbar.content_min
        available, height, spacing = metrics[2:]
        # The rightmost selection control stays in place in both modes.
        for index, (key, icon, tooltip) in enumerate((
            ("Import", "material_symbols/add", "Import"),
            ("More", "material_symbols/more_horiz", "More"),
            ("Multi", "history/multi_select", "Multi-select"),
        )):
            x = origin[0] if index == 0 else origin[0] + available - (3 - index) * height - (2 - index) * spacing
            imgui.set_cursor_screen_pos((x, origin[1]))
            if _draw_history_icon_button(f"##BenchAssets{key}", icon, (height, height), use_theme_button=True):
                if key == "Import":
                    self.app.asset_library_ui.request_import(self.app)
                elif key == "More":
                    self._bench_controls_menu.request_open("library")
                else:
                    self._asset_multi_select = True
                    self._clear_library_selection()
            draw_item_tooltip(self.app, _T(tooltip), hover_key=f"bench:assets:{key}")
        toolbar.pop()
        if self._asset_multi_select:
            self._draw_select_all_shortcut_scope(library=True)
        imgui.set_cursor_screen_pos((toolbar.outer_min[0], toolbar.outer_max[1] + imgui.get_style().item_spacing[1]))

    def _draw_selection_toolbar(self, *, library: bool) -> None:
        metrics = _bench_toolbar_frame_metrics(imgui.get_content_region_avail()[0])
        available, height, gap = metrics[2:]
        icon_count = 3 if library else 1
        actions_width = max(1.0, available - icon_count * (height + gap))
        layout = _bench_selection_layout(actions_width, height, gap)
        batch_y, batch_slots = 0.0, (3, 2)
        content_height = layout[-1]
        if library and layout[1] > actions_width:
            # Keep translated text readable. On narrow views the two extra
            # actions share the last text row where they fit, or wrap below.
            actions_width = max(1.0, available - height - gap)
            layout = _bench_selection_layout(actions_width, height, gap)
            batch_slots = (2, 1)
            if layout[-1] > height and layout[1] + gap <= available - 2 * height - gap:
                batch_y = layout[2][-1][1]
                actions_width = layout[1]
            else:
                batch_y = layout[-1] + imgui.get_style().item_spacing[1]
            content_height = max(layout[-1], batch_y + height)
        toolbar = _push_bench_toolbar_frame("##BenchSelectionToolbar", metrics, content_height=content_height)
        origin = toolbar.content_min
        # The outer multiselect button and source tabs focus this parent;
        # selection mode must also accept that focus before any card is clicked.
        self._draw_select_all_shortcut_scope(library=library)
        # Keep the exit control reachable even when the text actions wrap.
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        with with_child("##BenchSelectionActions", (actions_width, 0.0),
                        imgui.ChildFlags.AUTO_RESIZE_Y, imgui.WindowFlags.NO_SCROLLBAR):
            self._draw_select_all_shortcut_scope(library=library)
            if library:
                count = len(self.app.asset_drag.selection.groups.get("history-library", ()))
                select_all, clear = _draw_bench_selection_controls(
                    self.app, count, "##bench_assets_all", "##bench_assets_clear",
                    button_height=height, gap=gap, layout=layout,
                )
                if select_all:
                    self._select_all_library_assets()
                if clear:
                    self._clear_library_selection()
            else:
                self._viewer.draw_selection_controls(button_height=height, gap=gap, layout=layout)
        imgui.pop_style_var()
        if library:
            selected = self.app.asset_drag.selection.groups.get("history-library", ())
            imgui.begin_disabled(not selected or self._asset_read_only)
            for offset, (identifier, icon, tooltip) in zip(batch_slots, (
                ("##BenchAssetsRemove", "common/actions/delete", "Remove from assets"),
                ("##BenchAssetsBatchMore", "material_symbols/more_horiz", "More"),
            )):
                imgui.set_cursor_screen_pos((origin[0] + available - offset * height - (offset - 1) * gap, origin[1] + batch_y))
                icon_size = (height * .6,) * 2 if identifier == "##BenchAssetsRemove" else None
                if _draw_history_icon_button(identifier, icon, (height, height), use_theme_button=True, icon_size=icon_size):
                    selected_ids = self._selected_library_asset_ids()
                    if identifier == "##BenchAssetsRemove":
                        self.app.asset_library_ui.remove_assets(selected_ids, self.app)
                    else:
                        self._bench_controls_menu.request_open(selected_ids)
                draw_item_tooltip(self.app, _T(tooltip), hover_key=identifier)
            imgui.end_disabled()
        imgui.set_cursor_screen_pos((origin[0] + available - height, origin[1]))
        identifier = "##BenchAssetsMulti" if library else "##history_multi_select"
        if _draw_history_icon_button(identifier, "history/multi_select", (height, height),
                                     selected=True, use_theme_button=True):
            self.owns_select_all_shortcut = False
            if library:
                self._asset_multi_select = False
                self._clear_library_selection()
            else:
                self._viewer.multi_select_mode = False
                self._viewer.clear_selection()
        draw_item_tooltip(self.app, _T("Multi-select"), hover_key="bench:selection:exit")
        toolbar.pop()
        imgui.set_cursor_screen_pos((toolbar.outer_min[0], toolbar.outer_max[1] + imgui.get_style().item_spacing[1]))

    def _handle_library_selection_press(self, asset_id: str) -> None:
        selection = self.app.asset_drag.selection
        key = ("library", "", asset_id)
        ctrl = bool(self.app.io.key_ctrl or self.app.io.key_super)
        shift = bool(self.app.io.key_shift)
        selected = selection.contains("history-library", key)
        self._asset_selection_press = None
        if ctrl or shift:
            self._asset_multi_select = True
            selection.select("history-library", self._asset_selection_keys, key, ctrl=ctrl, shift=shift)
        elif self._asset_multi_select:
            self._asset_selection_press = (asset_id, selected)
            if not selected:
                selection.select("history-library", self._asset_selection_keys, key, ctrl=True)
        elif not selected:
            selection.select("history-library", self._asset_selection_keys, key)

    def _finish_library_selection_click(self, asset_id: str) -> None:
        if self._asset_selection_press == (asset_id, True):
            self.app.asset_drag.selection.select(
                "history-library", self._asset_selection_keys,
                ("library", "", asset_id), ctrl=True,
            )
        self._asset_selection_press = None

    def _selected_library_asset_ids(self) -> tuple[str, ...]:
        selected = self.app.asset_drag.selection.groups.get("history-library", ())
        return tuple(asset.id for asset in self._asset_items if ("library", "", asset.id) in selected)

    def _freeze_library_drag_payload(self, asset: ManagedAsset, service: AssetLibraryService) -> AssetDragPayload:
        self._asset_drag_feedback = ("", "")
        selected = self.app.asset_drag.selection.groups.get("history-library", ())
        assets = [item for item in self._asset_items if ("library", "", item.id) in selected] if ("library", "", asset.id) in selected else [asset]
        payload, self._asset_drag_feedback = _library_drag_batch(assets, service)
        return payload

    def _thumbnail_size(self) -> float:
        return min(_BENCH_THUMBNAIL_MAX, max(_BENCH_THUMBNAIL_MIN, float(self._pref.asset_bench_card_size_percent)))

    def _set_thumbnail_size(self, value: float) -> None:
        """Store the card size percent; the preference's update saves and redraws."""
        percent = int(round(min(_BENCH_THUMBNAIL_MAX, max(_BENCH_THUMBNAIL_MIN, value))))
        if percent != self._pref.asset_bench_card_size_percent:
            self._pref.asset_bench_card_size_percent = percent

    def _draw_thumbnail_size_bar(self) -> None:
        """Bottom row of both views: size slider between reset images, then refresh for the open view."""
        result = draw_thumbnail_size_bar(
            "##BenchThumbnailSize", self._thumbnail_size(), _BENCH_THUMBNAIL_MIN, _BENCH_THUMBNAIL_MAX,
            _BENCH_THUMBNAIL_DEFAULT, imgui.get_content_region_avail()[0], unit=ui_unit(self.app.screen_scale),
            refresh_tooltip="Refresh assets" if self._content_view == "assets" else "Refresh history",
            refreshed=self._refresh_done.get(self._content_view, 0.0) > time.monotonic(),
        )
        if result.changed:
            self._set_thumbnail_size(result.value)
        if result.refresh:
            self._refresh_content()
        if result.more is not None:
            self._bench_controls_menu.request_open("bench_more", anchor=HoverRect(*result.more))

    def remove_invalid_assets(self) -> None:
        """Bench More menu: drop entries of the open view whose files are all gone."""
        if self._content_view == "assets":
            self.app.settings_panel._history_window.browser.remove_missing_assets()
            return
        invalidate_file_probe_cache()
        invalid = [item for item in list(self._history.items) if _history_results_missing(item)]
        if not invalid:
            self.app.push_success_message(_T("No invalid assets"))
            return
        for item in invalid:
            self._history.remove(item)
        self.app.push_success_message(_T("Removed {count} invalid assets").format(count=len(invalid)))

    def remove_failed_assets(self) -> None:
        """Bench More menu, history view: drop every record whose generation failed."""
        failed = [item for item in list(self._history.items) if item.status == StudioHistoryItem.STATUS_FAILED]
        if not failed:
            self.app.push_success_message(_T("No failed assets"))
            return
        for item in failed:
            self._history.remove(item)
        self.app.push_success_message(_T("Removed {count} failed assets").format(count=len(failed)))

    def _refresh_content(self) -> None:
        """History re-polls task status; assets reload the library index from disk."""
        if self._content_view == "assets":
            AssetLibraryService.get_instance().store.load(force=True)
            self._asset_snapshot_token = None
        else:
            self.app.refresh_task_all()
        self._refresh_done[self._content_view] = time.monotonic() + _BENCH_REFRESH_DONE_SECONDS

    def _handle_thumbnail_zoom(self) -> None:
        """Ctrl + middle drag inside a grid resizes its cards; right/up grows them."""
        mouse = imgui.get_io().mouse_pos
        offset = mouse[0] - mouse[1]
        if self._thumbnail_zoom is None:
            if (_zoom_modifier_down(self.app) and imgui.is_mouse_clicked(imgui.MouseButton.MIDDLE)
                    and imgui.is_window_hovered(imgui.HoveredFlags.CHILD_WINDOWS)):
                self._thumbnail_zoom = (offset, self._thumbnail_size())
            return
        if not imgui.is_mouse_down(imgui.MouseButton.MIDDLE):
            self._thumbnail_zoom = None
            return
        start_offset, start_size = self._thumbnail_zoom
        self._set_thumbnail_size(start_size + (offset - start_offset) / _BENCH_ZOOM_PIXELS_PER_PERCENT)
        imgui.set_mouse_cursor(imgui.MouseCursor.RESIZE_ALL)

    def _draw_library(self, bottom_reserve: float = 0.0) -> None:
        service = AssetLibraryService.get_instance()
        token = service.snapshot_token()
        if token != self._asset_snapshot_token:
            try:
                snapshot = service.snapshot()
            except Exception as exc:
                imgui.text_wrapped(str(exc))
                return
            self._asset_items = tuple(sorted(
                (asset for asset in snapshot.assets.values() if not asset.hidden),
                key=lambda asset: (asset.created_at, asset.id),
                reverse=True,
            ))
            self._asset_read_only = snapshot.read_only
            self._asset_selection_keys = tuple(("library", "", asset.id) for asset in self._asset_items)
            selected = self.app.asset_drag.selection.groups.get("history-library")
            if selected is not None:
                selected.intersection_update(self._asset_selection_keys)
            self._asset_snapshot_token = token
        self._draw_library_controls()
        scrollbar_scope = push_scrollbar(get_theme().palette.bg_base)
        try:
            with with_child("##HistoryAssets", (0, -bottom_reserve if bottom_reserve > 0 else -1.0),
                            imgui.ChildFlags.FRAME_STYLE):
                self._handle_thumbnail_zoom()
                self._asset_suspend_viewport = (
                    tuple(imgui.get_window_size()), float(imgui.get_scroll_y()),
                    float(imgui.get_scroll_max_y()),
                )
                self._draw_select_all_shortcut_scope(library=True)
                if not self._asset_items:
                    imgui.text_disabled(_T("No assets yet"))
                else:
                    self._draw_library_grid(service)
        finally:
            scrollbar_scope.pop()
        self._asset_context_menu.draw(self.app)

    def _draw_library_grid(self, service: AssetLibraryService) -> None:
        """Keep the generated and saved asset grids on the same card geometry."""
        total = len(self._asset_items)
        columns, card_width = self._viewer._calc_grid_columns(total)
        style, theme = imgui.get_style(), get_theme()
        layout = asset_card_layout(card_width, style.frame_padding, imgui.get_font_size())
        colors = {
            "card_bg": imgui.get_color_u32(theme.palette.surface),
            "border": imgui.get_color_u32(imgui.Col.BORDER),
            "accent": imgui.get_color_u32(theme.palette.accent),
            "widget_bg": imgui.get_color_u32(theme.palette.bg_base),
            "surface_hovered": imgui.get_color_u32(theme.palette.surface_hovered),
        }
        badges = {kind: prepare_asset_type_badge(kind, layout[1] * 0.75, theme=theme)
                  for kind in ("image", "video", "model", "splat", "audio", "group", "material")}
        gap = self._viewer.CARD_GAP
        row_height = layout[0] + gap
        reveal_id = self._reveal_asset_id
        if reveal_id:
            index = next((index for index, asset in enumerate(self._asset_items) if asset.id == reveal_id), None)
            if index is None:
                self._reveal_asset_id = ""
            else:
                imgui.set_scroll_y((index // columns) * row_height)
                self._reveal_asset_id = ""
        row_count = (total + columns - 1) // columns
        flags = imgui.TableFlags.NO_BORDERS_IN_BODY | imgui.TableFlags.SIZING_FIXED_FIT
        imgui.push_style_var(imgui.StyleVar.CELL_PADDING, (gap * 0.5, gap * 0.5))
        try:
            if not imgui.begin_table("##LibraryCardGrid", columns, flags,
                                     (card_width * columns + gap * (columns - 1), 0.0)):
                return
            try:
                for column in range(columns):
                    imgui.table_setup_column(f"##col{column}", imgui.TableColumnFlags.WIDTH_FIXED, card_width)
                clipper = imgui.ListClipper()
                clipper.begin(row_count, row_height)
                try:
                    while clipper.step():
                        for row in range(clipper.display_start, clipper.display_end):
                            imgui.table_next_row(imgui.TableRowFlags.NONE, row_height)
                            for column in range(columns):
                                imgui.table_next_column()
                                index = row * columns + column
                                if index < total:
                                    self._draw_library_asset(
                                        self._asset_items[index], service, card_width, layout,
                                        theme, colors, badges,
                                    )
                finally:
                    clipper.end()
            finally:
                imgui.end_table()
        finally:
            imgui.pop_style_var()

    def _library_seamless_preview(self, asset: ManagedAsset) -> str:
        """The material ball of a library image copied from a seamless texture; cached per source file."""
        source = asset.original_path
        if not source:
            return ""
        preview = self._seamless_previews.get(source)
        if preview is None:
            preview = file_preview(source)
            if len(self._seamless_previews) > 512:
                self._seamless_previews.clear()
            self._seamless_previews[source] = preview
        return preview

    def _draw_library_asset(
        self, asset: ManagedAsset, service: AssetLibraryService, card_width: float,
        layout: tuple[float, float, float], theme: Theme,
        colors: dict[str, int | tuple[float, float, float, float]],
        badges: dict[str, PreparedAssetTypeBadge | None],
    ) -> None:
        card_height, content_width, header_height = layout
        style = imgui.get_style()
        pad_x, pad_y = style.frame_padding
        card_min = imgui.get_cursor_screen_pos()
        card_max = (card_min[0] + card_width, card_min[1] + card_height)
        imgui.push_id(asset.id)
        end_cursor = None
        try:
            imgui.dummy((card_width, card_height))
            # The card's bottom edge, not the cursor below ItemSpacing.y: a cell
            # taller than the clipper's row height cuts off the last row.
            end_cursor = (card_min[0], card_max[1])
            # Keep header controls in place from mouse press through release.
            card_hovered = mouse_hovering_rect(
                card_min, card_max, allow_when_blocked_by_active_item=True,
            )
            draw_list = imgui.get_window_draw_list()
            draw_asset_card_background(
                draw_list, card_min, card_max, colors["card_bg"], colors["border"],
                style.frame_border_size, theme.radius.card,
            )
            kind = asset.media_type.value
            path = str(service.store.managed_path(asset))
            exists = managed_file_exists(Path(path))
            icon_name = {"image": "generation/image", "video": "generation/video",
                         "model": "generation/model", "splat": "material_symbols/scatter_plot",
                         "audio": "material_symbols/graphic_eq"}.get(kind, "media/new")
            icon = TexturePool.get_tex_id(icon_name)
            model_cover = ""
            seamless_preview = self._library_seamless_preview(asset) if kind == "image" else ""
            if seamless_preview:
                icon = TexturePool.get_preview_tex_id(seamless_preview)
            elif kind == "image" and exists:
                icon = TexturePool.get_preview_tex_id(path)
            elif kind == "video" and exists:
                icon = VideoThumbnailCache.get_tex_id(path, icon)
            elif kind == "group" and exists:
                icon = group_preview_texture(path, icon)
            elif kind == "model" and exists:
                model_cover = service.model_previews.request(asset, self.app)
                if model_cover:
                    icon = TexturePool.get_preview_tex_id(model_cover)

            content_min = (card_min[0] + pad_x, card_min[1] + pad_y)
            remove_visible = card_hovered or self._asset_active_remove_id == asset.id
            # Reserve both action slots on a group even before hover, so its
            # expander keeps a stable hit width on dense cards.
            control_width = min(header_height, max(1.0, (content_width - 4.0) * 0.5)
                                if kind == "group" else content_width)
            header_slots = int(kind == "group") + int(remove_visible)
            title_width = max(0.0, content_width - header_slots * (control_width + 4.0))
            favorite_visible = asset.favorite and title_width >= control_width + 4.0 + imgui.get_font_size()
            if favorite_visible:
                title_width -= control_width + 4.0
            title = asset.display_name
            if kind == "group":
                title = f"{title} · {asset.group_count}"
            # The badge shows the type; names read like the library's.
            draw_ellipsized_text(
                draw_list, content_min,
                (content_min[0] + max(1.0, title_width), content_min[1] + header_height),
                title, theme.palette.text if exists else theme.palette.text_muted,
                align=(0.0, 0.5),
            )
            # The existing group expander remains in the header, outside the
            # thumbnail's placement/selection hit target.
            if kind == "group":
                imgui.set_cursor_screen_pos((content_min[0] + content_width - control_width - int(remove_visible) * (control_width + 4.0), content_min[1]))
                imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (4.0, 0.0))
                try:
                    imgui.push_style_color(imgui.Col.BUTTON, _TRANSPARENT)
                    try:
                        draw_group_expand_button(
                            asset, service, self.app, compact=True,
                            button_size=(control_width, header_height) if control_width < header_height else (0.0, 0.0),
                        )
                        if imgui.is_popup_open("##SavedGroupMembers"):
                            self._asset_group_popup_owner = asset.id
                        elif self._asset_group_popup_owner == asset.id:
                            self._asset_group_popup_owner = ""
                    finally:
                        imgui.pop_style_color()
                finally:
                    imgui.pop_style_var()

            if favorite_visible:
                right = content_min[0] + content_width - header_slots * (control_width + 4.0)
                inset = min(4.0, control_width * 0.25)
                draw_list.add_image(
                    TexturePool.get_tex_id("assets/actions/favorite"),
                    (right - control_width + inset, content_min[1] + inset),
                    (right - inset, content_min[1] + control_width - inset),
                    (0, 0), (1, 1), colors["accent"],
                )
            if remove_visible:
                imgui.set_cursor_screen_pos((content_min[0] + content_width - control_width, content_min[1]))
                imgui.begin_disabled(self._asset_read_only)
                try:
                    remove_clicked = _draw_history_icon_button(
                        "##LibraryAssetRemove", "common/actions/delete", (control_width, header_height),
                        sound_key="delete", icon_size=(max(1.0, control_width - 8.0),) * 2,
                        icon_tint=theme.palette.text_muted, rounding=8,
                    )
                    if imgui.is_item_active():
                        self._asset_active_remove_id = asset.id
                    elif self._asset_active_remove_id == asset.id:
                        self._asset_active_remove_id = ""
                    draw_item_tooltip(self.app, _T("Remove from assets"), hover_key=f"library:remove:{asset.id}")
                    if remove_clicked:
                        self.app.asset_library_ui.remove_assets((asset.id,), self.app)
                finally:
                    imgui.end_disabled()

            thumbnail_height = content_width * 0.75
            imgui.set_cursor_screen_pos((content_min[0], content_min[1] + header_height + 4.0))
            clicked = CustomWidgets.invisible_button("##LibraryAsset", (content_width, thumbnail_height))
            thumb_min, thumb_max = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            if imgui.is_item_clicked(imgui.MouseButton.LEFT):
                self._handle_library_selection_press(asset.id)
            hovered = imgui.is_item_hovered()
            if self._asset_tooltip_suppressed_id == asset.id and not hovered:
                self._asset_tooltip_suppressed_id = ""
            if hovered and imgui.is_mouse_clicked(imgui.MouseButton.MIDDLE) and not _zoom_modifier_down(self.app):
                self.app.asset_library_ui.request_preview(self.app, asset_id=asset.id)
            if card_hovered and imgui.is_mouse_clicked(imgui.MouseButton.RIGHT):
                self._asset_context_menu.request_open(asset.id, anchor=HoverRect(card_min, card_max))
            texture = TexturePool.get_tex(icon)
            if (kind in {"image", "video", "group"} or model_cover) and exists and texture is not None:
                CustomWidgets.draw_fitted_image(
                    draw_list, icon, thumb_min, thumb_max,
                    texture.width / max(texture.width, texture.height, 1),
                    texture.height / max(texture.width, texture.height, 1),
                    theme.radius.card, mode="FILL",
                )
            else:
                draw_smooth_rect_filled(
                    draw_list, thumb_min, thumb_max,
                    colors["surface_hovered"] if hovered else colors["widget_bg"],
                    theme.radius.card, target="controls",
                )
                if texture is not None and texture.width > 0 and texture.height > 0:
                    icon_size = min(content_width, thumbnail_height) * 0.4
                    aspect = texture.width / texture.height
                    icon_width = icon_size * aspect if aspect >= 1.0 else icon_size
                    icon_height = icon_size if aspect >= 1.0 else icon_size / aspect
                    center_x, center_y = (thumb_min[0] + thumb_max[0]) * 0.5, (thumb_min[1] + thumb_max[1]) * 0.5
                    draw_list.add_image_rounded(
                        icon, (center_x - icon_width * 0.5, center_y - icon_height * 0.5),
                        (center_x + icon_width * 0.5, center_y + icon_height * 0.5),
                        (0, 0), (1, 1), 0xFFFFFFFF, 4.0,
                    )
            badge_kind = "material" if seamless_preview else kind
            if badges.get(badge_kind) is not None:
                draw_asset_type_badge(
                    draw_list, self.app, thumb_min, thumb_max, badge_kind, thumbnail_height,
                    caption_visible=False, prepared=badges[badge_kind],
                )
            payload = _library_asset_payload(asset, service)
            self.app.card_workspace.register_asset_target(
                "history-library:" + asset.id, payload, thumb_min, thumb_max,
                label=asset.display_name, reason="" if exists else "Asset file not found",
            )
            asset_drag_source(
                self.app, payload, tex_id=icon, selection_on_click=False, draw_selection=False,
                payload_factory=lambda: self._freeze_library_drag_payload(asset, service),
                preview_feedback_factory=lambda: self._asset_drag_feedback,
            )
            if clicked and not asset_drag_active(self.app):
                if self._asset_multi_select:
                    self._finish_library_selection_click(asset.id)
                elif not (self.app.io.key_ctrl or self.app.io.key_super or self.app.io.key_shift):
                    if self._view_mode == 0 and kind in {"image", "video", "model", "splat"}:
                        # Cover the click-release frame and scheduled-action
                        # handoff before native placement owns the pointer.
                        self._asset_tooltip_suppressed_id = asset.id
                    self.app.schedule_action(lambda context: self._place_library_asset(
                        context, kind, path, source_locations=asset.source_locations, payload=payload,
                    ))
            selected = self.app.asset_drag.selection.contains("history-library", ("library", "", asset.id))
            if self._asset_multi_select:
                draw_asset_card_checkbox(draw_list, thumb_max, selected, colors["accent"])
            if selected:
                draw_asset_card_selection(draw_list, card_min, card_max, colors["accent"], theme.radius.card)
            if (hovered and not clicked and not self._asset_context_menu.is_active()
                    and self._asset_tooltip_suppressed_id != asset.id
                    and not imgui.is_any_item_active() and not asset_drag_active(self.app)):
                self._draw_library_asset_preview(asset, path, icon, HoverRect(thumb_min, thumb_max), exists,
                                                 preview_ready=bool(model_cover))
        finally:
            try:
                if end_cursor is not None:
                    # A failed header draw may leave SetCursorScreenPos
                    # uncommitted; submit the card boundary before EndTable.
                    imgui.set_cursor_screen_pos(end_cursor)
                    imgui.dummy((0.0, 0.0))
            finally:
                imgui.pop_id()

    def _draw_library_asset_preview(
        self, asset: ManagedAsset, path: str, icon: int, anchor: HoverRect, exists: bool, *, preview_ready: bool = False,
    ) -> None:
        kind = asset.media_type.value
        if not exists:
            draw_item_tooltip(self.app, _T("Asset file not found"), hover_key=f"library:missing:{asset.id}")
            return
        if kind == "video":
            self._draw_library_video_preview(asset, path, icon, anchor)
            return
        details = (_T("Resource group · %d items") % asset.group_count if kind == "group"
                   else _T("Gaussian Splat") if kind == "splat" else _T(kind.title()))
        if kind in {"image", "group"} or preview_ready:
            on_selected = None
            if kind == "image":
                icon = TexturePool.get_preview_tex_id(path, max_dimension=2048, priority=-1)
                source_size = TexturePool.get_source_size(icon)
                if source_size is not None:
                    details = f"{details} · {source_size[0]}x{source_size[1]}"
                icon, on_selected = media_hover_frame(self.app.video_preview, path, kind, icon)
            texture = TexturePool.get_tex(icon)
            AppHelperDraw.draw_image_preview_tooltip(
                self.app, icon, asset.display_name, details=details,
                button_id=f"##LibraryPreview_{asset.id}", anchor=anchor, preferred="BELOW",
                hover_key=f"library:preview:{asset.id}", hover_delay_ms=280.0,
                preview_size=media_preview_size(self.app, texture.width, texture.height, enlargement=3.0) if texture is not None else None,
                large_preview=True, on_selected=on_selected,
            )
        else:
            AppHelperDraw.draw_media_icon_tooltip(
                self.app, asset.display_name, icon, details=details, anchor=anchor,
                hover_key=f"library:preview:{asset.id}", hover_delay_ms=0.0,
            )

    def _draw_library_video_preview(
        self, asset: ManagedAsset, path: str, icon: int, anchor: HoverRect,
    ) -> None:
        parts: list[str] = []
        info = _get_cached_mp4_info(path)
        if info:
            if info.width > 0 and info.height > 0:
                parts.append(info.resolution)
            if info.duration > 0:
                parts.append(f"{info.duration:.2f}s")
        title = f"{asset.display_name}{_format_meta_bracket(parts)}"
        icon = self.app.video_preview.get_tex_id(path, icon)
        texture = TexturePool.get_tex(icon)
        if texture is None:
            AppHelperDraw.draw_media_icon_tooltip(
                self.app, title, icon, anchor=anchor, hover_key=f"library:video:{asset.id}",
                hover_delay_ms=0.0, on_selected=lambda: self.app.video_preview.mark_hovered(path, muted=True),
            )
            return
        preview_size = media_preview_size(self.app, texture.width, texture.height, enlargement=3.0)
        AppHelperDraw.draw_image_preview_tooltip(
            self.app, icon, title, button_id=f"##LibraryVideoPreview_{asset.id}",
            anchor=anchor, preferred="BELOW", hover_key=f"library:video:{asset.id}",
            hover_delay_ms=280.0, preview_size=preview_size,
            large_preview=True,
            on_selected=lambda: self.app.video_preview.mark_hovered(path, muted=True),
        )

    def _place_library_asset(
        self, context: bpy.types.Context, kind: str, path: str, *,
        source_locations: list[dict] | tuple[dict, ...] = (), payload: AssetDragPayload | None = None,
    ) -> None:
        if self.app.is_closed() or self.app.should_exit():
            return
        if not Path(path).is_file():
            self.app.push_error_message(_T("Asset file not found"))
            return
        if self._view_mode == 2:
            self._viewer.copy_image(path) if kind == "image" else self._viewer.copy_file(path)
            return
        if kind == "splat":
            if self._view_mode == 1:
                self.app.push_warning_message(_T("Use Place for Gaussian Splat assets"))
                return
            begin_splat_placement(self.app, payload or AssetDragPayload("splat", path, source="library"))
            return
        if kind == "audio":
            from .types import AIStudioPanelType
            from ..agent.transcript import FileBlock
            panel = self.app.agent_panel
            session = panel._current_session()
            self.app.select_active_panel(AIStudioPanelType.AI_AGENT)
            panel.reference_transcript_assets(session.id, [FileBlock(
                path=path, name=Path(path).name, source_locations=source_locations,
            )])
            return
        if kind == "group":
            region = context.region
            payload = payload or AssetDragPayload(media_kind="group", path=path, source="library")
            bpy.ops.bas.drop_asset(
                "EXEC_DEFAULT", True, payload_json=payload.to_bytes().decode("utf-8"),
                mouse_position=(region.x + region.width // 2, region.y + region.height // 2),
                target_name="",
            )
            return
        operation = {
            "image": (bpy.ops.bas.import_and_drag_image, bpy.ops.bas.replace_image, ReplaceImage),
            "video": (bpy.ops.bas.import_and_drag_video, bpy.ops.bas.replace_video, ReplaceVideo),
            "model": (bpy.ops.bas.import_and_drag_model, bpy.ops.bas.replace_model, ReplaceModel),
        }.get(kind)
        if operation is None:
            return
        origin = payload_asset_origin(payload) if payload is not None else None
        origin_json = origin.to_json() if origin is not None else ""
        place, replace, operator = operation
        if self._view_mode == 1:
            if not operator.poll(context):
                self.app.push_error_message(_T("Please select an object for replacement"))
                return
            replace("EXEC_DEFAULT", True, filepath=path, origin_json=origin_json)
        else:
            place("EXEC_DEFAULT", True, filepath=path, origin_json=origin_json)

    @property
    def window_rect(self) -> tuple[float, float, float, float] | None:
        """当前帧的窗口矩形 (x, y, w, h); 供浮动表面 (视口通知等) 避让。"""
        return self._window_rect

    def hit_test(self, position: tuple[float, float] | None) -> bool:
        """Return whether a screen-space pointer lies inside this panel."""
        if self.app.asset_drag.history_source_hidden("history:local"):
            return False
        if position is not None and self._compact_handle_rect is not None:
            x, y, width, height = self._compact_handle_rect
            if x <= position[0] <= x + width and y <= position[1] <= y + height:
                return True
        if position is None or self._window_rect is None:
            return False
        x, y, width, height = self._window_rect
        return (
            width > 0.0
            and height > 0.0
            and x <= position[0] <= x + width
            and y <= position[1] <= y + height
        )

    def _draw_header_bar(self) -> None:
        theme = get_theme()

        imgui.push_style_var_x(imgui.StyleVar.CELL_PADDING, theme.spacing.panel_header_cell_padding[0])
        imgui.push_style_var_y(imgui.StyleVar.ITEM_SPACING, 0)

        self._draw_header()

        dummy_size = 0, 26 / 2
        imgui.dummy((0, dummy_size[1] * 0.5))

        divider_y = imgui.get_cursor_screen_pos()[1] + dummy_size[1] * 0.5
        win_pos = imgui.get_window_pos()
        win_w = imgui.get_window_size()[0]
        dl = imgui.get_window_draw_list()
        dl.add_line(
            (win_pos[0], divider_y),
            (win_pos[0] + win_w, divider_y),
            imgui.get_color_u32(theme.palette.divider),
            theme.spacing.divider_thickness,
        )

        imgui.dummy(dummy_size)
        imgui.dummy((dummy_size[0], dummy_size[1] - 8))
        imgui.pop_style_var(2)

    def _draw_header(self) -> None:
        """Draw the Asset Craft Bench header using the shared chrome."""
        self.draw_asset_style_header(
            title=_T("Asset Craft Bench"),
            label="CRAFT",
            # The top-row Assets control shows the same glyph as the panel it opens.
            icon="material_symbols/perm_media",
            close_id="##HistoryHeaderClose",
            tooltip_key="history:close",
            close_callback=self._close_compact if get_workbench_panel_budget(self.app).compact else None,
        )

    def draw_asset_style_header(
        self,
        *,
        title: str,
        label: str = "",
        icon: str = "generation/image",
        close_id: str = "##HistoryHeaderClose",
        tooltip_key: str = "history:close",
        close_callback: Callable[[], None] | None = None,
        scale: float = 1.0,
        title_font_size: float | None = None,
    ) -> bool:
        """Compatibility adapter for the shared asset-style capsule header."""
        theme = get_theme()
        result = draw_panel_header(
            self.app.font_manager, self._header_state, "##AssetCraftHeader",
            title, icon, label=label, unit=max(0.1, float(scale)), theme=theme,
            title_font_size=(title_font_size if title_font_size is not None else 24.0 * max(0.1, float(scale))),
            icon_scale=0.68,
            icon_tint=(*theme.palette.text_muted[:3], 0.72), close_id=close_id,
        )
        if result.closed:
            (close_callback or self.app.close_panel)()
        return result.closed

    def _draw_view_mode_menu(
        self, theme: Theme, position: tuple[float, float], size: tuple[float, float],
    ) -> None:
        """Show the current click action using the existing button and menu skins."""
        label = _T(("Place", "Replace", "Copy")[self._view_mode])
        multi_select = self._asset_multi_select if self._content_view == "assets" else self._viewer.multi_select_mode
        skin = theme.skins.segment.default
        imgui.begin_disabled(multi_select)
        clicked = Button(
            text_button_style(skin.fill, skin.label, rounding=theme.radius.control_inner),
            "##BenchClickMode",
        ).position(*position).size(*size).padding(8.0, 0.0).align(0.0, .5).render(label)
        pmin, pmax = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        center_x, center_y = pmax[0] - 12.0, (pmin[1] + pmax[1]) * .5
        color = skin.label.normal if not multi_select else theme.palette.text_disabled
        imgui.get_window_draw_list().add_triangle_filled(
            (center_x - 4.0, center_y - 2.0), (center_x + 4.0, center_y - 2.0),
            (center_x, center_y + 3.0), imgui.get_color_u32(color),
        )
        if clicked:
            self._bench_controls_menu.request_open("mode")
        if imgui.is_item_hovered():
            # Own the wheel over this button so the panel does not scroll too.
            imgui.set_item_key_owner(imgui.Key.KEY_MOUSE_WHEEL_Y)
            self._view_mode, self._view_mode_wheel = _wheel_click_mode(
                self._view_mode, self._view_mode_wheel, imgui.get_io().mouse_wheel)
        else:
            self._view_mode_wheel = 0.0
        imgui.end_disabled()
        draw_item_tooltip(
            self.app, label, preferred="LEFT", hover_key="bench:click-mode",
            hover_delay_ms=BLENDER_TOOLTIP_DELAY_MS,
        )

    def _draw_tab_bar(self, content_width: float):
        """绘制右侧面板的 tab 栏：分类按钮(左) + 多选按钮(右)；刷新在底部尺寸条。"""
        theme = get_theme()
        tab_btn_h, gap = _bench_toolbar_button_metrics(content_width)
        tab_btn_size = (tab_btn_h, tab_btn_h)
        tab_scope = push_icon_tab_bar()

        _HISTORY_TAB_DEFS = [
            (None, "history/cat_all", _T("All"), _T("Show all generated assets")),
            (GenerationType.IMAGE, "history/cat_image", _T("Image"), _T("Show generated images")),
            (GenerationType.VIDEO, "history/cat_video", _T("Video"), _T("Show generated videos")),
            # (GenerationType.AUDIO, "history_cat_audio"),
            (GenerationType.MODEL, "history/cat_model", _T("Model"), _T("Show generated models")),
            (GenerationType.SPLAT, "material_symbols/scatter_plot", _T("Gaussian Splat"), _T("Show generated Gaussian Splats")),
            (_MATERIAL_FILTER, "generation/material", _T("Material"), _T("Show generated material versions")),
            # (GenerationType.TEXT, "history_cat_text"),
        ]

        origin = imgui.get_cursor_screen_pos()
        avail_w = content_width

        # ── 分类 tab 按钮 ──
        for idx, (gen_type, icon_name, tooltip, tooltip_body) in enumerate(_HISTORY_TAB_DEFS):
            imgui.set_cursor_screen_pos((origin[0] + idx * (tab_btn_h + gap), origin[1]))
            if _draw_history_icon_button(
                f"##history_tab_{icon_name}",
                icon_name,
                tab_btn_size,
                selected=(self._active_tab == gen_type),
                use_theme_button=True,
                icon_size=((tab_btn_h * _MATERIAL_SYMBOL_ICON_SCALE,) * 2
                           if icon_name.startswith(("material_symbols/", "generation/material")) else None),
                navigation_type=(
                    "image" if gen_type == GenerationType.IMAGE
                    else "video" if gen_type == GenerationType.VIDEO
                    else "model" if gen_type in (GenerationType.MODEL, GenerationType.SPLAT)
                    else None
                ),
            ):
                self._active_tab = gen_type
                self._viewer.sync_selection_filter(gen_type)
                GenerationStateStore.get_instance().save_navigation(
                    history_filter=_MATERIAL_FILTER if gen_type == _MATERIAL_FILTER else gen_type.value if gen_type else "ALL"
                )
                GenerationStateStore.get_instance().flush()
            draw_item_tooltip(
                self.app,
                tooltip,
                (tooltip_body,),
                preferred="LEFT",
                hover_key=f"history:tab:{gen_type}",
                hover_delay_ms=BLENDER_TOOLTIP_DELAY_MS,
            )

        # ── 多选切换按钮 ──
        imgui.set_cursor_screen_pos((origin[0] + max(0.0, avail_w - tab_btn_h), origin[1]))
        editor = self._viewer
        ms_active = editor.multi_select_mode
        if _draw_history_icon_button(
            "##history_multi_select",
            "history/multi_select",
            tab_btn_size,
            selected=ms_active,
            use_theme_button=True,
        ):
            editor.multi_select_mode = not editor.multi_select_mode
            if not editor.multi_select_mode:
                self.owns_select_all_shortcut = False
                editor.clear_selection()
            else:
                self._draw_select_all_shortcut_scope(library=False)
        draw_item_tooltip(
            self.app,
            _T("Multi-select"),
            (_T("Select multiple generated assets at once"),),
            preferred="LEFT",
            hover_key="history:multi_select",
            hover_delay_ms=BLENDER_TOOLTIP_DELAY_MS,
        )

        imgui.set_cursor_screen_pos(origin)
        imgui.dummy((avail_w, tab_btn_h))

        tab_scope.pop()

    def _draw_history(self, gap_y: float, *, bottom_reserve: float = 0.0):
        self._viewer.sync_selection_filter(self._active_tab)
        # Selection replaces the ordinary filter/refresh toolbar.
        if self._viewer.multi_select_mode:
            self._draw_selection_toolbar(library=False)
        else:
            self._draw_history_filter_frame(gap_y)
        self._draw_history_results(bottom_reserve)

    def _draw_history_filter_frame(self, gap_y: float) -> None:
        metrics = _bench_toolbar_frame_metrics(imgui.get_content_region_avail()[0])
        tab_frame = _push_bench_toolbar_frame("TabBar", metrics)
        self._draw_tab_bar(tab_frame.content_size[0])
        tab_frame.pop()

        # 历史列表内容
        cursor_pos = imgui.get_cursor_screen_pos()
        imgui.set_cursor_screen_pos((cursor_pos[0], tab_frame.outer_max[1] + gap_y))

    def _draw_history_results(self, bottom_reserve: float) -> None:
        # 负高度本身就会占满剩余区域。滚动列表必须保持固定 viewport，
        # AUTO_RESIZE_Y 会让 child 跟随全部内容测高，破坏大列表的精确裁剪；
        # 默认窗口标志会在内容溢出时才显示滚动条。
        flags = imgui.ChildFlags.FRAME_STYLE
        outer_h = -bottom_reserve if bottom_reserve > 0 else -1.0
        sb_scope = push_scrollbar(get_theme().palette.bg_base)
        with with_child("Outer", (0, outer_h), flags):
            self._draw_select_all_shortcut_scope(library=False)
            self._handle_thumbnail_zoom()
            self._apply_viewer_theme(self._viewer)
            self._viewer.draw_all(filter_type=self._active_tab)
        sb_scope.pop()

    def _draw_bottom_actions(self):
        if not self._viewer.selected_indices:
            return
        style = imgui.get_style()
        wp = style.window_padding
        wpos = imgui.get_window_pos()
        ws = imgui.get_window_size()
        # 窗口已 NO_SCROLLBAR,左右边距应对称,勿再扣 scrollbar_size
        bar_w = ws[0] - wp[0] * 2
        imgui.set_cursor_screen_pos((wpos[0] + wp[0], wpos[1] + ws[1] - wp[1] - _BOTTOM_ACTIONS_H))
        self._viewer.draw_bottom_actions(bar_w, _BOTTOM_ACTIONS_H)

    def _apply_viewer_theme(self, editor: StudioHistoryViewer) -> None:
        theme = get_theme()
        editor.col_bg = theme.palette.surface
        editor.col_widget = theme.palette.bg_base

    def _draw_resize_handles(self) -> None:
        """绘制左/上/下边缘拖拽手柄，悬停时显示与 HDR 面板一致的渐变高亮。

        结束时恢复进入时的光标,避免内容丢失窗口内边距。
        """
        handle = 12.0
        entry_cursor = imgui.get_cursor_screen_pos()
        wp = imgui.get_window_pos()
        ws = imgui.get_window_size()
        wh, ww = ws[1], ws[0]
        io = imgui.get_io()
        dl = imgui.get_window_draw_list()

        edge_h = max(1.0, wh - handle * 2)
        edge_w = max(1.0, ww - handle * 2)
        highlight_left = False
        highlight_top = False
        highlight_bottom = False
        highlight_active = False

        def _draw_handle(name, rect_pos, rect_size, cursor, on_drag, *, edges: tuple[str, ...]):
            nonlocal highlight_left, highlight_top, highlight_bottom, highlight_active
            imgui.set_cursor_screen_pos(rect_pos)
            imgui.invisible_button(name, rect_size)
            hovered = imgui.is_item_hovered()
            active = imgui.is_item_active()
            if hovered or active:
                imgui.set_mouse_cursor(cursor)
                for edge in edges:
                    if edge == "left":
                        highlight_left = True
                    elif edge == "top":
                        highlight_top = True
                    elif edge == "bottom":
                        highlight_bottom = True
                if active:
                    highlight_active = True
            if active and imgui.is_mouse_dragging(imgui.MouseButton.LEFT):
                on_drag(io.mouse_delta)

        _draw_handle(
            "##RightPanelResizeL",
            (wp[0], wp[1] + handle),
            (handle, edge_h),
            imgui.MouseCursor.RESIZE_EW,
            self._apply_left_resize,
            edges=("left",),
        )
        _draw_handle(
            "##RightPanelResizeT",
            (wp[0] + handle, wp[1]),
            (edge_w, handle),
            imgui.MouseCursor.RESIZE_NS,
            self._apply_top_resize,
            edges=("top",),
        )
        _draw_handle(
            "##RightPanelResizeB",
            (wp[0] + handle, wp[1] + wh - handle),
            (edge_w, handle),
            imgui.MouseCursor.RESIZE_NS,
            self._apply_bottom_resize,
            edges=("bottom",),
        )

        if highlight_left or highlight_top or highlight_bottom:
            draw_resize_edge_highlights(
                dl,
                wp,
                ww,
                wh,
                left=highlight_left,
                top=highlight_top,
                bottom=highlight_bottom,
                active=highlight_active,
            )

        imgui.set_cursor_screen_pos(entry_cursor)

    def _apply_left_resize(self, delta: tuple[float, float]) -> None:
        safe = get_viewport_safe_rect(
            self.app.screen_width,
            self.app.screen_height,
            self.app.screen_scale,
            area_origin=False,
        )
        current = self._window_rect[2] if self._window_rect else self._width
        new_w = current - delta[0]
        max_w = min(self.app.screen_width * 0.6, safe.width, 1600.0)
        self._width = min(max_w, max(min(self._min_width, max_w), new_w))
        self._pref.studio_right_panel_width = self._width
        mark_preferences_changed()

    def _apply_top_resize(self, delta: tuple[float, float]) -> None:
        self.app.panel_margins.apply_top(self.app, delta[1], self._min_height)
        mark_preferences_changed()

    def _apply_bottom_resize(self, delta: tuple[float, float]) -> None:
        self.app.panel_margins.apply_bottom(self.app, delta[1], self._min_height)
        mark_preferences_changed()


class StudioHistoryViewer:
    CARD_MIN_WIDTH = 180.0  # 100% 时的列宽基准
    CARD_GAP = 10.0  # 卡片间距

    def __init__(self, app: "AIStudio", history: "StudioHistory") -> None:
        self.history = history
        self.app = app
        self.col_bg = get_theme().palette.surface
        self.col_widget = get_theme().palette.bg_base
        self.selected_indices: set[int] = set()  # 被选中的卡片 index 集合
        self.thumbnail_rects: dict[int, tuple[tuple[float, float], tuple[float, float]]] = {}
        self.multi_select_mode: bool = False  # 多选模式开关
        self._drag_feedback: tuple[str, str] = ("", "")
        self._selection_anchor: int | None = None
        self._pending_deselect_index: int | None = None
        self._selection_filter_type: BenchFilter = None
        self._selection_order: tuple[int, ...] = ()
        self._selection_order_items: tuple[StudioHistoryItem, ...] | None = None
        self._suspend_viewport: tuple[tuple[float, float], float, float] | None = None
        self._tooltip_suppressed_index: int | None = None
        self._bottom_uv_scroll = 0.0
        self._detail_item: StudioHistoryItem | None = None
        self._reveal_index: int | None = None
        self._detail_header_state = PanelHeaderState()
        self._detail_popup_requested = False
        self._detail_popup_pos: tuple[float, float] | None = None
        self._detail_popup_size: tuple[float, float] | None = None
        self._cached_items_revision = -1
        self._cached_valid_indices: set[int] = set()
        self._active_delete_index: int | None = None
        self._cached_items: tuple[StudioHistoryItem, ...] = ()
        self._cached_items_by_type: dict[BenchFilter, tuple[StudioHistoryItem, ...]] = {}
        self._selected_items_cache_key: tuple[int, frozenset[int]] | None = None
        self._selected_items_cache: tuple[StudioHistoryItem, ...] = ()
        self._card_frame_style = None
        self._card_frame_theme = None
        self._card_frame_draw_list = None
        self._card_frame_badges = {}
        self._card_frame_colors: dict[str, int] = {}
        self._card_progress_theme = None
        self._card_progress_colors: dict[str, tuple[float, float, float, float]] = {}
        self._card_frame_icons = {}
        self._card_frame_textures = {}
        self._card_frame_status_labels: dict[str, str] = {}
        self._card_frame_progress_phase = 0.0
        self._card_overlay_text_sizes: dict[tuple[str, float], tuple[float, float]] = {}
        self._card_header_font: imgui.Font | None = None
        self._card_header_widths: dict[tuple[str, str, float], tuple[float, float]] = {}
        self._active_card_layout: tuple[float, float, float] | None = None
        # 使用新的 ContextMenuManager
        self._ctx_menu = ContextMenuManager(
            popup_id="##HistoryItemCtxMenu",
            provider=HistoryItemMenuProvider(),
            close_on_leave=True,
        )
        # Right-click menu of one result inside the detail popup of a multi-image record.
        self._result_ctx_menu = ContextMenuManager(
            popup_id="##HistoryResultCtxMenu",
            provider=HistoryItemMenuProvider(),
            close_on_leave=True,
        )

    def _should_draw_card_tooltip(self, index: int) -> bool:
        if self._tooltip_suppressed_index == index:
            return False
        return not self._ctx_menu.is_active()

    def _update_tooltip_suppression(self, index: int) -> None:
        # Different records can share a preview path; only the clicked card
        # may release suppression when its hover ends.
        if self._tooltip_suppressed_index == index and not imgui.is_item_hovered():
            self._tooltip_suppressed_index = None

    def _calc_grid_columns(self, item_count: int) -> tuple[int, float]:
        """Return stable grid geometry without reserving an idle scrollbar."""
        style = imgui.get_style()
        cursor_x = imgui.get_cursor_pos()[0]
        window_w = imgui.get_window_size()[0]
        full_w = max(
            1.0,
            window_w - cursor_x * 2.0,
        )
        # The child's negative height and FRAME_STYLE borders are resolved by
        # ImGui.  Read its exact remaining vertical content region instead of
        # reconstructing it from an assumed symmetric top/bottom inset; that
        # approximation can leave the final card row below the clip rect.
        avail_h = max(1.0, imgui.get_content_region_avail()[1])

        # Decide from the scrollbar-free viewport, not from ImGui's current
        # content width.  The latter changes when the native bar appears and
        # used to create an alternating resize/overflow loop.  Only reserve a
        # gutter when this frame's full-width grid genuinely overflows.
        full_cols, full_card_w = self._grid_columns_for_width(full_w)
        row_count = (max(0, item_count) + full_cols - 1) // full_cols
        content_h = row_count * (self._card_height(full_card_w) + self.CARD_GAP)
        avail_w = (
            max(1.0, full_w - style.scrollbar_size)
            if content_h > avail_h
            else full_w
        )
        return self._grid_columns_for_width(avail_w)

    def _grid_columns_for_width(self, avail_w: float) -> tuple[int, float]:
        """Calculate columns and card width for one explicit viewport width."""
        gap = self.CARD_GAP
        minimum_width = self.CARD_MIN_WIDTH * get_pref().asset_bench_card_size_percent / 100.0
        # 至少 1 列
        cols = max(1, int((avail_w + gap) / (minimum_width + gap)))
        # 卡片宽度 = (可用宽度 - 间距总和) / 列数
        card_w = (avail_w - gap * (cols - 1)) / cols
        return cols, card_w

    _has_list_clipper: bool | None = None  # 类级缓存

    @classmethod
    def _check_list_clipper(cls) -> bool:
        if cls._has_list_clipper is None:
            cls._has_list_clipper = hasattr(imgui, "ListClipper")
        return cls._has_list_clipper

    def clear_selection(self) -> None:
        """Clear source/filter selection without changing the chosen click mode."""
        self.selected_indices.clear()
        self._selection_anchor = None
        self._pending_deselect_index = None

    def sync_selection_filter(
        self, filter_type: BenchFilter,
    ) -> tuple[StudioHistoryItem, ...]:
        if filter_type != self._selection_filter_type:
            self.clear_selection()
            self._selection_filter_type = filter_type
        revision = self.history.membership_revision
        if revision != self._cached_items_revision:
            self._cached_items_revision = revision
            self._cached_items = tuple(item for item in self.history.items if item.show_in_panel)
            self._cached_valid_indices = {item.index for item in self._cached_items}
            self._cached_items_by_type.clear()
        if filter_type is None:
            items = self._cached_items
        else:
            items = self._cached_items_by_type.get(filter_type)
            if items is None:
                items = tuple(
                    item for item in self._cached_items
                    if getattr(item, "history_filter_type", item.generation_type) == filter_type
                )
                self._cached_items_by_type[filter_type] = items
        if items is not self._selection_order_items:
            self._selection_order_items = items
            self._selection_order = tuple(item.index for item in items)
            self.selected_indices.intersection_update(self._selection_order)
            if self._selection_anchor not in self.selected_indices:
                self._selection_anchor = None
            if self._pending_deselect_index not in self.selected_indices:
                self._pending_deselect_index = None
        return items

    def select_all_current_results(self) -> None:
        self.multi_select_mode = True
        self.selected_indices = set(self._selection_order)
        self._selection_anchor = self._selection_order[0] if self._selection_order else None
        self._pending_deselect_index = None

    def draw_selection_controls(
        self, *, button_height: float | None = None, gap: float | None = None,
        layout: _BenchSelectionLayout | None = None,
    ) -> None:
        select_all, clear = _draw_bench_selection_controls(
            self.app, len(self.selected_indices),
            "##history_select_all", "##history_selection_clear",
            button_height=button_height, gap=gap, layout=layout,
        )
        if select_all:
            self.select_all_current_results()
        if clear:
            self.clear_selection()

    def draw_all(self, filter_type: BenchFilter = None):
        self._suspend_viewport = (
            tuple(imgui.get_window_size()), float(imgui.get_scroll_y()),
            float(imgui.get_scroll_max_y()),
        )
        self.thumbnail_rects.clear()
        items = self.sync_selection_filter(filter_type)
        if self._ctx_menu.is_active() and not any(
            self._ctx_menu.is_for_context(item) for item in items
        ):
            self._ctx_menu.dismiss()
        if self.selected_indices:
            self.selected_indices.intersection_update(self._cached_valid_indices)
        if self._active_delete_index not in self._cached_valid_indices:
            self._active_delete_index = None
        if not items:
            self._draw_history_empty_state(filter_type)
            self._draw_right_panel_item_popup()
            self._draw_detail_popup()
            return

        # 按下esc时取消选择
        if (imgui.is_key_pressed(imgui.Key.KEY_ESCAPE)
                and not self.app.asset_drag.history_cancel_owned
                and not self.app.asset_drag.history_source_hidden("history:local")):
            self.clear_selection()
            self.multi_select_mode = False

        cols, card_w = self._calc_grid_columns(len(items))
        self._card_frame_style = imgui.get_style()
        self._card_frame_theme = get_theme()
        # A viewer survives theme switches. Do not retain the old dark card
        # backing while native text has already changed to paper's dark ink.
        self.col_bg = self._card_frame_theme.palette.surface
        self.col_widget = self._card_frame_theme.palette.bg_base
        self._card_frame_draw_list = imgui.get_window_draw_list()
        self._active_card_layout = self._card_layout(card_w)
        badge_cell_size = min(
            self._active_card_layout[1],
            self._active_card_layout[1] * 0.75,
        )
        self._card_frame_badges = {
            media_type: prepare_asset_type_badge(
                media_type,
                badge_cell_size,
                theme=self._card_frame_theme,
            )
            for media_type in _BENCH_BADGE_TYPES
        }
        self._card_frame_colors = {
            "card_bg": imgui.get_color_u32(self.col_bg),
            "widget_bg": imgui.get_color_u32(self.col_widget),
            "border": imgui.get_color_u32(imgui.Col.BORDER),
            "progress_bg": imgui.get_color_u32(imgui.Col.FRAME_BG),
            "accent": imgui.get_color_u32(self._card_frame_theme.palette.accent),
            "text_muted": imgui.get_color_u32(self._card_frame_theme.palette.text_muted),
            "text_disabled": imgui.get_color_u32(self._card_frame_theme.palette.text_disabled),
            "surface_hovered": imgui.get_color_u32(self._card_frame_theme.palette.surface_hovered),
            "warning": imgui.get_color_u32(self._card_frame_theme.palette.warning),
            "progress_value": imgui.get_color_u32(self._card_frame_theme.controls.progress.value),
        }
        self._card_frame_colors.update(self._resolve_card_progress_colors(self._card_frame_theme))
        self._card_frame_icons = {}
        for gen_type, icon_name in _HISTORY_ICON_NAMES.items():
            tex_id = TexturePool.get_tex_id(icon_name)
            self._card_frame_icons[gen_type] = (tex_id, TexturePool.get_tex(tex_id))
        self._card_frame_status_labels = {
            "failed": _T("Failed"),
            "cancelled": _T("Canceled"),
            "preparing": _T("Preparing"),
            "generating": _T("Generating"),
            "repairing": _T("Repairing"),
            "unknown": _T("Unknown"),
        }
        self._card_frame_progress_phase = (
            0.5 if getattr(get_pref(), "activity_island_reduce_motion", False)
            else abs((imgui.get_time() / 1.6 % 2.0) - 1.0)
        )
        self._card_frame_textures.clear()
        self._draw_all_table(items, cols, card_w, self.CARD_GAP, len(items))  # table代替原实现
        pending = self._pending_deselect_index
        bounds = self.thumbnail_rects.get(pending)
        self._finish_card_selection(
            released=imgui.is_mouse_released(imgui.MouseButton.LEFT),
            mouse_down=imgui.is_mouse_down(imgui.MouseButton.LEFT),
            dragging=(asset_drag_active(self.app) or imgui.is_mouse_dragging(imgui.MouseButton.LEFT)),
            hovered_index=pending if bounds and mouse_hovering_rect(*bounds) else None,
        )
        self._draw_right_panel_item_popup()
        self._draw_detail_popup()

    def _resolve_card_progress_colors(self, theme: Theme) -> dict[str, int]:
        """Cache theme colors, then apply this frame's fade/disabled alpha."""
        if self._card_progress_theme is not theme:
            self._card_progress_theme = theme
            palette = theme.palette
            # Running cards stay dark; the narrow rail carries a quieter
            # accent.  Packed ImGui colors must not be cached here because
            # get_color_u32 also applies the live style alpha.
            self._card_progress_colors = {
                "progress_text": palette.text,
                "progress_border": (*palette.border[:3], 0.45),
                "progress_track": (*palette.text_disabled[:3], 0.24),
                "progress_signal": tuple(
                    muted * 0.65 + accent * 0.35
                    for muted, accent in zip(palette.text_muted, palette.accent)
                ),
            }
        return {
            key: imgui.get_color_u32(color)
            for key, color in self._card_progress_colors.items()
        }

    def _draw_history_empty_state(self, filter_type: BenchFilter) -> None:
        """当前分类过滤后无历史记录时的空状态: 居中插画 + 主/副文案, 纯展示无交互。"""
        theme = get_theme()
        main_raw, sub_raw = _history_empty_state_text(filter_type, bool(self.history.items))
        main_text = _T(main_raw)
        sub_text = _T(sub_raw)

        avail_w, avail_h = imgui.get_content_region_avail()
        fm = self.app.font_manager

        illus_id = TexturePool.get_tex_id(_HISTORY_EMPTY_ILLUSTRATION)
        tex = TexturePool.get_tex(illus_id)
        illus_h = max(96.0, min(168.0, avail_h * 0.30))
        illus_w = illus_h
        if tex is not None and tex.width > 0 and tex.height > 0:
            illus_w = illus_h * (tex.width / tex.height)

        max_text_w = max(60.0, avail_w - 48.0)
        fm.push_h3_font(22)
        main_px = imgui.get_font_size()
        main_lines = _wrap_history_empty_lines(main_text, max_text_w)
        main_sizes = [imgui.calc_text_size(line) for line in main_lines]
        fm.pop_font()
        fm.push_content_font(16)
        sub_px = imgui.get_font_size()
        sub_lines = _wrap_history_empty_lines(sub_text, max_text_w)
        sub_sizes = [imgui.calc_text_size(line) for line in sub_lines]
        fm.pop_font()

        line_gap = 4.0
        gap_illus = 20.0
        gap_text = 8.0
        main_h = sum(size[1] for size in main_sizes) + line_gap * (len(main_sizes) - 1)
        sub_h = sum(size[1] for size in sub_sizes) + line_gap * (len(sub_sizes) - 1)
        block_h = illus_h + gap_illus + main_h + gap_text + sub_h

        origin = imgui.get_cursor_screen_pos()
        cx = origin[0] + avail_w * 0.5
        top = origin[1] + max(16.0, (avail_h - block_h) * 0.42)

        dl = imgui.get_window_draw_list()
        dl.add_image(
            illus_id,
            (cx - illus_w * 0.5, top),
            (cx + illus_w * 0.5, top + illus_h),
        )
        main_col = imgui.get_color_u32(theme.palette.text_muted)
        sub_col = imgui.get_color_u32(theme.palette.text_disabled)
        y = top + illus_h + gap_illus
        for line, size in zip(main_lines, main_sizes):
            dl.add_text(fm.medium_font, main_px, (cx - size[0] * 0.5, y), main_col, line)
            y += size[1] + line_gap
        y += gap_text - line_gap
        for line, size in zip(sub_lines, sub_sizes):
            dl.add_text(fm.medium_font, sub_px, (cx - size[0] * 0.5, y), sub_col, line)
            y += size[1] + line_gap

        # 占满固定 viewport 的可用区域，空状态仍保持垂直居中。
        imgui.dummy((max(1.0, avail_w), max(avail_h, block_h + 32.0)))

    def _draw_all_table(self, items, cols, card_w, gap, total):
        """Table + ListClipper 路径：Table 控制横纵间距，clipper 裁剪不可见行。"""
        row_count = (total + cols - 1) // cols
        if self._active_card_layout is None:
            self._active_card_layout = self._card_layout(card_w)
        card_h = self._active_card_layout[0]
        row_h = card_h + gap
        reveal_index = self._reveal_index
        if reveal_index is not None:
            index = next((index for index, item in enumerate(items) if item.index == reveal_index), None)
            if index is not None:
                imgui.set_scroll_y((index // cols) * row_h)
            self._reveal_index = None
        tbl_flags = imgui.TableFlags.NO_BORDERS_IN_BODY | imgui.TableFlags.SIZING_FIXED_FIT
        half_gap = gap * 0.5
        imgui.push_style_var(imgui.StyleVar.CELL_PADDING, (half_gap, half_gap))
        grid_w = card_w * cols + gap * (cols - 1)
        if not imgui.begin_table("##CardGrid", cols, tbl_flags, (grid_w, 0.0)):
            imgui.pop_style_var(1)
            return
        for c in range(cols):
            imgui.table_setup_column(f"##col{c}", imgui.TableColumnFlags.WIDTH_FIXED, card_w)
        if self._check_list_clipper():
            self._draw_table_clipped(items, cols, card_w, total, row_count, row_h)
        else:
            self._draw_table_fallback(items, cols, card_w, total, row_count, row_h)
        imgui.end_table()
        imgui.pop_style_var(1)

    def _draw_table_clipped(
        self,
        items: list[StudioHistoryItem],
        cols: int,
        card_w: float,
        total: int,
        row_count: int,
        row_h: float,
    ):
        """按已知等高行裁剪，跳过不可见历史卡片的全部 UI 工作。"""
        clipper = imgui.ListClipper()
        clipper.begin(row_count, row_h)
        while clipper.step():
            for row in range(clipper.display_start, clipper.display_end):
                imgui.table_next_row(imgui.TableRowFlags.NONE, row_h)
                base = row * cols
                end = min(base + cols, total)
                for col in range(cols):
                    imgui.table_next_column()
                    if col == 0:
                        row_visible = imgui.is_rect_visible((card_w, row_h))
                    if row_visible and base + col < end:
                        self._draw_card(items[base + col], card_w)
        clipper.end()

    def _draw_table_fallback(
        self,
        items: list[StudioHistoryItem],
        cols: int,
        card_w: float,
        total: int,
        row_count: int,
        row_h: float,
    ):
        """Table 内部 is_rect_visible fallback 路径。"""
        for row in range(row_count):
            imgui.table_next_row(imgui.TableRowFlags.NONE, row_h)
            base = row * cols
            end = min(base + cols, total)
            for col in range(cols):
                imgui.table_next_column()
                if col == 0:
                    row_visible = imgui.is_rect_visible((card_w, row_h))
                if row_visible and base + col < end:
                    self._draw_card(items[base + col], card_w)

    def _selected_items(self) -> list[StudioHistoryItem]:
        key = (self.history.revision, frozenset(self.selected_indices))
        if key != self._selected_items_cache_key:
            self._selected_items_cache = tuple(
                item for item in self.history.items if item.index in self.selected_indices
            )
            self._selected_items_cache_key = key
        return list(self._selected_items_cache)

    def freeze_drag_payload(self, item: StudioHistoryItem) -> AssetDragPayload | None:
        """Resolve a batch once at pointer-down, never for each visible card/frame."""
        self._drag_feedback = ("", "")
        items = self._selected_items() if item.index in self.selected_indices else [item]
        payload, skipped, reason = _history_drag_batch(items)
        if payload is None:
            raise ValueError(reason)
        if skipped:
            self._drag_feedback = (
                _T("Drag {count} · Skip {skipped}").format(count=len(iter_asset_payloads(payload)), skipped=skipped),
                reason,
            )
        return payload

    def draw_bottom_actions(self, bar_w: float, bar_h: float) -> None:
        """多选底部操作条:纯色深底胶囊 + 导出胶囊(仅内描边) + 删除图标。"""
        theme = get_theme()
        pill_r = min(theme.radius.pill, bar_h * 0.5)
        frame = (
            Frame(BoxStyle(pill_r, fill=theme.palette.overlay_bar_bg), "##HistoryBottomActions")
            .size(bar_w, bar_h)
            .push()
        )
        content_w, content_h = frame.content_size
        origin = frame.content_min
        # 左/中/右间距相等: [inset][export][inset][delete][inset]
        inset = max(6.0, content_h * 0.08)
        export_h = max(1.0, content_h - inset * 2)
        delete_size = export_h
        export_w = max(1.0, content_w - inset * 3 - delete_size)
        export_r = min(theme.radius.pill, export_h * 0.5)

        # ── 导出:纯色胶囊,无外描边 ──
        export_style = text_button_style(
            theme.skins.history.export_button.fill,
            theme.skins.history.export_button.label,
            rounding=export_r,
        )
        export_clicked = (
            Button(export_style, "##history_bottom_export")
            .position(origin[0] + inset, origin[1] + inset)
            .size(export_w, export_h)
            .sound("export")
            .render("")
        )
        export_min = imgui.get_item_rect_min()
        export_max = imgui.get_item_rect_max()
        export_hovered = imgui.is_item_hovered()
        draw_item_tooltip(
            self.app,
            _T("Export"),
            preferred="ABOVE",
            hover_key="history:bottom:export",
            hover_delay_ms=BLENDER_TOOLTIP_DELAY_MS,
        )

        label = _T("Export")
        self.app.font_manager.push_h1_font(26)
        label_size = imgui.calc_text_size(label)
        icon_px = min(export_h * 0.36, 30.0)
        gap_icon = 8.0
        group_w = icon_px + gap_icon + label_size[0]
        group_x = export_min[0] + (export_w - group_w) * 0.5
        icon_y = export_min[1] + (export_h - icon_px) * 0.5
        text_y = export_min[1] + (export_h - label_size[1]) * 0.5
        label_col = imgui.get_color_u32(theme.skins.history.export_button.label.normal)
        dl = imgui.get_window_draw_list()
        dl.add_image(
            TexturePool.get_tex_id("context_menu/export"),
            (group_x, icon_y),
            (group_x + icon_px, icon_y + icon_px),
            col=label_col,
        )
        dl.add_text((group_x + icon_px + gap_icon, text_y), label_col, label)
        self.app.font_manager.pop_font()

        if export_hovered:
            self._bottom_uv_scroll = (self._bottom_uv_scroll + imgui.get_io().delta_time / 4.6) % 1.0
        _emit_seamless_pattern(export_min, export_max, self._bottom_uv_scroll, rounding=export_r)
        draw_stroke_layers(
            dl,
            export_min,
            export_max,
            export_r,
            (((*_WHITE[:3], 0.3), 6.0),),
            target="surfaces",
        )

        if export_clicked:
            selected = self._selected_items()
            if len(selected) == 1:
                self.export_item(selected[0])
            elif selected:
                self.export_items(selected)

        # ── 删除:与导出同高,右侧 inset 与左侧/中间间距一致 ──
        delete_style = icon_button_style(
            theme.controls.buttons.default.fill,
            theme.controls.buttons.default.label,
            rounding=delete_size * 0.5,
        )
        isize = delete_size * 0.42
        delete_clicked = (
            IconButton(delete_style, "##history_bottom_delete")
            .position(origin[0] + content_w - inset - delete_size, origin[1] + inset)
            .size(delete_size, delete_size)
            .icon_size(isize, isize)
            .sound("delete")
            .render("common/actions/delete")
        )
        draw_item_tooltip(
            self.app,
            _T("Delete"),
            preferred="ABOVE",
            hover_key="history:bottom:delete",
            hover_delay_ms=BLENDER_TOOLTIP_DELAY_MS,
        )
        if delete_clicked:
            for item in self._selected_items():
                self.remove_item(item)
            self.selected_indices.clear()

        frame.pop()

    def get_first_item(self) -> StudioHistoryItem | None:
        if self.history.items:
            return self.history.items[0]
        return None

    def _draw_card(self, item: StudioHistoryItem, card_w: float):
        """绘制单张卡片。"""
        item.update_elapsed_time()
        is_selected = item.index in self.selected_indices
        card_h, content_w, footer_h = self._active_card_layout or self._card_layout(card_w)
        style = self._card_frame_style if self._card_frame_style is not None else imgui.get_style()
        theme = self._card_frame_theme if self._card_frame_theme is not None else get_theme()
        pad_x, pad_y = style.frame_padding
        card_min = imgui.get_cursor_screen_pos()
        imgui.dummy((card_w, card_h))
        card_max = (card_min[0] + card_w, card_min[1] + card_h)
        card_hovered = mouse_hovering_rect(card_min, card_max)

        dl = (
            self._card_frame_draw_list
            if self._card_frame_draw_list is not None
            else imgui.get_window_draw_list()
        )
        colors = self._card_frame_colors
        rounding = theme.radius.card
        draw_asset_card_background(
            dl, card_min, card_max, colors["card_bg"], colors["border"],
            style.frame_border_size, rounding,
        )

        content_min = (card_min[0] + pad_x, card_min[1] + pad_y)
        imgui.set_cursor_screen_pos(content_min)
        self._draw_card_header(item, content_w, card_hovered)
        imgui.set_cursor_screen_pos((content_min[0], content_min[1] + footer_h + 4.0))
        self._draw_card_thumbnail(item, content_w)
        if imgui.is_item_visible():
            self.thumbnail_rects[item.index] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        # Every thumbnail can start the selected batch, even when this record
        # itself contributes no result. Successful thumbnails wire this below.
        if not item.is_success():
            _history_asset_drag_source(self.app, item, 0, multi_select=self._card_click_is_selection())
        if self.multi_select_mode:
            self._draw_card_checkbox(is_selected)
        if card_hovered and imgui.is_mouse_clicked(imgui.MouseButton.RIGHT):
            self._ctx_menu.request_open(item, anchor=HoverRect(card_min, card_max))
        if card_hovered and imgui.is_mouse_clicked(imgui.MouseButton.MIDDLE) and not _zoom_modifier_down(self.app):
            if item.is_success():
                self.app.asset_library_ui.request_preview(self.app, record=item.data)
            else:
                # No result to preview yet (or ever): open the task details instead.
                self._detail_item = item
                self._detail_popup_requested = True
        if is_selected:
            draw_asset_card_selection(dl, card_min, card_max, colors["accent"], rounding)
        # SetCursorPos only moves the layout cursor; submit a zero-size item so
        # Dear ImGui records the final table-cell extent without a debug error.
        # It sits on the card's bottom edge: the cursor after the card dummy
        # already includes ItemSpacing.y, which would make every row taller
        # than the clipper's row_h and cut the last row off the scroll range.
        imgui.set_cursor_screen_pos((card_min[0], card_max[1]))
        imgui.dummy((0.0, 0.0))

    @staticmethod
    def _card_layout(card_w: float) -> tuple[float, float, float]:
        style = imgui.get_style()
        return asset_card_layout(card_w, style.frame_padding, imgui.get_font_size())

    @staticmethod
    def _card_height(card_w: float) -> float:
        """Return the deterministic outer height of one history card."""
        return StudioHistoryViewer._card_layout(card_w)[0]

    def _draw_card_checkbox(self, is_selected: bool) -> None:
        """在缩略图右下角绘制选择框。"""
        draw_asset_card_checkbox(
            imgui.get_window_draw_list(), imgui.get_item_rect_max(), is_selected,
            imgui.get_color_u32(get_theme().palette.accent),
        )

    def _handle_card_selection(self, item: StudioHistoryItem) -> None:
        """Preserve a pressed batch until release distinguishes click from drag."""
        ctrl = bool(self.app.io.key_ctrl or self.app.io.key_super)
        shift = bool(self.app.io.key_shift)
        self._pending_deselect_index = None
        if ctrl or shift:
            self.multi_select_mode = True
        if not self.multi_select_mode:
            return
        if item.index in self.selected_indices and not (ctrl or shift):
            self._pending_deselect_index = item.index
            return
        SoundManager.get_instance().play_ui_sound("button", "click", "multiplechoice")
        anchor = self._selection_anchor
        if shift and anchor in self._selection_order and item.index in self._selection_order:
            low, high = sorted((self._selection_order.index(anchor), self._selection_order.index(item.index)))
            if not ctrl:
                self.selected_indices.clear()
            self.selected_indices.update(self._selection_order[low:high + 1])
            return
        self._selection_anchor = item.index
        if item.index in self.selected_indices:
            self.selected_indices.discard(item.index)
        else:
            self.selected_indices.add(item.index)

    def _finish_card_selection(
        self, *, released: bool, mouse_down: bool, dragging: bool,
        hovered_index: int | None,
    ) -> None:
        pending = self._pending_deselect_index
        if pending is None:
            return
        if dragging:
            self._pending_deselect_index = None
        elif released:
            if hovered_index == pending:
                self.selected_indices.discard(pending)
                self._selection_anchor = pending
                SoundManager.get_instance().play_ui_sound("button", "click", "multiplechoice")
            self._pending_deselect_index = None
        elif not mouse_down:
            # A hidden source may resume after the release frame has passed.
            self._pending_deselect_index = None

    def _card_click_is_selection(self) -> bool:
        """Treat modifier clicks as selection before multi-select mode updates."""
        return self.multi_select_mode or bool(
            self.app.io.key_ctrl or self.app.io.key_super or self.app.io.key_shift
        )

    def _draw_card_header(self, item: StudioHistoryItem, width: float, card_hovered: bool) -> None:
        """绘制卡片底部：索引号 + 状态/操作按钮。"""
        style = self._card_frame_style if self._card_frame_style is not None else imgui.get_style()
        theme = self._card_frame_theme if self._card_frame_theme is not None else get_theme()
        bh = (
            self._active_card_layout[2]
            if self._active_card_layout is not None
            else imgui.get_font_size() + style.frame_padding[1] * 0.6
        )
        font_size = imgui.get_font_size()
        origin = imgui.get_cursor_screen_pos()
        text_y = origin[1] + (bh - font_size) * 0.5
        title = f"#{item.index:03d}"

        colors = self._card_frame_colors
        dl = (
            self._card_frame_draw_list
            if self._card_frame_draw_list is not None
            else imgui.get_window_draw_list()
        )
        remove_visible = card_hovered or self._active_delete_index == item.index
        control_width = min(bh, width)
        text_width = max(0.0, width - (control_width + 4.0 if remove_visible else 0.0))
        draw_ellipsized_text(
            dl, origin, (origin[0] + text_width, origin[1] + bh),
            title, theme.palette.text_muted,
        )
        if item.is_success() and not item.is_repairing() and item.elapsed_time > 0:
            elapsed = f"{item.elapsed_time:.1f}s"
            font = imgui.get_font()
            if self._card_header_font is not font:
                self._card_header_font = font
                self._card_header_widths.clear()
            text_key = (title, elapsed, font_size)
            widths = self._card_header_widths.get(text_key)
            if widths is None:
                widths = (imgui.calc_text_size(title)[0], imgui.calc_text_size(elapsed)[0])
                if len(self._card_header_widths) >= 256:
                    self._card_header_widths.clear()
                self._card_header_widths[text_key] = widths
            elapsed_offset = widths[0] + style.item_spacing[0]
            if elapsed_offset + widths[1] <= text_width:
                dl.add_text((origin[0] + elapsed_offset, text_y), colors["text_disabled"], elapsed)

        # 大列表静止时不为每张卡片构造完整按钮样式；悬停卡片才提交删除控件。
        # Keep the active button submitted until release, even when window
        # hover is blocked by its own active ID or the pointer leaves the card.
        if remove_visible:
            imgui.set_cursor_screen_pos((origin[0] + width - control_width, origin[1]))
            isize = max(1.0, control_width - 8)
            clicked = _draw_history_icon_button(
                f"##history_card_delete_{item.index}",
                "common/actions/delete",
                (control_width, bh),
                sound_key="delete",
                icon_size=(isize, isize),
                icon_tint=theme.palette.text_muted,
                rounding=8,
            )
            if imgui.is_item_active():
                self._active_delete_index = item.index
            elif self._active_delete_index == item.index:
                self._active_delete_index = None
            if clicked:
                self.history.remove(item)

    def _draw_card_thumbnail(self, item: StudioHistoryItem, width: float) -> None:
        """绘制卡片主体区域：缩略图/进度条/图标。"""
        thumb_h = width * 0.75  # 4:3 宽高比，基于实际可用宽度
        gen_type = item.generation_type
        status = item.status
        colors = self._card_frame_colors

        if item.is_repairing():
            self._draw_card_thumb_status(
                item,
                width,
                thumb_h,
                self._card_frame_status_labels["repairing"],
                colors["progress_value"],
            )
        elif item.is_success():
            self._draw_card_thumb_success(item, width, thumb_h, gen_type)
        elif status == StudioHistoryItem.STATUS_FAILED:
            self._draw_card_thumb_status(
                item,
                width,
                thumb_h,
                self._card_frame_status_labels["failed"],
                colors["text_muted"],
            )
        elif status == StudioHistoryItem.STATUS_CANCELLED:
            self._draw_card_thumb_status(
                item,
                width,
                thumb_h,
                self._card_frame_status_labels["cancelled"],
                colors["text_muted"],
            )
        elif status in _HISTORY_PROGRESS_STATUSES:
            # The history model defaults to zero when a provider has not
            # supplied progress.  Match the island rather than inventing a
            # completion percentage from elapsed time.
            progress = known_progress(getattr(item, "progress", None))
            if progress is not None and progress <= 0.0:
                progress = None
            self._draw_card_thumb_progress(item, width, thumb_h, progress)
        elif status == StudioHistoryItem.STATUS_PREPARING:
            self._draw_card_thumb_status(
                item,
                width,
                thumb_h,
                self._card_frame_status_labels["preparing"],
                colors["warning"],
            )
        elif status in _HISTORY_GENERATING_STATUSES:
            self._draw_card_thumb_status(
                item,
                width,
                thumb_h,
                self._card_frame_status_labels["generating"],
                colors["progress_value"],
            )
        else:
            self._draw_card_thumb_status(
                item,
                width,
                thumb_h,
                self._card_frame_status_labels["unknown"],
                colors["text_muted"],
            )
        if item.is_repairing() or not item.is_success():
            self._draw_task_tooltip(item)

    def _draw_task_tooltip(self, item: StudioHistoryItem) -> None:
        """Unfinished and failed cards have no preview; hovering their surface shows the task instead."""
        if imgui.is_item_hovered() and self._should_draw_card_tooltip(item.index):
            title = f"{task_state_text(self._detail_status_label(item))}  ·  {_T(self._detail_generation_label(item))}"
            tips = [f"{label}: {_clip_detail(value)}" for label, value in self._detail_rows(item, brief=True)]
            draw_text_tooltip(
                self.app,
                title,
                tips,
                width=imgui.get_font_size() * 26.0,
                anchor=HoverRect(imgui.get_item_rect_min(), imgui.get_item_rect_max()),
                safe_rect=get_viewport_safe_rect(
                    self.app.screen_width, self.app.screen_height, self.app.screen_scale, area_origin=False,
                ),
                preferred="LEFT",
                hover_key=f"history:task:{item.index}",
            )
        self._update_tooltip_suppression(item.index)

    def _draw_card_thumb_success(self, item: StudioHistoryItem, aw: float, h: float, gen_type) -> None:
        """成功状态的缩略图绘制。"""
        theme = self._card_frame_theme if self._card_frame_theme is not None else get_theme()
        if gen_type == GenerationType.IMAGE and item.seamless_texture:
            self._draw_seamless_thumb(item, aw, h, theme)
        elif gen_type == GenerationType.IMAGE:
            img = item.get_output_file_image()
            if not img:
                self._draw_card_thumb_icon(item, aw, h, gen_type)
                return
            if img:
                icon, tex = self._get_card_frame_texture(img)
                tex_aspect = tex.width / tex.height if tex.height > 0 else 1.0
                btn_aspect = aw / h
                uvmin, uvmax = (0, 0), (1, 1)
                if tex_aspect > btn_aspect:
                    clip = abs(tex.width - (tex.height / h) * aw) / tex.width * 0.5
                    uvmin, uvmax = (clip, 0), (1 - clip, 1)
                else:
                    clip = abs(tex.height - (tex.width / aw) * h) / tex.height * 0.5
                    uvmin, uvmax = (0, clip), (1, 1 - clip)
                image_count = len(item.get_output_files_image())
                selection_click = self._card_click_is_selection()
                if CustomWidgets.invisible_button(f"##thumb_{item.index}", (aw, h)) and not selection_click and not asset_drag_active(self.app):
                    if image_count > 1:
                        # One click cannot say which result to place; let the user pick in the results grid.
                        self._detail_item = item
                        self._detail_popup_requested = True
                    else:
                        self._apply_image_sidebar_tool(img, item.index, origin_json=_history_click_origin(item, img))

                pmin = imgui.get_item_rect_min()
                pmax = imgui.get_item_rect_max()
                dl = (
                    self._card_frame_draw_list
                    if self._card_frame_draw_list is not None
                    else imgui.get_window_draw_list()
                )
                dl.add_image_rounded(icon, pmin, pmax, uvmin, uvmax, 0xFFFFFFFF, theme.radius.card)
                draw_asset_type_badge(
                    dl,
                    self.app,
                    pmin,
                    pmax,
                    "image",
                    min(aw, h),
                    caption_visible=False,
                    prepared=self._card_frame_badges.get("image"),
                )
                draw_asset_count_badge(dl, pmin, pmax, image_count, self._card_frame_badges.get("image"))
                if matting_submitting("history_result", item.task_id):
                    draw_loading_spinner(dl, pmin, pmax, unit=GLOBAL_SCALE, scrim=True,
                                         rounding=theme.radius.card, theme=theme)
                _history_asset_drag_source(self.app, item, icon, multi_select=selection_click)
                if imgui.is_item_hovered() and self._should_draw_card_tooltip(item.index):
                    self._draw_image_tooltip(img, icon, HoverRect(pmin, pmax), count=image_count)
                self._update_tooltip_suppression(item.index)
        elif gen_type == GenerationType.MODEL:
            material = getattr(item, "history_filter_type", gen_type) != gen_type
            img = item.material_cover() if material else item.get_output_file_image()
            icon, tex = self._get_card_frame_texture(img or ("generation/material" if material else ""))
            tex_aspect = tex.width / tex.height if tex.height > 0 else 1.0
            btn_aspect = aw / h
            uvmin, uvmax = (0, 0), (1, 1)
            if tex_aspect > btn_aspect:
                clip = abs(tex.width - (tex.height / h) * aw) / tex.width * 0.5
                uvmin, uvmax = (clip, 0), (1 - clip, 1)
            else:
                clip = abs(tex.height - (tex.width / aw) * h) / tex.height * 0.5
                uvmin, uvmax = (0, clip), (1, 1 - clip)
            selection_click = self._card_click_is_selection()
            if CustomWidgets.invisible_button(f"##thumb_{item.index}", (aw, h)) and not selection_click and not asset_drag_active(self.app):
                sidebar_tool = self.app.history_panel.toggle
                model_path = item.get_output_file_model()
                if model_path and Path(model_path).exists():
                    if material and sidebar_tool != 2:
                        self.app.schedule_action(lambda _context: self.app.refinement.open_texture_history(item))
                    elif sidebar_tool == 0:  # 放置
                        self._tooltip_suppressed_index = item.index
                        bpy.ops.bas.import_and_drag_model("EXEC_DEFAULT", True, filepath=model_path,
                                                         origin_json=_history_click_origin(item, model_path))
                    elif sidebar_tool == 1:  # 替换
                        if ReplaceModel.poll(self.app.context):
                            bpy.ops.bas.replace_model("EXEC_DEFAULT", True, filepath=model_path,
                                                      origin_json=_history_click_origin(item, model_path))
                        else:
                            self.app.push_error_message(_T("Please select an object for replacement"))
                    elif sidebar_tool == 2:  # 复制(文件剪切板)
                        self.copy_file(model_path)
                else:
                    self.app.push_error_message(_T("Model path not found"))
            pmin = imgui.get_item_rect_min()
            pmax = imgui.get_item_rect_max()
            dl = (
                self._card_frame_draw_list
                if self._card_frame_draw_list is not None
                else imgui.get_window_draw_list()
            )
            dl.add_image_rounded(icon, pmin, pmax, uvmin, uvmax, 0xFFFFFFFF, theme.radius.card)
            draw_asset_type_badge(
                dl,
                self.app,
                pmin,
                pmax,
                "material" if material else "model",
                min(aw, h),
                caption_visible=False,
                prepared=self._card_frame_badges.get("material" if material else "model"),
            )
            _history_asset_drag_source(self.app, item, icon, multi_select=selection_click)
            if img and imgui.is_item_hovered() and self._should_draw_card_tooltip(item.index):
                self._draw_image_tooltip(img, icon, HoverRect(pmin, pmax))
            self._update_tooltip_suppression(item.index)
        elif gen_type == GenerationType.VIDEO:
            self._draw_card_thumb_video(item, aw, h)
        elif gen_type == GenerationType.SPLAT:
            self._draw_splat_thumbnail(item, aw, h)
        else:
            # 非图片类型或无输出：显示类型图标
            self._draw_card_thumb_icon(item, aw, h, gen_type)

    def _draw_splat_thumbnail(self, item: StudioHistoryItem, width: float, height: float) -> None:
        cover, _is_input = item.get_splat_cover()
        if not cover or not managed_file_exists(Path(cover)):
            self._draw_card_thumb_icon(item, width, height, GenerationType.SPLAT)
            return
        texture_id, texture = self._get_card_frame_texture(cover)
        if texture is None or TexturePool.is_placeholder_tex_id(texture_id):
            self._draw_card_thumb_icon(item, width, height, GenerationType.SPLAT)
            return
        clicked = CustomWidgets.invisible_button(f"##thumb_{item.index}", (width, height))
        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        draw = imgui.get_window_draw_list()
        theme = self._card_frame_theme if self._card_frame_theme is not None else get_theme()
        edge = max(1, texture.width, texture.height)
        CustomWidgets.draw_fitted_image(draw, texture_id, lo, hi, texture.width / edge, texture.height / edge,
                                        theme.radius.card, mode="FILL")
        self._draw_card_type_badge(draw, lo, hi, GenerationType.SPLAT)
        selection = self._card_click_is_selection()
        _history_asset_drag_source(self.app, item, texture_id, multi_select=selection)
        if clicked and not selection and not asset_drag_active(self.app):
            self._tooltip_suppressed_index = item.index
            self._use_splat_result(item)
        # Same hover preview as image and model cards: the splat cover, enlarged after the hover delay.
        if imgui.is_item_hovered() and self._should_draw_card_tooltip(item.index):
            self._draw_image_tooltip(cover, texture_id, HoverRect(lo, hi))
        self._update_tooltip_suppression(item.index)

    def _use_splat_result(self, item: StudioHistoryItem) -> None:
        payload, _paths = _cached_history_drag_payload(item)
        if payload is None:
            self.app.push_error_message(_T("Asset file not found"))
            return
        # Use the same placement, clipboard and compatibility checks as the bench's saved assets.
        panel = self.app.history_panel
        self.app.schedule_action(lambda context: panel._place_library_asset(context, "splat", payload.path, payload=payload))

    @staticmethod
    def _get_video_tex(icon: int):
        return TexturePool.get_tex(icon)

    def _draw_card_thumb_video(self, item: StudioHistoryItem, aw: float, h: float) -> None:
        """成功状态的视频缩略图：与 MEDIA_LIST Asset Cell 一致的缩略图与 hover 预览。"""
        video_path = item.get_output_file_video()
        if not video_path:
            self._draw_card_thumb_icon(item, aw, h, GenerationType.VIDEO)
            return

        video_cache_key = ("video", video_path)
        cached_video = self._card_frame_textures.get(video_cache_key)
        if cached_video is None:
            fallback_icon = self._card_frame_icons[GenerationType.VIDEO][0]
            icon = VideoThumbnailCache.get_tex_id(video_path, fallback_icon)
            cached_video = (icon, self._get_video_tex(icon))
            self._card_frame_textures[video_cache_key] = cached_video
        icon, tex = cached_video
        fbw = tex.width / max(tex.width, tex.height) if tex else 1
        fbh = tex.height / max(tex.width, tex.height) if tex else 1

        selection_click = self._card_click_is_selection()
        if CustomWidgets.invisible_button(f"##thumb_{item.index}", (aw, h)) and not selection_click and not asset_drag_active(self.app):
            sidebar_tool = self.app.history_panel.toggle
            if Path(video_path).exists():
                if sidebar_tool == 0:  # 放置
                    self._tooltip_suppressed_index = item.index
                    bpy.ops.bas.import_and_drag_video("EXEC_DEFAULT", True, filepath=video_path,
                                                     origin_json=_history_click_origin(item, video_path))
                elif sidebar_tool == 1:  # 替换
                    if ReplaceVideo.poll(self.app.context):
                        bpy.ops.bas.replace_video("EXEC_DEFAULT", True, filepath=video_path,
                                                  origin_json=_history_click_origin(item, video_path))
                    else:
                        self.app.push_error_message(_T("Please select an object for replacement"))
                elif sidebar_tool == 2:  # 复制(文件剪切板)
                    self.copy_file(video_path)
            else:
                self.app.push_error_message(_T("Video path not found"))

        pmin = imgui.get_item_rect_min()
        pmax = imgui.get_item_rect_max()
        dl = (
            self._card_frame_draw_list
            if self._card_frame_draw_list is not None
            else imgui.get_window_draw_list()
        )
        CustomWidgets.draw_fitted_image(
            dl,
            icon,
            pmin,
            pmax,
            fbw,
            fbh,
            (
                self._card_frame_theme
                if self._card_frame_theme is not None
                else get_theme()
            ).radius.card,
            mode="FILL",
        )
        draw_asset_type_badge(
            dl,
            self.app,
            pmin,
            pmax,
            "video",
            min(aw, h),
            caption_visible=False,
            prepared=self._card_frame_badges.get("video"),
        )
        _history_asset_drag_source(self.app, item, icon, multi_select=selection_click)
        if imgui.is_item_hovered() and self._should_draw_card_tooltip(item.index):
            self._draw_video_tooltip(item, video_path, icon, HoverRect(pmin, pmax))
        self._update_tooltip_suppression(item.index)

    def _draw_card_thumb_icon(self, item: StudioHistoryItem, aw: float, h: float, gen_type) -> None:
        """用类型图标填充缩略图区域。"""
        icon, tex = self._card_frame_icons.get(
            gen_type,
            self._card_frame_icons[GenerationType.AUDIO],
        )
        theme = self._card_frame_theme if self._card_frame_theme is not None else get_theme()
        selection_click = self._card_click_is_selection()
        clicked = CustomWidgets.invisible_button(f"##thumb_{item.index}", (aw, h))
        pmin = imgui.get_item_rect_min()
        pmax = imgui.get_item_rect_max()
        dl = (
            self._card_frame_draw_list
            if self._card_frame_draw_list is not None
            else imgui.get_window_draw_list()
        )
        colors = self._card_frame_colors
        background = colors["surface_hovered"] if imgui.is_item_hovered() else colors["widget_bg"]
        draw_smooth_rect_filled(
            dl, pmin, pmax, background, theme.radius.card, target="controls"
        )
        # 居中绘制图标(不拉伸，保持原始比例)
        icon_size = min(aw, h) * 0.4
        if tex and tex.width > 0 and tex.height > 0:
            aspect = tex.width / tex.height
            iw = icon_size * aspect if aspect >= 1 else icon_size
            ih = icon_size if aspect >= 1 else icon_size / aspect
            cx = (pmin[0] + pmax[0]) * 0.5
            cy = (pmin[1] + pmax[1]) * 0.5
            dl.add_image_rounded(
                icon,
                (cx - iw * 0.5, cy - ih * 0.5),
                (cx + iw * 0.5, cy + ih * 0.5),
                (0, 0),
                (1, 1),
                0xFFFFFFFF,
                4,
            )
        self._draw_card_type_badge(dl, pmin, pmax, gen_type)
        _history_asset_drag_source(self.app, item, icon, multi_select=selection_click)
        if clicked and not selection_click and not asset_drag_active(self.app):
            if gen_type == GenerationType.SPLAT:
                self._use_splat_result(item)
                return
            file_path = ""
            if gen_type == GenerationType.VIDEO:
                file_path = item.get_output_file_video()
            elif gen_type == GenerationType.AUDIO:
                file_path = item.get_output_file_audio()
            elif gen_type == GenerationType.MODEL:
                file_path = item.get_output_file_model()
            elif gen_type == GenerationType.TEXT:
                file_path = item.get_output_file_text()
            if file_path and Path(file_path).exists():
                if self.app.history_panel.toggle == 2:  # 复制(文件剪切板)
                    self.copy_file(file_path)
                else:
                    self._open_file(file_path)

    def _get_card_frame_texture(self, key: str) -> tuple[int, gpu.types.GPUTexture]:
        cached = self._card_frame_textures.get(key)
        if cached is None:
            tex_id = TexturePool.get_preview_tex_id(key) if key else TexturePool.get_tex_id("generation/model")
            cached = (tex_id, TexturePool.get_tex(tex_id))
            self._card_frame_textures[key] = cached
        return cached

    def _draw_seamless_thumb(self, item: StudioHistoryItem, aw: float, h: float, theme: Theme) -> None:
        """A seamless texture card: its material ball; a click applies it to the selected meshes."""
        base = item.seamless_texture
        icon, _tex = self._get_card_frame_texture(item.material_cover() or base)
        selection_click = self._card_click_is_selection()
        if (CustomWidgets.invisible_button(f"##thumb_{item.index}", (aw, h)) and not selection_click
                and not asset_drag_active(self.app)):
            if self.app.history_panel.toggle == 2:  # 复制
                self.copy_image(base)
                self.app.push_success_message(_T("Image copied to clipboard"))
            else:
                apply_seamless_texture(self.app, tuple(bpy.context.selected_objects), base,
                                       stored_label(item.spec.params))
        pmin = imgui.get_item_rect_min()
        pmax = imgui.get_item_rect_max()
        dl = self._card_frame_draw_list if self._card_frame_draw_list is not None else imgui.get_window_draw_list()
        dl.add_rect_filled(pmin, pmax, imgui.get_color_u32(theme.palette.bg_base), theme.radius.card)
        # The ball is square and transparent outside the sphere: fit it, never crop it.
        side = min(aw, h)
        lo = (pmin[0] + (aw - side) * 0.5, pmin[1] + (h - side) * 0.5)
        dl.add_image_rounded(icon, lo, (lo[0] + side, lo[1] + side), (0, 0), (1, 1), 0xFFFFFFFF, theme.radius.card)
        draw_asset_type_badge(dl, self.app, pmin, pmax, "material", side, caption_visible=False,
                              prepared=self._card_frame_badges.get("material"))
        _history_asset_drag_source(self.app, item, icon, multi_select=selection_click)
        if imgui.is_item_hovered() and self._should_draw_card_tooltip(item.index):
            self._draw_image_tooltip(item.material_cover() or base, icon, HoverRect(pmin, pmax), count=1, source=base)
        self._update_tooltip_suppression(item.index)

    def _draw_card_type_badge(self, draw_list, pmin, pmax, gen_type) -> None:
        media_type = "material" if gen_type == _MATERIAL_FILTER else _HISTORY_BADGE_TYPES.get(gen_type)
        if media_type is not None:
            draw_asset_type_badge(
                draw_list,
                self.app,
                pmin,
                pmax,
                media_type,
                min(pmax[0] - pmin[0], pmax[1] - pmin[1]),
                caption_visible=False,
                prepared=self._card_frame_badges.get(media_type),
            )

    def _draw_card_progress_surface(
        self,
        item: StudioHistoryItem,
        aw: float,
        h: float,
        fraction: float | None,
        overlay: str,
        fill_u32: int,
        *,
        active: bool = True,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Keep the card hit area; paint activity on a thin, inset progress rail."""
        self.app.font_manager.push_h1_font(24)
        try:
            imgui.invisible_button(f"##thumb_{item.index}", (aw, h))
            pmin = imgui.get_item_rect_min()
            pmax = imgui.get_item_rect_max()
            font = imgui.get_font()
            font_size = imgui.get_font_size()
            text_key = (overlay, font_size)
            text_size = self._card_overlay_text_sizes.get(text_key)
            if text_size is None:
                text_size = imgui.calc_text_size(overlay)
                if len(self._card_overlay_text_sizes) >= 64:
                    self._card_overlay_text_sizes.clear()
                self._card_overlay_text_sizes[text_key] = text_size
        finally:
            self.app.font_manager.pop_font()

        dl = self._card_frame_draw_list
        style = self._card_frame_style
        colors = self._card_frame_colors
        rounding = style.frame_rounding
        draw_smooth_rect_filled(
            dl,
            pmin,
            pmax,
            colors["widget_bg"],
            rounding,
            target="controls",
        )
        draw_smooth_rect(
            dl, pmin, pmax, colors["progress_border"], rounding, 1.0,
            target="controls",
        )
        if active:
            rail_height = max(3.0, min(5.0, h * 0.025))
            rail_min = (pmin[0] + aw * 0.20, pmin[1] + h * 0.65)
            rail_max = (pmax[0] - aw * 0.20, rail_min[1] + rail_height)
            rail_width = rail_max[0] - rail_min[0]
            draw_smooth_rect_filled(
                dl, rail_min, rail_max, colors["progress_track"],
                rail_height * 0.5, target="controls",
            )
            if fraction is None:
                # A moving segment means busy, never a fabricated percentage.
                segment_width = rail_width * 0.24
                start_x = rail_min[0] + (rail_width - segment_width) * self._card_frame_progress_phase
                signal_min = (start_x, rail_min[1])
                signal_max = (start_x + segment_width, rail_max[1])
            else:
                fraction = max(0.0, min(1.0, float(fraction)))
                signal_min = rail_min
                signal_max = (rail_min[0] + rail_width * fraction, rail_max[1])
            if signal_max[0] > signal_min[0]:
                draw_smooth_rect_filled(
                    dl, signal_min, signal_max, fill_u32,
                    min(rail_height, signal_max[0] - signal_min[0]) * 0.5,
                    target="controls",
                )
        text_x = pmin[0] + ((pmax[0] - pmin[0]) - text_size[0]) * 0.5
        text_y = pmin[1] + h * (0.44 if active else 0.5) - text_size[1] * 0.5
        dl.push_clip_rect(pmin, pmax, True)
        try:
            dl.add_text(font, font_size, (text_x, text_y), colors["progress_text"] if active else fill_u32, overlay)
        finally:
            dl.pop_clip_rect()
        return pmin, pmax

    def _draw_card_thumb_progress(self, item: StudioHistoryItem, aw: float, h: float, progress: float | None) -> None:
        """真实进度显示百分比；未提供进度时显示状态和移动短轨。"""
        over_text = self._card_frame_status_labels["generating"] if progress is None else f"{progress * 100:.1f}%"
        pmin, pmax = self._draw_card_progress_surface(
            item,
            aw,
            h,
            progress,
            over_text,
            self._card_frame_colors["progress_signal"],
        )
        self._draw_card_type_badge(
            self._card_frame_draw_list,
            pmin,
            pmax,
            getattr(item, "history_filter_type", item.generation_type),
        )

    def _draw_card_thumb_status(self, item: StudioHistoryItem, aw: float, h: float, label, color_u32: int) -> None:
        """非进行中的非成功状态：带颜色标签的占位区域。"""
        terminal = item.status in {
            StudioHistoryItem.STATUS_FAILED,
            StudioHistoryItem.STATUS_CANCELLED,
        }
        over_text = label or ""
        pmin, pmax = self._draw_card_progress_surface(
            item,
            aw,
            h,
            None,
            over_text,
            color_u32 if terminal else self._card_frame_colors["progress_signal"],
            active=not terminal,
        )
        self._draw_card_type_badge(
            self._card_frame_draw_list,
            pmin,
            pmax,
            getattr(item, "history_filter_type", item.generation_type),
        )

    def _draw_right_panel_item_popup(self) -> None:
        """通用的历史项右键弹出菜单绘制。"""
        self.app.ui_window = "HISTORY"  # TODO: 临时方法,需要修改
        self._ctx_menu.draw(self.app)

    def _apply_image_sidebar_tool(self, img: str, index: int, *, origin_json: str = "") -> bool:
        """Run the dock's place / replace / copy tool on one image; ``True`` when it started a placement."""
        if not Path(img).exists():
            self.app.push_error_message(_T("Image path not found"))
            return False
        sidebar_tool = self.app.history_panel.toggle
        if sidebar_tool == 0:  # 放置
            self._tooltip_suppressed_index = index
            bpy.ops.bas.import_and_drag_image("EXEC_DEFAULT", True, filepath=img, origin_json=origin_json)
            return True
        if sidebar_tool == 1:  # 替换
            if ReplaceImage.poll(self.app.context):
                bpy.ops.bas.replace_image("EXEC_DEFAULT", True, filepath=img, origin_json=origin_json)
            else:
                self.app.push_error_message(_T("Please select an object for replacement"))
        elif sidebar_tool == 2:  # 复制
            self.copy_image(img)
            self.app.push_success_message(_T("Image copied to clipboard"))
        return False

    def _close_detail_popup(self) -> None:
        self._result_ctx_menu.dismiss()
        imgui.close_current_popup()
        self._detail_item = None
        self._detail_popup_requested = False

    def _resize_detail_popup(self, delta, edges, safe) -> None:
        if self._detail_popup_pos is None or self._detail_popup_size is None:
            return
        min_size = (
            min(_HISTORY_DETAIL_MIN_SIZE[0], max(1.0, safe.width)),
            min(_HISTORY_DETAIL_MIN_SIZE[1], max(1.0, safe.height)),
        )
        x0, y0 = self._detail_popup_pos
        x1 = x0 + self._detail_popup_size[0]
        y1 = y0 + self._detail_popup_size[1]
        if "left" in edges:
            x0 = min(max(x0 + delta[0], safe.x_min), x1 - min_size[0])
        if "right" in edges:
            x1 = max(min(x1 + delta[0], safe.x_max), x0 + min_size[0])
        if "top" in edges:
            y0 = min(max(y0 + delta[1], safe.y_min), y1 - min_size[1])
        if "bottom" in edges:
            y1 = max(min(y1 + delta[1], safe.y_max), y0 + min_size[1])
        self._detail_popup_pos = (x0, y0)
        self._detail_popup_size = (x1 - x0, y1 - y0)

    @staticmethod
    def _detail_generation_label(item: StudioHistoryItem) -> str:
        return {
            GenerationType.IMAGE: "Image",
            GenerationType.VIDEO: "Video",
            GenerationType.MODEL: "Model",
            GenerationType.SPLAT: "Gaussian Splat",
            GenerationType.AUDIO: "Audio",
            GenerationType.TEXT: "Text",
        }.get(item.generation_type, "Unknown")

    @staticmethod
    def _detail_status_label(item: StudioHistoryItem) -> str:
        if item.is_repairing():
            return "Repairing"
        return {
            item.STATUS_PENDING: task_status.QUEUED,
            item.STATUS_PREPARING: "Preparing",
            item.STATUS_RUNNING: task_status.GENERATING,
            item.STATUS_PROCESSING: task_status.GENERATING,
            item.STATUS_SUBMITTED: task_status.GENERATING,
            item.STATUS_SUCCESS: "Success",
            item.STATUS_FAILED: task_status.FAILED,
            item.STATUS_CANCELLED: task_status.CANCELLED,
            item.STATUS_UNKNOWN: "Unknown",
        }.get(item.status, item.status or "Unknown")

    @staticmethod
    def _detail_prompt(item: StudioHistoryItem) -> str:
        return expand_atomic_reference_tokens(
            item.get_prompt(),
            prompt_reference_tokens_from_spec(item.spec),
        )

    @staticmethod
    def _format_detail_time(timestamp: float) -> str:
        if timestamp <= 0:
            return _T("Unavailable")
        return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")

    @staticmethod
    def _format_detail_value(value) -> str:
        if isinstance(value, bool):
            return _T("Yes") if value else _T("No")
        if isinstance(value, float):
            return f"{value:g}"
        return str(value)

    def _detail_params(self, item: StudioHistoryItem) -> list[tuple[str, str]]:
        result: list[tuple[str, str]] = []
        seen_labels: set[str] = set()
        params = item.spec.params
        for key, label in _HISTORY_DETAIL_PARAM_KEYS:
            if key not in params or label in seen_labels:
                continue
            value = params[key]
            if value is None or value == "" or isinstance(value, (dict, list, tuple, set)):
                continue
            result.append((_T(label), self._format_detail_value(value)))
            seen_labels.add(label)
        return result

    @staticmethod
    def _detail_cost(item: StudioHistoryItem) -> tuple[str, str]:
        if item.actual_cost is not None:
            return _T("Actual Cost"), f"{item.actual_cost} {_T('Credits')}"
        estimate = item.estimated_cost
        return _T("Estimated Cost"), _T("Unavailable") if estimate is None else f"{estimate} {_T('Credits')}"

    def _detail_rows(self, item: StudioHistoryItem, *, brief: bool = False) -> list[tuple[str, str]]:
        """Labelled task facts; ``brief`` drops the status and task id the hover title already covers."""
        unavailable = _T("Unavailable")
        rows = [
            (_T("Model"), item.model or item.spec.model_name or unavailable),
            (_T("Generation Channel"), item.spec.channel or unavailable),
            (_T("Created"), self._format_detail_time(item.created_at)),
            (_T("Elapsed"), f"{max(0.0, item.elapsed_time):.1f}s"),
            self._detail_cost(item),
        ]
        if not brief:
            rows.append((_T("Status"), task_state_text(self._detail_status_label(item))))
            rows.append((_T("Task ID"), item.task_id or unavailable))
        if item.is_failed() and item.error_message:
            rows.append((_T("Failure Reason"), item.error_message))
        prompt = self._detail_prompt(item)
        if prompt:
            rows.append((_T("Prompt"), prompt))
        rows.extend(self._detail_params(item))
        return rows

    def _detail_copy_text(self, item: StudioHistoryItem) -> str:
        return "\n".join(f"{label}: {value}" for label, value in self._detail_rows(item))

    def _copy_detail_text(self, value: str, success_message: str) -> None:
        if not value:
            return
        bpy.context.window_manager.clipboard = value
        self.app.push_success_message(_T(success_message))

    @staticmethod
    def _detail_preview_lines(text: str, width: float, max_lines: int) -> list[str]:
        remaining = " ".join(str(text).split())
        lines: list[str] = []
        while remaining and len(lines) < max_lines:
            if imgui.calc_text_size(remaining)[0] <= width:
                lines.append(remaining)
                remaining = ""
                break
            lo, hi = 1, len(remaining)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if imgui.calc_text_size(remaining[:mid])[0] <= width:
                    lo = mid
                else:
                    hi = mid - 1
            split_at = lo
            whitespace = remaining.rfind(" ", 0, lo + 1)
            if whitespace > 0:
                split_at = whitespace
            line = remaining[:split_at].rstrip()
            remaining = remaining[split_at:].lstrip()
            if len(lines) == max_lines - 1 and remaining:
                ellipsis = "..."
                while line and imgui.calc_text_size(line + ellipsis)[0] > width:
                    line = line[:-1].rstrip()
                line = (line + ellipsis) if line else ellipsis
                remaining = ""
            lines.append(line)
        return lines

    def _draw_detail_row(
        self,
        row_id: str,
        label: str,
        value: str,
        *,
        copy_message: str = "",
        hover_hint: str = "",
        tooltip_preferred: str = "LEFT",
        value_color=None,
    ) -> None:
        theme = get_theme()
        row_h = max(32.0, imgui.get_text_line_height() + 14.0)
        pos = imgui.get_cursor_screen_pos()
        width = imgui.get_content_region_avail()[0]
        clicked = CustomWidgets.invisible_button(row_id, (width, row_h)) if copy_message else False
        if not copy_message:
            imgui.dummy((width, row_h))
        hovered = imgui.is_item_hovered()
        dl = imgui.get_window_draw_list()
        if hovered and copy_message:
            draw_smooth_rect_filled(
                dl,
                pos,
                (pos[0] + width, pos[1] + row_h),
                imgui.get_color_u32(theme.palette.surface_hovered),
                theme.radius.control_inner,
                target="surfaces",
            )
        label_w = min(130.0, width * 0.34)
        text_y = pos[1] + (row_h - imgui.get_text_line_height()) * 0.5
        dl.add_text((pos[0] + 10.0, text_y), imgui.get_color_u32(theme.palette.text_muted), _T(label))
        value_min = (pos[0] + label_w, pos[1])
        value_max = (pos[0] + width - 10.0, pos[1] + row_h)
        truncated = draw_ellipsized_text(
            dl,
            value_min,
            value_max,
            value,
            value_color or theme.palette.text,
            align=(0.0, 0.5),
        )
        tooltip_text = _T(hover_hint) if hover_hint else (value if truncated else "")
        if hovered and tooltip_text:
            draw_item_tooltip(
                self.app,
                tooltip_text,
                preferred=tooltip_preferred,
                hover_key=f"history:detail:{row_id}",
                hover_delay_ms=BLENDER_TOOLTIP_DELAY_MS,
            )
        if clicked:
            self._copy_detail_text(value, copy_message)

    def _draw_detail_preview(self, item: StudioHistoryItem, size: tuple[float, float]) -> None:
        images = [path for mime, path in item.outputs if mime.startswith("image/")]
        if item.generation_type == GenerationType.IMAGE and len(images) > 1:
            self._draw_detail_image_results(item, images, size)
            return
        theme = get_theme()
        width, height = size
        pos = imgui.get_cursor_screen_pos()
        imgui.dummy(size)
        dl = imgui.get_window_draw_list()
        draw_smooth_rect_filled(
            dl,
            pos,
            (pos[0] + width, pos[1] + height),
            imgui.get_color_u32(theme.palette.surface),
            theme.radius.card,
            target="surfaces",
        )

        path = item.get_output_file_image()
        if item.generation_type == GenerationType.SPLAT:
            path, _is_input = item.get_splat_cover()
            if path and not managed_file_exists(Path(path)):
                path = ""
        icon = 0
        if item.generation_type == GenerationType.VIDEO:
            video_path = item.get_output_file_video()
            if video_path:
                icon = VideoThumbnailCache.get_tex_id(video_path, TexturePool.get_tex_id("generation/video"))
        elif path:
            icon = TexturePool.get_preview_tex_id(path, max_dimension=2048, priority=-1)

        tex = TexturePool.get_tex(icon) if icon else None
        if tex and tex.width > 0 and tex.height > 0 and (
            item.generation_type != GenerationType.SPLAT or not TexturePool.is_placeholder_tex_id(icon)
        ):
            CustomWidgets.draw_fitted_image(
                dl,
                icon,
                pos,
                (pos[0] + width, pos[1] + height),
                tex.width / max(tex.width, tex.height),
                tex.height / max(tex.width, tex.height),
                theme.radius.card,
                mode="FILL",
            )
            return

        if item.generation_type == GenerationType.TEXT:
            content = item.get_output_text_content()
            if content:
                inner_min = (pos[0] + 14.0, pos[1] + 14.0)
                inner_max = (pos[0] + width - 14.0, pos[1] + height - 14.0)
                line_h = imgui.get_text_line_height()
                max_lines = max(1, int((inner_max[1] - inner_min[1]) / line_h))
                for index, line in enumerate(
                    self._detail_preview_lines(content, inner_max[0] - inner_min[0], max_lines)
                ):
                    dl.add_text(
                        (inner_min[0], inner_min[1] + index * line_h),
                        imgui.get_color_u32(theme.palette.text),
                        line,
                    )
                return

        if item.generation_type == GenerationType.AUDIO:
            audio_path = item.get_output_file_audio()
            if audio_path:
                summary = Path(audio_path).name
                inner_width = max(1.0, width - 28.0)
                lines = self._detail_preview_lines(summary, inner_width, 3)
                line_h = imgui.get_text_line_height()
                text_h = len(lines) * line_h
                for index, line in enumerate(lines):
                    text_w = imgui.calc_text_size(line)[0]
                    dl.add_text(
                        (
                            pos[0] + max(14.0, (width - text_w) * 0.5),
                            pos[1] + (height - text_h) * 0.5 + index * line_h,
                        ),
                        imgui.get_color_u32(theme.palette.text_muted),
                        line,
                    )
                return

        if not item.outputs:
            status = _T(self._detail_status_label(item))
            text_size = imgui.calc_text_size(status)
            dl.add_text(
                (pos[0] + (width - text_size[0]) * 0.5, pos[1] + (height - text_size[1]) * 0.5),
                imgui.get_color_u32(theme.palette.text_muted),
                status,
            )
            return

        icon_name = {
            GenerationType.IMAGE: "generation/image",
            GenerationType.VIDEO: "generation/video",
            GenerationType.MODEL: "generation/model",
            GenerationType.SPLAT: "material_symbols/scatter_plot",
            GenerationType.AUDIO: "material_symbols/graphic_eq",
            GenerationType.TEXT: "generation/text",
        }.get(item.generation_type, "common/status/none")
        icon_size = min(width, height) * 0.28
        icon_min = (pos[0] + (width - icon_size) * 0.5, pos[1] + (height - icon_size) * 0.5)
        dl.add_image(
            TexturePool.get_tex_id(icon_name),
            icon_min,
            (icon_min[0] + icon_size, icon_min[1] + icon_size),
            col=imgui.get_color_u32(theme.palette.text_muted),
        )

    def _draw_detail_image_results(
        self, item: StudioHistoryItem, paths: list[str], size: tuple[float, float],
    ) -> None:
        """Expose every image result using the shared reference/gallery cell."""
        theme = get_theme()
        gap = theme.spacing.item_spacing[0]
        origin = tuple(imgui.get_cursor_screen_pos())
        columns = 2
        rows = (len(paths) + columns - 1) // columns
        width = max(1.0, (size[0] - gap) / columns)
        height = max(1.0, (size[1] - gap * (rows - 1)) / rows)
        for index, path in enumerate(paths):
            imgui.set_cursor_screen_pos((origin[0] + index % columns * (width + gap),
                                         origin[1] + index // columns * (height + gap)))
            icon = TexturePool.get_preview_tex_id(path, max_dimension=2048, priority=-1)
            texture = TexturePool.get_tex(icon)
            aspect = texture.width / max(1, texture.height) if texture is not None else 1.0
            cell = ImageCell(f"##HistoryResult_{item.task_id}_{index}").size(width, height)
            result = cell.tex_aspect(aspect, 1.0).image_rounding(theme.radius.card).render(self.app, icon)
            cell_rect = HoverRect(imgui.get_item_rect_min(), imgui.get_item_rect_max())
            payload = _history_image_result_payload(item, path, index)
            asset_drag_source(self.app, payload, tex_id=icon, source_owner="history:results",
                              source_key=payload.asset_id, selection_on_click=False)
            if result.clicked and not asset_drag_active(self.app):
                if self._apply_image_sidebar_tool(path, item.index, origin_json=_history_click_origin(item, path)):
                    self._close_detail_popup()
                    return
            if imgui.is_item_hovered() and imgui.is_mouse_clicked(imgui.MouseButton.RIGHT):
                self._result_ctx_menu.request_open(HistoryImageResult(item, path, index), anchor=cell_rect)
            if index == 0:
                cover_label = _T("Cover")
                chip_w = imgui.calc_text_size(cover_label)[0] + 12.0
                chip_min = (cell_rect.min[0] + 6.0, cell_rect.min[1] + 6.0)
                draw_chip(imgui.get_window_draw_list(), chip_min, (chip_min[0] + chip_w, chip_min[1] + 22.0),
                          cover_label, theme=theme)
        imgui.set_cursor_screen_pos(origin)
        imgui.dummy(size)
        if asset_drag_active(self.app):
            self._close_detail_popup()
            get_asset_drag(self.app).continue_from_closed_popup()

    def _draw_detail_prompt(self, item: StudioHistoryItem) -> None:
        prompt = self._detail_prompt(item)
        if not prompt:
            return
        theme = get_theme()
        imgui.text(_T("Prompt"))
        line_h = imgui.get_text_line_height()
        box_h = line_h * 3.0 + 20.0
        pos = imgui.get_cursor_screen_pos()
        width = imgui.get_content_region_avail()[0]
        if CustomWidgets.invisible_button("##HistoryDetailPrompt", (width, box_h)):
            self._copy_detail_text(prompt, "Prompt copied to clipboard")
        hovered = imgui.is_item_hovered()
        dl = imgui.get_window_draw_list()
        fill = theme.palette.surface_hovered if hovered else theme.palette.surface
        draw_smooth_rect_filled(
            dl,
            pos,
            (pos[0] + width, pos[1] + box_h),
            imgui.get_color_u32(fill),
            theme.radius.card,
            target="surfaces",
        )
        inner_min = (pos[0] + 10.0, pos[1] + 8.0)
        inner_max = (pos[0] + width - 10.0, pos[1] + 8.0 + line_h * 3.0)
        for index, line in enumerate(
            self._detail_preview_lines(prompt, inner_max[0] - inner_min[0], 3)
        ):
            dl.add_text(
                (inner_min[0], inner_min[1] + index * line_h),
                imgui.get_color_u32(theme.palette.text),
                line,
            )

    def _draw_detail_popup(self) -> None:
        item = self._detail_item
        if item is None:
            return
        if item not in self.history.items:
            self._detail_item = None
            self._detail_popup_requested = False
            return

        opening_this_frame = self._detail_popup_requested
        if opening_this_frame:
            imgui.open_popup(_HISTORY_DETAIL_POPUP_ID, imgui.PopupFlags.NO_REOPEN)
            self._detail_popup_requested = False

        safe = get_viewport_safe_rect(self.app.screen_width, self.app.screen_height, self.app.screen_scale)
        default_size = (min(_HISTORY_DETAIL_SIZE[0], safe.width), min(_HISTORY_DETAIL_SIZE[1], safe.height))
        if self._detail_popup_size is None:
            self._detail_popup_size = default_size
        if opening_this_frame or self._detail_popup_pos is None:
            self._detail_popup_pos = center_pos_in_safe(self._detail_popup_size, safe)
        self._detail_popup_pos, self._detail_popup_size = clamp_size(
            self._detail_popup_pos,
            self._detail_popup_size,
            safe,
            min_size=(
                min(_HISTORY_DETAIL_MIN_SIZE[0], max(1.0, safe.width)),
                min(_HISTORY_DETAIL_MIN_SIZE[1], max(1.0, safe.height)),
            ),
        )
        imgui.set_next_window_pos(self._detail_popup_pos, imgui.Cond.ALWAYS)
        imgui.set_next_window_size(self._detail_popup_size, imgui.Cond.ALWAYS)
        imgui.set_next_window_size_constraints(
            (
                min(_HISTORY_DETAIL_MIN_SIZE[0], max(1.0, safe.width)),
                min(_HISTORY_DETAIL_MIN_SIZE[1], max(1.0, safe.height)),
            ),
            (max(1.0, safe.width), max(1.0, safe.height)),
        )
        flags = (
            imgui.WindowFlags.NO_RESIZE
            | imgui.WindowFlags.NO_COLLAPSE
            | imgui.WindowFlags.NO_TITLE_BAR
            | imgui.WindowFlags.NO_SAVED_SETTINGS
            | imgui.WindowFlags.NO_SCROLLBAR
            | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
        )
        theme = get_theme()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (18.0, 16.0))
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.window)
        imgui.push_style_color(imgui.Col.POPUP_BG, theme.palette.bg_base)
        imgui.push_style_color(imgui.Col.MODAL_WINDOW_DIM_BG, theme.palette.modal_dim)
        opened = imgui.begin_popup_modal(_HISTORY_DETAIL_POPUP_ID, False, flags)[0]
        if opened:
            popup_pos = imgui.get_window_pos()
            popup_size = imgui.get_window_size()
            mouse_pos = imgui.get_mouse_pos()
            result_menu_open = self._result_ctx_menu.is_active()
            clicked_outside = (
                not opening_this_frame
                and not result_menu_open
                and imgui.is_mouse_clicked(imgui.MouseButton.LEFT)
                and not (
                    popup_pos[0] <= mouse_pos[0] <= popup_pos[0] + popup_size[0]
                    and popup_pos[1] <= mouse_pos[1] <= popup_pos[1] + popup_size[1]
                )
            )
            should_close = not result_menu_open and (imgui.is_key_pressed(imgui.Key.KEY_ESCAPE) or (
                not opening_this_frame
                and imgui.is_mouse_clicked(imgui.MouseButton.MIDDLE)
            ) or clicked_outside)
            close_clicked = False
            if should_close:
                self._close_detail_popup()
            else:
                close_clicked = draw_panel_header(
                    self.app.font_manager, self._detail_header_state, "##HistoryDetailHeader",
                    f"#{item.index:03d}  {_T(self._detail_generation_label(item))}",
                    "material_symbols/scatter_plot" if item.generation_type == GenerationType.SPLAT else "generation/image",
                    label=_T(self._detail_status_label(item)),
                    theme=theme,
                ).closed
                if close_clicked:
                    self._close_detail_popup()
                else:
                    body_open = imgui.begin_child("##HistoryDetailBody", (0.0, 0.0), imgui.ChildFlags.NONE)
                    if body_open:
                        if CustomWidgets.button(_T("Copy Generation Info") + "##HistoryDetailCopy"):
                            self._copy_detail_text(self._detail_copy_text(item), "Generation Info Copied!")
                        if item.generation_type == GenerationType.SPLAT and (path := item.get_output_file_splat()):
                            imgui.same_line()
                            if CustomWidgets.button(_T("Export") + "##HistoryDetailExportSplat"):
                                self.export_file(path)
                        available = imgui.get_content_region_avail()[0]
                        two_columns = available >= 620.0
                        preview_w = min(400.0, available * 0.44) if two_columns else available
                        preview_h = min(360.0, preview_w * (1.0 if two_columns else 0.75))
                        self._draw_detail_preview(item, (preview_w, preview_h))
                        if two_columns:
                            imgui.same_line()
                        else:
                            imgui.dummy((0.0, 8.0))
                        core_rows = 7 + int(item.is_failed() and bool(item.error_message))
                        style = imgui.get_style()
                        row_h = max(32.0, imgui.get_text_line_height() + 14.0)
                        # Fit all metadata rows, including their spacing, at
                        # larger text sizes. This borderless child has no padding.
                        core_h = (core_rows * row_h
                                  + (core_rows - 1) * style.item_spacing[1])
                        if two_columns:
                            core_h = max(preview_h, core_h)
                        core_open = imgui.begin_child("##HistoryDetailCore", (0.0, core_h), imgui.ChildFlags.NONE)
                        if core_open:
                            self._draw_detail_row("##DetailModel", "Model", item.model or item.spec.model_name or _T("Unavailable"))
                            self._draw_detail_row("##DetailChannel", "Generation Channel", item.spec.channel or _T("Unavailable"))
                            self._draw_detail_row("##DetailCreated", "Created", self._format_detail_time(item.created_at))
                            self._draw_detail_row("##DetailElapsed", "Elapsed", f"{max(0.0, item.elapsed_time):.1f}s")
                            self._draw_detail_row("##DetailCost", *self._detail_cost(item))
                            self._draw_detail_row("##DetailStatus", "Status", _T(self._detail_status_label(item)))
                            self._draw_detail_row(
                                "##DetailTaskId",
                                "Task ID",
                                item.task_id or _T("Unavailable"),
                                copy_message="Task ID copied to clipboard" if item.task_id else "",
                                hover_hint="Click to copy Task ID" if item.task_id else "",
                                tooltip_preferred="BELOW",
                            )
                            if item.is_failed() and item.error_message:
                                self._draw_detail_row("##DetailError", "Failure Reason", item.error_message, value_color=theme.palette.danger)
                        imgui.end_child()

                        imgui.dummy((0.0, 10.0))
                        from ..spaces.source_ui import draw_source_navigation
                        draw_source_navigation(self.app, getattr(item.spec, "source_locations", ()), "history:" + item.task_id)
                        self._draw_detail_prompt(item)
                        params = self._detail_params(item)
                        if params:
                            imgui.dummy((0.0, 10.0))
                            imgui.text(_T("Main Parameters"))
                            if imgui.begin_table("##HistoryDetailParams", 2, imgui.TableFlags.SIZING_STRETCH_SAME):
                                for label, value in params:
                                    imgui.table_next_column()
                                    imgui.text_colored(theme.palette.text_muted, label)
                                    imgui.same_line()
                                    imgui.text(value)
                                imgui.end_table()
                    imgui.end_child()
            if not should_close and not close_clicked:
                draw_window_resize_handles(
                    "##HistoryDetail",
                    lambda delta, edges: self._resize_detail_popup(delta, edges, safe),
                )
            # Nested inside the modal so its items stay clickable above the modal's dim layer.
            self._result_ctx_menu.draw(self.app)
            imgui.end_popup()
        elif not imgui.is_popup_open(_HISTORY_DETAIL_POPUP_ID):
            self._detail_item = None
        imgui.pop_style_color(2)
        imgui.pop_style_var(2)

    @staticmethod
    def _open_file(file_path: str) -> None:
        """使用系统默认程序打开文件。"""
        path = Path(file_path)
        if not path.exists():
            return
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        elif sys.platform == "win32":
            os.startfile(str(path))
        else:
            subprocess.Popen(["xdg-open", str(path)])

    def _draw_image_tooltip(self, img: str, icon: int, anchor: HoverRect, *, count: int = 1,
                            source: str = "") -> None:
        """绘制图片悬停时的工具提示(文件名、尺寸与预览图)；多结果记录附带图片数。

        ``source`` names the file the title describes when ``img`` only stands in for it, such as a seamless
        texture's material ball standing in for its colour map.
        """
        icon = TexturePool.get_preview_tex_id(img, max_dimension=2048, priority=-1)
        file_name = Path(source or img).stem
        source_size = _file_dimensions(source) if source else TexturePool.get_source_size(icon)
        icon, on_selected = media_hover_frame(self.app.video_preview, img, "image", icon)
        tex = TexturePool.get_tex(icon)
        title = f"{file_name} [{source_size[0]}x{source_size[1]}]" if source_size is not None else file_name
        if count > 1:
            title = f"{title}  {_T('{count} images').format(count=count)}"
        AppHelperDraw.draw_image_preview_tooltip(
            self.app,
            icon,
            title,
            button_id="##HistoryImagePreview",
            shortcut_hint=_T("MMB: Details"),
            anchor=anchor,
            preferred="BELOW",
            hover_key=f"history_image:{img}",
            hover_delay_ms=280.0,
            preview_size=media_preview_size(self.app, tex.width, tex.height, enlargement=3.0),
            large_preview=True,
            on_selected=on_selected,
        )

    def _draw_video_tooltip(
        self,
        item: StudioHistoryItem,
        video_path: str,
        icon: int,
        anchor: HoverRect,
    ) -> None:
        """绘制视频悬停时的工具提示，与 MEDIA_LIST Asset Cell 一致。"""
        parts: list[str] = []
        info = _get_cached_mp4_info(video_path)
        if info:
            if info.width > 0 and info.height > 0:
                parts.append(info.resolution)
            if info.duration > 0:
                parts.append(f"{info.duration:.2f}s")
        file_name = Path(video_path).stem
        title = f"{file_name}{_format_meta_bracket(parts)}"
        icon = self.app.video_preview.get_tex_id(video_path, icon)
        tex = self._get_video_tex(icon)
        if tex is None:
            AppHelperDraw.draw_media_icon_tooltip(
                self.app,
                title,
                icon,
                anchor=anchor,
                hover_key=f"history_video:{video_path}",
                hover_delay_ms=0.0,
                shortcut_hint=_T("MMB: Details"),
                on_selected=lambda: self.app.video_preview.mark_hovered(video_path, muted=True),
            )
            return

        preview_w, preview_h = media_preview_size(self.app, tex.width, tex.height, enlargement=3.0)
        AppHelperDraw.draw_image_preview_tooltip(
            self.app,
            icon,
            title,
            button_id=f"##history_video_preview_{item.index}",
            shortcut_hint=_T("MMB: Details"),
            anchor=anchor,
            preferred="BELOW",
            hover_key=f"history_video:{video_path}",
            hover_delay_ms=280.0,
            preview_size=(preview_w, preview_h),
            large_preview=True,
            on_selected=lambda: self.app.video_preview.mark_hovered(video_path, muted=True),
        )

    def export_item(self, item: StudioHistoryItem) -> None:
        if len(item.get_export_paths()) > 1:
            self.export_items([item])
            return
        file_path = item.get_output_typed_origin_data()
        if not file_path:
            self.app.push_warning_message(_T("No exportable file found"))
            return

        self.export_file(file_path)

    def export_items(self, items: list[StudioHistoryItem]) -> None:
        item_paths = [item.get_export_paths() for item in items]
        export_paths = tuple(Path(path) for paths in item_paths for path in paths)
        unavailable_count = sum(1 for paths in item_paths if not paths)
        if not export_paths:
            self.app.push_warning_message(
                _T("Exported {success} files; {failed} failed").format(success=0, failed=len(items))
            )
            return

        def export_items_callback(directory_path: str) -> None:
            target = Path(directory_path)
            if target.is_file():
                target = target.parent
            exported_count = 0
            failed_count = unavailable_count
            try:
                target.mkdir(parents=True, exist_ok=True)
            except OSError as error:
                logger.error(f"批量导出目录不可用: {target}: {error}")
                failed_count += len(export_paths)
            else:
                for source_path in export_paths:
                    try:
                        _copy_export_without_overwrite(source_path, target)
                        exported_count += 1
                    except OSError as error:
                        failed_count += 1
                        logger.error(f"批量导出失败: {source_path} -> {target}: {error}")
            message = _T("Exported {success} files; {failed} failed").format(
                success=exported_count, failed=failed_count,
            )
            if exported_count and not failed_count:
                self.app.push_success_message(message)
            elif exported_count:
                self.app.push_warning_message(message)
            else:
                self.app.push_error_message(message)
            if exported_count:
                SoundManager.get_instance().play_message("message_outputsuccess")

        callback_id = FileCallbackRegistry.register_callback(export_items_callback)
        if not callback_id:
            self.app.push_error_message(_T("The file picker is busy. Close it and try again."))
            return
        bpy.ops.bas.file_exporter("INVOKE_DEFAULT", callback_id=callback_id, batch_export=True, filename_ext="")

    def remove_item(self, item: StudioHistoryItem):
        self.history.remove(item)

    def copy_image(self, image_path):
        def copy_image_callback(image_path: str):
            image = bpy.data.images.get(image_path)
            should_remove = False

            if not image or image.filepath != image_path:
                image = bpy.data.images.load(image_path)
                should_remove = True

            with bpy.context.temp_override(edit_image=image):
                bpy.ops.image.clipboard_copy()

            if should_remove:
                bpy.data.images.remove(image)

        Timer.put((copy_image_callback, image_path))

    def copy_path(self, file_path: str) -> None:
        bpy.context.window_manager.clipboard = file_path

    def copy_file(self, file_path: str) -> None:
        """以文件形式复制到系统剪切板, 粘贴到聊天软件/文件管理器即为文件本身。"""

        def copy_file_callback(path: str):
            res = bpy.ops.bas.copy_media_file_to_clipboard(file_path=path)
            if "FINISHED" in res:
                self.app.push_success_message(_T("File copied to clipboard"))
            else:
                self.app.push_error_message(_T("Copy to clipboard failed"))

        Timer.put((copy_file_callback, file_path))

    def export_file(self, file_path: str) -> None:
        src = Path(file_path)
        if not src.exists():
            self.app.push_error_message(_T("File not found. Export failed."))
            return
        if not src.is_file():
            self.app.push_error_message(_T("The selected path is not a file. Export failed."))
            return

        def export_file_callback(file_path: str) -> None:
            try:
                copyfile(src, file_path)
            except SameFileError:
                pass
            except OSError:
                logger.exception("Could not export %s", src.name)
                self.app.push_error_message(_T("Failed to export file"))
                return
            print("导出到：", file_path)
            SoundManager.get_instance().play_message("message_outputsuccess")

        callback_id = FileCallbackRegistry.register_callback(export_file_callback)
        if not callback_id:
            self.app.push_error_message(_T("The file picker is busy. Close it and try again."))
            return
        extension = src.suffix
        bpy.ops.bas.file_exporter(
            "INVOKE_DEFAULT",
            callback_id=callback_id,
            filename_ext=extension,
            filter_glob=f"*{extension}" if extension else "",
            filepath=str(src),
        )
