"""Prompt 多行输入框中的原子引用 token、@ 选择弹窗和拖放行为。

原始值保留 ``[#图片N#]`` 标识，输入框仅展示标签。StringDescriptor
仍是通用 string widget；prompt 专属的投影、原子编辑、折行几何、popup、drop target 和
token 重排均留在本模块，factory.py 只负责在 input_text_multiline 前后转发事件。
"""

from __future__ import annotations

import colorsys
import json
import math
import re
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Callable, List, Sequence, Tuple, TYPE_CHECKING

from slimgui import imgui

from ..assets.models import PromptAssetBinding, PromptAssetRef
from ..assets.bindings import (
    atomic_reference_label,
    binding_token_matches_source_kind,
    build_atomic_reference_token,
)
from ..assets.prompt_projection import (
    PromptInlineToken,
    PromptProjection,
    build_prompt_projection,
    layout_prompt_projection,
    move_prompt_token,
    reconcile_display_edit,
)
from ..assets.resolver import AssetResolution, AssetTarget
from ..assets.service import AssetLibraryService
from ..core.asset_list import MediaType
from ..core.image_asset import IMAGE_REF_ALIASES, ImageAssetList, ImageSource, build_image_ref
from ..core.media_asset import MEDIA_REF_LABELS, MediaAsset, MediaAssetList, MediaSource, build_media_ref
from ..core.prompt_wrap import visual_line_ranges
from ..local_references.models import normalize_local_reference
from ..gui.number_shortcuts import pressed_number_shortcut_slot as _pressed_number_shortcut_slot
from ..descriptors.asset_list import (
    hover_preview_allowed,
    prompt_shortcut_modifier,
    reference_display_label,
)
from ..descriptors.render_source_config import (
    draw_render_source_tooltip as draw_virtual_source_tooltip,
)
from ..gui.app.app import App
from ..gui.app.scale import GLOBAL_SCALE
from ..gui.dialog import DialogAction, DialogOverlay, ModalDialog
from ..gui.app.themes import get_theme
from ..gui.paint import draw_ellipsized_text, draw_smooth_rect, draw_smooth_rect_filled
from ..gui.overlay_manager import with_picker_overlay_scope
from ..gui.panel_resize import draw_window_drag_handle, draw_window_resize_handles
from ..gui.header_close import draw_header_close_button
from ..gui.texture import TexturePool
from ..gui.widgets import mouse_hovering_rect
from ..gui.reference_drop_targets import freeze_reference_destination, drop_reference_asset, reference_token
from ..gui.asset_drag_payload import AssetDragPayload
from ..gui.tooltip import (
    HoverRect,
    clear_hover_delay,
    draw_text_tooltip,
    prepare_hover_window,
    request_custom_hover,
    tooltip_window,
)
from ..gui.window_bounds import (
    clamp_pos,
    clamp_size,
    get_viewport_safe_rect,
)
from ...i18n import _T

if TYPE_CHECKING:
    from ..component.asset_picker import AssetPicker
    from ..clients.wrapper import StudioWrapper
    from ..core.image_asset import ImageAsset
    from ...utils.clipboard import ClipboardContent


_PROMPT_REF_LABEL_TO_MEDIA_TYPE: dict[str, MediaType] = {}
for _label in IMAGE_REF_ALIASES:
    _PROMPT_REF_LABEL_TO_MEDIA_TYPE[_label] = MediaType.IMAGE
for _media_type, _labels in MEDIA_REF_LABELS.items():
    for _label in _labels:
        _PROMPT_REF_LABEL_TO_MEDIA_TYPE[_label] = _media_type

_PROMPT_REF_LABEL_PATTERN = "|".join(
    re.escape(label) for label in sorted(_PROMPT_REF_LABEL_TO_MEDIA_TYPE, key=len, reverse=True)
)

_PROMPT_REF_TOOLTIP_MIN_WIDTH = 320.0
_PROMPT_REF_TOOLTIP_PADDING = 12.0
_PROMPT_REF_TOOLTIP_WIDTH_OVERHEAD = 32.0
_PROMPT_PICKER_DEFAULT_WIDTH = 480.0
_PROMPT_PICKER_DEFAULT_HEIGHT = 540.0
# 选择器窗口的基础标志每帧相同; 模块级一次拼好, 仅条件位在逐帧追加。
_PICKER_BASE_WIN_FLAGS = (
    imgui.WindowFlags.NO_COLLAPSE
    | imgui.WindowFlags.NO_TITLE_BAR
    | imgui.WindowFlags.NO_SAVED_SETTINGS
    | imgui.WindowFlags.NO_SCROLLBAR
    | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
    | imgui.WindowFlags.NO_FOCUS_ON_APPEARING
    | imgui.WindowFlags.NO_MOVE
    | imgui.WindowFlags.NO_RESIZE
)


def _prompt_ref_tooltip_layout(
    texture_size: tuple[float, float],
    safe_size: tuple[float, float],
    screen_scale: float,
    line_count: int,
    line_step: float,
    line_height: float,
    content_gap: float,
    *,
    allow_upscale: bool = False,
    upscale_max_edge: float = 96.0,
    upscale_target_edge: float = 240.0,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Return one fixed Tooltip window size and its fitted preview size."""
    safe_w = max(0.0, float(safe_size[0]))
    safe_h = max(0.0, float(safe_size[1]))
    tex_w = max(1.0, float(texture_size[0]) * max(float(screen_scale), 1e-6))
    tex_h = max(1.0, float(texture_size[1]) * max(float(screen_scale), 1e-6))
    vertical_overhead = (
        _PROMPT_REF_TOOLTIP_PADDING * 2.0
        + max(1.0, float(line_height))
        + max(0, int(line_count) - 1) * max(1.0, float(line_step))
        + max(0.0, float(content_gap))
    )
    min_window_w = _PROMPT_REF_TOOLTIP_PADDING * 2.0 + 1.0
    if (
        safe_w < min_window_w
        or safe_h < vertical_overhead + 1.0
    ):
        return None
    max_w = max(
        1.0,
        min(safe_w * 0.7, safe_w - _PROMPT_REF_TOOLTIP_WIDTH_OVERHEAD),
    )
    max_h = max(
        1.0,
        min(safe_h * 0.7, safe_h - vertical_overhead),
    )
    fit_limit = 1.0
    natural_long_edge = max(tex_w, tex_h)
    if allow_upscale and natural_long_edge <= max(1.0, upscale_max_edge):
        fit_limit = max(
            1.0,
            max(1.0, upscale_target_edge) / natural_long_edge,
        )
    fit = min(fit_limit, max_w / tex_w, max_h / tex_h)
    preview_size = (tex_w * fit, tex_h * fit)
    window_size = (
        min(
            safe_w,
            max(
                min(_PROMPT_REF_TOOLTIP_MIN_WIDTH, safe_w),
                preview_size[0] + _PROMPT_REF_TOOLTIP_WIDTH_OVERHEAD,
            ),
        ),
        min(safe_h, preview_size[1] + vertical_overhead),
    )
    return window_size, preview_size


def _draw_prompt_ref_tooltip_line(
    text: str,
    width: float,
    color: tuple[float, float, float, float],
) -> None:
    """Draw one clipped, ellipsized line without changing Tooltip width."""
    line_w = max(1.0, float(width))
    line_h = max(1.0, float(imgui.get_text_line_height()))
    pmin = imgui.get_cursor_screen_pos()
    pmax = (pmin[0] + line_w, pmin[1] + line_h)
    imgui.dummy((line_w, line_h))
    draw_ellipsized_text(
        imgui.get_window_draw_list(),
        pmin,
        pmax,
        str(text),
        color,
    )


def _imgui_visible_text(value: str) -> str:
    return str(value).replace("#", "#\u200b")


PROMPT_AT_IMAGE_REF_RE = re.compile(r"\[(" + _PROMPT_REF_LABEL_PATTERN + r")(\d+)\]")


def _media_type_from_ref_match(match: re.Match) -> MediaType:
    return _PROMPT_REF_LABEL_TO_MEDIA_TYPE.get(match.group(1), MediaType.IMAGE)


def _index_from_ref_match(match: re.Match) -> int:
    return int(match.group(2))


def _build_asset_ref(asset) -> str:
    if isinstance(asset, MediaAsset):
        return build_media_ref(asset)
    return build_image_ref(asset.seq)


def _build_asset_token(asset) -> str:
    return build_atomic_reference_token(_build_asset_ref(asset))


def _asset_display_index(asset) -> int:
    if isinstance(asset, MediaAsset):
        return asset.type_seq
    return asset.seq


def _render_source_icon_key(asset) -> str:
    source_value = str(getattr(getattr(asset, "source_type", None), "value", ""))
    if source_value == "video_frame_range":
        return "media/video_frame_range"
    if source_value == "frame":
        return "media/source_frame"
    return "media/source_camera"


def _resolve_prompt_asset(wrapper: "StudioWrapper", media_type: MediaType, index: int):
    assets = wrapper.get_prompt_asset_list()
    if isinstance(assets, MediaAssetList):
        return assets.by_type_seq(media_type, index)
    if media_type == MediaType.IMAGE:
        return assets.by_seq(index)
    return None


def _resolve_binding_preview_asset(
    wrapper: "StudioWrapper",
    binding: PromptAssetBinding,
):
    """Resolve the first still-live list item owned by a managed binding."""
    try:
        assets = wrapper.get_prompt_asset_list()
    except (AttributeError, RuntimeError):
        return None

    try:
        live_assets = tuple(assets)
    except TypeError:
        live_assets = tuple(getattr(assets, "items", ()) or ())
    live_by_id = {
        str(asset_id): asset
        for asset in live_assets
        if (asset_id := getattr(asset, "id", ""))
    }

    for ref in getattr(binding, "refs", ()):
        list_asset_id = str(getattr(ref, "list_asset_id", "") or "")
        if list_asset_id:
            asset = live_by_id.get(list_asset_id)
            if asset is not None:
                return asset
            # Stable IDs prevent a recycled sequence from previewing another item.
            continue

        media_type = getattr(ref, "media_type", MediaType.IMAGE)
        type_seq = int(getattr(ref, "type_seq", 0) or 0)
        by_type_seq = getattr(assets, "by_type_seq", None)
        if type_seq > 0 and callable(by_type_seq):
            asset = by_type_seq(media_type, type_seq)
            if asset is not None:
                return asset

        media_value = getattr(media_type, "value", media_type)
        image_value = getattr(MediaType.IMAGE, "value", MediaType.IMAGE)
        seq = int(getattr(ref, "seq", 0) or 0)
        by_seq = getattr(assets, "by_seq", None)
        if media_value == image_value and seq > 0 and callable(by_seq):
            asset = by_seq(seq)
            if asset is not None:
                return asset
    return None

_GOLDEN_ANGLE_DEG = 137.50776405003785
_PALETTE_MEDIA_OFFSETS = {
    MediaType.IMAGE: 0,
    MediaType.AUDIO: 997,
    MediaType.VIDEO: 1999,
}


@lru_cache(maxsize=256)
def _seq_palette_rgb(seq: int) -> Tuple[float, float, float]:
    """按 seq 用黄金角分散色相，相邻 seq 的色相相差最大；HSV→RGB，缓存避免重复 hsv_to_rgb。"""
    h = ((seq * _GOLDEN_ANGLE_DEG) % 360.0) / 360.0
    return colorsys.hsv_to_rgb(h, 0.58, 0.98)


def _ref_palette_rgb(media_type: MediaType, index: int) -> Tuple[float, float, float]:
    return _seq_palette_rgb(index + _PALETTE_MEDIA_OFFSETS.get(media_type, 0))


# ---------------------------------------------------------------------------
# 输入来源与 UTF-8 偏移
# ---------------------------------------------------------------------------


def _is_paste_shortcut_active() -> bool:
    io = imgui.get_io()
    is_key_down = getattr(imgui, "is_key_down", None)
    if is_key_down is None:
        return False
    key_v = getattr(imgui.Key, "KEY_V", None)
    key_insert = getattr(imgui.Key, "KEY_INSERT", None)
    command_paste = (
        (getattr(io, "key_ctrl", False) or getattr(io, "key_super", False))
        and key_v is not None
        and is_key_down(key_v)
    )
    shift_insert = (
        getattr(io, "key_shift", False)
        and key_insert is not None
        and is_key_down(key_insert)
    )
    return bool(command_paste or shift_insert)


def paste_shortcut_active() -> bool:
    """Whether Ctrl/Cmd+V or Shift+Insert is held this frame."""
    return _is_paste_shortcut_active()


def _char_index_from_utf8_byte(s: str, byte_offset: int) -> int:
    raw = s.encode("utf-8")
    off = max(0, min(byte_offset, len(raw)))
    return len(raw[:off].decode("utf-8", errors="ignore"))


def _utf8_byte_at_char_index(s: str, char_index: int) -> int:
    index = max(0, min(char_index, len(s)))
    return len(s[:index].encode("utf-8"))


def _contiguous_text_edit(
    before: str,
    after: str,
    after_cursor: int | None = None,
) -> tuple[int, int, str]:
    """Return the single middle replacement that transforms before into after."""
    if after_cursor is not None:
        cursor = max(0, min(after_cursor, len(after)))
        suffix = len(after) - cursor
        if suffix <= len(before) and (
            suffix == 0 or before[len(before) - suffix :] == after[cursor:]
        ):
            before_end = len(before) - suffix
            prefix = 0
            prefix_limit = min(before_end, cursor)
            while prefix < prefix_limit and before[prefix] == after[prefix]:
                prefix += 1
            return prefix, before_end, after[prefix:cursor]

    prefix = 0
    prefix_limit = min(len(before), len(after))
    while prefix < prefix_limit and before[prefix] == after[prefix]:
        prefix += 1
    suffix = 0
    suffix_limit = min(len(before), len(after)) - prefix
    while (
        suffix < suffix_limit
        and before[len(before) - 1 - suffix] == after[len(after) - 1 - suffix]
    ):
        suffix += 1
    before_end = len(before) - suffix
    after_end = len(after) - suffix
    return prefix, before_end, after[prefix:after_end]


def _merge_programmatic_and_live_edit(
    base_raw: str,
    programmatic_raw: str,
    live_raw: str,
    live_cursor_raw: int,
) -> tuple[str, int]:
    """Apply an edit made in the stale native buffer to the new prompt value."""
    program_start, program_end, program_inserted = _contiguous_text_edit(
        base_raw,
        programmatic_raw,
    )
    live_start, live_end, live_inserted = _contiguous_text_edit(
        base_raw,
        live_raw,
        live_cursor_raw,
    )
    delta = len(program_inserted) - (program_end - program_start)

    if live_start >= program_end:
        target_start = live_start + delta
        target_end = live_end + delta
    elif live_end <= program_start:
        target_start = live_start
        target_end = live_end
    else:
        # The stale edit touched text replaced by the programmatic token. Keep
        # the token authoritative and place newly typed text immediately after it.
        target_start = program_start + len(program_inserted)
        target_end = target_start

    target_start = max(0, min(target_start, len(programmatic_raw)))
    target_end = max(target_start, min(target_end, len(programmatic_raw)))
    merged = (
        programmatic_raw[:target_start]
        + live_inserted
        + programmatic_raw[target_end:]
    )
    cursor_in_insert = max(
        0,
        min(live_cursor_raw - live_start, len(live_inserted)),
    )
    return merged, target_start + cursor_in_insert


def _input_word_wrap_width(
    input_width: float,
    frame_padding_x: float,
    scrollbar_size: float,
) -> float:
    """Keep explicit rows inside both input paddings and the scrollbar gutter."""
    return max(1.0, input_width - 2 * frame_padding_x - scrollbar_size)


# ---------------------------------------------------------------------------
# 折行 / 几何：core.prompt_wrap 精确移植捆绑 ImGui 1.92.4 的 WORD_WRAP 行模型
# （ImFontCalcWordWrapPositionEx + InputTextLineIndexBuild，WrapKeepBlanks）
# ---------------------------------------------------------------------------


def _measure_text_width(value: str) -> float:
    return imgui.calc_text_size(value, False, -1.0)[0]


def _iter_visual_line_ranges(text: str, wrap_w: float) -> List[Tuple[int, int]]:
    if not text:
        return []
    return visual_line_ranges(text, wrap_w, _measure_text_width)


def _screen_rects_for_span(
    text: str,
    line_ranges: Sequence[Tuple[int, int]],
    ts: int,
    te: int,
    inner_min: Tuple[float, float],
    line_h: float,
) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    rects: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    for line_idx, (ls, le) in enumerate(line_ranges):
        if te <= ls or ts >= le:
            continue
        sub_line = text[ls:le]
        lo = max(0, ts - ls)
        hi = max(0, min(len(sub_line), te - ls))
        if lo >= hi:
            continue
        # Soft wrapping can leave a token fragment with boundary whitespace.
        # Trim it before computing the shared draw/hit rectangle.
        fragment = sub_line[lo:hi]
        trimmed_fragment = fragment.strip()
        if not trimmed_fragment:
            continue
        left_trimmed = len(fragment) - len(fragment.lstrip())
        lo += left_trimmed
        hi = lo + len(trimmed_fragment)
        # WrapKeepBlanks retains leading wrap whitespace in the text layout, so
        # it offsets the visible fragment without receiving a rectangle itself.
        w0, _ = imgui.calc_text_size(sub_line[:lo], False, -1.0)
        # Measure the complete visible prefix for the right edge.  Summing the
        # prefix and fragment widths can disagree with the renderer when glyph
        # kerning is applied across their boundary.
        w1, _ = imgui.calc_text_size(sub_line[:hi], False, -1.0)
        x0 = inner_min[0] + w0
        x1 = inner_min[0] + w1
        y0 = inner_min[1] + line_idx * line_h
        y1 = y0 + line_h
        pad_y = max(0.0, (line_h - imgui.get_font_size()) * 0.5)
        rects.append(((x0, y0 + pad_y * 0.35), (x1, y1 - pad_y * 0.35)))
    return rects


def _snap_insert_index_to_token_boundary(
    text: str,
    ins: int,
    token_spans: Tuple[Tuple[int, int], ...] | None = None,
) -> int:
    """Snap an insertion point away from the interior of an inline token."""
    spans = token_spans
    if spans is None:
        spans = tuple((match.start(), match.end()) for match in PROMPT_AT_IMAGE_REF_RE.finditer(text))
    for a, b in spans:
        if a < ins < b:
            return a if (ins - a) * 2 <= (b - a) else b
    return ins


def _char_index_from_prompt_pointer(
    text: str,
    line_ranges: Sequence[Tuple[int, int]],
    inner_min: Tuple[float, float],
    line_h: float,
    inner_max_x: float,
    mx: float,
    my: float,
    token_spans: Tuple[Tuple[int, int], ...] | None = None,
) -> int:
    """将屏幕坐标映射到插入用的 Python 字符下标 [0, len(text)]，并吸附避开任何已存在 token 的内部。"""
    if not text:
        return 0
    if not line_ranges:
        return len(text)
    ny = my - inner_min[1]
    line_idx = int(ny / line_h)
    line_idx = max(0, min(line_idx, len(line_ranges) - 1))
    ls, le = line_ranges[line_idx]
    sub = text[ls:le]
    nx = mx - inner_min[0]
    nx = max(0.0, min(nx, inner_max_x - inner_min[0]))
    lo, hi = 0, len(sub)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        w, _h = imgui.calc_text_size(sub[:mid], False, -1.0)
        if w <= nx:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return _snap_insert_index_to_token_boundary(text, ls + best, token_spans)


def _screen_caret_bar_for_insert_index(
    text: str,
    line_ranges: Sequence[Tuple[int, int]],
    inner_min: Tuple[float, float],
    line_h: float,
    inner_max_x: float,
    ins: int,
) -> Tuple[float, float, float]:
    """插入下标 ins 处的竖线 (cx, y0, y1) 屏幕坐标，与 _char_index_from_prompt_pointer 同一套折行几何。"""
    ins = max(0, min(ins, len(text)))
    pad_y = max(0.0, (line_h - imgui.get_font_size()) * 0.5)
    aj = pad_y * 0.35

    def y_bounds(li: int) -> Tuple[float, float]:
        return inner_min[1] + li * line_h + aj, inner_min[1] + (li + 1) * line_h - aj

    cx_fallback = inner_min[0]
    fb_y0, fb_y1 = y_bounds(0)

    for line_idx, (ls, le) in enumerate(line_ranges):
        sub = text[ls:le]
        y0, y1 = y_bounds(line_idx)
        row_len = len(sub)
        if ins > le:
            w_full, _ = imgui.calc_text_size(sub, False, -1.0)
            cx_fallback = inner_min[0] + min(w_full, inner_max_x - inner_min[0])
            fb_y0, fb_y1 = y0, y1
            continue
        if ins < ls:
            continue
        off = max(0, min(ins - ls, row_len))
        w, _ = imgui.calc_text_size(sub[:off], False, -1.0)
        cx = inner_min[0] + min(max(w, 0.0), inner_max_x - inner_min[0])
        return cx, y0, y1

    return cx_fallback, fb_y0, fb_y1


@dataclass(frozen=True)
class PromptFrameLayout:
    """Shared geometry for one submitted prompt display buffer in one UI frame."""

    projection: PromptProjection
    input_min: Tuple[float, float]
    input_max: Tuple[float, float]
    wrap_width: float
    scroll_y: float
    text_min: Tuple[float, float]
    inner_max_x: float
    line_height: float
    line_ranges: tuple[Tuple[int, int], ...]
    token_spans: tuple[Tuple[int, int], ...]


def reference_token_rgb(
    token: PromptInlineToken, fallback: Sequence[float]
) -> Tuple[float, float, float]:
    """Chip color of a prompt token: the reference palette, else ``fallback``."""
    canonical = token.canonical_text if token.kind == "reference" else ""
    return reference_canonical_rgb(canonical, fallback)


def reference_canonical_rgb(canonical: str, fallback: Sequence[float]) -> Tuple[float, float, float]:
    """Palette color of a canonical reference such as ``[图片1]``, else ``fallback``."""
    match = PROMPT_AT_IMAGE_REF_RE.fullmatch(canonical)
    if match is None:
        return (fallback[0], fallback[1], fallback[2])
    return _ref_palette_rgb(_media_type_from_ref_match(match), _index_from_ref_match(match))


def token_screen_rects(
    layout: PromptFrameLayout, token: PromptInlineToken
) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Screen rectangles of a token's label, one per wrapped visual line."""
    return _screen_rects_for_span(
        layout.projection.display_text,
        layout.line_ranges,
        token.label_start,
        token.label_end,
        layout.text_min,
        layout.line_height,
    )


@dataclass(frozen=True)
class PromptPickerSelection:
    """A picker result that is committed only after its window has ended."""

    library_source: tuple[str, str] = ("", "")
    payload: AssetDragPayload | None = None
    # 弹窗顶部"当前参考"中选中的参考 (ImageAsset / MediaAsset)
    list_asset: object | None = None

    @classmethod
    def from_list_asset(cls, asset) -> "PromptPickerSelection":
        return cls(list_asset=asset)

    @classmethod
    def from_library_source(
        cls,
        source_kind: str,
        source_id: str,
    ) -> "PromptPickerSelection":
        return cls(library_source=(source_kind, source_id))


@dataclass(frozen=True)
class PromptLibraryConfirmation:
    source_kind: str
    source_id: str
    messages: tuple[str, ...]
    close_picker: bool


class PromptPickerMode(Enum):
    CLOSED = "closed"
    TRANSIENT = "transient"
    PINNED = "pinned"


class PromptPickerIntent(Enum):
    NONE = "none"
    PIN = "pin"
    UNPIN = "unpin"


# ---------------------------------------------------------------------------
# PromptTokenOverlay：单个 prompt 输入框的 token 行为聚合
# ---------------------------------------------------------------------------


class PromptTokenOverlay:
    """挂在 PromptDescriptor 上的伴生对象。

    生命周期 = 单个 prompt widget；持有一帧到下一帧之间需要保留的状态：
      - scroll_y：input_text_multiline 之后以同名 begin_child 追加进其内部子窗口、
        用公共 API 直接读取的当帧滚动值；采样失败时保留上一帧值仅用于绘制，
        交互（点击接管/拖放落点）在该帧关闭
      - wrap_w：由输入框提交前的实际矩形固定，整帧共享
      - pending_open / insert_raw_index：CharFilter 触发 '@' 后等到 input_text 返回再打开 popup
      - drag_src / drag_from：token 拖拽重排状态
      - layout_cache：最近一次 input rect，仅用于 pinned picker 的外部点击判定
      - refocus_prompt_after_pick：弹窗插入关闭后等待精确回焦确认
      - pending_cursor_raw：插入 token 后下一帧恢复的原始 prompt 字符位置
    """

    def __init__(self, descriptor) -> None:
        self._desc = descriptor
        self._compatibility_dialog = ModalDialog(self.compatibility_popup_id, "##PromptCompatibilityHeader")
        self._scroll_y: float = 0.0
        self._scroll_sample_ok: bool = False
        self._wrap_w: float | None = None
        self._wrap_w_frame: int = -1
        self._pending_open: bool = False
        self._pending_trigger_raw_index: int | None = None
        self._pending_picker_open_raw_index: int | None = None
        self._insert_raw_index: int | None = None
        self._popup_selected_index: int = 0
        self._popup_item_count: int = 0
        self._drag_src: Tuple[int, int] | None = None
        self._drag_from: Tuple[float, float] = (0.0, 0.0)
        self._layout_cache: Tuple[Tuple[float, float], Tuple[float, float]] | None = None
        # 当前参考 / 资产库 两块的分隔比例 (与 AGENT模式同一套分隔条)
        from ..gui.mention_picker import PickerFrame

        self._picker_split = PickerFrame(split=0.3)
        self._asset_picker: AssetPicker | None = None
        self._picker_valid: Callable[[], bool] = lambda: False
        self._picker_app = None
        # @ 触发位置的屏幕锚点 (x, 行顶, 行底), 弹窗默认在其下方展开
        self._trigger_anchor: Tuple[float, float, float] | None = None
        self._picker_layout_cache: Tuple[Tuple[float, float], Tuple[float, float]] | None = None
        self._compatibility_layout_cache: Tuple[Tuple[float, float], Tuple[float, float]] | None = None
        self._refocus_prompt_after_pick: bool = False
        self._pending_cursor_raw: int | None = None
        # A raw range to select with the next pending caret (the right-click menu's Select all).
        self._pending_selection_raw: tuple[int, int] | None = None
        self._callback_raw_value: str | None = None
        self._submitted_projection: PromptProjection | None = None
        self._rendered_projection: PromptProjection | None = None
        self._input_cursor_char: int | None = None
        self._input_cursor_raw: int | None = None
        self._input_selection_chars: tuple[int, int] | None = None
        self._reset_after_atomic_edit: bool = False
        self._pending_library_selection: PromptLibraryConfirmation | None = None
        self._picker_mode = PromptPickerMode.CLOSED
        self._transient_picker_pos: tuple[float, float] | None = None
        self._transient_picker_size: tuple[float, float] | None = None
        self._pinned_picker_pos: tuple[float, float] | None = None
        self._pinned_picker_size: tuple[float, float] | None = None
        self._place_pinned_picker_once: bool = False
        self._resize_pinned_picker_once: bool = False
        self._close_transient_picker_requested: bool = False
        self._input_item_id: int = 0
        self._input_active: bool = False
        self._input_session_cancelled_frame: int = -1
        self._input_refocus_handoff: bool = False
        self._pending_active_buffer_sync: bool = False
        self._pending_active_buffer_cursor_char: int | None = None
        self._pending_active_buffer_edit_range: tuple[int, int] | None = None
        self._prompt_activation_queued: bool = False
        self._reference_display_labels: dict[str, str] = {}
        self._valid_reference_tokens: set[str] | None = None
        self._projection_cache: list[tuple[tuple, PromptProjection]] = []
        self._edit_history: list[tuple[str, int]] = []
        self._edit_history_index = -1
        self._edit_history_scope: tuple[int, str] | None = None

    @property
    def popup_id(self) -> str:
        return f"##PromptPickImage_{id(self):x}"

    @property
    def compatibility_popup_id(self) -> str:
        return f"##PromptAssetCompatibility_{id(self):x}"

    @property
    def _picker_pinned(self) -> bool:
        return self._picker_mode is PromptPickerMode.PINNED

    @_picker_pinned.setter
    def _picker_pinned(self, value: bool) -> None:
        if value:
            self._picker_mode = PromptPickerMode.PINNED
        elif self._picker_mode is PromptPickerMode.PINNED:
            self._picker_mode = PromptPickerMode.CLOSED

    @property
    def _transient_picker_open(self) -> bool:
        return self._picker_mode is PromptPickerMode.TRANSIENT

    @_transient_picker_open.setter
    def _transient_picker_open(self, value: bool) -> None:
        if value and self._picker_mode is not PromptPickerMode.PINNED:
            self._picker_mode = PromptPickerMode.TRANSIENT
        elif not value and self._picker_mode is PromptPickerMode.TRANSIENT:
            self._picker_mode = PromptPickerMode.CLOSED

    def cancel_input_session(self, *, keep_pinned: bool = True) -> None:
        """End prompt editing while optionally preserving its pinned picker."""
        keep_pinned = bool(keep_pinned and self._picker_pinned)
        pinned_picker_pos = self._pinned_picker_pos
        pinned_picker_size = getattr(self, "_pinned_picker_size", None)
        pinned_picker_layout = self._picker_layout_cache
        pinned_insert_raw_index = self._insert_raw_index
        pinned_cursor_char = self._input_cursor_char
        pinned_cursor_raw = self._input_cursor_raw
        pinned_selection_chars = self._input_selection_chars
        pinned_pending_cursor_raw = self._pending_cursor_raw
        pinned_library_selection = self._pending_library_selection
        close_transient_picker = bool(
            self._close_transient_picker_requested
            or (self._transient_picker_open and not self._picker_pinned)
        )
        get_frame_count = getattr(imgui, "get_frame_count", None)
        try:
            self._input_session_cancelled_frame = int(get_frame_count())
        except (RuntimeError, TypeError, ValueError):
            self._input_session_cancelled_frame = -1
        get_active_id = getattr(imgui, "get_active_id", None)
        clear_active_id = getattr(imgui, "clear_active_id", None)
        active_id = 0
        if self._input_item_id and callable(get_active_id):
            try:
                active_id = get_active_id()
            except (RuntimeError, TypeError, ValueError):
                active_id = 0
        if (
            self._input_item_id
            and active_id == self._input_item_id
            and callable(clear_active_id)
        ):
            try:
                clear_active_id()
            except (RuntimeError, TypeError, ValueError):
                pass

        self._pending_open = False
        self._pending_trigger_raw_index = None
        self._pending_picker_open_raw_index = None
        self._insert_raw_index = (
            pinned_insert_raw_index if keep_pinned else None
        )
        self._popup_selected_index = 0
        self._popup_item_count = 0
        self._drag_src = None
        self._drag_from = (0.0, 0.0)
        self._layout_cache = None
        self._picker_layout_cache = (
            pinned_picker_layout if keep_pinned else None
        )
        self._compatibility_layout_cache = None
        self._refocus_prompt_after_pick = False
        self._pending_cursor_raw = (
            (
                pinned_pending_cursor_raw
                if pinned_pending_cursor_raw is not None
                else pinned_cursor_raw
            )
            if keep_pinned
            else None
        )
        self._callback_raw_value = None
        self._submitted_projection = None
        self._rendered_projection = None
        self._input_cursor_char = pinned_cursor_char if keep_pinned else None
        self._input_cursor_raw = pinned_cursor_raw if keep_pinned else None
        self._input_selection_chars = (
            pinned_selection_chars if keep_pinned else None
        )
        self._reset_after_atomic_edit = False
        self._pending_library_selection = (
            pinned_library_selection if keep_pinned else None
        )
        self._picker_mode = (
            PromptPickerMode.PINNED if keep_pinned else PromptPickerMode.CLOSED
        )
        if not keep_pinned:
            self._transient_picker_open = False
        self._pinned_picker_pos = pinned_picker_pos if keep_pinned else None
        self._pinned_picker_size = pinned_picker_size if keep_pinned else None
        if not keep_pinned:
            self._transient_picker_pos = None
            self._transient_picker_size = None
            self._place_pinned_picker_once = False
            self._resize_pinned_picker_once = False
        self._close_transient_picker_requested = close_transient_picker
        self._input_item_id = 0
        self._input_active = False
        self._input_refocus_handoff = False
        self._pending_active_buffer_sync = False
        self._pending_active_buffer_cursor_char = None
        self._pending_active_buffer_edit_range = None
        self._prompt_activation_queued = False
        self._scroll_sample_ok = False
        self._wrap_w = None
        self._wrap_w_frame = -1

    def input_session_cancelled_this_frame(self) -> bool:
        get_frame_count = getattr(imgui, "get_frame_count", None)
        if self._input_session_cancelled_frame < 0 or not callable(get_frame_count):
            return False
        try:
            return int(get_frame_count()) == self._input_session_cancelled_frame
        except (RuntimeError, TypeError, ValueError):
            return False

    def sync_prompt_popup_state(self) -> bool:
        """Synchronize the transient picker from its explicit local state."""
        return self._transient_picker_open

    def prompt_popup_is_open(self) -> bool:
        """Return the cached transient-picker ownership for any popup level."""
        return not self._picker_pinned and self._transient_picker_open

    def prompt_popup_owns_navigation_key(self) -> bool:
        """Keep picker navigation out of the still-focused prompt buffer."""
        if not self.prompt_popup_is_open():
            return False
        if self._asset_picker is not None:
            return bool(imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False)
                        or imgui.is_key_pressed(imgui.Key.KEY_ENTER, repeat=False)
                        or imgui.is_key_pressed(imgui.Key.KEY_KEYPAD_ENTER, repeat=False))
        return bool(
            imgui.is_key_pressed(imgui.Key.KEY_UP_ARROW, repeat=True)
            or imgui.is_key_pressed(imgui.Key.KEY_DOWN_ARROW, repeat=True)
            or imgui.is_key_pressed(imgui.Key.KEY_LEFT_ARROW, repeat=True)
            or imgui.is_key_pressed(imgui.Key.KEY_RIGHT_ARROW, repeat=True)
            or imgui.is_key_pressed(imgui.Key.KEY_ENTER, repeat=False)
            or imgui.is_key_pressed(imgui.Key.KEY_KEYPAD_ENTER, repeat=False)
        )

    # ---- 几何 -------------------------------------------------------------

    @staticmethod
    def overlay_line_step() -> float:
        """InputTextLineIndexGetPosOffset 用 g.FontSize 步进，高亮/命中与之一致。"""
        return imgui.get_font_size()

    @staticmethod
    def _inner_text_min_screen(inp_rmin: Tuple[float, float], scroll_y: float) -> Tuple[float, float]:
        fp = imgui.get_style().frame_padding
        return (inp_rmin[0] + fp[0], inp_rmin[1] + fp[1] - scroll_y)

    def resolve_wrap_w(self, inp_rmin: Tuple[float, float], inp_rmax: Tuple[float, float]) -> float:
        """Resolve one wrap width and keep every prompt layer on it for this frame."""
        if self._wrap_w is not None and self._wrap_w_frame == imgui.get_frame_count():
            return self._wrap_w
        style = imgui.get_style()
        self._wrap_w = _input_word_wrap_width(
            inp_rmax[0] - inp_rmin[0],
            style.frame_padding[0],
            style.scrollbar_size,
        )
        self._wrap_w_frame = imgui.get_frame_count()
        return self._wrap_w

    def resolve_input_rect(
        self, child_height: float
    ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """用当前帧布局估算 input rect，供 input 前的 token 命中。"""
        rmin = imgui.get_cursor_screen_pos()
        w = max(4.0, imgui.get_content_region_avail()[0] - 1.0)
        return rmin, (rmin[0] + w, rmin[1] + child_height)

    def remember_layout(
        self,
        inp_rmin: Tuple[float, float],
        inp_rmax: Tuple[float, float],
    ) -> None:
        self._layout_cache = (inp_rmin, inp_rmax)

    def _point_in_layout(
        self,
        position: tuple[float, float],
        layout: Tuple[Tuple[float, float], Tuple[float, float]] | None,
    ) -> bool:
        if layout is None:
            return False
        (x1, y1), (x2, y2) = layout
        x, y = position
        return x1 <= x <= x2 and y1 <= y <= y2

    def remember_picker_layout(self) -> None:
        position = tuple(imgui.get_window_pos())
        size = tuple(imgui.get_window_size())
        self._picker_layout_cache = (
            position,
            (position[0] + size[0], position[1] + size[1]),
        )

    def input_session_hit_test(self, position: tuple[float, float]) -> bool:
        """Test current prompt/picker geometry without claiming a gesture."""
        if self._point_in_layout(position, self._layout_cache):
            return True
        if self._picker_pinned or self.prompt_popup_is_open():
            if self._point_in_layout(position, self._picker_layout_cache):
                return True
        if self._pending_library_selection is not None:
            return self._point_in_layout(position, self._compatibility_layout_cache)
        return False

    def remember_trigger_anchor(self, layout: "PromptFrameLayout") -> None:
        """记录 @ 所在位置的屏幕坐标, 弹窗以此为锚点 (与 AGENT模式一致)。"""
        raw_index = self._insert_raw_index
        if raw_index is None:
            raw_index = self._pending_picker_open_raw_index
        if raw_index is None:
            raw_index = self._input_cursor_raw
        if raw_index is None or not layout.line_ranges:
            return
        text = layout.projection.display_text
        display = layout.projection.raw_to_display(raw_index, "left")
        cx, cy0, cy1 = _screen_caret_bar_for_insert_index(
            text, layout.line_ranges, layout.text_min, layout.line_height, layout.inner_max_x,
            max(0, min(display, len(text))),
        )
        self._trigger_anchor = (cx, cy0, cy1)

    def build_frame_layout(
        self,
        projection: PromptProjection,
        inp_rmin: Tuple[float, float],
        inp_rmax: Tuple[float, float],
        scroll_y: float | None = None,
    ) -> PromptFrameLayout:
        wrap_width = self.resolve_wrap_w(inp_rmin, inp_rmax)
        style = imgui.get_style()
        if scroll_y is None:
            scroll_y = self._scroll_y
        return PromptFrameLayout(
            projection=projection,
            input_min=inp_rmin,
            input_max=inp_rmax,
            wrap_width=wrap_width,
            scroll_y=scroll_y,
            text_min=self._inner_text_min_screen(inp_rmin, scroll_y),
            inner_max_x=inp_rmax[0] - style.frame_padding[0],
            line_height=self.overlay_line_step(),
            line_ranges=projection.display_lines(),
            token_spans=tuple((token.display_start, token.display_end) for token in projection.tokens),
        )

    def take_pending_prompt_focus(self) -> bool:
        """Use positional focus only when exact item activation is unavailable."""
        if not self._refocus_prompt_after_pick:
            return False
        # A deliberate picker control press may temporarily own ActiveId.
        # Keep that handoff pending until the picker has actually closed.
        if self.prompt_popup_is_open():
            return False
        get_active_id = getattr(imgui, "get_active_id", None)
        if callable(get_active_id):
            active_id = get_active_id()
            if (
                active_id
                and active_id != self._input_item_id
                and not self._prompt_activation_queued
            ):
                self._refocus_prompt_after_pick = False
                self._input_refocus_handoff = False
                self._input_active = False
                return False
        return not self._prompt_activation_queued

    def _prompt_input_owns_active_id(self) -> bool:
        get_active_id = getattr(imgui, "get_active_id", None)
        if self._input_item_id and callable(get_active_id):
            return get_active_id() == self._input_item_id
        return self._input_active

    def refresh_reference_display_labels(self, assets) -> None:
        labels: dict[str, str] = {}
        valid_tokens: set[str] = set()
        for asset in assets:
            canonical_reference = _build_asset_ref(asset)
            token = build_atomic_reference_token(canonical_reference)
            valid_tokens.add(token)
            # Render sources show their semantic name, other references their
            # marker in the interface language; library names come from bindings.
            labels[token] = reference_display_label(
                None,
                canonical_reference,
                asset=asset,
                translate=_T,
            )
        self._reference_display_labels = labels
        self._valid_reference_tokens = valid_tokens

    def project_prompt(self, raw_text: str, bindings: Sequence[PromptAssetBinding],
                       wrap_w: float | None = None) -> PromptProjection:
        if wrap_w is None and self._wrap_w_frame == imgui.get_frame_count():
            wrap_w = self._wrap_w
        signature = (raw_text, tuple((item.source_kind, item.token_text, item.display_name,
                                     item.canonical_text, item.id) for item in bindings),
                     tuple(sorted(self._reference_display_labels.items())),
                     None if self._valid_reference_tokens is None else frozenset(self._valid_reference_tokens),
                     wrap_w, imgui.get_font(), imgui.get_font_size())
        for cached_signature, cached in self._projection_cache:
            if cached_signature == signature:
                return cached
        projection = build_prompt_projection(
            raw_text,
            bindings,
            self._reference_display_labels,
            self._valid_reference_tokens,
        )
        if wrap_w is not None and wrap_w > 0.0:
            projection = layout_prompt_projection(projection, wrap_w, _measure_text_width)
        self._projection_cache.append((signature, projection))
        del self._projection_cache[:-4]
        return projection

    # ---- 命中 -------------------------------------------------------------

    def _token_span_under_mouse(
        self,
        layout: PromptFrameLayout,
        mx: float,
        my: float,
    ) -> PromptInlineToken | None:
        projection = layout.projection
        text = projection.display_text
        if not text or not projection.tokens:
            return None
        if not layout.line_ranges:
            return None
        for token in projection.tokens:
            ts, te = token.label_start, token.label_end
            for ra, rb in _screen_rects_for_span(
                text, layout.line_ranges, ts, te, layout.text_min, layout.line_height
            ):
                if ra[0] <= mx <= rb[0] and ra[1] <= my <= rb[1]:
                    return token
        return None

    # ---- 鼠标抢占 ---------------------------------------------------------

    @staticmethod
    def _prompt_window_owns_pointer() -> bool:
        """Exclude higher popups while retaining the multiline child window."""
        return imgui.is_window_hovered(
            imgui.HoveredFlags.CHILD_WINDOWS
            | imgui.HoveredFlags.NO_POPUP_HIERARCHY
        )

    def steal_click_before_input(
        self,
        layout: PromptFrameLayout,
    ) -> None:
        """Consume clicks on atomic tokens before InputText can create a partial selection."""
        if not layout.projection.tokens:
            return
        owns_pointer = getattr(self, "_prompt_window_owns_pointer", None)
        if callable(owns_pointer) and not owns_pointer():
            return
        if not imgui.is_mouse_clicked(imgui.MouseButton.LEFT):
            return
        if not self._scroll_sample_ok:
            # Pre-input hit testing runs on the previous frame's scroll sample;
            # without a live sample the geometry may not match the pixels.
            return
        mx, my = imgui.get_mouse_pos()
        scrollbar_x = layout.input_max[0] - imgui.get_style().scrollbar_size
        if mx >= scrollbar_x:
            # Never steal presses aimed at the scrollbar gutter.
            return
        wheel = float(getattr(imgui.get_io(), "mouse_wheel", 0.0) or 0.0)
        if wheel != 0.0:
            # This frame's wheel delta was already applied to the child before
            # submission, so last frame's sample is stale by that delta.
            return
        token = self._token_span_under_mouse(layout, mx, my)
        if token is None:
            return
        self._drag_src = (token.raw_start, token.raw_end)
        self._drag_from = (mx, my)
        cai = getattr(imgui, "clear_active_id", None)
        if cai is not None:
            cai()
        coc = getattr(imgui, "consume_io_mouse_clicked", None)
        if coc is not None:
            coc(imgui.MouseButton.LEFT)

    def clear_active_while_drag(self) -> None:
        """token 拖动手持左键期间每帧摘掉 InputText ActiveId，否则多行框仍会用 MouseDown+移动做选区。"""
        if self._drag_src is None:
            return
        if not imgui.is_mouse_down(imgui.MouseButton.LEFT):
            return
        cai = getattr(imgui, "clear_active_id", None)
        if cai is not None:
            cai()

    def should_disable_input_for_token_mouse(self) -> bool:
        """左键在 token 上按下/拖动时暂时禁用多行 InputText，否则仍会走框内选区逻辑。"""
        return self._drag_src is not None and imgui.is_mouse_down(imgui.MouseButton.LEFT)

    # ---- 输入回调 ---------------------------------------------------------

    def begin_input_frame(self, projection: PromptProjection) -> PromptProjection | None:
        previous = self._submitted_projection
        self._submitted_projection = projection
        self._rendered_projection = None
        return previous

    def remember_text_edit(self) -> None:
        """Store authored text only; projection reflow is never an undo step."""
        text = str(self._desc.value)
        cursor = self._pending_cursor_raw if self._pending_cursor_raw is not None else self._input_cursor_raw or 0
        if self._edit_history and self._edit_history[self._edit_history_index][0] == text:
            self._edit_history[self._edit_history_index] = (text, cursor)
            return
        del self._edit_history[self._edit_history_index + 1:]
        self._edit_history.append((text, cursor))
        if len(self._edit_history) > 128:
            self._edit_history.pop(0)
        self._edit_history_index = len(self._edit_history) - 1

    def prepare_text_edit(self, scope: tuple[int, str], *, composing: bool = False) -> None:
        text = str(self._desc.value)
        if (scope != self._edit_history_scope or
                (self._edit_history and self._edit_history[self._edit_history_index][0] != text
                 and self._pending_cursor_raw is None)):
            # A replacement draft/model starts its own editing session.
            self._edit_history.clear()
            self._edit_history_index = -1
            self._edit_history_scope = scope
        self.remember_text_edit()
        io = imgui.get_io()
        if composing or not self._prompt_input_owns_active_id() or not (io.key_ctrl or io.key_super):
            return
        undo = imgui.is_key_pressed(imgui.Key.KEY_Z, repeat=False)
        redo = imgui.is_key_pressed(imgui.Key.KEY_Y, repeat=False) or (undo and io.key_shift)
        if not undo and not redo:
            return
        index = self._edit_history_index + (1 if redo else -1)
        if 0 <= index < len(self._edit_history):
            self._edit_history_index = index
            self._desc.value, cursor = self._edit_history[index]
            self._finish_programmatic_input_edit(cursor)

    def sample_child_scroll(
        self,
        input_label: str,
        inp_rmin: Tuple[float, float],
        inp_rmax: Tuple[float, float],
        *,
        preserve_input_focus: bool = False,
    ) -> float:
        """Read the InputText child's live scroll right after submission.

        ``input_text_multiline`` creates its internal child from the same
        label and parent ID stack, so appending to it with ``begin_child`` (the
        exact frame size keeps the deferred SetWindowSize a no-op) makes it the
        current window and exposes this frame's final scroll through the public
        API - including scroll the widget moved itself (wheel, scrollbar drags,
        cursor-follow, and the wrap-width-change recenter). The appended
        EndChild takes the BeginCount > 1 path, so no duplicate item is added.

        Must be called after every interactive LastItem consumer (drag/drop
        probing) because the appended child replaces the last item data.
        """
        if preserve_input_focus or self.input_session_cancelled_this_frame():
            # Re-entering the multiline child while a keyboard-focus request
            # is still live transfers ActiveId to the child item.
            self._scroll_sample_ok = False
            return self._scroll_y
        size = (
            max(1.0, inp_rmax[0] - inp_rmin[0]),
            max(1.0, inp_rmax[1] - inp_rmin[1]),
        )
        sampled: float | None = None
        visible = imgui.begin_child(input_label, size)
        if visible:
            sampled = float(imgui.get_scroll_y())
        imgui.end_child()
        if sampled is None:
            # Keep drawing with the last known scroll; interactions that could
            # write through stale geometry stay closed for this frame.
            self._scroll_sample_ok = False
            return self._scroll_y
        self._scroll_sample_ok = True
        self._scroll_y = sampled
        return sampled

    def scroll_geometry_interactive(self) -> bool:
        """True while this frame's geometry is backed by a live scroll sample."""
        return self._scroll_sample_ok

    def take_rendered_projection(self, fallback: PromptProjection) -> PromptProjection:
        result = self._rendered_projection or fallback
        self._rendered_projection = None
        return result

    def _resync_projection_buffer(self, data, projection, previous_projection) -> None:
        """Replace a stale display buffer with the current projection.

        Only the differing middle segment is rewritten: full-buffer rewrites on
        every wrap-width change churn InputText's internal undo/state far more
        than the actual display difference (usually one moved virtual newline
        or an ellipsis) and are the riskiest path in the bundled widget.
        """
        old_text = previous_projection.display_text
        new_text = projection.display_text
        raw_cursor = previous_projection.display_to_raw(
            _char_index_from_utf8_byte(old_text, data.cursor_pos), "nearest"
        )
        raw_start = previous_projection.display_to_raw(
            _char_index_from_utf8_byte(old_text, data.selection_start), "left"
        )
        raw_end = previous_projection.display_to_raw(
            _char_index_from_utf8_byte(old_text, data.selection_end), "right"
        )
        collapsed_selection = data.selection_start == data.selection_end
        if collapsed_selection:
            raw_start = raw_end = raw_cursor

        prefix = 0
        prefix_limit = min(len(old_text), len(new_text))
        while prefix < prefix_limit and old_text[prefix] == new_text[prefix]:
            prefix += 1
        suffix = 0
        suffix_limit = min(len(old_text), len(new_text)) - prefix
        while (
            suffix < suffix_limit
            and old_text[len(old_text) - 1 - suffix] == new_text[len(new_text) - 1 - suffix]
        ):
            suffix += 1
        edit_byte = _utf8_byte_at_char_index(old_text, prefix)
        removed = old_text[prefix : len(old_text) - suffix]
        inserted = new_text[prefix : len(new_text) - suffix]
        if removed:
            data.delete_chars(edit_byte, len(removed.encode("utf-8")))
        if inserted:
            data.insert_chars(edit_byte, inserted)

        data.cursor_pos = _utf8_byte_at_char_index(
            new_text, projection.raw_to_display(raw_cursor, "nearest")
        )
        selection_start_bias = "nearest" if collapsed_selection else "left"
        selection_end_bias = "nearest" if collapsed_selection else "right"
        data.selection_start = _utf8_byte_at_char_index(
            new_text, projection.raw_to_display(raw_start, selection_start_bias)
        )
        data.selection_end = _utf8_byte_at_char_index(
            new_text, projection.raw_to_display(raw_end, selection_end_bias)
        )
        self._input_cursor_char = _char_index_from_utf8_byte(new_text, data.cursor_pos)
        self._input_cursor_raw = raw_cursor
        self._input_selection_chars = (
            _char_index_from_utf8_byte(new_text, data.selection_start),
            _char_index_from_utf8_byte(new_text, data.selection_end),
        )
        self._rendered_projection = projection

    def _force_projection_buffer(self, data, projection) -> None:
        """Self-heal an unrecognized active buffer back to the projection.

        Reached only when the buffer matches neither the previous nor the
        current projection of an unchanged raw prompt (a broken sync chain).
        Convergence wins over cursor fidelity here: the caret clamps to the
        nearest valid boundary of the replacement text.
        """
        cursor_char = min(
            _char_index_from_utf8_byte(data.buf, data.cursor_pos),
            len(projection.display_text),
        )
        data.delete_chars(0, data.buf_text_len)
        data.insert_chars(0, projection.display_text)
        cp = _utf8_byte_at_char_index(projection.display_text, cursor_char)
        data.cursor_pos = cp
        data.selection_start = cp
        data.selection_end = cp
        self._input_cursor_char = cursor_char
        self._input_cursor_raw = projection.display_to_raw(cursor_char, "nearest")
        self._input_selection_chars = (cursor_char, cursor_char)
        self._rendered_projection = projection

    def make_input_callback(self, projection: PromptProjection, bindings, previous_projection=None):
        """Keep the visible editor buffer and the marked prompt in sync."""
        binding_snapshot = tuple(bindings)
        self._callback_raw_value = None
        self._pending_trigger_raw_index = None

        def _cb(data):
            editing = bool(data.event_flag & imgui.InputTextFlags.CALLBACK_EDIT)
            if (
                data.event_flag & imgui.InputTextFlags.CALLBACK_ALWAYS
                and not editing
                and self._pending_active_buffer_sync
            ):
                # Ctrl/Alt insertion happens after InputText submits. Keep its
                # ActiveId and update the live native buffer on the next frame
                # instead of destroying and asynchronously rebuilding focus.
                if data.buf != projection.display_text:
                    if (
                        previous_projection is not None
                        and data.buf == previous_projection.display_text
                    ):
                        self._resync_projection_buffer(
                            data, projection, previous_projection
                        )
                    else:
                        self._force_projection_buffer(data, projection)
                self._pending_active_buffer_sync = False
                self._pending_active_buffer_cursor_char = None
                self._pending_active_buffer_edit_range = None
            if (
                data.event_flag & imgui.InputTextFlags.CALLBACK_ALWAYS
                and not editing
                and
                previous_projection is not None
                and previous_projection.raw_text == projection.raw_text
                and data.buf != projection.display_text
            ):
                if data.buf == previous_projection.display_text:
                    # A projection change (wrap width, labels) is synchronized
                    # into the live buffer without treating it as a user edit.
                    self._resync_projection_buffer(data, projection, previous_projection)
                else:
                    self._force_projection_buffer(data, projection)
                return 0
            if editing:
                # The buffer being edited is last frame's submitted display
                # text, not this frame's re-projection: when the wrap width
                # changed in the same frame the two differ, and diffing against
                # the wrong base would leak display-only newlines or ellipsis
                # into the raw prompt.
                pending_programmatic_edit = (
                    self._pending_active_buffer_sync
                    and previous_projection is not None
                )
                base = previous_projection if pending_programmatic_edit else projection
                if (
                    not pending_programmatic_edit
                    and
                    previous_projection is not None
                    and previous_projection.raw_text == projection.raw_text
                ):
                    base = previous_projection
                old_edit_range = (
                    self._pending_active_buffer_edit_range
                    if pending_programmatic_edit
                    else self._input_selection_chars
                )
                delete_direction = 0
                new_cursor_char = _char_index_from_utf8_byte(data.buf, data.cursor_pos)
                if len(data.buf) == len(base.display_text) + 1 and new_cursor_char > 0:
                    inserted_at = new_cursor_char - 1
                    without_inserted = data.buf[:inserted_at] + data.buf[new_cursor_char:]
                    if without_inserted == base.display_text:
                        old_edit_range = (inserted_at, inserted_at)
                if old_edit_range is not None and old_edit_range[0] == old_edit_range[1]:
                    cursor_char = (
                        self._pending_active_buffer_cursor_char
                        if pending_programmatic_edit
                        else self._input_cursor_char
                    )
                    if cursor_char is not None and imgui.is_key_pressed(imgui.Key.KEY_BACKSPACE, repeat=True):
                        old_edit_range = (max(0, cursor_char - 1), cursor_char)
                        delete_direction = -1
                    elif cursor_char is not None and imgui.is_key_pressed(imgui.Key.KEY_DELETE, repeat=True):
                        old_edit_range = (cursor_char, min(len(base.display_text), cursor_char + 1))
                        delete_direction = 1
                    elif cursor_char is not None:
                        old_edit_range = (cursor_char, cursor_char)
                result = reconcile_display_edit(base, data.buf, old_edit_range, delete_direction=delete_direction)
                result_raw = result.raw_text
                result_cursor_raw = result.cursor_raw
                if pending_programmatic_edit:
                    result_raw, result_cursor_raw = _merge_programmatic_and_live_edit(
                        previous_projection.raw_text,
                        projection.raw_text,
                        result.raw_text,
                        result.cursor_raw,
                    )
                    self._pending_cursor_raw = result_cursor_raw
                    self._pending_active_buffer_sync = False
                    self._pending_active_buffer_cursor_char = None
                    self._pending_active_buffer_edit_range = None
                self._callback_raw_value = result_raw
                if self._pending_open:
                    trigger_offset = result.inserted_text.rfind("@")
                    if trigger_offset >= 0:
                        self._pending_trigger_raw_index = (
                            result_cursor_raw
                            - len(result.inserted_text)
                            + trigger_offset
                        )
                corrected = self.project_prompt(result_raw, binding_snapshot)
                self._rendered_projection = corrected
                if result.atomic or corrected.display_text != data.buf:
                    self._reset_after_atomic_edit = True
                    self._pending_cursor_raw = result_cursor_raw
                if corrected.display_text != data.buf:
                    data.delete_chars(0, data.buf_text_len)
                    data.insert_chars(0, corrected.display_text)
                    cursor_char = corrected.raw_to_display(result_cursor_raw, "right")
                    cp = _utf8_byte_at_char_index(corrected.display_text, cursor_char)
                    data.cursor_pos = cp
                    data.selection_start = cp
                    data.selection_end = cp
                current_display = corrected.display_text
                self._input_cursor_char = _char_index_from_utf8_byte(current_display, data.cursor_pos)
                self._input_cursor_raw = corrected.display_to_raw(self._input_cursor_char, "nearest")
                self._input_selection_chars = (
                    _char_index_from_utf8_byte(current_display, data.selection_start),
                    _char_index_from_utf8_byte(current_display, data.selection_end),
                )
                return 0
            if (data.event_flag & imgui.InputTextFlags.CALLBACK_ALWAYS) != 0:
                if self._pending_cursor_raw is None and data.buf == projection.display_text:
                    left = imgui.is_key_pressed(imgui.Key.KEY_LEFT_ARROW, repeat=True)
                    right = imgui.is_key_pressed(imgui.Key.KEY_RIGHT_ARROW, repeat=True)
                    if left or right:
                        cursor = projection.skip_visual_break(
                            _char_index_from_utf8_byte(data.buf, data.cursor_pos), self._input_cursor_raw, -1 if left else 1)
                        position = _utf8_byte_at_char_index(data.buf, cursor)
                        if data.selection_start == data.cursor_pos:
                            data.selection_start = position
                        if data.selection_end == data.cursor_pos:
                            data.selection_end = position
                        data.cursor_pos = position
                if self._pending_cursor_raw is not None:
                    cursor_char = projection.raw_to_display(self._pending_cursor_raw, "right")
                    # Encode against the actual buffer so the clamped offset can
                    # never land inside a multi-byte character even if the
                    # buffer does not equal the projection this frame.
                    cp = _utf8_byte_at_char_index(
                        data.buf, min(cursor_char, len(data.buf))
                    )
                    data.cursor_pos = cp
                    data.selection_start = cp
                    data.selection_end = cp
                    if self._pending_selection_raw is not None and data.buf == projection.display_text:
                        start, end = self._pending_selection_raw
                        data.selection_start = _utf8_byte_at_char_index(
                            data.buf, projection.raw_to_display(start, "left"))
                        data.selection_end = _utf8_byte_at_char_index(
                            data.buf, projection.raw_to_display(end, "right"))
                    self._pending_cursor_raw = None
                    self._pending_selection_raw = None
                elif data.buf == projection.display_text and data.selection_start == data.selection_end:
                    cursor_char = _char_index_from_utf8_byte(data.buf, data.cursor_pos)
                    token = projection.token_containing_display_position(cursor_char)
                    if token is not None:
                        if imgui.is_key_pressed(imgui.Key.KEY_RIGHT_ARROW, repeat=True):
                            cursor_char = token.display_end
                        elif imgui.is_key_pressed(imgui.Key.KEY_LEFT_ARROW, repeat=True):
                            cursor_char = token.display_start
                        else:
                            left = cursor_char - token.display_start
                            right = token.display_end - cursor_char
                            cursor_char = token.display_start if left <= right else token.display_end
                        cp = _utf8_byte_at_char_index(data.buf, cursor_char)
                        data.cursor_pos = cp
                        data.selection_start = cp
                        data.selection_end = cp
                self._input_cursor_char = _char_index_from_utf8_byte(data.buf, data.cursor_pos)
                self._input_cursor_raw = projection.display_to_raw(self._input_cursor_char, "nearest")
                self._input_selection_chars = (
                    _char_index_from_utf8_byte(data.buf, data.selection_start),
                    _char_index_from_utf8_byte(data.buf, data.selection_end),
                )
                return 0
            if (data.event_flag & imgui.InputTextFlags.CALLBACK_CHAR_FILTER) != 0:
                io = imgui.get_io()
                ctrl = bool(getattr(io, "key_ctrl", False))
                alt = bool(getattr(io, "key_alt", False))
                # Ctrl+V/Shift+Insert delivers pasted characters through the
                # same filter callback on some ImGui backends.  Do not treat
                # digits in that clipboard payload as shortcut keys.
                if (
                    ctrl != alt
                    and not _is_paste_shortcut_active()
                    and ord("1") <= data.event_char <= ord("9")
                ):
                    return 1
                if data.event_char == ord("@") and not _is_paste_shortcut_active():
                    self._pending_open = True
                return 0
            return 0

        return _cb

    def take_callback_raw_value(self) -> str | None:
        raw_value = self._callback_raw_value
        self._callback_raw_value = None
        return raw_value

    def raw_value_after_edit(
        self,
        projection: PromptProjection,
        edited_display: str,
        changed: bool,
        bindings,
    ) -> str | None:
        callback_value = self.take_callback_raw_value()
        if callback_value is not None:
            return callback_value
        if not changed or edited_display == projection.display_text:
            # 回调内部的显示同步 (折行/组字串变化) 也会报 changed, 不是用户编辑
            return None
        result = reconcile_display_edit(projection, edited_display)
        corrected = self.project_prompt(result.raw_text, bindings)
        if result.atomic or corrected.display_text != edited_display:
            self._reset_after_atomic_edit = True
            self._pending_cursor_raw = result.cursor_raw
        return result.raw_text

    def reset_input_after_atomic_edit(self) -> None:
        if not self._reset_after_atomic_edit:
            return
        self._reset_after_atomic_edit = False
        self._input_cursor_char = None
        self._input_selection_chars = None
        if self._prompt_input_owns_active_id():
            return
        self._request_prompt_refocus()

    def _request_prompt_refocus(self) -> None:
        continuing_input_session = self.input_is_active()
        self._refocus_prompt_after_pick = True
        self._input_refocus_handoff = continuing_input_session
        self._prompt_activation_queued = False
        if not self.prompt_popup_is_open():
            self._queue_prompt_activation()

    def _queue_prompt_activation(self) -> bool:
        """Activate the exact multiline input on its next submission."""
        activate_item = getattr(imgui, "activate_item_by_id", None)
        if self._input_item_id and callable(activate_item):
            activate_item(self._input_item_id)
            self._prompt_activation_queued = True
            return True
        self._prompt_activation_queued = False
        return False

    def _request_transient_picker_close(self) -> None:
        """Record a transient-picker close across nested popup levels."""
        if not self.prompt_popup_is_open():
            return
        self._close_transient_picker_requested = True

    def _close_requested_transient_picker(self) -> None:
        """Keep a close intent pending until the current window has ended."""
        return None

    def _complete_transient_picker_close(self) -> None:
        """Finish the close/refocus handoff after the regular window ends."""
        if not self._close_transient_picker_requested:
            return
        get_active_id = getattr(imgui, "get_active_id", None)
        active_id = get_active_id() if callable(get_active_id) else 0
        if self._input_active and not active_id:
            self._request_prompt_refocus()
        self._transient_picker_open = False
        self._transient_picker_pos = None
        self._transient_picker_size = None
        self._close_transient_picker_requested = False
        if self._refocus_prompt_after_pick:
            self._queue_prompt_activation()

    # ---- popup / drop ----------------------------------------------------

    def request_popup_if_pending(self, val_after: str) -> None:
        """Bind the latest typed ``@`` to one reopen-safe picker request."""
        if not self._pending_open:
            return
        self._pending_open = False
        trigger_index = self._pending_trigger_raw_index
        self._pending_trigger_raw_index = None
        if trigger_index is None or val_after[trigger_index : trigger_index + 1] != "@":
            return
        self._pending_picker_open_raw_index = trigger_index

    def _activate_pending_picker_open(self) -> bool:
        """Open or retarget the picker after an older popup finishes closing."""
        trigger_index = self._pending_picker_open_raw_index
        if trigger_index is None:
            return False
        if (
            self._close_transient_picker_requested
        ):
            return False

        self._pending_picker_open_raw_index = None
        if self._asset_picker is not None:
            self._asset_picker.close()
            self._asset_picker = None
        self._insert_raw_index = trigger_index
        self._popup_selected_index = 0
        if self._picker_pinned:
            return True
        if not self._transient_picker_open:
            self._transient_picker_pos = None
            self._transient_picker_size = None
        self._transient_picker_open = True
        return True

    def _insert_popup_asset(self, asset, *, close_picker: bool = True) -> None:
        self._insert_popup_token(
            _build_asset_token(asset),
            close_picker=close_picker,
        )

    def _insert_popup_token(self, token: str, *, close_picker: bool = True) -> None:
        s = str(self._desc.value)
        insert_at = self._insert_raw_index
        self._insert_raw_index = None
        if insert_at is None:
            insert_at = self._input_cursor_raw
        insert_at = len(s) if insert_at is None else max(0, min(insert_at, len(s)))
        tail_start = insert_at + 1 if s[insert_at : insert_at + 1] == "@" else insert_at
        self._desc.value = s[:insert_at] + token + s[tail_start:]
        self._finish_programmatic_input_edit(insert_at + len(token))
        if close_picker:
            self._request_transient_picker_close()

    def select_raw_range(self, start: int, end: int) -> None:
        """Select ``start``..``end`` of the raw prompt in the editor (the right-click menu)."""
        self._pending_selection_raw = (start, end)
        self._pending_cursor_raw = end
        self._input_cursor_raw = end
        self._request_prompt_refocus()

    def _finish_programmatic_input_edit(self, cursor_raw: int) -> None:
        input_owns_active_id = self._prompt_input_owns_active_id()
        active_cursor_char = self._input_cursor_char
        active_edit_range = self._input_selection_chars
        self._pending_cursor_raw = cursor_raw
        self._input_cursor_raw = cursor_raw
        self._input_cursor_char = None
        self._input_selection_chars = None
        if input_owns_active_id:
            self._pending_active_buffer_sync = True
            self._pending_active_buffer_cursor_char = active_cursor_char
            self._pending_active_buffer_edit_range = active_edit_range
            self._refocus_prompt_after_pick = False
            self._input_refocus_handoff = False
            self._prompt_activation_queued = False
            return
        self._pending_active_buffer_sync = False
        self._pending_active_buffer_cursor_char = None
        self._pending_active_buffer_edit_range = None
        self._request_prompt_refocus()

    def remember_input_state(
        self,
        input_active: bool,
        input_item_id: int,
    ) -> bool:
        if self.input_session_cancelled_this_frame():
            if input_active:
                clear_active_id = getattr(imgui, "clear_active_id", None)
                if callable(clear_active_id):
                    clear_active_id()
            self._input_active = False
            return False
        if input_item_id:
            self._input_item_id = input_item_id
        focus_activation_consumed = bool(
            input_active
            and (
                self._prompt_activation_queued
                or self._refocus_prompt_after_pick
            )
        )
        if input_active:
            self._input_active = True
            self._refocus_prompt_after_pick = False
            self._input_refocus_handoff = False
            self._prompt_activation_queued = False
            return focus_activation_consumed

        if self.prompt_popup_is_open() and self._input_active:
            return False

        get_active_id = getattr(imgui, "get_active_id", None)
        active_id = get_active_id() if callable(get_active_id) else 0
        if self._refocus_prompt_after_pick:
            if active_id and active_id != self._input_item_id:
                pass
            elif self._prompt_activation_queued:
                # Exact activation is consumed by this submission. If it did
                # not make InputText active, do not queue another request that
                # could steal focus from a control submitted later this frame.
                pass
            else:
                if not self._input_refocus_handoff:
                    self._input_active = False
                return False

        self._input_active = False
        self._refocus_prompt_after_pick = False
        self._input_refocus_handoff = False
        self._pending_active_buffer_sync = False
        self._pending_active_buffer_cursor_char = None
        self._pending_active_buffer_edit_range = None
        self._prompt_activation_queued = False
        return False

    def input_is_active(self) -> bool:
        if self.prompt_popup_is_open() and self._input_active:
            return True
        get_active_id = getattr(imgui, "get_active_id", None)
        if self._input_item_id and callable(get_active_id):
            active_id = get_active_id()
            if active_id == self._input_item_id:
                return True
            return bool(
                not active_id
                and self._input_active
                and self._input_refocus_handoff
            )
        return self._input_active

    def take_clipboard_image_paste(self, input_item_id) -> "ClipboardContent | None":
        """提示词输入框获得 Ctrl/Cmd+V 时, 若剪贴板含图片则返回其内容。

        截图工具 (Win+Shift+S 等) 只往剪贴板放位图, ImGui 的文本粘贴拿不到它。
        """
        io = imgui.get_io()
        v_pressed = imgui.is_key_pressed(imgui.Key.KEY_V, repeat=False)
        if imgui.get_active_id() != input_item_id or not (io.key_ctrl or io.key_super):
            return None
        if not v_pressed:
            return None
        from ...utils.clipboard import read_clipboard

        content = read_clipboard()
        if content.has_image:
            return content
        return None

    def paste_clipboard_image(self, wrapper, app, content) -> bool:
        """把剪贴板图片加入参考图列表, 并在光标处插入对应的 @ 引用。"""
        from ...utils import get_temp_folder
        from ...utils.clipboard import save_clipboard_image
        from ..gui.asset_drag_payload import AssetDragPayload
        from ..gui.reference_drop_targets import drop_reference_asset, reference_drop_allowed, reference_token

        widget = wrapper.get_prompt_asset_widget()
        if widget is None:
            app.push_warning_message(_T("Current model does not accept reference images"))
            return False
        paths = content.image_file_paths
        if not paths and content.image_bytes:
            saved = save_clipboard_image(content, get_temp_folder(prefix="paste_image"), prefix="paste_image")
            paths = [saved] if saved else []
        if not paths:
            return False
        raw_text = str(self._desc.value)
        cursor = self._input_cursor_raw
        insert_at = len(raw_text) if cursor is None else max(0, min(cursor, len(raw_text)))
        tokens: list[str] = []

        def on_added(asset):
            assets = asset if isinstance(asset, tuple) else (asset,)
            tokens.extend(reference_token(item) for item in assets)

        for path in paths:
            payload = AssetDragPayload(media_kind="image", path=str(path), label=Path(path).name, source="clipboard")
            if not reference_drop_allowed(widget, payload, mode="reference"):
                app.push_warning_message(_T("Reference image limit reached"))
                break
            drop_reference_asset(app, widget, payload, mode="reference", on_added=on_added)
        if not tokens:
            return False
        text = " ".join(tokens)
        if insert_at and not raw_text[insert_at - 1].isspace():
            text = " " + text
        if insert_at >= len(raw_text) or not raw_text[insert_at].isspace():
            text += " "
        self._desc.value = raw_text[:insert_at] + text + raw_text[insert_at:]
        self._finish_programmatic_input_edit(insert_at + len(text))
        persist = getattr(wrapper, "persist_state", None)
        if callable(persist):
            persist()
        return True

    def handle_number_shortcuts(
        self,
        wrapper: "StudioWrapper",
        app: App,
        *,
        input_active: bool,
    ) -> bool:
        shortcut_modifier = prompt_shortcut_modifier(input_active)
        if shortcut_modifier is None:
            return False
        picker_active = self._picker_pinned or self.prompt_popup_is_open()
        if not picker_active:
            self._insert_raw_index = None
        slot = _pressed_number_shortcut_slot()
        if slot is None:
            return False

        if shortcut_modifier == "ctrl":
            assets = [
                asset
                for asset in wrapper.get_prompt_asset_list()
                if _asset_display_index(asset) > 0
            ]
            if slot >= len(assets):
                return False
            self._insert_popup_asset(assets[slot])
            return True

        source = app.asset_library_ui.shortcut_source(slot)
        if source is None:
            return False
        self._pick_library_source(
            wrapper,
            app,
            source[0],
            source[1],
        )
        return True

    @staticmethod
    def _asset_target(wrapper: "StudioWrapper") -> AssetTarget | None:
        widget = wrapper.get_prompt_asset_widget()
        if widget is None:
            return None
        assets = widget.value
        if isinstance(assets, MediaAssetList):
            accepted = tuple(getattr(widget, "accepted_media_types", (MediaType.IMAGE, MediaType.VIDEO)))
        else:
            accepted = (MediaType.IMAGE,)
        type_limits: dict[str, int] = {}
        for key, value in (widget.widget_def.get("type_limits") or {}).items():
            try:
                type_limits[MediaType(key).value] = int(value)
            except (TypeError, ValueError):
                continue
        type_counts = {
            media_type.value: assets.count_by_media_type(media_type)
            for media_type in (MediaType.IMAGE, MediaType.VIDEO, MediaType.AUDIO)
        }
        live_list_ids = {getattr(asset, "id", "") for asset in assets}
        existing_asset_ids = frozenset(
            ref.asset_id
            for binding in wrapper.get_asset_bindings()
            for ref in binding.refs
            if ref.asset_id and ref.list_asset_id in live_list_ids
        )
        roles = widget.widget_def.get("supported_roles")
        return AssetTarget(
            accepted_media_types=tuple(MediaType(item) for item in accepted),
            limit=widget.widget_def.get("limit"),
            type_limits=type_limits,
            current_total=len(assets),
            current_type_counts=type_counts,
            existing_asset_ids=existing_asset_ids,
            supported_roles=frozenset(str(item) for item in roles or ()),
            supports_weight=bool(widget.widget_def.get("supports_weight", False)),
        )

    def _apply_library_resolution(
        self,
        wrapper: "StudioWrapper",
        resolution: AssetResolution,
        *,
        close_picker: bool = True,
    ) -> None:
        asset_list = wrapper.get_prompt_asset_list()
        bound_list_ids = {
            ref.list_asset_id
            for binding in wrapper.get_asset_bindings()
            for ref in binding.refs
            if ref.list_asset_id
        }
        existing_by_path: dict[tuple[str, MediaType], object] = {}
        for item in asset_list:
            if getattr(item, "id", "") not in bound_list_ids:
                continue
            item_path = str(getattr(item, "path", "") or "")
            if not item_path:
                continue
            item_key = (str(Path(item_path).resolve(strict=False)).casefold(), MediaType(getattr(item, "media_type", MediaType.IMAGE)))
            existing_by_path[item_key] = item
        refs: list[PromptAssetRef] = []
        canonical_tokens: list[str] = []
        seen_members: set[tuple[str, MediaType]] = set()
        for resolved in resolution.members:
            media_type = MediaType(resolved.asset.media_type)
            path_key = (str(Path(resolved.path).resolve(strict=False)).casefold(), media_type)
            member_key = (resolved.asset.id or path_key[0], media_type)
            if member_key in seen_members:
                continue
            seen_members.add(member_key)
            added = existing_by_path.get(path_key)
            if added is None:
                if isinstance(asset_list, ImageAssetList):
                    added = asset_list.add(resolved.path, resolved.asset.display_name)
                else:
                    added = asset_list.add(
                        resolved.path,
                        resolved.asset.display_name,
                        media_type,
                    )
                existing_by_path[path_key] = added
            from ..core.source_locations import merge_source_locations
            added.source_locations = merge_source_locations(getattr(added, "source_locations", ()),
                                                             getattr(resolved.asset, "source_locations", ()))
            added.local_reference = normalize_local_reference(resolved.asset.local_reference)
            token = _build_asset_ref(added)
            canonical_tokens.append(token)
            refs.append(
                PromptAssetRef(
                    asset_id=resolved.asset.id,
                    media_type=resolved.asset.media_type,
                    managed_path=resolved.path,
                    list_asset_id=added.id,
                    seq=added.seq,
                    type_seq=getattr(added, "type_seq", added.seq),
                    role=resolved.role,
                    weight=resolved.weight,
                )
            )
        if len(canonical_tokens) != 1:
            return
        token_text = build_atomic_reference_token(canonical_tokens[0])
        widget = wrapper.get_prompt_asset_widget()
        binding = PromptAssetBinding(
            source_kind=resolution.source_kind,
            source_id=resolution.source_id,
            display_name=resolution.display_name,
            token_text=token_text,
            canonical_text=" ".join(canonical_tokens),
            refs=refs,
            param_name=widget.widget_name if widget is not None else "",
        )
        wrapper.upsert_asset_binding(binding)
        self._insert_popup_token(token_text, close_picker=close_picker)
        try:
            AssetLibraryService.get_instance().store.touch(resolution.source_kind, resolution.source_id)
        except Exception:
            pass

    def _pick_library_source(
        self,
        wrapper: "StudioWrapper",
        app: App,
        source_kind: str,
        source_id: str,
        *,
        ignore_unsupported_settings: bool = False,
        close_picker: bool = True,
    ) -> None:
        if source_kind != "asset":
            app.push_error_message(_T("Asset source is unavailable"))
            return
        existing = wrapper.find_asset_binding(source_kind, source_id)
        if existing is not None and binding_token_matches_source_kind(
            source_kind,
            existing.token_text,
        ):
            app.push_info_message(_T("This reference is already in the list"))
            self._insert_popup_token(
                existing.token_text,
                close_picker=close_picker,
            )
            return
        target = self._asset_target(wrapper)
        if target is None:
            app.push_error_message(_T("Current model has no reference input"))
            return
        service = AssetLibraryService.get_instance()
        resolution = service.resolver.resolve(
            service.snapshot(),
            source_kind,
            source_id,
            target,
            ignore_unsupported_settings=ignore_unsupported_settings,
        )
        if resolution.issues:
            only_confirmations = all(issue.severity == "confirm" for issue in resolution.issues)
            if only_confirmations and not ignore_unsupported_settings:
                self._pending_library_selection = PromptLibraryConfirmation(
                    source_kind=source_kind,
                    source_id=source_id,
                    messages=tuple(
                        _T(issue.message) for issue in resolution.issues
                    ),
                    close_picker=close_picker,
                )
            else:
                app.push_error_message("\n".join(_T(issue.message) for issue in resolution.issues))
            return
        self._apply_library_resolution(
            wrapper,
            resolution,
            close_picker=close_picker,
        )

    def _draw_compatibility_popup(self, wrapper: "StudioWrapper", app: App) -> None:
        pending = self._pending_library_selection
        if pending is None:
            self._compatibility_layout_cache = None
            return
        if not imgui.is_popup_open(self.compatibility_popup_id):
            imgui.open_popup(self.compatibility_popup_id)
        dialog = self._compatibility_dialog
        action = None
        # Drawn from the picker's deferred overlay window: hovers inside stay owned by the picker.
        opened, closed = dialog.begin(app, "Compatibility confirmation", "common/status/warning",
                                      overlay=DialogOverlay())
        try:
            if opened:
                x, y, width, height = dialog.window_rect
                self._compatibility_layout_cache = ((x, y), (x + width, y + height))
                if closed or imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                    action = "cancel"
                else:
                    for message in pending.messages:
                        imgui.text_wrapped(f"- {message}")
                    dialog.gap(10.0)
                    action = dialog.actions((
                        DialogAction("cancel", _T("Cancel"), "##PromptCompatibilityCancel"),
                        DialogAction("confirm", _T("Ignore unsupported settings and add"),
                                     "##PromptCompatibilityConfirm", tone="primary"),
                    )) or None
                if action is not None:
                    imgui.close_current_popup()
            else:
                self._compatibility_layout_cache = None
        finally:
            dialog.end()

        if action is None:
            return
        self._pending_library_selection = None
        if action == "confirm":
            self._pick_library_source(
                wrapper,
                app,
                pending.source_kind,
                pending.source_id,
                ignore_unsupported_settings=True,
                close_picker=pending.close_picker,
            )

    @staticmethod
    def _token_from_drop_payload(payload_bytes) -> str:
        if payload_bytes is None:
            return ""
        try:
            payload = json.loads(payload_bytes.data().decode())
        except Exception:
            return ""
        token = str(payload.get("token") or "")
        if token:
            return token if atomic_reference_label(token) is not None else build_atomic_reference_token(token)
        seq = int(payload.get("seq", 0) or 0)
        return build_atomic_reference_token(build_image_ref(seq)) if seq > 0 else ""

    def probe_drop(self) -> Tuple[bool, str]:
        """Claim the drop target while LastItem is still input_text_multiline.

        Only the target registration and payload acceptance depend on the last
        item; drawing and insertion run later against the same frame layout as
        the overlay, once the live scroll has been sampled. Returns
        ``(hovering, dropped_token)`` where the token is empty until the
        payload is actually delivered.
        """
        if not imgui.begin_drag_drop_target():
            return False, ""
        payload_bytes = imgui.accept_drag_drop_payload("MEDIA_DRAG_PAYLOAD", imgui.DragDropFlags.ACCEPT_NO_DRAW_DEFAULT_RECT)
        if payload_bytes is None:
            payload_bytes = imgui.accept_drag_drop_payload("IMAGE_DRAG_PAYLOAD", imgui.DragDropFlags.ACCEPT_NO_DRAW_DEFAULT_RECT)
        token = self._token_from_drop_payload(payload_bytes)
        imgui.end_drag_drop_target()
        return True, token

    def finish_drop(
        self,
        layout: PromptFrameLayout,
        hovering: bool,
        token: str,
    ) -> bool:
        """Draw the drop preview and insert a delivered token. Returns True when written.

        插入位置：按当前鼠标位置映射到 prompt 文本的字符下标（与点击/拖拽 token 使用同一套折行几何），
        并吸附避开任何已存在 token 的内部；hover 期间在该位置绘制竖线 caret 作为投放预览。
        插入后写入 _pending_cursor_raw 与 _refocus_prompt_after_pick，保证下一帧光标落在 token 之后。
        滚动采样失效的帧只画目标框，不产生插入（fail-closed 只作用于交互结果）。
        """
        raw_insert = self.drop_insert_index(layout, hovering)
        if raw_insert is None or not token:
            return False
        raw_text = layout.projection.raw_text
        self._desc.value = raw_text[:raw_insert] + token + raw_text[raw_insert:]
        self._finish_programmatic_input_edit(raw_insert + len(token))
        return True

    def drop_insert_index(self, layout: PromptFrameLayout, hovering: bool) -> int | None:
        """Draw the drop target frame and caret; return the raw insertion index under the pointer.

        ``None`` when not hovering or when the scroll sample is stale.
        """
        if not hovering:
            return None
        dl = imgui.get_window_draw_list()
        theme = get_theme()
        col_target = imgui.get_color_u32((*theme.palette.accent[:3], 0.85))
        smooth_stroke = globals().get("draw_smooth_rect")
        if callable(smooth_stroke):
            smooth_stroke(
                dl,
                layout.input_min,
                layout.input_max,
                col_target,
                12,
                2.0,
                target="controls",
            )
        else:
            # Keep lightweight AST/test hosts usable without the paint layer.
            dl.add_rect(layout.input_min, layout.input_max, col_target, 12, thickness=2.0)

        # 与 draw_overlay / token 拖拽同一套折行几何，保证投放点=视觉插入点
        projection = layout.projection
        text = projection.display_text
        mx, my = imgui.get_mouse_pos()
        if not self._scroll_sample_ok:
            return None
        if layout.line_ranges:
            ins_char = _char_index_from_prompt_pointer(
                text,
                layout.line_ranges,
                layout.text_min,
                layout.line_height,
                layout.inner_max_x,
                mx,
                my,
                layout.token_spans,
            )
            cx, cy0, cy1 = _screen_caret_bar_for_insert_index(
                text,
                layout.line_ranges,
                layout.text_min,
                layout.line_height,
                layout.inner_max_x,
                ins_char,
            )
            col_caret = imgui.get_color_u32((*theme.palette.accent[:3], 0.95))
            dl.add_line((cx, cy0), (cx, cy1), col_caret, 2.25)
        else:
            ins_char = len(text)

        ins_char = max(0, min(ins_char, len(text)))
        return projection.display_to_raw(ins_char, "nearest")

    def finish_external_edit(self, cursor_raw: int) -> None:
        """Place the caret after a programmatic edit applied by a descriptor-less host."""
        self._finish_programmatic_input_edit(cursor_raw)

    def _register_asset_drop_target(self, wrapper, app, layout) -> None:
        from ..gui.asset_drag import current_asset_payload, get_asset_drag
        from ..gui.reference_drop_targets import (
            drop_reference_asset, reference_drop_allowed, reference_drop_label, reference_token,
        )

        payload = current_asset_payload(app)
        if payload is None:
            return
        widget = wrapper.get_prompt_asset_widget()
        allowed = widget is not None and self._scroll_sample_ok
        if allowed:
            allowed = reference_drop_allowed(widget, payload, mode="reference")
        projection = layout.projection
        text = projection.display_text
        mx, my = imgui.get_mouse_pos()
        if layout.line_ranges:
            insert_char = _char_index_from_prompt_pointer(
                text, layout.line_ranges, layout.text_min, layout.line_height,
                layout.inner_max_x, mx, my, layout.token_spans,
            )
        else:
            insert_char = len(text)
        raw_insert = projection.display_to_raw(max(0, min(insert_char, len(text))), "nearest")
        raw_text = str(self._desc.value)
        prompt_adapter = self._desc.adapter

        def valid() -> bool:
            return (wrapper.get_prompt_asset_widget() is widget
                    and self._desc.adapter is prompt_adapter and str(self._desc.value) == raw_text)

        def freeze() -> "Callable[[], bool]":
            reference_valid = freeze_reference_destination(app, widget) if widget is not None else lambda: False
            return lambda: valid() and reference_valid()

        def insert(asset):
            assets = asset if isinstance(asset, tuple) else (asset,)
            token = " ".join(reference_token(item) for item in assets)
            try:
                self._desc.value = raw_text[:raw_insert] + token + raw_text[raw_insert:]
                self._finish_programmatic_input_edit(raw_insert + len(token))
                wrapper.persist_state()
            except Exception:
                self._desc.value = raw_text
                self._finish_programmatic_input_edit(raw_insert)
                raise

        def accept(value):
            if widget is None or not valid():
                return False
            return drop_reference_asset(
                app, widget, value, mode="reference", on_added=insert, valid=valid,
            )

        get_asset_drag(app).register_target(
            f"prompt:{id(self)}", layout.input_min, layout.input_max,
            reference_drop_label(widget, payload, mode="reference") if widget is not None else _T("Drop not supported"),
            accept, accepts=allowed, priority=30,
            freeze=freeze, materials=True,
        )

    def _draw_picker_pin_button(self, pinned: bool, app: App):
        size = max(24.0, imgui.get_text_line_height() + 6.0)
        width = imgui.get_content_region_avail()[0]
        start = imgui.get_cursor_screen_pos()
        title_width = max(1, width - size - 8)
        _, delta = draw_window_drag_handle("##PromptPickerDrag", (title_width, size))
        if delta != (0.0, 0.0):
            self._move_picker_window(app, pinned, delta)
        draw_ellipsized_text(imgui.get_window_draw_list(), start,
            (start[0] + title_width, start[1] + size), _T("Insert assets"), get_theme().palette.text)
        imgui.set_cursor_screen_pos((start[0] + width - size, start[1]))
        closed = draw_header_close_button("##PromptPickerClose", size)
        imgui.set_cursor_screen_pos((start[0], start[1] + size + imgui.get_style().item_spacing[1]))
        return closed, None

    def _draw_current_reference_section(self, wrapper: "StudioWrapper", height: float | None = None):
        """当前参考块: 当前模型已有的参考 (与 Ctrl+数字 同一列表), 点击插入其 @ 引用。"""
        from ..gui.mention_picker import ReferenceRow, draw_reference_block

        assets = [asset for asset in wrapper.get_prompt_asset_list() if _asset_display_index(asset) > 0]
        if assets:
            self.refresh_reference_display_labels(wrapper.get_prompt_asset_list())
        from ..gui.hover_media import HoverMedia

        rows = []
        for asset in assets:
            path = str(getattr(asset, "preview_path", "") or getattr(asset, "path", "") or "")
            token = _build_asset_token(asset)
            label = self._reference_display_labels.get(token) or token
            name = str(getattr(asset, "name", "") or Path(path).name)
            kind = str(getattr(getattr(asset, "media_type", None), "value", "") or "image")
            rows.append(ReferenceRow(
                label=label, subtitle=name, thumb_path=path,
                hover=HoverMedia(path=str(getattr(asset, "path", "") or ""), kind=kind if kind in {"image", "video"} else "file",
                                 title=name, details=label, preview_path=str(getattr(asset, "preview_path", "") or ""),
                                 key=f"prompt_ref:{getattr(asset, 'id', label)}"),
            ))
        index = draw_reference_block(rows, id_prefix="PromptRef", height=height, app=self._picker_app)
        return assets[index] if index is not None else None

    def _apply_picker_intent(
        self,
        intent: PromptPickerIntent,
        picker_position: tuple[float, float] | None,
        picker_size: tuple[float, float] | None = None,
    ) -> None:
        if intent is PromptPickerIntent.PIN:
            self._picker_mode = PromptPickerMode.PINNED
            self._pinned_picker_pos = picker_position
            self._pinned_picker_size = picker_size
            self._transient_picker_pos = None
            self._transient_picker_size = None
            self._place_pinned_picker_once = True
            self._resize_pinned_picker_once = True
        elif intent is PromptPickerIntent.UNPIN:
            self._picker_mode = PromptPickerMode.CLOSED
            self._pinned_picker_pos = None
            self._pinned_picker_size = None
            self._place_pinned_picker_once = False
            self._resize_pinned_picker_once = False
            self._picker_layout_cache = None

    def _commit_picker_selection(
        self,
        wrapper: "StudioWrapper",
        app: App,
        selection: PromptPickerSelection,
    ) -> None:
        """Apply one picker result after all picker ImGui scopes are closed."""
        if not self._picker_valid():
            app.push_error_message(_T("Reference destination changed; select assets again"))
            self._request_transient_picker_close()
            return
        if selection.list_asset is not None:
            self._insert_popup_asset(selection.list_asset)
            return
        if selection.payload is None:
            source_kind, source_id = selection.library_source
            self._pick_library_source(wrapper, app, source_kind, source_id)
            return
        widget = wrapper.get_prompt_asset_widget()
        if widget is None:
            return
        raw = str(self._desc.value)
        insert_at = self._insert_raw_index
        insert_at = len(raw) if insert_at is None else max(0, min(insert_at, len(raw)))
        tail = self._asset_picker.query_end if self._asset_picker is not None else insert_at
        valid = self._picker_valid

        def unchanged() -> bool:
            return valid() and str(self._desc.value) == raw

        def inserted(asset) -> None:
            assets = asset if isinstance(asset, tuple) else (asset,)
            token = " ".join(reference_token(item) for item in assets)
            try:
                self._desc.value = raw[:insert_at] + token + raw[tail:]
                wrapper.persist_state()
            except Exception:
                self._desc.value = raw
                raise
            self._finish_programmatic_input_edit(insert_at + len(token))

        if drop_reference_asset(app, widget, selection.payload, mode="reference", on_added=inserted, valid=unchanged):
            self._request_transient_picker_close()
        else:
            app.push_error_message(_T("Some assets are incompatible or the reference limit is reached"))

    def _prepare_pinned_picker_position(self, popup_size, safe) -> None:
        position = self._pinned_picker_pos
        if position is None:
            return
        corrected = clamp_pos(position, popup_size, safe) if safe is not None else position
        if self._place_pinned_picker_once or corrected != position:
            imgui.set_next_window_pos(corrected, imgui.Cond.ALWAYS)
        self._pinned_picker_pos = corrected

    def _move_picker_window(
        self,
        app: App,
        pinned: bool,
        delta: tuple[float, float],
    ) -> None:
        position_attr = "_pinned_picker_pos" if pinned else "_transient_picker_pos"
        size_attr = "_pinned_picker_size" if pinned else "_transient_picker_size"
        current = getattr(self, position_attr) or tuple(imgui.get_window_pos())
        size = getattr(self, size_attr) or tuple(imgui.get_window_size())
        next_position = (
            float(current[0]) + float(delta[0]),
            float(current[1]) + float(delta[1]),
        )
        safe = self._picker_safe_rect(app)
        if safe is not None:
            next_position = clamp_pos(next_position, size, safe)
        setattr(self, position_attr, next_position)
        if pinned:
            self._place_pinned_picker_once = True

    @staticmethod
    def _picker_safe_rect(app: App):
        screen_width = float(getattr(app, "screen_width", 0.0) or 0.0)
        screen_height = float(getattr(app, "screen_height", 0.0) or 0.0)
        if screen_width <= 0.0 or screen_height <= 0.0:
            return None
        return get_viewport_safe_rect(
            screen_width,
            screen_height,
            app.screen_scale,
            area_origin=True,
        )

    def _resize_picker_window(
        self,
        app: App,
        dx: float,
        dy: float,
        pinned: bool,
        *,
        left: bool = False,
        right: bool = False,
        top: bool = False,
        bottom: bool = False,
    ) -> None:
        safe = self._picker_safe_rect(app)
        if safe is None:
            return
        position_attr = "_pinned_picker_pos" if pinned else "_transient_picker_pos"
        size_attr = "_pinned_picker_size" if pinned else "_transient_picker_size"
        position = getattr(self, position_attr) or tuple(imgui.get_window_pos())
        size = getattr(self, size_attr) or tuple(imgui.get_window_size())
        min_size = (
            min(280.0 * GLOBAL_SCALE, max(1.0, safe.width)),
            min(280.0 * GLOBAL_SCALE, max(1.0, safe.height)),
        )
        x0, y0 = position
        x1, y1 = x0 + size[0], y0 + size[1]
        if left:
            x0 = min(max(x0 + dx, safe.x_min), x1 - min_size[0])
        if right:
            x1 = max(min(x1 + dx, safe.x_max), x0 + min_size[0])
        if top:
            y0 = min(max(y0 + dy, safe.y_min), y1 - min_size[1])
        if bottom:
            y1 = max(min(y1 + dy, safe.y_max), y0 + min_size[1])
        clamped_pos, clamped_size = clamp_size(
            (x0, y0),
            (x1 - x0, y1 - y0),
            safe,
            min_size=min_size,
        )
        setattr(self, position_attr, clamped_pos)
        setattr(self, size_attr, clamped_size)
        if pinned:
            self._resize_pinned_picker_once = True

    def _draw_picker_resize_handles(self, app: App, pinned: bool) -> None:
        draw_window_resize_handles(
            "##PromptPicker",
            lambda delta, edges: self._resize_picker_window(
                app,
                delta[0],
                delta[1],
                pinned,
                **{edge: True for edge in edges},
            ),
        )

    @with_picker_overlay_scope
    def draw_pick_popup(self, wrapper: "StudioWrapper", app: App) -> None:
        self.sync_prompt_popup_state()
        self._complete_transient_picker_close()
        self._activate_pending_picker_open()
        self.sync_prompt_popup_state()

        if not self._picker_pinned and not self._transient_picker_open:
            if self._asset_picker is not None:
                self._asset_picker.close()
                self._asset_picker = None
            end_session = getattr(
                getattr(app, "asset_library_ui", None),
                "end_quick_library_session",
                None,
            )
            if callable(end_session):
                end_session()
            self._draw_compatibility_popup(wrapper, app)
            return

        # Lazy import resolves the reference UI / browser / descriptor cycle.
        from ..component.asset_picker import AssetPicker

        self._picker_app = app
        if self._asset_picker is None:
            self._asset_picker = AssetPicker(app)
            widget = wrapper.get_prompt_asset_widget()
            adapter = self._desc.adapter
            raw = str(self._desc.value)
            start = self._insert_raw_index
            if start is None:
                start = self._input_cursor_raw or len(raw)
            self._asset_picker.bind_query(raw, start, self._input_cursor_raw or start + 1)
            query_picker = self._asset_picker
            references_valid = freeze_reference_destination(app, widget) if widget is not None else lambda: False
            self._picker_valid = lambda: (references_valid() and self._desc.adapter is adapter
                and wrapper.get_prompt_asset_widget() is widget
                and query_picker.query_matches(str(self._desc.value)))
        picker = self._asset_picker
        if not picker.sync_query(str(self._desc.value)):
            self._request_transient_picker_close()
            self._complete_transient_picker_close()
            picker.close()
            self._asset_picker = None
            return
        target = self._asset_target(wrapper)
        picker.accepted = tuple(kind.value for kind in target.accepted_media_types) if target else ()
        payload = picker.draw(accept=bool(
            not app.ime_preedit_text(self._input_item_id)
            and (imgui.is_key_pressed(imgui.Key.KEY_ENTER, repeat=False)
                 or imgui.is_key_pressed(imgui.Key.KEY_KEYPAD_ENTER, repeat=False))))
        rect = picker.window.rect
        self._picker_layout_cache = ((rect[0], rect[1]), (rect[0] + rect[2], rect[1] + rect[3])) if rect else None
        if payload is not None:
            self._commit_picker_selection(wrapper, app, PromptPickerSelection(payload=payload))
        if picker.cancelled:
            self._picker_pinned = False
            self._request_transient_picker_close()
            self._request_prompt_refocus()
        self._complete_transient_picker_close()
        if not self._picker_pinned and not self._transient_picker_open:
            picker.close()
            self._asset_picker = None
            app.asset_library_ui.end_quick_library_session()
        self._draw_compatibility_popup(wrapper, app)

    # ---- 高亮 / token 拖拽 / hover tooltip 主入口 ------------------------

    def draw_overlay(
        self,
        wrapper: "StudioWrapper",
        app: App,
        layout: PromptFrameLayout,
    ) -> None:
        self._register_asset_drop_target(wrapper, app, layout)
        projection = layout.projection
        inp_rmin = layout.input_min
        inp_rmax = layout.input_max
        display_text = projection.display_text
        if not display_text or not projection.tokens:
            return
        bindings_by_id = {binding.id: binding for binding in wrapper.get_asset_bindings()}
        if not layout.line_ranges:
            return
        theme = get_theme()
        drag_span_start = self._drag_src
        dragging = drag_span_start is not None and imgui.is_mouse_down(imgui.MouseButton.LEFT)
        dl = imgui.get_window_draw_list()

        def _reference_match(token: PromptInlineToken):
            if token.kind != "reference":
                return None
            return PROMPT_AT_IMAGE_REF_RE.fullmatch(token.canonical_text)

        def _token_rgb(token: PromptInlineToken) -> Tuple[float, float, float]:
            return reference_token_rgb(token, theme.palette.accent)

        # 1) 填色 / 边框 / hover 检测
        imgui.push_clip_rect(inp_rmin, inp_rmax, True)
        hovered_ref: tuple[MediaType, int] | None = None
        hovered_binding: PromptAssetBinding | None = None
        hovered_anchor: HoverRect | None = None
        token_hover_allowed = self._prompt_window_owns_pointer()
        for token in projection.tokens:
            ts, te = token.label_start, token.label_end
            tr, tg, tb = _token_rgb(token)
            hi_fill = imgui.get_color_u32((tr, tg, tb, 0.22))
            hi_border = imgui.get_color_u32((tr, tg, tb, 0.95))
            hi_drag = imgui.get_color_u32((tr, tg, tb, 0.55))
            for ra, rb in _screen_rects_for_span(
                display_text,
                layout.line_ranges,
                ts,
                te,
                layout.text_min,
                layout.line_height,
            ):
                is_src = (
                    dragging
                    and drag_span_start is not None
                    and drag_span_start[0] == token.raw_start
                    and drag_span_start[1] == token.raw_end
                )
                fill = hi_drag if is_src else hi_fill
                rounding = 3.0 if token.kind == "reference" else 4.0
                smooth_fill = globals().get("draw_smooth_rect_filled")
                smooth_stroke = globals().get("draw_smooth_rect")
                if callable(smooth_fill) and callable(smooth_stroke):
                    smooth_fill(dl, ra, rb, fill, rounding, target="controls")
                    smooth_stroke(dl, ra, rb, hi_border, rounding, 1.0, target="controls")
                else:
                    dl.add_rect_filled(ra, rb, fill, rounding)
                    try:
                        dl.add_rect(ra, rb, hi_border, rounding, thickness=1.0)
                    except TypeError:
                        # Older draw-list doubles expose thickness positionally.
                        dl.add_rect(ra, rb, hi_border, rounding, 1.0)
                if (
                    token_hover_allowed
                    and not dragging
                    and imgui.is_mouse_hovering_rect(ra, rb, clip=False)
                ):
                    match = _reference_match(token)
                    binding = bindings_by_id.get(token.binding_id) if token.binding_id else None
                    if binding is not None:
                        if hovered_binding is None:
                            hovered_binding = binding
                            hovered_anchor = HoverRect(ra, rb)
                    elif match is not None and hovered_ref is None:
                        hovered_ref = (_media_type_from_ref_match(match), _index_from_ref_match(match))
                        hovered_anchor = HoverRect(ra, rb)
                    imgui.set_mouse_cursor(imgui.MouseCursor.HAND)

        # 2) 拖拽期间：caret 用源 token 颜色
        if dragging and drag_span_start is not None:
            mx, my = imgui.get_mouse_pos()
            ins_prev = _char_index_from_prompt_pointer(
                display_text,
                layout.line_ranges,
                layout.text_min,
                layout.line_height,
                layout.inner_max_x,
                mx,
                my,
                layout.token_spans,
            )
            cx, y0, y1 = _screen_caret_bar_for_insert_index(
                display_text,
                layout.line_ranges,
                layout.text_min,
                layout.line_height,
                layout.inner_max_x,
                ins_prev,
            )
            source_token = projection.token_for_raw_span(*drag_span_start)
            cr, cg, cb = _token_rgb(source_token) if source_token is not None else theme.palette.accent[:3]
            pulse = 0.7 + 0.3 * math.sin(imgui.get_time() * 7.0)
            col_glow = imgui.get_color_u32((cr, cg, cb, 0.4 * pulse))
            col_main = imgui.get_color_u32((cr, cg, cb, min(1.0, pulse)))
            dl.add_line((cx, y0), (cx, y1), col_glow, 5.0)
            dl.add_line((cx, y0), (cx, y1), col_main, 2.25)
            dl.add_circle_filled((cx, y0), 3.5, col_main, 12)
        imgui.pop_clip_rect()

        # 3) token 区域用 invisible_button 接管点击拖动
        # Pre-input geometry owns token presses. Do not submit hit items here:
        # ItemSize would feed token rectangles back into parent layout.

        # 4) drag 状态机：rel → 移动 token；下/up 中 → 显示拖动 tooltip
        drag_span = self._drag_src
        if drag_span is not None:
            ts, te = drag_span
            source_token = projection.token_for_raw_span(ts, te)
            if source_token is None:
                self._drag_src = None
                drag_span = None
            elif imgui.is_mouse_released(imgui.MouseButton.LEFT):
                mx, my = imgui.get_mouse_pos()
                fx, fy = self._drag_from
                self._drag_from = (mx, my)
                moved_sqr = (mx - fx) ** 2 + (my - fy) ** 2
                # A release without a live scroll sample cannot map the pointer
                # to a trustworthy insertion index; drop the gesture instead of
                # moving the token through stale geometry.
                if moved_sqr >= 9.0 and self._scroll_sample_ok:
                    display_insert = _char_index_from_prompt_pointer(
                        display_text,
                        layout.line_ranges,
                        layout.text_min,
                        layout.line_height,
                        layout.inner_max_x,
                        mx,
                        my,
                        layout.token_spans,
                    )
                    raw_insert = projection.display_to_raw(display_insert, "nearest")
                    io = imgui.get_io()
                    new_s = move_prompt_token(projection.raw_text, ts, te, raw_insert,
                                              copy=bool(io.key_ctrl or io.key_shift))
                    if new_s != projection.raw_text:
                        self._desc.value = new_s
                self._drag_src = None
            elif not imgui.is_mouse_down(imgui.MouseButton.LEFT):
                self._drag_src = None
            else:
                tr, tg, tb = _token_rgb(source_token)
                imgui.push_style_var(imgui.StyleVar.WINDOW_ROUNDING, theme.radius.card)
                imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (10, 8))
                with tooltip_window():
                    imgui.text_colored((tr, tg, tb, 1.0), source_token.label)
                    imgui.text_colored((0.75, 0.75, 0.75, 1.0), _T(
                        "Drag to copy in prompt" if imgui.get_io().key_ctrl or imgui.get_io().key_shift
                        else "Drag to move in prompt"))
                    imgui.text_colored((0.6, 0.6, 0.6, 1.0), _T("Hold Ctrl or Shift to copy"))
                    imgui.text_colored((tr, tg, tb, 0.95), _T("Release to drop token here"))
                imgui.pop_style_var(2)

        sp = imgui.get_style().item_spacing
        imgui.set_cursor_screen_pos((inp_rmin[0], inp_rmax[1] + sp[1]))

        # 5) 单 token hover preview tooltip
        if not hover_preview_allowed():
            return
        if hovered_binding is not None:
            binding_asset = _resolve_binding_preview_asset(wrapper, hovered_binding)
            if binding_asset is None:
                safe = get_viewport_safe_rect(
                    app.screen_width,
                    app.screen_height,
                    app.screen_scale,
                    area_origin=False,
                )
                draw_text_tooltip(
                    app,
                    hovered_binding.display_name,
                    (
                        _T("Reusable asset binding"),
                        _T("%d managed reference(s)") % len(hovered_binding.refs),
                    ),
                    auto_width=True,
                    anchor=hovered_anchor,
                    safe_rect=safe,
                    hover_key=f"prompt_binding:{hovered_binding.id}",
                    hover_delay_ms=0.0,
                )
            else:
                self._draw_ref_tooltip(app, binding_asset, hovered_anchor)
            return
        if hovered_ref is None:
            return
        asset = _resolve_prompt_asset(wrapper, hovered_ref[0], hovered_ref[1])
        if asset is None:
            safe = get_viewport_safe_rect(
                app.screen_width,
                app.screen_height,
                app.screen_scale,
                area_origin=False,
            )
            draw_text_tooltip(
                app,
                _T("No reference asset matches this token"),
                auto_width=True,
                anchor=hovered_anchor,
                safe_rect=safe,
                hover_key=f"prompt_missing:{hovered_ref[0].value}:{hovered_ref[1]}",
                hover_delay_ms=0.0,
            )
            return
        self._draw_ref_tooltip(app, asset, hovered_anchor)

    def _draw_ref_tooltip(
        self,
        app: App,
        asset: "ImageAsset | MediaAsset",
        anchor: HoverRect | None,
    ) -> None:
        """与参考图单元 hover 类似：大图预览 + 名称与尺寸(渲染占位仅显示说明与占位图)。"""
        is_render = asset.source_type.is_render_source
        if is_render:
            draw_virtual_source_tooltip(app, asset, _T, anchor=anchor)
            return

        icon = self._resolve_ref_tooltip_icon(asset, is_render)
        ref_tok = _build_asset_ref(asset)
        if not isinstance(asset, MediaAsset) or asset.media_type == MediaType.IMAGE:
            from ..descriptors.images import AppHelperDraw

            tex = TexturePool.get_tex(icon)
            title = asset.name or (Path(asset.path).stem if asset.path else "")
            AppHelperDraw.draw_image_preview_tooltip(
                app,
                icon,
                title,
                details=f"{ref_tok} · {tex.width}x{tex.height}",
                button_id=f"##PromptRefPreview_{asset.id}",
                anchor=anchor,
                preferred="BELOW",
                hover_key=f"prompt_asset:{asset.id}",
                hover_delay_ms=0.0,
            )
            return

        hover_key = f"prompt_asset:{asset.id}"

        def draw_media_hover() -> None:
            safe = get_viewport_safe_rect(
                app.screen_width,
                app.screen_height,
                app.screen_scale,
                area_origin=False,
            )
            style = imgui.get_style()
            line_height = imgui.get_text_line_height()
            line_step = imgui.get_text_line_height_with_spacing()
            content_gap = style.frame_padding[1] + style.item_spacing[1] * 2.0
            line_count = 1 + bool(asset.path)
            texture_size = (72.0, 72.0)
            tooltip_layout = _prompt_ref_tooltip_layout(
                texture_size,
                (safe.width, safe.height),
                1.0,
                line_count,
                line_step,
                line_height,
                content_gap,
                allow_upscale=False,
            )
            if tooltip_layout is None:
                return
            overlay_size, preview_size = tooltip_layout
            if not self._set_hover_overlay_position(
                app,
                anchor,
                overlay_size,
                hover_key=hover_key,
                hover_delay_ms=0.0,
            ):
                return
            content_width = max(
                1.0,
                overlay_size[0] - _PROMPT_REF_TOOLTIP_PADDING * 2.0,
            )
            imgui.push_style_var(
                imgui.StyleVar.WINDOW_ROUNDING,
                get_theme().radius.card,
            )
            imgui.push_style_var(
                imgui.StyleVar.WINDOW_PADDING,
                (_PROMPT_REF_TOOLTIP_PADDING, _PROMPT_REF_TOOLTIP_PADDING),
            )
            imgui.set_next_window_size(overlay_size, imgui.Cond.ALWAYS)
            with tooltip_window():
                self._draw_media_ref_tooltip(
                    icon,
                    preview_size,
                    asset,
                    ref_tok,
                    content_width,
                )
            imgui.pop_style_var(2)

        request_custom_hover(
            draw_media_hover,
            reject=lambda: clear_hover_delay(app, hover_key),
        )

    @staticmethod
    def _set_hover_overlay_position(
        app: App,
        anchor: HoverRect | None,
        overlay_size: tuple[float, float],
        *,
        preferred: str = "BELOW",
        hover_key: str = "prompt_reference",
        hover_delay_ms: float = 0.0,
    ) -> bool:
        if anchor is None:
            return False
        safe = get_viewport_safe_rect(
            app.screen_width,
            app.screen_height,
            app.screen_scale,
            area_origin=False,
        )
        return prepare_hover_window(
            app,
            anchor=anchor,
            overlay_size=overlay_size,
            safe_rect=safe,
            hover_key=hover_key,
            hover_delay_ms=hover_delay_ms,
            preferred=preferred,
        )

    @staticmethod
    def _resolve_ref_tooltip_icon(asset: "ImageAsset | MediaAsset", is_render: bool) -> int:
        if is_render:
            return TexturePool.get_tex_id(_render_source_icon_key(asset))
        if isinstance(asset, MediaAsset) and asset.media_type != MediaType.IMAGE:
            icon_key = "material_symbols/graphic_eq" if asset.media_type == MediaType.AUDIO else "generation/video"
            return TexturePool.get_tex_id(icon_key)
        ap = asset.path or ""
        return TexturePool.get_tex_id(ap) if ap and Path(ap).exists() else TexturePool.get_tex_id("media/new")

    @staticmethod
    def _draw_media_ref_tooltip(
        icon: int,
        preview_size: tuple[float, float],
        asset: MediaAsset,
        ref_tok: str,
        content_width: float,
    ) -> None:
        theme = get_theme()
        file_name = asset.name or (Path(asset.path).name if asset.path else "")
        _draw_prompt_ref_tooltip_line(
            f"{ref_tok} {file_name}",
            content_width,
            theme.palette.text,
        )
        if asset.path:
            _draw_prompt_ref_tooltip_line(
                asset.path,
                content_width,
                theme.palette.text,
            )
        imgui.dummy((0, imgui.get_style().frame_padding[1]))
        imgui.image(icon, preview_size)
