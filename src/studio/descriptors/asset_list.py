from __future__ import annotations

from enum import Enum
import math
import re
import time

from typing import TYPE_CHECKING, Any, NamedTuple, Callable, Iterator

from slimgui import imgui

from .base import WidgetDescriptor
from ...i18n import _T
from ..core.image_asset import IMAGE_REF_ALIASES
from ..core.media_asset import MEDIA_REF_LABELS, MediaType
from ..assets.bindings import (
    asset_binding_for_list_asset,
    managed_asset_for_list_asset,
)
from ..gui.app.themes import get_theme
from ..gui.app.themes.const import _TRANSPARENT
from ..gui.app.themes.presentation import is_palette_theme
from ..gui.controls import Box, BoxStyle
from ..gui.paint import draw_ellipsized_text, draw_smooth_rect, draw_smooth_rect_filled
from ..gui.texture import TexturePool
from ..gui.widgets import mouse_hovering_rect
from ...utils import get_pref
from ...utils.render import display_frame_range_for_asset

if TYPE_CHECKING:
    from ..studio import AIStudio, StudioWrapper
    from ..gui.app.themes.base import Theme
    from ..gui.app.themes.scheme import Color


# The default matches the 88 px tool tiles below every reference grid, so the add cell lines up with them.
_ASSET_CELL_SIZE = 88.0
ASSET_CELL_ROUNDING = 8.0
ASSET_LABEL_ROUNDING = 5.0
ASSET_LABEL_MIN_SIZE = 70.0
VIRTUAL_ASSET_ICON_OFFSET_Y = -4.0
_ASSET_CELL_SIZE_MIN = 60
_ASSET_CELL_SIZE_MAX = 200
# Public bounds for controls that edit ``reference_asset_cell_size`` outside the grid.
REFERENCE_CELL_SIZE_DEFAULT = int(_ASSET_CELL_SIZE)
REFERENCE_CELL_SIZE_MIN = _ASSET_CELL_SIZE_MIN
REFERENCE_CELL_SIZE_MAX = _ASSET_CELL_SIZE_MAX
_ASSET_CELL_RESIZE_SENSITIVITY = 0.35
_ASSET_CELL_WHEEL_STEP = 5
_ADD_ICON_CONTENT_CENTER_OFFSET_Y = 58.0 / 512.0
_CELL_BAR_TEXT_HORIZONTAL_PADDING = 18.0
# Seconds between on-disk checks of the files behind displayed thumbnails.
_SOURCE_POLL_INTERVAL = 1.0


def asset_cell_rounding(size: float, theme=None) -> float:
    """Resolve asset-card radius from the theme with a geometry-safe cap."""
    active_theme = theme if theme is not None else get_theme()
    return min(float(size) * 0.5, max(ASSET_CELL_ROUNDING, active_theme.radius.control))


def asset_label_rounding(size: float, theme=None) -> float:
    """Keep the asset caption related to, but tighter than, its parent card."""
    active_theme = theme if theme is not None else get_theme()
    return min(float(size) * 0.5, max(ASSET_LABEL_ROUNDING, active_theme.radius.control_inner))


def reference_bar_colors(theme: Theme, *, add: bool = False) -> tuple[Color, Color]:
    """Caption bar fill and ink for reference cells.

    Neon keeps its authored primary bars. Palette themes reserve the primary
    color for the panel's one main action: the Add cell carries a quiet label
    and asset names sit on a dark caption plate that reads over any image.
    """
    if not is_palette_theme(theme):
        primary = theme.controls.buttons.primary
        return primary.fill.normal, primary.label.normal
    palette = theme.palette
    if add:
        return _TRANSPARENT, palette.text_muted
    return (*palette.bg_base[:3], .78), palette.text

# Bottom-left media-type badge on thumbnails: a dark plate tinted with the type
# color, a rim of that color and a filled glyph in it. The colors are the
# theme's ``skins.asset_type``; the plate stays dark enough to read over bright,
# dark and busy thumbnails, like the count badge in the opposite corner.
ASSET_BADGE_SIZE_FACTOR = 0.26
ASSET_BADGE_SIZE_MIN = 14.0
ASSET_BADGE_SIZE_MAX = 30.0
ASSET_BADGE_MARGIN = 5.0
ASSET_BADGE_CAPTION_GAP = 3.0
ASSET_BADGE_ROUNDING_FACTOR = 0.27
_ASSET_BADGE_GLYPH_FACTOR = 0.68
_ASSET_BADGE_PLATE = (0.07, 0.07, 0.08, 0.90)
_ASSET_BADGE_TINT = 0.24
_ASSET_BADGE_RIM_ALPHA = 0.50
_ASSET_BADGE_SHADOW = (0.0, 0.0, 0.0, 0.35)
# The neutral edge of the count badge, which shares the type badge's geometry.
_ASSET_BADGE_OUTLINE_COLOR = (0.0, 0.0, 0.0, 0.30)
# Mirrors CustomWidgets.draw_cell_bottom_bar: bar sits 5px above the cell
# bottom and is one content-font line plus 2px tall.
_CELL_BAR_BOTTOM_PADDING = 5.0
_CELL_BAR_HEIGHT_EXTRA = 2.0

# Filled glyph per type: its texture and the transparent margin the texture
# leaves around the glyph, cropped so every glyph fills the same box. Video
# draws its play triangle as a primitive.
ASSET_TYPE_BADGE_GLYPHS: dict[str, tuple[str | None, float]] = {
    "image": ("material_symbols/image", 0.125),
    "video": (None, 0.0),
    "model": ("generation/model", 0.0),
    "splat": ("material_symbols/scatter_plot", 0.125),
    "material": ("generation/material", 0.083),
    "audio": ("material_symbols/graphic_eq", 0.083),
    "group": ("material_symbols/dashboard_customize", 0.125),
    "text": ("generation/text", 0.0625),
}

# Library cards: a name strip along the bottom, the type badge centered on it.
ASSET_CARD_STRIP_HEIGHT = 28.0
ASSET_CARD_BADGE_SIZE = 22.0
_ASSET_CARD_TEXT_INSET = 7.0
_ASSET_CARD_TEXT_GAP = 5.0
_ASSET_CARD_STRIP_FILL = (0.0, 0.0, 0.0, 0.72)


class PreparedAssetTypeBadge(NamedTuple):
    """Resolved badge colors, geometry and texture, reusable by many draw-list submissions."""

    size: float
    corner_inset: float
    rounding: float
    glyph_inset: float
    icon_tex_id: int | None
    uv_margin: float
    fill_u32: int
    rim_u32: int
    shadow_u32: int
    shadow_offset: float
    icon_u32: int
    outline_u32: int


def format_reference_caption(title: str, note: str) -> str:
    title = " ".join(str(title).split())
    note = " ".join(str(note).split())
    if title and note:
        return f"{title} · {note}"
    return title or note


def compact_reference_label(reference: str) -> str:
    """Use the prompt reference label without storage-only square brackets."""
    value = " ".join(str(reference).split())
    if len(value) >= 2 and value.startswith("[") and value.endswith("]"):
        return value[1:-1]
    return value


# Reference markers keep their stored label ("[图片1]") for prompts and models;
# only what the interface shows follows the interface language.
_REFERENCE_KIND_MESSAGES: dict[str, str] = {
    **{label: "Image {index}" for label in (*IMAGE_REF_ALIASES, *MEDIA_REF_LABELS[MediaType.IMAGE])},
    **{label: "Video {index}" for label in MEDIA_REF_LABELS[MediaType.VIDEO]},
    **{label: "Audio {index}" for label in MEDIA_REF_LABELS[MediaType.AUDIO]},
}
_REFERENCE_MARKER = re.compile(r"(\D+?)(\d+)")


def localized_reference_label(reference: str, translate: Callable[[str], str] = _T) -> str:
    """Show a canonical marker such as ``[图片1]`` in the interface language."""
    compact = compact_reference_label(reference)
    match = _REFERENCE_MARKER.fullmatch(compact)
    message = _REFERENCE_KIND_MESSAGES.get(match.group(1)) if match else None
    if message is None:
        return compact
    return translate(message).format(index=int(match.group(2)))


def reference_display_label(
    binding: Any,
    canonical_reference: str,
    *,
    asset: Any = None,
    translate=None,
) -> str:
    """Show the semantic label for virtual sources and direct/library references."""
    source_type = getattr(asset, "source_type", None)
    if bool(getattr(source_type, "is_render_source", False)):
        source_value = str(getattr(source_type, "value", source_type) or "")
        display_name = str(getattr(source_type, "display_name", "") or "")
        translate_text = translate if callable(translate) else lambda value: value
        if source_value == "video_frame_range":
            frame_start, frame_end = display_frame_range_for_asset(asset)
            return f"{translate_text('Frame Range')}:{frame_start}-{frame_end}"
        translated_name = translate_text(display_name)
        if source_value == "frame":
            return f"{translated_name}:{int(getattr(asset, 'frame', 0) or 0)}"
        return translated_name

    display_name = (
        str(getattr(binding, "display_name", "") or "").strip()
        if binding is not None
        else ""
    )
    return display_name or localized_reference_label(
        canonical_reference, translate if callable(translate) else _T)


def frame_range_cell_label(
    asset: Any,
    cell_size: float,
    translate,
    measure_text,
) -> str:
    """Prefer the frame bounds, then fall back to the inclusive frame count."""
    frame_start, frame_end = display_frame_range_for_asset(asset)
    range_label = f"{frame_start}-{frame_end}"
    frame_count = max(0, frame_end - frame_start + 1)
    count_label = translate("%d frames") % frame_count
    available = max(0.0, float(cell_size) - _CELL_BAR_TEXT_HORIZONTAL_PADDING)
    if float(measure_text(range_label)) <= available:
        return range_label
    if float(measure_text(count_label)) <= available:
        return count_label
    return str(frame_count)


def hover_preview_allowed() -> bool:
    """Keep hover media from covering or disrupting an active mouse gesture."""
    return not imgui.is_mouse_down(imgui.MouseButton.LEFT)


def prompt_shortcut_modifier(input_active: bool) -> str | None:
    """Return the exclusive prompt shortcut modifier while its input is active."""
    if not input_active:
        return None
    io = imgui.get_io()
    ctrl = bool(getattr(io, "key_ctrl", False))
    alt = bool(getattr(io, "key_alt", False))
    if ctrl == alt:
        return None
    return "ctrl" if ctrl else "alt"


def _calc_asset_grid(
    available_width: float,
    item_count: int,
    max_gap: float,
    cell_size: float = _ASSET_CELL_SIZE,
) -> tuple[int, float, float]:
    cell_size = max(1.0, float(cell_size))
    if item_count <= 0:
        return (0, cell_size, 0.0)
    columns = max(
        1,
        min(item_count, int(max(0.0, available_width) / cell_size)),
    )
    if columns == 1:
        return (columns, cell_size, 0.0)
    distributed_gap = max(
        0.0,
        (available_width - columns * cell_size) / (columns - 1),
    )
    return (columns, cell_size, min(max_gap, distributed_gap))


def _next_reference_cell_size(current: float, delta_y: float) -> int:
    value = current - delta_y * _ASSET_CELL_RESIZE_SENSITIVITY
    return int(round(max(_ASSET_CELL_SIZE_MIN, min(_ASSET_CELL_SIZE_MAX, value))))


def reference_cell_label(
    label: str,
    cell_size: float,
    *,
    show_names: bool,
    shortcut_active: bool,
) -> str:
    if shortcut_active:
        return label
    return label if show_names and cell_size >= ASSET_LABEL_MIN_SIZE else ""


def add_icon_offset_y(label: str, cell_size: float) -> float:
    """Center source_add's visible pixels when its caption bar is hidden."""
    return 0.0 if label else float(cell_size) * _ADD_ICON_CONTENT_CENTER_OFFSET_Y


def asset_type_badge_size(cell_size: float) -> float:
    """Scale the badge with the cell inside fixed pixel bounds."""
    return float(
        round(
            max(
                ASSET_BADGE_SIZE_MIN,
                min(ASSET_BADGE_SIZE_MAX, float(cell_size) * ASSET_BADGE_SIZE_FACTOR),
            )
        )
    )


def _draw_asset_badge_play_glyph(draw_list, badge_min, badge_max, color_u32) -> None:
    """Solid play triangle, nudged right so it reads optically centered."""
    size = badge_max[0] - badge_min[0]
    center_x = (badge_min[0] + badge_max[0]) * 0.5 + size * 0.04
    center_y = (badge_min[1] + badge_max[1]) * 0.5
    half_w = size * 0.20
    half_h = size * 0.23
    draw_list.add_triangle_filled(
        (center_x - half_w, center_y - half_h),
        (center_x - half_w, center_y + half_h),
        (center_x + half_w, center_y),
        color_u32,
    )


def prepare_asset_type_badge(
    media_type: Enum | str,
    cell_size: float,
    *,
    theme: Theme | None = None,
    size: float | None = None,
) -> PreparedAssetTypeBadge | None:
    """Resolve theme colors, geometry and texture once for repeated badges.

    ``size`` replaces the cell-relative size; unknown types, and themes without
    type colors, give None.
    """
    key = media_type.value if isinstance(media_type, Enum) else str(media_type)
    if key not in ASSET_TYPE_BADGE_GLYPHS:
        return None
    active_theme = theme if theme is not None else get_theme()
    colors = active_theme.skins.asset_type
    color = colors.of(key) if colors is not None else None
    if color is None:
        return None
    badge_size = float(size) if size is not None else asset_type_badge_size(cell_size)
    # Keep the badge's outer corner inside the parent's circular corner arc.
    parent_rounding = min(float(cell_size) * 0.5, max(0.0, float(active_theme.radius.card)))
    corner_inset = max(ASSET_BADGE_MARGIN, parent_rounding * (1.0 - 1.0 / math.sqrt(2.0)))
    plate = tuple(base + (tint - base) * _ASSET_BADGE_TINT for base, tint in zip(_ASSET_BADGE_PLATE[:3], color[:3]))
    icon_key, uv_margin = ASSET_TYPE_BADGE_GLYPHS[key]
    return PreparedAssetTypeBadge(
        size=badge_size,
        corner_inset=corner_inset,
        rounding=badge_size * ASSET_BADGE_ROUNDING_FACTOR,
        glyph_inset=badge_size * (1.0 - _ASSET_BADGE_GLYPH_FACTOR) * 0.5,
        icon_tex_id=TexturePool.get_tex_id(icon_key) if icon_key is not None else None,
        uv_margin=uv_margin,
        fill_u32=imgui.get_color_u32((*plate, _ASSET_BADGE_PLATE[3])),
        rim_u32=imgui.get_color_u32((*color[:3], _ASSET_BADGE_RIM_ALPHA)),
        shadow_u32=imgui.get_color_u32(_ASSET_BADGE_SHADOW),
        shadow_offset=max(1.0, round(badge_size * 0.05)),
        icon_u32=imgui.get_color_u32(color),
        outline_u32=imgui.get_color_u32(_ASSET_BADGE_OUTLINE_COLOR),
    )


def draw_asset_type_badge_at(draw_list, badge_min, badge: PreparedAssetTypeBadge) -> None:
    """Paint a prepared badge with its top-left corner at ``badge_min``."""
    x0, y0 = float(badge_min[0]), float(badge_min[1])
    x1, y1 = x0 + badge.size, y0 + badge.size
    offset = badge.shadow_offset
    draw_smooth_rect_filled(draw_list, (x0, y0 + offset), (x1, y1 + offset), badge.shadow_u32, badge.rounding,
                            target="controls")
    draw_smooth_rect_filled(draw_list, (x0, y0), (x1, y1), badge.fill_u32, badge.rounding, target="controls")
    draw_smooth_rect(draw_list, (x0, y0), (x1, y1), badge.rim_u32, badge.rounding, 1.0, target="controls")
    if badge.icon_tex_id is None:
        _draw_asset_badge_play_glyph(draw_list, (x0, y0), (x1, y1), badge.icon_u32)
        return
    inset, margin = badge.glyph_inset, badge.uv_margin
    draw_list.add_image(badge.icon_tex_id, (x0 + inset, y0 + inset), (x1 - inset, y1 - inset),
                        (margin, margin), (1.0 - margin, 1.0 - margin), col=badge.icon_u32)


def draw_prepared_asset_type_badge(
    draw_list,
    pmin,
    pmax,
    badge: PreparedAssetTypeBadge | None,
    *,
    caption_bar_height: float = 0.0,
) -> None:
    """Bottom-left of the cell; a visible caption bar pushes the badge up.

    With a caption the badge bottom sits ``ASSET_BADGE_CAPTION_GAP`` above the
    bar's top edge; without one it keeps the cell's inner padding.
    """
    if badge is None:
        return
    if caption_bar_height > 0.0:
        y1 = float(pmax[1]) - _CELL_BAR_BOTTOM_PADDING - float(caption_bar_height) - ASSET_BADGE_CAPTION_GAP
    else:
        y1 = float(pmax[1]) - badge.corner_inset
    draw_asset_type_badge_at(draw_list, (float(pmin[0]) + badge.corner_inset, y1 - badge.size), badge)


def draw_asset_type_badge(
    draw_list,
    app,
    pmin,
    pmax,
    media_type: Enum | str,
    cell_size: float,
    *,
    caption_visible: bool,
    prepared: PreparedAssetTypeBadge | None = None,
) -> None:
    """Paint the bottom-left media-type badge on a result thumbnail.

    Pure draw-list output drawn after the thumbnail image: the badge never
    submits an ImGui item, so clicks, drag-drop, and overlapping controls keep
    their hit areas. Without ``prepared`` the badge is resolved here; unknown
    types draw nothing.
    """
    badge = prepared if prepared is not None else prepare_asset_type_badge(media_type, cell_size)
    if badge is None:
        return
    caption_bar_height = 0.0
    if caption_visible:
        app.font_manager.push_content_font()
        caption_bar_height = imgui.get_font_size() + _CELL_BAR_HEIGHT_EXTRA
        app.font_manager.pop_font()
    draw_prepared_asset_type_badge(draw_list, pmin, pmax, badge, caption_bar_height=caption_bar_height)


def draw_asset_card_caption(
    draw_list,
    lo: tuple[float, float],
    hi: tuple[float, float],
    name: str,
    badge: PreparedAssetTypeBadge | None,
    *,
    show_name: bool,
    unit: float,
    text_color: Color,
) -> None:
    """A library card's name strip and type badge.

    The badge sits on the strip's center line, so it stays put when the strip
    appears on hover or selection and the name starts after it. Cards shorter
    than the strip show no badge.
    """
    strip = ASSET_CARD_STRIP_HEIGHT * unit
    if badge is not None and hi[1] - lo[1] < strip:
        badge = None
    inset = (strip - badge.size) * 0.5 if badge is not None else 0.0
    if show_name:
        top = max(lo[1], hi[1] - strip)
        draw_list.add_rect_filled((lo[0], top), hi, imgui.get_color_u32(_ASSET_CARD_STRIP_FILL))
        indent = inset + badge.size + _ASSET_CARD_TEXT_GAP * unit if badge is not None else _ASSET_CARD_TEXT_INSET * unit
        draw_ellipsized_text(draw_list, (lo[0] + indent, top), (hi[0] - 6 * unit, hi[1]), name, text_color,
                             align=(0, .5))
    if badge is not None:
        draw_asset_type_badge_at(draw_list, (lo[0] + inset, hi[1] - inset - badge.size), badge)


# Top-right result-count badge on multi-result thumbnails: a dark pill with a
# stacked-frames glyph and the count, readable on any thumbnail and distinct
# from the colored bottom-left media badge.
_ASSET_COUNT_BADGE_FILL = (0.0, 0.0, 0.0, 0.62)
_ASSET_COUNT_BADGE_INK = (1.0, 1.0, 1.0, 0.96)
_ASSET_COUNT_GLYPH_FACTOR = 0.44


def asset_count_badge_rect(
    pmin: tuple[float, float],
    pmax: tuple[float, float],
    badge: PreparedAssetTypeBadge,
    text_width: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Top-right pill rect sized to the glyph plus the count text."""
    pad = badge.size * 0.22
    glyph = badge.size * _ASSET_COUNT_GLYPH_FACTOR
    width = max(badge.size, pad + glyph + pad * 0.7 + text_width + pad)
    x1 = float(pmax[0]) - badge.corner_inset
    y0 = float(pmin[1]) + badge.corner_inset
    return (x1 - width, y0), (x1, y0 + badge.size)


def draw_asset_count_badge(
    draw_list: imgui.DrawList,
    pmin: tuple[float, float],
    pmax: tuple[float, float],
    count: int,
    badge: PreparedAssetTypeBadge | None,
) -> None:
    """Paint the top-right result count; counts below two draw nothing.

    ``badge`` is the prepared media badge of the same cell, so the pill shares
    its theme-cached size, corner inset and rounding. Pure draw-list output:
    no ImGui item is submitted, keeping clicks and drags on the thumbnail.
    """
    if badge is None or count < 2:
        return
    text = str(count)
    text_w, text_h = imgui.calc_text_size(text)
    badge_min, badge_max = asset_count_badge_rect(pmin, pmax, badge, text_w)
    fill = imgui.get_color_u32(_ASSET_COUNT_BADGE_FILL)
    ink = imgui.get_color_u32(_ASSET_COUNT_BADGE_INK)
    draw_smooth_rect_filled(draw_list, badge_min, badge_max, fill, badge.rounding, target="controls")
    draw_smooth_rect(draw_list, badge_min, badge_max, badge.outline_u32, badge.rounding, 1.0, target="controls")

    pad = badge.size * 0.22
    glyph = badge.size * _ASSET_COUNT_GLYPH_FACTOR
    shift = glyph * 0.28
    center_y = (badge_min[1] + badge_max[1]) * 0.5
    front_min = (badge_min[0] + pad, center_y - glyph * 0.5 + shift * 0.5)
    front_max = (front_min[0] + glyph - shift, front_min[1] + glyph - shift)
    corner = max(1.0, glyph * 0.18)
    # Back frame peeks out above-right of the front frame.
    draw_list.add_rect(
        (front_min[0] + shift, front_min[1] - shift),
        (front_max[0] + shift, front_max[1] - shift),
        ink, corner, thickness=1.2,
    )
    draw_list.add_rect_filled(front_min, front_max, fill, corner)
    draw_list.add_rect(front_min, front_max, ink, corner, thickness=1.2)
    text_x = badge_max[0] - pad - text_w
    draw_list.add_text((text_x, center_y - text_h * 0.5), ink, text)

class AssetListDescriptorBase(WidgetDescriptor):
    """Shared resource grid for asset-list descriptors."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reference_header_draw: Callable[[str, tuple[str, ...]], None] | None = None
        self._stable_content_x: float | None = None
        self._display_asset_bindings = ()
        self._display_asset_bindings_token = None
        self._managed_asset_snapshot = None
        self._managed_snapshot_token: tuple[int, int] | None = None
        self._library_shortcut_slots: dict[tuple[str, str], int] = {}
        self._library_shortcut_filter_state: tuple[object, ...] | None = None
        self._prompt_input_active = False
        self._prompt_shortcut_modifier: str | None = None
        self._cell_resize_active = False
        self._cell_resize_value = float(_ASSET_CELL_SIZE)
        # Set once at the start of display_content so each cell in this
        # immediate-mode grid observes the same resolved theme object.
        self._frame_theme = None
        self._next_source_poll = 0.0

    def _texture_source_paths(self) -> Iterator[str]:
        """Yield file paths whose thumbnails should follow external edits."""
        return iter(())

    def _poll_texture_sources(self) -> None:
        """Reload thumbnails whose files changed on disk, at most once per interval."""
        now = time.monotonic()
        if now < self._next_source_poll:
            return
        self._next_source_poll = now + _SOURCE_POLL_INTERVAL
        for path in self._texture_source_paths():
            TexturePool.refresh_if_changed(path)

    def _get_stable_cell_size(self, theme=None):
        """Return a width that does not jitter when the scrollbar appears."""
        avail_x = imgui.get_content_region_avail()[0]
        active_theme = theme if theme is not None else get_theme()
        scrollbar_reserve = (
            active_theme.spacing.scrollbar_size
            + active_theme.spacing.scrollbar_padding
        )
        cached = self._stable_content_x
        if cached is None:
            self._stable_content_x = avail_x
            return avail_x
        if avail_x < cached:
            self._stable_content_x = avail_x
            return avail_x
        if avail_x > cached + scrollbar_reserve:
            self._stable_content_x = avail_x
            return avail_x
        return self._stable_content_x

    def _asset_limit(self) -> int:
        return int(self.widget_def.get("limit", 999))

    def _can_add_asset(self) -> bool:
        return len(self.value) < self._asset_limit()

    def _reference_title_note(self, asset: Any) -> tuple[str, str]:
        fallback_title = str(getattr(asset, "name", "") or "").strip()
        managed = managed_asset_for_list_asset(
            self._managed_asset_snapshot,
            self._display_asset_bindings,
            str(getattr(asset, "id", "") or ""),
        )
        if managed is None:
            return fallback_title, ""
        return managed.display_name.strip() or fallback_title, managed.note.strip()

    def _reference_binding(self, asset: Any):
        return asset_binding_for_list_asset(
            self._display_asset_bindings,
            str(getattr(asset, "id", "") or ""),
        )

    def _reference_shortcut_slot(self, asset: Any) -> int | None:
        binding = self._reference_binding(asset)
        if binding is None:
            return None
        return self._library_shortcut_slots.get(
            (binding.source_kind, binding.source_id)
        )

    def _refresh_managed_asset_context(self, wrapper: "StudioWrapper", app: "AIStudio") -> None:
        get_bindings = getattr(wrapper, "get_asset_bindings", None)
        bindings_token = getattr(wrapper, "asset_bindings_token", None)
        if bindings_token is not None and bindings_token == self._display_asset_bindings_token:
            bindings = self._display_asset_bindings
        else:
            bindings = tuple(get_bindings()) if callable(get_bindings) else ()
            self._display_asset_bindings_token = bindings_token
        bindings_changed = bindings != self._display_asset_bindings
        self._display_asset_bindings = bindings
        if not bindings:
            self._managed_asset_snapshot = None
            self._managed_snapshot_token = None
            self._library_shortcut_slots = {}
            self._library_shortcut_filter_state = None
            return
        snapshot_changed = False
        try:
            from ..assets.service import AssetLibraryService

            service = AssetLibraryService.get_instance()
            token = service.snapshot_token()
            if self._managed_asset_snapshot is None or token != self._managed_snapshot_token:
                self._managed_asset_snapshot = service.snapshot()
                self._managed_snapshot_token = service.snapshot_token()
                snapshot_changed = True
        except Exception:
            self._managed_asset_snapshot = None
            self._managed_snapshot_token = None
            snapshot_changed = True
        library_ui = getattr(app, "asset_library_ui", None)
        shortcut_slots = getattr(library_ui, "shortcut_slots", None)
        filter_state = (
            getattr(library_ui, "search", ""),
            getattr(library_ui, "category_filter", ""),
            getattr(library_ui, "media_filter", ""),
        )
        if callable(shortcut_slots) and (
            bindings_changed
            or snapshot_changed
            or filter_state != self._library_shortcut_filter_state
        ):
            self._library_shortcut_slots = shortcut_slots(self._managed_asset_snapshot)
            self._library_shortcut_filter_state = filter_state
        elif not callable(shortcut_slots):
            self._library_shortcut_slots = {}
            self._library_shortcut_filter_state = None

    def display_content(self, wrapper: "StudioWrapper", app: "AIStudio"):
        input_active = getattr(wrapper, "is_prompt_input_active", None)
        self._prompt_input_active = bool(input_active()) if callable(input_active) else False
        self._prompt_shortcut_modifier = prompt_shortcut_modifier(self._prompt_input_active)
        self._refresh_managed_asset_context(wrapper, app)
        self._poll_texture_sources()
        if not self.hide_title or self.reference_header_draw is not None:
            if self.reference_header_draw is not None:
                self.reference_header_draw(self.display_name, (self.widget_name,))
            else:
                imgui.text(self.display_name)
        theme = get_theme()
        self._frame_theme = theme
        gap = theme.spacing.item_spacing[0]
        self._apply_ui_style_colors()
        imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (gap, gap))
        style = BoxStyle(max(self.frame_rounding(), theme.radius.card), self.col_widget)
        with Box(style, "##Inner").flags(child_flags=self.flags):
            self._display_asset_grid(app, gap, theme)
            self.after_asset_grid(wrapper, app)

        imgui.pop_style_var(1)
        imgui.same_line()

    def _display_asset_grid(self, app: "AIStudio", gap: float, theme=None):
        imgui.push_style_var(imgui.StyleVar.CELL_PADDING, (gap, gap))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (0, 0))
        items: list[tuple[Any | None, int]] = [(asset, index) for index, asset in enumerate(self.value)]
        if self._can_add_asset():
            items.append((None, -1))

        start_pos = imgui.get_cursor_pos()
        start_screen_pos = imgui.get_cursor_screen_pos()
        content_width = self._get_stable_cell_size(theme)
        pref = get_pref()
        preferred_size = int(getattr(pref, "reference_asset_cell_size", _ASSET_CELL_SIZE))
        cols, cell_size, column_gap = _calc_asset_grid(
            content_width,
            len(items),
            gap,
            preferred_size,
        )
        for item_index, (asset, asset_index) in enumerate(items):
            row = item_index // cols
            col = item_index % cols
            imgui.set_cursor_pos(
                (
                    start_pos[0] + col * (cell_size + column_gap),
                    start_pos[1] + row * (cell_size + gap),
                )
            )
            if asset is None:
                imgui.push_id("##Upload")
                self.display_empty_asset_cell(app, cell_size)
                imgui.pop_id()
            else:
                imgui.push_id(f"##Asset{asset_index}")
                self.display_asset_cell(app, asset, cell_size, asset_index)
                imgui.pop_id()
        rows = math.ceil(len(items) / cols) if items else 0
        if rows:
            height = rows * cell_size + (rows - 1) * gap
            imgui.set_cursor_pos((start_pos[0], start_pos[1] + height))
            imgui.dummy((0, 0))
            self._handle_cell_size_drag(
                pref,
                start_screen_pos,
                (start_screen_pos[0] + content_width, start_screen_pos[1] + height),
            )
            self._handle_cell_size_wheel(
                pref,
                start_screen_pos,
                (start_screen_pos[0] + content_width, start_screen_pos[1] + height),
            )
            self._handle_name_toggle(
                pref,
                start_screen_pos,
                (start_screen_pos[0] + content_width, start_screen_pos[1] + height),
            )
            from ..gui.reference_drop_targets import register_reference_grid

            register_reference_grid(
                app, self, start_screen_pos, content_width, cols,
                cell_size, column_gap, gap, rows,
            )
        elif self._cell_resize_active:
            self._cell_resize_active = False

        imgui.pop_style_var(2)

    def _handle_cell_size_drag(self, pref, pmin, pmax) -> None:
        io = imgui.get_io()
        middle = imgui.MouseButton.MIDDLE
        if (
            not self._cell_resize_active
            and bool(getattr(io, "key_ctrl", False))
            and imgui.is_mouse_clicked(middle)
            and mouse_hovering_rect(pmin, pmax)
        ):
            self._cell_resize_active = True
            self._cell_resize_value = float(pref.reference_asset_cell_size)

        if not self._cell_resize_active:
            return
        if not bool(getattr(io, "key_ctrl", False)) or not imgui.is_mouse_down(middle):
            self._cell_resize_active = False
            return

        delta_y = float(getattr(io, "mouse_delta", (0.0, 0.0))[1])
        self._cell_resize_value = max(
            float(_ASSET_CELL_SIZE_MIN),
            min(
                float(_ASSET_CELL_SIZE_MAX),
                self._cell_resize_value - delta_y * _ASSET_CELL_RESIZE_SENSITIVITY,
            ),
        )
        new_size = _next_reference_cell_size(self._cell_resize_value, 0.0)
        if new_size != int(pref.reference_asset_cell_size):
            pref.reference_asset_cell_size = new_size

    def _handle_cell_size_wheel(self, pref, pmin, pmax) -> None:
        if self._cell_resize_active:
            return
        io = imgui.get_io()
        if not (
            bool(getattr(io, "key_ctrl", False))
            and mouse_hovering_rect(pmin, pmax)
        ):
            return
        wheel = float(getattr(io, "mouse_wheel", 0.0) or 0.0)
        if wheel == 0.0:
            return
        new_size = int(
            round(
                max(
                    _ASSET_CELL_SIZE_MIN,
                    min(
                        _ASSET_CELL_SIZE_MAX,
                        int(pref.reference_asset_cell_size) + wheel * _ASSET_CELL_WHEEL_STEP,
                    ),
                )
            )
        )
        if new_size != int(pref.reference_asset_cell_size):
            pref.reference_asset_cell_size = new_size

    @staticmethod
    def _handle_name_toggle(pref, pmin, pmax) -> None:
        io = imgui.get_io()
        if (
            mouse_hovering_rect(pmin, pmax)
            and not bool(getattr(io, "want_text_input", False))
            and not bool(getattr(io, "key_ctrl", False))
            and not bool(getattr(io, "key_alt", False))
            and not bool(getattr(io, "key_shift", False))
            and not bool(getattr(io, "key_super", False))
            and imgui.is_key_pressed(imgui.Key.KEY_H, repeat=False)
        ):
            pref.show_reference_asset_names = not pref.show_reference_asset_names

    def display_empty_asset_cell(self, app: "AIStudio", size: float):
        raise NotImplementedError

    def display_asset_cell(self, app: "AIStudio", asset: Any, size: float, index: int):
        raise NotImplementedError

    def after_asset_grid(self, wrapper: "StudioWrapper", app: "AIStudio"):
        # Subclasses can draw context menus or per-list popups after the grid.
        pass
