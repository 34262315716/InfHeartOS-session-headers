"""Preset text editor and reference tiles of the prompt preset form.

The editor reuses the main prompt's token overlay so ``[#图片N#]`` markers
render as atomic colored chips; the tiles preview each referenced asset.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from .models import PresetReference, preset_reference_slots
from .preset_references import reference_texture
from ..assets.models import ManagedAsset
from ..assets.prompt_projection import copy_raw_selection
from ..descriptors.images import AppHelperDraw
from ..descriptors.prompt_token import (
    PromptTokenOverlay,
    paste_shortcut_active,
    reference_canonical_rgb,
    reference_token_rgb,
    token_screen_rects,
)
from ..gui.app.scale import GLOBAL_SCALE
from ..gui.app.themes import get_theme
from ..gui.paint import draw_ellipsized_text, draw_smooth_rect, draw_smooth_rect_filled
from ..gui.texture import TexturePool
from ..gui.tooltip import HoverRect, draw_text_tooltip
from ..gui.widgets import mouse_hovering_rect
from ...i18n import _T

if TYPE_CHECKING:
    from ..panels.app import AIStudio


Rect = tuple[tuple[float, float], tuple[float, float]]
DropRegistrar = Callable[[tuple[float, float], tuple[float, float]], None]

# ImGui payload type of a reference tile dragged into the preset text box.
PRESET_MARKER_PAYLOAD = "PRESET_MARKER_PAYLOAD"
_TILE_SIZE = 56.0
_TILE_ROUNDING = 6.0
_CHIP_ROUNDING = 3.0


@dataclass(frozen=True)
class EditorFrame:
    """One frame of the preset editor: ``text`` is ``None`` when unchanged."""

    text: str | None
    # The edit came from a paste of text the editor did not copy itself.
    pasted: bool
    rect_min: tuple[float, float]
    rect_max: tuple[float, float]


def _slot_markers(references: list[PresetReference]) -> dict[str, int]:
    return {f"[#{slot}#]": index for index, slot in enumerate(preset_reference_slots(references))}


def _reference_tooltip(
    app: "AIStudio", reference: PresetReference, asset: ManagedAsset | None, slot: str,
    anchor: Rect, hover_key: str,
) -> None:
    title = reference.label or reference.asset_id[:8]
    if asset is None or asset.hidden:
        draw_text_tooltip(
            app, f"{slot}  {title}", (_T("No longer in the asset library"),), auto_width=True,
            anchor=HoverRect(anchor[0], anchor[1]), hover_key=hover_key, hover_delay_ms=0.0,
        )
        return
    AppHelperDraw.draw_image_preview_tooltip(
        app, reference_texture(asset), title, details=slot, button_id=f"##{hover_key}",
        anchor=HoverRect(anchor[0], anchor[1]), preferred="BELOW", hover_key=hover_key,
        hover_delay_ms=0.0,
    )


class PresetTokenEditor:
    """Multiline preset text input with chip-rendered reference markers."""

    def __init__(self) -> None:
        # The overlay only projects and edits text here; the descriptor-bound
        # insert, picker and drop paths are never called.
        self._overlay = PromptTokenOverlay(None)
        self._copied = ""

    def draw(
        self,
        app: "AIStudio",
        label: str,
        text: str,
        references: list[PresetReference],
        assets: dict[str, ManagedAsset],
        height: float,
        read_only: bool,
        hint: str,
        register_drop: DropRegistrar,
    ) -> EditorFrame:
        overlay = self._overlay
        markers = _slot_markers(references)
        overlay._reference_display_labels = {}
        overlay._valid_reference_tokens = set(markers)
        guess = overlay.resolve_input_rect(height)
        projection = overlay.project_prompt(text, (), overlay.resolve_wrap_w(guess[0], guess[1]))
        copy_selection = overlay._input_selection_chars
        previous = overlay.begin_input_frame(projection)
        flags = (
            imgui.InputTextFlags.WORD_WRAP
            | imgui.InputTextFlags.CALLBACK_CHAR_FILTER
            | imgui.InputTextFlags.CALLBACK_ALWAYS
            | imgui.InputTextFlags.CALLBACK_EDIT
        )
        if read_only:
            flags |= imgui.InputTextFlags.READ_ONLY
        item_id = imgui.get_id(label)
        imgui.set_next_item_allow_overlap()
        focus_requested = overlay.take_pending_prompt_focus()
        if focus_requested:
            imgui.set_keyboard_focus_here()
        imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, get_theme().radius.control_inner)
        changed, value = imgui.input_text_multiline(
            label, projection.display_text, (-1.0, height), flags,
            overlay.make_input_callback(projection, (), previous),
        )
        active = imgui.is_item_active()
        if active and previous is not None and copy_raw_selection(previous, copy_selection):
            # Raw copies keep the markers; pasting them back here is not an import.
            self._copied = bpy.context.window_manager.clipboard
        consumed = overlay.remember_input_state(active, item_id)
        imgui.pop_style_var(1)
        rect_min = imgui.get_item_rect_min()
        rect_max = imgui.get_item_rect_max()
        overlay.remember_layout(rect_min, rect_max)
        drop_hovering, dropped = (False, "") if read_only else _probe_marker_drop(markers)
        register_drop(rect_min, rect_max)
        scroll_y = overlay.sample_child_scroll(label, rect_min, rect_max,
                                               preserve_input_focus=focus_requested or consumed)
        raw = overlay.raw_value_after_edit(projection, value, changed, ())
        rendered = overlay.take_rendered_projection(projection)
        layout = overlay.build_frame_layout(rendered, rect_min, rect_max, scroll_y)
        overlay.reset_input_after_atomic_edit()
        pasted = (raw is not None and paste_shortcut_active()
                  and bpy.context.window_manager.clipboard != self._copied)

        theme = get_theme()
        draw_list = imgui.get_window_draw_list()
        if not rendered.display_text and hint:
            padding = imgui.get_style().frame_padding
            draw_ellipsized_text(
                draw_list, (rect_min[0] + padding[0], rect_min[1] + padding[1]),
                (rect_max[0] - padding[0],
                 min(rect_max[1], rect_min[1] + padding[1] + imgui.get_text_line_height())),
                hint, theme.palette.text_disabled,
            )
        slots = preset_reference_slots(references)
        imgui.push_clip_rect(rect_min, rect_max, True)
        hovered: tuple[int, Rect] | None = None
        # The input text is a child window, so the parent window's hover test
        # must include children while still excluding popups drawn above.
        hover_allowed = (overlay._prompt_window_owns_pointer() and imgui.get_drag_drop_payload() is None
                         and imgui.is_mouse_hovering_rect(rect_min, rect_max, clip=False))
        for token in layout.projection.tokens:
            r, g, b = reference_token_rgb(token, theme.palette.accent)
            fill = imgui.get_color_u32((r, g, b, 0.22))
            border = imgui.get_color_u32((r, g, b, 0.95))
            index = markers.get(token.raw_text, -1)
            for lo, hi in token_screen_rects(layout, token):
                draw_smooth_rect_filled(draw_list, lo, hi, fill, _CHIP_ROUNDING, target="controls")
                draw_smooth_rect(draw_list, lo, hi, border, _CHIP_ROUNDING, 1.0, target="controls")
                if (index >= 0 and hovered is None and hover_allowed
                        and imgui.is_mouse_hovering_rect(lo, hi, clip=False)):
                    hovered = (index, (lo, hi))
        imgui.pop_clip_rect()
        raw_insert = overlay.drop_insert_index(layout, drop_hovering)
        if dropped and raw_insert is not None:
            base = layout.projection.raw_text
            raw = base[:raw_insert] + dropped + base[raw_insert:]
            overlay.finish_external_edit(raw_insert + len(dropped))
            pasted = False
        if hovered is not None:
            index, anchor = hovered
            reference = references[index]
            _reference_tooltip(app, reference, assets.get(reference.asset_id), slots[index], anchor,
                               f"preset_marker_{index}")
        return EditorFrame(raw, pasted, rect_min, rect_max)


def _probe_marker_drop(markers: dict[str, int]) -> tuple[bool, str]:
    """Claim a reference tile drop while LastItem is the input; returns ``(hovering, marker)``."""
    if not imgui.begin_drag_drop_target():
        return False, ""
    payload = imgui.accept_drag_drop_payload(PRESET_MARKER_PAYLOAD,
                                             imgui.DragDropFlags.ACCEPT_NO_DRAW_DEFAULT_RECT)
    marker = payload.data().decode() if payload is not None else ""
    imgui.end_drag_drop_target()
    # Payload previews of other drags must not show the insertion caret.
    native = imgui.get_drag_drop_payload()
    hovering = native is not None and native.is_data_type(PRESET_MARKER_PAYLOAD)
    return hovering, marker if marker in markers else ""


def _drag_marker_source(marker: str, slot: str, rgb: tuple[float, float, float]) -> None:
    """Make the last tile a drag source carrying its marker for the preset text box."""
    if not imgui.begin_drag_drop_source():
        return
    imgui.set_drag_drop_payload(PRESET_MARKER_PAYLOAD, marker.encode(), imgui.Cond.ONCE)
    imgui.text_colored((rgb[0], rgb[1], rgb[2], 1.0), slot)
    imgui.text_colored(get_theme().palette.text_disabled, _T("Drop into the preset text to reference it"))
    imgui.end_drag_drop_source()


def reference_tile_size() -> float:
    return _TILE_SIZE * GLOBAL_SCALE


def draw_reference_tiles(
    app: "AIStudio",
    references: list[PresetReference],
    assets: dict[str, ManagedAsset],
    removable: bool,
) -> int:
    """Wrapped preview tiles, one per reference; returns the index removed this frame or -1."""
    theme = get_theme()
    size = reference_tile_size()
    gap = imgui.get_style().item_spacing[0]
    rounding = _TILE_ROUNDING * GLOBAL_SCALE
    width = imgui.get_content_region_avail()[0]
    slots = preset_reference_slots(references)
    draw_list = imgui.get_window_draw_list()
    white = imgui.get_color_u32((1.0, 1.0, 1.0, 1.0))
    removed = -1
    used = 0.0
    for index, (slot, reference) in enumerate(zip(slots, references)):
        if used and used + gap + size <= width:
            imgui.same_line(0.0, gap)
            used += gap + size
        else:
            used = size
        imgui.invisible_button(f"##PromptOptPresetRefTile_{index}", (size, size))
        r, g, b = reference_canonical_rgb(f"[{slot}]", theme.palette.accent)
        _drag_marker_source(f"[#{slot}#]", slot, (r, g, b))
        lo = imgui.get_item_rect_min()
        hi = imgui.get_item_rect_max()
        hovered = imgui.is_item_hovered()
        asset = assets.get(reference.asset_id)
        missing = asset is None or asset.hidden
        draw_smooth_rect_filled(draw_list, lo, hi, imgui.get_color_u32(theme.palette.surface), rounding,
                                target="controls")
        texture = TexturePool.get_tex_id("media/new") if missing else reference_texture(asset)
        if texture:
            draw_cover_image(draw_list, texture, lo, hi, white, rounding)
        border = theme.palette.danger if missing else (r, g, b, 1.0 if hovered else 0.75)
        draw_smooth_rect(draw_list, lo, hi, imgui.get_color_u32(border), rounding, 1.5 if hovered else 1.0,
                         target="controls")
        _draw_slot_badge(draw_list, slot, lo, hi, (r, g, b))
        close_hovered = False
        if removable and hovered:
            close_hovered = draw_close_badge(draw_list, lo, hi)
            if close_hovered:
                imgui.set_mouse_cursor(imgui.MouseCursor.HAND)
                if imgui.is_item_clicked():
                    removed = index
        if close_hovered:
            draw_text_tooltip(
                app, _T("Remove reference"), (), auto_width=True, anchor=HoverRect(lo, hi),
                hover_key=f"preset_tile_remove_{index}", hover_delay_ms=0.0,
            )
        elif hovered:
            _reference_tooltip(app, reference, asset, slot, (lo, hi), f"preset_tile_{index}")
    return removed


def draw_cover_image(
    draw_list: imgui.DrawList, texture: int, lo: tuple[float, float], hi: tuple[float, float],
    color: int, rounding: float,
) -> None:
    """Fill the tile with the texture center-cropped to its aspect ratio."""
    info = TexturePool.get_tex(texture)
    aspect = info.width / max(info.height, 1) if info else 1.0
    uv0, uv1 = (0.0, 0.0), (1.0, 1.0)
    if aspect > 1.0:
        inset = (1.0 - 1.0 / aspect) * 0.5
        uv0, uv1 = (inset, 0.0), (1.0 - inset, 1.0)
    elif aspect < 1.0:
        inset = (1.0 - aspect) * 0.5
        uv0, uv1 = (0.0, inset), (1.0, 1.0 - inset)
    draw_list.add_image_rounded(texture, lo, hi, uv0, uv1, color, rounding)


def _draw_slot_badge(
    draw_list: imgui.DrawList, slot: str, lo: tuple[float, float], hi: tuple[float, float],
    rgb: tuple[float, float, float],
) -> None:
    pad = 3.0 * GLOBAL_SCALE
    text_w, text_h = imgui.calc_text_size(slot)
    badge_hi = (min(hi[0] - pad, lo[0] + pad * 3.0 + text_w), hi[1] - pad)
    badge_lo = (lo[0] + pad, badge_hi[1] - text_h - pad)
    draw_smooth_rect_filled(draw_list, badge_lo, badge_hi, imgui.get_color_u32((rgb[0], rgb[1], rgb[2], 0.9)),
                            _CHIP_ROUNDING * GLOBAL_SCALE, target="controls")
    draw_ellipsized_text(draw_list, (badge_lo[0] + pad, badge_lo[1] + pad * 0.5),
                         (badge_hi[0] - pad, badge_hi[1]), slot, (1.0, 1.0, 1.0, 1.0))


def draw_close_badge(draw_list: imgui.DrawList, lo: tuple[float, float], hi: tuple[float, float]) -> bool:
    """Draw the top-right remove badge; returns whether the pointer is over it."""
    theme = get_theme()
    radius = 9.0 * GLOBAL_SCALE
    center = (hi[0] - radius - 2.0 * GLOBAL_SCALE, lo[1] + radius + 2.0 * GLOBAL_SCALE)
    over = mouse_hovering_rect((center[0] - radius, center[1] - radius), (center[0] + radius, center[1] + radius))
    fill = theme.palette.danger if over else (0.0, 0.0, 0.0, 0.65)
    draw_list.add_circle_filled(center, radius, imgui.get_color_u32(fill))
    arm = radius * 0.42
    stroke = imgui.get_color_u32((1.0, 1.0, 1.0, 1.0))
    thickness = 1.5 * GLOBAL_SCALE
    draw_list.add_line((center[0] - arm, center[1] - arm), (center[0] + arm, center[1] + arm), stroke, thickness)
    draw_list.add_line((center[0] - arm, center[1] + arm), (center[0] + arm, center[1] - arm), stroke, thickness)
    return over
