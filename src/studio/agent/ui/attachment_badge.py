"""Shared inline reference badges, measured in the active text editor font."""
from __future__ import annotations

from math import ceil

from slimgui import imgui

from .chat_palette import chat_visuals
from ...gui.paint import draw_centered_icon, draw_smooth_rect, draw_smooth_rect_filled


_ICONS = {"image": "generation/image", "video": "generation/video", "model": "generation/model",
          "group": "navigation/workflows", "directory": "common/actions/folder"}
_METRICS_FONT = None
_METRICS_KEY = None
_METRICS = None
_LABEL_FONT = None
_LABEL_KEY = None
_LABELS = {}


def attachment_icon(kind):
    """Return a packaged texture key, or None for the native audio waveform."""
    kind = getattr(kind, "media_kind", kind)
    return None if kind == "audio" else _ICONS.get(kind, "media/paste")


def draw_attachment_icon(dl, pmin, pmax, kind, size, color):
    """Keep the queue and inline tags' type symbols identical at every scale."""
    icon = attachment_icon(kind)
    if icon is not None:
        draw_centered_icon(dl, pmin, pmax, icon, size, color)
        return
    width = max(0.0, min(size[0], pmax[0] - pmin[0]))
    height = max(0.0, min(size[1], pmax[1] - pmin[1]))
    if width <= 0 or height <= 0:
        return
    cx, cy = (pmin[0] + pmax[0]) * .5, (pmin[1] + pmax[1]) * .5
    bar_width = width * .1
    tint = imgui.color_convert_float4_to_u32(color)
    for index, level in enumerate((.35, .65, 1.0, .65, .35)):
        x = cx + (index - 2) * width * .2
        half_height = height * level * .5
        dl.add_rect_filled((x - bar_width * .5, cy - half_height),
                           (x + bar_width * .5, cy + half_height), tint,
                           min(bar_width * .5, half_height))


def attachment_badge_padding(wrap_width=0.0):
    """Reserve an icon slot inside the atomic display token, never in raw text."""
    global _METRICS_FONT, _METRICS_KEY, _METRICS
    font = imgui.get_font()
    height = imgui.get_text_line_height()
    key = (imgui.get_font_size(), height, float(wrap_width))
    if font is not _METRICS_FONT or key != _METRICS_KEY:
        _METRICS_FONT, _METRICS_KEY = font, key
        # ImGui's native WORD_WRAP treats ASCII spaces and punctuation as break
        # opportunities. The slot and short label must stay one atomic word.
        space = max(1.0, imgui.calc_text_size("\u00a0" * 16)[0] / 16.0)
        slot = height * 1.3
        if wrap_width > 0:
            slot = min(slot, max(space, wrap_width * .3))
        leading = "\u00a0" * max(1, ceil(slot / space))
        trailing = "\u00a0" * max(1, ceil(height * .2 / space))
        _METRICS = (leading, trailing)
    return _METRICS


def attachment_badge_label(label, width, leading, trailing):
    """Prevent the native word wrapper from cutting the icon off its label."""
    global _LABEL_FONT, _LABEL_KEY
    font = imgui.get_font()
    key = (imgui.get_font_size(), width, leading, trailing)
    if font is not _LABEL_FONT or key != _LABEL_KEY:
        _LABEL_FONT, _LABEL_KEY = font, key
        _LABELS.clear()
    label = label.replace(" ", "\u00a0")
    if label in _LABELS:
        return _LABELS[label]
    if imgui.calc_text_size(leading + label + trailing)[0] <= width:
        if len(_LABELS) >= 128:
            _LABELS.clear()
        _LABELS[label] = label
        return label
    lo, hi, best = 0, len(label), ""
    while lo <= hi:
        count = (lo + hi) // 2
        candidate = label[:count] + "\u2026"
        if imgui.calc_text_size(leading + candidate + trailing)[0] <= width:
            best, lo = candidate, count + 1
        else:
            hi = count - 1
    if len(_LABELS) >= 128:
        _LABELS.clear()
    _LABELS[label] = best
    return best


def attachment_badge_span(projection, token):
    """Exclude a layout-owned newline while retaining the icon's display gap."""
    start = token.display_start
    while start < token.label_start and projection.display_text[start] == "\n":
        start += 1
    return start, token.display_end


def draw_attachment_badge(dl, pmin, pmax, label, kind, *, text_offset=None,
                          hovered=False, active=False, user=False):
    """Draw a reference; sent user tags use one solid surface and white content."""
    visuals = chat_visuals()
    height = imgui.get_text_line_height()
    inset = max(1.0, height * .09)
    if text_offset is None:
        text_offset = imgui.calc_text_size(attachment_badge_padding()[0])[0]
    text_x = min(pmax[0], pmin[0] + text_offset)
    slot_size = max(0.0, min(height - inset * 2, text_x - pmin[0] - inset * 2))
    slot_min = (pmin[0] + inset, pmin[1] + (height - slot_size) * .5)
    slot_max = (slot_min[0] + slot_size, slot_min[1] + slot_size)
    text_rect = ((text_x, pmin[1]), (max(text_x, pmax[0] - inset), pmin[1] + height))
    radius = max(2.0, height * .2)
    prefix = "user_badge_" if user else "badge_"
    fill = visuals[prefix + ("hover_fill" if hovered or active else "fill")]
    u32 = imgui.color_convert_float4_to_u32
    draw_smooth_rect_filled(dl, pmin, pmax, u32(fill), radius, target="controls")
    if not user:
        border = visuals["badge_hover_border"] if hovered or active else visuals["badge_border"]
        draw_smooth_rect(dl, pmin, pmax, u32(border), radius, 1.0, target="controls")
    if slot_size > 0:
        if not user:
            draw_smooth_rect_filled(dl, slot_min, slot_max, u32(visuals["badge_slot"]), radius * .65, target="controls")
            draw_smooth_rect(dl, slot_min, slot_max, u32(border), radius * .65, 1.0, target="controls")
        side = slot_size * .82
        draw_attachment_icon(dl, slot_min, slot_max, kind, (side, side),
                             visuals[prefix + "icon"])
    dl.push_clip_rect(*text_rect, True)
    try:
        dl.add_text(text_rect[0], u32(visuals[prefix + "text"]), label.replace("\u00a0", " "))
    finally:
        dl.pop_clip_rect()
    return (slot_min, slot_max), text_rect
