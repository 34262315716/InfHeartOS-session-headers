"""Suggestion discovery is the latest reply's explicit primary action."""
from __future__ import annotations

import math

from slimgui import imgui

from ....i18n import _T
from ...gui.scene_surfaces import scene_button, surface_visuals
from ...gui.tooltip import draw_text_tooltip
from ..transcript import latest_dialogue_reply_index


_REQUEST_LABELS = ("Think it over", "Refresh suggestions", "Thinking…", "Think again")
_WIDTH_FONT = None
_WIDTH_KEY = None
_WIDTH_VALUE = 0.0


def request_presentation(status="idle", *, has_suggestions=False, enabled=True):
    """Keep the action vocabulary separate from model-generated chip labels."""
    if status == "loading":
        return "Thinking…", "prompt/light", False
    if status == "failed":
        return "Think again", "history/refresh", bool(enabled)
    if has_suggestions:
        return "Refresh suggestions", "history/refresh", bool(enabled)
    return "Think it over", "prompt/light", bool(enabled)


def request_slot_width(available, *, unit):
    """Reserve the same width for every state; narrow rows use one icon slot.

    Cache measurements by the live font and translated labels, so a model
    state change cannot shift More or repeatedly measure text in the draw loop.
    """
    global _WIDTH_FONT, _WIDTH_KEY, _WIDTH_VALUE
    font = imgui.get_font()
    labels = tuple(_T(label) for label in _REQUEST_LABELS)
    key = (imgui.get_font_size(), unit, labels)
    if font is not _WIDTH_FONT or key != _WIDTH_KEY:
        _WIDTH_FONT, _WIDTH_KEY = font, key
        # scene_button's icon/label insets: 16 + 38 + 16.
        _WIDTH_VALUE = max(imgui.calc_text_size(label)[0] for label in labels) + 70.0 * unit
    if available >= _WIDTH_VALUE:
        return _WIDTH_VALUE, True
    return min(max(1.0, available), 32.0 * unit), False


def latest_request_index(messages, *, kind="chat"):
    """A new user message retires the previous reply's discovery entry."""
    return latest_dialogue_reply_index(messages, kind=kind)


def draw_suggestion_request(app, *, key, state=None, has_suggestions=False,
                            enabled=True, on_request=None, size, unit, show_label=True):
    """Return the hit rectangle; callbacks only enqueue work in the host.

    The caller owns the primary action's geometry and font below the reply.
    Existing suggestions stay above it until their replacement is ready.
    """
    state = state or {}
    status = state.get("status", "idle")
    label, icon, actionable = request_presentation(
        status, has_suggestions=has_suggestions, enabled=enabled)
    pressed = scene_button(
        "##suggestion-request:" + key, _T(label) if show_label else "", icon=icon,
        size=size, unit=unit, enabled=actionable, label_size=imgui.get_font_size() / unit)
    lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
    if status == "loading":
        # Keep a small animated arc inside the existing icon slot.
        cx = lo[0] + 29.0 * unit if show_label else (lo[0] + hi[0]) * .5
        cy = (lo[1] + hi[1]) * .5
        radius = min(13.0 * unit, (hi[1] - lo[1]) * .42, (hi[0] - lo[0]) * .42)
        phase = imgui.get_time() * 3.0
        points = tuple((cx + math.cos(phase + i * .28) * radius,
                        cy + math.sin(phase + i * .28) * radius) for i in range(15))
        accent = surface_visuals()["accent"]
        dl = imgui.get_window_draw_list()
        dl.add_polyline(points, imgui.get_color_u32((*accent[:3], .7)),
                        imgui.DrawFlags.NONE, thickness=max(1.0, 1.2 * unit))
    if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
        if not enabled:
            detail = _T("Finish the current task before requesting suggestions")
        elif status == "failed":
            detail = _T(str(state.get("error") or "Cannot get suggestions right now"))
        else:
            detail = _T("Think of actionable suggestions based on this conversation")
        draw_text_tooltip(app, _T(label), [detail], anchor=(lo, hi),
                          hover_delay_ms=250, hover_key="suggestion-request:" + key)
    if pressed and actionable and on_request is not None:
        on_request()
    return lo, hi
