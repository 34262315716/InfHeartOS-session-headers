"""Compact executable suggestions rendered below assistant messages."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

from slimgui import imgui

from ...gui.app.themes import get_theme
from ...gui.paint import draw_ellipsized_text, draw_smooth_rect_filled
from ...gui.texture import TexturePool
from ...gui.tooltip import draw_text_tooltip
from ...gui.task_status_text import task_state_text
from ... import task_status
from ....i18n import _T
from .chat_palette import chat_visuals

_MAX_CHIPS = 4
_MIN_W, _PAD_X, _ICON, _GAP, _H = 68.0, 12.0, 16.0, 7.0, 30.0


def _confidence(value) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 1.0


@dataclass(frozen=True)
class SuggestionChip:
    id: str
    label: str
    reason: str = ""
    enabled: bool = True
    status: str = "ready"  # ready / running / done / failed / disabled
    icon: str = ""
    target: str = ""
    status_reason: str = ""
    # Contract metadata is kept on the view model so the chip can explain
    # what a click will do without exposing the provider's raw payload.
    category: str = "local"
    execution_mode: str = "local"
    requires_confirmation: bool = False
    confidence: float = 1.0
    source: str = ""


def normalize_suggestions(raw: Iterable[object] | None, *, limit: int = _MAX_CHIPS) -> tuple[SuggestionChip, ...]:
    """Accept Suggestion objects, dictionaries, or simple model objects."""
    result, seen = [], set()
    if limit <= 0:
        return ()
    for value in raw or ():
        if isinstance(value, SuggestionChip):
            item = value
        elif isinstance(value, dict):
            action_id = str(value.get("id") or value.get("action") or "").strip()
            enabled = bool(value.get("enabled", True))
            item = SuggestionChip(action_id, str(value.get("label") or action_id),
                                  str(value.get("reason") or value.get("description") or
                                      value.get("disabled_reason") or ""), enabled,
                                  str(value.get("status") or "ready"),
                                  str(value.get("icon") or ""),
                                  str(value.get("target") or ""), str(value.get("status_reason") or ""),
                                  str(value.get("category") or "local"),
                                  str(value.get("execution_mode") or "local"),
                                  bool(value.get("requires_confirmation", False)),
                                  _confidence(value.get("confidence", 1.0)),
                                  str(value.get("source") or ""))
        else:
            action_id = str(getattr(value, "id", getattr(value, "action", "")) or "").strip()
            enabled = bool(getattr(value, "enabled", True))
            item = SuggestionChip(action_id, str(getattr(value, "label", action_id) or action_id),
                                  str(getattr(value, "reason", getattr(value, "description",
                                      getattr(value, "disabled_reason", ""))) or
                                      getattr(value, "disabled_reason", "")), enabled,
                                  str(getattr(value, "status", "ready") or "ready"),
                                  str(getattr(value, "icon", "") or ""),
                                  str(getattr(value, "target", "") or ""), str(getattr(value, "status_reason", "") or ""),
                                  str(getattr(value, "category", "local") or "local"),
                                  str(getattr(value, "execution_mode", "local") or "local"),
                                  bool(getattr(value, "requires_confirmation", False)),
                                  _confidence(getattr(value, "confidence", 1.0)),
                                  str(getattr(value, "source", "") or ""))
        identity = (item.id, item.target)
        if not item.id or not item.label.strip() or identity in seen:
            continue
        seen.add(identity)
        if not item.enabled and item.status == "ready":
            item = SuggestionChip(item.id, item.label, item.reason, False, "disabled", item.icon,
                                  item.target, item.status_reason, item.category,
                                  item.execution_mode, item.requires_confirmation,
                                  item.confidence, item.source)
        result.append(item)
        if len(result) >= max(0, int(limit)):
            break
    return tuple(result)


def chip_width(label: str, measure: Callable[[str], float], *, unit: float = 1.0) -> float:
    return max(_MIN_W * unit, measure(label) + (_PAD_X * 2 + _ICON + 7) * unit)


def layout_suggestion_chips(items: Iterable[SuggestionChip], width: float, measure: Callable[[str], float], *,
                            unit: float = 1.0, max_items: int = _MAX_CHIPS) -> tuple[tuple[SuggestionChip, ...], ...]:
    """Wrap chips into rows while respecting the available conversation width."""
    rows, row, used = [], [], 0.0
    for item in tuple(items)[:max_items]:
        current = chip_width(item.label, measure, unit=unit)
        if row and used + _GAP * unit + current > max(1.0, float(width)):
            rows.append(row); row, used = [], 0.0
        row.append(item)
        used += current if len(row) == 1 else _GAP * unit + current
    if row:
        rows.append(row)
    return tuple(tuple(value) for value in rows)


def _status_colors(item: SuggestionChip, visuals):
    if not item.enabled or item.status == "disabled":
        return visuals["slot"], visuals["muted"]
    if item.status in {"done", "success"}:
        return visuals["success"], visuals["text"]
    if item.status in {"failed", "error"}:
        return visuals["danger"], visuals["text"]
    return visuals["button"], visuals["button_text"]


def _category_meta(item: SuggestionChip) -> tuple[str, str]:
    """Keep execution categories in the hover explanation, not decoration."""
    category = (item.category or "local").strip().lower()
    values = {
        "local": ("Quick action", "Runs immediately on the selected asset"),
        "transfer": ("Send", "Sends the asset to the selected workspace"),
        "prepare": ("Next step", "Opens a preparation step before running"),
        "analysis": ("Explore", "Asks the assistant to analyze the current context"),
        "intent": ("Draft", "Places an idea in the composer for editing"),
        "conversation": ("Continue", "Sends this request as the next conversation turn"),
    }
    label, hint = values.get(category, values["local"])
    if item.execution_mode == "submit":
        hint = "Sends this request as the next conversation turn"
    elif item.requires_confirmation:
        hint = "Opens a confirmation step before running"
    return _T(label), _T(hint)


def draw_suggestion_chips(app, suggestions: Iterable[object] | None, *, key: str = "",
                          on_execute: Callable[[SuggestionChip], None] | None = None,
                          max_items: int = _MAX_CHIPS) -> str | None:
    """Draw chips and return the clicked action id; hosts can queue execution."""
    items = normalize_suggestions(suggestions, limit=max_items)
    if not items:
        return None
    theme, visuals = get_theme(), chat_visuals()
    unit = max(.65, imgui.get_font_size() / 16.0)
    measure = lambda text: imgui.calc_text_size(_T(text))[0]
    rows = layout_suggestion_chips(items, imgui.get_content_region_avail()[0], measure, unit=unit, max_items=max_items)
    clicked = None
    imgui.dummy((0.0, 4.0 * unit)); imgui.push_id(f"suggestions:{key}")
    try:
        for row_index, row in enumerate(rows):
            if row_index: imgui.dummy((0.0, 4.0 * unit))
            for index, item in enumerate(row):
                if index: imgui.same_line(0.0, _GAP * unit)
                # A long model-generated label must remain inside the panel;
                # the label itself is ellipsized below when this cap applies.
                width = min(chip_width(item.label, measure, unit=unit),
                            max(1.0, imgui.get_content_region_avail()[0]))
                enabled = item.enabled and item.status not in {"disabled", "done", "running", "queued", "sent", "prepared"}
                imgui.begin_disabled(not enabled)
                try:
                    pressed = imgui.invisible_button(f"##chip:{row_index}:{index}:{item.id}", (width, _H * unit),
                                                     imgui.ButtonFlags.ENABLE_NAV)
                    hovered, active = imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED), imgui.is_item_active()
                    lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
                    fill, text_color = _status_colors(item, visuals)
                    category_label, execution_hint = _category_meta(item)
                    if hovered and item.enabled: fill = visuals["button_hover"]
                    if active: fill = visuals["button_active"]
                    draw_smooth_rect_filled(imgui.get_window_draw_list(), lo, hi,
                                            imgui.color_convert_float4_to_u32(fill),
                                            min(theme.radius.control_inner, (hi[1] - lo[1]) * .5), target="controls")
                    if enabled and imgui.is_item_focused():
                        imgui.get_window_draw_list().add_rect(
                            (lo[0] + unit, lo[1] + unit), (hi[0] - unit, hi[1] - unit),
                            imgui.get_color_u32(visuals["accent"]),
                            min(theme.radius.control_inner, (hi[1] - lo[1]) * .5), thickness=unit)
                    tint, left = imgui.get_color_u32(text_color), lo[0] + _PAD_X * unit
                    if item.icon:
                        side = _ICON * unit
                        imgui.get_window_draw_list().add_image(TexturePool.get_tex_id(item.icon),
                            (left, lo[1] + (hi[1] - lo[1] - side) * .5),
                            (left + side, lo[1] + (hi[1] - lo[1] + side) * .5), (0, 0), (1, 1), tint)
                        left += side + 7.0 * unit
                    status_label = {"sent": "Sent", "queued": task_status.QUEUED, "running": task_status.WORKING,
                                    "prepared": "Preparation opened", "done": "Done",
                                    "failed": "Retry"}.get(item.status, "")
                    label = (task_state_text(status_label) + " · " if status_label else "") + _T(item.label)
                    draw_ellipsized_text(imgui.get_window_draw_list(),
                                         (left, lo[1]), (hi[0] - _PAD_X * unit, hi[1]),
                                         label, text_color, align=(0.0, .5))
                    reason = item.status_reason or item.reason
                    if hovered and (reason or execution_hint):
                        # Keep the chip compact; detailed context appears only
                        # on hover, including the action category and outcome.
                        details = []
                        if reason:
                            details.append(_T(reason))
                        details.append(f"{category_label} · {execution_hint}")
                        if item.status in {"ready", "failed"}:
                            details.append(_T("Click to retry" if item.status == "failed" else "Click to run"))
                        draw_text_tooltip(app, _T(item.label), details,
                                          anchor=(lo, hi), hover_delay_ms=250,
                                          hover_key=f"suggestion:{item.id}:{item.target}")
                    if pressed and enabled:
                        clicked = item.id
                        if on_execute is not None: on_execute(item)
                finally:
                    imgui.end_disabled()
    finally:
        imgui.pop_id()
    imgui.dummy((0.0, 2.0 * unit))
    return clicked
