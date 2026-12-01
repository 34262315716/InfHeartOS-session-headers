"""Shared ImGui vision-model selection for visual tools."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, TYPE_CHECKING

from slimgui import imgui

from ...i18n import _T
from ..gui.app.themes import get_theme
from ..gui.widgets import CustomWidgets, control_height
from .config import get_shared_config
from .ui import ModelPicker, model_choices

if TYPE_CHECKING:
    from ..panels.app import AIStudio


_POPUP_ID = "##PromptReverseVisionModel"
_PICKERS: dict[int, ModelPicker] = {}
_SELECTIONS: dict[int, str] = {}
_OPENED: set[int] = set()
SelectionAnchor = tuple[tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class _PendingSelection:
    anchor: SelectionAnchor | None
    description: str
    on_confirm: Callable[[], None] | None


_PENDING: dict[int, _PendingSelection] = {}


def request(
    app: AIStudio,
    anchor: SelectionAnchor | None,
    *,
    description: str,
    on_confirm: Callable[[], None] | None = None,
) -> None:
    _OPENED.discard(id(app))
    _PENDING[id(app)] = _PendingSelection(anchor, description, on_confirm)


def has_pending(app: AIStudio) -> bool:
    return id(app) in _PENDING


def cancel(app: AIStudio | None = None) -> None:
    if app is None:
        _PENDING.clear()
        _OPENED.clear()
    else:
        _PENDING.pop(id(app), None)
        _OPENED.discard(id(app))


def _popup_position(
    anchor: SelectionAnchor | None,
    size: tuple[float, float],
    gap: float,
) -> tuple[float, float]:
    viewport = imgui.get_main_viewport()
    work_pos = tuple(viewport.work_pos)
    work_size = tuple(viewport.work_size)
    min_x, min_y = work_pos
    max_x = min_x + work_size[0]
    max_y = min_y + work_size[1]
    if anchor is None:
        mouse = tuple(imgui.get_mouse_pos())
        anchor = (mouse, mouse)
    anchor_min, anchor_max = anchor
    x = min(max(anchor_min[0], min_x), max(min_x, max_x - size[0]))
    below_y = anchor_max[1] + gap
    above_y = anchor_min[1] - gap - size[1]
    y = below_y if below_y + size[1] <= max_y else max(min_y, above_y)
    return x, y


def draw(app: AIStudio) -> None:
    """Draw the shared selector while this Studio has a pending request."""
    app_key = id(app)
    pending = _PENDING.get(app_key)
    if pending is None:
        _PICKERS.pop(app_key, None)
        _SELECTIONS.pop(app_key, None)
        _OPENED.discard(app_key)
        return

    config = get_shared_config()
    choices = model_choices(config.list_models(), vision=True)
    if not choices:
        cancel(app)
        app.push_error_message(_T("No vision models are available. Configure a model provider first."))
        return

    available = {key for key, _label in choices}
    selected = _SELECTIONS.get(app_key, "")
    if selected not in available:
        selected = choices[0][0]
        _SELECTIONS[app_key] = selected

    popup_open = imgui.is_popup_open(_POPUP_ID)
    if app_key in _OPENED and not popup_open:
        cancel(app)
        return
    if not popup_open:
        imgui.open_popup(_POPUP_ID, imgui.PopupFlags.NO_REOPEN)

    theme = get_theme()
    row_height = control_height()
    padding = tuple(theme.spacing.window_padding)
    spacing = tuple(theme.spacing.item_spacing)
    anchor = pending.anchor
    anchor_width = anchor[1][0] - anchor[0][0] if anchor is not None else 0.0
    popup_width = max(anchor_width, row_height * 7.5)
    estimated_height = (
        padding[1] * 2.0
        + imgui.get_text_line_height_with_spacing() * 2.0
        + spacing[1] * 3.0
        + row_height * 2.0
    )
    imgui.set_next_window_pos(
        _popup_position(anchor, (popup_width, estimated_height), spacing[1]),
        imgui.Cond.APPEARING,
    )
    imgui.set_next_window_size((popup_width, 0.0), imgui.Cond.ALWAYS)
    flags = (
        imgui.WindowFlags.NO_RESIZE
        | imgui.WindowFlags.NO_COLLAPSE
        | imgui.WindowFlags.NO_TITLE_BAR
        | imgui.WindowFlags.NO_SAVED_SETTINGS
        | imgui.WindowFlags.NO_SCROLLBAR
    )
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, padding)
    imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, spacing)
    imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.popup)
    imgui.push_style_color(imgui.Col.POPUP_BG, theme.palette.bg_base)
    button_fill = theme.controls.buttons.default.fill
    imgui.push_style_color(imgui.Col.BUTTON, button_fill.normal)
    imgui.push_style_color(imgui.Col.BUTTON_HOVERED, button_fill.hovered)
    imgui.push_style_color(imgui.Col.BUTTON_ACTIVE, button_fill.pressed)
    opened = imgui.begin_popup(_POPUP_ID, flags)
    if opened:
        _OPENED.add(app_key)
        imgui.text(_T("Choose vision model"))
        imgui.text_wrapped(_T(pending.description))
        imgui.dummy((0.0, 8.0))
        picker = _PICKERS.setdefault(app_key, ModelPicker(f"##PromptReverseModel_{app_key}"))
        width = max(240.0, imgui.get_content_region_avail()[0])
        changed, value = picker.draw(
            config, selected, width=width, height=row_height, vision=True, inherit=False,
        )
        if changed:
            selected = value
            _SELECTIONS[app_key] = selected
        imgui.dummy((0.0, 12.0))
        button_width = (width - 8.0) * 0.5
        if CustomWidgets.button(_T("Cancel") + "##PromptReverseModel", (button_width, 0.0)):
            cancel(app)
            imgui.close_current_popup()
        imgui.same_line()
        if CustomWidgets.button(_T("Confirm") + "##PromptReverseModel", (button_width, 0.0)):
            model = config.resolve_model(selected)
            if model is None or not model.supports_vision:
                app.push_error_message(_T("The selected model does not support image input"))
            else:
                try:
                    config.set_model_service_settings(vision_model=model.key)
                except (OSError, ValueError) as exc:
                    app.push_error_message(_T(str(exc)))
                else:
                    on_confirm = pending.on_confirm
                    cancel(app)
                    imgui.close_current_popup()
                    if on_confirm is not None:
                        app.schedule_action(lambda _context: on_confirm())
        imgui.end_popup()
    imgui.pop_style_color(4)
    imgui.pop_style_var(3)
