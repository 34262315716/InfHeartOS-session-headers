from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
from typing import TYPE_CHECKING

from slimgui import imgui

from .....i18n import PROP_TCTX, _T
from .base import Theme
from .manager import set_theme, theme_manager

if TYPE_CHECKING:
    from ....panels.app import AIStudio


_COLOR_FLAGS = (
    imgui.ColorEditFlags.ALPHA_BAR
    | imgui.ColorEditFlags.ALPHA_PREVIEW_HALF
)

# Keep one immutable source-theme snapshot per theme so Reset restores the
# session state from before the first live edit.
_pristine: dict[str, Theme] = {}


def _is_color(value: object) -> bool:
    return (
        isinstance(value, (tuple, list))
        and len(value) == 4
        and all(isinstance(channel, (int, float)) for channel in value)
    )


def _is_vec2(value: object) -> bool:
    return (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(isinstance(component, (int, float)) for component in value)
    )


def _edit_leaf(name: str, value: object) -> tuple[bool, object]:
    """Draw the matching editor for a theme leaf and return its new value."""
    label = f"{name}##leaf"
    if _is_color(value):
        return imgui.color_edit4(label, tuple(value), _COLOR_FLAGS)
    if _is_vec2(value):
        return imgui.drag_float2(
            label,
            (float(value[0]), float(value[1])),
            0.5,
        )
    if isinstance(value, bool):
        return imgui.checkbox(label, value)
    if isinstance(value, (int, float)):
        return imgui.drag_float(label, float(value), 0.5)

    # Names, optional values, and other non-numeric leaves remain read-only.
    imgui.text_disabled(f"{name}: {value}")
    return False, value


def _edit_dataclass(obj):
    """Recursively draw a frozen theme dataclass and return an edited copy."""
    updates: dict[str, object] = {}
    for field in fields(obj):
        value = getattr(obj, field.name)
        if is_dataclass(value):
            if imgui.tree_node(field.name):
                new_value = _edit_dataclass(value)
                if new_value is not value:
                    updates[field.name] = new_value
                imgui.tree_pop()
            continue

        changed, new_value = _edit_leaf(field.name, value)
        if changed:
            updates[field.name] = new_value

    return replace(obj, **updates) if updates else obj


def _draw_theme_selector(current: Theme) -> Theme:
    """Switch the active source theme and keep the add-on preference in sync."""
    from .....utils import get_pref

    items = theme_manager.theme_items
    names = [name for name, _, _ in items]
    labels = [_T(label, PROP_TCTX) for _, label, _ in items]
    try:
        current_index = names.index(current.name)
    except ValueError:
        current_index = 0

    imgui.set_next_item_width(-1)
    changed, new_index = imgui.combo(
        f"{_T('Theme')}##theme_switch",
        current_index,
        labels,
    )
    if changed and new_index != current_index:
        new_name = names[new_index]
        set_theme(new_name)
        pref = get_pref()
        if pref.ui_theme != new_name:
            pref.ui_theme = new_name
        return theme_manager.get_base_theme(new_name)
    return current


class ThemeEditorPanel:
    """Recursively edit the active theme and apply changes during drawing."""

    def __init__(self, app: "AIStudio") -> None:
        self.app = app

    def draw(self) -> bool:
        imgui.set_next_window_size((460.0, 720.0), imgui.Cond.FIRST_USE_EVER)
        title = f"{_T('Theme Editor')}###AIStudioThemeEditor"
        visible, opened = imgui.begin(title, True)
        if visible:
            theme = _draw_theme_selector(theme_manager.get_base_theme())
            _pristine.setdefault(theme.name, theme)

            if imgui.button(_T("Reset to default")):
                theme_manager.register(_pristine[theme.name])
                set_theme(theme.name)
                imgui.end()
                return bool(opened)

            imgui.separator()
            new_theme = _edit_dataclass(theme)
            if new_theme is not theme:
                theme_manager.register(new_theme)
                set_theme(new_theme.name)

        imgui.end()
        return bool(opened)
