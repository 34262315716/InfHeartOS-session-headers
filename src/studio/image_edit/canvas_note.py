"""In-place instruction input for the selected painted image-edit region."""
from __future__ import annotations

from typing import TYPE_CHECKING

from slimgui import imgui

from ...i18n import _T
from ..gui.controls import Frame
from ..gui.paint import BoxStyle
from ..gui.widgets import mouse_hovering_rect
from .description_input import description_input_height, draw_description_input
from .layers import EditSession

if TYPE_CHECKING:
    from ..panels.app import AIStudio


_NOTE_WIDTH = 220.0
_NOTE_HEIGHT = 88.0
_NOTE_MARGIN = 8.0
_NOTE_OFFSET = 14.0


class CanvasNote:
    """Draw a movable, non-focusing editor beside the active painted region."""

    def __init__(self) -> None:
        self.rect: tuple[float, float, float, float] | None = None

    def reset(self) -> None:
        self.rect = None

    def draw(
        self,
        app: "AIStudio",
        session: EditSession,
        anchor: tuple[float, float] | None,
        bounds: tuple[tuple[float, float], tuple[float, float]],
        *,
        visible: bool,
        unit: float = 1.0,
    ) -> bool:
        """Edit the active layer description and return whether canvas input is captured."""
        self.rect = None
        layer = session.active_layer
        if not visible or anchor is None or layer is None:
            return False
        lower, upper = bounds
        available_width = upper[0] - lower[0]
        available_height = upper[1] - lower[1]
        margin = _NOTE_MARGIN * unit
        offset = _NOTE_OFFSET * unit
        if available_width <= margin * 2.0 or available_height <= margin * 2.0:
            return False
        width = min(_NOTE_WIDTH * unit, available_width - margin * 2.0)
        identifier = f"##ImageEditCanvasNoteDescription{layer.id}"
        height = min(description_input_height(identifier, _NOTE_HEIGHT * unit),
                     available_height - margin * 2.0)
        x = min(max(anchor[0] + offset, lower[0] + margin), upper[0] - width - margin)
        y = anchor[1] + offset
        if y + height > upper[1] - margin:
            y = anchor[1] - height - offset
        y = min(max(y, lower[1] + margin), upper[1] - height - margin)

        origin = imgui.get_cursor_screen_pos()
        imgui.set_cursor_screen_pos((x, y))
        frame = Frame(
            BoxStyle(0.0),
            "##ImageEditCanvasNote",
        ).size(width, height).push()
        try:
            changed, description = draw_description_input(
                app,
                identifier,
                layer.description,
                frame.content_size,
                _T("Describe the change for this region"),
                max_height=frame.content_size[1],
            )
            if changed:
                layer.description = str(description)
            self.rect = (
                frame.outer_min[0],
                frame.outer_min[1],
                frame.outer_size[0],
                frame.outer_size[1],
            )
            return imgui.is_item_active() or mouse_hovering_rect(
                frame.outer_min,
                frame.outer_max,
                allow_when_blocked_by_active_item=True,
            )
        finally:
            frame.pop()
            imgui.set_cursor_screen_pos(origin)
            imgui.dummy((0.0, 0.0))
