"""Typed grid inputs shared by image slicing and the component gallery."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from slimgui import imgui

from ....i18n import _T
from ..controls import Drag, decorated_control_metrics, drag_style

if TYPE_CHECKING:
    from ..controls import DragStyle


@dataclass(frozen=True)
class SliceGridValues:
    rows: int = 3
    columns: int = 3
    offset_x: int = 0
    offset_y: int = 0
    gap_x: int = 0
    gap_y: int = 0


class SliceGridControls:
    """Inputs return values only; the caller owns selection and slice geometry.

    ``identifier`` must be stable per owner. Dimensions are original-image
    pixels; ``unit`` scales presentation only. The same layout wraps labels in
    narrow inspectors. The caller may hide counts for a cell-size grid.
    """

    def __init__(self, identifier: str) -> None:
        self.identifier = identifier
        self._controls: dict[str, Drag] = {}
        self._style: DragStyle | None = None

    def render(self, values: SliceGridValues, image_size: tuple[int, int], unit: float,
               *, counts: bool = True) -> SliceGridValues:
        style = drag_style()
        # DragStyle itself is cached by the shared control/theme helper.
        if style is not self._style:
            self._style = style
            self._controls.clear()
        height = max(32.0 * unit, decorated_control_metrics()[0])

        def pair(labels: tuple[str, str], keys: tuple[str, str],
                 current: tuple[int, int], limits: tuple[int, int], low: int) -> tuple[int, int]:
            result = list(current)
            flags = imgui.TableFlags.SIZING_STRETCH_SAME | imgui.TableFlags.NO_SAVED_SETTINGS
            if imgui.begin_table("##" + self.identifier + keys[0] + "Pair", 2, flags):
                try:
                    for label in labels:
                        imgui.table_next_column()
                        imgui.text_wrapped(_T(label))
                    for index, (key, value, limit) in enumerate(zip(keys, current, limits)):
                        imgui.table_next_column()
                        control = self._controls.get(key)
                        if control is None:
                            control = Drag(style, "##" + self.identifier + key)
                            self._controls[key] = control
                        changed, new = control.size(-1.0, height).range(low, limit).speed(1).fmt("%d").render(float(value))
                        result[index] = max(low, min(limit, int(new if changed else value)))
                finally:
                    imgui.end_table()
            return result[0], result[1]

        rows, columns = values.rows, values.columns
        if counts:
            rows, columns = pair(("Rows", "Columns"), ("Rows", "Columns"), (rows, columns),
                                 (min(64, image_size[1]), min(64, image_size[0])), 1)
        offset_x, offset_y = pair(("Offset X", "Offset Y"), ("OffsetX", "OffsetY"),
                                  (values.offset_x, values.offset_y),
                                  (image_size[0] - 1, image_size[1] - 1), 0)
        gap_x, gap_y = pair(("Gap X", "Gap Y"), ("GapX", "GapY"),
                            (values.gap_x, values.gap_y), image_size, 0)
        return SliceGridValues(rows, columns, offset_x, offset_y, gap_x, gap_y)
