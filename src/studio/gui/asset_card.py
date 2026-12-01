"""The existing history card geometry and paint, shared with saved assets."""

from __future__ import annotations

from slimgui import imgui

from .paint import draw_smooth_rect, draw_smooth_rect_filled


def asset_card_layout(
    card_width: float, frame_padding: tuple[float, float], font_size: float,
) -> tuple[float, float, float]:
    pad_x, pad_y = frame_padding
    content_width = max(1.0, card_width - pad_x * 2.0)
    header_height = font_size + pad_y * 0.6
    card_height = pad_y * 2.0 + header_height + 4.0 + content_width * 0.75
    return card_height, content_width, header_height


def draw_asset_card_background(
    draw_list: imgui.DrawList,
    minimum: tuple[float, float], maximum: tuple[float, float],
    fill: int, border: int, border_width: float, rounding: float,
) -> None:
    draw_smooth_rect_filled(draw_list, minimum, maximum, fill, rounding, target="controls")
    if border_width > 0.0:
        half_border = border_width * 0.5
        draw_smooth_rect(
            draw_list, (minimum[0] + half_border, minimum[1] + half_border),
            (maximum[0] - half_border, maximum[1] - half_border),
            border, rounding, border_width, target="controls",
        )


def draw_asset_card_selection(
    draw_list: imgui.DrawList,
    minimum: tuple[float, float], maximum: tuple[float, float],
    accent: int, rounding: float,
) -> None:
    draw_smooth_rect(
        draw_list, (minimum[0] + 1.5, minimum[1] + 1.5),
        (maximum[0] - 1.5, maximum[1] - 1.5),
        accent, rounding, 3.0, target="controls",
    )


def draw_asset_card_checkbox(
    draw_list: imgui.DrawList, thumbnail_max: tuple[float, float],
    selected: bool, accent: int,
) -> None:
    """Paint the same 32 px check in the thumbnail's lower-right corner."""
    size, margin, rounding = 32.0, 6.0, 10.0
    x1, y1 = thumbnail_max[0] - size - margin, thumbnail_max[1] - size - margin
    x2, y2 = x1 + size, y1 + size
    if selected:
        draw_smooth_rect_filled(
            draw_list, (x1 + 1, y1 + 1), (x2 - 1, y2 - 1),
            accent, rounding, target="controls",
        )
        draw_list.add_line((x1 + 4, y1 + size * 0.5), (x1 + size * 0.4, y2 - 4), 0xFFFFFFFF, 2)
        draw_list.add_line((x1 + size * 0.4, y2 - 4), (x2 - 3, y1 + 4), 0xFFFFFFFF, 2)
    else:
        draw_smooth_rect_filled(
            draw_list, (x1, y1), (x2, y2), 0x80000000, rounding, target="controls",
        )
    draw_smooth_rect(
        draw_list, (x1, y1), (x2, y2), 0xCCFFFFFF, rounding, 1.5, target="controls",
    )
