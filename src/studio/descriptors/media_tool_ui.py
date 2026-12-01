from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from slimgui import imgui

from ..gui.app.themes import get_theme, state
from ..gui.app.themes.const import _WHITE, _WHITE_OVERLAY
from ..gui.controls import Box, BoxStyle, IconButton, IconButtonStyle, icon_button_style
from ..gui.texture import TexturePool
from ..gui.window_bounds import get_viewport_safe_rect
from .media_tools import MediaToolRegistry

if TYPE_CHECKING:
    from ..studio import AIStudio, StudioWrapper


def tool_tile_style(rounding: float) -> IconButtonStyle:
    """The square tool tile shared by every generator tool row.

    A neutral button plate with a faint white rim; hovering only lifts the
    plate. Prompt tools and reference tools look the same in every theme.
    """
    rim = state(_WHITE_OVERLAY, _WHITE_OVERLAY, _WHITE_OVERLAY)
    return icon_button_style(get_theme().controls.buttons.default.fill, state(_WHITE), rounding=rounding, border=rim)


TooltipDrawer = Callable[..., None]

_TOOL_CELL_SIZE = 88.0


@dataclass(frozen=True, slots=True)
class IconToolCell:
    """One square toolbar button: ``key`` names its ImGui id and click sound."""
    key: str
    icon: str


def _calc_tool_grid(
    available_width: float,
    item_count: int,
    max_gap: float,
    cell_size: float = _TOOL_CELL_SIZE,
) -> tuple[int, float, float]:
    if item_count <= 0:
        return (0, 0.0, 0.0)
    columns = max(1, min(item_count, int(max(0.0, available_width) / cell_size)))
    if columns == 1:
        return (columns, cell_size, 0.0)
    distributed_gap = max(0.0, (available_width - columns * cell_size) / (columns - 1))
    return (columns, cell_size, min(max_gap, distributed_gap))


def _icon_size_for_cell(cell: float, icon_name: str) -> tuple[float, float]:
    tex = TexturePool.get_tex(TexturePool.get_tex_id(icon_name))
    if not tex or tex.width <= 0 or tex.height <= 0:
        return (0.0, 0.0)
    max_dim = float(max(tex.width, tex.height))
    return (cell * float(tex.width) / max_dim, cell * float(tex.height) / max_dim)


def icon_tool_grid_height(count: int, width: float, cell_size: float = _TOOL_CELL_SIZE) -> float:
    """Height ``draw_icon_tool_grid`` takes below the cursor at ``width``, leading gap included.

    Lets a fixed-height ``Frame`` reserve the grid without measuring last frame.
    """
    if count <= 0:
        return 0.0
    style = imgui.get_style()
    inner = width - 2.0 * style.frame_padding[0]
    columns, cell, _gap = _calc_tool_grid(inner, count, get_theme().spacing.item_spacing[0], cell_size)
    rows = (count + columns - 1) // columns
    return style.item_spacing[1] + rows * (cell + 2.0 * style.cell_padding[1])


def draw_running_effect():
    pmin = imgui.get_item_rect_min()
    pmax = imgui.get_item_rect_max()
    dl = imgui.get_window_draw_list()
    cx = (pmin[0] + pmax[0]) * 0.5
    cy = (pmin[1] + pmax[1]) * 0.5
    radius = (pmax[0] - pmin[0]) * 0.35
    t = imgui.get_time()
    start_angle = t * 4.0
    end_angle = start_angle + 3.1415926 * 1.5
    col = imgui.get_color_u32((1.0, 1.0, 1.0, 0.9))
    segments = 32
    dl.path_clear()
    dl.path_arc_to((cx, cy), radius, start_angle, end_angle, segments)
    dl.path_stroke(col, 0, 3.0)


def draw_icon_tool_grid(
    cells: Sequence[IconToolCell],
    *,
    id_prefix: str,
    rounding: float,
    on_click: Callable[[int], None],
    on_hover: Callable[[int], None] | None = None,
    is_running: Callable[[int], bool] | None = None,
    cell_size: float = _TOOL_CELL_SIZE,
    width: float = -1.0,
) -> None:
    """The shared boxed grid of square icon tools under a media/reference list.

    Callbacks run in place, inside the toolbar box, with the cell's index.
    ``width`` > 0 pins the box inside a hand-drawn ``Frame``; otherwise it fills the window.
    """
    if not cells:
        return
    theme = get_theme()
    tool_btn_style = tool_tile_style(rounding)
    imgui.dummy((0, 0))
    imgui.push_style_var_y(imgui.StyleVar.FRAME_PADDING, 0)
    with Box(BoxStyle(rounding * 0.5, theme.palette.surface), f"##{id_prefix}Inner").size(width, 0):
        max_gap = theme.spacing.item_spacing[0]
        columns, cell, column_gap = _calc_tool_grid(
            imgui.get_content_region_avail()[0], len(cells), max_gap, cell_size)
        start_pos = imgui.get_cursor_pos()
        vertical_padding = imgui.get_style().cell_padding[1]
        row_step = cell + vertical_padding * 2
        for index, item in enumerate(cells):
            row = index // columns
            col = index % columns
            imgui.set_cursor_pos(
                (
                    start_pos[0] + col * (cell + column_gap),
                    start_pos[1] + vertical_padding + row * row_step,
                )
            )
            imgui.push_id(f"##{id_prefix}_{item.key}")
            img = item.icon
            imgui.begin_group()
            imgui.set_next_item_allow_overlap()
            icon_w, icon_h = _icon_size_for_cell(cell, img)
            btn = IconButton(tool_btn_style, f"##{img}")
            if btn.size(cell, cell).icon_size(icon_w, icon_h).sound(item.key).render(img):
                on_click(index)
            if on_hover is not None and imgui.is_item_hovered():
                on_hover(index)
            if is_running is not None and is_running(index):
                draw_running_effect()
            imgui.end_group()
            imgui.pop_id()
        rows = (len(cells) + columns - 1) // columns
        height = rows * row_step
        imgui.set_cursor_pos((start_pos[0], start_pos[1] + height))
        imgui.dummy((0, 0))
    imgui.same_line()
    imgui.pop_style_var(1)


# Tools a Ctrl/Cmd+V over the Studio window runs (the list's own paste button).
_PASTE_TOOL_IDS = frozenset(("image_paste", "media_paste"))
_shortcut_paste_frame = -1


def shortcut_paste_requested() -> bool:
    """Ctrl/Cmd+V pressed in the focused Studio window with no text input taking it.

    Text inputs keep their own paste (the prompt input already turns a
    clipboard image into a reference), so this fires only outside them, and
    at most once per frame when several lists are drawn.
    """
    io = imgui.get_io()
    if (io.want_text_input or not (io.key_ctrl or io.key_super) or io.key_shift or io.key_alt
            or not imgui.is_key_pressed(imgui.Key.KEY_V, repeat=False)
            or not imgui.is_window_focused(imgui.FocusedFlags.ROOT_AND_CHILD_WINDOWS)):
        return False
    global _shortcut_paste_frame
    frame = int(imgui.get_frame_count())
    if frame == _shortcut_paste_frame:
        return False
    _shortcut_paste_frame = frame
    return True


def draw_media_tool_toolbar(target, wrapper: "StudioWrapper", app: "AIStudio", *, id_prefix: str, tooltip_drawer: TooltipDrawer):
    tools = MediaToolRegistry.tools_for(target, wrapper, app)
    if not tools:
        return
    paste_tool = next((tool for tool in tools if tool.id in _PASTE_TOOL_IDS), None)
    if paste_tool is not None and shortcut_paste_requested():
        paste_tool.execute(target, wrapper, app)

    def hover(index: int) -> None:
        tool = tools[index]
        anchor = (imgui.get_item_rect_min(), imgui.get_item_rect_max())
        imgui.set_next_window_size((400, 0))
        tooltip_drawer(
            app,
            tool.build_tooltips(target, wrapper, app),
            tool.title,
            anchor=anchor,
            safe_rect=get_viewport_safe_rect(
                app.screen_width,
                app.screen_height,
                app.screen_scale,
                area_origin=False,
            ),
            preferred="BELOW",
            hover_key=f"media_tool:{id_prefix}:{tool.id}",
            hover_delay_ms=0.0,
        )

    draw_icon_tool_grid(
        [IconToolCell(tool.id, tool.icon) for tool in tools],
        id_prefix=id_prefix,
        rounding=target.frame_rounding(),
        on_click=lambda index: tools[index].execute(target, wrapper, app),
        on_hover=hover,
        is_running=lambda index: tools[index].is_running(target, wrapper, app),
    )
