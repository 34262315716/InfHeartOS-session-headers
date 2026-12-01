"""Typed local data table with native popup, sorting, selection and overflow."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import math
from typing import Literal

from slimgui import imgui

from .....i18n import _T
from .common import ComponentCanvas, Rect
from .progress import StatusBadge


SortDirection = Literal["none", "asc", "desc"]
TableAlignment = Literal["left", "right", "center"]
TableEventKind = Literal["filter", "sort", "select", "close_detail", "retry"]


@dataclass(frozen=True)
class TableColumn:
    key: str
    label: str
    weight: float = 1.0
    min_width: float = 0.0
    align: TableAlignment = "left"
    sortable: bool = False


@dataclass(frozen=True)
class TableCell:
    text: str
    sort_value: float | str | None = None
    glyph: str = ""
    tone: str = ""


@dataclass(frozen=True)
class TableRow:
    key: str
    cells: tuple[TableCell, ...]
    filter_key: str = ""
    detail: str = ""
    detail_title: str = ""


@dataclass(frozen=True)
class TableFilter:
    key: str
    label: str


@dataclass(frozen=True)
class TableSpec:
    title: str
    columns: tuple[TableColumn, ...]
    rows: tuple[TableRow, ...]
    filters: tuple[TableFilter, ...] = ()
    filter_label: str = 'Status'
    footer_hint: str = 'Click a task to view details'
    min_width: float = 420.0
    external_detail: bool = False
    summary_label: str = "显示 {visible} 条 / 共 {total} 条"


@dataclass(frozen=True)
class TableState:
    filter_key: str = "all"
    sort_key: str = ""
    sort_direction: SortDirection = "none"
    selected_key: str = ""


@dataclass(frozen=True)
class TableEvent:
    kind: TableEventKind
    key: str = ""


@dataclass(frozen=True)
class TableResult:
    state: TableState
    events: tuple[TableEvent, ...] = ()
    retry: bool = False


def _sort_token(cell: TableCell) -> tuple[int, float, str]:
    value = cell.sort_value
    if isinstance(value, (float, int)):
        return (0, float(value), "")
    if isinstance(value, str):
        return (1, 0.0, value.casefold())
    return (2, 0.0, "")


def _has_sort_value(row: TableRow, column_index: int) -> bool:
    if column_index >= len(row.cells):
        return False
    value = row.cells[column_index].sort_value
    return math.isfinite(value) if isinstance(value, (int, float)) else value is not None


def _wrap_text(canvas: ComponentCanvas, text: str, width: float, size: float) -> tuple[str, ...]:
    """Wrap CJK and Latin detail text without hiding metadata behind ellipses."""
    if width <= 0.0:
        return ()
    result: list[str] = []
    for paragraph in text.splitlines() or ("",):
        remaining = paragraph
        while remaining:
            if canvas.measure(remaining, size)[0] <= width:
                result.append(remaining)
                break
            lo, hi = 1, len(remaining)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if canvas.measure(remaining[:mid], size)[0] <= width:
                    lo = mid
                else:
                    hi = mid - 1
            count = max(1, lo)
            separator = remaining.rfind(" ", 0, count + 1)
            if separator > count // 2:
                count = separator
            result.append(remaining[:count].rstrip())
            remaining = remaining[count:].lstrip()
    return tuple(result)


@lru_cache(maxsize=128)
def visible_rows(spec: TableSpec, state: TableState) -> tuple[TableRow, ...]:
    """Project immutable rows without changing their source order or cell data."""
    rows = tuple(row for row in spec.rows
                 if state.filter_key in {"", "all"} or row.filter_key == state.filter_key)
    column_index = next((index for index, column in enumerate(spec.columns)
                         if column.key == state.sort_key and column.sortable), None)
    if column_index is None or state.sort_direction == "none":
        return rows
    sortable = tuple(row for row in rows if _has_sort_value(row, column_index))
    missing = tuple(row for row in rows if not _has_sort_value(row, column_index))
    return tuple(sorted(sortable, key=lambda row: _sort_token(row.cells[column_index]),
                        reverse=state.sort_direction == "desc")) + missing


def normalize_state(spec: TableSpec, state: TableState) -> TableState:
    """Drop references removed by a caller's next data snapshot."""
    filter_keys = {choice.key for choice in spec.filters} | {"", "all"}
    if state.filter_key not in filter_keys:
        state = replace(state, filter_key="all", selected_key="")
    sort_keys = {column.key for column in spec.columns if column.sortable}
    if state.sort_key not in sort_keys or state.sort_direction not in {"none", "asc", "desc"}:
        state = replace(state, sort_key="", sort_direction="none")
    if state.selected_key and not any(row.key == state.selected_key for row in visible_rows(spec, state)):
        state = replace(state, selected_key="")
    return state


def reduce_table_state(spec: TableSpec, state: TableState, event: TableEvent) -> TableState:
    """Apply one presentation event; real task mutations are never table behavior."""
    state = normalize_state(spec, state)
    if event.kind == "filter":
        return normalize_state(spec, replace(state, filter_key=event.key, selected_key=""))
    if event.kind == "sort":
        direction: SortDirection = "asc" if state.sort_key == event.key and state.sort_direction == "desc" else "desc"
        return normalize_state(spec, replace(state, sort_key=event.key, sort_direction=direction))
    if event.kind == "select":
        selected_key = "" if event.key == state.selected_key else event.key
        return normalize_state(spec, replace(state, selected_key=selected_key))
    if event.kind == "close_detail":
        return replace(state, selected_key="")
    return state


class DataTable:
    """Presentation over an immutable snapshot, with controlled local state."""

    @staticmethod
    def _header_height(canvas: ComponentCanvas, width: float, spec: TableSpec) -> float:
        return (90.0 if spec.filters and width < 340.0 * canvas.unit else 58.0) * canvas.unit

    @staticmethod
    def _detail_lines(
        canvas: ComponentCanvas, width: float, row: TableRow,
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        available = max(1.0, width - 104.0 * canvas.unit)
        label = row.detail_title or (row.cells[0].text if row.cells else row.key)
        return (_wrap_text(canvas, f"{label}  {row.key}", available, 12.0),
                _wrap_text(canvas, row.detail, available, 11.0))

    @staticmethod
    def _detail_height(canvas: ComponentCanvas, width: float, row: TableRow) -> float:
        title_lines, copy_lines = DataTable._detail_lines(canvas, width, row)
        return max(70.0, 18.0 + 22.0 * len(title_lines) + 17.0 * len(copy_lines)) * canvas.unit

    @staticmethod
    def height(
        canvas: ComponentCanvas, width: float, spec: TableSpec, state: TableState,
        phase: str = "ready",
    ) -> float:
        if phase != "ready":
            return 190.0 * canvas.unit
        normalized = normalize_state(spec, state)
        rows = visible_rows(spec, normalized)
        body_h = 34.0 + (42.0 * len(rows) if rows else 76.0)
        min_width = max(spec.min_width, sum(column.min_width for column in spec.columns))
        horizontal = min_width * canvas.unit > width - 6.0 * canvas.unit
        scrollbar_h = imgui.get_style().scrollbar_size if horizontal else 0.0
        footer_h = 34.0 if width >= 350.0 * canvas.unit else 52.0
        detail = next((row for row in rows if row.key == normalized.selected_key), None) if not spec.external_detail else None
        detail_h = DataTable._detail_height(canvas, width, detail) if detail is not None else 0.0
        return DataTable._header_height(canvas, width, spec) + (body_h + footer_h + 4.0) * canvas.unit + detail_h + scrollbar_h

    @staticmethod
    def _column_widths(canvas: ComponentCanvas, content_width: float, spec: TableSpec) -> tuple[float, ...]:
        if not spec.columns:
            return ()
        minimums = tuple(max(0.0, column.min_width) * canvas.unit for column in spec.columns)
        extra = max(0.0, content_width - sum(minimums))
        weight_total = sum(max(0.0, column.weight) for column in spec.columns)
        if weight_total <= 0.0:
            return tuple(minimum + extra / len(spec.columns) for minimum in minimums)
        return tuple(minimum + extra * max(0.0, column.weight) / weight_total
                     for minimum, column in zip(minimums, spec.columns))

    @staticmethod
    def _filter_popup_geometry(
        trigger: Rect,
        width: float,
        desired_height: float,
        unit: float,
    ) -> Rect:
        """Choose a viewport-safe popup side and bound oversized menus.

        The filter is a real popup, so its window owns input while open.  Near
        the bottom edge it opens above the trigger; when neither side can fit
        every option its height is bounded by the viewport and its child scrolls.
        This mirrors the placement policy used by the shared dropdown control
        without coupling analytics components to that control's style layer.
        """
        viewport = imgui.get_main_viewport()
        work_x, work_y = viewport.work_pos
        work_w, work_h = viewport.work_size
        margin = max(4.0 * unit, 4.0)
        gap = 3.0 * unit
        width = min(width, max(1.0, work_w - 2.0 * margin))
        height = min(desired_height, max(1.0, work_h - 2.0 * margin))
        x = max(work_x + margin, min(trigger.right - width, work_x + work_w - margin - width))
        below_y = trigger.bottom + gap
        above_y = trigger.y - gap
        below_available = max(0.0, work_y + work_h - margin - below_y)
        above_available = max(0.0, above_y - work_y - margin)
        if height <= below_available:
            return Rect(x, below_y, width, height)
        if height <= above_available:
            return Rect(x, above_y - height, width, height)
        # As with the shared dropdown, an edge-constrained popup may overlap
        # its trigger. Native popup ownership still blocks that trigger, while
        # using the viewport's height keeps every option reachable by scrolling.
        y = max(work_y + margin, min(below_y, work_y + work_h - margin - height))
        return Rect(x, y, width, height)

    @staticmethod
    def _filter_label_width(canvas: ComponentCanvas, spec: TableSpec) -> float:
        """The filter caption's width: its text, at least the classic 31 px, capped so the title keeps room."""
        u = canvas.unit
        return max(31.0 * u, min(80.0 * u, canvas.measure(_T(spec.filter_label), 11.0)[0]))

    @staticmethod
    def _filter(
        canvas: ComponentCanvas, ident: str, rect: Rect, spec: TableSpec, state: TableState,
    ) -> TableEvent | None:
        if not spec.filters:
            return None
        u = canvas.unit
        popup_id = f"{ident}/filter_popup"
        selected = next((choice for choice in spec.filters if choice.key == state.filter_key), spec.filters[0])
        label_width = DataTable._filter_label_width(canvas, spec)
        canvas.text(Rect(rect.x - 6.0 * u - label_width, rect.y, label_width, rect.h), _T(spec.filter_label), 11.0,
                    "muted")
        if canvas.button(f"{ident}/filter", rect, ""):
            imgui.open_popup(popup_id)
        canvas.text(Rect(rect.x + 10.0 * u, rect.y, max(0.0, rect.w - 31.0 * u), rect.h), selected.label, 11.0)
        canvas.glyph("chevron_down", Rect(rect.right - 21.0 * u, rect.y + (rect.h - 12.0 * u) * 0.5,
                                          12.0 * u, 12.0 * u), "muted")
        popup_width = max(rect.w, 132.0 * u)
        row_height = 33.0 * u
        popup_padding = 10.0 * u
        desired_height = len(spec.filters) * row_height + popup_padding
        popup_rect = DataTable._filter_popup_geometry(
            rect, popup_width, desired_height, u,
        )
        imgui.set_next_window_pos(popup_rect.pmin)
        imgui.set_next_window_size((popup_rect.w, popup_rect.h))
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (5.0 * u, 5.0 * u))
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, 10.0 * u)
        imgui.push_style_color(imgui.Col.POPUP_BG, canvas.colors["bg"])
        imgui.push_style_color(imgui.Col.BORDER, canvas.colors["inner"])
        event: TableEvent | None = None
        if imgui.begin_popup(popup_id):
            popup_pos, popup_size = imgui.get_window_pos(), imgui.get_window_size()
            canvas.record(f"{ident}/filter_popup", Rect(*popup_pos, *popup_size))
            inner_width = max(1.0, popup_rect.w - popup_padding)
            inner_height = max(1.0, popup_rect.h - popup_padding)
            scrollable = popup_rect.h + 0.5 < desired_height
            if scrollable:
                child_open = imgui.begin_child(
                    f"{ident}/filter_scroll", (inner_width, inner_height),
                    imgui.ChildFlags.NONE, imgui.WindowFlags.ALWAYS_VERTICAL_SCROLLBAR,
                )
            else:
                child_open = True
            if child_open:
                start = imgui.get_cursor_screen_pos()
                item_width = max(1.0, imgui.get_content_region_avail()[0]) if scrollable else inner_width
                for index, choice in enumerate(spec.filters):
                    item_rect = Rect(start[0], start[1] + index * row_height,
                                     item_width, 31.0 * u)
                    if canvas.button(f"{ident}/filter/{choice.key}", item_rect, choice.label,
                                     selected=choice.key == state.filter_key, quiet=choice.key != state.filter_key):
                        event = TableEvent("filter", choice.key)
                        imgui.close_current_popup()
                imgui.set_cursor_screen_pos(start)
                imgui.dummy((item_width, len(spec.filters) * row_height))
            if scrollable:
                imgui.end_child()
            imgui.end_popup()
        imgui.pop_style_color(2)
        imgui.pop_style_var(2)
        return event

    @staticmethod
    def _body(
        canvas: ComponentCanvas, ident: str, rect: Rect, spec: TableSpec,
        state: TableState, rows: tuple[TableRow, ...],
    ) -> tuple[TableEvent, ...]:
        u = canvas.unit
        content_width = max(rect.w, spec.min_width * u, sum(column.min_width for column in spec.columns) * u)
        widths = DataTable._column_widths(canvas, content_width, spec)
        cursor = imgui.get_cursor_screen_pos()
        imgui.set_cursor_screen_pos(rect.pmin)
        imgui.set_next_window_content_size((content_width, 0.0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (0.0, 0.0))
        imgui.push_style_color(imgui.Col.CHILD_BG, (0.0, 0.0, 0.0, 0.0))
        events: list[TableEvent] = []
        if imgui.begin_child(f"{ident}/body", (rect.w, rect.h), imgui.ChildFlags.NONE,
                             imgui.WindowFlags.HORIZONTAL_SCROLLBAR):
            origin = imgui.get_cursor_screen_pos()
            header = Rect(origin[0], origin[1], content_width, 34.0 * u)
            canvas.box(header, "header", radius=0.0, border=False)
            x = origin[0]
            for column, width in zip(spec.columns, widths):
                cell_rect = Rect(x + 14.0 * u, origin[1], max(0.0, width - 28.0 * u), header.h)
                align = (1.0 if column.align == "right" else 0.5 if column.align == "center" else 0.0, 0.5)
                if column.sortable:
                    if canvas.hit(f"{ident}/sort/{column.key}", Rect(x, origin[1], width, header.h)):
                        events.append(TableEvent("sort", column.key))
                    glyph = "sort"
                    if state.sort_key == column.key:
                        glyph = "arrow_up" if state.sort_direction == "asc" else "arrow_down"
                    glyph_rect = Rect(cell_rect.right - 12.0 * u, cell_rect.y + 11.0 * u, 12.0 * u, 12.0 * u)
                    canvas.glyph(glyph, glyph_rect, "muted")
                    cell_rect = Rect(cell_rect.x, cell_rect.y, max(0.0, cell_rect.w - 17.0 * u), cell_rect.h)
                canvas.text(cell_rect, column.label, 11.0, "muted", align)
                x += width
            canvas.dl.add_line((header.x, header.bottom), (header.right, header.bottom),
                               imgui.get_color_u32(canvas.colors["grid"]), u)
            if not rows:
                canvas.text(Rect(origin[0], header.bottom, content_width, 76.0 * u),
                            _T('No matching tasks'), 12.0, "muted", (0.5, 0.5))
            for row_index, row in enumerate(rows):
                row_rect = Rect(origin[0], header.bottom + row_index * 42.0 * u, content_width, 42.0 * u)
                pressed = canvas.hit(f"{ident}/row/{row.key}", row_rect)
                if pressed:
                    events.append(TableEvent("select", row.key))
                if state.selected_key == row.key:
                    canvas.box(row_rect, "selected", radius=0.0, border=False)
                elif canvas.hover(row_rect):
                    canvas.box(row_rect, "surface", radius=0.0, border=False)
                x = origin[0]
                for column_index, (column, width) in enumerate(zip(spec.columns, widths)):
                    if column_index >= len(row.cells):
                        x += width
                        continue
                    cell = row.cells[column_index]
                    cell_rect = Rect(x + 14.0 * u, row_rect.y, max(0.0, width - 28.0 * u), row_rect.h)
                    align = (1.0 if column.align == "right" else 0.5 if column.align == "center" else 0.0, 0.5)
                    if cell.tone:
                        badge_w = min(cell_rect.w, StatusBadge.width(canvas, cell.text))
                        badge_x = cell_rect.x + (cell_rect.w - badge_w) * align[0]
                        StatusBadge.draw(canvas, Rect(badge_x, row_rect.y + 9.0 * u, badge_w, 24.0 * u),
                                         cell.text, cell.tone, glyph=cell.glyph)
                    else:
                        if cell.glyph:
                            canvas.glyph(cell.glyph, Rect(cell_rect.x, row_rect.y + 14.0 * u, 14.0 * u, 14.0 * u), "muted")
                            cell_rect = Rect(cell_rect.x + 22.0 * u, cell_rect.y, max(0.0, cell_rect.w - 22.0 * u), cell_rect.h)
                        canvas.text(cell_rect, cell.text, 12.0, "text" if column_index == 0 or column.align == "right" else "muted", align)
                    x += width
                if row_index + 1 < len(rows):
                    canvas.dl.add_line((row_rect.x, row_rect.bottom), (row_rect.right, row_rect.bottom),
                                       imgui.get_color_u32(canvas.colors["grid"]), u)
            body_h = header.h + (len(rows) * 42.0 * u if rows else 76.0 * u)
            imgui.set_cursor_screen_pos(origin)
            imgui.dummy((content_width, body_h))
        imgui.end_child()
        imgui.pop_style_color()
        imgui.pop_style_var(2)
        imgui.set_cursor_screen_pos(cursor)
        return tuple(events)

    @staticmethod
    def draw(
        canvas: ComponentCanvas, ident: str, rect: Rect, spec: TableSpec,
        state: TableState = TableState(), phase: str = "ready",
    ) -> TableResult:
        canvas.record(ident, rect)
        normalized = normalize_state(spec, state)
        if phase != "ready":
            retry = canvas.state(ident, rect, phase)
            return TableResult(normalized, (TableEvent("retry"),) if retry else (), retry)
        canvas.box(rect, "bg")
        u = canvas.unit
        head_h = DataTable._header_height(canvas, rect.w, spec)
        header_y = rect.y + 15.0 * u
        canvas.glyph("tasks", Rect(rect.x + 18.0 * u, header_y + 3.0 * u, 17.0 * u, 17.0 * u))
        filter_width = 110.0 * u
        title_width = rect.w - (210.0 if spec.filters and rect.w >= 340.0 * u else 60.0) * u
        if spec.filters and rect.w >= 340.0 * u:
            title_width -= DataTable._filter_label_width(canvas, spec) - 31.0 * u
        canvas.text(Rect(rect.x + 43.0 * u, header_y, max(0.0, title_width), 24.0 * u), spec.title, 13.0)
        events: list[TableEvent] = []
        filter_y = rect.y + head_h - 44.0 * u
        filter_event = DataTable._filter(canvas, ident,
                                         Rect(rect.right - 18.0 * u - filter_width, filter_y, filter_width, 31.0 * u),
                                         spec, normalized)
        if filter_event is not None:
            events.append(filter_event)
        rows = visible_rows(spec, normalized)
        detail = next((row for row in rows if row.key == normalized.selected_key), None) if not spec.external_detail else None
        footer_h = (34.0 if rect.w >= 350.0 * u else 52.0) * u
        detail_h = DataTable._detail_height(canvas, rect.w, detail) if detail is not None else 0.0
        # Inner fills start where the card fill does (3 px in), keeping the border's inner ring visible all round.
        body_rect = Rect(rect.x + 3.0 * u, rect.y + head_h, rect.w - 6.0 * u,
                         max(0.0, rect.h - head_h - footer_h - detail_h - 3.0 * u))
        events.extend(DataTable._body(canvas, ident, body_rect, spec, normalized, rows))
        footer_y = rect.bottom - footer_h - 3.0 * u
        if detail is not None:
            detail_rect = Rect(rect.x + 3.0 * u, footer_y - detail_h, rect.w - 6.0 * u, detail_h)
            canvas.record(f"{ident}/detail", detail_rect)
            canvas.box(detail_rect, "detail", radius=0.0, border=False)
            button_rect = Rect(detail_rect.right - 72.0 * u, detail_rect.y + (detail_rect.h - 34.0 * u) * 0.5,
                               60.0 * u, 34.0 * u)
            title_lines, copy_lines = DataTable._detail_lines(canvas, rect.w, detail)
            text_y = detail_rect.y + 9.0 * u
            text_width = max(0.0, rect.w - 104.0 * u)
            for line in title_lines:
                canvas.text(Rect(detail_rect.x + 14.0 * u, text_y, text_width, 22.0 * u), line, 12.0)
                text_y += 22.0 * u
            for line in copy_lines:
                canvas.text(Rect(detail_rect.x + 14.0 * u, text_y, text_width, 17.0 * u), line, 11.0, "muted")
                text_y += 17.0 * u
            if canvas.button(f"{ident}/close_detail", button_rect, _T('Collapse'), quiet=True):
                events.append(TableEvent("close_detail"))
        footer = Rect(rect.x + 3.0 * u, footer_y, rect.w - 6.0 * u, footer_h)
        # The footer closes the card: its bottom corners follow the card fill's curve, its top meets the rows square.
        corner = min(11.0, footer.h * 0.5 / u)
        canvas.box(footer, "sidebar", radius=corner, border=False)
        canvas.box(Rect(footer.x, footer.y, footer.w, corner * u), "sidebar", radius=0.0, border=False)
        summary = _T(spec.summary_label).format(visible=len(rows), total=len(spec.rows))
        if rect.w >= 350.0 * u:
            canvas.text(Rect(footer.x + 14.0 * u, footer.y, footer.w * 0.5 - 14.0 * u, footer.h), summary, 11.0, "muted")
            canvas.text(Rect(footer.x + footer.w * 0.5, footer.y, footer.w * 0.5 - 14.0 * u, footer.h),
                        _T(spec.footer_hint), 11.0, "muted", (1.0, 0.5))
        else:
            canvas.text(Rect(footer.x + 14.0 * u, footer.y + 5.0 * u, footer.w - 28.0 * u, 20.0 * u), summary, 11.0, "muted")
            canvas.text(Rect(footer.x + 14.0 * u, footer.y + 26.0 * u, footer.w - 28.0 * u, 20.0 * u),
                        _T(spec.footer_hint), 11.0, "muted")
        for event in events:
            normalized = reduce_table_state(spec, normalized, event)
        return TableResult(normalized, tuple(events))
