"""Top-of-artwork condition strip with small, anchored native menus."""
from __future__ import annotations

from collections import Counter
from datetime import date, timedelta
from pathlib import Path
import time
from typing import TYPE_CHECKING

from slimgui import imgui

from ..gui.asset_browser_chrome import browser_popup_surface, draw_browser_button, draw_browser_icon_button, draw_browser_sort
from ..gui.asset_filter_controls import ChoiceRow, FilterChip, draw_choice_row, draw_filter_field, draw_filter_strip
from ..gui.material_symbols import material_icon
from ..gui.asset_color_controls import ColorPickerState, draw_color_picker
from ..core.media_colors import normalize_hex
from ...i18n import _T, _translation_state

if TYPE_CHECKING:
    from .asset_browser import AssetBrowser


KINDS = (("image", "Image"), ("video", "Video"), ("audio", "Audio"), ("model", "Model"),
         ("splat", "Gaussian Splat"), ("group", "Resource group"))
SORT_RULES = (("newest", "Date added"), ("modified", "Date modified"), ("name", "Name"),
              ("size", "Size"), ("resolution", "Resolution"), ("duration", "Duration"), ("rating", "Rating"))
SHAPES = (("landscape", "Landscape"), ("portrait", "Portrait"), ("square", "1:1"))
FIELDS = (("colors", "Colors", "image_edit_fill"), ("kind", "Type", "image"), ("tags", "Tags", "image_edit_layer_new"),
          ("folders", "Folders", "groups"), ("shape", "Layout", "image_edit_crop"),
          ("rating", "Rating", "verified"), ("format", "Format", "install"))
EXTRA = (("date", "Date", "tasks"), ("size", "Dimensions / duration", "fit"))


def filter_label(label: str) -> str:
    return _T(label, "AssetLibrary") if label == "Layout" else _T(label)


def values(raw: str) -> list[str]:
    return [value.strip() for value in raw.split(",") if value.strip() and value.strip() != "all"]


def active_filter_count(browser: AssetBrowser) -> int:
    state = browser.state
    return sum(len(values(state.__dict__[key])) for key in ("kind", "tags", "folders", "shape", "format", "colors")) + bool(state.color_hex) + bool(state.rating) + bool(state.date_after or state.date_before) + bool(state.min_width or state.min_height or state.min_duration or state.max_duration)


class AssetFilters:
    def __init__(self, browser: AssetBrowser) -> None:
        self.browser = browser
        self.search: dict[str, str] = {}
        self.extra = ""
        self.ranges: dict[str, str] = {}
        self._option_token: tuple | None = None
        self._options: dict[str, tuple[tuple[str, str, int], ...]] = {}
        self.color = ColorPickerState()
        self._color_before: tuple[str, str, float, str, float] | None = None
        self._color_dirty = False
        self._color_preview_at = 0.0

    def toggle_color(self, color: str) -> None:
        value = normalize_hex(color)
        state = self.browser.state
        self._color_before, self._color_dirty = None, False
        state.color_hex = "" if normalize_hex(state.color_hex) == value else value
        state.colors, state.color_mode = "", "contains"
        self.color = ColorPickerState(state.color_hex or "#526581", tolerance=state.color_tolerance)
        state.scroll = 0
        self.browser._restore_scroll = True
        self.browser.persist()

    def _open_color(self) -> None:
        state = self.browser.state
        self._color_before = (state.colors, state.color_hex, state.color_tolerance, state.color_mode, state.scroll)
        self.color = ColorPickerState(state.color_hex or "#526581", tolerance=state.color_tolerance, mode=state.color_mode)
        self._color_dirty = False
        self._color_preview_at = 0.0

    def _preview_color(self, *, dragging: bool = False) -> None:
        value = normalize_hex(self.color.hex)
        if not self._color_dirty or not value:
            return
        now = time.monotonic()
        if dragging and now - self._color_preview_at < .075:
            return
        state = self.browser.state
        state.colors, state.color_hex = "", value
        state.color_tolerance, state.color_mode = self.color.tolerance, self.color.mode
        self._color_preview_at, self._color_dirty = now, False

    def finish_color(self, *, cancel: bool = False) -> None:
        if self._color_before is None:
            return
        if cancel:
            state = self.browser.state
            state.colors, state.color_hex, state.color_tolerance, state.color_mode, state.scroll = self._color_before
            self.browser._restore_scroll = True
        else:
            self._preview_color()
        self._color_before, self._color_dirty = None, False

    def _choices(self, key: str) -> tuple[tuple[str, str, int], ...]:
        browser = self.browser
        token = (browser._token, browser._index_revision, browser.state.kind, browser.state.format, _translation_state())
        if token != self._option_token:
            self._option_token = token
            self._options = {}
            for name, options in (("kind", KINDS), ("shape", SHAPES)):
                counts = Counter(row.kind for row in browser.rows) if name == "kind" else Counter()
                self._options[name] = tuple((value, filter_label(label), counts.get(value, 0)) for value, label in options)
            tags = Counter(tag for row in browser.rows if row.managed for tag in row.managed.tags)
            formats = Counter(Path(row.path).suffix.lstrip(".").lower() for row in browser.rows
                              if browser.state.kind == "all" or row.kind in values(browser.state.kind))
            for selected in values(browser.state.format):
                formats.setdefault(selected, 0)
            self._options["tags"] = tuple((tag, tag, count) for tag, count in sorted(tags.items()))
            self._options["format"] = tuple((ext, ext.upper(), count) for ext, count in sorted(formats.items()) if ext)
            self._options["folders"] = tuple((key, filter_label(label), count) for key, label, count in browser._category_options if key != "all" and not (key in browser.snapshot.collections and browser.snapshot.collections[key].query))
            self._options["colors"] = tuple((key, filter_label(label), 0) for key, label in (("red", "Red"), ("orange", "Orange"), ("yellow", "Yellow"), ("green", "Green"), ("blue", "Blue"), ("purple", "Purple"), ("pink", "Pink"), ("gray", "Gray"), ("black", "Black"), ("white", "White")))
        return self._options.get(key, ())

    def _label(self, key: str, label: str) -> tuple[str, bool]:
        state = self.browser.state
        if key == "colors" and state.color_hex:
            return state.color_hex, True
        if key == "rating":
            return (_T("{count} stars or more").format(count=state.rating), True) if state.rating else (filter_label(label), False)
        if key == "date":
            return (_T("Date") + " · " + (state.date_after or state.date_before), True) if state.date_after or state.date_before else (filter_label(label), False)
        if key == "size":
            active = bool(state.min_width or state.min_height or state.min_duration or state.max_duration)
            return filter_label(label), active
        selected = values(state.__dict__[key])
        labels = dict((value, title) for value, title, _count in self._choices(key))
        return (labels.get(selected[0], selected[0]) + (f" +{len(selected)-1}" if len(selected) > 1 else ""), True) if selected else (filter_label(label), False)

    def draw(self, width: float) -> float:
        browser, unit = self.browser, self.browser.unit
        cancel_color = self._color_before is not None and imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False)
        if cancel_color or not imgui.is_popup_open("##AssetConditionMenu:colors"):
            self.finish_color(cancel=cancel_color)
        all_fields = {key: (key, label, icon) for key, label, icon in (*FIELDS, *EXTRA)}
        visible = list(browser.state.pinned_filters)
        visible += [key for key, label, _icon in (*FIELDS, *EXTRA) if key not in visible and (browser.state.filters_open or self._label(key, label)[1] or key == self.extra)]
        fields = tuple(all_fields[key] for key in visible)
        chips = tuple(FilterChip(key, text, material_icon(icon), active,
                               browser.state.color_hex if key == "colors" else "", active)
                      for key, label, icon in fields for text, active in (self._label(key, label),))
        chips += (FilterChip("more", "+"),)
        if active_filter_count(browser):
            chips += (FilterChip("clear", _T("Clear")), FilterChip("save", _T("Save smart collection")))
        sort_label = _T(dict(SORT_RULES).get(browser.state.sort, "Date added"))
        sort_width = min(width, imgui.calc_text_size(sort_label)[0] + 80 * unit)
        sort_wrap = width < sort_width + 180 * unit
        result = draw_filter_strip("##AssetCondition:", chips, max(1, width if sort_wrap else width - sort_width - 10 * unit), unit=unit, reorder=True)
        if result.moved:
            source, target = result.moved
            order = list(visible)
            if source in order and target in order:
                order.remove(source)
                order.insert(order.index(target), source)
                browser.state.pinned_filters = order
        end = imgui.get_cursor_screen_pos()
        first = next(iter(result.rects.values()))
        imgui.set_cursor_screen_pos((first[0] + width - sort_width, end[1] if sort_wrap else first[1]))
        descending = (browser.state.sort not in {"oldest", "name"}) != browser.state.sort_reverse
        sort_action = draw_browser_sort("##SortMenu", sort_label, descending, sort_width, unit=unit, rects=browser.control_rects)
        if sort_action == "menu":
            imgui.open_popup("##AssetSortMenu")
        elif sort_action == "reverse":
            browser.state.sort_reverse = not browser.state.sort_reverse
        with browser_popup_surface():
            if imgui.begin_popup("##AssetSortMenu"):
                try:
                    if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                        imgui.close_current_popup()
                    for key, label in SORT_RULES:
                        if draw_choice_row("##Sort:" + key, ChoiceRow(filter_label(label), browser.state.sort == key), 180 * unit, unit=unit):
                            browser.state.sort = key
                            imgui.close_current_popup()
                        browser._rect("sort:" + key)
                finally:
                    imgui.end_popup()
        extra_height = 35 * unit if sort_wrap else 0
        imgui.set_cursor_screen_pos((end[0], end[1] + extra_height))
        browser.control_rects.update({"filter:" + key: rect for key, rect in result.rects.items()})
        if result.action.startswith("remove:"):
            self.clear(result.action.split(":", 1)[1])
        elif result.action == "clear":
            self.clear()
        elif result.action == "save":
            browser._folder_context, browser._folder_name = "", ""
            browser._new_folder_smart, browser._folder_popup = True, True
            browser._folder_parent = ""
        elif result.action:
            if result.action == "colors":
                self._open_color()
            imgui.open_popup("##AssetConditionMenu:" + result.action)
        for key, _label, _icon in (*FIELDS, *EXTRA, ("more", "", "")):
            popup = "##AssetConditionMenu:" + key
            if not imgui.is_popup_open(popup):
                continue
            rect = result.rects.get(key, result.rects["more"])
            # Dear ImGui owns popup clipping/flipping; explicit size bounds avoid off-screen menus.
            imgui.set_next_window_pos((rect[0], rect[1] + rect[3] + 5 * unit), imgui.Cond.APPEARING)
            imgui.set_next_window_size_constraints((180 * unit, 1),
                (min(280 * unit, max(180 * unit, browser.app.screen_width - 40 * unit)), max(100 * unit, browser.app.screen_height - 120 * unit)))
            with browser_popup_surface():
                if imgui.begin_popup(popup):
                    try:
                        browser.control_rects["filter:popup"] = (*imgui.get_window_pos(), *imgui.get_window_size())
                        if key == "colors" and cancel_color:
                            imgui.close_current_popup()
                        else:
                            self.menu(key, min(230 * unit, max(140 * unit, browser.app.screen_width - 70 * unit)))
                        if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                            imgui.close_current_popup()
                    finally:
                        imgui.end_popup()
        return result.height + extra_height

    def clear(self, key: str = "") -> None:
        state = self.browser.state
        keys = (key,) if key else ("kind", "tags", "folders", "shape", "format", "colors", "rating", "date", "size")
        for name in keys:
            if name in {"kind", "shape"}:
                setattr(state, name, "all")
            elif name == "rating":
                state.rating = 0
            elif name == "date":
                state.date_after = state.date_before = ""
            elif name == "size":
                state.min_width = state.min_height = 0
                state.min_duration = state.max_duration = 0
            else:
                setattr(state, name, "")
            if name == "colors":
                state.color_hex = ""
                self._color_before, self._color_dirty = None, False
        state.scroll = 0
        self.ranges.clear()
        self.browser._restore_scroll = True

    def menu(self, key: str, width: float) -> None:
        browser, unit, state = self.browser, self.browser.unit, self.browser.state
        if key == "colors":
            result = draw_color_picker("##AssetColor", self.color, width, unit=unit)
            self._color_dirty = self._color_dirty or (
                result.state.hex, result.state.tolerance, result.state.mode
            ) != (self.color.hex, self.color.tolerance, self.color.mode)
            self.color = result.state
            self._preview_color(dragging=result.dragging)
            browser.control_rects.update({"color:" + name: rect for name, rect in result.rects.items()})
            return
        if key == "more":
            _, self.search[key] = draw_filter_field("##FilterSearch:more", self.search.get(key, ""), "Search", width, unit=unit)
            for name, label, icon in (*FIELDS, *EXTRA):
                if self.search[key].casefold() not in filter_label(label).casefold():
                    continue
                if draw_browser_button("##ExtraFilter:" + name, filter_label(label), width, unit=unit,
                                       icon=material_icon(icon), active=name in state.pinned_filters):
                    if name in state.pinned_filters:
                        state.pinned_filters.remove(name)
                    else:
                        state.pinned_filters.append(name)
            return
        if key in {"kind", "shape", "tags", "folders", "format", "colors"}:
            _, self.search[key] = draw_filter_field("##FilterSearch:" + key, self.search.get(key, ""), "Search", width, unit=unit)
            selected = values(state.__dict__[key])
            for value, label, count in self._choices(key):
                if self.search[key].casefold() not in label.casefold():
                    continue
                if draw_choice_row("##FilterOption:" + key + value, ChoiceRow(label, value in selected, str(count) if count else ""), width, unit=unit):
                    selected.remove(value) if value in selected else selected.append(value)
                    setattr(state, key, ",".join(selected) or ("all" if key in {"kind", "shape"} else ""))
                browser._rect("filter:option:" + key + ":" + value)
        elif key == "rating":
            for rating in range(1, 6):
                if draw_choice_row("##RatingFilter:" + str(rating), ChoiceRow("★" * rating + "  " + _T("or more"), state.rating == rating), width, unit=unit):
                    state.rating = 0 if state.rating == rating else rating
                browser._rect("filter:option:rating:" + str(rating))
        elif key == "date":
            for days, label in ((1, "Today"), (7, "Last 7 days"), (30, "Last 30 days")):
                value = (date.today() - timedelta(days=days - 1)).isoformat()
                if draw_choice_row("##DateFilter:" + str(days), ChoiceRow(filter_label(label), state.date_after == value), width, unit=unit):
                    state.date_after, state.date_before = value, ""
            for name, label in (("date_after", "From date"), ("date_before", "To date")):
                imgui.text_disabled(filter_label(label))
                changed, value = draw_filter_field("##Range:" + name, state.__dict__[name], "YYYY-MM-DD", width, unit=unit)
                if changed:
                    setattr(state, name, value)
        elif key == "size":
            for name, label in (("min_width", "Min width"), ("min_height", "Min height"), ("min_duration", "Min duration (s)"), ("max_duration", "Max duration (s)")):
                imgui.text_disabled(filter_label(label))
                current = state.__dict__[name]
                changed, value = draw_filter_field("##Range:" + name, self.ranges.get(name, str(current) if current else ""), "0", width, unit=unit)
                if changed:
                    self.ranges[name] = value
                    try:
                        number = float(value) if "duration" in name else int(value)
                        if 0 <= number <= 100000:
                            setattr(state, name, number)
                    except ValueError:
                        if not value:
                            setattr(state, name, 0)
        imgui.separator()
        if key in {"kind", "shape", "tags", "folders", "format", "colors"}:
            imgui.text_disabled(_T("Match all tags" if key == "tags" else "Match any"))
        if draw_browser_button("##ClearCondition:" + key, _T("Clear"), width, unit=unit):
            self.clear(key)
        browser._rect("filter:clear:" + key)
