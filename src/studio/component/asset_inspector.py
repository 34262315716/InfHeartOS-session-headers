"""Persistent right inspector: single and batch editing in the browser itself.

Below the preview, name and actions the inspector stacks titled sections on
tinted plates. A click on a title folds its section; dragging a title moves
the section, and the order is kept in the browser state.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from pathlib import Path
from datetime import datetime
from functools import lru_cache

from slimgui import imgui

from ..account.task_history import parse_credits_consumed
from ..assets.browser_model import move_inspector_section
from ..assets.collections import PRESET_CATEGORY_LABELS, asset_collection_ids, category_filter_options
from ..assets.group_ui import draw_group_expand_button
from ..gui.asset_color_controls import draw_palette
from ..gui.asset_filter_controls import draw_tag_filter
from ..gui.texture import TexturePool
from ..gui.asset_browser_chrome import (BROWSER_SECTION_HEADER_HEIGHT, BrowserProperty, browser_popup_surface,
                                        draw_browser_button, draw_browser_navigation, draw_browser_properties,
                                        draw_browser_section_header, draw_browser_section_plate,
                                        draw_browser_stars, draw_splat_asset_button)
from ..gui.app.style_scopes import push_text_input
from ..gui.app.themes import get_theme
from ..gui.app.themes.asset_browser import asset_browser_colors
from ..gui.app.themes.presentation import is_palette_theme
from ..gui.material_symbols import material_icon
from ..gui.tooltip import request_item_tooltip
from ..spaces.source_ui import draw_source_navigation
from ...i18n import _T

if TYPE_CHECKING:
    from .asset_browser import AssetBrowser
    from ..assets.browser_model import BrowserAsset
    from ..assets.models import AssetCollection

SECTION_LABELS: dict[str, str] = {
    "tags": "Tags",
    "generation": "Generation info",
    "folders": "Folders",
    "properties": "Properties",
    "source": "Source URL",
    "note": "Note",
}
_IMAGE_EDITS = (("image_edit", "Image Edit"), ("text_edit", "Edit Text"),
                ("remove_background", "Remove Background"), ("upscale", "Upscale"))


@lru_cache(maxsize=512)
def _generation_time(timestamp: float) -> str:
    if timestamp <= 0:
        return ""
    try:
        return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M")
    except (OSError, OverflowError, ValueError):
        return ""


def _generation_cost(record: dict) -> BrowserProperty:
    """The credits a generation charged, or its quote while the charge is not settled."""
    actual = parse_credits_consumed(record.get("actual_cost"))
    if actual is not None:
        return BrowserProperty("Actual Cost", f"{actual} {_T('Credits')}")
    estimate = parse_credits_consumed(record.get("estimated_cost"))
    return BrowserProperty("Estimated Cost", _T("Unavailable") if estimate is None else f"{estimate} {_T('Credits')}")


@dataclass(frozen=True)
class _View:
    """What one frame's sections draw: the resolved rows and the frame's shared decisions."""
    rows: tuple[BrowserAsset, ...]
    selected: tuple[str, ...]
    readonly: bool
    accent_tone: str
    palette_theme: bool

    @property
    def row(self) -> BrowserAsset:
        return self.rows[0]

    @property
    def multiple(self) -> bool:
        return len(self.rows) > 1


class AssetInspector:
    def __init__(self, browser: AssetBrowser) -> None:
        self.browser = browser
        self._selection: tuple[str, ...] = ()
        self._source_selection: tuple[str, ...] | None = None
        self.draft: dict[str, str] = {}
        self.dirty: set[str] = set()
        self.append_tags = True
        self._folds = {"tags": True, "generation": True, "folders": True, "properties": True,
                       "source": False, "note": False}
        self._column_fit: dict[str, tuple[imgui.Font, float, float, tuple[str, ...], bool]] = {}
        # Plate heights measured last frame: the plate is drawn before its content.
        self._heights: dict[str, float] = {}
        # The section whose title is being dragged, and this frame's draggable plates (key, top, bottom).
        self._drag = ""
        self._bounds: list[tuple[str, float, float]] = []

    def _paired(self, group: str, labels: tuple[str, ...], half: float, padding: float) -> bool:
        """Pair a group's actions only when every translated label fits half a row."""
        font, size = imgui.get_font(), imgui.get_font_size()
        cached = self._column_fit.get(group)
        if cached is None or cached[0] is not font or cached[1:4] != (size, half, labels):
            fits = all(imgui.calc_text_size(label)[0] + padding <= half for label in labels)
            cached = self._column_fit[group] = (font, size, half, labels, fits)
        return cached[4]

    def _save(self) -> None:
        if not self.dirty or self.browser.busy:
            return
        browser = self.browser
        rows = browser.resolve(self._selection)
        values = {key: self.draft[key] for key in self.dirty}
        keys = {"name": values.get("name"), "note": values.get("note"), "source_url": values.get("source_url")}
        if "tags" in values:
            keys["tags"] = [tag.strip() for tag in values["tags"].replace("，", ",").split(",") if tag.strip()]
            keys["add_tags"] = len(rows) > 1 and self.append_tags
        frozen_keys = dict(keys)
        selection, values_saved = self._selection, dict(values)

        def save(ids: tuple[str, ...]) -> None:
            browser.service.store.edit_assets(ids, **frozen_keys)
            if self._selection == selection:
                self.dirty.difference_update(key for key, value in values_saved.items() if self.draft[key] == value)

        browser._managed_action(rows, save)

    def _input(self, key: str, label: str, width: float, *, multiline: bool = False, framed: bool = False) -> None:
        """A draft-backed text field; ``framed`` fields inside sections get a fill and border to read as inputs."""
        browser, unit = self.browser, self.browser.unit
        colors = asset_browser_colors()
        scope = push_text_input()
        imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (6 * unit, 5 * unit) if framed else (3 * unit, 6 * unit))
        imgui.push_style_var(imgui.StyleVar.FRAME_BORDER_SIZE, unit if framed else 0)
        imgui.push_style_color(imgui.Col.FRAME_BG, colors["field"] if framed else (0, 0, 0, 0))
        imgui.push_style_color(imgui.Col.BORDER, colors["field_border"])
        try:
            imgui.set_next_item_width(width)
            if multiline:
                submitted, value = imgui.input_text_multiline("##Inspector:" + key, self.draft[key],
                    (width, 72 * unit), imgui.InputTextFlags.WORD_WRAP)
                submitted = False
            else:
                submitted, value = imgui.input_text_with_hint("##Inspector:" + key, _T(label), self.draft[key],
                    imgui.InputTextFlags.ENTER_RETURNS_TRUE)
            browser._rect("edit:" + key)
            if value != self.draft[key]:
                self.draft[key] = value
                self.dirty.add(key)
            if submitted or imgui.is_item_deactivated_after_edit():
                self._save()
        finally:
            imgui.pop_style_color(2)
            imgui.pop_style_var(2)
            scope.pop()

    def reveal_generation(self) -> None:
        self._folds["generation"] = True
        self._source_selection = None

    # -- sections ------------------------------------------------------------

    def _visible_sections(self, view: _View, *, generation_first: bool) -> tuple[str, ...]:
        row = view.row
        hidden = {key for key, absent in (("generation", not row.generations or generation_first),
                                          ("properties", view.multiple)) if absent}
        return tuple(key for key in self.browser.inspector_sections if key not in hidden)

    def _section(self, key: str, view: _View, width: float, *, draggable: bool = True) -> None:
        """One titled section on its plate; the plate uses last frame's height and is remeasured."""
        browser, unit = self.browser, self.browser.unit
        if key == "tags" and browser.tags.active:
            self._folds["tags"] = True
        pad = 8 * unit
        header = BROWSER_SECTION_HEADER_HEIGHT * unit
        start = imgui.get_cursor_screen_pos()
        dragging = draggable and self._drag == key
        height = self._heights.get(key, header)
        draw_browser_section_plate(start, (start[0] + width, start[1] + height), unit=unit, lifted=dragging)
        opened = self._folds[key]
        clicked = draw_browser_section_header("##InspectorSection:" + key, SECTION_LABELS[key], opened, width,
                                              unit=unit, draggable=draggable, dragging=dragging)
        browser._rect("inspector:section:" + key)
        if (draggable and not self._drag and imgui.is_item_active()
                and imgui.is_mouse_dragging(imgui.MouseButton.LEFT, 4 * unit)):
            self._drag = key
        # The release that ends a drag over its own title is not a click.
        if clicked and self._drag != key:
            opened = self._folds[key] = not opened
        bottom = start[1] + header
        if opened:
            imgui.set_cursor_screen_pos((start[0] + pad, bottom + 2 * unit))
            imgui.begin_group()
            imgui.push_text_wrap_pos(imgui.get_cursor_pos_x() + max(1.0, width - 2 * pad))
            try:
                self._section_body(key, view, max(1.0, width - 2 * pad))
            finally:
                imgui.pop_text_wrap_pos()
                imgui.end_group()
            bottom = imgui.get_item_rect_max()[1] + pad
        if abs(bottom - start[1] - height) > .5:
            self._heights[key] = bottom - start[1]
        if draggable:
            self._bounds.append((key, start[1], bottom))
        imgui.set_cursor_screen_pos((start[0], bottom))
        imgui.dummy((width, 0))

    def _section_body(self, key: str, view: _View, width: float) -> None:
        if key == "tags":
            self._tags(view, width)
        elif key == "generation":
            self._generation(view, width)
        elif key == "folders":
            self._folders(view, width)
        elif key == "properties":
            self._properties(view, width)
        elif key == "source":
            self._source(view, width)
        elif key == "note":
            imgui.begin_disabled(view.readonly)
            try:
                self._input("note", "Note", width, multiline=True, framed=True)
            finally:
                imgui.end_disabled()

    def _track_drag(self, visible: tuple[str, ...], left: float, width: float) -> None:
        """Show where the dragged section lands, scroll near the edges and drop it on release."""
        key = self._drag
        if not key:
            return
        if key not in visible or imgui.is_key_pressed(imgui.Key.KEY_ESCAPE):
            self._drag = ""
            return
        browser, unit = self.browser, self.browser.unit
        mouse_y = imgui.get_mouse_pos()[1]
        others = [(other, top, bottom) for other, top, bottom in self._bounds if other != key]
        index = sum(1 for _other, top, bottom in others if (top + bottom) / 2 < mouse_y)
        if others:
            gap = imgui.get_style().item_spacing[1]
            y = others[index][1] - gap / 2 if index < len(others) else others[-1][2] + gap / 2
            imgui.get_window_draw_list().add_line((left, y), (left + width, y),
                                                  imgui.get_color_u32(asset_browser_colors()["accent"]), 2 * unit)
        imgui.set_mouse_cursor(imgui.MouseCursor.HAND)
        window_top = imgui.get_window_pos()[1]
        window_bottom = window_top + imgui.get_window_size()[1]
        if mouse_y < window_top + 24 * unit:
            imgui.set_scroll_y(max(0.0, imgui.get_scroll_y() - 8 * unit))
        elif mouse_y > window_bottom - 24 * unit:
            imgui.set_scroll_y(min(imgui.get_scroll_max_y(), imgui.get_scroll_y() + 8 * unit))
        if not imgui.is_mouse_down(imgui.MouseButton.LEFT):
            self._drag = ""
            browser.save_inspector_sections(move_inspector_section(browser.inspector_sections, visible, key, index))

    def _tags(self, view: _View, width: float) -> None:
        browser, unit = self.browser, self.browser.unit
        rows, multiple = view.rows, view.multiple
        tags = dict.fromkeys(tag for value in rows if value.managed for tag in value.managed.tags)
        tag_start = imgui.get_cursor_screen_pos()
        tag_x, tag_y = tag_start
        for index, tag in enumerate(tags):
            count = sum(value.managed is not None and tag in value.managed.tags for value in rows)
            label = tag + (f" {count}/{len(rows)}" if multiple and count < len(rows) else "")
            chip_width = min(width, imgui.calc_text_size(label)[0] + 37 * unit)
            if tag_x > tag_start[0] and tag_x + chip_width > tag_start[0] + width:
                tag_x, tag_y = tag_start[0], tag_y + 31 * unit
            imgui.set_cursor_screen_pos((tag_x, tag_y))
            if draw_tag_filter("##AssetTag:" + str(index), label, unit=unit, width=width):
                browser.tags.filter(tag)
            browser._rect("tags:filter:" + tag)
            tag_x += chip_width + 6 * unit
        imgui.set_cursor_screen_pos((tag_start[0], tag_y + (31 * unit if tags else 0)))
        half = (width - imgui.get_style().item_spacing[0]) / 2
        show_visual_tags = any(value.kind != "splat" for value in rows)
        paired = show_visual_tags and self._paired("tags", (_T("Add tag"), _T("AI tags")), half, 35 * unit)
        imgui.begin_disabled(view.readonly)
        try:
            if draw_browser_button("##AddAssetTag", _T("Add tag"), half if paired else width, unit=unit,
                                   icon=material_icon("new"), height=25, quiet=not view.palette_theme):
                browser.tags.open(view.selected)
            browser._rect("tags:add")
            if paired:
                imgui.same_line()
            if show_visual_tags:
                colors = asset_browser_colors()
                if draw_browser_button("##AssetVisualTags", _T("AI tags"), half if paired else width,
                                       unit=unit, tone=view.accent_tone, icon=material_icon("image_edit_ai"), height=25,
                                       icon_tint=colors["link"] if view.palette_theme else None):
                    browser.tagging.open(view.selected)
                browser._rect("ai:open")
        finally:
            imgui.end_disabled()
        browser.tags.feedback(width)

    def _generation(self, view: _View, width: float) -> None:
        browser, unit, row = self.browser, self.browser.unit, view.row
        if row.prompt:
            imgui.text_wrapped(row.prompt)
        else:
            imgui.text_disabled(_T("No text prompt"))
        half = (width - imgui.get_style().item_spacing[0]) / 2
        paired = bool(row.prompt) and self._paired(
            "generation", (_T("Copy prompt"), _T("Reuse parameters")), half, 16 * unit)
        if row.prompt:
            if draw_browser_button("##InspectorCopyPrompt", _T("Copy prompt"), half if paired else width,
                                   unit=unit, icon="" if paired else material_icon("copy")):
                browser.action("copy_prompt", [row.key])
            browser._rect("copy_prompt")
        if paired:
            imgui.same_line()
        if draw_browser_button("##InspectorParameters", _T("Reuse parameters"),
                               half if paired else width, unit=unit, tone=view.accent_tone):
            browser.action("parameters", [row.key])
        browser._rect("parameters")
        for record in row.generations:
            created = record.get("created_at") or record.get("timestamp", 0)
            date = _generation_time(float(created)) if type(created) in {int, float} else ""
            draw_browser_properties((BrowserProperty("Model", str(record.get("model", ""))),
                BrowserProperty("Task", str(record.get("task_id", ""))),
                BrowserProperty("Created", date or _T("Unavailable")), _generation_cost(record)), width, unit=unit)
        # Pickers have no task list to open.
        if not browser.selection_mode:
            if draw_browser_button("##InspectorTasks", _T("View in task list"), width, unit=unit,
                                   icon=material_icon("tasks")):
                browser.open_task_list()
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Open the task list in the asset library to see every generation task"))
            browser._rect("inspector:tasks")

    def _folder_depth(self, folder: AssetCollection) -> int:
        collections = self.browser.snapshot.collections
        depth, parent, visited = 0, folder.parent_id, {folder.id}
        while parent in collections and parent not in visited:
            visited.add(parent)
            depth += 1
            parent = collections[parent].parent_id
        return depth

    def _folder_path(self, folder: AssetCollection) -> str:
        """``Parent / Child`` so a nested folder is told apart from a same-named one elsewhere."""
        collections = self.browser.snapshot.collections
        names, parent, visited = [folder.name], folder.parent_id, {folder.id}
        while parent in collections and parent not in visited:
            visited.add(parent)
            names.append(collections[parent].name)
            parent = collections[parent].parent_id
        return " / ".join(reversed(names))

    def _folders(self, view: _View, width: float) -> None:
        """The folders and category the selection is in; a row opens that folder, the button edits membership."""
        browser, unit, rows = self.browser, self.browser.unit, view.rows
        snapshot = browser.snapshot
        memberships = [asset_collection_ids(snapshot, value.managed) if value.managed else set() for value in rows]
        folders = [folder for folder in browser.folder_rows() if not folder.query]
        shown = False
        for key, label in PRESET_CATEGORY_LABELS.items():
            count = sum(value.managed is not None and value.managed.category == key for value in rows)
            if count:
                shown = True
                suffix = f"  {count}/{len(rows)}" if count < len(rows) else ""
                if draw_browser_navigation("inspector-category:" + key, _T(label) + suffix, material_icon("groups"),
                                           None, selected=browser.state.category == key, width=width, unit=unit):
                    browser.open_category(key)
        for folder in folders:
            count = sum(folder.id in ids for ids in memberships)
            if not count:
                continue
            shown = True
            suffix = f"  {count}/{len(rows)}" if count < len(rows) else ""
            if draw_browser_navigation("inspector-folder:" + folder.id, self._folder_path(folder) + suffix,
                                       material_icon("groups"), None, selected=browser.state.category == folder.id,
                                       width=width, unit=unit):
                browser.open_category(folder.id)
            browser._rect("folders:open:" + folder.id)
        if not shown:
            imgui.text_disabled(_T("Uncategorized"))
        imgui.begin_disabled(view.readonly)
        try:
            if draw_browser_button("##AssignFolder", _T("Manage folders"), width, unit=unit,
                                   icon=material_icon("groups"), height=28):
                imgui.open_popup("##AssetMemberships")
            browser._rect("folders")
        finally:
            imgui.end_disabled()
        with browser_popup_surface():
            if imgui.begin_popup("##AssetMemberships"):
                try:
                    for folder, ids in ((folder, folder.id) for folder in folders):
                        present = all(ids in value for value in memberships)
                        depth = min(self._folder_depth(folder), 5)
                        imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + depth * 9 * unit)
                        if draw_browser_button("##Membership:" + folder.id, folder.name + ("  ✓" if present else ""),
                                               (190 - min(depth, 5) * 9) * unit, unit=unit, active=present):
                            browser._managed_action(list(rows), lambda keys, folder_id=folder.id, remove=present:
                                browser.service.store.assign_collection(keys, folder_id, remove=remove))
                    imgui.separator()
                    for category, label, _count in category_filter_options(snapshot):
                        if category not in {"all", "uncategorized"} and category not in snapshot.collections:
                            current = all(value.managed is not None and value.managed.category == category
                                          for value in rows)
                            if imgui.selectable(_T(label), current)[0]:
                                browser._managed_action(list(rows), lambda keys, key=category:
                                    browser.service.store.set_assets_category(keys, key))
                finally:
                    imgui.end_popup()

    def _properties(self, view: _View, width: float) -> None:
        browser, row = self.browser, view.row
        fields = [*browser._file_properties(row), BrowserProperty("Type", Path(row.path).suffix.lstrip(".").upper()),
                  BrowserProperty("Source", _T("Generated" if row.generations else "Imported"))]
        info = browser._media_info.get(row.path, row.managed.media_info if row.managed else {})
        if info.get("duration"):
            fields.append(BrowserProperty("Duration", f"{info['duration']:.2f} s"))
        if info.get("fps"):
            fields.append(BrowserProperty("Frame rate", f"{info['fps']:.2f}"))
        draw_browser_properties(tuple(fields), width, unit=browser.unit)
        if row.kind == "group" and row.managed:
            imgui.begin_disabled(view.readonly)
            try:
                draw_group_expand_button(row.managed, browser.service, browser.app)
            finally:
                imgui.end_disabled()

    def _source(self, view: _View, width: float) -> None:
        browser, row = self.browser, view.row
        imgui.begin_disabled(view.readonly)
        try:
            self._input("source_url", "Source URL", width, framed=True)
        finally:
            imgui.end_disabled()
        if row.managed and row.managed.source_locations:
            if draw_source_navigation(browser.app, row.managed.source_locations, "asset:" + row.key,
                                      size=(width, 28 * browser.unit)):
                browser.app.settings_panel._history_window.close()

    # -- frame ---------------------------------------------------------------

    def _image_edits(self, view: _View, width: float) -> None:
        browser, row = self.browser, view.row
        half = (width - imgui.get_style().item_spacing[0]) / 2
        paired = self._paired("edit", tuple(_T(label) for _action, label in _IMAGE_EDITS), half, 16 * browser.unit)
        imgui.begin_disabled(view.readonly)
        try:
            for index, (action, label) in enumerate(_IMAGE_EDITS):
                if paired and index % 2:
                    imgui.same_line()
                if draw_browser_button("##Inspector:" + action, _T(label), half if paired else width, unit=browser.unit):
                    browser.action(action, [row.key])
        finally:
            imgui.end_disabled()

    def _derived(self, view: _View, width: float) -> None:
        browser, row = self.browser, view.row
        if row.managed and row.managed.derived_from:
            source = browser.snapshot.assets.get(row.managed.derived_from)
            if source is not None:
                if browser._button(_T("Derived from") + " · " + source.display_name + "##SourceAsset",
                                   width=width / browser.unit):
                    match = next((value for value in browser.rows if value.managed and value.managed.id == source.id), None)
                    if match is not None:
                        browser.state.playback_positions[match.key] = row.managed.source_time
                        browser.open_preview(match.key)
        if row.managed:
            children = [value for value in browser.rows if value.managed and value.managed.derived_from == row.managed.id]
            for child in children:
                if browser._button(child.name + "##Derived:" + child.key, width=width / browser.unit):
                    browser.open_preview(child.key)

    def draw(self, width: float, height: float, *, generation_first: bool = False) -> None:
        browser, unit = self.browser, self.browser.unit
        colors = asset_browser_colors()
        # Palette themes keep one emphasized action per panel; Neon keeps its
        # authored accent on the AI and reuse actions.
        theme = get_theme()
        palette_theme = is_palette_theme(theme)
        accent_tone = "" if palette_theme else "reference_action"
        imgui.push_style_color(imgui.Col.CHILD_BG, colors["inspector"])
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (14 * unit, 10 * unit))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (5 * unit, 8 * unit))
        imgui.begin_child("##AssetBrowserInspector", (width, height), child_flags=imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING)
        try:
            if browser.tagging.active:
                browser.tagging.draw(max(1, imgui.get_content_region_avail()[0]), height)
                return
            rows = browser.resolve([browser.state.preview] if browser.state.preview else browser.state.selected)
            if not rows:
                if self._selection:
                    self._save()
                    self._selection = ()
                    browser.lifecycle.probe.invalidate()
                self._drag = ""
                imgui.text_disabled(_T("Asset details"))
                return
            selected = tuple(row.key for row in rows)
            row, multiple = rows[0], len(rows) > 1
            if selected != self._selection:
                self._save()
                browser.lifecycle.probe.invalidate()
                self._selection = selected
                self.dirty.clear()
                self.draft = dict(name="" if multiple else row.name,
                    note="" if multiple else row.managed.note if row.managed else "",
                    tags="" if multiple else ", ".join(row.managed.tags) if row.managed else "",
                    source_url="" if multiple else row.managed.source_url if row.managed else "")
            readonly = browser.busy or browser.snapshot.read_only or any(value.hidden for value in rows)
            view = _View(tuple(rows), selected, readonly, accent_tone, palette_theme)
            content_width = max(1, imgui.get_content_region_avail()[0])
            if generation_first and not multiple:
                if selected != self._source_selection:
                    imgui.set_scroll_y(0.0)
                    self._source_selection = selected
                imgui.text_disabled(_T("Original asset"))
                if row.generations:
                    self._section("generation", view, content_width, draggable=False)
                else:
                    imgui.text_disabled(_T("No generation record"))
                imgui.separator()
            if row.kind == "model" and browser.state.preview and not multiple:
                viewer = browser.viewer
                if viewer.model.missing_textures:
                    imgui.text_colored(colors["danger"], _T("Missing textures") + f" · {len(viewer.model.missing_textures)}")
                    if imgui.is_item_hovered():
                        request_item_tooltip("\n".join(viewer.model.missing_textures))
                    if draw_browser_button("##LocateModelTextures", _T("Locate texture folder"), content_width, unit=unit):
                        browser.action("folder", [row.key])
                imgui.dummy((0, 8 * unit))
            imgui.text_disabled(_T("Asset details"))
            status = _T("Saving" if browser.busy or self.dirty else "Saved")
            imgui.same_line(max(0, imgui.get_style().window_padding[0] + content_width - imgui.calc_text_size(status)[0]))
            imgui.text_disabled(status)
            if not multiple:
                tex_id, exists = browser.texture(row)
                texture = TexturePool.get_tex(tex_id)
                if texture is not None:
                    start = imgui.get_cursor_screen_pos()
                    factor = min(content_width / max(1, texture.width), 116 * unit / max(1, texture.height))
                    w, h = texture.width * factor, texture.height * factor
                    lo = (start[0] + (content_width - w) / 2, start[1])
                    hi = (lo[0] + w, lo[1] + h)
                    draw = imgui.get_window_draw_list()
                    draw.add_image(tex_id, lo, hi)
                    imgui.dummy((content_width, h + 6 * unit))
                if row.kind != "splat":
                    info = browser._media_info.get(row.path, row.managed.media_info if row.managed else {})
                    imgui.text_disabled(_T("Sampled colors" if info.get("color_source") == "sampled_frames" else
                                           "Cover colors" if row.kind == "model" else "Main colors"))
                    color = draw_palette("##AssetPalette", tuple(info.get("palette", [])), content_width, unit=unit,
                                         selected=browser.state.color_hex, rects=browser.control_rects)
                    if color:
                        browser.filters.toggle_color(color)
                    browser._rect("color:palette")
                imgui.spacing()
            if row.managed and row.managed.storage_mode == "external" and not multiple:
                browser.lifecycle.inspect(row.managed, content_width)
            imgui.begin_disabled(readonly)
            try:
                self._input("name", "Batch name {n}" if multiple else "Name", content_width)
            finally:
                imgui.end_disabled()
            if not multiple:
                summary = Path(row.path).suffix.lstrip(".").upper()
                fields = browser._file_properties(row)
                summary += " · " + next((field.value for field in fields if field.label == "Size"), "")
                imgui.text_disabled(summary)
            else:
                imgui.text_disabled(_T("{count} selected assets").format(count=len(rows)))
            imgui.spacing()
            if not multiple and row.kind == "splat":
                if not (browser.selection_mode or row.hidden):
                    if draw_splat_asset_button("##InspectorPlaceSplat", content_width, unit=unit, enabled=exists, height=32):
                        browser.action("place_splat", selected)
                    browser._rect("inspector:splat_action")
                imgui.begin_disabled(not exists)
                try:
                    if draw_browser_button("##InspectorExportSplat", _T("Export"), content_width, unit=unit,
                                           icon=material_icon("download"), height=32):
                        browser.action("export_splat", selected)
                finally:
                    imgui.end_disabled()
            elif not any(value.hidden or value.kind == "splat" for value in rows):
                if draw_browser_button("##InspectorReference", _T("Reference to Agent"), content_width,
                        unit=unit, tone="emphasis", icon=material_icon("image_edit_ai"), height=32):
                    if browser.selection_mode:
                        # In a picker this is its own confirmation: the separate hand-off
                        # attached the files behind the picker's back and its Reference
                        # then refused with "destination changed". The inspector may
                        # show the previewed asset; that is what the user referenced.
                        browser.state.selected = list(selected)
                        browser.selection_confirmed = True
                    else:
                        browser.action("reference", selected)
                browser._rect("reference")
            if row.kind == "image" and not multiple and not row.hidden:
                self._image_edits(view, content_width)
            imgui.spacing()
            imgui.begin_disabled(readonly)
            try:
                rating = min(value.managed.rating if value.managed else 0 for value in rows)
                value = draw_browser_stars("##AssetRating", rating, content_width, unit=unit)
                if rating != value:
                    browser._managed_action(rows, lambda ids, number=value: browser.service.store.edit_assets(ids, rating=number))
            finally:
                imgui.end_disabled()
            visible = self._visible_sections(view, generation_first=generation_first)
            self._bounds.clear()
            for key in visible:
                self._section(key, view, content_width)
            self._track_drag(visible, imgui.get_cursor_screen_pos()[0], content_width)
            # The picker is a popup: it keeps drawing whether or not the Tags section is open.
            browser.tags.draw_picker(content_width)
            self._derived(view, content_width)
            imgui.set_cursor_pos_y(max(imgui.get_cursor_pos_y() + 12 * unit, height - 42 * unit))
            if any(value.hidden for value in rows):
                imgui.begin_disabled(browser.busy or browser.snapshot.read_only)
                if browser._button(_T("Restore") + "##InspectorRestore", width=content_width / unit, tone="primary"):
                    browser.action("restore", selected)
                imgui.end_disabled()
            else:
                imgui.begin_disabled(readonly)
                favorite = all(value.favorite for value in rows)
                if draw_browser_button("##InspectorFavorite", _T("Unfavorite" if favorite else "Favorite"),
                        (content_width - 6 * unit) / 2, unit=unit, icon="assets/actions/favorite", active=favorite):
                    browser.action("unfavorite" if favorite else "favorite", selected)
                browser._rect("favorite")
                imgui.same_line()
                if draw_browser_button("##InspectorMore", _T("More"), (content_width - 6 * unit) / 2,
                                       unit=unit, icon=material_icon("more")):
                    browser._menu.request_open(selected)
                browser._rect("inspector:more")
                imgui.end_disabled()
        finally:
            imgui.end_child()
            imgui.pop_style_var(2)
            imgui.pop_style_color()
