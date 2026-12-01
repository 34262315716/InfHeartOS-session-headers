"""Tag picker and central management; the existing browser owns assets and selection."""
from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from slimgui import imgui

from ...i18n import _T
from ..assets.tag_editing import TagEditReceipt, clean_tag, edit_tags, rename_tag, undo_tag_edit
from ..gui.asset_browser_chrome import browser_popup_surface, draw_browser_button, draw_browser_icon_button
from ..gui.asset_filter_controls import ChoiceRow, draw_choice_row, draw_filter_field, draw_tag_filter
from ..gui.material_symbols import material_icon

if TYPE_CHECKING:
    from .asset_browser import AssetBrowser


class AssetTags:
    def __init__(self, browser: AssetBrowser) -> None:
        self.browser = browser
        self.keys: tuple[str, ...] = ()
        self.changes: dict[str, bool] = {}
        self.search = ""
        self.open_requested = False
        self.active = False
        self.receipts: tuple[TagEditReceipt, ...] = ()
        self.editing = ""
        self.new_name = ""
        self.merge = False
        self.message = ""
        self._token: tuple | None = None
        self._counts: Counter[str] = Counter()
        self._projection_before: tuple[str, tuple[str, ...]] | None = None
        self._projection_after: tuple[str, tuple[str, ...]] | None = None

    def counts(self) -> Counter[str]:
        token = self.browser._token
        if token != self._token:
            self._token = token
            self._counts = Counter(tag for asset in self.browser.snapshot.assets.values() for tag in asset.tags)
        return self._counts

    def open(self, keys: tuple[str, ...]) -> None:
        self.keys, self.changes, self.search = keys, {}, ""
        self.open_requested, self.active = True, True

    def filter(self, tag: str) -> None:
        state = self.browser.state
        state.tags = ",".join(dict.fromkeys((*filter(None, state.tags.split(",")), tag)))
        state.filters_open = True
        state.scroll = 0
        state.preview = ""
        if state.section == "tags":
            state.section, state.category = "all", "all"
            state.search = ""
        self.browser._restore_scroll = True
        self.browser.persist()

    def apply(self) -> None:
        changes = dict(self.changes)
        if not changes:
            return
        def save(ids: tuple[str, ...]) -> None:
            self.receipts = edit_tags(self.browser.service.store, ids, changes)
            self._projection_before = self._projection_after = None
            self.message = _T("Tags updated")
            recent = [tag for tag, enabled in changes.items() if enabled]
            self.browser.state.recent_tags = list(dict.fromkeys((*recent, *self.browser.state.recent_tags)))[:20]
        self.browser._managed_action(self.browser.resolve(self.keys), save)

    def undo(self) -> None:
        if not self.receipts:
            return
        try:
            skipped = undo_tag_edit(self.browser.service.store, self.receipts)
            state = self.browser.state
            if not skipped and self._projection_before is not None and (state.tags, tuple(state.recent_tags)) == self._projection_after:
                state.tags, recent = self._projection_before
                state.recent_tags = list(recent)
                self.browser.persist()
            self._projection_before = self._projection_after = None
            self.receipts = ()
            self.message = _T("Manually edited tags were kept" if skipped else "Tag changes undone")
            self.browser.refresh(force=True)
        except (OSError, ValueError, RuntimeError) as exc:
            self.browser.app.push_error_message(str(exc))

    def feedback(self, width: float) -> None:
        if self.message:
            imgui.text_wrapped(self.message)
        if self.receipts:
            if draw_browser_button("##UndoManualTags", _T("Undo tag changes"), width, unit=self.browser.unit):
                self.undo()
            self.browser._rect("tags:undo")

    def draw_picker(self, width: float) -> None:
        browser, unit = self.browser, self.browser.unit
        popup = "##AssetTagPicker"
        if self.open_requested:
            imgui.open_popup(popup)
            self.open_requested = False
        imgui.set_next_window_size((260 * unit, 0), imgui.Cond.APPEARING)
        imgui.set_next_window_size_constraints((180 * unit, 1),
            (min(300 * unit, max(180 * unit, browser.app.screen_width - 40 * unit)),
             max(160 * unit, browser.app.screen_height - 110 * unit)))
        with browser_popup_surface():
            if imgui.begin_popup(popup):
                try:
                    browser.control_rects["tags:popup"] = (*imgui.get_window_pos(), *imgui.get_window_size())
                    available = max(1, imgui.get_content_region_avail()[0])
                    rows = browser.resolve(self.keys)
                    imgui.text_disabled(_T("Edit tags") + " · " + str(len(rows)))
                    _, self.search = draw_filter_field("##TagPickerSearch", self.search, "Search or create tag", available, unit=unit)
                    browser._rect("tags:search")
                    counts = self.counts()
                    attached = Counter(tag for row in rows if row.managed for tag in row.managed.tags)
                    names = list(dict.fromkeys((*attached, *browser.state.recent_tags, *counts, *self.changes)))
                    names = [tag for tag in names if self.search.casefold() in tag.casefold()]
                    imgui.begin_child("##TagPickerChoices", (available, min(220 * unit, max(72 * unit, browser.app.screen_height * .32))))
                    try:
                        for tag in names:
                            present = attached[tag]
                            mixed = 0 < present < len(rows) and tag not in self.changes
                            checked = self.changes.get(tag, present == len(rows))
                            hint = f"{present}/{len(rows)}" if mixed else str(counts[tag])
                            if draw_choice_row("##TagChoice:" + tag, ChoiceRow(tag, checked, hint, mixed), available - 12 * unit, unit=unit):
                                self.changes[tag] = not checked
                            browser._rect("tags:choice:" + tag)
                        query = self.search.strip()
                        if query and not any(tag.casefold() == query.casefold() for tag in names):
                            if draw_browser_button("##TagCreate", _T("Create tag") + " · " + query, available - 12 * unit, unit=unit):
                                try:
                                    self.changes[clean_tag(query)] = True
                                    self.search = ""
                                except ValueError as exc:
                                    browser.app.push_error_message(_T(str(exc)))
                            browser._rect("tags:create")
                    finally:
                        imgui.end_child()
                    imgui.begin_disabled(browser.busy or browser.snapshot.read_only or not self.changes)
                    if draw_browser_button("##ApplyTagEdits", _T("Apply to {count} assets").format(count=len(rows)), available,
                                           unit=unit, tone="reference_action"):
                        self.apply()
                        imgui.close_current_popup()
                        self.active = False
                    browser._rect("tags:apply")
                    imgui.end_disabled()
                    if draw_browser_button("##CancelTagEdits", _T("Cancel"), available, unit=unit, quiet=True):
                        imgui.close_current_popup()
                        self.active = False
                    if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                        imgui.close_current_popup()
                        self.active = False
                finally:
                    imgui.end_popup()
            elif not self.open_requested:
                self.active = False

    def draw_manager(self, width: float, height: float) -> None:
        browser, unit = self.browser, self.browser.unit
        imgui.begin_child("##AssetTagManager", (width, height))
        try:
            self.feedback(width)
            counts = self.counts()
            for tag, count in sorted(counts.items(), key=lambda item: item[0].casefold()):
                if browser.state.search.casefold() not in tag.casefold():
                    continue
                imgui.push_id(tag)
                try:
                    start = imgui.get_cursor_screen_pos()
                    if draw_tag_filter("##ManageTag:", tag + "  " + str(count), unit=unit, width=max(50 * unit, width - 76 * unit)):
                        self.filter(tag)
                    imgui.set_cursor_screen_pos((start[0] + width - 66 * unit, start[1]))
                    if draw_browser_icon_button("##RenameTag", material_icon("edit"), "Rename tag", unit=unit):
                        self.editing, self.new_name, self.merge = tag, tag, False
                    browser._rect("tags:rename:" + tag)
                    imgui.same_line()
                    if draw_browser_icon_button("##MergeTag", material_icon("groups"), "Merge tag", unit=unit):
                        self.editing, self.new_name, self.merge = tag, "", True
                    browser._rect("tags:merge:" + tag)
                    imgui.set_cursor_screen_pos((start[0], start[1] + 35 * unit))
                    imgui.dummy((1, 0))
                finally:
                    imgui.pop_id()
            if self.editing:
                imgui.separator()
                imgui.text_wrapped((_T("Merge tag") if self.merge else _T("Rename tag")) + " · " + self.editing)
                imgui.text_disabled(_T("{count} affected assets").format(count=counts[self.editing]))
                _, self.new_name = draw_filter_field("##RenameTagValue", self.new_name,
                    "Existing target tag" if self.merge else "New tag name", width - 12 * unit, unit=unit)
                browser._rect("tags:new_name")
                if self.merge:
                    candidates = [tag for tag in counts if tag.casefold() != self.editing.casefold()
                                  and self.new_name.casefold() in tag.casefold()]
                    imgui.begin_child("##MergeTagTargets", (width - 12 * unit, min(132 * unit, max(36 * unit, len(candidates) * 30 * unit))))
                    try:
                        for tag in candidates:
                            if draw_choice_row("##MergeTarget:" + tag, ChoiceRow(tag, self.new_name == tag, str(counts[tag])), width - 24 * unit, unit=unit):
                                self.new_name = tag
                            browser._rect("tags:merge_target:" + tag)
                    finally:
                        imgui.end_child()
                imgui.begin_disabled(browser.busy or browser.snapshot.read_only)
                if draw_browser_button("##ConfirmRenameTag", _T("Merge" if self.merge else "Save"), width - 12 * unit, unit=unit, tone="reference_action"):
                    try:
                        if self.merge and self.new_name not in counts:
                            raise ValueError("Choose an existing target tag")
                        old, new = self.editing, clean_tag(self.new_name)
                        self.receipts = rename_tag(browser.service.store, old, new, merge=self.merge)
                        self._projection_before = (browser.state.tags, tuple(browser.state.recent_tags))
                        browser.state.tags = ",".join(dict.fromkeys(new if tag == old else tag for tag in browser.state.tags.split(",") if tag))
                        browser.state.recent_tags = list(dict.fromkeys(new if tag == old else tag for tag in browser.state.recent_tags))
                        self._projection_after = (browser.state.tags, tuple(browser.state.recent_tags))
                        browser.persist()
                        self.editing, self.message = "", _T("Tags updated")
                        browser.refresh(force=True)
                    except (OSError, ValueError, RuntimeError) as exc:
                        browser.app.push_error_message(_T(str(exc)))
                browser._rect("tags:save_name")
                imgui.end_disabled()
                if draw_browser_button("##CancelRenameTag", _T("Cancel"), width - 12 * unit, unit=unit):
                    self.editing = ""
        finally:
            imgui.end_child()
