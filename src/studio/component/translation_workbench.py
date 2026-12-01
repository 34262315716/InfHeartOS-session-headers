"""Production translation proofreading window using asset-library chrome."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import time
from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from ...i18n import _T
from ...i18n.locales import active_locale
from ...i18n.proofreading import INDEX_PATH, runtime
from ...i18n.proofreading.model import Catalog, Entry, format_error, status
from ...i18n.proofreading.store import DraftStore
from ...i18n.proofreading.glossary import Glossary, Term
from ...i18n.proofreading.exchange import ImportRow, apply_import, encode_package, export_package, read_package, review_package
from ...logger import logger
from ..gui.asset_browser_chrome import draw_browser_button, draw_browser_navigation, draw_browser_search
from ..gui.app.themes.asset_browser import asset_browser_colors
from ..gui.app.style_scopes import push_shell_window, push_text_input
from ..gui.components.translation_rows import TranslationRow, draw_translation_row
from ..gui.display_scale import ui_unit
from ..gui.header_close import draw_header_close_button
from ..gui.material_symbols import material_icon
from ..gui.tooltip import request_item_tooltip
from ..panels.types import AIStudioPanelType
from .feedback_file_dialogs import FeedbackFileDialogs

if TYPE_CHECKING:
    from ..panels.app import AIStudio

LABELS = {"all": "All", "review": "Needs proofreading", "reviewed": "Reviewed", "missing": "Untranslated",
          "error": "Format error", "stale": "Source changed", "source": "Source language",
          "ready": "Ready to merge", "metadata": "Review metadata", "conflict": "Conflict",
          "source_changed": "Source changed", "same": "Unchanged", "keep_local": "Keep local",
          "unknown": "Unknown entry", "duplicate": "Duplicate entry", "empty": "Empty translation"}
LANGUAGES = {"zh_HANS": "简体中文", "en_US": "English", "ja_JP": "日本語", "ko_KR": "한국어"}


class TranslationWorkbench:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self.visible = False
        self.enabled = False
        self.catalog: Catalog | None = None
        self.store: DraftStore | None = None
        self.glossary: Glossary | None = None
        self.glossary_incoming: dict[str, Term] = {}
        self.term_source = self.term_translation = self.term_note = ""
        self.term_key = ""
        self._term_match_key = ""
        self._term_matches: tuple[Entry, ...] = ()
        self.future: Future[Catalog] | None = None
        self.worker: ThreadPoolExecutor | None = None
        self.dialogs = FeedbackFileDialogs(app)
        self.locale = "zh_HANS"
        self.view = "terms"
        self.module = "All modules"
        self.filter = "all"
        self.query = ""
        self.selected = ""
        self.message = ""
        self.incoming: list[ImportRow] = []
        self.incoming_locale = "zh_HANS"
        self.import_path = ""
        self.import_selected = 0
        self.scope = "changes"
        self.format = "json"
        self._filter_key: tuple | None = None
        self.filtered: tuple[Entry, ...] = ()
        self.counts: Counter[str] = Counter()
        self.modules: Counter[str] = Counter()
        self._save_at = 0.0
        self._focus = False
        self._picked = ""
        self._rows_key: tuple | None = None
        self._rows: list[TranslationRow] = []
        self.control_rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        self.rect: tuple[tuple[float, float], tuple[float, float]] | None = None

    def open(self) -> None:
        self.enabled = self.visible = self._focus = True
        runtime.start()
        if self.store is None:
            try:
                directory = Path(bpy.utils.user_resource("CONFIG", path="InfHeartOS/translation-proofreading", create=True))
                self.store = DraftStore(directory / "drafts.json")
                self.glossary = Glossary(directory / "glossary.json")
                self.locale = self.store.view.get("locale", active_locale())
                if self.locale not in LANGUAGES:
                    self.locale = "zh_HANS"
                self.selected = self.store.view.get("selected", "")
                self.query = self.store.view.get("query", "")
                self.module = self.store.view.get("module", "All modules")
                self.filter = self.store.view.get("filter", "all")
            except (OSError, ValueError, TypeError, KeyError) as error:
                self.fail(error)
        if self.catalog is None and self.future is None:
            self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="translation-index")
            self.future = self.worker.submit(Catalog.load, INDEX_PATH)

    def fail(self, error: Exception) -> None:
        self.message = _T("Translation proofreading failed: {error}").format(error=str(error))
        logger.exception("Translation proofreading: %s", error)

    def save(self) -> None:
        if self.store is not None:
            self.store.view.update(locale=self.locale, selected=self.selected, query=self.query,
                                   module=self.module, filter=self.filter)
            self.store.save()
        self._save_at = 0.0

    def close(self) -> None:
        try:
            self.save()
        except OSError as error:
            self.fail(error)
            return
        self.visible = self.enabled = False
        runtime.stop()

    def owns_event(self, event: bpy.types.Event | None) -> bool:
        if not self.enabled or event is None or self.visible:
            return False
        if event.type == "ESC":
            return True
        if not runtime.picking:
            return False
        if event.type not in {"LEFTMOUSE", "RIGHTMOUSE", "MIDDLEMOUSE"}:
            return event.value in {"PRESS", "RELEASE"} and event.type not in {
                "WHEELUPMOUSE", "WHEELDOWNMOUSE", "WHEELLEFTMOUSE", "WHEELRIGHTMOUSE",
                "WINDOW_ACTIVATE", "WINDOW_DEACTIVATE"}
        point = self.app.event_imgui_mouse_position(event)
        for key in ("return", "pick-toggle"):
            rect = self.control_rects.get(key)
            if rect and point and rect[0][0] <= point[0] <= rect[1][0] and rect[0][1] <= point[1] <= rect[1][1]:
                return False
        return True

    def hit_test(self, point: tuple[float, float]) -> bool:
        if not self.visible or self.rect is None:
            return False
        (x, y), (width, height) = self.rect
        return x <= point[0] <= x + width and y <= point[1] <= y + height

    def handle_event(self, event: bpy.types.Event) -> bool:
        if not self.owns_event(event):
            return False
        point = self.app.event_imgui_mouse_position(event)
        if event.type == "ESC":
            if event.value == "RELEASE":
                runtime.picking = False
                self.visible = self._focus = True
            return True
        # Consume both edges before any business owner or ImGui receives the click.
        if event.type == "LEFTMOUSE" and point is not None:
            row = runtime.at_pointer(point)
            if event.value == "PRESS":
                self._picked = row.id if row else ""
            elif event.value == "RELEASE" and row and row.id == self._picked:
                self.selected = row.id
                self.query, self.module, self.filter = "", "All modules", "all"
                entry = self.catalog.by_id.get(row.id) if self.catalog else None
                if entry is not None and not entry.referenced:
                    self.module = entry.module
                self.visible = self._focus = True
                runtime.picking = False
                self._filter_key = None
        return True

    def shutdown(self) -> None:
        self.save()
        self.dialogs.shutdown()
        if self.worker:
            self.worker.shutdown(wait=False, cancel_futures=True)
        if self.enabled:
            runtime.stop()

    def button(self, key: str, label: str, width: float, *, tone: str = "", active: bool = False, icon: str = "") -> bool:
        clicked = draw_browser_button("##proof:" + key, _T(label), width, unit=self.unit,
                                      tone=tone, active=active, icon=material_icon(icon) if icon else "")
        self.control_rects[key] = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        return clicked

    @property
    def unit(self) -> float:
        return ui_unit(self.app.screen_scale)

    def select(self, key: str, value: str, options: dict[str, str], width: float) -> str:
        if self.button(key, options[value], width):
            imgui.open_popup("##proof-select:" + key)
        if imgui.begin_popup("##proof-select:" + key):
            try:
                for candidate, label in options.items():
                    if self.button(key + candidate, label, max(width, 145 * self.unit), active=candidate == value):
                        value = candidate
                        imgui.close_current_popup()
            finally:
                imgui.end_popup()
        return value

    def refresh(self) -> None:
        if not self.catalog or not self.store:
            return
        token = (self.locale, self.module, self.filter, self.query, self.store.revision, active_locale(),
                 bpy.context.preferences.view.use_translate_interface)
        if token == self._filter_key:
            return
        selection_scope_changed = self._filter_key is None or token[:4] != self._filter_key[:4]
        self._filter_key = token
        self.modules = Counter(entry.module for entry in self.catalog.entries)
        self.counts = Counter(status(entry, self.locale, self.store.get(entry, self.locale)) for entry in self.catalog.entries if entry.referenced)
        query = self.query.casefold()
        self.filtered = tuple(entry for entry in self.catalog.entries if
                              ((self.module == "All modules" and entry.referenced) or entry.module == self.module) and
                              (self.filter == "all" or status(entry, self.locale, self.store.get(entry, self.locale)) == self.filter) and
                              (not query or query in " ".join((entry.source, self.store.value(entry, self.locale), entry.id,
                                                              *(loc.path for loc in entry.locations))).casefold()))
        if selection_scope_changed and not any(entry.id == self.selected for entry in self.filtered):
            self.selected = self.filtered[0].id if self.filtered else ""

    def preview(self) -> None:
        if self.catalog is None or self.store is None:
            return
        runtime.values = {(entry.context, entry.source): self.store.value(entry, self.locale)
                          for entry in self.catalog.entries if entry.kind == "ui" and
                          self.store.value(entry, self.locale) and
                          status(entry, self.locale, self.store.get(entry, self.locale)) != "stale" and
                          not format_error(entry.source, self.store.value(entry, self.locale))}
        runtime.preview = True
        self.message = _T("Translation preview enabled")

    def import_files(self, paths: tuple[Path, ...]) -> None:
        if not paths or not self.catalog or not self.store:
            return
        try:
            package = read_package(paths[0])
            self.incoming = review_package(package, self.catalog, self.store)
            self.incoming_locale = package["locale"]
            self.import_path = str(paths[0])
            self.import_selected = 0
            self.view, self.visible = "import", True
            self.message = paths[0].name
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.fail(error)

    def export_file(self, path: Path) -> None:
        if not self.catalog or not self.store:
            return
        try:
            self.save()
            package = export_package(self.catalog, self.store, self.locale, self.filtered, changes=self.scope == "changes")
            path.write_text(encode_package(package, self.format == "csv"), encoding="utf-8", newline="")
            self.message = _T("Exported {count} entries").format(count=len(package["entries"]))
        except (OSError, ValueError) as error:
            self.fail(error)

    def draw(self) -> None:
        if not self.enabled:
            return
        if self.future is not None and self.future.done():
            try:
                self.catalog = self.future.result()
                if self.store is not None:
                    self.store.migrate_sources(self.catalog)
                    previous_selection = self.catalog.legacy_ids.get(self.selected)
                    if previous_selection:
                        self.selected = previous_selection.id
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.fail(error)
            self.future = None
            self.worker.shutdown(wait=False)
            self.worker = None
        if self._save_at and time.monotonic() >= self._save_at:
            try:
                self.save()
            except OSError as error:
                self.fail(error)
                self._save_at = 0.0
        with runtime.suspend():
            if self.visible:
                self.draw_window()
            else:
                self.draw_locator()

    def draw_window(self) -> None:
        unit, colors = self.unit, asset_browser_colors()
        width, height = imgui.get_io().display_size
        size = min(1020 * unit, width * .9), min(740 * unit, height * .88)
        imgui.set_next_window_size(size, imgui.Cond.FIRST_USE_EVER)
        imgui.set_next_window_pos(((width - size[0]) / 2, (height - size[1]) / 2), imgui.Cond.FIRST_USE_EVER)
        if self._focus:
            imgui.set_next_window_focus()
            self._focus = False
        scope = push_shell_window()
        self.app.font_manager.push_content_font(13 * unit)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (10 * unit, 8 * unit))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (6 * unit, 5 * unit))
        imgui.push_style_color(imgui.Col.WINDOW_BG, colors["bg"])
        try:
            opened = imgui.begin("##TranslationWorkbench", False, imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_SAVED_SETTINGS)[0]
            try:
                self.rect = imgui.get_window_pos(), imgui.get_window_size()
                if opened:
                    self.control_rects.clear()
                    self.draw_toolbar()
                    if self.catalog is None or self.store is None:
                        imgui.text_wrapped(self.message or _T("Loading translations..."))
                        if self.button("retry", "Retry", 100 * unit):
                            self.open()
                        return
                    self.refresh()
                    self.draw_body()
                    imgui.separator()
                    if self.button("pick", "Pick interface text", 160 * unit, icon="locate"):
                        self.visible = False
                        runtime.picking = True
                    imgui.same_line()
                    if self.store.undo:
                        if self.button("undo", "Undo import", 125 * unit):
                            self.undo_import()
                        imgui.same_line()
                    imgui.text_colored(colors["muted"], self.message or _T("{count} entries").format(count=len(self.catalog.entries)))
                    if self.store.has_older_drafts(self.catalog, self.locale):
                        imgui.same_line()
                        if self.button("older-drafts", "Review older drafts", 155 * unit):
                            self.incoming = review_package(self.store.older_drafts(self.catalog, self.locale), self.catalog, self.store)
                            self.incoming_locale = self.locale
                            self.import_path = "Source migration"
                            self.import_selected = 0
                            self.view = "import"
            finally:
                imgui.end()
        finally:
            imgui.pop_style_color()
            imgui.pop_style_var(2)
            imgui.pop_font()
            scope.pop()

    def draw_toolbar(self) -> None:
        unit = self.unit
        width = imgui.get_content_region_avail()[0]
        if self.button("terms", "Translation proofreading", 146 * unit, active=self.view == "terms", icon="book_2"):
            self.view = "terms"
        imgui.same_line()
        if self.button("import", "Import", 76 * unit, tone="import_action", icon="update"):
            if self.view == "glossary":
                self.dialogs.choose(self.import_glossary)
            elif not self.incoming:
                self.view = "import"
                self.dialogs.choose(self.import_files)
            else:
                self.view = "import"
        imgui.same_line()
        if self.button("export", "Export", 76 * unit, tone="reference_action", icon="download"):
            if self.view == "glossary":
                self.dialogs.save("InfHeartOS-glossary.json", self.export_glossary)
            else:
                self.view = "export"
        if width > 740 * unit:
            imgui.same_line()
        search_width = max(100 * unit, width - (478 if width > 740 * unit else 152) * unit)
        changed, self.query = draw_browser_search("##ProofSearch", self.query, search_width,
                                                  unit=unit, hint="Search source, translation or location")
        self.control_rects["search"] = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        imgui.same_line()
        self.locale = self.select("language", self.locale, LANGUAGES, 110 * unit)
        imgui.same_line()
        if draw_header_close_button("##ProofClose", 28 * unit):
            self.close()
        self.control_rects["close"] = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        if changed:
            self._save_at = time.monotonic() + .6
        imgui.separator()

    def draw_body(self) -> None:
        width, height = imgui.get_content_region_avail()
        unit = self.unit
        height = max(160 * unit, height - 42 * unit)
        narrow = width < 720 * unit
        navigation = 150 * unit if not narrow else 0
        inspector = 240 * unit if not narrow else 0
        if narrow:
            self.module = self.select("module", self.module, {key: key for key in ("All modules", *sorted(self.modules))},
                                      min(width - 126 * unit, 210 * unit))
            imgui.same_line()
            if self.button("glossary", "Glossary", 115 * unit, active=self.view == "glossary"):
                self.view = "glossary" if self.view != "glossary" else "terms"
            height -= 34 * unit
            self.refresh()
        main_width = width if narrow else max(120 * unit, width - navigation - inspector - 12 * unit)
        start = imgui.get_cursor_screen_pos()
        if not narrow:
            imgui.begin_child("##ProofModules", (navigation, height))
            try:
                if draw_browser_navigation("proof:glossary", "Glossary", material_icon("book_2"),
                                           len(self.glossary.terms) if self.glossary else 0,
                                           selected=self.view == "glossary", width=navigation, unit=unit):
                    self.view = "glossary"
                for module, count in [("All modules", sum(self.counts.values())), *sorted(self.modules.items())]:
                    if draw_browser_navigation("proof:" + module, module, material_icon("groups"), count,
                                               selected=module == self.module and self.view != "glossary", width=navigation, unit=unit):
                        self.module, self.view = module, "terms"
                        self.refresh()
            finally:
                imgui.end_child()
        imgui.set_cursor_screen_pos((start[0] if narrow else start[0] + navigation + 6 * unit, start[1]))
        imgui.begin_child("##ProofTerms", (main_width, height if not narrow else height * .52))
        try:
            self.draw_list(main_width)
        finally:
            imgui.end_child()
        imgui.set_cursor_screen_pos((start[0] if narrow else start[0] + width - inspector,
                                     start[1] + height * .52 + 6 * unit if narrow else start[1]))
        imgui.push_style_color(imgui.Col.CHILD_BG, asset_browser_colors()["inspector"])
        imgui.begin_child("##ProofInspector", (main_width if narrow else inspector, height * .48 - 6 * unit if narrow else height))
        try:
            if self.view == "terms":
                self.draw_editor()
            elif self.view == "import":
                self.draw_import_editor()
            elif self.view == "glossary":
                self.draw_glossary_editor()
            else:
                self.draw_export_editor()
        finally:
            imgui.end_child()
            imgui.pop_style_color()
        imgui.set_cursor_screen_pos((start[0], start[1] + height))
        imgui.dummy((0, 0))

    def draw_list(self, width: float) -> None:
        unit = self.unit
        if self.view == "glossary":
            self.draw_glossary_list(width)
            return
        if self.view == "terms":
            used = 0.0
            for key in ("all", "review", "reviewed", "missing", "error", "stale"):
                count = sum(self.counts.values()) if key == "all" else self.counts[key]
                label = _T(LABELS[key]) + f" {count}"
                button_width = min(width, imgui.calc_text_size(label)[0] + 16 * unit)
                if used and used + button_width + 6 * unit <= width:
                    imgui.same_line()
                else:
                    used = 0
                if self.button("status:" + key, label, button_width, active=self.filter == key):
                    self.filter = key
                used += button_width + 6 * unit
            self.refresh()
            key = (self.view, self._filter_key)
            if key != self._rows_key:
                self._rows_key = key
                self._rows = [TranslationRow(e.id, e.source, self.store.value(e, self.locale),
                                   _T(e.module) + " · " + str(len(e.locations)),
                                   _T(LABELS[status(e, self.locale, self.store.get(e, self.locale))]),
                                   status(e, self.locale, self.store.get(e, self.locale)) in {"error", "stale"},
                                   status(e, self.locale, self.store.get(e, self.locale)) == "reviewed") for e in self.filtered]
            rows = self._rows
        elif self.view == "import":
            if self.button("choose-import", "Select translation file", 190 * unit, icon="groups"):
                self.dialogs.choose(self.import_files)
            rows = [TranslationRow(str(i), r.source, r.incoming, r.base, _T(LABELS[r.status]),
                                   r.status in {"error", "conflict", "source_changed"}) for i, r in enumerate(self.incoming)]
        else:
            self.scope = self.select("export-scope", self.scope, {"changes": "Only changes", "full": "Complete translation package"}, 210 * unit)
            key = (self.view, self._filter_key, self.scope)
            if key != self._rows_key:
                self._rows_key = key
                package = export_package(self.catalog, self.store, self.locale if self.locale != "en_US" else "zh_HANS",
                                         self.filtered, changes=self.scope == "changes")
                self._rows = [TranslationRow(r["id"], r["source"], r["translation"], r["context"] or "*", "") for r in package["entries"]]
            rows = self._rows
        imgui.separator()
        # Only visible rows are drawn; data projection is cached below on revision.
        clipper = imgui.ListClipper()
        clipper.begin(len(rows), 47 * unit)
        while clipper.step():
            for index in range(clipper.display_start, clipper.display_end):
                row = rows[index]
                chosen = str(self.import_selected) == row.id if self.view == "import" else row.id == self.selected
                if draw_translation_row(row, width, selected=chosen, unit=unit):
                    if self.view == "import":
                        self.import_selected = index
                    else:
                        self.selected = row.id
                    self._save_at = time.monotonic() + .6
        clipper.end()

    def text_input(self, key: str, text: str, height: float) -> tuple[bool, str]:
        scope = push_text_input()
        try:
            result = imgui.input_text_multiline("##proof:" + key, text, (max(1, imgui.get_content_region_avail()[0]), height))
            self.control_rects[key.split(":", 1)[0]] = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            return result
        finally:
            scope.pop()

    def draw_editor(self) -> None:
        entry = self.catalog.by_id.get(self.selected)
        if entry is None:
            imgui.text_wrapped(_T("No matching entries"))
            return
        unit = self.unit
        imgui.text_wrapped(entry.source)
        imgui.separator()
        imgui.text(LANGUAGES[self.locale])
        imgui.begin_disabled(self.locale == "en_US")
        draft = self.store.get(entry, self.locale)
        changed, value = self.text_input("translation:" + entry.id, self.store.value(entry, self.locale), 92 * unit)
        if changed:
            self.store.edit(entry, self.locale, value, note=draft.note if draft else "")
            self._save_at = time.monotonic() + .6
        error = format_error(entry.source, value)
        if error:
            imgui.text_wrapped(_T(error))
        imgui.begin_disabled(bool(error) or not value)
        if self.button("preview", "Preview translation", 110 * unit):
            self.preview()
        imgui.same_line()
        if self.button("review", "Reviewed", 102 * unit, tone="primary"):
            self.store.edit(entry, self.locale, value, reviewed=True, note=draft.note if draft else "")
            self.save()
        imgui.end_disabled()
        imgui.end_disabled()
        if self.button("other-languages", "All languages", 130 * unit):
            imgui.open_popup("##proof-all-languages")
        if imgui.begin_popup("##proof-all-languages"):
            for locale, language in LANGUAGES.items():
                imgui.text(language)
                imgui.text_wrapped(self.store.value(entry, locale))
                imgui.separator()
            imgui.end_popup()
        imgui.separator()
        imgui.text(_T("Occurrences") + f" · {len(entry.locations)}")
        for index, location in enumerate(entry.locations):
            label = _T(location.label) + (f" : {location.line}" if location.line else "")
            if self.button("location:" + str(index), label, max(1, imgui.get_content_region_avail()[0]), icon="locate"):
                self.locate(entry, index)
            if imgui.is_item_hovered():
                request_item_tooltip(location.path + (f":{location.line}" if location.line else ""))
        if not entry.locations:
            imgui.text_wrapped(_T("No current source reference found"))
        if self.button("identity", "Entry identity", 145 * unit):
            imgui.open_popup("##proof-identity")
        if imgui.begin_popup("##proof-identity"):
            imgui.text_wrapped(entry.id)
            imgui.text_wrapped(entry.context or "*")
            imgui.end_popup()
        imgui.separator()
        imgui.text(_T("Review note"))
        imgui.begin_disabled(self.locale == "en_US")
        changed, note = self.text_input("note:" + entry.id, draft.note if draft else "", 50 * unit)
        if changed and self.locale != "en_US":
            self.store.edit(entry, self.locale, value, reviewed=bool(draft and draft.reviewed), note=note)
            self._save_at = time.monotonic() + .6
        imgui.end_disabled()
        if self.glossary:
            for term in self.glossary.suggestions(entry.source, self.locale):
                imgui.separator()
                imgui.text_wrapped(term.source + " → " + term.translation)
                if term.note:
                    imgui.text_wrapped(term.note)
                if term.translation.casefold() not in value.casefold():
                    imgui.text_colored(asset_browser_colors()["accent"], _T("Check terminology"))

    def import_glossary(self, paths: tuple[Path, ...]) -> None:
        if paths:
            try:
                self.glossary_incoming = Glossary.read(paths[0])
                self.view = "glossary"
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.fail(error)

    def export_glossary(self, path: Path) -> None:
        try:
            self.glossary.export(path)
            self.message = path.name
        except OSError as error:
            self.fail(error)

    def draw_glossary_list(self, width: float) -> None:
        if self.button("new-term", "Add term", min(width, 130 * self.unit), tone="primary"):
            self.term_key = self.term_source = self.term_translation = self.term_note = ""
        rows = {**self.glossary.terms, **self.glossary_incoming}
        for key, term in rows.items():
            if term.locale != self.locale or self.query.casefold() not in (term.source + " " + term.translation).casefold():
                continue
            incoming = key in self.glossary_incoming
            row = TranslationRow(key, term.source, term.translation, LANGUAGES[term.locale],
                                 _T("Incoming translation") if incoming else "")
            if draw_translation_row(row, width, selected=key == self.term_key, unit=self.unit):
                self.term_key = key
                self.term_source, self.term_translation, self.term_note = term.source, term.translation, term.note

    def draw_glossary_editor(self) -> None:
        imgui.text(_T("Term"))
        _, self.term_source = self.text_input("term-source", self.term_source, 42 * self.unit)
        imgui.text(_T("Recommended translation"))
        _, self.term_translation = self.text_input("term-translation", self.term_translation, 55 * self.unit)
        imgui.text(_T("Review note"))
        _, self.term_note = self.text_input("term-note", self.term_note, 55 * self.unit)
        if self.term_key in self.glossary_incoming:
            current = self.glossary.terms.get(self.term_key)
            imgui.text(_T("Current translation"))
            imgui.text_wrapped(current.translation if current else "—")
        imgui.begin_disabled(not self.term_source.strip() or not self.term_translation.strip() or self.locale == "en_US")
        if self.button("save-term", "Save term", 140 * self.unit, tone="primary"):
            try:
                term = Term(self.term_source.strip(), self.term_translation.strip(), self.locale, self.term_note)
                self.glossary.save(term)
                self.glossary_incoming.pop(self.term_key, None)
                self.term_key = term.key
            except OSError as error:
                self.fail(error)
        imgui.end_disabled()
        if self.term_source.strip():
            if self._term_match_key != self.term_source:
                self._term_match_key = self.term_source
                term = Term(self.term_source.strip(), self.term_translation, self.locale)
                self._term_matches = tuple(e for e in self.catalog.entries if e.referenced and term.matches(e.source))
            imgui.separator()
            imgui.text(_T("{count} related entries").format(count=len(self._term_matches)))
            for entry in self._term_matches[:12]:
                if self.button("term-entry:" + entry.id, entry.source, imgui.get_content_region_avail()[0]):
                    self.query, self.module, self.filter = "", "All modules", "all"
                    self.selected, self.view = entry.id, "terms"

    def draw_import_editor(self) -> None:
        if not self.incoming:
            imgui.text_wrapped(_T("Select a JSON or CSV translation package"))
            return
        row = self.incoming[min(self.import_selected, len(self.incoming) - 1)]
        imgui.text_wrapped(row.source)
        if row.current_source:
            imgui.separator()
            imgui.text(_T("Current English source"))
            imgui.text_wrapped(row.current_source)
        imgui.text(_T(LABELS[row.status]))
        for label, text in (("Current translation", row.current), ("Incoming translation", row.incoming), ("Export baseline", row.base)):
            imgui.separator()
            imgui.text(_T(label))
            if label == "Incoming translation" and (row.can_apply or row.status == "error"):
                changed, merged = self.text_input("incoming:" + row.id, row.incoming, 82 * self.unit)
                if changed:
                    row.incoming, row.reviewed = merged, False
                    row.status = ("source_changed" if row.current_source else "error"
                                  if not merged or format_error(row.source, merged) else
                                  "conflict" if row.current != row.base else "ready")
            else:
                imgui.text_wrapped(text or "—")
        if row.can_apply:
            if self.button("keep-local", "Keep local", 105 * self.unit, active=row.choice == "local"):
                row.choice = "local"
            imgui.same_line()
            if self.button("use-incoming", "Use incoming", 105 * self.unit, tone="primary", active=row.choice == "incoming"):
                row.choice = "incoming"
        imgui.separator()
        count = sum(r.choice == "incoming" and r.can_apply for r in self.incoming)
        imgui.begin_disabled(count == 0)
        if self.button("apply-import", _T("Apply {count} entries").format(count=count), 210 * self.unit, tone="primary"):
            try:
                applied = apply_import(self.incoming, self.incoming_locale, self.catalog, self.store, self.import_path)
                self.message = _T("Applied {count} entries").format(count=applied)
                self.incoming = []
                self.view = "terms"
                self.locale = self.incoming_locale
            except (OSError, ValueError) as error:
                self.fail(error)
        imgui.end_disabled()

    def undo_import(self) -> None:
        try:
            self.store.undo_import()
            self.message = _T("Import undone")
        except (OSError, ValueError) as error:
            self.fail(error)

    def draw_export_editor(self) -> None:
        self.format = self.select("format", self.format, {"json": "JSON", "csv": "CSV"}, 120 * self.unit)
        imgui.text_wrapped(_T("Exports the current language and filtered entries"))
        imgui.begin_disabled(self.locale == "en_US")
        if self.button("save-export", "Export translation package", 220 * self.unit, tone="primary", icon="download"):
            self.dialogs.save(f"InfHeartOS-{self.locale}.{self.format}", self.export_file)
        imgui.end_disabled()

    def locate(self, entry: Entry, index: int) -> None:
        location = entry.locations[index]
        self.visible = False
        runtime.target = entry.id
        runtime.picking = False
        self.message = location.path + (f":{location.line}" if location.line else "")
        if location.route == "assets":
            self.app.settings_panel._history_window.open()
        elif location.route.startswith("settings:"):
            _, category, key = location.route.split(":", 2)
            self.app.settings_panel.open_unified(category)
            self.app.settings_panel._settings_focus_key = key
            self.app.settings_panel._settings_highlight_key = key
        elif location.route == "settings":
            self.app.settings_panel.open_unified("advanced")
        elif location.route in {"agent", "generation"}:
            self.app.select_active_panel(AIStudioPanelType.AI_AGENT if location.route == "agent"
                                         else AIStudioPanelType.IMAGE_GENERATION)
        # Conditional pages retain their path without executing a business action.

    def draw_locator(self) -> None:
        unit = self.unit
        # The underlying shared controls have already registered their clipped bounds.
        hovered = runtime.at_pointer(imgui.get_io().mouse_pos)
        for row in runtime.drawn:
            if row.id == runtime.target or runtime.picking and row is hovered:
                imgui.get_foreground_draw_list().add_rect(row.rect[:2], row.rect[2:],
                    imgui.get_color_u32(asset_browser_colors()["accent"]), 3 * unit, thickness=2 * unit)
        if self.app.settings_panel._unified_open:
            return
        if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE):
            runtime.picking = False
            self.visible = self._focus = True
        imgui.set_next_window_pos((30 * unit, 70 * unit), imgui.Cond.FIRST_USE_EVER)
        flags = imgui.WindowFlags.ALWAYS_AUTO_RESIZE | imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_SAVED_SETTINGS
        imgui.begin("##TranslationLocator", False, flags)
        try:
            if self.button("return", "Translation proofreading", 180 * unit, tone="primary"):
                self.visible = self._focus = True
                runtime.picking = False
            imgui.same_line()
            if self.button("pick-toggle", "Pick interface text", 150 * unit, active=runtime.picking):
                runtime.picking = not runtime.picking
            if self.message:
                imgui.text_wrapped(self.message)
            if runtime.target and not any(row.id == runtime.target for row in runtime.drawn):
                imgui.text_wrapped(_T("Text is conditional or not registered on this page"))
        finally:
            imgui.end()

    def draw_settings_locator(self) -> None:
        """Use the settings modal's own item stack so its locator stays clickable."""
        with runtime.suspend():
            unit = self.unit
            self.app.font_manager.push_content_font(13 * unit)
            if self.button("return", "Translation proofreading", 180 * unit, tone="primary"):
                self.visible = self._focus = True
                runtime.picking = False
            imgui.same_line()
            if self.button("pick-toggle", "Pick interface text", 150 * unit, active=runtime.picking):
                runtime.picking = not runtime.picking
            imgui.pop_font()
            imgui.dummy((0, 6 * unit))
