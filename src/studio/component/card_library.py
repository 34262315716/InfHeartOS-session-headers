"""Shared card catalog and personal decks, with mutations owned by the host queue.

This surface reads revisioned catalog snapshots. It never loads, saves, resolves
Blender selection, or executes cards while drawing.
"""
from __future__ import annotations

from slimgui import imgui

from ..gui.panel_header import PanelHeaderState, draw_panel_header, PanelHeaderAction

from ...i18n import _T
from ..agent.roles import active_locale, localized
from ..agent.ui.slot_visuals import draw_command_slot_visual
from ..gui.display_scale import ui_unit
from ..gui.app.style_scopes import push_shell_window, push_text_input
from ..gui.app.themes import get_theme
from ..gui.controls import Dropdown, dropdown_style
from ..gui.material_symbols import material_icon
from ..gui.overlay_manager import OverlayLevel
from ..gui.paint import draw_ellipsized_text
from ..gui.scene_surfaces import draw_chip, draw_framed_surface, scene_button, scene_button_width
from ..gui.tooltip import draw_text_tooltip, request_item_tooltip
from ..gui.window_bounds import above_rect, clamp_pos, get_viewport_safe_rect


CARD_KIND_LABELS = {
    "prompt": "Insert", "local": "Execute", "agent": "AI task", "generation": "Generate",
    "preset": "Configure", "workflow": "Multi-step card", "image_edit": "Image editing",
}
CARD_KIND_ICONS = {
    "prompt": "context_menu/copy_prompt", "local": "commands/assemble_scene",
    "agent": "commands/plan_stages", "generation": "commands/generate_scene_assets",
    "preset": "navigation/settings", "workflow": "navigation/workflows", "image_edit": "tools/image/remove_background",
}


def catalog_values(items):
    """Support immutable mappings and ordered catalog sequences."""
    return tuple(items.values()) if hasattr(items, "values") else tuple(items or ())


def card_title(card, locale=None):
    text = localized(card, "title", active_locale() if locale is None else locale) or str(getattr(card, "id", ""))
    return _T(text) if getattr(card, "source", "") == "builtin" else text


def card_description(card, locale=None):
    text = localized(card, "description", active_locale() if locale is None else locale)
    return _T(text) if getattr(card, "source", "") == "builtin" else text


def card_icon(card):
    return str(getattr(card, "icon", "") or CARD_KIND_ICONS.get(getattr(card, "kind", ""), "common/status/none"))


def filter_card_rows(rows, query="", kind=""):
    """Keep deck order and unresolved identities while filtering cached text."""
    terms = tuple(str(query).casefold().split())
    return tuple(row for row in rows if
                 (not kind or row[2] == kind)
                 and all(term in row[4] for term in terms))


def deck_bar_cards(library, limit=9):
    """Reserve a stable final slot for the library; unresolved cards stay visible."""
    deck = getattr(library, "active_deck", None)
    return tuple(getattr(deck, "card_ids", ()))[:max(0, limit)]


class CardLibraryUI:
    def __init__(self, app, workspace):
        self.app, self.workspace = app, workspace
        self._header_state = PanelHeaderState()
        self.visible = False
        self.window_rect = None
        self.control_rects = {}
        self._position = None
        self._selected_deck = ""
        self._tab = "deck"
        self._query = ""
        self._kind = ""
        self._snapshot_key = None
        self._decks = ()
        self._deck_choices = ()
        self._catalog_rows = ()
        self._deck_rows = ()
        self._filter_key = None
        self._filtered = ()
        self._editor = ""
        self._suspended_editor = ""
        self._edit_id = ""
        self._title = ""
        self._text = ""
        self._description = ""
        self._preset = None
        self._focus = False
        self._dropdowns = {}
        self._detail_id = ""
        self._detail_drafts = {}

    def toggle(self):
        self.visible = not self.visible
        if self.visible and not self._selected_deck:
            self._selected_deck = str(getattr(self.workspace.library.active_deck, "id", ""))
        else:
            self.window_rect = None

    def close(self):
        self.visible = False
        self.window_rect = None
        self.control_rects.clear()

    def open_details(self, card_id):
        """One entry for hand, contextual suggestions, pool and task sources.

        Closing the pool never loses either this card's draft or the older
        create-card editor. Each card keeps its own unsaved adjustments.
        """
        card = self.workspace.library.get_card(card_id)
        if card is None:
            return False
        if card_id not in self._detail_drafts:
            self._detail_drafts[card_id] = self._detail_draft(card)
        self._detail_id, self.visible = str(card_id), True
        return True

    @staticmethod
    def _detail_draft(card):
        from ..cards.presets import normalize_preset
        return {"base": card, "title": card_title(card), "description": card_description(card),
                "text": localized(card, "text", active_locale()),
                "preset": normalize_preset(card.preset) if card.kind == "preset" else None,
                "parameters": dict(getattr(card, "parameters", {})), "editing": False,
                "edit_scope": "once", "error": ""}

    def reveal_card(self, card_id):
        """Reveal a saved card without discarding an in-progress editor draft."""
        card = self.workspace.library.get_card(card_id)
        self.visible = True
        self._tab = "all"
        self._query = card_title(card) if card else str(card_id)
        self._kind = str(getattr(card, "kind", ""))

    def show_kind(self, kind: str) -> None:
        """Reveal one catalog category while retaining per-card/editor drafts."""
        self.visible = True
        self._detail_id = ""
        self._tab, self._query, self._kind = "all", "", kind
        if self._editor:
            self._suspended_editor, self._editor = self._editor, ""

    def _record(self, key):
        self.control_rects[key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))

    def open_preset_editor(self, preset, title=""):
        """A queued capture supplies frozen portable settings, never live input."""
        from ..cards.presets import normalize_preset
        self._preset = normalize_preset(preset)
        self.visible = True
        self._selected_deck = str(getattr(self.workspace.library.active_deck, "id", ""))
        self._editor, self._edit_id = "new_preset", ""
        self._title = title or self._preset["model_name"]
        self._description = ""
        self._focus = True

    def _request(self, method, *args, on_success=None, **kwargs):
        if on_success is not None:
            kwargs["on_success"] = on_success
        self.workspace.enqueue_library(method, *args, **kwargs)

    def _refresh_snapshot(self):
        library = self.workspace.library
        locale = active_locale()
        key = (library.revision, locale, self._selected_deck)
        if key == self._snapshot_key:
            return
        self._decks = catalog_values(library.decks)
        if not any(deck.id == self._selected_deck for deck in self._decks):
            self._selected_deck = str(getattr(library.active_deck, "id", ""))
        self._deck_choices = tuple((deck.id, card_title(deck, locale)) for deck in self._decks)

        def row(identifier, card):
            title = card_title(card, locale) if card else _T("Unavailable card")
            kind = str(getattr(card, "kind", ""))
            description = card_description(card, locale) if card else identifier
            searchable = " ".join((title, description, identifier, _T(CARD_KIND_LABELS.get(kind, "Unavailable")))).casefold()
            return (identifier, title, kind, description, searchable, card)

        self._catalog_rows = tuple(row(card.id, card) for card in catalog_values(library.cards))
        deck = library.get_deck(self._selected_deck)
        self._deck_rows = tuple(row(identifier, library.get_card(identifier))
                                for identifier in (deck.card_ids if deck else ()))
        # Workflow cards are references with no local editable fields. Keep
        # their details in the current interface language just like catalog
        # rows; editable prompt/generation drafts remain owned by the user.
        for identifier, draft in tuple(self._detail_drafts.items()):
            current = library.get_card(identifier)
            if current is not None and current.kind == "workflow":
                self._detail_drafts[identifier] = self._detail_draft(current)
        self._snapshot_key = (library.revision, locale, self._selected_deck)
        self._filter_key = None

    def _rows(self):
        key = (self._snapshot_key, self._tab, self._query, self._kind)
        if key != self._filter_key:
            rows = self._deck_rows if self._tab == "deck" else self._catalog_rows
            self._filtered = filter_card_rows(rows, self._query, self._kind)
            self._filter_key = key
        return self._filtered

    def _button(self, key, label="", *, icon="", symbol="", glyph="", enabled=True, selected=False,
                width=0, unit=1.0, tooltip="", danger=False):
        height = max(imgui.get_frame_height(), 34 * unit)
        clicked = scene_button("##CardLibrary:" + key, _T(label) if label else "", icon=icon,
                               symbol=symbol, glyph=glyph, size=(width, height), unit=unit, enabled=enabled,
                               selected=selected, kind="tile", danger=danger)
        self._record(key)
        if tooltip and imgui.is_item_hovered():
            request_item_tooltip(_T(tooltip))
        return clicked

    def _dropdown(self, key, current, choices, width, unit):
        dropdown = self._dropdowns.get(key)
        if dropdown is None:
            dropdown = self._dropdowns[key] = Dropdown(dropdown_style(), "##CardLibrary:" + key)
        label = next((title for identifier, title in choices if identifier == current), current)
        changed, value = dropdown.style(dropdown_style()).size(width, max(imgui.get_frame_height(), 34 * unit)).render(label, choices, current)
        self._record(key)
        return changed, str(value)

    def draw(self):
        self.window_rect = None
        self.control_rects.clear()
        if not self.visible or getattr(self.workspace, "library", None) is None:
            return
        self._refresh_snapshot()
        app = self.app
        # The panel's unit, like the workbench around it.
        unit = ui_unit(app.screen_scale)
        safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale, area_origin=True)
        # Clear of the card row's buttons, so its Card pool button closes the pool again.
        safe = above_rect(safe, app.action_cards.control_row_rect, gap=8 * unit, min_height=320 * unit)
        width = min(660 * unit, max(1, safe.width - 16 * unit))
        height = min(680 * unit, max(1, safe.height - 16 * unit))
        start = self._position or (safe.x_min + (safe.width - width) * .5, safe.y_min + (safe.height - height) * .5)
        position = clamp_pos(start, (width, height), safe)
        imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (16 * unit, 14 * unit))
        flags = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
                 | imgui.WindowFlags.NO_COLLAPSE | imgui.WindowFlags.NO_SAVED_SETTINGS
                 | imgui.WindowFlags.NO_BACKGROUND | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
                 | imgui.WindowFlags.NO_SCROLLBAR)
        try:
            shown, _opened = imgui.begin("###InfHeartCardLibrary", False, flags)
            try:
                if not shown:
                    return
                x, y = imgui.get_window_pos()
                w, h = imgui.get_window_size()
                self.window_rect = (x, y, w, h)
                draw_framed_surface(imgui.get_window_draw_list(), (x, y), (x + w, y + h), unit=unit)
                overlays = getattr(app, "overlay_manager", None)
                if overlays is not None:
                    overlays.register_current_window(level=OverlayLevel.FLOATING, owner="cards:library")
                self._draw_header(unit)
                if not self.visible:
                    return
                if self._detail_id:
                    self._draw_details(unit)
                else:
                    self._draw_deck_bar(unit)
                    if self._editor:
                        self._draw_editor(unit)
                    else:
                        self._draw_filters(unit)
                        self._draw_cards(unit)
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var()
            scope.pop()

    def _draw_header(self, unit):
        # The header keeps the asset bench's coordinates (unit 1); the body below uses the panel unit.
        result = draw_panel_header(self.app.font_manager, self._header_state, "CardLibraryHeader",
                                   "Card pool", material_icon("card_pool"), draggable=True,
                                   actions=(PanelHeaderAction("refresh", "history/refresh", "Reload card pool"),))
        if result.drag_delta != (0.0, 0.0):
            x, y, _w, _h = self.window_rect
            self._position = (x + result.drag_delta[0], y + result.drag_delta[1])
        for key, rect in {"close": result.close_rect, **result.action_rects}.items():
            x, y, w, h = rect
            self.control_rects[key] = ((x, y), (x + w, y + h))
        if result.action == "refresh":
            self._request("refresh")
        if result.closed:
            self.close()

    def _draw_deck_bar(self, unit):
        library = self.workspace.library
        width = max(1, imgui.get_content_region_avail()[0])
        gap = imgui.get_style().item_spacing[0]
        # Wide enough for either label at the button's own size ("Equipped" was cut in English).
        button_w = max(84 * unit, *(scene_button_width(_T(label), unit=unit) for label in ("Equipped", "Equip")))
        changed, value = self._dropdown("decks", self._selected_deck, self._deck_choices,
                                        max(1, width - button_w - gap), unit)
        if changed:
            self._selected_deck = value
            self._refresh_snapshot()
        imgui.same_line()
        equipped = self._selected_deck == library.active_deck_id
        if self._button("equip", "Equipped" if equipped else "Equip", width=button_w, unit=unit,
                        selected=equipped, enabled=not equipped and not library.read_only):
            self._request("equip_deck", self._selected_deck)
        deck = library.get_deck(self._selected_deck)
        mutable = bool(deck and not deck.readonly and not library.read_only)
        side = max(imgui.get_frame_height(), 34 * unit)
        if self._button("new_deck", icon="tools/image/add", width=side, unit=unit, tooltip="Create personal deck",
                        enabled=not library.read_only):
            self._open_editor("new_deck")
        imgui.same_line()
        if self._button("copy_deck", icon="context_menu/copy_prompt", width=side, unit=unit,
                        tooltip="Copy deck to personal library", enabled=bool(deck) and not library.read_only):
            self._request("duplicate_deck", self._selected_deck, on_success=self._select_created_deck)
        imgui.same_line()
        if self._button("rename_deck", icon="context_menu/edit", width=side, unit=unit,
                        tooltip="Rename deck", enabled=mutable):
            self._open_editor("rename_deck", deck)
        imgui.same_line()
        if self._button("delete_deck", icon="context_menu/delete", width=side, unit=unit,
                        tooltip="Delete personal deck", enabled=mutable, danger=True):
            self._open_editor("delete_deck", deck)
        remaining = width - 4 * (side + gap)
        prompt_width = max(1, remaining)
        if width >= 340 * unit:
            imgui.same_line()
        else:
            prompt_width = width
        if self._button("new_prompt", "New prompt card", width=prompt_width, unit=unit, enabled=not library.read_only):
            self._open_editor("new_prompt")
        if library.load_error:
            imgui.text_colored(get_theme().palette.warning, _T("Card library needs attention"))
            if imgui.is_item_hovered():
                request_item_tooltip(str(library.load_error))
        if self._suspended_editor and not self._editor:
            if self._button("resume_editor", "Resume card draft", width=-1, unit=unit):
                self._editor, self._suspended_editor = self._suspended_editor, ""

    def _draw_filters(self, unit):
        width = max(1, imgui.get_content_region_avail()[0])
        gap = imgui.get_style().item_spacing[0]
        tab_w = max(1, (width - gap) * .5)
        if self._button("deck_tab", "Deck", width=tab_w, unit=unit, selected=self._tab == "deck"):
            self._tab = "deck"
        imgui.same_line()
        if self._button("all_tab", "All cards", width=tab_w, unit=unit, selected=self._tab == "all"):
            self._tab = "all"
        type_width = min(136 * unit, width * .4)
        scope = push_text_input()
        try:
            imgui.set_next_item_width(max(1, width - type_width - gap))
            changed, value = imgui.input_text_with_hint("##CardLibrary:search", _T("Search cards"), self._query)
            self._record("search")
            if changed:
                self._query = value
        finally:
            scope.pop()
        imgui.same_line()
        choices = (("", _T("All types")),) + tuple((kind, _T(label)) for kind, label in CARD_KIND_LABELS.items())
        changed, value = self._dropdown("kind", self._kind, choices, type_width, unit)
        if changed:
            self._kind = value

    def _draw_cards(self, unit):
        shown = imgui.begin_child("##CardLibrary:cards", (0, 0), 0, imgui.WindowFlags.NO_BACKGROUND)
        try:
            if not shown:
                return
            rows = self._rows()
            if not rows:
                imgui.text_wrapped(_T("No matching cards") if self._query or self._kind else _T("Add cards from All cards"))
                return
            library = self.workspace.library
            deck = library.get_deck(self._selected_deck)
            mutable = bool(deck and not deck.readonly and not library.read_only)
            row_h = max(66 * unit, imgui.get_frame_height() + 20 * unit)
            gap = imgui.get_style().item_spacing[1]
            # Clip rows without resolving artwork or running hover work off screen.
            scroll_y = imgui.get_scroll_y()
            view_h = imgui.get_window_size()[1]
            first = max(0, int(scroll_y // (row_h + gap)) - 1)
            last = min(len(rows), int((scroll_y + view_h) // (row_h + gap)) + 2)
            if first:
                imgui.dummy((1, first * (row_h + gap) - gap))
            for row in rows[first:last]:
                self._draw_card(row, deck, mutable, row_h, unit)
            if last < len(rows):
                imgui.dummy((1, (len(rows) - last) * (row_h + gap) - gap))
        finally:
            imgui.end_child()

    def _draw_card(self, row, deck, mutable, row_h, unit):
        identifier, title, kind, description, _search, card = row
        imgui.push_id(identifier)
        try:
            width = max(1, imgui.get_content_region_avail()[0])
            lo = imgui.get_cursor_screen_pos()
            hi = (lo[0] + width, lo[1] + row_h)
            theme = get_theme()
            control = max(imgui.get_frame_height(), 30 * unit)
            gap = 5 * unit
            in_deck = bool(deck and identifier in deck.card_ids)
            controls = 4 if self._tab == "deck" else 2
            narrow = width < 430 * unit
            if narrow and self._tab == "deck":
                controls = 2
            controls_w = controls * control + (controls - 1) * gap
            body_w = max(1, width - controls_w - 16 * unit)
            clicked = imgui.invisible_button("##card", (body_w, row_h))
            hovered = imgui.is_item_hovered()
            self._record("card:" + identifier)
            draw_framed_surface(imgui.get_window_draw_list(), lo, hi, unit=unit, theme=theme,
                                hovered=hovered, fill=theme.palette.surface_raised)
            icon_d = min(44 * unit, row_h - 16 * unit)
            icon_lo = (lo[0] + 8 * unit, lo[1] + (row_h - icon_d) * .5)
            icon_hi = (icon_lo[0] + icon_d, icon_lo[1] + icon_d)
            draw_command_slot_visual(imgui.get_window_draw_list(), icon_lo, icon_hi,
                                     icon=card_icon(card) if card else "common/status/warning",
                                     invalid=card is None, hovered=hovered, theme=theme)
            text_x = icon_hi[0] + 10 * unit
            text_right = lo[0] + body_w - 4 * unit
            line_h = imgui.get_text_line_height()
            draw_ellipsized_text(imgui.get_window_draw_list(), (text_x, lo[1] + 9 * unit),
                                (text_right, lo[1] + 9 * unit + line_h), title,
                                theme.palette.text if card else theme.palette.warning)
            label = _T(CARD_KIND_LABELS.get(kind, "Unavailable"))
            chip_w = min(max(1, text_right - text_x), imgui.calc_text_size(label)[0] + 14 * unit)
            draw_chip(imgui.get_window_draw_list(), (text_x, hi[1] - 27 * unit),
                      (text_x + chip_w, hi[1] - 7 * unit), label, theme=theme, unit=unit)
            if hovered:
                details = [description]
                if kind == "prompt" and card:
                    details.append(localized(card, "text", active_locale())[:800])
                    details.append(_T("Insert into the current draft without sending"))
                elif kind == "preset" and card:
                    details.append(str(card.preset["model_name"]))
                    details.append(_T("Apply saved settings without changing your prompt or attachments"))
                reason = self.workspace.reason(identifier) if card else _T("Its source is unavailable; the slot was preserved")
                if reason:
                    details.append(_T(reason))
                if self._tab == "deck" and narrow:
                    details.append(_T("Right-click to reorder or remove"))
                draw_text_tooltip(self.app, title, tuple(filter(None, details)), auto_width=True)
            if clicked and card:
                self.open_details(identifier)
            if imgui.is_item_clicked(imgui.MouseButton.RIGHT):
                if card:
                    self.open_details(identifier)
                else:
                    imgui.open_popup("##CardActions")
            self._draw_card_menu(card, identifier, deck, mutable)

            x = hi[0] - controls_w - 8 * unit
            y = lo[1] + (row_h - control) * .5
            def small(key, *, icon="", symbol="", glyph="", enabled=True, tooltip=""):
                nonlocal x
                imgui.set_cursor_screen_pos((x, y))
                result = self._button(key + ":" + identifier, icon=icon, symbol=symbol, glyph=glyph, enabled=enabled,
                                      width=control, unit=unit, tooltip=tooltip)
                x += control + gap
                return result

            if self._tab == "deck" and not narrow:
                index = deck.card_ids.index(identifier) if deck else 0
                if small("move_up", symbol="up", enabled=mutable and index > 0, tooltip="Move card earlier"):
                    self._request("move_card", deck.id, identifier, index - 1)
                if small("move_down", symbol="down", enabled=mutable and index + 1 < len(deck.card_ids), tooltip="Move card later"):
                    self._request("move_card", deck.id, identifier, index + 1)
            if self._tab == "deck":
                if small("remove", icon="context_menu/delete", enabled=mutable, tooltip="Remove from deck"):
                    self._request("remove_card", deck.id, identifier)
            else:
                if small("add", symbol="check" if in_deck else "", icon="" if in_deck else "tools/image/add", enabled=mutable and not in_deck,
                         tooltip="Already in deck" if in_deck else "Add to deck"):
                    self._request("add_card", deck.id, identifier)
            if small("use", glyph="actions", enabled=card is not None, tooltip=CARD_KIND_LABELS.get(kind, "Unavailable")):
                self.workspace.enqueue_use(identifier)
            imgui.set_cursor_screen_pos((lo[0], hi[1]))
            imgui.dummy((width, 0))
        finally:
            imgui.pop_id()

    def _draw_card_menu(self, card, identifier, deck, mutable):
        if not imgui.begin_popup("##CardActions"):
            return
        try:
            if card and getattr(card, "kind", "") == "prompt" and getattr(card, "source", "") == "personal":
                if imgui.menu_item(_T("Edit prompt card"))[0]:
                    self._open_editor("edit_prompt", card)
                if imgui.menu_item(_T("Delete prompt card"))[0]:
                    self._open_editor("delete_prompt", card)
            if card and getattr(card, "kind", "") == "preset":
                if imgui.menu_item(_T("View configuration"))[0]:
                    self._open_editor("view_preset", card)
                if (getattr(card, "source", "") == "personal"
                        and imgui.menu_item(_T("Delete configuration card"), enabled=not self.workspace.library.read_only)[0]):
                    self._open_editor("delete_preset", card)
            if deck and identifier in deck.card_ids:
                index = deck.card_ids.index(identifier)
                if imgui.menu_item(_T("Move card earlier"), enabled=mutable and index > 0)[0]:
                    self._request("move_card", deck.id, identifier, index - 1)
                if imgui.menu_item(_T("Move card later"), enabled=mutable and index + 1 < len(deck.card_ids))[0]:
                    self._request("move_card", deck.id, identifier, index + 1)
                if imgui.menu_item(_T("Remove from deck"), enabled=mutable)[0]:
                    self._request("remove_card", deck.id, identifier)
            if deck and deck.readonly:
                if imgui.menu_item(_T("Copy deck to personal library"), enabled=not self.workspace.library.read_only)[0]:
                    self._request("duplicate_deck", deck.id, on_success=self._select_created_deck)
        finally:
            imgui.end_popup()

    def _detail_changes(self, draft):
        card = draft["base"]
        changes = {"title": draft["title"], "description": draft["description"]}
        if self._detail_instruction_allowed(card):
            changes["text"] = draft["text"]
        if card.kind == "preset":
            changes["preset"] = draft["preset"]
        if card.kind == "generation":
            changes["parameters"] = draft["parameters"]
        return changes

    @staticmethod
    def _detail_instruction_allowed(card):
        return (card.kind in {"prompt", "agent"}
                or (card.kind == "generation"
                    and (card.action_id or card.id) not in {"freeze_frame", "summon_model"}))

    def _detail_preview(self, draft):
        return self.workspace.library.preview_card(draft["base"].id,
            self._detail_changes(draft), expected=draft["base"])

    def _detail_use(self, draft, destination=None):
        try:
            card = self._detail_preview(draft)
            if destination is None:
                accepted = self.workspace.enqueue_use(card.id, card_snapshot=card)
            else:
                prepared = self.workspace.prepare_use(card.id, card=card, allow_missing=True)
                accepted = prepared is not None and self.workspace.drop_destination(prepared, destination)
            if accepted is not False:
                self.close()
        except (ValueError, RuntimeError) as exc:
            draft["error"] = str(exc)

    def _save_detail(self, draft, *, new=False):
        try:
            self._detail_preview(draft)
        except (ValueError, RuntimeError) as exc:
            draft["error"] = str(exc)
            return
        source_id = draft["base"].id
        def saved(card):
            self._detail_drafts[card.id] = self._detail_draft(card)
            self._detail_id = card.id
        self._request("create_variant" if new else "update_card", source_id,
                      expected=draft["base"], **self._detail_changes(draft), on_success=saved)

    def _draw_details(self, unit):
        draft = self._detail_drafts.get(self._detail_id)
        if draft is None:
            self._detail_id = ""
            return
        card = draft["base"]
        if self._button("details_back", "Back", width=105 * unit, unit=unit):
            self._detail_id = ""
            return
        # The caption sits on the Back button's centre line.
        back_lo, back_hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        imgui.same_line()
        imgui.set_cursor_screen_pos((imgui.get_cursor_screen_pos()[0],
                                     (back_lo[1] + back_hi[1] - imgui.get_text_line_height()) * .5))
        imgui.text(_T("Card details"))
        imgui.set_cursor_screen_pos((back_lo[0], back_hi[1] + imgui.get_style().item_spacing[1]))
        shown = imgui.begin_child("##CardLibrary:details", (0, 0), 0, imgui.WindowFlags.NO_BACKGROUND)
        try:
            if not shown:
                return
            library = self.workspace.library
            stale = library.get_card(card.id) != card
            if stale:
                imgui.text_wrapped(_T("This card changed; reload its details before saving"))
                if self._button("details_reload", "Reload card details", unit=unit, width=-1,
                                enabled=library.get_card(card.id) is not None):
                    self._detail_drafts[card.id] = self._detail_draft(library.get_card(card.id))
                    return
            theme = get_theme()
            imgui.text_wrapped(draft["title"])
            imgui.text_wrapped(draft["description"] or _T("Reusable card"))
            if card.kind == "workflow":
                imgui.text_wrapped(_T("Multi-step card"))
                imgui.text_wrapped(_T("Review the steps, team and goal before starting. Opening this card does not run a task."))
                imgui.text_wrapped(_T("Cost") + " · " + _T("Usage-based cost"))
                if self._button("details_use", "Review steps and prepare", width=-1, unit=unit, enabled=not stale):
                    self._detail_use(draft)
                self._draw_detail_deck_actions(card, unit)
                return
            labels = {"prompt": "Prompt input", "agent": "Agent Mode conversation", "local": "Scene objects",
                      "preset": "Generation settings", "generation": "Scene assets", "image_edit": "Image"}
            outputs = {"text": "Text", "task": "AI task", "object": "Scene object",
                       "configuration": "Generation settings", "image": "Image", "video": "Video", "model": "Model"}
            inputs = " / ".join(_T(value.title()) for value in card.input_kinds) if card.input_kinds else _T(labels[card.kind])
            imgui.text_wrapped(_T("Input") + " · " + inputs)
            imgui.text_wrapped(_T("Output") + " · " + _T(outputs.get(card.output_kind, card.output_kind)))
            try:
                cost_card = self._detail_preview(draft) if draft["editing"] and not stale else card
            except (ValueError, RuntimeError):
                cost_card = card
            cost = self._detail_cost(cost_card)
            imgui.text_wrapped(_T("Cost") + " · " + cost)
            mode = ("Does not send or generate" if card.kind in {"prompt", "preset"}
                    else "Undoable local operation" if card.kind == "local"
                    else "Creates a reviewable image candidate" if card.kind == "image_edit"
                    else "Uses the current task confirmation mode")
            imgui.text_wrapped(_T("Execution") + " · " + _T(mode))
            imgui.separator()
            width = max(1, imgui.get_content_region_avail()[0])
            gap = imgui.get_style().item_spacing[0]
            half = max(1, (width - gap) * .5)
            if not draft["editing"]:
                if card.kind in {"prompt", "agent"} and draft["text"]:
                    imgui.text_wrapped(draft["text"][:1200])
                if card.kind == "generation" and draft["text"]:
                    imgui.text_wrapped(_T("Additional instruction") + " · " + draft["text"][:1200])
                if card.kind == "preset":
                    imgui.text_wrapped(str(draft["preset"]["model_name"]))
                    for key, value in draft["preset"]["parameters"].items():
                        imgui.text_wrapped(_T(key.replace("_", " ").title()) + " · " + str(value))
                if self._button("details_adjust", "Adjust this use", width=half, unit=unit, enabled=not stale):
                    draft["editing"], draft["edit_scope"] = True, "once"
                imgui.same_line()
                if self._button("details_edit", "Edit card", width=half, unit=unit, enabled=not stale):
                    draft["editing"], draft["edit_scope"] = True, "library"
            else:
                editing_library = draft["edit_scope"] == "library"
                if not editing_library:
                    imgui.text_wrapped(_T("Only this use; saved defaults stay unchanged"))
                self._draw_detail_fields(draft, unit)
                if editing_library:
                    if self._button("details_save", "Save changes", width=half, unit=unit,
                                    enabled=not stale and card.source == "personal" and not library.read_only):
                        self._save_detail(draft)
                    imgui.same_line()
                if self._button("details_save_new", "Save as new card", width=half if editing_library else -1, unit=unit,
                                enabled=not stale and not library.read_only):
                    self._save_detail(draft, new=True)
                if card.source != "personal":
                    imgui.text_wrapped(_T("Built-in cards are saved as personal copies"))
                if self._button("details_reset", "Discard these adjustments", width=-1, unit=unit):
                    self._detail_drafts[card.id] = self._detail_draft(card)
                    return
            if draft["error"]:
                imgui.push_style_color(imgui.Col.TEXT, theme.palette.warning)
                try:
                    imgui.text_wrapped(_T(draft["error"]))
                finally:
                    imgui.pop_style_color()
            imgui.separator()
            imgui.text(_T("Uses"))
            if card.kind == "prompt":
                destinations = (("genesis", "Fill Agent Mode prompt"), ("image", "Fill image prompt"),
                                ("video", "Fill video prompt"), ("model", "Fill model prompt"))
                command = card.source == "command" or str(getattr(card, "base_card_id", "")).startswith("command:")
                for index, (destination, label) in enumerate(destinations):
                    if index % 2:
                        imgui.same_line()
                    if self._button("details_use:" + destination, label, width=half, unit=unit,
                                    enabled=not stale and (not command or destination == "genesis")):
                        self._detail_use(draft, destination)
            if self._button("details_use", "Use these adjustments" if draft["editing"] else "Use card",
                            width=-1, unit=unit, enabled=not stale):
                self._detail_use(draft)
            self._draw_detail_deck_actions(card, unit)
        finally:
            imgui.end_child()

    def _detail_cost(self, card):
        try:
            from ..cards.pricing import card_cost
            estimate = card_cost(card, self.app)
            return estimate.detail(_T)
        except (ImportError, AttributeError):
            return _T("Local · 0 credits" if card.kind in {"prompt", "preset", "local"}
                      else "Usage-based cost" if card.kind in {"agent", "image_edit"} else "Choose settings to estimate")

    def _draw_detail_fields(self, draft, unit):
        card = draft["base"]
        scope = push_text_input()
        try:
            imgui.set_next_item_width(-1)
            _changed, draft["title"] = imgui.input_text_with_hint("##CardDetails:title", _T("Name"), draft["title"])
            self._record("details_title")
            imgui.set_next_item_width(-1)
            _changed, draft["description"] = imgui.input_text_with_hint("##CardDetails:description", _T("Hover description (optional)"), draft["description"])
            if self._detail_instruction_allowed(card):
                imgui.text(_T("Additional instruction" if card.kind == "generation" else "Card instruction"))
                _changed, draft["text"] = imgui.input_text_multiline("##CardDetails:text", draft["text"],
                    (-1, 150 * unit), imgui.InputTextFlags.WORD_WRAP)
                self._record("details_text")
            parameters = draft["preset"]["parameters"] if card.kind == "preset" else draft["parameters"]
            for name, value in tuple(parameters.items()):
                imgui.text_wrapped(_T(name.replace("_", " ").title()))
                label = "##CardDetails:" + name
                imgui.set_next_item_width(-1)
                if type(value) is bool:
                    changed, updated = imgui.checkbox(label, value)
                elif type(value) is int:
                    changed, updated = imgui.input_int(label, value)
                elif type(value) is float:
                    changed, updated = imgui.input_float(label, value)
                else:
                    changed, updated = imgui.input_text(label, str(value))
                self._record("details_parameter:" + name)
                if changed:
                    parameters[name] = updated
            if card.kind == "preset":
                imgui.text_wrapped(_T("Settings are validated against the selected model before applying"))
        finally:
            scope.pop()

    def _draw_detail_deck_actions(self, card, unit):
        library = self.workspace.library
        deck = library.get_deck(self._selected_deck)
        if not deck:
            return
        mutable = not deck.readonly and not library.read_only
        if card.id in deck.card_ids:
            width = max(1, (imgui.get_content_region_avail()[0] - imgui.get_style().item_spacing[0]) * .5)
            index = deck.card_ids.index(card.id)
            if self._button("details_move_up", "Move card earlier", enabled=mutable and index > 0, width=width, unit=unit):
                self._request("move_card", deck.id, card.id, index - 1)
            imgui.same_line()
            if self._button("details_move_down", "Move card later", enabled=mutable and index + 1 < len(deck.card_ids), width=width, unit=unit):
                self._request("move_card", deck.id, card.id, index + 1)
            if self._button("details_remove", "Remove from deck", enabled=mutable, width=-1, unit=unit):
                self._request("remove_card", deck.id, card.id)
        elif self._button("details_add", "Add to deck", enabled=mutable, width=-1, unit=unit):
            self._request("add_card", deck.id, card.id)
        if card.source == "personal":
            if self._button("details_delete", "Delete personal card", enabled=not library.read_only,
                            width=-1, unit=unit, danger=True):
                self._open_editor("delete_card", card)
                self._detail_id = ""

    def _open_editor(self, kind, item=None):
        self._suspended_editor = ""
        self._editor, self._edit_id = kind, str(getattr(item, "id", ""))
        self._title = card_title(item) if item else ""
        self._text = str(getattr(item, "text", ""))
        self._description = str(getattr(item, "description", ""))
        self._preset = getattr(item, "preset", None)
        self._focus = True

    def _select_created_deck(self, result):
        self._selected_deck = str(getattr(result, "id", result))
        self._tab, self._editor = "deck", ""
        self._query, self._kind = "", ""

    def _finish_edit(self, _result=None):
        self._editor = ""

    def _draw_editor(self, unit):
        shown = imgui.begin_child("##CardLibrary:editor", (0, 0), 0, imgui.WindowFlags.NO_BACKGROUND)
        try:
            if shown:
                self._draw_editor_body(unit)
        finally:
            imgui.end_child()

    def _draw_editor_body(self, unit):
        library = self.workspace.library
        labels = {"new_deck": "Create personal deck", "rename_deck": "Rename deck", "delete_deck": "Delete personal deck",
                  "new_prompt": "New prompt card", "edit_prompt": "Edit prompt card", "delete_prompt": "Delete prompt card",
                  "new_preset": "Save configuration card", "view_preset": "View configuration", "delete_preset": "Delete configuration card",
                  "delete_card": "Delete personal card"}
        imgui.separator()
        imgui.text(_T(labels[self._editor]))
        if self._editor == "view_preset":
            imgui.text_wrapped(self._title)
            self._draw_preset_details()
            if self._button("cancel", "Back", width=-1, unit=unit):
                self._editor = ""
            return
        destructive = self._editor.startswith("delete_")
        if destructive:
            imgui.text_wrapped(self._title)
            confirmation = {"delete_prompt": "Delete this prompt card from the library and personal decks?",
                            "delete_preset": "Delete this configuration card from the library and personal decks?",
                            "delete_card": "Delete this card from the pool and personal decks?"}
            imgui.text_wrapped(_T(confirmation.get(self._editor, "Delete this deck? Its cards stay in the library.")))
        else:
            scope = push_text_input()
            try:
                imgui.set_next_item_width(-1)
                if self._focus:
                    imgui.set_keyboard_focus_here()
                    self._focus = False
                _changed, self._title = imgui.input_text_with_hint("##CardLibrary:title", _T("Name"), self._title)
                self._record("editor_title")
                if self._editor in {"new_prompt", "edit_prompt"}:
                    available = max(80 * unit, imgui.get_content_region_avail()[1] - 130 * unit)
                    _changed, self._text = imgui.input_text_multiline("##CardLibrary:text", self._text,
                                                                    (-1, min(240 * unit, available)), imgui.InputTextFlags.WORD_WRAP)
                    self._record("editor_text")
                    imgui.set_next_item_width(-1)
                    _changed, self._description = imgui.input_text_with_hint("##CardLibrary:description", _T("Hover description (optional)"), self._description)
            finally:
                scope.pop()
        can_save = not library.read_only and (destructive or bool(self._title.strip()))
        if self._editor == "new_preset":
            self._draw_preset_details()
        if self._editor in {"new_prompt", "edit_prompt"}:
            can_save = can_save and bool(self._text.strip())
        width = max(1, (imgui.get_content_region_avail()[0] - imgui.get_style().item_spacing[0]) * .5)
        if self._button("save", "Delete" if destructive else "Save", enabled=can_save,
                        width=width, unit=unit, danger=destructive):
            self._save_editor()
        imgui.same_line()
        if self._button("cancel", "Cancel", width=width, unit=unit):
            self._editor = ""

    def _save_editor(self):
        editor, identifier = self._editor, self._edit_id
        if editor == "new_deck":
            self._request("create_deck", self._title.strip(), on_success=self._select_created_deck)
        elif editor == "rename_deck":
            self._request("rename_deck", identifier, self._title.strip(), on_success=self._finish_edit)
        elif editor == "delete_deck":
            self._request("delete_deck", identifier, on_success=self._finish_edit)
        elif editor == "delete_prompt":
            self._request("delete_prompt", identifier, on_success=self._finish_edit)
        elif editor == "delete_preset":
            self._request("delete_preset", identifier, on_success=self._finish_edit)
        elif editor == "delete_card":
            self._request("delete_card", identifier, on_success=self._finish_edit)
        elif editor == "edit_prompt":
            self._request("update_prompt", identifier, title=self._title.strip(), text=self._text,
                          description=self._description, on_success=self._finish_edit)
        elif editor in {"new_prompt", "new_preset"}:
            deck = self.workspace.library.get_deck(self._selected_deck)
            target = deck.id if deck and not deck.readonly else ""
            def created(result):
                identifier = str(getattr(result, "id", result))
                if target:
                    self._request("add_card", target, identifier)
                self._finish_edit()
                self.reveal_card(identifier)
                self._tab = "deck" if target else "all"
            self._request("create_preset" if editor == "new_preset" else "create_prompt", self._title.strip(),
                          self._preset if editor == "new_preset" else self._text, description=self._description,
                          on_success=created)

    def _draw_preset_details(self):
        preset = self._preset or {}
        imgui.text_wrapped(str(preset.get("model_name", "")))
        imgui.text_wrapped(_T("Apply saved settings without changing your prompt or attachments"))
        imgui.separator()
        for name, value in preset.get("parameters", {}).items():
            display = _T("Enabled") if value is True else _T("Disabled") if value is False else str(value)
            imgui.text_wrapped(_T(str(name).replace("_", " ").title()) + " · " + display)
