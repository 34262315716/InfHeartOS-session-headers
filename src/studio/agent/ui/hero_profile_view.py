"""Native hero collection and readable personal dossiers, sharing Genesis skins."""
from __future__ import annotations

from dataclasses import dataclass, replace
import time
from typing import TYPE_CHECKING

from slimgui import imgui

from ....i18n import _T
from ....logger import logger
from ..roles import RoleDefinition, RoleState, role_talents, localized
from ..roles.presentation import HeroPresentation, hero_presentation, persona_preview
from ..roles.models import MemoryItem, ExperienceEvent
from ..roles.profile_manager import SharedHeroWork
from ...gui.app.themes import get_theme
from ...gui.app.style_scopes import push_text_input
from ...gui.paint import draw_ellipsized_text, draw_smooth_rect_filled
from ...gui.scene_surfaces import scene_button
from ...gui.settings_surfaces import draw_settings_selection
from ...gui.widgets import CustomWidgets, with_child
from ...component.card_library import card_title, card_description, card_icon
from .game_chat_style import draw_chat_bubble, chat_font
from .hero_profile_layout import hero_profile_layout, select_hero_identity
from .slot_visuals import draw_command_slot_visual
from .speaker_avatar import speaker_texture

if TYPE_CHECKING:
    from bpy.types import Context
    from ...panels.app import AIStudio
    from ..runtime.service import AgentService
    from .role_window import RoleCenterWindow


@dataclass(frozen=True)
class HeroEntry:
    role: RoleDefinition
    state: RoleState | None
    portrait: HeroPresentation

    @property
    def key(self) -> tuple[str, str]:
        return self.role.id, self.state.id if self.state is not None else ""


class HeroProfileView:
    """Caches disk-backed profiles outside drawing and preserves browser position."""

    def __init__(self) -> None:
        self.entries: tuple[HeroEntry, ...] = ()
        self.controls: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        self.section = "overview"
        self.detail_open = False
        self.editor = ""
        self.personality_drafts: dict[tuple[str, str], str] = {}
        self.profile_drafts: dict[tuple[str, str], dict[str, str]] = {}
        self.card_drafts: dict[tuple[str, str], list[str]] = {}
        self.memory_drafts: dict[str, tuple[str, bool]] = {}
        self._rehearsal: dict[tuple[str, str], tuple[str, str, str]] = {}
        self._new_memories: dict[tuple[str, str], str] = {}
        self._requested_state_id = ""
        self._key: tuple | None = None
        self._pending = False
        self._next_refresh = 0.0
        self._error = ""
        self._memory_key: tuple[str, str] | None = None
        self._memories: tuple[MemoryItem, ...] = ()
        self._experiences: tuple[ExperienceEvent, ...] = ()
        self._works: tuple[SharedHeroWork, ...] = ()
        self._records_pending = False
        self._records_error = ""
        self._preview_card = ""
        self._theme = None

    def invalidate(self) -> None:
        self._key = None
        self._error = ""
        self._memory_key = None

    def _remember(self, key: str) -> None:
        self.controls[key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))

    def refresh(self, app: AIStudio, service: AgentService, locale: str) -> None:
        roles = tuple(role for role in service.role_definitions() if role.enabled)
        key = (service.role_system.profile_revision(), locale, tuple(id(role) for role in roles),
               service.running_session_ids(), self._requested_state_id)
        now = time.monotonic()
        if self._pending or (now < self._next_refresh and (self._key == key or self._error)):
            return
        self._pending = True
        self._next_refresh = now + 2.0

        def read_profiles(_context: Context) -> None:
            try:
                states = service.role_system.role_states()
                result: list[HeroEntry] = []
                for role in roles:
                    copies = [state for state in states if state.role_id == role.id
                              and (not state.preferences.get("temporary_hero") or state.id == self._requested_state_id)]
                    for state in copies or [None]:
                        portrait = hero_presentation(role, state, locale)
                        result.append(HeroEntry(role, state, portrait))
                self.entries = tuple(result)
                self._key, self._error = key, ""
                self._memory_key = None
            except (OSError, ValueError) as exc:
                self._error = str(exc)
                logger.exception("Unable to read hero profiles")
            finally:
                self._pending = False

        app.schedule_action(read_profiles)

    def draw(self, owner: RoleCenterWindow, app: AIStudio, service: AgentService,
             unit: float) -> None:
        self.controls.clear()
        self._requested_state_id = owner.selected_role_state_id
        self._theme = get_theme()
        self.refresh(app, service, owner._content_locale)
        self._toolbar(owner, app, service, unit)
        if self._error:
            imgui.text_wrapped(self._error)
        migration_error = service.role_system.profile_migration_error
        if migration_error:
            imgui.text_wrapped(_T("Profile upgrade paused. Existing data is still available; reopen after fixing storage access."))
        query = owner.search.strip().casefold()
        entries = tuple(entry for entry in self.entries if not query or query in " ".join((
            entry.portrait.title, entry.portrait.name, entry.portrait.introduction,
            " ".join(entry.role.routing_tags))).casefold())
        if not entries:
            imgui.text_wrapped(_T("Loading heroes…") if self._pending else _T("No heroes match your search."))
            return
        session = app.agent_panel._current_session()
        selected = select_hero_identity((entry.key for entry in entries),
            owner.selected_role_id, owner.selected_role_state_id, session.role_id, session.role_state_id)
        if selected is None:
            selected = entries[0].key
        entry = next(item for item in entries if item.key == selected)
        owner.selected_role_id, owner.selected_role_state_id = selected
        if owner._hero_focus_detail:
            self.detail_open = True
            owner._hero_focus_detail = False
        if owner._hero_editor_request:
            self.editor = owner._hero_editor_request
            owner._hero_editor_request = ""
        layout = hero_profile_layout(imgui.get_content_region_avail()[0], unit)
        if layout.split:
            with with_child("##HeroCollection", (layout.collection_width, 0), imgui.ChildFlags.NONE):
                self._collection(owner, entries, selected, imgui.get_content_region_avail()[0], unit)
            imgui.same_line(spacing=layout.gap)
            with with_child("##HeroDossier", (layout.detail_width, 0), imgui.ChildFlags.NONE):
                self._detail(owner, app, service, entry, unit)
        elif self.detail_open:
            if scene_button("##HeroCollectionBack", _T("Back to heroes"), symbol="back", size=(0, 34 * unit), unit=unit):
                self.detail_open, self.editor = False, ""
            self._remember("back")
            with with_child("##HeroDossierNarrow", (0, 0), imgui.ChildFlags.NONE):
                self._detail(owner, app, service, entry, unit)
        else:
            with with_child("##HeroCollectionNarrow", (0, 0), imgui.ChildFlags.NONE):
                self._collection(owner, entries, selected, imgui.get_content_region_avail()[0], unit)

    def _toolbar(self, owner: RoleCenterWindow, app: AIStudio,
                 service: AgentService, unit: float) -> None:
        width = imgui.get_content_region_avail()[0]
        gap, height = imgui.get_style().item_spacing[0], imgui.get_frame_height()
        create_width = min(130 * unit, max(height, width * .27))
        imgui.set_next_item_width(max(1.0, width - create_width - height - gap * 2))
        scope = push_text_input()
        changed, query = imgui.input_text_with_hint("##HeroSearch", _T("Find a hero"), owner.search)
        scope.pop()
        if changed:
            owner.search = query
        self._remember("search")
        imgui.same_line()
        if CustomWidgets.button(_T("Create hero") + "##HeroCreate", (create_width, height)):
            owner._start_ai_creation(app, "role")
        self._remember("create")
        imgui.same_line()
        if CustomWidgets.button("…##HeroMore", (height, height)):
            imgui.open_popup("##HeroCollectionMenu")
        self._remember("more")
        # Keep this as a deliberate context menu rather than an auto-sized
        # native popup.  The old (-1, 0) buttons let the first frame collapse
        # to almost zero width, which made the “more” surface look empty.
        theme = self._theme or get_theme()
        popup_width = min(264 * unit, max(1.0, width))
        imgui.set_next_window_size((popup_width, 0.0), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (8 * unit, 8 * unit))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (0, 4 * unit))
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.card)
        # A few lightweight native test themes only expose ``surface``;
        # retain the same visual fallback without making the menu depend on a
        # full production palette object.
        popup_bg = getattr(theme.palette, "bg_base", getattr(theme.palette, "surface", (0.08, 0.08, 0.08, 1.0)))
        imgui.push_style_color(imgui.Col.POPUP_BG, popup_bg)
        try:
            if imgui.begin_popup("##HeroCollectionMenu"):
                inner_width = max(1.0, popup_width - 16 * unit)
                imgui.text(_T("Hero workspace"))
                imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
                imgui.text_wrapped(_T("Review your heroes, shared work and history."))
                imgui.pop_style_color()
                imgui.separator()
                if scene_button("##HeroTaskHistory", _T("Task history"),
                                size=(inner_width, 36 * unit), unit=unit, kind="row", label_size=13):
                    owner.active_tab, owner.search = "jobs", ""
                    imgui.close_current_popup()
                self._remember("task_history")
                if scene_button("##HeroTeams", _T("Task collaboration"),
                                size=(inner_width, 36 * unit), unit=unit, kind="row", label_size=13):
                    owner.active_tab, owner.search = "teams", ""
                    imgui.close_current_popup()
                self._remember("task_collaboration")
                if scene_button("##HeroRefresh", _T("Refresh heroes"),
                                size=(inner_width, 36 * unit), unit=unit, kind="row", label_size=13):
                    def reload_profiles(_context: Context) -> None:
                        try:
                            service.refresh_roles()
                        except (OSError, ValueError) as exc:
                            app.push_error_message(str(exc))
                        self.invalidate()
                    app.schedule_action(reload_profiles)
                    imgui.close_current_popup()
                self._remember("refresh_heroes")
                imgui.end_popup()
        finally:
            imgui.pop_style_color()
            imgui.pop_style_var(3)

    def _collection(self, owner: RoleCenterWindow, entries: tuple[HeroEntry, ...],
                    selected: tuple[str, str], width: float, unit: float) -> None:
        gap = 12 * unit
        columns = max(1, int((width + gap) / (180 * unit + gap)))
        card_width = max(1.0, (width - gap * (columns - 1)) / columns)
        for index, entry in enumerate(entries):
            if index % columns:
                imgui.same_line(spacing=gap)
            self._hero_card(owner, entry, card_width, entry.key == selected, unit)

    def _hero_card(self, owner: RoleCenterWindow, entry: HeroEntry,
                   width: float, selected: bool, unit: float) -> None:
        theme = self._theme
        height = 172 * unit
        identity = ":".join(entry.key)
        clicked = CustomWidgets.invisible_button("##HeroTile:" + identity, (width, height), sound_key="switch")
        self._remember("hero:" + identity)
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        hovered = imgui.is_item_hovered()
        neon_selected = selected and theme.name == "neon"
        fill = theme.controls.buttons.default.fill.hovered if hovered else theme.palette.surface
        dl = imgui.get_window_draw_list()
        if neon_selected:
            selected_fill = theme.controls.buttons.selected.fill
            draw_settings_selection(dl, lo, hi, selected=True, radius=theme.radius.card,
                                    inset=2 * unit, thickness=max(1.0, unit),
                                    accent=selected_fill.hovered if hovered else selected_fill.normal)
        else:
            draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(fill), theme.radius.card, target="surfaces")
        if selected and not neon_selected:
            draw_smooth_rect_filled(dl, (lo[0] + 10 * unit, hi[1] - 4 * unit),
                (hi[0] - 10 * unit, hi[1] - 2 * unit), imgui.get_color_u32(theme.palette.accent), unit, target="controls")
        side = 82 * unit
        portrait_lo = ((lo[0] + hi[0] - side) * .5, lo[1] + 12 * unit)
        portrait_hi = (portrait_lo[0] + side, portrait_lo[1] + side)
        dl.add_image_rounded(speaker_texture(entry.portrait.avatar), portrait_lo, portrait_hi,
            (0, 0), (1, 1), 0xFFFFFFFF, side * .5)
        text_lo, text_hi = (lo[0] + 10 * unit, lo[1] + 103 * unit), (hi[0] - 10 * unit, lo[1] + 125 * unit)
        selected_text = None
        if neon_selected:
            label = theme.controls.buttons.selected.label
            selected_text = label.hovered if hovered else label.normal
        draw_ellipsized_text(dl, text_lo, text_hi, entry.portrait.title or _T("Hero"), selected_text if neon_selected else theme.palette.text_muted, (.5, .5))
        draw_ellipsized_text(dl, (text_lo[0], text_hi[1]), (text_hi[0], hi[1] - 14 * unit),
                            entry.portrait.name, selected_text if neon_selected else theme.palette.text, (.5, .5))
        if hovered:
            imgui.set_tooltip(" · ".join(part for part in (entry.portrait.title, entry.portrait.name) if part)
                              + ("\n" + entry.portrait.introduction if entry.portrait.introduction else ""))
        if clicked:
            owner.selected_role_id, owner.selected_role_state_id = entry.key
            self.detail_open, self.editor, self._preview_card = True, "", ""
            self.section = "overview"

    def _detail(self, owner: RoleCenterWindow, app: AIStudio, service: AgentService,
                entry: HeroEntry, unit: float) -> None:
        available = imgui.get_content_region_avail()[1]
        footer = max(imgui.get_frame_height(), 42 * unit)
        gap = imgui.get_style().item_spacing[1]
        with with_child("##HeroProfileScroll", (0, max(1.0, available - footer - gap)), imgui.ChildFlags.NONE):
            self._identity(app, entry.portrait, unit)
            if self.editor:
                self._editor(owner, app, service, entry, unit)
            else:
                self._section_tabs(unit)
                if self.section == "overview":
                    self._overview(owner, app, entry, unit)
                elif self.section == "story":
                    imgui.text_wrapped(entry.portrait.story or _T("This hero's story has not been written yet."))
                elif self.section == "abilities":
                    self._abilities(app, entry, unit)
                else:
                    self._history(app, service, entry)
        if self.editor and self.editor not in {"habits", "cards"} and entry.state is not None:
            imgui.begin_disabled(self._is_working(service, entry))
            if scene_button("##HeroSavePersonality", _T("Save hero profile"),
                            size=(0, footer), unit=unit, selected=True):
                self._save_profile(app, service, entry, dict(self.profile_drafts[entry.key]))
            self._remember("editor:save")
            imgui.end_disabled()
        elif self.editor == "cards" and entry.state is not None:
            imgui.begin_disabled(self._is_working(service, entry) or entry.key not in self.card_drafts)
            if scene_button("##HeroSaveCards", _T("Save favorite cards"),
                            size=(0, footer), unit=unit, selected=True):
                self._save_profile(app, service, entry, {}, card_ids=tuple(self.card_drafts[entry.key]))
            self._remember("editor:save_cards")
            imgui.end_disabled()
        elif scene_button("##HeroStartCreating", _T("Create with this hero"), icon="generation/genesis",
                        size=(0, footer), unit=unit, selected=True):
            owner._start_with_hero(app, service, entry.role, entry.state)
        if not self.editor or self.editor == "habits" or entry.state is None:
            self._remember("start")

    def _identity(self, app: AIStudio, portrait: HeroPresentation, unit: float) -> None:
        theme = self._theme
        width = imgui.get_content_region_avail()[0]
        side = min(132 * unit, width * .34)
        origin = tuple(imgui.get_cursor_screen_pos())
        dl = imgui.get_window_draw_list()
        lo, hi = origin, (origin[0] + side, origin[1] + side)
        draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(theme.palette.surface), theme.radius.card, target="surfaces")
        inset = 7 * unit
        dl.add_image_rounded(speaker_texture(portrait.avatar), (lo[0] + inset, lo[1] + inset),
            (hi[0] - inset, hi[1] - inset), (0, 0), (1, 1), 0xFFFFFFFF, theme.radius.card)
        text_x = hi[0] + 14 * unit
        draw_ellipsized_text(dl, (text_x, origin[1] + 10 * unit),
            (origin[0] + width, origin[1] + 36 * unit), portrait.title or _T("Hero"), theme.palette.text_muted)
        app.font_manager.push_h1_font(24 * unit)
        try:
            draw_ellipsized_text(dl, (text_x, origin[1] + 39 * unit),
                (origin[0] + width, origin[1] + 79 * unit), portrait.name, theme.palette.text)
        finally:
            app.font_manager.pop_font()
        imgui.dummy((width, side))
        if imgui.is_item_hovered():
            imgui.set_tooltip(" · ".join(part for part in (portrait.title, portrait.name) if part))
        if portrait.introduction:
            imgui.text_wrapped(portrait.introduction)
        imgui.dummy((0, 3 * unit))

    def _section_tabs(self, unit: float) -> None:
        items = (("overview", "Overview"), ("story", "Story"), ("abilities", "Abilities"), ("history", "Together"))
        gap = 6 * unit
        width = max(1.0, (imgui.get_content_region_avail()[0] - gap * 3) / 4)
        for index, (key, label) in enumerate(items):
            if index:
                imgui.same_line(spacing=gap)
            if scene_button("##HeroSection:" + key, _T(label), size=(width, 32 * unit),
                            unit=unit, selected=self.section == key, kind="segment"):
                self.section = key
            self._remember("section:" + key)

    def _overview(self, owner: RoleCenterWindow, app: AIStudio, entry: HeroEntry,
                  unit: float) -> None:
        if entry.portrait.greeting:
            width = imgui.get_content_region_avail()[0]
            with chat_font(app.font_manager):
                height = imgui.calc_text_size(entry.portrait.greeting, wrap_width=max(1, width - 24 * unit))[1] + 24 * unit
                origin = tuple(imgui.get_cursor_screen_pos())
                draw_chat_bubble(imgui.get_window_draw_list(), origin, (origin[0] + width, origin[1] + height), tail=False)
                imgui.set_cursor_screen_pos((origin[0] + 12 * unit, origin[1] + 12 * unit))
                imgui.push_text_wrap_pos(imgui.get_cursor_pos_x() + max(1, width - 24 * unit))
                imgui.text(entry.portrait.greeting)
                imgui.pop_text_wrap_pos()
                imgui.set_cursor_screen_pos((origin[0], origin[1] + height))
                imgui.dummy((0, 0))
        imgui.text(_T("Personality"))
        imgui.text_wrapped(entry.portrait.personality or _T("No personality has been added yet."))
        if CustomWidgets.button(_T("Edit personality") + "##HeroEditPersonality", (-1, 0)):
            self.editor = "profile"
        self._remember("edit:personality")
        imgui.text(_T("Working habits"))
        habits = role_talents(entry.role, entry.state)
        for habit in habits[:3]:
            imgui.bullet_text(localized(habit, "name", owner._content_locale))
        if not habits:
            imgui.text_disabled(_T("No additional working habits"))
        if CustomWidgets.button(_T("Edit working habits") + "##HeroEditHabits", (-1, 0)):
            self.editor = "habits"
        self._remember("edit:habits")

    def _editor(self, owner: RoleCenterWindow, app: AIStudio, service: AgentService,
                entry: HeroEntry, unit: float) -> None:
        if CustomWidgets.button(_T("Back to profile") + "##HeroEditorBack", (-1, 0)):
            self.editor = ""
            return
        self._remember("editor:back")
        if entry.state is None:
            imgui.text_wrapped(_T("Create a personal profile to customize this hero."))
            if CustomWidgets.button(_T("Create personal profile") + "##HeroCreateProfile", (-1, 0)):
                def create_profile(_context: Context) -> None:
                    try:
                        state = service.role_system.ensure_role_state(entry.role.id)
                        owner.selected_role_state_id = state.id
                        self.invalidate()
                    except (OSError, ValueError) as exc:
                        app.push_error_message(str(exc))
                app.schedule_action(create_profile)
            self._remember("editor:create")
            return
        working = self._is_working(service, entry)
        if working:
            imgui.text_wrapped(_T("Your draft is kept. Save after this hero finishes working."))
        sections = (("profile", "Character profile"), ("habits", "Working habits"), ("cards", "Favorite cards"))
        width = (imgui.get_content_region_avail()[0] - imgui.get_style().item_spacing[0] * 2) / 3
        for index, (key, label) in enumerate(sections):
            if index:
                imgui.same_line()
            if CustomWidgets.button(_T(label) + "##HeroEditorSection_" + key, (max(1, width), 0)):
                self.editor = key
        if self.editor == "habits":
            imgui.begin_disabled(working)
            try:
                owner._draw_role_profile_editor(app, service, entry.role, entry.state)
            finally:
                imgui.end_disabled()
            return
        if self.editor == "cards":
            self._card_editor(app, service, entry, working)
            return
        imgui.text_wrapped(_T("Describe their voice, temperament and expressions. This does not change their abilities."))
        draft = self.profile_drafts.setdefault(entry.key, {
            "introduction": entry.portrait.introduction, "story": entry.portrait.story,
            "personality": self.personality_drafts.get(entry.key, entry.portrait.personality),
            "catchphrase": entry.portrait.catchphrase, "address": entry.portrait.address,
            "greeting": entry.portrait.greeting, "completion": entry.portrait.completion,
        })
        imgui.text_wrapped(_T("Local rehearsal uses your written lines; it does not ask a model to rewrite them."))
        if CustomWidgets.button(_T("Try these lines") + "##HeroPreview", (-1, 0)):
            preferences = dict(entry.state.preferences)
            preferences["hero_profile"] = dict(draft)
            preview_state = replace(entry.state, preferences=preferences)
            self._rehearsal[entry.key] = persona_preview(entry.role, preview_state, owner._content_locale)
        self._remember("editor:preview")
        for line in self._rehearsal.get(entry.key, ()):
            imgui.text_wrapped(line)
        imgui.begin_disabled(working)
        if CustomWidgets.button(_T("Restore authored profile") + "##HeroResetPersonality", (-1, 0)):
            self._save_profile(app, service, entry, {}, restore=True)
        self._remember("editor:reset")
        if CustomWidgets.button(_T("Restore previous saved profile") + "##HeroRestorePrevious", (-1, 0)):
            self._save_profile(app, service, entry, {}, previous=True)
        self._remember("editor:previous")
        if imgui.is_item_hovered():
            imgui.set_tooltip(_T("Restores profile text and favorite cards. Experience, habits and memories are kept."))
        imgui.end_disabled()
        for key, label in (("introduction", "Hero introduction"), ("story", "Background story"),
                           ("personality", "Personality"), ("catchphrase", "Catchphrase"),
                           ("address", "How to address you"), ("greeting", "Greeting line"),
                           ("completion", "Completion line")):
            imgui.text(_T(label))
            scope = push_text_input()
            changed, text = imgui.input_text_multiline("##HeroDraft_" + key, draft[key],
                (-1, (96 if key in {"personality", "story"} else 58) * unit), imgui.InputTextFlags.WORD_WRAP)
            scope.pop()
            self._remember("editor:" + key)
            if changed:
                draft[key] = text
                if key == "personality":
                    self.personality_drafts[entry.key] = text

    @staticmethod
    def _is_working(service: AgentService, entry: HeroEntry) -> bool:
        if entry.state is None:
            return False
        if entry.state.status == "working":
            return True
        for session_id in service.running_session_ids():
            session = service.get_session(session_id)
            if session is not None and session.role_id == entry.role.id and session.role_state_id == entry.state.id:
                return True
        return False

    def _save_personality(self, app: AIStudio, service: AgentService,
                          entry: HeroEntry, text: str) -> None:
        if entry.state is None:
            return
        def save(_context: Context) -> None:
            try:
                if self._is_working(service, entry):
                    raise ValueError("Your draft is kept. Save after this hero finishes working.")
                service.role_system.update_hero_personality(entry.role.id, state_id=entry.state.id, personality=text)
                service.refresh_role_prompt(entry.role.id, entry.state.id)
                self.personality_drafts.pop(entry.key, None)
                self.invalidate()
                app.push_info_message(_T("Personality saved"))
            except (OSError, ValueError) as exc:
                app.push_error_message(_T(str(exc)))
        app.schedule_action(save)

    def _save_profile(self, app: AIStudio, service: AgentService, entry: HeroEntry,
                      fields: dict[str, str], *, restore: bool = False,
                      previous: bool = False,
                      card_ids: tuple[str, ...] | None = None) -> None:
        if entry.state is None:
            return
        def save(_context: Context) -> None:
            try:
                if self._is_working(service, entry):
                    raise ValueError("Your draft is kept. Save after this hero finishes working.")
                if card_ids is not None:
                    library = app.card_workspace.library
                    if library is None or any(library.get_card(identifier) is None for identifier in card_ids):
                        raise ValueError("Some selected cards are unavailable. Remove them or refresh the library.")
                if previous:
                    service.role_system.restore_previous_hero_profile(entry.role.id, state_id=entry.state.id)
                elif restore:
                    service.role_system.reset_hero_profile_fields(entry.role.id, state_id=entry.state.id,
                        fields=("introduction", "story", "personality", "catchphrase", "address", "greeting", "completion"))
                else:
                    service.role_system.update_hero_profile(entry.role.id, state_id=entry.state.id,
                                                           fields=fields, card_ids=card_ids)
                service.refresh_role_prompt(entry.role.id, entry.state.id)
                if fields or restore or previous:
                    self.personality_drafts.pop(entry.key, None)
                    self.profile_drafts.pop(entry.key, None)
                    self._rehearsal.pop(entry.key, None)
                if card_ids is not None or previous:
                    self.card_drafts.pop(entry.key, None)
                self.invalidate()
                app.push_info_message(_T("Hero profile saved"))
            except (OSError, ValueError) as exc:
                app.push_error_message(_T(str(exc)))
        app.schedule_action(save)

    @staticmethod
    def _recommended_card_ids(service: AgentService, entry: HeroEntry) -> tuple[str, ...]:
        if entry.state is not None:
            saved = entry.state.preferences.get("hero_card_ids")
            if isinstance(saved, list):
                return tuple(value for value in saved if isinstance(value, str))
        return tuple(dict.fromkeys("command:" + command_set.qualified_id(command)
            for command_set in service.role_command_sets() for command in command_set.commands
            if command_set.id in entry.role.command_sets or command_set.qualified_id(command) in entry.role.command_slots))

    def _card_editor(self, app: AIStudio, service: AgentService, entry: HeroEntry, working: bool) -> None:
        library = app.card_workspace.library
        if library is None:
            imgui.text_wrapped(_T("The card library is preparing."))
            return
        chosen = self.card_drafts.setdefault(entry.key, list(self._recommended_card_ids(service, entry)))
        imgui.text_wrapped(_T("Choose cards this hero recommends for future tasks."))
        cards = library.cards
        for card in cards:
            changed, selected = imgui.checkbox(card_title(card) + "##HeroFavorite_" + card.id, card.id in chosen)
            if changed:
                if selected and card.id not in chosen:
                    chosen.append(card.id)
                elif not selected and card.id in chosen:
                    chosen.remove(card.id)
        for identifier in tuple(chosen):
            if library.get_card(identifier) is not None:
                continue
            changed, selected = imgui.checkbox((_T("Unavailable card: %s") % identifier) + "##HeroMissing_" + identifier, True)
            if changed and not selected:
                chosen.remove(identifier)

    def _abilities(self, app: AIStudio, entry: HeroEntry, unit: float) -> None:
        workspace = app.card_workspace
        if workspace.library is None:
            imgui.text_wrapped(_T("The card library is preparing."))
            return
        references = self._recommended_card_ids(app.agent_panel.service, entry)
        if CustomWidgets.button(_T("Edit favorite cards") + "##HeroEditCards", (-1, 0)):
            self.editor = "cards"
        if not references:
            imgui.text_wrapped(_T("No recommended cards yet. You can still choose any compatible card from the library."))
        for card_id in dict.fromkeys(references):
            card = workspace.library.get_card(card_id)
            if card is None:
                continue
            imgui.push_id("HeroAbility:" + card_id)
            side = 48 * unit
            clicked = CustomWidgets.invisible_button("##HeroAbilityArtwork", (side, side), sound_key="switch")
            draw_command_slot_visual(imgui.get_window_draw_list(), tuple(imgui.get_item_rect_min()),
                tuple(imgui.get_item_rect_max()), icon=card_icon(card), hovered=imgui.is_item_hovered(),
                active=self._preview_card == card_id)
            imgui.same_line()
            title = card_title(card)
            if CustomWidgets.button(title + "##HeroAbility", (-1, side)) or clicked:
                self._preview_card = "" if self._preview_card == card_id else card_id
            self._remember("card:" + card_id)
            if self._preview_card == card_id:
                imgui.text_wrapped(card_description(card))
                if CustomWidgets.button(_T("Open card details") + "##HeroOpenCard", (-1, 0)):
                    workspace.open_card_details(card_id)
                self._remember("card:open")
            imgui.pop_id()
        if CustomWidgets.button(_T("Browse all cards") + "##HeroAllCards", (-1, 0)):
            workspace.open_library()
        self._remember("cards:browse")

    def _history(self, app: AIStudio, service: AgentService, entry: HeroEntry) -> None:
        if entry.state is None:
            imgui.text_wrapped(_T("Your shared journey starts with the first task."))
            return
        if self._memory_key != entry.key and not self._records_pending:
            self._records_pending = True
            def read_records(_context: Context) -> None:
                try:
                    self._memories = tuple(service.role_system.memories_for_role(entry.state.id))
                    self._experiences = tuple(service.role_system.store.list_experience(entry.state.id))
                    self._works = service.role_system.shared_hero_works(entry.state.id)
                    self._memory_key, self._records_error = entry.key, ""
                except (OSError, ValueError) as exc:
                    self._memory_key, self._records_error = entry.key, str(exc)
                    self._memories, self._experiences, self._works = (), (), ()
                    app.push_error_message(str(exc))
                finally:
                    self._records_pending = False
            app.schedule_action(read_records)
        if self._memory_key != entry.key:
            imgui.text_disabled(_T("Loading shared memories…"))
            return
        if self._records_error:
            imgui.text_wrapped(self._records_error)
            return
        if not self._memories and not self._experiences:
            imgui.text_wrapped(_T("Your shared journey starts with the first task."))
        imgui.text_wrapped(_T("Verified experience: %.1f") % entry.state.total_experience)
        working = self._is_working(service, entry)
        for memory in self._memories:
            imgui.push_id(memory.id)
            imgui.text_disabled(_T("Approved memory") if memory.approved else _T("Pending memory"))
            draft, approved = self.memory_drafts.setdefault(memory.id, (memory.content, memory.approved))
            scope = push_text_input()
            changed, value = imgui.input_text_multiline("##HeroMemoryText", draft, (-1, 76), imgui.InputTextFlags.WORD_WRAP)
            scope.pop()
            approved_changed, new_approved = imgui.checkbox(_T("Use this memory in future work"), approved)
            if changed or approved_changed:
                self.memory_drafts[memory.id] = (value, new_approved)
            imgui.begin_disabled(working)
            if CustomWidgets.button(_T("Save memory") + "##Save", (-1, 0)):
                self._save_memory(app, service, entry, memory.id, *self.memory_drafts[memory.id])
            if CustomWidgets.button(_T("Delete memory") + "##Delete", (-1, 0)):
                self._save_memory(app, service, entry, memory.id, "", False, delete=True)
            imgui.end_disabled()
            imgui.pop_id()
            imgui.separator()
        imgui.text(_T("Remember a preference"))
        draft = self._new_memories.get(entry.key, "")
        changed, value = imgui.input_text_multiline("##HeroNewMemory", draft, (-1, 64), imgui.InputTextFlags.WORD_WRAP)
        if changed:
            self._new_memories[entry.key] = value
            draft = value
        imgui.begin_disabled(working or not draft.strip())
        if CustomWidgets.button(_T("Remember this") + "##HeroAddMemory", (-1, 0)):
            self._save_memory(app, service, entry, "", draft, True)
        imgui.end_disabled()
        if self._works:
            imgui.text(_T("Shared works"))
        for work in self._works[:20]:
            imgui.text_wrapped(work.goal)
            for artifact in work.artifacts:
                imgui.text_wrapped(artifact)
            imgui.separator()
        for event in self._experiences[-20:]:
            imgui.text_wrapped(event.summary)

    def _save_memory(self, app: AIStudio, service: AgentService, entry: HeroEntry,
                     memory_id: str, content: str, approved: bool, *, delete: bool = False) -> None:
        if entry.state is None:
            return
        def save(_context: Context) -> None:
            try:
                if self._is_working(service, entry):
                    raise ValueError("Your draft is kept. Save after this hero finishes working.")
                if delete:
                    service.role_system.delete_hero_memory(entry.state.id, memory_id)
                elif memory_id:
                    service.role_system.update_hero_memory(entry.state.id, memory_id, content=content, approved=approved)
                else:
                    if not content.strip() or len(content) > 12000:
                        raise ValueError("Memory text must contain between 1 and 12000 characters")
                    service.role_system.add_hero_memory(entry.state.id, content)
                    self._new_memories.pop(entry.key, None)
                self.memory_drafts.pop(memory_id, None)
                service.refresh_role_prompt(entry.role.id, entry.state.id)
                self.invalidate()
            except (OSError, ValueError) as exc:
                app.push_error_message(_T(str(exc)))
        app.schedule_action(save)
