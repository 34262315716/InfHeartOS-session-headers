"""User categories and points for the prompt optimizer's Writing Reference.

The packaged catalog stays read-only; the user's categories, added points and
edited wording live in the prompt library and are merged on top of it by
``effective_catalog``. This module owns that merged view and the inline forms
that change it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from slimgui import imgui

from .catalog import effective_catalog, load_catalog
from .gallery import item_cover
from .image_slot import ImageSlot, image_asset
from .models import (
    ITEM_ORIGIN_BUILTIN,
    ITEM_ORIGIN_EDITED,
    ITEM_ORIGIN_USER,
    MAX_GROUP_LABEL_CHARS,
    MAX_ITEM_EXAMPLE_CHARS,
    MAX_ITEM_LABEL_CHARS,
    MAX_ITEM_NOTE_CHARS,
    CatalogCategory,
    CatalogItem,
    OptimizationDraft,
    OptimizerCustomization,
    PromptCatalog,
    PromptLibrarySnapshot,
)
from .preset_references import library_assets
from ..gui.app.scale import GLOBAL_SCALE
from ..gui.app.style_scopes import push_text_input
from ..gui.controls import Button
from ..gui.texture import TexturePool
from ...i18n import _T

if TYPE_CHECKING:
    from ..panels.app import AIStudio
    from .preset_page import PresetPage
    from .ui import PromptOptimizerUI


DEFAULT_CATEGORY_ID = "subject"


@dataclass
class PointForm:
    """Point editor state; an empty ``item_id`` adds a user point."""

    mode: str
    category_id: str
    item_id: str = ""
    label: str = ""
    note: str = ""
    example: str = ""
    origin: str = ITEM_ORIGIN_USER
    # Library image replacing the packaged card image; empty keeps the packaged one.
    image_asset_id: str = ""


@dataclass
class CategoryForm:
    """Inline category name editor; an empty ``group_id`` adds a category."""

    mode: str
    group_id: str = ""
    label: str = ""


def display_text(value: str, origin: str) -> str:
    """User wording is shown as typed; packaged wording is translated."""
    return value if origin != ITEM_ORIGIN_BUILTIN else _T(value)


class PointLibrary:
    def __init__(self, owner: "PromptOptimizerUI") -> None:
        self.owner = owner
        self.form: PointForm | None = None
        self.category_form: CategoryForm | None = None
        # mode -> (snapshot the entry was built from, its customization, merged catalog)
        self._catalogs: dict[str, tuple[PromptLibrarySnapshot, OptimizerCustomization | None, PromptCatalog]] = {}
        self._known: tuple[PromptCatalog, frozenset[str]] | None = None
        self.image_slot = ImageSlot("PromptOptPointImage")

    @property
    def presets(self) -> "PresetPage":
        return self.owner.presets

    def read_only(self) -> bool:
        return self.presets.snapshot().read_only

    def catalog(self, mode: str) -> PromptCatalog:
        """The packaged catalog with the user's changes, stable while they are unchanged.

        Callers cache filtered entries on the catalog's identity, so a reload
        that brings the same customization keeps the previous object.
        """
        snapshot = self.presets.snapshot()
        cached = self._catalogs.get(mode)
        if cached is not None and cached[0] is snapshot:
            return cached[2]
        custom = snapshot.customization(mode)
        if cached is not None and cached[1] == custom:
            self._catalogs[mode] = (snapshot, cached[1], cached[2])
            return cached[2]
        catalog = effective_catalog(load_catalog(mode), custom)
        self._catalogs[mode] = (snapshot, custom, catalog)
        return catalog

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def start_new_point(self, mode: str, category_id: str) -> None:
        self.form = PointForm(mode=mode, category_id=category_id or DEFAULT_CATEGORY_ID)
        self.category_form = None

    def start_edit_point(self, mode: str, category: CatalogCategory, item: CatalogItem) -> None:
        # Built-in wording is prefilled as displayed, so an edit keeps the user's language.
        self.form = PointForm(
            mode=mode, category_id=category.id, item_id=item.id,
            label=display_text(item.label, item.origin)[:MAX_ITEM_LABEL_CHARS],
            note=display_text(item.note, item.origin)[:MAX_ITEM_NOTE_CHARS] if item.note else "",
            example=display_text(item.example, item.origin)[:MAX_ITEM_EXAMPLE_CHARS] if item.example else "",
            origin=item.origin,
            image_asset_id=item.image_asset_id,
        )
        self.category_form = None

    def start_new_category(self, mode: str) -> None:
        self.category_form = CategoryForm(mode=mode)
        self.form = None

    def start_rename_category(self, mode: str, category: CatalogCategory) -> None:
        self.category_form = CategoryForm(mode=mode, group_id=category.id, label=category.label)
        self.form = None

    def save_point(self, app: "AIStudio") -> None:
        form = self.form
        if form is None:
            return
        if not form.label.strip():
            app.push_warning_message(_T("Point name is empty"))
            return
        if self.image_slot.importing:
            return
        if form.item_id:
            saved = self.presets._mutate(app, "update_optimizer_item", form.mode, form.item_id,
                                         form.label, form.note, form.example, form.image_asset_id)
        else:
            saved = self.presets._mutate(app, "add_optimizer_item", form.mode, form.category_id,
                                         form.label, form.note, form.example, form.image_asset_id)
        if saved:
            self.form = None
            app.push_success_message(_T("Point saved"))

    def save_category(self, app: "AIStudio") -> None:
        form = self.category_form
        if form is None:
            return
        if not form.label.strip():
            app.push_warning_message(_T("Category name is empty"))
            return
        if form.group_id:
            saved = self.presets._mutate(app, "rename_optimizer_group", form.mode, form.group_id, form.label)
        else:
            saved = self.presets._mutate(app, "add_optimizer_group", form.mode, form.label)
        if saved:
            self.category_form = None

    def request_delete_category(self, mode: str, category: CatalogCategory) -> None:
        self.presets.request_delete("point_group", f"{mode}:{category.id}", category.label)

    def confirm(self, app: "AIStudio", kind: str, target: str) -> None:
        """Run a confirmed point dialog action; ``target`` is ``mode:id``."""
        mode, _, ident = target.partition(":")
        if kind == "point_group":
            if self.presets._mutate(app, "delete_optimizer_group", mode, ident):
                if self.owner.active_category_id == ident:
                    self.owner.active_category_id = ""
                self.category_form = None
                if self.form is not None and self.form.category_id == ident:
                    self.form = None
        elif kind == "point":
            if self.presets._mutate(app, "delete_optimizer_item", mode, ident):
                self._drop_selection(ident)
                if self.form is not None and self.form.item_id == ident:
                    self.form = None
        elif kind == "point_reset":
            if self.presets._mutate(app, "reset_optimizer_item", mode, ident) \
                    and self.form is not None and self.form.item_id == ident:
                self.form = None

    def prune_selection(self, draft: OptimizationDraft, catalog: PromptCatalog) -> None:
        """Forget selected points the catalog no longer has (a deleted point or category)."""
        if self._known is None or self._known[0] is not catalog:
            self._known = (catalog, catalog.item_ids())
        known = self._known[1]
        if draft.selected and not draft.selected <= known:
            draft.selected &= known

    def _drop_selection(self, item_id: str) -> None:
        draft = self.owner._current_draft()
        if draft is not None:
            draft.selected.discard(item_id)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def draw_category_form(self, app: "AIStudio") -> None:
        form = self.category_form
        if form is None:
            return
        owner = self.owner
        gap = imgui.get_style().item_spacing[0]
        height = imgui.get_frame_height()
        button_w = 96.0 * GLOBAL_SCALE
        width = imgui.get_content_region_avail()[0]
        owner._muted_text(_T("Rename Category") if form.group_id else _T("New Category"))
        input_scope = push_text_input()
        imgui.set_next_item_width(max(1.0, width - (button_w + gap) * 2.0))
        submitted, form.label = imgui.input_text_with_hint(
            "##PromptOptCategoryName", _T("Category name"), form.label,
            imgui.InputTextFlags.ENTER_RETURNS_TRUE,
        )
        input_scope.pop()
        form.label = form.label[:MAX_GROUP_LABEL_CHARS]
        imgui.same_line(0.0, gap)
        if Button(self.presets._primary_style(), "##PromptOptCategorySave").size(button_w, height).render(
            _T("Save")
        ) or submitted:
            self.save_category(app)
        imgui.same_line(0.0, gap)
        if Button(owner._gallery_style(), "##PromptOptCategoryCancel").size(button_w, height).sound(
            "close"
        ).render(_T("Cancel")):
            self.category_form = None
        imgui.spacing()

    def draw_point_form(self, app: "AIStudio", catalog: PromptCatalog) -> None:
        """Inline point editor drawn in place of the gallery grid."""
        form = self.form
        if form is None:
            return
        owner = self.owner
        read_only = self.read_only()
        gap = imgui.get_style().item_spacing[0]
        spacing_y = imgui.get_style().item_spacing[1]
        height = imgui.get_frame_height()
        line_h = imgui.get_text_line_height()
        owner._muted_text(_T("Edit Point") if form.item_id else _T("New Point"))
        # The preview image sits left of the name and note rows.
        slot_size = height * 2.0 + spacing_y
        cover, _aspect = item_cover(form.mode, form.category_id, form.item_id)

        def set_image(asset_id: str) -> None:
            if self.form is form:
                form.image_asset_id = asset_id

        self.image_slot.draw(app, slot_size, image_asset(form.image_asset_id, library_assets()),
                             TexturePool.get_tex_id(cover), not read_only, set_image)
        imgui.same_line(0.0, gap)
        imgui.begin_group()
        width = imgui.get_content_region_avail()[0]
        categories = [(category.id, display_text(category.label, category.origin))
                      for category in catalog.categories]
        input_scope = push_text_input()
        imgui.begin_disabled(read_only)
        # A point's category is chosen when it is added; edits keep it in place.
        choose_category = not form.item_id
        category_w = min(width * 0.4, 220.0 * GLOBAL_SCALE) if choose_category else 0.0
        imgui.set_next_item_width(max(1.0, width - (category_w + gap if choose_category else 0.0)))
        _, form.label = imgui.input_text_with_hint("##PromptOptPointName", _T("Point name"), form.label)
        form.label = form.label[:MAX_ITEM_LABEL_CHARS]
        if choose_category:
            imgui.same_line(0.0, gap)
            imgui.set_next_item_width(category_w)
            current = next((label for ident, label in categories if ident == form.category_id), "")
            if imgui.begin_combo("##PromptOptPointCategory", current):
                for category_id, label in categories:
                    if imgui.selectable(f"{label}##{category_id}", category_id == form.category_id)[0]:
                        form.category_id = category_id
                imgui.end_combo()
        imgui.set_next_item_width(width)
        _, form.note = imgui.input_text_with_hint(
            "##PromptOptPointNote", _T("Note: what this point asks the optimizer to do"), form.note,
        )
        form.note = form.note[:MAX_ITEM_NOTE_CHARS]
        imgui.end_group()
        footer_h = height + spacing_y
        example_h = max(line_h * 4.0, imgui.get_content_region_avail()[1] - footer_h)
        changed, value = imgui.input_text_multiline(
            "##PromptOptPointExample", form.example, (-1.0, example_h), imgui.InputTextFlags.WORD_WRAP,
        )
        if changed:
            form.example = value[:MAX_ITEM_EXAMPLE_CHARS]
        if not form.example:
            owner._draw_input_hint(_T("Wording example added to the prompt"))
        imgui.end_disabled()
        input_scope.pop()
        self._draw_point_footer(app, form, read_only)

    def _draw_point_footer(self, app: "AIStudio", form: PointForm, read_only: bool) -> None:
        owner = self.owner
        gap = imgui.get_style().item_spacing[0]
        height = imgui.get_frame_height()
        extra = ""
        if form.item_id and form.origin == ITEM_ORIGIN_EDITED:
            extra = _T("Reset to Default")
        elif form.item_id and form.origin == ITEM_ORIGIN_USER:
            extra = _T("Delete")
        count = 3 if extra else 2
        button_w = max(1.0, (imgui.get_content_region_avail()[0] - gap * (count - 1)) / count)
        imgui.begin_disabled(read_only or self.image_slot.importing or not form.label.strip())
        if Button(self.presets._primary_style(), "##PromptOptPointSave").size(button_w, height).render(
            _T("Save")
        ):
            self.save_point(app)
        imgui.end_disabled()
        imgui.same_line(0.0, gap)
        if Button(owner._gallery_style(), "##PromptOptPointCancel").size(button_w, height).sound(
            "close"
        ).render(_T("Cancel")):
            self.form = None
        if not extra:
            return
        imgui.same_line(0.0, gap)
        imgui.begin_disabled(read_only)
        if Button(owner._gallery_style(), "##PromptOptPointExtra").size(button_w, height).render(extra):
            kind = "point_reset" if form.origin == ITEM_ORIGIN_EDITED else "point"
            self.presets.request_delete(kind, f"{form.mode}:{form.item_id}", form.label)
        imgui.end_disabled()
