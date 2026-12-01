"""Preset Prompts section of the prompt optimizer window.

A user snippet library grouped as Characters / Scenes / Props plus custom
groups. Inserting a preset appends its text to the current prompt locally;
no model call is involved. The same module owns the per-mode custom
optimization rules editor shown in the optimizer's editor column.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from slimgui import imgui

from .models import (
    BUILTIN_PRESET_GROUPS,
    MAX_CUSTOM_RULES_CHARS,
    MAX_GROUP_LABEL_CHARS,
    MAX_PRESET_TEXT_CHARS,
    MAX_PRESET_REFERENCES,
    MAX_PRESET_TITLE_CHARS,
    PRESET_MARKER_RE,
    OptimizationDraft,
    PresetReference,
    PromptLibrarySnapshot,
    PromptPreset,
    compose_preset_insert,
    fill_reference_placeholders,
    inserted_range,
    placeholder_prompt_references,
    preset_reference_marker,
    remap_preset_markers,
    remove_reference_markers,
    strip_preset_markers,
)
from .image_slot import ImageSlot, image_asset
from .preset_editor import PresetTokenEditor, draw_cover_image, draw_reference_tiles, reference_tile_size
from .preset_references import (
    accepts_payload,
    import_payload,
    library_assets,
    library_payload,
    reference_texture,
)
from .store import PromptLibraryStore
from ..gui.app.scale import GLOBAL_SCALE
from ..gui.app.style_scopes import push_scrollbar, push_text_input
from ..gui.app.themes import Theme, get_theme, state
from ..gui.asset_drag import current_asset_payload, get_asset_drag
from ..gui.asset_drag_payload import AssetDragPayload, bundle_asset_payloads
from ..gui.controls import (
    Button,
    IconButton,
    IconButtonStyle,
    TextButtonStyle,
    icon_button_style,
    text_button_style,
)
from ..gui.dialog import DialogAction, ModalDialog
from ..gui.material_symbols import material_icon
from ..gui.paint import draw_ellipsized_text, draw_smooth_rect, draw_smooth_rect_filled
from ..gui.texture import TexturePool
from ..gui.reference_drop_targets import (
    drop_reference_asset,
    freeze_reference_destination,
    reference_payload,
    reference_token,
)
from ..gui.tooltip import draw_item_tooltip
from ..gui.widgets import mouse_hovering_rect
from ...i18n import _T
from ...logger import logger

if TYPE_CHECKING:
    from ..assets.models import ManagedAsset
    from ..core.asset_list import SequentialAssetLike
    from ..panels.app import AIStudio
    from .ui import PromptOptimizerUI


ALL_GROUPS = ""
UNGROUPED_LABEL = "Ungrouped"
DELETE_POPUP_ID = "##PromptOptPresetConfirm"

_RELOAD_INTERVAL = 1.0
_CARD_MIN_WIDTH = 300.0
_CARD_GAP = 12.0
_CARD_PADDING = 14.0
_CARD_INNER_GAP = 6.0
_PREVIEW_SCAN_CHARS = 400
_MODE_LABELS = {"image": "Image", "video": "Video", "model": "Model"}
# Reference kinds whose preview can stand for a preset on its card.
_COVER_KINDS = frozenset({"image", "video", "model"})
# Confirmation dialogs owned by the Writing Reference point editor.
_POINT_KINDS = frozenset({"point_group", "point", "point_reset"})


@dataclass
class PresetForm:
    """Inline editor state; an empty ``preset_id`` creates a new preset."""

    preset_id: str = ""
    group_id: str = ""
    title: str = ""
    text: str = ""
    references: list[PresetReference] = field(default_factory=list)
    # Card preview image; empty shows the first visual reference.
    cover_asset_id: str = ""
    # A dropped reference is being imported into the asset library.
    importing: bool = False

    def has_content(self) -> bool:
        return bool(self.text.strip() or self.references)


@dataclass
class GroupForm:
    """Inline group name editor; an empty ``group_id`` adds a group."""

    group_id: str = ""
    label: str = ""


@dataclass(frozen=True)
class PendingDelete:
    """Target of the open confirmation dialog.

    ``kind`` is preset, group or rules, or one of the point editor's
    point_group, point and point_reset, whose ``target`` is ``mode:id``.
    """

    kind: str
    target: str
    label: str


def preview_lines(text: str, width: float, measure: Callable[[str], float]) -> tuple[str, str]:
    """Split ``text`` into a fitting first line and the (ellipsized later) remainder."""
    flat = " ".join(text[:_PREVIEW_SCAN_CHARS].split())
    if not flat or width <= 0.0 or measure(flat) <= width:
        return flat, ""
    low, high = 1, len(flat)
    while low < high:
        middle = (low + high + 1) // 2
        if measure(flat[:middle]) <= width:
            low = middle
        else:
            high = middle - 1
    split = low
    space = flat.rfind(" ", 0, split + 1)
    # Break Latin text at a word boundary; CJK text breaks at any character.
    if space > split * 0.6 and flat[split:split + 1] not in ("", " "):
        split = space
    return flat[:split].rstrip(), flat[split:].lstrip()


class TextMeasure:
    """Width of a string in the current font."""

    def __call__(self, text: str) -> float:
        return imgui.calc_text_size(text)[0]


class PresetPage:
    def __init__(self, owner: "PromptOptimizerUI") -> None:
        self.owner = owner
        self.group = ALL_GROUPS
        self.search = ""
        self.form: PresetForm | None = None
        self.group_form: GroupForm | None = None
        self.rules_expanded = False
        self.rules_edit: dict[str, str] = {}
        self.dialog = ModalDialog(DELETE_POPUP_ID, "##PromptOptPresetConfirmHeader")
        self._pending: PendingDelete | None = None
        self._open_requested = False
        self._snapshot: PromptLibrarySnapshot | None = None
        self._loaded_at = 0.0
        self._load_error = ""
        self._preview_cache: dict[tuple[str, str, int, int], tuple[str, str]] = {}
        self._measure = TextMeasure()
        self._icon_theme: Theme | None = None
        self._icon_styles: tuple[IconButtonStyle, IconButtonStyle] | None = None
        self._primary_theme: Theme | None = None
        self._primary_cache: TextButtonStyle | None = None
        self._editor = PresetTokenEditor()
        self._cover_slot = ImageSlot("PromptOptPresetCover")

    # ------------------------------------------------------------------
    # Library access
    # ------------------------------------------------------------------

    @property
    def library(self) -> PromptLibraryStore:
        return self.owner.service.library

    def snapshot(self, *, force: bool = False) -> PromptLibrarySnapshot:
        now = time.monotonic()
        if force or self._snapshot is None or now - self._loaded_at >= _RELOAD_INTERVAL:
            self._loaded_at = now
            try:
                self._snapshot = self.library.load(force=force)
                self._load_error = ""
            except Exception as exc:
                logger.warning("Prompt library load failed: %s", exc)
                self._load_error = str(exc)
                if self._snapshot is None:
                    self._snapshot = PromptLibrarySnapshot()
        return self._snapshot

    def saved_rules(self, mode: str) -> str:
        return self.snapshot().rules_for(mode)

    def _mutate(
        self, app: "AIStudio", action: str,
        *args: str | int | tuple[str, ...] | tuple[PresetReference, ...],
    ) -> bool:
        """Run one store mutation by name and refresh the cached snapshot."""
        store = self.library
        operations = {
            "add_preset": store.add_preset,
            "update_preset": store.update_preset,
            "delete_preset": store.delete_preset,
            "move_preset": store.move_preset,
            "add_group": store.add_group,
            "rename_group": store.rename_group,
            "delete_group": store.delete_group,
            "set_rules": store.set_rules,
            "reset_rules": store.reset_rules,
            "add_optimizer_group": store.add_optimizer_group,
            "rename_optimizer_group": store.rename_optimizer_group,
            "delete_optimizer_group": store.delete_optimizer_group,
            "add_optimizer_item": store.add_optimizer_item,
            "update_optimizer_item": store.update_optimizer_item,
            "reset_optimizer_item": store.reset_optimizer_item,
            "delete_optimizer_item": store.delete_optimizer_item,
        }
        try:
            result = operations[action](*args)
        except Exception as exc:
            logger.warning("Prompt library %s failed: %s", action, exc)
            app.push_error_message(_T(str(exc)) or _T("Prompt library update failed"))
            self.snapshot(force=True)
            return False
        self.snapshot(force=True)
        if action == "add_group":
            self.group = result.id
        elif action == "add_optimizer_group":
            self.owner.active_category_id = result.id
        return True

    def group_label(self, group_id: str) -> str:
        for builtin_id, label in BUILTIN_PRESET_GROUPS:
            if builtin_id == group_id:
                return _T(label)
        for group in self.snapshot().groups:
            if group.id == group_id:
                return group.label
        return _T(UNGROUPED_LABEL)

    def _group_choices(self, snapshot: PromptLibrarySnapshot) -> list[tuple[str, str]]:
        return [(group_id, _T(label)) for group_id, label in BUILTIN_PRESET_GROUPS] + [
            (group.id, group.label) for group in snapshot.groups
        ]

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def insert(self, app: "AIStudio", draft: OptimizationDraft, preset: PromptPreset) -> None:
        owner = self.owner
        if not owner._sync_source(app, draft):
            app.push_warning_message(_T("The target changed. Use Current Target to continue here."))
            return
        references = preset.references
        if not references:
            self._insert_text(app, draft, preset.text)
            return
        external = owner._external_targets.get((draft.mode, draft.model_name)) is not None
        widget = None if external else app.client_wrapper.get_prompt_asset_widget()
        if widget is None:
            app.push_warning_message(_T("This prompt takes no references; only the text was inserted"))
            self._insert_text(app, draft, strip_preset_markers(preset.text))
            return
        assets = library_assets()
        order: list[str] = []
        payloads: list[AssetDragPayload] = []
        for reference in references:
            asset = assets.get(reference.asset_id)
            if asset is None or asset.hidden or reference.asset_id in order:
                continue
            try:
                payloads.append(library_payload(asset))
            except Exception as exc:
                logger.warning("Preset reference %s unavailable: %s", reference.asset_id, exc)
                continue
            order.append(reference.asset_id)
        if len(order) < len({reference.asset_id for reference in references}):
            app.push_warning_message(_T("Some preset references are no longer in the asset library"))
        if not payloads:
            self._insert_text(app, draft, remap_preset_markers(preset.text, references, {}))
            return

        def on_added(added: "SequentialAssetLike | tuple[SequentialAssetLike, ...]") -> None:
            items = added if isinstance(added, tuple) else (added,)
            token_by_asset = {asset_id: reference_token(item) for asset_id, item in zip(order, items)}
            self._insert_text(app, draft, self._resolved_text(preset, token_by_asset))

        target_valid = freeze_reference_destination(app, widget)

        def valid() -> bool:
            return target_valid() and owner._target_is_current(app, draft)

        payload = payloads[0] if len(payloads) == 1 else bundle_asset_payloads(payloads)
        if not drop_reference_asset(app, widget, payload, mode="reference",
                                    on_added=on_added, valid=valid):
            app.push_error_message(_T("Some assets are incompatible or the reference limit is reached"))
            self._insert_text(app, draft, strip_preset_markers(preset.text))

    @staticmethod
    def _resolved_text(preset: PromptPreset, token_by_asset: dict[str, str]) -> str:
        """Preset text with destination tokens; references the text never marks are appended."""
        references = preset.references
        tokens = {index: token_by_asset[reference.asset_id]
                  for index, reference in enumerate(references) if reference.asset_id in token_by_asset}
        text = remap_preset_markers(preset.text, references, tokens)
        unmarked: list[str] = []
        for index, token in tokens.items():
            if preset_reference_marker(references, index) not in preset.text and token not in unmarked:
                unmarked.append(token)
        return " ".join(part for part in (text, " ".join(unmarked)) if part)

    def _insert_text(self, app: "AIStudio", draft: OptimizationDraft, text: str) -> None:
        owner = self.owner
        if not owner._sync_source(app, draft):
            app.push_warning_message(_T("The target changed. Use Current Target to continue here."))
            return
        value = compose_preset_insert(draft.source_prompt, text)
        if value == draft.source_prompt:
            app.push_warning_message(_T("This preset is empty"))
            return
        owner._apply_text(app, draft, value, replace_current=True, message=_T("Preset inserted"))

    def start_new(self) -> None:
        group_id = self.group if self.group != ALL_GROUPS else ""
        self.form = PresetForm(group_id=group_id)
        self.group_form = None

    def start_from_prompt(self, app: "AIStudio", draft: OptimizationDraft) -> None:
        self.owner._sync_source(app, draft)
        text = draft.source_prompt.strip()
        if not text:
            app.push_warning_message(_T("The current prompt is empty"))
            return
        group_id = self.group if self.group != ALL_GROUPS else ""
        form = PresetForm(group_id=group_id, text=text[:MAX_PRESET_TEXT_CHARS])
        self.form = form
        self.group_form = None
        self.adopt_prompt_references(app, draft, form, 0, len(form.text))

    def start_edit(self, preset: PromptPreset) -> None:
        self.form = PresetForm(preset.id, preset.group_id, preset.title, preset.text,
                               list(preset.references), cover_asset_id=preset.cover_asset_id)
        self.group_form = None

    def save_form(self, app: "AIStudio") -> None:
        form = self.form
        if form is None or form.importing or self._cover_slot.importing:
            return
        if not form.has_content():
            app.push_warning_message(_T("Preset text is empty"))
            return
        references = tuple(form.references)
        if form.preset_id:
            saved = self._mutate(app, "update_preset", form.preset_id, form.group_id,
                                 form.title, form.text, references, form.cover_asset_id)
        else:
            saved = self._mutate(app, "add_preset", form.group_id, form.title, form.text, references,
                                 form.cover_asset_id)
        if saved:
            self.form = None
            app.push_success_message(_T("Preset saved"))

    def drop_references(self, app: "AIStudio", payload: AssetDragPayload) -> bool:
        """Import a drag into the asset library as needed and add it to the open form."""
        form = self.form
        if form is None or form.importing:
            return False
        form.importing = True

        def done(references: list[PresetReference], error: Exception | None) -> None:
            form.importing = False
            if self.form is not form:
                return
            if error is not None:
                app.push_error_message(_T("Could not add the reference: {error}").format(error=str(error)))
            self.add_references(app, form, references)

        started = import_payload(app, payload, done)
        if not started:
            form.importing = False
        return started

    @staticmethod
    def add_references(app: "AIStudio", form: PresetForm, references: list[PresetReference]) -> None:
        """Append new references and their markers; existing assets are not duplicated."""
        known = {reference.asset_id for reference in form.references}
        for reference in references:
            if reference.asset_id in known:
                continue
            if len(form.references) >= MAX_PRESET_REFERENCES:
                app.push_warning_message(_T("A preset holds at most {count} references").format(
                    count=MAX_PRESET_REFERENCES))
                break
            form.references.append(reference)
            known.add(reference.asset_id)
            marker = preset_reference_marker(form.references, len(form.references) - 1)
            separator = " " if form.text and not form.text[-1].isspace() else ""
            if len(form.text) + len(separator) + len(marker) <= MAX_PRESET_TEXT_CHARS:
                form.text = f"{form.text}{separator}{marker}"

    def adopt_prompt_references(
        self, app: "AIStudio", draft: OptimizationDraft, form: PresetForm, start: int, end: int,
    ) -> None:
        """Turn generation prompt reference tokens in ``form.text[start:end]`` into preset references.

        Tokens become placeholders while their assets are imported into the
        library, then resolve to preset markers; tokens with no importable
        reference in the current generation prompt are dropped.
        """
        segment = form.text[start:end]
        found = {match.group(0) for match in PRESET_MARKER_RE.finditer(segment)}
        if not found or form.importing:
            return
        external = self.owner._external_targets.get((draft.mode, draft.model_name)) is not None
        widget = None if external else app.client_wrapper.get_prompt_asset_widget()
        pending: dict[str, int] = {}
        payloads: list[AssetDragPayload] = []
        for index, asset in enumerate(widget.value if widget is not None else ()):
            token = reference_token(asset)
            if token not in found or token in pending:
                continue
            payload = reference_payload(widget, asset, index)
            if not accepts_payload(payload):
                continue
            pending[token] = len(payloads)
            payloads.append(payload)
        if len(pending) < len(found):
            app.push_warning_message(_T("Some prompt references cannot be kept in a preset"))
        form.text = form.text[:start] + placeholder_prompt_references(segment, pending) + form.text[end:]
        if not payloads:
            return
        form.importing = True

        def done(references: list[PresetReference], error: Exception | None) -> None:
            form.importing = False
            current = self.form is form
            if error is not None and current:
                app.push_error_message(_T("Could not add the reference: {error}").format(error=str(error)))
            markers: dict[int, str] = {}
            if len(references) == len(payloads):
                for index, reference in enumerate(references):
                    marker = self._reference_marker(form, reference)
                    if marker:
                        markers[index] = marker
                if len(markers) < len(references) and current:
                    app.push_warning_message(_T("A preset holds at most {count} references").format(
                        count=MAX_PRESET_REFERENCES))
            elif current:
                self.add_references(app, form, references)
            form.text = fill_reference_placeholders(form.text, markers)[:MAX_PRESET_TEXT_CHARS]

        payload = payloads[0] if len(payloads) == 1 else bundle_asset_payloads(payloads)
        if not import_payload(app, payload, done):
            form.importing = False
            form.text = fill_reference_placeholders(form.text, {})

    @staticmethod
    def _reference_marker(form: PresetForm, reference: PresetReference) -> str:
        """Marker of ``reference`` in ``form``, appended when new; empty when the form is full."""
        for index, existing in enumerate(form.references):
            if existing.asset_id == reference.asset_id:
                return preset_reference_marker(form.references, index)
        if len(form.references) >= MAX_PRESET_REFERENCES:
            return ""
        form.references.append(reference)
        return preset_reference_marker(form.references, len(form.references) - 1)

    @staticmethod
    def remove_reference(form: PresetForm, index: int) -> None:
        if 0 <= index < len(form.references):
            form.text = remove_reference_markers(form.text, form.references, index)
            del form.references[index]

    def save_group_form(self, app: "AIStudio") -> None:
        form = self.group_form
        if form is None:
            return
        if not form.label.strip():
            app.push_warning_message(_T("Group name is empty"))
            return
        if form.group_id:
            saved = self._mutate(app, "rename_group", form.group_id, form.label)
        else:
            saved = self._mutate(app, "add_group", form.label)
        if saved:
            self.group_form = None

    def request_delete(self, kind: str, target: str, label: str) -> None:
        # Opened from draw_dialog so the popup id resolves in the window that begins it;
        # these buttons sit inside child windows with a different id stack.
        self._pending = PendingDelete(kind, target, label)
        self._open_requested = True

    def _confirm_delete(self, app: "AIStudio", pending: PendingDelete) -> None:
        if pending.kind in _POINT_KINDS:
            self.owner.points.confirm(app, pending.kind, pending.target)
        elif pending.kind == "preset":
            if self._mutate(app, "delete_preset", pending.target) and self.form is not None \
                    and self.form.preset_id == pending.target:
                self.form = None
        elif pending.kind == "group":
            if self._mutate(app, "delete_group", pending.target):
                if self.group == pending.target:
                    self.group = ALL_GROUPS
                self.group_form = None
        elif pending.kind == "rules":
            if self._mutate(app, "reset_rules", pending.target):
                self.rules_edit.pop(pending.target, None)

    # ------------------------------------------------------------------
    # Shared styles
    # ------------------------------------------------------------------

    def _primary_style(self) -> TextButtonStyle:
        theme = get_theme()
        if self._primary_theme is not theme or self._primary_cache is None:
            self._primary_theme = theme
            primary = theme.controls.buttons.primary
            self._primary_cache = text_button_style(primary.fill, primary.label,
                                                    rounding=theme.radius.control_inner)
        return self._primary_cache

    def _icon_style(self, danger: bool = False) -> IconButtonStyle:
        theme = get_theme()
        if self._icon_theme is not theme or self._icon_styles is None:
            self._icon_theme = theme
            fill = state(theme.palette.surface_hovered, disabled=theme.palette.surface)
            rounding = theme.radius.control_inner
            self._icon_styles = (
                icon_button_style(fill, state(theme.palette.text, disabled=theme.palette.text_disabled),
                                  rounding=rounding),
                icon_button_style(fill, state(theme.palette.danger, disabled=theme.palette.text_disabled),
                                  rounding=rounding),
            )
        return self._icon_styles[int(danger)]

    # ------------------------------------------------------------------
    # Page drawing
    # ------------------------------------------------------------------

    def draw(self, app: "AIStudio", draft: OptimizationDraft) -> None:
        snapshot = self.snapshot()
        theme = get_theme()
        if self.group not in (ALL_GROUPS, "") and self.group not in snapshot.group_ids():
            self.group = ALL_GROUPS
        if self._load_error:
            self.owner._wrapped_colored_text(_T(self._load_error), theme.palette.danger)
        elif snapshot.read_only:
            self.owner._wrapped_colored_text(
                _T("The preset library was saved by a newer version and is read-only."),
                theme.palette.warning,
            )
        self._draw_toolbar(app, draft)
        self._draw_group_chips(snapshot)
        if self.group_form is not None:
            self._draw_group_form(app)
        if self.form is not None:
            self._draw_preset_form(app, draft, snapshot)
            return
        presets = snapshot.filtered_presets(self.group, self.search)
        self.owner._muted_text(_T("{count} presets").format(count=len(presets)))
        scrollbar_scope = push_scrollbar(theme.palette.bg_base)
        if imgui.begin_child("##PromptOptPresetGrid", (0.0, 0.0)):
            if not presets:
                self.owner._wrapped_colored_text(
                    _T("No presets yet. Create one or save the current prompt as a preset.")
                    if not snapshot.presets else _T("No presets match this filter."),
                    theme.palette.text_disabled,
                )
            else:
                self._draw_cards(app, draft, presets, snapshot.read_only)
        imgui.end_child()
        scrollbar_scope.pop()

    def _draw_toolbar(self, app: "AIStudio", draft: OptimizationDraft) -> None:
        owner = self.owner
        width = imgui.get_content_region_avail()[0]
        gap = imgui.get_style().item_spacing[0]
        height = imgui.get_frame_height()
        pad = 14.0 * GLOBAL_SCALE
        new_label = "+ " + _T("New Preset")
        save_label = _T("Save Current Prompt as Preset")
        new_w = imgui.calc_text_size(new_label)[0] + pad * 2.0
        save_w = imgui.calc_text_size(save_label)[0] + pad * 2.0
        buttons_w = new_w + gap + save_w
        if buttons_w > width:
            new_w = save_w = max(1.0, (width - gap) * 0.5)
            buttons_w = width
        read_only = self.snapshot().read_only
        imgui.begin_disabled(read_only)
        if Button(self._primary_style(), "##PromptOptPresetNew").size(new_w, height).sound(
            "click"
        ).render(new_label):
            self.start_new()
        imgui.same_line(0.0, gap)
        if Button(owner._gallery_style(), "##PromptOptPresetFromPrompt").size(save_w, height).render(
            save_label
        ):
            self.start_from_prompt(app, draft)
        imgui.end_disabled()
        inline = width - buttons_w - gap >= 200.0 * GLOBAL_SCALE
        if inline:
            imgui.same_line(0.0, gap)
        input_scope = push_text_input()
        imgui.set_next_item_width(max(1.0, width - buttons_w - gap) if inline else -1.0)
        _, self.search = imgui.input_text_with_hint(
            "##PromptOptPresetSearch", _T("Search presets"), self.search,
        )
        input_scope.pop()

    def _draw_group_chips(self, snapshot: PromptLibrarySnapshot) -> None:
        owner = self.owner
        width = imgui.get_content_region_avail()[0]
        row_x = imgui.get_cursor_pos_x()
        gap = imgui.get_style().item_spacing[0]
        height = imgui.get_frame_height()
        pad = 12.0 * GLOBAL_SCALE
        chips = [(ALL_GROUPS, _T("All"))] + self._group_choices(snapshot)
        add_label = "+ " + _T("Group")
        used = 0.0
        for index, (group_id, label) in enumerate(chips):
            chip_w = min(width, imgui.calc_text_size(label)[0] + pad * 2.0)
            if used and used + gap + chip_w <= width:
                imgui.same_line(0.0, gap)
                used += gap + chip_w
            else:
                used = chip_w
            selected = self.group == group_id
            if Button(owner._gallery_style(selected, navigation=True),
                      f"##PromptOptPresetGroup_{index}").size(chip_w, height).sound(
                "tab_switch"
            ).render(label):
                self.group = group_id
        chip_w = min(width, imgui.calc_text_size(add_label)[0] + pad * 2.0)
        if used and used + gap + chip_w <= width:
            imgui.same_line(0.0, gap)
            used += gap + chip_w
        else:
            used = chip_w
        imgui.begin_disabled(snapshot.read_only)
        if Button(owner._gallery_style(), "##PromptOptPresetAddGroup").size(chip_w, height).render(
            add_label
        ):
            self.group_form = GroupForm()
            self.form = None
        imgui.end_disabled()
        custom = next((group for group in snapshot.groups if group.id == self.group), None)
        if custom is None or snapshot.read_only:
            return
        rename, delete = draw_row_actions(
            owner._gallery_style(), "##PromptOptPresetRenameGroup", "##PromptOptPresetDeleteGroup",
            _T("Rename Group"), _T("Delete Group"), row_x, width, used,
        )
        if rename:
            self.group_form = GroupForm(custom.id, custom.label)
            self.form = None
        if delete:
            self.request_delete("group", custom.id, custom.label)

    def _draw_group_form(self, app: "AIStudio") -> None:
        form = self.group_form
        assert form is not None
        owner = self.owner
        gap = imgui.get_style().item_spacing[0]
        height = imgui.get_frame_height()
        button_w = 96.0 * GLOBAL_SCALE
        width = imgui.get_content_region_avail()[0]
        owner._muted_text(_T("Rename Group") if form.group_id else _T("New Group"))
        input_scope = push_text_input()
        imgui.set_next_item_width(max(1.0, width - (button_w + gap) * 2.0))
        submitted, form.label = imgui.input_text_with_hint(
            "##PromptOptPresetGroupName", _T("Group name"), form.label,
            imgui.InputTextFlags.ENTER_RETURNS_TRUE,
        )
        input_scope.pop()
        form.label = form.label[:MAX_GROUP_LABEL_CHARS]
        imgui.same_line(0.0, gap)
        if Button(self._primary_style(), "##PromptOptPresetGroupSave").size(button_w, height).render(
            _T("Save")
        ) or submitted:
            self.save_group_form(app)
        imgui.same_line(0.0, gap)
        if Button(owner._gallery_style(), "##PromptOptPresetGroupCancel").size(button_w, height).sound(
            "close"
        ).render(_T("Cancel")):
            self.group_form = None
        imgui.spacing()

    def _draw_preset_form(
        self, app: "AIStudio", draft: OptimizationDraft, snapshot: PromptLibrarySnapshot,
    ) -> None:
        form = self.form
        assert form is not None
        owner = self.owner
        read_only = snapshot.read_only
        gap = imgui.get_style().item_spacing[0]
        height = imgui.get_frame_height()
        line_h = imgui.get_text_line_height()
        imgui.spacing()
        owner._muted_text(_T("Edit Preset") if form.preset_id else _T("New Preset"))
        spacing_y = imgui.get_style().item_spacing[1]
        assets = library_assets()
        # The card preview sits left of the title and group rows.
        fallback = preset_cover("", form.references, assets)

        def set_cover(asset_id: str) -> None:
            if self.form is form:
                form.cover_asset_id = asset_id

        self._cover_slot.draw(
            app, height * 2.0 + spacing_y, image_asset(form.cover_asset_id, assets),
            reference_texture(fallback) if fallback is not None else TexturePool.get_tex_id("media/new"),
            not read_only, set_cover,
        )
        imgui.same_line(0.0, gap)
        imgui.begin_group()
        width = imgui.get_content_region_avail()[0]
        input_scope = push_text_input()
        imgui.set_next_item_width(width)
        _, form.title = imgui.input_text_with_hint(
            "##PromptOptPresetTitle", _T("Title (optional)"), form.title,
        )
        form.title = form.title[:MAX_PRESET_TITLE_CHARS]
        imgui.set_next_item_width(width)
        current = self.group_label(form.group_id) if form.group_id else _T(UNGROUPED_LABEL)
        if imgui.begin_combo("##PromptOptPresetGroupPick", current):
            for group_id, label in [("", _T(UNGROUPED_LABEL))] + self._group_choices(snapshot):
                if imgui.selectable(f"{label}##{group_id}", group_id == form.group_id)[0]:
                    form.group_id = group_id
            imgui.end_combo()
        imgui.end_group()
        tiles_h = self._reference_tiles_height(form, imgui.get_content_region_avail()[0])
        footer_h = height + spacing_y
        text_h = max(line_h * 6.0, imgui.get_content_region_avail()[1] - footer_h - tiles_h)

        def register_drop(pmin: tuple[float, float], pmax: tuple[float, float]) -> None:
            self._register_drop_target(app, form, read_only, pmin, pmax)

        frame = self._editor.draw(
            app, "##PromptOptPresetText", form.text, form.references, assets, text_h, read_only,
            _T("Preset text inserted into the prompt"), register_drop,
        )
        input_scope.pop()
        if frame.text is not None and not read_only:
            previous = form.text
            form.text = frame.text[:MAX_PRESET_TEXT_CHARS]
            if frame.pasted:
                start, end = inserted_range(previous, form.text)
                if PRESET_MARKER_RE.search(form.text, start, end):
                    self.adopt_prompt_references(app, draft, form, start, end)
        self._draw_reference_tiles(app, form, assets, read_only)
        button_w = max(1.0, (imgui.get_content_region_avail()[0] - gap) * 0.5)
        imgui.begin_disabled(read_only or form.importing or self._cover_slot.importing
                             or not form.has_content())
        if Button(self._primary_style(), "##PromptOptPresetSave").size(button_w, height).render(
            _T("Save")
        ):
            self.save_form(app)
        imgui.end_disabled()
        imgui.same_line(0.0, gap)
        if Button(owner._gallery_style(), "##PromptOptPresetCancel").size(button_w, height).sound(
            "close"
        ).render(_T("Cancel")):
            self.form = None

    def _register_drop_target(
        self, app: "AIStudio", form: PresetForm, read_only: bool,
        pmin: tuple[float, float], pmax: tuple[float, float],
    ) -> None:
        """Make the text box a drop target for assets dragged from anywhere in the studio."""
        payload = current_asset_payload(app)
        if payload is None:
            return
        accepts = (not read_only and not form.importing and accepts_payload(payload)
                   and len(form.references) < MAX_PRESET_REFERENCES)
        label = _T("Add as preset reference") if accepts else _T("Drop not supported")

        def on_drop(value: AssetDragPayload) -> bool:
            return self.form is form and self.drop_references(app, value)

        get_asset_drag(app).register_target(
            "prompt_preset_form", (pmin[0], pmin[1]), (pmax[0], pmax[1]), label, on_drop,
            accepts=accepts, priority=20,
        )

    @staticmethod
    def _reference_tiles_height(form: PresetForm, width: float) -> float:
        """Height of the status line and preview tile rows below the text box."""
        spacing = imgui.get_style().item_spacing
        status_h = imgui.get_text_line_height() + spacing[1]
        count = len(form.references)
        if not count:
            return status_h
        size = reference_tile_size()
        columns = max(1, int((width + spacing[0]) // (size + spacing[0])))
        rows = -(-count // columns)
        return rows * (size + spacing[1]) + (status_h if form.importing else 0.0)

    def _draw_reference_tiles(
        self, app: "AIStudio", form: PresetForm, assets: "dict[str, ManagedAsset]", read_only: bool,
    ) -> None:
        theme = get_theme()
        if form.importing:
            self.owner._muted_text(_T("Adding references to the asset library..."))
        elif not form.references:
            imgui.text_colored(theme.palette.text_disabled,
                               _T("Drag images, videos, audio or models here to add references"))
        if not form.references:
            return
        removed = draw_reference_tiles(app, form.references, assets, not read_only and not form.importing)
        if removed >= 0:
            self.remove_reference(form, removed)

    def _draw_cards(
        self,
        app: "AIStudio",
        draft: OptimizationDraft,
        presets: tuple[PromptPreset, ...],
        read_only: bool,
    ) -> None:
        # Inset the grid so card borders are not clipped by the child edges.
        inset = 2.0 * GLOBAL_SCALE
        imgui.set_cursor_pos((imgui.get_cursor_pos()[0] + inset, imgui.get_cursor_pos()[1] + inset))
        width = imgui.get_content_region_avail()[0] - inset * 2.0
        gap = _CARD_GAP * GLOBAL_SCALE
        columns = max(1, int((width + gap) // (_CARD_MIN_WIDTH * GLOBAL_SCALE + gap)))
        card_w = max(1.0, (width - gap * (columns - 1)) / columns)
        visible_ids = tuple(preset.id for preset in presets)
        assets = library_assets()
        row_x = imgui.get_cursor_screen_pos()[0]
        row_y = imgui.get_cursor_screen_pos()[1]
        for index, preset in enumerate(presets):
            column = index % columns
            if index and not column:
                row_y += self._card_height() + gap
            imgui.set_cursor_screen_pos((row_x + column * (card_w + gap), row_y))
            self._draw_card(app, draft, preset, card_w, index, visible_ids, read_only,
                            preset_cover(preset.cover_asset_id, preset.references, assets))
        imgui.set_cursor_screen_pos((row_x, row_y + self._card_height()))
        imgui.dummy((width, inset))

    @staticmethod
    def _card_height() -> float:
        pad = _CARD_PADDING * GLOBAL_SCALE
        return (pad * 2.0 + imgui.get_text_line_height() * 3.0 + _CARD_INNER_GAP * GLOBAL_SCALE * 2.0
                + imgui.get_frame_height())

    def _draw_card(
        self,
        app: "AIStudio",
        draft: OptimizationDraft,
        preset: PromptPreset,
        width: float,
        index: int,
        visible_ids: tuple[str, ...],
        read_only: bool,
        cover: "ManagedAsset | None" = None,
    ) -> None:
        owner = self.owner
        theme = get_theme()
        scale = GLOBAL_SCALE
        pad = _CARD_PADDING * scale
        line_h = imgui.get_text_line_height()
        button_h = imgui.get_frame_height()
        inner_gap = _CARD_INNER_GAP * scale
        height = self._card_height()
        origin = imgui.get_cursor_screen_pos()
        pmin = (origin[0], origin[1])
        pmax = (origin[0] + width, origin[1] + height)
        draw_list = imgui.get_window_draw_list()
        hovered = mouse_hovering_rect(pmin, pmax)
        draw_smooth_rect_filled(
            draw_list, pmin, pmax,
            imgui.get_color_u32(theme.palette.surface_hovered if hovered else theme.palette.surface),
            theme.radius.card, target="surfaces",
        )
        draw_smooth_rect(
            draw_list, pmin, pmax,
            imgui.get_color_u32(theme.palette.accent if hovered else theme.palette.border),
            theme.radius.card, 1.0 * scale, target="surfaces",
        )
        text_min_x = pmin[0] + pad
        text_max_x = pmax[0] - pad
        y = pmin[1] + pad
        if cover is not None:
            # A square preview of the first visual reference, beside the text.
            side = min(height - pad * 2.0, (text_max_x - text_min_x) * 0.35)
            draw_cover_image(draw_list, reference_texture(cover), (text_min_x, y),
                             (text_min_x + side, y + side), imgui.get_color_u32((1.0, 1.0, 1.0, 1.0)),
                             theme.radius.control_inner)
            text_min_x += side + pad
        title = preset.display_title() or _T("Untitled")
        meta = [self.group_label(preset.group_id)] if self.group == ALL_GROUPS else []
        if preset.references:
            meta.append(_T("{count} refs").format(count=len(preset.references)))
        group_text = " · ".join(item for item in meta if item)
        title_max_x = text_max_x
        if group_text:
            group_w = min((text_max_x - text_min_x) * 0.4, imgui.calc_text_size(group_text)[0])
            title_max_x = text_max_x - group_w - inner_gap
            draw_ellipsized_text(draw_list, (text_max_x - group_w, y), (text_max_x, y + line_h),
                                 group_text, theme.palette.text_muted)
        draw_ellipsized_text(draw_list, (text_min_x, y), (title_max_x, y + line_h), title,
                             theme.palette.text)
        y += line_h + inner_gap
        first, rest = self._preview(preset, text_max_x - text_min_x)
        draw_ellipsized_text(draw_list, (text_min_x, y), (text_max_x, y + line_h), first,
                             theme.palette.text_muted)
        if rest:
            draw_ellipsized_text(draw_list, (text_min_x, y + line_h),
                                 (text_max_x, y + line_h * 2.0), rest, theme.palette.text_muted)
        y += line_h * 2.0 + inner_gap

        icon_w = button_h
        icon_gap = 4.0 * scale
        actions_w = icon_w * 4.0 + icon_gap * 3.0
        insert_w = max(1.0, min(140.0 * scale, text_max_x - text_min_x - actions_w - inner_gap))
        imgui.set_cursor_screen_pos((text_min_x, y))
        imgui.begin_disabled(not owner._target_is_current(app, draft) or draft.running)
        if Button(self._primary_style(), f"##PromptOptPresetInsert_{preset.id}").size(
            insert_w, button_h
        ).sound("click").render(_T("Insert")):
            self.insert(app, draft, preset)
        imgui.end_disabled()
        draw_item_tooltip(app, _T("Insert into prompt"), hover_key=f"preset_insert_{preset.id}")
        icon_size = 18.0 * scale
        imgui.set_cursor_screen_pos((text_max_x - actions_w, y))
        imgui.begin_disabled(read_only)
        actions = (
            ("edit", material_icon("edit"), _T("Edit"), True),
            ("up", material_icon("ascending"), _T("Move Up"), index > 0),
            ("down", material_icon("descending"), _T("Move Down"), index < len(visible_ids) - 1),
            ("delete", material_icon("delete"), _T("Delete"), True),
        )
        for slot, (key, icon, tip, enabled) in enumerate(actions):
            if slot:
                imgui.same_line(0.0, icon_gap)
            imgui.begin_disabled(not enabled)
            clicked = IconButton(self._icon_style(key == "delete"),
                                 f"##PromptOptPreset_{key}_{preset.id}").size(
                icon_w, button_h
            ).icon_size(icon_size).render(icon)
            imgui.end_disabled()
            draw_item_tooltip(app, tip, hover_key=f"preset_{key}_{preset.id}")
            if not clicked:
                continue
            if key == "edit":
                self.start_edit(preset)
            elif key == "delete":
                self.request_delete("preset", preset.id, preset.display_title())
            else:
                self._mutate(app, "move_preset", preset.id, -1 if key == "up" else 1, visible_ids)
        imgui.end_disabled()
        # Reserve the card rectangle so the next card lays out beside or below it.
        imgui.set_cursor_screen_pos(pmin)
        imgui.dummy((width, height))

    def _preview(self, preset: PromptPreset, width: float) -> tuple[str, str]:
        key = (preset.id, preset.updated_at, int(width), int(imgui.get_font_size() * 10.0))
        cached = self._preview_cache.get(key)
        if cached is None:
            if len(self._preview_cache) > 1024:
                self._preview_cache.clear()
            cached = preview_lines(preset.text, width, self._measure)
            self._preview_cache[key] = cached
        return cached

    # ------------------------------------------------------------------
    # Custom optimization rules (drawn inside the optimizer editor)
    # ------------------------------------------------------------------

    def draw_rules_editor(self, app: "AIStudio", draft: OptimizationDraft) -> None:
        owner = self.owner
        theme = get_theme()
        mode = draft.mode
        snapshot = self.snapshot()
        saved = snapshot.rules_for(mode)
        current = self.rules_edit.get(mode, saved)
        dirty = current != saved
        status = (_T("Unsaved changes") if dirty else _T("On") if saved.strip() else "")
        label = ("v " if self.rules_expanded else "> ") + _T("Custom Optimization Rules")
        if status:
            label = f"{label}  ({status})"
        width = imgui.get_content_region_avail()[0]
        if Button(owner._gallery_style(), "##PromptOptRulesToggle").size(
            width, imgui.get_frame_height()
        ).align(0.0, 0.5).padding(12.0 * GLOBAL_SCALE, 0.0).render(label):
            self.rules_expanded = not self.rules_expanded
        if not self.rules_expanded:
            return
        owner._wrapped_colored_text(
            _T("Added after the built-in rules for {mode} prompts. Placeholders and the output "
               "format stay protected.").format(mode=_T(_MODE_LABELS.get(mode, mode))),
            theme.palette.text_muted,
        )
        line_h = imgui.get_text_line_height()
        input_scope = push_text_input()
        imgui.begin_disabled(snapshot.read_only)
        changed, value = imgui.input_text_multiline(
            "##PromptOptRules", current, (-1.0, line_h * 4.0), imgui.InputTextFlags.WORD_WRAP,
        )
        imgui.end_disabled()
        input_scope.pop()
        if changed:
            self.rules_edit[mode] = value[:MAX_CUSTOM_RULES_CHARS]
        if not current:
            owner._draw_input_hint(_T("E.g. Always keep the original art style keywords"))
        gap = imgui.get_style().item_spacing[0]
        height = imgui.get_frame_height()
        button_w = max(1.0, (imgui.get_content_region_avail()[0] - gap) * 0.5)
        imgui.begin_disabled(snapshot.read_only or not dirty)
        if Button(self._primary_style(), "##PromptOptRulesSave").size(button_w, height).render(
            _T("Save Rules")
        ):
            if self._mutate(app, "set_rules", mode, current):
                self.rules_edit.pop(mode, None)
                app.push_success_message(_T("Optimization rules saved"))
        imgui.end_disabled()
        imgui.same_line(0.0, gap)
        imgui.begin_disabled(snapshot.read_only or not (saved.strip() or dirty))
        if Button(owner._gallery_style(), "##PromptOptRulesReset").size(button_w, height).render(
            _T("Reset")
        ):
            if saved.strip():
                self.request_delete("rules", mode, _T(_MODE_LABELS.get(mode, mode)))
            else:
                self.rules_edit.pop(mode, None)
        imgui.end_disabled()

    # ------------------------------------------------------------------
    # Confirmation dialog (drawn every frame by the window)
    # ------------------------------------------------------------------

    def draw_dialog(self, app: "AIStudio") -> None:
        pending = self._pending
        if self._open_requested:
            self._open_requested = False
            imgui.open_popup(DELETE_POPUP_ID, imgui.PopupFlags.NO_REOPEN)
        titles = {
            "preset": "Delete preset?",
            "group": "Delete group?",
            "rules": "Reset optimization rules?",
            "point_group": "Delete category?",
            "point": "Delete point?",
            "point_reset": "Reset point?",
        }
        title = titles.get(pending.kind, "Delete preset?") if pending is not None else "Delete preset?"
        opened, closed = self.dialog.begin(app, title, "common/status/info")
        try:
            if not opened:
                if pending is not None and not imgui.is_popup_open(DELETE_POPUP_ID):
                    self._pending = None
                return
            if closed or pending is None:
                imgui.close_current_popup()
                self._pending = None
                return
            if pending.kind == "preset":
                message = _T('Delete "{name}"? This cannot be undone.').format(name=pending.label)
            elif pending.kind == "group":
                message = _T('Delete the group "{name}"? Its presets become ungrouped.').format(
                    name=pending.label)
            elif pending.kind == "point_group":
                message = _T('Delete the category "{name}" and the points in it? This cannot be undone.').format(
                    name=pending.label)
            elif pending.kind == "point":
                message = _T('Delete the point "{name}"? This cannot be undone.').format(name=pending.label)
            elif pending.kind == "point_reset":
                message = _T('Restore the default wording of "{name}"? Your edits are discarded.').format(
                    name=pending.label)
            else:
                message = _T("Clear the custom optimization rules for {mode} prompts?").format(
                    mode=pending.label)
            imgui.text_wrapped(message)
            confirm_label = _T("Reset") if pending.kind in ("rules", "point_reset") else _T("Delete")
            choice = self.dialog.actions((
                DialogAction("cancel", _T("Cancel"), "##PromptOptPresetConfirmCancel"),
                DialogAction("confirm", confirm_label, "##PromptOptPresetConfirmOk",
                             tone="danger", sound="delete"),
            ))
            if choice:
                imgui.close_current_popup()
                self._pending = None
                if choice == "confirm":
                    self._confirm_delete(app, pending)
        finally:
            self.dialog.end()


def preset_cover(
    cover_asset_id: str, references: list[PresetReference], assets: "dict[str, ManagedAsset]",
) -> "ManagedAsset | None":
    """The chosen preview image, else the first image, video or model reference still in the library."""
    chosen = image_asset(cover_asset_id, assets)
    if chosen is not None:
        return chosen
    for reference in references:
        if reference.media_kind not in _COVER_KINDS:
            continue
        asset = assets.get(reference.asset_id)
        if asset is not None and not asset.hidden:
            return asset
    return None


def draw_row_actions(
    style: TextButtonStyle, first_id: str, second_id: str, first_label: str, second_label: str,
    row_x: float, width: float, used: float,
) -> tuple[bool, bool]:
    """Two buttons at the right end of a chip row, or on the next line when the row is full.

    ``row_x`` is the row's start cursor x and ``used`` the width its chips take.
    """
    gap = imgui.get_style().item_spacing[0]
    height = imgui.get_frame_height()
    pad = 12.0 * GLOBAL_SCALE
    first_w = imgui.calc_text_size(first_label)[0] + pad * 2.0
    second_w = imgui.calc_text_size(second_label)[0] + pad * 2.0
    buttons_w = first_w + gap + second_w
    if used and used + gap + buttons_w <= width:
        imgui.same_line(0.0, gap)
    imgui.set_cursor_pos_x(row_x + max(0.0, width - buttons_w))
    first = Button(style, first_id).size(first_w, height).render(first_label)
    imgui.same_line(0.0, gap)
    second = Button(style, second_id).size(second_w, height).render(second_label)
    return first, second
