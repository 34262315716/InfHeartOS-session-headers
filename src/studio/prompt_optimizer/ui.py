"""Standalone prompt optimization window.

One persistent custom-shell ImGui window per Studio instance with a visual
point library, an adaptive prompt editor, and optimization history.
Drafts are kept in memory per ``(mode, model name)`` target; closing the window
only hides it. Only the explicit apply actions write back to the generation
prompt through the captured target model.
"""

from __future__ import annotations

import hashlib
import importlib
import time
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Callable

import bpy
from slimgui import imgui

from .catalog import mode_for_generation_category
from .gallery import GalleryEntryCache, gallery_columns, item_cover
from .models import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL_ID,
    ITEM_ORIGIN_USER,
    CatalogCategory,
    CatalogItem,
    HistoryRecord,
    OptimizationDraft,
    OptimizationRequest,
    PendingOptimizationResult,
    SelectedPoint,
    UpstreamConfig,
)
from .image_slot import image_asset
from .point_editor import PointLibrary, display_text
from .preset_page import PresetPage, draw_row_actions
from .preset_references import library_assets, reference_texture
from .service import PromptOptimizationBusy, PromptOptimizationService
from ..core.common import WidgetName
from ..agent import project_context
from ..gui.app.scale import GLOBAL_SCALE
from ..gui.app.style_scopes import (
    push_panel_body,
    push_scrollbar,
    push_shell_window,
    push_text_input,
)
from ..gui.panel_header import PanelHeaderAction, PanelHeaderState, draw_panel_header
from ..gui.material_symbols import material_icon
from ..gui.app.themes import get_theme, state
from ..gui.controls import Button, Control, IconButton, TextButtonStyle, text_button_style
from ..gui.texture import TexturePool
from ..gui.paint import (
    BoxStyle,
    draw_centered_icon,
    draw_dropdown_arrow,
    draw_ellipsized_text,
    draw_smooth_rect_filled,
)
from ..gui.panel_resize import draw_window_resize_handles
from ..gui.tooltip import (
    draw_item_tooltip,
    request_custom_hover,
    tooltip_window,
)
from ..gui.widgets import CustomWidgets, mouse_hovering_rect
from ..gui.window_bounds import clamp_size, get_viewport_safe_rect
from ...i18n import _T, _translation_state
from ..model_services.config import get_shared_config, resolve_for_purpose, config_revision
from ..model_services.ui import ModelPicker, effective_label

if TYPE_CHECKING:
    from ..panels.app import AIStudio


_WINDOW_GAP = 12.0
_DEFAULT_WIDTH = 1240.0
_DEFAULT_HEIGHT = 840.0
_MIN_WIDTH = 380.0
_MIN_HEIGHT = 420.0
_BODY_FONT_SIZE = 22.0

_PAGE_MAIN = "main"
_PAGE_HISTORY = "history"

_SECTION_OPTIMIZE = "optimize"
_SECTION_PRESETS = "presets"
_SECTION_TABS = (
    (_SECTION_OPTIMIZE, "Prompt Optimization"),
    (_SECTION_PRESETS, "Preset Prompts"),
)

_MODE_ICONS = {"image": "history/cat_image", "video": "history/cat_video", "model": "history/cat_model"}
_MODE_LABELS = {"image": "Image", "video": "Video", "model": "Model"}


def _draw_thirds_grid(
    draw_list: imgui.DrawList,
    pmin: tuple[float, float], pmax: tuple[float, float],
) -> None:
    """Divide the visible image into exact thirds, including compact crops."""
    width, height = pmax[0] - pmin[0], pmax[1] - pmin[1]
    if width <= 0.0 or height <= 0.0:
        return
    draw_list.push_clip_rect(pmin, pmax, True)
    try:
        for numerator in (1, 2):
            x = pmin[0] + width * numerator / 3.0
            y = pmin[1] + height * numerator / 3.0
            for color, thickness in ((0x80101010, 2.6), (0xE6FFF060, 1.0)):
                draw_list.add_line((x, pmin[1]), (x, pmax[1]), color, thickness * GLOBAL_SCALE)
                draw_list.add_line((pmin[0], y), (pmax[0], y), color, thickness * GLOBAL_SCALE)
    finally:
        draw_list.pop_clip_rect()


def _resolve_upstream_config() -> UpstreamConfig:
    config = get_shared_config()
    model = resolve_for_purpose(config, "optimizer")
    return UpstreamConfig(base_url=model.base_url, api_key=model.api_key,
                          model=model.model_id, model_option=model,
                          revision=config_revision(config))


def _store_default_model(model_key: str) -> None:
    config = get_shared_config()
    overrides = dict(config.model_service_settings()["overrides"])
    overrides["optimizer"] = model_key
    config.set_model_service_settings(overrides=overrides)


@dataclass(frozen=True)
class PromptTarget:
    """A prompt field outside the generation client, such as the panoramic environment panel's."""
    # ``active_panel`` value of the panel that owns the field.
    panel: str
    # Optimizer catalog mode used for the field's points.
    mode: str
    # Current destination identity (for example the selected model); a change detaches the draft.
    identity: Callable[[], str]
    read: Callable[[], str]
    write: Callable[[str], None]


def _target_binding(app: AIStudio, target: PromptTarget | None = None) -> tuple:
    """Destination identity, independent of editable text; never retain a raw token."""
    account = hashlib.sha256(repr((app.state.base_url, app.state.account_id, app.state.session_key)).encode()).hexdigest()
    if target is not None:
        return (project_context.snapshot()[0], bpy.context.scene.as_pointer(), account,
                target.panel, target.identity(), app.active_panel.value)
    return (project_context.snapshot()[0], bpy.context.scene.as_pointer(), account,
            id(app.client), app.client_wrapper.model_name,
            mode_for_generation_category(app.active_panel.value))


_EMPTY_BOX = BoxStyle(0.0, fill=None)


class _HitItem(Control):
    """Invisible hit area with the shared hover/click sound behavior."""

    def _get_box(self) -> BoxStyle:
        return _EMPTY_BOX

    def _set_box(self, box: BoxStyle) -> None:
        pass

    def open(self, ident: str, size):
        item = self._open(ident, size)
        self._reset()
        return item


def _format_history_time(created_at: str) -> str:
    try:
        stamp = datetime.fromisoformat(created_at)
        return stamp.astimezone().strftime("%m-%d %H:%M")
    except (ValueError, TypeError, OSError):
        return created_at[:16]


def _first_line(text: str) -> str:
    for line in str(text or "").splitlines():
        line = line.strip()
        if line:
            return line
    return ""


def _prompt_drag_selection(selected: set[str] | frozenset[str], item_id: str) -> set[str]:
    """Resolve the cards carried by a drag started on one gallery card.

    A selected card carries the complete selection so users can prepare a
    bundle and drag it from any member. Starting on an unselected card is
    intentionally a single-card drag; this keeps a stale selection from
    unexpectedly reaching a generation target.
    """

    selected_ids = {str(value) for value in selected if str(value)}
    return selected_ids if item_id in selected_ids else {str(item_id)}


def _prompt_drag_preview_text(payload: object, count: int, translate=_T) -> str:
    """Build the short, non-wrapping label shown in a drag preview."""

    labels: list[str] = []
    for item in tuple(getattr(payload, "items", ()) or ())[:3]:
        label = str(getattr(item, "label", "") or "").strip()
        if label:
            labels.append(translate(label))
    summary = translate("Selected {count}").format(count=max(0, int(count)))
    if not labels:
        return summary
    suffix = "、".join(labels)
    if count > len(labels):
        suffix += "…"
    return f"{summary} · {suffix}"


def _prompt_drag_module():
    """Load optional prompt drag integration without blocking the optimizer.

    The optimizer is also used by lightweight presentation tests and by
    installations upgrading from a build without the shared drag controller.
    Keeping the import lazy makes those callers retain the existing click-only
    behavior until the controller is available.
    """

    try:
        return importlib.import_module("..gui.prompt_drag", __package__)
    except (ImportError, AttributeError, ModuleNotFoundError):
        return None


class PromptOptimizerUI:
    def __init__(self, owner_id: str):
        self.owner_id = owner_id
        self._header_state = PanelHeaderState()
        self._service = PromptOptimizationService.get_instance()
        self.window_id = f"##PromptOptimizerWindow_{owner_id}"
        self.window_open = False
        self.focus_requested = False
        self.window_pos: list[float] | None = None
        self.window_size: list[float] | None = None
        self.anchor_min: tuple[float, float] | None = None

        self.page = _PAGE_MAIN
        self.section = _SECTION_OPTIMIZE
        self.presets = PresetPage(self)
        self.points = PointLibrary(self)
        self.active_category_id = ""
        self.gallery_search = ""
        self.gallery_selected_only = False
        self.editor_only = False
        self._gallery_theme = None
        self._gallery_styles = ()
        self._card_colors = ()
        self._gallery_filter_key = None
        self._gallery_entries_cache = GalleryEntryCache()
        self.drafts: dict[tuple[str, str], OptimizationDraft] = {}
        self._target_bindings: dict[tuple[str, str], tuple] = {}
        # Drafts whose prompt lives outside the generation client, keyed like ``drafts``.
        self._external_targets: dict[tuple[str, str], PromptTarget] = {}
        self.current_key: tuple[str, str] | None = None

        self._model_picker = ModelPicker(f"##PromptOptimizerModel_{owner_id}")
        self.model_ids: list[str] = []
        self.models_loading = False
        self.models_error = ""
        self.model_search = ""

        self.history_selected_id = ""
        self.history_error = ""

        self._hit = _HitItem()
        # Prompt-point dragging is optional while the shared drop controller is
        # being rolled out.  These fields are deliberately plain presentation
        # state so the gallery remains usable in click-only builds.
        self.prompt_drag_state = "idle"
        self.prompt_drag_count = 0
        self.prompt_drag_preview_text = ""
        self.prompt_drag_payload_id = ""
        self.prompt_drag_error = ""
        self._prompt_drag_active_id = ""

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @property
    def service(self) -> PromptOptimizationService:
        return self._service

    def open_for(
        self,
        app: "AIStudio",
        anchor_min: tuple[float, float] | None = None,
        target: PromptTarget | None = None,
    ) -> bool:
        """Snapshot the current target and show the window.

        ``target`` points the window at a prompt outside the generation client.
        Returns ``False`` when the active panel has no optimizer mode (3D and
        other generation types stay without an entry point).
        """
        if target is not None:
            mode = target.mode
            model_name = target.identity()
            prompt = target.read()
            self._external_targets[(mode, model_name)] = target
        else:
            mode = mode_for_generation_category(app.active_panel.value)
            if mode is None:
                return False
            model_name = str(app.client_wrapper.model_name or "")
            try:
                prompt = str(app.client.get_value(WidgetName.PROMPT) or "")
            except Exception:
                prompt = ""
        key = (mode, model_name)
        binding = _target_binding(app, target)
        previous_binding = self._target_bindings.get(key)
        draft = self.drafts.get(key)
        if draft is not None and previous_binding != binding:
            self.service.cancel_owner(self._draft_owner(draft))
            draft.request_serial += 1
            draft.running = False
            draft.source_revision += 1
            draft.result_revision = -1
            draft.last_error = ""
        self._target_bindings[key] = binding
        if draft is None:
            draft = OptimizationDraft(mode=mode, model_name=model_name)
            self.drafts[key] = draft
        draft.refresh_source(prompt)
        self.current_key = key
        self.page = _PAGE_MAIN
        if not self.window_open:
            if anchor_min is not None:
                self.anchor_min = (float(anchor_min[0]), float(anchor_min[1]))
            self.window_pos = None
        self.window_open = True
        self.focus_requested = True
        if not self.model_ids and not self.models_loading:
            self._request_models()
        return True

    def close(self) -> None:
        """Hide the window; drafts and any running request are kept."""
        self.window_open = False
        self.focus_requested = False

    def shutdown(self) -> None:
        """Detach all asynchronous work owned by this Studio instance."""

        self.close()
        self.service.cancel_owner(self.owner_id)
        for draft in self.drafts.values():
            self.service.cancel_owner(self._draft_owner(draft))
            draft.request_serial += 1
            draft.running = False
        self.drafts.clear()
        self._target_bindings.clear()
        self._external_targets.clear()
        self.current_key = None
        self._gallery_entries_cache.clear()

    def _current_draft(self) -> OptimizationDraft | None:
        if self.current_key is None:
            return None
        return self.drafts.get(self.current_key)

    def _draft_owner(self, draft: OptimizationDraft) -> str:
        return f"{self.owner_id}|{draft.mode}|{draft.model_name}"

    def _prompt_drag_payload(self, catalog, draft: OptimizationDraft,
                             selected: set[str] | frozenset[str], *, optimized: bool = False):
        """Build a frozen prompt payload without making the UI depend on it.

        ``drag_payload`` is intentionally imported lazily: older installed
        builds can still open the optimizer and use click selection before the
        shared prompt-drop controller is available.
        """

        try:
            payload_module = importlib.import_module(".drag_payload", __package__)
            payload_cls = getattr(payload_module, "PromptDragPayload", None)
            if optimized:
                factory = getattr(payload_cls, "from_draft", None)
                if not callable(factory):
                    return None
                return factory(catalog, draft, optimized=True)
            factory = getattr(payload_cls, "from_catalog", None)
            if not callable(factory):
                return None
            try:
                return factory(
                    catalog,
                    selected,
                    content_kind="points",
                    source_prompt=str(getattr(draft, "source_prompt", "") or ""),
                    source_revision=int(getattr(draft, "source_revision", 0)),
                )
            except TypeError:
                # Keep compatibility with the first payload prototype, which
                # accepted only the catalog and selection arguments.
                return factory(catalog, selected)
        except (ImportError, AttributeError, ModuleNotFoundError, TypeError, ValueError):
            return None

    def _draw_prompt_drag_source(
        self,
        app: "AIStudio",
        catalog,
        draft: OptimizationDraft,
        selected: set[str] | frozenset[str],
        *,
        source_key: str,
        optimized: bool = False,
    ) -> bool:
        """Draw one prompt drag source and return whether click is suppressed.

        The shared controller owns the native payload and pointer session when
        present.  The small native fallback keeps this UI forward-compatible
        with a catalog-only checkout and is intentionally isolated here so the
        rest of the gallery never needs to know the payload wire format.
        """

        selected_ids = {str(value) for value in selected if str(value)}
        if optimized and not str(getattr(draft, "optimized_text", "") or "").strip():
            return False
        if optimized:
            selected_ids = {"optimized"}
        if not selected_ids:
            return False
        payload = self._prompt_drag_payload(catalog, draft, selected_ids, optimized=optimized)
        if payload is None:
            return False

        was_dragging = self._prompt_drag_active_id == source_key
        module = _prompt_drag_module()
        try:
            payload_api = importlib.import_module(".drag_payload", __package__)
        except (ImportError, AttributeError, ModuleNotFoundError):
            payload_api = None
        controller = getattr(app, "prompt_drag", None)
        if controller is None and module is not None:
            getter = getattr(module, "get_prompt_drag", None)
            if callable(getter):
                try:
                    controller = getter(app)
                except (AttributeError, TypeError, RuntimeError):
                    controller = None

        flags = getattr(getattr(imgui, "DragDropFlags", None),
                        "SOURCE_NO_PREVIEW_TOOLTIP", 0)
        end_source = None
        active = False
        native_payload_owned = False
        try:
            begin_source = getattr(controller, "begin_drag_drop_source", None)
            end_source = getattr(controller, "end_drag_drop_source", None)
            if callable(begin_source):
                try:
                    active = bool(begin_source(payload, flags=flags))
                except TypeError:
                    active = bool(begin_source(payload, flags))
            elif module is not None and callable(getattr(module, "begin_drag_drop_source", None)):
                begin_source = getattr(module, "begin_drag_drop_source")
                try:
                    active = bool(begin_source(payload, flags=flags))
                except TypeError:
                    active = bool(begin_source(payload, flags))
                end_source = getattr(module, "end_drag_drop_source", None)
            else:
                active = bool(imgui.begin_drag_drop_source(flags))
                native_payload_owned = active

            if not active:
                # A release frame may no longer report an active ImGui source;
                # retain the suppression bit so a drag does not toggle the card.
                released = bool(getattr(imgui, "is_mouse_released", lambda *_: False)(imgui.MouseButton.LEFT))
                suppressed = was_dragging and released
                if suppressed:
                    self._prompt_drag_active_id = ""
                    self.prompt_drag_state = "idle"
                return suppressed

            if native_payload_owned:
                payload_type = getattr(
                    payload_api or module, "PROMPT_DRAG_PAYLOAD_TYPE", "IHO_PROMPT_DRAG",
                )
                to_bytes = getattr(payload, "to_bytes", None)
                if callable(to_bytes):
                    imgui.set_drag_drop_payload(payload_type, to_bytes(), imgui.Cond.ALWAYS)
            items = tuple(getattr(payload, "items", ()) or ())
            count = len(items) or (1 if optimized else len(selected_ids))
            self._prompt_drag_active_id = source_key
            self.prompt_drag_state = "dragging"
            self.prompt_drag_count = count
            self.prompt_drag_payload_id = str(getattr(payload, "drop_id", "") or "")
            self.prompt_drag_preview_text = _prompt_drag_preview_text(payload, count)
            self.prompt_drag_error = ""
            # Controller implementations may provide a richer native ghost;
            # this compact label remains useful for the fallback and tests.
            imgui.text(self.prompt_drag_preview_text)
            fragment = str(getattr(payload, "prompt_fragment", "") or "").strip()
            if fragment and hasattr(imgui, "text_wrapped"):
                imgui.text_wrapped(fragment)
            return True
        except (AttributeError, RuntimeError, TypeError, ValueError) as error:
            self.prompt_drag_error = str(error)
            return was_dragging
        finally:
            if active:
                try:
                    if callable(end_source):
                        end_source()
                    elif native_payload_owned:
                        imgui.end_drag_drop_source()
                except (AttributeError, RuntimeError):
                    pass

    def _target_is_current(self, app: AIStudio, draft: OptimizationDraft) -> bool:
        if app.is_closed() or app.should_exit():
            return False
        key = (draft.mode, draft.model_name)
        expected = self._target_bindings.get(key)
        try:
            return expected is not None and expected == _target_binding(app, self._external_targets.get(key))
        except (ReferenceError, AttributeError, KeyError, RuntimeError):
            return False

    def _sync_source(self, app: AIStudio, draft: OptimizationDraft) -> bool:
        if not self._target_is_current(app, draft):
            return False
        target = self._external_targets.get((draft.mode, draft.model_name))
        try:
            draft.refresh_source(target.read() if target is not None
                                 else str(app.client.get_value(WidgetName.PROMPT) or ""))
        except (ReferenceError, AttributeError, KeyError, RuntimeError):
            return False
        if draft.last_error == _T("The target changed. Use Current Target to continue here."):
            draft.last_error = ""
        return True

    def _rebind_target(self, app: AIStudio) -> None:
        """Explicitly select the current destination without closing the window."""
        draft = self._current_draft()
        if app.is_closed() or app.should_exit():
            return
        target = self._external_targets.get(self.current_key) if self.current_key is not None else None
        if target is not None and app.active_panel.value != target.panel:
            target = None
        if target is None and mode_for_generation_category(app.active_panel.value) is None:
            app.push_warning_message(_T("Open an image or video prompt to use the current target."))
            return
        if draft is not None:
            self.service.cancel_owner(self._draft_owner(draft))
            draft.request_serial += 1
            draft.running = False
        self.open_for(app, target=target)

    def _use_pending_result(self, draft: OptimizationDraft) -> None:
        pending = draft.pending_result
        if pending is not None:
            draft.accept_result(pending.record, pending.source_revision)
            draft.pending_result = None

    # ------------------------------------------------------------------
    # Upstream models
    # ------------------------------------------------------------------

    def _request_models(self, *, force: bool = False) -> None:
        # Model discovery and credentials belong to Models & Services.
        self.model_ids = [model.key for model in get_shared_config().list_models()]
        self.models_loading = False
        self.models_error = ""

    # ------------------------------------------------------------------
    # Optimization and apply
    # ------------------------------------------------------------------

    def _start_optimize(self, app: "AIStudio", draft: OptimizationDraft) -> None:
        if not self._sync_source(app, draft):
            draft.last_error = _T("The target changed. Use Current Target to continue here.")
            return
        if draft.running:
            app.push_warning_message(_T("Optimization is already running"))
            return
        if draft.pending_result is not None:
            app.push_warning_message(_T("Review the new result or keep your edits before optimizing again."))
            return
        try:
            config = _resolve_upstream_config()
        except ValueError as exc:
            draft.last_error = _T(str(exc))
            return
        catalog = self.points.catalog(draft.mode)
        points = tuple(
            SelectedPoint(
                id=item.id,
                category_label=category.label,
                label=item.label,
                note=(item.note + " Wording example (adapt to the original subject): "
                      + item.example) if item.example else item.note,
            )
            for category in catalog.categories
            for item in category.items
            if item.id in draft.selected
        )
        request = OptimizationRequest(
            mode=draft.mode,
            source_prompt=draft.source_prompt,
            direction=draft.direction.strip(),
            points=points,
            config=config,
            custom_rules=self.presets.saved_rules(draft.mode),
        )
        draft.last_error = ""
        draft.history_warning = ""
        draft.running = True
        draft.request_serial += 1
        request_serial = draft.request_serial
        request_revision = draft.source_revision
        request_preview = (draft.preview_revision, draft.optimized_text)

        def done(record: HistoryRecord | None, history_warning: str, error: Exception | None) -> None:
            if draft.request_serial != request_serial:
                return
            draft.running = False
            if app.is_closed() or app.should_exit():
                return
            target_current = self._sync_source(app, draft)
            if not target_current:
                draft.last_error = _T("The target changed. Use Current Target to continue here.")
            if error is not None:
                draft.last_error = str(error)
                return
            if record is None:
                draft.last_error = _T("Optimization response is empty.")
                return
            draft.history_warning = history_warning
            result_revision = (request_revision if target_current
                               and config_revision(get_shared_config()) == config.revision else -1)
            if (draft.preview_revision, draft.optimized_text) != request_preview:
                draft.pending_result = PendingOptimizationResult(record, result_revision)
            else:
                draft.accept_result(record, result_revision)

        try:
            self.service.optimize_async(self._draft_owner(draft), request, done)
        except PromptOptimizationBusy:
            draft.running = False
            app.push_warning_message(_T("Optimization is already running"))
        except Exception as exc:
            draft.running = False
            draft.last_error = str(exc)

    def _apply_text(
        self,
        app: "AIStudio",
        draft: OptimizationDraft,
        text: str,
        record_id: str = "",
        *,
        replace_current: bool = False,
        message: str | None = None,
    ) -> None:
        if not self._sync_source(app, draft):
            app.push_warning_message(_T("The target changed. Use Current Target to continue here."))
            return
        if draft.running:
            app.push_warning_message(_T("Optimization is already running"))
            return
        value = str(text or "")
        if not value.strip():
            app.push_warning_message(_T("Nothing to apply"))
            return
        if not replace_current and (draft.result_is_stale or value != draft.optimized_text
                                    or (record_id and record_id != draft.result_record_id)):
            app.push_warning_message(_T("Choose Replace Current Prompt to apply this result."))
            return
        target = self._external_targets.get((draft.mode, draft.model_name))
        try:
            if target is not None:
                target.write(value)
            else:
                with app.temporary_client_model(draft.model_name):
                    app.client.set_value(WidgetName.PROMPT, value)
            draft.refresh_source(value)
            if value == draft.optimized_text:
                draft.result_revision = draft.source_revision
                draft.result_direction = draft.direction.strip()
                draft.result_points = frozenset(draft.selected)
        except Exception as exc:
            app.push_error_message(str(exc))
            return
        if record_id:
            try:
                self.service.store.mark_applied(record_id, value)
            except Exception as exc:
                draft.history_warning = str(exc)
        app.push_success_message(message if message is not None else _T("Applied to prompt"))

    # ------------------------------------------------------------------
    # Selection state
    # ------------------------------------------------------------------

    def _toggle_point(self, draft: OptimizationDraft, category_id: str, item_id: str) -> None:
        if item_id in draft.selected:
            draft.selected.discard(item_id)
        else:
            draft.selected.add(item_id)

    # ------------------------------------------------------------------
    # Window layout (mirrors the shared asset manager shell)
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_rect(app: "AIStudio"):
        return get_viewport_safe_rect(
            app.screen_width,
            app.screen_height,
            app.screen_scale,
            area_origin=True,
        )

    def _default_size(self, app: "AIStudio") -> tuple[float, float]:
        scale = GLOBAL_SCALE
        safe = self._safe_rect(app)
        available_width = max(1.0, safe.width)
        available_height = max(1.0, safe.height)
        width = max(
            min(_MIN_WIDTH * scale, available_width),
            min(_DEFAULT_WIDTH * scale, available_width),
        )
        height = max(
            min(_MIN_HEIGHT * scale, available_height),
            min(_DEFAULT_HEIGHT * scale, available_height * 0.9),
        )
        return width, height

    def _initial_position(
        self,
        app: "AIStudio",
        size: tuple[float, float],
    ) -> tuple[float, float]:
        gap = _WINDOW_GAP * GLOBAL_SCALE
        screen_width = max(0.0, float(getattr(app, "screen_width", 0.0) or 0.0))
        screen_height = max(0.0, float(getattr(app, "screen_height", 0.0) or 0.0))
        shell_x, shell_y, shell_w, _shell_h = getattr(
            getattr(app, "studio_shell", None),
            "win_rect",
            (screen_width, 0.0, 0.0, 0.0),
        )
        anchor_y = self.anchor_min[1] if self.anchor_min is not None else shell_y
        x = float(shell_x) - size[0] - gap
        if x < 0.0:
            right_x = float(shell_x) + float(shell_w) + gap
            if screen_width <= 0.0 or right_x + size[0] <= screen_width:
                x = right_x
            else:
                x = max(0.0, min(float(shell_x), screen_width - size[0]))
        y = max(0.0, float(anchor_y))
        if screen_height > 0.0:
            y = min(y, max(0.0, screen_height - size[1]))
        return x, y

    def _clamp_layout(self, app: "AIStudio") -> None:
        if self.window_pos is None or self.window_size is None:
            return
        safe = self._safe_rect(app)
        pos, size = clamp_size(
            tuple(self.window_pos),
            tuple(self.window_size),
            safe,
            min_size=(
                min(_MIN_WIDTH * GLOBAL_SCALE, max(1.0, safe.width)),
                min(_MIN_HEIGHT * GLOBAL_SCALE, max(1.0, safe.height)),
            ),
        )
        self.window_pos[:] = pos
        self.window_size[:] = size

    def _ensure_layout(self, app: "AIStudio") -> None:
        if self.window_size is None:
            self.window_size = list(self._default_size(app))
        if self.window_pos is None:
            self.window_pos = list(self._initial_position(app, tuple(self.window_size)))
        self._clamp_layout(app)

    def _resize(
        self,
        app: "AIStudio",
        dx: float,
        dy: float,
        *,
        left: bool = False,
        right: bool = False,
        top: bool = False,
        bottom: bool = False,
    ) -> None:
        if self.window_pos is None or self.window_size is None:
            return
        safe = self._safe_rect(app)
        min_w = min(_MIN_WIDTH * GLOBAL_SCALE, max(1.0, safe.width))
        min_h = min(_MIN_HEIGHT * GLOBAL_SCALE, max(1.0, safe.height))
        x0, y0 = self.window_pos
        x1 = x0 + self.window_size[0]
        y1 = y0 + self.window_size[1]
        if left:
            x0 = min(max(x0 + dx, safe.x_min), x1 - min_w)
        if right:
            x1 = max(min(x1 + dx, safe.x_max), x0 + min_w)
        if top:
            y0 = min(max(y0 + dy, safe.y_min), y1 - min_h)
        if bottom:
            y1 = max(min(y1 + dy, safe.y_max), y0 + min_h)
        self.window_pos[:] = (x0, y0)
        self.window_size[:] = (x1 - x0, y1 - y0)

    def _draw_resize_handles(self, app: "AIStudio") -> None:
        draw_window_resize_handles(
            "##PromptOpt",
            lambda delta, edges: self._resize(
                app,
                delta[0],
                delta[1],
                **{edge: True for edge in edges},
            ),
        )

    def _draw_header(self, app: "AIStudio") -> None:
        actions = (
            (PanelHeaderAction("refresh", "history/refresh", "Refresh model list",
                               sound_key="prompt_opt_model_refresh", animate_refresh=True),)
            if self.page == _PAGE_MAIN and self.section == _SECTION_OPTIMIZE else ()
        )
        header = draw_panel_header(
            app.font_manager, self._header_state, "##PromptOptHeader",
            "Prompt Optimization", material_icon("prompt_optimize"),
            draggable=True, actions=actions,
        )
        if header.drag_delta != (0.0, 0.0) and self.window_pos is not None:
            self.window_pos[0] += header.drag_delta[0]
            self.window_pos[1] += header.drag_delta[1]
            self._clamp_layout(app)
        if header.action == "refresh":
            self._request_models(force=True)
        if header.closed:
            self.close()

    # ------------------------------------------------------------------
    # Drawing entry point
    # ------------------------------------------------------------------

    def draw_window(self, app: "AIStudio") -> None:
        if not self.window_open:
            return
        theme = get_theme()
        self._ensure_layout(app)
        assert self.window_pos is not None and self.window_size is not None
        imgui.set_next_window_pos(tuple(self.window_pos), imgui.Cond.ALWAYS)
        imgui.set_next_window_size(tuple(self.window_size), imgui.Cond.ALWAYS)
        if self.focus_requested:
            imgui.set_next_window_focus()
            self.focus_requested = False
        flags = (
            imgui.WindowFlags.NO_RESIZE
            | imgui.WindowFlags.NO_COLLAPSE
            | imgui.WindowFlags.NO_TITLE_BAR
            | imgui.WindowFlags.NO_SCROLLBAR
            | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
            | imgui.WindowFlags.NO_SAVED_SETTINGS
            | imgui.WindowFlags.NO_MOVE
        )
        win_scope = push_shell_window(
            window_bg=theme.palette.surface_raised,
            include_table_layout=False,
        )
        visible = imgui.begin(self.window_id, False, flags)[0]
        if visible:
            self._draw_resize_handles(app)
            self._draw_header(app)
            body_scope = push_panel_body(item_spacing=(10.0 * GLOBAL_SCALE, 10.0 * GLOBAL_SCALE))
            app.font_manager.push_h4_font(size_base=_BODY_FONT_SIZE)
            draft = self._current_draft()
            if draft is not None:
                self._sync_source(app, draft)
                self._draw_section_tabs()
                if self.section == _SECTION_OPTIMIZE:
                    self._draw_browser_bar(draft)
                self._draw_target_status(app, draft)
            if draft is None:
                imgui.text_wrapped(
                    _T("Open the optimizer from an image or video prompt.")
                )
            elif self.section == _SECTION_PRESETS:
                self.presets.draw(app, draft)
            elif self.page == _PAGE_HISTORY:
                self._draw_history_page(app, draft)
            else:
                self._draw_main_page(app, draft)
            self.presets.draw_dialog(app)
            app.font_manager.pop_font()
            body_scope.pop()
        imgui.end()
        win_scope.pop()

    # ------------------------------------------------------------------
    # Shared drawing helpers
    # ------------------------------------------------------------------

    def _draw_target_status(self, app: AIStudio, draft: OptimizationDraft) -> None:
        if self._target_is_current(app, draft):
            return
        self._wrapped_colored_text(
            _T("The target changed. Use Current Target to continue here."),
            get_theme().palette.warning,
        )
        if Button(self._gallery_style(), "##PromptOptRebind").size(
            -1.0, imgui.get_frame_height()
        ).render(_T("Use Current Target")):
            self._rebind_target(app)
        imgui.spacing()

    @staticmethod
    def _muted_text(text: str) -> None:
        theme = get_theme()
        imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
        imgui.text(text)
        imgui.pop_style_color()

    @staticmethod
    def _draw_input_hint(text: str) -> None:
        """Overlay placeholder text on the multiline input submitted just before."""
        rect_min = imgui.get_item_rect_min()
        rect_max = imgui.get_item_rect_max()
        padding = imgui.get_style().frame_padding
        draw_ellipsized_text(
            imgui.get_window_draw_list(),
            (rect_min[0] + padding[0], rect_min[1] + padding[1]),
            (rect_max[0] - padding[0],
             min(rect_max[1], rect_min[1] + padding[1] + imgui.get_text_line_height())),
            text,
            get_theme().palette.text_disabled,
        )

    @staticmethod
    def _wrapped_colored_text(text: str, color) -> None:
        imgui.push_style_color(imgui.Col.TEXT, color)
        imgui.text_wrapped(text)
        imgui.pop_style_color()

    def _draw_back_row(self, label: str, trailing: str = "") -> bool:
        """Back action with a resting surface and optional counter."""
        theme = get_theme()
        button = theme.controls.buttons.default
        row_width = imgui.get_content_region_avail()[0]
        back_text = f"< {label}"
        pad_x = theme.spacing.card_padding[0]
        back_w = min(
            max(1.0, row_width),
            imgui.calc_text_size(back_text)[0] + pad_x * 2.0,
        )
        clicked = (
            Button(
                text_button_style(button.fill, button.label, rounding=theme.radius.control_inner),
                f"##PromptOptBack_{self.page}",
            )
            .size(back_w, imgui.get_frame_height())
            .align(0.0, 0.5)
            .padding(pad_x, 0.0)
            .sound("close")
            .render(back_text)
        )
        if trailing:
            text_w = imgui.calc_text_size(trailing)[0]
            imgui.same_line(max(back_w, row_width - text_w))
            self._muted_text(trailing)
        return clicked


    # ------------------------------------------------------------------
    # Main page
    # ------------------------------------------------------------------

    def _gallery_style(self, selected: bool = False, *, navigation: bool = False) -> TextButtonStyle:
        theme = get_theme()
        if self._gallery_theme is not theme:
            self._gallery_theme = theme
            button = theme.controls.buttons.default
            self._gallery_styles = (
                text_button_style(button.fill, button.label, rounding=theme.radius.control_inner),
                text_button_style(
                    state(theme.palette.surface_hovered, disabled=theme.palette.surface),
                    state(theme.palette.text, disabled=theme.palette.text_disabled),
                    rounding=theme.radius.control_inner,
                ),
                text_button_style(
                    theme.controls.buttons.primary.fill,
                    theme.controls.buttons.primary.label,
                    rounding=theme.radius.control_inner,
                ),
                text_button_style(
                    theme.controls.buttons.selected.fill,
                    theme.controls.buttons.selected.label,
                    rounding=theme.radius.control_inner,
                ),
            )
            self._card_colors = (
                theme.palette.surface, theme.palette.surface_hovered,
                theme.palette.border, theme.controls.buttons.primary.fill.normal,
                theme.palette.text_muted,
                theme.controls.buttons.primary.label.normal,
                (1.0, 1.0, 1.0, 1.0),
            )
        return self._gallery_styles[3 if selected and navigation else int(selected)]

    def _draw_section_tabs(self) -> None:
        """Optimize / presets switch, styled like the in-content navigation tabs."""
        width = imgui.get_content_region_avail()[0]
        gap = imgui.get_style().item_spacing[0]
        height = imgui.get_frame_height()
        labels = [_T(label) for _, label in _SECTION_TABS]
        tab_widths = [imgui.calc_text_size(label)[0] + 20.0 * GLOBAL_SCALE for label in labels]
        gaps = gap * (len(tab_widths) - 1)
        shrink = min(1.0, max(1.0, width - gaps) / sum(tab_widths))
        for index, ((value, _), label) in enumerate(zip(_SECTION_TABS, labels)):
            if index:
                imgui.same_line(0.0, gap)
            if Button(self._gallery_style(value == self.section, navigation=True),
                      f"##PromptOptSection_{value}").size(tab_widths[index] * shrink, height).render(label):
                self.section = value

    def _draw_browser_bar(self, draft: OptimizationDraft) -> None:
        width = imgui.get_content_region_avail()[0]
        gap = imgui.get_style().item_spacing[0]
        height = imgui.get_frame_height()
        tabs = [
            ("all", _T("Writing Reference")),
            ("selected", _T("Selected Points")),
            ("history", _T("Optimization History")),
        ]
        current = "history" if self.page == _PAGE_HISTORY else (
            "selected" if self.gallery_selected_only else "all"
        )
        tab_widths = [imgui.calc_text_size(label)[0] + 20.0 * GLOBAL_SCALE
                      for _, label in tabs]
        natural = sum(tab_widths) + gap * 2.0
        if natural > width:
            tabs = [("all", _T("Reference")), ("selected", _T("Selected Points")),
                    ("history", _T("History"))]
            tab_widths = [imgui.calc_text_size(label)[0] + 20.0 * GLOBAL_SCALE
                          for _, label in tabs]
            natural = sum(tab_widths) + gap * 2.0
        inline_search = width >= natural + gap + 220.0 * GLOBAL_SCALE
        nav_width = min(width, natural)
        available_tabs = max(1.0, nav_width - gap * 2.0)
        for index, (value, label) in enumerate(tabs):
            if index:
                imgui.same_line(0.0, gap)
            tab_w = available_tabs * tab_widths[index] / sum(tab_widths)
            if Button(self._gallery_style(value == current, navigation=True),
                      f"##PromptOptTab_{value}").size(tab_w, height).render(label):
                self.page = _PAGE_HISTORY if value == "history" else _PAGE_MAIN
                if value != "history":
                    self.gallery_selected_only = value == "selected"
                    self.editor_only = False
        if self.page == _PAGE_MAIN and (not self.editor_only or width >= 900.0 * GLOBAL_SCALE):
            if inline_search:
                imgui.same_line()
            input_scope = push_text_input()
            imgui.set_next_item_width(
                max(1.0, width - nav_width - gap) if inline_search else -1.0
            )
            _, self.gallery_search = imgui.input_text_with_hint(
                "##PromptOptGallerySearch", _T("Search points or example wording"),
                self.gallery_search,
            )
            input_scope.pop()
        imgui.spacing()

    def _filtered_gallery_items(self, draft, catalog):
        return self._gallery_entries_cache.entries(
            catalog, draft.selected, self.gallery_search, self.active_category_id,
            self.gallery_selected_only, _T, _translation_state(),
        )

    def _draw_main_page(self, app: "AIStudio", draft: OptimizationDraft) -> None:
        width, height = imgui.get_content_region_avail()
        gap = 20.0 * GLOBAL_SCALE
        wide = width >= 900.0 * GLOBAL_SCALE
        if wide:
            editor_w = min(380.0 * GLOBAL_SCALE, width * 0.35)
            library_w = width - editor_w - gap
            if imgui.begin_child("##PromptOptLibraryPane", (library_w, max(1.0, height))):
                self._draw_library(app, draft)
            imgui.end_child()
            imgui.same_line(0.0, gap)
            theme = get_theme()
            imgui.push_style_color(imgui.Col.CHILD_BG, theme.palette.surface)
            imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, theme.radius.card)
            imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (16.0 * GLOBAL_SCALE,) * 2)
            if imgui.begin_child("##PromptOptEditorPane", (0.0, max(1.0, height)),
                                 imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING):
                self._draw_editor(app, draft)
            imgui.end_child()
            imgui.pop_style_var(2)
            imgui.pop_style_color()
        elif self.editor_only:
            if self._draw_back_row(_T("Back to point library")):
                self.editor_only = False
            self._draw_editor(app, draft)
        else:
            footer_h = imgui.get_frame_height() + imgui.get_style().item_spacing[1]
            if imgui.begin_child("##PromptOptLibraryPane", (0.0, -footer_h)):
                self._draw_library(app, draft)
            imgui.end_child()
            label = _T("Edit and optimize prompt")
            if draft.total_points():
                label += "  ·  " + _T("Selected {count}").format(count=draft.total_points())
            self._gallery_style()
            if Button(self._gallery_styles[2], "##PromptOptOpenEditor").size(
                -1.0, imgui.get_frame_height()
            ).render(label):
                self.editor_only = True

    def _draw_library(self, app: "AIStudio", draft: OptimizationDraft) -> None:
        self._sync_prompt_drag_state()
        theme = get_theme()
        try:
            catalog = self.points.catalog(draft.mode)
        except Exception as exc:
            self._wrapped_colored_text(str(exc), theme.palette.danger)
            return
        width, height = imgui.get_content_region_avail()
        compact = height < 300.0 * GLOBAL_SCALE
        row_h = imgui.get_frame_height()
        gap = 6.0 * GLOBAL_SCALE
        pad = 12.0 * GLOBAL_SCALE
        used = 0.0
        regular_style = self._gallery_style()
        selected_style = self._gallery_style(True, navigation=True)
        points = self.points
        read_only = points.read_only()
        self.points.prune_selection(draft, catalog)
        active_category = next((category for category in catalog.categories
                                if category.id == self.active_category_id), None)
        if active_category is None:
            self.active_category_id = ""
        categories = [("", _T("All"))] + [
            (category.id, display_text(category.label, category.origin)) for category in catalog.categories
        ]
        if compact:
            current_label = next((label for ident, label in categories
                                  if ident == self.active_category_id), _T("All"))
            imgui.set_next_item_width(width * .5)
            if imgui.begin_combo("##PromptOptCompactCategory", current_label):
                for category_id, label in categories:
                    if imgui.selectable(label, category_id == self.active_category_id)[0]:
                        self.active_category_id = category_id
                imgui.end_combo()
        else:
            row_x = imgui.get_cursor_pos_x()
            add_label = "+ " + _T("Group")
            for category_id, label in categories + [(None, add_label)]:
                chip_w = min(width, imgui.calc_text_size(label)[0] + pad * 2.0)
                if used and used + gap + chip_w <= width:
                    imgui.same_line(0.0, gap)
                    used += gap
                else:
                    used = 0.0
                if category_id is None:
                    imgui.begin_disabled(read_only)
                    if Button(regular_style, "##PromptOptAddCategory").size(chip_w, row_h).render(label):
                        points.start_new_category(draft.mode)
                    imgui.end_disabled()
                elif Button(
                    selected_style if category_id == self.active_category_id else regular_style,
                    f"##PromptOptCategory_{category_id or 'all'}",
                ).size(chip_w, row_h).render(label):
                    self.active_category_id = category_id
                used += chip_w
            if active_category is not None and active_category.origin == ITEM_ORIGIN_USER and not read_only:
                rename, delete = draw_row_actions(
                    regular_style, "##PromptOptRenameCategory", "##PromptOptDeleteCategory",
                    _T("Rename Group"), _T("Delete Group"), row_x, width, used,
                )
                if rename:
                    points.start_rename_category(draft.mode, active_category)
                if delete:
                    points.request_delete_category(draft.mode, active_category)
        if points.category_form is not None and points.category_form.mode == draft.mode:
            points.draw_category_form(app)

        entries = self._filtered_gallery_items(draft, catalog)
        filter_key = (draft.mode, self.active_category_id, self.gallery_search,
                      self.gallery_selected_only, tuple(entry.id for _, entry in entries))
        reset_scroll = filter_key != self._gallery_filter_key
        self._gallery_filter_key = filter_key
        if compact:
            imgui.same_line()
        else:
            imgui.spacing()
        count_label = _T("{count} points available").format(count=len(entries))
        if draft.selected and not compact:
            count_label += "  ·  " + _T("Selected {count}").format(count=draft.total_points())
        count_x = imgui.get_cursor_pos_x()
        imgui.align_text_to_frame_padding()
        self._muted_text(count_label)
        if not compact:
            show_clear = bool(draft.selected)
            add_label = "+ " + _T("Add Point")
            clear_label = _T("Clear")
            add_w = imgui.calc_text_size(add_label)[0] + pad * 2.0
            clear_w = imgui.calc_text_size(clear_label)[0] + pad * 2.0
            buttons_w = add_w + (gap + clear_w if show_clear else 0.0)
            if imgui.calc_text_size(count_label)[0] + buttons_w + gap < width:
                imgui.same_line(0.0, gap)
                imgui.set_cursor_pos_x(count_x + max(0.0, width - buttons_w))
            imgui.begin_disabled(read_only)
            if Button(regular_style, "##PromptOptGalleryAddPoint").size(
                min(width, add_w), row_h
            ).render(add_label):
                points.start_new_point(draft.mode, self.active_category_id)
            imgui.end_disabled()
            if show_clear:
                imgui.same_line(0.0, gap)
                if Button(regular_style, "##PromptOptGalleryClear").size(
                    min(width, clear_w), row_h
                ).render(clear_label):
                    draft.selected.clear()
        imgui.spacing()
        if points.form is not None and points.form.mode == draft.mode:
            points.draw_point_form(app, catalog)
            return
        scope = push_scrollbar(theme.palette.bg_base)
        app.font_manager.push_h4_font(size_base=_BODY_FONT_SIZE)
        if imgui.begin_child("##PromptOptGalleryGrid", (0.0, 0.0)):
            if reset_scroll:
                imgui.set_scroll_y(0.0)
            if not entries:
                imgui.spacing()
                self._muted_text(_T("No selected points yet") if self.gallery_selected_only
                                 and not draft.selected else _T("No matching points"))
                imgui.text_wrapped(_T("Choose points from Writing Reference to guide the result.")
                                  if self.gallery_selected_only and not draft.selected
                                  else _T("Choose another category or try a different search."))
            available = max(1.0, imgui.get_content_region_avail()[0])
            columns, card_w = gallery_columns(available, GLOBAL_SCALE, compact=compact)
            card_gap = 16.0 * GLOBAL_SCALE
            line_h = imgui.get_text_line_height()
            card_h = (line_h * 2.5 + 24.0 * GLOBAL_SCALE if compact
                      else card_w * 4.0 / 3.0 + line_h * 2.0 + 29.0 * GLOBAL_SCALE)
            origin = imgui.get_cursor_screen_pos()
            # Style alpha is live (for example during shell fades), unlike theme colors.
            colors = tuple(imgui.get_color_u32(color) for color in self._card_colors)
            # Only visible cards request images and draw their wording examples.
            for index, (category, entry) in enumerate(entries):
                row, col = divmod(index, columns)
                imgui.set_cursor_screen_pos((origin[0] + col * (card_w + card_gap),
                                             origin[1] + row * (card_h + card_gap)))
                self._draw_point_card(app, draft, category, entry, card_w,
                                      card_h, line_h, theme, colors, compact,
                                      catalog=catalog, editable=not read_only)
            rows = (len(entries) + columns - 1) // columns
            if rows:
                imgui.set_cursor_screen_pos((origin[0], origin[1] + rows * (card_h + card_gap) - card_gap))
                imgui.dummy((1.0, 1.0))
        imgui.end_child()
        app.font_manager.pop_font()
        scope.pop()

    def _sync_prompt_drag_state(self) -> None:
        """Clear a source left behind after its card scrolled out of view."""

        if not self._prompt_drag_active_id:
            return
        button = getattr(imgui, "MouseButton", None)
        left = getattr(button, "LEFT", 0)
        is_down = bool(getattr(imgui, "is_mouse_down", lambda *_: True)(left))
        is_released = bool(getattr(imgui, "is_mouse_released", lambda *_: False)(left))
        if not is_down and not is_released:
            self._prompt_drag_active_id = ""
            self.prompt_drag_state = "idle"
            self.prompt_drag_count = 0
            self.prompt_drag_payload_id = ""
            self.prompt_drag_preview_text = ""

    def _draw_point_card(self, app, draft, category, entry, width,
                         card_h, line_h, theme, colors, compact=False,
                         *, catalog=None, editable: bool = False) -> None:
        if catalog is None:
            # Keep the presentation method callable by existing Blender-free
            # tests and older extensions that use the original signature.
            catalog = self.points.catalog(draft.mode)
        # Later items (the hover edit button) may take the hover from the card.
        imgui.set_next_item_allow_overlap()
        item = self._hit.open(f"##PromptOptPoint_{entry.id}", (width, card_h))
        if not imgui.is_item_visible():
            return
        selected = entry.id in draft.selected
        # Build the drag payload from the pre-click selection. A selected card
        # carries the whole bundle; an unselected card carries itself.
        selection_resolver = globals().get("_prompt_drag_selection")
        drag_selection = (selection_resolver(draft.selected, entry.id)
                          if callable(selection_resolver)
                          else ({str(entry.id)} if entry.id not in draft.selected else set(draft.selected)))
        draw_drag = getattr(self, "_draw_prompt_drag_source", None)
        drag_suppresses_click = bool(draw_drag and draw_drag(
            app, catalog, draft, drag_selection,
            source_key=f"point:{entry.id}",
        ))
        if item.clicked and not drag_suppresses_click:
            self._toggle_point(draft, category.id, entry.id)
            selected = entry.id in draft.selected
        surface, hovered, border, accent, muted, on_accent, image_tint = colors
        # The edit button takes the hover from the hit item; the card stays lit under it.
        card_hovered = item.state.hovered or mouse_hovering_rect(
            item.pmin, item.pmax, allow_when_blocked_by_active_item=True)
        pad = 12.0 * GLOBAL_SCALE
        x, y = item.pmin[0] + pad, item.pmin[1] + pad
        right = item.pmax[0] - pad
        draw_smooth_rect_filled(
            item.dl, item.pmin, item.pmax,
            hovered if selected or card_hovered else surface,
            theme.radius.card, target="surfaces",
        )
        if compact:
            cover_h = card_h - pad * 2.0
            cover_min = (x, y)
            cover_max = (x + cover_h * .8, y + cover_h)
            x = cover_max[0] + pad
            corners = imgui.DrawFlags.ROUND_CORNERS_ALL
        else:
            cover_min = item.pmin
            cover_max = (item.pmax[0], item.pmin[1] + width * 4.0 / 3.0)
            y = cover_max[1] + pad
            corners = imgui.DrawFlags.ROUND_CORNERS_TOP
        texture, aspect = _point_cover(draft.mode, category, entry)
        target_aspect = ((cover_max[0] - cover_min[0])
                         / (cover_max[1] - cover_min[1]))
        if aspect > target_aspect:
            visible = target_aspect / aspect
            uv0, uv1 = ((1.0 - visible) * .5, 0.0), ((1.0 + visible) * .5, 1.0)
        else:
            visible = aspect / target_aspect
            uv0, uv1 = (0.0, (1.0 - visible) * .5), (1.0, (1.0 + visible) * .5)
        item.dl.add_image_rounded(texture, cover_min, cover_max,
                                   uv0, uv1, image_tint, theme.radius.card, corners)
        if draft.mode == "image" and category.id == "composition" and entry.id == "rule_of_thirds":
            _draw_thirds_grid(item.dl, cover_min, cover_max)
        badge_r = 9.0 * GLOBAL_SCALE
        center = (right - badge_r, item.pmin[1] + pad + line_h * 0.5)
        item.dl.add_circle_filled(center, badge_r, accent if selected else surface)
        ink = on_accent if selected else muted
        if selected:
            item.dl.add_polyline([
                (center[0] - badge_r * .45, center[1]),
                (center[0] - badge_r * .12, center[1] + badge_r * .33),
                (center[0] + badge_r * .48, center[1] - badge_r * .33),
            ], ink, imgui.DrawFlags.NONE, 1.8 * GLOBAL_SCALE)
        else:
            item.dl.add_line((center[0] - badge_r * .4, center[1]),
                             (center[0] + badge_r * .4, center[1]), ink, GLOBAL_SCALE)
            item.dl.add_line((center[0], center[1] - badge_r * .4),
                             (center[0], center[1] + badge_r * .4), ink, GLOBAL_SCALE)
        title_right = right - badge_r * 3.0 if compact else right
        category_label = display_text(category.label, category.origin)
        category_w = imgui.calc_text_size(category_label)[0]
        label_gap = 8.0 * GLOBAL_SCALE
        category_x = max(x, title_right - category_w)
        draw_ellipsized_text(item.dl, (x, y), (max(x, category_x - label_gap), y + line_h),
                            display_text(entry.label, entry.origin), theme.palette.text)
        draw_ellipsized_text(item.dl, (category_x, y), (title_right, y + line_h),
                            category_label, theme.palette.text_muted)
        y += line_h + 5.0 * GLOBAL_SCALE
        example = display_text(entry.example or entry.note, entry.origin)
        draw_ellipsized_text(item.dl, (x, y), (right, y + line_h),
                            " ".join(example.splitlines()), theme.palette.text)
        if selected or card_hovered:
            item.dl.add_rect(item.pmin, item.pmax, accent if selected else border,
                             theme.radius.card, 0, 1.5 * GLOBAL_SCALE)
        if item.state.hovered:
            draw_item_tooltip(app, display_text(entry.label, entry.origin),
                              (display_text(entry.note, entry.origin), example),
                              hover_key=f"prompt_opt_point_{entry.id}")
        if editable and card_hovered:
            icon_w = 26.0 * GLOBAL_SCALE
            imgui.set_cursor_screen_pos((center[0] - badge_r - 4.0 * GLOBAL_SCALE - icon_w,
                                         center[1] - icon_w * 0.5))
            if IconButton(self.presets._icon_style(), f"##PromptOptEditPoint_{entry.id}").size(
                icon_w, icon_w
            ).icon_size(16.0 * GLOBAL_SCALE).render(material_icon("edit")):
                self.points.start_edit_point(draft.mode, category, entry)
            draw_item_tooltip(app, _T("Edit"), hover_key=f"prompt_opt_edit_{entry.id}")

    def _draw_editor(self, app: "AIStudio", draft: OptimizationDraft) -> None:
        app.font_manager.push_h4_font(size_base=_BODY_FONT_SIZE)
        try:
            self._draw_editor_body(app, draft)
        finally:
            app.font_manager.pop_font()

    def _draw_editor_body(self, app: "AIStudio", draft: OptimizationDraft) -> None:
        theme = get_theme()
        imgui.text(_T("Prompt Editor"))
        imgui.spacing()
        row_h = imgui.get_frame_height()
        footer_h = row_h + imgui.get_style().item_spacing[1]
        scrollbar_scope = push_scrollbar(theme.palette.bg_base)
        if imgui.begin_child("##PromptOptMainBody", (0.0, -footer_h)):
            self._draw_model_row(app)
            imgui.spacing()
            self._muted_text(_T("Original Prompt"))
            line_h = imgui.get_text_line_height()
            input_scope = push_text_input()
            imgui.input_text_multiline(
                "##PromptOptSource", draft.source_prompt,
                (-1.0, line_h * 3.0),
                imgui.InputTextFlags.READ_ONLY | imgui.InputTextFlags.WORD_WRAP,
            )
            input_scope.pop()
            if not draft.source_prompt:
                self._draw_input_hint(_T("(Empty prompt)"))
            imgui.spacing()
            self._muted_text(_T("Optimization Direction (optional)"))
            input_scope = push_text_input()
            changed, value = imgui.input_text_multiline(
                "##PromptOptDirection", draft.direction, (-1.0, line_h * 2.6),
                imgui.InputTextFlags.WORD_WRAP,
            )
            input_scope.pop()
            if changed:
                draft.direction = value
            if not draft.direction:
                self._draw_input_hint(_T("E.g. side lighting, with the background out of focus"))
            imgui.spacing()
            self.presets.draw_rules_editor(app, draft)
            imgui.spacing()
            self._draw_selection_summary(app, draft)
            imgui.spacing()
            self._draw_result_header(app, draft)
            if draft.optimized_text.strip() and draft.result_is_stale:
                self._wrapped_colored_text(
                    _T("Based on previous inputs. You can optimize again or replace the current prompt."),
                    theme.palette.warning,
                )
            if draft.pending_result is not None:
                self._wrapped_colored_text(
                    _T("A new result is ready. Your preview edits have been kept."),
                    theme.palette.warning,
                )
                if Button(self._gallery_style(), "##PromptOptUsePending").size(
                    -1.0, row_h
                ).render(_T("Replace Preview with New Result")):
                    self._use_pending_result(draft)
                if Button(self._gallery_style(), "##PromptOptKeepEdits").size(
                    -1.0, row_h
                ).render(_T("Keep My Edits")):
                    draft.pending_result = None
            if draft.running:
                self._muted_text(_T("Optimizing") + "." * (1 + int(time.monotonic() * 2.5) % 3))
            if draft.last_error:
                self._wrapped_colored_text(_T(draft.last_error), theme.palette.danger)
            if draft.history_warning:
                self._wrapped_colored_text(f"{_T('History save failed')}: {draft.history_warning}",
                                           theme.palette.warning)
            # Fill the remaining viewport without using scroll-dependent available
            # height; long selections keep a minimum editor and scroll as one body.
            remaining = (imgui.get_window_height() - imgui.get_style().window_padding[1]
                         - imgui.get_cursor_pos_y())
            input_scope = push_text_input()
            changed, value = imgui.input_text_multiline(
                "##PromptOptResult", draft.optimized_text,
                (-1.0, max(line_h * 5.0, remaining)),
                imgui.InputTextFlags.WORD_WRAP,
            )
            input_scope.pop()
            if changed:
                draft.edit_result(value)
            self._draw_prompt_drag_source(
                app,
                self.points.catalog(draft.mode),
                draft,
                draft.selected,
                source_key="optimized-result",
                optimized=True,
            )
            if not draft.optimized_text and not draft.running:
                self._draw_input_hint(_T("Optimize to see the result; edit it before applying"))
        imgui.end_child()
        scrollbar_scope.pop()
        self._draw_main_footer(app, draft)

    def _draw_selection_summary(self, app: AIStudio, draft: OptimizationDraft) -> None:
        width = imgui.get_content_region_avail()[0]
        self._muted_text(_T("Selected {count}").format(count=draft.total_points()))
        if not draft.selected:
            self._wrapped_colored_text(_T("Choose points from Writing Reference to guide the result."),
                                       get_theme().palette.text_disabled)
            return
        label = _T("Clear")
        clear_w = imgui.calc_text_size(label)[0] + 20.0 * GLOBAL_SCALE
        if width > clear_w + 130.0 * GLOBAL_SCALE:
            imgui.same_line(max(0.0, width - clear_w))
        if Button(self._gallery_style(), "##PromptOptClearPoints").size(
            min(width, clear_w), imgui.get_frame_height()
        ).render(label):
            draft.selected.clear()
        catalog = self.points.catalog(draft.mode)
        gap, used = 6.0 * GLOBAL_SCALE, 0.0
        chip_h = imgui.get_frame_height()
        style = self._gallery_style(True)
        for category in catalog.categories:
            for entry in category.items:
                if entry.id not in draft.selected:
                    continue
                label = display_text(entry.label, entry.origin) + "  ×"
                chip_w = min(width, imgui.calc_text_size(label)[0] + 20.0 * GLOBAL_SCALE)
                if used and used + gap + chip_w <= width:
                    imgui.same_line(0.0, gap)
                    used += gap
                else:
                    used = 0.0
                clicked = Button(style, f"##PromptOptRemove_{entry.id}").size(chip_w, chip_h).render(label)
                button_hovered = imgui.is_item_hovered()
                draw_drag = getattr(self, "_draw_prompt_drag_source", None)
                drag_suppresses_click = bool(draw_drag and draw_drag(
                    app, catalog, draft, draft.selected,
                    source_key=f"selected:{entry.id}",
                ))
                if clicked and not drag_suppresses_click:
                    draft.selected.discard(entry.id)
                elif button_hovered:
                    self._draw_selected_preview(app, draft.mode, category, entry)
                used += chip_w

    def _draw_selected_preview(
        self, app: AIStudio, mode: str, category: CatalogCategory, entry: CatalogItem,
    ) -> None:
        """Queue a preview only for a hoverable selected chip, respecting overlays."""
        title = (display_text(entry.label, entry.origin) + "  ·  "
                 + display_text(category.label, category.origin))
        note = display_text(entry.note, entry.origin)
        example = display_text(entry.example, entry.origin) if entry.example else ""

        def draw() -> None:
            # Texture work waits until the preview actually opens.
            cover, aspect = _point_cover(mode, category, entry)
            app.font_manager.push_h4_font(size_base=_BODY_FONT_SIZE)
            try:
                with tooltip_window():
                    padding_x = imgui.get_style().window_padding[0]
                    width_limit = max(1.0, min(600.0 * GLOBAL_SCALE,
                        app.screen_width - 40.0 * GLOBAL_SCALE - padding_x * 2.0))
                    preview_w = min(240.0 * GLOBAL_SCALE, width_limit)
                    preview_h = min(preview_w / aspect, app.screen_height * 0.38)
                    preview_w = preview_h * aspect
                    # Text owns the popup width; image sizing must not force wrapping.
                    natural_width = max(imgui.calc_text_size(line)[0]
                                        for line in (title, note, example))
                    content_width = min(width_limit, max(preview_w, natural_width))
                    content_x = imgui.get_cursor_pos_x()
                    imgui.dummy((content_width, 0.0))
                    imgui.push_text_wrap_pos(content_x + content_width)
                    try:
                        imgui.text_wrapped(title)
                        imgui.set_cursor_pos_x(content_x + (content_width - preview_w) * 0.5)
                        imgui.image(cover, (preview_w, preview_h))
                        if mode == "image" and category.id == "composition" and entry.id == "rule_of_thirds":
                            _draw_thirds_grid(imgui.get_window_draw_list(),
                                              imgui.get_item_rect_min(), imgui.get_item_rect_max())
                        imgui.set_cursor_pos_x(content_x)
                        imgui.text_wrapped(note)
                        if example and example != note:
                            imgui.spacing()
                            imgui.text_wrapped(example)
                    finally:
                        imgui.pop_text_wrap_pos()
            finally:
                app.font_manager.pop_font()

        request_custom_hover(draw)

    def _draw_result_header(self, app: "AIStudio", draft: OptimizationDraft) -> None:
        theme = get_theme()
        row_width = imgui.get_content_region_avail()[0]
        self._muted_text(_T("Optimized Result"))
        if not draft.optimized_text.strip():
            return
        button = theme.controls.buttons.default
        copy_label = _T("Copy")
        pad_x = theme.spacing.card_padding[0]
        copy_w = imgui.calc_text_size(copy_label)[0] + pad_x * 1.6
        imgui.same_line(max(0.0, row_width - copy_w))
        if (
            Button(
                text_button_style(button.fill, button.label, rounding=theme.radius.control_inner),
                "##PromptOptCopyResult",
            )
            .size(copy_w, imgui.get_frame_height() * 0.85)
            .render(copy_label)
        ):
            imgui.set_clipboard_text(draft.optimized_text)
            app.push_success_message(_T("Copied to clipboard"))

    def _draw_model_row(self, app: "AIStudio") -> None:
        config = get_shared_config()
        selected = config.model_service_settings()["overrides"].get("optimizer", "")
        changed, key = self._model_picker.draw(config, selected,
            width=imgui.get_content_region_avail()[0], height=imgui.get_frame_height())
        if changed:
            try:
                _store_default_model(key)
            except ValueError as exc:
                app.push_error_message(_T(str(exc)))
        self._muted_text(effective_label(config, "optimizer"))
        if CustomWidgets.button(_T("Models & Services")):
            app.settings_panel.open_unified("generation")

    def _draw_main_footer(self, app: "AIStudio", draft: OptimizationDraft) -> None:
        self._gallery_style()
        primary = self._gallery_styles[2]
        neutral = self._gallery_styles[1]
        button_h = imgui.get_frame_height()
        target_current = self._target_is_current(app, draft)
        can_apply = (target_current and not draft.running
                     and bool(draft.optimized_text.strip()))
        replace_current = bool(draft.optimized_text.strip()) and draft.result_is_stale
        start_label = (_T("Optimizing...") if draft.running else
                       _T("Optimize Again") if draft.optimized_text.strip() else _T("Start Optimization"))
        width = imgui.get_content_region_avail()[0]
        gap = imgui.get_style().item_spacing[0]
        button_w = max(1.0, (width - gap) * 0.5)
        imgui.begin_disabled(draft.running or not target_current or draft.pending_result is not None)
        if Button(neutral if can_apply else primary, "##PromptOptStart").size(
            button_w, button_h
        ).render(start_label):
            self._start_optimize(app, draft)
        imgui.end_disabled()
        imgui.same_line(0.0, gap)
        imgui.begin_disabled(not can_apply)
        if Button(primary if can_apply else neutral, "##PromptOptApply").size(
            button_w, button_h
        ).render(_T("Replace Current Prompt") if replace_current else _T("Apply to Prompt")):
            self._apply_text(app, draft, draft.optimized_text, record_id=draft.result_record_id,
                             replace_current=replace_current)
        imgui.end_disabled()

    # History retains its editable-result and explicit-apply boundaries.

    def _draw_history_page(self, app: "AIStudio", draft: OptimizationDraft) -> None:
        theme = get_theme()
        if self._draw_back_row(_T("History")):
            self.page = _PAGE_MAIN
            return
        imgui.spacing()

        try:
            snapshot = self.service.store.load()
            self.history_error = ""
        except Exception as exc:
            snapshot = None
            self.history_error = str(exc)
        if snapshot is None:
            self._wrapped_colored_text(self.history_error, theme.palette.danger)
            return

        scrollbar_scope = push_scrollbar(theme.palette.bg_base)
        if imgui.begin_child(
            "##PromptOptHistoryBody",
            (0.0, 0.0),
            imgui.ChildFlags.NONE,
            imgui.WindowFlags.ALWAYS_VERTICAL_SCROLLBAR,
        ):
            if snapshot.read_only:
                imgui.text_wrapped(
                    _T("Prompt history was created by a newer add-on version and is read-only.")
                )
            if not snapshot.items:
                self._muted_text(_T("No optimization history yet"))
            for record in snapshot.items:
                self._draw_history_row(app, draft, record)
        imgui.end_child()
        scrollbar_scope.pop()

    def _draw_history_row(
        self,
        app: "AIStudio",
        draft: OptimizationDraft,
        record: HistoryRecord,
    ) -> None:
        theme = get_theme()
        scale = GLOBAL_SCALE
        row_h = 46.0 * scale
        expanded = self.history_selected_id == record.id

        item = self._hit.open(f"##PromptOptHistory_{record.id}", (-1.0, row_h))
        draw_list = item.dl
        fill = (
            theme.palette.surface_hovered
            if (item.state.hovered or expanded)
            else theme.palette.surface
        )
        draw_smooth_rect_filled(
            draw_list,
            item.pmin,
            item.pmax,
            imgui.get_color_u32(fill),
            theme.radius.card,
            target="surfaces",
        )
        icon_size = 18.0 * scale
        icon_min = (
            item.pmin[0] + 10.0 * scale,
            (item.pmin[1] + item.pmax[1]) * 0.5 - icon_size * 0.5,
        )
        draw_centered_icon(
            draw_list,
            icon_min,
            (icon_min[0] + icon_size, icon_min[1] + icon_size),
            _MODE_ICONS.get(record.mode, "history/cat_all"),
            (icon_size, icon_size),
            (1.0, 1.0, 1.0, 1.0),
        )
        text_x = icon_min[0] + icon_size + 10.0 * scale
        text_max_x = item.pmax[0] - 10.0 * scale
        line_h = imgui.get_text_line_height()
        snippet = _first_line(record.optimized_text) or _first_line(record.source_prompt)
        draw_ellipsized_text(
            draw_list,
            (text_x, item.pmin[1] + 5.0 * scale),
            (text_max_x, item.pmin[1] + 5.0 * scale + line_h),
            snippet,
            imgui.get_style_color_vec4(imgui.Col.TEXT),
        )
        app.font_manager.push_h4_font(size_base=_BODY_FONT_SIZE)
        meta_parts = [_format_history_time(record.created_at), _T(_MODE_LABELS.get(record.mode, record.mode))]
        if record.applied:
            meta_parts.append(_T("Applied"))
        meta_h = imgui.get_text_line_height()
        draw_ellipsized_text(
            draw_list,
            (text_x, item.pmax[1] - 5.0 * scale - meta_h),
            (text_max_x, item.pmax[1] - 5.0 * scale),
            "  ".join(meta_parts),
            theme.palette.accent if record.applied else theme.palette.text_muted,
        )
        app.font_manager.pop_font()
        if item.clicked:
            self.history_selected_id = "" if expanded else record.id

        if not expanded:
            return

        imgui.indent(12.0 * scale)
        line_height = imgui.get_text_line_height()
        self._muted_text(_T("Original Prompt"))
        input_scope = push_text_input()
        imgui.input_text_multiline(
            f"##PromptOptHistorySource_{record.id}",
            record.source_prompt,
            (-1.0, line_height * 3.0),
            imgui.InputTextFlags.READ_ONLY | imgui.InputTextFlags.WORD_WRAP,
        )
        input_scope.pop()
        self._muted_text(_T("Optimized Result"))
        final_text = record.final_text if record.final_text else record.optimized_text
        input_scope = push_text_input()
        imgui.input_text_multiline(
            f"##PromptOptHistoryResult_{record.id}",
            final_text,
            (-1.0, line_height * 4.0),
            imgui.InputTextFlags.READ_ONLY | imgui.InputTextFlags.WORD_WRAP,
        )
        input_scope.pop()

        primary = theme.controls.buttons.primary
        apply_label = _T("Replace Current Prompt")
        pad_x = theme.spacing.card_padding[0]
        apply_w = imgui.calc_text_size(apply_label)[0] + pad_x * 2.4
        imgui.begin_disabled(draft.running or not self._target_is_current(app, draft))
        if (
            Button(
                text_button_style(primary.fill, primary.label, rounding=theme.radius.pill),
                f"##PromptOptHistoryApply_{record.id}",
            )
            .size(apply_w, imgui.get_frame_height())
            .render(apply_label)
        ):
            self._apply_text(app, draft, final_text, record_id=record.id, replace_current=True)
        imgui.end_disabled()
        imgui.unindent(12.0 * scale)
        imgui.spacing()


def _point_cover(mode: str, category: CatalogCategory, entry: CatalogItem) -> tuple[int, float]:
    """Texture and aspect of a point card: the user's library image, else the packaged artwork."""
    custom = image_asset(entry.image_asset_id, library_assets()) if entry.image_asset_id else None
    if custom is not None:
        texture = reference_texture(custom)
        info = TexturePool.get_tex(texture)
        return texture, (info.width / max(info.height, 1) if info else 1.0)
    cover, aspect = item_cover(mode, category.id, entry.id)
    return TexturePool.get_tex_id(cover), aspect
