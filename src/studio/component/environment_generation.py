"""Side-rail tool that turns a prompt into a seamless panoramic world environment."""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from slimgui import imgui

from ..agent.project_context import capture_guard
from ..clients.history.media import history_media_root
from ..config.model_config import ModelConfig
from ..core.common import GenerationType
from ..core.exception import TranslatableExceptionMixin
from ..core.generation_placeholders import SWITCH
from ..core.generation_state import ToolState
from ..core.pricing import PriceAmount, PricingService, price_amount, round_price
from ..descriptors.images import AppHelperDraw
from ..generation import GenerationService
from ..gui.app.style_scopes import push_panel_body, push_scrollbar
from ..gui.app.themes import get_theme
from ..gui.asset_browser_chrome import draw_browser_button
from ..gui.controls import (Box, BoxStyle, Dropdown, IconButton, Toggle, decorated_control_metrics, dropdown_style,
                            icon_button_style)
from ..gui.display_scale import ui_unit
from ..gui.generation_controls import (GenerationBatchCount, GenerationSubmitButton, PlaceholderToggle,
                                      clamp_batch_count, draw_generation_model_dropdown, generation_submit_label)
from ..gui.material_symbols import material_icon
from ..gui.texture import TexturePool
from ..gui.tooltip import hover_rect
from ..gui.widgets import DEFAULT_CHILD_FLAGS, with_child
from ..gui.window_bounds import get_viewport_safe_rect
from ..environment import panorama
from ..environment.pipeline import PANORAMA_ASPECT, EnvironmentJob, EnvironmentJobCancelled, EnvironmentPipeline
from ..environment.references import (drop_mentions, expand_mentions, from_optimizer_markers, to_optimizer_markers,
                                      unknown_mentions)
from ..image_edit.description_input import draw_description_input
from ..image_edit.local_ai.catalog import DEFAULT_UPSCALE_MODEL
from ..image_edit.local_ai.service import LocalAIService, can_upscale
from ..image_edit.local_ai_card import ProgressCard
from ..image_edit.local_ai_ui import LocalAITools
from ..panels.channel_filter_panel import ChannelFilterPanel
from ..panels.types import AIStudioPanelType
from ..prompt_optimizer.ui import PromptTarget
from ...i18n import _T
from ...logger import logger
from ...utils.world import apply_image_as_world_hdri
from .reference_image_strip import ReferenceImageStrip, ReferenceStripHooks

if TYPE_CHECKING:
    from ..gui.app.themes import Theme
    from ..gui.controls import IconButtonStyle
    from ..panels.app import AIStudio

_PREFERRED_MODEL = "GPT-Image2"
# GPT image models follow the equirectangular format reliably enough for panoramas even without a 2:1 ratio; any
# other image model qualifies once it lists 2:1 or a ratio close enough to stretch to it (``_PANORAMA_ASPECTS``).
_MODEL_PREFIX = "gpt-image"
# Ratios a panorama is made at: 2:1 itself, or 21:9 stretched to the 2:1 frame.
_PANORAMA_ASPECTS = (PANORAMA_ASPECT, "21:9")
_PREFERRED_RESOLUTION = "2K"
_MODEL_REFRESH_SECONDS = 2.0
_MAX_CONCURRENT_JOBS = 4
# The placeholder switch's hover text here: a panorama has no box, the switch says whether it replaces the world's.
_PLACEHOLDER_TIPS = ("Placeholder: on. The finished panorama replaces the world's environment texture.",
                     "Placeholder: off. The panorama goes to the generation history only.")


@dataclass(frozen=True)
class _Job:
    """A running panorama job: whether it replaces the world's environment texture (the placeholder switch when it
    was submitted) and the guard that tells whether the same Blender file is still open."""
    future: Future[Path]
    replace: bool
    guard: Callable[[], bool]
# Columns copied across the wrap before upscaling, so the model's border handling never touches the seam.
_UPSCALE_WRAP_COLUMNS = 32
# Key of this panel's inputs in the generation state store.
_STATE_KEY = "environment_generation"
# Ring width of the descriptor cards' default double-ring decoration.
_CARD_RING = 3.0
_HEADER_CONFIG = {"icon": material_icon("world_environment"), "title": "Panoramic environment", "label": "Panorama"}


def _aspect_options(config: ModelConfig) -> tuple[str, ...]:
    return tuple(str(option) for option in (config.get_parameter("aspect_ratio") or {}).get("options") or ())


def _panorama_capable(name: str, config: ModelConfig) -> bool:
    """Whether image model ``name`` can make a panorama: a GPT image model, or one that lists 2:1 or 21:9."""
    return name.lower().startswith(_MODEL_PREFIX) or any(
        aspect in _PANORAMA_ASPECTS for aspect in _aspect_options(config))


def _panorama_aspect(config: ModelConfig) -> str:
    """The model's ratio nearest 2:1; "Auto" lets the model choose when it lists no ratio."""
    return panorama.closest_aspect(_aspect_options(config)) or "Auto"


def _seam_aspect(config: ModelConfig) -> str:
    """The model's ratio nearest the square seam crop."""
    return panorama.closest_aspect(_aspect_options(config), target=1.0) or "Auto"


def _icon_size_for_cell(cell: float, icon_name: str) -> tuple[float, float]:
    """The icon scaled to fit ``cell`` at its texture's aspect."""
    tex = TexturePool.get_tex(TexturePool.get_tex_id(icon_name))
    if not tex or tex.width <= 0 or tex.height <= 0:
        return (0.0, 0.0)
    max_dim = float(max(tex.width, tex.height))
    return (cell * float(tex.width) / max_dim, cell * float(tex.height) / max_dim)


def _resolution_options(config: ModelConfig) -> tuple[str, ...]:
    return tuple(str(option) for option in (config.get_parameter("resolution") or {}).get("options") or ())


def _reference_limit(config: ModelConfig) -> int:
    """How many reference images the model takes; unknown capability means none."""
    limit = (config.get_parameter("reference_images") or {}).get("limit")
    return limit if type(limit) is int and limit > 0 else 0


class EnvironmentGenerationPanel:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self.prompt = ""
        self.model_name = ""
        self.ai_seam_repair = True
        self.local_upscale = True
        self.error = ""
        # Uploaded in this order as Image 1..N; the prompt @-mentions them by path.
        self.reference_paths: list[str] = []
        self._models: tuple[tuple[str, str], ...] = ()
        # Resolution picked per model; 2K until the user picks another.
        self._resolutions: dict[str, str] = {}
        self._models_at = 0.0
        self._dropdown = Dropdown(dropdown_style(), "##EnvironmentModelSelect")
        self._resolution_dropdown = Dropdown(dropdown_style(), "##EnvironmentResolution")
        self._channel_filter = ChannelFilterPanel(app, ident_suffix="Environment", anchor_to_trigger=True)
        self._repair_toggle = Toggle("##EnvironmentSeamRepair")
        self._submit_button = GenerationSubmitButton()
        self._placeholder_toggle = PlaceholderToggle("##EnvironmentPlaceholder", _PLACEHOLDER_TIPS)
        self._upscale_toggle = Toggle("##EnvironmentLocalUpscale")
        self._batch_control = GenerationBatchCount("##EnvironmentBatchCount")
        self._local_ai: LocalAIService | None = None
        self._download_card = ProgressCard()
        self._cancel = threading.Event()
        self._executor = ThreadPoolExecutor(max_workers=_MAX_CONCURRENT_JOBS, thread_name_prefix="environment-generation")
        self._jobs: list[_Job] = []
        self._optimizer_style_theme: Theme | None = None
        self._card_style_theme: Theme | None = None
        self._card_style: BoxStyle | None = None
        self._optimizer_style: IconButtonStyle | None = None
        # The prompt optimizer reads and writes this panel's prompt like a generation widget's.
        self._prompt_target = PromptTarget(panel=AIStudioPanelType.ENVIRONMENT_GENERATION.value, mode="image",
                                           identity=self._prompt_identity, read=self._read_optimizer_prompt,
                                           write=self._write_optimizer_prompt)
        self._references = ReferenceImageStrip(app, "EnvironmentReferences", ReferenceStripHooks(
            paths=self._reference_tuple, limit=self._model_reference_limit, add=self._add_references,
            remove=self._remove_reference, report=self.app.push_warning_message, visible=self._visible))
        self._restore()

    def _restore(self) -> None:
        """Inputs from the last session; the store keeps them across Blender restarts."""
        state = self.app.generation_state_store.tool_state(_STATE_KEY)
        prompt, model_name = state.get("prompt"), state.get("model_name")
        self.prompt = prompt if isinstance(prompt, str) else ""
        self.model_name = model_name if isinstance(model_name, str) else ""
        # Both on unless the user switched them off.
        self.ai_seam_repair = state.get("ai_seam_repair") is not False
        self.local_upscale = state.get("local_upscale") is not False
        count = state.get("count")
        self.batch_count = clamp_batch_count(int(count)) if isinstance(count, str) and count.isdigit() else 1
        resolutions = state.get("resolutions")
        if isinstance(resolutions, dict):
            self._resolutions = {str(name): value for name, value in resolutions.items() if isinstance(value, str)}
        saved = state.get("reference_paths")
        paths = [path for path in saved if isinstance(path, str) and path] if isinstance(saved, list) else []
        self.reference_paths = [path for path in dict.fromkeys(paths) if Path(path).is_file()]
        # A reference whose file is gone takes its mentions with it.
        self.prompt = drop_mentions(self.prompt, tuple(path for path in paths if path not in self.reference_paths))

    def _persist(self) -> None:
        state: ToolState = {"prompt": self.prompt, "model_name": self.model_name,
                            "ai_seam_repair": self.ai_seam_repair, "local_upscale": self.local_upscale,
                            "resolutions": dict(self._resolutions), "reference_paths": list(self.reference_paths),
                            "count": str(self.batch_count)}
        self.app.generation_state_store.save_tool_state(_STATE_KEY, state)

    def _prompt_identity(self) -> str:
        return f"environment:{self.model_name}"

    def _read_prompt(self) -> str:
        return self.prompt

    def _write_prompt(self, value: str) -> None:
        self.prompt = value
        self._persist()

    def _read_optimizer_prompt(self) -> str:
        """The optimizer sees mentions as its protected ``[#ImgN#]`` markers, so it keeps them intact."""
        return to_optimizer_markers(self.prompt, self._reference_tuple())

    def _write_optimizer_prompt(self, value: str) -> None:
        self._write_prompt(from_optimizer_markers(value, self._reference_tuple()))

    def _visible(self) -> bool:
        return self.app.active_panel == AIStudioPanelType.ENVIRONMENT_GENERATION

    def _reference_tuple(self) -> tuple[str, ...]:
        return tuple(self.reference_paths)

    def _model_reference_limit(self) -> int:
        try:
            return _reference_limit(self.app.model_registry.get_model(self.model_name))
        except (KeyError, ValueError):
            return 0

    def _add_references(self, paths: tuple[str, ...]) -> None:
        self.reference_paths.extend(path for path in paths if path not in self.reference_paths)
        self._persist()

    def _remove_reference(self, path: str) -> None:
        """Remove one reference and every @ mention of it; the others keep their mentions."""
        if path not in self.reference_paths:
            return
        self.reference_paths.remove(path)
        self.prompt = drop_mentions(self.prompt, (path,))
        self._persist()

    def _submit_blocker(self) -> str:
        """Why the current inputs cannot be submitted, or "" when they can."""
        if not self.prompt.strip():
            return _T("Please enter the prompt")
        if unknown_mentions(self.prompt, self._reference_tuple()):
            return _T("The prompt mentions a reference image that is no longer attached; remove the mention first")
        limit = self._model_reference_limit()
        if len(self.reference_paths) > limit:
            return _T("This model accepts at most {count} reference images; remove some first").format(count=limit)
        return ""

    @property
    def running(self) -> bool:
        return bool(self._jobs)

    def _refresh_models(self) -> None:
        """Available image models that can make a panorama (``_panorama_capable``); ratios other than 2:1 are
        stretched to the panorama frame."""
        registry = self.app.model_registry
        models = tuple((name, name) for name in self.app.get_available_models(GenerationType.IMAGE)
                       if registry.has_model(name) and _panorama_capable(name, registry.get_model(name)))
        self._models = models
        # An empty list (models still loading) must not clobber the restored choice.
        if models and all(name != self.model_name for name, _ in models):
            self.model_name = _PREFERRED_MODEL if any(name == _PREFERRED_MODEL for name, _ in models) else (
                models[0][0] if models else "")

    def _selected_config(self) -> ModelConfig | None:
        """The selected model as the selected provider configures it, or None while no model is available.

        The model list refreshes on a timer, so a registry reload (sign-in switch, model list update)
        can drop the selection between refreshes; refresh at once then instead of drawing a stale model.
        """
        registry = self.app.model_registry
        if self._models and not registry.has_model(self.model_name):
            self._refresh_models()
        if not self._models or not registry.has_model(self.model_name):
            return None
        return registry.get_model(self.model_name)

    def _resolution(self, config: ModelConfig) -> str:
        options = _resolution_options(config)
        chosen = self._resolutions.get(self.model_name, "")
        if chosen in options:
            return chosen
        if not options or _PREFERRED_RESOLUTION in options:
            return _PREFERRED_RESOLUTION
        return options[-1]

    def _price(self, resolution: str) -> PriceAmount | None:
        """Credits for one generation at ``resolution`` on the selected provider."""
        registry = self.app.model_registry
        channel = registry.get_channel(self.model_name, registry.get_selected_channel(self.model_name))
        price = price_amount(channel.price_config.get(resolution)) if channel is not None else None
        return price if price is not None else PricingService.get_instance().lookup_price(self.model_name, resolution)

    def _run_price(self, resolution: str) -> PriceAmount | None:
        """Credits for one panorama: AI seam repair is a second generation at the same price."""
        price = self._price(resolution)
        return round_price(price * 2) if price is not None and self.ai_seam_repair else price

    def _batch_price(self, resolution: str) -> PriceAmount | None:
        """Credits for one click: every run of the batch is charged."""
        price = self._run_price(resolution)
        return round_price(price * self.batch_count) if price is not None else None

    def _resolution_label(self, resolution: str) -> str:
        price = self._price(resolution)
        if price is None:
            return resolution
        return f"{resolution}  ·  " + _T("{credits} credits").format(credits=f"{price:g}")

    def _service(self) -> LocalAIService:
        if self._local_ai is None:
            self._local_ai = LocalAIService()
        return self._local_ai

    def _upscale_ready(self) -> bool:
        service = self._service()
        return service.supported and not service.missing(DEFAULT_UPSCALE_MODEL)

    def _ensure_upscale_model(self) -> None:
        """Download the runtime and the upscale model the first time local upscaling is switched on."""
        service = self._service()
        if service.supported and service.missing(DEFAULT_UPSCALE_MODEL) and not service.downloads.snapshot().active:
            service.download(DEFAULT_UPSCALE_MODEL)

    def _upscale(self, image: panorama.FloatImage) -> panorama.FloatImage:
        """Worker: local AI 2x, padded across the wrap so both edges are upscaled with their neighbours."""
        height, width = image.shape[:2]
        if not can_upscale(width + 2 * _UPSCALE_WRAP_COLUMNS, height):
            # Worker thread: Blender's translation is main-thread only, so _finish translates this msgid.
            raise ValueError("The upscaled panorama would exceed 8192 pixels")
        service = self._service()
        spec, path = service.model(DEFAULT_UPSCALE_MODEL)
        padded = panorama.wrap_pad(image, _UPSCALE_WRAP_COLUMNS)
        rgb = np.rint(np.clip(padded, 0.0, 1.0) * 255.0).astype(np.uint8)
        upscaled = service.engine().upscale2x(spec, path, rgb)
        return panorama.crop_wrap_pad(upscaled[..., :3].astype(np.float32) / 255.0, _UPSCALE_WRAP_COLUMNS * 2)

    def tick(self) -> None:
        if self.app.active_panel == AIStudioPanelType.ENVIRONMENT_GENERATION and time.monotonic() > self._models_at:
            self._models_at = time.monotonic() + _MODEL_REFRESH_SECONDS
            self._refresh_models()
        done = [job for job in self._jobs if job.future.done()]
        if not done:
            return
        self._jobs = [job for job in self._jobs if not job.future.done()]
        for job in done:
            self._finish(job)

    def _finish(self, job: _Job) -> None:
        """Replace the world's environment texture with one finished job's panorama (when its placeholder was on and
        the same file is open) or report its error; called by tick for each done job."""
        try:
            path = job.future.result()
        except EnvironmentJobCancelled:
            return
        except Exception as exc:
            logger.warning("Panoramic environment generation failed: %s", exc)
            # Worker errors carry msgids; translate on the main thread like push_error_message does.
            self.error = exc.format_message(_T) if isinstance(exc, TranslatableExceptionMixin) else _T(str(exc))
            self.app.push_error_message(exc)
            return
        if not job.replace or not job.guard():
            # The placeholder was off, or another Blender file is open: the panorama waits in the generation history.
            self.app.push_success_message(_T("Panorama saved to the generation history"))
            return
        apply_image_as_world_hdri(str(path))
        self.app.push_success_message(_T("Panoramic environment applied to the world"))

    def shutdown(self) -> None:
        self._references.close()
        self._cancel.set()
        self._executor.shutdown(wait=True, cancel_futures=True)
        if self._local_ai is not None:
            self._local_ai.close()

    @staticmethod
    def _log_stage(stage: str) -> None:
        logger.info("Panoramic environment generation: %s", stage)

    def _start(self, resolution: str, aspect: str, seam_aspect: str) -> None:
        upscale = self.local_upscale and self._upscale_ready()
        if self.local_upscale and not upscale:
            # On by default, so the model may never have been fetched: start it for later runs.
            self._ensure_upscale_model()
        references = self._reference_tuple()
        job = EnvironmentJob(prompt=expand_mentions(self.prompt, references), model_name=self.model_name,
                     resolution=resolution, ai_seam_repair=self.ai_seam_repair,
                     output_dir=history_media_root() / "environment", local_upscale=upscale, aspect_ratio=aspect,
                     seam_aspect_ratio=seam_aspect, reference_images=references)
        self.error = ""
        pipeline = EnvironmentPipeline(GenerationService.get_instance(), self._cancel, self._log_stage,
                               self._upscale if upscale else None)
        guard = capture_guard()
        for _ in range(self.batch_count):
            self._jobs.append(_Job(self._executor.submit(pipeline.run, job), SWITCH.enabled, guard))

    def draw(self) -> None:
        if self.app.active_panel != AIStudioPanelType.ENVIRONMENT_GENERATION:
            return
        theme = get_theme()
        # The image generator's chrome and body padding, so the panel family lines up.
        imgui.push_style_var_x(imgui.StyleVar.CELL_PADDING, theme.spacing.panel_header_cell_padding[0])
        imgui.push_style_var_y(imgui.StyleVar.ITEM_SPACING, 0)
        self.app.generation_panel.draw_panel_chrome(_HEADER_CONFIG, theme=theme)
        body_scope = push_panel_body()
        try:
            self._draw_body(theme)
        finally:
            body_scope.pop()
            imgui.pop_style_var(2)

    def _draw_body(self, theme: Theme) -> None:
        """Options scrolling above the pinned generate button; called by draw inside the panel body scope."""
        unit = ui_unit(self.app.screen_scale)
        width = imgui.get_content_region_avail()[0]
        config = self._selected_config()
        if config is None:
            imgui.text_wrapped(_T("No available image model"))
            return
        aspect = _panorama_aspect(config)
        resolution = self._resolution(config)
        # Like image generation: the options scroll above a submit button pinned to the panel bottom.
        button_height = 88 * max(1.0, imgui.get_style().font_scale_main)
        scrollbar = push_scrollbar(theme.palette.input_area_bg)
        with with_child("##EnvironmentBody", (0, -(button_height + imgui.get_style().item_spacing[1])),
                        imgui.ChildFlags.FRAME_STYLE):
            body_width = imgui.get_content_region_avail()[0]
            self._draw_model_row(body_width)
            self._draw_resolution(config, resolution, body_width)
            if aspect != PANORAMA_ASPECT:
                imgui.text_disabled(_T("No 2:1 ratio here: the {ratio} image is stretched to 2:1").format(ratio=aspect))
            self._draw_prompt(unit)
            with self._card(theme, "##EnvironmentReferencesCard"):
                imgui.text(_T("Reference Images"))
                self._references.draw(_T("Reference Images"))
            with self._card(theme, "##EnvironmentSeamRepairCard"):
                self._draw_seam_repair()
            self._draw_local_upscale(theme, unit)
            count = self._batch_control.render(self.batch_count)
            if count != self.batch_count:
                self.batch_count = count
                self._persist()
            if self.error and not self.running:
                imgui.text_wrapped(self.error)
        scrollbar.pop()
        # The placeholder switch beside the button, like the generation panel's.
        toggle_width = min(button_height, width * .25)
        if self._placeholder_toggle.render((toggle_width, button_height), SWITCH.enabled):
            self.app.set_generation_placeholder(not SWITCH.enabled)
        spacing = imgui.get_style().item_spacing[0]
        imgui.same_line(0., spacing)
        clicked, _, button_max = self._submit_button.render(
            self.app, "##EnvironmentGenerate", (max(1., width - toggle_width - spacing), button_height),
            generation_submit_label(self._batch_price(resolution)))
        self.app.studio_shell._panel_align_bottom_y = button_max[1]
        if clicked:
            blocker = self._submit_blocker()
            if blocker:
                self.app.push_warning_message(blocker)
            else:
                self._start(resolution, aspect, _seam_aspect(config))

    def _draw_model_row(self, width: float) -> None:
        """Model dropdown with image generation's provider trigger beside it."""
        show_filter = bool(self.app.model_registry.get_image_channels(self.model_name))
        trigger = decorated_control_metrics()[0]
        list_width = width - (trigger + imgui.get_style().item_spacing[0]) if show_filter else width
        changed, selected = draw_generation_model_dropdown(self._dropdown, self.model_name, self._models, list_width)
        if changed:
            self.model_name = selected
            self._persist()
        if show_filter:
            imgui.same_line()
            self._channel_filter.draw_trigger_button(self.model_name, (trigger, trigger), anchor_to_trigger=True)

    def _draw_resolution(self, config: ModelConfig, resolution: str, width: float) -> None:
        options = _resolution_options(config)
        if not options:
            return
        items = [(option, self._resolution_label(option)) for option in options]
        changed, selected = draw_generation_model_dropdown(self._resolution_dropdown, resolution, items, width)
        if changed:
            self._resolutions[self.model_name] = selected
            self._persist()

    def _card(self, theme: Theme, ident: str) -> Box:
        """A card like image generation's parameter cards, double ring included; the style is cached per theme."""
        if self._card_style is None or self._card_style_theme is not theme:
            # The descriptor cards' default decoration: a bg_base outer ring around a border inner ring.
            self._card_style = BoxStyle(rounding=theme.radius.control_inner, fill=theme.palette.bg_base,
                                        strokes=((theme.palette.bg_base, _CARD_RING), (theme.palette.border, _CARD_RING)))
            self._card_style_theme = theme
        return Box(self._card_style, ident).flags(child_flags=DEFAULT_CHILD_FLAGS).size(0, 0)

    def _tips(self, lines: list[str], title: str, key: str) -> None:
        """Hover tips for the last item, laid out like the prompt optimizer's."""
        AppHelperDraw.draw_tips_with_title(
            self.app, lines, title, width=580,
            anchor=hover_rect(imgui.get_item_rect_min(), imgui.get_item_rect_max()),
            safe_rect=get_viewport_safe_rect(self.app.screen_width, self.app.screen_height,
                                             self.app.screen_scale, area_origin=False),
            preferred="BELOW", hover_key=key, hover_delay_ms=0.0)

    def _draw_seam_repair(self) -> None:
        changed, self.ai_seam_repair = self._repair_toggle.render(self.ai_seam_repair,
                                                                  _T("AI seam repair (extra credits)"))
        if changed:
            self._persist()
        if imgui.is_item_hovered():
            self._tips([_T("Runs a second AI generation that repaints a square crop around the left/right "
                           "wrap seam and merges it back into the panorama."),
                        _T("Costs the same credits as the panorama again; the crop is not kept in the history."),
                        _T("Without it the seam is still blended locally for free.")],
                       _T("AI seam repair"), "environment_seam_repair")

    def _draw_prompt(self, unit: float) -> None:
        """Prompt card drawn like image generation's."""
        theme = get_theme()
        with self._card(theme, "##EnvironmentPromptCard"):
            imgui.text(_T("Prompt"))
            self._draw_header_actions(theme)
            height = max(72.0 * unit, imgui.get_text_line_height() * 5.0 + theme.spacing.card_padding[1] * 2.0)
            changed, value = draw_description_input(self.app, "##EnvironmentPrompt", self.prompt,
                                                    (imgui.get_content_region_avail()[0], height),
                                                    _T("Describe the environment"), self._reference_tuple())
            if changed:
                self.prompt = value
                self._persist()

    def _draw_header_actions(self, theme: Theme) -> None:
        """Right-aligned prompt title-row actions, as on the image prompt: optimization, then clear all."""
        line = imgui.get_text_line_height() * 0.75
        button_w = line * 1.5
        gap = imgui.get_style().item_spacing[0]
        if self._optimizer_style_theme is not theme:
            self._optimizer_style = icon_button_style(theme.controls.buttons.default.fill,
                                                      theme.controls.buttons.default.label,
                                                      rounding=theme.radius.control_inner)
            self._optimizer_style_theme = theme
        imgui.same_line()
        imgui.set_cursor_pos_x(imgui.get_cursor_pos_x()
                               + max(0.0, imgui.get_content_region_avail()[0] - button_w * 2.0 - gap))
        icon = material_icon("prompt_optimize")
        if IconButton(self._optimizer_style, "##EnvironmentPromptOptimize").size(button_w, line * 1.3).icon_size(
                *_icon_size_for_cell(line * 1.3, icon)).render(icon):
            self.app.prompt_optimizer_ui.open_for(self.app, anchor_min=imgui.get_item_rect_min(),
                                                  target=self._prompt_target)
        if imgui.is_item_hovered():
            self._tips([_T("Open the prompt optimization window")], _T("Prompt Optimization"),
                       "environment_prompt_optimization")
        imgui.same_line()
        clear_icon = material_icon("delete")
        imgui.begin_disabled(not self.prompt)
        if IconButton(self._optimizer_style, "##EnvironmentPromptClear").size(button_w, line * 1.3).icon_size(
                *_icon_size_for_cell(line * 1.3, clear_icon)).sound("delete").render(clear_icon):
            anchor = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            self.app.clear_confirm.request("prompt", _T("Clear all prompt text?"), anchor, self._clear_prompt)
        imgui.end_disabled()
        if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
            self._tips([_T("Delete all prompt text")], _T("Clear Prompt"), "environment_prompt_clear_all")

    def _clear_prompt(self) -> None:
        """Clear the prompt with an undo bubble, like the generation prompts."""
        before = self.prompt
        if not before:
            return
        self._write_prompt("")

        def restore() -> None:
            # Undo only onto the still empty draft; never over newer text.
            if self.prompt:
                self.app.push_warning_message(_T("Prompt changed; undo is no longer available"))
            else:
                self._write_prompt(before)
            self.app._tag_host_redraw()

        self.app.bubble_logger.push_action_message(_T("Prompt cleared"), _T("Undo"), restore)

    def _draw_local_upscale(self, theme: Theme, unit: float) -> bool:
        """Local upscale toggle card and its model download; True while the download runs."""
        service = self._service()
        with self._card(theme, "##EnvironmentLocalUpscaleCard"):
            imgui.begin_disabled(not service.supported)
            try:
                changed, enabled = self._upscale_toggle.render(self.local_upscale, _T("Local AI upscale (free, 2x)"))
            finally:
                imgui.end_disabled()
            if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
                self._tips([_T("Doubles the panorama resolution on this computer after generation."),
                            _T("Free; the upscale model is downloaded once the first time it is switched on.")],
                           _T("Local AI upscale"), "environment_local_upscale")
        if not service.supported:
            imgui.text_disabled(_T("Local AI upscale is not supported on this system"))
            return False
        if changed:
            self.local_upscale = enabled
            self._persist()
            if enabled:
                self._ensure_upscale_model()
        if not self.local_upscale:
            return False
        snapshot = service.downloads.snapshot()
        if snapshot.active:
            self._download_card.draw(unit, LocalAITools.download_spec(snapshot), "environment-upscale-download")
            return True
        if snapshot.phase == "failed" and service.missing(DEFAULT_UPSCALE_MODEL):
            imgui.text_wrapped(_T("The upscale model download failed") + (f": {snapshot.error}" if snapshot.error else ""))
            if draw_browser_button("##EnvironmentUpscaleRetry", _T("Retry"), imgui.get_content_region_avail()[0], unit=unit,
                                   icon=material_icon("refresh")):
                self._ensure_upscale_model()
        return False
