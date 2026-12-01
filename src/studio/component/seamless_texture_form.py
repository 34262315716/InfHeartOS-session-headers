"""Seamless texture mode of the material generator: a prompt becomes a tileable PBR texture.

Mirrors the panoramic environment tool: one square image generation, an
optional AI repaint of the cross through both wrap seams, an optional local 2x
upscale, then the PBR maps and a material-ball preview beside the colour map.
The history record is tagged as a seamless texture so every asset surface shows
it as a material.

With the generation placeholder on, each selected mesh shows a working box (its
bounding box) and gets the texture when it is ready; with no mesh selected, a
picture board stands in the scene and the colour map lands on it. With the
placeholder off, the texture waits in the result card and the history.
"""
from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Callable
from uuid import uuid4

import bpy
import numpy as np
from slimgui import imgui

from ...i18n import _T
from ...logger import logger
from ..agent.project_context import capture_guard
from ..clients.progress_estimator import TaskProgressEstimator
from ..clients.history.media import history_media_root
from ..config.model_config import ModelConfig
from ..core.exception import TranslatableExceptionMixin
from ..core.generation_placeholders import (MANUAL_OWNER, PLACEHOLDERS, SWITCH, VIEW, Placeholder, board_size,
                                            estimated_progress)
from ..core.generation_state import ToolState
from ..core.pricing import PriceAmount, PricingService, price_amount, round_price
from ..core.seamless_texture import texture_label
from ..descriptors.images import AppHelperDraw
from ..environment import panorama
from ..environment.references import drop_mentions, expand_mentions, unknown_mentions
from ..generation import GenerationService
from ..gui.app.themes import get_theme
from ..gui.asset_browser_chrome import draw_browser_button
from ..gui.controls import Dropdown, Toggle, dropdown_style
from ..gui.generation_controls import draw_generation_model_dropdown
from ..gui.material_symbols import material_icon
from ..gui.tooltip import hover_rect
from ..gui.window_bounds import get_viewport_safe_rect
from ..image_edit.description_input import draw_description_input
from ..image_edit.local_ai.catalog import DEFAULT_UPSCALE_MODEL
from ..image_edit.local_ai.service import LocalAIService, can_upscale
from ..image_edit.local_ai_card import ProgressCard
from ..image_edit.local_ai_ui import LocalAITools
from ..seamless import tiling
from ..seamless.material import apply_seamless_texture, editable_meshes
from ..seamless.pipeline import TextureJob, TextureJobCancelled, TexturePipeline, TextureResult
from .reference_image_strip import ReferenceImageStrip, ReferenceStripHooks

if TYPE_CHECKING:
    from ..gui.controls import Box
    from ..panels.app import AIStudio

_STATE_KEY = "seamless_texture"
_PREFERRED_RESOLUTION = "2K"
_MAX_CONCURRENT_JOBS = 4
# Pixels copied across both wraps before upscaling, so the model's border handling never touches a seam.
_UPSCALE_WRAP_PIXELS = 32
# Seconds the local steps add to the image model's expected time: the seam repair's second generation is the
# model's again; the upscale and the maps take about this long.
_LOCAL_SECONDS = 20.0


@dataclass(frozen=True)
class _Job:
    """A running texture job and its placeholders' task id ("" with the placeholder off)."""
    future: Future[TextureResult]
    label: str
    token: str = ""
    started: float = 0.
    expected: float = 60.


def _options(config: ModelConfig, parameter: str) -> tuple[str, ...]:
    return tuple(str(option) for option in (config.get_parameter(parameter) or {}).get("options") or ())


def texture_aspect(config: ModelConfig) -> str:
    """The model's ratio nearest 1:1; "Auto" lets the model choose when it lists no ratio."""
    return panorama.closest_aspect(_options(config, "aspect_ratio"), target=1.0) or "Auto"


def _reference_limit(config: ModelConfig) -> int:
    limit = (config.get_parameter("reference_images") or {}).get("limit")
    return limit if type(limit) is int and limit > 0 else 0


class SeamlessTextureForm:
    """Inputs, jobs and the latest result of seamless texture generation; the material panel draws it."""

    def __init__(self, app: AIStudio, visible: Callable[[], bool]) -> None:
        self.app = app
        self.prompt = ""
        self.ai_seam_repair = True
        self.local_upscale = True
        self.error = ""
        self.reference_paths: list[str] = []
        self._resolutions: dict[str, str] = {}
        self._model_name = ""
        self._resolution_dropdown = Dropdown(dropdown_style(), "##SeamlessResolution")
        self._repair_toggle = Toggle("##SeamlessSeamRepair")
        self._upscale_toggle = Toggle("##SeamlessLocalUpscale")
        self._local_ai: LocalAIService | None = None
        self._download_card = ProgressCard()
        self._cancel = threading.Event()
        self._executor = ThreadPoolExecutor(max_workers=_MAX_CONCURRENT_JOBS, thread_name_prefix="seamless-texture")
        self._jobs: list[_Job] = []
        self.references = ReferenceImageStrip(app, "SeamlessReferences", ReferenceStripHooks(
            paths=self._reference_tuple, limit=self._model_reference_limit, add=self._add_references,
            remove=self._remove_reference, report=self.app.push_warning_message, visible=visible))
        self._restore()

    # -- state -----------------------------------------------------------------

    def _restore(self) -> None:
        state = self.app.generation_state_store.tool_state(_STATE_KEY)
        prompt = state.get("prompt")
        self.prompt = prompt if isinstance(prompt, str) else ""
        self.ai_seam_repair = state.get("ai_seam_repair") is not False
        self.local_upscale = state.get("local_upscale") is not False
        resolutions = state.get("resolutions")
        if isinstance(resolutions, dict):
            self._resolutions = {str(name): value for name, value in resolutions.items() if isinstance(value, str)}
        saved = state.get("reference_paths")
        paths = [path for path in saved if isinstance(path, str) and path] if isinstance(saved, list) else []
        self.reference_paths = [path for path in dict.fromkeys(paths) if Path(path).is_file()]
        self.prompt = drop_mentions(self.prompt, tuple(path for path in paths if path not in self.reference_paths))

    def _persist(self) -> None:
        state: ToolState = {"prompt": self.prompt, "ai_seam_repair": self.ai_seam_repair,
                            "local_upscale": self.local_upscale, "resolutions": dict(self._resolutions),
                            "reference_paths": list(self.reference_paths)}
        self.app.generation_state_store.save_tool_state(_STATE_KEY, state)

    def bind_model(self, model_name: str) -> None:
        """The image model the panel's dropdown selected; prices, ratios and reference limits follow it."""
        self._model_name = model_name

    def _config(self) -> ModelConfig | None:
        registry = self.app.model_registry
        return registry.get_model(self._model_name) if self._model_name and registry.has_model(self._model_name) else None

    def _reference_tuple(self) -> tuple[str, ...]:
        return tuple(self.reference_paths)

    def _model_reference_limit(self) -> int:
        config = self._config()
        return _reference_limit(config) if config is not None else 0

    def _add_references(self, paths: tuple[str, ...]) -> None:
        self.reference_paths.extend(path for path in paths if path not in self.reference_paths)
        self._persist()

    def _remove_reference(self, path: str) -> None:
        if path not in self.reference_paths:
            return
        self.reference_paths.remove(path)
        self.prompt = drop_mentions(self.prompt, (path,))
        self._persist()

    @property
    def running(self) -> bool:
        return bool(self._jobs)

    # -- pricing ---------------------------------------------------------------

    def resolution(self, config: ModelConfig) -> str:
        options = _options(config, "resolution")
        chosen = self._resolutions.get(self._model_name, "")
        if chosen in options:
            return chosen
        if not options or _PREFERRED_RESOLUTION in options:
            return _PREFERRED_RESOLUTION
        return options[-1]

    def _price(self, resolution: str) -> PriceAmount | None:
        registry = self.app.model_registry
        channel = registry.get_channel(self._model_name, registry.get_selected_channel(self._model_name))
        price = price_amount(channel.price_config.get(resolution)) if channel is not None else None
        return price if price is not None else PricingService.get_instance().lookup_price(self._model_name, resolution)

    def run_price(self) -> PriceAmount | None:
        """Credits for one texture: AI seam repair is a second generation at the same price."""
        config = self._config()
        if config is None:
            return None
        price = self._price(self.resolution(config))
        return round_price(price * 2) if price is not None and self.ai_seam_repair else price

    def _resolution_label(self, resolution: str) -> str:
        price = self._price(resolution)
        if price is None:
            return resolution
        return f"{resolution}  ·  " + _T("{credits} credits").format(credits=f"{price:g}")

    # -- local upscale ---------------------------------------------------------

    def _service(self) -> LocalAIService:
        if self._local_ai is None:
            self._local_ai = LocalAIService()
        return self._local_ai

    def _upscale_ready(self) -> bool:
        service = self._service()
        return service.supported and not service.missing(DEFAULT_UPSCALE_MODEL)

    def _ensure_upscale_model(self) -> None:
        service = self._service()
        if service.supported and service.missing(DEFAULT_UPSCALE_MODEL) and not service.downloads.snapshot().active:
            service.download(DEFAULT_UPSCALE_MODEL)

    def _upscale(self, image: tiling.FloatImage) -> tiling.FloatImage:
        """Worker: local AI 2x, padded across both wraps so every edge is upscaled with its neighbours."""
        height, width = image.shape[:2]
        if not can_upscale(width + 2 * _UPSCALE_WRAP_PIXELS, height + 2 * _UPSCALE_WRAP_PIXELS):
            # Worker thread: translation is main-thread only, so _finish translates this msgid.
            raise ValueError("The upscaled texture would exceed 8192 pixels")
        service = self._service()
        spec, path = service.model(DEFAULT_UPSCALE_MODEL)
        padded = tiling.wrap_pad(image[..., :3], _UPSCALE_WRAP_PIXELS)
        rgb = np.rint(np.clip(padded, 0.0, 1.0) * 255.0).astype(np.uint8)
        upscaled = service.engine().upscale2x(spec, path, rgb)
        return tiling.crop_pad(upscaled[..., :3].astype(np.float32) / 255.0, _UPSCALE_WRAP_PIXELS * 2)

    # -- jobs ------------------------------------------------------------------

    def submit_blocker(self) -> str:
        """Why the current inputs cannot be submitted, or "" when they can."""
        if self._config() is None:
            return _T("No available image model")
        if not self.prompt.strip():
            return _T("Please enter the prompt")
        if unknown_mentions(self.prompt, self._reference_tuple()):
            return _T("The prompt mentions a reference image that is no longer attached; remove the mention first")
        limit = self._model_reference_limit()
        if len(self.reference_paths) > limit:
            return _T("This model accepts at most {count} reference images; remove some first").format(count=limit)
        return ""

    def start(self, count: int = 1) -> None:
        """Queue ``count`` independent texture runs of the current inputs."""
        config = self._config()
        if config is None:
            return
        upscale = self.local_upscale and self._upscale_ready()
        if self.local_upscale and not upscale:
            # On by default, so the model may never have been fetched: start it for later runs.
            self._ensure_upscale_model()
        references = self._reference_tuple()
        prompt = expand_mentions(self.prompt, references)
        job = TextureJob(prompt=prompt, model_name=self._model_name, resolution=self.resolution(config),
                         ai_seam_repair=self.ai_seam_repair, output_dir=history_media_root() / "seamless_texture",
                         local_upscale=upscale, aspect_ratio=texture_aspect(config), reference_images=references)
        self.error = ""
        pipeline = TexturePipeline(GenerationService.get_instance(), self._cancel, self._log_stage,
                                   self._upscale if upscale else None)
        label = texture_label(prompt)
        expected = (TaskProgressEstimator.expected_seconds(self._model_name) * (2. if self.ai_seam_repair else 1.)
                    + _LOCAL_SECONDS)
        for _ in range(max(1, count)):
            token = self._place(label) if SWITCH.enabled else ""
            self._jobs.append(_Job(self._executor.submit(pipeline.run, job), label, token, monotonic(), expected))
        self.app.push_success_message("Seamless texture generation submitted")

    @staticmethod
    def _place(label: str) -> str:
        """The job's placeholders: a working box on each selected mesh, or a picture board in the scene when none
        is selected; returns their task id."""
        token = f"seamless-{uuid4().hex}"
        guard = capture_guard()
        meshes = editable_meshes(bpy.context.selected_objects)
        for index, obj in enumerate(meshes):
            PLACEHOLDERS.track(MANUAL_OWNER, token, obj.name, tuple(obj.matrix_world.translation), kind="material",
                               target=obj.name, guard=guard, index=index)
        if not meshes:
            anchor = VIEW.get()
            PLACEHOLDERS.track(MANUAL_OWNER, token, label or _T("Seamless texture"), anchor.centre, kind="image",
                               size=board_size(anchor.distance), guard=guard)
        return token

    @staticmethod
    def _log_stage(stage: str) -> None:
        logger.info("Seamless texture generation: %s", stage)

    def tick(self) -> None:
        now = monotonic()
        for job in self._jobs:
            if job.token and not job.future.done():
                progress = estimated_progress(now - job.started, job.expected)
                for item in PLACEHOLDERS.all_of_task(job.token):
                    PLACEHOLDERS.advance(item.id, progress)
        done = [job for job in self._jobs if job.future.done()]
        if not done:
            return
        self._jobs = [job for job in self._jobs if not job.future.done()]
        for job in done:
            self._finish(job)

    def _finish(self, job: _Job) -> None:
        holders = PLACEHOLDERS.all_of_task(job.token) if job.token else ()
        try:
            result = job.future.result()
        except TextureJobCancelled:
            for item in holders:
                PLACEHOLDERS.kept(item.id)
            return
        except Exception as exc:
            logger.warning("Seamless texture generation failed: %s", exc)
            # Worker errors carry msgids; translate on the main thread like push_error_message does.
            self.error = exc.format_message(_T) if isinstance(exc, TranslatableExceptionMixin) else _T(str(exc))
            for item in holders:
                PLACEHOLDERS.fail(item.id, self.error)
            self.app.push_error_message(exc)
            return
        if not holders:
            self.app.push_success_message("Seamless texture ready: apply it to the selected objects")
            return
        # Applying writes materials and pushes an undo step: on the modal timer, not in a draw.
        self.app.schedule_action(lambda _context: self._land(holders, result, job.label))

    def _land(self, holders: tuple[Placeholder, ...], result: TextureResult, label: str) -> None:
        """The texture goes where its placeholders stand: onto the meshes whose boxes are still open, or onto the
        picture board (the view lands it); closed ones keep it in the history only."""
        base_color = result.maps["base_color"]
        # Read again: the user may have closed a box since the job finished.
        holders = tuple(current for current in (PLACEHOLDERS.get(item.id) for item in holders) if current is not None)
        boxes = [item for item in holders if item.attached]
        for item in holders:
            if not item.attached:
                # A closed board is kept in the history by finish itself.
                PLACEHOLDERS.finish(item.task_id, result=base_color)
            elif item.dropped:
                PLACEHOLDERS.kept(item.id)
        open_boxes = [item for item in boxes if not item.dropped and item.ended < 0]
        if not open_boxes:
            if boxes:
                self.app.push_success_message("Seamless texture ready: apply it to the selected objects")
            return
        if not all(PLACEHOLDERS.same_file(item.id) for item in open_boxes):
            for item in open_boxes:
                PLACEHOLDERS.fail(item.id, "Another Blender file was opened, so the result stays in the generation "
                                           "history")
            return
        scene = bpy.context.scene
        targets = [(item, scene.objects.get(item.target) if scene is not None else None) for item in open_boxes]
        objects = tuple(obj for _item, obj in targets if obj is not None)
        applied = bool(objects) and apply_seamless_texture(self.app, objects, base_color, label)
        for item, obj in targets:
            if applied and obj is not None:
                PLACEHOLDERS.landed(item.id, (obj.name,))
            else:
                PLACEHOLDERS.fail(item.id, "The object is gone, so the texture stays in the history")

    def shutdown(self) -> None:
        self.references.close()
        self._cancel.set()
        self._executor.shutdown(wait=True, cancel_futures=True)
        for job in self._jobs:
            for item in PLACEHOLDERS.all_of_task(job.token) if job.token else ():
                PLACEHOLDERS.kept(item.id)
        self._jobs.clear()
        if self._local_ai is not None:
            self._local_ai.close()

    # -- drawing ---------------------------------------------------------------

    def _tips(self, lines: list[str], title: str, key: str) -> None:
        AppHelperDraw.draw_tips_with_title(
            self.app, lines, title, width=580,
            anchor=hover_rect(imgui.get_item_rect_min(), imgui.get_item_rect_max()),
            safe_rect=get_viewport_safe_rect(self.app.screen_width, self.app.screen_height,
                                             self.app.screen_scale, area_origin=False),
            preferred="BELOW", hover_key=key, hover_delay_ms=0.0)

    def draw_resolution(self, width: float) -> None:
        config = self._config()
        options = _options(config, "resolution") if config is not None else ()
        if not options:
            return
        items = [(option, self._resolution_label(option)) for option in options]
        changed, selected = draw_generation_model_dropdown(self._resolution_dropdown, self.resolution(config), items,
                                                           width)
        imgui.dummy((0.0, imgui.get_style().item_spacing[0]))
        if changed:
            self._resolutions[self._model_name] = str(selected)
            self._persist()

    def draw_prompt(self, card: Box, unit: float) -> None:
        theme = get_theme()
        with card:
            imgui.text(_T("Texture description"))
            height = max(72.0 * unit, imgui.get_text_line_height() * 5.0 + theme.spacing.card_padding[1] * 2.0)
            changed, value = draw_description_input(self.app, "##SeamlessPrompt", self.prompt,
                                                    (imgui.get_content_region_avail()[0], height),
                                                    _T("Describe the surface, e.g. weathered oak planks"),
                                                    self._reference_tuple())
            if changed:
                self.prompt = value
                self._persist()

    def draw_seam_repair(self, card: Box) -> None:
        with card:
            changed, self.ai_seam_repair = self._repair_toggle.render(self.ai_seam_repair,
                                                                      _T("AI seam repair (extra credits)"))
            if changed:
                self._persist()
            if imgui.is_item_hovered():
                self._tips([_T("Runs a second AI generation that repaints a cross over both wrap seams "
                               "and merges it back, so the texture tiles in every direction."),
                            _T("Costs the same credits as the texture again; the repair image is not kept in the "
                               "history."),
                            _T("Without it the seams are still blended locally for free.")],
                           _T("AI seam repair"), "seamless_seam_repair")

    def draw_local_upscale(self, card: Box, unit: float) -> None:
        service = self._service()
        with card:
            imgui.begin_disabled(not service.supported)
            try:
                changed, enabled = self._upscale_toggle.render(self.local_upscale, _T("Local AI upscale"))
            finally:
                imgui.end_disabled()
            if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
                self._tips([_T("Doubles the texture resolution on this computer after generation, across the "
                               "seams too."),
                            _T("Free; the upscale model is downloaded once the first time it is switched on.")],
                           _T("Local AI upscale"), "seamless_local_upscale")
        if not service.supported:
            imgui.text_disabled(_T("Local AI upscale is not supported on this system"))
            return
        if changed:
            self.local_upscale = enabled
            self._persist()
            if enabled:
                self._ensure_upscale_model()
        if not self.local_upscale:
            return
        snapshot = service.downloads.snapshot()
        if snapshot.active:
            self._download_card.draw(unit, LocalAITools.download_spec(snapshot), "seamless-upscale-download")
        elif snapshot.phase == "failed" and service.missing(DEFAULT_UPSCALE_MODEL):
            imgui.text_wrapped(_T("The upscale model download failed") + (f": {snapshot.error}" if snapshot.error else ""))
            if draw_browser_button("##SeamlessUpscaleRetry", _T("Retry"), imgui.get_content_region_avail()[0],
                                   unit=unit, icon=material_icon("refresh")):
                self._ensure_upscale_model()

    def draw_error(self) -> None:
        """The last failure, until another run starts; results land in the scene and the generation history."""
        if self.error and not self.running:
            imgui.text_wrapped(self.error)
