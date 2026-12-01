from typing import TYPE_CHECKING, Any, Optional

import bpy
from bpy.app.translations import pgettext_iface as iface

from .base import Tool, ToolState
from .image_asset_resolver import resolve_image_asset_path_async
from ..core.image_asset import ImageAsset, ImageAssetList
from ..core.pricing import PricingSpec
from ..clients.line_art_route import LINE_ART_RESOLUTION, LineArtPricing, extraction_channel, line_art_route
from ...i18n import _T
from ...timer import Timer
from ...utils import get_pref

from ...logger import logger

if TYPE_CHECKING:
    from ..studio import StudioWrapper, AIStudio


class ExtractLineartTool(Tool):
    """对参考图提取线稿，结果追加到参考图列表"""

    _running: dict[str, bool] = {}

    @property
    def name(self) -> str:
        return "extract_lineart"

    @property
    def display_name(self) -> str:
        return "ControlNet"

    @property
    def title(self) -> str:
        return "CtrlNet Decon"

    @property
    def category(self) -> str:
        return "Visual Analysis"

    def get_pricing_spec(self) -> PricingSpec:
        prefs = get_pref()
        return LineArtPricing(prefs.line_art_model, prefs.line_art_channel_name)

    @property
    def category_color(self) -> tuple:
        return (255 / 255, 195 / 255, 0 / 255, 1.0)

    @property
    def icon(self) -> Optional[str]:
        return "material_symbols/dropper_eye"

    def tooltips(self, ctx: dict[str, Any]) -> list[str]:
        return [
            _T("Image generation model: %s") % get_pref().line_art_model,
            _T("Generation channel: %s") % (extraction_channel(
                get_pref().line_art_model, get_pref().line_art_channel_name,
            ) or _T("Default")),
            _T("Usage: 1 image at %s") % LINE_ART_RESOLUTION,
            _T("Costs %s credits") % self.cost_display(ctx),
            _T("Separates line art, color and depth from the reference"),
            _T("Added to the current image list"),
        ]

    def get_state(self, wrapper: "StudioWrapper") -> ToolState:
        if self._running.get(wrapper.model_name, False):
            return ToolState.RUNNING
        return ToolState.IDLE

    def execute(
            self,
            image: ImageAsset,
            image_index: int,
            images: ImageAssetList,
            app: "AIStudio",
    ) -> None:
        model_name = app.client.model_name
        if self._running.get(model_name, False):
            app.push_warning_message(iface("Line art is already running"))
            return

        self._running[model_name] = True

        client = app.client
        config = client.get_meta("reference_images") if client else {}
        limit = config.get("limit") or 10

        prefs = get_pref()
        prompt = prefs.line_art_prompt
        extraction_model = prefs.line_art_model
        channel = extraction_channel(extraction_model, prefs.line_art_channel_name)
        resolution = LINE_ART_RESOLUTION

        def _on_success(resolved_path: str):
            def _submit_task():
                try:
                    with line_art_route(app, extraction_model, channel):
                        item, _task = client.add_line_art_task(
                            prompt,
                            app.state,
                            reference_images=[resolved_path],
                            resolution=resolution,
                        )
                except Exception as exc:
                    self._running[model_name] = False
                    logger.exception("ExtractLineartTool task submission failed")
                    app.push_error_message(str(exc))
                    return

                def _poll_job():
                    if not item.is_finished():
                        return 1.0
                    self._running[model_name] = False
                    result_path = item.get_output_file_image()
                    if result_path:
                        images.append(result_path)
                        images.clamp(limit)
                    else:
                        logger.error("ExtractLineartTool: Line art result is empty")
                        app.push_error_message(
                            _T("No line art was generated. Check the console logs and contact the developers."))

                bpy.app.timers.register(_poll_job)

            Timer.put(_submit_task)

        def _on_error(msg: str):
            def _show_error():
                self._running[model_name] = False
                app.push_error_message(msg)

            Timer.put(_show_error)

        resolve_image_asset_path_async(
            image,
            on_success=_on_success,
            on_error=_on_error,
        )
