"""Asset-menu entry for the shared prompt-reverse service."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ...i18n import _T
from .base import Tool, ToolState
from ..core.image_asset import ImageAsset, ImageAssetList
from ..core.pricing import PricingSpec, PricingService
from ..model_services import reverse

if TYPE_CHECKING:
    from ..clients.wrapper import StudioWrapper
    from ..descriptors.base import WidgetDescriptor
    from ..panels.app import AIStudio


class ReversePricing(PricingSpec):
    def resolve(self, service: PricingService, ctx: dict) -> int | None:
        return None

    def display(self, service: PricingService, ctx: dict) -> str:
        return _T("Usage")


class PromptReverseTool(Tool):
    @property
    def name(self) -> str:
        return "prompt_reverse"

    @property
    def display_name(self) -> str:
        return "Prompt Reverse"

    @property
    def category(self) -> str:
        return "Visual Analysis"

    def get_pricing_spec(self) -> PricingSpec:
        return ReversePricing()

    @property
    def category_color(self) -> tuple[float, float, float, float]:
        return (255 / 255, 195 / 255, 0 / 255, 1.0)

    @property
    def icon(self) -> str:
        return "tools/image/prompt_reverse"

    def tooltips(self, ctx: dict) -> list[str]:
        return [reverse.billing_label(), _T("Append to the original prompt when finished. If the prompt has been edited, it will not be overwritten.")]

    def get_state(self, wrapper: StudioWrapper) -> ToolState:
        return ToolState.RUNNING if wrapper.get_prompt_reverse_running(wrapper.model_name) else ToolState.IDLE

    def execute(self, image: ImageAsset, image_index: int, images: ImageAssetList, app: AIStudio) -> None:
        reverse.start_asset(app, self._find_prompt_widget(app), image)

    @staticmethod
    def _find_prompt_widget(app: AIStudio) -> WidgetDescriptor | None:
        return next((widget for widget in app.get_widgets_by_category("Input")
                     if widget.widget_name == "prompt"), None)
