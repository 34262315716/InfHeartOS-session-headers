"""Asset-menu background removal submits a task without opening an editor."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ...i18n import _T
from .base import Tool
from ..core.image_asset import ImageAsset, ImageAssetList
from ..core.pricing import PriceAmount, PricingService, PricingSpec, format_price
from ..image_edit.entry_points import open_reference_document
from ..image_edit.model_matting import matting_price

if TYPE_CHECKING:
    from ..panels.app import AIStudio


class CloudMattingPricing(PricingSpec):
    def resolve(self, service: PricingService, ctx: dict) -> PriceAmount | None:
        return matting_price(service)

    def display(self, service: PricingService, ctx: dict) -> str:
        price = self.resolve(service, ctx)
        return format_price(price) if price is not None else "?"


class RemoveBackgroundTool(Tool):
    @property
    def name(self) -> str:
        return "remove_background"

    @property
    def display_name(self) -> str:
        return "Remove BG"

    @property
    def title(self) -> str:
        return "Remove BG (Matting)"

    @property
    def category(self) -> str:
        return "Matting"

    def get_pricing_spec(self) -> PricingSpec:
        return CloudMattingPricing()

    @property
    def category_color(self) -> tuple[float, float, float, float]:
        return (67 / 255, 207 / 255, 124 / 255, 1.0)

    @property
    def icon(self) -> str:
        return "tools/image/remove_background"

    def tooltips(self, ctx: dict) -> list[str]:
        return [
            _T("Matting model: %s") % "Sunburst",
            _T("Usage: 1 image at %s") % "2K",
            _T("Costs %s credits") % self.cost_display(ctx),
            _T("Removes the background with AI matting in the image editor"),
            _T("Review the transparent result before applying it"),
        ]

    def execute(self, image: ImageAsset, image_index: int,
                images: ImageAssetList, app: AIStudio) -> None:
        if images is app.get_image_list() and any(asset is image for asset in images):
            open_reference_document(image, images, app, start_matting=True)
            return

        app.push_error_message(_T("The image is no longer in the reference list. Select it again."))
