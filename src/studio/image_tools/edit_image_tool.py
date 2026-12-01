from typing import Any, TYPE_CHECKING, Optional

from ...i18n import _T
from .base import Tool
from ..image_edit.entry_points import open_reference_document
from ..core.image_asset import ImageAsset, ImageAssetList
from ..core.pricing import PricingSpec, PricingService

if TYPE_CHECKING:
    from ..studio import AIStudio


class OCRPricing(PricingSpec):
    def resolve(self, service: PricingService, ctx: dict) -> int | None:
        return None

    def display(self, service: PricingService, ctx: dict) -> str:
        return _T("Usage")


class EditImageTool(Tool):
    """编辑图片中的文字：OCR 识别后逐行编辑替换"""


    @property
    def name(self) -> str:
        return "edit_image"

    @property
    def display_name(self) -> str:
        return "Edit Text"

    @property
    def category(self) -> str:
        return "Edit"

    def get_pricing_spec(self) -> PricingSpec:
        return OCRPricing()

    @property
    def category_color(self) -> tuple[float, float, float, float]:
        return (42 / 255, 130 / 255, 228 / 255, 1.0)

    @property
    def icon(self) -> Optional[str]:
        return "tools/image/edit_text"

    def tooltips(self, ctx: dict[str, Any]) -> list[str]:
        return [
            _T("Recognize text in the image and edit line by line"),
            _T("Supports OCR or manual paste"),
        ]

    @property
    def enabled(self) -> bool:
        return True

    def execute(
        self,
        image: ImageAsset,
        image_index: int,
        images: ImageAssetList,
        app: "AIStudio",
    ) -> None:
        open_reference_document(image, images, app, start_text=True)

    def draw(self, app: "AIStudio") -> None:
        pass
