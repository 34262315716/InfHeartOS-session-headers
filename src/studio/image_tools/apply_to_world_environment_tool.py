from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .base import Tool
from .image_asset_resolver import resolve_image_asset_path_async
from ..core.image_asset import ImageAsset, ImageAssetList
from ..core.pricing import FreePricing, PricingSpec
from ...i18n import _T
from ...timer import Timer
from ...utils.world import apply_image_as_world_hdri

if TYPE_CHECKING:
    from ..studio import AIStudio


APPLY_TO_WORLD_TOOL_NAME = "apply_to_world_environment"


class ApplyToWorldEnvironmentTool(Tool):
    """将图片应用为世界环境 HDRI。"""

    @property
    def name(self) -> str:
        return APPLY_TO_WORLD_TOOL_NAME

    @property
    def display_name(self) -> str:
        return "Apply to World"

    @property
    def category(self) -> str:
        return "Basic"

    @property
    def category_color(self) -> tuple[float, float, float, float]:
        return (67 / 255, 207 / 255, 124 / 255, 1.0)

    @property
    def icon(self) -> str | None:
        return "context_menu/color_palette"

    def get_pricing_spec(self) -> PricingSpec:
        return FreePricing()

    def tooltips(self, ctx: dict[str, Any]) -> list[str]:
        return [_T("Replace world shader with this image as HDRI environment")]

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
        def _on_success(resolved_path: str):
            def _apply():
                try:
                    apply_image_as_world_hdri(resolved_path)
                    app.push_success_message(_T("Applied to world environment"))
                except Exception:
                    app.push_error_message(_T("Failed to apply image to world environment"))

            Timer.put(_apply)

        def _on_error(msg: str):
            Timer.put(lambda: app.push_error_message(msg))

        resolve_image_asset_path_async(
            image,
            on_success=_on_success,
            on_error=_on_error,
        )
