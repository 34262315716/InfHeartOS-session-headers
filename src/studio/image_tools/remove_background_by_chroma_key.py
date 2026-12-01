from traceback import print_exc
from typing import Any, TYPE_CHECKING, Callable

import bpy
from .base import Tool, ToolState
from .image_asset_resolver import resolve_image_asset_path_async
from ..core.image_asset import ImageAsset, ImageAssetList
from ..core.pricing import FixedPricing, PricingSpec
from ... import logger
from ...i18n import _T
from ...timer import Timer
from ...utils.image_processor import ImageProcessor

if TYPE_CHECKING:
    from ..clients.history.history import StudioHistoryItem
    from ..studio import StudioWrapper, AIStudio


class RemoveBackgroundByChromaKeyTool(Tool):
    """去背景工具 - 移除背景(按色键)"""

    _running: dict[str, bool] = {}

    @property
    def name(self) -> str:
        return "remove_background_by_chroma_key"

    @property
    def display_name(self) -> str:
        return _T("Chroma Key")

    @property
    def title(self) -> str:
        return _T("Chroma Key")

    @property
    def category(self) -> str:
        return "Matting"

    def get_pricing_spec(self) -> PricingSpec:
        return FixedPricing(0)

    @property
    def category_color(self) -> tuple[float, float, float, float]:
        return (67 / 255, 207 / 255, 124 / 255, 1.0)

    @property
    def icon(self) -> str | None:
        return "tools/image/remove_background"

    def tooltips(self, ctx: dict[str, Any]) -> list[str]:
        return [
            _T("Free, runs locally"),
            _T("Pick a key color to remove a solid background"),
        ]

    @property
    def enabled(self) -> bool:
        return True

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
            *,
            on_finished: "Callable[[StudioHistoryItem], None] | None" = None,
    ) -> None:
        model_name = app.client.model_name

        # self._running[model_name] = True

        client = app.client
        account = app.state
        ui_window = app.ui_window

        def _on_success(resolved_path: str):
            image_path = ImageProcessor.compress_image_to_tempfile(resolved_path)
            if not image_path:
                def _show_compress_failed():
                    self._running[model_name] = False
                    app.push_error_message("Failed to compress image")

                Timer.put(_show_compress_failed)
                return

            def _submit_task():
                args = {}
                print(self.name, ui_window)
                if ui_window == "REFERENCE":
                    args["reference_index"] = image_index
                    args["task_id"] = ""
                else:
                    args["reference_index"] = -1
                    args["task_id"] = image.id

                def _deferred():
                    try:
                        bpy.ops.bas.chroma_key_modal("EXEC_DEFAULT", filepath=image_path, **args)
                    except Exception as e:
                        logger.error(f"Chroma key failed: {e}")
                        print_exc()
                        app.push_error_message(_T("Chroma key failed"))
                    return None

                try:
                    bpy.app.timers.register(_deferred, first_interval=0)
                except Exception as e:
                    logger.error(f"Chroma key failed: {e}")
                    print_exc()
                    app.push_error_message(_T("Chroma key failed"))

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
