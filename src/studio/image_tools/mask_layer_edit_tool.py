"""Reference-image menu entry into the exclusive mask layer editor."""
from __future__ import annotations
from typing import TYPE_CHECKING

from .base import Tool
from ..core.image_asset import ImageAsset, ImageAssetList
from ..image_edit.entry_points import open_reference_document

if TYPE_CHECKING:
    from ..panels.app import AIStudio


class MaskLayerEditTool(Tool):
    """Open the exclusive online mask-layer editor for one image.

    Submission, pricing and drawing are owned by
    ``studio.image_edit.editor_ui``; this entry only resolves the picked
    asset to a local path and hands it to the host window.
    """

    category = "Edit"
    icon = "tools/image/edit_text"

    @property
    def name(self) -> str:
        return "mask_layer_edit"

    @property
    def display_name(self) -> str:
        return "Edit Mask Layers"

    def execute(self, image: ImageAsset, image_index: int, images: ImageAssetList, app: AIStudio) -> None:
        open_reference_document(image, images, app)
