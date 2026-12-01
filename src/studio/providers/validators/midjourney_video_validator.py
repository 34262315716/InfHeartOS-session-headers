"""DCC single-video input validation; upload byte limits are checked after preparation."""

from pathlib import Path

from .base import ModelValidator, ProviderValidationContext
from ...core.asset_list import MediaType
from ...core.exception import TranslatableParameterValidationException
from ...core.media_asset import infer_media_type
from ...core.video_reference_validation import check_video_reference_requirement


class MidjourneyVideoValidator(ModelValidator):
    def validate_before_submit(self, context: ProviderValidationContext) -> None:
        refusal = check_video_reference_requirement(context.model_config, context.params.get)
        if refusal is not None:
            raise refusal

    def validate(self, context: ProviderValidationContext) -> None:
        self.validate_before_submit(context)
        paths = context.params.get("start_end_frames")
        if paths is None:
            paths = context.params.get("reference_images", [])
        for path in paths:
            if not isinstance(path, str) or not Path(path).is_file():
                raise TranslatableParameterValidationException("Asset file not found: {path}", path=path)
            if infer_media_type(path) != MediaType.IMAGE:
                raise TranslatableParameterValidationException("Start/end frame mode only supports image references.")
