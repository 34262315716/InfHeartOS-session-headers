"""Single-video DCC requests using the shared video transport and upload tickets."""

import hashlib
from pathlib import Path

from .base import ProviderRequest
from .sd2_builder import SD2Builder
from .tripo_image_inputs import remove_files
from ..validators.base import ProviderValidationContext
from ..validators.midjourney_video_validator import MidjourneyVideoValidator
from ...core.exception import TranslatableParameterValidationException
from ...core.local_assets import validate_local_image_path
from ...core.media_normalize import image_dimensions
from ....utils.image_processor import ImageProcessor


class MidjourneyVideoBuilder(SD2Builder):
    OSS_MAX_IMAGE_SIZE = 12 * 1024 * 1024

    def _build_payload(self, request: ProviderRequest) -> dict:
        config, params = request.model_config, request.params
        MidjourneyVideoValidator().validate(ProviderValidationContext(
            request.task_id, request.auth, config, params,
        ))
        frames = params.get("start_end_frames")
        frames = list(params.get("reference_images", []) if frames is None else frames)
        approved = params.get("__approved_local_asset_sha256")
        if isinstance(approved, dict):
            for frame in frames:
                expected = approved.get(frame)
                if expected:
                    with Path(frame).open("rb") as handle:
                        actual = hashlib.file_digest(handle, "sha256").hexdigest()
                    if actual != expected:
                        raise TranslatableParameterValidationException(
                            "A local reference image changed after generation was approved"
                        )

        file_limit = self.OSS_MAX_IMAGE_SIZE
        total_limit = len(frames) * file_limit
        prepared = ImageProcessor.prepare_images_for_upload(
            frames, per_file_limit_bytes=file_limit, total_size_limit_bytes=total_limit,
        )
        try:
            if len(prepared.paths) != len(frames):
                raise TranslatableParameterValidationException("Video frame preparation changed the frame count.")
            total_size = 0
            for path in prepared.paths:
                asset = validate_local_image_path(path, max_size_bytes=file_limit)
                dimensions = image_dimensions(path)
                if dimensions is None or min(dimensions) <= 0:
                    raise TranslatableParameterValidationException(
                        "Could not read the dimensions of reference image '{name}'.", name=Path(path).name,
                    )
                total_size += asset.size_bytes
            if total_size > total_limit:
                raise TranslatableParameterValidationException("Prepared video frames exceed the upload size limit.")
            resource_set_id = self._oss.upload_assets(
                prepared.paths, request.auth.backend, f"{request.auth.backend_base_url}/v1",
                max_size_resolver=lambda _path: file_limit,
            )
            if not resource_set_id:
                raise TranslatableParameterValidationException("Asset upload failed: resourceSetId is None")
        finally:
            remove_files(prepared.temp_files)

        payload = {
            "reqId": request.task_id,
            "modelId": int(config.model_id),
            "resourceSetId": resource_set_id,
            "prompt": (params.get("prompt") or params.get("user_prompt", "")).strip(),
            "sefMode": True,
        }
        for name, field in (("resolution", "resolution"), ("motion", "motion"),
                            ("duration", "duration"), ("aspect_ratio", "aspectRatio")):
            parameter = config.get_parameter(name)
            if parameter is not None:
                payload[field] = params.get(name) if params.get(name) is not None else parameter["default"]
        return payload
