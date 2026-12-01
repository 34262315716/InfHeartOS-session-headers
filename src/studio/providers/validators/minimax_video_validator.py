from __future__ import annotations

from pathlib import Path

from .base import ProviderValidationContext
from .sd2_media_validator import SD2MediaValidator
from ...core.exception import TranslatableParameterValidationException
from ...core.asset_list import MediaType
from ...core.media_asset import infer_media_type
from ...core.video_reference_validation import check_video_reference_requirement
from ....utils.audio_info import get_audio_duration
from ....utils.image_processor import ImageProcessor
from ....utils.mp4_info import get_mp4_info


class MiniMaxVideoValidator(SD2MediaValidator):
    """Validate MiniMax-H3 reference assets before request building.

    Differences from Seedance:
    - reference requirements follow the selected channel; official H3 supports
      text-only generation; audio-only references remain unsupported here;
    - images/videos are bounded by side length (256~5760 px) and aspect ratio
      (0.4~2.5) instead of the 480~720p tier;
    - each video/audio clip must be 2~15 s and each kind totals at most 15 s;
    - reference counts are checked against the model's ``limit`` /
      ``type_limits`` up front, because the backend only checks them while
      processing the task (over-limit tasks fail and refund).
    """

    MIN_SIDE_PIXELS = 256
    MAX_SIDE_PIXELS = 5760
    MIN_ASPECT_RATIO = 0.4
    MAX_ASPECT_RATIO = 2.5
    MIN_CLIP_DURATION_SEC = 2.0
    MAX_CLIP_DURATION_SEC = 15.0
    MAX_TOTAL_DURATION_SEC = 15.0

    def validate(self, context: ProviderValidationContext) -> None:
        self._validate_prompt(context.params)
        refusal = check_video_reference_requirement(context.model_config, context.params.get)
        if refusal is not None:
            raise refusal

        paths = self._collect_asset_paths(context.params)
        if not paths:
            return
        self._validate_audio_formats(paths)

        image_paths: list[Path] = []
        audio_paths: list[Path] = []
        video_paths: list[Path] = []
        for raw_path in paths:
            path = Path(raw_path)
            if not path.is_file():
                raise TranslatableParameterValidationException("Asset file not found: {path}", path=raw_path)
            media_type = infer_media_type(str(path))
            if media_type == MediaType.AUDIO:
                audio_paths.append(path)
            elif media_type == MediaType.VIDEO:
                video_paths.append(path)
            else:
                image_paths.append(path)

        if audio_paths and not image_paths and not video_paths:
            raise TranslatableParameterValidationException(
                "Audio references must be accompanied by at least one image or video."
            )

        self._validate_counts(context, image_paths, video_paths, audio_paths)
        self._validate_images(image_paths)
        self._validate_audio(audio_paths)
        self._validate_videos(video_paths)

    def _validate_images(self, paths: list[Path]) -> None:
        super()._validate_images(paths)
        for path in paths:
            size = ImageProcessor.get_image_size(str(path))
            if size is None:
                # 读不出尺寸的图片交给上传前的图片处理链路兜底, 这里不误拦。
                continue
            width, height = size
            self._validate_frame_geometry(path.name, width, height)

    def _validate_audio(self, paths: list[Path]) -> None:
        if not paths:
            return

        total_duration = 0.0
        for path in paths:
            try:
                duration = get_audio_duration(path)
            except Exception as exc:
                raise TranslatableParameterValidationException(
                    "Unable to read audio duration: {name} ({error})",
                    name=path.name,
                    error=exc,
                ) from exc
            if duration <= 0:
                raise TranslatableParameterValidationException("Unable to read audio duration: {name}", name=path.name)
            self._validate_clip_duration(path.name, duration, "Audio")
            total_duration += duration

        if total_duration > self.MAX_TOTAL_DURATION_SEC:
            raise TranslatableParameterValidationException(
                "Audio total duration is too long: {duration:.2f}s, must be at most {limit:.0f}s.",
                duration=total_duration,
                limit=self.MAX_TOTAL_DURATION_SEC,
            )

    def _validate_videos(self, paths: list[Path]) -> None:
        if not paths:
            return

        total_duration = 0.0
        for path in paths:
            size = path.stat().st_size
            if size >= self.MAX_VIDEO_BYTES:
                raise TranslatableParameterValidationException(
                    "Video file is too large: {name} ({size}), must be less than 20 MB.",
                    name=path.name,
                    size=self._format_size(size),
                )

            try:
                info = get_mp4_info(path)
            except Exception as exc:
                raise TranslatableParameterValidationException(
                    "Unable to read video info: {name} ({error})",
                    name=path.name,
                    error=exc,
                ) from exc

            self._validate_clip_duration(path.name, info.duration, "Video")
            self._validate_video_geometry(path.name, info.width, info.height)
            total_duration += info.duration

        if total_duration > self.MAX_TOTAL_DURATION_SEC:
            raise TranslatableParameterValidationException(
                "Video total duration is too long: {duration:.2f}s, must be at most {limit:.0f}s.",
                duration=total_duration,
                limit=self.MAX_TOTAL_DURATION_SEC,
            )

    def _validate_clip_duration(self, name: str, duration: float, kind: str) -> None:
        if not self.MIN_CLIP_DURATION_SEC <= duration <= self.MAX_CLIP_DURATION_SEC:
            raise TranslatableParameterValidationException(
                "{kind} clip duration is not supported: {name} ({duration:.2f}s), must be {min_sec:.0f}-{max_sec:.0f}s.",
                kind=kind,
                name=name,
                duration=duration,
                min_sec=self.MIN_CLIP_DURATION_SEC,
                max_sec=self.MAX_CLIP_DURATION_SEC,
            )

    def _validate_video_geometry(self, name: str, width: int, height: int) -> None:
        self._validate_frame_geometry(name, width, height)

    def _validate_frame_geometry(self, name: str, width: int, height: int) -> None:
        if width <= 0 or height <= 0:
            raise TranslatableParameterValidationException(
                "Unable to read media dimensions: {name}",
                name=name,
            )
        if not (
            self.MIN_SIDE_PIXELS <= width <= self.MAX_SIDE_PIXELS
            and self.MIN_SIDE_PIXELS <= height <= self.MAX_SIDE_PIXELS
        ):
            raise TranslatableParameterValidationException(
                "Media dimensions are not supported: {name} ({width}x{height}), each side must be {min_px}-{max_px} px.",
                name=name,
                width=width,
                height=height,
                min_px=self.MIN_SIDE_PIXELS,
                max_px=self.MAX_SIDE_PIXELS,
            )
        ratio = width / height
        if not self.MIN_ASPECT_RATIO <= ratio <= self.MAX_ASPECT_RATIO:
            raise TranslatableParameterValidationException(
                "Media aspect ratio is not supported: {name} ({width}x{height}), width/height must be {min_ratio}-{max_ratio}.",
                name=name,
                width=width,
                height=height,
                min_ratio=self.MIN_ASPECT_RATIO,
                max_ratio=self.MAX_ASPECT_RATIO,
            )
