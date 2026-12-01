from __future__ import annotations

import math
from pathlib import Path

from .base import ModelValidator, ProviderValidationContext
from ...core.exception import TranslatableParameterValidationException
from ...core.asset_list import MediaType
from ...core.media_asset import infer_media_type
from ...core.media_formats import MEDIA_FORMATS
from ....utils.audio_info import get_audio_duration
from ....utils.mp4_info import get_mp4_info


class SD2MediaValidator(ModelValidator):
    """Validate Seedance2 media file constraints before request building."""

    MAX_IMAGE_BYTES = 10 * 1024 * 1024
    MAX_VIDEO_BYTES = 20 * 1024 * 1024
    MAX_AUDIO_DURATION_SEC = 15.0
    MIN_CLIP_DURATION_SEC = 2.0
    MAX_CLIP_DURATION_SEC = 15.0
    MAX_TOTAL_DURATION_SEC = 15.0
    MIN_VIDEO_P = 480
    MAX_VIDEO_P = 720
    MAX_VIDEO_ASPECT_RATIO = 2.39
    MIN_FRAME_PIXELS = 409600
    MAX_FRAME_PIXELS = 8295044

    def validate_before_submit(self, context: ProviderValidationContext) -> None:
        """Check reference facts that do not need the pending visual render.

        Audio is final input. A frame-range video has no MP4 yet, but its
        configured duration already decides the same per-clip and total
        windows the post-render check applies; refusing it here stops the user
        from waiting through the Blender render for an error dialog.
        """
        paths = self._collect_asset_paths(context.params)
        self._validate_audio_formats(paths)
        image_paths: list[Path] = []
        video_paths: list[Path] = []
        audio_paths: list[Path] = []
        for raw_path in paths:
            path = Path(raw_path)
            media_type = infer_media_type(raw_path)
            if media_type == MediaType.AUDIO:
                if not path.is_file():
                    raise TranslatableParameterValidationException("Asset file not found: {path}", path=raw_path)
                audio_paths.append(path)
            elif media_type == MediaType.VIDEO:
                video_paths.append(path)
            else:
                image_paths.append(path)
        self._validate_counts(context, image_paths, video_paths, audio_paths)
        self._validate_audio(audio_paths)
        self._validate_known_video_facts(video_paths, context.params)

    def _validate_known_video_facts(self, paths: list[Path], params: dict) -> None:
        """Apply duration and geometry windows to facts known before rendering."""
        total_duration = 0.0
        for path in paths:
            try:
                info = get_mp4_info(path)
            except Exception:
                # The post-render check owns unreadable files; this pass only
                # refuses facts it can prove.
                continue
            self._validate_clip_duration(path.name, info.duration, "Video")
            self._validate_video_geometry(path.name, info.width, info.height)
            total_duration += info.duration

        for source in self._pending_frame_range_sources(params):
            name = self._frame_range_source_name(source)
            duration = self._frame_range_source_seconds(source)
            if duration is not None:
                self._validate_clip_duration(name, duration, "Video")
                total_duration += duration
            self._validate_frame_range_geometry(name, source)

        if total_duration > self.MAX_TOTAL_DURATION_SEC:
            raise TranslatableParameterValidationException(
                "Video total duration is too long: {duration:.2f}s, must be at most {limit:.0f}s.",
                duration=total_duration,
                limit=self.MAX_TOTAL_DURATION_SEC,
            )

    def _validate_video_geometry(self, name: str, width: int, height: int) -> None:
        """Reject a reference video outside the channel's resolution window."""
        quality = min(width, height)
        aspect_ratio = max(width, height) / quality if quality > 0 else 0.0
        if (
            not self.MIN_VIDEO_P <= quality <= self.MAX_VIDEO_P
            or aspect_ratio > self.MAX_VIDEO_ASPECT_RATIO
        ):
            raise TranslatableParameterValidationException(
                "Video resolution is not supported: {name} ({resolution}, {quality}p), must be 480-720p.",
                name=name,
                resolution=f"{width}x{height}",
                quality=quality,
            )
        frame_pixels = width * height
        if not self.MIN_FRAME_PIXELS <= frame_pixels <= self.MAX_FRAME_PIXELS:
            raise TranslatableParameterValidationException(
                "Video frame pixel count is not supported: {name} ({resolution}, {pixels}), must be {min_pixels}-{max_pixels}.",
                name=name,
                resolution=f"{width}x{height}",
                pixels=frame_pixels,
                min_pixels=self.MIN_FRAME_PIXELS,
                max_pixels=self.MAX_FRAME_PIXELS,
            )

    def _validate_frame_range_geometry(self, name: str, source: dict) -> None:
        """Check the output size frozen at submission, when one was captured."""
        try:
            width = int(source.get("output_width"))
            height = int(source.get("output_height"))
        except (TypeError, ValueError):
            return
        if width <= 0 or height <= 0:
            return
        self._validate_video_geometry(name, width, height)

    def _pending_frame_range_sources(self, params: dict) -> list[dict]:
        """Frame-range sources the render processor has not materialized yet."""
        if str(params.get("reference_strategy") or "") == "StartEndFrame":
            return []
        media = params.get("multi_source_media")
        sources = self._render_source_info(params).get("render_sources")
        if not isinstance(sources, list):
            return []
        return [
            source
            for source in sources
            if isinstance(source, dict)
            and self._is_frame_range_source(source)
            and self._source_is_pending(source, media)
        ]

    @staticmethod
    def _is_frame_range_source(source: dict) -> bool:
        raw_type = source.get("source_type")
        return str(getattr(raw_type, "value", raw_type) or "") == "video_frame_range"

    @staticmethod
    def _frame_range_source_name(source: dict) -> str:
        return str(source.get("name") or "Video Frame Range")

    @staticmethod
    def _frame_range_source_seconds(source: dict) -> float | None:
        """The duration the frame-range editor already froze for this source."""
        if not SD2MediaValidator._is_frame_range_source(source):
            return None
        try:
            seconds = float(source.get("duration_seconds") or 0.0)
        except (TypeError, ValueError, OverflowError):
            return None
        return seconds if math.isfinite(seconds) and seconds > 0.0 else None

    @staticmethod
    def _render_source_info(params: dict) -> dict:
        by_param = params.get("__render_source_info_by_param")
        info = by_param.get("multi_source_media") if isinstance(by_param, dict) else None
        if isinstance(info, dict):
            return info
        legacy = params.get("__render_source_info")
        return legacy if isinstance(legacy, dict) else {}

    @staticmethod
    def _source_is_pending(source: dict, media: object) -> bool:
        """Only count a virtual source whose submission slot is still empty."""
        if not isinstance(media, list):
            return True
        raw_index = source.get("seq")
        try:
            index = int(raw_index) - 1 if raw_index is not None else int(source.get("index", -1))
        except (TypeError, ValueError):
            index = -1
        if 0 <= index < len(media):
            value = media[index]
            return not (isinstance(value, str) and value.strip())
        return True

    def validate(self, context: ProviderValidationContext) -> None:
        self._validate_prompt(context.params)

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

        self._validate_audio_only(context, image_paths, video_paths, audio_paths)
        self._validate_counts(context, image_paths, video_paths, audio_paths)
        self._validate_images(image_paths)
        self._validate_audio(audio_paths)
        self._validate_videos(video_paths)

    def _validate_counts(
        self,
        context: ProviderValidationContext,
        image_paths: list[Path],
        video_paths: list[Path],
        audio_paths: list[Path],
    ) -> None:
        param_name = (
            "start_end_frames"
            if context.params.get("reference_strategy") == "StartEndFrame"
            else "multi_source_media"
        )
        definition = context.model_config.get_parameter(param_name) or {}
        limit = definition.get("limit")
        total = len(image_paths) + len(video_paths) + len(audio_paths)
        if isinstance(limit, int) and total > limit:
            raise TranslatableParameterValidationException(
                "Too many reference assets: {count}, must be at most {limit}.",
                count=total,
                limit=limit,
            )

        type_limits = definition.get("type_limits")
        if not isinstance(type_limits, dict):
            return
        counts = {
            MediaType.IMAGE.value: len(image_paths),
            MediaType.VIDEO.value: len(video_paths),
            MediaType.AUDIO.value: len(audio_paths),
        }
        for media_type, count in counts.items():
            type_limit = type_limits.get(media_type)
            if isinstance(type_limit, int) and count > type_limit:
                raise TranslatableParameterValidationException(
                    "Too many {media_type} references: {count}, must be at most {limit}.",
                    media_type=media_type,
                    count=count,
                    limit=type_limit,
                )

    def _validate_audio_only(
        self,
        context: ProviderValidationContext,
        image_paths: list[Path],
        video_paths: list[Path],
        audio_paths: list[Path],
    ) -> None:
        """The backend rejects audio-only references on create unless the model declares ``audio_only``.

        Only Seedance 2.5 accepts them; the parameter definition carries that
        flag so the rule follows the catalog rather than a model name.
        """
        if not audio_paths or image_paths or video_paths:
            return
        definition = context.model_config.get_parameter("multi_source_media") or {}
        if definition.get("audio_only") is True:
            return
        raise TranslatableParameterValidationException(
            "Audio references must be accompanied by at least one image or video."
        )

    def _validate_audio_formats(self, paths: list[str]) -> None:
        """The video pre-upload takes MP3 / WAV audio only; other audio must not reach the upload."""
        for raw_path in paths:
            is_audio = (
                MEDIA_FORMATS.media_type_for(raw_path) == MediaType.AUDIO
                or infer_media_type(raw_path) == MediaType.AUDIO
            )
            if is_audio and not MEDIA_FORMATS.is_supported(raw_path, "generation_reference"):
                raise TranslatableParameterValidationException(
                    "Audio references must be MP3 or WAV: {name}",
                    name=Path(raw_path).name,
                )

    def _validate_prompt(self, params: dict) -> None:
        prompt = params.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise TranslatableParameterValidationException("Prompt cannot be empty.")

    def _collect_asset_paths(self, params: dict) -> list[str]:
        if str(params.get("reference_strategy") or "") == "StartEndFrame":
            value = params.get("start_end_frames") or params.get("reference_images") or []
        else:
            value = params.get("multi_source_media") or params.get("reference_images") or []

        if isinstance(value, str):
            return [value] if value else []
        if not isinstance(value, list):
            return []
        return [path for path in value if isinstance(path, str) and path]

    def _validate_images(self, paths: list[Path]) -> None:
        for path in paths:
            size = path.stat().st_size
            if size >= self.MAX_IMAGE_BYTES:
                raise TranslatableParameterValidationException(
                    "Image file is too large: {name} ({size}), must be less than 10 MB.",
                    name=path.name,
                    size=self._format_size(size),
                )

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

        if total_duration > self.MAX_AUDIO_DURATION_SEC:
            raise TranslatableParameterValidationException(
                "Audio total duration is too long: {duration:.2f}s, must be at most {limit:.0f}s.",
                duration=total_duration,
                limit=self.MAX_AUDIO_DURATION_SEC,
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
        """Reject a single reference clip outside the model's per-clip window.

        Seedance 2.0 / MiniMax-H3 accept 2~15 s per clip; Seedance 2.5 widens
        the window to 2~30 s. The backend checks the same bound at task
        creation, so over-limit clips are refused here before any pre-charge.
        """
        if not self.MIN_CLIP_DURATION_SEC <= duration <= self.MAX_CLIP_DURATION_SEC:
            raise TranslatableParameterValidationException(
                "{kind} clip duration is not supported: {name} ({duration:.2f}s), must be {min_sec:.0f}-{max_sec:.0f}s.",
                kind=kind,
                name=name,
                duration=duration,
                min_sec=self.MIN_CLIP_DURATION_SEC,
                max_sec=self.MAX_CLIP_DURATION_SEC,
            )

    def _format_size(self, size_bytes: int) -> str:
        return f"{size_bytes / (1024 * 1024):.2f} MB"
