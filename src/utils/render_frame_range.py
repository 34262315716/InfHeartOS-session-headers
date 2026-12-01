"""Pure frame-range normalization and sizing helpers used by render flows."""

import math


FRAME_RANGE_MAX_FRAMES = 720
FRAME_RANGE_MAX_FILE_BYTES = 200 * 1024 * 1024
FRAME_RANGE_DEFAULT_RESOLUTION = "720p"
FRAME_RANGE_MODE_FRAMES = "frames"
FRAME_RANGE_MODE_TIME = "time"
FRAME_RANGE_RESOLUTIONS: dict[str, tuple[str, int | None]] = {
    "360p": ("360P", 360),
    "480p": ("480P", 480),
    "720p": ("720P", 720),
    "1080p": ("1080P", 1080),
    "origin": ("Original", None),
}


def normalize_frame_range_mode(value: object) -> str:
    return (
        FRAME_RANGE_MODE_TIME
        if str(value or "").strip().lower() == FRAME_RANGE_MODE_TIME
        else FRAME_RANGE_MODE_FRAMES
    )


def effective_scene_fps(fps: object, fps_base: object = 1.0) -> float:
    try:
        value = float(fps) / float(fps_base)
    except (TypeError, ValueError, ZeroDivisionError):
        value = 0.0
    return value if math.isfinite(value) and value > 0.0 else 1.0


def frame_count_from_duration(duration_seconds: object, fps: object, fps_base: object = 1.0) -> int:
    try:
        duration = float(duration_seconds)
    except (TypeError, ValueError):
        duration = 0.0
    if not math.isfinite(duration):
        duration = 0.0
    return max(1, min(FRAME_RANGE_MAX_FRAMES, int(round(max(0.0, duration) * effective_scene_fps(fps, fps_base)))))


def frame_range_from_duration(frame_start: object, duration_seconds: object, fps: object, fps_base: object = 1.0) -> tuple[int, int]:
    start = int(frame_start)
    return start, start + frame_count_from_duration(duration_seconds, fps, fps_base) - 1


def duration_from_frame_range(frame_start: object, frame_end: object, fps: object, fps_base: object = 1.0) -> float:
    start, end = sorted((int(frame_start), int(frame_end)))
    return (end - start + 1) / effective_scene_fps(fps, fps_base)


def resolve_frame_range_bounds(frame_start: object, frame_end: object, *, mode: object = FRAME_RANGE_MODE_FRAMES, duration_seconds: object = 0.0, fps: object = 1.0, fps_base: object = 1.0) -> tuple[int, int]:
    if normalize_frame_range_mode(mode) == FRAME_RANGE_MODE_TIME:
        return frame_range_from_duration(frame_start, duration_seconds, fps, fps_base)
    return validate_frame_range_bounds(frame_start, frame_end)


def normalize_frame_range_resolution(value: object) -> str:
    key = str(value or "").strip().lower()
    if key in {"original", "source"}:
        key = "origin"
    if key in {"360", "480", "720", "1080"}:
        key += "p"
    return key if key in FRAME_RANGE_RESOLUTIONS else FRAME_RANGE_DEFAULT_RESOLUTION


def validate_frame_range_bounds(frame_start: object, frame_end: object) -> tuple[int, int]:
    start, end = sorted((int(frame_start), int(frame_end)))
    frame_count = end - start + 1
    if frame_count > FRAME_RANGE_MAX_FRAMES:
        raise ValueError(f"Frame range exceeds the {FRAME_RANGE_MAX_FRAMES}-frame limit: {frame_count}")
    return start, end


def frame_range_output_dimensions(resolution_x: int, resolution_y: int, resolution_percentage: int, resolution: object) -> tuple[int, int]:
    percentage = max(1, int(resolution_percentage)) / 100.0
    original_width = max(2.0, float(resolution_x) * percentage)
    original_height = max(2.0, float(resolution_y) * percentage)
    _label, target_short_edge = FRAME_RANGE_RESOLUTIONS[normalize_frame_range_resolution(resolution)]
    scale = 1.0 if target_short_edge is None else min(1.0, float(target_short_edge) / min(original_width, original_height))

    def even_dimension(value: float) -> int:
        dimension = int(value)
        return max(2, dimension - (dimension % 2))

    return even_dimension(original_width * scale), even_dimension(original_height * scale)


def frame_range_source_output_size(
    source: dict[str, object],
    resolution_x: object,
    resolution_y: object,
    resolution_percentage: object,
) -> tuple[int, int] | None:
    """Output size a video-frame-range source will render at.

    ``None`` means the item is not a video frame range or its scene size cannot
    be resolved, so callers must not invent a resolution verdict.
    """
    raw_type = source.get("source_type")
    if str(getattr(raw_type, "value", raw_type) or "") != "video_frame_range":
        return None
    try:
        return frame_range_output_dimensions(
            resolution_x,
            resolution_y,
            resolution_percentage,
            source.get("resolution"),
        )
    except (TypeError, ValueError, OverflowError):
        return None
