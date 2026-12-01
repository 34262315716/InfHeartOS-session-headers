from __future__ import annotations

from .sd2_media_validator import SD2MediaValidator


class Seedance25MediaValidator(SD2MediaValidator):
    """Validate Seedance 2.5 reference assets before request building.

    Seedance 2.5 widens the reference-video and reference-audio windows: each
    clip may run 2~30 s and each kind may total at most 30 s. Image,
    resolution and byte rules are inherited from :class:`SD2MediaValidator`.
    """

    MIN_CLIP_DURATION_SEC = 2.0
    MAX_CLIP_DURATION_SEC = 30.0
    MAX_TOTAL_DURATION_SEC = 30.0
    MAX_AUDIO_DURATION_SEC = 30.0
