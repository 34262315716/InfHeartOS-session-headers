from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AudioInfo:
    """Audio metadata read through Blender's aud module."""

    duration: float
    sample_rate: int = 0


def get_audio_info(filepath: str | Path) -> AudioInfo:
    """Read audio metadata without introducing external dependencies."""
    import aud

    sound = aud.Sound.file(str(filepath))
    sample_rate = 0
    try:
        specs = sound.specs
        if specs:
            sample_rate = int(specs[0])
    except Exception:
        pass
    # ``aud.Sound.length`` counts sample frames, not seconds.
    duration = float(sound.length) / sample_rate if sample_rate > 0 else 0.0
    return AudioInfo(duration=round(duration, 3), sample_rate=sample_rate)


def get_audio_duration(filepath: str | Path) -> float:
    """Return audio duration in seconds."""
    return get_audio_info(filepath).duration
