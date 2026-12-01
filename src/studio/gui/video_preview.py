from __future__ import annotations

import time
from dataclasses import dataclass, field

import gpu
import numpy as np

from ..video_decoder import FFmpegDecoder, VideoFrame
from .texture import TexturePool
from . import effects_policy
from .video_playback_clock import VideoPlaybackClock


@dataclass
class _Playback:
    path: str
    decoder: FFmpegDecoder
    tex_key: str
    tex_id: int | None = None
    fps: float = 24.0
    muted: bool = False
    audio_handle: object | None = None
    clock: VideoPlaybackClock = field(init=False)

    def __post_init__(self):
        self.clock = VideoPlaybackClock(self.fps)


def _create_frame_texture(tex_key: str, frame: VideoFrame) -> int:
    height, width = frame.data.shape[:2]
    pixels = frame.float_data
    if pixels.size == 0:
        pixels = frame.data.ravel().astype(np.float32) * (1.0 / 255.0)
    gpu_buf = gpu.types.Buffer("FLOAT", pixels.size, pixels)
    gpu_tex = gpu.types.GPUTexture((width, height), format="RGBA8", data=gpu_buf)
    tex_id = id(gpu_tex)
    TexturePool.TEXTURE_MAP[tex_key] = gpu_tex
    TexturePool.TEXTURE_ID_MAP[tex_id] = gpu_tex
    return tex_id


def _release_texture(tex_key: str | None, tex_id: int | None) -> None:
    if tex_key is not None:
        TexturePool.TEXTURE_MAP.pop(tex_key, None)
    if tex_id is not None:
        TexturePool.pop_tex(tex_id)


def calc_video_hover_preview_size(
    tex_width: int,
    tex_height: int,
    *,
    max_width: float | None = None,
    max_height: float | None = None,
    factor: float = 1,
) -> tuple[float, float]:
    """Preferred size from prefs, then fit inside max_width/max_height (same idea as image tooltips)."""
    from ...utils import get_pref

    pref = get_pref()
    preview_w = max(1.0, float(pref.video_hover_preview_scale) * float(pref.video_hover_preview_fixed_width))
    preview_h = preview_w * tex_height / max(tex_width, 1)
    if max_width is not None and preview_w > max_width > 0:
        scale = max_width * factor / preview_w
        preview_w *= scale
        preview_h *= scale
    if max_height is not None and preview_h > max_height > 0:
        scale = max_height * factor / preview_h
        preview_w *= scale
        preview_h *= scale
    return preview_w, preview_h


class VideoThumbnailCache:
    """Video covers use the same viewport queue, disk cache and GPU budget as images."""

    @staticmethod
    def get_tex_id(path: str, fallback_tex_id: int) -> int:
        tex_id = TexturePool.get_preview_tex_id(path,
            max_dimension=effects_policy.budget().thumbnail_dimension, kind="video")
        return fallback_tex_id if TexturePool.is_placeholder_tex_id(tex_id) else tex_id

    @staticmethod
    def get_tex(tex_id: int) -> gpu.types.GPUTexture | None:
        return TexturePool.get_tex(tex_id)


class VideoPlaybackPreview:
    """Owned looping playback, requested by a visible surface each frame."""

    def __init__(self) -> None:
        self._playback: _Playback | None = None
        self._playback_failed_paths: set[str] = set()
        self._requested_path: str | None = None
        self._requested_muted = False
        self._audio_device: object | None = None
        self._texture_prefix = f"video_playback:{id(self)}"

    def get_tex_id(self, path: str, fallback_tex_id: int) -> int:
        playback = self._playback
        if playback is None or playback.path != path:
            return fallback_tex_id
        if getattr(playback.decoder, "error", ""):
            self._playback_failed_paths.add(path)
            self._close_playback()
            return fallback_tex_id

        now = time.monotonic()
        started = playback.clock.started
        frame = playback.clock.advance(playback.decoder, now)
        # Efficient mode silences previews that would play their sound.
        silenced = effects_policy.media_muted()
        if silenced and playback.audio_handle is not None:
            self._stop_audio(playback)
        if frame is not None:
            self._replace_playback_texture(playback, frame)
            if not started and not playback.muted and not silenced:
                self._restart_audio(playback)
        elif playback.clock.loop_due(playback.decoder, now):
            playback.decoder.seek(0.0)
            playback.clock.reset()
            self._stop_audio(playback)
        return playback.tex_id or fallback_tex_id

    def mark_hovered(self, path: str, *, muted: bool = False) -> None:
        if effects_policy.automatic_video_allowed():
            self.mark_requested(path, muted=muted)
        else:
            self._requested_path = None

    def mark_requested(self, path: str, *, muted: bool = False) -> None:
        """Request one playback path for the next frame.

        Callers submit a request while drawing the owning surface and finish it
        once per frame.  Muted requests share the decoder and loop behavior but
        never create an ``aud`` device, which is the safe default for the
        welcome page.
        """
        self._requested_path = path
        self._requested_muted = muted

    def finish_frame(self) -> None:
        path = self._requested_path
        muted = self._requested_muted
        self._requested_path = None
        self._requested_muted = False

        if not path or not effects_policy.automatic_video_allowed():
            self._close_playback()
            return
        if path in self._playback_failed_paths:
            self._close_playback()
            return
        if (self._playback is None or self._playback.path != path
                or self._playback.muted != muted):
            self._open_playback(path, muted=muted)

    def shutdown(self) -> None:
        self._requested_path = None
        self._requested_muted = False
        self._close_playback()
        self._playback_failed_paths.clear()
        self._audio_device = None

    def _open_playback(self, path: str, *, muted: bool = False) -> None:
        self._close_playback()
        decoder = None
        try:
            decoder = FFmpegDecoder(queue_size=3, compute_float=True)
            info = decoder.open(path, max_dimension=effects_policy.budget().hover_video_dimension)
        except Exception:
            if decoder is not None:
                decoder.close()
            self._playback_failed_paths.add(path)
            return
        self._playback_failed_paths.discard(path)
        playback = _Playback(path=path, decoder=decoder, tex_key=self._playback_key(path),
                             fps=info.fps or 24.0, muted=muted)
        self._playback = playback

    def _close_playback(self) -> None:
        playback = self._playback
        self._playback = None
        if playback is None:
            return
        if playback.tex_id is not None:
            _release_texture(playback.tex_key, playback.tex_id)
        self._stop_audio(playback)
        playback.decoder.close()

    @staticmethod
    def _replace_playback_texture(playback: _Playback, frame: VideoFrame) -> None:
        old_tex_id = playback.tex_id
        playback.tex_id = _create_frame_texture(playback.tex_key, frame)
        if old_tex_id is not None:
            TexturePool.pop_tex(old_tex_id)

    @staticmethod
    def get_tex(tex_id: int) -> gpu.types.GPUTexture | None:
        return TexturePool.get_tex(tex_id)

    def _playback_key(self, path: str) -> str:
        return f"{self._texture_prefix}:{path}"

    def _get_audio_device(self):
        if self._audio_device is not None:
            return self._audio_device
        try:
            import aud

            self._audio_device = aud.Device()
        except Exception:
            self._audio_device = None
        return self._audio_device

    def _start_audio(self, path: str) -> object | None:
        device = self._get_audio_device()
        if device is None:
            return None
        try:
            import aud

            sound = aud.Sound.file(path)
            return device.play(sound)
        except Exception:
            return None

    def _restart_audio(self, playback: _Playback) -> None:
        self._stop_audio(playback)
        playback.audio_handle = self._start_audio(playback.path)

    @staticmethod
    def _stop_audio(playback: _Playback) -> None:
        handle = playback.audio_handle
        playback.audio_handle = None
        if handle is None:
            return
        try:
            handle.stop()
        except Exception:
            pass
