"""Bounded visible-card metadata jobs; no Blender data or GPU work on workers."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import threading
import time
import math

import numpy as np

from ...core.media_colors import color_names, dominant_palette, palette_from_samples, sample_rgb

@dataclass
class MediaMetadata:
    state: str = "loading"
    size_bytes: int = 0
    width: int = 0
    height: int = 0
    duration: float = 0.0
    fps: float = 0.0
    sample_rate: int = 0
    preview_path: str = ""
    frame: object = None
    members: tuple = ()
    waveform: tuple = ()
    error: str = ""
    colors: tuple[str, ...] = ()
    palette: tuple[dict, ...] = ()
    color_source: str = ""
    source_stamp: tuple[tuple[int, int] | None, ...] = ()


def sample_waveform(sound, duration, cancelled, *, bins=96):
    """Real PCM amplitude samples, bounded to 30 s or small windows across long audio."""
    if not math.isfinite(duration) or duration <= 0 or cancelled.is_set():
        return ()
    mono = sound.rechannel(1).resample(4000)
    if duration <= 30:
        pcm = mono.limit(0, duration).data().reshape(-1)
        if len(pcm) == 0:
            return ()
        values = [max((abs(float(value)) for value in pcm[index * len(pcm) // bins:(index + 1) * len(pcm) // bins]), default=0.0)
                  for index in range(bins)]
    else:
        values = []
        for index in range(bins):
            if cancelled.is_set():
                return ()
            center = duration * (index + .5) / bins
            pcm = mono.limit(max(0, center - .025), min(duration, center + .025)).data().reshape(-1)
            values.append(max((abs(float(value)) for value in pcm), default=0.0))
    return tuple(min(1.0, max(0.0, value)) if math.isfinite(value) else 0.0 for value in values)


def read_metadata(path, kind, preview_path, binary, cancelled):
    result = MediaMetadata()
    source = Path(path)
    if not source.exists():
        return MediaMetadata(state="missing", error="Asset source is unavailable")
    result.size_bytes = source.stat().st_size if source.is_file() else 0
    result.preview_path = preview_path if preview_path and Path(preview_path).is_file() else ""
    try:
        if kind == "group":
            from ..attachment_inputs import PendingAttachment, load_group_attachment
            group = load_group_attachment(PendingAttachment(path=path, preview_path=result.preview_path))
            result.members, result.preview_path = group.group_members, group.preview_path
        if kind == "image":
            # Use the shared image normalization cache for formats whose
            # decoder support varies by Blender build.  The source remains the
            # attachment identity; only the read-only preview path changes.
            result.preview_path = path
            try:
                from ...core.media_normalize import image_reference_policy, normalize_image_reference

                if image_reference_policy(path).requires_conversion:
                    normalized = normalize_image_reference(path)
                    if normalized.success and normalized.path is not None:
                        result.preview_path = str(normalized.path)
            except Exception:
                # Metadata can still be useful when OIIO supports the source
                # directly; keep the original path as a fallback.
                pass
        if result.preview_path:
            try:
                import OpenImageIO as oiio
                reader = oiio.ImageInput.open(result.preview_path)
                if reader is not None:
                    try:
                        spec = reader.spec()
                        result.width, result.height = int(spec.width), int(spec.height)
                        pixels = reader.read_image(format=oiio.UINT8)
                        if pixels is not None and pixels.shape[-1] >= 3:
                            result.colors = color_names(pixels)
                            result.palette = tuple(dominant_palette(pixels))
                            result.color_source = "cover" if kind != "image" else "image"
                    finally:
                        reader.close()
            except Exception:
                pass
        if kind == "audio":
            import aud
            sound = aud.Sound.file(path)
            result.sample_rate = int(sound.specs[0]) if sound.specs else 0
            result.duration = max(0.0, float(sound.length) / result.sample_rate) if result.sample_rate else 0.0
            try:
                result.waveform = sample_waveform(sound, result.duration, cancelled)
            except Exception:
                # A readable duration/playable source remains usable when PCM
                # sampling is unsupported; never substitute decorative bars.
                result.waveform = ()
        elif kind == "video" and not cancelled.is_set():
            from ...video_decoder import FFmpegDecoder
            decoder = FFmpegDecoder(blender_path=binary, queue_size=1, compute_float=True)
            try:
                info = decoder.open(path, max_dimension=384)
                result.duration, result.fps = info.duration, info.fps
                result.width, result.height = info.width, info.height
                # Prefer the frozen frame supplied by a board or attachment.
                if not result.preview_path:
                    deadline = time.monotonic() + 3.0
                    while not cancelled.is_set() and time.monotonic() < deadline:
                        result.frame = decoder.decode_next_frame()
                        if result.frame is not None or decoder.eof:
                            break
                        cancelled.wait(.01)
                if result.frame is not None:
                    result.colors = color_names(result.frame.data)
                samples = []
                for fraction in (.1, .5, .9):
                    if cancelled.is_set():
                        break
                    target = max(0, info.duration * fraction)
                    decoder.seek(target, discard_preroll=True)
                    deadline = time.monotonic() + 3
                    while not cancelled.is_set() and time.monotonic() < deadline:
                        frame = decoder.decode_next_frame()
                        if frame is not None and frame.pts >= target - .15:
                            samples.append(sample_rgb(frame.data))
                            break
                        if decoder.eof:
                            break
                        cancelled.wait(.01)
                if samples:
                    result.palette = tuple(palette_from_samples(np.concatenate(samples)))
                    result.color_source = "sampled_frames"
            finally:
                decoder.close()
        result.state = "ready"
    except Exception as exc:
        result.state, result.error = "error", str(exc)
    return result


class MediaMetadataCache:
    MAX_ITEMS = 96

    def __init__(self, reader=read_metadata):
        self._reader = reader
        self._items = OrderedDict()
        self._jobs = {}
        self._executor = None
        self._cancelled = threading.Event()

    def get(self, path, kind, preview_path="", *, binary=None):
        stamps = []
        for value in (path, preview_path):
            try:
                stat = Path(value).stat() if value else None
                stamps.append((stat.st_size, stat.st_mtime_ns) if stat else None)
            except OSError:
                stamps.append(None)
        key = (str(path), str(kind), str(preview_path), *stamps)
        if key not in self._items:
            if self._executor is None:
                self._cancelled = threading.Event()
                self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="GenesisMetadata")
            self._items[key] = MediaMetadata()
            self._jobs[key] = self._executor.submit(self._reader, *key[:3], binary, self._cancelled)
        self._items.move_to_end(key)
        future = self._jobs.get(key)
        if future is not None and future.done():
            self._jobs.pop(key, None)
            try:
                self._items[key] = future.result()
                self._items[key].source_stamp = key[3:]
            except Exception as exc:
                self._items[key] = MediaMetadata(state="error", error=str(exc))
        while len(self._items) > self.MAX_ITEMS:
            old, _value = self._items.popitem(last=False)
            job = self._jobs.pop(old, None)
            if job is not None:
                job.cancel()
        return self._items[key]

    def close(self):
        self._cancelled.set()
        for future in self._jobs.values():
            future.cancel()
        self._jobs.clear()
        self._items.clear()
        executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
