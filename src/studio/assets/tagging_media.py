"""Local preview preparation using Blender's existing image and video decoders."""
from __future__ import annotations

from pathlib import Path
import threading
import time

import OpenImageIO as oiio

from .tagging import file_stamp
from ..core.media_colors import color_names
from ..video_decoder import FFmpegDecoder


def preview_image(source: str, destination: Path) -> tuple[str, ...]:
    before = file_stamp(source)
    image = oiio.ImageBuf(source)
    if not image.read():
        raise ValueError("Unable to read asset preview")
    spec = image.spec()
    factor = min(1, 1280 / max(spec.width, spec.height))
    resized = oiio.ImageBufAlgo.resize(image, roi=oiio.ROI(0, max(1, round(spec.width * factor)), 0, max(1, round(spec.height * factor)), 0, 1, 0, min(4, spec.nchannels)))
    if not resized.write(str(destination)):
        raise ValueError("Unable to prepare asset preview")
    if file_stamp(source) != before:
        raise ValueError("Asset previews changed; confirm again")
    pixels = resized.get_pixels(oiio.UINT8)
    return color_names(pixels) if pixels.shape[-1] >= 3 else ()


def video_previews(source: str, directory: Path, cancel: threading.Event) -> tuple[tuple[str, ...], tuple[str, ...]]:
    decoder = FFmpegDecoder(queue_size=2, compute_float=False)
    paths, colors = [], []
    try:
        info = decoder.open(source, max_dimension=1280)
        for index, fraction in enumerate((.1, .5, .9)):
            if cancel.is_set():
                raise InterruptedError("Canceled")
            target = max(0, info.duration * fraction)
            decoder.seek(target, discard_preroll=True)
            deadline, frame = time.monotonic() + 8, None
            while not cancel.is_set() and time.monotonic() < deadline:
                frame = decoder.decode_next_frame()
                if frame is not None and frame.pts >= target - .15:
                    break
                frame = None
                if decoder.eof:
                    break
                cancel.wait(.01)
            if frame is None:
                raise ValueError("Unable to sample video frames")
            path = directory / f"frame-{index}.png"
            image = oiio.ImageBuf(frame.data)
            if not image.write(str(path)):
                raise ValueError("Unable to prepare asset preview")
            paths.append(str(path))
            colors.extend(color_names(frame.data))
        return tuple(paths), tuple(dict.fromkeys(colors))
    finally:
        decoder.close()
