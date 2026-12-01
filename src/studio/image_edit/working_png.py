"""Fast PNG writer for working revisions: parallel deflate + streaming hash.

Editing revisions are rewritten constantly, so speed beats file size here.
Like pigz, row bands are filtered (PNG "Sub") and deflated on several threads
(zlib releases the GIL), then joined into one standard zlib stream: every band
but the last ends on a byte-aligned sync flush, and the Adler-32 checksums are
combined arithmetically. The output is an ordinary 8-bit RGBA PNG readable by
OIIO, Pillow and Blender; exported files keep their normal compression.
Hashing (BLAKE2b-256, a content key only) happens on the bytes as they are
written, so the document can name the asset without reading the file back.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from hashlib import blake2b
import os
from pathlib import Path
import struct
from typing import NamedTuple
import zlib

import numpy as np


_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_BAND_ROWS = 256
_LEVEL = 1
_ADLER_BASE = 65521
_POOL = ThreadPoolExecutor(max_workers=max(1, min(4, (os.cpu_count() or 2) - 1)),
                           thread_name_prefix="image-png-deflate")
# One deflated row band: raw-deflate data, Adler-32 of its filtered bytes, their length.
_Band = tuple[bytes, int, int]


class WorkingPngBands(NamedTuple):
    """Deflated bands of a written working PNG, reusable for unchanged rows."""

    size: tuple[int, int]
    bands: tuple[_Band, ...]


class _HashingFile:
    def __init__(self, path: Path) -> None:
        self._file = path.open("wb")
        # BLAKE2b-256 keeps the 64-hex asset-name shape and is ~5x faster
        # than SHA-256 in Blender's Python, whose hashlib lacks SHA extensions.
        self.digest = blake2b(digest_size=32)

    def write(self, data: bytes | memoryview) -> None:
        self.digest.update(data)
        self._file.write(data)

    def close(self) -> None:
        self._file.flush()
        os.fsync(self._file.fileno())
        self._file.close()


def _chunk(output: _HashingFile, kind: bytes, payload: bytes) -> None:
    output.write(struct.pack(">I", len(payload)))
    output.write(kind)
    output.write(payload)
    output.write(struct.pack(">I", zlib.crc32(payload, zlib.crc32(kind)) & 0xFFFFFFFF))


def _adler32_combine(first: int, second: int, second_length: int) -> int:
    """zlib's adler32_combine: checksum of A+B from those of A and B."""
    remainder = second_length % _ADLER_BASE
    sum1 = first & 0xFFFF
    sum2 = (remainder * sum1) % _ADLER_BASE
    sum1 += (second & 0xFFFF) + _ADLER_BASE - 1
    sum2 += ((first >> 16) & 0xFFFF) + ((second >> 16) & 0xFFFF) + _ADLER_BASE - remainder
    return (sum1 % _ADLER_BASE) | ((sum2 % _ADLER_BASE) << 16)


def _deflate_band(rgba: np.ndarray, start: int, rows: int, last: bool) -> _Band:
    """Sub-filter and raw-deflate one band; returns data, Adler-32 and raw length."""
    width = rgba.shape[1]
    source = rgba[start:start + rows].reshape(rows, width * 4)
    band = np.empty((rows, 1 + width * 4), dtype=np.uint8)
    band[:, 0] = 1  # PNG filter type 1 (Sub): byte minus the same channel one pixel left
    band[:, 1:5] = source[:, :4]
    np.subtract(source[:, 4:], source[:, :-4], out=band[:, 5:])
    compressor = zlib.compressobj(_LEVEL, zlib.DEFLATED, -15)
    data = compressor.compress(band) + compressor.flush(zlib.Z_FINISH if last else zlib.Z_SYNC_FLUSH)
    return data, zlib.adler32(band), band.nbytes


def write_working_png(path: Path, rgba: np.ndarray) -> str:
    """Write straight-alpha uint8 RGBA as PNG and return its BLAKE2b-256 hex digest."""
    return write_working_png_bands(path, rgba)[0]


def write_working_png_bands(path: Path, rgba: np.ndarray, previous: WorkingPngBands | None = None,
                            changed_rows: tuple[int, int] = (0, 0)) -> tuple[str, WorkingPngBands]:
    """``write_working_png`` that re-deflates only bands overlapping ``changed_rows``.

    ``previous`` holds the deflated bands of an image of the same size that
    equals ``rgba`` outside rows ``[changed_rows[0], changed_rows[1])``; the
    output is byte-identical to a full write. Returns the digest and the bands.
    """
    if rgba.dtype != np.uint8 or rgba.ndim != 3 or rgba.shape[2] != 4 or not rgba.size:
        raise ValueError("Working PNGs require non-empty uint8 RGBA pixels")
    height, width = rgba.shape[:2]
    if previous is not None and previous.size != (width, height):
        previous = None
    first, last = changed_rows
    bands: list[Future[_Band] | _Band] = []
    for index, start in enumerate(range(0, height, _BAND_ROWS)):
        rows = min(_BAND_ROWS, height - start)
        if previous is not None and (start + rows <= first or start >= last):
            bands.append(previous.bands[index])
        else:
            bands.append(_POOL.submit(_deflate_band, rgba, start, rows, start + _BAND_ROWS >= height))
    output = _HashingFile(path)
    written: list[_Band] = []
    try:
        output.write(_SIGNATURE)
        _chunk(output, b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
        checksum = 1
        for index, band in enumerate(bands):
            result = band.result() if isinstance(band, Future) else band
            written.append(result)
            data, band_checksum, length = result
            checksum = _adler32_combine(checksum, band_checksum, length)
            if index == 0:
                data = b"\x78\x01" + data  # zlib header: deflate, 32K window, fastest
            if index == len(bands) - 1:
                data += struct.pack(">I", checksum)
            _chunk(output, b"IDAT", data)
        _chunk(output, b"IEND", b"")
    finally:
        for band in bands:
            if isinstance(band, Future):
                band.cancel()
        output.close()
    return output.digest.hexdigest(), WorkingPngBands((width, height), tuple(written))
