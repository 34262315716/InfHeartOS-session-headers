"""Convert Tripo's headerless 32-byte Gaussian records to SPZ v3 or Gaussian PLY."""
from __future__ import annotations

import gzip
import math
from os import SEEK_END
from pathlib import Path
from struct import pack
from tempfile import NamedTemporaryFile
from typing import BinaryIO

import numpy as np
from numpy.typing import NDArray

from .splat import SPLAT_EXTENSION


class SplatConversionError(ValueError):
    """An input cannot be converted as a Tripo Gaussian Splat."""


_RECORD = np.dtype([
    ("position", "<f4", (3,)), ("scale", "<f4", (3,)),
    ("rgba", "u1", (4,)), ("rotation", "u1", (4,)),
])
_CHUNK_POINTS = 256 * 1024
SH_C0 = 0.28209479177387814
_FRACTIONAL_BITS = 12
_PLY_FIELDS = (
    "x", "y", "z", "rot_0", "rot_1", "rot_2", "rot_3",
    "scale_0", "scale_1", "scale_2", "opacity", "f_dc_0", "f_dc_1", "f_dc_2",
)


def _point_count(source: Path, stream: BinaryIO) -> int:
    size = stream.seek(0, SEEK_END)
    count, remainder = divmod(size, _RECORD.itemsize)
    if source.suffix.lower() != SPLAT_EXTENSION or not 0 < count < (1 << 31) or remainder:
        raise SplatConversionError("Invalid Gaussian Splat file")
    return count


def splat_point_count(source: Path) -> int:
    """How many points (32-byte records) the splat file holds."""
    with source.open("rb") as stream:
        return _point_count(source, stream)


def splat_extent(source: Path) -> tuple[float, float, float]:
    """The splat's size as Blender places it (X, Y, Z), read from the records' centres alone.

    The file stores right-down-forward axes; Blender gets X, the forward axis as
    Y and the down axis as Z (``write_splat_spz`` turns it a half-turn about X).
    About 5 ms for an 8 MB file: positions only, read a chunk at a time.
    """
    with source.open("rb") as stream:
        count = _point_count(source, stream)
        stream.seek(0)
        low = np.full(3, np.inf)
        high = np.full(3, -np.inf)
        for start in range(0, count, _CHUNK_POINTS):
            positions = _read_chunk(stream, min(count - start, _CHUNK_POINTS))["position"]
            if not np.isfinite(positions).all():
                raise SplatConversionError("Invalid Gaussian Splat file")
            low = np.minimum(low, positions.min(axis=0))
            high = np.maximum(high, positions.max(axis=0))
    width, down, forward = (high - low).tolist()
    return float(width), float(forward), float(down)


def splat_preview_points(source: Path, limit: int) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """At most ``limit`` evenly spaced points for a quick preview: Blender-axis positions and straight RGBA.

    Positions turn as ``splat_extent`` describes (X, forward as Y, up as Z);
    colours are the records' own sRGB bytes, so the preview reads like the
    splat without lighting. Transparent points are dropped.
    """
    with source.open("rb") as stream:
        count = _point_count(source, stream)
        stride = max(1, math.ceil(count / max(1, limit)))
        stream.seek(0)
        positions, colors = [], []
        for start in range(0, count, _CHUNK_POINTS):
            records = _read_chunk(stream, min(count - start, _CHUNK_POINTS))[(-start) % stride::stride]
            records = records[records["rgba"][:, 3] > 8]
            if not len(records):
                continue
            centre = records["position"].astype(np.float32)
            if not np.isfinite(centre).all():
                raise SplatConversionError("Invalid Gaussian Splat file")
            positions.append(np.column_stack((centre[:, 0], centre[:, 2], -centre[:, 1])))
            colors.append(records["rgba"].astype(np.float32) / 255.0)
    if not positions:
        raise SplatConversionError("Invalid Gaussian Splat file")
    return np.concatenate(positions), np.concatenate(colors)


def _read_chunk(stream: BinaryIO, count: int) -> np.ndarray:
    data = stream.read(count * _RECORD.itemsize)
    if len(data) != count * _RECORD.itemsize:
        raise SplatConversionError("Invalid Gaussian Splat file")
    return np.frombuffer(data, dtype=_RECORD)


def _validate_geometry(records: np.ndarray) -> None:
    scales = records["scale"]
    if not (np.isfinite(records["position"]).all() and np.isfinite(scales).all() and (scales > 0).all()):
        raise SplatConversionError("Invalid Gaussian Splat file")


def _unit_rotation(records: np.ndarray) -> NDArray[np.float64]:
    # Match the PlayCanvas decoder used to verify the Tripo sample.
    rotation = records["rotation"].astype(np.float64) - 127.5
    return rotation / np.linalg.norm(rotation, axis=1, keepdims=True)


def _base_color(records: np.ndarray) -> NDArray[np.float64]:
    return (records["rgba"][:, :3] / 255.0 - 0.5) / SH_C0


def _spz_positions(positions: NDArray[np.float32]) -> bytes:
    # RDF to RUB is a half-turn about X. SPZ uses signed 24-bit fixed point.
    fixed = positions.astype(np.float64) * (1 << _FRACTIONAL_BITS) * (1, -1, -1)
    fixed = np.copysign(np.floor(np.abs(fixed) + 0.5), fixed)
    if (fixed < -(1 << 23)).any() or (fixed >= (1 << 23)).any():
        raise SplatConversionError("Gaussian Splat positions are outside the SPZ range")
    shifted = fixed.astype(np.int32)[..., None] >> (0, 8, 16)
    return shifted.astype(np.uint8).tobytes()


def _spz_rotations(records: np.ndarray) -> bytes:
    # Rotate the ellipsoid as well as its center, then put w last for SPZ.
    rotation = _unit_rotation(records)[:, (0, 3, 2, 1)] * (1, -1, 1, -1)
    biggest = np.argmax(np.abs(rotation), axis=1)
    components = rotation[np.arange(4) != biggest[:, None]].reshape(-1, 3)
    negative = np.take_along_axis(rotation, biggest[:, None], axis=1) < 0
    sign = ((components < 0) ^ negative).astype(np.uint32)
    magnitude = np.floor(np.abs(components) * (511 * math.sqrt(2)) + 0.5).astype(np.uint32)
    words = (sign << 9) | magnitude
    packed = (biggest.astype(np.uint32) << 30) | (words[:, 0] << 20) | (words[:, 1] << 10) | words[:, 2]
    return packed.astype("<u4", copy=False).tobytes()


def _quantize(values: NDArray[np.float64]) -> bytes:
    return np.floor(values + 0.5).clip(0, 255).astype(np.uint8).tobytes()


def write_splat_spz(source: Path, target: Path) -> None:
    """Write a gzipped SPZ v3 in RUB coordinates to a caller-owned temporary file."""
    with source.open("rb") as stream:
        count = _point_count(source, stream)
        with gzip.GzipFile(filename=str(target), mode="wb", compresslevel=1, mtime=0) as output:
            output.write(pack("<4sIIBBBB", b"NGSP", 3, count, 0, _FRACTIONAL_BITS, 0, 0))
            # SPZ stores one contiguous stream per attribute. Chunk each pass
            # so an imported file cannot dictate an unbounded array allocation.
            for field in ("position", "alpha", "color", "scale", "rotation"):
                stream.seek(0)
                for start in range(0, count, _CHUNK_POINTS):
                    records = _read_chunk(stream, min(count - start, _CHUNK_POINTS))
                    if field == "position":
                        _validate_geometry(records)
                        data = _spz_positions(records["position"])
                    elif field == "alpha":
                        data = records["rgba"][:, 3].tobytes()
                    elif field == "color":
                        data = _quantize((_base_color(records) * 0.15 + 0.5) * 255)
                    elif field == "scale":
                        data = _quantize((np.log(records["scale"].astype(np.float64)) + 10) * 16)
                    else:
                        data = _spz_rotations(records)
                    output.write(data)


def write_splat_ply(source: Path, target: Path) -> None:
    """Write Gaussian PLY in source coordinates with finite opacity endpoints."""
    if source.resolve() == target.resolve():
        raise SplatConversionError("Invalid Gaussian Splat file")
    with source.open("rb") as stream, NamedTemporaryFile(dir=target.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            count = _point_count(source, stream)
            stream.seek(0)
            fields = "".join(f"property float {name}\n" for name in _PLY_FIELDS)
            output.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {count}\n{fields}end_header\n".encode("ascii"))
            for start in range(0, count, _CHUNK_POINTS):
                records = _read_chunk(stream, min(count - start, _CHUNK_POINTS))
                _validate_geometry(records)
                values = np.empty((len(records), len(_PLY_FIELDS)), dtype="<f4")
                values[:, :3] = records["position"]
                values[:, 3:7] = _unit_rotation(records)
                values[:, 7:10] = np.log(records["scale"].astype(np.float64))
                alpha = records["rgba"][:, 3] / 255.0
                interior = (alpha > 0) & (alpha < 1)
                opacity = np.where(alpha == 0, -20.0, 20.0)
                opacity[interior] = np.log(alpha[interior] / (1 - alpha[interior]))
                values[:, 10] = opacity
                values[:, 11:14] = _base_color(records)
                output.write(values.tobytes())
            output.close()
            temporary.replace(target)
        finally:
            output.close()
            temporary.unlink(missing_ok=True)
