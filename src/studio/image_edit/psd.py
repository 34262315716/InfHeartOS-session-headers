"""Read and write a practical subset of Adobe Photoshop PSD files.

Covered: 8-bit RGB documents with pixel layers (name incl. Unicode, offset,
opacity, visibility, blend key, user layer mask) plus the flattened composite.
Reading also accepts 16-bit and grayscale composites, RLE/ZIP channel
compression and group dividers (flattened with a warning). Adjustment layers,
smart objects and layer effects are not interpreted.

Performance: writing uses uncompressed planes (no per-byte work; one
``tobytes`` per channel). Reading decodes RLE row packets in Python, which
is the format's inherent cost; it runs on a worker thread.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import struct
import zlib

import numpy as np


MAX_PSD_EDGE = 30000
_SIGNATURE = b"8BPS"
_RESOURCE = b"8BIM"


@dataclass(frozen=True)
class PsdLayer:
    """One pixel layer; ``rgba`` is straight alpha at ``(left, top)``."""

    name: str
    rgba: np.ndarray
    left: int = 0
    top: int = 0
    opacity: float = 1.0
    visible: bool = True
    blend_mode: str = "norm"
    mask: np.ndarray | None = None
    mask_rect: tuple[int, int, int, int] = (0, 0, 0, 0)
    mask_default: int = 255
    mask_enabled: bool = True


@dataclass(frozen=True)
class PsdDocument:
    width: int
    height: int
    layers: tuple[PsdLayer, ...] = ()
    composite: np.ndarray | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)


# --------------------------------------------------------------------------
# writing

def _pascal_name(name: str) -> bytes:
    raw = name.encode("mac_roman", errors="replace")[:255]
    data = bytes((len(raw),)) + raw
    return data + b"\0" * (-len(data) % 4)


def _unicode_name_block(name: str) -> bytes:
    text = name.encode("utf-16-be")
    payload = struct.pack(">I", len(name)) + text
    payload += b"\0" * (-len(payload) % 4)
    return _RESOURCE + b"luni" + struct.pack(">I", len(payload)) + payload


def _layer_channels(layer: PsdLayer) -> list[tuple[int, bytes]]:
    rgba = np.ascontiguousarray(layer.rgba)
    channels = [(-1, rgba[..., 3]), (0, rgba[..., 0]), (1, rgba[..., 1]), (2, rgba[..., 2])]
    if layer.mask is not None:
        channels.append((-2, np.ascontiguousarray(layer.mask)))
    return [(identifier, b"\0\0" + np.ascontiguousarray(plane).tobytes()) for identifier, plane in channels]


def _layer_record(layer: PsdLayer, channels: list[tuple[int, bytes]]) -> bytes:
    height, width = layer.rgba.shape[:2]
    record = struct.pack(">iiiiH", layer.top, layer.left, layer.top + height, layer.left + width, len(channels))
    for identifier, data in channels:
        record += struct.pack(">hI", identifier, len(data))
    opacity = int(round(max(0.0, min(1.0, layer.opacity)) * 255))
    flags = 0x08 | (0 if layer.visible else 0x02)
    record += _RESOURCE + layer.blend_mode.encode("ascii")[:4].ljust(4) + struct.pack(">BBBB", opacity, 0, flags, 0)
    if layer.mask is not None:
        left, top, right, bottom = layer.mask_rect
        mask_flags = 0 if layer.mask_enabled else 0x02
        mask_data = struct.pack(">iiiiBBH", top, left, bottom, right, layer.mask_default, mask_flags, 0)
    else:
        mask_data = b""
    extra = (struct.pack(">I", len(mask_data)) + mask_data + struct.pack(">I", 0)
             + _pascal_name(layer.name) + _unicode_name_block(layer.name))
    return record + struct.pack(">I", len(extra)) + extra


def write_psd(path: Path, document: PsdDocument) -> None:
    """Write ``document`` atomically; layers are listed bottom first."""
    width, height = document.width, document.height
    if not (1 <= width <= MAX_PSD_EDGE and 1 <= height <= MAX_PSD_EDGE):
        raise ValueError("PSD documents must be 1 to 30000 pixels per edge")
    composite = document.composite
    if composite is None or composite.shape != (height, width, 4) or composite.dtype != np.uint8:
        raise ValueError("A PSD needs an RGBA composite matching the canvas")
    for layer in document.layers:
        if layer.rgba.ndim != 3 or layer.rgba.shape[2] != 4 or layer.rgba.dtype != np.uint8 or not layer.rgba.size:
            raise ValueError("PSD layers need non-empty uint8 RGBA pixels")
        if layer.mask is not None:
            left, top, right, bottom = layer.mask_rect
            if layer.mask.shape != (bottom - top, right - left) or layer.mask.dtype != np.uint8:
                raise ValueError("PSD layer masks must match their rectangle")
    layer_records = b""
    channel_data = b""
    for layer in document.layers:
        channels = _layer_channels(layer)
        layer_records += _layer_record(layer, channels)
        channel_data += b"".join(data for _identifier, data in channels)
    layer_info = struct.pack(">h", -len(document.layers)) + layer_records + channel_data if document.layers else b""
    layer_info += b"\0" * (len(layer_info) % 2)
    layer_section = (struct.pack(">I", len(layer_info)) + layer_info if layer_info else b"") + struct.pack(">I", 0)
    header = _SIGNATURE + struct.pack(">H6sHIIHH", 1, b"\0" * 6, 4, height, width, 8, 3)
    planes = np.ascontiguousarray(composite.transpose(2, 0, 1)).tobytes()
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as output:
            output.write(header)
            output.write(struct.pack(">I", 0))  # color mode data
            output.write(struct.pack(">I", 0))  # image resources
            output.write(struct.pack(">I", len(layer_section)))
            output.write(layer_section)
            output.write(struct.pack(">H", 0))  # raw composite
            output.write(planes)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


# --------------------------------------------------------------------------
# reading

class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.offset = 0

    def take(self, size: int) -> bytes:
        if size < 0 or self.offset + size > len(self.data):
            raise ValueError("The PSD file is truncated")
        chunk = self.data[self.offset:self.offset + size]
        self.offset += size
        return chunk

    def unpack(self, fmt: str) -> tuple[int, ...]:
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))


def _packbits(data: bytes, expected: int) -> bytes:
    """Decode PackBits; one Python step per packet, not per byte."""
    output = bytearray()
    index, size = 0, len(data)
    while index < size and len(output) < expected:
        header = data[index]
        index += 1
        if header < 128:
            output += data[index:index + header + 1]
            index += header + 1
        elif header > 128:
            if index < size:
                output += data[index:index + 1] * (257 - header)
            index += 1
    if len(output) < expected:
        raise ValueError("A PSD RLE channel is truncated")
    return bytes(output[:expected])


def _decode_plane(compression: int, payload: bytes, width: int, height: int, depth: int,
                  row_counts: list[int] | None = None) -> np.ndarray:
    item = 2 if depth == 16 else 1
    expected = width * height * item
    if compression == 0:
        raw = payload[:expected]
    elif compression == 1:
        assert row_counts is not None
        rows, offset = [], 0
        for count in row_counts:
            rows.append(_packbits(payload[offset:offset + count], width * item))
            offset += count
        raw = b"".join(rows)
    elif compression in (2, 3):
        raw = zlib.decompress(payload)[:expected]
    else:
        raise ValueError("Unsupported PSD channel compression")
    if len(raw) < expected:
        raise ValueError("A PSD channel is truncated")
    plane = np.frombuffer(raw, dtype=">u2" if item == 2 else np.uint8).reshape(height, width)
    if compression == 3:
        plane = np.cumsum(plane, axis=1, dtype=np.uint32 if item == 2 else np.uint16)
        plane = (plane % (65536 if item == 2 else 256)).astype(">u2" if item == 2 else np.uint8)
    if item == 2:
        plane = (plane.astype(np.uint32) >> 8).astype(np.uint8)
    return np.ascontiguousarray(plane, dtype=np.uint8)


def _read_channel(reader: _Reader, length: int, width: int, height: int, depth: int) -> np.ndarray | None:
    start = reader.offset
    if length < 2:
        reader.offset = start + length
        return None
    (compression,) = reader.unpack(">H")
    row_counts = None
    if compression == 1:
        row_counts = list(struct.unpack(f">{height}H", reader.take(2 * height))) if height else []
    payload = reader.data[reader.offset:start + length]
    reader.offset = start + length
    if not width or not height:
        return None
    return _decode_plane(compression, payload, width, height, depth, row_counts)


def _read_layers(reader: _Reader, end: int, depth: int, warnings: list[str]) -> list[PsdLayer]:
    (count,) = reader.unpack(">h")
    count = abs(count)
    records = []
    for _index in range(count):
        top, left, bottom, right, channel_count = reader.unpack(">iiiiH")
        channels = [reader.unpack(">hI") for _channel in range(channel_count)]
        signature, blend, opacity, _clipping, flags, _filler = reader.unpack(">4s4sBBBB")
        if signature != _RESOURCE:
            raise ValueError("Invalid PSD layer record")
        (extra_length,) = reader.unpack(">I")
        extra_end = reader.offset + extra_length
        (mask_length,) = reader.unpack(">I")
        mask_info = None
        if mask_length >= 18:
            mask_top, mask_left, mask_bottom, mask_right, default, mask_flags = reader.unpack(">iiiiBB")
            mask_info = ((mask_left, mask_top, mask_right, mask_bottom), default, not mask_flags & 0x02)
            reader.offset += mask_length - 18
        else:
            reader.offset += mask_length
        (ranges_length,) = reader.unpack(">I")
        reader.offset += ranges_length
        (name_length,) = reader.unpack(">B")
        name = reader.take(name_length).decode("mac_roman", errors="replace")
        reader.offset += -(name_length + 1) % 4
        divider = False
        while reader.offset + 12 <= extra_end:
            signature, key, block_length = reader.unpack(">4s4sI")
            block_end = reader.offset + block_length
            if signature not in (_RESOURCE, b"8B64"):
                break
            if key == b"luni" and block_length >= 4:
                (chars,) = reader.unpack(">I")
                name = reader.take(chars * 2).decode("utf-16-be", errors="replace")
            elif key in (b"lsct", b"lsdk"):
                divider = True
            reader.offset = block_end + (block_length % 2 if key != b"luni" else 0)
            reader.offset = min(reader.offset, extra_end)
        reader.offset = extra_end
        records.append((top, left, bottom, right, channels, blend, opacity, flags, mask_info, name, divider))
    layers = []
    for top, left, bottom, right, channels, blend, opacity, flags, mask_info, name, divider in records:
        width, height = right - left, bottom - top
        planes: dict[int, np.ndarray | None] = {}
        for identifier, length in channels:
            if identifier == -2 and mask_info is not None:
                (mask_left, mask_top, mask_right, mask_bottom) = mask_info[0]
                planes[identifier] = _read_channel(reader, length, mask_right - mask_left, mask_bottom - mask_top, depth)
            elif identifier >= -1:
                planes[identifier] = _read_channel(reader, length, width, height, depth)
            else:
                reader.offset += length
        if divider:
            continue
        if width <= 0 or height <= 0:
            continue
        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        for index, identifier in enumerate((0, 1, 2)):
            plane = planes.get(identifier)
            if plane is not None:
                rgba[..., index] = plane
        alpha = planes.get(-1)
        rgba[..., 3] = 255 if alpha is None else alpha
        rgba[..., :3][rgba[..., 3] == 0] = 0
        mask = planes.get(-2) if mask_info is not None else None
        layers.append(PsdLayer(
            name=name or "Layer", rgba=rgba, left=left, top=top, opacity=opacity / 255.0,
            visible=not flags & 0x02, blend_mode=blend.decode("ascii", errors="replace"),
            mask=mask, mask_rect=mask_info[0] if mask_info is not None and mask is not None else (0, 0, 0, 0),
            mask_default=mask_info[1] if mask_info is not None else 255,
            mask_enabled=mask_info[2] if mask_info is not None else True,
        ))
    if any(record[-1] for record in records):
        warnings.append("groups")
    reader.offset = end
    return layers


def read_psd(path: Path) -> PsdDocument:
    data = Path(path).read_bytes()
    reader = _Reader(data)
    if reader.take(4) != _SIGNATURE:
        raise ValueError("Not a Photoshop PSD file")
    version, _reserved, channels, height, width, depth, mode = reader.unpack(">H6sHIIHH")
    if version != 1:
        raise ValueError("Large-document PSB files are not supported")
    if depth not in (8, 16) or mode not in (1, 3):
        raise ValueError("Only 8/16-bit RGB or grayscale PSD files are supported")
    if not (1 <= width <= MAX_PSD_EDGE and 1 <= height <= MAX_PSD_EDGE):
        raise ValueError("The PSD canvas size is invalid")
    warnings: list[str] = []
    (color_length,) = reader.unpack(">I")
    reader.offset += color_length
    (resource_length,) = reader.unpack(">I")
    reader.offset += resource_length
    (section_length,) = reader.unpack(">I")
    section_end = reader.offset + section_length
    layers: list[PsdLayer] = []
    if section_length >= 4:
        (info_length,) = reader.unpack(">I")
        info_end = reader.offset + info_length
        if info_length >= 2 and mode == 3:
            layers = _read_layers(reader, info_end, depth, warnings)
        elif info_length and mode != 3:
            warnings.append("grayscale_layers")
        reader.offset = info_end
        if depth == 16 and not layers:
            warnings.append("16bit_layers")
    reader.offset = section_end
    (compression,) = reader.unpack(">H")
    row_counts: list[int] = []
    if compression == 1:
        row_counts = list(struct.unpack(f">{channels * height}H", reader.take(2 * channels * height)))
    payload = data[reader.offset:]
    planes = []
    item = 2 if depth == 16 else 1
    offset = 0
    for channel in range(min(channels, 4)):
        if compression == 1:
            counts = row_counts[channel * height:(channel + 1) * height]
            size = sum(counts)
            planes.append(_decode_plane(1, payload[offset:offset + size], width, height, depth, counts))
            offset += size
        elif compression == 0:
            size = width * height * item
            planes.append(_decode_plane(0, payload[offset:offset + size], width, height, depth))
            offset += size
        else:
            raise ValueError("Unsupported PSD composite compression")
    composite = np.zeros((height, width, 4), dtype=np.uint8)
    if mode == 1:
        composite[..., :3] = planes[0][..., None]
        composite[..., 3] = planes[1] if len(planes) > 1 else 255
    else:
        for index in range(3):
            composite[..., index] = planes[index]
        composite[..., 3] = planes[3] if len(planes) > 3 else 255
    return PsdDocument(width, height, tuple(layers), composite, tuple(dict.fromkeys(warnings)))
