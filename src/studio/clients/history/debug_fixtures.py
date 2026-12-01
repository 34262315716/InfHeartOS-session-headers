from __future__ import annotations

import json
import math
import struct
import wave
import zlib
from pathlib import Path


def _mp4_box(box_type: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", 8 + len(payload)) + box_type + payload


def _mp4_full_box(box_type: bytes, payload: bytes, *, version: int = 0, flags: int = 0) -> bytes:
    return _mp4_box(box_type, struct.pack(">BBBB", version, (flags >> 16) & 0xFF, (flags >> 8) & 0xFF, flags & 0xFF) + payload)


_MP4_UNITY_MATRIX = struct.pack(
    ">9I",
    0x00010000,
    0,
    0,
    0,
    0x00010000,
    0,
    0,
    0,
    0x40000000,
)


def _write_preview_png(path: Path, width: int = 320, height: int = 240) -> None:
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            u = x / max(width - 1, 1)
            v = y / max(height - 1, 1)
            glow = max(0.0, 1.0 - math.hypot(u - 0.72, v - 0.32) * 2.5)
            rows.extend(
                (
                    int(22 + 42 * u + 135 * glow),
                    int(35 + 115 * (1.0 - v) + 55 * glow),
                    int(54 + 145 * v + 35 * glow),
                )
            )

    def png_chunk(chunk_type: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + chunk_type
            + payload
            + struct.pack(">I", zlib.crc32(chunk_type + payload) & 0xFFFFFFFF)
        )

    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + png_chunk(b"IDAT", zlib.compress(bytes(rows), 9))
        + png_chunk(b"IEND", b"")
    )


def _write_preview_mp4(
    path: Path,
    width: int = 96,
    height: int = 64,
    frame_count: int = 12,
    fps: int = 8,
) -> None:
    """Write a parseable MP4 so video-reference widgets accept the fake history file."""
    duration = frame_count
    timescale = fps
    sample = b"\x00\x00\x00\x01\x17"
    mdat_payload = sample * frame_count
    sample_size = len(sample)

    avcc = _mp4_box(b"avcC", bytes([1, 0x42, 0xC0, 0x1E, 0xFF, 0xE0, 0x00]))
    compressor = bytes([0]) + b"\x00" * 31
    avc1_payload = (
        b"\x00" * 6
        + struct.pack(">H", 1)
        + struct.pack(">HH", 0, 0)
        + struct.pack(">III", 0, 0, 0)
        + struct.pack(">HH", width, height)
        + struct.pack(">II", 0x00480000, 0x00480000)
        + struct.pack(">I", 0)
        + struct.pack(">H", 1)
        + compressor
        + struct.pack(">Hh", 0x0018, -1)
        + avcc
    )
    stsd = _mp4_full_box(b"stsd", struct.pack(">I", 1) + _mp4_box(b"avc1", avc1_payload))
    stts = _mp4_full_box(b"stts", struct.pack(">III", 1, frame_count, 1))
    stsc = _mp4_full_box(b"stsc", struct.pack(">IIII", 1, 1, frame_count, 1))
    stsz = _mp4_full_box(b"stsz", struct.pack(">II", sample_size, frame_count))
    vmhd = _mp4_full_box(b"vmhd", struct.pack(">HHHH", 0, 0, 0, 0), flags=1)
    url = _mp4_full_box(b"url ", b"", flags=1)
    dref = _mp4_full_box(b"dref", struct.pack(">I", 1) + url)
    dinf = _mp4_box(b"dinf", dref)
    hdlr = _mp4_full_box(
        b"hdlr",
        b"\x00\x00\x00\x00" + b"vide" + b"\x00" * 12 + b"VideoHandler\x00",
    )
    mdhd = _mp4_full_box(
        b"mdhd",
        struct.pack(">IIII", 0, 0, timescale, duration) + struct.pack(">HH", 0x55C4, 0),
    )
    tkhd = _mp4_full_box(
        b"tkhd",
        struct.pack(">IIII", 0, 0, 1, 0)
        + struct.pack(">I", duration)
        + b"\x00" * 8
        + struct.pack(">hhhh", 0, 0, 0, 0)
        + _MP4_UNITY_MATRIX
        + struct.pack(">II", width << 16, height << 16),
        flags=0xF,
    )
    mvhd = _mp4_full_box(
        b"mvhd",
        struct.pack(">IIII", 0, 0, timescale, duration)
        + struct.pack(">IH", 0x00010000, 0x0100)
        + b"\x00" * 10
        + _MP4_UNITY_MATRIX
        + b"\x00" * 24
        + struct.pack(">I", 2),
    )
    ftyp = _mp4_box(b"ftyp", b"isom" + struct.pack(">I", 0) + b"isom" + b"mp41")

    def _moov(chunk_offset: int) -> bytes:
        stco = _mp4_full_box(b"stco", struct.pack(">II", 1, chunk_offset))
        stbl = _mp4_box(b"stbl", stsd + stts + stsc + stsz + stco)
        minf = _mp4_box(b"minf", vmhd + dinf + stbl)
        mdia = _mp4_box(b"mdia", mdhd + hdlr + minf)
        trak = _mp4_box(b"trak", tkhd + mdia)
        return _mp4_box(b"moov", mvhd + trak)

    moov = _moov(0)
    mdat_header = struct.pack(">I", 8 + len(mdat_payload)) + b"mdat"
    chunk_offset = len(ftyp) + len(moov) + len(mdat_header)
    moov = _moov(chunk_offset)
    path.write_bytes(ftyp + moov + mdat_header + mdat_payload)


def _write_preview_wav(path: Path) -> None:
    sample_rate = 22_050
    duration = 1.5
    frames = bytearray()
    for index in range(int(sample_rate * duration)):
        t = index / sample_rate
        envelope = min(1.0, t * 8.0, (duration - t) * 5.0)
        sample = int(
            8_000
            * envelope
            * math.sin(2.0 * math.pi * (220.0 + 110.0 * t) * t)
        )
        frames.extend(struct.pack("<h", sample))
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(frames)


def _write_preview_glb(path: Path) -> None:
    positions = (
        (-1.0, -1.0, 0.0),
        (1.0, -1.0, 0.0),
        (1.0, 1.0, 0.0),
        (-1.0, 1.0, 0.0),
        (0.0, 0.0, 1.7),
    )
    indices = (0, 2, 1, 0, 3, 2, 0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4)
    position_data = b"".join(struct.pack("<3f", *position) for position in positions)
    index_data = struct.pack(f"<{len(indices)}H", *indices)
    binary = position_data + index_data
    gltf = {
        "asset": {"version": "2.0", "generator": "Blender AI Studio debug fixture"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "PreviewPyramid"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(position_data), "target": 34962},
            {
                "buffer": 0,
                "byteOffset": len(position_data),
                "byteLength": len(index_data),
                "target": 34963,
            },
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(positions),
                "type": "VEC3",
                "min": [-1.0, -1.0, 0.0],
                "max": [1.0, 1.0, 1.7],
            },
            {
                "bufferView": 1,
                "componentType": 5123,
                "count": len(indices),
                "type": "SCALAR",
            },
        ],
    }
    json_data = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_data += b" " * (-len(json_data) % 4)
    binary += b"\0" * (-len(binary) % 4)
    total_length = 12 + 8 + len(json_data) + 8 + len(binary)
    path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, total_length)
        + struct.pack("<I4s", len(json_data), b"JSON")
        + json_data
        + struct.pack("<I4s", len(binary), b"BIN\0")
        + binary
    )


def ensure_debug_history_assets(root: Path) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    paths = {
        "image": root / "fake_output_image.png",
        "video": root / "fake_output_video.mp4",
        "audio": root / "fake_output_audio.wav",
        "model": root / "fake_output_model.glb",
        "text": root / "fake_output_text.txt",
    }
    _write_preview_png(paths["image"])
    _write_preview_mp4(paths["video"])
    _write_preview_wav(paths["audio"])
    _write_preview_glb(paths["model"])
    paths["text"].write_text(
        "Fake history text preview\n\nThe material uses a soft key light and a cool rim light.",
        encoding="utf-8",
    )
    return paths
