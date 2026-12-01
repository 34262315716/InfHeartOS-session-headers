"""Bounded local video stills and verified visual context for the training planner.

This module does no Blender work. The host freezes its executable path before
dispatching extraction; native decoding and file reads belong to workers only.
"""
from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
import hashlib
from importlib import import_module
import json
import math
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile
from threading import Event
import time
from typing import TYPE_CHECKING
import zlib

from .capabilities import JsonValue

if TYPE_CHECKING:
    import numpy as np
    from ..video_decoder import FFmpegDecoder, VideoFrame

MAX_FRAMES = 6
MAX_DIMENSION = 960
MAX_FRAME_BYTES = 4 * 1024 * 1024
MAX_TOTAL_BYTES = 12 * 1024 * 1024
MAX_VIDEO_BYTES = 4 * 1024 * 1024 * 1024
MAX_SEGMENT_SECONDS = 1800.0
MAX_EXTRACTION_SECONDS = 30.0
MAX_CACHE_ENTRIES = 8
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_CACHE_VERSION = 1
_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
_HASH = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class VideoEvidenceFrame:
    id: str
    time: float
    path: str
    sha256: str


@dataclass(frozen=True)
class VideoEvidence:
    frames: tuple[VideoEvidenceFrame, ...]
    duration: float
    start: float
    end: float
    notice: str


def _check_cancel(cancel: Event) -> None:
    if cancel.is_set():
        raise InterruptedError("Video evidence extraction was cancelled")


def _finite(value: JsonValue, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid {label}")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"Invalid {label}") from exc
    if not math.isfinite(result):
        raise ValueError(f"Invalid {label}")
    return result


def _file_identity(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


def _chunk(kind: bytes, content: bytes) -> bytes:
    return (struct.pack(">I", len(content)) + kind + content
            + struct.pack(">I", zlib.crc32(kind + content) & 0xffffffff))


def _encode_png(data: np.ndarray, cancel: Event) -> bytes:
    if len(data.shape) != 3 or data.shape[2] != 4 or str(data.dtype) != "uint8":
        raise ValueError("The video decoder returned invalid RGBA pixels")
    height, width, _ = data.shape
    if min(width, height) < 1 or max(width, height) > MAX_DIMENSION:
        raise ValueError("The video frame exceeds the image size limit")
    compressor = zlib.compressobj(level=3)
    parts: list[bytes] = []
    for row in data:
        _check_cancel(cancel)
        parts.append(compressor.compress(b"\0" + row.tobytes()))
    parts.append(compressor.flush())
    content = (_PNG_SIGNATURE + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
               + _chunk(b"sRGB", b"\0") + _chunk(b"IDAT", b"".join(parts)) + _chunk(b"IEND", b""))
    if len(content) > MAX_FRAME_BYTES:
        raise ValueError("The video frame exceeds the file size limit")
    return content


def _validate_png(content: bytes) -> None:
    """Validate our bounded RGBA PNG format, including inflated byte count."""
    if not content.startswith(_PNG_SIGNATURE) or len(content) > MAX_FRAME_BYTES:
        raise ValueError("Video evidence must be a bounded PNG image")
    offset, width, height = 8, 0, 0
    compressed: list[bytes] = []
    ended = False
    while offset + 12 <= len(content):
        length = struct.unpack_from(">I", content, offset)[0]
        kind = content[offset + 4:offset + 8]
        tail = offset + length + 12
        if tail > len(content):
            raise ValueError("Video evidence PNG is truncated")
        payload = content[offset + 8:tail - 4]
        crc = struct.unpack_from(">I", content, tail - 4)[0]
        if zlib.crc32(kind + payload) & 0xffffffff != crc:
            raise ValueError("Video evidence PNG checksum failed")
        if offset == 8 and kind != b"IHDR":
            raise ValueError("Video evidence PNG has no header")
        if kind == b"IHDR":
            if offset != 8 or length != 13:
                raise ValueError("Video evidence PNG header is invalid")
            width, height, depth, color, method, filtering, interlace = struct.unpack(">IIBBBBB", payload)
            if (min(width, height) < 1 or max(width, height) > MAX_DIMENSION
                    or (depth, color, method, filtering, interlace) != (8, 6, 0, 0, 0)):
                raise ValueError("Video evidence PNG dimensions or format are unsupported")
        elif kind == b"IDAT":
            compressed.append(payload)
        elif kind == b"IEND":
            if length or tail != len(content):
                raise ValueError("Video evidence PNG ending is invalid")
            ended = True
            break
        elif kind[:1].isupper():
            raise ValueError("Video evidence PNG has an unsupported critical chunk")
        offset = tail
    if not ended or not compressed:
        raise ValueError("Video evidence PNG is incomplete")
    expected = (width * 4 + 1) * height
    try:
        decoder = zlib.decompressobj()
        raw = decoder.decompress(b"".join(compressed), expected + 1)
    except zlib.error as exc:
        raise ValueError("Video evidence PNG pixels are invalid") from exc
    if (len(raw) != expected or not decoder.eof or decoder.unconsumed_tail or decoder.unused_data
            or any(raw[row * (width * 4 + 1)] > 4 for row in range(height))):
        raise ValueError("Video evidence PNG pixel budget or scanlines are invalid")


def _read_frame(path: Path, sha256: str) -> bytes:
    if (not path.is_absolute() or path.suffix.lower() != ".png" or path.is_symlink()
            or not path.is_file() or not _HASH.fullmatch(sha256)):
        raise ValueError("Video evidence image path or hash is invalid")
    if path.stat().st_size > MAX_FRAME_BYTES:
        raise ValueError("Video evidence image exceeds the file size limit")
    with path.open("rb") as handle:
        content = handle.read(MAX_FRAME_BYTES + 1)
    if len(content) > MAX_FRAME_BYTES or hashlib.sha256(content).hexdigest() != sha256:
        raise ValueError("Video evidence image changed; extract the frames again")
    _validate_png(content)
    return content


def _cached_evidence(directory: Path, cancel: Event) -> VideoEvidence | None:
    manifest = directory / "evidence.json"
    if directory.is_symlink() or manifest.is_symlink() or not manifest.is_file() or manifest.stat().st_size > 16000:
        return None
    try:
        value = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or value.get("version") != _CACHE_VERSION:
            return None
        frames = value["frames"]
        if not isinstance(frames, list) or not 1 <= len(frames) <= MAX_FRAMES:
            return None
        duration = _finite(value["duration"], "video duration")
        start, end = _finite(value["start"], "segment start"), _finite(value["end"], "segment end")
        if not 0 <= start < end <= duration or end - start > MAX_SEGMENT_SECONDS:
            return None
        result: list[VideoEvidenceFrame] = []
        total = 0
        for frame in frames:
            _check_cancel(cancel)
            if not isinstance(frame, dict) or not _ID.fullmatch(frame["id"]):
                return None
            path = directory / (frame["id"] + ".png")
            total += len(_read_frame(path, frame["sha256"]))
            timestamp = _finite(frame["time"], "frame timestamp")
            if total > MAX_TOTAL_BYTES or not start <= timestamp <= end:
                return None
            result.append(VideoEvidenceFrame(frame["id"], timestamp, str(path), frame["sha256"]))
        return VideoEvidence(tuple(result), duration, start, end, _notice(len(result)))
    except InterruptedError:
        raise
    except (OSError, ValueError, KeyError, TypeError, struct.error):
        return None


def _notice(count: int) -> str:
    return f"已从所选片段抽样 {count} 张画面；画面不覆盖全部视频，也不包含语音。"


def _new_decoder(blender_path: str) -> FFmpegDecoder:
    # Delay the native decoder import until a video worker actually needs it.
    # Normal text/subtitle planning must remain importable without Blender.
    module = import_module("..video_decoder", package=__package__)
    return module.FFmpegDecoder(blender_path=blender_path, queue_size=1, compute_float=False, decode_threads=2)


def _sample_frame(decoder: FFmpegDecoder, target: float, start: float, end: float,
                  cancel: Event, deadline: float) -> VideoFrame | None:
    decoder.seek(target, discard_preroll=True)
    previous = None
    frame_deadline = min(deadline, time.monotonic() + 5.0)
    while time.monotonic() < frame_deadline:
        _check_cancel(cancel)
        frame = decoder.decode_next_frame()
        if frame is not None:
            timestamp = float(frame.pts)
            if not math.isfinite(timestamp):
                continue
            if timestamp > end:
                return previous
            if timestamp < start:
                continue
            if timestamp >= target:
                if previous is not None and target - previous.pts <= timestamp - target:
                    return previous
                return frame
            previous = frame
        elif decoder.eof:
            return previous
        else:
            cancel.wait(.01)
    _check_cancel(cancel)
    return previous


def _prune_cache(directory: Path, retained: Path) -> None:
    candidates = [path for path in directory.glob("evidence-*") if path.is_dir()
                  and not path.is_symlink() and _HASH.fullmatch(path.name[9:])]
    candidates.sort(key=lambda path: path.stat().st_mtime_ns, reverse=True)
    keep = {retained, *[path for path in candidates if path != retained][:MAX_CACHE_ENTRIES - 1]}
    for path in candidates:
        if path not in keep:
            shutil.rmtree(path, ignore_errors=True)


def extract_evidence(video_path: Path, directory: Path, *, start: float, end: float,
                     cancel: Event, max_frames: int = 6, blender_path: str = "") -> VideoEvidence:
    """Extract up to six distinct stills without reading Blender state in a worker.

    Limits: 4 GiB local input, a 30 minute segment, 30 seconds of frame polling,
    960 px long edge, 4 MiB per PNG, 12 MiB per result and eight cache entries.
    Native codec open/close calls retain the existing decoder's own lifetime.
    """
    _check_cancel(cancel)
    video_path = video_path.expanduser().resolve(strict=True)
    if not video_path.is_file() or not 0 < video_path.stat().st_size <= MAX_VIDEO_BYTES:
        raise ValueError("Choose a nonempty local video no larger than 4 GiB")
    start, end = _finite(start, "segment start"), _finite(end, "segment end")
    if not 0 <= start < end or end - start > MAX_SEGMENT_SECONDS:
        raise ValueError("Choose a video segment between 0 and 30 minutes long")
    if isinstance(max_frames, bool) or not isinstance(max_frames, int) or not 1 <= max_frames <= MAX_FRAMES:
        raise ValueError("Video evidence requires between 1 and 6 frames")
    identity = _file_identity(video_path)
    key = hashlib.sha256(json.dumps([_CACHE_VERSION, str(video_path), identity, start, end, max_frames]).encode()).hexdigest()
    directory = directory.expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / ("evidence-" + key)
    cached = _cached_evidence(destination, cancel)
    if (cached is not None and cached.start == start and cached.end == min(end, cached.duration)
            and len(cached.frames) <= max_frames):
        _check_cancel(cancel)
        return cached
    executable = blender_path or (sys.executable if "blender" in Path(sys.executable).name.lower() else "")
    if not executable or not Path(executable).is_file():
        raise ValueError("The training host must provide the Blender executable path")
    temporary = Path(tempfile.mkdtemp(prefix=".training-frames-", dir=directory))
    decoder = None
    try:
        _check_cancel(cancel)
        decoder = _new_decoder(executable)
        deadline = time.monotonic() + MAX_EXTRACTION_SECONDS
        info = decoder.open(str(video_path), max_dimension=MAX_DIMENSION)
        duration = _finite(info.duration, "video duration")
        end = min(end, duration)
        if not 0 <= start < end:
            raise ValueError("The selected segment is outside this video's duration")
        frames: list[VideoEvidenceFrame] = []
        seen: set[str] = set()
        total = 0
        # Interior samples avoid out-of-range preroll and the EOF timestamp.
        for index in range(max_frames):
            _check_cancel(cancel)
            if time.monotonic() >= deadline:
                break
            target = start + (end - start) * (index + .5) / max_frames
            frame = _sample_frame(decoder, target, start, end, cancel, deadline)
            if frame is None:
                continue
            content = _encode_png(frame.data, cancel)
            digest = hashlib.sha256(content).hexdigest()
            if digest in seen:
                continue
            if total + len(content) > MAX_TOTAL_BYTES:
                break
            identifier = f"frame_{len(frames) + 1:02d}"
            (temporary / (identifier + ".png")).write_bytes(content)
            frames.append(VideoEvidenceFrame(identifier, float(frame.pts), str(destination / (identifier + ".png")), digest))
            total += len(content)
            seen.add(digest)
        _check_cancel(cancel)
        if not frames:
            raise ValueError("No usable frame was decoded from the selected segment")
        if _file_identity(video_path) != identity:
            raise ValueError("The source video changed during extraction; try again")
        value = {"version": _CACHE_VERSION, "duration": duration, "start": start, "end": end,
                 "frames": [{key: value for key, value in asdict(frame).items() if key != "path"} for frame in frames]}
        (temporary / "evidence.json").write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        _check_cancel(cancel)
        if destination.is_symlink():
            raise ValueError("The video evidence cache path is invalid")
        if destination.exists():
            shutil.rmtree(destination)
        temporary.replace(destination)
        _prune_cache(directory, destination)
        return VideoEvidence(tuple(frames), duration, start, end, _notice(len(frames)))
    finally:
        if decoder is not None:
            decoder.close()
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)


def prepare_training_source_context(context: dict[str, JsonValue]) -> tuple[dict[str, JsonValue], list[dict[str, JsonValue]]]:
    """Read verified extracted PNGs in a worker and return real visual messages.

    Local paths never enter the prompt. A source frame is evidence only when its
    verified bytes are attached to this request, in the metadata's same order.
    """
    sanitized = dict(context)
    frames = sanitized.pop("image_frames", [])
    if not isinstance(frames, list) or len(frames) > MAX_FRAMES:
        raise ValueError("Training source image evidence exceeds the frame limit")
    source = sanitized.get("source_evidence")
    if frames and not isinstance(source, dict):
        raise ValueError("Training source images require matching source context")
    source_range = None
    if isinstance(source, dict) and ("range_start" in source or "range_end" in source):
        range_start = _finite(source.get("range_start"), "source range start")
        range_end = _finite(source.get("range_end"), "source range end")
        if not 0 <= range_start < range_end:
            raise ValueError("Invalid training source range")
        source_range = range_start, range_end
    parts: list[dict[str, JsonValue]] = []
    metadata: list[JsonValue] = []
    identifiers: set[str] = set()
    hashes: set[str] = set()
    total = 0
    for frame in frames:
        if not isinstance(frame, dict):
            raise ValueError("Invalid training source frame")
        identifier, path, digest = frame.get("id"), frame.get("path"), frame.get("sha256")
        if (not isinstance(identifier, str) or not _ID.fullmatch(identifier) or identifier in identifiers
                or not isinstance(path, str) or not isinstance(digest, str)):
            raise ValueError("Invalid training source frame identity")
        timestamp = _finite(frame.get("time"), "frame timestamp")
        if timestamp < 0 or source_range is not None and not source_range[0] <= timestamp <= source_range[1]:
            raise ValueError("Invalid training source frame timestamp")
        content = _read_frame(Path(path), digest)
        total += len(content)
        if total > MAX_TOTAL_BYTES:
            raise ValueError("Training source images exceed the request size limit")
        if digest in hashes:
            continue
        parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(content).decode("ascii")}})
        metadata.append({"id": identifier, "time": timestamp, "sha256": digest})
        identifiers.add(identifier)
        hashes.add(digest)
    if isinstance(source, dict):
        clean_source = dict(source)
        clean_source["frames"] = metadata
        sanitized["source_evidence"] = clean_source
    return sanitized, parts
