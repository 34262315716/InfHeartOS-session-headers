"""Bounded public Bilibili and local lesson inputs; never uses login or cookies."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import html
import json
import math
from pathlib import Path
import re
import struct
import threading
import time
from typing import Protocol
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit
from uuid import uuid4

from ..agent.web.http_transport import HTTPPayload, PinnedHTTPTransport
from ..agent.web.models import WebError
from ..agent.web.security import validate_public_http_url
from .lesson_sources import (MAX_SOURCE_CUES, MAX_SOURCE_DURATION, MAX_SOURCE_PARTS,
                             MAX_SOURCE_TEXT, LessonSource, SourceCue, SourcePart,
                             identify_source, source_to_payload, validate_source)

MAX_TEXT_BYTES = 2 * 1024 * 1024
MAX_COVER_BYTES = 5 * 1024 * 1024
MAX_VIDEO_BYTES = 128 * 1024 * 1024
MAX_LOCAL_VIDEO_BYTES = 512 * 1024 * 1024
MAX_DOWNLOAD_DURATION = 30 * 60
_PAGE_HOSTS = ("www.bilibili.com", "m.bilibili.com", "bilibili.com", "b23.tv")
_IMAGE_HOSTS = ("hdslb.com",)
_SUBTITLE_HOSTS = ("hdslb.com", "bilibili.com")
_VIDEO_HOSTS = ("bilivideo.com", "bilivideo.cn")
_VIDEO_ID = re.compile(r"^/video/(BV[A-Za-z0-9]{10}|av[0-9]{1,20})/?$")
_TIMESTAMP = re.compile(r"^(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})$")
_TIMING = re.compile(r"^(\S+)\s+-->\s+(\S+)(?:\s+.*)?$")
_TAGS = re.compile(r"<[^>]*>")


class SourceReadError(ValueError):
    """A bounded input failure that can be shown without exposing credentials."""


class SourceCancelled(SourceReadError):
    pass


class SourceTransport(Protocol):
    def get(self, url: str, *, headers: dict[str, str], timeout: float, max_bytes: int) -> HTTPPayload:
        ...


def _check(cancel: threading.Event, deadline: float) -> None:
    if cancel.is_set():
        raise SourceCancelled("Lesson source reading was cancelled")
    if time.monotonic() >= deadline:
        raise SourceReadError("Lesson source reading timed out; retained materials remain available")


def _number(value: float, label: str) -> float:
    if type(value) not in {int, float} or not math.isfinite(value) or not 0 <= value <= MAX_SOURCE_DURATION:
        raise SourceReadError("Invalid or oversized " + label)
    return float(value)


def _clean(value: str, limit: int = 4000) -> str:
    if not isinstance(value, str) or "\x00" in value or len(value) > limit:
        raise SourceReadError("Lesson source text is invalid or too long")
    return html.unescape(_TAGS.sub("", value)).strip()


def _timestamp(value: str) -> float:
    match = _TIMESTAMP.fullmatch(value)
    if match is None:
        raise SourceReadError("Invalid subtitle timestamp")
    hours, minutes, seconds, milliseconds = (int(item or 0) for item in match.groups())
    if minutes >= 60 or seconds >= 60:
        raise SourceReadError("Invalid subtitle timestamp")
    return _number(hours * 3600 + minutes * 60 + seconds + milliseconds / 1000., "subtitle time")


def _bounded_cues(rows: list[tuple[float, float, str]]) -> tuple[tuple[SourceCue, ...], str]:
    cues: list[SourceCue] = []
    count = 0
    truncated = False
    previous = -1.
    for index, (start, end, text) in enumerate(rows):
        start, end = _number(start, "subtitle start"), _number(end, "subtitle end")
        if end <= start or start < previous:
            raise SourceReadError("Subtitle timing must be ordered and have positive duration")
        previous = start
        text = _clean(text)
        if not text:
            continue
        if truncated or len(cues) >= MAX_SOURCE_CUES or count + len(text) > MAX_SOURCE_TEXT:
            truncated = True
            continue
        cues.append(SourceCue("cue_" + str(index + 1), start, end, text))
        count += len(text)
    if not cues:
        raise SourceReadError("No readable subtitle text was found")
    notice = "Only the first bounded portion of subtitle text was imported; select a shorter source for complete coverage." if truncated else ""
    return tuple(cues), notice


def _subtitle_text(text: str) -> tuple[tuple[SourceCue, ...], str]:
    blocks = re.split(r"\n[ \t]*\n", text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff"))
    rows: list[tuple[float, float, str]] = []
    for block in blocks:
        lines = block.strip().splitlines()
        if not lines or lines[0].startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
            continue
        timing_index = next((i for i, line in enumerate(lines[:2]) if "-->" in line), -1)
        if timing_index < 0:
            raise SourceReadError("Subtitle block has no readable time range")
        match = _TIMING.fullmatch(lines[timing_index].strip())
        if match is None:
            raise SourceReadError("Invalid subtitle timing line")
        rows.append((_timestamp(match[1]), _timestamp(match[2]), "\n".join(lines[timing_index + 1:])))
    return _bounded_cues(rows)


def _subtitle_json(payload: dict | list) -> tuple[tuple[SourceCue, ...], str]:
    body = payload.get("body") if isinstance(payload, dict) else payload
    if not isinstance(body, list) or len(body) > 20000:
        raise SourceReadError("Expected a bounded Bilibili subtitle body")
    rows: list[tuple[float, float, str]] = []
    for cue in body:
        if not isinstance(cue, dict) or not {"from", "to", "content"} <= cue.keys():
            raise SourceReadError("Invalid Bilibili subtitle entry")
        rows.append((cue["from"], cue["to"], cue["content"]))
    return _bounded_cues(rows)


def _safe_url(url: str, hosts: tuple[str, ...], *, subdomains: bool = False) -> str:
    if not isinstance(url, str):
        raise SourceReadError("Source URL must be text")
    if url.startswith("//"):
        url = "https:" + url
    if url.startswith("http://"):
        url = "https://" + url[7:]
    try:
        canonical = validate_public_http_url(url, resolve_host=False)
        parts = urlsplit(canonical)
    except (WebError, ValueError) as exc:
        raise SourceReadError("Source URL is not a supported public address") from exc
    host = parts.hostname or ""
    if (parts.scheme != "https" or parts.port not in {None, 443}
            or not any(host == item or subdomains and host.endswith("." + item) for item in hosts)):
        raise SourceReadError("Source URL is outside the supported HTTPS hosts")
    return canonical


def _api_data(payload: dict) -> dict:
    if (not isinstance(payload, dict) or type(payload.get("code")) is not int
            or payload["code"] != 0 or not isinstance(payload.get("data"), dict)):
        raise SourceReadError("Bilibili did not provide this public material; import subtitles or a local video")
    return payload["data"]


class LessonSourceReader:
    def __init__(self, directory: Path | str, *, transport: SourceTransport | None = None,
                 timeout: float = 90.) -> None:
        self.directory = Path(directory).expanduser().resolve()
        self.transport = transport if transport is not None else PinnedHTTPTransport()
        self.timeout = min(180., max(1., float(timeout)))

    def _get(self, url: str, *, hosts: tuple[str, ...], cancel: threading.Event, deadline: float,
             limit: int = MAX_TEXT_BYTES, subdomains: bool = False) -> tuple[HTTPPayload, str]:
        current = url
        for _ in range(6):
            _check(cancel, deadline)
            current = _safe_url(current, hosts, subdomains=subdomains)
            try:
                response = self.transport.get(current, headers={"User-Agent": "InfHeartOS lesson reader",
                    "Accept": "*/*", "Accept-Encoding": "identity"},
                    timeout=min(8., max(.1, deadline - time.monotonic())), max_bytes=limit)
            except WebError as exc:
                _check(cancel, deadline)
                raise SourceReadError("Public source could not be read (" + exc.code + "); import local material") from exc
            _check(cancel, deadline)
            if response.status in {301, 302, 303, 307, 308}:
                location = response.header("Location")
                if not location:
                    raise SourceReadError("Source redirect has no destination")
                current = urljoin(current, location)
                continue
            if not 200 <= response.status < 300:
                raise SourceReadError("Public source returned HTTP " + str(response.status) + "; import local material")
            if response.truncated or len(response.body) > limit:
                raise SourceReadError("Source exceeds the download size budget")
            declared = response.header("Content-Length")
            if declared.isdecimal() and int(declared) > limit:
                raise SourceReadError("Source exceeds the declared download size budget")
            return response, current
        raise SourceReadError("Too many source redirects")

    def _json(self, url: str, *, cancel: threading.Event, deadline: float,
              hosts: tuple[str, ...] = ("api.bilibili.com",), subdomains: bool = False) -> dict:
        response, _ = self._get(url, hosts=hosts, cancel=cancel, deadline=deadline, subdomains=subdomains)
        mime = response.header("Content-Type").partition(";")[0].lower()
        if mime not in {"application/json", "text/json", "text/plain", "application/octet-stream"}:
            raise SourceReadError("Source returned a page instead of readable JSON material")
        try:
            payload = json.loads(response.body.decode("utf-8-sig"))
        except (ValueError, UnicodeError) as exc:
            raise SourceReadError("Source returned invalid JSON material") from exc
        if not isinstance(payload, dict):
            raise SourceReadError("Source JSON must be an object")
        return payload

    def _write(self, source: LessonSource, name: str, data: bytes) -> Path:
        directory = self.directory / source.id
        directory.mkdir(parents=True, exist_ok=True)
        if directory.resolve() != directory:
            raise SourceReadError("Source cache directory escaped its owner")
        path = directory / name
        temporary = directory / ("." + uuid4().hex + ".part")
        try:
            temporary.write_bytes(data)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return path

    def _save(self, source: LessonSource) -> LessonSource:
        data = json.dumps(source_to_payload(source), ensure_ascii=False, indent=2).encode()
        self._write(source, "source.json", data)
        return source

    def read_text(self, text: str, *, title: str = "Notes") -> LessonSource:
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_SOURCE_TEXT:
            raise SourceReadError("Enter readable notes within the 32000-character budget")
        title = _clean(title, 500)
        digest = hashlib.sha256(text.encode()).hexdigest()
        chunks = tuple(SourceCue("note_" + str(index // 3000 + 1), 0., 0., text[index:index + 3000])
                       for index in range(0, len(text), 3000) if text[index:index + 3000].strip())
        return self._save(identify_source(LessonSource(kind="text", title=title, cues=chunks,
            content_sha256=digest, evidence_kind="text", notice="Imported notes; no video was read.")))

    def read_file(self, path: Path | str, *, cancel: threading.Event) -> LessonSource:
        deadline = time.monotonic() + self.timeout
        _check(cancel, deadline)
        try:
            source_path = Path(path).expanduser().resolve(strict=True)
            stat = source_path.stat()
            if not source_path.is_file():
                raise SourceReadError("Select a local subtitle, notes or MP4 file")
            suffix = source_path.suffix.lower()
            limit = MAX_LOCAL_VIDEO_BYTES if suffix == ".mp4" else MAX_TEXT_BYTES
            if stat.st_size > limit:
                raise SourceReadError("Local source exceeds the file size budget")
            if suffix not in {".srt", ".vtt", ".txt", ".md", ".json", ".mp4"}:
                raise SourceReadError("Supported sources are SRT, VTT, Bilibili JSON, text and MP4")
            digest = hashlib.sha256()
            content = bytearray()
            with source_path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    _check(cancel, deadline)
                    digest.update(chunk)
                    if suffix != ".mp4":
                        content.extend(chunk)
                    if stream.tell() > limit:
                        raise SourceReadError("Local source grew beyond the file size budget")
            after = source_path.stat()
            if (stat.st_size, stat.st_mtime_ns, stat.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
                raise SourceReadError("Local source changed while being read")
            base = LessonSource(kind="file", title=source_path.stem[:500],
                                content_sha256=digest.hexdigest())
            if suffix == ".mp4":
                duration = self._mp4_duration(source_path, cancel, deadline)
                source = replace(base, duration=duration, video_path=str(source_path), evidence_kind="video",
                    notice="Local video is ready for selected-frame analysis; its contents have not been read as teaching text.")
            else:
                text = content.decode("utf-8-sig")
                if suffix in {".srt", ".vtt"}:
                    cues, notice = _subtitle_text(text)
                elif suffix == ".json":
                    cues, notice = _subtitle_json(json.loads(text))
                else:
                    notes = self.read_text(text, title=base.title)
                    source = replace(notes, kind="file", content_sha256=digest.hexdigest())
                    return self._save(identify_source(source))
                source = replace(base, duration=max(cue.end for cue in cues), cues=cues,
                    evidence_kind="subtitles", notice=notice or "Imported subtitle text; video images have not been analysed.")
            _check(cancel, deadline)
            return self._save(identify_source(source))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise SourceReadError("Local lesson source could not be read: " + type(exc).__name__) from exc

    @staticmethod
    def _mp4_duration(path: Path, cancel: threading.Event, deadline: float) -> float:
        """Read bounded ISO BMFF movie headers without decoding or running ffmpeg."""
        with path.open("rb") as stream:
            size = path.stat().st_size
            found_type = False
            for _ in range(10000):
                _check(cancel, deadline)
                position = stream.tell()
                header = stream.read(8)
                if not header:
                    break
                if len(header) != 8:
                    raise SourceReadError("Invalid MP4 header")
                length, kind = struct.unpack(">I4s", header)
                header_size = 8
                if length == 1:
                    extended = stream.read(8)
                    if len(extended) != 8:
                        raise SourceReadError("Invalid MP4 extended header")
                    length, header_size = struct.unpack(">Q", extended)[0], 16
                elif length == 0:
                    length = size - position
                if length < header_size or position + length > size:
                    raise SourceReadError("Invalid MP4 box size")
                found_type = found_type or kind == b"ftyp"
                if kind == b"moov":
                    if length > 8 * 1024 * 1024:
                        raise SourceReadError("MP4 movie metadata exceeds its size budget")
                    body = stream.read(length - header_size)
                    offset = 0
                    while offset + 8 <= len(body):
                        child_size, child_kind = struct.unpack_from(">I4s", body, offset)
                        if child_size < 8 or offset + child_size > len(body):
                            raise SourceReadError("Invalid MP4 movie metadata")
                        payload = body[offset + 8:offset + child_size]
                        if child_kind == b"mvhd":
                            if not found_type or len(payload) < 20:
                                raise SourceReadError("Invalid MP4 movie header")
                            if payload[0] == 0:
                                scale, duration = struct.unpack_from(">II", payload, 12)
                            elif payload[0] == 1 and len(payload) >= 32:
                                scale, duration = struct.unpack_from(">IQ", payload, 20)
                            else:
                                raise SourceReadError("Unsupported MP4 movie time header")
                            if not scale or not duration:
                                raise SourceReadError("MP4 time scale is unavailable")
                            return _number(duration / scale, "video duration")
                        offset += child_size
                stream.seek(position + length)
        raise SourceReadError("MP4 duration is unavailable; import a standard MP4 or subtitles")

    def _resolve_page(self, url: str, part: int | None, cancel: threading.Event, deadline: float) -> tuple[str, str, int]:
        current = _safe_url(url.strip(), _PAGE_HOSTS)
        if urlsplit(current).hostname == "b23.tv":
            _, current = self._get(current, hosts=_PAGE_HOSTS, cancel=cancel, deadline=deadline)
        pieces = urlsplit(current)
        match = _VIDEO_ID.fullmatch(pieces.path)
        if match is None or pieces.hostname == "b23.tv":
            raise SourceReadError("Enter a Bilibili video or B23 video link")
        query = parse_qs(pieces.query)
        if part is None:
            try:
                part = int(query.get("p", ["1"])[0])
            except (ValueError, IndexError) as exc:
                raise SourceReadError("Invalid Bilibili part number") from exc
        if type(part) is not int or not 1 <= part <= MAX_SOURCE_PARTS:
            raise SourceReadError("Choose an available Bilibili part")
        identifier = match[1]
        key, value = ("bvid", identifier) if identifier.startswith("BV") else ("aid", identifier[2:])
        return key, value, part

    def read_url(self, url: str, *, part: int | None = None, cancel: threading.Event) -> LessonSource:
        deadline = time.monotonic() + self.timeout
        _check(cancel, deadline)
        if not isinstance(url, str):
            raise SourceReadError("Source URL must be text")
        key, value, part = self._resolve_page(url, part, cancel, deadline)
        data = _api_data(self._json("https://api.bilibili.com/x/web-interface/view?" + urlencode({key: value}),
                                   cancel=cancel, deadline=deadline))
        bvid = data.get("bvid", "")
        if not isinstance(bvid, str) or not re.fullmatch(r"BV[A-Za-z0-9]{10}", bvid) or key == "bvid" and bvid != value:
            raise SourceReadError("Bilibili returned another video identity")
        if key == "aid" and str(data.get("aid", "")) != value:
            raise SourceReadError("Bilibili returned another video identity")
        pages = data.get("pages")
        if not isinstance(pages, list) or not 1 <= len(pages) <= MAX_SOURCE_PARTS:
            raise SourceReadError("Bilibili video has too many or no readable parts")
        parts: list[SourcePart] = []
        for index, item in enumerate(pages, 1):
            if not isinstance(item, dict) or item.get("page", index) != index:
                raise SourceReadError("Bilibili part list is invalid")
            cid = str(item.get("cid", ""))
            if not cid.isdecimal() or len(cid) > 40:
                raise SourceReadError("Bilibili content identity is unavailable")
            parts.append(SourcePart(index, cid, _clean(item.get("part", "Part " + str(index)), 500),
                                    _number(item.get("duration", 0), "part duration")))
        if part > len(parts):
            raise SourceReadError("The requested Bilibili part does not exist")
        selected = parts[part - 1]
        canonical = "https://www.bilibili.com/video/" + bvid + "/?p=" + str(part)
        source = LessonSource(kind="bilibili", title=_clean(data.get("title", "Bilibili video"), 500),
            url=canonical, duration=selected.duration, part=part, parts=tuple(parts),
            content_sha256=hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
            notice="Only video information is available; import subtitles or a local video to create source-based teaching.")
        try:
            player = _api_data(self._json("https://api.bilibili.com/x/player/v2?" + urlencode({"bvid": bvid, "cid": selected.cid}),
                                         cancel=cancel, deadline=deadline))
            subtitle = player.get("subtitle", {})
            tracks = subtitle.get("subtitles", []) if isinstance(subtitle, dict) else []
            if not isinstance(tracks, list) or len(tracks) > 100:
                raise SourceReadError("Bilibili subtitle list is unavailable")
            priority = {"zh-Hans": 0, "zh-CN": 1, "ai-zh": 2, "zh-Hant": 3, "en": 4}
            tracks = sorted((track for track in tracks if isinstance(track, dict) and isinstance(track.get("subtitle_url"), str)),
                            key=lambda track: priority.get(track.get("lan"), 5)
                            if isinstance(track.get("lan"), str) else 5)
            if tracks:
                payload = self._json(tracks[0]["subtitle_url"], hosts=_SUBTITLE_HOSTS, subdomains=True,
                                     cancel=cancel, deadline=deadline)
                cues, notice = _subtitle_json(payload)
                if source.duration and any(cue.end > source.duration + 2. for cue in cues):
                    raise SourceReadError("Subtitle timing does not match the selected video part")
                source = replace(source, cues=cues, duration=max(source.duration, max(cue.end for cue in cues)),
                    evidence_kind="subtitles", content_sha256=hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
                    notice=notice or "Teaching evidence contains subtitle text only; video images have not been analysed.")
        except SourceCancelled:
            raise
        except SourceReadError as exc:
            source = replace(source, notice="Only video information was read.\n" + str(exc))
        source = identify_source(source)
        cover = data.get("pic")
        if isinstance(cover, str) and cover:
            try:
                response, _ = self._get(cover, hosts=_IMAGE_HOSTS, subdomains=True, cancel=cancel,
                                        deadline=deadline, limit=MAX_COVER_BYTES)
                body = response.body
                suffix = (".png" if body.startswith(b"\x89PNG\r\n\x1a\n") else ".jpg" if body.startswith(b"\xff\xd8\xff")
                          else ".webp" if body[:4] == b"RIFF" and body[8:12] == b"WEBP" else "")
                if not suffix or not response.header("Content-Type").lower().startswith("image/"):
                    raise SourceReadError("Cover is not a supported raster image")
                source = replace(source, cover_path=str(self._write(source, "cover" + suffix, body)))
            except SourceCancelled:
                raise
            except SourceReadError:
                source = replace(source, notice=source.notice + "\nThe cover could not be loaded.")
        if cancel.is_set():
            raise SourceCancelled("Lesson source reading was cancelled")
        return self._save(source)

    def download_video(self, source: LessonSource, *, cancel: threading.Event) -> LessonSource:
        """Optionally fetch one public MP4; restricted/DASH videos retain text evidence."""
        validate_source(source)
        deadline = time.monotonic() + self.timeout
        _check(cancel, deadline)
        if source.kind != "bilibili":
            return source
        try:
            if not 0 < source.duration <= MAX_DOWNLOAD_DURATION:
                raise SourceReadError("Select a video part no longer than 30 minutes for local analysis")
            key, bvid, part = self._resolve_page(source.url, source.part, cancel, deadline)
            if key != "bvid" or part != source.part:
                raise SourceReadError("Source video identity is unavailable")
            selected = next(item for item in source.parts if item.index == part)
            metadata = _api_data(self._json("https://api.bilibili.com/x/web-interface/view?" + urlencode({"bvid": bvid}),
                                           cancel=cancel, deadline=deadline))
            pages = metadata.get("pages", [])
            if (metadata.get("bvid") != bvid or not isinstance(pages, list) or len(pages) < part
                    or not isinstance(pages[part - 1], dict) or str(pages[part - 1].get("cid")) != selected.cid):
                raise SourceReadError("Video part changed; read the source again")
            playback = _api_data(self._json("https://api.bilibili.com/x/player/playurl?" + urlencode(
                {"bvid": bvid, "cid": selected.cid, "qn": 16, "fnval": 1, "fnver": 0, "fourk": 0}),
                cancel=cancel, deadline=deadline))
            streams = playback.get("durl")
            if not isinstance(streams, list) or len(streams) != 1 or not isinstance(streams[0], dict):
                raise SourceReadError("A public single-file MP4 is unavailable; import a local video")
            stream = streams[0]
            if type(stream.get("size")) is not int or not 0 < stream["size"] <= MAX_VIDEO_BYTES:
                raise SourceReadError("Public video exceeds the 128 MiB download budget")
            response, _ = self._get(str(stream.get("url", "")), hosts=_VIDEO_HOSTS, subdomains=True,
                                    cancel=cancel, deadline=deadline, limit=MAX_VIDEO_BYTES)
            body = response.body
            if len(body) < 12 or body[4:8] != b"ftyp" or response.header("Content-Type").partition(";")[0] not in {"video/mp4", "application/octet-stream"}:
                raise SourceReadError("Public stream is not a readable MP4")
            _check(cancel, deadline)
            path = self._write(source, "video.mp4", body)
            try:
                duration = self._mp4_duration(path, cancel, deadline)
                if duration > MAX_DOWNLOAD_DURATION or abs(duration - source.duration) > max(3., source.duration * .02):
                    raise SourceReadError("Downloaded video does not match the source duration")
            except SourceReadError:
                path.unlink(missing_ok=True)
                raise
            receipt = {"source_id": source.id, "source_sha256": source.content_sha256, "part": source.part,
                       "video_sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)}
            self._write(source, "video-receipt.json", json.dumps(receipt, sort_keys=True).encode())
            return self._save(replace(source, video_path=str(path), notice=source.notice + "\nPublic video cached for selected-frame analysis."))
        except SourceCancelled:
            raise
        except (SourceReadError, OSError, StopIteration) as exc:
            notice = str(exc) if isinstance(exc, SourceReadError) else "Public video is unavailable"
            return self._save(replace(source, notice=(source.notice + "\n" + notice + "\nExisting subtitles are retained. Import a local video to continue.")[:3000]))
