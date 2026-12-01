"""Read-only, dependency-free tools for session attachments."""

from __future__ import annotations

import bz2
import codecs
import gzip
import hashlib
import io
import json
import lzma
import os
import re
import stat
import struct
import tarfile
import tempfile
import threading
import time
import zipfile
from collections.abc import Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path, PurePosixPath
from typing import Protocol

from ..attachments import AttachmentRecord
from ..mcp import MCPToolResult
from ..messages import classify_reference_attachment
from ..sessions import Session

ATTACHMENT_TOOL_NAMES = frozenset(
    {
        "inspect_attachment",
        "read_attachment",
        "search_attachment",
        "list_attachment",
    }
)

_MAX_READ_LINES = 1000
_MAX_LINE_CHARS = 4000
_MAX_LIST_RESULTS = 200
_MAX_DIRECTORY_DEPTH = 4
_MAX_DIRECTORY_SCAN = 2000
_MAX_ARCHIVE_ENTRIES = 2000
_MAX_ARCHIVE_SOURCE_BYTES = 64 * 1024 * 1024
_MAX_ZIP_DIRECTORY_BYTES = 8 * 1024 * 1024
_MAX_ARCHIVE_MEMBER_BYTES = 4 * 1024 * 1024
_MAX_ARCHIVE_TOTAL_BYTES = 64 * 1024 * 1024
_MAX_ARCHIVE_SEARCH_BYTES = 16 * 1024 * 1024
_MAX_ARCHIVE_RATIO = 100
_MAX_SEARCH_FILES = 500
_MAX_SEARCH_FILE_BYTES = 2 * 1024 * 1024
_MAX_SEARCH_RESULTS = 100
_MAX_TEXT_SOURCE_BYTES = 16 * 1024 * 1024
_MAX_TEXT_SCAN_CHARS = 16 * 1024 * 1024
_MAX_OUTPUT_CHARS = 20_000
_SKIPPED_DIRECTORY_NAMES = frozenset(
    {".git", "__pycache__", "node_modules", ".cache"}
)


class _BinaryReader(Protocol):
    def read(self, size: int = -1) -> bytes:
        ...


class _SeekableBinary(_BinaryReader, Protocol):
    def seek(self, offset: int, whence: int = 0) -> int:
        ...


class _SeekableBuffer(_SeekableBinary, Protocol):
    def write(self, data: bytes) -> int:
        ...


class _TextReader(Protocol):
    def readline(self, size: int = -1) -> str:
        ...


# 取消/超时是控制流信号, 不继承 ValueError, 避免被"跳过坏文件"的
# except ValueError 误吞。
class _AttachmentCancelled(Exception):
    pass


class _AttachmentTimeout(Exception):
    pass


def _check_control(cancel: threading.Event, deadline: float | None) -> None:
    if cancel.is_set():
        raise _AttachmentCancelled("Cancelled.")
    if deadline is not None and time.monotonic() >= deadline:
        raise _AttachmentTimeout("Attachment operation timed out")


def _ensure_descriptor_matches(descriptor: int, expected: Path) -> None:
    """确认打开的 fd 就是路径校验时看到的那个文件 (Windows 无 O_NOFOLLOW)。

    expected 若在校验后被替换为符号链接或其它文件, lstat 与 fstat 的
    (st_dev, st_ino) 不再一致, 按越权处理。
    """
    opened = os.fstat(descriptor)
    try:
        current = os.lstat(expected)
    except OSError as exc:
        raise ValueError(
            "Attachment child path changed while it was being opened"
        ) from exc
    if not os.path.samestat(opened, current):
        raise ValueError("Attachment child path changed while it was being opened")


@contextmanager
def _stable_descriptor_stream(
    descriptor: int,
    *,
    expected_size: int | None,
    expected_sha256: str,
    maximum_bytes: int,
    cancel: threading.Event,
    deadline: float | None,
) -> Iterator[_SeekableBinary]:
    try:
        file_stat = os.fstat(descriptor)
        if not stat.S_ISREG(file_stat.st_mode):
            raise ValueError("Attachment path is not a regular file")
        if expected_size is not None and file_stat.st_size != expected_size:
            raise ValueError("Attachment changed after it was attached")
        if file_stat.st_size > maximum_bytes:
            raise ValueError(
                f"Attachment exceeds the {maximum_bytes}-byte local read limit"
            )
        digest = hashlib.sha256()
        with os.fdopen(descriptor, "rb", closefd=False) as source:
            with tempfile.SpooledTemporaryFile(
                max_size=4 * 1024 * 1024,
                mode="w+b",
            ) as stable:
                while True:
                    _check_control(cancel, deadline)
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
                    stable.write(chunk)
                if expected_sha256 and digest.hexdigest() != expected_sha256:
                    raise ValueError("Attachment changed after it was attached")
                stable.seek(0)
                yield stable
    finally:
        os.close(descriptor)


@contextmanager
def _stable_file_stream(
    path: Path,
    *,
    expected_size: int | None,
    expected_sha256: str,
    maximum_bytes: int,
    cancel: threading.Event,
    deadline: float | None,
    verify_identity: bool = False,
) -> Iterator[_SeekableBinary]:
    flags = os.O_RDONLY
    if os.name != "nt":
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    if verify_identity and os.name == "nt":
        try:
            _ensure_descriptor_matches(descriptor, path)
        except Exception:
            os.close(descriptor)
            raise
    with _stable_descriptor_stream(
        descriptor,
        expected_size=expected_size,
        expected_sha256=expected_sha256,
        maximum_bytes=maximum_bytes,
        cancel=cancel,
        deadline=deadline,
    ) as stable:
        yield stable


def _record_stream(
    record: AttachmentRecord,
    maximum_bytes: int,
    cancel: threading.Event,
    deadline: float | None,
) -> AbstractContextManager[_SeekableBinary]:
    return _stable_file_stream(
        Path(record.path),
        expected_size=record.size_bytes,
        expected_sha256=record.sha256,
        maximum_bytes=maximum_bytes,
        cancel=cancel,
        deadline=deadline,
    )


def _child_stream(
    path: Path,
    maximum_bytes: int,
    cancel: threading.Event,
    deadline: float | None,
) -> AbstractContextManager[_SeekableBinary]:
    return _stable_file_stream(
        path,
        expected_size=None,
        expected_sha256="",
        maximum_bytes=maximum_bytes,
        cancel=cancel,
        deadline=deadline,
        verify_identity=True,
    )


@contextmanager
def _directory_child_stream(
    root: Path,
    raw_path: str,
    maximum_bytes: int,
    cancel: threading.Event,
    deadline: float | None,
) -> Iterator[_SeekableBinary]:
    relative = Path(raw_path)
    if (
        relative.is_absolute()
        or not relative.parts
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise ValueError("Attachment child path must be a safe relative file path")
    if os.name == "nt":
        target = _safe_relative_path(root, raw_path)
        with _child_stream(target, maximum_bytes, cancel, deadline) as stable:
            yield stable
        return

    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory_descriptors: list[int] = []
    current = os.open(root, directory_flags)
    directory_descriptors.append(current)
    try:
        for component in relative.parts[:-1]:
            current = os.open(
                component,
                directory_flags,
                dir_fd=current,
            )
            directory_descriptors.append(current)
        file_descriptor = os.open(
            relative.parts[-1],
            os.O_RDONLY | os.O_NOFOLLOW,
            dir_fd=current,
        )
        with _stable_descriptor_stream(
            file_descriptor,
            expected_size=None,
            expected_sha256="",
            maximum_bytes=maximum_bytes,
            cancel=cancel,
            deadline=deadline,
        ) as stable:
            yield stable
    finally:
        for descriptor in reversed(directory_descriptors):
            os.close(descriptor)


def _required_string(arguments: dict, key: str) -> str:
    value = arguments.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Parameter '{key}' is required and must be a non-empty string")
    return value.strip()


def _optional_string(arguments: dict, key: str) -> str:
    value = arguments.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"Parameter '{key}' must be a string")
    return value


def _required_search_text(arguments: dict, key: str) -> str:
    value = arguments.get(key)
    if not isinstance(value, str) or value == "":
        raise ValueError(f"Parameter '{key}' is required and must be a non-empty string")
    return value


def _optional_int(
    arguments: dict,
    key: str,
    *,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    value = arguments.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Parameter '{key}' must be an integer")
    if value < minimum or value > maximum:
        raise ValueError(
            f"Parameter '{key}' must be between {minimum} and {maximum}"
        )
    return value


def _optional_bool(arguments: dict, key: str) -> bool:
    value = arguments.get(key, False)
    if not isinstance(value, bool):
        raise ValueError(f"Parameter '{key}' must be a boolean")
    return value


def _parse_arguments(arguments_json: str) -> dict:
    try:
        arguments = json.loads(arguments_json) if arguments_json.strip() else {}
    except ValueError as exc:
        raise ValueError(f"Invalid tool arguments: {exc}") from exc
    if not isinstance(arguments, dict):
        raise ValueError("Invalid tool arguments: expected a JSON object")
    return arguments


def _resolve_record(
    session: Session,
    arguments: dict,
) -> tuple[AttachmentRecord, Path]:
    uri = _required_string(arguments, "attachment")
    record = session.resolve_attachment(uri)
    if record is None:
        raise ValueError(f"Unknown attachment: {uri}")
    path = Path(record.path)
    try:
        file_stat = path.lstat()
    except OSError as exc:
        raise ValueError(f"Attachment is unavailable: {record.name}") from exc
    if stat.S_ISLNK(file_stat.st_mode):
        raise ValueError(f"Attachment path became a symbolic link: {record.name}")
    if record.kind == "directory":
        if not stat.S_ISDIR(file_stat.st_mode):
            raise ValueError(f"Attachment directory is unavailable: {record.name}")
    elif (
        not stat.S_ISREG(file_stat.st_mode)
        or file_stat.st_size != record.size_bytes
    ):
        raise ValueError(f"Attachment changed after it was attached: {record.name}")
    return record, path


def _effective_kind(record: AttachmentRecord, path: Path) -> str:
    # 旧版本会话把所有非图片附件都记为 "file"; 按路径恢复真实类型。
    if record.kind == "file":
        return classify_reference_attachment(path)
    return record.kind


def _validate_archive_source_size(record: AttachmentRecord) -> None:
    if record.size_bytes > _MAX_ARCHIVE_SOURCE_BYTES:
        raise ValueError(
            f"Archive exceeds the {_MAX_ARCHIVE_SOURCE_BYTES}-byte local inspection limit"
        )


def _safe_relative_path(root: Path, raw_path: str) -> Path:
    relative = Path(raw_path or ".")
    if relative.is_absolute():
        raise ValueError("Attachment child path must be relative")
    candidate = root / relative
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("Attachment child path escapes the attached directory")
    current = root
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ValueError("Attachment child path contains a symbolic link")
    return candidate


def _safe_archive_name(name: str) -> bool:
    normalized = name.replace("\\", "/")
    pure = PurePosixPath(normalized)
    return bool(
        normalized
        and not pure.is_absolute()
        and ".." not in pure.parts
        and not re.match(r"^[A-Za-z]:", normalized)
    )


def _text_encoding_from_prefix(prefix: bytes) -> str:
    if prefix.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    if prefix.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    if b"\x00" in prefix:
        raise ValueError("Attachment is binary and cannot be read as text")
    try:
        decoder = codecs.getincrementaldecoder("utf-8")()
        decoder.decode(prefix, final=False)
    except UnicodeDecodeError as exc:
        raise ValueError(
            "Attachment is not UTF-8 text and has no supported Unicode BOM"
        ) from exc
    return "utf-8"


@contextmanager
def _text_over(stream: _SeekableBinary) -> Iterator[io.TextIOWrapper]:
    """按前缀嗅探编码, 以文本视图借用底层二进制流 (退出时归还, 不关闭)。"""
    prefix = stream.read(4096)
    stream.seek(0)
    encoding = _text_encoding_from_prefix(prefix)
    text = io.TextIOWrapper(stream, encoding=encoding, newline="")
    try:
        yield text
    finally:
        text.detach()


def _bounded_lines(
    stream: _TextReader,
    cancel: threading.Event,
    deadline: float | None,
) -> Iterator[str]:
    scanned_chars = 0
    while True:
        _check_control(cancel, deadline)
        raw_line = stream.readline(_MAX_LINE_CHARS + 1)
        if raw_line == "":
            return
        scanned_chars += len(raw_line)
        if scanned_chars > _MAX_TEXT_SCAN_CHARS:
            raise ValueError("Attachment text scan exceeded the safe character limit")
        if raw_line.endswith(("\n", "\r")) or len(raw_line) <= _MAX_LINE_CHARS:
            yield raw_line
            continue
        rendered = raw_line[:_MAX_LINE_CHARS] + "...[line truncated]"
        while raw_line and not raw_line.endswith(("\n", "\r")):
            _check_control(cancel, deadline)
            raw_line = stream.readline(64 * 1024)
            scanned_chars += len(raw_line)
            if scanned_chars > _MAX_TEXT_SCAN_CHARS:
                raise ValueError(
                    "Attachment text scan exceeded the safe character limit"
                )
        yield rendered


def _render_lines(
    lines: _TextReader,
    offset: int,
    limit: int,
    cancel: threading.Event,
    deadline: float | None,
) -> str:
    rendered: list[str] = []
    has_more = False
    output_chars = 0
    for number, raw_line in enumerate(
        _bounded_lines(lines, cancel, deadline),
        start=1,
    ):
        if number < offset:
            continue
        if len(rendered) >= limit:
            has_more = True
            break
        line = raw_line.rstrip("\r\n")
        rendered_line = f"{number:>6}|{line}"
        if rendered and output_chars + len(rendered_line) > _MAX_OUTPUT_CHARS:
            has_more = True
            break
        rendered.append(rendered_line)
        output_chars += len(rendered_line) + 1
    if not rendered:
        return "Attachment is empty or offset is past the end of the text."
    output = "\n".join(rendered)
    if has_more:
        output += (
            f"\n\n[PARTIAL view: showing from line {offset}; "
            "use offset/limit to read more.]"
        )
    return output


def _read_text_stream(
    stream: _SeekableBinary,
    offset: int,
    limit: int,
    cancel: threading.Event,
    deadline: float | None,
) -> str:
    with _text_over(stream) as text:
        try:
            return _render_lines(text, offset, limit, cancel, deadline)
        except UnicodeDecodeError as exc:
            raise ValueError("Attachment contains invalid text encoding") from exc


def _decode_text_bytes(data: bytes) -> str:
    encoding = _text_encoding_from_prefix(data[:4096])
    try:
        return data.decode(encoding)
    except UnicodeDecodeError as exc:
        raise ValueError("Archive member contains invalid text encoding") from exc


def _read_limited(
    stream: _BinaryReader,
    declared_size: int | None,
    cancel: threading.Event,
    deadline: float | None,
) -> bytes:
    if declared_size is not None and declared_size > _MAX_ARCHIVE_MEMBER_BYTES:
        raise ValueError(
            f"Archive member exceeds {_MAX_ARCHIVE_MEMBER_BYTES} readable bytes"
        )
    data = bytearray()
    while len(data) <= _MAX_ARCHIVE_MEMBER_BYTES:
        _check_control(cancel, deadline)
        chunk = stream.read(
            min(64 * 1024, _MAX_ARCHIVE_MEMBER_BYTES + 1 - len(data))
        )
        if not chunk:
            return bytes(data)
        data.extend(chunk)
    raise ValueError(
        f"Archive member exceeds {_MAX_ARCHIVE_MEMBER_BYTES} readable bytes"
    )


def _single_stream_name(path: Path) -> str:
    return path.stem or "content"


def _archive_format(path: Path) -> str:
    name = path.name.lower()
    if name.endswith(".zip"):
        return "zip"
    if name.endswith(
        (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")
    ):
        return "tar"
    if name.endswith(".gz"):
        return "gzip"
    if name.endswith(".bz2"):
        return "bzip2"
    if name.endswith(".xz"):
        return "xz"
    return "unsupported"


def _preflight_zip(source: _SeekableBinary) -> None:
    source_size = source.seek(0, os.SEEK_END)
    tail_size = min(source_size, 65_557)
    source.seek(source_size - tail_size)
    tail = source.read(tail_size)
    position = -1
    search_end = len(tail)
    while search_end:
        candidate = tail.rfind(b"PK\x05\x06", 0, search_end)
        if candidate < 0:
            break
        if len(tail) - candidate >= 22:
            candidate_comment_size = struct.unpack_from(
                "<H",
                tail,
                candidate + 20,
            )[0]
            if candidate + 22 + candidate_comment_size == len(tail):
                position = candidate
                break
        search_end = candidate
    if position < 0:
        raise ValueError("ZIP end-of-central-directory record is missing")
    (
        _signature,
        disk_number,
        central_disk,
        entries_on_disk,
        entry_count,
        directory_size,
        directory_offset,
        comment_size,
    ) = struct.unpack_from("<4s4H2LH", tail, position)
    if (
        disk_number != 0
        or central_disk != 0
        or entries_on_disk != entry_count
    ):
        raise ValueError("Multi-disk ZIP archives are not supported")
    if (
        entry_count == 0xFFFF
        or directory_size == 0xFFFFFFFF
        or directory_offset == 0xFFFFFFFF
    ):
        raise ValueError("ZIP64 archives are not supported for local inspection")
    if entry_count > _MAX_ARCHIVE_ENTRIES:
        raise ValueError(
            f"Archive contains more than {_MAX_ARCHIVE_ENTRIES} entries"
        )
    if directory_size > _MAX_ZIP_DIRECTORY_BYTES:
        raise ValueError("ZIP central directory exceeds the safe size limit")
    if directory_offset + directory_size > source_size:
        raise ValueError("ZIP central directory points outside the archive")
    if position + 22 + comment_size != len(tail):
        raise ValueError("ZIP comment length is invalid")
    source.seek(0)


def _copy_limited_stream(
    source: _BinaryReader,
    target: _SeekableBuffer,
    maximum_bytes: int,
    cancel: threading.Event,
    deadline: float | None,
) -> None:
    total = 0
    while True:
        _check_control(cancel, deadline)
        chunk = source.read(64 * 1024)
        if not chunk:
            return
        total += len(chunk)
        if total > maximum_bytes:
            raise ValueError("Decompressed archive exceeds the safe size limit")
        target.write(chunk)


def _copy_limited_xz(
    source: _SeekableBinary,
    target: _SeekableBuffer,
    maximum_bytes: int,
    cancel: threading.Event,
    deadline: float | None,
) -> None:
    decompressor = lzma.LZMADecompressor(
        format=lzma.FORMAT_AUTO,
        memlimit=_MAX_ARCHIVE_TOTAL_BYTES,
    )
    total = 0
    while not decompressor.eof:
        _check_control(cancel, deadline)
        chunk = source.read(64 * 1024) if decompressor.needs_input else b""
        if not chunk and decompressor.needs_input:
            break
        remaining = maximum_bytes + 1 - total
        decoded = decompressor.decompress(chunk, max_length=remaining)
        total += len(decoded)
        if total > maximum_bytes:
            raise ValueError("Decompressed archive exceeds the safe size limit")
        target.write(decoded)
    if not decompressor.eof:
        raise ValueError("Compressed archive is truncated")


@contextmanager
def _tar_payload_stream(
    path: Path,
    source: _SeekableBinary,
    cancel: threading.Event,
    deadline: float | None,
) -> Iterator[_SeekableBinary]:
    name = path.name.lower()
    source.seek(0)
    if name.endswith(".tar"):
        yield source
        return
    with tempfile.SpooledTemporaryFile(
        max_size=4 * 1024 * 1024,
        mode="w+b",
    ) as stable:
        if name.endswith((".tar.xz", ".txz")):
            _copy_limited_xz(
                source,
                stable,
                _MAX_ARCHIVE_TOTAL_BYTES,
                cancel,
                deadline,
            )
        else:
            if name.endswith((".tar.gz", ".tgz")):
                compressed = gzip.GzipFile(fileobj=source, mode="rb")
            elif name.endswith((".tar.bz2", ".tbz2")):
                compressed = bz2.BZ2File(source, "rb")
            else:
                raise ValueError(f"Unsupported TAR compression: {path.name}")
            with compressed:
                _copy_limited_stream(
                    compressed,
                    stable,
                    _MAX_ARCHIVE_TOTAL_BYTES,
                    cancel,
                    deadline,
                )
        stable.seek(0)
        yield stable


def _is_single_stream(path: Path) -> bool:
    return _archive_format(path) in {"gzip", "bzip2", "xz"}


def _require_inspectable_archive(path: Path) -> None:
    if _archive_format(path) == "unsupported":
        raise ValueError(
            f"Archive format requires an external tool and cannot be inspected: {path.name}"
        )


def _zip_ratio_unsafe(info: zipfile.ZipInfo) -> bool:
    return (
        info.compress_size > 0
        and info.file_size / info.compress_size > _MAX_ARCHIVE_RATIO
    )


@contextmanager
def _open_zip_archive(source: _SeekableBinary) -> Iterator[zipfile.ZipFile]:
    _preflight_zip(source)
    with zipfile.ZipFile(source) as archive:
        yield archive


def _safe_zip_infos(
    archive: zipfile.ZipFile,
    cancel: threading.Event,
    deadline: float | None,
) -> Iterator[zipfile.ZipInfo]:
    """遍历 zip 条目, 集中 entry 数/声明总大小防线; 剔除路径不安全的条目。"""
    infos = archive.infolist()
    if len(infos) > _MAX_ARCHIVE_ENTRIES:
        raise ValueError(
            f"Archive contains more than {_MAX_ARCHIVE_ENTRIES} entries"
        )
    declared_bytes = 0
    for info in infos:
        _check_control(cancel, deadline)
        declared_bytes += info.file_size
        if declared_bytes > _MAX_ARCHIVE_TOTAL_BYTES:
            raise ValueError(
                "Archive declared content exceeds the safe total size"
            )
        if _safe_archive_name(info.filename):
            yield info


@contextmanager
def _open_tar_archive(
    path: Path,
    source: _SeekableBinary,
    cancel: threading.Event,
    deadline: float | None,
) -> Iterator[tarfile.TarFile]:
    with _tar_payload_stream(path, source, cancel, deadline) as tar_source:
        with tarfile.open(fileobj=tar_source, mode="r:") as archive:
            yield archive


def _safe_tar_members(
    archive: tarfile.TarFile,
    cancel: threading.Event,
    deadline: float | None,
) -> Iterator[tarfile.TarInfo]:
    """遍历 tar 条目, 集中 entry 数/声明总大小防线; 剔除路径不安全的条目。"""
    declared_bytes = 0
    for index, member in enumerate(archive):
        _check_control(cancel, deadline)
        if index >= _MAX_ARCHIVE_ENTRIES:
            raise ValueError(
                f"Archive contains more than {_MAX_ARCHIVE_ENTRIES} entries"
            )
        declared_bytes += member.size
        if declared_bytes > _MAX_ARCHIVE_TOTAL_BYTES:
            raise ValueError(
                "Archive declared content exceeds the safe total size"
            )
        if _safe_archive_name(member.name):
            yield member


def _read_single_stream(
    path: Path,
    source: _SeekableBinary,
    cancel: threading.Event,
    deadline: float | None,
) -> bytes:
    suffix = path.suffix.lower()
    source.seek(0)
    if suffix == ".xz":
        decompressor = lzma.LZMADecompressor(
            format=lzma.FORMAT_AUTO,
            memlimit=_MAX_ARCHIVE_TOTAL_BYTES,
        )
        output = bytearray()
        while not decompressor.eof:
            _check_control(cancel, deadline)
            chunk = source.read(64 * 1024) if decompressor.needs_input else b""
            if not chunk and decompressor.needs_input:
                break
            remaining = _MAX_ARCHIVE_MEMBER_BYTES + 1 - len(output)
            output.extend(decompressor.decompress(chunk, max_length=remaining))
            if len(output) > _MAX_ARCHIVE_MEMBER_BYTES:
                raise ValueError(
                    "Compressed stream exceeds the readable byte limit"
                )
        if not decompressor.eof:
            raise ValueError("Compressed stream is truncated")
        return bytes(output)
    if suffix == ".gz":
        compressed = gzip.GzipFile(fileobj=source, mode="rb")
    elif suffix == ".bz2":
        compressed = bz2.BZ2File(source, "rb")
    else:
        raise ValueError(f"Unsupported compressed stream: {path.name}")
    with compressed:
        return _read_limited(compressed, None, cancel, deadline)


def _read_archive_member(
    path: Path,
    source: _SeekableBinary,
    member_name: str,
    cancel: threading.Event,
    deadline: float | None,
) -> bytes:
    archive_format = _archive_format(path)
    if _is_single_stream(path):
        expected = _single_stream_name(path)
        if member_name and member_name != expected:
            raise ValueError(f"Compressed stream member not found: {member_name}")
        return _read_single_stream(path, source, cancel, deadline)
    if not _safe_archive_name(member_name):
        raise ValueError("Archive member path is unsafe")
    if archive_format == "zip":
        with _open_zip_archive(source) as archive:
            try:
                info = archive.getinfo(member_name)
            except KeyError as exc:
                raise ValueError(f"Archive member not found: {member_name}") from exc
            if info.is_dir():
                raise ValueError(f"Archive member is a directory: {member_name}")
            if _zip_ratio_unsafe(info):
                raise ValueError("Archive member compression ratio is unsafe")
            with archive.open(info) as stream:
                return _read_limited(
                    stream,
                    info.file_size,
                    cancel,
                    deadline,
                )
    if archive_format == "tar":
        with _open_tar_archive(path, source, cancel, deadline) as archive:
            for member in _safe_tar_members(archive, cancel, deadline):
                if member.name != member_name:
                    continue
                if not member.isfile():
                    raise ValueError(
                        f"Archive member is not a regular file: {member_name}"
                    )
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError(
                        f"Archive member cannot be read: {member_name}"
                    )
                with stream:
                    return _read_limited(
                        stream,
                        member.size,
                        cancel,
                        deadline,
                    )
            raise ValueError(f"Archive member not found: {member_name}")
    raise ValueError(
        f"Archive format requires an external tool and cannot be inspected: {path.name}"
    )


def _archive_entries(
    path: Path,
    source: _SeekableBinary,
    cancel: threading.Event,
    deadline: float | None,
) -> list[tuple[str, int, bool]]:
    archive_format = _archive_format(path)
    if archive_format == "zip":
        with _open_zip_archive(source) as archive:
            return [
                (info.filename, info.file_size, info.is_dir())
                for info in _safe_zip_infos(archive, cancel, deadline)
            ]
    if archive_format == "tar":
        with _open_tar_archive(path, source, cancel, deadline) as archive:
            return [
                (member.name, member.size, member.isdir())
                for member in _safe_tar_members(archive, cancel, deadline)
            ]
    if _is_single_stream(path):
        return [(_single_stream_name(path), 0, False)]
    raise ValueError(
        f"Archive format requires an external tool and cannot be inspected: {path.name}"
    )


class _DirectoryScan:
    """一次目录遍历的状态; truncated 表示扫描预算耗尽而提前停止。"""

    def __init__(self) -> None:
        self.truncated = False


def _walk_directory(
    root: Path,
    base: Path,
    max_depth: int | None,
    scan: _DirectoryScan,
    cancel: threading.Event,
    deadline: float | None,
) -> Iterator[tuple[str, Path, int, bool]]:
    """BFS 遍历目录与常规文件, 产出 (相对 root 名, 解析路径, 大小, 是否目录)。

    统一跳过符号链接、越界解析目标和忽略名单; 扫描量超出预算时
    截断并在 scan 上标记, 而不是让整个操作失败。
    """
    scanned = 0
    pending: list[tuple[Path, int]] = [(base, 0)]
    while pending:
        directory, level = pending.pop(0)
        try:
            iterator = os.scandir(directory)
        except OSError:
            continue
        with iterator:
            for entry in iterator:
                _check_control(cancel, deadline)
                scanned += 1
                if scanned > _MAX_DIRECTORY_SCAN:
                    scan.truncated = True
                    return
                if entry.name in _SKIPPED_DIRECTORY_NAMES or entry.is_symlink():
                    continue
                try:
                    resolved = Path(entry.path).resolve()
                    if not resolved.is_relative_to(root):
                        continue
                    is_directory = entry.is_dir(follow_symlinks=False)
                    if not is_directory and not entry.is_file(
                        follow_symlinks=False
                    ):
                        continue
                    size = 0 if is_directory else entry.stat(
                        follow_symlinks=False
                    ).st_size
                except OSError:
                    continue
                yield resolved.relative_to(root).as_posix(), resolved, size, is_directory
                if is_directory and (max_depth is None or level + 1 < max_depth):
                    pending.append((resolved, level + 1))


def _list_directory(
    root: Path,
    relative_path: str,
    depth: int,
    cancel: threading.Event,
    deadline: float | None,
) -> tuple[list[tuple[str, int, bool]], bool]:
    base = _safe_relative_path(root, relative_path)
    if not base.is_dir():
        raise ValueError(f"Attachment child is not a directory: {relative_path or '.'}")
    scan = _DirectoryScan()
    entries = [
        (name, size, is_directory)
        for name, _resolved, size, is_directory in _walk_directory(
            root,
            base,
            depth,
            scan,
            cancel,
            deadline,
        )
    ]
    return entries, scan.truncated


def _format_entries(
    entries: list[tuple[str, int, bool]],
    offset: int,
    limit: int,
    *,
    scan_truncated: bool = False,
) -> str:
    truncation_note = (
        f"[Scan stopped after {_MAX_DIRECTORY_SCAN} directory entries; "
        "the listing is incomplete.]"
    )
    selected = entries[offset : offset + limit]
    if not selected:
        return "No entries found." + (
            f"\n{truncation_note}" if scan_truncated else ""
        )
    lines: list[str] = []
    output_chars = 0
    for name, size, is_directory in selected:
        line = (
            f"{'directory' if is_directory else 'file'}\t{name}"
            + ("" if is_directory else f"\t{size} bytes")
        )
        if lines and output_chars + len(line) > _MAX_OUTPUT_CHARS:
            lines.append("[output truncated]")
            break
        lines.append(line)
        output_chars += len(line) + 1
    if offset + limit < len(entries):
        lines.append(
            f"[PARTIAL list: showing {offset + 1}-{offset + len(selected)} "
            f"of {len(entries)}; increase offset to continue.]"
        )
    if scan_truncated:
        lines.append(truncation_note)
    return "\n".join(lines)


def _iter_archive_text(
    path: Path,
    source: _SeekableBinary,
    cancel: threading.Event,
    deadline: float | None,
) -> Iterable[tuple[str, str]]:
    count = 0
    expanded_bytes = 0
    archive_format = _archive_format(path)
    if archive_format == "zip":
        with _open_zip_archive(source) as archive:
            for info in _safe_zip_infos(archive, cancel, deadline):
                if count >= _MAX_SEARCH_FILES:
                    return
                if (
                    info.is_dir()
                    or info.file_size > _MAX_SEARCH_FILE_BYTES
                    or expanded_bytes + info.file_size > _MAX_ARCHIVE_SEARCH_BYTES
                    or _zip_ratio_unsafe(info)
                ):
                    continue
                with archive.open(info) as stream:
                    data = _read_limited(
                        stream,
                        info.file_size,
                        cancel,
                        deadline,
                    )
                expanded_bytes += len(data)
                try:
                    text = _decode_text_bytes(data)
                except ValueError:
                    continue
                count += 1
                yield info.filename, text
        return
    if archive_format == "tar":
        with _open_tar_archive(path, source, cancel, deadline) as archive:
            for member in _safe_tar_members(archive, cancel, deadline):
                if count >= _MAX_SEARCH_FILES:
                    return
                if (
                    not member.isfile()
                    or member.size > _MAX_SEARCH_FILE_BYTES
                    or expanded_bytes + member.size > _MAX_ARCHIVE_SEARCH_BYTES
                ):
                    continue
                stream = archive.extractfile(member)
                if stream is None:
                    continue
                with stream:
                    data = _read_limited(
                        stream,
                        member.size,
                        cancel,
                        deadline,
                    )
                expanded_bytes += len(data)
                try:
                    text = _decode_text_bytes(data)
                except ValueError:
                    continue
                count += 1
                yield member.name, text
        return
    if _is_single_stream(path):
        try:
            data = _read_single_stream(path, source, cancel, deadline)
            text = _decode_text_bytes(data)
        except ValueError:
            return
        yield _single_stream_name(path), text
        return
    raise ValueError(
        f"Archive format requires an external tool and cannot be inspected: {path.name}"
    )


def _search_lines(
    source: str,
    lines: _TextReader,
    query: str,
    case_insensitive: bool,
    results: list[str],
    limit: int,
    cancel: threading.Event,
    deadline: float | None,
) -> None:
    needle = query.casefold() if case_insensitive else query
    for line_number, raw_line in enumerate(
        _bounded_lines(lines, cancel, deadline),
        start=1,
    ):
        haystack = raw_line.casefold() if case_insensitive else raw_line
        if needle not in haystack:
            continue
        line = raw_line.rstrip("\r\n")
        if len(line) > 1000:
            line = line[:1000] + "...[line truncated]"
        results.append(f"{source}:{line_number}:{line}")
        if len(results) >= limit:
            return


def _build_tools() -> list[dict]:
    attachment_property = {
        "type": "string",
        "description": "Exact attachment:// URI from the user message.",
    }
    return [
        {
            "type": "function",
            "function": {
                "name": "inspect_attachment",
                "description": (
                    "Inspect one user attachment without exposing its local path. "
                    "Returns type, MIME, size, and available read/list capabilities."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {"attachment": attachment_property},
                    "required": ["attachment"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_attachment",
                "description": (
                    "Read UTF-8/UTF-16 text from an attached file, a relative file "
                    "inside an attached directory, or one safe archive member. "
                    "Binary PDF, Office, audio, and unknown binary formats are not "
                    "locally converted."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "attachment": attachment_property,
                        "path": {
                            "type": "string",
                            "description": (
                                "Relative child path for a directory attachment, "
                                "or member name for an archive attachment."
                            ),
                        },
                        "offset": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "1-based line number to start from (default 1).",
                        },
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": _MAX_READ_LINES,
                            "description": "Maximum number of lines to return (default 200).",
                        },
                    },
                    "required": ["attachment"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_attachment",
                "description": (
                    "Search for a literal text string in one file, attached "
                    "directory, or supported archive. Binary files are skipped."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "attachment": attachment_property,
                        "pattern": {
                            "type": "string",
                            "description": "Literal text to find (not a regex).",
                        },
                        "case_insensitive": {"type": "boolean"},
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": _MAX_SEARCH_RESULTS,
                            "description": "Maximum number of matches (default 50).",
                        },
                    },
                    "required": ["attachment", "pattern"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_attachment",
                "description": (
                    "List an attached directory or ZIP/TAR/GZip/BZip2/XZ archive "
                    "without extracting it. Directory traversal is bounded."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "attachment": attachment_property,
                        "path": {
                            "type": "string",
                            "description": "Optional relative directory to list.",
                        },
                        "depth": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": _MAX_DIRECTORY_DEPTH,
                            "description": "Directory recursion depth (default 2).",
                        },
                        "offset": {
                            "type": "integer",
                            "minimum": 0,
                            "description": "Number of entries to skip (default 0).",
                        },
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": _MAX_LIST_RESULTS,
                            "description": "Maximum entries to return (default 100).",
                        },
                    },
                    "required": ["attachment"],
                    "additionalProperties": False,
                },
            },
        },
    ]


class AttachmentTools:
    """Session-scoped, read-only attachment tools."""

    @staticmethod
    def handles(tool_name: str) -> bool:
        return tool_name in ATTACHMENT_TOOL_NAMES

    def get_openai_tools(self, _session: Session) -> list[dict]:
        return _build_tools()

    def call(
        self,
        session: Session,
        tool_name: str,
        arguments_json: str,
        cancel: threading.Event,
        *,
        timeout: float | None,
    ) -> MCPToolResult:
        if not self.handles(tool_name):
            return MCPToolResult(f"Unknown attachment tool: {tool_name}", is_error=True)
        if cancel.is_set():
            return MCPToolResult("Cancelled.", is_error=True)
        try:
            deadline = (
                time.monotonic() + timeout
                if timeout is not None
                else None
            )
            arguments = _parse_arguments(arguments_json)
            _check_control(cancel, deadline)
            if tool_name == "inspect_attachment":
                result = self._inspect(session, arguments)
            elif tool_name == "read_attachment":
                result = self._read(
                    session,
                    arguments,
                    cancel,
                    deadline,
                )
            elif tool_name == "search_attachment":
                result = self._search(session, arguments, cancel, deadline)
            elif tool_name == "list_attachment":
                result = self._list(
                    session,
                    arguments,
                    cancel,
                    deadline,
                )
            else:
                return MCPToolResult(
                    f"Unknown attachment tool: {tool_name}",
                    is_error=True,
                )
            return MCPToolResult(result)
        except (_AttachmentCancelled, _AttachmentTimeout) as exc:
            return MCPToolResult(str(exc), is_error=True)
        except OSError:
            return MCPToolResult(
                "Attachment could not be read from local storage",
                is_error=True,
            )
        except (UnicodeError, ValueError, zipfile.BadZipFile, tarfile.TarError) as exc:
            return MCPToolResult(str(exc), is_error=True)
        except Exception as exc:
            return MCPToolResult(
                f"{tool_name} failed: {exc.__class__.__name__}",
                is_error=True,
            )

    @staticmethod
    def _inspect(session: Session, arguments: dict) -> str:
        record, path = _resolve_record(session, arguments)
        kind = _effective_kind(record, path)
        capabilities = ["metadata"]
        if kind == "directory":
            # 目录不能作为文件参数传给其它工具, 不声明 tool_transfer。
            capabilities.extend(["list", "search", "read_child"])
        elif kind == "archive" and path.suffix.lower() not in {".7z", ".rar"}:
            capabilities.extend(["tool_transfer", "list", "search", "read_member"])
        elif kind == "text":
            capabilities.extend(["tool_transfer", "read", "search"])
        else:
            capabilities.append("tool_transfer")
        detail = {
            "uri": record.uri,
            "name": record.name,
            "kind": kind,
            "mime_type": record.mime_type,
            "size_bytes": record.size_bytes,
            "capabilities": capabilities,
            **({"local_reference": record.local_reference} if record.local_reference else {}),
        }
        return json.dumps(detail, ensure_ascii=False, indent=2)

    @staticmethod
    def _read(
        session: Session,
        arguments: dict,
        cancel: threading.Event,
        deadline: float | None,
    ) -> str:
        record, path = _resolve_record(session, arguments)
        kind = _effective_kind(record, path)
        child = _optional_string(arguments, "path")
        offset = _optional_int(
            arguments,
            "offset",
            default=1,
            minimum=1,
            maximum=2_147_483_647,
        )
        limit = _optional_int(
            arguments,
            "limit",
            default=200,
            minimum=1,
            maximum=_MAX_READ_LINES,
        )
        if kind == "directory":
            if not child:
                raise ValueError(
                    "Parameter 'path' is required when reading a directory attachment"
                )
            with _directory_child_stream(
                path,
                child,
                _MAX_TEXT_SOURCE_BYTES,
                cancel,
                deadline,
            ) as stream:
                return _read_text_stream(
                    stream,
                    offset,
                    limit,
                    cancel,
                    deadline,
                )
        if kind == "archive":
            _require_inspectable_archive(path)
            _validate_archive_source_size(record)
            if not child and not _is_single_stream(path):
                raise ValueError(
                    "Parameter 'path' is required when reading an archive attachment"
                )
            with _record_stream(
                record,
                _MAX_ARCHIVE_SOURCE_BYTES,
                cancel,
                deadline,
            ) as stream:
                text = _decode_text_bytes(
                    _read_archive_member(
                        path,
                        stream,
                        child,
                        cancel,
                        deadline,
                    )
                )
            return _render_lines(
                io.StringIO(text),
                offset,
                limit,
                cancel,
                deadline,
            )
        if kind in {"image", "video", "audio", "document"}:
            raise ValueError(
                f"Attachment type '{kind}' is not locally readable as text"
            )
        with _record_stream(
            record,
            _MAX_TEXT_SOURCE_BYTES,
            cancel,
            deadline,
        ) as stream:
            return _read_text_stream(
                stream,
                offset,
                limit,
                cancel,
                deadline,
            )

    @staticmethod
    def _search(
        session: Session,
        arguments: dict,
        cancel: threading.Event,
        deadline: float | None,
    ) -> str:
        record, path = _resolve_record(session, arguments)
        query = _required_search_text(arguments, "pattern")
        case_insensitive = _optional_bool(arguments, "case_insensitive")
        limit = _optional_int(
            arguments,
            "limit",
            default=50,
            minimum=1,
            maximum=_MAX_SEARCH_RESULTS,
        )
        kind = _effective_kind(record, path)
        if kind in {"image", "video", "audio", "document"}:
            raise ValueError(
                f"Attachment type '{kind}' is not locally searchable as text"
            )
        results: list[str] = []
        notes: list[str] = []
        if kind == "directory":
            scan = _DirectoryScan()
            searched = 0
            for source, _resolved, size, is_directory in _walk_directory(
                path,
                path,
                None,
                scan,
                cancel,
                deadline,
            ):
                if is_directory or size > _MAX_SEARCH_FILE_BYTES:
                    continue
                if searched >= _MAX_SEARCH_FILES:
                    break
                searched += 1
                # 单个文件不可读/非文本/超限时跳过继续; 取消与超时
                # 不是 ValueError, 会正常中止整个搜索。
                try:
                    with _directory_child_stream(
                        path,
                        source,
                        _MAX_SEARCH_FILE_BYTES,
                        cancel,
                        deadline,
                    ) as stream, _text_over(stream) as text:
                        _search_lines(
                            source,
                            text,
                            query,
                            case_insensitive,
                            results,
                            limit,
                            cancel,
                            deadline,
                        )
                except (OSError, UnicodeError, ValueError):
                    continue
                if len(results) >= limit:
                    break
            if scan.truncated and len(results) < limit:
                notes.append(
                    "[Directory scan stopped early; results may be incomplete.]"
                )
        elif kind == "archive":
            _require_inspectable_archive(path)
            _validate_archive_source_size(record)
            with _record_stream(
                record,
                _MAX_ARCHIVE_SOURCE_BYTES,
                cancel,
                deadline,
            ) as stream:
                for source, text in _iter_archive_text(
                    path,
                    stream,
                    cancel,
                    deadline,
                ):
                    _search_lines(
                        source,
                        io.StringIO(text),
                        query,
                        case_insensitive,
                        results,
                        limit,
                        cancel,
                        deadline,
                    )
                    if len(results) >= limit:
                        break
        else:
            with _record_stream(
                record,
                _MAX_TEXT_SOURCE_BYTES,
                cancel,
                deadline,
            ) as stream, _text_over(stream) as text:
                _search_lines(
                    record.name,
                    text,
                    query,
                    case_insensitive,
                    results,
                    limit,
                    cancel,
                    deadline,
                )
        if not results:
            return "\n".join(["No matches found.", *notes])
        output = "\n".join([*results, *notes])
        if len(output) > _MAX_OUTPUT_CHARS:
            output = output[:_MAX_OUTPUT_CHARS] + "\n...[output truncated]"
        return output

    @staticmethod
    def _list(
        session: Session,
        arguments: dict,
        cancel: threading.Event,
        deadline: float | None,
    ) -> str:
        record, path = _resolve_record(session, arguments)
        kind = _effective_kind(record, path)
        relative_path = _optional_string(arguments, "path")
        depth = _optional_int(
            arguments,
            "depth",
            default=2,
            minimum=1,
            maximum=_MAX_DIRECTORY_DEPTH,
        )
        offset = _optional_int(
            arguments,
            "offset",
            default=0,
            minimum=0,
            maximum=2_147_483_647,
        )
        limit = _optional_int(
            arguments,
            "limit",
            default=100,
            minimum=1,
            maximum=_MAX_LIST_RESULTS,
        )
        scan_truncated = False
        if kind == "directory":
            entries, scan_truncated = _list_directory(
                path,
                relative_path,
                depth,
                cancel,
                deadline,
            )
        elif kind == "archive":
            _require_inspectable_archive(path)
            _validate_archive_source_size(record)
            if relative_path:
                raise ValueError(
                    "Parameter 'path' is only supported for directory attachments"
                )
            with _record_stream(
                record,
                _MAX_ARCHIVE_SOURCE_BYTES,
                cancel,
                deadline,
            ) as stream:
                entries = _archive_entries(
                    path,
                    stream,
                    cancel,
                    deadline,
                )
        else:
            raise ValueError("Attachment is neither a directory nor an archive")
        return _format_entries(entries, offset, limit, scan_truncated=scan_truncated)


__all__ = ["ATTACHMENT_TOOL_NAMES", "AttachmentTools"]
