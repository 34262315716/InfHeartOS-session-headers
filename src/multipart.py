"""File-last multipart bodies with known lengths and incremental file reads."""
from __future__ import annotations

from collections.abc import Mapping
import mimetypes
import os
from pathlib import Path
from types import TracebackType
from typing import BinaryIO

from urllib3.fields import RequestField


class MultipartFileStream:
    """Shared OSS body encoder; no credentials or transport behavior live here."""

    def __init__(self, file_path: str | Path, fields: Mapping[str, str], boundary: str, *,
                 content_type: str | None = None) -> None:
        path = Path(file_path)
        mime = content_type if content_type is not None else (
            mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        parts: list[bytes] = []
        for key, value in fields.items():
            item = RequestField(name=key, data=value)
            item.make_multipart()
            parts.append(f"--{boundary}\r\n".encode() + item.render_headers().encode("utf-8")
                         + value.encode("utf-8") + b"\r\n")
        file = RequestField(name="file", data=b"", filename=path.name)
        file.make_multipart(content_type=mime)
        parts.append(f"--{boundary}\r\n".encode() + file.render_headers().encode("utf-8"))
        self._prefix = b"".join(parts)
        self._suffix = f"\r\n--{boundary}--\r\n".encode()
        self._file: BinaryIO = path.open("rb")
        self._file_size = os.fstat(self._file.fileno()).st_size
        self._position = 0
        self._length = len(self._prefix) + self._file_size + len(self._suffix)
        self.content_type = f"multipart/form-data; boundary={boundary}"

    def __len__(self) -> int:
        return self._length

    def read(self, size: int = -1) -> bytes:
        if self._position >= self._length or size == 0:
            return b""
        remaining = self._length - self._position if size < 0 else size
        chunks: list[bytes] = []
        if self._position < len(self._prefix):
            end = min(len(self._prefix), self._position + remaining)
            chunk = self._prefix[self._position:end]
            chunks.append(chunk)
            self._position = end
            remaining -= len(chunk)
        file_end = len(self._prefix) + self._file_size
        if len(self._prefix) <= self._position < file_end and remaining:
            chunk = self._file.read(min(remaining, file_end - self._position))
            if not chunk:
                raise OSError("Unexpected end of file during multipart upload")
            chunks.append(chunk)
            self._position += len(chunk)
            remaining -= len(chunk)
        if file_end <= self._position < self._length and remaining:
            offset = self._position - file_end
            chunk = self._suffix[offset:offset + remaining]
            chunks.append(chunk)
            self._position += len(chunk)
        return b"".join(chunks)

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> MultipartFileStream:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 tb: TracebackType | None) -> None:
        self.close()
