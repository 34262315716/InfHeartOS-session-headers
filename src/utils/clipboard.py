"""Cross-platform clipboard reader.

The system clipboard can expose the same copied item through many formats at
once: image bytes, file URLs, plain URLs, HTML, text, and platform private
formats. This module normalizes the common formats needed by the add-on.
"""
from __future__ import annotations

import ctypes
import argparse
import os
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import unquote, urlparse


MIME_IMAGE_PNG = "image/png"
MIME_IMAGE_BMP = "image/bmp"
MIME_IMAGE_GIF = "image/gif"
MIME_IMAGE_JPEG = "image/jpeg"
MIME_IMAGE_TIFF = "image/tiff"
MIME_TEXT_PLAIN = "text/plain"
MIME_TEXT_URI_LIST = "text/uri-list"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".tga", ".webp", ".exr", ".hdr"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".wmv", ".flv", ".mpeg", ".mpg"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".aiff", ".aif", ".wma"}
IMAGE_MIME_EXTENSIONS = {
    MIME_IMAGE_PNG: ".png",
    MIME_IMAGE_JPEG: ".jpg",
    "image/jpg": ".jpg",
    MIME_IMAGE_BMP: ".bmp",
    MIME_IMAGE_TIFF: ".tiff",
    MIME_IMAGE_GIF: ".gif",
    "image/webp": ".webp",
}
MACOS_IMAGE_FLAVOR_MIME = {
    "public.png": MIME_IMAGE_PNG,
    "public.tiff": MIME_IMAGE_TIFF,
    "public.jpeg": MIME_IMAGE_JPEG,
    "com.compuserve.gif": MIME_IMAGE_GIF,
    "com.microsoft.bmp": MIME_IMAGE_BMP,
}
IMAGE_MIME_PRIORITY = {
    MIME_IMAGE_PNG: 0,
    MIME_IMAGE_JPEG: 1,
    MIME_IMAGE_TIFF: 2,
    MIME_IMAGE_BMP: 3,
    MIME_IMAGE_GIF: 4,
}
MACOS_TEXT_FLAVORS = {"public.utf8-plain-text", "public.text", "NSStringPboardType"}
MACOS_HTML_FLAVORS = {"public.html", "text/html"}
MACOS_URL_FLAVORS = {"public.file-url", "public.url"}
MACOS_IMAGE_MIME_FLAVOR = {mime: flavor for flavor, mime in MACOS_IMAGE_FLAVOR_MIME.items()}


@dataclass(slots=True)
class ClipboardContent:
    """Normalized clipboard payload.

    ``kind`` is the preferred payload type selected from the available data.
    Other fields may still be populated when the clipboard offers multiple
    formats for the same item.
    """

    kind: str = "unknown"
    image_bytes: bytes | None = None
    image_mime: str | None = None
    file_paths: list[str] = field(default_factory=list)
    url: str | None = None
    text: str | None = None
    html: str | None = None
    source_url: str | None = None
    mime_types: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def has_image(self) -> bool:
        return bool(self.image_bytes or self.image_file_paths)

    @property
    def has_video(self) -> bool:
        return bool(self.video_file_paths)

    @property
    def has_audio(self) -> bool:
        return bool(self.audio_file_paths)

    @property
    def image_file_paths(self) -> list[str]:
        return [p for p in self.file_paths if is_image_path(p)]

    @property
    def video_file_paths(self) -> list[str]:
        return [p for p in self.file_paths if is_video_path(p)]

    @property
    def audio_file_paths(self) -> list[str]:
        return [p for p in self.file_paths if is_audio_path(p)]


def read_clipboard() -> ClipboardContent:
    """Read the current clipboard and return a normalized payload."""

    try:
        if sys.platform == "darwin":
            content = _read_macos_clipboard()
        elif sys.platform.startswith("win"):
            content = _read_windows_clipboard()
        elif sys.platform.startswith("linux"):
            content = _read_linux_clipboard()
        else:
            content = ClipboardContent(metadata={"unsupported_platform": sys.platform})
    except Exception as exc:
        content = ClipboardContent(metadata={"error": f"{type(exc).__name__}: {exc}"})

    _finalize_content(content)
    return content


def save_clipboard_image(content: ClipboardContent, output_dir: str | os.PathLike[str], prefix: str = "clipboard") -> str | None:
    """Return an image file path from clipboard content, writing bytes if needed."""

    if content.image_file_paths:
        return content.image_file_paths[0]
    if not content.image_bytes:
        return None

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    ext = IMAGE_MIME_EXTENSIONS.get((content.image_mime or "").lower(), ".bin")
    ts = time.strftime("%Y%m%d_%H%M%S")
    path = Path(output_dir) / f"{prefix}_{ts}{ext}"
    path.write_bytes(content.image_bytes)
    return str(path)


def write_clipboard_files(
    file_paths: Sequence[str | os.PathLike[str]],
    *,
    image_bytes: bytes | None = None,
    image_mime: str | None = None,
) -> tuple[bool, str]:
    """Write file references to the system clipboard (like copying in Finder/Explorer).

    Pasting into chat apps or file managers attaches the files. When the single
    file is an image, its bytes are additionally offered as image data so that
    bitmap-only paste targets also work. Returns ``(ok, error_message)``.
    """

    paths: list[str] = []
    for file_path in file_paths:
        path = Path(file_path).expanduser()
        if not path.is_file():
            return False, f"File not found: {file_path}"
        paths.append(str(path.resolve()))
    if not paths:
        return False, "No files to copy"

    if image_bytes is None and len(paths) == 1:
        image_bytes, image_mime = _read_image_bytes_for_clipboard(paths[0])

    try:
        if sys.platform == "darwin":
            return _write_macos_clipboard_files(paths, image_bytes, image_mime)
        if sys.platform.startswith("win"):
            return _write_windows_clipboard_files(paths, image_bytes, image_mime)
        if sys.platform.startswith("linux"):
            return _write_linux_clipboard_files(paths)
        return False, f"Unsupported platform: {sys.platform}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _read_image_bytes_for_clipboard(path: str) -> tuple[bytes | None, str | None]:
    """Return (bytes, mime) for image formats the clipboard can expose natively."""

    suffix_mime = {
        ".png": MIME_IMAGE_PNG,
        ".jpg": MIME_IMAGE_JPEG,
        ".jpeg": MIME_IMAGE_JPEG,
        ".gif": MIME_IMAGE_GIF,
        ".bmp": MIME_IMAGE_BMP,
        ".tif": MIME_IMAGE_TIFF,
        ".tiff": MIME_IMAGE_TIFF,
    }
    mime = suffix_mime.get(Path(path).suffix.lower())
    if not mime:
        return None, None
    try:
        return Path(path).read_bytes(), mime
    except Exception:
        return None, None


def is_image_path(path: str | os.PathLike[str]) -> bool:
    return Path(str(path)).suffix.lower() in IMAGE_EXTENSIONS and Path(str(path)).is_file()


def is_video_path(path: str | os.PathLike[str]) -> bool:
    return Path(str(path)).suffix.lower() in VIDEO_EXTENSIONS and Path(str(path)).is_file()


def is_audio_path(path: str | os.PathLike[str]) -> bool:
    return Path(str(path)).suffix.lower() in AUDIO_EXTENSIONS and Path(str(path)).is_file()


def _finalize_content(content: ClipboardContent) -> None:
    content.file_paths = _dedupe([p for p in content.file_paths if p])
    content.mime_types = _dedupe(content.mime_types)
    if content.html and not content.source_url:
        content.source_url = _extract_source_url(content.html)
    if not content.url and content.text:
        content.url = _text_to_url(content.text)

    if content.image_bytes:
        content.kind = "image"
    elif content.video_file_paths:
        content.kind = "video"
    elif content.audio_file_paths:
        content.kind = "audio"
    elif content.image_file_paths:
        content.kind = "image"
    elif content.file_paths:
        content.kind = "file"
    elif content.url:
        content.kind = "url"
    elif content.text:
        content.kind = "text"
    else:
        content.kind = "unknown"


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def _text_to_url(text: str) -> str | None:
    value = text.strip()
    parsed = urlparse(value)
    if (parsed.scheme in {"http", "https"} and parsed.netloc) or parsed.scheme == "file":
        return value
    return None


def _uri_to_path(uri: str) -> str | None:
    parsed = urlparse(uri.strip())
    if parsed.scheme != "file":
        return None
    return unquote(parsed.path)


class _ImageSourceParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.source_url: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.source_url or tag.lower() != "img":
            return
        for key, value in attrs:
            if key.lower() == "src" and value:
                self.source_url = value
                return


def _extract_source_url(html: str) -> str | None:
    for line in html.splitlines():
        if line.lower().startswith("sourceurl:"):
            return line.split(":", 1)[1].strip() or None

    parser = _ImageSourceParser()
    try:
        parser.feed(html)
    except Exception:
        return None
    return parser.source_url


def _write_macos_clipboard_files(paths: list[str], image_bytes: bytes | None, image_mime: str | None) -> tuple[bool, str]:
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    app = ctypes.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
    _configure_macos_pasteboard_api(cf, app)
    _configure_macos_pasteboard_write_api(cf, app)

    name = _cf_string(cf, "com.apple.pasteboard.clipboard")
    pasteboard = ctypes.c_void_p()
    try:
        status = app.PasteboardCreate(name, ctypes.byref(pasteboard))
        if status != 0 or not pasteboard.value:
            return False, f"PasteboardCreate failed: {status}"
        app.PasteboardSynchronize(pasteboard)
        status = app.PasteboardClear(pasteboard)
        if status != 0:
            return False, f"PasteboardClear failed: {status}"

        # Item ids are arbitrary app-chosen values; one item per file.
        for index, path in enumerate(paths, start=1):
            url = Path(path).as_uri().encode("utf-8")
            ok, error = _macos_put_flavor(cf, app, pasteboard, index, "public.file-url", url)
            if not ok:
                return False, error

        if image_bytes:
            flavor = MACOS_IMAGE_MIME_FLAVOR.get((image_mime or "").lower())
            if flavor:
                # Attach the bitmap to the first item so bitmap-only targets can paste too.
                _macos_put_flavor(cf, app, pasteboard, 1, flavor, image_bytes)
        return True, ""
    finally:
        if pasteboard.value:
            cf.CFRelease(pasteboard)
        if name:
            cf.CFRelease(name)


def _configure_macos_pasteboard_write_api(cf: Any, app: Any) -> None:
    cf.CFDataCreate.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long]
    cf.CFDataCreate.restype = ctypes.c_void_p
    app.PasteboardClear.argtypes = [ctypes.c_void_p]
    app.PasteboardClear.restype = ctypes.c_int32
    app.PasteboardSynchronize.argtypes = [ctypes.c_void_p]
    app.PasteboardSynchronize.restype = ctypes.c_uint32
    app.PasteboardPutItemFlavor.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    app.PasteboardPutItemFlavor.restype = ctypes.c_int32


def _macos_put_flavor(cf: Any, app: Any, pasteboard: ctypes.c_void_p, item_id: int, flavor: str, data: bytes) -> tuple[bool, str]:
    flavor_ref = _cf_string(cf, flavor)
    data_ref = cf.CFDataCreate(None, data, len(data))
    try:
        if not data_ref:
            return False, "CFDataCreate failed"
        status = app.PasteboardPutItemFlavor(pasteboard, ctypes.c_void_p(item_id), flavor_ref, data_ref, 0)
        if status != 0:
            return False, f"PasteboardPutItemFlavor({flavor}) failed: {status}"
        return True, ""
    finally:
        if data_ref:
            cf.CFRelease(data_ref)
        if flavor_ref:
            cf.CFRelease(flavor_ref)


def _write_windows_clipboard_files(paths: list[str], image_bytes: bytes | None, image_mime: str | None) -> tuple[bool, str]:
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    shell32 = ctypes.windll.shell32
    _configure_windows_api(user32, kernel32, shell32)
    _configure_windows_write_api(user32, kernel32)

    opened = False
    for _ in range(10):  # 剪贴板可能被其他进程短暂占用
        if user32.OpenClipboard(None):
            opened = True
            break
        time.sleep(0.03)
    if not opened:
        return False, "OpenClipboard failed (clipboard busy)"

    try:
        if not user32.EmptyClipboard():
            return False, "EmptyClipboard failed"

        # DROPFILES { pFiles=20, pt=(0,0), fNC=0, fWide=1 } + UTF-16 双空结尾路径表
        file_list = "".join(p.replace("/", "\\") + "\0" for p in paths) + "\0"
        drop_data = struct.pack("<IllII", 20, 0, 0, 0, 1) + file_list.encode("utf-16-le")
        if not _windows_set_clipboard_bytes(user32, kernel32, 15, drop_data):  # CF_HDROP
            return False, "SetClipboardData CF_HDROP failed"

        # 显式声明"复制"语义, 防止接收方按"移动"处理而删除源文件
        effect_format = user32.RegisterClipboardFormatW("Preferred DropEffect")
        if effect_format:
            _windows_set_clipboard_bytes(user32, kernel32, effect_format, struct.pack("<I", 1))  # DROPEFFECT_COPY

        if image_bytes:
            mime = (image_mime or "").lower()
            if mime == MIME_IMAGE_PNG:
                png_format = user32.RegisterClipboardFormatW("PNG")
                if png_format:
                    _windows_set_clipboard_bytes(user32, kernel32, png_format, image_bytes)
            elif mime == MIME_IMAGE_BMP and len(image_bytes) > 14:
                _windows_set_clipboard_bytes(user32, kernel32, 8, image_bytes[14:])  # CF_DIB: 去掉 BMP 文件头
        return True, ""
    finally:
        user32.CloseClipboard()


def _configure_windows_write_api(user32: Any, kernel32: Any) -> None:
    user32.EmptyClipboard.restype = ctypes.c_bool
    user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
    user32.SetClipboardData.restype = ctypes.c_void_p
    kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
    kernel32.GlobalFree.restype = ctypes.c_void_p


def _windows_set_clipboard_bytes(user32: Any, kernel32: Any, fmt: int, data: bytes) -> bool:
    GMEM_MOVEABLE = 0x0002
    handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
    if not handle:
        return False
    ptr = kernel32.GlobalLock(handle)
    if not ptr:
        kernel32.GlobalFree(handle)
        return False
    try:
        ctypes.memmove(ptr, data, len(data))
    finally:
        kernel32.GlobalUnlock(handle)
    if not user32.SetClipboardData(fmt, handle):
        kernel32.GlobalFree(handle)
        return False
    return True  # 成功后句柄归系统所有, 不能释放


def _write_linux_clipboard_files(paths: list[str]) -> tuple[bool, str]:
    uri_list = "".join(Path(p).as_uri() + "\r\n" for p in paths).encode("utf-8")
    if _command_exists("wl-copy"):
        if _run_write(["wl-copy", "--type", MIME_TEXT_URI_LIST], uri_list):
            return True, ""
        return False, "wl-copy failed"
    if _command_exists("xclip"):
        if _run_write(["xclip", "-selection", "clipboard", "-t", MIME_TEXT_URI_LIST], uri_list):
            return True, ""
        return False, "xclip failed"
    return False, "No clipboard backend available (install wl-clipboard or xclip)"


def _run_write(args: list[str], data: bytes) -> bool:
    try:
        return subprocess.run(args, input=data, capture_output=True, check=False, timeout=5).returncode == 0
    except Exception:
        return False


def _read_macos_clipboard() -> ClipboardContent:
    try:
        return _read_macos_clipboard_via_ctypes()
    except Exception as exc:
        return ClipboardContent(metadata={"macos_ctypes_error": f"{type(exc).__name__}: {exc}"})


def _read_macos_clipboard_via_ctypes() -> ClipboardContent:
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    app = ctypes.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
    _configure_macos_pasteboard_api(cf, app)

    content = ClipboardContent()
    name = _cf_string(cf, "com.apple.pasteboard.clipboard")
    pasteboard = ctypes.c_void_p()
    try:
        status = app.PasteboardCreate(name, ctypes.byref(pasteboard))
        content.metadata["macos_pasteboard_status"] = status
        if status != 0 or not pasteboard.value:
            return content

        item_count = ctypes.c_uint32()
        status = app.PasteboardGetItemCount(pasteboard, ctypes.byref(item_count))
        content.metadata["macos_item_count_status"] = status
        content.metadata["macos_item_count"] = item_count.value
        if status != 0:
            return content

        for index in range(1, item_count.value + 1):
            _read_macos_pasteboard_item(cf, app, pasteboard, index, content)
    finally:
        if pasteboard.value:
            cf.CFRelease(pasteboard)
        if name:
            cf.CFRelease(name)

    return content


def _configure_macos_pasteboard_api(cf: Any, app: Any) -> None:
    cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    cf.CFStringCreateWithCString.restype = ctypes.c_void_p
    cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
    cf.CFStringGetCString.restype = ctypes.c_bool
    cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
    cf.CFArrayGetCount.restype = ctypes.c_long
    cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
    cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
    cf.CFDataGetLength.argtypes = [ctypes.c_void_p]
    cf.CFDataGetLength.restype = ctypes.c_long
    cf.CFDataGetBytePtr.argtypes = [ctypes.c_void_p]
    cf.CFDataGetBytePtr.restype = ctypes.POINTER(ctypes.c_ubyte)
    cf.CFRelease.argtypes = [ctypes.c_void_p]

    app.PasteboardCreate.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    app.PasteboardCreate.restype = ctypes.c_int32
    app.PasteboardGetItemCount.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    app.PasteboardGetItemCount.restype = ctypes.c_int32
    app.PasteboardGetItemIdentifier.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    app.PasteboardGetItemIdentifier.restype = ctypes.c_int32
    app.PasteboardCopyItemFlavors.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    app.PasteboardCopyItemFlavors.restype = ctypes.c_int32
    app.PasteboardCopyItemFlavorData.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    app.PasteboardCopyItemFlavorData.restype = ctypes.c_int32


def _read_macos_pasteboard_item(cf: Any, app: Any, pasteboard: ctypes.c_void_p, index: int, content: ClipboardContent) -> None:
    item_id = ctypes.c_void_p()
    if app.PasteboardGetItemIdentifier(pasteboard, index, ctypes.byref(item_id)) != 0:
        return

    flavors = ctypes.c_void_p()
    if app.PasteboardCopyItemFlavors(pasteboard, item_id, ctypes.byref(flavors)) != 0 or not flavors.value:
        return
    try:
        count = cf.CFArrayGetCount(flavors)
        for flavor_index in range(count):
            flavor_ref = cf.CFArrayGetValueAtIndex(flavors, flavor_index)
            flavor = _cf_string_to_str(cf, flavor_ref)
            if not flavor:
                continue
            content.mime_types.append(flavor)
            if not _should_read_macos_flavor(flavor):
                continue
            data = _macos_copy_flavor_data(cf, app, pasteboard, item_id, flavor)
            if data is not None:
                _apply_macos_flavor_data(content, flavor, data)
    finally:
        cf.CFRelease(flavors)


def _macos_copy_flavor_data(cf: Any, app: Any, pasteboard: ctypes.c_void_p, item_id: ctypes.c_void_p, flavor: str) -> bytes | None:
    flavor_ref = _cf_string(cf, flavor)
    data_ref = ctypes.c_void_p()
    try:
        status = app.PasteboardCopyItemFlavorData(pasteboard, item_id, flavor_ref, ctypes.byref(data_ref))
        if status != 0 or not data_ref.value:
            return None
        return _cf_data_to_bytes(cf, data_ref)
    finally:
        if data_ref.value:
            cf.CFRelease(data_ref)
        if flavor_ref:
            cf.CFRelease(flavor_ref)


def _apply_macos_flavor_data(content: ClipboardContent, flavor: str, data: bytes) -> None:
    if flavor in MACOS_URL_FLAVORS:
        _apply_macos_url_flavor(content, flavor, data)
    elif flavor in MACOS_TEXT_FLAVORS:
        _apply_macos_text_flavor(content, data)
    elif flavor in MACOS_HTML_FLAVORS:
        content.html = _decode_clipboard_text(data)
    elif flavor in MACOS_IMAGE_FLAVOR_MIME:
        _apply_image_bytes(content, data, MACOS_IMAGE_FLAVOR_MIME[flavor])
    elif "text--uri-list" in flavor or flavor == MIME_TEXT_URI_LIST:
        content.file_paths.extend(_paths_from_uri_list(_decode_clipboard_text(data)))


def _should_read_macos_flavor(flavor: str) -> bool:
    return (
        flavor in MACOS_URL_FLAVORS
        or flavor in MACOS_TEXT_FLAVORS
        or flavor in MACOS_HTML_FLAVORS
        or flavor in MACOS_IMAGE_FLAVOR_MIME
        or "text--uri-list" in flavor
        or flavor == MIME_TEXT_URI_LIST
    )


def _apply_image_bytes(content: ClipboardContent, data: bytes, mime: str) -> None:
    old_priority = IMAGE_MIME_PRIORITY.get(content.image_mime or "", 999)
    new_priority = IMAGE_MIME_PRIORITY.get(mime, 999)
    if content.image_bytes and old_priority <= new_priority:
        return
    content.image_bytes = data
    content.image_mime = mime


def _apply_macos_url_flavor(content: ClipboardContent, flavor: str, data: bytes) -> None:
    value = _decode_clipboard_text(data)
    if flavor == "public.file-url":
        path = _uri_to_path(value)
        if path:
            content.file_paths.append(path)
    elif not content.url:
        content.url = value


def _apply_macos_text_flavor(content: ClipboardContent, data: bytes) -> None:
    text = _decode_clipboard_text(data)
    if text and not content.text:
        content.text = text
    content.file_paths.extend(_paths_from_text(text))


def _cf_string(cf: Any, value: str) -> int:
    return cf.CFStringCreateWithCString(None, value.encode("utf-8"), 0x08000100)


def _cf_string_to_str(cf: Any, value: int) -> str:
    buffer = ctypes.create_string_buffer(4096)
    if cf.CFStringGetCString(value, buffer, len(buffer), 0x08000100):
        return buffer.value.decode("utf-8", errors="replace")
    return ""


def _cf_data_to_bytes(cf: Any, value: ctypes.c_void_p) -> bytes:
    length = cf.CFDataGetLength(value)
    ptr = cf.CFDataGetBytePtr(value)
    if length <= 0 or not ptr:
        return b""
    return bytes(ptr[:length])


def _decode_clipboard_text(data: bytes) -> str:
    return data.rstrip(b"\x00").decode("utf-8", errors="replace").strip()


def _read_windows_clipboard() -> ClipboardContent:
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    shell32 = ctypes.windll.shell32
    _configure_windows_api(user32, kernel32, shell32)

    content = ClipboardContent()
    if not user32.OpenClipboard(None):
        return content

    try:
        content.mime_types = _windows_clipboard_formats(user32)

        _read_windows_text(user32, kernel32, content)
        _read_windows_url(user32, kernel32, content)
        _read_windows_files(user32, shell32, content)
        _read_windows_html(user32, kernel32, content)
        _read_windows_image(user32, kernel32, content)
    finally:
        user32.CloseClipboard()

    return content


def _configure_windows_api(user32: Any, kernel32: Any, shell32: Any) -> None:
    user32.OpenClipboard.argtypes = [ctypes.c_void_p]
    user32.OpenClipboard.restype = ctypes.c_bool
    user32.CloseClipboard.restype = ctypes.c_bool
    user32.GetClipboardData.argtypes = [ctypes.c_uint]
    user32.GetClipboardData.restype = ctypes.c_void_p
    user32.EnumClipboardFormats.argtypes = [ctypes.c_uint]
    user32.EnumClipboardFormats.restype = ctypes.c_uint
    user32.GetClipboardFormatNameW.argtypes = [ctypes.c_uint, ctypes.c_wchar_p, ctypes.c_int]
    user32.GetClipboardFormatNameW.restype = ctypes.c_int
    user32.RegisterClipboardFormatW.argtypes = [ctypes.c_wchar_p]
    user32.RegisterClipboardFormatW.restype = ctypes.c_uint
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalUnlock.restype = ctypes.c_bool
    kernel32.GlobalSize.argtypes = [ctypes.c_void_p]
    kernel32.GlobalSize.restype = ctypes.c_size_t
    shell32.DragQueryFileW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_wchar_p, ctypes.c_uint]
    shell32.DragQueryFileW.restype = ctypes.c_uint


def _record_windows_error(content: ClipboardContent, key: str, exc: Exception) -> None:
    content.metadata[key] = f"{type(exc).__name__}: {exc}"


def _read_windows_text(user32: Any, kernel32: Any, content: ClipboardContent) -> None:
    try:
        text = _windows_read_text(user32, kernel32, 13)  # CF_UNICODETEXT
    except Exception as exc:
        _record_windows_error(content, "windows_text_error", exc)
        return
    if text:
        content.text = text


def _read_windows_url(user32: Any, kernel32: Any, content: ClipboardContent) -> None:
    try:
        for format_name in ("UniformResourceLocatorW", "UniformResourceLocator"):
            fmt = user32.RegisterClipboardFormatW(format_name)
            encoding = "utf-16-le" if format_name.endswith("W") else "mbcs"
            url = _windows_read_text(user32, kernel32, fmt, encoding=encoding)
            if url:
                content.url = url.strip()
                break
    except Exception as exc:
        _record_windows_error(content, "windows_url_error", exc)


def _read_windows_files(user32: Any, shell32: Any, content: ClipboardContent) -> None:
    try:
        content.file_paths.extend(_windows_read_hdrop(user32, shell32))
    except Exception as exc:
        _record_windows_error(content, "windows_hdrop_error", exc)


def _read_windows_html(user32: Any, kernel32: Any, content: ClipboardContent) -> None:
    try:
        html_format = user32.RegisterClipboardFormatW("HTML Format")
        html = _windows_read_bytes(user32, kernel32, html_format)
    except Exception as exc:
        _record_windows_error(content, "windows_html_error", exc)
        return
    if html:
        content.html = html.decode("utf-8", errors="replace")


def _read_windows_image(user32: Any, kernel32: Any, content: ClipboardContent) -> None:
    try:
        png_format = user32.RegisterClipboardFormatW("PNG")
        png = _windows_read_bytes(user32, kernel32, png_format)
        if png:
            _apply_image_bytes(content, png, MIME_IMAGE_PNG)
            return

        dib = _windows_read_bytes(user32, kernel32, 8)  # CF_DIB
        if not dib:
            dib = _windows_read_bytes(user32, kernel32, 17)  # CF_DIBV5
        if dib:
            # 截图工具 (Win+Shift+S、微信、QQ 等) 通常只提供 DIB; 下游附件只认
            # PNG/JPEG/WebP, 这里直接转 PNG, 不支持的位深才退回 BMP。
            png = _dib_to_png(dib)
            if png:
                _apply_image_bytes(content, png, MIME_IMAGE_PNG)
            else:
                _apply_image_bytes(content, _dib_to_bmp(dib), MIME_IMAGE_BMP)
    except Exception as exc:
        _record_windows_error(content, "windows_image_error", exc)


def _windows_clipboard_formats(user32: Any) -> list[str]:
    names: list[str] = []
    fmt = 0
    buffer = ctypes.create_unicode_buffer(256)
    known = {
        1: "CF_TEXT",
        2: "CF_BITMAP",
        8: "CF_DIB",
        13: "CF_UNICODETEXT",
        15: "CF_HDROP",
        17: "CF_DIBV5",
    }
    while True:
        fmt = user32.EnumClipboardFormats(fmt)
        if not fmt:
            break
        if fmt in known:
            names.append(known[fmt])
        elif user32.GetClipboardFormatNameW(fmt, buffer, len(buffer)):
            names.append(buffer.value)
        else:
            names.append(str(fmt))
    return names


def _windows_read_bytes(user32: Any, kernel32: Any, fmt: int) -> bytes | None:
    handle = user32.GetClipboardData(fmt)
    if not handle:
        return None
    size = kernel32.GlobalSize(handle)
    ptr = kernel32.GlobalLock(handle)
    if not ptr:
        return None
    try:
        return ctypes.string_at(ptr, size)
    finally:
        kernel32.GlobalUnlock(handle)


def _windows_read_text(user32: Any, kernel32: Any, fmt: int, encoding: str | None = None) -> str | None:
    data = _windows_read_bytes(user32, kernel32, fmt)
    if not data:
        return None
    encoding = encoding or ("utf-16-le" if fmt == 13 else "mbcs")
    return data.decode(encoding, errors="ignore").rstrip("\x00")


def _windows_read_hdrop(user32: Any, shell32: Any) -> list[str]:
    handle = user32.GetClipboardData(15)  # CF_HDROP
    if not handle:
        return []

    count = shell32.DragQueryFileW(handle, 0xFFFFFFFF, None, 0)
    paths: list[str] = []
    for i in range(count):
        length = shell32.DragQueryFileW(handle, i, None, 0)
        buffer = ctypes.create_unicode_buffer(length + 1)
        shell32.DragQueryFileW(handle, i, buffer, length + 1)
        paths.append(buffer.value)
    return paths


def _dib_to_png(dib: bytes) -> bytes | None:
    """把 24/32 位未压缩 (BI_RGB / BI_BITFIELDS) DIB 编码为 RGB PNG; 其他格式返回 None。"""
    import zlib

    if len(dib) < 40:
        return None
    header_size, width, height = struct.unpack_from("<Iii", dib, 0)
    bit_count = struct.unpack_from("<H", dib, 14)[0]
    compression = struct.unpack_from("<I", dib, 16)[0]
    if bit_count not in {24, 32} or compression not in {0, 3} or width <= 0 or height == 0:
        return None
    mask_size = 12 if header_size == 40 and compression == 3 else 0
    colors_used = struct.unpack_from("<I", dib, 32)[0]
    offset = header_size + mask_size + colors_used * 4
    bpp = bit_count // 8
    stride = (width * bpp + 3) & ~3
    rows = abs(height)
    if len(dib) < offset + stride * rows:
        return None
    if compression == 3:
        masks = struct.unpack_from("<III", dib, 40)
        if masks != (0x00FF0000, 0x0000FF00, 0x000000FF):
            return None

    raw = bytearray((width * 3 + 1) * rows)
    row_out = width * 3
    for out_row in range(rows):
        src_row = rows - 1 - out_row if height > 0 else out_row
        start = offset + src_row * stride
        src = dib[start:start + width * bpp]
        dst = bytearray(row_out)
        dst[0::3] = src[2::bpp]
        dst[1::3] = src[1::bpp]
        dst[2::3] = src[0::bpp]
        base = out_row * (row_out + 1)
        raw[base + 1:base + 1 + row_out] = dst

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, rows, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b""))


def _dib_to_bmp(dib: bytes) -> bytes:
    if len(dib) < 40:
        return dib
    header_size = struct.unpack_from("<I", dib, 0)[0]
    bit_count = struct.unpack_from("<H", dib, 14)[0] if len(dib) >= 16 else 0
    compression = struct.unpack_from("<I", dib, 16)[0] if len(dib) >= 20 else 0
    colors_used = struct.unpack_from("<I", dib, 32)[0] if len(dib) >= 36 else 0

    palette_entries = colors_used or ((1 << bit_count) if 0 < bit_count <= 8 else 0)
    mask_size = 12 if header_size == 40 and compression == 3 and bit_count in {16, 32} else 0
    pixel_offset = 14 + header_size + palette_entries * 4 + mask_size
    file_size = 14 + len(dib)
    bmp_header = b"BM" + struct.pack("<IHHI", file_size, 0, 0, pixel_offset)
    return bmp_header + dib


def _read_linux_clipboard() -> ClipboardContent:
    content = ClipboardContent()
    if _command_exists("wl-paste"):
        content.mime_types = _run_text(["wl-paste", "--list-types"]).splitlines()
        _read_linux_targets(content, lambda mime: _run_bytes(["wl-paste", "--no-newline", "--type", mime]))
        return content

    if _command_exists("xclip"):
        targets = _run_text(["xclip", "-selection", "clipboard", "-o", "-t", "TARGETS"])
        content.mime_types = [t.strip() for t in targets.splitlines() if t.strip()]
        _read_linux_targets(content, lambda mime: _run_bytes(["xclip", "-selection", "clipboard", "-o", "-t", mime]))
        return content

    if _command_exists("xsel"):
        text = _run_text(["xsel", "--clipboard", "--output"])
        content.text = text
        content.mime_types = [MIME_TEXT_PLAIN] if text else []
        return content

    return ClipboardContent(metadata={"linux_clipboard_backend": "unavailable"})


def _read_linux_targets(content: ClipboardContent, read_type: Any) -> None:
    uri_list = _read_first_text_target(content, read_type, ("text/uri-list", "x-special/gnome-copied-files"))
    if uri_list:
        content.file_paths.extend(_paths_from_uri_list(uri_list))

    image_mime, image_bytes = _read_first_bytes_target(content, read_type, (MIME_IMAGE_PNG, MIME_IMAGE_TIFF, MIME_IMAGE_BMP, "image/jpeg", "image/webp"))
    if image_bytes:
        content.image_bytes = image_bytes
        content.image_mime = image_mime

    content.html = _read_first_text_target(content, read_type, ("text/html",)) or content.html
    content.text = _read_first_text_target(content, read_type, ("text/plain;charset=utf-8", "UTF8_STRING", MIME_TEXT_PLAIN)) or content.text


def _read_first_text_target(content: ClipboardContent, read_type: Any, targets: tuple[str, ...]) -> str | None:
    _, data = _read_first_bytes_target(content, read_type, targets)
    if not data:
        return None
    return data.decode("utf-8", errors="replace")


def _read_first_bytes_target(content: ClipboardContent, read_type: Any, targets: tuple[str, ...]) -> tuple[str | None, bytes | None]:
    for mime in targets:
        if mime not in content.mime_types:
            continue
        data = read_type(mime)
        if data:
            return mime, data
    return None, None


def _paths_from_uri_list(text: str) -> list[str]:
    paths: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.lower() == "copy":
            continue
        path = _uri_to_path(line)
        if path:
            paths.append(path)
    return paths


def _paths_from_text(text: str) -> list[str]:
    paths: list[str] = []
    for line in text.splitlines():
        value = line.strip()
        if not value:
            continue
        path = _uri_to_path(value) if value.startswith("file://") else value
        if path and Path(path).exists():
            paths.append(path)
    return paths


def _command_exists(name: str) -> bool:
    paths = os.environ.get("PATH", "").split(os.pathsep)
    return any((Path(path) / name).exists() for path in paths)


def _run_text(args: list[str]) -> str:
    try:
        return subprocess.run(args, capture_output=True, check=False, timeout=2, text=True).stdout
    except Exception:
        return ""


def _run_bytes(args: list[str]) -> bytes:
    try:
        return subprocess.run(args, capture_output=True, check=False, timeout=2).stdout
    except Exception:
        return b""


def _preview_text(value: str | None, limit: int = 300) -> str:
    if not value:
        return ""
    value = value.replace("\r", "\\r").replace("\n", "\\n")
    if len(value) <= limit:
        return value
    return value[:limit] + f"... <{len(value) - limit} more chars>"


def _print_file_paths(content: ClipboardContent) -> None:
    print(f"file_paths_count: {len(content.file_paths)}")
    for i, path in enumerate(content.file_paths, 1):
        marker = " image" if is_image_path(path) else ""
        marker = " video" if is_video_path(path) else marker
        marker = " audio" if is_audio_path(path) else marker
        print(f"file_path[{i}]{marker}: {path}")
    print(f"image_file_paths_count: {len(content.image_file_paths)}")
    print(f"video_file_paths_count: {len(content.video_file_paths)}")
    print(f"audio_file_paths_count: {len(content.audio_file_paths)}")


def _print_mime_types(content: ClipboardContent) -> None:
    print(f"mime_types_count: {len(content.mime_types)}")
    for i, mime in enumerate(content.mime_types, 1):
        print(f"mime_type[{i}]: {mime}")


def _print_metadata(content: ClipboardContent) -> None:
    if not content.metadata:
        return
    print("metadata:")
    for key, value in content.metadata.items():
        print(f"  {key}: {value}")


def _print_clipboard_report(content: ClipboardContent, save_image_dir: str | None = None) -> None:
    print("Clipboard Report")
    print("================")
    print(f"platform: {sys.platform}")
    print(f"kind: {content.kind}")
    print(f"has_image: {content.has_image}")
    print(f"has_video: {content.has_video}")
    print(f"has_audio: {content.has_audio}")
    print(f"image_mime: {content.image_mime or ''}")
    print(f"image_bytes: {len(content.image_bytes) if content.image_bytes else 0}")

    if content.image_bytes:
        print(f"image_bytes_head: {content.image_bytes[:32].hex()}")

    _print_file_paths(content)
    print(f"url: {content.url or ''}")
    print(f"source_url: {content.source_url or ''}")
    print(f"text_len: {len(content.text) if content.text else 0}")
    print(f"text_preview: {_preview_text(content.text)}")
    print(f"html_len: {len(content.html) if content.html else 0}")
    print(f"html_preview: {_preview_text(content.html)}")
    _print_mime_types(content)
    _print_metadata(content)

    if save_image_dir:
        saved = save_clipboard_image(content, save_image_dir)
        print(f"saved_image: {saved or ''}")


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print current clipboard diagnostic information.")
    parser.add_argument("--save-image", metavar="DIR", help="Save clipboard image bytes into DIR when available.")
    parser.add_argument("--copy-files", metavar="PATH", nargs="+", help="Write the given files to the clipboard as file references, then exit.")
    args = parser.parse_args(argv)

    if args.copy_files:
        ok, error = write_clipboard_files(args.copy_files)
        print(f"copy_files_ok: {ok}")
        if error:
            print(f"copy_files_error: {error}")
        return 0 if ok else 1

    content = read_clipboard()
    _print_clipboard_report(content, args.save_image)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
