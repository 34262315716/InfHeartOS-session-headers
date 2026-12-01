"""按文件内容判断"同一张图"。剪贴板截图每次都会落成带时间戳的新文件, 只比路径无法去重。"""
from __future__ import annotations

import hashlib
import os

_cache: dict[str, tuple[float, int, str]] = {}


def file_digest(path: str | os.PathLike[str]) -> str:
    """返回文件 sha256; 按 (mtime, size) 缓存, 读不到时返回空串。"""
    try:
        key = os.path.normcase(os.path.abspath(os.fspath(path)))
        stat = os.stat(key)
    except (OSError, TypeError, ValueError):
        return ""
    cached = _cache.get(key)
    if cached is not None and cached[0] == stat.st_mtime and cached[1] == stat.st_size:
        return cached[2]
    digest = hashlib.sha256()
    try:
        with open(key, "rb") as file:
            while chunk := file.read(1024 * 1024):
                digest.update(chunk)
    except OSError:
        return ""
    value = digest.hexdigest()
    _cache[key] = (stat.st_mtime, stat.st_size, value)
    return value


def same_file(a: str | os.PathLike[str], b: str | os.PathLike[str]) -> bool:
    """同一路径, 或内容完全相同 (先比大小再比哈希)。"""
    try:
        pa, pb = os.path.abspath(os.fspath(a)), os.path.abspath(os.fspath(b))
    except (TypeError, ValueError):
        return False
    if os.path.normcase(pa) == os.path.normcase(pb):
        return True
    try:
        if not (os.path.isfile(pa) and os.path.isfile(pb)) or os.path.getsize(pa) != os.path.getsize(pb):
            return False
    except OSError:
        return False
    da = file_digest(pa)
    return bool(da) and da == file_digest(pb)


def find_same_file(path, candidates):
    """在 candidates (可迭代 (key, path)) 中找与 path 相同的文件, 返回 key 或 None。"""
    for key, other in candidates:
        if other and same_file(path, other):
            return key
    return None
