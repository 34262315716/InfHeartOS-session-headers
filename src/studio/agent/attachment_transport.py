"""附件传输: 会话里的本地图片/文件如何交给模型。

会话只持久化本地路径。每个回合开始时 agent loop 按目标模型选一个传输器:

- ``base64``: 内联 data URL, 任何 OpenAI 兼容网关都接受 (默认)。
- ``url``: 先上传到账号 OSS, 再把公网 URL 交给模型。工具循环的每一轮都会重发
  全部历史附件, URL 让请求体保持很小, 字节由后端自行拉取。

上传结果按区域账号归属和内容哈希缓存在会话上 (``Session.remote_media``), 因此中途切换模型
只需为历史附件补传一次; 某个附件上传失败时回退到内联传输, 不让整轮失败。
官方渠道例外: 后端拒绝内联 data URL, 上传失败就是本轮的错误, 不做静默降级。
本模块不依赖 bpy; 真正的上传器由 Blender 侧注入 (见 official_attachment_uploader)。
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Protocol, runtime_checkable

from .config import IMAGE_TRANSPORT_URL, OFFICIAL_PROVIDER_NAME, ModelOption
from .llm.openai_client import (
    AttachmentMaterializer,
    AttachmentUnavailableError,
    InlineAttachmentMaterializer,
    LLMError,
)
from ..core.media_normalize import prepare_vision_image
from .messages import is_reference_image

# pre-upload 单次可申请的资源数上限 (typeCode=5)。
MAX_UPLOAD_BATCH = 16


class AttachmentUploadError(LLMError):
    """一批附件未能上传到远端存储; 调用方回退到内联传输。"""


class AttachmentUploader(Protocol):
    """把一批本地文件上传到公网可读位置, 返回与输入等长、同序的 URL 列表。

    整批失败时抛 ``AttachmentUploadError``; 不允许静默返回更短的列表。
    """

    def upload(self, paths: Sequence[Path]) -> list[str]:
        """上传并返回公网 URL。"""


@runtime_checkable
class FreezableAttachmentUploader(Protocol):
    def freeze(self) -> AttachmentUploader:
        """Capture account ownership before dispatching the accepted request."""


@runtime_checkable
class ScopedAttachmentUploader(Protocol):
    @property
    def cache_namespace(self) -> str:
        """Non-secret deployment and account identity for uploaded URLs."""


class RemoteMediaCache(Protocol):
    """内容哈希 -> 公网 URL 的持久缓存, 由 Session 实现。"""

    def remote_media_url(self, digest: str) -> str:
        """已上传则返回 URL, 否则返回空串。"""

    def remember_remote_media(self, digest: str, url: str, path: str) -> None:
        """记录一次成功上传。"""


class InlineAttachmentTransport(InlineAttachmentMaterializer):
    """base64 data URL 传输 (默认); 与 llm 层的内联物化器行为一致。"""


class RemoteAttachmentTransport:
    """上传到远端存储并返回公网 URL; 未命中/失败时回退到内联传输。

    ``prepare`` 会把本次请求涉及、且缓存未命中的附件按批上传 (图片与文件分批,
    避免一个被拒的文件类型拖垮同批图片)。同一传输器实例内失败过的内容不再
    重试: 传输器按回合构造, 一个回合里多轮请求共享同一份失败记忆。
    """

    def __init__(
        self,
        uploader: AttachmentUploader,
        cache: RemoteMediaCache,
        *,
        fallback: InlineAttachmentMaterializer | None = None,
        max_batch: int = MAX_UPLOAD_BATCH,
        cache_namespace: str | None = None,
    ) -> None:
        self._uploader = uploader
        self._cache = cache
        self._cache_namespace = (cache_namespace if cache_namespace is not None else
                                 uploader.cache_namespace if isinstance(uploader, ScopedAttachmentUploader) else "")
        self._fallback = fallback
        self._max_batch = max(1, int(max_batch))
        self._failed_digests: set[str] = set()

    # ------------------------------------------------------------------
    def prepare(self, paths: Sequence[str]) -> None:
        images: list[tuple[str, Path, str]] = []
        files: list[tuple[str, Path, str]] = []
        seen: set[str] = set()
        for raw_path in paths:
            try:
                source = _upload_source(raw_path)
            except (AttachmentUnavailableError, LLMError):
                continue  # 物化时按缺失/回退处理
            digest = self._cache_key(source)
            if (
                digest in seen
                or digest in self._failed_digests
                or self._cache.remote_media_url(digest)
            ):
                continue
            seen.add(digest)
            bucket = images if is_reference_image(raw_path) else files
            bucket.append((digest, source, raw_path))
        for group in (images, files):
            for start in range(0, len(group), self._max_batch):
                self._upload_batch(group[start : start + self._max_batch])

    def _upload_batch(self, batch: list[tuple[str, Path, str]]) -> None:
        if not batch:
            return
        try:
            urls = self._uploader.upload([source for _digest, source, _path in batch])
        except AttachmentUploadError:
            self._failed_digests.update(digest for digest, _source, _path in batch)
            return
        if len(urls) != len(batch):
            self._failed_digests.update(digest for digest, _source, _path in batch)
            return
        for (digest, _source, raw_path), url in zip(batch, urls):
            if url:
                self._cache.remember_remote_media(digest, url, raw_path)
            else:
                self._failed_digests.add(digest)

    # ------------------------------------------------------------------
    def image_ref(self, path: str) -> str:
        url = self._remote_url(path)
        if url:
            return url
        if self._fallback is None:
            raise AttachmentUploadError(f"Attachment upload failed: {Path(path).name}")
        return self._fallback.image_ref(path)

    def file_ref(self, path: str) -> tuple[str, str]:
        url = self._remote_url(path)
        if url:
            return Path(path).name, url
        if self._fallback is None:
            raise AttachmentUploadError(f"Attachment upload failed: {Path(path).name}")
        return self._fallback.file_ref(path)

    def _remote_url(self, path: str) -> str:
        source = _upload_source(path)  # 缺失文件在此抛 AttachmentUnavailableError
        return self._cache.remote_media_url(self._cache_key(source))

    def _cache_key(self, source: Path) -> str:
        digest = _file_digest(source)
        return hashlib.sha256(f"{self._cache_namespace}\0{digest}".encode()).hexdigest() if self._cache_namespace else digest


# ----------------------------------------------------------------------
def _upload_source(raw_path: str) -> Path:
    """实际上传的文件: 图片先归一化并压到视觉派生尺寸, 其余原样。"""
    path = Path(raw_path).expanduser()
    if not path.is_file():
        raise AttachmentUnavailableError(f"Reference file is unavailable: {path}")
    if not is_reference_image(path):
        return path
    normalized = prepare_vision_image(path)
    if not normalized.success or normalized.path is None:
        raise LLMError(normalized.error or f"Unable to normalize image: {path}")
    return normalized.path


def _file_digest(path: Path) -> str:
    stat = path.stat()
    return _cached_file_digest(str(path), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=256)
def _cached_file_digest(path: str, mtime_ns: int, size: int) -> str:
    del mtime_ns, size
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


# ----------------------------------------------------------------------
_DEFAULT_UPLOADER: AttachmentUploader | None = None


def set_default_attachment_uploader(uploader: AttachmentUploader | None) -> None:
    """注入进程级默认上传器 (Blender 侧在官方 provider 安装时调用)。"""
    global _DEFAULT_UPLOADER
    _DEFAULT_UPLOADER = uploader


def default_attachment_uploader() -> AttachmentUploader | None:
    return _DEFAULT_UPLOADER


class _NoUploader:
    """Stands in when no uploader is registered: every batch fails, nothing is inlined."""

    cache_namespace = "unavailable"

    def upload(self, paths: Sequence[Path]) -> list[str]:
        raise AttachmentUploadError("No attachment uploader is available for the official service")


def freeze_attachment_uploader(uploader: AttachmentUploader | None = None) -> AttachmentUploader:
    """Freeze the default upload account at turn acceptance, including signed-out state."""
    active = uploader if uploader is not None else _DEFAULT_UPLOADER
    if active is None:
        return _NoUploader()
    return active.freeze() if isinstance(active, FreezableAttachmentUploader) else active


def build_attachment_transport(
    model: ModelOption,
    cache: RemoteMediaCache,
    *,
    uploader: AttachmentUploader | None = None,
) -> AttachmentMaterializer:
    """按模型的传输方式构造传输器。

    用户 provider 要求 URL 但没有上传器、或上传失败时退回内联; 官方 provider
    的后端拒绝内联 data URL, 因此既不回退也不在缺少上传器时内联, 而是让
    物化阶段抛出可读的上传错误。
    """
    inline = InlineAttachmentTransport()
    if model.image_transport != IMAGE_TRANSPORT_URL:
        return inline
    active = uploader if uploader is not None else model.attachment_uploader
    if active is None:
        active = _DEFAULT_UPLOADER
    active = freeze_attachment_uploader(active) if active is not None else None
    namespace = active.cache_namespace if isinstance(active, ScopedAttachmentUploader) else ""
    if model.provider == OFFICIAL_PROVIDER_NAME:
        return RemoteAttachmentTransport(active if active is not None else _NoUploader(), cache,
                                         cache_namespace=namespace or "unavailable")
    if active is None:
        return inline
    return RemoteAttachmentTransport(active, cache, fallback=inline, cache_namespace=namespace)


__all__ = [
    "MAX_UPLOAD_BATCH",
    "AttachmentUploadError",
    "AttachmentUploader",
    "InlineAttachmentTransport",
    "RemoteAttachmentTransport",
    "RemoteMediaCache",
    "build_attachment_transport",
    "default_attachment_uploader",
    "freeze_attachment_uploader",
    "set_default_attachment_uploader",
]
