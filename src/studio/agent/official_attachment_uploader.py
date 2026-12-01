"""把 Agent 附件上传到账号 OSS (pre-upload typeCode=5), 供 URL 传输使用。

与 ``official_account`` 同层: 这里才接触 Account 登录态与 Blender 侧的
``OssUploader``; ``attachment_transport`` 只认 ``AttachmentUploader`` 协议。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from ..account import Account
from ..providers.oss_uploader import OssUploader
from ...logger import logger
from .attachment_transport import AttachmentUploadError

if TYPE_CHECKING:
    from ..account.credential import Credential

# 对话附件 (图片/文件) 的 pre-upload 资源类型码。
ATTACHMENT_PRE_UPLOAD_TYPE_CODE = 5


class OfficialAttachmentUploader:
    """实现 ``AttachmentUploader``: 一次 upload-ticket + 逐文件 PUT, 返回公网 URL。"""

    def __init__(self, type_code: int = ATTACHMENT_PRE_UPLOAD_TYPE_CODE, *,
                 binding: tuple[str, str, Credential] | None = None) -> None:
        self._type_code = type_code
        self._binding = binding
        self._oss = OssUploader(type_code, log_tag="AgentAttachment")

    def freeze(self) -> OfficialAttachmentUploader:
        if self._binding is not None:
            return self
        return OfficialAttachmentUploader(self._type_code, binding=Account.get_instance().attachment_binding())

    def __deepcopy__(self, memo: dict) -> OfficialAttachmentUploader:
        # The accepted binding and credential are immutable; its signer remains shared.
        return self

    @property
    def cache_namespace(self) -> str:
        return self._binding[1] if self._binding is not None else "unavailable"


    def upload(self, paths: Sequence[Path]) -> list[str]:
        if not paths:
            return []
        if self._binding is None:
            raise AttachmentUploadError("Attachment ownership was not captured before dispatch")
        origin, _namespace, credential = self._binding
        if not credential:
            raise AttachmentUploadError("Not logged in; attachments stay inline")
        base_url = f"{origin.rstrip('/')}/v1"
        file_types = [OssUploader.guess_file_type(str(path)) for path in paths]
        try:
            data = self._oss.request_pre_upload(file_types, credential, base_url)
            upload_map = data.get("uploadMap") or {}
            bindings = self._oss.bind_upload_targets(upload_map, file_types)
            urls: list[str] = []
            for path, (key, object_key) in zip(paths, bindings):
                self._oss.upload_file(str(path), object_key, data)
                urls.append(self._oss.uploaded_url(data, key))
            return urls
        except Exception as exc:  # 网络/签名/后端拒绝: 统一回退到内联传输
            logger.warning(f"AgentAttachment upload failed, falling back to inline: {exc}")
            raise AttachmentUploadError(str(exc)) from exc


__all__ = ["ATTACHMENT_PRE_UPLOAD_TYPE_CODE", "OfficialAttachmentUploader"]
