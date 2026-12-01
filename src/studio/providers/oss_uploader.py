"""Resource upload-ticket requests and validated file-to-target bindings.

The historic class name remains for callers; storage uploads use the same
presigned PUT transport for Aliyun and AWS.
"""

import mimetypes
import re
from pathlib import Path
from typing import Callable, TYPE_CHECKING
from ...i18n import _T

from .parsers.utils import _check_response_account_mode
from .upload_ticket import JsonValue, SessionFactory, parse_uploads, put_file
from ...logger import logger
from ...network import get_session

if TYPE_CHECKING:
    from ..account.credential import Credential

# ``<prefix>-N`` (older backends) or ``N.<ext>`` (v6: ``0.jpg``).
_UPLOAD_KEY_INDEX = re.compile(r"(?:^|-)(\d+)(?:\.[^.]*)?$")
# Video generation numbers keys per media type: ``image-0`` is the first image,
# not the first file of the request. Positional keys use the request position.
_UPLOAD_TYPE_SCOPED_KEY = re.compile(r"^(image|video|audio)-(\d+)$")
_UPLOAD_POSITIONAL_KEY = re.compile(r"^(\d+)\.([^.]+)$")
_UPLOAD_PREFIXED_KEY = re.compile(r"^([A-Za-z][A-Za-z0-9_]*)-(\d+)$")
_UPLOAD_SINGLE_KEY = "file"

_UPLOAD_IMAGE_TYPES = frozenset({"png", "jpg", "jpeg", "webp"})
# The backend's per-typeCode contract: files per pre-upload and the accepted extensions.
_PRE_UPLOAD_LIMITS: dict[int, tuple[int, frozenset[str]]] = {
    1: (1, _UPLOAD_IMAGE_TYPES),
    2: (16, _UPLOAD_IMAGE_TYPES),
    3: (50, _UPLOAD_IMAGE_TYPES | {"mp4", "mp3", "wav"}),
    5: (16, _UPLOAD_IMAGE_TYPES | {"gif"}),
}
# File type -> media kind used by the backend's type-scoped upload keys. Only
# the types accepted by the video-generation pre-upload are classifiable; a
# request that mixes anything else must fail instead of guessing a key.
_UPLOAD_MEDIA_KINDS: dict[str, str] = {
    **dict.fromkeys(_UPLOAD_IMAGE_TYPES, "image"),
    "mp4": "video",
    "mp3": "audio",
    "wav": "audio",
}


def _upload_key_index(key: str) -> int:
    match = _UPLOAD_KEY_INDEX.search(key)
    return int(match.group(1)) if match else 0


class OssUploader:
    """按 pre-upload typeCode 配置的 OSS 上传器。

    Args:
        type_code: pre-upload 的资源类型码(1=模型 2=图像 3=视频生成 5=对话视觉)。
        log_tag: 日志前缀，便于区分调用方。
    """

    # Legacy stored avatar keys only; never used for new upload capabilities.
    OSS_BUCKET = "acggit-addon"
    OSS_REGION = "cn-beijing"
    OSS_ENDPOINT = f"https://{OSS_BUCKET}.oss-{OSS_REGION}.aliyuncs.com"
    # Default local per-file upload limit.
    DEFAULT_MAX_FILE_BYTES = 10 * 1024 * 1024

    def __init__(self, type_code: int, log_tag: str = "OSS") -> None:
        self.type_code = type_code
        self.log_tag = log_tag

    @classmethod
    def public_url(cls, object_key: str) -> str:
        """Legacy Aliyun object link; new uploads must use the ticket urlMap."""
        return f"{cls.OSS_ENDPOINT}/{object_key.lstrip('/')}"

    def uploaded_url(self, pre_upload_data: dict[str, JsonValue], upload_key: str) -> str:
        """按上传键取已上传对象的访问 URL: 使用服务端 ``urlMap``，不推断存储供应商地址。"""
        url_map = pre_upload_data.get("urlMap")
        url = url_map.get(upload_key) if isinstance(url_map, dict) else None
        if isinstance(url, str) and url.strip():
            return url.strip()
        raise ValueError("Upload ticket is missing the public file URL")

    # ==================== 高层流程 ====================

    def upload_assets(
        self,
        paths: list[str],
        credential: "Credential",
        base_url: str,
        *,
        max_size_resolver: Callable[[str], int] | None = None,
        include_resource_count: bool = True,
    ) -> JsonValue:
        """一次 pre-upload + 逐文件上传，返回 resourceSetId。

        Every file is bound to exactly one upload target before the first
        upload starts; an incomplete or ambiguous mapping raises instead of
        skipping files.

        Args:
            credential: 我方后端会话凭证(请求头与发送时鉴权都由它给出)。
            base_url: pre-upload 所在的 ``{service_base}/v1``, 由调用方在主线程解析好。
            max_size_resolver: 按文件路径解析单文件上限(字节)，默认 10MB。
        """
        if not paths:
            raise ValueError(_T("No assets to upload."))
        file_types = [self.guess_file_type(p) for p in paths]
        pre_upload_data = self.request_pre_upload(
            file_types,
            credential,
            base_url,
            include_resource_count=include_resource_count,
        )
        upload_map = pre_upload_data.get("uploadMap") or {}
        bindings = self.bind_upload_targets(upload_map, file_types)

        for i, (path, file_type, (upload_key, object_key)) in enumerate(zip(paths, file_types, bindings)):
            logger.info(
                f"{self.log_tag} OSS upload [{i}/{len(paths)}]: "
                f"type={file_type} key={upload_key} target={object_key}"
            )
            max_file_size = max_size_resolver(path) if max_size_resolver else self.DEFAULT_MAX_FILE_BYTES
            self.upload_file(path, object_key, pre_upload_data, max_file_size)

        return pre_upload_data.get("setId")

    # ==================== pre-upload ====================

    def request_pre_upload(
        self,
        file_types: list[str],
        credential: "Credential",
        base_url: str,
        *,
        include_resource_count: bool = True,
        request_timeout: float | tuple[float, float] = 30,
        session_factory: SessionFactory | None = None,
    ) -> dict[str, JsonValue]:
        """请求 upload-ticket 接口获取资源映射与预签名 PUT 凭据; 不读偏好, worker 线程可直接调用。"""
        self.check_file_types(file_types)
        url = f"{base_url.rstrip('/')}/resource/upload-ticket"

        payload: dict[str, JsonValue] = {
            "typeCode": self.type_code,
            "fileType": file_types,
        }
        payload["resourceCount"] = len(file_types)

        logger.info(f"{self.log_tag} pre-upload url: {url} fileTypes: {file_types}")
        with (session_factory or get_session)() as session:
            response = session.post(
                url,
                headers=credential.headers(),
                json=payload,
                timeout=request_timeout,
                auth=credential.auth,
            )
        response.raise_for_status()

        response_json = response.json()
        logger.info(
            f"{self.log_tag} pre-upload completed: "
            f"code={response_json.get('code') if isinstance(response_json, dict) else 'invalid'}"
        )
        _check_response_account_mode(response_json)
        data = response_json.get("data") if isinstance(response_json, dict) else None

        if not isinstance(data, dict):
            raise ValueError(_T("Invalid pre-upload response."))
        if not data.get("setId"):
            raise ValueError(_T("Pre-upload response missing setId."))
        upload_map = data.get("uploadMap")
        if not isinstance(upload_map, dict) or not upload_map:
            raise ValueError(_T("Pre-upload response missing uploadMap."))
        self.bind_upload_targets(upload_map, file_types)
        parse_uploads(data)
        return data

    def check_file_types(self, file_types: list[str]) -> None:
        """按后端 typeCode 契约在发请求前拒绝超量或不支持的文件, 未登记的 typeCode 不做本地限制。"""
        if not file_types:
            raise ValueError(_T("No assets to upload."))
        limits = _PRE_UPLOAD_LIMITS.get(self.type_code)
        if limits is None:
            return
        max_count, accepted = limits
        if len(file_types) > max_count:
            raise ValueError(
                _T("At most {limit} files can be uploaded at once ({count} selected).").format(
                    limit=max_count, count=len(file_types)
                )
            )
        rejected = sorted({file_type for file_type in file_types if file_type.lower() not in accepted})
        if rejected:
            raise ValueError(
                _T("Unsupported file type for upload: {types}. Supported: {supported}.").format(
                    types=", ".join(rejected), supported=", ".join(sorted(accepted))
                )
            )

    # ==================== 单文件上传 ====================

    def upload_file(
        self,
        file_path: str,
        object_key: str,
        pre_upload_data: dict[str, JsonValue],
        max_file_size: int | None = None,
        *,
        request_timeout: float | tuple[float, float] = 300,
        session_factory: SessionFactory | None = None,
        check: Callable[[], None] | None = None,
    ) -> None:
        """Resolve the granted target and upload raw bytes without backend credentials."""
        upload_map = pre_upload_data.get("uploadMap")
        if not isinstance(upload_map, dict):
            raise ValueError("Upload ticket is missing uploadMap")
        keys = [key for key, value in upload_map.items() if self.resolve_object_key(value) == object_key]
        if len(keys) != 1:
            raise ValueError("Upload ticket does not identify one file target")
        target = parse_uploads(pre_upload_data)[keys[0]]
        put_file(file_path, target, max_file_size or self.DEFAULT_MAX_FILE_BYTES,
                 session_factory=session_factory or get_session, timeout=request_timeout, check=check)

    # ==================== uploadMap 解析 ====================

    def resolve_object_key(self, upload_target: JsonValue) -> str:
        """从 uploadMap 的 value 中解析 OSS object key。"""
        if isinstance(upload_target, dict):
            raw = upload_target.get("path") or upload_target.get("key") or upload_target.get("objectKey") or upload_target.get("url") or ""
        else:
            raw = upload_target

        if not isinstance(raw, str):
            raise ValueError(_T("Unable to determine OSS object key."))
        raw = raw.strip().lstrip("/")
        if not raw or "://" in raw or "?" in raw or "#" in raw:
            raise ValueError(_T("Unable to determine OSS object key."))
        return raw

    @staticmethod
    def sorted_upload_keys(upload_map: dict) -> list[str]:
        """Single-media batches only: order ``<prefix>-N`` / ``N.<ext>`` keys by number.

        A type-scoped number is the position within its media type, not in the
        request, so mixed media must go through :meth:`bind_upload_targets`.
        """
        return sorted(upload_map.keys(), key=_upload_key_index)

    def bind_upload_targets(self, upload_map: dict[str, JsonValue], file_types: list[str]) -> list[tuple[str, str]]:
        """Bind every file to exactly one upload target, or fail before uploading.

        The backend numbers type-scoped keys per media type (``video-0`` is the
        first video, ``audio-0`` the first audio), while positional ``N.ext``
        keys follow the request order. Both shapes are resolved explicitly;
        unknown, mixed or incomplete mappings raise instead of falling back to
        the response's key order.

        Returns:
            ``(upload_key, object_key)`` in file order.
        """
        types = [file_type.strip().lower() for file_type in file_types]
        if not upload_map:
            raise ValueError(_T("Pre-upload response missing uploadMap."))
        if len(upload_map) != len(types):
            raise ValueError(
                _T("Pre-upload returned {targets} upload targets for {files} files.").format(
                    targets=len(upload_map), files=len(types)
                )
            )

        keys = list(upload_map)
        if all(_UPLOAD_TYPE_SCOPED_KEY.match(key) for key in keys):
            bound = self._bind_type_scoped(upload_map, types)
        elif all(_UPLOAD_POSITIONAL_KEY.match(key) for key in keys):
            bound = self._bind_positional(upload_map, types)
        elif len(types) == 1 and keys == [_UPLOAD_SINGLE_KEY]:
            bound = [(_UPLOAD_SINGLE_KEY, upload_map[_UPLOAD_SINGLE_KEY])]
        elif all(_UPLOAD_PREFIXED_KEY.match(key) for key in keys):
            bound = self._bind_prefixed(upload_map, types)
        else:
            raise ValueError(_T("Unrecognized pre-upload target mapping."))

        return self._resolve_bound_targets(bound)

    def _bind_type_scoped(self, upload_map: dict[str, JsonValue], types: list[str]) -> list[tuple[str, JsonValue]]:
        counters = {"image": 0, "video": 0, "audio": 0}
        bound: list[tuple[str, JsonValue]] = []
        for file_type in types:
            kind = _UPLOAD_MEDIA_KINDS.get(file_type)
            if kind is None:
                raise ValueError(_T("Unsupported upload media type: {type}.").format(type=file_type))
            key = f"{kind}-{counters[kind]}"
            counters[kind] += 1
            if key not in upload_map:
                raise ValueError(_T("Pre-upload response is missing upload target {key}.").format(key=key))
            bound.append((key, upload_map[key]))

        self._reject_unclaimed_targets(upload_map, bound)
        return bound

    def _bind_positional(self, upload_map: dict[str, JsonValue], types: list[str]) -> list[tuple[str, JsonValue]]:
        bound: list[tuple[str, JsonValue]] = []
        for position, file_type in enumerate(types):
            key = f"{position}.{file_type}"
            if key not in upload_map:
                raise ValueError(_T("Pre-upload response is missing upload target {key}.").format(key=key))
            bound.append((key, upload_map[key]))

        self._reject_unclaimed_targets(upload_map, bound)
        return bound

    def _bind_prefixed(self, upload_map: dict[str, JsonValue], types: list[str]) -> list[tuple[str, JsonValue]]:
        # A type-scoped key here means the response mixes both contracts.
        if any(_UPLOAD_TYPE_SCOPED_KEY.match(key) for key in upload_map):
            raise ValueError(_T("Pre-upload target mapping mixes different key shapes."))

        parts = {key: self._prefixed_parts(key) for key in upload_map}
        ordered = sorted(upload_map, key=lambda key: parts[key][1])
        if [parts[key][1] for key in ordered] != list(range(len(types))):
            raise ValueError(
                _T("Pre-upload target positions are not contiguous: {keys}.").format(keys=", ".join(ordered))
            )

        bound: list[tuple[str, JsonValue]] = []
        for file_type, key in zip(types, ordered):
            prefix_kind = _UPLOAD_MEDIA_KINDS.get(parts[key][0])
            file_kind = _UPLOAD_MEDIA_KINDS.get(file_type)
            if prefix_kind is not None and prefix_kind != file_kind:
                raise ValueError(
                    _T("Pre-upload key {key} does not match the {type} file.").format(key=key, type=file_type)
                )
            bound.append((key, upload_map[key]))
        return bound

    @staticmethod
    def _prefixed_parts(key: str) -> tuple[str, int]:
        match = _UPLOAD_PREFIXED_KEY.match(key)
        if match is None:
            raise ValueError(_T("Unrecognized pre-upload target mapping."))
        return match.group(1).lower(), int(match.group(2))

    @staticmethod
    def _reject_unclaimed_targets(upload_map: dict[str, JsonValue], bound: list[tuple[str, JsonValue]]) -> None:
        claimed = {key for key, _target in bound}
        unclaimed = sorted(set(upload_map) - claimed)
        if unclaimed:
            raise ValueError(
                _T("Pre-upload returned an unexpected upload target: {keys}.").format(keys=", ".join(unclaimed))
            )

    def _resolve_bound_targets(self, bound: list[tuple[str, JsonValue]]) -> list[tuple[str, str]]:
        resolved: list[tuple[str, str]] = []
        seen: dict[str, str] = {}
        for upload_key, target in bound:
            object_key = self.resolve_object_key(target)
            previous = seen.get(object_key)
            if previous is not None:
                raise ValueError(
                    _T("Pre-upload target {target} is used more than once.").format(target=object_key)
                )
            seen[object_key] = upload_key
            resolved.append((upload_key, object_key))
        return resolved

    @staticmethod
    def guess_file_type(file_path: str) -> str:
        """按扩展名/MIME 猜测 pre-upload 的 fileType。"""
        suffix = Path(file_path).suffix.lower().lstrip(".")
        if suffix:
            return suffix
        mime_type = mimetypes.guess_type(file_path)[0]
        if mime_type:
            return mime_type.split("/", 1)[-1]
        return "png"
