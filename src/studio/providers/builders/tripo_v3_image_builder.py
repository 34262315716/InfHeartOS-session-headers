"""Tripo OpenAPI v3 image generation through the DCC relay (the official channel).

One plugin model serves both Tripo endpoints: a prompt alone goes to
``generation/text-to-image`` (the endpoint URL frozen with the task), one or
more reference images go to ``generation/image-to-image`` (the mapping's
``reference_entry``). References still go through our OSS pre-upload
(addon-backend token) and Tripo receives the ``urlMap`` URLs as ``input`` /
``inputs``. The call itself is signed at send time with the Tripo credential
carried by the request.
"""

import math
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING
from bpy.app.translations import pgettext as _T

from .base import ProviderRequest, RequestData, pre_upload_resource_set_id
from .tripo_image_inputs import TripoInputs, prepare_tripo_inputs, remove_files
from .v2_image_builder import V2ImageBuilder
from ..oss_uploader import OssUploader
from ...core.exception import TripoUnavailableException
from ...core.local_assets import staged_approved_image_paths
from .... import logger
from ....utils.image_processor import ImageProcessor

if TYPE_CHECKING:
    from ...account.task_auth import TaskAuth

# banana 系列收分辨率档位, aspect_ratio 原样透传; auto 时不传, 由 Tripo 决定
_TIER_SIZE_MODELS = frozenset({"banana2", "banana_pro"})
# chat_image 2 / 2.5 不收 aspect_ratio, 只收像素尺寸
_PIXEL_SIZE_MODELS = frozenset({"chat_image_2", "chat_image_2.5_flare", "chat_image_2.5_sunburst"})
# chat_image 的 quality 不传等于 low; low 与 medium 同按基础价计费
_PIXEL_SIZE_QUALITY = "medium"
# 分辨率档位的像素预算; 4K 取 Tripo 自定义尺寸的像素上限 3840x2160
_PIXEL_BUDGETS = {"1K": 1024 * 1024, "2K": 2048 * 2048, "4K": 3840 * 2160}
# Tripo 自定义尺寸: 单边不超过 3840, 两边都是 16 的倍数
_PIXEL_MAX_SIDE = 3840
_PIXEL_STEP = 16


def _pixel_size(resolution: str, aspect_ratio: str) -> str:
    """分辨率档位 + ``W:H`` 比例 → Tripo 的 ``宽x高``。

    短边按像素预算与单边上限取 16 的倍数, 长边由短边按比例推出再向下取整,
    因此总像素不超过预算, 长短边之比不超过所选比例。
    """
    width_ratio, height_ratio = (int(part) for part in aspect_ratio.split(":"))
    long_ratio, short_ratio = max(width_ratio, height_ratio), min(width_ratio, height_ratio)
    budget = _PIXEL_BUDGETS[resolution]
    short = min(math.isqrt(budget * short_ratio // long_ratio), _PIXEL_MAX_SIDE * short_ratio // long_ratio)
    short -= short % _PIXEL_STEP
    long = short * long_ratio // short_ratio
    long -= long % _PIXEL_STEP
    return f"{long}x{short}" if width_ratio >= height_ratio else f"{short}x{long}"


@dataclass(frozen=True)
class _UploadedReferences:
    """按提交顺序交给 Tripo 的参考图 URL, 以及它们所在的预上传资源集(不可用时为 None)。"""

    urls: list[str]
    resource_set_id: int | None


def upload_tripo_references(
    oss: OssUploader,
    image_paths: list[str],
    auth: "TaskAuth",
    *,
    prepare_shape: bool = True,
) -> _UploadedReferences:
    """Upload an ordered reference batch in one backend resource set."""
    inputs = prepare_tripo_inputs(image_paths) if prepare_shape else TripoInputs(image_paths, [])
    temp_files = list(inputs.temp_files)
    try:
        prep = ImageProcessor.prepare_images_for_upload(inputs.paths, per_file_limit_bytes=V2ImageBuilder.OSS_MAX_FILE_BYTES)
        temp_files.extend(prep.temp_files)
        file_types = [oss.guess_file_type(path) for path in prep.paths]
        pre_upload_data = oss.request_pre_upload(file_types, auth.backend, f"{auth.backend_base_url}/v1")
        upload_map = pre_upload_data["uploadMap"]
        upload_keys = OssUploader.sorted_upload_keys(upload_map)
        if len(upload_keys) < len(prep.paths):
            raise ValueError(_T("Tripo uploadMap does not contain a file target."))
        urls: list[str] = []
        for path, upload_key in zip(prep.paths, upload_keys):
            object_key = oss.resolve_object_key(upload_map[upload_key])
            oss.upload_file(path, object_key, pre_upload_data, V2ImageBuilder.OSS_MAX_FILE_BYTES)
            urls.append(oss.uploaded_url(pre_upload_data, upload_key))
        return _UploadedReferences(urls, pre_upload_resource_set_id(pre_upload_data))
    finally:
        remove_files(temp_files)


class TripoV3ImageBuilder(V2ImageBuilder):
    """Official-channel image submission: the Tripo entry follows the references, the size fields the model family."""

    def __init__(self) -> None:
        self._oss = OssUploader(self.PRE_UPLOAD_TYPE_CODE, log_tag="TripoImage")

    def build(self, request: ProviderRequest) -> RequestData:
        # 中转无静态鉴权头, credential.auth 在发送时对最终字节签名; 所选地区没有应用凭据时没有签名器
        credential = request.auth.endpoint
        if credential.auth is None:
            raise TripoUnavailableException()
        params = request.params
        endpoint = request.model_config.get_endpoint()
        payload = self.build_payload(params, str(endpoint.get("model") or "").strip())

        image_paths = self._collect_image_paths(params)
        self._validate_approved_images(image_paths, params.get("__approved_local_asset_sha256"))
        url = request.auth.endpoint_url
        resource_set_id = None
        if image_paths:
            url = self._reference_url(url, endpoint, request.model_config.model_name)
            with staged_approved_image_paths(
                image_paths, params.get("__approved_local_asset_sha256"),
            ) as staged_paths:
                references = self._upload_references(staged_paths, request.auth)
            if len(references.urls) == 1:
                payload["input"] = references.urls[0]
            else:
                payload["inputs"] = references.urls
            resource_set_id = references.resource_set_id

        logger.info(f"Tripo image submit url: {url}")
        logger.info(f"Tripo image submit payload: {payload}")
        return RequestData(
            url=url,
            headers=credential.headers(),
            payload=payload,
            method=endpoint.get("method", "POST"),
            timeout=120,
            attach_request_id=False,
            auth=credential.auth,
            resource_set_id=resource_set_id,
            retry_on_rate_limit=True,
        )

    def build_payload(self, params: dict[str, Any], tripo_model: str) -> dict[str, Any]:
        """Tripo body without the reference fields; Tripo models this plugin cannot size are refused."""
        payload: dict[str, Any] = {
            "prompt": params.get("prompt") or params.get("user_prompt", ""),
            "model": tripo_model,
        }
        resolution = self._normalize_resolution(params.get("resolution"))
        aspect_ratio = self._normalize_aspect_ratio(params.get("aspect_ratio", params.get("size")))
        if tripo_model in _TIER_SIZE_MODELS:
            payload["size"] = resolution
            if aspect_ratio != "auto":
                payload["aspect_ratio"] = aspect_ratio
        elif tripo_model in _PIXEL_SIZE_MODELS:
            payload["size"] = "auto" if aspect_ratio == "auto" else _pixel_size(resolution, aspect_ratio)
            payload["quality"] = _PIXEL_SIZE_QUALITY
        else:
            raise ValueError(
                _T("Tripo image model '{model}' is not supported by this plugin version.").format(model=tripo_model)
            )
        return payload

    def _reference_url(self, text_url: str, endpoint: dict[str, Any], model_name: str) -> str:
        """任务冻结的是文生图 URL; 有参考图时换成同一中转下的图生图 entry, worker 线程不再解析偏好。"""
        reference_entry = str(endpoint.get("reference_entry") or "")
        if not reference_entry:
            raise ValueError(
                _T("The official channel of '{model_name}' does not accept reference images.").format(
                    model_name=model_name
                )
            )
        return text_url.removesuffix(str(endpoint.get("entry") or "")) + reference_entry

    def _upload_references(self, image_paths: list[str], auth: "TaskAuth") -> _UploadedReferences:
        """一次 pre-upload 后逐张上传, 按提交顺序返回交给 Tripo 的 URL(``urlMap`` 优先)及预上传资源集。"""
        return upload_tripo_references(self._oss, image_paths, auth)
