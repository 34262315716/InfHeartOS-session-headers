"""V2 图像生成请求构建器

统一所有图像生成模型的 account 模式提交流程：
1. 从统一参数构建 ServiceV2ImageGenBo payload
2. 上传参考图片到 OSS
3. 提交到 /v2/service/image
"""

import json

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TYPE_CHECKING
from bpy.app.translations import pgettext as _T

from .base import ProviderRequest, RequestBuilder, RequestData
from .tripo_image_inputs import remove_files
from ..oss_uploader import OssUploader
from ...core.exception import TranslatableParameterValidationException
from ...core.image_size_validation import (
    check_image_output_options,
    check_image_reference_count,
    check_image_reference_requirement,
    resolve_image_aspect_ratio,
)
from ...core.local_assets import validate_local_image_path
from ...core.media_normalize import image_dimensions
from ...core.midjourney_prompt import STYLE_REFERENCE_IMAGES, format_midjourney_prompt, style_reference_path
from .... import logger
from ....utils.image_processor import ImageProcessor

if TYPE_CHECKING:
    from ...account.task_auth import TaskAuth


class V2ImageBuilder(RequestBuilder):
    """V2 图像生成构建器（account 模式专用）

    职责：
    - 从统一图片参数构建 ServiceV2ImageGenBo payload
    - 上传参考图片并获取 resourceSetId
    """

    # 普通参考图沿用的单文件压缩与上传上限
    OSS_MAX_FILE_BYTES = 10 * 1024 * 1024

    # 上游图像模型的参考图最长边上限(GPT-Image 2.5 等拒绝 >8192px 的输入)
    REFERENCE_MAX_LONG_EDGE = 8192

    # pre-upload typeCode: 2 = 图像资源
    PRE_UPLOAD_TYPE_CODE = 2

    def __init__(self):
        self._oss = OssUploader(self.PRE_UPLOAD_TYPE_CODE, log_tag="V2")

    def build(self, request: ProviderRequest) -> RequestData:
        params = request.params
        model_config = request.model_config
        refusal = check_image_reference_requirement(model_config, lambda name: bool(params.get(name)))
        if refusal is not None:
            raise refusal
        refusal = check_image_output_options(model_config, params.get)
        if refusal is not None:
            raise refusal
        background = params.get("background")
        output_format = params.get("output_format")
        if background == "transparent" and output_format is None:
            output_format = "png"

        # 1. 收集需要上传的图片文件路径（所有可能的图片来源）
        image_paths = self._collect_image_paths(params)
        reference_definition = model_config.get_parameter("reference_images") or {}
        refusal = check_image_reference_count(reference_definition.get("limit"), len(image_paths))
        if refusal is not None:
            raise refusal
        style_path = style_reference_path(model_config, params.get(STYLE_REFERENCE_IMAGES))
        if style_path is not None and (not style_path or not Path(style_path).is_file()):
            raise TranslatableParameterValidationException("The style reference image could not be prepared.")
        style_paths = [style_path] if style_path is not None else []
        user_prompt = params.get("prompt") or params.get("user_prompt", "")
        prompt_before_upload = format_midjourney_prompt(
            model_config, user_prompt, params.get,
            has_reference_images=bool(image_paths), has_style_reference_image=bool(style_paths),
        )
        self._validate_approved_images(
            image_paths + style_paths,
            params.get("__approved_local_asset_sha256"),
        )

        # 2. 上传图片到 OSS（如果有图片）
        prompt = prompt_before_upload
        if style_path is not None:
            style_definition = model_config.get_parameter(STYLE_REFERENCE_IMAGES) or {}
            uploaded_url = self._upload_style_reference_to_oss(style_path, request.auth, style_definition)
            prompt = format_midjourney_prompt(
                model_config, user_prompt, params.get,
                has_reference_images=bool(image_paths), has_style_reference_image=True,
                uploaded_style_url=uploaded_url,
            )
        resource_set_id = None
        if image_paths:
            resource_set_id = self._upload_images_to_oss(
                image_paths,
                request.auth,
                reference_definition=reference_definition,
            )

        # 3. 读取统一参数
        ratio = resolve_image_aspect_ratio(
            model_config.get_parameter("aspect_ratio") or {}, params.get("aspect_ratio", params.get("size")),
        )
        aspect_ratio = self._normalize_aspect_ratio(ratio)

        # 4. 构建 ServiceV2ImageGenBo
        req_id = request.task_id
        model_id = model_config.model_id

        # modelId 需要是数字类型（Long）
        try:
            model_id_num = int(model_id)
        except (ValueError, TypeError):
            model_id_num = model_id

        v2_payload = {
            "reqId": [req_id],
            "modelId": model_id_num,
            "prompt": prompt,
            "aspectRatio": aspect_ratio,
            "resourceSetId": resource_set_id,
            "count": 1,
        }
        if model_config.get_parameter("resolution") is not None:
            v2_payload["resolution"] = self._normalize_resolution(params.get("resolution"))
        if output_format is not None:
            v2_payload["outputFormat"] = output_format
        if background is not None:
            v2_payload["background"] = background
        if output_format == "gif":
            # GIF 使用上游默认的单帧像素尺寸，size 不能是宽高比。
            v2_payload["aspectRatio"] = "auto"

        # 5. 构建 v2 URL
        url = self._build_v2_url(request.auth.backend_base_url)

        # 6. 构建 headers
        credential = request.auth.endpoint
        headers = credential.headers()

        logger.info(f"V2 submit url: {url}")
        logged_payload = {**v2_payload, "prompt": prompt_before_upload}
        logger.info(f"V2 submit payload: {json.dumps(logged_payload, ensure_ascii=False)}")

        return RequestData(
            url=url,
            headers=headers,
            payload=v2_payload,
            method="POST",
            timeout=80,
            auth=credential.auth,
            replay_safe=True,
        )

    # ==================== URL 构建 ====================

    def _build_v2_url(self, base_url: str) -> str:
        """构建 v2 API URL: {base}/v2/service/image"""
        return f"{base_url}/v2/service/image"

    # ==================== OSS 上传 ====================

    def _upload_images_to_oss(
        self, image_paths: list[str], auth: "TaskAuth", *, reference_definition: dict,
    ) -> int | None:
        """上传所有参考图片到 OSS 并返回 resourceSetId

        一次 pre-upload 请求获取一个 resourceSetId，
        所有图片上传到同一个 set 下，后端用 resourceSetId 重新拼接 payload。
        """
        with self._prepare_reference_upload(image_paths, reference_definition, self.OSS_MAX_FILE_BYTES) as paths:
            if not paths:
                return None
            return self._oss.upload_assets(paths, auth.backend, f"{auth.backend_base_url}/v1")

    def _upload_style_reference_to_oss(self, path: str, auth: "TaskAuth", definition: dict) -> str:
        # DCC treats every file in resourceSetId as an image prompt. The style image has its own ticket.
        limit = definition["total_size_limit_bytes"]
        with self._prepare_reference_upload([path], definition, limit) as paths:
            upload_path, = paths
            file_types = [self._oss.guess_file_type(upload_path)]
            ticket = self._oss.request_pre_upload(file_types, auth.backend, f"{auth.backend_base_url}/v1")
            (upload_key, object_key), = self._oss.bind_upload_targets(ticket["uploadMap"], file_types)
            url = self._oss.uploaded_url(ticket, upload_key)
            self._oss.upload_file(upload_path, object_key, ticket, limit)
            return url

    @contextmanager
    def _prepare_reference_upload(
        self, image_paths: list[str], reference_definition: dict, per_file_limit: int,
    ) -> Iterator[list[str]]:
        total_limit = reference_definition.get("total_size_limit_bytes")
        prep = ImageProcessor.prepare_images_for_upload(
            image_paths,
            total_size_limit_bytes=total_limit if type(total_limit) is int and total_limit > 0 else None,
            per_file_limit_bytes=per_file_limit,
            max_long_edge=self.REFERENCE_MAX_LONG_EDGE,
        )
        try:
            if prep.paths:
                self._validate_reference_dimensions(image_paths, prep.paths, reference_definition)
            yield prep.paths
        finally:
            remove_files(prep.temp_files)

    @staticmethod
    def _validate_reference_dimensions(
        source_paths: list[str], upload_paths: list[str], definition: dict,
    ) -> None:
        min_short_edge = definition.get("min_short_edge") or 0
        max_aspect_ratio = definition.get("max_aspect_ratio") or 0
        max_pixels = definition.get("max_pixels") or 0
        if not (min_short_edge or max_aspect_ratio or max_pixels):
            return

        for source_path, upload_path in zip(source_paths, upload_paths, strict=True):
            name = Path(source_path).name
            dimensions = image_dimensions(upload_path)
            if dimensions is None or min(dimensions) <= 0:
                raise TranslatableParameterValidationException(
                    "Could not read the dimensions of reference image '{name}'.", name=name,
                )

            width, height = dimensions
            short_edge = min(width, height)
            if short_edge < min_short_edge:
                raise TranslatableParameterValidationException(
                    "Reference image '{name}' ({width} × {height}) must be at least {limit} px on each side.",
                    name=name, width=width, height=height, limit=min_short_edge,
                )
            if max_aspect_ratio and max(width, height) > short_edge * max_aspect_ratio:
                raise TranslatableParameterValidationException(
                    "Reference image '{name}' ({width} × {height}) must have a long-to-short side ratio of at most {limit}:1.",
                    name=name, width=width, height=height, limit=max_aspect_ratio,
                )
            if max_pixels and width * height > max_pixels:
                raise TranslatableParameterValidationException(
                    "Reference image '{name}' ({width} × {height}) must contain at most {limit:,} pixels.",
                    name=name, width=width, height=height, limit=max_pixels,
                )

    # ==================== 辅助方法 ====================

    def _normalize_aspect_ratio(self, value: Any) -> str:
        if not value:
            return "auto"
        value = str(value)
        if value in ["auto", "Auto"]:
            return "auto"
        return value

    def _normalize_resolution(self, value: Any) -> str:
        if not value:
            return "1K"
        value = str(value)
        if value in ["05K", "512"]:
            return "0.5K"
        return value

    def _collect_image_paths(self, params: dict[str, Any]) -> list[str]:
        """从 params 中收集所有需要上传的图片路径

        兼容不同模型的参数命名：
        - main_image: InputProcessor 输出的主图
        - image_path: 旧版兼容
        - reference_images: 参考图列表
        - mask_path: 遮罩图
        """
        candidates: list[Any] = []
        # 主图（InputProcessor 输出）
        main_image = params.get("main_image")
        if main_image:
            candidates.append(main_image)
        # 旧版兼容
        image_path = params.get("image_path")
        if image_path:
            candidates.append(image_path)
        # 参考图列表
        ref_images = params.get("reference_images", [])
        if isinstance(ref_images, list):
            candidates.extend(ref_images)
        # 遮罩图
        mask_path = params.get("mask_path")
        if mask_path:
            candidates.append(mask_path)

        # 过滤：只保留存在的文件路径，去重保序
        seen: set[str] = set()
        paths: list[str] = []
        for item in candidates:
            if not item or not isinstance(item, str):
                continue
            if not Path(item).exists():
                continue
            if item not in seen:
                seen.add(item)
                paths.append(item)
        return paths

    def _validate_approved_images(
        self,
        image_paths: list[str],
        approved_sha256: Any,
    ) -> None:
        if not isinstance(approved_sha256, dict):
            return
        for image_path in image_paths:
            expected = approved_sha256.get(image_path)
            if not expected:
                continue
            asset = validate_local_image_path(image_path)
            if asset.sha256 != expected:
                raise ValueError(
                    _T("A local reference image changed after generation was approved")
                )
