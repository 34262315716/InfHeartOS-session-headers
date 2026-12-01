"""SD2 视频生成请求构建器

统一 Seedance2 视频生成模型的 account 模式提交流程：
1. 从统一参数构建 ServiceV2VideoGenBo payload
2. 上传参考资源到 OSS (typeCode=3 VIDEO_GEN)
3. 提交到 /v2/service/video
"""

import json
import mimetypes

from pathlib import Path
from typing import Any, TYPE_CHECKING
from bpy.app.translations import pgettext as _T

from .base import ProviderRequest, RequestBuilder, RequestData
from ..oss_uploader import OssUploader
from ...core.media_asset import VIDEO_SUFFIXES, AUDIO_SUFFIXES
from ...core.local_assets import validate_local_image_path
from .... import logger
from ....utils.image_processor import ImageProcessor

if TYPE_CHECKING:
    from ...account.task_auth import TaskAuth
    from ...config.model_config import ModelConfig


class SD2Builder(RequestBuilder):
    """SD2 视频生成构建器（account 模式专用）

    职责：
    - 从统一视频参数构建 ServiceV2VideoGenBo payload
    - 上传参考资源并获取 resourceSetId
    """

    OSS_MAX_IMAGE_SIZE = 10 * 1024 * 1024
    OSS_MAX_AUDIO_SIZE = 10 * 1024 * 1024
    OSS_MAX_VIDEO_SIZE = 20 * 1024 * 1024

    # pre-upload typeCode: 3 = 视频生成资源
    PRE_UPLOAD_TYPE_CODE = 3

    # 模型参数定义缺失 duration/resolution 边界时的兜底(后端通用校验范围)。
    FALLBACK_MIN_DURATION = 4
    FALLBACK_MAX_DURATION = 30
    FALLBACK_RESOLUTION = "720P"

    def __init__(self):
        self._oss = OssUploader(self.PRE_UPLOAD_TYPE_CODE, log_tag="SD2")

    def _build_payload(self, request: ProviderRequest) -> dict:
        params = request.params
        upload_paths = self._collect_upload_paths(params)
        self._validate_approved_images(
            upload_paths,
            params.get("__approved_local_asset_sha256"),
        )
        resource_set_id = (
            self._upload_assets_to_oss(upload_paths, request.auth, self._reference_image_budget(request))
            if upload_paths
            else None
        )
        if upload_paths and resource_set_id is None:
            raise ValueError(_T("Asset upload failed: resourceSetId is None"))

        prompt = params.get("prompt") or params.get("user_prompt", "")
        aspect_ratio = self._normalize_aspect_ratio(params.get("aspect_ratio"))
        resolution = self._normalize_resolution(params.get("resolution"), request.model_config)
        duration = self._normalize_duration(params.get("duration"), request.model_config)
        sef_mode = self._resolve_sef_mode(params.get("reference_strategy"))

        req_id = request.task_id
        model_id = request.model_config.model_id

        try:
            model_id_num = int(model_id)
        except (ValueError, TypeError):
            model_id_num = model_id

        v2_payload = {
            "reqId": req_id,
            "modelId": model_id_num,
            "resourceSetId": resource_set_id,
            "prompt": prompt,
            "resolution": resolution,
            "aspectRatio": aspect_ratio,
            "duration": duration,
            "sefMode": sef_mode,
        }
        return v2_payload

    def build(self, request: ProviderRequest) -> RequestData:
        v2_payload = self._build_payload(request)
        url = self._build_v2_url(request.auth.backend_base_url)
        credential = request.auth.endpoint
        headers = credential.headers()

        logger.info(f"SD2 submit url: {url}")
        logger.info(f"SD2 submit payload: {json.dumps(v2_payload, ensure_ascii=False)}")

        return RequestData(
            url=url,
            headers=headers,
            payload=v2_payload,
            method="POST",
            timeout=120,
            auth=credential.auth,
            replay_safe=True,
        )

    def _build_v2_url(self, base_url: str) -> str:
        return f"{base_url}/v2/service/video"

    def _reference_image_budget(self, request: ProviderRequest) -> int | None:
        """模型为当前参考方式声明的参考图总字节上限(如 Muse Video 的 11 MiB); 未声明时为 None。"""
        name = (
            "start_end_frames"
            if self._resolve_sef_mode(request.params.get("reference_strategy"))
            else "multi_source_media"
        )
        definition = request.model_config.get_parameter(name) or {}
        budget = definition.get("total_size_limit_bytes")
        return budget if type(budget) is int and budget > 0 else None

    def _upload_assets_to_oss(
        self,
        asset_paths: list[str],
        auth: "TaskAuth",
        image_budget: int | None = None,
    ) -> int | None:
        upload_paths, temp_files = self._prepare_assets_for_upload(asset_paths, image_budget)
        try:
            if not upload_paths:
                return None
            return self._oss.upload_assets(
                upload_paths,
                auth.backend,
                f"{auth.backend_base_url}/v1",
                max_size_resolver=self._resolve_max_upload_size,
            )
        finally:
            self._remove_temp_files(temp_files)

    def _prepare_assets_for_upload(
        self,
        asset_paths: list[str],
        image_budget: int | None = None,
    ) -> tuple[list[str], list[str]]:
        """返回按请求顺序排列的上传路径, 以及上传结束后要删除的压缩临时文件。

        图片逐张压到单文件上限内; 模型声明了参考图总字节上限(image_budget)时,
        所有图片合计也压到这个上限内, 否则合计只受单文件上限之和约束。
        """
        image_paths = [path for path in asset_paths if self._is_image_path(path)]
        prepared = ImageProcessor.prepare_images_for_upload(
            image_paths,
            total_size_limit_bytes=image_budget or max(1, len(image_paths)) * self.OSS_MAX_IMAGE_SIZE,
            per_file_limit_bytes=self.OSS_MAX_IMAGE_SIZE,
        )
        prepared_images = iter(prepared.paths)

        upload_paths: list[str] = []
        for path in asset_paths:
            if self._is_image_path(path):
                upload_paths.append(next(prepared_images))
            else:
                upload_paths.append(path)
        return upload_paths, list(prepared.temp_files)

    @staticmethod
    def _remove_temp_files(paths: list[str]) -> None:
        """尽力删除压缩产生的临时文件, 已不存在或删不掉的忽略。"""
        for path in paths:
            try:
                Path(path).unlink(missing_ok=True)
            except OSError:
                pass

    def _normalize_aspect_ratio(self, value: Any) -> str:
        if not value:
            return "adaptive"
        value = str(value)
        if value.lower() in ("auto", "adaptive"):
            return "adaptive"
        return value

    def _normalize_resolution(self, value: object, model_config: "ModelConfig") -> str:
        if value:
            return str(value)
        definition = model_config.get_parameter("resolution") or {}
        default = definition.get("default")
        if default:
            return str(default)
        options = definition.get("options") or []
        return str(options[0]) if options else self.FALLBACK_RESOLUTION

    def _normalize_duration(self, value: object, model_config: "ModelConfig") -> int:
        """按模型参数定义的 min/max 收敛时长(Seedance2.5 可到 30s, MiniMax-H3 为 4~15s)。"""
        definition = model_config.get_parameter("duration") or {}
        minimum = self._as_int(definition.get("min"), self.FALLBACK_MIN_DURATION)
        maximum = self._as_int(definition.get("max"), self.FALLBACK_MAX_DURATION)
        if maximum < minimum:
            maximum = minimum
        duration = self._as_int(value, self._as_int(definition.get("default"), minimum))
        return max(minimum, min(maximum, duration))

    @staticmethod
    def _as_int(value: object, default: int) -> int:
        if isinstance(value, bool):
            return default
        if isinstance(value, (int, float)):
            return int(value)
        if isinstance(value, str):
            try:
                return int(value.strip())
            except ValueError:
                return default
        return default

    def _resolve_sef_mode(self, reference_strategy: Any) -> bool:
        return str(reference_strategy or "") == "StartEndFrame"

    def _collect_upload_paths(self, params: dict[str, Any]) -> list[str]:
        if self._resolve_sef_mode(params.get("reference_strategy")):
            return self._collect_start_end_frame_paths(params)
        return self._collect_multi_source_paths(params)

    def _collect_multi_source_paths(self, params: dict[str, Any]) -> list[str]:
        candidates: list[Any] = []

        main_image = params.get("main_image")
        if main_image:
            candidates.append(main_image)

        image_path = params.get("image_path")
        if image_path:
            candidates.append(image_path)

        ref_images = params.get("multi_source_media", params.get("reference_images", []))
        if isinstance(ref_images, list):
            candidates.extend(ref_images)

        return self._normalize_existing_paths(candidates)

    def _collect_start_end_frame_paths(self, params: dict) -> list[str]:
        start_end_frames = params.get("start_end_frames", params.get("reference_images", []))
        paths = self._normalize_existing_paths(
            start_end_frames if isinstance(start_end_frames, list) else [], deduplicate=False,
        )
        if any(not self._is_image_path(path) for path in paths):
            raise ValueError(_T("Start/end frame mode only supports image references."))
        if len(paths) > 2:
            raise ValueError(_T("Start/end frame mode supports at most two reference images."))
        # Preserve the selected frame count. The backend keeps MiniMax's single
        # first frame and repeats Seedance's single frame itself. Explicitly
        # choosing the same image for both slots must still send two resources.
        return paths

    def _normalize_existing_paths(self, candidates: list, *, deduplicate: bool = True) -> list[str]:
        seen: set[str] = set()
        paths: list[str] = []
        for item in candidates:
            if not item or not isinstance(item, str):
                continue
            if not Path(item).exists():
                continue
            if not deduplicate or item not in seen:
                seen.add(item)
                paths.append(item)
        return paths

    def _is_image_path(self, file_path: str) -> bool:
        # VIDEO_SUFFIXES / AUDIO_SUFFIXES 带前导点(".mp4")
        suffix = Path(file_path).suffix.lower()
        if suffix in VIDEO_SUFFIXES or suffix in AUDIO_SUFFIXES:
            return False
        mime_type = mimetypes.guess_type(file_path)[0]
        if mime_type:
            return mime_type.startswith("image/")
        return True

    def _resolve_max_upload_size(self, file_path: str) -> int:
        suffix = Path(file_path).suffix.lower()
        if suffix in VIDEO_SUFFIXES:
            return self.OSS_MAX_VIDEO_SIZE
        if suffix in AUDIO_SUFFIXES:
            return self.OSS_MAX_AUDIO_SIZE

        mime_type = mimetypes.guess_type(file_path)[0]
        if mime_type:
            if mime_type.startswith("video/"):
                return self.OSS_MAX_VIDEO_SIZE
            if mime_type.startswith("audio/"):
                return self.OSS_MAX_AUDIO_SIZE

        return self.OSS_MAX_IMAGE_SIZE

    def _validate_approved_images(
        self,
        asset_paths: list[str],
        approved_sha256: Any,
    ) -> None:
        if not isinstance(approved_sha256, dict):
            return
        for asset_path in asset_paths:
            expected = approved_sha256.get(asset_path)
            if not expected:
                continue
            image = validate_local_image_path(asset_path)
            if image.sha256 != expected:
                raise ValueError(
                    _T("A local reference image changed after generation was approved")
                )
