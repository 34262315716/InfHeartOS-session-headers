import mimetypes

from pathlib import Path
from typing import Any

from bpy.app.translations import pgettext as _T

from .base import ProviderRequest, RequestBuilder, RequestData
from ....utils import ImageProcessor


class APIBuilder(RequestBuilder):
    ACTION_TASK_TYPES = {"remove_background": "1", "ocr": "3"}

    def build(self, request: ProviderRequest) -> RequestData:
        params = request.params
        model_config = request.model_config
        # 获取功能类型
        action: str = params.get("__action", model_config.default_action)

        # 验证功能支持
        if not model_config.supports_action(action):
            error_msg: str = _T("Action '{action}' not supported for model 'API'.") or ""
            error_msg = error_msg.format(action=action, model_name=model_config.model_name)
            raise ValueError(error_msg)

        # 构建 URL
        url = request.auth.endpoint_url

        # 构建 Headers
        endpoint = model_config.get_endpoint()
        headers = self._build_headers(endpoint["headers"], request, action)

        files = self._build_files(params)
        # 返回完整请求数据
        return RequestData(
            url=url,
            headers=headers,
            files=files,
            method=endpoint.get("method", "POST"),
            timeout=80,
        )

    def _build_headers(
        self,
        header_template: dict[str, str],
        request: ProviderRequest,
        action: str,
    ) -> dict[str, str]:
        """构建 Headers

        支持占位符替换：
        - {token}: 账号 Token
        - {reqId}: 请求 ID
        - {taskType}: 任务类型
        """
        replacements = {
            "token": request.auth.backend.token,
            "reqId": request.task_id,
            "taskType": self.ACTION_TASK_TYPES.get(action, ""),
        }
        headers: dict[str, str] = {}

        for key, value in header_template.items():
            if isinstance(value, str) and "{" in value:
                # 替换认证凭证占位符
                for field, field_value in replacements.items():
                    value = value.replace(f"{{{field}}}", field_value)
            headers[key] = value

        return headers

    def _build_files(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        ref_images_path = params.get("reference_images", [])
        paths_in_order = [p for p in ref_images_path if p]
        prep = ImageProcessor.prepare_images_for_upload(paths_in_order)

        files = []
        j = 0
        for reference_image_path in ref_images_path:
            if not reference_image_path:
                continue
            prepared = Path(prep.paths[j])
            j += 1
            mime_type = mimetypes.guess_type(str(prepared))[0]
            inner_data = prepared.name, prepared.open("rb"), mime_type
            files.append(("file", inner_data))

        # 临时压缩文件需在上传完成并关闭句柄后再删除；此处保留由系统清理
        return files
