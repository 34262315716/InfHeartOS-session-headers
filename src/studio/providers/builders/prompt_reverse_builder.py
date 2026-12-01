import os

from typing import Any

from bpy.app.translations import pgettext as _T

from .base import ProviderRequest, RequestBuilder, RequestData
from ....utils import ImageProcessor


class PromptReverseBuilder(RequestBuilder):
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
        headers = self._build_headers(endpoint["headers"], request)

        payload = self._build_payload(params)
        payload["reqId"] = request.task_id

        # 返回完整请求数据
        return RequestData(
            url=url,
            headers=headers,
            payload=payload,
            method=endpoint.get("method", "POST"),
            timeout=80,
        )

    def _build_headers(
        self,
        header_template: dict[str, str],
        request: ProviderRequest,
    ) -> dict[str, str]:
        replacements = {
            "token": request.auth.backend.token,
            "reqId": request.task_id,
        }
        headers: dict[str, str] = {}

        for key, value in header_template.items():
            if isinstance(value, str) and "{" in value:
                # 替换认证凭证占位符
                for field, field_value in replacements.items():
                    value = value.replace(f"{{{field}}}", field_value)
            headers[key] = value

        return headers

    def _build_payload(self, params: dict[str, Any]) -> dict[str, Any]:
        ref_images_path = params.get("reference_images", [])
        prompt = params.get("prompt", "")

        payload = {"imageBase64": ""}

        if prompt:
            payload["prompt"] = prompt

        first = next((p for p in ref_images_path if p), None)
        if not first:
            return payload

        prep = ImageProcessor.prepare_images_for_upload([first])
        try:
            payload["imageBase64"] = ImageProcessor.image_to_base64(prep.paths[0], output_format="raw")
        finally:
            for t in prep.temp_files:
                try:
                    os.remove(t)
                except OSError:
                    pass

        return payload
