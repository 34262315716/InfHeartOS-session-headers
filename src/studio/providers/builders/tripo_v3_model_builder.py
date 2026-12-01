"""Tripo OpenAPI v3 model generation through the DCC relay.

Tripo 3D models have one endpoint: the DCC relay of the adapter. The
reference image still goes through our OSS pre-upload (addon-backend token)
and Tripo receives the URL the backend hands back in ``urlMap`` as ``input``,
so no extra ``POST /files`` round-trip is needed. The generation call itself
is signed at send time with the Tripo credential carried by the request.
"""

from bpy.app.translations import pgettext as _T
from typing import Any, TYPE_CHECKING

from .base import ProviderRequest, RequestBuilder, RequestData, pre_upload_resource_set_id
from ..oss_uploader import OssUploader
from ...config.model_config import ModelConfig, resolve_dynamic_bounds
from ...core.exception import TripoUnavailableException
from ...core.local_assets import staged_approved_image_paths, validate_local_image_path
from ...core.tripo_multiview import (
    MULTIVIEW_MODE, TEXT_INACTIVE_PARAMS, TEXT_MODE, TEXT_MODEL_ROUTE, VIEW_PARAMETERS,
    check_tripo_reference_requirement, local_reference_paths,
)
from ....logger import logger

if TYPE_CHECKING:
    from ...account.task_auth import TaskAuth

# UI 参数名 → Tripo v3 请求字段(同名), 仅在参数存在时提交。
_OPTIONAL_ENUM_FIELDS = ("orientation", "texture_alignment", "geometry_quality")
# H 系列专属开关; P 系列不定义这些参数, 因而不会出现在 payload 中。
_OPTIONAL_BOOL_FIELDS = ("quad", "smart_low_poly", "generate_parts")
# pre-upload 单文件时 uploadMap 的键; 缺失时取排序后的首个键。
_SINGLE_UPLOAD_KEY = "file"
TripoParamValue = str | int | float | bool | None | list["TripoParamValue"] | dict[str, "TripoParamValue"]


def texture_flags(params: dict[str, Any]) -> tuple[bool, bool]:
    """UI 的 texture_type 三态 → (texture, pbr); PBR 隐含开贴图。"""
    texture_type = params.get("texture_type", "Default")
    return texture_type != "Disable", texture_type == "PBR"


def validate_generate_parts(params: dict[str, Any], texture: bool) -> None:
    """Generate Parts 与贴图 / 四边面 / 智能减面互斥, 提交前给出可读的报错。"""
    if not bool(params.get("generate_parts", False)):
        return
    if texture:
        raise ValueError(
            _T("Generate in Parts requires textures to be disabled. Set Texture Type to Disable.")
        )
    if bool(params.get("quad", False)) or bool(params.get("smart_low_poly", False)):
        raise ValueError(
            _T("Generate in Parts cannot be combined with Quad Mesh or Smart Low Poly.")
        )


class TripoV3ModelBuilder(RequestBuilder):
    """Tripo submission through the relay: OSS upload, face-limit rules and the apiv3 body."""

    PRE_UPLOAD_TYPE_CODE = 1

    def __init__(self) -> None:
        self._oss = OssUploader(self.PRE_UPLOAD_TYPE_CODE, log_tag="Tripo")
        self._multiview_oss = OssUploader(2, log_tag="TripoMultiviewModel")

    def build(self, request: ProviderRequest) -> RequestData:
        # 中转无静态鉴权头, credential.auth 在发送时对最终字节签名; 所选地区没有应用凭据时没有签名器
        credential = request.auth.endpoint
        if credential.auth is None:
            raise TripoUnavailableException()
        params = request.params
        model_config = request.model_config
        action = params.get("__action", model_config.default_action)
        if not model_config.supports_action(action):
            error_msg: str = _T("Action '{action}' not supported for model '{model_name}'.")
            raise ValueError(error_msg.format(action=action, model_name=model_config.model_name))

        endpoint = model_config.get_endpoint()
        tripo_model = str(endpoint.get("model") or "").strip()
        if not tripo_model:
            raise ValueError(
                _T("Tripo model version is not configured for '{model_name}'.").format(
                    model_name=model_config.model_name
                )
            )

        refusal = check_tripo_reference_requirement(model_config, params.get)
        if refusal is not None:
            raise refusal
        if params.get("input_mode") == TEXT_MODE:
            return self._build_text(request, tripo_model)
        if params.get("input_mode") == MULTIVIEW_MODE:
            return self._build_multiview(request, tripo_model)

        image_path = self._get_reference_image_path(params)
        approved = params.get("__approved_local_asset_sha256") or {}
        if front_hash := params.get("__approved_local_image_sha256"):
            approved = {**approved, image_path: front_hash}
        with staged_approved_image_paths([image_path], approved) as paths:
            pre_upload_data = self._request_pre_upload(paths[0], request.auth)
            image_url = self._upload_reference(paths[0], pre_upload_data)

        payload = self.build_payload(params, image_url, tripo_model, model_config)
        url = request.auth.endpoint_url
        logger.info(f"Tripo v3 submit url: {url}")
        logger.info(f"Tripo v3 submit payload: {payload}")

        return RequestData(
            url=url,
            headers=credential.headers(),
            payload=payload,
            method=endpoint.get("method", "POST"),
            timeout=120,
            attach_request_id=False,
            auth=credential.auth,
            resource_set_id=pre_upload_resource_set_id(pre_upload_data),
            retry_on_rate_limit=True,
        )

    @staticmethod
    def _mode_url(request: ProviderRequest, route: str) -> str:
        source_entry = str(request.model_config.get_endpoint().get("entry") or "")
        if not source_entry or not request.auth.endpoint_url.endswith(source_entry):
            raise ValueError("Invalid Tripo model endpoint")
        return request.auth.endpoint_url.removesuffix(source_entry) + route

    def _build_text(self, request: ProviderRequest, tripo_model: str) -> RequestData:
        params = request.params
        payload = self._model_payload(params, tripo_model, request.model_config, text_input=True)
        payload["prompt"] = params["prompt"].strip()
        negative = params.get("negative_prompt")
        if negative and negative.strip():
            payload["negative_prompt"] = negative.strip()
        return RequestData(
            url=self._mode_url(request, TEXT_MODEL_ROUTE),
            headers=request.auth.endpoint.headers(),
            payload=payload,
            method="POST",
            timeout=120,
            attach_request_id=False,
            auth=request.auth.endpoint.auth,
            retry_on_rate_limit=True,
        )

    def _build_multiview(self, request: ProviderRequest, tripo_model: str) -> RequestData:
        url = self._mode_url(request, "generation/multiview-to-model")
        views: list[str] = []
        paths: list[str] = []
        approved = request.params.get("__approved_local_asset_sha256") or {}
        for view, parameter in VIEW_PARAMETERS:
            references = local_reference_paths(request.params.get(parameter))
            if not references:
                continue
            image = validate_local_image_path(references[0])
            if approved and approved.get(image.path.as_posix()) != image.sha256:
                raise ValueError("A local reference image changed after generation was approved")
            if view == "front":
                front_hash = request.params.get("__approved_local_image_sha256")
                if front_hash and front_hash != image.sha256:
                    raise ValueError("The local image changed after generation was approved")
            views.append(view)
            paths.append(image.path.as_posix())
        # Validate incompatible geometry/texture modes before uploading anything.
        payload = self.build_payload(request.params, "", tripo_model, request.model_config)
        with staged_approved_image_paths(paths, approved) as staged_paths:
            urls, resource_set_id = self._upload_multiview(staged_paths, request.auth)
        payload.pop("input")
        payload["inputs"] = [{view: url} for view, url in zip(views, urls)]
        return RequestData(
            url=url,
            headers=request.auth.endpoint.headers(),
            payload=payload,
            method="POST",
            timeout=120,
            attach_request_id=False,
            auth=request.auth.endpoint.auth,
            resource_set_id=resource_set_id,
            retry_on_rate_limit=True,
        )

    def _upload_multiview(self, paths: list[str], auth: "TaskAuth") -> tuple[list[str], int | None]:
        oss = self._multiview_oss
        data = oss.request_pre_upload(
            [oss.guess_file_type(path) for path in paths], auth.backend, f"{auth.backend_base_url}/v1"
        )
        targets = data.get("uploadMap")
        if not isinstance(targets, dict) or len(targets) < len(paths):
            raise ValueError(_T("Tripo uploadMap does not contain a file target."))
        keys = OssUploader.sorted_upload_keys(targets)
        urls: list[str] = []
        for path, key in zip(paths, keys):
            oss.upload_file(path, oss.resolve_object_key(targets[key]), data)
            urls.append(oss.uploaded_url(data, key))
        return urls, pre_upload_resource_set_id(data)

    def _get_reference_image_path(self, params: dict[str, Any]) -> str:
        reference_images = local_reference_paths(params.get("reference_images"))
        for image_path in reference_images:
            if not image_path:
                continue
            asset = validate_local_image_path(image_path)
            approved_sha256 = params.get("__approved_local_image_sha256")
            if approved_sha256 and asset.sha256 != approved_sha256:
                raise ValueError(
                    _T("The local image changed after generation was approved.")
                )
            return asset.path.as_posix()
        raise ValueError(_T("Tripo requires at least one reference image."))

    def _request_pre_upload(
        self,
        image_path: str,
        auth: "TaskAuth",
    ) -> dict[str, Any]:
        # 不从 endpoint 反推 base_url: Tripo 模型的端点是中转, 而 pre-upload 属于我方后端。
        # pre-upload 与 V2/SD2 链路一致, 走我方后端的 {service_base}/v1,
        # 且 resourceCount 为后端必填(缺失会报 -1000 非法参数)。
        file_type = self._oss.guess_file_type(image_path)
        logger.info(f"Tripo pre-upload fileType: {file_type}")
        return self._oss.request_pre_upload(
            [file_type],
            auth.backend,
            f"{auth.backend_base_url}/v1",
        )

    def _upload_reference(self, image_path: str, pre_upload_data: dict[str, Any]) -> str:
        """上传参考图, 返回交给 Tripo 的访问 URL(``urlMap`` 优先, 缺失时回落 bucket 直链)。"""
        upload_map = pre_upload_data.get("uploadMap")
        if not isinstance(upload_map, dict) or not upload_map:
            raise ValueError(_T("Tripo uploadMap does not contain a file target."))
        upload_key = _SINGLE_UPLOAD_KEY
        if upload_key not in upload_map:
            upload_key = OssUploader.sorted_upload_keys(upload_map)[0]

        object_key = self._oss.resolve_object_key(upload_map[upload_key])
        logger.info(f"Tripo OSS upload target: {object_key}")
        self._oss.upload_file(image_path, object_key, pre_upload_data)
        return self._oss.uploaded_url(pre_upload_data, upload_key)

    # 4 个参数: 参数表、图片 URL、Tripo 版本号与模型配置分别由不同环节产出, 合并成对象只会多一层包装。
    def build_payload(
        self,
        params: dict[str, Any],
        image_url: str,
        tripo_model: str,
        model_config: ModelConfig | None = None,
    ) -> dict[str, Any]:
        """Tripo v3 body from UI params; ``model`` is Tripo's own version string."""
        return {"input": image_url, **self._model_payload(params, tripo_model, model_config)}

    def _model_payload(
        self,
        params: dict[str, TripoParamValue],
        tripo_model: str,
        model_config: ModelConfig | None,
        *,
        text_input: bool = False,
    ) -> dict[str, str | int | bool]:
        texture, pbr = texture_flags(params)
        validate_generate_parts(params, texture)

        payload: dict[str, str | int | bool] = {
            "model": tripo_model,
            "face_limit": self._resolve_face_limit(params, model_config),
            "texture": texture,
            "pbr": pbr,
        }
        if texture or not text_input:
            payload["texture_quality"] = "detailed" if params.get("texture_quality") == "detailed" else "standard"
        payload["auto_size"] = params.get("auto_size", "Enable") == "Enable"
        for field in _OPTIONAL_ENUM_FIELDS:
            if text_input and field in TEXT_INACTIVE_PARAMS:
                continue
            value = params.get(field)
            if value:
                payload[field] = str(value)
        for field in _OPTIONAL_BOOL_FIELDS:
            if field in params:
                payload[field] = bool(params[field])
        return payload

    def _resolve_face_limit(self, params: dict[str, Any], model_config: ModelConfig | None) -> int:
        try:
            face_limit = int(params.get("face_limit", 500))
        except (TypeError, ValueError):
            face_limit = 500

        param_def = model_config.get_parameter("face_limit") if model_config is not None else None
        if not isinstance(param_def, dict):
            return face_limit

        # 与 UI 面数滑条共用同一份 dynamic_bounds 规则。
        minimum, maximum = resolve_dynamic_bounds(param_def, params.get)
        clamped = face_limit
        if isinstance(minimum, int):
            clamped = max(minimum, clamped)
        if isinstance(maximum, int):
            clamped = min(maximum, clamped)
        if clamped != face_limit:
            logger.info(f"Tripo face_limit clamped to model bounds: {face_limit} -> {clamped}")
        return clamped
