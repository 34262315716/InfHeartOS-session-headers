"""Single image to four views, using the official Tripo task lifecycle."""

from __future__ import annotations

from .base import ProviderRequest, RequestBuilder, RequestData
from .tripo_v3_image_builder import upload_tripo_references
from ..oss_uploader import OssUploader
from ...core.exception import TranslatableParameterValidationException, TripoUnavailableException
from ...core.local_assets import staged_approved_image_paths, validate_local_image_path
from ...core.splat import parse_splat_seed
from ...core.tripo_multiview import check_tripo_reference_requirement, local_reference_paths


class TripoV3MultiviewImageBuilder(RequestBuilder):
    upload_log_tag = "TripoMultiview"
    def __init__(self) -> None:
        self._oss = OssUploader(2, log_tag=self.upload_log_tag)

    def build(self, request: ProviderRequest) -> RequestData:
        credential = request.auth.endpoint
        if credential.auth is None:
            raise TripoUnavailableException()
        refusal = check_tripo_reference_requirement(request.model_config, request.params.get)
        if refusal is not None:
            raise refusal
        if not request.model_config.supports_action(request.params.get("__action", request.model_config.default_action)):
            raise ValueError("Unsupported Tripo action")
        paths = local_reference_paths(request.params.get("reference_images"))
        image = validate_local_image_path(paths[0])
        approved = request.params.get("__approved_local_asset_sha256") or {}
        if approved and approved.get(image.path.as_posix()) != image.sha256:
            raise TranslatableParameterValidationException("A local reference image changed after generation was approved")
        with staged_approved_image_paths([image.path.as_posix()], approved) as paths:
            uploaded = upload_tripo_references(self._oss, paths, request.auth, prepare_shape=False)
        return RequestData(
            url=request.auth.endpoint_url,
            headers=credential.headers(),
            payload=self._payload(request, uploaded.urls[0]),
            method="POST",
            timeout=120,
            attach_request_id=False,
            auth=credential.auth,
            resource_set_id=uploaded.resource_set_id,
            retry_on_rate_limit=True,
        )

    def _payload(self, request: ProviderRequest, url: str) -> dict[str, str | int]:
        return {"input": url}


class TripoV3SplatBuilder(TripoV3MultiviewImageBuilder):
    upload_log_tag = "TripoSplat"

    def _payload(self, request: ProviderRequest, url: str) -> dict[str, str | int]:
        seed = parse_splat_seed(request.params.get("model_seed"))
        return {"input": url} if seed is None else {"input": url, "model_seed": seed}
