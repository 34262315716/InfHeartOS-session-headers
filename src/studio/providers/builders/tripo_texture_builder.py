"""Submit one retexture through the DCC relay. Status and files belong to DCC history."""
from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import TemporaryFile
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from requests import RequestException

from .base import ProviderRequest, RequestBuilder, RequestData
from .tripo_v3_image_builder import upload_tripo_references
from ..oss_uploader import OssUploader
from ...account.tripo_dcc.relay_errors import raise_for_tripo_error
from ...core.local_assets import staged_approved_image_paths
from ...core.retexture_request import (DEFAULT_TEXTURE_ALIGNMENT, DEFAULT_TEXTURE_QUALITY, MAX_MODEL_BYTES,
                                       TEXTURE_VERSION, TEXTURE_VIEWS, TextureGuidance,
                                       validate_texture_alignment, validate_texture_quality)
from ....network import get_signed_session

if TYPE_CHECKING:
    from ...account.task_auth import TaskAuth


def _upload_model(path: Path, digest: str, auth: TaskAuth) -> str:
    # Upload exactly the approved bytes, even if the original changes during the PUT.
    with TemporaryFile() as frozen, path.open("rb") as source:
        sha = hashlib.sha256()
        size = 0
        for block in iter(lambda: source.read(1024 * 1024), b""):
            size += len(block)
            if size > MAX_MODEL_BYTES:
                raise ValueError("Choose a GLB model up to 150 MB")
            sha.update(block)
            frozen.write(block)
        if sha.hexdigest() != digest:
            raise ValueError("The model changed after the texture quote")
        frozen.seek(0)
        if frozen.read(8) != b"glTF\x02\x00\x00\x00":
            raise ValueError("The model is not a valid GLB")
        frozen.seek(0)
        endpoint = auth.endpoint_url.removesuffix("/models/texture") + "/files/presign"
        with get_signed_session() as session:
            reply = session.post(endpoint, json={"format": "glb"}, headers=auth.endpoint.headers(),
                                 auth=auth.endpoint.auth, timeout=(10, 40), allow_redirects=False)
            body = reply.json()
            raise_for_tripo_error(reply.status_code, body, reply.headers.get("Retry-After"))
            data = body.get("data") or {}
            url, token = data.get("presigned_url"), data.get("file_token")
            if not isinstance(url, str) or urlsplit(url).scheme != "https" or not isinstance(token, str) or not token:
                raise ValueError("Tripo did not return a valid model upload ticket")
            # The storage PUT has no DCC headers, API key, or replay of a billable request.
            uploaded = session.put(url, data=frozen, headers={"Content-Type": "application/octet-stream"},
                                   timeout=(10, 120), allow_redirects=False)
            if not 200 <= uploaded.status_code < 300:
                raise ValueError(f"Model upload failed (HTTP {uploaded.status_code})")
            return token


class TripoTextureBuilder(RequestBuilder):
    def build(self, request: ProviderRequest) -> RequestData:
        auth = request.auth
        if auth.endpoint.auth is None or not auth.endpoint_url.endswith("/models/texture"):
            raise ValueError("Tripo texture generation requires the signed DCC route")
        params = request.params
        quality = validate_texture_quality(params.get("texture_quality", DEFAULT_TEXTURE_QUALITY))
        alignment = validate_texture_alignment(params.get("texture_alignment", DEFAULT_TEXTURE_ALIGNMENT))
        prompt = TextureGuidance.from_params(params)
        if reason := prompt.validation_error():
            raise ValueError(reason)
        source = params["source_task"]
        urls: dict[str, str] = {}
        resource_set_id = None
        try:
            references = [reference.path for reference in prompt.references]
            with staged_approved_image_paths(references, params.get("__approved_local_asset_sha256")) as paths:
                if not source:
                    source = _upload_model(Path(params["source_model"]), params["__approved_local_model_sha256"], auth)
                if paths:
                    uploaded = upload_tripo_references(OssUploader(2, log_tag="Retexture"), paths, auth, prepare_shape=False)
                    urls = {reference.slot: url for reference, url in zip(prompt.references, uploaded.urls, strict=True)}
                    resource_set_id = uploaded.resource_set_id
        except RequestException:
            # No billable POST has been made. Avoid UNKNOWN status and signed storage URLs in error logs.
            raise ValueError("Could not upload the texture inputs. Review and try again.") from None
        if prompt.mode == "text":
            guidance = {"text": prompt.prompt}
            if "style_image" in urls:
                guidance["style_image"] = {"url": urls["style_image"]}
        elif prompt.mode == "image":
            guidance = {"image": {"url": urls["image"]}}
        elif prompt.images_format == "positional":
            guidance = {"images": [urls.get(view) for view in TEXTURE_VIEWS]}
        else:
            guidance = {"images": [{view: urls[view]} for view in TEXTURE_VIEWS if view in urls]}
        return RequestData(url=auth.endpoint_url, headers=auth.endpoint.headers(), auth=auth.endpoint.auth,
                           payload={"input": source, "model": TEXTURE_VERSION, "pbr": True,
                                    "texture_quality": quality, "texture_alignment": alignment, "texture_prompt": guidance},
                           timeout=120, attach_request_id=False, resource_set_id=resource_set_id)
