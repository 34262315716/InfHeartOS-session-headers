"""Online generation history API and durable media cache.

The API list is account-owned remote state.  Only explicitly pulled results are
projected into the blend-file history; previews stay in the user-data cache.
"""

from __future__ import annotations

import hashlib
import math
import mimetypes
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, TYPE_CHECKING
from urllib.parse import urlsplit
from uuid import uuid4

from ...account.backend_errors import backend_error
from ...account.session_scope import SessionScope
from ...account.task_history import parse_credits_consumed
from ...account.task_query import MAX_QUERIES_PER_REQUEST, TaskQuery, normalize_task_type
from ...core.result_download import ResultDownloadError, download_result_file, download_splat_file
from ...core.splat import SPLAT_EXTENSION, SPLAT_MIME, TRIPO_SPLAT_MODEL, TRIPO_SPLAT_MODEL_NAME, TRIPO_SPLAT_TASK, is_splat_path
from ....network import get_session, get_signed_session

if TYPE_CHECKING:
    from ...account.credential import Credential
    from ...core.exception import StudioException


_PREVIEW_EXTENSIONS = {
    "IMAGE": ".webp",
    "VIDEO": ".webp",
    "MODEL": ".webp",
}
_RESULT_MIME_TYPES = {
    "TEXT": "text/plain",
    "IMAGE": "image/png",
    "VIDEO": "video/mp4",
    "MODEL": "model/glb",
    "AUDIO": "audio/mpeg",
}
_RESULT_EXTENSIONS = {
    "TEXT": ".txt",
    "IMAGE": ".png",
    "VIDEO": ".mp4",
    "MODEL": ".glb",
    "AUDIO": ".mp3",
}
_RESULT_MIME_PREFIXES = {
    "TEXT": "text/",
    "IMAGE": "image/",
    "VIDEO": "video/",
    "MODEL": "model/",
    "AUDIO": "audio/",
}
_API_RESULT_TYPES = {
    "API_MART_IMAGE": "IMAGE",
    "TRIPO_IMAGE": "IMAGE",
    "API_MART_VIDEO": "VIDEO",
    "TRIPO_MODEL": "MODEL",
    "TEXT_CHAT_SYNC": "TEXT",
}
_SUFFIX_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
    ".glb": "model/glb",
    ".gltf": "model/gltf+json",
    ".fbx": "model/fbx",
    ".obj": "model/obj",
    ".blend": "model/blend",
    ".usdz": "model/usdz",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
}
_ALLOWED_SUFFIXES = {
    "IMAGE": {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"},
    "VIDEO": {".mp4", ".mov", ".webm", ".mkv", ".avi"},
    "MODEL": {".glb", ".gltf", ".fbx", ".obj", ".blend", ".usdz"},
    "AUDIO": {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac"},
}
_PREVIEW_BYTE_LIMITS = {
    "IMAGE": 32 * 1024 * 1024,
    "VIDEO": 512 * 1024 * 1024,
}


class OnlineHistoryError(RuntimeError):
    """A rejected or malformed online-history request.

    ``backend_error`` is the studio exception the backend's business envelope
    stands for (``None`` for malformed payloads), so the window can end the
    session on a ``-4`` reply or treat ``-3/-6010`` as transient without
    parsing the message text.
    """

    def __init__(self, message: str, backend_error: "StudioException | None" = None) -> None:
        super().__init__(message)
        self.backend_error = backend_error


@dataclass(frozen=True)
class OnlineHistoryItem:
    req_id: str
    api_type: str
    model_id: str
    model_display_name: str
    coin_price: int | float
    state: str
    used_time: int
    message: str
    create_time: str
    preview_url: str
    preview_type: str
    # Listed tasks are already stored by the service, so the detail lookup needs only
    # ``req_id``; vendor fields are kept only if a list item ever reports them.
    task_id: str = ""
    task_type: str = ""
    scope: SessionScope | None = None
    result_type: str = ""
    credits_consumed: int | float | None = None

    @property
    def is_splat(self) -> bool:
        return self.result_type == "SPLAT"

    @property
    def query(self) -> TaskQuery:
        return TaskQuery(self.req_id, self.task_id, self.task_type, scope=self.scope)


@dataclass(frozen=True)
class OnlineHistoryPage:
    items: tuple[OnlineHistoryItem, ...]
    total: int
    page: int
    page_size: int


def _business_data(payload: object) -> dict:
    if not isinstance(payload, dict):
        raise OnlineHistoryError("History service returned invalid JSON")
    if payload.get("code") != 0:
        message = str(payload.get("errMsg") or "History request was rejected")
        raise OnlineHistoryError(message, backend_error(payload))
    data = payload.get("data")
    if not isinstance(data, dict):
        raise OnlineHistoryError("History service returned invalid data")
    return data


def history_cost(value: int | float | str | None) -> int | float:
    """Keep fractional server costs and legacy numeric strings; invalid costs become zero."""
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return 0
    if not isinstance(value, float) or not math.isfinite(value) or value < 0:
        return 0
    return value


def parse_history_page(payload: object) -> OnlineHistoryPage:
    data = _business_data(payload)
    raw_items = data.get("list")
    if not isinstance(raw_items, list):
        raise OnlineHistoryError("History service returned an invalid item list")
    items: list[OnlineHistoryItem] = []
    for raw in raw_items:
        if not isinstance(raw, dict) or not str(raw.get("reqId") or "").strip():
            continue
        preview_url = str(raw.get("previewUrl") or "")
        api_type = str(raw.get("apiType") or "")
        model_id = str(raw.get("modelId") or "")
        is_splat = api_type == "TRIPO_MODEL" and (
            is_splat_path(preview_url) or model_id in {TRIPO_SPLAT_MODEL, TRIPO_SPLAT_TASK, TRIPO_SPLAT_MODEL_NAME}
        )
        items.append(
            OnlineHistoryItem(
                req_id=str(raw["reqId"]),
                api_type=api_type,
                model_id=model_id,
                model_display_name=str(raw.get("modelDisplayName") or ""),
                coin_price=history_cost(raw.get("coinPrice")),
                state=str(raw.get("state") or "UNKNOWN").upper(),
                used_time=max(0, int(raw.get("usedTime") or 0)),
                message=str(raw.get("msg") or ""),
                create_time=str(raw.get("createTime") or ""),
                preview_url=preview_url,
                preview_type=str(raw.get("previewType") or "UNKNOWN").upper(),
                task_id=str(raw.get("task_id") or raw.get("taskId") or ""),
                task_type=normalize_task_type(str(raw.get("type") or "")),
                result_type="SPLAT" if is_splat else "",
                credits_consumed=parse_credits_consumed(raw.get("creditsConsumed")),
            )
        )
    return OnlineHistoryPage(
        items=tuple(items),
        total=max(0, int(data.get("total") or 0)),
        page=max(1, int(data.get("page") or 1)),
        page_size=max(1, int(data.get("pageSize") or 20)),
    )


def parse_history_detail(payload: object, query: TaskQuery) -> tuple[dict, ...]:
    data = _business_data(payload)
    detail = data.get(query.response_key)
    if not isinstance(detail, dict):
        raise OnlineHistoryError("The generation is no longer available")
    if str(detail.get("state") or "UNKNOWN").upper() != "SUCCESS":
        raise OnlineHistoryError(str(detail.get("msg") or "Generation is not complete"))
    inline_data = detail.get("inline_data")
    if inline_data is None:
        # Compatibility with a briefly deployed camelCase response.  The
        # published v2 contract remains inline_data.
        inline_data = detail.get("inlineData")
    if inline_data is None:
        return ()
    if not isinstance(inline_data, list):
        raise OnlineHistoryError("The generation returned invalid result data")
    return tuple(value for value in inline_data if isinstance(value, dict))


def fetch_history_page(
    base_url: str,
    credential: Credential,
    page: int = 1,
    page_size: int = 20,
    *,
    state: str = "SUCCESS",
    gen_type: str = "",
) -> OnlineHistoryPage:
    if not credential:
        raise OnlineHistoryError("Sign in to view generation history")
    params: dict[str, object] = {
        "page": max(1, page),
        "pageSize": min(50, max(1, page_size)),
    }
    if state:
        params["state"] = state
    if gen_type:
        params["genType"] = gen_type
    response = get_signed_session().get(
        f"{base_url.rstrip('/')}/v2/history/list",
        headers=credential.headers(),
        auth=credential.auth,
        params=params,
        timeout=(10, 30),
    )
    response.raise_for_status()
    return parse_history_page(response.json())


def identify_splat_rows(
    base_url: str,
    credential: Credential,
    items: tuple[OnlineHistoryItem, ...],
    known_splat_ids: frozenset[str],
    *,
    cancelled: Callable[[], bool] | None = None,
) -> tuple[OnlineHistoryItem, ...]:
    """DCC stores Splat under TRIPO_MODEL. A detail can supply a missing list URL."""
    splat_ids = set(known_splat_ids)
    ambiguous = [
        item for item in items
        if item.api_type == "TRIPO_MODEL" and item.state == "SUCCESS"
        and not (item.is_splat or item.req_id in splat_ids)
        and not (item.preview_type == "MODEL" and item.preview_url
                 and Path(urlsplit(item.preview_url).path).suffix.lower() in _ALLOWED_SUFFIXES["MODEL"])
    ]
    for start in range(0, len(ambiguous), MAX_QUERIES_PER_REQUEST):
        if cancelled is not None and cancelled():
            return ()
        batch = ambiguous[start:start + MAX_QUERIES_PER_REQUEST]
        response = get_signed_session().post(
            f"{base_url.rstrip('/')}/v2/history",
            headers=credential.headers(),
            auth=credential.auth,
            json=[{"reqId": item.req_id} for item in batch],
            timeout=(10, 30),
        )
        response.raise_for_status()
        details = _business_data(response.json())
        for item in batch:
            detail = details.get(item.req_id)
            if not isinstance(detail, dict):
                continue
            resources = detail.get("inline_data") or detail.get("inlineData") or ()
            if isinstance(resources, (list, tuple)) and any(
                str(row.get("type", "")).upper() == "MODEL"
                and is_splat_path(str(row.get("content") or ""))
                for row in resources if isinstance(row, dict)
            ):
                splat_ids.add(item.req_id)
    return tuple(replace(item, result_type="SPLAT")
                 if item.api_type == "TRIPO_MODEL" and item.req_id in splat_ids else item for item in items)


def fetch_model_history_rows(
    base_url: str,
    credential: Credential,
    *,
    state: str,
    known_splat_ids: frozenset[str],
    cancelled: Callable[[], bool],
) -> tuple[OnlineHistoryItem, ...]:
    """Read the shared DCC model group once so local filters have exact page counts."""
    rows: dict[str, OnlineHistoryItem] = {}
    page = 1
    while not cancelled():
        result = fetch_history_page(base_url, credential, page, 50, state=state, gen_type="MODEL")
        rows.update((item.req_id, item) for item in result.items)
        if not result.items or page * result.page_size >= result.total:
            return identify_splat_rows(base_url, credential, tuple(rows.values()), known_splat_ids, cancelled=cancelled)
        page += 1
    return ()


def filtered_model_history_page(
    rows: tuple[OnlineHistoryItem, ...], page: int, page_size: int, *, splats: bool
) -> OnlineHistoryPage:
    items = tuple(item for item in rows if item.is_splat == splats)
    page = clamp_history_page(page, max(1, (len(items) + page_size - 1) // page_size))
    start = (page - 1) * page_size
    return OnlineHistoryPage(items[start:start + page_size], len(items), page, page_size)


def fetch_history_detail(base_url: str, credential: Credential, query: TaskQuery) -> tuple[dict, ...]:
    if not credential:
        raise OnlineHistoryError("Sign in to pull generation results")
    # POST carries the query list; some proxies drop a GET body.
    response = get_signed_session().post(
        f"{base_url.rstrip('/')}/v2/history",
        headers=credential.headers(),
        auth=credential.auth,
        json=[query.payload()],
        timeout=(10, 60),
    )
    response.raise_for_status()
    return parse_history_detail(response.json(), query)


def _cache_key(req_id: str) -> str:
    return hashlib.sha256(req_id.encode("utf-8")).hexdigest()[:24]


def _safe_suffix(url: str, media_type: str, content_type: str = "") -> str:
    suffix = Path(urlsplit(url).path).suffix.lower()
    allowed = _ALLOWED_SUFFIXES.get(media_type, set())
    if suffix in allowed:
        return suffix
    mime = content_type.partition(";")[0].strip().lower()
    guessed = mimetypes.guess_extension(mime) if mime else None
    if guessed and (not allowed or guessed in allowed):
        return guessed
    return _RESULT_EXTENSIONS.get(media_type, ".bin")


def _resolved_mime(media_type: str, content_type: str, destination: Path) -> str:
    expected_prefix = _RESULT_MIME_PREFIXES.get(media_type, "")
    http_mime = content_type.partition(";")[0].strip().lower()
    if expected_prefix and http_mime.startswith(expected_prefix):
        return http_mime
    suffix_mime = _SUFFIX_MIME_TYPES.get(destination.suffix.lower(), "")
    if expected_prefix and suffix_mime.startswith(expected_prefix):
        return suffix_mime
    return _RESULT_MIME_TYPES.get(media_type, "application/octet-stream")


def history_results_with_list_fallback(
    inline_data: tuple[dict, ...], item: OnlineHistoryItem
) -> tuple[dict, ...]:
    """Use the list preview only when it is also the missing primary result."""
    expected_type = _API_RESULT_TYPES.get(item.api_type, "")
    values = tuple(
        value
        for value in inline_data
        if str(value.get("content") or "").strip()
    )
    present_types = {str(value.get("type") or "").upper() for value in values}
    if (
        expected_type
        and expected_type not in present_types
        and item.preview_type == expected_type
        and item.preview_url
    ):
        values += ({"type": expected_type, "content": item.preview_url},)
    return values


def generation_prompt(inline_data: tuple[dict, ...], api_type: str) -> str:
    """Recover the prompt exposed as TEXT alongside non-text generation output."""
    if api_type == "TEXT_CHAT_SYNC":
        return ""
    for value in inline_data:
        if str(value.get("type") or "").upper() == "TEXT":
            return str(value.get("content") or "").strip()
    return ""


def validate_primary_result(outputs: list[tuple[str, str]], api_type: str, *, expect_splat: bool = False) -> None:
    expected_type = _API_RESULT_TYPES.get(api_type, "")
    if (expect_splat or expected_type == "MODEL") and any(is_splat_path(path) for _mime, path in outputs):
        return
    if expect_splat:
        raise OnlineHistoryError("The service returned no Gaussian Splat result")
    expected_prefix = _RESULT_MIME_PREFIXES.get(expected_type, "")
    if not expected_prefix or any(mime.startswith(expected_prefix) for mime, _path in outputs):
        return
    label = {
        "IMAGE": "image",
        "VIDEO": "video",
        "MODEL": "model",
        "TEXT": "text",
    }.get(expected_type, "downloadable")
    raise OnlineHistoryError(f"The service returned no {label} result for this generation")


def local_history_is_complete(
    outputs: list[tuple[str, str]],
    api_type: str,
    prompt: str,
    *,
    require_prompt: bool = True,
    expect_splat: bool = False,
) -> bool:
    expected_type = _API_RESULT_TYPES.get(api_type, "")
    if (expect_splat or expected_type == "MODEL") and any(is_splat_path(path) for _mime, path in outputs):
        return True
    if expect_splat:
        return False
    expected_prefix = _RESULT_MIME_PREFIXES.get(expected_type, "")
    if not expected_prefix or not any(mime.startswith(expected_prefix) for mime, _path in outputs):
        return False
    if expected_type == "MODEL" and not any(mime.startswith("image/") for mime, _path in outputs):
        return False
    if require_prompt and expected_type in {"IMAGE", "VIDEO"} and not str(prompt).strip():
        return False
    return True


def clamp_history_page(value: int, total_pages: int) -> int:
    return min(max(1, int(value)), max(1, int(total_pages)))


def resolve_history_page_input(value: str, current_page: int, total_pages: int) -> int:
    try:
        requested = int(value)
    except (TypeError, ValueError):
        requested = current_page
    return clamp_history_page(requested, total_pages)


def _download_atomic(
    url: str,
    destination: Path,
    *,
    byte_limit: int | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> tuple[Path, str]:
    try:
        return download_result_file(get_session(), url, destination, byte_limit=byte_limit, cancelled=cancelled)
    except ResultDownloadError as error:
        raise OnlineHistoryError(str(error)) from error


def cache_preview(item: OnlineHistoryItem, cache_root: Path) -> Path | None:
    if (
        not item.preview_url
        or item.state != "SUCCESS"
        or item.preview_type not in _PREVIEW_BYTE_LIMITS
    ):
        return None
    suffix = _safe_suffix(item.preview_url, item.preview_type)
    destination = Path(cache_root) / "previews" / f"{_cache_key(item.query.identity)}{suffix}"
    if destination.is_file() and destination.stat().st_size > 0:
        return destination
    path, _content_type = _download_atomic(
        item.preview_url,
        destination,
        byte_limit=_PREVIEW_BYTE_LIMITS[item.preview_type],
    )
    return path


def materialize_results(
    inline_data: tuple[dict, ...],
    req_id: str,
    cache_root: Path,
    *,
    cancelled: Callable[[], bool] | None = None,
    scope: SessionScope | None = None,
    expect_splat: bool = False,
) -> list[tuple[str, str]]:
    output_dir = Path(cache_root) / "results" / _cache_key(TaskQuery(req_id, scope=scope).identity)
    outputs: list[tuple[str, str]] = []
    for index, raw in enumerate(inline_data):
        if cancelled is not None and cancelled():
            raise OnlineHistoryError("Asset preparation was cancelled")
        media_type = str(raw.get("type") or "UNKNOWN").upper()
        content = str(raw.get("content") or "")
        if not content:
            continue
        default_mime = _RESULT_MIME_TYPES.get(media_type, "application/octet-stream")
        if media_type == "TEXT":
            destination = output_dir / f"{index:02d}.txt"
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.part")
                try:
                    temporary.write_text(content, encoding="utf-8")
                    os.replace(temporary, destination)
                finally:
                    temporary.unlink(missing_ok=True)
            outputs.append((default_mime, destination.as_posix()))
            continue
        splat = media_type == "MODEL" and is_splat_path(content, expected=expect_splat)
        suffix = SPLAT_EXTENSION if splat else _safe_suffix(content, media_type)
        destination = output_dir / f"{index:02d}{suffix}"
        content_type = ""
        if not destination.is_file() or destination.stat().st_size <= 0:
            if splat:
                try:
                    destination = download_splat_file(get_session(), content, destination, cancelled=cancelled)
                except ResultDownloadError as error:
                    raise OnlineHistoryError(str(error)) from error
            else:
                destination, content_type = _download_atomic(content, destination, cancelled=cancelled)
        mime = SPLAT_MIME if splat else _resolved_mime(media_type, content_type, destination)
        outputs.append((mime, destination.as_posix()))
    if not outputs:
        raise OnlineHistoryError("The generation has no supported results")
    return outputs


def cached_preview_output(item: OnlineHistoryItem, cache_root: Path) -> tuple[str, str] | None:
    if item.preview_type != "IMAGE":
        return None
    path = cache_preview(item, cache_root)
    if path is None:
        return None
    return (_resolved_mime("IMAGE", "", path), path.as_posix())
