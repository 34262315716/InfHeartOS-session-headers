"""Stream a remote generation result into its final path atomically."""

import os
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from requests import HTTPError, RequestException, Session

from .splat import SPLAT_EXTENSION


class ResultDownloadError(ValueError):
    pass


def download_result_file(
    session: Session,
    url: str,
    destination: Path,
    *,
    byte_limit: int | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> tuple[Path, str]:
    if cancelled is not None and cancelled():
        raise ResultDownloadError("Asset preparation was cancelled")
    location = urlsplit(url)
    if location.scheme not in {"http", "https"} or not location.hostname:
        raise ResultDownloadError("History resource URL is invalid")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.part")
    response = session.get(url, stream=True, timeout=(10, 120))
    try:
        response.raise_for_status()
        content_type = str(response.headers.get("Content-Type") or "")
        response_type = content_type.partition(";")[0].strip().lower()
        if destination.suffix == SPLAT_EXTENSION and (
            response_type.startswith(("text/", "image/", "video/")) or response_type == "application/json"
        ):
            raise ResultDownloadError("The service returned no Gaussian Splat result")
        size = 0
        with temporary.open("xb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if cancelled is not None and cancelled():
                    raise ResultDownloadError("Asset preparation was cancelled")
                if not chunk:
                    continue
                size += len(chunk)
                if byte_limit is not None and size > byte_limit:
                    raise ResultDownloadError("History preview is too large")
                handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        if size <= 0:
            raise ResultDownloadError("History resource is empty")
        if cancelled is not None and cancelled():
            raise ResultDownloadError("Asset preparation was cancelled")
        os.replace(temporary, destination)
        return destination, content_type
    finally:
        response.close()
        temporary.unlink(missing_ok=True)


def download_splat_file(session: Session, url: str, destination: Path, *,
                        cancelled: Callable[[], bool] | None = None) -> Path:
    """Report download failures without logging the signed resource URL."""
    try:
        path, _content_type = download_result_file(session, url, destination, cancelled=cancelled)
        return path
    except HTTPError as error:
        code = error.response.status_code if error.response is not None else "unknown"
        raise ResultDownloadError(f"Gaussian Splat download failed (HTTP {code})") from None
    except RequestException:
        raise ResultDownloadError("Gaussian Splat download failed") from None
