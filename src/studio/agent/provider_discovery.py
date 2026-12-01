"""OpenAI-compatible provider model discovery."""

from __future__ import annotations

import json

import requests

from ...network import get_session


_MAX_RESPONSE_BYTES = 4 * 1024 * 1024
_ERROR_DETAIL_BYTES = 16 * 1024


class ProviderDiscoveryError(RuntimeError):
    pass


def fetch_openai_model_ids(
    base_url: str,
    api_key: str,
    *,
    timeout: float = 20.0,
) -> list[str]:
    """Fetch model IDs from an OpenAI-compatible ``GET /models`` endpoint."""

    return [entry["id"] for entry in fetch_openai_models(base_url, api_key, timeout=timeout)]


def fetch_openai_models(
    base_url: str, api_key: str, *, timeout: float = 20.0,
) -> list[dict]:
    """Fetch a bounded catalog, retaining only identity and token capabilities."""

    url = str(base_url).strip().rstrip("/") + "/models"
    key = str(api_key).strip()
    if not url.startswith(("http://", "https://")):
        raise ProviderDiscoveryError("Base URL must start with http:// or https://")
    if not key:
        raise ProviderDiscoveryError("API key cannot be empty")

    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {key}",
        "User-Agent": "BlenderAIStudio/AgentModelDiscovery",
    }
    try:
        with get_session() as session:
            with session.get(
                url,
                headers=headers,
                timeout=timeout,
                stream=True,
            ) as response:
                if response.status_code != 200:
                    detail = _http_error_detail(response)
                    suffix = f": {detail}" if detail else ""
                    raise ProviderDiscoveryError(
                        f"Model discovery failed (HTTP {response.status_code}){suffix}"
                    )
                payload = _read_limited(response, _MAX_RESPONSE_BYTES)
    except ProviderDiscoveryError:
        raise
    except (requests.RequestException, TimeoutError, OSError) as exc:
        raise ProviderDiscoveryError(
            f"Model discovery request failed: {exc}"
        ) from exc

    if len(payload) > _MAX_RESPONSE_BYTES:
        raise ProviderDiscoveryError("Model discovery response is too large")
    try:
        data = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ProviderDiscoveryError("Model discovery returned invalid JSON") from exc
    entries = data.get("data") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        raise ProviderDiscoveryError("Model discovery response has no 'data' array")

    models: dict[str, dict] = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            continue
        identifier = entry["id"].strip()
        if not identifier:
            continue
        model = models.setdefault(identifier, {"id": identifier})
        top_provider = entry.get("top_provider")
        route = top_provider if isinstance(top_provider, dict) else {}
        for key, values in (
            ("context_window", (entry.get("context_window"), entry.get("context_length"), route.get("context_length"))),
            ("max_output_tokens", (entry.get("max_output_tokens"), entry.get("max_completion_tokens"), route.get("max_completion_tokens"))),
        ):
            valid = [value for value in values if type(value) is int and value > 0]
            if valid:
                model[key] = min(valid)
    if not models:
        raise ProviderDiscoveryError("No models were returned by the provider")
    return [models[key] for key in sorted(models, key=str.casefold)]


def _read_limited(response: requests.Response, limit: int) -> bytes:
    payload = bytearray()
    for chunk in response.iter_content(chunk_size=64 * 1024):
        if not chunk:
            continue
        remaining = limit + 1 - len(payload)
        payload.extend(chunk[:remaining])
        if len(payload) > limit:
            break
    return bytes(payload)


def _http_error_detail(response: requests.Response) -> str:
    try:
        payload = _read_limited(response, _ERROR_DETAIL_BYTES)
        data = json.loads(payload.decode("utf-8"))
    except (requests.RequestException, OSError, UnicodeDecodeError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    error = data.get("error")
    if isinstance(error, dict):
        message = error.get("message")
    else:
        message = error
    return str(message).strip()[:500] if message else ""
