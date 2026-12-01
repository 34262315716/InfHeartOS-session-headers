"""Release feed of the addon backend, independent of the installed folder name.

``GET /v2/sys/version/history`` lists the PUBLISHED InfHeartOS releases (newest
first, the latest included) under the unified ``{code, data}`` wrapper. Each
release carries its own download address, size, SHA-256 and release notes, so
the feed alone drives both the update check and the cumulative changelog.
"""

import re
from urllib.parse import urlencode


PACKAGE_NAME = "InfHeartOS"
# Releases newer than the installation are all shown; older ones only fill "Show all".
HISTORY_PAGE_SIZE = 20
MAX_RELEASE_BYTES = 524288000
_SHA256 = re.compile(r"[0-9a-f]{64}")


def version_url(base_url: str) -> str:
    return f"{base_url.rstrip('/')}/v2/sys/version/history?{urlencode({'page': 1, 'pageSize': HISTORY_PAGE_SIZE})}"


def version_tuple(version: str) -> tuple[int, ...]:
    if not isinstance(version, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("Update version must use major.minor.patch")
    return tuple(int(part) for part in version.split("."))


def validate_version_response(response: dict) -> dict:
    """Return the page ``data`` of a successful history reply."""
    if not isinstance(response, dict) or response.get("code") != 0:
        message = response.get("errMsg") if isinstance(response, dict) else ""
        raise ValueError(message if isinstance(message, str) and message else
                         "Update server did not return a successful response")
    data = response.get("data")
    if not isinstance(data, dict) or not isinstance(data.get("list"), list):
        raise ValueError("Update response is missing its version list")
    return data


def valid_release(entry: object) -> bool:
    """Only an entry that can be downloaded and verified counts as a release.

    ``sha256`` is null only for releases migrated before digests existed; they
    still show in the changelog but are never offered for installation.
    """
    if not isinstance(entry, dict):
        return False
    try:
        version_tuple(entry.get("version", ""))
    except ValueError:
        return False
    size = entry.get("fileSize")
    url = entry.get("downloadUrl")
    digest = entry.get("sha256")
    return (isinstance(size, int) and not isinstance(size, bool) and 0 < size <= MAX_RELEASE_BYTES
            and isinstance(url, str) and url.startswith("https://")
            and (digest is None or isinstance(digest, str) and _SHA256.fullmatch(digest) is not None)
            and isinstance(entry.get("releaseNotes", ""), (str, type(None)))
            # Servers before the flag existed omit it; any other non-boolean is a broken entry.
            and isinstance(entry.get("forceUpdate", False), bool))


def installable_release(entry: object) -> bool:
    return valid_release(entry) and entry["sha256"] is not None


def published_releases(releases: list) -> list[dict]:
    """Valid releases ordered newest first by numeric version."""
    return sorted((entry for entry in releases if valid_release(entry)),
                  key=lambda entry: version_tuple(entry["version"]), reverse=True)


def latest_published_version(releases: list) -> dict | None:
    """Choose the newest installable release regardless of Blender version metadata."""
    return next((entry for entry in published_releases(releases) if entry["sha256"] is not None), None)


def force_update_required(releases: list, installed: tuple[int, ...]) -> bool:
    """A release the installation skipped over was marked as a required update.

    The flag belongs to its own version only. Releases newer than the installable
    latest are left out, since installing the offered version cannot satisfy them.
    """
    latest = latest_published_version(releases)
    if latest is None:
        return False
    ceiling = version_tuple(latest["version"])
    return any(installed < version_tuple(entry["version"]) <= ceiling and entry.get("forceUpdate") is True
               for entry in published_releases(releases))
