"""Safe portraits; failure handling reads cached state instead of probing files."""
from __future__ import annotations

import os
import re
import time
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import current_thread, main_thread
from collections import OrderedDict
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .texture import LoadingState, TexturePool


_RETRY_SECONDS = 5.0
_MAX_FAILURES = 128
# Remote portraits are a pure cache: the URL-keyed file is re-downloadable and
# the content-addressed file is re-derivable from it, so bounding this directory
# only ever costs a later fetch.
_MAX_CACHED_PORTRAITS = 128
# Query parameters that sign a URL without changing which object it names. A
# rotated signature must reuse one cache entry instead of downloading the same
# portrait again on every launch; any other parameter (a version, a
# cache-buster) still counts as a distinct object so an in-place update keeps
# refreshing instead of freezing on a stale copy.
_SIGNATURE_QUERY_KEYS = frozenset({
    "signature", "ossaccesskeyid", "security-token", "expires",
    "x-oss-signature", "x-oss-signature-version", "x-oss-credential",
    "x-oss-date", "x-oss-expires", "x-oss-security-token",
    "auth_key", "authkey",
})
# A bare object key names an object the uploader wrote with a public-read ACL:
# ``v3/{userId}/avatar/in/{setId}/0.{ext}``, or the older ``v2/avatar/<name>.png``
# that accounts saved before the v3 layout still hold.
_AVATAR_OBJECT_KEY = re.compile(
    r"(?:dev/)?(?:v2/avatar/[A-Za-z0-9][A-Za-z0-9._-]*\.png"
    r"|v3/\d+/avatar/in/\d+/\d+\.(?:png|jpg|jpeg|webp))\Z"
)
_AVATAR_OBJECT_KEY_PREFIXES = ("v2/avatar/", "dev/v2/avatar/", "v3/", "dev/v3/")
_OSS_ENDPOINT: str | None = None
_failed_until: OrderedDict[str, float] = OrderedDict()
_remote_cache: OrderedDict[str, str] = OrderedDict()
_pending = {}
_executor = None
_refresh_urls: set[str] = set()
_refreshing: set[str] = set()
_previous_portraits: OrderedDict[str, str] = OrderedDict()


def _oss_endpoint() -> str:
    """Resolve the uploader's endpoint once; it owns the bucket and region.

    An unavailable endpoint leaves the value untouched, which simply keeps the
    existing "unknown reference falls back to the default icon" behaviour.
    """
    global _OSS_ENDPOINT
    if _OSS_ENDPOINT is None:
        try:
            from ..providers.oss_uploader import OssUploader
            _OSS_ENDPOINT = str(OssUploader.OSS_ENDPOINT)
        except Exception:
            _OSS_ENDPOINT = ""
    return _OSS_ENDPOINT


def _portrait_source(value: str) -> str:
    """Turn a bare avatar object key into the public URL it names.

    The profile endpoint may hand back either the URL or the object path it
    stored, and the uploader writes avatars with a public-read ACL. Without this
    the key is treated as a bundled asset name, the lookup fails, and the
    portrait silently falls back to the default icon.
    """
    if not value.startswith(_AVATAR_OBJECT_KEY_PREFIXES):
        return value
    if _AVATAR_OBJECT_KEY.fullmatch(value) is None:
        return value
    endpoint = _oss_endpoint()
    return f"{endpoint}/{value}" if endpoint else value


def _cache_key(url: str) -> str:
    """Stable disk key: a re-signed URL is the same portrait, not a new one."""
    try:
        parts = urlsplit(url)
        if not parts.query:
            return url
        query = parse_qsl(parts.query, keep_blank_values=True)
        retained = [item for item in query if item[0].lower() not in _SIGNATURE_QUERY_KEYS]
        if len(retained) == len(query):
            return url
        return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(retained), parts.fragment))
    except ValueError:
        return url


def _remote_identity(value: str) -> str:
    """Canonical in-memory identity shared by signed URLs and object keys."""
    return _cache_key(_portrait_source(value))


def _prune_portraits(directory: Path, keep: str) -> None:
    """Keep the portrait cache bounded, oldest use first.

    Only whole, already-named files are candidates: the dot-prefixed names used
    while downloading and while writing atomically never match this pattern. A
    file that is locked or racing another reader is left for the next pass.
    """
    try:
        entries = [(path, path.stat().st_mtime) for path in directory.glob("*.png")]
    except OSError:
        return
    excess = len(entries) - _MAX_CACHED_PORTRAITS
    if excess <= 0:
        return
    entries.sort(key=lambda item: item[1])
    for path, _stamp in entries[:excess]:
        if str(path) == keep:
            continue
        try:
            path.unlink()
        except OSError:
            pass


def _download_avatar(url: str, *, refresh: bool = False) -> str:
    # All filesystem and network work belongs to the worker, including cache hits.
    # Resolving here as well keeps direct callers (startup probes) working when
    # the account holds an object key rather than a URL.
    url = _portrait_source(url)
    from ..assets.paths import app_data_dir
    from ...network import get_session
    key = _cache_key(url)
    target = Path(app_data_dir()) / "profiles" / "remote-avatars" / (hashlib.sha256(key.encode()).hexdigest() + ".png")
    from ..account.local_profile import prepare_avatar
    if not refresh and target.is_file() and 0 < target.stat().st_size <= 4 * 1024 * 1024:
        try:
            cached = _content_portrait(target.parent, prepare_avatar(target))
        except ValueError:
            pass  # Replace damaged cache only after a successful download.
        else:
            # Recency is what keeps the portrait a signed-in user still shows
            # from being evicted by the bounded cache.
            try:
                os.utime(target, None)
            except OSError:
                pass
            _prune_portraits(target.parent, keep=cached)
            return cached
    with get_session() as session:
        with session.get(url, timeout=(5, 8), stream=True) as response:
            response.raise_for_status()
            data = bytearray()
            deadline = time.monotonic() + 15
            for chunk in response.iter_content(65536):
                data.extend(chunk)
                if len(data) > 4 * 1024 * 1024 or time.monotonic() > deadline:
                    raise ValueError("Avatar response exceeds download limits")
    if not data:
        raise ValueError("Empty avatar response")
    target.parent.mkdir(parents=True, exist_ok=True)
    from uuid import uuid4
    temporary = target.with_name("." + uuid4().hex + ".png")
    try:
        temporary.write_bytes(data)
        temporary.write_bytes(prepare_avatar(temporary))
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    cached = _content_portrait(target.parent, target.read_bytes())
    # Both files were just written, so they are the newest entries and survive.
    _prune_portraits(target.parent, keep=cached)
    return cached


def _content_portrait(directory: Path, png: bytes) -> str:
    # A changed image at the same URL must also get a new GPU cache key.
    from ..account.local_profile import _write_atomic
    content = directory / ("image-" + hashlib.sha256(png).hexdigest() + ".png")
    if not content.is_file() or content.read_bytes() != png:
        _write_atomic(content, png)
    return str(content)


def shutdown_avatar_textures() -> None:
    global _executor
    if _executor is not None:
        _executor.shutdown(wait=False, cancel_futures=True)
        _executor = None
    _pending.clear()
    _refresh_urls.clear()
    _refreshing.clear()
    _remote_cache.clear()
    _previous_portraits.clear()
    _failed_until.clear()


def _remote_avatar(url: str, now: float) -> str | None:
    global _executor
    source = _portrait_source(url)
    identity = _remote_identity(source)
    # Drain all completed jobs, including portraits no longer visible.
    for address, future in tuple(_pending.items()):
        if not future.done():
            continue
        del _pending[address]
        refreshing = address in _refreshing
        _refreshing.discard(address)
        try:
            cached_path = future.result()
            if address not in _refresh_urls or refreshing:
                _remote_cache[address] = cached_path
                _refresh_urls.discard(address)
        except Exception:
            _record_failure(address, now)
    while len(_remote_cache) > _MAX_FAILURES:
        _remote_cache.popitem(last=False)
    cached = _remote_cache.get(identity)
    if cached:
        _remote_cache.move_to_end(identity)
        if identity not in _refresh_urls:
            return cached
    if identity in _pending:
        return cached
    if now < _failed_until.get(identity, 0) or len(_pending) >= 8:
        return cached
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="AvatarDownload")
    if identity in _refresh_urls:
        _refreshing.add(identity)
        _pending[identity] = _executor.submit(_download_avatar, source, refresh=True)
    else:
        _pending[identity] = _executor.submit(_download_avatar, source)
    return cached


def _record_failure(candidate: str, now: float) -> None:
    _failed_until[candidate] = now + _RETRY_SECONDS
    _failed_until.move_to_end(candidate)
    while len(_failed_until) > _MAX_FAILURES:
        _failed_until.popitem(last=False)


def invalidate_avatar_texture(avatar: str, *, previous_avatar: str | None = None) -> None:
    """Refresh an explicitly updated portrait; keep healthy cached textures."""
    if current_thread() is not main_thread():
        raise RuntimeError("Avatar textures must be updated on the main thread")
    if not isinstance(avatar, str) or not avatar:
        return
    # Resolve exactly as the draw path does, or this would invalidate a
    # different key than the one the renderer looks up.
    avatar = _portrait_source(avatar)
    if isinstance(previous_avatar, str) and previous_avatar:
        previous_avatar = _portrait_source(previous_avatar)
    if avatar.startswith(("http://", "https://")):
        identity = _remote_identity(avatar)
        old_ref = previous_avatar or avatar
        old_identity = _remote_identity(old_ref) if old_ref.startswith(("http://", "https://")) else ""
        cached = _remote_cache.get(old_identity) if old_identity else old_ref
        _failed_until.pop(identity, None)
        if cached:
            _previous_portraits[identity] = cached
            _previous_portraits.move_to_end(identity)
            while len(_previous_portraits) > _MAX_FAILURES:
                _previous_portraits.popitem(last=False)
        # A new object URL already names a new image. Only an explicit update
        # at the same URL requires bypassing its otherwise valid disk cache.
        if previous_avatar is None or _remote_identity(previous_avatar) == identity:
            _refresh_urls.add(identity)
        if cached:
            _failed_until.pop(cached, None)
            TexturePool.invalidate_failed_file(cached)
    else:
        _failed_until.pop(avatar, None)
        TexturePool.invalidate_failed_file(avatar)


def avatar_texture(avatar: str, *, fallback: str) -> int:
    """Use an identity-appropriate icon for decoder failures and failed uploads.

    TexturePool owns asynchronous decoding and its retry/invalidation lifetime.
    Its FAILED state can return a placeholder texture without raising, so check
    the in-memory result after get_tex_id has processed ready uploads as well.
    """
    now = time.monotonic()
    requested = _portrait_source(avatar if isinstance(avatar, str) and avatar else fallback)
    avatar_ref = _remote_identity(requested) if requested.startswith(("http://", "https://")) else requested
    previous = _previous_portraits.get(avatar_ref)
    if requested.startswith(("http://", "https://")):
        requested = _remote_avatar(requested, now)
    for candidate in dict.fromkeys(value for value in (requested, previous, fallback) if value):
        if now < _failed_until.get(candidate, 0.0):
            continue
        try:
            texture = TexturePool.get_tex_id(candidate)
            state = TexturePool._loading_states.get(candidate)
            if state == LoadingState.FAILED:
                _record_failure(candidate, now)
                continue
            if state == LoadingState.LOADING:
                continue
        except Exception:
            _record_failure(candidate, now)
            continue
        _failed_until.pop(candidate, None)
        if candidate == requested and avatar_ref not in _refresh_urls and avatar_ref not in _pending:
            _previous_portraits.pop(avatar_ref, None)
        return texture
    # An absent packaged fallback must not stop the surrounding UI from drawing.
    return 0
